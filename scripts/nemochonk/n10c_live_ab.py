#!/usr/bin/env python3
"""Live A/B benchmark & bit-exact parity runner for N10-C.

Tests (sequentially, one GPU workload at a time, under 14 GiB scope):
  - base (N09 projlive)
  - noshadow (N10-B best: 11.35 tok/s, 75.54 MB/tok)
  - nosh_lru / nosh_score (host tier eviction policy A/B under NO_SHADOW)
  - nss_nosh (4K-aligned NNS1 1-SQE sidecar + noshadow)
  - nss_h1_t45 / nss_h1_t50 (NSS + prevmoe h=1 N10-R)
  - nss_h2_t45 / nss_h2_t50 (NSS + prev2moe h=2 N10-R, fixed h>=2 pf_state)
  - nss_h2_so_t45 (NSS + 0.69 MB prev2moe scale_only)
  - nss_h2_g2 (NSS + prev2moe + bandwidth-aware demand gate <= 2)
  - nss_h3_t50 (NSS + prev3moe h=3 N10-R)

Reports agg tok/s, per-workload tok/s, parity, GPU/host hit%, demSSD, pfSSD,
totSSD, exposed_wait ms/tok, effective SSD GB/s, and pf sub/hit/on/lt/ws.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

EXPERT_BYTES = 3342336

WORKLOADS_HELD = [
    ("te_reason", 160,
     "A warehouse stores crates in stacks holding at most 7 crates. Initially A=6, B=2, C=7. Monday: move 3 A->B, then 5 C->A. Tuesday: move 4 A->C, then 3 B->C. Overflowing moves split: as many as fit move and the rest stay. Compute exact final counts and state which moves split."),
    ("te_code", 160,
     "Write a fast Python function that computes the top-k elements of each row of a 2D list without sorting the entire row, plus a short explanation of its time complexity and numerical edge cases like NaN or ties."),
    ("te_prose", 160,
     "Continue this story in rich, grounded prose: At dawn the harbor bell rang twice instead of once, and the fog parted just long enough for the watchman to see a vessel nobody remembered building."),
]

WORKLOADS_ORD = [
    ("fib1", 512, "Write a clear Python function computing the n-th Fibonacci number iteratively with input validation, then explain its time and space complexity and give three short examples."),
    ("prose1", 512, "The lighthouse keeper climbed the spiral stair for the ten-thousandth time that winter, counting each iron step under his breath the way other men counted rosary beads. Continue this story in rich literary prose."),
]


def wait_health(port: int, proc: subprocess.Popen, timeout: int = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited {proc.returncode}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError("Server health timed out")


def stream_completion(port: int, prompt: str, n_predict: int):
    t0 = time.perf_counter()
    intervals = []
    tokens = []
    last = None
    timings = {}
    with requests.post(
        f"http://127.0.0.1:{port}/completion",
        json={
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "seed": 42,
            "ignore_eos": True,
            "cache_prompt": False,
            "stream": True,
            "return_tokens": True,
        },
        stream=True,
        timeout=600,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            j = json.loads(line[6:])
            now = time.perf_counter()
            if j.get("content"):
                if last is not None:
                    intervals.append(now - last)
                last = now
            if j.get("tokens"):
                tokens.extend(j["tokens"])
            if j.get("stop"):
                timings = j.get("timings", {})
    wall = time.perf_counter() - t0
    p10_tps = (1.0 / float(np.percentile(intervals, 90))) if len(intervals) > 4 else 0.0
    med_tps = (1.0 / float(np.median(intervals))) if len(intervals) > 4 else 0.0
    return {
        "tokens": tokens,
        "n_tok": timings.get("predicted_n", len(tokens)),
        "tps": round(float(timings.get("predicted_per_second", 0.0)), 3),
        "med_tps": round(med_tps, 3),
        "p10_tps": round(p10_tps, 3),
        "wall_s": round(wall, 2),
    }


def summarize_profile(prof_path: Path) -> dict:
    raw = json.loads(prof_path.read_text())
    s = raw["summary"]
    rows = [r for r in raw["lookups"] if r.get("nt") == 1]
    n_tok = len(rows) / 28.0 if rows else 1.0
    gh = sum(r["hits"] for r in rows)
    hh = sum(r["host_hits"] for r in rows)
    tot = gh + sum(r["misses"] for r in rows)
    rb = sum(r["read_b"] for r in rows)
    h2d = sum(r["h2d_b"] for r in rows)
    saves = sum(r["saves"] for r in rows)
    tot_ssd_mb = (rb + s.get("pf_bytes", 0)) / n_tok / 1e6
    exp_wait_ms = s["exposed_wait_ms"] / max(n_tok, 1)
    # Approximate effective SSD GB/s during exposed wait
    eff_ssd_gbs = (rb / n_tok / 1e9) / max(exp_wait_ms / 1e3, 1e-6)
    return {
        "dec_tokens": round(n_tok, 1),
        "gpu_hit_pct": round(100.0 * gh / max(tot, 1), 2),
        "host_hit_pct": round(100.0 * hh / max(tot, 1), 2),
        "demand_ssd_mb_tok": round(rb / n_tok / 1e6, 2),
        "total_ssd_mb_tok": round(tot_ssd_mb, 2),
        "pf_mb_tok": round(s.get("pf_bytes", 0) / n_tok / 1e6, 2),
        "h2d_mb_tok": round(h2d / n_tok / 1e6, 2),
        "d2h_mb_tok": round(saves * EXPERT_BYTES / n_tok / 1e6, 2),
        "exposed_wait_ms_tok": round(exp_wait_ms, 2),
        "eff_dem_ssd_gbs": round(eff_ssd_gbs, 2),
        "d2h_sync_ms_tok": round(s["d2h_sync_ms"] / max(n_tok, 1), 2),
        "between_ms_tok": round(s["between_lookups_ms"] / max(n_tok, 1), 2),
        "plan_ms_tok": round(s["plan_ms"] / max(n_tok, 1), 3),
        "pf_submitted": s.get("pf_submitted", 0),
        "pf_hits": s.get("pf_hits", 0),
        "pf_ontime": s.get("pf_ontime", 0),
        "pf_late": s.get("pf_late", 0),
        "pf_wasted": s.get("pf_wasted", 0),
        "direct_io": s.get("direct_io", -1),
    }


def run_cfg(name: str, extra_env: dict[str, str], workloads, out_dir: Path,
            server: str, model: str, port: int, base_tokens: dict | None = None,
            victim_mib: int = 10752):
    prof = out_dir / f"{name}.json"
    log = out_dir / f"{name}.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BEL_NEMO_", "N09_", "LLAMA_MOE_CACHE_TRACE"))}
    env.update(
        BEL_NEMO_PRESSURE="2",
        BEL_NEMO_SHADOW="1",
        BEL_NEMO_SINGLE_PASS="1",
        BEL_NEMO_VICTIM_MIB=str(victim_mib),
        BEL_NEMO_EARLY_ROUTE="1",
        BEL_NEMO_BF16_GEMV="1",
        BEL_NEMO_BF16_WINDOW="1",
        BEL_NEMO_BF16_DENSE="1",
        BEL_NEMO_BF16_EXACT="1",
        BEL_NEMO_BF16_PROJECTIONS="1",
        BEL_NEMO_PROFILE=str(prof),
    )
    env.update(extra_env)
    cmd = [
        server, "-m", model, "-ngl", "99", "--cpu-moe",
        "-ot", "^blk[.][0-9]+[.]attn_(q|k|v|gate|output)[.]weight$=CPU",
        "--moe-cache-mib", "5504",
        "-c", "4096", "-b", "32", "-ub", "32", "-np", "1", "-t", "6",
        "--no-webui", "--no-warmup", "--port", str(port), "-lv", "4",
    ]
    wres = []
    parity = True
    with log.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            wait_health(port, proc)
            for wname, n_pred, prompt in workloads:
                r = stream_completion(port, prompt, n_pred)
                toks = r.pop("tokens")
                if base_tokens is not None and base_tokens.get(wname) != toks:
                    parity = False
                r["workload"] = wname
                r["_tokens"] = toks
                wres.append(r)
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    tok_map = {r["workload"]: r.pop("_tokens") for r in wres}
    pinfo = summarize_profile(prof)
    agg_tps = round(float(sum(r["n_tok"] for r in wres) / sum(r["n_tok"] / max(r["tps"], 1e-6) for r in wres)), 3)
    res = {"name": name, "agg_tps": agg_tps, "parity_ok": parity, "workloads": wres, "profile": pinfo}
    wl_s = " ".join(f"{r['workload']}={r['tps']:.2f}" for r in wres)
    print(
        f"[{name:16s}] agg={agg_tps:5.2f} t/s ({wl_s}) parity={parity} | "
        f"gpu={pinfo['gpu_hit_pct']:5.2f}% host={pinfo['host_hit_pct']:5.2f}% "
        f"dem={pinfo['demand_ssd_mb_tok']:5.2f} pf={pinfo['pf_mb_tok']:4.2f} tot={pinfo['total_ssd_mb_tok']:5.2f} | "
        f"wait={pinfo['exposed_wait_ms_tok']:5.1f}ms ({pinfo['eff_dem_ssd_gbs']:.2f}GB/s) | "
        f"pf={pinfo['pf_submitted']}/{pinfo['pf_hits']}/{pinfo['pf_ontime']}/{pinfo['pf_late']}/{pinfo['pf_wasted']}",
        flush=True,
    )
    return res, tok_map


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--suite", choices=("held", "ord"), default="held")
    ap.add_argument("--server", default="build-nemo/bin/bel-server")
    ap.add_argument("--model", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--nss", default=str(Path.home() / "bench/n10c/nemochonk_experts.nss"))
    ap.add_argument("--port", type=int, default=18310)
    ap.add_argument("--victim-mib", type=int, default=10752)
    ap.add_argument("--configs", nargs="*", default=None)
    args = ap.parse_args()

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    workloads = WORKLOADS_HELD if args.suite == "held" else WORKLOADS_ORD
    mb = Path.home() / "bench/n10b/models"
    mc = Path.home() / "bench/n10c/models"
    nss = args.nss

    catalog = {
        "noshadow": {"BEL_NEMO_NO_SHADOW": "1"},
        "nosh_lru": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_HOST_POLICY": "lru"},
        "nosh_score": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_HOST_POLICY": "score"},
        "nss_nosh": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss},
        "nss_nosh_score": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_HOST_POLICY": "score", "BEL_NEMO_NSS": nss},
        "nss_h1_t45": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mb / "full19_prevmoe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.45", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_h1_t50": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mb / "full19_prevmoe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.50", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_h2_t45": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev2moe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.45", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_h2_t50": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev2moe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.50", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_h2_t40_g2": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev2moe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.40", "BEL_NEMO_ORACLE_BUDGET": "4", "BEL_NEMO_PF_DEMAND_GATE": "2"},
        "nss_h2_t45_g2": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev2moe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.45", "BEL_NEMO_ORACLE_BUDGET": "4", "BEL_NEMO_PF_DEMAND_GATE": "2"},
        "nss_h2_so_t45": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev2moe_scale_only.n10r"), "BEL_NEMO_ORACLE_TAU": "0.45", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_h3_t45": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev3moe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.45", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_h3_t50": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev3moe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.50", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_h2_sc_t45": {"BEL_NEMO_NO_SHADOW": "1", "BEL_NEMO_HOST_POLICY": "score", "BEL_NEMO_NSS": nss, "BEL_NEMO_ORACLE": str(mc / "full19_prev2moe_scale_lr.n10r"), "BEL_NEMO_ORACLE_TAU": "0.45", "BEL_NEMO_ORACLE_BUDGET": "4"},
        "nss_base": {"BEL_NEMO_NSS": nss},
    }
    sel = args.configs or list(catalog.keys())
    results = []
    base_toks = None
    for cname in sel:
        res, tmap = run_cfg(cname, catalog[cname], workloads, out, args.server, args.model, args.port, base_toks, args.victim_mib)
        if base_toks is None:
            base_toks = tmap
        results.append(res)
    out_j = out / f"summary_{args.suite}.json"
    out_j.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_j}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
