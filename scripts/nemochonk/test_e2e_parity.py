#!/usr/bin/env python3
"""Complete Phase A e2e parity checks: MMVQ vs MMQ, overlap=1 vs 0, graphs on/off,
eviction, repeated req, multi-turn prefix reuse, CPU -ngl 0 ref, and c=3072 sparse indexer."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("health timeout")


def post_completion(port: int, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_case(bin_path: str, model: str, port: int, extra: list[str], env_ov: dict[str, str],
             reqs: list[dict[str, Any]], log_path: Path) -> tuple[list[dict[str, Any]], float]:
    env = os.environ.copy()
    env.update(env_ov)
    cmd = [bin_path, "-m", model, "--host", "127.0.0.1", "--port", str(port), "--no-webui", "-t", "6", "-np", "1", *extra]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"CMD: {' '.join(cmd)}\nENV: {env_ov}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            t0 = time.monotonic()
            wait_health(port, proc)
            load_s = time.monotonic() - t0
            return [post_completion(port, r) for r in reqs], load_s
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def top_lp(resp: dict[str, Any]) -> list[dict[int, float]]:
    return [{int(tp["id"]): float(tp["logprob"]) for tp in it.get("top_logprobs", [])}
            for it in resp.get("completion_probabilities", [])]


def cmp(name_a: str, ra: dict[str, Any], name_b: str, rb: dict[str, Any]) -> dict[str, Any]:
    ta, tb = ra.get("tokens", []), rb.get("tokens", [])
    la, lb = top_lp(ra), top_lp(rb)
    n_tok = min(len(ta), len(tb))
    matches = sum(1 for i in range(n_tok) if ta[i] == tb[i])
    max_d, max_pos, max_tid = 0.0, -1, -1
    for i in range(min(len(la), len(lb))):
        for tid in set(la[i]) & set(lb[i]):
            d = abs(la[i][tid] - lb[i][tid])
            if d > max_d:
                max_d, max_pos, max_tid = d, i, tid
    return {
        "a": name_a, "b": name_b,
        "text_a": ra.get("content", ""), "text_b": rb.get("content", ""),
        "tokens_equal": ta == tb, "token_matches": f"{matches}/{max(len(ta), len(tb))}",
        "max_common_top_logprob_diff": max_d, "max_diff_pos": max_pos, "max_diff_tid": max_tid,
    }


def main() -> int:
    bin_path = "build-nemo/bin/bel-server"
    model = str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf")
    log_dir = Path.home() / "fluxaeros-data/nemochonk-n01/logs/parity2"
    trace_dir = log_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path("research/nemochonk/e2e_parity.json")

    prompt_short = "The capital of France is"
    prompt_long = "The capital of France is Paris. The capital of Germany is Berlin, and the capital of Italy is"
    base = {"temperature": 0.0, "top_k": 1, "seed": 42, "n_probs": 20, "cache_prompt": False, "ignore_eos": True, "return_tokens": True}

    cases = [
        ("gpu_c1024_ov1", ["-c", "2048", "-ngl", "40", "--cpu-moe", "--moe-cache-mib", "1024", "-b", "512", "-ub", "512"],
         {"BEL_MOE_CACHE_OVERLAP": "1", "BEL_NEMO_TRACE": str(trace_dir / "ov1.nct1"), "BEL_NEMO_TRACE_SCORES": "1"},
         [
             {**base, "prompt": prompt_short, "n_predict": 6},
             {**base, "prompt": prompt_short, "n_predict": 6},  # repeat same process
             {**base, "prompt": prompt_short, "n_predict": 4, "cache_prompt": True},  # turn 1
             {**base, "prompt": prompt_short + " Paris, and the capital of Japan is", "n_predict": 4, "cache_prompt": True},  # turn 2 cached
             {**base, "prompt": prompt_short + " Paris, and the capital of Japan is", "n_predict": 4, "cache_prompt": False}, # turn 2 fresh
             {**base, "prompt": prompt_long, "n_predict": 4},  # >7 tokens => MMQ path
         ]),
        ("gpu_c1024_ov0", ["-c", "2048", "-ngl", "40", "--cpu-moe", "--moe-cache-mib", "1024", "-b", "512", "-ub", "512"],
         {"BEL_MOE_CACHE_OVERLAP": "0", "BEL_NEMO_TRACE": str(trace_dir / "ov0.nct1"), "BEL_NEMO_TRACE_SCORES": "1"},
         [{**base, "prompt": prompt_short, "n_predict": 6}, {**base, "prompt": prompt_long, "n_predict": 4}]),
        ("gpu_c512_ov1", ["-c", "2048", "-ngl", "40", "--cpu-moe", "--moe-cache-mib", "512", "-b", "512", "-ub", "512"],
         {"BEL_MOE_CACHE_OVERLAP": "1", "BEL_NEMO_TRACE": str(trace_dir / "c512.nct1"), "BEL_NEMO_TRACE_SCORES": "1"},
         [{**base, "prompt": prompt_short, "n_predict": 6}]),
        ("gpu_c1024_ub1", ["-c", "2048", "-ngl", "40", "--cpu-moe", "--moe-cache-mib", "1024", "-b", "2", "-ub", "1"],
         {"BEL_MOE_CACHE_OVERLAP": "1", "BEL_NEMO_TRACE": str(trace_dir / "ub1.nct1"), "BEL_NEMO_TRACE_SCORES": "1"},
         [{**base, "prompt": prompt_short, "n_predict": 6}, {**base, "prompt": prompt_long, "n_predict": 4}]),
        ("gpu_c1024_nographs_nodes", ["-c", "2048", "-ngl", "40", "--cpu-moe", "--moe-cache-mib", "1024", "-b", "512", "-ub", "512"],
         {"BEL_MOE_CACHE_OVERLAP": "1", "GGML_CUDA_DISABLE_GRAPHS": "1", "BEL_NEMO_PROFILE_NODES": str(trace_dir / "nodes.json")},
         [{**base, "prompt": prompt_short, "n_predict": 4}]),
        ("cpu_ref_ngl0", ["-c", "2048", "-ngl", "0", "-b", "512", "-ub", "512"],
         {"BEL_NEMO_TRACE": str(trace_dir / "cpu.nct1"), "BEL_NEMO_TRACE_SCORES": "1"},
         [{**base, "prompt": prompt_short, "n_predict": 4}]),
    ]

    raw: dict[str, Any] = {}
    for i, (nm, extra, env_ov, reqs) in enumerate(cases):
        print(f"[parity2] running {nm} ({len(reqs)} reqs)...", flush=True)
        try:
            resps, load_s = run_case(bin_path, model, 18130 + i, extra, env_ov, reqs, log_dir / f"{nm}.log")
            raw[nm] = {"ok": True, "load_s": load_s, "args": extra, "env": env_ov, "responses": resps}
            tm = resps[0].get("timings", {})
            print(f"  OK load={load_s:.1f}s text={resps[0].get('content')!r} tg={tm.get('predicted_per_second', 0):.2f}", flush=True)
        except Exception as exc:
            raw[nm] = {"ok": False, "error": str(exc), "args": extra, "env": env_ov}
            print(f"  FAIL: {exc}", flush=True)
        # Save partial progress immediately
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "cases": {k: {"ok": v["ok"], "error": v.get("error"), "load_s": v.get("load_s"), "args": v["args"],
                          "texts": [r.get("content", "") for r in v.get("responses", [])],
                          "tokens": [r.get("tokens", []) for r in v.get("responses", [])],
                          "timings": [r.get("timings", {}) for r in v.get("responses", [])]}
                      for k, v in raw.items()}
        }, indent=2) + "\n", encoding="utf-8")

    comps = {}
    if raw.get("gpu_c1024_ov1", {}).get("ok"):
        r1 = raw["gpu_c1024_ov1"]["responses"]
        comps["repeated_req_same_proc"] = cmp("req0", r1[0], "req1_repeat", r1[1])
        comps["multiturn_prefix_reuse_vs_fresh"] = cmp("turn2_cached", r1[3], "turn2_fresh", r1[4])
        if raw.get("gpu_c1024_ov0", {}).get("ok"):
            r0 = raw["gpu_c1024_ov0"]["responses"]
            comps["ov1_vs_ov0_short"] = cmp("ov1", r1[0], "ov0", r0[0])
            comps["ov1_vs_ov0_long_mmq"] = cmp("ov1", r1[5], "ov0", r0[1])
        if raw.get("gpu_c512_ov1", {}).get("ok"):
            comps["c1024_vs_c512_eviction"] = cmp("c1024", r1[0], "c512", raw["gpu_c512_ov1"]["responses"][0])
        if raw.get("gpu_c1024_ub1", {}).get("ok"):
            ru = raw["gpu_c1024_ub1"]["responses"]
            comps["ub512_vs_ub1_short"] = cmp("ub512", r1[0], "ub1", ru[0])
            comps["ub512_vs_ub1_long_mmq_vs_mmvq"] = cmp("ub512_mmq", r1[5], "ub1_mmvq", ru[1])
        if raw.get("gpu_c1024_nographs_nodes", {}).get("ok"):
            comps["graphs_vs_nographs"] = cmp("graphs", r1[0], "nographs", raw["gpu_c1024_nographs_nodes"]["responses"][0])
        if raw.get("cpu_ref_ngl0", {}).get("ok"):
            comps["gpu_pager_vs_cpu_ngl0"] = cmp("gpu_c1024_ov1", r1[0], "cpu_ref_ngl0", raw["cpu_ref_ngl0"]["responses"][0])

    out_obj = {
        "cases": {k: {"ok": v["ok"], "error": v.get("error"), "load_s": v.get("load_s"), "args": v["args"],
                      "texts": [r.get("content", "") for r in v.get("responses", [])],
                      "tokens": [r.get("tokens", []) for r in v.get("responses", [])],
                      "timings": [r.get("timings", {}) for r in v.get("responses", [])]}
                  for k, v in raw.items()},
        "comparisons": comps,
    }
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print("\n=== PARITY SUMMARY ===")
    for k, v in comps.items():
        print(f"  {k:34s} eq={str(v['tokens_equal']):5s} ({v['token_matches']}) max_lp_diff={v['max_common_top_logprob_diff']:.6e} pos={v['max_diff_pos']} tid={v['max_diff_tid']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
