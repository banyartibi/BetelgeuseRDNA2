#!/usr/bin/env python3
"""N10-C P0c: Test burst-ratio (dfreq / freq^beta), exact age/crf^alpha,
per-layer adaptive weighting, and regime-change decay reset on exact live cap=5066."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from n10c_residency import EXPERT_BYTES, K, NE, NL, N_EXPERTS, load_trace_reqs, sim_belady_combined, sim_combined_lru


def sim_burst(reqs, cap: int = 5066, half_life: float = 64.0, beta: float = 0.7,
              alpha: float = 0.5, mode: str = "burst_score", layer_pow: float = 0.0,
              bonus: float = 24.0, include_pp: bool = True, regime_reset: bool = False):
    """Exact priority/sampled simulation of burst-ratio & ClassLRU-exact policies.

    mode='burst_score': score = step + bonus * log1p(dfreq / (freq^beta)) * layer_factor
      (penalizes stale experts with high lifetime freq but low recent dfreq!)
    mode='age_crf_exact': sampled eviction minimizing age / (crf^alpha) (N09 ClassLRU generalized)
    mode='age_burst_exact': sampled eviction minimizing age / ((dfreq / freq^beta)^alpha)
    """
    import heapq
    decay = 2.0 ** (-1.0 / (half_life * NL * K))
    inv_hl = 1.0 / (half_life * NL * K)
    crf = [0.0] * N_EXPERTS
    freq = [0.0] * N_EXPERTS
    last_u = [-1] * N_EXPERTS
    res = {}
    heap = []
    res_list = []
    res_pos = {}
    step = 0
    misses = 0
    dec_tok = 0
    rng = np.random.default_rng(0)

    # Layer factor: if layer_pow > 0, favors later layers; < 0 favors early layers (0..5)
    l_fac = [1.0 + layer_pow * (l / 27.0 - 0.5) for l in range(NL)]

    # Online regime detector (rolling 16-tok expert set Jaccard vs previous 16-tok window)
    win_cur = set()
    win_prev = set()
    win_tok = 0

    def access(k, is_dec, dem_set):
        nonlocal misses
        lu = last_u[k]
        if lu >= 0:
            d = step - lu
            crf[k] = crf[k] * (2.0 ** (-d * inv_hl)) + 1.0
        else:
            crf[k] = 1.0
        freq[k] += 1.0
        last_u[k] = step
        l = k // NE

        if mode in ("age_crf_exact", "age_burst_exact"):
            if k in res_pos:
                return
            if is_dec:
                misses += 1
            if len(res_list) >= cap:
                n = len(res_list)
                best_i = -1
                best_s = -1.0
                for _ in range(64):
                    ci = int(rng.integers(n))
                    ck = res_list[ci]
                    if ck in dem_set:
                        continue
                    age = max(1, step - last_u[ck])
                    dc = max(1e-3, crf[ck] * (2.0 ** (-(step - last_u[ck]) * inv_hl)))
                    if mode == "age_burst_exact":
                        val = dc / (max(1.0, freq[ck]) ** beta)
                    else:
                        val = dc
                    sc = age / (max(1e-3, val) ** alpha) * (1.0 / max(0.2, l_fac[ck // NE]))
                    if sc > best_s:
                        best_s = sc
                        best_i = ci
                if best_i < 0:
                    for ci, ck in enumerate(res_list):
                        if ck not in dem_set:
                            best_i = ci
                            break
                evk = res_list[best_i]
                del res_pos[evk]
                res_list[best_i] = k
                res_pos[k] = best_i
            else:
                res_pos[k] = len(res_list)
                res_list.append(k)
            return

        # burst_score monotone priority
        ratio = crf[k] / (max(1.0, freq[k]) ** beta)
        prio = step + bonus * NL * K * math.log1p(ratio) * l_fac[l]
        if k in res:
            res[k] = prio
            heapq.heappush(heap, (prio, k))
            return
        if is_dec:
            misses += 1
        if len(res) >= cap:
            skipped = []
            while heap:
                vp, vk = heapq.heappop(heap)
                if res.get(vk) != vp:
                    continue
                if vk in dem_set:
                    skipped.append((vp, vk))
                    continue
                del res[vk]
                break
            for item in skipped:
                heapq.heappush(heap, item)
        res[k] = prio
        heapq.heappush(heap, (prio, k))
        if len(heap) > 4 * cap:
            heap[:] = [(v, kk) for kk, v in res.items()]
            heapq.heapify(heap)

    for pr, de, _, _ in reqs:
        if include_pp and len(pr):
            for i in range(0, len(pr), 280):
                chunk = pr[i:i + 280].tolist()
                ds = set(chunk)
                for k in chunk:
                    step += 1
                    access(k, False, ds)
        T = len(de) // (NL * K)
        de3 = de.reshape(T, NL, K)
        for ti in range(T):
            dec_tok += 1
            if regime_reset:
                win_tok += 1
                if win_tok == 16:
                    if win_prev:
                        jacc = len(win_cur & win_prev) / max(len(win_cur | win_prev), 1)
                        if jacc < 0.28:
                            # Soft reset stale lifetime freq on abrupt topic change
                            for idx_e in range(N_EXPERTS):
                                freq[idx_e] *= 0.25
                                crf[idx_e] *= 0.25
                    win_prev = win_cur
                    win_cur = set()
                    win_tok = 0
                win_cur.update(de3[ti].ravel().tolist())
            for l in range(NL):
                row = de3[ti, l].tolist()
                ds = set(row)
                for k in row:
                    step += 1
                    access(k, True, ds)

    return {"ssd_mb_tok": round(misses * EXPERT_BYTES / max(dec_tok, 1) / 1e6, 2), "tokens": dec_tok}


def main():
    f19_man = json.loads((Path.home() / "bench/n10b/data/full19.manifest.json").read_text())
    f19_all = load_trace_reqs(Path.home() / "bench/n10b/data/full19.nct1")
    te3 = [r for s, r in zip(f19_man["sessions"], f19_all) if s["split"] == "test" and s["name"] != "te_agent"]
    suites = {
        "projlive": load_trace_reqs(Path.home() / "bench/n09b/projlive.mct"),
        "ordinary": load_trace_reqs(Path.home() / "bench/n09b/ordinary.nct1"),
        "hold": load_trace_reqs(Path.home() / "bench/n09b/hold.nct1"),
        "full19_te3": te3,
    }
    cap = 5066
    cfgs = [
        ("belady_opt", lambda r: sim_belady_combined(r, cap)),
        ("lru_comb", lambda r: sim_combined_lru(r, cap)),
        ("burst_b0.0_hl64", lambda r: sim_burst(r, cap, 64, 0.0, bonus=24)),
        ("burst_b0.5_hl64", lambda r: sim_burst(r, cap, 64, 0.5, bonus=24)),
        ("burst_b0.7_hl64", lambda r: sim_burst(r, cap, 64, 0.7, bonus=24)),
        ("burst_b0.7_hl128", lambda r: sim_burst(r, cap, 128, 0.7, bonus=48)),
        ("burst_b0.7_b48_hl64", lambda r: sim_burst(r, cap, 64, 0.7, bonus=48)),
        ("burst_b0.7_regRST", lambda r: sim_burst(r, cap, 64, 0.7, bonus=48, regime_reset=True)),
        ("age_crf_a0.5_hl64", lambda r: sim_burst(r, cap, 64, 0.0, 0.5, mode="age_crf_exact")),
        ("age_crf_a0.5_hl128", lambda r: sim_burst(r, cap, 128, 0.0, 0.5, mode="age_crf_exact")),
        ("age_crf_a0.3_hl64", lambda r: sim_burst(r, cap, 64, 0.0, 0.3, mode="age_crf_exact")),
        ("age_crf_a0.7_hl64", lambda r: sim_burst(r, cap, 64, 0.0, 0.7, mode="age_crf_exact")),
        ("age_burst_a0.5_b0.5", lambda r: sim_burst(r, cap, 64, 0.5, 0.5, mode="age_burst_exact")),
        ("age_crf_a0.5_lp+0.4", lambda r: sim_burst(r, cap, 64, 0.0, 0.5, mode="age_crf_exact", layer_pow=0.4)),
        ("age_crf_a0.5_lp-0.4", lambda r: sim_burst(r, cap, 64, 0.0, 0.5, mode="age_crf_exact", layer_pow=-0.4)),
    ]
    print(f"{'Policy':22s} | " + " | ".join(f"{s:>10s}" for s in suites) + f" | {'Mean':>8s} | {'GapCls%':>7s}", flush=True)
    print("-" * 96, flush=True)
    bel = lru = None
    out = {}
    for name, fn in cfgs:
        vals = []
        row = {}
        for sn, rq in suites.items():
            v = fn(rq)["ssd_mb_tok"]
            row[sn] = v
            vals.append(v)
        m = float(np.mean(vals))
        row["mean"] = round(m, 2)
        if name == "belady_opt": bel = m
        if name == "lru_comb": lru = m
        g = 100.0 * (lru - m) / (lru - bel) if bel and lru else 0.0
        row["gap_cls_pct"] = round(g, 1)
        out[name] = row
        print(f"{name:22s} | " + " | ".join(f"{v:10.2f}" for v in vals) + f" | {m:8.2f} | {g:6.1f}%", flush=True)
    (Path.home() / "bench/n10c/p0_burst.json").write_text(json.dumps(out, indent=2))
    print("Wrote ~/bench/n10c/p0_burst.json", flush=True)


if __name__ == "__main__":
    main()
