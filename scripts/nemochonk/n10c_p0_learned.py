#!/usr/bin/env python3
"""N10-C P0b: Learned reuse-utility eviction + exact router score/rank + transition-aware policies.

Tests whether causal medium-horizon reuse predictors (6-feat linear, 6-feat MLP,
score/rank-augmented LRU, Belady-fit regression on log next-use distance, and
regime-transition reset) actually reduce SSD MB/tok on held-out traces with
exact live capacity (5,066 combined slots, prefill included).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from n10c_p1_profiles import load_nct1_sessions, roc_auc_fast
from n10c_residency import EXPERT_BYTES, K, NE, NL, N_EXPERTS, load_trace_reqs, sim_belady_combined, sim_combined_lru


def fit_next_use_regressor(sessions, max_horizon: int = 256):
    """Train causal predictor of BOTH P(reuse <= H) and log1p(next_use_distance) on train sessions."""
    import torch
    import torch.nn as nn

    half_life = 32.0
    decay = 2.0 ** (-1.0 / half_life)
    X_list, y_bin_list, y_dist_list = [], [], []
    for s in sessions:
        ids = s["de_ids"]
        scr = s["de_scores"]
        T = ids.shape[0]
        if T < 40:
            continue
        # Exact next use distance (in tokens), censored at max_horizon
        nxt = np.full((T, NL, K), float(max_horizon), dtype=np.float32)
        last_pos = {}
        for t in range(T - 1, -1, -1):
            for l in range(NL):
                for k in range(K):
                    e = int(ids[t, l, k])
                    lp = last_pos.get((l, e))
                    if lp is not None:
                        nxt[t, l, k] = min(float(max_horizon), float(lp - t))
                    last_pos[(l, e)] = t
        freq = np.zeros((NL, NE), np.float32)
        dfreq = np.zeros((NL, NE), np.float32)
        last_t = np.full((NL, NE), -1, np.int32)
        for t in range(T - 16):
            for l in range(NL):
                row = ids[t, l]
                for k in range(K):
                    e = int(row[k])
                    lu = int(last_t[l, e])
                    gap = float(t - lu) if lu >= 0 else 256.0
                    f = float(freq[l, e])
                    df = float(dfreq[l, e]) * (decay ** (t - lu)) if lu >= 0 else 0.0
                    sc = float(scr[t, l, k]) if scr is not None else 0.5
                    X_list.append([l / 27.0, k / 9.0, sc, math.log1p(f), math.log1p(df), math.log1p(gap)])
                    y_dist_list.append(math.log1p(float(nxt[t, l, k])))
                    y_bin_list.append(1.0 if nxt[t, l, k] <= 16.0 else 0.0)
                    freq[l, e] = f + 1.0
                    dfreq[l, e] = df + 1.0
                    last_t[l, e] = t

    X = np.asarray(X_list, np.float32)
    yb = np.asarray(y_bin_list, np.float32)
    yd = np.asarray(y_dist_list, np.float32)
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 1e-6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt = torch.from_numpy((X - mu) / sd).to(device)
    yt_d = torch.from_numpy(yd).to(device)
    yt_b = torch.from_numpy(yb).to(device)

    # Fit linear ridge / Adam on log1p(next_use_dist)
    net_d = nn.Linear(X.shape[1], 1).to(device)
    opt = torch.optim.AdamW(net_d.parameters(), lr=5e-2, weight_decay=1e-3)
    for _ in range(25):
        perm = torch.randperm(len(xt), device=device)
        for i in range(0, len(xt), 4096):
            idx = perm[i:i + 4096]
            loss = ((net_d(xt[idx]).squeeze(-1) - yt_d[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    w_d = net_d.weight.detach().cpu().numpy().ravel()
    b_d = float(net_d.bias.detach().cpu().item())

    # Fit logistic on P(reuse <= 16)
    net_b = nn.Linear(X.shape[1], 1).to(device)
    opt = torch.optim.AdamW(net_b.parameters(), lr=5e-2, weight_decay=1e-3)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(25):
        perm = torch.randperm(len(xt), device=device)
        for i in range(0, len(xt), 4096):
            idx = perm[i:i + 4096]
            loss = bce(net_b(xt[idx]).squeeze(-1), yt_b[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    w_b = net_b.weight.detach().cpu().numpy().ravel()
    b_b = float(net_b.bias.detach().cpu().item())
    return {
        "mu": mu, "sd": sd,
        "w_dist": w_d, "b_dist": b_d,
        "w_bin": w_b, "b_bin": b_b,
    }


def sim_pred_dist_cache(reqs, cap: int, model: dict, mode: str = "dist",
                        bonus_scale: float = 1.0, half_life: float = 32.0,
                        include_pp: bool = True, exact_scan: bool = False):
    """Evict using predicted next-use time (current_token + exp(pred_log_dist)).

    Notice: for Belady optimal, key = current_token + exact_next_use_dist!
    So `mode='dist'` literally approximates Belady's MIN priority directly!
    `mode='score_lru'` adds a small bonus proportional to router score/rank on top of LRU.
    `mode='bin_p'` uses P(reuse <= 16) as retention bonus (tokens).
    `mode='lrb'` (Learning-based Relaxed Belady): predicts distance at insertion/access AND
    re-evaluates/samples stale candidates with actual elapsed age `cur_t - last_t`!
    """
    decay = 2.0 ** (-1.0 / half_life)
    mu, sd = model["mu"], model["sd"]
    w = model["w_dist"] if mode in ("dist", "lrb") else model["w_bin"]
    b = model["b_dist"] if mode in ("dist", "lrb") else model["b_bin"]

    freq = [0.0] * N_EXPERTS
    dfreq = [0.0] * N_EXPERTS
    last_t = [-1] * N_EXPERTS
    last_sc = [0.5] * N_EXPERTS
    last_rk = [4.5] * N_EXPERTS
    resident = {}  # key -> priority (HIGHER = keep longer)
    heap = []      # min-heap of (priority, key)
    # Track evict time for LRB ghost
    cur_t = 0
    misses = 0
    dec_tok = 0
    layer_occ = np.zeros(NL, dtype=np.float64)
    layer_miss = np.zeros(NL, dtype=np.int64)
    rng = np.random.default_rng(0)

    def pred_ttl(k, t, rk, sc, lu, f, df):
        gap = float(t - lu) if lu >= 0 else 256.0
        l = k // NE
        x0 = (l / 27.0 - mu[0]) / sd[0]
        x1 = (rk / 9.0 - mu[1]) / sd[1]
        x2 = (sc - mu[2]) / sd[2]
        x3 = (math.log1p(f) - mu[3]) / sd[3]
        x4 = (math.log1p(df) - mu[4]) / sd[4]
        x5 = (math.log1p(gap) - mu[5]) / sd[5]
        z = b + w[0]*x0 + w[1]*x1 + w[2]*x2 + w[3]*x3 + w[4]*x4 + w[5]*x5
        if mode == "dist":
            # Predicted distance (tokens): SMALLER distance -> KEEP LONGER -> HIGHER priority = -dist
            # Priority = t + (-pred_dist) * bonus_scale  (so as t advances, old items decay naturally!)
            # Wait: exact Belady compares `t_last + pred_dist` directly! Lower = SOONER = KEEP!
            # Since min-heap pops LOWEST priority, priority = -(t + exp(z)*bonus_scale)
            return -(t + (math.exp(min(z, 7.0)) - 1.0) * bonus_scale)
        elif mode == "bin_p":
            p = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, z))))
            return t + p * bonus_scale
        elif mode == "score_lru":
            return t + (sc * 2.0 + (1.0 - rk / 9.0)) * bonus_scale
        elif mode == "gap_crf":
            # Exact-like LRU + short-horizon bonus from rank/score + decayed freq
            return t + bonus_scale * (math.log1p(df) + 0.5 * (1.0 - rk / 9.0) + 1.0 * sc)
        return float(t)

    def lrb_score(k, t):
        lu = last_t[k]
        age = float(t - lu)
        f = freq[k]
        df = dfreq[k] * (decay ** age)
        l = k // NE
        x0 = (l / 27.0 - mu[0]) / sd[0]
        x1 = (last_rk[k] / 9.0 - mu[1]) / sd[1]
        x2 = (last_sc[k] - mu[2]) / sd[2]
        x3 = (math.log1p(f) - mu[3]) / sd[3]
        x4 = (math.log1p(df) - mu[4]) / sd[4]
        x5 = (math.log1p(age) - mu[5]) / sd[5]
        z = b + w[0]*x0 + w[1]*x1 + w[2]*x2 + w[3]*x3 + w[4]*x4 + w[5]*x5
        return z  # HIGHER log(next_use_dist) = WORSE = EVICT!

    # For LRB fast sampling
    res_list = []
    res_pos = {}

    def access(k, t, rk, sc, is_dec, dem_set):
        nonlocal misses
        lu = last_t[k]
        if lu >= 0:
            dfreq[k] = dfreq[k] * (decay ** max(0, t - lu)) + 1.0
        else:
            dfreq[k] = 1.0
        freq[k] += 1.0
        last_t[k] = t
        last_sc[k] = sc
        last_rk[k] = rk

        if mode == "lrb":
            if k in res_pos:
                return
            if is_dec:
                misses += 1
                layer_miss[k // NE] += 1
            if len(res_list) >= cap:
                # Sample 64 random candidates and evict the one with highest predicted next-use distance (LRB!)
                n = len(res_list)
                best_idx = -1
                best_z = -1e9
                for _ in range(64):
                    ci = int(rng.integers(n))
                    ck = res_list[ci]
                    if ck in dem_set:
                        continue
                    z = lrb_score(ck, t)
                    if z > best_z:
                        best_z = z
                        best_idx = ci
                if best_idx < 0:
                    for ci, ck in enumerate(res_list):
                        if ck not in dem_set:
                            best_idx = ci
                            break
                evk = res_list[best_idx]
                del res_pos[evk]
                res_list[best_idx] = k
                res_pos[k] = best_idx
            else:
                res_pos[k] = len(res_list)
                res_list.append(k)
            return

        prio = pred_ttl(k, t, rk, sc, lu, freq[k], dfreq[k])
        if k in resident:
            resident[k] = prio
            heapq.heappush(heap, (prio, k))
            return
        if is_dec:
            misses += 1
            layer_miss[k // NE] += 1
        if len(resident) >= cap:
            skipped = []
            while heap:
                vp, vk = heapq.heappop(heap)
                if resident.get(vk) != vp:
                    continue
                if vk in dem_set:
                    skipped.append((vp, vk))
                    continue
                del resident[vk]
                break
            for item in skipped:
                heapq.heappush(heap, item)
        resident[k] = prio
        heapq.heappush(heap, (prio, k))
        if len(heap) > 4 * cap:
            heap[:] = [(v, kk) for kk, v in resident.items()]
            heapq.heapify(heap)

    for pr, de, ds, dr in reqs:
        if include_pp and len(pr):
            for i in range(0, len(pr), 280):
                cur_t += 1
                chunk = pr[i:i + 280].tolist()
                dset = set(chunk)
                for k in chunk:
                    access(k, cur_t, 4.5, 0.5, False, dset)
        T = len(de) // (NL * K)
        de3 = de.reshape(T, NL, K)
        ds3 = ds.reshape(T, NL, K) if ds is not None else None
        dr3 = dr.reshape(T, NL, K) if dr is not None else None
        for ti in range(T):
            cur_t += 1
            dec_tok += 1
            for l in range(NL):
                row = de3[ti, l].tolist()
                dset = set(row)
                for ki, k in enumerate(row):
                    sc = float(ds3[ti, l, ki]) if ds3 is not None else 0.5
                    rk = float(dr3[ti, l, ki]) if dr3 is not None else float(ki)
                    access(k, cur_t, rk, sc, True, dset)
            if mode == "lrb":
                for rk in res_list:
                    layer_occ[rk // NE] += 1
            else:
                for rk in resident:
                    layer_occ[rk // NE] += 1

    layer_occ /= max(dec_tok, 1)
    return {
        "ssd_mb_tok": round(misses * EXPERT_BYTES / max(dec_tok, 1) / 1e6, 2),
        "tokens": dec_tok,
        "first6_miss_pct": round(100.0 * layer_miss[:6].sum() / max(misses, 1), 1),
        "first6_occ_avg": round(float(layer_occ[:6].mean()), 1),
        "mid11_occ_avg": round(float(layer_occ[6:17].mean()), 1),
        "late11_occ_avg": round(float(layer_occ[17:].mean()), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=5066)
    ap.add_argument("--out", type=Path, default=Path.home() / "bench/n10c/p0_learned.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    f19 = load_nct1_sessions(
        Path.home() / "bench/n10b/data/full19.nct1",
        Path.home() / "bench/n10b/data/full19.manifest.json",
    )
    tr = [s for s in f19 if s["split"] == "train"]
    print("Training causal next-use distance + reuse models on full19 train...", flush=True)
    model = fit_next_use_regressor(tr)
    print("  w_dist:", np.round(model["w_dist"], 3), "b_dist:", round(model["b_dist"], 3))
    print("  w_bin :", np.round(model["w_bin"], 3), "b_bin :", round(model["b_bin"], 3), flush=True)

    # Test suites (strictly held-out from full19 train!)
    f19_man = json.loads((Path.home() / "bench/n10b/data/full19.manifest.json").read_text())
    f19_all = load_trace_reqs(Path.home() / "bench/n10b/data/full19.nct1", need_scores=True)
    te3_reqs = [r for s, r in zip(f19_man["sessions"], f19_all) if s["split"] == "test" and s["name"] != "te_agent"]
    suites = {
        "projlive": load_trace_reqs(Path.home() / "bench/n09b/projlive.mct"),
        "ordinary": load_trace_reqs(Path.home() / "bench/n09b/ordinary.nct1", need_scores=True),
        "hold": load_trace_reqs(Path.home() / "bench/n09b/hold.nct1", need_scores=True),
        "full19_te3": te3_reqs,
    }

    configs = [
        ("belady_opt", lambda r: sim_belady_combined(r, args.cap)),
        ("lru_comb", lambda r: sim_combined_lru(r, args.cap)),
        ("lrb_6feat_hl32", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="lrb", half_life=32)),
        ("lrb_6feat_hl64", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="lrb", half_life=64)),
        ("lrb_6feat_hl128", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="lrb", half_life=128)),
        ("dist_ttl_1.0", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="dist", bonus_scale=1.0, half_life=32)),
        ("dist_ttl_0.5", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="dist", bonus_scale=0.5, half_life=32)),
        ("bin_p_b16", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="bin_p", bonus_scale=16, half_life=32)),
        ("bin_p_b32", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="bin_p", bonus_scale=32, half_life=32)),
        ("bin_p_b64", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="bin_p", bonus_scale=64, half_life=32)),
        ("bin_p_b128", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="bin_p", bonus_scale=128, half_life=32)),
        ("score_lru_b8", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="score_lru", bonus_scale=8)),
        ("score_lru_b16", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="score_lru", bonus_scale=16)),
        ("score_lru_b32", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="score_lru", bonus_scale=32)),
        ("gap_crf_b8_hl32", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="gap_crf", bonus_scale=8, half_life=32)),
        ("gap_crf_b16_hl32", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="gap_crf", bonus_scale=16, half_life=32)),
        ("gap_crf_b16_hl64", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="gap_crf", bonus_scale=16, half_life=64)),
        ("gap_crf_b32_hl64", lambda r: sim_pred_dist_cache(r, args.cap, model, mode="gap_crf", bonus_scale=32, half_life=64)),
    ]

    hdr = f"{'Policy':20s} | " + " | ".join(f"{s:>10s}" for s in suites) + f" | {'Mean':>8s} | {'GapCls%':>7s}"
    print("\n" + hdr, flush=True)
    print("-" * len(hdr), flush=True)
    results = {}
    bel = lru = None
    for name, fn in configs:
        row = {}
        vals = []
        for sname, reqs in suites.items():
            res = fn(reqs)
            row[sname] = res
            vals.append(res["ssd_mb_tok"])
        mean_v = float(np.mean(vals))
        row["mean_ssd_mb_tok"] = round(mean_v, 2)
        if name == "belady_opt":
            bel = mean_v
        if name == "lru_comb":
            lru = mean_v
        gap = 100.0 * (lru - mean_v) / (lru - bel) if bel is not None and lru is not None else 0.0
        row["belady_gap_closed_pct"] = round(gap, 1)
        results[name] = row
        print(f"{name:20s} | " + " | ".join(f"{v:10.2f}" for v in vals) + f" | {mean_v:8.2f} | {gap:6.1f}%", flush=True)

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
