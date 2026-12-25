#!/usr/bin/env python3
"""Trace-driven two-tier MoE cache + prefetch simulator for NemoChonk Nano 95B-A7B.

Models:
  - GPU tier: capacity `gpu_cap` (default 1725 slots, projlive baseline)
  - Host tier: capacity `host_cap` (default 3357 slots, 10752 MiB pinned RAM)
  - Expert payload: 3,342,336 B (3.342 MB)
  - Measured NVMe random read bandwidth: 1.66 GB/s (~2.01 ms/expert)
  - Measured PCIe pinned H2D/D2H bandwidth: 10.5 GB/s (~0.32 ms/expert)
  - GPU compute per MoE layer: ~1.1 ms/layer (~30.8 ms/token total)
  - Finite io_uring queue depth: 32 projections (16 experts) in flight

Compares eviction & prefetch policies:
  - lru: two-tier LRU
  - n09_classlru: ClassLRU (CRF half-life 128) + shadow/pressure host tier
  - lfu: decayed-LFU (CRF)
  - belady: exact optimal future-distance eviction (theoretical lower bound)
  - perfect_pf: N09 policy + perfect prefetch h layers ahead (deadline model)
  - pred_pf: N09 policy + external predicted top-k logits (cache-aware filtering)
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from export_trace import load_nct1

EXPERT_BYTES = 3342336
NL, NE, K = 28, 512, 10
SSD_BYTES_PER_MS = 1.66e6       # 1.66 GB/s measured uring_odirect random
PCIE_BYTES_PER_MS = 10.5e6      # ~10.5 GB/s bidirectional pinned estimate
GPU_MS_PER_LAYER = 1.15         # ~32 ms/tok GPU execution (between 27-40 ms)
EXPERT_SSD_MS = EXPERT_BYTES / SSD_BYTES_PER_MS   # ~2.01 ms
EXPERT_PCIE_MS = EXPERT_BYTES / PCIE_BYTES_PER_MS # ~0.32 ms


def load_sequence(path: Path, decode_only: bool = True):
    meta, arr = load_nct1(path)
    rows = arr.reshape(-1, NL)
    if decode_only:
        mask = rows[:, 0]["phase"] == 0
        if mask.any():
            rows = rows[mask]
    ids = rows["ids"].astype(np.int32)  # [T, 28, 10]
    return meta, ids


def next_use_distances(ids: np.ndarray) -> np.ndarray:
    """For each (t, l, k) return flat step index of next use of (l, e), or INF."""
    T = ids.shape[0]
    total = T * NL
    inf = total + 1
    nxt = np.full((T, NL, K), inf, dtype=np.int32)
    last = {}
    for t in range(T - 1, -1, -1):
        for l in range(NL - 1, -1, -1):
            step = t * NL + l
            for k in range(K):
                key = (l, int(ids[t, l, k]))
                nxt[t, l, k] = last.get(key, inf)
                last[key] = step
    return nxt


def sim_lru(ids: np.ndarray, gpu_cap: int = 1725, host_cap: int = 3357,
            prefetch_ids: np.ndarray | None = None, horizon: int = 1,
            io_budget_per_layer: int = 4, only_nonres: bool = True):
    T = ids.shape[0]
    gpu = OrderedDict()
    host = OrderedDict()
    gpu_hits = host_hits = ssd_misses = 0
    wasted_ssd = useful_pf = late_pf = ontime_pf = 0
    h2d_cnt = d2h_cnt = 0
    exposed_ms = 0.0
    ssd_free_t = 0.0
    gpu_t = 0.0

    # Track in-flight prefetch arrival times: key -> ready_ms
    inflight: dict[tuple[int, int], float] = {}
    pf_submitted = 0
    pf_bytes = 0

    for t in range(T):
        for l in range(NL):
            step_start = gpu_t
            # 1) Issue prefetch for target (t, l + horizon) if provided
            if prefetch_ids is not None and horizon > 0:
                tl = l + horizon
                tt = t + tl // NL
                tl = tl % NL
                if tt < T:
                    cands = prefetch_ids[tt, tl]
                    issued = 0
                    for e in cands:
                        if issued >= io_budget_per_layer:
                            break
                        key = (tl, int(e))
                        if key in gpu and only_nonres:
                            continue
                        if key in inflight:
                            continue
                        if key in host:
                            # Already in host RAM — only H2D cost, no SSD waste
                            ready = max(step_start, ssd_free_t) + EXPERT_PCIE_MS
                            inflight[key] = ready
                            issued += 1
                            pf_submitted += 1
                        else:
                            start_io = max(step_start, ssd_free_t)
                            ssd_free_t = start_io + EXPERT_SSD_MS
                            inflight[key] = ssd_free_t + EXPERT_PCIE_MS
                            issued += 1
                            pf_submitted += 1
                            pf_bytes += EXPERT_BYTES

            # 2) Demand phase for (t, l)
            dem = ids[t, l]
            dem_set = set((l, int(e)) for e in dem)
            layer_ssd_wait = 0.0
            layer_h2d = 0
            for e in dem:
                key = (l, int(e))
                if key in gpu:
                    gpu.move_to_end(key)
                    gpu_hits += 1
                    if key in inflight:
                        del inflight[key]
                    continue
                if key in inflight:
                    ready = inflight.pop(key)
                    useful_pf += 1
                    if ready <= step_start + GPU_MS_PER_LAYER:
                        ontime_pf += 1
                    else:
                        late_pf += 1
                        layer_ssd_wait = max(layer_ssd_wait, ready - (step_start + GPU_MS_PER_LAYER))
                    if key in host:
                        host_hits += 1
                        del host[key]
                    else:
                        ssd_misses += 1
                    h2d_cnt += 1
                    layer_h2d += 1
                elif key in host:
                    host_hits += 1
                    del host[key]
                    h2d_cnt += 1
                    layer_h2d += 1
                else:
                    ssd_misses += 1
                    h2d_cnt += 1
                    layer_h2d += 1
                    start_io = max(step_start, ssd_free_t)
                    ssd_free_t = start_io + EXPERT_SSD_MS
                    ready = ssd_free_t + EXPERT_PCIE_MS
                    layer_ssd_wait = max(layer_ssd_wait, ready - (step_start + GPU_MS_PER_LAYER))

                # Evict from GPU if full (avoid evicting current demand)
                while len(gpu) >= gpu_cap:
                    evk, _ = next(iter(gpu.items()))
                    if evk in dem_set:
                        gpu.move_to_end(evk)
                        continue
                    del gpu[evk]
                    if host_cap > 0:
                        d2h_cnt += 1
                        host[evk] = 1
                        host.move_to_end(evk)
                        while len(host) > host_cap:
                            host.popitem(last=False)
                    break
                gpu[key] = 1
                gpu.move_to_end(key)

            # 3) Any leftover inflight prefetches for (t, l) were wasted!
            stale = [k for k in inflight if k[0] == l and k not in dem_set]
            for k in stale:
                del inflight[k]
                if k not in host:
                    wasted_ssd += 1

            # Layer finishes after compute + exposed I/O wait
            layer_pcie_wait = max(0.0, layer_h2d * EXPERT_PCIE_MS - GPU_MS_PER_LAYER)
            layer_wait = max(layer_ssd_wait, layer_pcie_wait)
            exposed_ms += layer_wait
            gpu_t = step_start + GPU_MS_PER_LAYER + layer_wait

    total_dem = T * NL * K
    phys_experts = ssd_misses + wasted_ssd
    return {
        "tokens": T,
        "gpu_hit_pct": round(100.0 * gpu_hits / total_dem, 2),
        "host_hit_pct": round(100.0 * host_hits / total_dem, 2),
        "ssd_miss_pct": round(100.0 * ssd_misses / total_dem, 2),
        "ssd_mb_per_tok": round(phys_experts * EXPERT_BYTES / T / 1e6, 2),
        "demand_ssd_mb_tok": round(ssd_misses * EXPERT_BYTES / T / 1e6, 2),
        "wasted_ssd_mb_tok": round(wasted_ssd * EXPERT_BYTES / T / 1e6, 2),
        "h2d_mb_tok": round(h2d_cnt * EXPERT_BYTES / T / 1e6, 2),
        "d2h_mb_tok": round(d2h_cnt * EXPERT_BYTES / T / 1e6, 2),
        "exposed_ms_tok": round(exposed_ms / T, 2),
        "est_tok_s": round(1000.0 / (GPU_MS_PER_LAYER * NL + exposed_ms / T), 2),
        "useful_pf": useful_pf,
        "ontime_rate": round(ontime_pf / max(useful_pf, 1), 3),
        "pf_precision": round(useful_pf / max(useful_pf + wasted_ssd, 1), 3),
    }


def sim_classlru(ids: np.ndarray, gpu_cap: int = 1725, host_cap: int = 3357,
                 half_life: float = 128.0, use_shadow: bool = True,
                 prefetch_ids: np.ndarray | None = None, horizon: int = 1,
                 io_budget_per_layer: int = 4):
    """Models N09 ClassLRU GPU + shadow/age-evict host tier."""
    T = ids.shape[0]
    decay = 2.0 ** (-1.0 / half_life)
    crf = np.zeros((NL, NE), dtype=np.float32)
    last_use = np.full((NL, NE), -1, dtype=np.int32)
    gpu_set: set[tuple[int, int]] = set()
    host_dict: dict[tuple[int, int], bool] = {}  # value = is_shadow
    gpu_hits = host_hits = ssd_misses = wasted_ssd = 0
    useful_pf = ontime_pf = 0
    h2d_cnt = d2h_cnt = 0
    exposed_ms = ssd_free_t = gpu_t = 0.0
    inflight: dict[tuple[int, int], float] = {}
    shadow_limit = min(gpu_cap // 3, host_cap // 8) if use_shadow else 0
    shadow_count = 0

    def eff_score(key, cur_t):
        l, e = key
        age = max(1, cur_t - last_use[l, e])
        c = max(1.0, float(crf[l, e]) * (decay ** max(0, cur_t - last_use[l, e])))
        return age / (c ** 0.5)

    for t in range(T):
        for l in range(NL):
            step_start = gpu_t
            if prefetch_ids is not None and horizon > 0:
                tl = l + horizon
                tt = t + tl // NL
                tl = tl % NL
                if tt < T:
                    issued = 0
                    for e in prefetch_ids[tt, tl]:
                        if issued >= io_budget_per_layer:
                            break
                        key = (tl, int(e))
                        if key in gpu_set or key in inflight:
                            continue
                        if key in host_dict:
                            inflight[key] = max(step_start, ssd_free_t) + EXPERT_PCIE_MS
                        else:
                            s = max(step_start, ssd_free_t)
                            ssd_free_t = s + EXPERT_SSD_MS
                            inflight[key] = ssd_free_t + EXPERT_PCIE_MS
                        issued += 1

            dem = [int(e) for e in ids[t, l]]
            dem_set = set((l, e) for e in dem)
            for e in dem:
                lu = last_use[l, e]
                if lu >= 0:
                    crf[l, e] = crf[l, e] * (decay ** (t - lu)) + 1.0
                else:
                    crf[l, e] = 1.0
                last_use[l, e] = t

            layer_ssd_wait = 0.0
            layer_h2d = 0
            for e in dem:
                key = (l, e)
                if key in gpu_set:
                    gpu_hits += 1
                    inflight.pop(key, None)
                    continue
                if key in inflight:
                    ready = inflight.pop(key)
                    useful_pf += 1
                    if ready <= step_start + GPU_MS_PER_LAYER:
                        ontime_pf += 1
                    else:
                        layer_ssd_wait = max(layer_ssd_wait, ready - (step_start + GPU_MS_PER_LAYER))
                    if key in host_dict:
                        host_hits += 1
                        if use_shadow:
                            if not host_dict[key]:
                                host_dict[key] = True
                                shadow_count += 1
                        else:
                            del host_dict[key]
                    else:
                        ssd_misses += 1
                elif key in host_dict:
                    host_hits += 1
                    if use_shadow:
                        if not host_dict[key]:
                            host_dict[key] = True
                            shadow_count += 1
                    else:
                        del host_dict[key]
                else:
                    ssd_misses += 1
                    s = max(step_start, ssd_free_t)
                    ssd_free_t = s + EXPERT_SSD_MS
                    ready = ssd_free_t + EXPERT_PCIE_MS
                    layer_ssd_wait = max(layer_ssd_wait, ready - (step_start + GPU_MS_PER_LAYER))

                h2d_cnt += 1
                layer_h2d += 1
                if len(gpu_set) >= gpu_cap:
                    # Pick highest age / sqrt(crf) non-demanded GPU victim (64-sample fast match to real pager)
                    best_k = None
                    best_s = -1.0
                    if not hasattr(sim_classlru, "_rng"):
                        sim_classlru._rng = np.random.default_rng(0)
                    gpu_list = list(gpu_set)
                    cand_idx = sim_classlru._rng.integers(0, len(gpu_list), size=min(64, len(gpu_list)))
                    for ci in cand_idx:
                        k = gpu_list[ci]
                        if k in dem_set:
                            continue
                        age = t - last_use[k[0], k[1]] + 1
                        sc = age / (max(1.0, crf[k[0], k[1]] * (decay ** (t - last_use[k[0], k[1]]))) ** 0.5)
                        if sc > best_s:
                            best_s = sc
                            best_k = k
                    if best_k is None:
                        for k in gpu_list:
                            if k not in dem_set:
                                best_k = k
                                break
                    gpu_set.remove(best_k)
                    if best_k in host_dict:
                        if host_dict[best_k]:
                            host_dict[best_k] = False
                            shadow_count -= 1
                    else:
                        d2h_cnt += 1
                        if len(host_dict) >= host_cap:
                            if shadow_count > shadow_limit // 2:
                                for hk, is_sh in list(host_dict.items()):
                                    if is_sh:
                                        del host_dict[hk]
                                        shadow_count -= 1
                                        break
                            else:
                                hkeys = list(host_dict.keys())
                                hcand = sim_classlru._rng.integers(0, len(hkeys), size=min(64, len(hkeys)))
                                oldest_k = None
                                oldest_s = -1.0
                                for hi in hcand:
                                    hk = hkeys[hi]
                                    if host_dict[hk]:
                                        continue
                                    sc = (t - last_use[hk[0], hk[1]] + 1) / (max(1.0, crf[hk[0], hk[1]]) ** 0.5)
                                    if sc > oldest_s:
                                        oldest_s = sc
                                        oldest_k = hk
                                if oldest_k is not None:
                                    del host_dict[oldest_k]
                        host_dict[best_k] = False
                gpu_set.add(key)

            stale = [k for k in inflight if k[0] == l and k not in dem_set]
            for k in stale:
                del inflight[k]
                if k not in host_dict:
                    wasted_ssd += 1

            layer_pcie_wait = max(0.0, layer_h2d * EXPERT_PCIE_MS - GPU_MS_PER_LAYER)
            layer_wait = max(layer_ssd_wait, layer_pcie_wait)
            exposed_ms += layer_wait
            gpu_t = step_start + GPU_MS_PER_LAYER + layer_wait

    total_dem = T * NL * K
    phys_experts = ssd_misses + wasted_ssd
    return {
        "tokens": T,
        "gpu_hit_pct": round(100.0 * gpu_hits / total_dem, 2),
        "host_hit_pct": round(100.0 * host_hits / total_dem, 2),
        "ssd_miss_pct": round(100.0 * ssd_misses / total_dem, 2),
        "ssd_mb_per_tok": round(phys_experts * EXPERT_BYTES / T / 1e6, 2),
        "demand_ssd_mb_tok": round(ssd_misses * EXPERT_BYTES / T / 1e6, 2),
        "wasted_ssd_mb_tok": round(wasted_ssd * EXPERT_BYTES / T / 1e6, 2),
        "h2d_mb_tok": round(h2d_cnt * EXPERT_BYTES / T / 1e6, 2),
        "d2h_mb_tok": round(d2h_cnt * EXPERT_BYTES / T / 1e6, 2),
        "exposed_ms_tok": round(exposed_ms / T, 2),
        "est_tok_s": round(1000.0 / (GPU_MS_PER_LAYER * NL + exposed_ms / T), 2),
        "useful_pf": useful_pf,
        "ontime_rate": round(ontime_pf / max(useful_pf, 1), 3),
        "pf_precision": round(useful_pf / max(useful_pf + wasted_ssd, 1), 3),
    }


def sim_belady(ids: np.ndarray, gpu_cap: int = 1725, host_cap: int = 3357):
    """Exact Belady optimal eviction for GPU tier AND combined GPU+Host tier."""
    T = ids.shape[0]
    nxt = next_use_distances(ids)
    # GPU-only Belady
    gpu_heap = []
    gpu_dist = {}
    # Combined (GPU + Host) Belady
    tot_cap = gpu_cap + host_cap
    tot_heap = []
    tot_dist = {}

    gpu_hits = ssd_misses = 0
    for t in range(T):
        for l in range(NL):
            step = t * NL + l
            dem = [(l, int(ids[t, l, k]), int(nxt[t, l, k])) for k in range(K)]
            dem_keys = {k for (_, e, _) in dem for k in [(l, e)]}
            for k in range(K):
                key = (l, int(ids[t, l, k]))
                d = int(nxt[t, l, k])
                # GPU tier
                if key in gpu_dist:
                    gpu_hits += 1
                    gpu_dist[key] = d
                    heapq.heappush(gpu_heap, (-d, key))
                else:
                    if len(gpu_dist) >= gpu_cap:
                        skipped = []
                        while gpu_heap:
                            negd, ek = heapq.heappop(gpu_heap)
                            if gpu_dist.get(ek) != -negd:
                                continue
                            if ek in dem_keys:
                                skipped.append((negd, ek))
                                continue
                            del gpu_dist[ek]
                            break
                        for item in skipped:
                            heapq.heappush(gpu_heap, item)
                    gpu_dist[key] = d
                    heapq.heappush(gpu_heap, (-d, key))
                # Combined tier (determines true minimum SSD reads!)
                if key in tot_dist:
                    tot_dist[key] = d
                    heapq.heappush(tot_heap, (-d, key))
                else:
                    ssd_misses += 1
                    if len(tot_dist) >= tot_cap:
                        skipped = []
                        while tot_heap:
                            negd, ek = heapq.heappop(tot_heap)
                            if tot_dist.get(ek) != -negd:
                                continue
                            if ek in dem_keys:
                                skipped.append((negd, ek))
                                continue
                            del tot_dist[ek]
                            break
                        for item in skipped:
                            heapq.heappush(tot_heap, item)
                    tot_dist[key] = d
                    heapq.heappush(tot_heap, (-d, key))

    total_dem = T * NL * K
    host_hits = total_dem - gpu_hits - ssd_misses
    return {
        "tokens": T,
        "gpu_hit_pct": round(100.0 * gpu_hits / total_dem, 2),
        "host_hit_pct": round(100.0 * host_hits / total_dem, 2),
        "ssd_miss_pct": round(100.0 * ssd_misses / total_dem, 2),
        "ssd_mb_per_tok": round(ssd_misses * EXPERT_BYTES / T / 1e6, 2),
        "h2d_mb_tok": round((total_dem - gpu_hits) * EXPERT_BYTES / T / 1e6, 2),
        "est_tok_s_ssd_roofline": round(1000.0 / max(GPU_MS_PER_LAYER * NL, ssd_misses * EXPERT_SSD_MS / T), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+", type=Path)
    ap.add_argument("--gpu-cap", type=int, default=1725)
    ap.add_argument("--host-cap", type=int, default=3357)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    all_res = {}
    for p in args.traces:
        meta, ids = load_sequence(p.expanduser())
        print(f"=== {p.name} (T={ids.shape[0]} decode tokens, GPU={args.gpu_cap}, HOST={args.host_cap}) ===")
        res = {}
        res["lru"] = sim_lru(ids, args.gpu_cap, args.host_cap)
        res["n09_classlru"] = sim_classlru(ids, args.gpu_cap, args.host_cap, use_shadow=True)
        res["prev_tok_pf_h1"] = sim_lru(ids, args.gpu_cap, args.host_cap,
                                        prefetch_ids=np.concatenate([ids[:1], ids[:-1]], axis=0), horizon=1, io_budget_per_layer=2)
        res["perfect_pf_h1"] = sim_lru(ids, args.gpu_cap, args.host_cap, prefetch_ids=ids, horizon=1, io_budget_per_layer=10)
        res["perfect_pf_h4"] = sim_lru(ids, args.gpu_cap, args.host_cap, prefetch_ids=ids, horizon=4, io_budget_per_layer=10)
        res["perfect_pf_h14"] = sim_lru(ids, args.gpu_cap, args.host_cap, prefetch_ids=ids, horizon=14, io_budget_per_layer=10)
        res["belady_opt"] = sim_belady(ids, args.gpu_cap, args.host_cap)
        for k, v in res.items():
            print(f"  {k:16s} -> {json.dumps(v)}")
        all_res[p.name] = res

    if args.out:
        args.out.write_text(json.dumps(all_res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
