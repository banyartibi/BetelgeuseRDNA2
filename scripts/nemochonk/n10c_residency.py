#!/usr/bin/env python3
"""N10-C P0: Predictive residency & eviction tournament across NemoChonk traces.

Uses exact live capacities from bel-server (GPU=1725, Host=3341, Combined=5066)
and replays BOTH prefill (nt>1) and decode (nt==1) faithfully, reporting decode-only
SSD MB/tok, GPU hit%, Host hit%, H2D/D2H, and % of Belady gap closed.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from n08_replay import requests, slot_requests

EXPERT_BYTES = 3342336
NL, NE, K = 28, 512, 10
N_EXPERTS = NL * NE


def load_trace_reqs(path: Path, need_scores: bool = False):
    """Returns list of (prompt_keys, decode_keys, decode_scores_or_None, decode_ranks_or_None)."""
    p = Path(path).expanduser()
    out = []
    if p.suffix == ".mct":
        for pr, de in slot_requests(p):
            out.append((np.asarray(pr, np.int32), np.asarray(de, np.int32), None, None))
        return out
    for _, g in requests(p):
        pp = g[g[:, 0]["phase"] == 1]
        de = g[g[:, 0]["phase"] == 0]
        if len(de) == 0:
            continue
        offsets = np.arange(NL, dtype=np.int32)[None, :, None] * NE
        pm = (pp["ids"].astype(np.int32) + offsets).ravel() if len(pp) else np.empty(0, np.int32)
        dm = (de["ids"].astype(np.int32) + offsets).ravel()
        ds = None
        dr = None
        if need_scores and "scores" in de.dtype.names:
            sc = de["scores"].astype(np.float32)
            # Sort ranks per (t, l) by descending score if needed
            ds = sc.ravel()
            ranks = np.argsort(-sc, axis=-1)
            inv = np.empty_like(ranks)
            idx_t, idx_l = np.indices((ranks.shape[0], ranks.shape[1]))
            inv[idx_t[:, :, None], idx_l[:, :, None], ranks] = np.arange(K, dtype=np.int32)[None, None, :]
            dr = inv.astype(np.int32).ravel()
        out.append((pm, dm, ds, dr))
    return out


def sim_belady_combined(reqs, cap: int = 5066, include_pp: bool = True):
    """Exact Belady MIN with bypass on combined capacity (GPU+Host) over full sequence."""
    # Concatenate requests with decode mask
    all_keys = []
    is_dec = []
    for pr, de, _, _ in reqs:
        if include_pp and len(pr):
            all_keys.append(pr)
            is_dec.append(np.zeros(len(pr), dtype=bool))
        all_keys.append(de)
        is_dec.append(np.ones(len(de), dtype=bool))
    keys = np.concatenate(all_keys)
    dec_mask = np.concatenate(is_dec)
    n = len(keys)
    INF = n + 1
    nxt = np.empty(n, dtype=np.int32)
    last = np.full(N_EXPERTS, INF, dtype=np.int32)
    for i in range(n - 1, -1, -1):
        k = int(keys[i])
        nxt[i] = last[k]
        last[k] = i
    res = {}
    heap = []
    misses = 0
    dec_tok = int(dec_mask.sum()) // (NL * K)
    layer_miss = np.zeros(NL, dtype=np.int64)
    for i in range(n):
        k = int(keys[i])
        nd = int(nxt[i])
        if k not in res:
            if dec_mask[i]:
                misses += 1
                layer_miss[k // NE] += 1
        res[k] = nd
        heapq.heappush(heap, (-nd, k))
        if len(res) > cap:
            while heap:
                negd, ek = heapq.heappop(heap)
                if res.get(ek) == -negd:
                    del res[ek]
                    break
        if len(heap) > 4 * cap:
            heap = [(-v, kk) for kk, v in res.items()]
            heapq.heapify(heap)
    return {
        "ssd_mb_tok": round(misses * EXPERT_BYTES / max(dec_tok, 1) / 1e6, 2),
        "misses": int(misses),
        "tokens": dec_tok,
        "first6_miss_pct": round(100.0 * layer_miss[:6].sum() / max(misses, 1), 1),
    }


def sim_combined_lru(reqs, cap: int = 5066, include_pp: bool = True):
    od = OrderedDict()
    misses = 0
    dec_steps = 0
    for pr, de, _, _ in reqs:
        if include_pp:
            for k in pr.tolist():
                if k in od:
                    od.move_to_end(k)
                else:
                    if len(od) >= cap:
                        od.popitem(last=False)
                    od[k] = None
        for k in de.tolist():
            dec_steps += 1
            if k in od:
                od.move_to_end(k)
            else:
                misses += 1
                if len(od) >= cap:
                    od.popitem(last=False)
                od[k] = None
    t = dec_steps // (NL * K)
    return {"ssd_mb_tok": round(misses * EXPERT_BYTES / max(t, 1) / 1e6, 2), "misses": misses, "tokens": t}


def sim_slru(reqs, cap: int = 5066, prot_frac: float = 0.7, include_pp: bool = True):
    prot_cap = int(cap * prot_frac)
    prob_cap = cap - prot_cap
    prob = OrderedDict()
    prot = OrderedDict()
    misses = 0
    dec_steps = 0

    def access(k, is_dec):
        nonlocal misses
        if k in prot:
            prot.move_to_end(k)
            return
        if k in prob:
            del prob[k]
            prot[k] = None
            if len(prot) > prot_cap:
                dk, _ = prot.popitem(last=False)
                prob[dk] = None
                if len(prob) > prob_cap:
                    prob.popitem(last=False)
            return
        if is_dec:
            misses += 1
        prob[k] = None
        if len(prob) > prob_cap:
            prob.popitem(last=False)

    for pr, de, _, _ in reqs:
        if include_pp:
            for k in pr.tolist():
                access(k, False)
        for k in de.tolist():
            dec_steps += 1
            access(k, True)
    t = dec_steps // (NL * K)
    return {"ssd_mb_tok": round(misses * EXPERT_BYTES / max(t, 1) / 1e6, 2), "misses": misses, "tokens": t}


def sim_s3fifo(reqs, cap: int = 5066, small_frac: float = 0.1, freq_cap: int = 3, include_pp: bool = True):
    small_cap = max(1, int(cap * small_frac))
    main_cap = cap - small_cap
    ghost_cap = main_cap
    small = deque()
    main = deque()
    ghost = OrderedDict()
    in_small = {}
    in_main = {}
    misses = 0
    dec_steps = 0

    def evict_main():
        while main:
            tk = main.popleft()
            f = in_main[tk]
            if f > 0:
                in_main[tk] = f - 1
                main.append(tk)
            else:
                del in_main[tk]
                return

    def evict_small():
        while small:
            tk = small.popleft()
            f = in_small.pop(tk)
            if f > 0:
                if len(in_main) >= main_cap:
                    evict_main()
                in_main[tk] = 0
                main.append(tk)
                if len(in_small) + len(in_main) < cap:
                    return
            else:
                ghost[tk] = None
                if len(ghost) > ghost_cap:
                    ghost.popitem(last=False)
                return

    def access(k, is_dec):
        nonlocal misses
        if k in in_main:
            if in_main[k] < freq_cap:
                in_main[k] += 1
            return
        if k in in_small:
            if in_small[k] < freq_cap:
                in_small[k] += 1
            return
        if is_dec:
            misses += 1
        if k in ghost:
            del ghost[k]
            if len(in_main) >= main_cap:
                evict_main()
            in_main[k] = 0
            main.append(k)
        else:
            if len(in_small) >= small_cap or len(in_small) + len(in_main) >= cap:
                if small:
                    evict_small()
                elif main:
                    evict_main()
            in_small[k] = 0
            small.append(k)

    for pr, de, _, _ in reqs:
        if include_pp:
            for k in pr.tolist():
                access(k, False)
        for k in de.tolist():
            dec_steps += 1
            access(k, True)
    t = dec_steps // (NL * K)
    return {"ssd_mb_tok": round(misses * EXPERT_BYTES / max(t, 1) / 1e6, 2), "misses": misses, "tokens": t}


def sim_arc(reqs, cap: int = 5066, include_pp: bool = True):
    t1, t2, b1, b2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
    p = 0.0
    misses = 0
    dec_steps = 0

    def replace(k):
        if t1 and ((len(t1) > p) or (k in b2 and len(t1) == int(p))):
            old, _ = t1.popitem(last=False)
            b1[old] = None
        else:
            old, _ = t2.popitem(last=False)
            b2[old] = None

    def access(k, is_dec):
        nonlocal p, misses
        if k in t1:
            del t1[k]
            t2[k] = None
            return
        if k in t2:
            t2.move_to_end(k)
            return
        if is_dec:
            misses += 1
        if k in b1:
            delta = 1.0 if len(b1) >= len(b2) else len(b2) / max(len(b1), 1)
            p = min(float(cap), p + delta)
            replace(k)
            del b1[k]
            t2[k] = None
        elif k in b2:
            delta = 1.0 if len(b2) >= len(b1) else len(b1) / max(len(b2), 1)
            p = max(0.0, p - delta)
            replace(k)
            del b2[k]
            t2[k] = None
        else:
            if len(t1) + len(b1) == cap:
                if len(t1) < cap:
                    b1.popitem(last=False)
                    replace(k)
                else:
                    t1.popitem(last=False)
            elif len(t1) + len(b1) < cap:
                if len(t1) + len(t2) + len(b1) + len(b2) >= cap:
                    if len(t1) + len(t2) + len(b1) + len(b2) == 2 * cap:
                        b2.popitem(last=False)
                    replace(k)
            t1[k] = None

    for pr, de, _, _ in reqs:
        if include_pp:
            for k in pr.tolist():
                access(k, False)
        for k in de.tolist():
            dec_steps += 1
            access(k, True)
    t = dec_steps // (NL * K)
    return {"ssd_mb_tok": round(misses * EXPERT_BYTES / max(t, 1) / 1e6, 2), "misses": misses, "tokens": t}


def sim_crf_combined(reqs, cap: int = 5066, half_life: float = 128.0,
                     alpha: float = 1.0, crf_cap: float = 1e9,
                     bypass: bool = False, include_pp: bool = True,
                     layer_weight: np.ndarray | None = None,
                     prior: np.ndarray | None = None, prior_strength: float = 0.0,
                     pp_weight: float = 1.0, rank_bonus: float = 0.0,
                     reuse_dist_blend: float = 0.0,
                     log_bonus: float = 0.0):
    """Exact priority-queue CRF eviction on combined cap (supports bypass, priors, layer weights, reuse-dist)."""
    decay = 2.0 ** (-1.0 / (half_life * NL * K))
    # Track per-key state
    crf = [0.0] * N_EXPERTS
    last_use = [-1] * N_EXPERTS
    rd_ema = [0.0] * N_EXPERTS
    use_cnt = [0] * N_EXPERTS
    resident = {}
    heap = []
    step = 0
    misses = 0
    dec_steps = 0
    layer_occ = np.zeros(NL, dtype=np.float64)
    layer_miss = np.zeros(NL, dtype=np.int64)
    lw = layer_weight.tolist() if layer_weight is not None else [1.0] * NL
    pr_l = prior.tolist() if prior is not None else None

    # Exact G-CRF/GDSF monotone priority key:
    # For age/crf^alpha eviction: minimize (t - last_use) / (crf^alpha)
    # Using log-transform or approximate horizon: score = step + bonus * log2(eff_crf)
    # Note: exact age/crf^alpha is non-linear in heap, so we test both exact sampled and monotone log-bonus!
    inv_rate = 1.0 / (half_life * NL * K)
    b_scale = (log_bonus * NL * K) if log_bonus > 0 else (half_life * NL * K * alpha * 0.72)

    def key_score(k, cur_step, rk=-1, is_pp=False):
        c = crf[k]
        if pr_l is not None and prior_strength > 0:
            c = c + prior_strength * pr_l[k]
        if c < 1e-6:
            c = 1e-6
        s = cur_step + b_scale * math.log2(c + 1.0) * lw[k // NE]
        if rank_bonus > 0 and rk >= 0:
            # rank 0 gets highest bonus, rank 9 lowest
            s += rank_bonus * NL * K * (1.0 - rk / 9.0)
        if reuse_dist_blend > 0 and use_cnt[k] >= 2 and rd_ema[k] > 0:
            # Prefer keys with shorter expected reuse distance
            s += reuse_dist_blend * NL * K * math.log2(1.0 + 100.0 * NL * K / rd_ema[k])
        return s

    for pr, de, ds, dr in reqs:
        if include_pp:
            for k in pr.tolist():
                step += 1
                lu = last_use[k]
                if lu >= 0:
                    d = step - lu
                    crf[k] = min(crf_cap, crf[k] * (2.0 ** (-d * inv_rate)) + pp_weight)
                    rd_ema[k] = 0.5 * rd_ema[k] + 0.5 * d if rd_ema[k] > 0 else float(d)
                else:
                    crf[k] = pp_weight
                last_use[k] = step
                use_cnt[k] += 1
                sc = key_score(k, step, -1, True)
                if k in resident:
                    resident[k] = sc
                    heapq.heappush(heap, (sc, k))
                else:
                    if len(resident) >= cap:
                        while heap:
                            vs, vk = heapq.heappop(heap)
                            if resident.get(vk) == vs:
                                if bypass and sc < vs:
                                    heapq.heappush(heap, (vs, vk))
                                    break
                                del resident[vk]
                                break
                    if len(resident) < cap:
                        resident[k] = sc
                        heapq.heappush(heap, (sc, k))
                if len(heap) > 4 * cap:
                    heap = [(v, kk) for kk, v in resident.items()]
                    heapq.heapify(heap)

        dr_l = dr.tolist() if dr is not None else None
        for idx, k in enumerate(de.tolist()):
            step += 1
            dec_steps += 1
            lu = last_use[k]
            if lu >= 0:
                d = step - lu
                crf[k] = min(crf_cap, crf[k] * (2.0 ** (-d * inv_rate)) + 1.0)
                rd_ema[k] = 0.5 * rd_ema[k] + 0.5 * d if rd_ema[k] > 0 else float(d)
            else:
                crf[k] = 1.0
            last_use[k] = step
            use_cnt[k] += 1
            rk = dr_l[idx] if dr_l is not None else -1
            sc = key_score(k, step, rk, False)
            if k in resident:
                resident[k] = sc
                heapq.heappush(heap, (sc, k))
            else:
                misses += 1
                layer_miss[k // NE] += 1
                if len(resident) >= cap:
                    while heap:
                        vs, vk = heapq.heappop(heap)
                        if resident.get(vk) == vs:
                            if bypass and sc < vs:
                                heapq.heappush(heap, (vs, vk))
                                break
                            del resident[vk]
                            break
                if len(resident) < cap:
                    resident[k] = sc
                    heapq.heappush(heap, (sc, k))
            if len(heap) > 4 * cap:
                heap = [(v, kk) for kk, v in resident.items()]
                heapq.heapify(heap)

    t = dec_steps // (NL * K)
    return {
        "ssd_mb_tok": round(misses * EXPERT_BYTES / max(t, 1) / 1e6, 2),
        "misses": misses,
        "tokens": t,
        "first6_miss_pct": round(100.0 * layer_miss[:6].sum() / max(misses, 1), 1),
    }


def sim_classlru_exact_two_tier(reqs, gpu_cap: int = 1725, host_cap: int = 3341,
                                host_policy: str = "clock", use_shadow: bool = False,
                                half_life: float = 128.0, bypass_host: bool = False,
                                include_pp: bool = True, score_exp: float = 0.5):
    """Models real two-tier GPU (ClassLRU) + Host (clock / score / slru / s3fifo / lru) with exact caps."""
    decay_step = 2.0 ** (-1.0 / (half_life * NL * K))
    crf = [0.0] * N_EXPERTS
    last_use = [-1] * N_EXPERTS
    gpu = {}           # key -> class
    # For clock/score host
    host = OrderedDict()  # key -> is_shadow (or second_chance)
    host_sc = {}          # key -> int (for clock/s3fifo)
    host_prot = OrderedDict()
    host_prob = OrderedDict()
    prot_cap = int(host_cap * 0.7)
    prob_cap = host_cap - prot_cap
    # Fast per-class LRU lists for GPU
    n_class = 8
    gpu_cls = [OrderedDict() for _ in range(n_class)]
    rng = np.random.default_rng(0)
    shadow_limit = min(gpu_cap // 3, host_cap // 8) if use_shadow else 0
    shadow_cnt = 0
    step = 0
    gpu_hits = host_hits = ssd_misses = d2h = h2d = 0
    dec_steps = 0
    layer_miss = np.zeros(NL, dtype=np.int64)
    layer_gh = np.zeros(NL, dtype=np.int64)
    layer_hh = np.zeros(NL, dtype=np.int64)

    def evict_gpu(protected_set):
        best_k = None
        best_s = -1.0
        for c in range(n_class):
            od = gpu_cls[c]
            if not od:
                continue
            cand = None
            for k in od:
                if k not in protected_set:
                    cand = k
                    break
            if cand is None:
                continue
            age = step - last_use[cand]
            sc = age * (2.0 ** (-c))
            if sc > best_s:
                best_s = sc
                best_k = cand
        c_old = gpu.pop(best_k)
        del gpu_cls[c_old][best_k]
        return best_k

    def ev_score(k):
        age = max(1, step - last_use[k])
        c = max(1.0, crf[k])
        if score_exp == 0.5:
            return age / math.sqrt(2.0 * c - 1.0)
        return age / (c ** score_exp)

    def host_insert(victim_k):
        nonlocal shadow_cnt, d2h
        if host_policy == "slru":
            if victim_k in host_prot or victim_k in host_prob:
                return
            d2h += 1
            if len(host_prob) >= prob_cap:
                if prob_cap > 0 and host_prob:
                    host_prob.popitem(last=False)
                elif host_prot:
                    host_prot.popitem(last=False)
            host_prob[victim_k] = None
            return
        if victim_k in host:
            if use_shadow and host[victim_k]:
                host[victim_k] = False
                shadow_cnt -= 1
            return
        d2h += 1
        if len(host) >= host_cap:
            if use_shadow and shadow_cnt > shadow_limit // 2:
                for hk, is_sh in list(host.items()):
                    if is_sh:
                        del host[hk]
                        shadow_cnt -= 1
                        break
            elif host_policy == "lru":
                host.popitem(last=False)
            elif host_policy == "clock":
                # 1-bit second_chance clock
                while True:
                    hk, _ = host.popitem(last=False)
                    if host_sc.get(hk, 0) > 0:
                        host_sc[hk] = 0
                        host[hk] = False
                    else:
                        host_sc.pop(hk, None)
                        break
            elif host_policy == "score":
                # Sample 64 candidates (matches pager.h!)
                hkeys = list(host.keys())
                n_h = len(hkeys)
                best_hk = None
                best_hs = -1.0
                for _ in range(min(64, n_h)):
                    hk = hkeys[int(rng.integers(n_h))]
                    if use_shadow and host[hk]:
                        continue
                    hs = ev_score(hk)
                    if hs > best_hs:
                        best_hs = hs
                        best_hk = hk
                if bypass_host and best_hk is not None and ev_score(victim_k) >= best_hs:
                    d2h -= 1
                    return
                if best_hk is not None:
                    del host[best_hk]
        host[victim_k] = False
        host_sc[victim_k] = 1 if crf[victim_k] >= 1.5 else 0

    def access_batch(batch_keys, is_dec):
        nonlocal step, gpu_hits, host_hits, ssd_misses, h2d, shadow_cnt, dec_steps
        bset = set(batch_keys)
        for k in batch_keys:
            step += 1
            if is_dec:
                dec_steps += 1
            lu = last_use[k]
            if lu >= 0:
                crf[k] = crf[k] * (decay_step ** (step - lu)) + 1.0
            else:
                crf[k] = 1.0
            last_use[k] = step
            cls = min(n_class - 1, max(0, int(math.log2(max(crf[k], 1.0)))))
            if k in gpu:
                c_old = gpu[k]
                if c_old == cls:
                    gpu_cls[cls].move_to_end(k)
                else:
                    del gpu_cls[c_old][k]
                    gpu_cls[cls][k] = None
                    gpu[k] = cls
                if is_dec:
                    gpu_hits += 1
                    layer_gh[k // NE] += 1
                continue
            # Miss on GPU
            in_h = False
            if host_policy == "slru":
                if k in host_prot:
                    del host_prot[k]
                    in_h = True
                elif k in host_prob:
                    del host_prob[k]
                    in_h = True
            else:
                if k in host:
                    in_h = True
                    if use_shadow:
                        if not host[k]:
                            host[k] = True
                            shadow_cnt += 1
                    else:
                        del host[k]
                        host_sc.pop(k, None)
            if in_h:
                if is_dec:
                    host_hits += 1
                    layer_hh[k // NE] += 1
            else:
                if is_dec:
                    ssd_misses += 1
                    layer_miss[k // NE] += 1
            h2d += 1
            if len(gpu) >= gpu_cap:
                vk = evict_gpu(bset)
                host_insert(vk)
            gpu[k] = cls
            gpu_cls[cls][k] = None

    for pr, de, _, _ in reqs:
        if include_pp and len(pr):
            # Prefill processed in chunks of 280 (unique per layer)
            for i in range(0, len(pr), 280):
                access_batch(pr[i:i + 280].tolist(), False)
        for i in range(0, len(de), K):
            access_batch(de[i:i + K].tolist(), True)

    t = dec_steps // (NL * K)
    return {
        "gpu_hit_pct": round(100.0 * gpu_hits / max(dec_steps, 1), 2),
        "host_hit_pct": round(100.0 * host_hits / max(dec_steps, 1), 2),
        "ssd_mb_tok": round(ssd_misses * EXPERT_BYTES / max(t, 1) / 1e6, 2),
        "h2d_mb_tok": round(h2d * EXPERT_BYTES / max(t, 1) / 1e6, 2),
        "d2h_mb_tok": round(d2h * EXPERT_BYTES / max(t, 1) / 1e6, 2),
        "first6_miss_pct": round(100.0 * layer_miss[:6].sum() / max(ssd_misses, 1), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-cap", type=int, default=1725)
    ap.add_argument("--host-cap", type=int, default=3341)
    ap.add_argument("--out", type=Path, default=Path.home() / "bench/n10c/p0_tournament.json")
    args = ap.parse_args()
    cap = args.gpu_cap + args.host_cap
    args.out.parent.mkdir(parents=True, exist_ok=True)

    suites = {
        "projlive": load_trace_reqs(Path.home() / "bench/n09b/projlive.mct"),
        "ordinary": load_trace_reqs(Path.home() / "bench/n09b/ordinary.nct1", need_scores=True),
        "hold": load_trace_reqs(Path.home() / "bench/n09b/hold.nct1", need_scores=True),
    }
    # Load full19 test3 (non-repetitive: te_reason, te_code, te_prose) using manifest
    f19_man = json.loads((Path.home() / "bench/n10b/data/full19.manifest.json").read_text())
    f19_all = load_trace_reqs(Path.home() / "bench/n10b/data/full19.nct1", need_scores=True)
    # Match sessions to requests
    tr_reqs, te3_reqs = [], []
    for s, r in zip(f19_man["sessions"], f19_all):
        if s["split"] == "train":
            tr_reqs.append(r)
        elif s["split"] == "test" and s["name"] != "te_agent":
            te3_reqs.append(r)
    suites["full19_te3"] = te3_reqs

    # Build persistent prior from full19 train split (strictly disjoint from all test suites!)
    tr_cnt = np.zeros(N_EXPERTS, dtype=np.float64)
    tr_tot = 0
    for pr, de, _, _ in tr_reqs:
        for k in de.tolist():
            tr_cnt[k] += 1
        tr_tot += len(de) // (NL * K)
    prior_prob = tr_cnt / max(tr_tot, 1)  # expected uses per token

    # Compute Belady-inspired static layer weight (favoring layers with high reuse per miss?)
    # Test both early-heavy and early-light layer weights
    lw_early_up = np.array([1.5 if l < 6 else 1.0 for l in range(NL)], dtype=np.float64)
    lw_early_dn = np.array([0.7 if l < 6 else 1.0 for l in range(NL)], dtype=np.float64)
    lw_early_up2 = np.array([2.0 if l < 6 else 1.0 for l in range(NL)], dtype=np.float64)

    policies = [
        ("belady_opt", lambda r: sim_belady_combined(r, cap)),
        ("lru_comb", lambda r: sim_combined_lru(r, cap)),
        ("n09_shadow", lambda r: sim_classlru_exact_two_tier(r, args.gpu_cap, args.host_cap, "score", use_shadow=True, bypass_host=True)),
        ("nosh_clock", lambda r: sim_classlru_exact_two_tier(r, args.gpu_cap, args.host_cap, "clock", use_shadow=False)),
        ("nosh_score_nobyp", lambda r: sim_classlru_exact_two_tier(r, args.gpu_cap, args.host_cap, "score", use_shadow=False, bypass_host=False)),
        ("nosh_score_byp", lambda r: sim_classlru_exact_two_tier(r, args.gpu_cap, args.host_cap, "score", use_shadow=False, bypass_host=True)),
        ("nosh_slru70", lambda r: sim_classlru_exact_two_tier(r, args.gpu_cap, args.host_cap, "slru", use_shadow=False)),
        ("nosh_lru_host", lambda r: sim_classlru_exact_two_tier(r, args.gpu_cap, args.host_cap, "lru", use_shadow=False)),
        ("slru_50", lambda r: sim_slru(r, cap, 0.5)),
        ("slru_70", lambda r: sim_slru(r, cap, 0.7)),
        ("slru_80", lambda r: sim_slru(r, cap, 0.8)),
        ("s3fifo_05", lambda r: sim_s3fifo(r, cap, 0.05)),
        ("s3fifo_10", lambda r: sim_s3fifo(r, cap, 0.10)),
        ("s3fifo_20", lambda r: sim_s3fifo(r, cap, 0.20)),
        ("arc", lambda r: sim_arc(r, cap)),
        ("crf_hl64_b24", lambda r: sim_crf_combined(r, cap, half_life=64, log_bonus=24)),
        ("crf_hl128_b48", lambda r: sim_crf_combined(r, cap, half_life=128, log_bonus=48)),
        ("crf_hl128_b80", lambda r: sim_crf_combined(r, cap, half_life=128, log_bonus=80)),
        ("crf_hl256_b120", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=120)),
        ("crf_hl512_b200", lambda r: sim_crf_combined(r, cap, half_life=512, log_bonus=200)),
        ("crf_byp_hl128_b80", lambda r: sim_crf_combined(r, cap, half_life=128, log_bonus=80, bypass=True)),
        ("crf_byp_hl256_b120", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=120, bypass=True)),
        ("crf_byp_hl256_b200", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=200, bypass=True)),
        ("crf_byp_prior16", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=160, bypass=True, prior=prior_prob, prior_strength=16)),
        ("crf_byp_prior64", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=160, bypass=True, prior=prior_prob, prior_strength=64)),
        ("crf_byp_lw_e1.5", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=160, bypass=True, layer_weight=lw_early_up)),
        ("crf_byp_lw_e2.0", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=160, bypass=True, layer_weight=lw_early_up2)),
        ("crf_byp_lw_e0.7", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=160, bypass=True, layer_weight=lw_early_dn)),
        ("crf_byp_rdema", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=160, bypass=True, reuse_dist_blend=40)),
        ("crf_byp_rank", lambda r: sim_crf_combined(r, cap, half_life=256, log_bonus=160, bypass=True, rank_bonus=30)),
    ]

    results = {}
    hdr = f"{'Policy':20s} | " + " | ".join(f"{s:>10s}" for s in suites) + " | {'Mean':>8s} | {'GapCls%':>7s}"
    print(hdr.replace("{'Mean':>8s}", f"{'Mean':>8s}").replace("{'GapCls%':>7s}", f"{'GapCls%':>7s}"), flush=True)
    print("-" * len(hdr), flush=True)

    bel_mean = None
    lru_mean = None
    for pname, fn in policies:
        row = {}
        vals = []
        for sname, reqs in suites.items():
            r = fn(reqs)
            row[sname] = r
            vals.append(r["ssd_mb_tok"])
        mean_v = float(np.mean(vals))
        row["mean_ssd_mb_tok"] = round(mean_v, 2)
        if pname == "belady_opt":
            bel_mean = mean_v
        if pname == "lru_comb":
            lru_mean = mean_v
        gap_cls = 0.0
        if bel_mean is not None and lru_mean is not None and lru_mean > bel_mean:
            gap_cls = 100.0 * (lru_mean - mean_v) / (lru_mean - bel_mean)
        row["belady_gap_closed_pct"] = round(gap_cls, 1)
        results[pname] = row
        print(f"{pname:20s} | " + " | ".join(f"{v:10.2f}" for v in vals) + f" | {mean_v:8.2f} | {gap_cls:6.1f}%", flush=True)

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
