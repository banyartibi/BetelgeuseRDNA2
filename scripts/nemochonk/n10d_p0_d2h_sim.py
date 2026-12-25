#!/usr/bin/env python3
"""N10-D P0: Exact two-tier (GPU + Host) D2H / shadow / selective-backing simulation.

Measures SSD MB/tok, D2H MB/tok, H2D MB/tok, and modeled wall-clock latency
using measured hardware rates on RTX 3060 + Foxin NVMe (NNS1).
"""
import argparse
import importlib.util
import json
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "res", "/home/zyxciss/Betelgeuse/scripts/nemochonk/n10c_residency.py"
)
res = importlib.util.module_from_spec(spec)
spec.loader.exec_module(res)

EXP_MB = 3.342336
SSD_GBS = 2.234   # measured NNS1 O_DIRECT random
H2D_GBS = 23.41   # measured RTX 3060 PCIe
D2H_GBS = 23.13   # measured RTX 3060 PCIe
GPU_COMPUTE_MS = 25.0  # approximate decode compute/tok from N10-C


def sim_two_tier(
    reqs,
    gpu_cap=1725,
    host_cap=3662,
    shadow_limit=0,
    shadow_bias=False,
    shadow_hot_crf=0.0,
    skip_d2h_cold_crf=0.0,
    keep_ssd_shadow=False,
    layer_pow=0.0,
    host_policy="clock",
    inclusive=False,
):
    """Exact-ish two-tier simulation of GPU pool + Host victim cache.

    Tracks:
      - ssd_reads: demand misses not in GPU or Host
      - h2d_cnt: GPU misses (from Host or SSD)
      - d2h_cnt: GPU evictions written back to Host (not already shadowed and not skipped)
      - meta_evict: GPU evictions that were already in Host (0-byte metadata only!)
      - skipped_d2h: GPU evictions dropped without D2H
      - host_hits: GPU misses served from Host
    """
    n_tok = max(1, sum(1 for _, ids, is_dec in reqs if is_dec) // 28)
    # GPU LRU: OrderedDict key -> True (with optional shadow flag)
    gpu = OrderedDict()  # key -> last_ref_seq
    host = OrderedDict()  # key -> [is_shadow, second_chance]
    shadow_keys = set()
    crf = {}
    last_t = {}
    seq = 0

    ssd_reads = 0
    h2d_cnt = 0
    d2h_cnt = 0
    meta_evict = 0
    skipped_d2h = 0
    host_hits = 0

    # Per-token decode counters (exclude prefill for apples-to-apples with live telemetry)
    dec_tok = 0
    d_ssd = d_h2d = d_d2h = d_meta = d_skip = d_hh = 0

    def eff_age(k):
        il = k >> 9
        age = seq - last_t.get(k, 0)
        if layer_pow != 0.0:
            # Negative layer_pow gives early layers larger lifetime (smaller eff_age)
            age *= (il + 3.0) ** (-layer_pow)
        return age

    def pick_gpu_victim(active_set):
        # Match LRU (oldest first), optionally prefer shadowed keys (0-byte eviction!)
        if not shadow_bias and layer_pow == 0.0:
            for k in gpu:
                if k not in active_set:
                    return k
        # Sample oldest window for speed
        best_k = None
        best_score = -1.0
        checked = 0
        for k in gpu:
            if k in active_set:
                continue
            sc = eff_age(k)
            if shadow_bias and k in shadow_keys:
                sc *= 100.0  # strong preference for 0-byte metadata-only eviction!
            if sc > best_score:
                best_score = sc
                best_k = k
            checked += 1
            if checked >= (64 if not shadow_bias else 256):
                break
        if best_k is None:
            for k in gpu:
                if k not in active_set:
                    return k
        return best_k

    def evict_host_slot(active_set):
        # Prefer evicting shadow duplicates first when shadow count > shadow_limit
        if len(shadow_keys) > shadow_limit:
            for k in list(host.keys()):
                if k in shadow_keys and k not in active_set:
                    host.pop(k)
                    shadow_keys.discard(k)
                    return
        # Otherwise Clock / LRU
        if host_policy == "lru":
            for k in list(host.keys()):
                if k not in active_set:
                    host.pop(k)
                    shadow_keys.discard(k)
                    return
        else:
            # Clock with second chance for crf >= 1.5
            while True:
                k, st = host.popitem(last=False)
                if k in active_set:
                    host[k] = st
                    continue
                if st[1]:
                    st[1] = False
                    host[k] = st
                    continue
                shadow_keys.discard(k)
                return

    for il, ids, is_dec in reqs:
        seq += 1
        if is_dec and il == 3:
            dec_tok += 1
        keys = [(il << 9) | e for e in ids]
        active = set(keys)

        # First touch hits in GPU
        misses = []
        for k in keys:
            prev_t = last_t.get(k, -1)
            dt = (seq - prev_t) if prev_t >= 0 else 10**6
            crf[k] = crf.get(k, 0.0) * (0.5 ** (dt / (28.0 * 64.0))) + 1.0
            last_t[k] = seq
            if k in gpu:
                gpu.move_to_end(k)
            else:
                misses.append(k)

        for k in misses:
            src_in_host = k in host
            if src_in_host:
                host_hits += 1
                if is_dec: d_hh += 1
            else:
                ssd_reads += 1
                if is_dec: d_ssd += 1
            h2d_cnt += 1
            if is_dec: d_h2d += 1

            # Evict from GPU if full
            if len(gpu) >= gpu_cap:
                v = pick_gpu_victim(active)
                gpu.pop(v)
                if v in shadow_keys:
                    # 0-byte metadata-only eviction! Unmark shadow, keep in host.
                    shadow_keys.discard(v)
                    host[v][0] = False
                    host[v][1] = crf.get(v, 0.0) >= 1.5
                    host.move_to_end(v)
                    meta_evict += 1
                    if is_dec: d_meta += 1
                elif skip_d2h_cold_crf > 0.0 and crf.get(v, 0.0) <= skip_d2h_cold_crf:
                    # Skip D2H for one-shot cold victim
                    skipped_d2h += 1
                    if is_dec: d_skip += 1
                else:
                    # Must D2H victim to host
                    while len(host) >= host_cap:
                        evict_host_slot(active)
                    host[v] = [False, crf.get(v, 0.0) >= 1.5]
                    d2h_cnt += 1
                    if is_dec: d_d2h += 1

            gpu[k] = seq

            # Handle host copy of promoted/loaded key
            keep_sh = False
            if src_in_host:
                if inclusive:
                    keep_sh = True
                elif shadow_limit > 0 and crf.get(k, 0.0) >= shadow_hot_crf:
                    keep_sh = True
                if keep_sh:
                    host[k][0] = True
                    shadow_keys.add(k)
                    host.move_to_end(k)
                else:
                    host.pop(k)
                    shadow_keys.discard(k)
            elif inclusive or keep_ssd_shadow:
                if len(host) >= host_cap:
                    evict_host_slot(active)
                host[k] = [True, crf.get(k, 0.0) >= 1.5]
                shadow_keys.add(k)

    denom = max(1, dec_tok)
    ssd_mb = d_ssd * EXP_MB / denom
    h2d_mb = d_h2d * EXP_MB / denom
    d2h_mb = d_d2h * EXP_MB / denom
    meta_pct = 100.0 * d_meta / max(1, d_meta + d_d2h + d_skip)
    # Approximate exposed time: SSD/2.23 + H2D/23.4 + D2H/23.1 (conservative upper bound if serial)
    # Better model: per N10-C live3_nss (67.72 MB SSD, 271.6 MB H2D, 271.6 MB D2H -> 79.8 ms/tok):
    ssd_ms = ssd_mb / SSD_GBS
    h2d_ms = h2d_mb / H2D_GBS
    d2h_ms = d2h_mb / D2H_GBS
    # Note: part of D2H hides under SSD read in live pager; report BOTH serial and 50%-hidden estimates
    est_tok_s_serial = 1000.0 / (GPU_COMPUTE_MS + ssd_ms + h2d_ms + d2h_ms)
    return {
        "dec_tok": dec_tok,
        "ssd_mb": round(ssd_mb, 2),
        "h2d_mb": round(h2d_mb, 2),
        "d2h_mb": round(d2h_mb, 2),
        "meta_ev_pct": round(meta_pct, 1),
        "skip_ev_pct": round(100.0 * d_skip / max(1, d_meta + d_d2h + d_skip), 1),
        "ssd_ms": round(ssd_ms, 2),
        "d2h_ms": round(d2h_ms, 2),
        "sum_io_ms": round(ssd_ms + h2d_ms + d2h_ms, 2),
        "est_tps": round(est_tok_s_serial, 2),
    }


def main():
    traces = {
        "projlive": res.load_trace_reqs(Path.home() / "bench/n09b/projlive.mct"),
        "ordinary": res.load_trace_reqs(Path.home() / "bench/n09b/ordinary.nct1"),
        "hold": res.load_trace_reqs(Path.home() / "bench/n09b/hold.nct1"),
    }
    f19_man = json.loads((Path.home() / "bench/n10b/data/full19.manifest.json").read_text())
    f19_all = res.load_trace_reqs(Path.home() / "bench/n10b/data/full19.nct1")
    traces["full19_te3"] = [
        r for s, r in zip(f19_man["sessions"], f19_all)
        if s["split"] == "test" and s["name"] != "te_agent"
    ]

    # Convert (pr, de, _, _) -> flat list of (il, [10 expert ids], is_dec)
    norm = {}
    for name, raw in traces.items():
        lst = []
        for pr, de, _, _ in raw:
            for arr, is_dec in ((pr, False), (de, True)):
                a = arr.tolist()
                for i in range(0, len(a), 10):
                    chunk = a[i:i + 10]
                    if len(chunk) == 10:
                        il = chunk[0] >> 9
                        ids = [x & 511 for x in chunk]
                        lst.append((il, ids, is_dec))
        norm[name] = lst
        n_dec = sum(1 for _, _, d in lst if d) // 28
        print(f"Loaded trace {name}: {len(lst)} lookups ({n_dec} decode tok)")

    configs = [
        ("nosh_3662 (11.5G cur)", dict(host_cap=3662, shadow_limit=0)),
        ("shadow_128", dict(host_cap=3662, shadow_limit=128)),
        ("shadow_256", dict(host_cap=3662, shadow_limit=256)),
        ("shadow_512", dict(host_cap=3662, shadow_limit=512)),
        ("shadow_512_bias", dict(host_cap=3662, shadow_limit=512, shadow_bias=True)),
        ("shadow_512_hot2", dict(host_cap=3662, shadow_limit=512, shadow_hot_crf=2.0)),
        ("shadow_1024", dict(host_cap=3662, shadow_limit=1024)),
        ("shadow_1024_bias", dict(host_cap=3662, shadow_limit=1024, shadow_bias=True)),
        ("shadow_1725_incl_host", dict(host_cap=3662, shadow_limit=1725, inclusive=True)),
        ("skip_d2h_crf1.0", dict(host_cap=3662, shadow_limit=0, skip_d2h_cold_crf=1.01)),
        ("skip_d2h_crf1.2", dict(host_cap=3662, shadow_limit=0, skip_d2h_cold_crf=1.2)),
        ("keep_ssd_sh_512", dict(host_cap=3662, shadow_limit=512, keep_ssd_shadow=True)),
        ("nosh_3962 (1.08x comp)", dict(host_cap=3962, shadow_limit=0)),
        ("nosh_4419 (6144 tot!)", dict(host_cap=4419, shadow_limit=0)),
        ("nosh_3662_lp-0.6", dict(host_cap=3662, shadow_limit=0, layer_pow=-0.6)),
        ("nosh_3962_lp-0.6", dict(host_cap=3962, shadow_limit=0, layer_pow=-0.6)),
        ("shadow_256_comp3962", dict(host_cap=3962, shadow_limit=256)),
        ("shadow_512_bias_c3962", dict(host_cap=3962, shadow_limit=512, shadow_bias=True)),
        ("nosh_4419_lp-0.6", dict(host_cap=4419, shadow_limit=0, layer_pow=-0.6)),
    ]

    for name, reqs in norm.items():
        print(f"\n=== Trace: {name} (gpu=1725) ===")
        print(f"{'Config':<24} | {'SSD MB/t':>8} | {'D2H MB/t':>8} | {'meta%':>5} | {'skip%':>5} | {'SSD ms':>6} | {'D2H ms':>6} | {'IO ms':>6} | {'est t/s':>7}")
        print("-" * 98)
        for cname, kw in configs:
            r = sim_two_tier(reqs, **kw)
            print(f"{cname:<24} | {r['ssd_mb']:8.2f} | {r['d2h_mb']:8.2f} | {r['meta_ev_pct']:5.1f} | {r['skip_ev_pct']:5.1f} | {r['ssd_ms']:6.2f} | {r['d2h_ms']:6.2f} | {r['sum_io_ms']:6.2f} | {r['est_tps']:7.2f}")


if __name__ == "__main__":
    main()
