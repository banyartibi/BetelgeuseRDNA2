#!/usr/bin/env python3
"""Phase G prefill expert-union and layer-major tiling analysis from NCT1 traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_trace import load_nct1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("research/nemochonk/prefill_analysis.json"))
    ap.add_argument("--nvme-gb-s", type=float, default=1.7)
    args = ap.parse_args()

    all_ids = []
    all_layers = []
    expert_bytes = 3342336
    moe_blocks = []
    for tp in args.traces:
        meta, arr = load_nct1(tp)
        expert_bytes = meta["expert_bytes"]
        moe_blocks = meta["moe_blocks"]
        b2m = {b: i for i, b in enumerate(moe_blocks)}
        valid = np.array([b2m.get(int(x), -1) for x in arr["layer"]], dtype=np.int16)
        mask = valid >= 0
        all_layers.append(valid[mask])
        all_ids.append(arr["ids"][mask])

    layers = np.concatenate(all_layers)
    ids = np.concatenate(all_ids)
    # Build [T, 28, 10] matrix aligned per token step (layer index order 0..27).
    n_moe = len(moe_blocks)
    n_tok = int(np.sum(layers == 0))
    # Robustly group records into token slots per layer.
    per_layer_toks = [ids[layers == l] for l in range(n_moe)]
    min_t = min(len(x) for x in per_layer_toks)
    mat = np.stack([x[:min_t] for x in per_layer_toks], axis=1)  # [min_t, 28, 10]
    print(f"Loaded {min_t} complete routed tokens across {n_moe} MoE layers from {len(args.traces)} trace(s)")

    block_sizes = [2048, 4096, 8192, 16384, 32768, 65536]
    results = []
    for bs in block_sizes:
        if min_t < bs:
            results.append({
                "block_tokens": bs,
                "status": "trace_shorter_than_block",
                "available_tokens": min_t,
            })
            continue
        n_blocks = min_t // bs
        # Analyze up to first 4 full blocks for speed + stability.
        use_blocks = min(n_blocks, 4)
        uniq_per_layer_all = []
        reuse_all = []
        total_unions = []
        for bi in range(use_blocks):
            sub = mat[bi * bs : (bi + 1) * bs]  # [bs, 28, 10]
            union_sum = 0
            for l in range(n_moe):
                u, c = np.unique(sub[:, l, :], return_counts=True)
                uniq_per_layer_all.append(int(len(u)))
                union_sum += int(len(u))
                reuse_all.append(c)
            total_unions.append(union_sum)
        reuse_cat = np.concatenate(reuse_all)
        min_phys_bytes = float(np.mean(total_unions)) * expert_bytes
        min_phys_bpt = min_phys_bytes / bs
        # Compare vs naive token-major caching (assuming worst-case 100% miss rate vs LRU estimated from trace).
        # Compute unique pairs per micro-chunk of size u=32, 64, 512 (repeated expert loads across micro-chunks).
        micro_loads = {}
        for ub in (8, 32, 64, 256, 512):
            if ub > bs:
                continue
            loads = 0
            for l in range(n_moe):
                for s0 in range(0, bs, ub):
                    loads += len(np.unique(mat[s0 : s0 + ub, l, :]))
            micro_loads[str(ub)] = {
                "total_expert_loads": int(loads),
                "amp_vs_layer_major_union": round(loads / max(total_unions[0], 1), 3),
                "bytes_per_token": round(loads * expert_bytes / bs, 1),
                "ssd_only_max_pps": round(args.nvme_gb_s * 1e9 / (loads * expert_bytes / bs), 2),
            }

        entry = {
            "block_tokens": bs,
            "status": "trace_derived",
            "n_blocks_analyzed": use_blocks,
            "unique_per_layer": {
                "min": int(np.min(uniq_per_layer_all)),
                "median": float(np.median(uniq_per_layer_all)),
                "mean": round(float(np.mean(uniq_per_layer_all)), 2),
                "p95": float(np.percentile(uniq_per_layer_all, 95)),
                "max": int(np.max(uniq_per_layer_all)),
                "mean_frac_of_512": round(float(np.mean(uniq_per_layer_all)) / 512.0, 4),
            },
            "total_expert_union_mean": round(float(np.mean(total_unions)), 1),
            "total_expert_union_gib": round(min_phys_bytes / (1024**3), 3),
            "layer_major_min_bytes_per_token": round(min_phys_bpt, 1),
            "layer_major_ssd_only_max_pps": round(args.nvme_gb_s * 1e9 / min_phys_bpt, 2),
            "expert_reuse_tokens": {
                "min": int(reuse_cat.min()),
                "p10": float(np.percentile(reuse_cat, 10)),
                "median": float(np.median(reuse_cat)),
                "mean": round(float(reuse_cat.mean()), 2),
                "p95": float(np.percentile(reuse_cat, 95)),
                "max": int(reuse_cat.max()),
            },
            "repeated_loads_by_micro_tile": micro_loads,
        }
        results.append(entry)
        print(
            f"  block={bs:5d}: uniq/layer={entry['unique_per_layer']['mean']:.1f}/512 "
            f"union={entry['total_expert_union_mean']:.0f} ({entry['total_expert_union_gib']:.2f}GiB) "
            f"min_bpt={min_phys_bpt/1e6:.2f}MB/tok max_pps={entry['layer_major_ssd_only_max_pps']:.1f} "
            f"reuse_med={entry['expert_reuse_tokens']['median']:.1f}"
        )

    # Also compute exact Phase G causal-state dependency spec for layer-major grouping with physical compute tiles.
    spec = {
        "note": "Layer-major prefill requires processing all tokens of a logical block (e.g. 2K-64K) through layer L before layer L+1. Causal order must be preserved inside each mixer (32 GDP recurrent layers and 8 full-attention + indexer layers).",
        "exact_requirements": [
            "For GDP layers (32/72 sub-layers): conv1d(k=4) and Householder-3 delta-net recurrence state updates must iterate strictly sequentially across tokens inside the logical block, using smaller physical activation tiles (e.g. 128-512 tokens) that carry forward conv tail (3x16896 f32 = 203 KB/layer) and state (24x128x128 f32 = 1.5 MiB/layer).",
            "For Attention+DSA layers (8/72 sub-layers): K/V and indexer K must be appended in causal token order; softmax/indexer masks remain causal. Physical Q-tiles of 128-512 tokens read the growing prefix KV safely.",
            "For MoE layers (28/72 sub-layers): routed experts are token-independent given the layer input! So once the logical block's shortcut activations [B, 768] and router top-10 IDs [B, 10] are computed (tile-by-tile), we can stream each needed expert e in [0..511] from NVMe EXACTLY ONCE, gather all tokens assigned to e (average B*10/512 tokens/expert), execute MXFP4 GEMMs, and scatter-add into [B, 768] output accumulator before resuming causal mixers at layer L+1.",
            "Activation buffer size for B=2048 tokens: wide_residual streams (3*3072*4B*2048 = 72 MiB) + MoE shortcut/latent (768*4B*2048 = 6 MiB) fits trivially in RAM or VRAM. For B=8192: 288 MiB streams + 24 MiB latent fits easily in RAM (or streamed by tile).",
            "At B=8192..65536, 44.625 GiB / B = 5.8..0.73 MB/tok -> SSD ceiling at 1.7 GB/s is 290..2300+ pp/s BEFORE compute overhead! Note that compute-only ceiling (RTX 3060 MXFP4 + BF16 trunk) will dominate once B >= ~8K-16K.",
        ],
        "logical_block_results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
