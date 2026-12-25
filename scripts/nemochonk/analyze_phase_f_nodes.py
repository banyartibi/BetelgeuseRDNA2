#!/usr/bin/env python3
"""Analyze Phase F node timestamps (BEL_NEMO_PROFILE_NODES) to measure shortcut-routing overlap window."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("nodes_json", type=Path)
    ap.add_argument("--out", type=Path, default=Path("research/nemochonk/phase_f_nodes.json"))
    args = ap.parse_args()

    raw = json.loads(args.nodes_json.read_text(encoding="utf-8"))
    events = raw["events"]
    by_step: dict[int, list[dict]] = defaultdict(list)
    for e in events:
        by_step[e["step"]].append(e)

    # Focus on decode steps (nt == 1).
    dec_steps = sorted(s for s, evs in by_step.items() if evs[0]["nt"] == 1)
    print(f"Found {len(by_step)} steps ({len(dec_steps)} decode steps nt==1)")

    shortcut_window_us = []  # t(ffn_moe_slots) - t(attn_norm): earliest exact shortcut route -> consumption
    current_gap_us = []      # t(ffn_moe_slots) - t(ffn_moe_topk): current router -> lookup gap
    mixer_us = []            # t(ffn_moe_logits) - t(attn_norm): GDP/attn + write + read (hoistable lead time!)
    router_us = []           # t(ffn_moe_topk) - t(ffn_moe_logits)
    moe_exec_us = []         # t(ffn_moe_out) - t(ffn_moe_slots)
    layer_total_us = []      # t(l_out) - t(attn_norm)

    for s in dec_steps:
        by_name = {}
        for e in by_step[s]:
            by_name[e["name"]] = e["ts_ns"]
        for il in range(40):
            an = by_name.get(f"attn_norm-{il}")
            lg = by_name.get(f"ffn_moe_logits-{il}")
            tk = by_name.get(f"ffn_moe_topk-{il}")
            sl = by_name.get(f"ffn_moe_slots-{il}")
            mo = by_name.get(f"ffn_moe_out-{il}")
            lo = by_name.get(f"l_out-{il}")
            if an and sl:
                shortcut_window_us.append((sl - an) / 1000.0)
            if tk and sl:
                current_gap_us.append((sl - tk) / 1000.0)
            if an and lg:
                mixer_us.append((lg - an) / 1000.0)
            if lg and tk:
                router_us.append((tk - lg) / 1000.0)
            if sl and mo:
                moe_exec_us.append((mo - sl) / 1000.0)
            if an and lo:
                layer_total_us.append((lo - an) / 1000.0)

    def stats(xs: list[float]) -> dict[str, float]:
        if not xs:
            return {}
        a = np.array(xs, dtype=np.float64)
        return {
            "count": int(len(a)),
            "med_us": round(float(np.median(a)), 2),
            "p95_us": round(float(np.percentile(a, 95)), 2),
            "mean_us": round(float(np.mean(a)), 2),
            "x28_med_ms_tok": round(float(np.median(a)) * 28.0 / 1000.0, 3),
        }

    res = {
        "decode_steps": len(dec_steps),
        "shortcut_to_slots_window_us": stats(shortcut_window_us),
        "current_topk_to_slots_gap_us": stats(current_gap_us),
        "mixer_before_router_us": stats(mixer_us),
        "router_eval_us": stats(router_us),
        "moe_slots_to_out_incl_fill_us": stats(moe_exec_us),
        "full_layer_us": stats(layer_total_us),
        "interpretation": (
            "In NemoChonk (src/models/nemochonk.cpp), shortcut = read(hc_moe_read, ffn_pre_exp_norm, il) is available "
            "at the start of each MoE layer (at attn_norm-il), BEFORE build_gdp/build_mqa runs. "
            "Hoisting ffn_gate_inp + top-10 to right after shortcut reveals exact expert IDs ~mixer_before_router_us earlier "
            "per layer, creating a deterministic overlap window of shortcut_to_slots_window_us (before expert consumption) "
            "without any speculative oracle!"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
