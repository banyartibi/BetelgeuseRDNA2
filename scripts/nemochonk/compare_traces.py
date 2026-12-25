#!/usr/bin/env python3
"""Compare exact top-10 expert IDs and router scores between two NCT1 routing traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_trace import load_nct1  # noqa: E402


def index_trace(meta: dict, arr: np.ndarray, req_id: int | None = None) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]]:
    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]] = {}
    has_sc = meta["has_scores"]
    for row in arr:
        rid = int(row["request_id"])
        if req_id is not None and rid != req_id:
            continue
        key = (int(row["pos"]), int(row["layer"]))
        if key not in out:
            out[key] = (row["ids"].copy(), row["scores"].copy() if has_sc else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_a", type=Path)
    ap.add_argument("trace_b", type=Path)
    ap.add_argument("--req-a", type=int, default=1)
    ap.add_argument("--req-b", type=int, default=1)
    ap.add_argument("--max-pos", type=int, default=999999)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    ma, aa = load_nct1(args.trace_a)
    mb, ab = load_nct1(args.trace_b)
    ia = index_trace(ma, aa, args.req_a)
    ib = index_trace(mb, ab, args.req_b)

    keys = sorted(k for k in (set(ia) & set(ib)) if k[0] <= args.max_pos)
    exact_rank = 0
    exact_set = 0
    jaccard_sum = 0.0
    max_score_diff = 0.0
    first_diff = None
    for pos, layer in keys:
        ida, sca = ia[(pos, layer)]
        idb, scb = ib[(pos, layer)]
        if np.array_equal(ida, idb):
            exact_rank += 1
        sa, sb = set(ida.tolist()), set(idb.tolist())
        if sa == sb:
            exact_set += 1
        elif first_diff is None:
            first_diff = {"pos": pos, "layer": layer, "a": ida.tolist(), "b": idb.tolist()}
        jaccard_sum += len(sa & sb) / max(len(sa | sb), 1)
        if sca is not None and scb is not None and np.array_equal(ida, idb):
            max_score_diff = max(max_score_diff, float(np.max(np.abs(sca - scb))))

    n = len(keys)
    res = {
        "a": str(args.trace_a),
        "b": str(args.trace_b),
        "common_pos_layers": n,
        "exact_rank_match": exact_rank,
        "exact_rank_frac": exact_rank / n if n else 0.0,
        "exact_set_match": exact_set,
        "exact_set_frac": exact_set / n if n else 0.0,
        "mean_jaccard": jaccard_sum / n if n else 0.0,
        "max_score_diff_on_exact_rank": max_score_diff,
        "first_set_diff": first_diff,
    }
    print(json.dumps(res, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
