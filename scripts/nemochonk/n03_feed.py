#!/usr/bin/env python3
"""Turn an NCT1 jsonl export (export_trace.py --format jsonl) into n03-replay plans.

Prefill records are chunked into windows of W positions per layer (one plan
call per layer per window, like a ubatch); decode records are one plan per
(position, layer). Usage: n03_feed.py trace.jsonl slots seed mincnt div window [W]
"""
import json
import sys
from collections import defaultdict


def main() -> None:
    path, slots, seed, mincnt, div, window = sys.argv[1:7]
    w = int(sys.argv[7]) if len(sys.argv) > 7 else 128
    rows = [json.loads(line) for line in open(path)]
    by_phase_pos_layer = {}
    for r in rows:
        by_phase_pos_layer[(r["phase"], r["pos"], r["layer"])] = r["ids"]

    plans = []  # (phase01, il, n_tokens, ids)
    prefill_positions = sorted({pos for (ph, pos, _il) in by_phase_pos_layer if ph == "prefill"})
    layers = sorted({il for (_ph, _pos, il) in by_phase_pos_layer})
    for start in range(0, len(prefill_positions), w):
        chunk = prefill_positions[start:start + w]
        for il in layers:
            ids = []
            for pos in chunk:
                ids.extend(by_phase_pos_layer.get(("prefill", pos, il), []))
            if ids:
                plans.append((0, il, len(chunk), ids))
    for (ph, pos, il) in sorted(by_phase_pos_layer.keys()):
        if ph == "decode":
            plans.append((1, il, 1, by_phase_pos_layer[(ph, pos, il)]))

    out = sys.stdout
    out.write(f"{slots} {seed} {mincnt} {div} {window} 3342336\n")
    for phase, il, n_tokens, ids in plans:
        out.write(f"{phase} {il} {n_tokens} {len(ids)}\n")
        out.write(" ".join(map(str, ids)) + "\n")


if __name__ == "__main__":
    main()
