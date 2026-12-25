#!/usr/bin/env python3
"""Export NCT1/NCE1 compact binary NemoChonk routing traces to JSONL or NumPy .npz."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

# nct1_header: magic[4], version(u32), hdr_bytes(u32), flags(u32),
#   n_blocks(u16), n_moe_layers(u16), n_expert(u16), topk(u16),
#   expert_bytes(u32), session_id(u32), n_records(u64), reserved[3](u64*3) = 64 bytes
NCT1_HDR = struct.Struct("<4sIIIHHHHIIQ3Q")
NCT1_REC = struct.Struct("<IIiiHBB10H")
NCE1_HDR = struct.Struct("<4sIIQ3Q")
NCE1_REC = struct.Struct("<IIiHHHHII8Q")


def load_nct1(path: Path):
    with open(path, "rb") as f:
        raw_hdr = f.read(NCT1_HDR.size)
        magic, ver, hdr_b, flags, n_blk, n_moe, n_exp, topk, exp_b, sess, n_rec, *_ = NCT1_HDR.unpack(raw_hdr)
        if magic != b"NCT1" or ver != 1:
            raise ValueError(f"Invalid NCT1 file: magic={magic} ver={ver}")
        moe_blocks = np.frombuffer(f.read(n_moe * 2), dtype=np.uint16).copy()
        has_scores = bool(flags & 1)
        rec_bytes = NCT1_REC.size + (topk * 4 if has_scores else 0)
        body = f.read()
    count = len(body) // rec_bytes
    dt_fields = [
        ("session_id", "<u4"),
        ("request_id", "<u4"),
        ("pos", "<i4"),
        ("token_id", "<i4"),
        ("layer", "<u2"),
        ("phase", "<u1"),
        ("flags", "<u1"),
        ("ids", "<u2", (10,)),
    ]
    if has_scores:
        dt_fields.append(("scores", "<f4", (10,)))
    arr = np.frombuffer(body[: count * rec_bytes], dtype=np.dtype(dt_fields))
    meta = {
        "version": ver,
        "flags": flags,
        "n_blocks": n_blk,
        "n_moe_layers": n_moe,
        "n_expert": n_exp,
        "topk": topk,
        "expert_bytes": exp_b,
        "session_id": sess,
        "n_records": count,
        "moe_blocks": moe_blocks.tolist(),
        "has_scores": has_scores,
    }
    return meta, arr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--format", choices=("npz", "jsonl", "summary"), default="summary")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    meta, arr = load_nct1(args.trace)
    if args.limit > 0:
        arr = arr[: args.limit]
    if args.format == "summary":
        print(json.dumps(meta, indent=2))
        if len(arr) > 0:
            uniq_tok = len(set(zip(arr["session_id"].tolist(), arr["request_id"].tolist(), arr["pos"].tolist())))
            phases, pcnts = np.unique(arr["phase"], return_counts=True)
            print("unique (session,req,pos):", uniq_tok)
            print("phases:", {int(p): int(c) for p, c in zip(phases, pcnts)})
            print("expert id min/max:", int(arr["ids"].min()), int(arr["ids"].max()))
        return 0
    if not args.out:
        raise SystemExit("--out is required for npz/jsonl export")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "npz":
        d = {name: arr[name] for name in arr.dtype.names}
        d["moe_blocks"] = np.array(meta["moe_blocks"], dtype=np.uint16)
        np.savez_compressed(args.out, **d)
        print(f"Wrote {args.out} ({len(arr)} records)")
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            for row in arr:
                obj = {
                    "session_id": int(row["session_id"]),
                    "request_id": int(row["request_id"]),
                    "pos": int(row["pos"]),
                    "token_id": int(row["token_id"]),
                    "layer": int(row["layer"]),
                    "phase": "decode" if int(row["phase"]) == 0 else "prefill",
                    "ids": [int(x) for x in row["ids"]],
                }
                if meta["has_scores"]:
                    obj["scores"] = [round(float(x), 7) for x in row["scores"]]
                f.write(json.dumps(obj) + "\n")
        print(f"Wrote {args.out} ({len(arr)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
