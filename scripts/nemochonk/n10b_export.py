#!/usr/bin/env python3
"""Export a trained N10-B predictor checkpoint (.npz) to a flat binary (.n10o) for C++.

Format ("N10O", v1):
  header (48 B): magic[4], version(u32), kind(u32: 0=linear, 1=two_linear, 2=lowrank),
                 d_in(u32), hidden(u32), n_moe(u32), n_expert(u32), horizon(u32),
                 src_mode(u32: 0=attn_prev_blk, 1=mix_prev_blk, 2=attn_prev_moe, 3=mix_prev_moe),
                 tau(f32), reserved[2](u32)
  layer_map: int32 src_blk[n_moe], int32 tgt_blk[n_moe]
  weights per MoE layer (fp16 row-major for GEMV + fp32 bias):
    linear:     W[n_expert, d_in] f16, b[n_expert] f32
    two_linear: W1[hidden, d_in] f16, b1[hidden] f32, W2[n_expert, hidden] f16, b2[n_expert] f32
    lowrank:    W1[hidden, d_in] f16, W2[n_expert, hidden] f16, b2[n_expert] f32
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

HDR = struct.Struct("<4sIIIIIIIIf2I")


def export_linear_npz(npz_path: Path, out_path: Path, src_mode: int = 0, horizon: int = 1, tau: float = 0.0) -> None:
    z = np.load(npz_path)
    moe_blocks = z["moe_blocks"].astype(np.int32)
    d_in = int(z["dim"])
    n_moe = len(moe_blocks)
    w0 = z["m0_w"]
    n_expert = int(w0.shape[0])
    src_blks = np.array([max(0, int(b) - horizon) for b in moe_blocks], dtype=np.int32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(HDR.pack(b"N10O", 1, 0, d_in, 0, n_moe, n_expert, horizon, src_mode, float(tau), 0, 0))
        f.write(src_blks.tobytes())
        f.write(moe_blocks.tobytes())
        for m in range(n_moe):
            w = z[f"m{m}_w"].astype(np.float16)
            b = z[f"m{m}_b"].astype(np.float32)
            assert w.shape == (n_expert, d_in) and b.shape == (n_expert,)
            f.write(w.tobytes())
            f.write(b.tobytes())
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, linear n_moe={n_moe} d_in={d_in} tau={tau})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--src-mode", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--tau", type=float, default=0.0)
    args = ap.parse_args()
    export_linear_npz(args.npz, args.out, args.src_mode, args.horizon, args.tau)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
