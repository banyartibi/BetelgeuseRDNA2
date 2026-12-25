#!/usr/bin/env python3
"""N10-C P2: Adaptive Oracle Foundation (CPU-side online adaptation on 0.69 MB scale_only).

Evaluates:
  - Frozen validated base oracle (N10-B full19_prevmoe_scale_only.n10r / all28_h1_scale_only)
  - Online SGD/AdamW with NO anchor (forgetting baseline)
  - Online anchored adaptation (L2 anchor to frozen base + bounded fp16 replay buffer)
  - Bias-only online adaptation (0.34 MB trainable)
  - Atomic immutable snapshot swap every `swap_every` tokens
  - Exact RAM budget (< 20 MB including replay buffer & optimizer state)
  - CPU update wall time (ms/step)
  - Sequential multi-domain transition stream: te_reason -> te_code -> te_prose -> te_reason(repeat)
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from n10b_data import NCH2Dataset
from n10b_router_oracle import recall_at_k

NL, NE, K = 28, 512, 10


def load_n10r_scale_only(path: Path):
    with open(path, "rb") as f:
        magic, ver, kind, dim, rank, n_moe, h, _ = struct.unpack("<4sIIIIIII", f.read(32))
        assert magic == b"N10R" and ver == 1 and kind == 0, f"Expected N10R scale_only, got kind={kind}"
        src_blks = np.frombuffer(f.read(n_moe * 4), dtype=np.int32).copy()
        tgt_blks = np.frombuffer(f.read(n_moe * 4), dtype=np.int32).copy()
        scales, biases, temps = [], [], []
        for _ in range(n_moe):
            s = np.frombuffer(f.read(dim * 4), dtype=np.float32).copy()
            b = np.frombuffer(f.read(dim * 4), dtype=np.float32).copy()
            t = float(np.frombuffer(f.read(4), dtype=np.float32)[0])
            scales.append(s)
            biases.append(b)
            temps.append(t)
    return {
        "dim": dim, "n_moe": n_moe, "h": h,
        "src_blks": src_blks, "tgt_blks": tgt_blks,
        "scales": np.stack(scales, 0),
        "biases": np.stack(biases, 0),
        "temps": np.asarray(temps, np.float32),
    }


def eval_snapshot(X_blk, Y_blk, scales, biases, W, B, probe_layers):
    """Evaluate current immutable snapshot (scales, biases) across probe layers."""
    r10s, t1s, prec_l = [], [], []
    for m in probe_layers:
        x = X_blk[m]
        y = Y_blk[m]
        h = x * scales[m][None, :] + biases[m][None, :]
        logits = h @ W[m].T
        sc = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20))) + B[m][None, :]
        t1, r10, _ = recall_at_k(sc, y)
        r10s.append(r10)
        t1s.append(t1)
        # Precision at top-10 above tau=0.45 (proxy for confidence-gated prefetch)
        top_idx = np.argpartition(-sc, K, axis=1)[:, :K]
        hits = tot = 0
        for i in range(len(y)):
            ts = set(y[i].tolist())
            for e in top_idx[i]:
                if sc[i, e] >= 0.45:
                    tot += 1
                    if int(e) in ts:
                        hits += 1
        prec_l.append(hits / tot if tot else 1.0)
    return float(np.mean(t1s)), float(np.mean(r10s)), float(np.mean(prec_l))


def run_stream_experiment(mode: str, ckpt: dict, W, B, stream_X, stream_H, stream_Y, stream_names,
                          probe_layers, replay_cap: int = 16, swap_every: int = 16,
                          lr: float = 1e-3, anchor_l2: float = 0.05):
    dim = ckpt["dim"]
    base_s = torch.from_numpy(ckpt["scales"].copy())
    base_b = torch.from_numpy(ckpt["biases"].copy())
    # Working trainable copies (background thread simulation on CPU)
    cur_s = base_s.clone()
    cur_b = base_b.clone()
    # Immutable active snapshot used for inference
    snap_s = cur_s.numpy().copy()
    snap_b = cur_b.numpy().copy()
    # Lightweight momentum buffer (SGD+momentum = 1x state vs 2x for Adam)
    vel_s = torch.zeros_like(cur_s)
    vel_b = torch.zeros_like(cur_b)
    mom = 0.9

    W_t = torch.from_numpy(W)
    B_t = torch.from_numpy(B)

    # Bounded fp16 replay buffer per layer (only for probe layers measured; report full-28 footprint too)
    replay_x = {m: np.zeros((replay_cap, dim), dtype=np.float16) for m in probe_layers}
    replay_h = {m: np.zeros((replay_cap, dim), dtype=np.float16) for m in probe_layers}
    replay_n = {m: 0 for m in probe_layers}
    replay_pos = {m: 0 for m in probe_layers}

    # Exact full-28 RAM accounting (bytes)
    params_bytes = 2 * NL * dim * 4             # scale + bias f32 (0.69 MB)
    snap_bytes = 2 * NL * dim * 4               # immutable snapshot double-buffer (0.69 MB)
    opt_bytes = (2 if mode != "bias_only" else 1) * NL * dim * 4
    replay_bytes = replay_cap * NL * dim * 2 * 2  # x + h in fp16
    total_mb = (params_bytes + snap_bytes + opt_bytes + replay_bytes) / 1e6

    # Evaluate across sequential domain blocks
    # Track: online accuracy on each block AS IT STREAMS + forgetting check on block 0 after all blocks!
    block_results = []
    upd_ms_list = []

    for bi, bname in enumerate(stream_names):
        n_tok = stream_X[bi][probe_layers[0]].shape[0]
        # Track online predictions using the CURRENT immutable snapshot (causal!)
        hits_10 = hits_1 = 0
        tot_10 = tot_1 = 0
        prec_h = prec_n = 0

        for t in range(n_tok):
            for m in probe_layers:
                x = stream_X[bi][m][t]
                y = stream_Y[bi][m][t]
                # 1. Inference using immutable snapshot
                h_hat = x * snap_s[m] + snap_b[m]
                sc = 1.0 / (1.0 + np.exp(-np.clip(W[m] @ h_hat, -20, 20))) + B[m]
                top_idx = np.argpartition(-sc, K)[:K]
                ts = set(y.tolist())
                if int(np.argmax(sc)) in ts:
                    hits_1 += 1
                tot_1 += 1
                hits_10 += len(ts & set(top_idx.tolist()))
                tot_10 += K
                for e in top_idx:
                    if sc[e] >= 0.45:
                        prec_n += 1
                        if int(e) in ts:
                            prec_h += 1

                # 2. Push observed exact (x, shortcut) into bounded replay ring
                # NOTE: In live inference, shortcut[m] is already computed on GPU;
                # copying fp16 3072-d vector takes 6 KB/layer = 168 KB/token!
                if mode != "frozen":
                    p = replay_pos[m]
                    replay_x[m][p] = x.astype(np.float16)
                    replay_h[m][p] = stream_H[bi][m][t].astype(np.float16)
                    replay_pos[m] = (p + 1) % replay_cap
                    replay_n[m] = min(replay_cap, replay_n[m] + 1)

            # 3. Periodic background CPU update + atomic immutable snapshot swap
            if mode != "frozen" and (t + 1) % swap_every == 0:
                t0 = time.perf_counter()
                for m in probe_layers:
                    rn = replay_n[m]
                    if rn < 4:
                        continue
                    rx = torch.from_numpy(replay_x[m][:rn].astype(np.float32))
                    rh = torch.from_numpy(replay_h[m][:rn].astype(np.float32))
                    # Dense hidden-state MSE + L2 anchor to frozen base (no autograd overhead needed!)
                    # d/dbias MSE(x*s + b, h) = (2/N*d) * sum(err)
                    err = (rx * cur_s[m] + cur_b[m]) - rh
                    inv = 2.0 / float(rn)
                    gb = err.mean(dim=0) * 2.0
                    gs = (err * rx).mean(dim=0) * 2.0
                    if mode in ("anchored", "bias_only"):
                        gb = gb + anchor_l2 * (cur_b[m] - base_b[m])
                        gs = gs + anchor_l2 * (cur_s[m] - base_s[m])
                    # Clip gradient norm for stability
                    gn = float(torch.sqrt(gb.pow(2).sum() + (gs.pow(2).sum() if mode != "bias_only" else 0.0)))
                    if gn > 1.0:
                        gb = gb / gn
                        gs = gs / gn
                    vel_b[m] = mom * vel_b[m] + gb
                    cur_b[m] = cur_b[m] - lr * vel_b[m]
                    if mode != "bias_only":
                        vel_s[m] = mom * vel_s[m] + gs
                        cur_s[m] = cur_s[m] - lr * vel_s[m]
                        cur_s[m].clamp_(0.2, 5.0)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                # Scale measured update time linearly from probe_layers to all 28 layers
                upd_ms_list.append(dt_ms * (NL / len(probe_layers)))
                # Atomic immutable snapshot replacement (in C++: std::atomic<Snapshot*> pointer swap)
                snap_s = cur_s.numpy().copy()
                snap_b = cur_b.numpy().copy()

        block_results.append({
            "block": bname,
            "top1": round(hits_1 / max(tot_1, 1), 4),
            "r10": round(hits_10 / max(tot_10, 1), 4),
            "prec45": round(prec_h / max(prec_n, 1), 4),
        })

    # Post-stream forgetting check: evaluate final snapshot on block 0 (te_reason)
    ft1, fr10, fprec = eval_snapshot(stream_X[0], stream_Y[0], snap_s, snap_b, W, B, probe_layers)
    return {
        "mode": mode,
        "ram_mb_all28": round(total_mb, 2),
        "replay_cap": replay_cap,
        "upd_ms_all28": round(float(np.mean(upd_ms_list)), 2) if upd_ms_list else 0.0,
        "stream": block_results,
        "mean_stream_r10": round(float(np.mean([r["r10"] for r in block_results])), 4),
        "post_block0_r10": round(fr10, 4),
        "post_block0_prec45": round(fprec, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path.home() / "bench/n10b/models/full19_all28_h1_scale_only.n10r")
    ap.add_argument("--out", type=Path, default=Path.home() / "bench/n10c/p2_adaptive.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rz = np.load(Path.home() / "bench/n10b/router_weights.npz")
    W = rz["W"].astype(np.float32)
    B = rz["B"].astype(np.float32)
    ckpt = load_n10r_scale_only(args.ckpt.expanduser())

    d = Path.home() / "bench/n10b/data"
    ds = NCH2Dataset(d / "full19.nch2", d / "full19.nct1", d / "full19.manifest.json")

    # Build sequential multi-domain transition stream from held-out test sessions (no te_agent loop!)
    order = ["te_reason", "te_code", "te_prose", "te_reason"]
    probe_layers = [0, 1, 2, 4, 8, 14, 20, 27]  # 8 representative layers incl. SSD-heavy blk 3,4,5
    stream_X, stream_H, stream_Y, stream_names = [], [], [], []
    for name in order:
        idx = np.array([i for i, rid in enumerate(ds.req_ids) if ds.name_of_req.get(int(rid)) == name], dtype=np.int64)
        bx, bh, by = {}, {}, {}
        for m in probe_layers:
            sb = int(ckpt["src_blks"][m])
            bx[m] = ds.read_single_row(idx, ds.attn_row(sb))
            bh[m] = ds.read_single_row(idx, ds.short_row(m))
            by[m] = ds.ids[idx, m]
        stream_X.append(bx)
        stream_H.append(bh)
        stream_Y.append(by)
        stream_names.append(name)

    configs = [
        ("frozen", "frozen", 16, 16, 0.0, 0.0),
        ("no_anchor_lr1e-2", "no_anchor", 16, 16, 1e-2, 0.0),
        ("no_anchor_lr2e-3", "no_anchor", 16, 16, 2e-3, 0.0),
        ("anchored_lr5e-3_r16", "anchored", 16, 16, 5e-3, 0.05),
        ("anchored_lr1e-2_r32", "anchored", 32, 16, 1e-2, 0.05),
        ("anchored_lr2e-2_r32", "anchored", 32, 16, 2e-2, 0.05),
        ("anchored_lr1e-2_l2_0.2", "anchored", 32, 16, 1e-2, 0.2),
        ("bias_only_lr2e-2_r32", "bias_only", 32, 16, 2e-2, 0.05),
    ]
    print(f"P2 Adaptive Oracle Foundation ({args.ckpt.name}, 8 probe layers, stream={order})", flush=True)
    results = []
    for label, mode, rcap, swap, lr, anc in configs:
        r = run_stream_experiment(mode, ckpt, W, B, stream_X, stream_H, stream_Y, stream_names,
                                  probe_layers, replay_cap=rcap, swap_every=swap, lr=lr, anchor_l2=anc)
        r["label"] = label
        r["lr"] = lr
        r["anchor_l2"] = anc
        results.append(r)
        st = " | ".join(f"{b['block']}={b['r10']:.4f}({b['prec45']:.3f})" for b in r["stream"])
        print(f"  {label:23s} RAM={r['ram_mb_all28']:5.2f}MB upd={r['upd_ms_all28']:5.2f}ms "
              f"mean={r['mean_stream_r10']:.4f} forget_b0={r['post_block0_r10']:.4f} | {st}", flush=True)

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
