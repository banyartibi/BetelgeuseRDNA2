#!/usr/bin/env python3
"""Train zero-sync N10-R checkpoints mapping prev_k_moe_blk -> tgt_moe_blk (k=2,3)."""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from n10b_data import NCH2Dataset
from n10b_oracle_v2 import fit_layer
from n10b_router_oracle import recall_at_k
from n10b_train import NL, residency_eval, set_seed


def train_prevk(k: int, kind: str, rank: int, epochs: int = 80):
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rz = np.load(Path.home() / "bench/n10b/router_weights.npz")
    W_all = torch.from_numpy(rz["W"].astype(np.float32)).to(device)
    B_all = torch.from_numpy(rz["B"].astype(np.float32)).to(device)
    d = Path.home() / "bench/n10b/data"
    ds = NCH2Dataset(d / "full19.nch2", d / "full19.nct1", d / "full19.manifest.json")
    tr_idx, va_idx, te_idx = ds.split_indices("train"), ds.split_indices("val"), ds.split_indices("test")

    src_blks = np.array([int(ds.moe_blocks[max(0, m - k)]) for m in range(NL)], dtype=np.int32)
    out = Path.home() / "bench/n10c/models"
    out.mkdir(parents=True, exist_ok=True)
    all_te = np.zeros((len(te_idx), NL, 512), dtype=np.float32)
    all_va = []
    weights = {}
    t0 = time.time()
    for m in range(NL):
        sb = int(src_blks[m])
        x_tr = ds.read_single_row(tr_idx, ds.attn_row(sb))
        h_tr = ds.read_single_row(tr_idx, ds.short_row(m))
        x_va = ds.read_single_row(va_idx, ds.attn_row(sb))
        x_te = ds.read_single_row(te_idx, ds.attn_row(sb))
        net, vr, esc = fit_layer(x_tr, h_tr, ds.ids[tr_idx, m], x_va, ds.ids[va_idx, m],
                                 x_te, W_all[m], B_all[m], kind=kind, rank=rank,
                                 device=device, epochs=epochs, w_hid=0.5)
        all_te[:, m, :] = esc
        all_va.append(vr)
        weights[f"m{m}_scale"] = (net.scale.detach().cpu().numpy() * net.temp.item()).astype(np.float32)
        weights[f"m{m}_bias"] = (net.bias.detach().cpu().numpy() * net.temp.item()).astype(np.float32)
        weights[f"m{m}_temp"] = np.array([float(net.temp.item())], dtype=np.float32)
        if kind == "scale_lr":
            weights[f"m{m}_down"] = net.down.weight.detach().cpu().numpy().astype(np.float16)
            weights[f"m{m}_up"] = (net.up.weight.detach().cpu().numpy() * net.temp.item()).astype(np.float16)

    ev = residency_eval(all_te, ds.ids[te_idx], list(range(NL)), ds.req_ids[te_idx],
                        gpu_cap=1725, host_cap=3341,
                        tau_list=(0.35, 0.40, 0.45, 0.50, 0.55, 0.60))
    kid = 0 if kind == "scale_only" else 1
    bin_p = out / f"full19_prev{k}moe_{kind}.n10r"
    with open(bin_p, "wb") as f:
        f.write(struct.pack("<4sIIIIIII", b"N10R", 1, kid, ds.dim, rank, NL, k, 0))
        f.write(src_blks.astype(np.int32).tobytes())
        f.write(ds.moe_blocks.astype(np.int32).tobytes())
        for m in range(NL):
            f.write(weights[f"m{m}_scale"].tobytes())
            f.write(weights[f"m{m}_bias"].tobytes())
            f.write(weights[f"m{m}_temp"].tobytes())
            if kid == 1:
                f.write(weights[f"m{m}_down"].tobytes())
                f.write(weights[f"m{m}_up"].tobytes())
    res = {"k": k, "kind": kind, "rank": rank, "val@10": round(float(np.mean(all_va)), 4),
           "bin": str(bin_p), "bin_mb": round(bin_p.stat().st_size / 1e6, 2),
           "elapsed_s": round(time.time() - t0, 1), **ev}
    (out / f"full19_prev{k}moe_{kind}.json").write_text(json.dumps(res, indent=2))
    t45 = [x for x in ev["abstention"] if x["tau"] == 0.45][0]
    t50 = [x for x in ev["abstention"] if x["tau"] == 0.50][0]
    print(f"prev{k}moe {kind:10s}: val={res['val@10']:.4f} te@10={res['recall_at_10']:.4f} "
          f"te@16={res['recall_at_16']:.4f} top1={res['top1_acc']:.4f} | "
          f"t45 prec={t45['ssd_precision']:.3f} net={t45['net_mb_tok']:+.2f} | "
          f"t50 prec={t50['ssd_precision']:.3f} net={t50['net_mb_tok']:+.2f} ({res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    train_prevk(2, "scale_lr", 64)
    train_prevk(2, "scale_only", 0)
    train_prevk(3, "scale_lr", 64)
