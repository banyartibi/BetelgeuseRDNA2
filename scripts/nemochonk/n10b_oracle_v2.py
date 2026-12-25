#!/usr/bin/env python3
"""N10-B v2: Hidden-state + Frozen-Router distillation oracle (all 28 MoE layers).

Combines three strong signals available in NCH2 + GGUF router weights:
  1. Basis-matched residual input (attn_norm[tgt_blk - h] renormed to pre_exp_norm[tgt_blk])
  2. Dense hidden-state supervision: MSE(h_hat, shortcut[tgt_blk]) (3072-d target/token!)
  3. Exact frozen router score distillation + top-10 hard-negative ranking margin

Also runs a learning curve (25%/50%/100% train), horizon sweep (h=1,2,3,4),
and exports clean binary checkpoints (.n10r) for live GPU/CPU integration.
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from n10b_data import NCH2Dataset
from n10b_router_oracle import recall_at_k
from n10b_train import EXPERT_BYTES, K, NE, NL, residency_eval, set_seed


class ResidualRouterOracle(nn.Module):
    def __init__(self, d: int, W_frozen: torch.Tensor, B_frozen: torch.Tensor,
                 kind: str = "scale_lr", rank: int = 64):
        super().__init__()
        self.register_buffer("W", W_frozen.clone())
        self.register_buffer("B", B_frozen.clone())
        self.kind = kind
        self.rank = rank
        self.scale = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.temp = nn.Parameter(torch.tensor(1.0))
        if kind in ("scale_lr", "scale_lr_silu", "scale_full_linear"):
            if kind == "scale_full_linear":
                self.delta = nn.Linear(d, d, bias=False)
                nn.init.zeros_(self.delta.weight)
            else:
                self.down = nn.Linear(d, rank, bias=(kind == "scale_lr_silu"))
                self.up = nn.Linear(rank, d, bias=False)
                nn.init.zeros_(self.up.weight)
        elif kind != "scale_only":
            raise ValueError(kind)

    def predict_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = x * self.scale + self.bias
        if self.kind == "scale_only":
            return h
        if self.kind == "scale_full_linear":
            return h + self.delta(x)
        if self.kind == "scale_lr_silu":
            return h + self.up(F.silu(self.down(x)))
        return h + self.up(self.down(x))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_hat = self.predict_hidden(x)
        scores = torch.sigmoid(self.temp * F.linear(h_hat, self.W)) + self.B
        return h_hat, scores


def loss_fn(h_hat, pred_sc, h_true, sc_true, ids_true, w_hid: float = 0.5, w_sc: float = 20.0):
    l_hid = F.mse_loss(h_hat, h_true)
    l_sc = F.mse_loss(pred_sc, sc_true)
    y_bin = torch.zeros_like(pred_sc)
    y_bin.scatter_(1, ids_true, 1.0)
    pos = pred_sc.gather(1, ids_true)
    neg = pred_sc.masked_fill(y_bin > 0.5, -1e9)
    hard = neg.topk(32, dim=1).values
    l_rank = F.relu(0.05 - (pos.min(dim=1, keepdim=True).values - hard)).mean()
    return w_hid * l_hid + w_sc * l_sc + 5.0 * l_rank


def fit_layer(x_tr, h_tr, y_tr, x_va, y_va, x_te, W_f, B_f, kind: str, rank: int,
              device, epochs: int = 80, lr: float = 3e-3, wd: float = 2e-2,
              w_hid: float = 0.5, use_raw_init: bool = False):
    net = ResidualRouterOracle(x_tr.shape[1], W_f, B_f, kind=kind, rank=rank).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xt = torch.from_numpy(x_tr).to(device)
    ht = torch.from_numpy(h_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    with torch.no_grad():
        st = torch.sigmoid(F.linear(ht, W_f)) + B_f
    xv = torch.from_numpy(x_va).to(device)
    xe = torch.from_numpy(x_te).to(device)

    net.eval()
    with torch.no_grad():
        _, vsc = net(xv)
    best_va = recall_at_k(vsc.cpu().numpy(), y_va)[1]
    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), device=device)
        for s in range(0, len(xt), 256):
            idx = perm[s:s + 256]
            hh, psc = net(xt[idx])
            loss = loss_fn(hh, psc, ht[idx], st[idx], yt[idx], w_hid=w_hid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                _, vsc = net(xv)
            rec = recall_at_k(vsc.cpu().numpy(), y_va)[1]
            if rec > best_va:
                best_va = rec
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    net.eval()
    with torch.no_grad():
        _, esc = net(xe)
    return net, best_va, esc.cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tag", default="full19")
    ap.add_argument("--router", type=Path, default=Path.home() / "bench/n10b/router_weights.npz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--mode", choices=("sweep", "all28"), default="sweep")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--kind", default="scale_lr")
    ap.add_argument("--rank", type=int, default=64)
    args = ap.parse_args()

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    rz = np.load(args.router.expanduser())
    W_all = torch.from_numpy(rz["W"].astype(np.float32)).to(device)
    B_all = torch.from_numpy(rz["B"].astype(np.float32)).to(device)

    d = args.data_dir.expanduser()
    ds = NCH2Dataset(d / f"{args.tag}.nch2", d / f"{args.tag}.nct1", d / f"{args.tag}.manifest.json")
    tr_idx = ds.split_indices("train")
    va_idx = ds.split_indices("val")
    te_idx = ds.split_indices("test")

    if args.mode == "sweep":
        probe = [0, 1, 2, 4, 8, 14, 20, 25, 27]  # covers earliest SSD-heavy layers 3,4,5 + mid + late!
        print(f"=== N10-B v2 SWEEP on {len(probe)} layers (incl. SSD-heavy blk 3,4,5!) ===", flush=True)
        cfgs = [
            # (label, h, kind, rank, w_hid, frac)
            ("h1_scale_only_hid0.5", 1, "scale_only", 0, 0.5, 1.0),
            ("h1_lr32_hid0.5", 1, "scale_lr", 32, 0.5, 1.0),
            ("h1_lr64_hid0.5", 1, "scale_lr", 64, 0.5, 1.0),
            ("h1_lr64_hid0.0", 1, "scale_lr", 64, 0.0, 1.0),
            ("h1_lr128_hid0.5", 1, "scale_lr", 128, 0.5, 1.0),
            ("h1_lrsilu64_hid0.5", 1, "scale_lr_silu", 64, 0.5, 1.0),
            ("h1_full_lin_hid0.5", 1, "scale_full_linear", 0, 0.5, 1.0),
            ("h1_lr64_frac25", 1, "scale_lr", 64, 0.5, 0.25),
            ("h1_lr64_frac50", 1, "scale_lr", 64, 0.5, 0.50),
            ("h2_scale_only_hid0.5", 2, "scale_only", 0, 0.5, 1.0),
            ("h2_lr64_hid0.5", 2, "scale_lr", 64, 0.5, 1.0),
            ("h2_lrsilu64_hid0.5", 2, "scale_lr_silu", 64, 0.5, 1.0),
            ("h3_lr64_hid0.5", 3, "scale_lr", 64, 0.5, 1.0),
            ("h4_lr64_hid0.5", 4, "scale_lr", 64, 0.5, 1.0),
            ("h4_lrsilu64_hid0.5", 4, "scale_lr_silu", 64, 0.5, 1.0),
        ]
        rows = []
        for label, h, kind, rnk, wh, frac in cfgs:
            t0 = time.time()
            n_tr = max(64, int(len(tr_idx) * frac))
            sub_tr = tr_idx[:n_tr]
            te_sc_list, te_id_list, va_rs = [], [], []
            for m in probe:
                sb = max(0, int(ds.moe_blocks[m]) - h)
                x_tr = ds.read_single_row(sub_tr, ds.attn_row(sb))
                h_tr = ds.read_single_row(sub_tr, ds.short_row(m))
                x_va = ds.read_single_row(va_idx, ds.attn_row(sb))
                x_te = ds.read_single_row(te_idx, ds.attn_row(sb))
                _, vr, esc = fit_layer(x_tr, h_tr, ds.ids[sub_tr, m], x_va, ds.ids[va_idx, m],
                                       x_te, W_all[m], B_all[m], kind=kind, rank=rnk,
                                       device=device, epochs=args.epochs, w_hid=wh)
                va_rs.append(vr)
                te_sc_list.append(esc)
                te_id_list.append(ds.ids[te_idx, m])
            ev = residency_eval(np.stack(te_sc_list, 1), np.stack(te_id_list, 1), probe, ds.req_ids[te_idx],
                                gpu_cap=int(1725 * len(probe) / 28),
                                host_cap=int(3357 * len(probe) / 28),
                                tau_list=(-1e9, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75))
            bt = max(ev["abstention"], key=lambda x: x["net_mb_tok"])
            dt = time.time() - t0
            rec = {"label": label, "h": h, "kind": kind, "rank": rnk, "w_hid": wh, "frac": frac,
                   "val@10": round(float(np.mean(va_rs)), 4), "elapsed_s": round(dt, 1), **ev}
            rows.append(rec)
            print(f"  {label:22s} | val={rec['val@10']:.4f} top1={rec['top1_acc']:.4f} "
                  f"te@10={rec['recall_at_10']:.4f} te@16={rec['recall_at_16']:.4f} ex={rec['exact_match']:.4f} "
                  f"| tau={bt['tau']} ssd_rec={bt['useful_ssd_recall']:.3f} prec={bt['ssd_precision']:.3f} "
                  f"net={bt['net_mb_tok']:+.2f}MB/t ({dt:.1f}s)", flush=True)
        out_p = out / f"{args.tag}_v2_sweep.json"
        out_p.write_text(json.dumps(rows, indent=2))
        print(f"Wrote {out_p}", flush=True)
    else:
        t0 = time.time()
        h = args.horizon
        all_te = np.zeros((len(te_idx), NL, NE), dtype=np.float32)
        all_va = []
        weights = {}
        src_blks = np.array([max(0, int(b) - h) for b in ds.moe_blocks], dtype=np.int32)
        for m in range(NL):
            sb = int(src_blks[m])
            x_tr = ds.read_single_row(tr_idx, ds.attn_row(sb))
            h_tr = ds.read_single_row(tr_idx, ds.short_row(m))
            x_va = ds.read_single_row(va_idx, ds.attn_row(sb))
            x_te = ds.read_single_row(te_idx, ds.attn_row(sb))
            net, vr, esc = fit_layer(x_tr, h_tr, ds.ids[tr_idx, m], x_va, ds.ids[va_idx, m],
                                     x_te, W_all[m], B_all[m], kind=args.kind, rank=args.rank,
                                     device=device, epochs=args.epochs, w_hid=0.5)
            all_te[:, m, :] = esc
            all_va.append(vr)
            t1, t10, ex = recall_at_k(esc, ds.ids[te_idx, m])
            weights[f"m{m}_scale"] = (net.scale.detach().cpu().numpy() * net.temp.item()).astype(np.float32)
            weights[f"m{m}_bias"] = (net.bias.detach().cpu().numpy() * net.temp.item()).astype(np.float32)
            weights[f"m{m}_temp"] = np.array([float(net.temp.item())], dtype=np.float32)
            if args.kind == "scale_lr":
                weights[f"m{m}_down"] = net.down.weight.detach().cpu().numpy().astype(np.float16)
                weights[f"m{m}_up"] = (net.up.weight.detach().cpu().numpy() * net.temp.item()).astype(np.float16)
            print(f"  m={m:2d} (blk {int(ds.moe_blocks[m]):2d} <- {sb:2d}) val@10={vr:.4f} te@10={t10:.4f} top1={t1:.4f} ex={ex:.4f}", flush=True)

        ev = residency_eval(all_te, ds.ids[te_idx], list(range(NL)), ds.req_ids[te_idx],
                            gpu_cap=1725, host_cap=3357,
                            tau_list=(-1e9, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75))
        ckpt = out / f"{args.tag}_all28_h{h}_{args.kind}.npz"
        np.savez(ckpt, moe_blocks=ds.moe_blocks, src_blks=src_blks, dim=ds.dim, rank=args.rank, **weights)
        np.save(out / f"{args.tag}_all28_h{h}_{args.kind}_te_scores.npy", all_te)
        # Export flat binary for C++ runtime ("N10R" v1):
        # hdr(32B): magic, ver, kind(0=scale_only,1=scale_lr), dim, rank, n_moe, horizon, reserved
        # layer_map: int32 src_blks[n_moe], int32 moe_blocks[n_moe]
        # per layer: scale[d] f32, bias[d] f32, temp f32 (+ if kind==1: down[r,d] f16, up[d,r] f16)
        bin_p = out / f"{args.tag}_all28_h{h}_{args.kind}.n10r"
        kid = 0 if args.kind == "scale_only" else 1
        with open(bin_p, "wb") as f:
            f.write(struct.pack("<4sIIIIIII", b"N10R", 1, kid, ds.dim, args.rank, NL, h, 0))
            f.write(src_blks.astype(np.int32).tobytes())
            f.write(ds.moe_blocks.astype(np.int32).tobytes())
            for m in range(NL):
                f.write(weights[f"m{m}_scale"].tobytes())
                f.write(weights[f"m{m}_bias"].tobytes())
                f.write(weights[f"m{m}_temp"].tobytes())
                if kid == 1:
                    f.write(weights[f"m{m}_down"].tobytes())
                    f.write(weights[f"m{m}_up"].tobytes())
        res = {"h": h, "kind": args.kind, "rank": args.rank,
               "val_mean_recall_at_10": round(float(np.mean(all_va)), 4),
               "bin": str(bin_p), "bin_mb": round(bin_p.stat().st_size / 1e6, 2),
               "elapsed_s": round(time.time() - t0, 1), **ev}
        (out / f"{args.tag}_all28_h{h}_{args.kind}.json").write_text(json.dumps(res, indent=2))
        print(f"\nALL28 h={h} {args.kind}: val={res['val_mean_recall_at_10']:.4f} te@10={res['recall_at_10']:.4f} "
              f"te@16={res['recall_at_16']:.4f} top1={res['top1_acc']:.4f} ex={res['exact_match']:.4f} bin={res['bin_mb']}MB", flush=True)
        for row in ev["abstention"]:
            print("  tau:", row, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
