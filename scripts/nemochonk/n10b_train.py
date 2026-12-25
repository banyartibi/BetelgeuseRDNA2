#!/usr/bin/env python3
"""N10-B GPU expert prediction research suite for NemoChonk Nano 95B-A7B.

Trains and evaluates predictors directly from bounded NCH2 mmap hidden states
plus NCT1 routing traces using strict session-level train/val/test splits.
Runs on CUDA (RTX 3060) in minutes; saves best checkpoints and JSON results.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from n10b_data import NCH2Dataset

EXPERT_BYTES = 3342336
NL, NE, K = 28, 512, 10


def set_seed(seed: int = 0) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ranking_loss(logits: torch.Tensor, y_bin: torch.Tensor, y_ids: torch.Tensor,
                 y_scores: torch.Tensor | None = None, mode: str = "rank_bce") -> torch.Tensor:
    if mode == "mse":
        # Distill sparse top-10 scores only
        tgt = torch.zeros_like(logits)
        if y_scores is not None:
            tgt.scatter_(1, y_ids, y_scores)
        return F.mse_loss(torch.sigmoid(logits), tgt)

    # Paper weighted BCE: positive=3.0, negative=0.5 (plus optional pos_weight scaling)
    # Using standard BCE with per-element weights normalized so signal stays strong for K=10/512
    w = torch.where(y_bin > 0.5, 15.0, 0.5)
    bce = F.binary_cross_entropy_with_logits(logits, y_bin, weight=w)
    if mode == "wbce":
        return bce

    # Hard-negative margin ranking loss: weakest positive vs hardest 40 negatives
    pos = logits.gather(1, y_ids)  # [B, K]
    neg = logits.masked_fill(y_bin > 0.5, -1e9)
    hard = neg.topk(40, dim=1).values  # [B, 40]
    min_pos = pos.min(dim=1, keepdim=True).values
    rank = F.relu(0.5 - (min_pos - hard)).mean()
    # Intra-topK ordering term (paper eq. 11, assumes y_ids sorted descending by score)
    diff = pos[:, :-1] - pos[:, 1:]
    intra = F.relu(0.1 - diff).mean()
    loss = bce + 0.35 * rank + 0.1 * intra

    if mode == "distill" and y_scores is not None:
        pos_prob = torch.sigmoid(pos)
        tgt_p = y_scores / (y_scores.sum(dim=1, keepdim=True).clamp(min=1e-6))
        pred_p = F.softmax(pos, dim=1)
        kl = F.kl_div(pred_p.clamp(min=1e-7).log(), tgt_p, reduction="batchmean")
        loss = loss + 0.25 * kl + 0.1 * F.mse_loss(pos_prob, y_scores.clamp(0, 1))
    return loss


class PerLayerPredictor(nn.Module):
    def __init__(self, d_in: int, kind: str, hidden: int = 256, rank: int = 64):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.net = nn.Linear(d_in, NE)
        elif kind == "lowrank":
            self.net = nn.Sequential(nn.Linear(d_in, rank, bias=False), nn.Linear(rank, NE))
        elif kind == "two_linear":
            # Paper Architecture 2: two linear layers + SiLU
            self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, NE))
        elif kind == "arch1":
            # Paper Architecture 1: Linear + BN + GELU + Dropout + Linear
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden),
                nn.BatchNorm1d(hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, NE),
            )
        elif kind == "gated_mlp":
            self.w_g = nn.Linear(d_in, hidden)
            self.w_u = nn.Linear(d_in, hidden)
            self.w_o = nn.Linear(hidden, NE)
        else:
            raise ValueError(f"Unknown kind: {kind}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "gated_mlp":
            return self.w_o(F.silu(self.w_g(x)) * self.w_u(x))
        return self.net(x)


class SharedBackbonePredictor(nn.Module):
    def __init__(self, d_in: int, n_heads: int, hidden: int = 512):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, NE) for _ in range(n_heads)])

    def forward(self, x: torch.Tensor, head_ids: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        out = torch.empty((x.size(0), NE), device=x.device, dtype=h.dtype)
        for i, head in enumerate(self.heads):
            m = head_ids == i
            if m.any():
                out[m] = head(h[m])
        return out


class MultiHorizonPredictor(nn.Module):
    """Predicts multiple future MoE layers [l+1, l+2, l+4] from one source layer state."""
    def __init__(self, d_in: int, n_horizons: int = 3, hidden: int = 512):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU())
        self.heads = nn.ModuleList([nn.Linear(hidden, NE) for _ in range(n_horizons)])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = self.trunk(x)
        return [head(h) for head in self.heads]


def residency_eval(pred_logits: np.ndarray, true_ids: np.ndarray, moe_idx_list: list[int],
                   req_ids: np.ndarray, gpu_cap: int = 1725, host_cap: int = 3357,
                   tau_list: tuple[float, ...] = (-1e9, 0.0, 0.5, 1.0, 2.0, 3.0)):
    """Evaluate top-k recall/prec + cache-aware useful nonresident & wasted SSD MB/tok.

    pred_logits: [N, L, NE] for the evaluated MoE layers (aligned by req_ids).
    true_ids:    [N, L, K]
    """
    N, L, _ = pred_logits.shape
    # Basic ranking metrics
    top1 = np.argmax(pred_logits, axis=2)  # [N, L]
    top10 = np.argpartition(-pred_logits, K, axis=2)[:, :, :K]
    top16 = np.argpartition(-pred_logits, 16, axis=2)[:, :, :16]
    top1_hits = 0
    top10_hits = 0
    top16_hits = 0
    exact_hits = 0
    for i in range(N):
        for j in range(L):
            ts = set(true_ids[i, j].tolist())
            if int(top1[i, j]) in ts:
                top1_hits += 1
            h10 = len(ts & set(top10[i, j].tolist()))
            top10_hits += h10
            if h10 == K:
                exact_hits += 1
            top16_hits += len(ts & set(top16[i, j].tolist()))
    denom = N * L
    metrics = {
        "top1_acc": round(top1_hits / denom, 4),
        "recall_at_10": round(top10_hits / (denom * K), 4),
        "recall_at_16": round(top16_hits / (denom * K), 4),
        "exact_match": round(exact_hits / denom, 4),
    }

    # Cache-aware simulation per threshold tau (abstention)
    # Build top-K indices & probs sorted descending
    order = np.argsort(-pred_logits, axis=2)[:, :, :K]
    top_sc = np.take_along_axis(pred_logits, order, axis=2)
    tau_results = []
    for tau in tau_list:
        gpu = OrderedDict()
        host = OrderedDict()
        useful_ssd = wasted_ssd = demand_ssd = 0
        useful_ram = wasted_ram = demand_ram = 0
        issued_ssd = issued_ram = 0
        for i in range(N):
            for j in range(L):
                ml = moe_idx_list[j]
                dem = {int(e) for e in true_ids[i, j]}
                # Demand misses before updating cache
                for e in dem:
                    k = (ml, e)
                    if k in gpu:
                        pass
                    elif k in host:
                        demand_ram += 1
                    else:
                        demand_ssd += 1
                # Predicted actions above threshold tau (cache-aware: skip GPU hits)
                for r in range(K):
                    if top_sc[i, j, r] < tau:
                        continue
                    e = int(order[i, j, r])
                    k = (ml, e)
                    if k in gpu:
                        continue
                    if k in host:
                        issued_ram += 1
                        if e in dem:
                            useful_ram += 1
                        else:
                            wasted_ram += 1
                    else:
                        issued_ssd += 1
                        if e in dem:
                            useful_ssd += 1
                        else:
                            wasted_ssd += 1
                # Update LRU
                for e in dem:
                    k = (ml, e)
                    if k in gpu:
                        gpu.move_to_end(k)
                    else:
                        if k in host:
                            del host[k]
                        gpu[k] = 1
                        if len(gpu) > gpu_cap:
                            evk, _ = gpu.popitem(last=False)
                            host[evk] = 1
                            if len(host) > host_cap:
                                host.popitem(last=False)
        saved_mb = useful_ssd * EXPERT_BYTES / max(N, 1) / 1e6
        waste_mb = wasted_ssd * EXPERT_BYTES / max(N, 1) / 1e6
        tau_results.append({
            "tau": tau if tau > -1e8 else "none",
            "useful_ssd_recall": round(useful_ssd / max(demand_ssd, 1), 4),
            "useful_ram_recall": round(useful_ram / max(demand_ram, 1), 4),
            "ssd_precision": round(useful_ssd / max(issued_ssd, 1), 4),
            "saved_mb_tok": round(saved_mb, 2),
            "wasted_mb_tok": round(waste_mb, 2),
            "net_mb_tok": round(saved_mb - waste_mb, 2),
        })
    metrics["abstention"] = tau_results
    return metrics


def train_per_layer_model(Xtr, Ytr_ids, Ytr_sc, Xva, Yva_ids, Xte, Yte_ids,
                          kind: str, loss_mode: str, device, epochs: int = 35,
                          hidden: int = 256, rank: int = 64, lr: float = 1e-3,
                          batch_size: int = 256):
    d_in = Xtr.shape[1]
    net = PerLayerPredictor(d_in, kind=kind, hidden=hidden, rank=rank).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_i = torch.from_numpy(Ytr_ids).to(device)
    ytr_s = torch.from_numpy(Ytr_sc).to(device)
    ytr_b = torch.zeros((len(Ytr_ids), NE), device=device)
    ytr_b.scatter_(1, ytr_i, 1.0)

    xva_t = torch.from_numpy(Xva).to(device)
    yva_np = Yva_ids
    xte_t = torch.from_numpy(Xte).to(device)

    best_va = -1.0
    best_state = None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr_t), device=device)
        for s in range(0, len(xtr_t), batch_size):
            idx = perm[s:s + batch_size]
            logits = net(xtr_t[idx])
            loss = ranking_loss(logits, ytr_b[idx], ytr_i[idx], ytr_s[idx], mode=loss_mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                va_lg = net(xva_t).cpu().numpy()
            va_top = np.argpartition(-va_lg, K, axis=1)[:, :K]
            hit = sum(len(set(p.tolist()) & set(t.tolist())) for p, t in zip(va_top, yva_np))
            rec = hit / (len(yva_np) * K)
            if rec > best_va:
                best_va = rec
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()
    with torch.no_grad():
        te_lg = net(xte_t).cpu().numpy()
    return net, best_va, te_lg


def build_feature_matrix(ds: NCH2Dataset, idx: np.ndarray, target_moe_idx: int,
                         feat_spec: str, horizon: int = 1, include_prev_route: bool = False) -> np.ndarray:
    """Build [M, d_in] features without any future leakage."""
    tgt_blk = int(ds.moe_blocks[target_moe_idx])
    if feat_spec == "shortcut":
        # DIAGNOSTIC UPPER BOUND ONLY — exact router input
        X = ds.read_single_row(idx, ds.short_row(target_moe_idx))
    elif feat_spec == "same_attn":
        X = ds.read_single_row(idx, ds.attn_row(tgt_blk))
    elif feat_spec == "attn_prev_moe":
        src_m = target_moe_idx - horizon
        src_blk = int(ds.moe_blocks[src_m])
        X = ds.read_single_row(idx, ds.attn_row(src_blk))
    elif feat_spec == "mix_prev_moe":
        src_m = target_moe_idx - horizon
        src_blk = int(ds.moe_blocks[src_m])
        X = ds.read_single_row(idx, ds.mix_row(src_blk))
    elif feat_spec == "attn_mix_prev_moe":
        src_m = target_moe_idx - horizon
        src_blk = int(ds.moe_blocks[src_m])
        a = ds.read_single_row(idx, ds.attn_row(src_blk))
        m = ds.read_single_row(idx, ds.mix_row(src_blk))
        X = np.concatenate([a, m], axis=1)
    elif feat_spec == "attn_prev_blk":
        src_blk = max(0, tgt_blk - horizon)
        X = ds.read_single_row(idx, ds.attn_row(src_blk))
    elif feat_spec == "mix_prev_blk":
        src_blk = max(0, tgt_blk - horizon)
        X = ds.read_single_row(idx, ds.mix_row(src_blk))
    elif feat_spec == "prev_tok_same_attn":
        prev = ds.prev_idx[idx]
        valid = prev >= 0
        X = np.zeros((len(idx), ds.dim), dtype=np.float32)
        if valid.any():
            X[valid] = ds.read_single_row(prev[valid], ds.attn_row(tgt_blk))
    elif feat_spec == "temporal_hybrid":
        # Current earlier-layer attn_norm + previous-token same-layer attn_norm
        src_m = max(0, target_moe_idx - horizon)
        src_blk = int(ds.moe_blocks[src_m])
        cur_a = ds.read_single_row(idx, ds.attn_row(src_blk))
        prev = ds.prev_idx[idx]
        valid = prev >= 0
        prv_a = np.zeros((len(idx), ds.dim), dtype=np.float32)
        if valid.any():
            prv_a[valid] = ds.read_single_row(prev[valid], ds.attn_row(tgt_blk))
        X = np.concatenate([cur_a, prv_a], axis=1)
    elif feat_spec == "early_tok_blk2":
        # Token-start forecast from block 2 mix_out (before ANY MoE layer runs!)
        X = ds.read_single_row(idx, ds.mix_row(2))
    else:
        raise ValueError(f"Unknown feat_spec: {feat_spec}")

    if include_prev_route:
        prev = ds.prev_idx[idx]
        valid = prev >= 0
        r = np.zeros((len(idx), NE), dtype=np.float32)
        if valid.any():
            pi = prev[valid]
            np.put_along_axis(r[valid], ds.ids[pi, target_moe_idx], ds.scores[pi, target_moe_idx], axis=1)
            # Re-assign properly since boolean indexing returns copy
            rv = np.zeros((int(valid.sum()), NE), dtype=np.float32)
            np.put_along_axis(rv, ds.ids[pi, target_moe_idx], ds.scores[pi, target_moe_idx], axis=1)
            r[valid] = rv
        X = np.concatenate([X, r], axis=1)
    return X


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--suite", choices=("screen", "full", "all28"), default="screen")
    args = ap.parse_args()

    set_seed(0)
    device = torch.device(args.device)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    d = args.data_dir.expanduser()
    ds = NCH2Dataset(d / f"{args.tag}.nch2", d / f"{args.tag}.nct1", d / f"{args.tag}.manifest.json")
    tr_idx = ds.split_indices("train")
    va_idx = ds.split_indices("val")
    te_idx = ds.split_indices("test")
    print(f"Loaded {args.tag}: total={len(ds)} (train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}) "
          f"dim={ds.dim} n_moe={ds.n_moe} device={device}", flush=True)

    results = {
        "tag": args.tag,
        "counts": {"total": len(ds), "train": len(tr_idx), "val": len(va_idx), "test": len(te_idx)},
        "experiments": [],
    }

    # Probe representative MoE layers spanning early, mid, late + attention-adjacent
    probe_layers = [4, 8, 14, 20, 25]  # moe indices (blocks 8, 13, 20, 28, 33)

    if args.suite in ("screen", "full"):
        configs = [
            # (name, feat_spec, horizon, kind, loss_mode, include_prev_route, hidden, rank)
            ("diag_shortcut_linear", "shortcut", 0, "linear", "rank_bce", False, 256, 64),
            ("same_attn_linear", "same_attn", 0, "linear", "rank_bce", False, 256, 64),
            ("same_attn_two_linear", "same_attn", 0, "two_linear", "wbce", False, 256, 64),
            ("same_attn_arch1", "same_attn", 0, "arch1", "rank_bce", False, 256, 64),
            ("h1_attn_linear", "attn_prev_moe", 1, "linear", "rank_bce", False, 256, 64),
            ("h1_mix_linear", "mix_prev_moe", 1, "linear", "rank_bce", False, 256, 64),
            ("h1_attn_mix_linear", "attn_mix_prev_moe", 1, "linear", "rank_bce", False, 256, 64),
            ("h1_attn_two_linear", "attn_prev_moe", 1, "two_linear", "wbce", False, 256, 64),
            ("h1_attn_lowrank64", "attn_prev_moe", 1, "lowrank", "rank_bce", False, 256, 64),
            ("h1_attn_gated_mlp", "attn_prev_moe", 1, "gated_mlp", "rank_bce", False, 256, 64),
            ("h1_attn_distill", "attn_prev_moe", 1, "two_linear", "distill", False, 256, 64),
            ("h1_attn_mse", "attn_prev_moe", 1, "linear", "mse", False, 256, 64),
            ("h1_attn_prevroute", "attn_prev_moe", 1, "linear", "rank_bce", True, 256, 64),
            ("h1_temporal_hybrid", "temporal_hybrid", 1, "linear", "rank_bce", False, 256, 64),
            ("h2_attn_linear", "attn_prev_moe", 2, "linear", "rank_bce", False, 256, 64),
            ("h2_attn_two_linear", "attn_prev_moe", 2, "two_linear", "wbce", False, 256, 64),
            ("h4_attn_linear", "attn_prev_moe", 4, "linear", "rank_bce", False, 256, 64),
            ("h4_attn_two_linear", "attn_prev_moe", 4, "two_linear", "wbce", False, 256, 64),
            ("h1_blk_mix_linear", "mix_prev_blk", 1, "linear", "rank_bce", False, 256, 64),
            ("prev_tok_attn_linear", "prev_tok_same_attn", 0, "linear", "rank_bce", False, 256, 64),
            ("early_blk2_linear", "early_tok_blk2", 0, "linear", "rank_bce", False, 256, 64),
        ]

        for name, feat, h, kind, loss_mode, prev_r, hid, rnk in configs:
            t0 = time.time()
            te_logits_list = []
            te_ids_list = []
            va_recs = []
            for m in probe_layers:
                if feat.endswith("prev_moe") and m - h < 0:
                    continue
                Xtr = build_feature_matrix(ds, tr_idx, m, feat, h, prev_r)
                Xva = build_feature_matrix(ds, va_idx, m, feat, h, prev_r)
                Xte = build_feature_matrix(ds, te_idx, m, feat, h, prev_r)
                _, va_rec, te_lg = train_per_layer_model(
                    Xtr, ds.ids[tr_idx, m], ds.scores[tr_idx, m],
                    Xva, ds.ids[va_idx, m], Xte, ds.ids[te_idx, m],
                    kind=kind, loss_mode=loss_mode, device=device,
                    epochs=args.epochs, hidden=hid, rank=rnk,
                )
                va_recs.append(va_rec)
                te_logits_list.append(te_lg)
                te_ids_list.append(ds.ids[te_idx, m])

            te_logits = np.stack(te_logits_list, axis=1)
            te_ids = np.stack(te_ids_list, axis=1)
            ev = residency_eval(te_logits, te_ids, probe_layers, ds.req_ids[te_idx],
                                gpu_cap=int(1725 * len(probe_layers) / 28),
                                host_cap=int(3357 * len(probe_layers) / 28))
            dt = time.time() - t0
            rec = {
                "name": name,
                "feat": feat,
                "horizon": h,
                "kind": kind,
                "loss": loss_mode,
                "prev_route": prev_r,
                "val_recall_at_10": round(float(np.mean(va_recs)), 4),
                "elapsed_s": round(dt, 1),
                **ev,
            }
            results["experiments"].append(rec)
            best_tau = max(ev["abstention"], key=lambda x: x["net_mb_tok"])
            print(
                f"  {name:24s} | val={rec['val_recall_at_10']:.4f} "
                f"top1={rec['top1_acc']:.4f} te@10={rec['recall_at_10']:.4f} te@16={rec['recall_at_16']:.4f} "
                f"| ssd_rec={best_tau['useful_ssd_recall']:.3f} prec={best_tau['ssd_precision']:.3f} "
                f"net={best_tau['net_mb_tok']:+.2f}MB/t ({dt:.1f}s)",
                flush=True,
            )

        # Shared backbone with layer-specific heads (across probe_layers, h=1 attn_prev_moe)
        t0 = time.time()
        Xs_tr, Ys_tr_i, Ys_tr_s, Hs_tr = [], [], [], []
        Xs_va, Ys_va_i, Hs_va = [], [], []
        Xs_te, Ys_te_i, Hs_te = [], [], []
        for hi, m in enumerate(probe_layers):
            Xs_tr.append(build_feature_matrix(ds, tr_idx, m, "attn_prev_moe", 1))
            Ys_tr_i.append(ds.ids[tr_idx, m]); Ys_tr_s.append(ds.scores[tr_idx, m])
            Hs_tr.append(np.full(len(tr_idx), hi, dtype=np.int64))
            Xs_va.append(build_feature_matrix(ds, va_idx, m, "attn_prev_moe", 1))
            Ys_va_i.append(ds.ids[va_idx, m]); Hs_va.append(np.full(len(va_idx), hi, dtype=np.int64))
            Xs_te.append(build_feature_matrix(ds, te_idx, m, "attn_prev_moe", 1))
            Ys_te_i.append(ds.ids[te_idx, m]); Hs_te.append(np.full(len(te_idx), hi, dtype=np.int64))

        sb = SharedBackbonePredictor(ds.dim, len(probe_layers), hidden=512).to(device)
        opt = torch.optim.AdamW(sb.parameters(), lr=1e-3, weight_decay=1e-2)
        xtr_t = torch.from_numpy(np.concatenate(Xs_tr)).to(device)
        ytr_i = torch.from_numpy(np.concatenate(Ys_tr_i)).to(device)
        ytr_s = torch.from_numpy(np.concatenate(Ys_tr_s)).to(device)
        htr_t = torch.from_numpy(np.concatenate(Hs_tr)).to(device)
        ytr_b = torch.zeros((len(ytr_i), NE), device=device)
        ytr_b.scatter_(1, ytr_i, 1.0)
        xva_t = torch.from_numpy(np.concatenate(Xs_va)).to(device)
        hva_t = torch.from_numpy(np.concatenate(Hs_va)).to(device)
        yva_np = np.concatenate(Ys_va_i)
        best_va = -1.0; best_st = None
        for ep in range(args.epochs):
            sb.train()
            perm = torch.randperm(len(xtr_t), device=device)
            for s in range(0, len(xtr_t), 512):
                idx = perm[s:s + 512]
                lg = sb(xtr_t[idx], htr_t[idx])
                loss = ranking_loss(lg, ytr_b[idx], ytr_i[idx], ytr_s[idx], mode="rank_bce")
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
                sb.eval()
                with torch.no_grad():
                    va_lg = sb(xva_t, hva_t).cpu().numpy()
                va_top = np.argpartition(-va_lg, K, axis=1)[:, :K]
                rec_v = sum(len(set(p.tolist()) & set(t.tolist())) for p, t in zip(va_top, yva_np)) / (len(yva_np) * K)
                if rec_v > best_va:
                    best_va = rec_v
                    best_st = {k: v.detach().cpu().clone() for k, v in sb.state_dict().items()}
        sb.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        sb.eval()
        with torch.no_grad():
            te_lg = np.stack([sb(torch.from_numpy(Xs_te[hi]).to(device),
                                 torch.full((len(te_idx),), hi, device=device, dtype=torch.long)).cpu().numpy()
                              for hi in range(len(probe_layers))], axis=1)
        te_ids = np.stack(Ys_te_i, axis=1)
        ev = residency_eval(te_lg, te_ids, probe_layers, ds.req_ids[te_idx],
                            gpu_cap=int(1725 * len(probe_layers) / 28),
                            host_cap=int(3357 * len(probe_layers) / 28))
        dt = time.time() - t0
        rec = {"name": "h1_shared_backbone", "feat": "attn_prev_moe", "horizon": 1,
               "kind": "shared_heads", "loss": "rank_bce", "val_recall_at_10": round(best_va, 4),
               "elapsed_s": round(dt, 1), **ev}
        results["experiments"].append(rec)
        print(f"  {'h1_shared_backbone':24s} | val={rec['val_recall_at_10']:.4f} "
              f"top1={rec['top1_acc']:.4f} te@10={rec['recall_at_10']:.4f} te@16={rec['recall_at_16']:.4f} ({dt:.1f}s)", flush=True)

        # Multi-horizon predictor from moe layer 8 -> predicting 9, 10, 12
        t0 = time.time()
        src_m = 8
        tgts = [9, 10, 12]
        Xtr = build_feature_matrix(ds, tr_idx, src_m + 1, "attn_prev_moe", 1)
        Xva = build_feature_matrix(ds, va_idx, src_m + 1, "attn_prev_moe", 1)
        Xte = build_feature_matrix(ds, te_idx, src_m + 1, "attn_prev_moe", 1)
        mh = MultiHorizonPredictor(ds.dim, n_horizons=len(tgts), hidden=512).to(device)
        opt = torch.optim.AdamW(mh.parameters(), lr=1e-3, weight_decay=1e-2)
        xtr_t = torch.from_numpy(Xtr).to(device)
        ytr_is = [torch.from_numpy(ds.ids[tr_idx, tm]).to(device) for tm in tgts]
        ytr_ss = [torch.from_numpy(ds.scores[tr_idx, tm]).to(device) for tm in tgts]
        ytr_bs = []
        for yi in ytr_is:
            yb = torch.zeros((len(yi), NE), device=device)
            yb.scatter_(1, yi, 1.0)
            ytr_bs.append(yb)
        for ep in range(args.epochs):
            mh.train()
            perm = torch.randperm(len(xtr_t), device=device)
            for s in range(0, len(xtr_t), 256):
                idx = perm[s:s + 256]
                outs = mh(xtr_t[idx])
                loss = sum(ranking_loss(outs[k], ytr_bs[k][idx], ytr_is[k][idx], ytr_ss[k][idx], mode="rank_bce")
                           for k in range(len(tgts))) / len(tgts)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        mh.eval()
        with torch.no_grad():
            te_outs = [o.cpu().numpy() for o in mh(torch.from_numpy(Xte).to(device))]
        mh_recs = {}
        for k, tm in enumerate(tgts):
            top = np.argpartition(-te_outs[k], K, axis=1)[:, :K]
            hits = sum(len(set(p.tolist()) & set(t.tolist())) for p, t in zip(top, ds.ids[te_idx, tm]))
            mh_recs[f"h={tm - src_m}(m{tm})"] = round(hits / (len(te_idx) * K), 4)
        results["experiments"].append({"name": "multi_horizon_m8", "te_recall_at_10": mh_recs, "elapsed_s": round(time.time() - t0, 1)})
        print(f"  {'multi_horizon_m8':24s} | {mh_recs} ({time.time() - t0:.1f}s)", flush=True)

    if args.suite == "all28":
        # Train full 28-layer deployable checkpoint (h=1 from attn_prev_blk / mix_prev_blk + linear/lowrank)
        # Uses block l-1 attn_norm (for m=0..27 -> blk 2..36) so EVERY MoE layer including m=0 has >=1 block lead time!
        t0 = time.time()
        all_te_lg = np.zeros((len(te_idx), NL, NE), dtype=np.float32)
        all_va_rec = []
        weights = {}
        for m in range(NL):
            Xtr = build_feature_matrix(ds, tr_idx, m, "attn_prev_blk", horizon=1)
            Xva = build_feature_matrix(ds, va_idx, m, "attn_prev_blk", horizon=1)
            Xte = build_feature_matrix(ds, te_idx, m, "attn_prev_blk", horizon=1)
            net, va_r, te_lg = train_per_layer_model(
                Xtr, ds.ids[tr_idx, m], ds.scores[tr_idx, m],
                Xva, ds.ids[va_idx, m], Xte, ds.ids[te_idx, m],
                kind="linear", loss_mode="rank_bce", device=device,
                epochs=args.epochs, lr=1e-3,
            )
            all_te_lg[:, m, :] = te_lg
            all_va_rec.append(va_r)
            weights[f"m{m}_w"] = net.net.weight.detach().cpu().numpy().astype(np.float16)
            weights[f"m{m}_b"] = net.net.bias.detach().cpu().numpy().astype(np.float32)
            print(f"  layer m={m:2d} (blk {int(ds.moe_blocks[m]):2d}) val@10={va_r:.4f}", flush=True)

        ev = residency_eval(all_te_lg, ds.ids[te_idx], list(range(NL)), ds.req_ids[te_idx])
        ckpt_path = out / f"{args.tag}_all28_h1_linear.npz"
        np.savez(ckpt_path, moe_blocks=ds.moe_blocks, dim=ds.dim, **weights)
        np.save(out / f"{args.tag}_all28_h1_te_logits.npy", all_te_lg)
        results["all28"] = {
            "val_mean_recall_at_10": round(float(np.mean(all_va_rec)), 4),
            "checkpoint": str(ckpt_path),
            "elapsed_s": round(time.time() - t0, 1),
            **ev,
        }
        print(f"ALL28 saved {ckpt_path} ({ckpt_path.stat().st_size/1e6:.1f} MB) | "
              f"val={results['all28']['val_mean_recall_at_10']:.4f} "
              f"te@10={ev['recall_at_10']:.4f} top1={ev['top1_acc']:.4f}", flush=True)

    res_path = out / f"{args.tag}_{args.suite}_results.json"
    res_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {res_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
