#!/usr/bin/env python3
"""N10-B Frozen-Router Residual Oracle research for NemoChonk Nano 95B-A7B.

Key insight: NemoChonk's exact router is sigmoid(W_gate[l] @ shortcut[l]) + b[l],
where shortcut[l] = rmsnorm(hc_moe_read[l] . streams[l]) * pre_exp_norm[l].
Learning a 3072->512 linear matrix from ~1.7k tokens severely overfits (43% even
on the exact shortcut!). By feeding earlier residual states through a compact
learned residual delta into the EXACT FROZEN W_gate[l] + b[l], we drop free
parameters dramatically and align zero-shot with the real decision boundary.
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
from n10b_train import EXPERT_BYTES, K, NE, NL, residency_eval, set_seed


def rms_renorm(x: torch.Tensor, target_gamma: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    r = x.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return x * r * target_gamma


def zero_shot_router_scores(x: torch.Tensor, W: torch.Tensor, B: torch.Tensor,
                            gamma_src: torch.Tensor | None = None,
                            gamma_tgt: torch.Tensor | None = None,
                            use_raw: bool = True) -> torch.Tensor:
    if not use_raw and gamma_src is not None and gamma_tgt is not None:
        raw = x / gamma_src.clamp(min=1e-4)
        x = rms_renorm(raw, gamma_tgt)
    elif gamma_tgt is not None:
        x = rms_renorm(x, gamma_tgt)
    return torch.sigmoid(F.linear(x, W)) + B


def recall_at_k(scores: np.ndarray, ids: np.ndarray, k: int = 10) -> tuple[float, float, float]:
    top1 = np.argmax(scores, axis=1)
    topk = np.argpartition(-scores, k, axis=1)[:, :k]
    t1 = 0
    tk = 0
    ex = 0
    for i in range(len(ids)):
        ts = set(ids[i].tolist())
        if int(top1[i]) in ts:
            t1 += 1
        h = len(ts & set(topk[i].tolist()))
        tk += h
        if h == len(ts):
            ex += 1
    n = len(ids)
    return t1 / n, tk / (n * K), ex / n


class FrozenRouterAdapter(nn.Module):
    """Compact residual adapter mapping earlier state(s) into the exact frozen router.

    Computes h_hat = alpha * x_base + delta(x_in), then sigmoid(W_gate @ rms(h_hat)*g) + b,
    plus an optional small low-rank logit residual.
    """
    def __init__(self, d_base: int, d_in: int, W_frozen: torch.Tensor, B_frozen: torch.Tensor,
                 gamma_tgt: torch.Tensor, kind: str = "lowrank_res", rank: int = 64,
                 use_logit_res: bool = False):
        super().__init__()
        self.register_buffer("W", W_frozen.clone())
        self.register_buffer("B", B_frozen.clone())
        self.register_buffer("gamma", gamma_tgt.clone())
        self.kind = kind
        self.use_logit_res = use_logit_res
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.temp = nn.Parameter(torch.tensor(1.0))
        if kind == "scale_only":
            self.scale = nn.Parameter(torch.ones(d_base))
            self.bias = nn.Parameter(torch.zeros(d_base))
        elif kind == "lowrank_res":
            self.down = nn.Linear(d_in, rank, bias=False)
            self.up = nn.Linear(rank, d_base, bias=True)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        elif kind == "two_linear_res":
            self.down = nn.Linear(d_in, rank)
            self.up = nn.Linear(rank, d_base)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        elif kind == "gated_res":
            self.wg = nn.Linear(d_in, rank)
            self.wu = nn.Linear(d_in, rank)
            self.wo = nn.Linear(rank, d_base)
            nn.init.zeros_(self.wo.weight)
            nn.init.zeros_(self.wo.bias)
        elif kind == "logit_lowrank":
            # Predict 512-d logit correction directly on top of frozen router zero-shot!
            self.ld = nn.Linear(d_in, rank, bias=False)
            self.lu = nn.Linear(rank, NE, bias=True)
            nn.init.zeros_(self.lu.weight)
            nn.init.zeros_(self.lu.bias)
        elif kind == "dual_res":
            # Residual in hidden space (into frozen W) + low-rank logit correction
            self.down = nn.Linear(d_in, rank)
            self.up = nn.Linear(rank, d_base)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
            self.ld = nn.Linear(d_in, 32, bias=False)
            self.lu = nn.Linear(32, NE, bias=True)
            nn.init.zeros_(self.lu.weight)
            nn.init.zeros_(self.lu.bias)
        else:
            raise ValueError(kind)

        if use_logit_res and kind not in ("logit_lowrank", "dual_res"):
            self.ld = nn.Linear(d_in, 32, bias=False)
            self.lu = nn.Linear(32, NE, bias=True)
            nn.init.zeros_(self.lu.weight)
            nn.init.zeros_(self.lu.bias)

    def forward(self, x_base: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        if self.kind == "scale_only":
            h = x_base * self.scale + self.bias
            logit = F.linear(h, self.W)
        elif self.kind == "lowrank_res":
            h = self.alpha * x_base + self.up(self.down(x_in))
            logit = F.linear(h, self.W)
        elif self.kind == "two_linear_res":
            h = self.alpha * x_base + self.up(F.silu(self.down(x_in)))
            logit = F.linear(h, self.W)
        elif self.kind == "gated_res":
            h = self.alpha * x_base + self.wo(F.silu(self.wg(x_in)) * self.wu(x_in))
            logit = F.linear(h, self.W)
        elif self.kind == "logit_lowrank":
            logit = F.linear(self.alpha * x_base, self.W) + self.lu(self.ld(x_in))
        elif self.kind == "dual_res":
            h = self.alpha * x_base + self.up(F.silu(self.down(x_in)))
            logit = F.linear(h, self.W) + self.lu(self.ld(x_in))
        score = torch.sigmoid(self.temp * logit) + self.B
        if self.use_logit_res and self.kind not in ("logit_lowrank", "dual_res"):
            score = score + self.lu(self.ld(x_in))
        return score


def adapter_loss(pred_score: torch.Tensor, true_ids: torch.Tensor, exact_scores: torch.Tensor | None = None,
                 exact_logits: torch.Tensor | None = None) -> torch.Tensor:
    B = pred_score.size(0)
    y_bin = torch.zeros_like(pred_score)
    y_bin.scatter_(1, true_ids, 1.0)
    pos = pred_score.gather(1, true_ids)
    neg = pred_score.masked_fill(y_bin > 0.5, -1e9)
    hard = neg.topk(48, dim=1).values
    min_pos = pos.min(dim=1, keepdim=True).values
    # Margin ranking loss directly optimizes exact top-10 separation in NemoChonk score space!
    rank_hard = F.relu(0.05 - (min_pos - hard)).mean()
    # Pairwise margin between all top-10 and top-12 hard negatives
    top_neg = hard[:, :12]
    rank_pair = F.relu(0.03 - (pos.unsqueeze(2) - top_neg.unsqueeze(1))).mean()
    loss = 10.0 * rank_hard + 5.0 * rank_pair
    if exact_logits is not None:
        # Distill exact router score surface (all 512 experts!) — ZERO extra labels needed!
        loss = loss + 25.0 * F.mse_loss(pred_score, exact_logits)
    elif exact_scores is not None:
        loss = loss + 2.0 * F.mse_loss(pos, exact_scores)
    return loss


def train_adapter(xb_tr, xi_tr, yi_tr, ex_tr, xb_va, xi_va, yi_va, xb_te, xi_te,
                  W_f, B_f, g_tgt, kind: str, rank: int, device, epochs: int = 60,
                  lr: float = 2e-3, wd: float = 1e-2, use_distill: bool = True):
    net = FrozenRouterAdapter(xb_tr.shape[1], xi_tr.shape[1], W_f, B_f, g_tgt,
                              kind=kind, rank=rank).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xb_tr_t = torch.from_numpy(xb_tr).to(device)
    xi_tr_t = torch.from_numpy(xi_tr).to(device)
    yi_tr_t = torch.from_numpy(yi_tr).to(device)
    ex_tr_t = torch.from_numpy(ex_tr).to(device) if (use_distill and ex_tr is not None) else None
    xb_va_t = torch.from_numpy(xb_va).to(device)
    xi_va_t = torch.from_numpy(xi_va).to(device)
    xb_te_t = torch.from_numpy(xb_te).to(device)
    xi_te_t = torch.from_numpy(xi_te).to(device)

    # Evaluate epoch 0 (zero-shot initialization!)
    net.eval()
    with torch.no_grad():
        va_sc = net(xb_va_t, xi_va_t).cpu().numpy()
    best_va = recall_at_k(va_sc, yi_va)[1]
    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xb_tr_t), device=device)
        for s in range(0, len(xb_tr_t), 256):
            idx = perm[s:s + 256]
            out = net(xb_tr_t[idx], xi_tr_t[idx])
            ex_b = ex_tr_t[idx] if ex_tr_t is not None else None
            loss = adapter_loss(out, yi_tr_t[idx], exact_logits=ex_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                va_sc = net(xb_va_t, xi_va_t).cpu().numpy()
            rec = recall_at_k(va_sc, yi_va)[1]
            if rec > best_va:
                best_va = rec
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    net.eval()
    with torch.no_grad():
        te_sc = net(xb_te_t, xi_te_t).cpu().numpy()
    return net, best_va, te_sc


def get_base_and_in(ds: NCH2Dataset, idx: np.ndarray, m: int, src_mode: str, h: int,
                    gamma_tgt: np.ndarray | None = None, gamma_src: np.ndarray | None = None):
    tgt_blk = int(ds.moe_blocks[m])
    if src_mode == "shortcut":
        xb = ds.read_single_row(idx, ds.short_row(m))
        return xb, xb
    if src_mode == "same_attn":
        xb = ds.read_single_row(idx, ds.attn_row(tgt_blk))
        return xb, xb
    if src_mode == "attn_prev_moe":
        sb = int(ds.moe_blocks[max(0, m - h)])
        xb = ds.read_single_row(idx, ds.attn_row(sb))
        return xb, xb
    if src_mode == "attn_prev_blk":
        sb = max(0, tgt_blk - h)
        xb = ds.read_single_row(idx, ds.attn_row(sb))
        return xb, xb
    if src_mode == "attn_mix_prev_blk":
        sb = max(0, tgt_blk - h)
        xa = ds.read_single_row(idx, ds.attn_row(sb))
        xm = ds.read_single_row(idx, ds.mix_row(sb))
        return xa, np.concatenate([xa, xm], axis=1)
    if src_mode == "attn_plus_prev_tok":
        sb = max(0, tgt_blk - h)
        xa = ds.read_single_row(idx, ds.attn_row(sb))
        prev = ds.prev_idx[idx]
        xp = np.zeros_like(xa)
        valid = prev >= 0
        if valid.any():
            xp[valid] = ds.read_single_row(prev[valid], ds.attn_row(tgt_blk))
        return xa, np.concatenate([xa, xp], axis=1)
    if src_mode == "attn_mix_plus_short_prev":
        # Everything available strictly BEFORE tgt_blk runs!
        sb = max(0, tgt_blk - h)
        xa = ds.read_single_row(idx, ds.attn_row(sb))
        xm = ds.read_single_row(idx, ds.mix_row(sb))
        parts = [xa, xm]
        if m - 1 >= 0:
            parts.append(ds.read_single_row(idx, ds.short_row(m - 1)))
        else:
            parts.append(np.zeros_like(xa))
        return xa, np.concatenate(parts, axis=1)
    if src_mode == "prev_tok_short":
        prev = ds.prev_idx[idx]
        xp = np.zeros((len(idx), ds.dim), dtype=np.float32)
        valid = prev >= 0
        if valid.any():
            xp[valid] = ds.read_single_row(prev[valid], ds.short_row(m))
        return xp, xp
    if src_mode == "early_blk2":
        xa = ds.read_single_row(idx, ds.attn_row(2))
        xm = ds.read_single_row(idx, ds.mix_row(2))
        return xa, np.concatenate([xa, xm], axis=1)
    raise ValueError(src_mode)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tag", default="full19")
    ap.add_argument("--router", type=Path, default=Path.home() / "bench/n10b/router_weights.npz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--mode", choices=("probe", "all28"), default="probe")
    args = ap.parse_args()

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    rz = np.load(args.router.expanduser())
    W_all = torch.from_numpy(rz["W"].astype(np.float32)).to(device)      # [28, 512, 3072]
    B_all = torch.from_numpy(rz["B"].astype(np.float32)).to(device)      # [28, 512]
    PN_all = rz["pre_exp_norm"].astype(np.float32)                       # [28, 3072]
    PN_t = torch.from_numpy(PN_all).to(device)

    d = args.data_dir.expanduser()
    ds = NCH2Dataset(d / f"{args.tag}.nch2", d / f"{args.tag}.nct1", d / f"{args.tag}.manifest.json")
    tr_idx = ds.split_indices("train")
    va_idx = ds.split_indices("val")
    te_idx = ds.split_indices("test")
    print(f"Loaded {args.tag}: tr={len(tr_idx)} va={len(va_idx)} te={len(te_idx)} device={device}", flush=True)

    # 1) ZERO-SHOT sanity check & horizon sweep across ALL 28 layers!
    print("\n=== ZERO-SHOT EXACT ROUTER REUSE (0 trained params!) ===", flush=True)
    zs_summary = {}
    for label, src_mode, h in [
        ("shortcut (EXACT CHECK)", "shortcut", 0),
        ("same_attn (blk l)", "same_attn", 0),
        ("attn_prev_blk h=1", "attn_prev_blk", 1),
        ("attn_prev_blk h=2", "attn_prev_blk", 2),
        ("attn_prev_blk h=4", "attn_prev_blk", 4),
        ("attn_prev_blk h=8", "attn_prev_blk", 8),
        ("attn_prev_moe h=1", "attn_prev_moe", 1),
        ("attn_prev_moe h=2", "attn_prev_moe", 2),
        ("attn_prev_moe h=4", "attn_prev_moe", 4),
        ("prev_tok_short", "prev_tok_short", 0),
        ("early_blk2", "early_blk2", 0),
    ]:
        t1s, t10s, exs = [], [], []
        for m in range(NL):
            xb, _ = get_base_and_in(ds, te_idx, m, src_mode, h)
            with torch.no_grad():
                xt = torch.from_numpy(xb).to(device)
                sc = (torch.sigmoid(F.linear(xt, W_all[m])) + B_all[m]).cpu().numpy()
            t1, t10, ex = recall_at_k(sc, ds.ids[te_idx, m])
            t1s.append(t1); t10s.append(t10); exs.append(ex)
        zs_summary[label] = {
            "top1": round(float(np.mean(t1s)), 4),
            "recall_at_10": round(float(np.mean(t10s)), 4),
            "exact_match": round(float(np.mean(exs)), 4),
        }
        print(f"  {label:24s} | top1={np.mean(t1s):.4f} te@10={np.mean(t10s):.4f} exact={np.mean(exs):.4f}", flush=True)

    # Also print per-layer zero-shot h=1 attn_prev_blk vs shortcut check
    per_l = []
    for m in range(NL):
        xb, _ = get_base_and_in(ds, te_idx, m, "attn_prev_blk", 1)
        with torch.no_grad():
            sc = (torch.sigmoid(F.linear(torch.from_numpy(xb).to(device), W_all[m])) + B_all[m]).cpu().numpy()
        _, t10, _ = recall_at_k(sc, ds.ids[te_idx, m])
        per_l.append((int(ds.moe_blocks[m]), round(t10, 3)))
    print("  per-layer ZS h=1(blk): ", per_l, flush=True)

    if args.mode == "probe":
        print("\n=== FROZEN-ROUTER LEARNED RESIDUAL ADAPTERS (5 probe layers: m=4,8,14,20,25) ===", flush=True)
        probe_layers = [4, 8, 14, 20, 25]
        # Precompute exact router scores on train set for dense 512-d logit distillation!
        ex_tr_map = {}
        for m in probe_layers:
            sh = ds.read_single_row(tr_idx, ds.short_row(m))
            with torch.no_grad():
                ex_tr_map[m] = (torch.sigmoid(F.linear(torch.from_numpy(sh).to(device), W_all[m])) + B_all[m]).cpu().numpy()

        exps = [
            ("h1_blk_scale_only", "attn_prev_blk", 1, "scale_only", 64, True),
            ("h1_blk_lowrank64", "attn_prev_blk", 1, "lowrank_res", 64, True),
            ("h1_blk_two_lin128", "attn_prev_blk", 1, "two_linear_res", 128, True),
            ("h1_blk_gated128", "attn_prev_blk", 1, "gated_res", 128, True),
            ("h1_blk_logit_lr64", "attn_prev_blk", 1, "logit_lowrank", 64, True),
            ("h1_blk_dual128", "attn_prev_blk", 1, "dual_res", 128, True),
            ("h1_blkmix_dual128", "attn_mix_prev_blk", 1, "dual_res", 128, True),
            ("h1_blkmixsh_dual128", "attn_mix_plus_short_prev", 1, "dual_res", 128, True),
            ("h1_blk_nodistill", "attn_mix_prev_blk", 1, "two_linear_res", 128, False),
            ("h1_temp_dual128", "attn_plus_prev_tok", 1, "dual_res", 128, True),
            ("h2_blk_dual128", "attn_mix_prev_blk", 2, "dual_res", 128, True),
            ("h2_moe_dual128", "attn_mix_prev_blk", 2, "two_linear_res", 128, True),
            ("h4_blk_dual128", "attn_mix_prev_blk", 4, "dual_res", 128, True),
            ("h4_moe_lowrank64", "attn_prev_moe", 4, "lowrank_res", 64, True),
            ("early_blk2_dual128", "early_blk2", 0, "dual_res", 128, True),
            ("prevtok_dual128", "prev_tok_short", 0, "dual_res", 128, True),
        ]
        results = {"zero_shot": zs_summary, "per_layer_zs_h1_blk": per_l, "adapters": []}
        for name, src_mode, h, kind, rank, dist in exps:
            t0 = time.time()
            te_sc_list, te_id_list, va_recs = [], [], []
            for m in probe_layers:
                xb_tr, xi_tr = get_base_and_in(ds, tr_idx, m, src_mode, h)
                xb_va, xi_va = get_base_and_in(ds, va_idx, m, src_mode, h)
                xb_te, xi_te = get_base_and_in(ds, te_idx, m, src_mode, h)
                _, va_r, te_sc = train_adapter(
                    xb_tr, xi_tr, ds.ids[tr_idx, m], ex_tr_map[m],
                    xb_va, xi_va, ds.ids[va_idx, m],
                    xb_te, xi_te, W_all[m], B_all[m], PN_t[m],
                    kind=kind, rank=rank, device=device, epochs=args.epochs, use_distill=dist,
                )
                va_recs.append(va_r)
                te_sc_list.append(te_sc)
                te_id_list.append(ds.ids[te_idx, m])
            te_scores = np.stack(te_sc_list, axis=1)
            te_ids = np.stack(te_id_list, axis=1)
            ev = residency_eval(te_scores, te_ids, probe_layers, ds.req_ids[te_idx],
                                gpu_cap=int(1725 * len(probe_layers) / 28),
                                host_cap=int(3357 * len(probe_layers) / 28),
                                tau_list=(-1e9, 0.2, 0.35, 0.45, 0.55, 0.65, 0.75))
            best_t = max(ev["abstention"], key=lambda x: x["net_mb_tok"])
            dt = time.time() - t0
            rec = {
                "name": name, "src": src_mode, "h": h, "kind": kind, "rank": rank, "distill": dist,
                "val_recall_at_10": round(float(np.mean(va_recs)), 4),
                "elapsed_s": round(dt, 1),
                **ev,
            }
            results["adapters"].append(rec)
            print(
                f"  {name:22s} | val={rec['val_recall_at_10']:.4f} "
                f"top1={rec['top1_acc']:.4f} te@10={rec['recall_at_10']:.4f} te@16={rec['recall_at_16']:.4f} "
                f"ex={rec['exact_match']:.4f} | ssd_rec={best_t['useful_ssd_recall']:.3f} "
                f"prec={best_t['ssd_precision']:.3f} net={best_t['net_mb_tok']:+.2f}MB/t ({dt:.1f}s)",
                flush=True,
            )
        out_p = out / f"{args.tag}_router_oracle_probe.json"
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Wrote {out_p}", flush=True)
    else:
        # ALL 28 layers deployable checkpoint with h=1 attn_mix_prev_blk -> dual/two_linear_res!
        # Also evaluate exact zero-shot h=1, h=2, h=4 through residency_eval!
        t0 = time.time()
        all_te_sc = np.zeros((len(te_idx), NL, NE), dtype=np.float32)
        all_va = []
        export = {}
        for m in range(NL):
            sh = ds.read_single_row(tr_idx, ds.short_row(m))
            with torch.no_grad():
                ex_tr = (torch.sigmoid(F.linear(torch.from_numpy(sh).to(device), W_all[m])) + B_all[m]).cpu().numpy()
            xb_tr, xi_tr = get_base_and_in(ds, tr_idx, m, "attn_mix_prev_blk", 1)
            xb_va, xi_va = get_base_and_in(ds, va_idx, m, "attn_mix_prev_blk", 1)
            xb_te, xi_te = get_base_and_in(ds, te_idx, m, "attn_mix_prev_blk", 1)
            net, va_r, te_sc = train_adapter(
                xb_tr, xi_tr, ds.ids[tr_idx, m], ex_tr,
                xb_va, xi_va, ds.ids[va_idx, m],
                xb_te, xi_te, W_all[m], B_all[m], PN_t[m],
                kind="two_linear_res", rank=128, device=device, epochs=args.epochs, use_distill=True,
            )
            all_te_sc[:, m, :] = te_sc
            all_va.append(va_r)
            export[f"m{m}_alpha"] = np.array([float(net.alpha.item())], dtype=np.float32)
            export[f"m{m}_temp"] = np.array([float(net.temp.item())], dtype=np.float32)
            export[f"m{m}_w1"] = net.down.weight.detach().cpu().numpy().astype(np.float16)
            export[f"m{m}_b1"] = net.down.bias.detach().cpu().numpy().astype(np.float32)
            export[f"m{m}_w2"] = net.up.weight.detach().cpu().numpy().astype(np.float16)
            export[f"m{m}_b2"] = net.up.bias.detach().cpu().numpy().astype(np.float32)
            t1, t10, ex = recall_at_k(te_sc, ds.ids[te_idx, m])
            print(f"  m={m:2d} (blk {int(ds.moe_blocks[m]):2d}) val@10={va_r:.4f} te@10={t10:.4f} top1={t1:.4f} ex={ex:.4f}", flush=True)

        ev = residency_eval(all_te_sc, ds.ids[te_idx], list(range(NL)), ds.req_ids[te_idx],
                            gpu_cap=1725, host_cap=3357,
                            tau_list=(-1e9, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75))
        ckpt = out / f"{args.tag}_all28_frozen_router_h1.npz"
        np.savez(ckpt, moe_blocks=ds.moe_blocks, dim=ds.dim, rank=128, **export)
        np.save(out / f"{args.tag}_all28_frozen_router_h1_te_scores.npy", all_te_sc)
        res = {"val_mean_recall_at_10": round(float(np.mean(all_va)), 4), "elapsed_s": round(time.time() - t0, 1), **ev}
        (out / f"{args.tag}_all28_frozen_router_h1.json").write_text(json.dumps(res, indent=2))
        print(f"\nALL28 DONE: val={res['val_mean_recall_at_10']:.4f} te@10={res['recall_at_10']:.4f} "
              f"te@16={res['recall_at_16']:.4f} top1={res['top1_acc']:.4f} exact={res['exact_match']:.4f}", flush=True)
        for row in ev["abstention"]:
            print("  tau:", row, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
