#!/usr/bin/env python3
"""P2: Configurable, resumable, nested-budget N10-R training pipeline for N10-E.

Features:
  - Reuses existing ~/bench/n10b/data/full19 + any N10-E compacted shards (flags=5 or 7)
    via disk-backed np.memmap (bounded RAM even at 80K+ tokens).
  - Strictly excludes degenerate sessions from training and asserts zero session leakage
    across train / val / test_fixed / test_legacy.
  - Nested deterministic training budgets (e.g. 1K, 2K, 5K, 10K, 20K, 40K, 80K tokens):
    smaller budgets are exact prefixes of larger shuffled-by-session budgets.
  - Identical architectures across budgets for controlled scaling curves:
    scale_only (0.69 MB) and scale_lr (22.71 MB at rank=64), optional scale_lr_silu.
  - Horizons h=1, 2, 3, 4 (plus optional zero-sync --prevmoe mode).
  - Mixed precision (bf16 on SM86 CUDA), early stopping, deterministic seeds,
    best-validation checkpoint selection, automatic resume, and .n10r binary export.
  - Never modifies NemoChonk model weights (reads router_weights.npz read-only).
"""

from __future__ import annotations

import argparse
import hashlib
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
from n10b_oracle_v2 import ResidualRouterOracle, loss_fn
from n10b_train import NL, NE, K, set_seed
from n10e_prompts import is_degenerate


def fast_topk_recall(scores: np.ndarray, true_ids: np.ndarray) -> tuple[float, float, float, float]:
    """Vectorized top-1, recall@10, recall@16, exact_match on [N, 512] vs [N, 10]."""
    N = scores.shape[0]
    if N == 0:
        return 0.0, 0.0, 0.0, 0.0
    top1 = np.argmax(scores, axis=1)
    top10 = np.argpartition(-scores, 10, axis=1)[:, :10]
    top16 = np.argpartition(-scores, 16, axis=1)[:, :16]
    t1 = float(np.any(true_ids == top1[:, None], axis=1).mean())
    h10 = (top10[:, :, None] == true_ids[:, None, :]).any(axis=2).sum(axis=1)
    h16 = (top16[:, :, None] == true_ids[:, None, :]).any(axis=2).sum(axis=1)
    return t1, float(h10.mean() / K), float(h16.mean() / K), float((h10 == K).mean())


class MultiShardDataset:
    """Disk-backed concatenation of NCH2Dataset shards with strict split & degeneracy metadata."""

    def __init__(self, data_dir: Path | None, full19_dir: Path | None = None,
                 include_full19: bool = True):
        self.shards: list[NCH2Dataset] = []
        self.shard_tags: list[str] = []
        self.samples: list[dict] = []  # flat index metadata (no hidden states in RAM!)
        self.dim = 0
        self.n_blocks = 0
        self.n_moe = 0
        self.moe_blocks: np.ndarray | None = None

        sources: list[tuple[str, Path, Path, Path]] = []
        if include_full19 and full19_dir and (full19_dir / "full19.nch2").exists():
            sources.append((
                "full19",
                full19_dir / "full19.nch2",
                full19_dir / "full19.nct1",
                full19_dir / "full19.manifest.json",
            ))

        if data_dir and (data_dir / "dataset_manifest.json").exists():
            man = json.loads((data_dir / "dataset_manifest.json").read_text())
            for sh in man.get("shards", []):
                if sh.get("status") == "ok" and Path(sh["nch2"]).exists() and Path(sh["nct1"]).exists():
                    sources.append((sh["shard_id"], Path(sh["nch2"]), Path(sh["nct1"]), Path(sh["manifest"])))

        if not sources:
            raise FileNotFoundError("No NCH2 shards found.")

        for tag, nch2_p, nct1_p, man_p in sources:
            ds = NCH2Dataset(nch2_p, nct1_p, man_p)
            if self.dim == 0:
                self.dim = ds.dim
                self.n_blocks = ds.n_blocks
                self.n_moe = ds.n_moe
                self.moe_blocks = ds.moe_blocks.copy()
            elif ds.dim != self.dim or ds.n_blocks != self.n_blocks or ds.n_moe != self.n_moe:
                raise ValueError(f"Shard {tag} geometry mismatch")

            man_obj = json.loads(man_p.read_text()) if man_p.exists() else {}
            sess_by_name = {s["name"]: s for s in man_obj.get("sessions", [])}

            s_idx = len(self.shards)
            self.shards.append(ds)
            self.shard_tags.append(tag)

            # Map local token index -> session metadata
            local_tok_in_sess: dict[int, int] = {}
            for i in range(len(ds)):
                rid = int(ds.req_ids[i])
                sname = ds.name_of_req.get(rid, f"req_{rid}")
                split = ds.split_of_req.get(rid, "unknown")
                if tag == "full19" and split == "test":
                    split = "test_legacy"
                smeta = sess_by_name.get(sname, {})
                if "degenerate" in smeta:
                    deg = bool(smeta["degenerate"])
                else:
                    toks = smeta.get("tokens", [])
                    deg, _ = is_degenerate(toks) if toks else (sname == "te_agent", 0.0)
                t_pos = local_tok_in_sess.get(rid, 0)
                local_tok_in_sess[rid] = t_pos + 1
                self.samples.append({
                    "shard_idx": s_idx,
                    "local_idx": i,
                    "session_uid": f"{tag}:{sname}",
                    "name": sname,
                    "split": split,
                    "domain": smeta.get("domain", "unknown"),
                    "prompt_hash": smeta.get("prompt_hash", ""),
                    "degenerate": deg,
                    "transition_hint": bool(smeta.get("transition_hint", False)),
                    "tok_in_session": t_pos,
                    "req_id": rid,
                })

        self.ids = np.concatenate([ds.ids for ds in self.shards], axis=0)
        self.scores = np.concatenate([ds.scores for ds in self.shards], axis=0)
        self._verify_splits()

    def _verify_splits(self) -> None:
        hash_split: dict[str, str] = {}
        for s in self.samples:
            h = s["prompt_hash"]
            if not h:
                continue
            sp = s["split"]
            if h in hash_split and hash_split[h] != sp:
                raise ValueError(f"Leakage: prompt_hash={h} in both {hash_split[h]} and {sp}")
            hash_split[h] = sp

    def select_indices(self, split: str, clean_only: bool = True) -> np.ndarray:
        return np.array([
            i for i, s in enumerate(self.samples)
            if s["split"] == split and (not clean_only or not s["degenerate"])
        ], dtype=np.int64)

    def split_summary(self) -> dict:
        out: dict[str, dict] = {}
        for s in self.samples:
            sp = s["split"]
            rec = out.setdefault(sp, {"tokens_all": 0, "tokens_clean": 0, "sessions": set(), "domains": set()})
            rec["tokens_all"] += 1
            if not s["degenerate"]:
                rec["tokens_clean"] += 1
            rec["sessions"].add(s["session_uid"])
            rec["domains"].add(s["domain"])
        return {
            sp: {
                "tokens_all": v["tokens_all"],
                "tokens_clean": v["tokens_clean"],
                "n_sessions": len(v["sessions"]),
                "domains": sorted(v["domains"]),
            }
            for sp, v in sorted(out.items())
        }

    def read_attn_row(self, global_indices: np.ndarray, block_idx: int) -> np.ndarray:
        out = np.empty((len(global_indices), self.dim), dtype=np.float32)
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for pos, gi in enumerate(global_indices.tolist()):
            s = self.samples[gi]
            by_shard.setdefault(s["shard_idx"], []).append((pos, s["local_idx"]))
        for s_idx, pairs in by_shard.items():
            ds = self.shards[s_idx]
            out_pos = np.array([p[0] for p in pairs], dtype=np.int64)
            loc_idx = np.array([p[1] for p in pairs], dtype=np.int64)
            out[out_pos] = ds.read_single_row(loc_idx, ds.attn_row(block_idx))
        return out

    def read_short_row(self, global_indices: np.ndarray, moe_idx: int) -> np.ndarray:
        out = np.empty((len(global_indices), self.dim), dtype=np.float32)
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for pos, gi in enumerate(global_indices.tolist()):
            s = self.samples[gi]
            by_shard.setdefault(s["shard_idx"], []).append((pos, s["local_idx"]))
        for s_idx, pairs in by_shard.items():
            ds = self.shards[s_idx]
            out_pos = np.array([p[0] for p in pairs], dtype=np.int64)
            loc_idx = np.array([p[1] for p in pairs], dtype=np.int64)
            out[out_pos] = ds.read_single_row(loc_idx, ds.short_row(moe_idx))
        return out

    def make_nested_train_order(self, train_indices: np.ndarray, seed: int = 0) -> np.ndarray:
        """Shuffle independent train sessions deterministically so budget prefixes stay balanced."""
        rng = np.random.default_rng(seed)
        by_sess: dict[str, list[int]] = {}
        for gi in train_indices.tolist():
            by_sess.setdefault(self.samples[gi]["session_uid"], []).append(gi)
        sess_keys = sorted(by_sess.keys())
        rng.shuffle(sess_keys)
        ordered: list[int] = []
        for k in sess_keys:
            ordered.extend(by_sess[k])
        return np.array(ordered, dtype=np.int64)


def fit_layer_amp(
    x_tr: np.ndarray, h_tr: np.ndarray, y_tr: np.ndarray,
    x_va: np.ndarray, y_va: np.ndarray,
    W_f: torch.Tensor, B_f: torch.Tensor,
    kind: str, rank: int, device: torch.device,
    epochs: int = 80, batch_size: int = 256, lr: float = 3e-3, wd: float = 2e-2,
    w_hid: float = 0.5, patience: int = 18, use_amp: bool = True,
) -> tuple[ResidualRouterOracle, float, int]:
    """Train one MoE layer adapter with early stopping, best-val selection, and bf16 AMP."""
    net = ResidualRouterOracle(x_tr.shape[1], W_f, B_f, kind=kind, rank=rank).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    xt = torch.from_numpy(x_tr).to(device)
    ht = torch.from_numpy(h_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    with torch.no_grad():
        st = torch.sigmoid(F.linear(ht, W_f)) + B_f
    xv = torch.from_numpy(x_va).to(device)

    amp_enabled = bool(use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16

    net.eval()
    with torch.no_grad():
        _, vsc = net(xv)
    best_va = fast_topk_recall(vsc.float().cpu().numpy(), y_va)[1]
    best_ep = 0
    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    stale = 0

    n = len(xt)
    bs = min(batch_size, max(16, n))
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                hh, psc = net(xt[idx])
                loss = loss_fn(hh.float(), psc.float(), ht[idx].float(), st[idx].float(), yt[idx], w_hid=w_hid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            net.eval()
            with torch.no_grad():
                _, vsc = net(xv)
            rec = fast_topk_recall(vsc.float().cpu().numpy(), y_va)[1]
            if rec > best_va + 1e-5:
                best_va = rec
                best_ep = ep
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 5
                if patience > 0 and stale >= patience and ep >= 20:
                    break

    net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    net.eval()
    return net, best_va, best_ep


def export_n10r(path: Path, kind: str, dim: int, rank: int, h: int,
                src_blks: np.ndarray, moe_blocks: np.ndarray, weights: dict[str, np.ndarray]) -> None:
    kid = 0 if kind == "scale_only" else 1
    tmp = path.with_suffix(".tmp.n10r")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<4sIIIIIII", b"N10R", 1, kid, dim, rank if kid == 1 else 0, len(moe_blocks), h, 0))
        f.write(src_blks.astype(np.int32).tobytes())
        f.write(moe_blocks.astype(np.int32).tobytes())
        for m in range(len(moe_blocks)):
            f.write(weights[f"m{m}_scale"].astype(np.float32).tobytes())
            f.write(weights[f"m{m}_bias"].astype(np.float32).tobytes())
            f.write(weights[f"m{m}_temp"].astype(np.float32).tobytes())
            if kid == 1:
                f.write(weights[f"m{m}_down"].astype(np.float16).tobytes())
                f.write(weights[f"m{m}_up"].astype(np.float16).tobytes())
    tmp.replace(path)


def run_single_config(
    mds: MultiShardDataset,
    W_all: torch.Tensor,
    B_all: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    eval_splits: dict[str, np.ndarray],
    budget: int,
    h: int,
    kind: str,
    rank: int,
    prevmoe: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    w_hid: float,
    patience: int,
    seed: int,
    use_amp: bool,
    out_dir: Path,
    device: torch.device,
    force: bool = False,
) -> dict:
    mode_tag = f"prev{h}moe" if prevmoe else f"h{h}"
    run_id = f"b{budget}_{mode_tag}_{kind}_r{rank}_s{seed}"
    run_dir = out_dir / run_id
    meta_p = run_dir / "metrics.json"
    bin_p = run_dir / f"{run_id}.n10r"

    if not force and meta_p.exists() and (bin_p.exists() or kind == "scale_lr_silu"):
        try:
            existing = json.loads(meta_p.read_text())
            if existing.get("status") == "ok" and existing.get("n_train") == int(len(tr_idx)):
                print(f"  [resume skip] {run_id} (val@10={existing['val_recall_at_10']:.4f})", flush=True)
                return existing
        except Exception:
            pass

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_layer_dir = run_dir / "layers"
    ckpt_layer_dir.mkdir(exist_ok=True)

    set_seed(seed)
    t0 = time.time()
    assert mds.moe_blocks is not None
    if prevmoe:
        src_blks = np.array([int(mds.moe_blocks[max(0, m - h)]) for m in range(NL)], dtype=np.int32)
    else:
        src_blks = np.array([max(0, int(b) - h) for b in mds.moe_blocks], dtype=np.int32)

    weights: dict[str, np.ndarray] = {}
    layer_metrics = []
    val_scores = np.zeros((len(va_idx), NL, NE), dtype=np.float16)
    eval_scores = {sp: np.zeros((len(idx), NL, NE), dtype=np.float16) for sp, idx in eval_splits.items() if len(idx) > 0}

    for m in range(NL):
        sb = int(src_blks[m])
        layer_pt = ckpt_layer_dir / f"m{m:02d}.npz"
        x_va = mds.read_attn_row(va_idx, sb)

        if not force and layer_pt.exists():
            lz = np.load(layer_pt)
            best_va = float(lz["best_va"])
            best_ep = int(lz["best_ep"])
            for key in ("scale", "bias", "temp", "down", "up"):
                if key in lz:
                    weights[f"m{m}_{key}"] = lz[key]
            # Recompute eval scores from checkpointed weights
            net = ResidualRouterOracle(mds.dim, W_all[m], B_all[m], kind=kind, rank=rank).to(device)
            with torch.no_grad():
                t_val = float(lz["temp"][0])
                net.temp.fill_(t_val)
                net.scale.copy_(torch.from_numpy(lz["scale"] / max(t_val, 1e-6)).to(device))
                net.bias.copy_(torch.from_numpy(lz["bias"] / max(t_val, 1e-6)).to(device))
                if kind in ("scale_lr", "scale_lr_silu"):
                    net.down.weight.copy_(torch.from_numpy(lz["down"].astype(np.float32)).to(device))
                    net.up.weight.copy_(torch.from_numpy(lz["up"].astype(np.float32) / max(t_val, 1e-6)).to(device))
            net.eval()
        else:
            x_tr = mds.read_attn_row(tr_idx, sb)
            h_tr = mds.read_short_row(tr_idx, m)
            net, best_va, best_ep = fit_layer_amp(
                x_tr, h_tr, mds.ids[tr_idx, m], x_va, mds.ids[va_idx, m],
                W_all[m], B_all[m], kind=kind, rank=rank, device=device,
                epochs=epochs, batch_size=batch_size, lr=lr, wd=wd,
                w_hid=w_hid, patience=patience, use_amp=use_amp,
            )
            t_val = float(net.temp.item())
            sc_w = (net.scale.detach().cpu().numpy() * t_val).astype(np.float32)
            bi_w = (net.bias.detach().cpu().numpy() * t_val).astype(np.float32)
            tp_w = np.array([t_val], dtype=np.float32)
            weights[f"m{m}_scale"] = sc_w
            weights[f"m{m}_bias"] = bi_w
            weights[f"m{m}_temp"] = tp_w
            save_d = {"scale": sc_w, "bias": bi_w, "temp": tp_w, "best_va": np.array([best_va]), "best_ep": np.array([best_ep])}
            if kind in ("scale_lr", "scale_lr_silu"):
                dn_w = net.down.weight.detach().cpu().numpy().astype(np.float16)
                up_w = (net.up.weight.detach().cpu().numpy() * t_val).astype(np.float16)
                weights[f"m{m}_down"] = dn_w
                weights[f"m{m}_up"] = up_w
                save_d["down"] = dn_w
                save_d["up"] = up_w
            np.savez(layer_pt, **save_d)

        with torch.no_grad():
            _, vsc = net(torch.from_numpy(x_va).to(device))
            vsc_np = vsc.float().cpu().numpy()
        val_scores[:, m, :] = vsc_np.astype(np.float16)
        vt1, vt10, vt16, vex = fast_topk_recall(vsc_np, mds.ids[va_idx, m])

        lrec = {"m": m, "blk": int(mds.moe_blocks[m]), "src_blk": sb, "best_ep": best_ep,
                "val_top1": round(vt1, 4), "val_r10": round(vt10, 4), "val_r16": round(vt16, 4)}
        for sp, idx in eval_splits.items():
            if len(idx) == 0:
                continue
            xe = mds.read_attn_row(idx, sb)
            with torch.no_grad():
                _, esc = net(torch.from_numpy(xe).to(device))
                esc_np = esc.float().cpu().numpy()
            eval_scores[sp][:, m, :] = esc_np.astype(np.float16)
            et1, et10, et16, _ = fast_topk_recall(esc_np, mds.ids[idx, m])
            lrec[f"{sp}_r10"] = round(et10, 4)
        layer_metrics.append(lrec)

    # Export .n10r binary (for scale_only / scale_lr which C++ runtime loads directly)
    bin_mb = 0.0
    if kind in ("scale_only", "scale_lr"):
        export_n10r(bin_p, kind, mds.dim, rank, h, src_blks, mds.moe_blocks, weights)
        bin_mb = round(bin_p.stat().st_size / 1e6, 2)

    # Save fp16 score tensors for fast downstream P4 evaluation (calibration, sweeps, transitions)
    scores_dir = run_dir / "scores"
    scores_dir.mkdir(exist_ok=True)
    np.save(scores_dir / "val.npy", val_scores)
    for sp, arr in eval_scores.items():
        np.save(scores_dir / f"{sp}.npy", arr)

    # Aggregate metrics
    v_all = fast_topk_recall(val_scores.astype(np.float32).reshape(-1, NE), mds.ids[va_idx].reshape(-1, K))
    split_metrics = {}
    for sp, arr in eval_scores.items():
        idx = eval_splits[sp]
        m_sp = fast_topk_recall(arr.astype(np.float32).reshape(-1, NE), mds.ids[idx].reshape(-1, K))
        split_metrics[sp] = {
            "n_tokens": int(len(idx)),
            "top1_acc": round(m_sp[0], 4),
            "recall_at_10": round(m_sp[1], 4),
            "recall_at_16": round(m_sp[2], 4),
            "exact_match": round(m_sp[3], 4),
        }

    # Remove per-layer scratch npz after final .n10r + scores saved? Keep for scale_only/scale_lr resume clarity; tiny (<25 MB)
    result = {
        "status": "ok",
        "run_id": run_id,
        "budget": int(budget),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "horizon": int(h),
        "prevmoe": bool(prevmoe),
        "kind": kind,
        "rank": int(rank),
        "seed": int(seed),
        "amp_bf16": bool(use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()),
        "batch_size": int(batch_size),
        "epochs_max": int(epochs),
        "val_top1_acc": round(v_all[0], 4),
        "val_recall_at_10": round(v_all[1], 4),
        "val_recall_at_16": round(v_all[2], 4),
        "val_exact_match": round(v_all[3], 4),
        "eval_splits": split_metrics,
        "bin": str(bin_p) if kind in ("scale_only", "scale_lr") else None,
        "bin_mb": bin_mb,
        "elapsed_s": round(time.time() - t0, 1),
        "per_layer": layer_metrics,
    }
    tmp_m = meta_p.with_suffix(".tmp.json")
    tmp_m.write_text(json.dumps(result, indent=2))
    tmp_m.replace(meta_p)

    sp_str = " ".join(f"{sp}@10={v['recall_at_10']:.4f}" for sp, v in split_metrics.items())
    print(f"  [done] {run_id:28s} | n_tr={len(tr_idx):5d} val@10={result['val_recall_at_10']:.4f} "
          f"top1={result['val_top1_acc']:.4f} | {sp_str} | {result['elapsed_s']:.1f}s", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=None, help="N10-E collected data dir")
    ap.add_argument("--full19-dir", type=Path, default=Path.home() / "bench/n10b/data")
    ap.add_argument("--no-reuse-full19", action="store_true")
    ap.add_argument("--router", type=Path, default=Path.home() / "bench/n10b/router_weights.npz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--budgets", nargs="+", type=int, default=[1000, 2000, 5000, 10000, 20000, 40000, 80000])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", choices=("scale_only", "scale_lr", "scale_lr_silu"),
                    default=["scale_only", "scale_lr"])
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--prevmoe", action="store_true", help="Use zero-sync prev_k_moe_blk source instead of blk-h")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--w-hid", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--include-full-avail", action="store_true",
                    help="Also train one run at exact max available clean train tokens")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mds = MultiShardDataset(
        data_dir=args.data_dir.expanduser() if args.data_dir else None,
        full19_dir=args.full19_dir.expanduser(),
        include_full19=not args.no_reuse_full19,
    )
    summary = mds.split_summary()
    print("[n10e_train] dataset summary:", json.dumps(summary, indent=2), flush=True)

    tr_all = mds.select_indices("train", clean_only=True)
    va_all = mds.select_indices("val", clean_only=True)
    if len(tr_all) < 64 or len(va_all) < 16:
        raise RuntimeError(f"Insufficient train/val tokens: train={len(tr_all)} val={len(va_all)}")

    eval_splits: dict[str, np.ndarray] = {}
    tf = mds.select_indices("test_fixed", clean_only=True)
    tl_clean = mds.select_indices("test_legacy", clean_only=True)
    tl_all = mds.select_indices("test_legacy", clean_only=False)
    if len(tf) > 0:
        eval_splits["test_fixed"] = tf
    if len(tl_clean) > 0:
        eval_splits["test_legacy_clean"] = tl_clean
    if len(tl_all) > 0 and len(tl_all) != len(tl_clean):
        eval_splits["test_legacy_all"] = tl_all

    # Build deterministic nested training order
    nested_tr = mds.make_nested_train_order(tr_all, seed=args.seed)
    avail = len(nested_tr)
    run_budgets = [b for b in sorted(set(args.budgets)) if b <= avail]
    if args.include_full_avail and avail not in run_budgets:
        run_budgets.append(avail)
    if not run_budgets:
        run_budgets = [avail]

    print(f"[n10e_train] device={device} amp_bf16={not args.no_amp and torch.cuda.is_bf16_supported()} "
          f"avail_train={avail} budgets={run_budgets} horizons={args.horizons} variants={args.variants}", flush=True)

    rz = np.load(args.router.expanduser())
    W_all = torch.from_numpy(rz["W"].astype(np.float32)).to(device)
    B_all = torch.from_numpy(rz["B"].astype(np.float32)).to(device)

    all_results = []
    for b in run_budgets:
        sub_tr = nested_tr[:b]
        for h in args.horizons:
            for kind in args.variants:
                rnk = args.rank if kind in ("scale_lr", "scale_lr_silu") else 0
                res = run_single_config(
                    mds=mds, W_all=W_all, B_all=B_all,
                    tr_idx=sub_tr, va_idx=va_all, eval_splits=eval_splits,
                    budget=b, h=h, kind=kind, rank=rnk, prevmoe=args.prevmoe,
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, wd=args.wd,
                    w_hid=args.w_hid, patience=args.patience, seed=args.seed,
                    use_amp=not args.no_amp, out_dir=out_dir, device=device, force=args.force,
                )
                all_results.append(res)

    idx_p = out_dir / "training_index.json"
    idx_p.write_text(json.dumps({
        "dataset_summary": summary,
        "avail_train_clean": avail,
        "budgets_run": run_budgets,
        "horizons": args.horizons,
        "variants": args.variants,
        "rank": args.rank,
        "prevmoe": args.prevmoe,
        "seed": args.seed,
        "runs": [{k: v for k, v in r.items() if k != "per_layer"} for r in all_results],
    }, indent=2))
    print(f"[n10e_train] wrote {idx_p} ({len(all_results)} runs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
