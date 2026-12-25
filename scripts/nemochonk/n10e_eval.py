#!/usr/bin/env python3
"""P3+P4: Comprehensive N10-R evaluation, calibration, learning curves & diagnostics.

Evaluates trained checkpoints across:
  - recall@10, recall@16, top-1 accuracy, exact match
  - useful nonresident expert recall (host + SSD) and useful SSD recall
  - SSD-miss prediction precision & recall across threshold sweep (tau)
  - wasted prefetch traffic (MB/tok) and net saved MB/tok
  - deadline satisfaction per horizon (h=1..4) under measured RTX 3060 / NNS1 rates
  - predictor inference overhead (microbenchmarked GPU forward pass us/layer & ms/tok)
  - generalization across unseen sessions (per-session & per-domain)
  - performance across topic transitions (first 32 tokens / mid-pivot vs steady-state)
  - confidence calibration (ECE, Brier score, reliability bins)

Generates:
  - evaluation_report.json
  - learning_curves.csv
  - learning_curves.svg (pure Python SVG, no matplotlib dependency)
  - diagnostic_report.md (automatic P3 expansion vs saturation classification)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from n10b_oracle_v2 import ResidualRouterOracle
from n10b_train import EXPERT_BYTES, K, NE, NL
from n10e_train import MultiShardDataset, fast_topk_recall

# Measured hardware anchors from N10-C (RTX 3060 SM86 + NNS1 Foxin NVMe)
LAYER_COMPUTE_MS = 1.15
EXPERT_SSD_MS = (EXPERT_BYTES / 1e9) / 2.234 * 1e3  # 1.496 ms/expert at 2.234 GB/s
LIVE_ONTIME_ANCHOR = {1: 0.023, 2: 0.691, 3: 0.945, 4: 0.985}


def calibration_metrics(scores: np.ndarray, true_ids: np.ndarray, n_bins: int = 10) -> dict:
    """Compute ECE, Brier score, and reliability bins over top-16 candidate predictions."""
    N, L, _ = scores.shape
    top16 = np.argpartition(-scores, 16, axis=2)[:, :, :16]
    cand_sc = np.take_along_axis(scores, top16, axis=2)  # [N, L, 16], already in (0, 1+) sigmoid+bias
    probs = np.clip(cand_sc, 0.0, 1.0)
    # Vectorized hit check against true_ids [N, L, 10]
    hits = (top16[:, :, :, None] == true_ids[:, :, None, :]).any(axis=3).astype(np.float32)

    p = probs.reshape(-1)
    y = hits.reshape(-1)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    total = max(len(p), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt == 0:
            bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "conf": None, "acc": None})
            continue
        conf = float(p[m].mean())
        acc = float(y[m].mean())
        ece += (cnt / total) * abs(acc - conf)
        bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "conf": round(conf, 4), "acc": round(acc, 4)})
    return {"ece": round(ece, 4), "brier": round(brier, 4), "n_candidates": int(total), "bins": bins}


def threshold_sweep(scores: np.ndarray, true_ids: np.ndarray, gpu_cap: int = 1725, host_cap: int = 3662,
                    tau_list: tuple[float, ...] = (-1e9, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70),
                    pf_budget: int = 4) -> list[dict]:
    """Cache-aware nonresident & SSD-miss precision/recall sweep with prefetch budget."""
    N, L, _ = scores.shape
    order = np.argsort(-scores, axis=2)[:, :, :K]
    top_sc = np.take_along_axis(scores, order, axis=2)
    rows = []
    for tau in tau_list:
        gpu: OrderedDict[tuple[int, int], int] = OrderedDict()
        host: OrderedDict[tuple[int, int], int] = OrderedDict()
        dem_ssd = dem_ram = dem_nonres = 0
        use_ssd = wst_ssd = iss_ssd = 0
        use_ram = wst_ram = iss_ram = 0
        for i in range(N):
            for l in range(L):
                dem = {int(e) for e in true_ids[i, l]}
                for e in dem:
                    k = (l, e)
                    if k in gpu:
                        continue
                    dem_nonres += 1
                    if k in host:
                        dem_ram += 1
                    else:
                        dem_ssd += 1

                issued_l = 0
                for r in range(K):
                    if issued_l >= pf_budget:
                        break
                    if top_sc[i, l, r] < tau:
                        continue
                    e = int(order[i, l, r])
                    k = (l, e)
                    if k in gpu:
                        continue
                    issued_l += 1
                    if k in host:
                        iss_ram += 1
                        if e in dem:
                            use_ram += 1
                        else:
                            wst_ram += 1
                    else:
                        iss_ssd += 1
                        if e in dem:
                            use_ssd += 1
                        else:
                            wst_ssd += 1

                for e in dem:
                    k = (l, e)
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

        saved_mb = use_ssd * EXPERT_BYTES / max(N, 1) / 1e6
        waste_mb = wst_ssd * EXPERT_BYTES / max(N, 1) / 1e6
        rows.append({
            "tau": "none" if tau < -1e8 else round(float(tau), 2),
            "useful_nonres_recall": round((use_ssd + use_ram) / max(dem_nonres, 1), 4),
            "useful_ssd_recall": round(use_ssd / max(dem_ssd, 1), 4),
            "ssd_precision": round(use_ssd / max(iss_ssd, 1), 4),
            "ssd_issued_per_tok": round(iss_ssd / max(N, 1), 2),
            "saved_mb_tok": round(saved_mb, 2),
            "wasted_mb_tok": round(waste_mb, 2),
            "net_mb_tok": round(saved_mb - waste_mb, 2),
        })
    return rows


def estimate_deadline_satisfaction(horizon: int, sweep_rows: list[dict], tau_ref: float = 0.45) -> dict:
    """Analytical + N10-C-anchored deadline satisfaction for prefetch issued at horizon h."""
    row = min((r for r in sweep_rows if r["tau"] != "none"), key=lambda r: abs(float(r["tau"]) - tau_ref))
    lead_ms = horizon * LAYER_COMPUTE_MS
    # Queued read time if issuing ssd_issued_per_tok spread over 28 layers
    per_layer_reads = row["ssd_issued_per_tok"] / NL
    # Conservative single-NVMe service time with demand contention (~2.0x queueing at saturation)
    svc_ms_uncontended = max(per_layer_reads, 0.0) * EXPERT_SSD_MS
    svc_ms_contended = (1.0 + max(per_layer_reads, 0.0)) * EXPERT_SSD_MS
    return {
        "horizon": horizon,
        "lead_time_ms": round(lead_ms, 2),
        "single_expert_ssd_ms": round(EXPERT_SSD_MS, 2),
        "tau_ref": row["tau"],
        "est_uncontended_ontime": round(min(1.0, lead_ms / max(svc_ms_uncontended, 1e-6)) if svc_ms_uncontended > 0 else 1.0, 3),
        "est_contended_ontime": round(min(1.0, lead_ms / max(svc_ms_contended, 1e-6)), 3),
        "live_n10c_ontime_anchor": LIVE_ONTIME_ANCHOR.get(horizon),
    }


def session_and_transition_breakdown(scores: np.ndarray, true_ids: np.ndarray,
                                     meta_list: list[dict]) -> dict:
    """Per-session, per-domain, and topic-transition vs steady-state breakdown."""
    by_sess: dict[str, list[int]] = {}
    by_dom: dict[str, list[int]] = {}
    trans_idx: list[int] = []
    steady_idx: list[int] = []
    for i, m in enumerate(meta_list):
        by_sess.setdefault(m["session_uid"], []).append(i)
        by_dom.setdefault(m["domain"], []).append(i)
        tpos = m["tok_in_session"]
        is_tr = (tpos < 16) or (m["transition_hint"] and (tpos < 32 or 48 <= tpos < 80))
        if is_tr:
            trans_idx.append(i)
        else:
            steady_idx.append(i)

    def _agg(idxs: list[int]) -> dict:
        if not idxs:
            return {"n_tokens": 0, "top1": None, "r10": None, "r16": None}
        ii = np.array(idxs, dtype=np.int64)
        t1, r10, r16, _ = fast_topk_recall(scores[ii].reshape(-1, NE), true_ids[ii].reshape(-1, K))
        return {"n_tokens": len(idxs), "top1": round(t1, 4), "r10": round(r10, 4), "r16": round(r16, 4)}

    sess_rows = [{"session": k, "domain": meta_list[v[0]]["domain"], **_agg(v)} for k, v in sorted(by_sess.items())]
    r10s = [r["r10"] for r in sess_rows if r["r10"] is not None]
    return {
        "per_session": sess_rows,
        "session_r10_summary": {
            "mean": round(float(np.mean(r10s)), 4) if r10s else None,
            "std": round(float(np.std(r10s)), 4) if r10s else None,
            "min": round(float(np.min(r10s)), 4) if r10s else None,
            "max": round(float(np.max(r10s)), 4) if r10s else None,
        },
        "per_domain": {d: _agg(v) for d, v in sorted(by_dom.items())},
        "transition_window": _agg(trans_idx),
        "steady_state": _agg(steady_idx),
    }


def benchmark_overhead(dim: int = 3072, rank: int = 64, n_iters: int = 200) -> dict:
    """Microbenchmark single-token N10-R predictor inference overhead on GPU (if available)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W = torch.randn(NE, dim, device=device, dtype=torch.float16)
    B = torch.zeros(NE, device=device, dtype=torch.float16)
    x = torch.randn(1, dim, device=device, dtype=torch.float16)
    out = {"device": str(device)}
    for kind in ("scale_only", "scale_lr"):
        net = ResidualRouterOracle(dim, W, B, kind=kind, rank=rank).to(device).half().eval()
        with torch.no_grad():
            for _ in range(30):
                net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_iters):
                net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_us = (time.perf_counter() - t0) / n_iters * 1e6
        out[kind] = {
            "us_per_layer": round(dt_us, 1),
            "ms_per_tok_28L": round(dt_us * NL / 1000.0, 3),
            "pct_of_80ms_tok": round(100.0 * (dt_us * NL / 1000.0) / 80.0, 2),
        }
    return out


def write_svg_learning_curves(runs: list[dict], split_key: str, out_svg: Path) -> None:
    """Pure-Python SVG learning curve plot (recall@10 vs log train tokens by horizon & variant)."""
    groups: dict[str, list[tuple[int, float]]] = {}
    for r in runs:
        if split_key == "val":
            y = r.get("val_recall_at_10")
        else:
            y = r.get("eval_splits", {}).get(split_key, {}).get("recall_at_10")
        if y is None:
            continue
        label = f"h={r['horizon']} {r['kind']}"
        groups.setdefault(label, []).append((int(r["n_train"]), float(y)))
    if not groups:
        return

    all_x = [x for pts in groups.values() for x, _ in pts]
    all_y = [y for pts in groups.values() for _, y in pts]
    xmin, xmax = min(all_x), max(all_x)
    ymin = max(0.35, min(all_y) - 0.04)
    ymax = min(0.95, max(all_y) + 0.04)

    W, H = 820, 440
    pl, pr, pt, pb = 72, 190, 44, 58
    pw, ph = W - pl - pr, H - pt - pb

    def sx(x: int) -> float:
        lx = np.log2(max(x, 1))
        lx0, lx1 = np.log2(max(xmin, 1)), np.log2(max(xmax, xmin + 1))
        return pl + pw * (lx - lx0) / max(lx1 - lx0, 1e-6)

    def sy(y: float) -> float:
        return pt + ph * (1.0 - (y - ymin) / max(ymax - ymin, 1e-6))

    palette = ["#2563eb", "#1d4ed8", "#16a34a", "#15803d", "#d97706", "#b45309", "#dc2626", "#991b1b"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pl}" y="26" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111">'
        f'N10-R Scaling Curves ({split_key} recall@10 vs train tokens)</text>',
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#d1d5db"/>',
    ]
    # Grid Y
    for yv in np.linspace(round(ymin, 2), round(ymax, 2), 6):
        yy = sy(float(yv))
        lines.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{pl-8}" y="{yy+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#4b5563">{yv:.2f}</text>')
    # Grid X
    for xv in sorted(set(all_x)):
        xx = sx(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lbl = f"{xv/1000:.1f}K" if xv >= 1000 else str(xv)
        lines.append(f'<text x="{xx:.1f}" y="{pt+ph+18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#4b5563">{lbl}</text>')
    lines.append(f'<text x="{pl+pw/2:.1f}" y="{H-14}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#111">Clean training tokens (log scale)</text>')
    lines.append(f'<text x="18" y="{pt+ph/2:.1f}" transform="rotate(-90 18 {pt+ph/2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#111">recall@10</text>')

    for idx, (label, pts) in enumerate(sorted(groups.items())):
        pts = sorted(pts)
        col = palette[idx % len(palette)]
        dash = ' stroke-dasharray="5,3"' if "scale_only" in label else ""
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2"{dash}/>')
        for x, y in pts:
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" fill="{col}"/>')
        ly = pt + 16 + idx * 20
        lines.append(f'<line x1="{pl+pw+14}" y1="{ly}" x2="{pl+pw+34}" y2="{ly}" stroke="{col}" stroke-width="2"{dash}/>')
        lines.append(f'<text x="{pl+pw+40}" y="{ly+4}" font-family="sans-serif" font-size="11" fill="#111">{label}</text>')

    lines.append("</svg>")
    out_svg.write_text("\n".join(lines))


def diagnose_scaling(runs: list[dict], split_key: str, min_gain_per_doubling: float = 0.004) -> dict:
    """P3: Classify whether scaling continues or saturates and diagnose likely bottlenecks."""
    def _pts(h: int, kind: str) -> list[tuple[int, float]]:
        out = []
        for r in runs:
            if r["horizon"] == h and r["kind"] == kind:
                y = r["val_recall_at_10"] if split_key == "val" else r.get("eval_splits", {}).get(split_key, {}).get("recall_at_10")
                if y is not None:
                    out.append((int(r["n_train"]), float(y)))
        return sorted(out)

    h1_lr = _pts(1, "scale_lr")
    h1_so = _pts(1, "scale_only")
    if len(h1_lr) < 2:
        return {
            "decision": "CONTINUE",
            "reason": "fewer than 2 training budgets completed for h=1 scale_lr; collect next budget.",
            "slope_per_doubling": None,
            "diagnostics": {},
            "extrapolation_note": "Do not extrapolate 90-95% recall as guaranteed; measure directly.",
        }

    (x0, y0), (x1, y1) = h1_lr[-2], h1_lr[-1]
    doublings = np.log2(max(x1, 1) / max(x0, 1))
    slope = (y1 - y0) / max(doublings, 1e-6)
    decision = "CONTINUE" if slope >= min_gain_per_doubling else "STOP_SATURATED"

    cap_gap = None
    if h1_so:
        so_match = min(h1_so, key=lambda p: abs(p[0] - x1))
        cap_gap = round(y1 - so_match[1], 4)

    h_decay = {}
    for hh in (1, 2, 3, 4):
        p = _pts(hh, "scale_lr")
        if p:
            h_decay[f"h{hh}"] = round(p[-1][1], 4)

    diag = {
        "insufficient_data_signal": (
            f"h=1 scale_lr changed {y0:.4f} -> {y1:.4f} ({y1-y0:+.4f}) from {x0} to {x1} tokens "
            f"({slope:+.4f} recall@10 per doubling; threshold={min_gain_per_doubling:.4f})."
        ),
        "capacity_signal": (
            f"scale_lr - scale_only gap = {cap_gap:+.4f} at ~{x1} tokens "
            f"({'capacity still active; consider testing rank=128/MLP only if curve stays flat' if cap_gap is not None and cap_gap > 0.015 else 'compact adapter close to scale_only; likely data/information limited'})."
            if cap_gap is not None else "scale_only not evaluated at matching budget."
        ),
        "irreducible_uncertainty_signal": (
            f"horizon decay (scale_lr): {h_decay}; recall drops sharply with horizon h because earlier "
            "hidden states lack subsequent attention/MLP updates."
        ),
        "objective_note": "Hidden-state MSE + router score MSE + hard-negative margin already gained +8.1 pts vs score-only in N10-B; check ECE/Brier in report before changing loss.",
        "domain_mismatch_note": "Compare per-domain and unseen/transition recall@10 vs in-domain steady-state recall@10.",
    }
    return {
        "decision": decision,
        "split_used": split_key,
        "last_pair": {"x0": x0, "y0": round(y0, 4), "x1": x1, "y1": round(y1, 4)},
        "slope_per_doubling": round(float(slope), 5),
        "min_gain_per_doubling": min_gain_per_doubling,
        "capacity_gap_lr_minus_so": cap_gap,
        "horizon_decay_latest": h_decay,
        "diagnostics": diag,
        "extrapolation_note": "90-95% recall@10 is NOT guaranteed from scaling alone; stop collecting if slope flattens below threshold.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--full19-dir", type=Path, default=Path.home() / "bench/n10b/data")
    ap.add_argument("--no-reuse-full19", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--min-gain-per-doubling", type=float, default=0.004)
    ap.add_argument("--skip-overhead-bench", action="store_true")
    args = ap.parse_args()

    mdir = args.models_dir.expanduser().resolve()
    odir = args.out_dir.expanduser().resolve() if args.out_dir else (mdir / "eval")
    odir.mkdir(parents=True, exist_ok=True)

    idx_p = mdir / "training_index.json"
    if not idx_p.exists():
        raise FileNotFoundError(f"Missing {idx_p}")
    tidx = json.loads(idx_p.read_text())
    runs = tidx["runs"]

    mds = MultiShardDataset(
        data_dir=args.data_dir.expanduser() if args.data_dir else None,
        full19_dir=args.full19_dir.expanduser(),
        include_full19=not args.no_reuse_full19,
    )
    split_indices = {
        "val": mds.select_indices("val", clean_only=True),
        "test_fixed": mds.select_indices("test_fixed", clean_only=True),
        "test_legacy_clean": mds.select_indices("test_legacy", clean_only=True),
    }

    primary_split = "test_fixed" if len(split_indices["test_fixed"]) > 0 else "val"
    overhead = {} if args.skip_overhead_bench else benchmark_overhead(mds.dim, int(tidx.get("rank", 64)))

    # Detailed P4 evaluation on the latest budget run for each (horizon, kind)
    latest_by_hk: dict[tuple[int, str], dict] = {}
    for r in runs:
        key = (int(r["horizon"]), str(r["kind"]))
        if key not in latest_by_hk or int(r["n_train"]) >= int(latest_by_hk[key]["n_train"]):
            latest_by_hk[key] = r

    detailed = {}
    for (h, kind), r in sorted(latest_by_hk.items()):
        sdir = mdir / r["run_id"] / "scores"
        sp_use = primary_split if (sdir / f"{primary_split}.npy").exists() and len(split_indices[primary_split]) > 0 else "val"
        sc_p = sdir / f"{sp_use}.npy"
        if not sc_p.exists():
            continue
        scores = np.load(sc_p).astype(np.float32)
        idxs = split_indices[sp_use]
        true_ids = mds.ids[idxs]
        meta_list = [mds.samples[int(i)] for i in idxs]

        t1, r10, r16, ex = fast_topk_recall(scores.reshape(-1, NE), true_ids.reshape(-1, K))
        cal = calibration_metrics(scores, true_ids)
        sw = threshold_sweep(scores, true_ids)
        best_tau = max(sw, key=lambda x: x["net_mb_tok"])
        dl = estimate_deadline_satisfaction(h, sw)
        bd = session_and_transition_breakdown(scores, true_ids, meta_list)
        detailed[f"h{h}_{kind}"] = {
            "run_id": r["run_id"],
            "n_train": int(r["n_train"]),
            "eval_split": sp_use,
            "top1_acc": round(t1, 4),
            "recall_at_10": round(r10, 4),
            "recall_at_16": round(r16, 4),
            "exact_match": round(ex, 4),
            "best_tau_net_mb": best_tau,
            "threshold_sweep": sw,
            "calibration": cal,
            "deadline_satisfaction": dl,
            "breakdown": bd,
        }

    # CSV learning curve table
    csv_p = odir / "learning_curves.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "n_train", "horizon", "kind", "val_top1", "val_r10", "val_r16",
                    "test_fixed_r10", "test_legacy_clean_r10", "elapsed_s"])
        for r in runs:
            es = r.get("eval_splits", {})
            w.writerow([
                r["run_id"], r["n_train"], r["horizon"], r["kind"],
                r["val_top1_acc"], r["val_recall_at_10"], r["val_recall_at_16"],
                es.get("test_fixed", {}).get("recall_at_10", ""),
                es.get("test_legacy_clean", {}).get("recall_at_10", ""),
                r["elapsed_s"],
            ])

    # SVG learning curves
    write_svg_learning_curves(runs, "val", odir / "learning_curves_val.svg")
    if len(split_indices["test_fixed"]) > 0:
        write_svg_learning_curves(runs, "test_fixed", odir / "learning_curves_test_fixed.svg")
    elif len(split_indices["test_legacy_clean"]) > 0:
        write_svg_learning_curves(runs, "test_legacy_clean", odir / "learning_curves_test_legacy.svg")

    decision_split = "val"  # Strictly use val for expansion gate so test_fixed stays untouched!
    diag = diagnose_scaling(runs, decision_split, min_gain_per_doubling=args.min_gain_per_doubling)

    report = {
        "models_dir": str(mdir),
        "primary_eval_split": primary_split,
        "dataset_summary": mds.split_summary(),
        "overhead_bench": overhead,
        "expansion_decision": diag,
        "detailed_latest": detailed,
    }
    (odir / "evaluation_report.json").write_text(json.dumps(report, indent=2))

    # Human-readable diagnostic markdown
    md_lines = [
        "# N10-E Evaluation & Scaling Diagnostic Report",
        "",
        f"- Decision (val gate): **`{diag['decision']}`** - {diag.get('reason') or diag['diagnostics']['insufficient_data_signal']}",
        f"- Primary detailed split: `{primary_split}`",
        f"- {diag['extrapolation_note']}",
        "",
        "## Latest Checkpoint Metrics",
        "",
        "| Model | n_train | split | top-1 | r@10 | r@16 | best tau | SSD rec | SSD prec | waste MB/t | net MB/t | ECE | Brier | trans r@10 | steady r@10 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in detailed.items():
        bt = d["best_tau_net_mb"]
        bd = d["breakdown"]
        md_lines.append(
            f"| `{k}` | {d['n_train']} | `{d['eval_split']}` | {d['top1_acc']:.4f} | {d['recall_at_10']:.4f} | "
            f"{d['recall_at_16']:.4f} | {bt['tau']} | {bt['useful_ssd_recall']:.3f} | {bt['ssd_precision']:.3f} | "
            f"{bt['wasted_mb_tok']:.2f} | {bt['net_mb_tok']:+.2f} | {d['calibration']['ece']:.4f} | "
            f"{d['calibration']['brier']:.4f} | {bd['transition_window']['r10']} | {bd['steady_state']['r10']} |"
        )
    if diag.get("diagnostics"):
        md_lines.extend(["", "## Diagnostic Breakdown", ""])
        for dk, dv in diag["diagnostics"].items():
            md_lines.append(f"- **{dk}**: {dv}")
    if overhead:
        md_lines.extend(["", "## Predictor Inference Overhead", "", f"```json\n{json.dumps(overhead, indent=2)}\n```"])
    (odir / "diagnostic_report.md").write_text("\n".join(md_lines) + "\n")

    print(f"[n10e_eval] decision={diag['decision']} slope={diag['slope_per_doubling']} -> {odir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
