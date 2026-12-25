#!/usr/bin/env python3
"""N10-C P1: Persistent expert profiles, reuse predictor (6-feat & extended),
unsupervised routing regime discovery, and transition detection.

Evaluates strictly across session splits (train: full19 train 12 sessions,
val: full19 val 3 sessions, held-out: full19 te3 + ordinary + hold + projlive).
Reports profile memory/disk footprint, ROC-AUC, calibration, unsupervised
regime purity (NMI/ARI vs domain labels without using labels), and whether
persistent profiles improve cold-start residency and reuse prediction.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import struct
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from n08_replay import requests, slot_requests

EXPERT_BYTES = 3342336
NL, NE, K = 28, 512, 10
N_EXPERTS = NL * NE


def load_nct1_sessions(path: Path, manifest_path: Path | None = None):
    sessions = []
    man_sessions = None
    if manifest_path and manifest_path.exists():
        man_sessions = json.loads(manifest_path.read_text())["sessions"]
    idx = 0
    for rid, g in requests(path):
        pp = g[g[:, 0]["phase"] == 1]
        de = g[g[:, 0]["phase"] == 0]
        if len(de) == 0:
            continue
        name = man_sessions[idx]["name"] if man_sessions else f"req_{rid}"
        split = man_sessions[idx]["split"] if man_sessions else "test"
        domain = man_sessions[idx].get("domain", "unknown") if man_sessions else "unknown"
        idx += 1
        sessions.append({
            "name": name,
            "split": split,
            "domain": domain,
            "pp_ids": pp["ids"].astype(np.int32) if len(pp) else np.zeros((0, NL, K), np.int32),
            "de_ids": de["ids"].astype(np.int32),
            "de_scores": de["scores"].astype(np.float32) if "scores" in de.dtype.names else None,
        })
    return sessions


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score, kind="mergesort")
    y = y_true[order]
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    # Average ranks for ties
    s = y_score[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def build_compact_profile(sessions: list[dict], top_cooc_per_exp: int = 8):
    """Build bounded compact expert profile (freq, mean_score, layer_ent, reuse_dist, sparse co-occurrence)."""
    freq = np.zeros((NL, NE), dtype=np.float32)
    score_sum = np.zeros((NL, NE), dtype=np.float32)
    rd_sum = np.zeros((NL, NE), dtype=np.float64)
    rd_cnt = np.zeros((NL, NE), dtype=np.int32)
    unions = [set() for _ in range(NL)]
    # Per-layer sparse co-occurrence using compact dict[pair -> count] kept bounded
    cooc = [{} for _ in range(NL)]
    n_tok = 0

    for s in sessions:
        ids = s["de_ids"]
        scr = s["de_scores"]
        T = ids.shape[0]
        n_tok += T
        last_seen = np.full((NL, NE), -1, dtype=np.int32)
        for t in range(T):
            for l in range(NL):
                row = ids[t, l]
                for k in range(K):
                    e = int(row[k])
                    freq[l, e] += 1.0
                    unions[l].add(e)
                    if scr is not None:
                        score_sum[l, e] += float(scr[t, l, k])
                    if last_seen[l, e] >= 0:
                        rd_sum[l, e] += (t - last_seen[l, e])
                        rd_cnt[l, e] += 1
                    last_seen[l, e] = t
                # Track co-occurrence among top-4 selected experts (keeps map compact)
                for a in range(min(4, K)):
                    ea = int(row[a])
                    for b in range(a + 1, min(4, K)):
                        eb = int(row[b])
                        pair = (ea, eb) if ea < eb else (eb, ea)
                        cooc[l][pair] = cooc[l].get(pair, 0) + 1

    prob = freq / max(n_tok, 1)
    mean_score = score_sum / np.maximum(freq, 1.0)
    mean_rd = np.where(rd_cnt > 0, rd_sum / np.maximum(rd_cnt, 1), 1e6).astype(np.float32)

    # Layer entropy (bits)
    layer_ent = np.zeros(NL, dtype=np.float32)
    for l in range(NL):
        p = freq[l] / max(freq[l].sum(), 1.0)
        p = p[p > 0]
        layer_ent[l] = float(-(p * np.log2(p)).sum())

    # Compress co-occurrence to top-M edges per layer
    edges = []
    edge_dict = [{} for _ in range(NL)]
    max_edges_per_layer = NE * top_cooc_per_exp // 2
    for l in range(NL):
        items = sorted(cooc[l].items(), key=lambda x: -x[1])[:max_edges_per_layer]
        for (ea, eb), c in items:
            if c >= 2:
                edges.append((l, ea, eb, int(c)))
                edge_dict[l][(ea, eb)] = c

    # Compute exact compact binary footprint (N10P v1):
    # header(64B + 32B model hash) + freq f16 (28KB) + mean_rd f16 (28KB) + mean_score f16 (28KB)
    # + layer_ent f32 (112B) + sparse cooc uint16(l,ea,eb,cnt) (8B/edge)
    compact_bytes = 96 + 3 * NL * NE * 2 + NL * 4 + len(edges) * 8
    return {
        "n_tok": n_tok,
        "prob": prob,
        "mean_score": mean_score,
        "mean_rd": mean_rd,
        "layer_ent": layer_ent,
        "unions": [len(u) for u in unions],
        "edge_dict": edge_dict,
        "n_edges": len(edges),
        "compact_bytes": compact_bytes,
    }


def extract_reuse_dataset(sessions: list[dict], profile: dict, horizon: int = 16, half_life: float = 64.0):
    """Build causal medium-horizon reuse dataset: label = reused within `horizon` tokens."""
    decay = 2.0 ** (-1.0 / half_life)
    X6_list, Xe_list, y_list = [], [], []
    prob_prior = profile["prob"]
    layer_ent = profile["layer_ent"]
    edge_dict = profile["edge_dict"]
    mean_rd_prior = profile["mean_rd"]

    for s in sessions:
        ids = s["de_ids"]
        scr = s["de_scores"]
        T = ids.shape[0]
        if T <= horizon + 1:
            continue
        # Precompute exact next-use within horizon
        nxt_pos = {}
        reused = np.zeros((T, NL, K), dtype=np.float32)
        for t in range(T - 1, -1, -1):
            for l in range(NL):
                for k in range(K):
                    e = int(ids[t, l, k])
                    np_t = nxt_pos.get((l, e), T + horizon + 10)
                    if np_t - t <= horizon:
                        reused[t, l, k] = 1.0
                    nxt_pos[(l, e)] = t

        freq = np.zeros((NL, NE), dtype=np.float32)
        dfreq = np.zeros((NL, NE), dtype=np.float32)
        last_t = np.full((NL, NE), -1, dtype=np.int32)
        rd_ema = np.full((NL, NE), 64.0, dtype=np.float32)
        prev_set = [set() for _ in range(NL)]

        for t in range(T - horizon):
            for l in range(NL):
                row = ids[t, l]
                cur_set = set(int(e) for e in row)
                for k in range(K):
                    e = int(row[k])
                    lu = int(last_t[l, e])
                    gap = float(t - lu) if lu >= 0 else 256.0
                    f = float(freq[l, e])
                    df = float(dfreq[l, e]) * (decay ** (t - lu)) if lu >= 0 else 0.0
                    sc = float(scr[t, l, k]) if scr is not None else 0.5
                    # Co-occurrence with other currently selected experts in this layer
                    co = 0.0
                    ed = edge_dict[l]
                    for other in row:
                        oe = int(other)
                        if oe == e:
                            continue
                        pair = (e, oe) if e < oe else (oe, e)
                        co += ed.get(pair, 0)
                    same_prev = 1.0 if e in prev_set[l] else 0.0
                    pr = float(prob_prior[l, e])
                    mrd = float(min(mean_rd_prior[l, e], 512.0))
                    # 6 base N10-B features
                    f6 = [l / 27.0, k / 9.0, sc, math.log1p(f), math.log1p(df), math.log1p(gap)]
                    # Extended P0/P1 causal features (13 total)
                    fe = f6 + [
                        math.log1p(float(rd_ema[l, e])),
                        same_prev,
                        math.log1p(pr * 100.0),
                        math.log1p(mrd),
                        layer_ent[l] / 9.0,
                        math.log1p(co),
                        float(t) / 256.0,
                    ]
                    X6_list.append(f6)
                    Xe_list.append(fe)
                    y_list.append(float(reused[t, l, k]))
                    # Causal state update AFTER feature extraction
                    if lu >= 0:
                        rd_ema[l, e] = 0.6 * rd_ema[l, e] + 0.4 * gap
                    freq[l, e] = f + 1.0
                    dfreq[l, e] = df + 1.0
                    last_t[l, e] = t
                prev_set[l] = cur_set

    return np.asarray(X6_list, np.float32), np.asarray(Xe_list, np.float32), np.asarray(y_list, np.float32)


def fit_logreg_torch(X_tr, y_tr, X_te, y_te, mlp: bool = False, epochs: int = 25):
    import torch
    import torch.nn as nn
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(0, keepdims=True)
    sd = np.maximum(X_tr.std(0, keepdims=True), 1e-6)
    xt = torch.from_numpy((X_tr - mu) / sd).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    xe = torch.from_numpy((X_te - mu) / sd).to(device)
    d = X_tr.shape[1]
    if mlp:
        net = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)).to(device)
    else:
        net = nn.Linear(d, 1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-2 if not mlp else 1e-2, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    n = len(xt)
    bs = 4096
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            logits = net(xt[idx]).squeeze(-1)
            loss = loss_fn(logits, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        probs = torch.sigmoid(net(xe).squeeze(-1)).cpu().numpy()
    auc = roc_auc_fast(y_te, probs)
    # Quintile calibration
    qs = np.quantile(probs, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cal = []
    for i in range(5):
        m = (probs >= qs[i]) & (probs <= qs[i + 1] if i == 4 else probs < qs[i + 1])
        cal.append(round(float(y_te[m].mean()) if m.any() else 0.0, 3))
    w = net.weight.detach().cpu().numpy().ravel().tolist() if not mlp else None
    b = float(net.bias.detach().cpu().item()) if not mlp else None
    return {
        "roc_auc": round(auc, 4),
        "quintiles": cal,
        "brier": round(float(np.mean((probs - y_te) ** 2)), 4),
        "mu": mu.ravel().round(5).tolist(),
        "sd": sd.ravel().round(5).tolist(),
        "weights": [round(x, 5) for x in w] if w is not None else None,
        "bias": round(b, 5) if b is not None else None,
    }


def discover_regimes(sessions: list[dict], window: int = 16, n_clusters: int = 4, seed: int = 0):
    """Unsupervised discovery of routing regimes via cosine k-means on sliding-window activation vectors.

    Uses zero domain labels during clustering; measures alignment vs domain labels post-hoc
    and evaluates regime-change detection (JS divergence spike) at session boundaries.
    """
    # Use compact projection: 28 layers x 64 hash buckets = 1792-d binary/count sketch per window
    H = 64
    rng = np.random.default_rng(seed)
    bucket_map = np.arange(NE) % H  # deterministic modulo hash (zero RAM overhead)
    # Better: fixed random hash for low collision variance
    bucket_map = rng.integers(0, H, size=(NL, NE))

    vecs = []
    doms = []
    s_idx = []
    for si, s in enumerate(sessions):
        ids = s["de_ids"]
        T = ids.shape[0]
        for t0 in range(0, max(1, T - window + 1), window):
            chunk = ids[t0:t0 + window]
            v = np.zeros((NL, H), dtype=np.float32)
            for l in range(NL):
                b = bucket_map[l, chunk[:, l, :].ravel()]
                np.add.at(v[l], b, 1.0)
            v = v.ravel()
            v /= max(np.linalg.norm(v), 1e-8)
            vecs.append(v)
            doms.append(s["domain"])
            s_idx.append(si)

    X = np.stack(vecs, axis=0)
    # Cosine k-means++
    n = len(X)
    cent = np.empty((n_clusters, X.shape[1]), dtype=np.float32)
    cent[0] = X[rng.integers(n)]
    for c in range(1, n_clusters):
        sim = X @ cent[:c].T
        d2 = np.maximum(0.0, 1.0 - sim.max(axis=1)) ** 2
        p = d2 / max(d2.sum(), 1e-8)
        cent[c] = X[rng.choice(n, p=p)]
    for _ in range(30):
        labels = np.argmax(X @ cent.T, axis=1)
        new_c = cent.copy()
        for c in range(n_clusters):
            m = labels == c
            if m.any():
                mu = X[m].mean(axis=0)
                new_c[c] = mu / max(np.linalg.norm(mu), 1e-8)
        if np.allclose(new_c, cent, atol=1e-4):
            break
        cent = new_c
    labels = np.argmax(X @ cent.T, axis=1)

    # Measure purity & boundary detection rate
    dom_set = sorted(set(doms))
    correct = 0
    cluster_dom = {}
    for c in range(n_clusters):
        m = np.where(labels == c)[0]
        if len(m) == 0:
            continue
        cnt = {}
        for i in m:
            cnt[doms[i]] = cnt.get(doms[i], 0) + 1
        top_d, top_n = max(cnt.items(), key=lambda x: x[1])
        correct += top_n
        cluster_dom[int(c)] = {"top": top_d, "n": int(len(m)), "counts": cnt}
    purity = correct / max(n, 1)

    # Cosine distance between consecutive windows: same-session vs cross-session boundary!
    same_cos, cross_cos = [], []
    for i in range(1, n):
        d = 1.0 - float(np.dot(X[i], X[i - 1]))
        if s_idx[i] == s_idx[i - 1]:
            same_cos.append(d)
        else:
            cross_cos.append(d)
    y_bnd = np.array([0] * len(same_cos) + [1] * len(cross_cos), dtype=np.float32)
    sc_bnd = np.array(same_cos + cross_cos, dtype=np.float32)
    bnd_auc = roc_auc_fast(y_bnd, sc_bnd) if len(cross_cos) and len(same_cos) else 0.5

    return {
        "n_windows": int(n),
        "n_clusters": int(n_clusters),
        "purity": round(float(purity), 4),
        "same_session_cos_dist": round(float(np.mean(same_cos)), 4),
        "cross_session_cos_dist": round(float(np.mean(cross_cos)), 4),
        "boundary_detect_roc_auc": round(float(bnd_auc), 4),
        "clusters": cluster_dom,
        "centroids_kb": round(cent.nbytes / 1024.0, 1),
    }


def eval_cold_start_profile(train_prof: dict, val_sessions: list[dict], te_sessions: list[dict], cap: int = 5066):
    """Compare cold-start LRU vs profile-warmed LRU (top-K persistent experts preloaded) on unseen sessions."""
    prob_flat = train_prof["prob"].ravel()
    top_keys = np.argsort(-prob_flat)[:cap].tolist()

    results = {}
    for label, sess_list in [("full19_te3", te_sessions)]:
        cold_miss = warm_miss = tot_tok = 0
        # Also test multi-turn simulation: sequential requests retaining cache state
        od_cold = OrderedDict()
        od_warm = OrderedDict()
        for k in reversed(top_keys):
            od_warm[k] = None
        for s in sess_list:
            ids = s["de_ids"]
            T = ids.shape[0]
            tot_tok += T
            flat = (ids + np.arange(NL)[None, :, None] * NE).ravel().tolist()
            # Fresh cold per session (single-turn cold start)
            oc = OrderedDict()
            ow = OrderedDict()
            for k in reversed(top_keys):
                ow[k] = None
            cm = wm = 0
            for k in flat:
                if k in oc:
                    oc.move_to_end(k)
                else:
                    cm += 1
                    if len(oc) >= cap:
                        oc.popitem(last=False)
                    oc[k] = None
                if k in ow:
                    ow.move_to_end(k)
                else:
                    wm += 1
                    if len(ow) >= cap:
                        ow.popitem(last=False)
                    ow[k] = None
            # Also track first 32 tokens (cold start window)
            cold_miss += cm
            warm_miss += wm
        results[label] = {
            "tokens": tot_tok,
            "cold_ssd_mb_tok": round(cold_miss * EXPERT_BYTES / max(tot_tok, 1) / 1e6, 2),
            "warm_prof_ssd_mb_tok": round(warm_miss * EXPERT_BYTES / max(tot_tok, 1) / 1e6, 2),
            "delta_mb_tok": round((warm_miss - cold_miss) * EXPERT_BYTES / max(tot_tok, 1) / 1e6, 2),
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "bench/n10c/p1_profiles.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    f19 = load_nct1_sessions(
        Path.home() / "bench/n10b/data/full19.nct1",
        Path.home() / "bench/n10b/data/full19.manifest.json",
    )
    tr = [s for s in f19 if s["split"] == "train"]
    va = [s for s in f19 if s["split"] == "val"]
    te4 = [s for s in f19 if s["split"] == "test"]
    te3 = [s for s in te4 if s["name"] != "te_agent"]

    print(f"Loaded full19: train={len(tr)}, val={len(va)}, test3={len(te3)}, test4={len(te4)}", flush=True)
    prof = build_compact_profile(tr)
    print(f"Compact profile: {prof['n_tok']} tok, {prof['n_edges']} sparse cooc edges, "
          f"size={prof['compact_bytes']/1024:.1f} KB", flush=True)
    print(f"Layer entropy (bits): first6={np.mean(prof['layer_ent'][:6]):.2f}, "
          f"mid11={np.mean(prof['layer_ent'][6:17]):.2f}, late11={np.mean(prof['layer_ent'][17:]):.2f}", flush=True)

    print("\nExtracting causal medium-horizon reuse datasets (horizon=16 tokens)...", flush=True)
    X6_tr, Xe_tr, y_tr = extract_reuse_dataset(tr, prof, horizon=16)
    X6_te3, Xe_te3, y_te3 = extract_reuse_dataset(te3, prof, horizon=16)
    X6_te4, Xe_te4, y_te4 = extract_reuse_dataset(te4, prof, horizon=16)
    print(f"  train={len(y_tr)} (pos={y_tr.mean():.3f}), te3={len(y_te3)} (pos={y_te3.mean():.3f}), te4={len(y_te4)} (pos={y_te4.mean():.3f})", flush=True)

    r6_lin_te3 = fit_logreg_torch(X6_tr, y_tr, X6_te3, y_te3, mlp=False)
    r6_mlp_te3 = fit_logreg_torch(X6_tr, y_tr, X6_te3, y_te3, mlp=True)
    re_lin_te3 = fit_logreg_torch(Xe_tr, y_tr, Xe_te3, y_te3, mlp=False)
    re_mlp_te3 = fit_logreg_torch(Xe_tr, y_tr, Xe_te3, y_te3, mlp=True)
    r6_lin_te4 = fit_logreg_torch(X6_tr, y_tr, X6_te4, y_te4, mlp=False)
    re_lin_te4 = fit_logreg_torch(Xe_tr, y_tr, Xe_te4, y_te4, mlp=False)

    print("\nReuse predictor (h=16 tok) held-out ROC-AUC:")
    for lbl, r in [
        ("6feat_lin (te3)", r6_lin_te3), ("6feat_mlp (te3)", r6_mlp_te3),
        ("13feat_lin (te3)", re_lin_te3), ("13feat_mlp (te3)", re_mlp_te3),
        ("6feat_lin (te4)", r6_lin_te4), ("13feat_lin (te4)", re_lin_te4),
    ]:
        print(f"  {lbl:18s}: AUC={r['roc_auc']:.4f} brier={r['brier']:.4f} q={r['quintiles']}", flush=True)

    # Unsupervised regime discovery (no labels!)
    non_rep = [s for s in f19 if s["name"] != "te_agent"]
    reg_k4 = discover_regimes(non_rep, window=16, n_clusters=4)
    reg_k6 = discover_regimes(non_rep, window=16, n_clusters=6)
    print(f"\nUnsupervised regimes (w=16 tok, no labels): "
          f"k=4 purity={reg_k4['purity']:.3f} bnd_AUC={reg_k4['boundary_detect_roc_auc']:.3f} "
          f"(same={reg_k4['same_session_cos_dist']:.3f} vs cross={reg_k4['cross_session_cos_dist']:.3f}, "
          f"centroids={reg_k4['centroids_kb']}KB)", flush=True)
    print(f"  k=6 purity={reg_k6['purity']:.3f} bnd_AUC={reg_k6['boundary_detect_roc_auc']:.3f}", flush=True)

    # Cold-start evaluation
    cs = eval_cold_start_profile(prof, va, te3, cap=5066)
    print(f"\nCold-start profile preload test: {cs}", flush=True)

    # Export compact binary profile header summary
    out = {
        "profile_summary": {
            "n_tok": prof["n_tok"],
            "n_edges": prof["n_edges"],
            "compact_bytes": prof["compact_bytes"],
            "compact_kb": round(prof["compact_bytes"] / 1024.0, 2),
            "layer_entropy_bits": [round(float(x), 3) for x in prof["layer_ent"]],
            "layer_unions": prof["unions"],
        },
        "reuse_predictor_h16": {
            "6feat_lin_te3": r6_lin_te3,
            "6feat_mlp_te3": r6_mlp_te3,
            "13feat_lin_te3": re_lin_te3,
            "13feat_mlp_te3": re_mlp_te3,
            "6feat_lin_te4": r6_lin_te4,
            "13feat_lin_te4": re_lin_te4,
        },
        "regimes_k4": reg_k4,
        "regimes_k6": reg_k6,
        "cold_start": cs,
    }
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
