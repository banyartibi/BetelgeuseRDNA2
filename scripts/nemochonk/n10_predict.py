#!/usr/bin/env python3
"""Train lightweight expert predictors on NCT1 router-score traces.

Features are earlier-layer / previous-token router score vectors (no hidden
states in NCT1). Targets are the top-10 expert set of a later layer.
Strict split: train files vs held-out files (different sessions/prompts).
Reports recall/precision, useful nonresident recall under an LRu slot
simulation, wasted SSD bytes, and lead-time estimates. Ranking-aware loss:
multi-label BCE + margin between demanded and sampled non-demanded experts.
"""
import sys
from pathlib import Path
from collections import OrderedDict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from export_trace import load_nct1

torch.set_num_threads(4)
EXPERT_BYTES = 3342336
NL, NE, K = 28, 512, 10

TRAIN = ["~/fluxaeros-data/nemochonk-n02/probe/probe_all.nct1",
         "~/fluxaeros-data/n03/tr_agentic.nct1", "~/fluxaeros-data/n03/tr_coding.nct1",
         "~/fluxaeros-data/n03/tr_prose.nct1"]
TEST = ["~/fluxaeros-data/n03/tr_reasoning.nct1", "~/bench/n09b/corpus.nct1"]


def dense(path):
    meta, rec = load_nct1(Path(path).expanduser())
    rows = rec.reshape(-1, NL)
    n = len(rows)
    ids = rows["ids"].astype(np.int64)          # [n,28,10]
    scr = rows["scores"].astype(np.float32) if "scores" in rows.dtype.names else np.full(ids.shape, 0.1, np.float32)
    X = np.zeros((n, NL, NE), np.float32)
    np.put_along_axis(X, ids, scr, axis=2)
    return X, ids


def samples(files, horizon):
    """(prev-layer-h scores at t, prev-token same-layer scores) -> ids at t, layer lagged by horizon in-layer."""
    Xs, Ys = [], []
    for f in files:
        X, ids = dense(f)
        n = len(X)
        base = X[:, horizon:, :]                       # target layers horizon..27
        prev_layer = X[:, :-horizon, :] if horizon else X
        prev_tok = np.zeros_like(base)
        prev_tok[1:] = X[:-1, horizon:, :]
        feat = np.concatenate([prev_layer, prev_tok], 2)
        ok = np.ones(n, bool); ok[0] = False
        Xs.append(feat[ok].reshape(-1, 2 * NE)); Ys.append(ids[ok][:, horizon:, :].reshape(-1, K))
    return np.concatenate(Xs), np.concatenate(Ys)


def prior_topk(files, k=10):
    cnt = np.zeros((NL, NE), np.int64)
    for f in files:
        _, ids = dense(f)
        for l in range(NL):
            np.add.at(cnt[l], ids[:, l].ravel(), 1)
    return np.argsort(-cnt, axis=1)[:, :k]


def recall_prec(pred_ids, true_ids):
    t = [set(r) for r in true_ids.tolist()]
    hit = sum(len(set(p.tolist()) & s) for p, s in zip(pred_ids, t))
    return hit / (len(t) * K), hit / (len(pred_ids) * pred_ids.shape[1])


def evaluate(pred_logits, files, capacity=1725, horizon=1, persist=3.0):
    """pred_logits: dict file -> [n,28,512] scores. LRu sim for useful/wasted."""
    useful = wasted = demand_nr = 0
    recs = []
    for f in files:
        X, ids = dense(f)
        P = pred_logits[f].copy()
        if persist:
            P[1:] += persist * X[:-1]
        cache = OrderedDict()
        for t in range(len(ids)):
            for l in range(horizon, NL):
                dem = set(ids[t, l].tolist())
                pred = set(np.argsort(-P[t, l])[:K].tolist())
                nonres_dem = {e for e in dem if (l, e) not in cache}
                nonres_pred = {e for e in pred if (l, e) not in cache}
                useful += len(nonres_pred & dem)
                wasted += len(nonres_pred - dem)
                demand_nr += len(nonres_dem)
                for e in ids[t, l]:
                    key = (l, int(e))
                    cache[key] = 1; cache.move_to_end(key)
                    if len(cache) > capacity: cache.popitem(last=False)
    return dict(useful_nonresident_recall=useful / max(demand_nr, 1), demand_nonresident=demand_nr,
                wasted_experts=wasted, wasted_mb=wasted * EXPERT_BYTES / 1e6)


def train_model(Xtr, Ytr, kind, epochs=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    din = Xtr.shape[1]
    if kind == "linear":
        net = torch.nn.Linear(din, NE)
    else:
        net = torch.nn.Sequential(torch.nn.Linear(din, 256), torch.nn.ReLU(), torch.nn.Linear(256, NE))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); Yt = torch.zeros(len(Ytr), NE)
    np.put_along_axis(Yt.numpy(), Ytr, 1.0, axis=1)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 4096):
            idx = perm[i:i + 4096]
            logit = net(Xt[idx])
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, Yt[idx], pos_weight=torch.tensor(20.0))
            # ranking margin: hardest negatives vs weakest positives
            pos = logit[Yt[idx] > 0.5].reshape(len(idx), K)
            neg = logit.masked_fill(Yt[idx] > 0.5, -1e9)
            hard = neg.topk(50, dim=1).values
            rank = torch.relu(0.5 - (pos.min(1, keepdim=True).values - hard)).mean()
            loss = bce + 0.5 * rank
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def main():
    horizons = [int(a) for a in sys.argv[1:]] or [1, 2, 4]
    # baselines on held-out
    pr = prior_topk(TRAIN)
    for name, files in [("prior", TEST)]:
        hits = tot = 0
        for f in files:
            _, ids = dense(f)
            for l in range(NL):
                hits += sum(len(set(pr[l].tolist()) & set(r.tolist())) for r in ids[:, l]); tot += len(ids) * K
        print(f"baseline prior-top10 recall@10 {hits/tot:.4f}")
    # persistence: prev token same layer (token t-1 rank order), prev layer same token
    for src in ("prev_tok", "prev_layer"):
        hits = tot = 0
        for f in TEST:
            X, ids = dense(f)
            if src == "prev_tok":
                pairs = [(ids[:-1, l], ids[1:, l]) for l in range(NL)]
            else:
                pairs = [(ids[:, l - 1], ids[:, l]) for l in range(1, NL)]
            for a_, b_ in pairs:
                hits += sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(a_, b_)); tot += len(b_) * K
        print(f"baseline {src} recall@10 {hits/tot:.4f}")
    for h in horizons:
        Xtr, Ytr = samples(TRAIN, h)
        Xte_by = {}
        for f in TEST:
            Xs, Ys = samples([f], h)
            Xte_by[f] = (Xs, Ys)
        for kind in ("linear",):
            net = train_model(Xtr, Ytr, kind)
            # assemble per-file [n,28,512] logits (only lagged layers valid; fill rest with prior scores)
            lits, hits, tot = {}, 0, 0
            for f in TEST:
                Xs, Ys = Xte_by[f]
                with torch.no_grad():
                    lg = net(torch.from_numpy(Xs)).numpy().reshape(-1, NL - h, NE)
                pred = np.argsort(-lg, axis=2)[:, :, :K]
                hits += sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(pred.reshape(-1, K), Ys.reshape(-1, K)))
                tot += len(Ys.reshape(-1, K)) * K
                n = dense(f)[0].shape[0]
                full = np.zeros((n, NL, NE), np.float32)
                full[1:, h:] = lg.reshape(n - 1, NL - h, NE)
                lits[f] = full
            ev = evaluate(lits, TEST, horizon=h)
            # persistence-blended recall (prev-token scores added, as in evaluate)
            bhits = btot = 0
            for f in TEST:
                X, ids = dense(f)
                sc = lits[f].copy(); sc[1:] += 3.0 * X[:-1]
                pr2 = np.argsort(-sc[:, h:], axis=2)[:, :, :K]
                bhits += sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(pr2.reshape(-1, K), ids[1:, h:].reshape(-1, K)))
                btot += pr2.reshape(-1, K).shape[0] * K
            print(f"h={h} {kind}: recall@10 {hits/tot:.4f} blended@10 {bhits/btot:.4f} "
                  f"useful_nonres {ev['useful_nonresident_recall']:.4f} (of {ev['demand_nonresident']}) "
                  f"wasted {ev['wasted_experts']} experts {ev['wasted_mb']:.1f} MB, lead~{h}*1.3ms+prevtok")
            torch.save(net.state_dict(), f"/tmp/opencode/n10_pred_h{h}_{kind}.pt")


if __name__ == "__main__":
    main()
