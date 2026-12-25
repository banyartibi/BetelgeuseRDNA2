"""Q01 supplement: (a) joint-block entropy bound via N04 count/rank scheme,
(b) empirical entropy of BQ/AQ block indices (retrains the exact main-script
codebooks deterministically). Both bound every 32-block lookahead predictor:
any index+residual code has total >= joint block entropy, and index entropy
is the cheapest an index stream can be coded at (fitted, optimistic).
Scale-only per-symbol CE is computed on the same bytes for the delta.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, sys, time
from math import lgamma, log
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q01_experiment import (unpack_full, hist, logp_of, ce_bits, kmeans, nearest,
                            Enc, LEVELS, BLOCKS, WEIGHTS_PER_PROJ, LAYERS)  # noqa: E402
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "nemochonk"))
from n04_bank import inventory, routes  # noqa: E402
from n04_probe import split  # noqa: E402

FACT = np.array([lgamma(i + 1) / log(2) for i in range(33)])  # log2 factorials
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--data-root", default=str(Path.home() / "fluxaeros-data"))
    ap.add_argument("--out", default=str(Path(__file__).with_name("results_supplement.json")))
    args = ap.parse_args()
    _, stats = routes(Path(args.data_root))
    tensors = inventory(args.checkpoint)
    splits = {L: split(L, stats) for L in LAYERS}

    # train pass: block pools (exact main-script replication) + joint hists
    pool = {}          # width -> list of mag block arrays (draws 0-2, all layers)
    joint_hist = {}    # (layer,width) -> dict of hists
    scale_hist = {}
    for layer in LAYERS:
        for width in (768, 4096):
            hn7 = np.zeros((6, 33)); hn6 = np.zeros((54, 33))
            hlow = np.zeros((150, 6)); hscale = np.zeros((6, 8))
            for draw in (0, 1, 2):
                for eid in splits[layer][draw]:
                    q, e, _ = unpack_full(tensors[layer, width], int(eid))
                    m = (q & 7).astype(np.int64)
                    ebin = np.clip(e.astype(np.int64) - 118, 0, 5)
                    pool.setdefault(width, []).append(m[::12].copy())
                    n7 = (m == 7).sum(1); n6 = (m == 6).sum(1)
                    hn7 += hist(ebin, n7, 6, 33)
                    hn6 += hist(ebin * 9 + np.clip(n7, 0, 8), n6, 54, 33)
                    ctxl = ebin * 25 + np.clip(n7, 0, 4) * 5 + np.clip(n6, 0, 4)
                    mask = m < 6
                    hlow += hist(np.broadcast_to(ctxl[:, None], m.shape)[mask],
                                 m[mask], 150, 6)
                    hscale += hist(np.broadcast_to(ebin[:, None], m.shape), m, 6, 8)
            joint_hist[(layer, width)] = (hn7, hn6, hlow)
            scale_hist[(layer, width)] = hscale
        log("train", layer)

    # retrain BQ64/BQ256/AQ32 codebooks exactly as main script (all layers)
    block_cb = {}
    for width in (768, 4096):
        Xall = np.concatenate(pool[width])
        rng = np.random.default_rng(7)
        sel = rng.choice(len(Xall), 60000, replace=False)
        X = Xall[sel].astype(np.float32)
        for K in (64, 256):
            C, _ = kmeans(X, K, seed=3000 + width + K, iters=12)
            block_cb[(width, K)] = [C]
        C1, _ = kmeans(X, 32, seed=5000 + width, iters=12)
        a1 = nearest(X, C1)
        C2, _ = kmeans(X - C1[a1], 32, seed=6000 + width, iters=12)
        block_cb[(width, "aq")] = [C1, C2]
        log("codebooks width", width)

    def idx_entropy(enc):
        def H(idx):
            c = np.bincount(idx.ravel()).astype(np.float64)
            p = c[c > 0] / c.sum()
            return float(-(p * np.log2(p)).sum())
        if isinstance(enc.idx, tuple):
            return (H(enc.idx[0]) + H(enc.idx[1])) / 32.0
        return H(enc.idx) / 32.0

    rows = []
    for layer in LAYERS:
        for width in (768, 4096):
            hn7, hn6, hlow = joint_hist[(layer, width)]
            lp7, lp6, lplow = logp_of(hn7), logp_of(hn6), logp_of(hlow)
            lpscale = logp_of(scale_hist[(layer, width)])
            for draw in (6, 7):
                for tier_i, tier in enumerate(("hot", "warm", "cold")):
                    eid = int(splits[layer][draw][tier_i])
                    q, e, _ = unpack_full(tensors[layer, width], eid)
                    m = (q & 7).astype(np.int64)
                    ebin = np.clip(e.astype(np.int64) - 118, 0, 5)
                    n7 = (m == 7).sum(1); n6 = (m == 6).sum(1)
                    bits = 0.0
                    bits += ce_bits(hist(ebin, n7, 6, 33), lp7)
                    bits += ce_bits(hist(ebin * 9 + np.clip(n7, 0, 8), n6, 54, 33), lp6)
                    bits += float((FACT[32] - FACT[n7] - FACT[n6] - FACT[32 - n7 - n6]).sum())
                    ctxl = ebin * 25 + np.clip(n7, 0, 4) * 5 + np.clip(n6, 0, 4)
                    mask = m < 6
                    bits += ce_bits(hist(np.broadcast_to(ctxl[:, None], m.shape)[mask],
                                         m[mask], 150, 6), lplow)
                    hs = hist(np.broadcast_to(ebin[:, None], m.shape), m, 6, 8)
                    r = dict(layer=layer, width=width, tier=tier, draw=draw,
                             mag_joint67=bits / WEIGHTS_PER_PROJ,
                             mag_scale_only=ce_bits(hs, lpscale) / WEIGHTS_PER_PROJ)
                    for K in (64, 256):
                        enc = Enc(m, block_cb[(width, K)], "bq")
                        r[f"idxH_bq{K}"] = idx_entropy(enc)
                    enc = Enc(m, block_cb[(width, "aq")], "aq")
                    r["idxH_aq32"] = idx_entropy(enc)
                    rows.append(r)
        log("eval layer", layer)

    def tw(key):
        out = {}
        for tier in ("hot", "warm", "cold"):
            sel = [r[key] for r in rows if r["tier"] == tier]
            out[tier] = float(np.mean(sel))
        out["tierweighted"] = (51 * out["hot"] + 205 * out["warm"] + 256 * out["cold"]) / 512
        return out

    result = dict(
        coverage=dict(confirm_projections=len(rows), confirm_weights=len(rows) * WEIGHTS_PER_PROJ,
                      layers=LAYERS, draws=[6, 7]),
        mag_joint67=tw("mag_joint67"), mag_scale_only=tw("mag_scale_only"),
        idxH_bq64=tw("idxH_bq64"), idxH_bq256=tw("idxH_bq256"), idxH_aq32=tw("idxH_aq32"),
        joint_gain_vs_scale_only=tw("mag_scale_only")["tierweighted"] - tw("mag_joint67")["tierweighted"],
        rows=rows, wall_seconds=time.time() - T0)
    Path(args.out).write_text(json.dumps(result, indent=2))
    log("joint67", result["mag_joint67"], "scale_only", result["mag_scale_only"])
    log("idxH bq64", result["idxH_bq64"]["tierweighted"], "bq256", result["idxH_bq256"]["tierweighted"],
        "aq32", result["idxH_aq32"]["tierweighted"])


if __name__ == "__main__":
    main()
