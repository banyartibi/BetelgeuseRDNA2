"""Q03 pass 2: held-out CE for cross-projection candidate contexts (down + reverse up).

Causal order A: decode UP (N04-style), derive UP channel stats, decode DOWN scales,
then DOWN magnitudes with contexts below. All UP-derived features are decoder-available.
OWN-column/row classes use the target's own statistics and are charged / diagnostic.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from q03_common import (DATA, GGUF, PRIMARY, channel_stats, get_split_ids,
                        inventory_offsets, pair_list, read_proj)

N04_CUTS = np.array([0.25, 1.60, 2.45, 2.75, 3.00, 3.25, 3.55])
UPROW_CUTS = np.array([118 * 24, 119 * 24 + 16, 120 * 24, 120 * 24 + 4,
                       120 * 24 + 8, 120 * 24 + 12, 120 * 24 + 16], dtype=np.float64)
EPS_EMP = 1e-12


def quantile_edges(x, nb):
    qs = np.linspace(0, 1, nb + 1)[1:-1]
    return np.quantile(x, qs)


def bin_digitize(v, edges):
    return np.searchsorted(edges, v, side="left").astype(np.int32)


def rank_bins(v, nb):
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v), dtype=np.int32)
    ranks[order] = np.arange(len(v))
    return (ranks * nb // len(v)).astype(np.int32)


def relblock_rank_bins(v4096, nb=8):
    b = v4096.reshape(128, 32)
    order = np.argsort(b, axis=1, kind="stable")
    ranks = np.empty_like(order)
    for r in range(128):
        ranks[r, order[r]] = np.arange(32)
    return ((ranks * nb // 32).astype(np.int32)).reshape(-1)


def peak_state(mag_mat):
    rows, cols = mag_mat.shape
    mb = mag_mat.reshape(rows, cols // 32, 32)
    cm = np.maximum.accumulate(mb, axis=2)
    prev = np.zeros_like(cm)
    prev[:, :, 1:] = cm[:, :, :-1]
    i = np.arange(32)[None, None, :]
    base = 2 + (i >= 16) + (i >= 27) + (i == 31)
    ps = np.where(prev >= 6, prev - 6, base)
    return ps.astype(np.int32).reshape(rows, cols)


def hist_ce(hist_test, hist_train, nout):
    p = hist_train.astype(np.float64) + 0.5
    p /= p.sum(axis=1, keepdims=True)
    mask = hist_test > 0
    return float(-(hist_test[mask] * np.log2(p[mask])).sum() / hist_test.sum())


def empirical_ce(hist):
    tot = hist.sum()
    if not tot:
        return 0.0
    mask = hist > 0
    rowsum = hist.sum(axis=1, keepdims=True)
    return float(-(hist[mask] * np.log2(hist[mask] / np.broadcast_to(rowsum, hist.shape)[mask])).sum() / tot)


def main():
    t0 = time.time()
    ids = get_split_ids()
    pairs = pair_list(ids)
    offsets = inventory_offsets()
    stats = np.load(DATA / "channel_stats.npz")
    train_idx = [i for i, p in enumerate(pairs) if p["role"] == "train"]

    def pooled(key, idx=train_idx):
        return np.concatenate([stats[key][i] for i in idx]).astype(np.float64)

    edges = dict(
        up_row_rms8=quantile_edges(pooled("up_row_rmslog"), 8),
        up_row_mag8=quantile_edges(pooled("up_row_meanmag"), 8),
        up_col_rms8=quantile_edges(pooled("up_col_rmslog"), 8),
        dn_col_rms8=quantile_edges(pooled("dn_col_rmslog"), 8),
        up_row_sign8=quantile_edges(pooled("up_row_signrate"), 8),
        up_col_sign8=quantile_edges(pooled("up_col_signrate"), 8),
        dn_col_sign8=quantile_edges(pooled("dn_col_signrate"), 8),
        dn_row_mag8=quantile_edges(pooled("dn_row_meanmag"), 8),
    )
    # block-mean of up_row_rmslog (128 blocks/pair) quantile4 edges
    blk_vals = np.concatenate([stats["up_row_rmslog"][i].reshape(128, 32).mean(axis=1) for i in train_idx])
    edges["upblk_rms4"] = quantile_edges(blk_vals.astype(np.float64), 4)
    # regression (within-pair z) dn_col_meanmag ~ up row rms/mag/exp, train only
    Xtr, ytr = [], []
    for i in train_idx:
        feats = []
        for k in ("up_row_rmslog", "up_row_meanmag", "up_row_meanexp"):
            v = stats[k][i].astype(np.float64)
            feats.append((v - v.mean()) / max(v.std(), 1e-30))
        Xtr.append(np.column_stack(feats))
        y = stats["dn_col_meanmag"][i].astype(np.float64)
        ytr.append((y - y.mean()) / max(y.std(), 1e-30))
    Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(ytr)), Xtr]), ytr, rcond=None)
    pred_tr = np.column_stack([np.ones(len(ytr)), Xtr]) @ coef
    edges["predz8"] = quantile_edges(pred_tr, 8)

    # layer profiles (train pairs only) for layer-profile model, confirm pairs
    layer_prof = {}
    layer_prof_lat = {}
    for layer in PRIMARY:
        idx = [i for i in train_idx if pairs[i]["layer"] == layer]
        layer_prof[layer] = np.mean([stats["dn_col_meanmag"][i] for i in idx], axis=0)
        layer_prof_lat[layer] = np.mean([stats["dn_row_meanmag"][i] for i in idx], axis=0)

    # model registry: name -> (nctx, nout)
    down_mag = {
        "sb": (6, 8), "sb_peak": (36, 8),
        "n04_channel": (48, 8), "n04_both": (288, 8),
        "uprms_g8": (48, 8), "uprowmag_g8": (48, 8),
        "uprms_rank8": (48, 8), "uprms_rel8": (48, 8),
        "uprms_g8_peak": (288, 8), "uprms_rank8_peak": (288, 8), "uprms_rel8_peak": (288, 8),
        "predz8": (48, 8), "predz8_peak": (288, 8),
        "joint_own_uprms4": (192, 8), "joint_own_uprms4_peak": (1152, 8),
        "joint_own_upg8": (384, 8), "joint_own_upg4_peak": (1152, 8),
        "lat_upcolrms_g8": (48, 8), "lat_upcolrms_rank8": (48, 8),
        "joint_int4_lat4": (96, 8),
        "transpose_elem": (48, 8),
        "joint_own_trans4": (192, 8),
        "layerprof": (48, 8),
        "ownrow_diag": (48, 8), "layerprof_lat": (48, 8), "own2way_peak": (1152, 8),
    }
    down_sign = {
        "fair": (1, 2), "magsb": (48, 2), "uprmsrank": (64, 2), "uprowsignrank": (64, 2),
        "upcolsignrank": (64, 2), "transpose_sign": (16, 2), "owncolsign_diag": (64, 2),
    }
    down_scale = {"sc_global": (1, 256), "sc_prev": (2, 256), "sc_upblk": (8, 256),
                  "sc_uplat": (8, 256), "sc_both": (32, 256)}
    up_mag = {
        "u_sb": (6, 8), "u_sb_peak": (36, 8), "u_n04both": (288, 8),
        "u_dncolrms_rank8": (48, 8), "u_dncolrms_rank8_peak": (288, 8),
        "u_joint_dn4_own": (192, 8),
    }
    registries = {"dn_mag": down_mag, "dn_sign": down_sign, "dn_scale": down_scale, "up_mag": up_mag}
    # train histograms: global primary + per primary layer
    train_hist = {g: {reg: {m: np.zeros((k, o), dtype=np.int64) for m, (k, o) in models.items()}
                      for reg, models in registries.items()}
                  for g in ("global",) + tuple(str(x) for x in PRIMARY)}

    def add_histograms(pr, resid):
        for reg, models in resid.items():
            for m, h in models.items():
                train_hist["global"][reg][m] += h
                if pr["role"] == "train":
                    train_hist[str(pr["layer"])][reg][m] += h

    def pair_histograms(idx_pair, pr, f):
        qu, eu = read_proj(f, offsets[pr["layer"], 768], 768, pr["eid"])
        qd, ed = read_proj(f, offsets[pr["layer"], 4096], 4096, pr["eid"])
        su = channel_stats(qu, eu)
        sd = channel_stats(qd, ed)
        mag_u = (qu & 7).astype(np.int32)
        mag_d = (qd & 7).astype(np.int32)
        sign_d = (qd >> 3).astype(np.int32)
        # ---- down features (768 x 4096) ----
        sb_d = np.clip(ed.astype(np.int32) - 118, 0, 5)
        sb_f = np.repeat(sb_d, 32, axis=1).ravel().astype(np.int32)
        ps_f = peak_state(mag_d).ravel()
        owncol = bin_digitize(sd["col_meanmag"].astype(np.float64), N04_CUTS)
        owncol_f = np.tile(owncol, (768, 1)).ravel()
        uprms_g = bin_digitize(su["row_rmslog"].astype(np.float64), edges["up_row_rms8"])
        uprms_rank = rank_bins(su["row_rmslog"], 8)
        uprms_rel = relblock_rank_bins(su["row_rmslog"].astype(np.float64), 8)
        upmag_g = bin_digitize(su["row_meanmag"].astype(np.float64), edges["up_row_mag8"])
        # regression prediction z -> bin
        feats = []
        for arr in (su["row_rmslog"], su["row_meanmag"], su["row_meanexp"]):
            v = arr.astype(np.float64)
            feats.append((v - v.mean()) / max(v.std(), 1e-30))
        predz = coef[0] + np.column_stack(feats) @ coef[1:]
        predz_c = bin_digitize(predz, edges["predz8"])
        upcolrms_g = bin_digitize(su["col_rmslog"].astype(np.float64), edges["up_col_rms8"])
        upcolrms_rank = rank_bins(su["col_rmslog"], 8)
        trans_mag = mag_u.T.ravel()
        trans_sign = (qu >> 3).T.ravel().astype(np.int32)
        if pr["layer"] in layer_prof:
            prof_c = bin_digitize(layer_prof[pr["layer"]].astype(np.float64), N04_CUTS)
            proflat_c = bin_digitize(layer_prof_lat[pr["layer"]].astype(np.float64), edges["dn_row_mag8"])
        else:
            prof_c = np.zeros(4096, dtype=np.int32)
            proflat_c = np.zeros(768, dtype=np.int32)
        ownrow_c = bin_digitize(sd["row_meanmag"].astype(np.float64), edges["dn_row_mag8"])
        def tile_col(v):
            return np.tile(v.astype(np.int32), (768, 1)).ravel()
        def tile_row(v):
            return np.repeat(v.astype(np.int32)[:, None], 4096, axis=1).ravel()
        F = dict(owncol=tile_col(owncol), uprms_g=tile_col(uprms_g), uprms_rank=tile_col(uprms_rank),
                 uprms_rel=tile_col(uprms_rel), upmag_g=tile_col(upmag_g), predz=tile_col(predz_c),
                 prof=tile_col(prof_c), upcol_g=tile_row(upcolrms_g), upcol_rank=tile_row(upcolrms_rank),
                 trans=trans_mag, ownrow=tile_row(ownrow_c), proflat=tile_row(proflat_c))
        y = mag_d.ravel()
        dm = {}
        def H(name, ctx, k, yy, o):
            dm[name] = np.bincount(ctx * o + yy, minlength=k * o).reshape(k, o).astype(np.int64)
        H("sb", sb_f, 6, y, 8)
        H("sb_peak", sb_f * 6 + ps_f, 36, y, 8)
        H("n04_channel", sb_f * 8 + F["owncol"], 48, y, 8)
        H("n04_both", (sb_f * 8 + F["owncol"]) * 6 + ps_f, 288, y, 8)
        H("uprms_g8", sb_f * 8 + F["uprms_g"], 48, y, 8)
        H("uprowmag_g8", sb_f * 8 + F["upmag_g"], 48, y, 8)
        H("uprms_rank8", sb_f * 8 + F["uprms_rank"], 48, y, 8)
        H("uprms_rel8", sb_f * 8 + F["uprms_rel"], 48, y, 8)
        H("uprms_g8_peak", (sb_f * 8 + F["uprms_g"]) * 6 + ps_f, 288, y, 8)
        H("uprms_rank8_peak", (sb_f * 8 + F["uprms_rank"]) * 6 + ps_f, 288, y, 8)
        H("uprms_rel8_peak", (sb_f * 8 + F["uprms_rel"]) * 6 + ps_f, 288, y, 8)
        H("predz8", sb_f * 8 + F["predz"], 48, y, 8)
        H("predz8_peak", (sb_f * 8 + F["predz"]) * 6 + ps_f, 288, y, 8)
        H("joint_own_uprms4", sb_f * 32 + F["owncol"] * 4 + (F["uprms_rank"] // 2), 192, y, 8)
        H("joint_own_uprms4_peak", (sb_f * 32 + F["owncol"] * 4 + (F["uprms_rank"] // 2)) * 6 + ps_f, 1152, y, 8)
        H("joint_own_upg8", sb_f * 64 + F["owncol"] * 8 + F["uprms_g"], 384, y, 8)
        H("joint_own_upg4_peak", (sb_f * 32 + F["owncol"] * 4 + (F["uprms_g"] // 2)) * 6 + ps_f, 1152, y, 8)
        H("lat_upcolrms_g8", sb_f * 8 + F["upcol_g"], 48, y, 8)
        H("lat_upcolrms_rank8", sb_f * 8 + F["upcol_rank"], 48, y, 8)
        H("joint_int4_lat4", sb_f * 16 + (F["uprms_rank"] // 2) * 4 + (F["upcol_rank"] // 2), 96, y, 8)
        H("transpose_elem", sb_f * 8 + F["trans"], 48, y, 8)
        H("joint_own_trans4", sb_f * 32 + F["owncol"] * 4 + (F["trans"] // 2), 192, y, 8)
        H("layerprof", sb_f * 8 + F["prof"], 48, y, 8)
        H("ownrow_diag", sb_f * 8 + F["ownrow"], 48, y, 8)
        H("layerprof_lat", sb_f * 8 + F["proflat"], 48, y, 8)
        H("own2way_peak", (sb_f * 32 + F["owncol"] * 4 + (F["ownrow"] // 2)) * 6 + ps_f, 1152, y, 8)
        # ---- down sign ----
        ys = sign_d.ravel()
        uprowsign_rank = rank_bins(su["row_signrate"], 8)
        upcolsign_rank = rank_bins(su["col_signrate"], 8)
        owncolsign_rank = rank_bins(sd["col_signrate"], 8)
        ds = {}
        def HS(name, ctx, k):
            ds[name] = np.bincount(ctx * 2 + ys, minlength=k * 2).reshape(k, 2).astype(np.int64)
        HS("fair", np.zeros_like(ys), 1)
        HS("magsb", y * 6 + sb_f, 48)
        HS("uprmsrank", tile_col(uprms_rank) * 8 + y, 64)
        HS("uprowsignrank", tile_col(uprowsign_rank) * 8 + y, 64)
        HS("upcolsignrank", tile_row(upcolsign_rank) * 8 + y, 64)
        HS("transpose_sign", trans_sign * 8 + y, 16)
        HS("owncolsign_diag", tile_col(owncolsign_rank) * 8 + y, 64)
        # ---- down scales ----
        expf = ed.ravel().astype(np.int32)
        prev = np.zeros_like(expf)
        prev[1:] = expf[:-1]
        prevctx = (expf != expf)  # placeholder overwritten below
        prevctx = np.zeros(len(expf), dtype=np.int32)
        prevctx[1:] = (expf[:-1] < 118).astype(np.int32)
        blkmean = su["row_rmslog"].astype(np.float64).reshape(128, 32).mean(axis=1)
        upblk_c = bin_digitize(blkmean, edges["upblk_rms4"])  # per intermediate blockcol
        upblk_f = np.tile(upblk_c, (768, 1)).ravel()
        uplat_f = np.repeat((upcolrms_rank // 2)[:, None], 128, axis=1).ravel()
        dsc = {}
        def HSC(name, ctx, k):
            dsc[name] = np.bincount(ctx * 256 + expf, minlength=k * 256).reshape(k, 256).astype(np.int64)
        HSC("sc_global", np.zeros_like(expf), 1)
        HSC("sc_prev", prevctx, 2)
        HSC("sc_upblk", prevctx * 4 + upblk_f, 8)
        HSC("sc_uplat", prevctx * 4 + uplat_f, 8)
        HSC("sc_both", prevctx * 16 + upblk_f * 4 + uplat_f, 32)
        # ---- up mag (reverse direction) ----
        sb_u = np.clip(eu.astype(np.int32) - 118, 0, 5)
        sbu_f = np.repeat(sb_u, 32, axis=1).ravel().astype(np.int32)
        psu_f = peak_state(mag_u).ravel()
        rowsum = eu.sum(axis=1).astype(np.float64)
        ownrowinf = bin_digitize(rowsum, UPROW_CUTS)
        ownrowinf_f = np.repeat(ownrowinf[:, None], 768, axis=1).ravel()
        dncolrms_rank = rank_bins(sd["col_rmslog"], 8)
        dncol_f = tile_col_u = np.repeat(dncolrms_rank[:, None], 768, axis=1).ravel()
        yu = mag_u.ravel()
        um = {}
        def HU(name, ctx, k):
            um[name] = np.bincount(ctx * 8 + yu, minlength=k * 8).reshape(k, 8).astype(np.int64)
        HU("u_sb", sbu_f, 6)
        HU("u_sb_peak", sbu_f * 6 + psu_f, 36)
        HU("u_n04both", (sbu_f * 8 + ownrowinf_f) * 6 + psu_f, 288)
        HU("u_dncolrms_rank8", sbu_f * 8 + dncol_f, 48)
        HU("u_dncolrms_rank8_peak", (sbu_f * 8 + dncol_f) * 6 + psu_f, 288)
        HU("u_joint_dn4_own", sbu_f * 32 + ownrowinf_f * 4 + (dncol_f // 2), 192)
        return {"dn_mag": dm, "dn_sign": ds, "dn_scale": dsc, "up_mag": um}

    order = [i for i, p in enumerate(pairs) if p["role"] == "train"] + \
            [i for i, p in enumerate(pairs) if p["role"] != "train"]
    results = []
    with open(GGUF, "rb") as f:
        for pos, i in enumerate(order):
            pr = pairs[i]
            hists = pair_histograms(i, pr, f)
            if pr["role"] == "train":
                add_histograms(pr, hists)
            else:
                rec = dict(layer=pr["layer"], tier=pr["tier"], tier_name=pr["tier_name"],
                           draw=pr["draw"], eid=pr["eid"], role=pr["role"])
                for reg, models in registries.items():
                    rec[reg] = {}
                    for m, (k, o) in models.items():
                        h = hists[reg][m]
                        ce_g = hist_ce(h, train_hist["global"][reg][m], o)
                        emp = empirical_ce(h)
                        entry = dict(ce_global=ce_g, empirical=emp)
                        if pr["role"] == "confirm":
                            # held-out layer: train on other two primary layers
                            th = sum(train_hist[str(L)][reg][m] for L in PRIMARY if L != pr["layer"])
                            entry["ce_holdlayer"] = hist_ce(h, th, o)
                        rec[reg][m] = entry
                results.append(rec)
            print(pos + 1, "/", len(order), pr["layer"], pr["role"], f"{time.time()-t0:.0f}s", flush=True)
    out = dict(
        edges={k: [float(x) for x in v] for k, v in edges.items()},
        regression_coef=[float(x) for x in coef],
        registries=registries,
        train_hist_counts={reg: {m: int(train_hist["global"][reg][m].sum()) for m in models}
                           for reg, models in registries.items()},
        per_pair=results,
        wall_s=time.time() - t0,
    )
    (DATA / "pass2.json").write_text(json.dumps(out, indent=2))
    print("done wall", time.time() - t0)


if __name__ == "__main__":
    main()
