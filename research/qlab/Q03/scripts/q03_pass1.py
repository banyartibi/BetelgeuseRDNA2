"""Q03 pass 1: per-pair channel statistics + correlations (train screening)."""
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from q03_common import (DATA, GEN, GGUF, PRIMARY, channel_stats, get_split_ids,
                        inventory_offsets, pair_list, read_proj)


def corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def r2_multi(y, X):
    X = np.column_stack([np.ones(len(y))] + [x.astype(np.float64) for x in X])
    coef, *_ = np.linalg.lstsq(X, y.astype(np.float64), rcond=None)
    pred = X @ coef
    ss = ((y - pred) ** 2).sum()
    tt = ((y - y.mean()) ** 2).sum()
    return float(1 - ss / tt)


def main():
    t0 = time.time()
    ids = get_split_ids()
    pairs = pair_list(ids)
    offsets = inventory_offsets()
    stats_all = []
    corrs = []
    with open(GGUF, "rb") as f:
        for i, pr in enumerate(pairs):
            qu, eu = read_proj(f, offsets[pr["layer"], 768], 768, pr["eid"])
            qd, ed = read_proj(f, offsets[pr["layer"], 4096], 4096, pr["eid"])
            su = channel_stats(qu, eu)
            sd = channel_stats(qd, ed)
            rec = {f"up_{k}": v for k, v in su.items()}
            rec.update({f"dn_{k}": v for k, v in sd.items()})
            stats_all.append(rec)
            # Intermediate axis k=4096: UP rows[k] <-> DOWN cols[k]
            # Latent axis l=768: UP cols[l] <-> DOWN rows[l]
            c = dict(layer=pr["layer"], tier=pr["tier"], draw=pr["draw"], eid=pr["eid"], role=pr["role"])
            for name, a, b in [
                ("int_rowmeanmag_vs_dncolmeanmag", su["row_meanmag"], sd["col_meanmag"]),
                ("int_rowrms_vs_dncolmeanmag", su["row_rmslog"], sd["col_meanmag"]),
                ("int_rowmeanexp_vs_dncolmeanmag", su["row_meanexp"], sd["col_meanmag"]),
                ("int_rowrms_vs_dncolrms", su["row_rmslog"], sd["col_rmslog"]),
                ("int_rowmeanmag_vs_dncolrms", su["row_meanmag"], sd["col_rmslog"]),
                ("int_rowfrac7_vs_dncolmeanmag", su["row_frac7"], sd["col_meanmag"]),
                ("int_rowsign_vs_dncolsign", su["row_signrate"], sd["col_signrate"]),
                ("lat_colmeanmag_vs_dnrowmeanmag", su["col_meanmag"], sd["row_meanmag"]),
                ("lat_colrms_vs_dnrowmeanmag", su["col_rmslog"], sd["row_meanmag"]),
                ("lat_colmeanexp_vs_dnrowmeanmag", su["col_meanexp"], sd["row_meanmag"]),
                ("lat_colrms_vs_dnrowrms", su["col_rmslog"], sd["row_rmslog"]),
                ("lat_colmeanmag_vs_dnrowrms", su["col_meanmag"], sd["row_rmslog"]),
                ("lat_colfrac7_vs_dnrowmeanmag", su["col_frac7"], sd["row_meanmag"]),
                ("lat_colsign_vs_dnrowsign", su["col_signrate"], sd["row_signrate"]),
                # controls: shifted channel index (should be ~0)
                ("ctrl_int_shift1", su["row_meanmag"], np.roll(sd["col_meanmag"], 1)),
                ("ctrl_lat_shift1", su["col_meanmag"], np.roll(sd["row_meanmag"], 1)),
            ]:
                c[name] = round(corr(a, b), 6)
            c["int_R2_dncolmeanmag_from_uprow_mag_exp_rms"] = round(
                r2_multi(sd["col_meanmag"], [su["row_meanmag"], su["row_meanexp"], su["row_rmslog"]]), 6)
            c["lat_R2_dnrowmeanmag_from_upcol_mag_exp_rms"] = round(
                r2_multi(sd["row_meanmag"], [su["col_meanmag"], su["col_meanexp"], su["col_rmslog"]]), 6)
            # variance components (sampling-noise reference)
            c["sd_dncol_meanmag"] = round(float(sd["col_meanmag"].std()), 6)
            c["sd_dnrow_meanmag"] = round(float(sd["row_meanmag"].std()), 6)
            c["sd_uprow_meanmag"] = round(float(su["row_meanmag"].std()), 6)
            c["sd_upcol_meanmag"] = round(float(su["col_meanmag"].std()), 6)
            corrs.append(c)
            if (i + 1) % 10 == 0:
                print(i + 1, "/", len(pairs), f"{time.time()-t0:.1f}s", flush=True)
    # cross-expert profile correlations (same layer vs cross layer), down col profile
    cross = {}
    for key in ("dn_col_meanmag", "up_row_meanmag", "dn_row_meanmag", "up_col_meanmag"):
        same, diff = [], []
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                v = corr(stats_all[i][key], stats_all[j][key])
                (same if pairs[i]["layer"] == pairs[j]["layer"] else diff).append(v)
        cross[key] = dict(same_layer_mean=float(np.mean(same)), same_layer_n=len(same),
                          cross_layer_mean=float(np.mean(diff)), cross_layer_n=len(diff))
    # shared-subspace: SVD of channel x expert profile matrix per primary layer (down col)
    subspace = {}
    for layer in PRIMARY:
        idx = [i for i, p in enumerate(pairs) if p["layer"] == layer]
        M = np.stack([stats_all[i]["dn_col_meanmag"] for i in idx], axis=1).astype(np.float64)  # 4096 x n
        Mc = M - M.mean(axis=1, keepdims=True)
        sv = np.linalg.svd(Mc, compute_uv=False)
        var = sv ** 2
        frac = (var / var.sum()).tolist() if var.sum() > 0 else []
        subspace[str(layer)] = dict(n_experts=len(idx), top_var_frac=[round(float(x), 6) for x in frac[:5]],
                                    mean_profile_sd=float(M.mean(axis=1).std()))
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "channel_stats.npz",
                        **{k: np.stack([s[k] for s in stats_all])
                           for k in stats_all[0]})
    out = dict(pairs=pairs, corrs=corrs, cross_expert_profile=cross, subspace=subspace,
               wall_s=time.time() - t0)
    (DATA / "pass1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(dict(cross=cross, subspace=subspace), indent=2))
    # train-only means of key corrs
    tr = [c for c in corrs if c["role"] == "train"]
    keys = [k for k in tr[0] if isinstance(tr[0][k], float)]
    print("TRAIN mean corrs:")
    for k in keys:
        print(k, round(float(np.mean([c[k] for c in tr])), 6))
    print("wall", time.time() - t0)


if __name__ == "__main__":
    main()
