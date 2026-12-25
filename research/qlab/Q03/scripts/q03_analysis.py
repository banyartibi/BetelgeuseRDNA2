"""Q03 analysis: aggregate pass1/2/3 into results.json (research/qlab/Q03/results.json)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from q03_common import DATA

OUT = Path(__file__).resolve().parent.parent / "results.json"
TIERW = np.array([51, 205, 256], dtype=np.float64) / 512.0
N04_CUTS = np.array([0.25, 1.60, 2.45, 2.75, 3.00, 3.25, 3.55])


def tierw(recs, vals):
    w = np.array([TIERW[r["tier"]] for r in recs])
    return float((np.asarray(vals) * w).sum() / w.sum())


def paired(recs, reg, m_new, m_base, key="ce_global"):
    d = np.array([r[reg][m_base][key] - r[reg][m_new][key] for r in recs])  # + = new better
    return dict(delta_tierw=round(tierw(recs, d), 6), delta_mean=round(float(d.mean()), 6),
                se_mean=round(float(d.std(ddof=1) / np.sqrt(len(d))), 6) if len(d) > 1 else 0.0,
                n=len(d), frac_pairs_better=round(float((d > 0).mean()), 4))


def main():
    p1 = json.loads((DATA / "pass1.json").read_text())
    p2 = json.loads((DATA / "pass2.json").read_text())
    p3 = json.loads((DATA / "pass3_upscale.json").read_text())
    pp = p2["per_pair"]
    upsc = {(r["layer"], r["eid"], r["role"]): r["up_scale"] for r in p3["per_pair"]}
    for r in pp:
        r["up_scale"] = upsc[(r["layer"], r["eid"], r["role"])]

    def subset(role, layer=None):
        return [r for r in pp if r["role"] == role and (layer is None or r["layer"] == layer)]

    res = {"sample": dict(pairs_total=51, primary_layers=[14, 25, 37], gen_layers=[3, 8],
                          train_pairs=27, confirm_pairs=18, gen_pairs=6,
                          note="draws: train 0-2, confirm 6-7 (primary), gen draw3 layers 3/8"),
           "pass1_train_mean_corrs": {},
           "pass1_cross_expert": p1["cross_expert_profile"],
           "pass1_subspace": p1["subspace"]}
    tr = [c for c in p1["corrs"] if c["role"] == "train"]
    for k, v in tr[0].items():
        if isinstance(v, float):
            res["pass1_train_mean_corrs"][k] = round(float(np.mean([c[k] for c in tr])), 6)

    for role in ("confirm", "gen"):
        recs = subset(role)
        block = {}
        for reg in ("dn_mag", "dn_sign", "dn_scale", "up_mag", "up_scale"):
            block[reg] = {}
            models = [m for m in recs[0][reg]]
            for m in models:
                e = dict(ce_tierw=round(tierw(recs, [r[reg][m]["ce_global"] for r in recs]), 6),
                         ce_unweighted=round(float(np.mean([r[reg][m]["ce_global"] for r in recs])), 6),
                         empirical_tierw=round(tierw(recs, [r[reg][m]["empirical"] for r in recs]), 6))
                if role == "confirm":
                    e["ce_holdlayer_tierw"] = round(
                        tierw(recs, [r[reg][m]["ce_holdlayer"] for r in recs]), 6)
                block[reg][m] = e
        res[f"{role}_ce"] = block

    conf = subset("confirm")
    res["paired_deltas_confirm"] = {
        "dn_mag_uprms_g8_vs_sb": paired(conf, "dn_mag", "uprms_g8", "sb"),
        "dn_mag_uprms_g8peak_vs_sbpeak": paired(conf, "dn_mag", "uprms_g8_peak", "sb_peak"),
        "dn_mag_uprms_g8peak_vs_n04channel": paired(conf, "dn_mag", "uprms_g8_peak", "n04_channel"),
        "dn_mag_joint_upg4peak_vs_n04both": paired(conf, "dn_mag", "joint_own_upg4_peak", "n04_both"),
        "dn_mag_joint_uprms4peak_vs_n04both": paired(conf, "dn_mag", "joint_own_uprms4_peak", "n04_both"),
        "dn_mag_joint_upg4peak_vs_n04both_holdlayer": paired(conf, "dn_mag", "joint_own_upg4_peak", "n04_both", "ce_holdlayer"),
        "dn_mag_lat_vs_sb": paired(conf, "dn_mag", "lat_upcolrms_rank8", "sb"),
        "dn_mag_transpose_vs_sb": paired(conf, "dn_mag", "transpose_elem", "sb"),
        "dn_mag_n04channel_vs_sb": paired(conf, "dn_mag", "n04_channel", "sb"),
        "dn_mag_n04both_vs_sbpeak": paired(conf, "dn_mag", "n04_both", "sb_peak"),
        "dn_scale_upblk_vs_prev": paired(conf, "dn_scale", "sc_upblk", "sc_prev"),
        "up_mag_dncolrank8peak_vs_sbpeak": paired(conf, "up_mag", "u_dncolrms_rank8_peak", "u_sb_peak"),
        "up_mag_dncolrank8peak_vs_n04both": paired(conf, "up_mag", "u_dncolrms_rank8_peak", "u_n04both"),
    }
    gen = subset("gen")
    res["paired_deltas_gen"] = {
        "dn_mag_uprms_g8peak_vs_sbpeak": paired(gen, "dn_mag", "uprms_g8_peak", "sb_peak"),
        "dn_mag_joint_upg4peak_vs_n04both": paired(gen, "dn_mag", "joint_own_upg4_peak", "n04_both"),
        "dn_mag_n04both_vs_sbpeak": paired(gen, "dn_mag", "n04_both", "sb_peak"),
    }
    res["per_layer_confirm_dn_mag_ce_tierw"] = {}
    for L in (14, 25, 37):
        recs = subset("confirm", L)
        res["per_layer_confirm_dn_mag_ce_tierw"][str(L)] = {
            m: round(tierw(recs, [r["dn_mag"][m]["ce_global"] for r in recs]), 6)
            for m in ("sb", "n04_both", "uprms_g8_peak", "joint_own_upg4_peak")}
        res["per_layer_confirm_dn_mag_ce_tierw"][str(L)]["holdlayer_joint_vs_n04both"] = \
            paired(recs, "dn_mag", "joint_own_upg4_peak", "n04_both", "ce_holdlayer")

    # totals (frozen CE, tier-weighted) and estimated all-in screening BPW
    def tot(recs, up_model, dn_model, dn_scale_model="sc_prev", up_scale_model="prev",
            key="ce_global"):
        up = tierw(recs, [r["up_mag"][up_model][key] for r in recs]) + 1.0 + \
            tierw(recs, [r["up_scale"][up_scale_model][key] for r in recs]) / 32
        dn = tierw(recs, [r["dn_mag"][dn_model][key] for r in recs]) + 1.0 + \
            tierw(recs, [r["dn_scale"][dn_scale_model][key] for r in recs]) / 32
        return dict(up_ce=round(up, 6), dn_ce=round(dn, 6), pair_ce=round((up + dn) / 2, 6))

    cls_bpw_down = 1536 * 8 / 3145728  # N04 transmitted down column classes
    res["totals_confirm_ce"] = {
        "A_n04_replication": tot(conf, "u_n04both", "n04_both"),
        "A_replace_owncol_with_uprms_peak": tot(conf, "u_n04both", "uprms_g8_peak"),
        "A_joint_owncol_upg4_peak": tot(conf, "u_n04both", "joint_own_upg4_peak"),
        "B_reverse_dncolrank_peak": tot(conf, "u_dncolrms_rank8_peak", "n04_both"),
    }
    res["totals_confirm_ce_holdlayer"] = {
        "A_n04_replication": tot(conf, "u_n04both", "n04_both", key="ce_holdlayer"),
        "A_joint_owncol_upg4_peak": tot(conf, "u_n04both", "joint_own_upg4_peak", key="ce_holdlayer"),
        "A_replace_owncol_with_uprms_peak": tot(conf, "u_n04both", "uprms_g8_peak", key="ce_holdlayer"),
    }
    # estimated all-in: CE + charged class bits (down proj), frozen tables amortized (~0, itemised below)
    est = {}
    for name, t in res["totals_confirm_ce"].items():
        charged = cls_bpw_down if "A_replace" not in name else 0.0
        est[name] = dict(ce_plus_class_bpw=round(t["pair_ce"] + charged / 2, 6),
                         class_charge_down_bpw=round(charged, 6))
    res["estimated_allin_screening_confirm"] = est
    # frozen table bytes (uint16 freq per symbol, rANS style) amortized over full bank
    bank_w = 90194313216
    def table_bytes(nctx_list):
        return sum(k * o * 2 for k, o in nctx_list) + 2 * 256 * 2  # + scale tables
    res["frozen_table_amortized_bpw"] = {
        "n04_both_mag288": table_bytes([(288, 8)]) * 8 / bank_w,
        "joint1152_mag": table_bytes([(1152, 8)]) * 8 / bank_w,
        "uprms48_mag": table_bytes([(48, 8)]) * 8 / bank_w,
        "note": "bytes*8/90.19e9 weights; per-record-table deployment would cost far more (see report)",
    }
    # owncol class entropy and conditional on uprms class (from channel stats, all 51 pairs)
    stats = np.load(DATA / "channel_stats.npz")
    edges_rms = np.array(p2["edges"]["up_row_rms8"])
    Hown, Hown_given = [], []
    for i in range(51):
        own = np.searchsorted(N04_CUTS, stats["dn_col_meanmag"][i].astype(np.float64))
        upc = np.searchsorted(edges_rms, stats["up_row_rmslog"][i].astype(np.float64))
        def ent(labels, given=None):
            h = 0.0
            if given is None:
                _, c = np.unique(labels, return_counts=True)
                p = c / c.sum()
                return float(-(p * np.log2(p)).sum())
            for g in np.unique(given):
                sel = labels[given == g]
                _, c = np.unique(sel, return_counts=True)
                p = c / c.sum()
                h += len(sel) / len(labels) * float(-(p * np.log2(p)).sum())
            return h
        Hown.append(ent(own)); Hown_given.append(ent(own, upc))
    res["owncol_class_entropy_bits_per_col"] = dict(
        marginal_mean=round(float(np.mean(Hown)), 6),
        given_uprms_global8_mean=round(float(np.mean(Hown_given)), 6),
        raw_transmitted_bits=3.0)
    res["edges"] = p2["edges"]
    res["regression_coef_dncolmeanmag_z"] = p2["regression_coef"]
    res["walls_s"] = dict(pass1=p1.get("wall_s"), pass2=p2.get("wall_s"))
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in
                      ("paired_deltas_confirm", "totals_confirm_ce",
                       "totals_confirm_ce_holdlayer", "estimated_allin_screening_confirm",
                       "owncol_class_entropy_bits_per_col")}, indent=2))


if __name__ == "__main__":
    main()
