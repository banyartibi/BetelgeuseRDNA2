"""Q06 wildcard: reversible integer Haar lifting (wavelet, scientific-data domain)
applied to MXFP4 magnitude indices along the row axis, vs replicated N04 baseline.

PRE-STATED HYPOTHESIS (written before any results):
  H: Multi-level (3) reversible integer Haar lifting along axis0 (row-to-row,
     per column) on magnitude indices 0..7, with subband symbols coded by
     (scalebin x subband-partner) held-out conditional tables, beats the
     replicated N04 magnitude model (scalebin6 x channel8 x peakstate6)
     by >= 0.020 BPW of held-out magnitude cross-entropy on confirmation
     draws {6,7} (layers 8,25, tier-weighted 51:205:256).
  Success:  magCE_baseline - magCE_lifting >= 0.020 BPW on confirmation.
  Failure:  gain < 0.005 BPW (or negative). Between: small/inconclusive.
  Control: same lifting along axis1 (columns) on screening draw 3; the
     row-axis signal in N04 screening (vertical 2.79016 vs scale-only
     2.82181) predicts axis0 >> axis1 (~0). If axis0 gain ~ axis1 gain,
     the transform is not exploiting row structure.

Mechanism (exact, reversible): for adjacent pair (a,b) along axis0,
  d = b - a;  s = a + floor(d/2).  Inverse: a = s - floor(d/2); b = a + d.
Applied recursively to the s (lowpass) plane, 3 levels. Coded symbols:
  s_top (rows/8), d3, d2, d1. Decoder-known contexts (scales decoded first):
  s_top: scalebin(clip(e-118,0,5)) of original row 8*i, per level tables.
  d_k:   scalebin of the second partner's first original row * 8 + partner s.
  (d1: row 2i+1; d2: row 4i+2; d3: row 8i+4; s values of the pair's lowpass.)
Tables: per (layer,width), trained on draws 0-2, +0.5 smoothing, evaluated
frozen on draw 3 (screening) and draws 6-7 (confirmation). Signs coded raw
(1.0 bit, as in N04); scales with N04 2-context model for totals.

No rANS stream is emitted: reported BPW = held-out CE + charged tables/
headers/down-class side info (labelled ESTIMATE). Transform round-trip
mismatch count is measured on every processed projection (must be 0).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/nemochonk"))
sys.path.insert(0, str(ROOT / "scripts/nemochonk/gguf-py"))
from n04_bank import inventory, routes  # noqa: E402
from n04_probe import split  # noqa: E402

LAYERS = (8, 25)
TRAIN_DRAWS = (0, 1, 2)
SCREEN_DRAW = 3
CONFIRM_DRAWS = (6, 7)
LEVELS = 3
TIER_W = {"hot": 51 / 512, "warm": 205 / 512, "cold": 256 / 512}
TIERS = ("hot", "warm", "cold")
GGUF = Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"
DATA_ROOT = Path.home() / "fluxaeros-data"
OUT = Path.home() / "fluxaeros-data/qlab/Q06/results.json"


def unpack_full(t, eid):
    width = int(t.shape[0])
    raw = t.data.view(np.uint8).reshape(512, -1, width // 32, 17)[eid]
    p = raw[..., 1:]
    q = np.concatenate((p & 15, p >> 4), axis=-1).reshape(raw.shape[0], -1)
    return q, raw[..., 0].astype(np.int32)


def scalebin(e):
    return np.clip(e - 118, 0, 5)


def channel_class(mag, e, width):
    """Replicate n04-codec.cpp classes(): up rows from exponents, down cols from mags."""
    if width == 768:  # up: q (4096,768), e (4096,24)
        s = e.sum(1)
        cuts = [118 * 24, 119 * 24 + 16, 120 * 24, 120 * 24 + 4,
                120 * 24 + 8, 120 * 24 + 12, 120 * 24 + 16]
        cls = np.zeros(len(s), np.int32)
        for c in cuts:
            cls += (s >= c)
        return np.broadcast_to(cls[:, None], mag.shape)
    s = mag.sum(0).astype(np.int64)  # down: q (768,4096)
    cls = np.zeros(len(s), np.int32)
    for cut in (25, 160, 245, 275, 300, 325, 355):
        cls += (100 * s >= 768 * cut)
    return np.broadcast_to(cls[None, :], mag.shape)


def peak_state(mag):
    """n04-codec.cpp state(): running block max >=6 -> peak-6 (0/1), else 2..5 by position."""
    r, nblk, _ = mag.reshape(mag.shape[0], -1, 32).shape[0], mag.shape[1] // 32, 32
    b = mag.reshape(mag.shape[0], nblk, 32)
    peak_before = np.zeros_like(b)
    run = np.zeros(b.shape[:2], np.int32)
    for i in range(32):
        peak_before[:, :, i] = run
        run = np.maximum(run, b[:, :, i])
    ii = np.arange(32)
    pos_state = 2 + (ii >= 16) + (ii >= 27) + (ii == 31)
    st = np.where(peak_before >= 6, (peak_before - 6).clip(0, 1), pos_state[None, None, :])
    return st.reshape(mag.shape).astype(np.int32)


def baseline_ctx(mag, e, width):
    sb = np.repeat(scalebin(e), 32, axis=1)
    ch = channel_class(mag, e, width)
    pk = peak_state(mag)
    return (sb * 48 + ch * 6 + pk).astype(np.int32), sb


def haar_forward(mag):
    """Return (s_top, [d1, s1, d2, s2, d3]) with s_k the lowpass after level k."""
    levels = []
    cur = mag.astype(np.int32)
    for _ in range(LEVELS):
        a, b = cur[0::2], cur[1::2]
        d = b - a
        s = a + np.floor_divide(d, 2)
        levels.append((d, s))
        cur = s
    return cur, levels


def haar_inverse(s_top, levels):
    cur = s_top
    for d, _s in reversed(levels):
        a = cur - np.floor_divide(d, 2)
        b = a + d
        out = np.empty((2 * len(a), a.shape[1]), np.int32)
        out[0::2], out[1::2] = a, b
        cur = out
    return cur


def lifting_symbols(mag, sb):
    """Coded symbol groups: list of (sym, ctx, nsym, nctx)."""
    s_top, levels = haar_forward(mag)
    groups = []
    step = 1 << LEVELS  # 8
    groups.append((s_top, sb[0::step], 8, 6))  # s_top
    # d1 partner s1[i], second partner starts orig row 2i+1; d2: s2[i], row 4i+2;
    # d3: s_top[i], row 8i+4. s_partner has one row per pair at that level.
    partners = [levels[0][1], levels[1][1], levels[2][1]]  # s1, s2, s3=s_top
    for k in range(LEVELS):
        d = levels[k][0]
        s_partner = s_top if k == LEVELS - 1 else partners[k]
        off = {0: 1, 1: 2, 2: 4}[k]
        stride = {0: 2, 1: 4, 2: 8}[k]
        sb_ctx = sb[off::stride][:len(d)]
        ctx = (sb_ctx * 8 + s_partner).astype(np.int32)
        groups.append((d + 7, ctx, 15, 48))
    return groups, s_top, levels


def ce_bits(sym, ctx, nsym, nctx, table):
    """Held-out CE bits for sym under ctx with trained counts table (nctx,nsym)."""
    p = table + 0.5
    p = p / p.sum(1, keepdims=True)
    idx = ctx.ravel() * nsym + sym.ravel()
    return float(-np.log2(p.ravel()[idx]).sum())


def add_counts(table, sym, ctx, nsym):
    idx = (ctx.ravel() * nsym + sym.ravel()).astype(np.int64)
    table += np.bincount(idx, minlength=table.size).reshape(table.shape).astype(np.float64)


def scale_ctx(e):
    f = e.ravel()
    ctx = np.zeros(len(f), np.int32)
    ctx[1:] = (f[:-1] < 118)
    return ctx.reshape(e.shape)


def main():
    t0 = time.time()
    _, stats = routes(DATA_ROOT)
    tensors = inventory(str(GGUF))
    splits = {layer: split(layer, stats) for layer in LAYERS}  # (tier, draw) ids

    def experts(layer, draws):
        out = []
        for ti, tier in enumerate(TIERS):
            for d in draws:
                out.append((tier, int(splits[layer][d, ti])))
        return out

    # --- progress: train tables per (layer,width) ---
    base_tab, lift_tab, scale_tab = {}, {}, {}
    diag_tab = {}  # (layer,width,name) -> table for diagnostics
    diag_defs = [("sb", 6, 8), ("sb_chan", 48, 8), ("sb_prev", 48, 8), ("sb_chan_prev", 384, 8)]
    for layer in LAYERS:
        for width in (768, 4096):
            base_tab[layer, width] = np.zeros((288, 8))
            lift_tab[layer, width] = [(np.zeros((6, 8)), 8, 6)] + \
                [(np.zeros((48, 15)), 15, 48) for _ in range(LEVELS)]
            scale_tab[layer, width] = np.zeros((2, 256))
            for name, nctx, nsym in diag_defs:
                diag_tab[layer, width, name] = np.zeros((nctx, nsym))

    mismatches = 0
    weights_seen = 0

    def process(layer, width, eid, train=False, eval_sets=None):
        nonlocal mismatches, weights_seen
        q, e = unpack_full(tensors[layer, width], eid)
        mag = (q & 7).astype(np.int32)
        sb = np.repeat(scalebin(e), 32, axis=1)
        sctx = scale_ctx(e)
        # lifting structure + exact inverse check
        groups, s_top, levels = lifting_symbols(mag, sb)
        rec = haar_inverse(s_top, levels)
        mismatches += int(np.count_nonzero(rec != mag))
        weights_seen += mag.size
        bctx, _ = baseline_ctx(mag, e, width)
        ch = channel_class(mag, e, width)
        prev = np.zeros_like(mag)
        prev[1:] = mag[:-1]
        diag_ctx = {
            "sb": sb, "sb_chan": sb * 8 + ch, "sb_prev": sb * 8 + prev,
            "sb_chan_prev": (sb * 8 + ch) * 8 + prev,
        }
        if train:
            add_counts(base_tab[layer, width], mag, bctx, 8)
            for gi, (sym, ctx, nsym, nctx) in enumerate(groups):
                add_counts(lift_tab[layer, width][gi][0], sym, ctx, nsym)
            add_counts(scale_tab[layer, width], e, sctx, 256)
            for name, nctx, nsym in diag_defs:
                add_counts(diag_tab[layer, width, name], mag, diag_ctx[name], nsym)
        if eval_sets is not None:
            r = {}
            r["base_mag"] = ce_bits(mag, bctx, 8, 288, base_tab[layer, width]) / mag.size
            lb = 0.0
            for gi, (sym, ctx, nsym, nctx) in enumerate(groups):
                lb += ce_bits(sym, ctx, nsym, nctx, lift_tab[layer, width][gi][0])
            r["lift_mag"] = lb / mag.size
            r["scale"] = ce_bits(e, sctx, 256, 2, scale_tab[layer, width]) / mag.size
            for name, nctx, nsym in diag_defs:
                r["diag_" + name] = ce_bits(mag, diag_ctx[name], nsym, nctx,
                                            diag_tab[layer, width, name]) / mag.size
            # empirical (fit-on-self) entropies for baseline/lifting contexts
            emp_b = np.zeros((288, 8)); add_counts(emp_b, mag, bctx, 8)
            pb = emp_b / np.maximum(emp_b.sum(1, keepdims=True), 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                r["base_emp"] = float(np.nansum(np.where(emp_b > 0, emp_b * np.log2(np.maximum(pb, 1e-300)), 0)).sum() * -1) / mag.size
            r["weights"] = int(mag.size)
            eval_sets.append(r)
        return mag.size

    print("train...", file=sys.stderr, flush=True)
    for layer in LAYERS:
        for width in (768, 4096):
            for _tier, eid in experts(layer, TRAIN_DRAWS):
                process(layer, width, eid, train=True)
    print("screen draw", SCREEN_DRAW, file=sys.stderr, flush=True)
    screen = []
    for layer in LAYERS:
        for width in (768, 4096):
            for tier, eid in experts(layer, (SCREEN_DRAW,)):
                s_before = len(screen)
                process(layer, width, eid, eval_sets=screen)
                screen[-1].update(layer=layer, width=width, tier=tier)
    # control: axis1 lifting, screen draw, same train tables computed transposed on the fly
    print("control axis1...", file=sys.stderr, flush=True)
    ctrl_tab = {}
    for layer in LAYERS:
        for width in (768, 4096):
            tab = [(np.zeros((6, 8)), 8, 6)] + [(np.zeros((48, 15)), 15, 48) for _ in range(LEVELS)]
            for _tier, eid in experts(layer, TRAIN_DRAWS):
                q, e = unpack_full(tensors[layer, width], eid)
                magT = ((q & 7).astype(np.int32)).T
                sbT = np.repeat(scalebin(e), 32, axis=1).T
                g, _, _ = lifting_symbols(magT, sbT)
                for gi, (sym, ctx, nsym, nctx) in enumerate(g):
                    add_counts(tab[gi][0], sym, ctx, nsym)
            ctrl_tab[layer, width] = tab
    ctrl = []
    for layer in LAYERS:
        for width in (768, 4096):
            for tier, eid in experts(layer, (SCREEN_DRAW,)):
                q, e = unpack_full(tensors[layer, width], eid)
                magT = ((q & 7).astype(np.int32)).T
                sbT = np.repeat(scalebin(e), 32, axis=1).T
                g, _, _ = lifting_symbols(magT, sbT)
                lb = sum(ce_bits(sym, ctx, nsym, nctx, ctrl_tab[layer, width][gi][0])
                         for gi, (sym, ctx, nsym, nctx) in enumerate(g))
                ctrl.append(dict(layer=layer, width=width, tier=tier, lift_axis1=lb / magT.size))
    print("confirm draws", CONFIRM_DRAWS, file=sys.stderr, flush=True)
    confirm = []
    for layer in LAYERS:
        for width in (768, 4096):
            for tier, eid in experts(layer, CONFIRM_DRAWS):
                process(layer, width, eid, eval_sets=confirm)
                confirm[-1].update(layer=layer, width=width, tier=tier)

    def agg(rows, key):
        tot_w = sum(r["weights"] for r in rows)
        return sum(r[key] * r["weights"] for r in rows) / tot_w

    def tier_weighted(rows, key):
        out = 0.0
        for tier in TIERS:
            rs = [r for r in rows if r["tier"] == tier]
            out += TIER_W[tier] * agg(rs, key)
        return out

    # table/header charges (plain uint16 frequencies, like N04 plain mode)
    base_table_b = 288 * 8 * 2 + 2 * 256 * 2
    lift_table_b = 6 * 8 * 2 + LEVELS * 48 * 15 * 2 + 2 * 256 * 2
    hdr_b = 32 + 128  # header + alignment, per projection (N04 overhead)
    down_cls_b = 1536
    W = 3145728

    def est_bpw(rows, magkey, table_b, with_cls):
        ce = tier_weighted(rows, magkey) + 1.0 + tier_weighted(rows, "scale")
        extra = table_b + hdr_b + (down_cls_b if with_cls else 0)
        # half the projections are down (width 4096): apply class charge on 1/2
        return ce + (extra if not with_cls else table_b + hdr_b + down_cls_b / 2) * 8 / W

    screen_agg = {k: agg(screen, k) for k in
                  ["base_mag", "lift_mag", "scale", "base_emp"] + ["diag_" + n for n, _, _ in diag_defs]}
    confirm_tw = {k: tier_weighted(confirm, k) for k in ["base_mag", "lift_mag", "scale", "base_emp"]}
    gain_confirm = confirm_tw["base_mag"] - confirm_tw["lift_mag"]
    gain_screen = screen_agg["base_mag"] - screen_agg["lift_mag"]
    ctrl_gain = screen_agg["base_mag"] - float(np.mean([c["lift_axis1"] for c in ctrl]))

    result = {
        "hypothesis": "3-level reversible integer Haar lifting along axis0 on magnitude "
                      "indices, subband (scalebin x partner) coding, beats replicated N04 "
                      "(scalebin6 x channel8 x peakstate6) magnitude CE by >=0.020 BPW "
                      "held-out on confirmation draws {6,7}, layers {8,25}.",
        "threshold_success": 0.020, "threshold_failure": 0.005,
        "layers": list(LAYERS), "train_draws": list(TRAIN_DRAWS),
        "screen_draw": SCREEN_DRAW, "confirm_draws": list(CONFIRM_DRAWS),
        "weights_processed": weights_seen,
        "transform_roundtrip_mismatches": mismatches,
        "screening": screen_agg,
        "screening_gain_magCE_axis0": gain_screen,
        "control_axis1_screen_liftCE_mean": float(np.mean([c["lift_axis1"] for c in ctrl])),
        "control_axis1_gain_vs_base": ctrl_gain,
        "confirmation_tierweighted": confirm_tw,
        "confirmation_gain_magCE": gain_confirm,
        "verdict_vs_threshold": ("SUCCESS" if gain_confirm >= 0.020 else
                                 "FAILURE" if gain_confirm < 0.005 else "INCONCLUSIVE_SMALL"),
        "estimated_allin_bpw_confirmation": {
            "baseline_replicated": est_bpw(confirm, "base_mag", base_table_b, with_cls=True),
            "lifting": est_bpw(confirm, "lift_mag", lift_table_b, with_cls=False),
            "note": "frozen-table estimate; sign=1.0 raw; scale CE shared; tables uint16 plain; "
                    "down class 1536B charged to baseline only. No rANS stream emitted.",
        },
        "n04_reference": {"frozen_ce": 3.81574, "actual_bpw": 3.81996,
                          "note": "N04 confirm draws 6-7, all 28 layers; ours layers 8/25 only"},
        "elapsed_s": time.time() - t0,
        "screen_rows": screen, "confirm_rows": confirm, "control_rows": ctrl,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("screen_rows", "confirm_rows", "control_rows")}, indent=2))


if __name__ == "__main__":
    main()
