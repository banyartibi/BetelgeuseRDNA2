"""Q05 generative/residual screening: shared coordinate MLP (INR) + shared
per-axis profile lookup + per-record low-rank SVD predictors, with exact
residual corrections. Screening CE (ideal entropy coding) is labelled
estimate; a zlib-backed exact scheme on a subset is measured actual bytes.
numpy + stdlib only. CPU, single thread expected via env vars.
"""
import argparse, json, math, sys, time, zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "nemochonk"))
from n04_bank import inventory, routes  # noqa: E402
from n04_probe import split  # noqa: E402

MAGVAL = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.float32)
THRESH = np.array([0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0], dtype=np.float32)
FREQS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
NF = 18
F_DIM = 7 + 2 * NF + 6  # base + Fourier + scale_bin one-hot
WIDTHS = (768, 4096)
TRAIN_LAYERS = (19, 30)
ALL_LAYERS = (19, 30, 14)
TIER_W = np.array([51.0, 205.0, 256.0]) / 512.0
TIER_NAMES = ("hot", "warm", "cold")
BANK_W = 90_194_313_216
PAIR_W = 6_291_456


def unpack_full(t, eid):
    width = int(t.shape[0])
    rows = 98304 // (width // 32)
    raw = t.data.view(np.uint8).reshape(512, 98304, 17)[eid]
    a = raw.reshape(rows, width // 32, 17)
    p = a[..., 1:]
    q = np.concatenate((p & 15, p >> 4), axis=-1).reshape(rows, width)
    return q, a[..., 0].astype(np.int32)


def scale_bin(exp):
    return np.clip(exp - 118, 0, 5)


def fourier_table(n):
    frac = np.arange(n, dtype=np.float32) / max(1, n - 1)
    out = np.empty((n, NF), dtype=np.float32)
    k = 0
    for f in FREQS:
        ang = 2 * np.pi * f * frac
        out[:, k] = np.sin(ang); k += 1
        out[:, k] = np.cos(ang); k += 1
    return out


FOUR = {(r, c): None for r in ()}
def get_four(n):
    if not hasattr(get_four, "cache"):
        get_four.cache = {}
    if n not in get_four.cache:
        get_four.cache[n] = fourier_table(n)
    return get_four.cache[n]


def sample_features(rows, cols, width, row_idx, col_idx, exp):
    n = len(row_idx)
    X = np.empty((n, F_DIM), dtype=np.float32)
    e = exp[row_idx, col_idx // 32]
    X[:, 0] = np.clip(e - 118, 0, 5) / 5.0
    X[:, 1] = np.clip((e - 118) / 8.0, -1.0, 1.0)
    X[:, 2] = (col_idx % 32) / 31.0
    X[:, 3] = (col_idx // 32) / max(1, cols // 32 - 1)
    X[:, 4] = row_idx / max(1, rows - 1)
    X[:, 5] = col_idx / max(1, cols - 1)
    X[:, 6] = 1.0 if width == 4096 else 0.0
    X[:, 7:7 + NF] = get_four(rows)[row_idx]
    X[:, 7 + NF:7 + 2 * NF] = get_four(cols)[col_idx]
    X[:, 7 + 2 * NF:] = 0.0
    X[np.arange(n), 7 + 2 * NF + np.clip(e - 118, 0, 5)] = 1.0
    return X


def chunk_features(exp, rows, cols, width, r0, r1):
    R = r1 - r0
    n = R * cols
    X = np.empty((n, F_DIM), dtype=np.float32)
    sb = scale_bin(exp[r0:r1]).astype(np.float32)
    X[:, 0] = np.repeat(sb, 32, axis=1).ravel() / 5.0
    X[:, 1] = np.repeat(np.clip((exp[r0:r1] - 118) / 8.0, -1, 1).astype(np.float32), 32, axis=1).ravel()
    X[:, 2] = np.tile((np.arange(cols) % 32) / 31.0, R)
    X[:, 3] = np.tile((np.arange(cols) // 32) / max(1, cols // 32 - 1), R)
    X[:, 4] = np.repeat(np.arange(r0, r1) / max(1, rows - 1), cols)
    X[:, 5] = np.tile(np.arange(cols) / max(1, cols - 1), R)
    X[:, 6] = 1.0 if width == 4096 else 0.0
    X[:, 7:7 + NF] = np.repeat(get_four(rows)[r0:r1], cols, axis=0)
    X[:, 7 + NF:7 + 2 * NF] = np.tile(get_four(cols), (R, 1))
    X[:, 7 + 2 * NF:] = 0.0
    sb_int = np.repeat(scale_bin(exp[r0:r1]), 32, axis=1).ravel()
    X[np.arange(n), 7 + 2 * NF + sb_int] = 1.0
    return X


class JointMLP:
    def __init__(self, rng, h1=64, h2=32):
        self.p = {
            "W1": (rng.normal(0, math.sqrt(2 / F_DIM), (F_DIM, h1))).astype(np.float32),
            "b1": np.zeros(h1, np.float32),
            "W2": (rng.normal(0, math.sqrt(2 / h1), (h1, h2))).astype(np.float32),
            "b2": np.zeros(h2, np.float32),
            "Wm": (rng.normal(0, math.sqrt(2 / h2), (h2, 8))).astype(np.float32),
            "bm": np.zeros(8, np.float32),
            "ws": (rng.normal(0, math.sqrt(2 / h2), (h2, 1))).astype(np.float32),
            "bs": np.zeros(1, np.float32),
        }

    def forward(self, X):
        p = self.p
        z1 = X @ p["W1"] + p["b1"]; a1 = np.maximum(z1, 0)
        z2 = a1 @ p["W2"] + p["b2"]; a2 = np.maximum(z2, 0)
        lm = a2 @ p["Wm"] + p["bm"]
        ls = (a2 @ p["ws"] + p["bs"]).ravel()
        return (z1, a1, z2, a2, lm, ls)

    def predict(self, X):
        _, _, _, a2, lm, ls = self.forward(X)
        lm = lm - lm.max(1, keepdims=True)
        ex = np.exp(lm); pm = ex / ex.sum(1, keepdims=True)
        ps = 1 / (1 + np.exp(-np.clip(ls, -30, 30)))
        return pm, ps

    def train_batch(self, X, ym, ys, state, lr=0.003):
        p = self.p
        n = len(X)
        z1, a1, z2, a2, lm, ls = self.forward(X)
        mx = lm.max(1, keepdims=True); ex = np.exp(lm - mx); pm = ex / ex.sum(1, keepdims=True)
        ce = float(-np.log(np.maximum(pm[np.arange(n), ym], 1e-30)).mean())
        ps = 1 / (1 + np.exp(-np.clip(ls, -30, 30)))
        bce = float(np.mean(np.logaddexp(0, ls) - ys * ls))
        dlm = pm.copy(); dlm[np.arange(n), ym] -= 1; dlm /= n
        dls = ((ps - ys) / n).reshape(-1, 1) * 0.3  # sign loss down-weighted vs mag
        g = {}
        g["Wm"] = a2.T @ dlm; g["bm"] = dlm.sum(0)
        g["ws"] = a2.T @ dls; g["bs"] = dls.sum(0)
        da2 = dlm @ p["Wm"].T + dls @ p["ws"].T
        dz2 = da2 * (z2 > 0)
        g["W2"] = a1.T @ dz2; g["b2"] = dz2.sum(0)
        dz1 = (dz2 @ p["W2"].T) * (z1 > 0)
        g["W1"] = X.T @ dz1; g["b1"] = dz1.sum(0)
        t = state["t"] + 1; state["t"] = t
        for k in p:
            state["m"][k] = 0.9 * state["m"][k] + 0.1 * g[k]
            state["v"][k] = 0.999 * state["v"][k] + 0.001 * g[k] ** 2
            mh = state["m"][k] / (1 - 0.9 ** t); vh = state["v"][k] / (1 - 0.999 ** t)
            p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return ce, bce

    def eval_ce(self, X, ym, ys):
        pm, ps = self.predict(X)
        ce = float(-np.log2(np.maximum(pm[np.arange(len(X)), ym], 1e-30)).sum())
        _, _, _, _, _, ls = self.forward(X)
        bce = float(np.sum((np.logaddexp(0, ls) - ys * ls)) / math.log(2))
        return ce, bce

    def nparams(self):
        return int(sum(v.size for v in self.p.values()))

    def fp16_bytes(self):
        return int(sum(v.size * 2 for v in self.p.values()))

    def round_fp16(self):
        for k in self.p:
            self.p[k] = self.p[k].astype(np.float16).astype(np.float32)


def hist_ce(train_counts, ctx, y, nctx, nclass):
    """Held-out CE bits sum for symbols with ctx ctx_flat and labels y."""
    cnt = train_counts + 0.5
    logp = np.log2(cnt / cnt.sum(1, keepdims=True))
    idx = ctx * nclass + y
    return float(-logp.ravel()[idx].sum())


def runs_entropy(mask2d):
    """Bits/symbol for miss mask via per-row run-length empirical dist (fitted, optimistic)."""
    counts = {}; total_runs = 0
    for row in mask2d:
        ch = np.flatnonzero(np.diff(row.astype(np.int8)))
        bounds = np.concatenate(([-1], ch, [len(row) - 1]))
        lens = np.diff(bounds)
        for L in lens:
            counts[int(L)] = counts.get(int(L), 0) + 1
        total_runs += len(lens)
    n = mask2d.size
    ent_per_run = 0.0
    for c in counts.values():
        p = c / total_runs
        ent_per_run -= p * math.log2(p)
    return ent_per_run * total_runs / n, float(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(20261222)
    root = Path.home() / "fluxaeros-data"
    gpath = Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"
    print("inventory...", flush=True)
    tens = inventory(gpath)
    _, stats = routes(root)
    splits = {L: split(L, stats) for L in ALL_LAYERS}  # (8 draws, 3 tiers)

    def expert(L, draw, tier):
        return int(splits[L][draw, tier])

    # ---- pass 1: train hists (scale, g0 mag, sign|mag,scale, scale-prev), profiles, MLP samples
    h_g0 = np.zeros((6, 8), np.float64)
    h_scale_prev = np.zeros((7, 256), np.float64)
    h_sign_ms = np.zeros((48, 2), np.float64)
    prof_sum = {w: {"row": None, "col": None, "nrow": 0, "ncol": 0} for w in WIDTHS}
    Xs, yms, yss = [], [], []
    per_proj_sample = 60000 if not args.quick else 8000
    train_proj_list = []
    for L in TRAIN_LAYERS:
        for draw in (0, 1, 2):
            for tier in range(3):
                eid = expert(L, draw, tier)
                train_proj_list.append((L, draw, tier, eid))
    pass1_t = time.time()
    for (L, draw, tier, eid) in train_proj_list:
        for w in WIDTHS:
            t = tens[L, w]
            q, exp = unpack_full(t, eid)
            rows, cols = q.shape
            mag = (q & 7).astype(np.int32); sgn = (q >> 3).astype(np.int32)
            sb6 = scale_bin(exp)
            sbe = np.repeat(sb6, 32, axis=1)
            h_g0 += np.bincount((sbe * 8 + mag).ravel(), minlength=48).reshape(6, 8)
            h_sign_ms += np.bincount(((sbe * 8 + mag) * 2 + sgn).ravel(), minlength=96).reshape(48, 2)
            sctx = np.zeros_like(exp); sctx[:, 1:] = 1 + scale_bin(exp[:, :-1])
            h_scale_prev += np.bincount((sctx * 256 + exp).ravel(), minlength=7 * 256).reshape(7, 256)
            ps = prof_sum[w]
            if ps["row"] is None:
                ps["row"] = np.zeros(rows); ps["col"] = np.zeros(cols)
            ps["row"] += mag.sum(1); ps["col"] += mag.sum(0)
            ps["nrow"] += cols; ps["ncol"] += rows
            idx = rng.integers(0, q.size, per_proj_sample)
            ri = (idx // cols).astype(np.int32); ci = (idx % cols).astype(np.int32)
            Xs.append(sample_features(rows, cols, w, ri, ci, exp))
            yms.append(mag.ravel()[idx].astype(np.int64)); yss.append(sgn.ravel()[idx].astype(np.float32))
            del q, exp, mag, sgn, sbe
        print(f"pass1 L{L} d{draw} t{tier} eid{eid} {time.time()-pass1_t:.1f}s", flush=True)
    X = np.concatenate(Xs); ym = np.concatenate(yms); ys = np.concatenate(yss)
    del Xs, yms, yss
    profiles = {}
    for w in WIDTHS:
        profiles[w] = {
            "row_mean": prof_sum[w]["row"] / prof_sum[w]["nrow"],
            "col_mean": prof_sum[w]["col"] / prof_sum[w]["ncol"],
        }
    def make_edges(vals, nb):
        qs = [i / nb for i in range(1, nb)]
        e = np.unique(np.quantile(vals, qs))
        return e
    edges = {}
    for w in WIDTHS:
        edges[w] = {
            "row8": make_edges(profiles[w]["row_mean"], 8), "col8": make_edges(profiles[w]["col_mean"], 8),
            "row4": make_edges(profiles[w]["row_mean"], 4), "col4": make_edges(profiles[w]["col_mean"], 4),
        }
    def bin_of(vals, e):
        return np.searchsorted(e, vals, side="right").astype(np.int32)
    # bins counts may be <8 if duplicate edges; use fixed 8/4 slots with searchsorted max
    print("profiles: ", {w: (float(profiles[w]['row_mean'].min()), float(profiles[w]['row_mean'].max()),
                             float(profiles[w]['col_mean'].min()), float(profiles[w]['col_mean'].max())) for w in WIDTHS}, flush=True)

    # ---- pass 2: profile-context train hists
    h_row = np.zeros((6 * 8, 8)); h_col = np.zeros((6 * 8, 8))
    h_both44 = np.zeros((6 * 16, 8)); h_both88 = np.zeros((6 * 64, 8))
    for (L, draw, tier, eid) in train_proj_list:
        for w in WIDTHS:
            q, exp = unpack_full(tens[L, w], eid)
            mag = (q & 7).astype(np.int32)
            rows, cols = q.shape
            rb8 = bin_of(profiles[w]["row_mean"], edges[w]["row8"])
            cb8 = bin_of(profiles[w]["col_mean"], edges[w]["col8"])
            rb4 = bin_of(profiles[w]["row_mean"], edges[w]["row4"])
            cb4 = bin_of(profiles[w]["col_mean"], edges[w]["col4"])
            sbe = np.repeat(scale_bin(exp), 32, axis=1)
            ctx_row = (sbe * 8 + rb8[:, None]).ravel()
            ctx_col = (sbe * 8 + cb8[None, :]).ravel()
            ctx44 = (sbe * 16 + rb4[:, None] * 4 + cb4[None, :]).ravel()
            ctx88 = (sbe * 64 + rb8[:, None] * 8 + cb8[None, :]).ravel()
            m = mag.ravel()
            h_row += np.bincount(ctx_row * 8 + m, minlength=48 * 8).reshape(48, 8)
            h_col += np.bincount(ctx_col * 8 + m, minlength=48 * 8).reshape(48, 8)
            h_both44 += np.bincount(ctx44 * 8 + m, minlength=96 * 8).reshape(96, 8)
            h_both88 += np.bincount(ctx88 * 8 + m, minlength=384 * 8).reshape(384, 8)
            del q, exp, mag
    pass2_t = time.time() - pass1_t
    print(f"pass2 done {pass2_t:.1f}s dataset {X.shape}", flush=True)

    # ---- train joint MLP
    n = len(X); perm = rng.permutation(n); vi = perm[:100_000]; ti = perm[100_000:]
    Xtr, ymt, yst = X[ti], ym[ti], ys[ti]
    net = JointMLP(rng)
    state = {"t": 0, "m": {k: np.zeros_like(v) for k, v in net.p.items()}, "v": {k: np.zeros_like(v) for k, v in net.p.items()}}
    iters = 120 if args.quick else 700
    train_t0 = time.time()
    for it in range(iters):
        bidx = rng.integers(0, len(Xtr), 16384)
        ce, bce = net.train_batch(Xtr[bidx], ymt[bidx], yst[bidx], state)
        if (it + 1) % 75 == 0 or it == 0:
            vce, vbce = net.eval_ce(X[vi], ym[vi], ys[vi])
            print(f"iter {it+1} trainCE {ce/math.log(2):.4f} trainBCE {bce/math.log(2):.4f} valCE {vce/len(vi):.4f} valBCE {vbce/len(vi):.4f} {time.time()-train_t0:.1f}s", flush=True)
    train_time = time.time() - train_t0
    vce_pre, vbce_pre = net.eval_ce(X[vi], ym[vi], ys[vi])
    _lp = np.log2((h_g0 + 0.5) / (h_g0 + 0.5).sum(1, keepdims=True))
    _sbv = np.clip(np.round(X[vi, 0] * 5).astype(int), 0, 5)
    g0_val_ce = float(-_lp[_sbv, ym[vi]].mean())
    net.round_fp16()
    vce16, vbce16 = net.eval_ce(X[vi], ym[vi], ys[vi])
    mlp_info = {"params": net.nparams(), "fp16_bytes": net.fp16_bytes(), "train_seconds": train_time,
                "val_mag_ce_f32": vce_pre / len(vi), "val_sign_ce_f32": vbce_pre / len(vi),
                "val_mag_ce_fp16": vce16 / len(vi), "val_sign_ce_fp16": vbce16 / len(vi),
                "val_g0_mag_ce": g0_val_ce,
                "iterations": iters, "dataset_symbols": int(n), "val_symbols": int(len(vi))}
    print("mlp", mlp_info, flush=True)
    del X, Xtr

    # precompute argmax tables
    def argmax_table(h):
        return np.argmax(h + 0.5, axis=1)
    pred_g0 = argmax_table(h_g0); pred_row = argmax_table(h_row); pred_col = argmax_table(h_col)
    pred_b44 = argmax_table(h_both44); pred_b88 = argmax_table(h_both88); pred_sign_ms = argmax_table(h_sign_ms)
    logp_g0 = np.log2((h_g0 + 0.5) / (h_g0 + 0.5).sum(1, keepdims=True))
    logp_row = np.log2((h_row + 0.5) / (h_row + 0.5).sum(1, keepdims=True))
    logp_col = np.log2((h_col + 0.5) / (h_col + 0.5).sum(1, keepdims=True))
    logp_b44 = np.log2((h_both44 + 0.5) / (h_both44 + 0.5).sum(1, keepdims=True))
    logp_b88 = np.log2((h_both88 + 0.5) / (h_both88 + 0.5).sum(1, keepdims=True))
    logp_scale = np.log2((h_scale_prev + 0.5) / (h_scale_prev + 0.5).sum(1, keepdims=True))
    logp_sign = np.log2((h_sign_ms + 0.5) / (h_sign_ms + 0.5).sum(1, keepdims=True))

    def mlp_eval_proj(q, exp, w, want_pred=False):
        rows, cols = q.shape
        mag = (q & 7).astype(np.int64); sgn = (q >> 3).astype(np.int64)
        bits_m = 0.0; bits_s = 0.0; hitm = 0; hits = 0; hitc = 0
        pm_all = np.empty(q.shape, np.uint8) if want_pred else None
        ps_all = np.empty(q.shape, np.uint8) if want_pred else None
        t0 = time.time()
        for r0 in range(0, rows, 128):
            r1 = min(rows, r0 + 128)
            Xc = chunk_features(exp, rows, cols, w, r0, r1)
            pm, ps = net.predict(Xc)
            mt = mag[r0:r1].ravel(); st = sgn[r0:r1].ravel()
            bits_m += float(-np.log2(np.maximum(pm[np.arange(len(mt)), mt], 1e-30)).sum())
            ls = np.log(np.maximum(ps, 1e-12) / np.maximum(1 - ps, 1e-12))
            bits_s += float(((np.logaddexp(0, ls) - st * ls) / math.log(2)).sum())
            ap = np.argmax(pm, axis=1); asp = (ps > 0.5).astype(np.int64)
            hitm += int((ap == mt).sum()); hits += int((asp == st).sum()); hitc += int(((ap == mt) & (asp == st)).sum())
            if want_pred:
                pm_all[r0:r1] = ap.reshape(r1 - r0, cols).astype(np.uint8)
                ps_all[r0:r1] = asp.reshape(r1 - r0, cols).astype(np.uint8)
            del Xc, pm, ps
        dt = time.time() - t0
        return dict(bits_mag=bits_m, bits_sign=bits_s, mag_hit=hitm, sign_hit=hits, code_hit=hitc,
                    seconds=dt, pred_mag=pm_all, pred_sign=ps_all)

    def eval_proj(L, draw, tier, eid, w, do_runs=False):
        q, exp = unpack_full(tens[L, w], eid)
        rows, cols = q.shape
        mag = (q & 7).astype(np.int32); sgn = (q >> 3).astype(np.int32)
        sb6 = scale_bin(exp); sbe = np.repeat(sb6, 32, axis=1)
        sctx = np.zeros_like(exp); sctx[:, 1:] = 1 + scale_bin(exp[:, :-1])
        scale_bits = float(-logp_scale[sctx, exp].sum())
        # empirical scale entropy (fitted on this proj)
        sc_counts = np.bincount(exp.ravel(), minlength=256).astype(float)
        pp = sc_counts[sc_counts > 0] / sc_counts.sum()
        scale_emp_bits = float(-(pp * np.log2(pp)).sum() * exp.size)
        m = mag.ravel()
        def ce_of(logp, ctx):
            return float(-logp[ctx, m].sum())
        rb8 = bin_of(profiles[w]["row_mean"], edges[w]["row8"]); cb8 = bin_of(profiles[w]["col_mean"], edges[w]["col8"])
        rb4 = bin_of(profiles[w]["row_mean"], edges[w]["row4"]); cb4 = bin_of(profiles[w]["col_mean"], edges[w]["col4"])
        ctx_row = (sbe * 8 + rb8[:, None]).ravel(); ctx_col = (sbe * 8 + cb8[None, :]).ravel()
        ctx44 = (sbe * 16 + rb4[:, None] * 4 + cb4[None, :]).ravel(); ctx88 = (sbe * 64 + rb8[:, None] * 8 + cb8[None, :]).ravel()
        ctx_g0 = sbe.ravel()
        res = {"layer": L, "draw": draw, "tier": TIER_NAMES[tier], "eid": eid, "width": w, "n": int(q.size),
               "scale_bits_frozen": scale_bits, "scale_bits_empirical": scale_emp_bits,
               "g0_bits": ce_of(logp_g0, ctx_g0), "prof_row_bits": ce_of(logp_row, ctx_row),
               "prof_col_bits": ce_of(logp_col, ctx_col), "prof_b44_bits": ce_of(logp_b44, ctx44),
               "prof_b88_bits": ce_of(logp_b88, ctx88),
               "g0_hit": int((pred_g0[ctx_g0] == m).sum()), "prof_row_hit": int((pred_row[ctx_row] == m).sum()),
               "prof_col_hit": int((pred_col[ctx_col] == m).sum()), "prof_b44_hit": int((pred_b44[ctx44] == m).sum()),
               "prof_b88_hit": int((pred_b88[ctx88] == m).sum()),
               "sign_ms_bits": float(-logp_sign[sbe.ravel() * 8 + m, sgn.ravel()].sum()),
               "sign_ms_hit": int((pred_sign_ms[sbe.ravel() * 8 + m] == sgn.ravel()).sum())}
        # per-record empirical profile diagnostic (fitted on this proj; optimistic)
        own_row = mag.mean(1); own_col = mag.mean(0)
        for name, own, axis in (("row", own_row, 0), ("col", own_col, 1)):
            e8 = np.unique(np.quantile(own, [i / 8 for i in range(1, 8)]))
            b = np.searchsorted(e8, own, side="right").astype(np.int32)
            nb = int(b.max()) + 1
            ctx = (sbe * nb + (b[:, None] if axis == 0 else b[None, :])).ravel()
            hh = np.bincount(ctx * 8 + m, minlength=6 * nb * 8).reshape(6 * nb, 8).astype(float)
            pr = hh / np.maximum(hh.sum(1, keepdims=True), 1)
            ent = 0.0
            nz = hh > 0
            ent = float(-(hh[nz] * np.log2(pr[nz])).sum())
            res[f"own_{name}_emp_bits"] = ent
        ml = mlp_eval_proj(q, exp, w)
        res.update({"mlp_mag_bits": ml["bits_mag"], "mlp_sign_bits": ml["bits_sign"],
                    "mlp_mag_hit": ml["mag_hit"], "mlp_sign_hit": ml["sign_hit"], "mlp_code_hit": ml["code_hit"],
                    "mlp_seconds": ml["seconds"]})
        if do_runs:
            miss_mlp = (ml["pred_mag"] is None)
            g0_pred = pred_g0[sbe].astype(np.int32)
            miss_g0 = g0_pred != mag
            # need mlp pred: rerun cheap? mlp_eval without pred; compute runs using hit only not possible.
            # Recompute mlp pred via want_pred path only for run subset handled outside.
            res["g0_miss_frac"] = float(miss_g0.mean())
            rb, _ = runs_entropy(miss_g0); res["g0_miss_run_bpw"] = rb
            p = float(miss_g0.mean())
            res["g0_miss_bitmap_bpw"] = float(-(p * math.log2(max(p, 1e-12)) + (1 - p) * math.log2(max(1 - p, 1e-12)))) if 0 < p < 1 else 0.0
        del q, exp, mag, sgn
        return res

    eval_sets = []
    for L in ALL_LAYERS:
        for tier in range(3):
            eval_sets.append((L, 3, tier, expert(L, 3, tier), "test3"))
    conf_sets = []
    if not args.quick:
        for L in ALL_LAYERS:
            for draw in (6, 7):
                for tier in range(3):
                    conf_sets.append((L, draw, tier, expert(L, draw, tier), "conf"))
    per_proj = []
    mlp_run_proj = []
    for (L, draw, tier, eid, grp) in eval_sets + conf_sets:
        for w in WIDTHS:
            r = eval_proj(L, draw, tier, eid, w, do_runs=(grp == "test3"))
            r["group_set"] = grp
            per_proj.append(r)
            print(f"eval {grp} L{L} d{draw} {TIER_NAMES[tier]} w{w} eid{eid} g0={r['g0_bits']/r['n']:.4f} "
                  f"prof88={r['prof_b88_bits']/r['n']:.4f} mlp={r['mlp_mag_bits']/r['n']:.4f} mlpsign={r['mlp_sign_bits']/r['n']:.4f} "
                  f"mlphit={r['mlp_mag_hit']/r['n']:.4f} {time.time()-t_start:.0f}s", flush=True)

    # MLP miss-run structure + exact zlib codec on subset (draw3, warm, layers 19,30,14)
    struct = {}
    zlib_rows = []
    for L in ALL_LAYERS:
        for w in WIDTHS:
            eid = expert(L, 3, 1)
            q, exp = unpack_full(tens[L, w], eid)
            mag = (q & 7).astype(np.int32); sgn = (q >> 3).astype(np.int32)
            ml = mlp_eval_proj(q, exp, w, want_pred=True)
            miss = ml["pred_mag"] != mag
            rb, _ = runs_entropy(miss)
            p_miss = float(miss.mean())
            bitmap_bpw = float(-(p_miss * math.log2(p_miss) + (1 - p_miss) * math.log2(1 - p_miss)))
            packed = np.packbits(miss)
            zraw = zlib.compress(packed.tobytes(), 6)
            key = f"L{L}_w{w}"
            struct[key] = {"mlp_mag_miss_frac": p_miss, "mlp_mag_hit_frac": 1 - p_miss,
                           "mlp_miss_run_bpw_fitted": rb, "mlp_miss_bitmap_indep_bpw": bitmap_bpw,
                           "mlp_miss_zlib_bytes": len(zraw), "mlp_miss_zlib_bpw": 8 * len(zraw) / q.size}
            print("struct", key, struct[key], flush=True)
            # exact zlib scheme: scales zlib + resid_mag bytes zlib + resid_sign packed zlib
            t_enc = time.time()
            resid_m = ((mag - ml["pred_mag"].astype(np.int32)) & 7).astype(np.uint8)
            resid_s = (sgn ^ ml["pred_sign"].astype(np.int32))
            enc_scales = zlib.compress(exp.astype(np.uint8).tobytes(), 6)
            enc_rm = zlib.compress(resid_m.tobytes(), 6)
            enc_rs = zlib.compress(np.packbits(resid_s).tobytes(), 6)
            enc_time = time.time() - t_enc
            t_dec = time.time()
            exp_r = np.frombuffer(zlib.decompress(enc_scales), dtype=np.uint8).reshape(exp.shape).astype(np.int32)
            rm_r = np.frombuffer(zlib.decompress(enc_rm), dtype=np.uint8).reshape(q.shape).astype(np.int32)
            rs_r = np.unpackbits(np.frombuffer(zlib.decompress(enc_rs), dtype=np.uint8))[:q.size].reshape(q.shape)
            # predictions recomputed from decoded scales (same code path)
            ml2 = mlp_eval_proj(q, exp_r, w, want_pred=True)
            mag_r = (ml2["pred_mag"].astype(np.int32) + rm_r) & 7
            sgn_r = ml2["pred_sign"].astype(np.int32) ^ rs_r.astype(np.int32)
            mism = int((((mag_r & 7) != mag) | ((((sgn_r & 1) << 3) | (mag_r & 7)) != q) & False).sum())
            mism = int(np.count_nonzero(((sgn_r & 1) << 3 | (mag_r & 7)) != q))
            dec_time = time.time() - t_dec
            total_bytes = len(enc_scales) + len(enc_rm) + len(enc_rs)
            zlib_rows.append({"layer": L, "width": w, "eid": eid, "n": int(q.size),
                              "enc_scales_bytes": len(enc_scales), "enc_residmag_bytes": len(enc_rm),
                              "enc_residsign_bytes": len(enc_rs), "total_bytes_excl_params": total_bytes,
                              "bpw_excl_params": 8 * total_bytes / q.size, "mismatches": mism,
                              "enc_seconds": enc_time, "dec_seconds_incl_repred": dec_time,
                              "raw_native_bytes": int(exp.size * 17)})
            print("zlib", zlib_rows[-1], flush=True)
            del q, exp, mag, sgn, ml, ml2

    # ---- SVD per-record generator subset
    svd_rows = []
    for L in ALL_LAYERS:
        for tier in (0, 1):
            eid = expert(L, 3, tier)
            for w in WIDTHS:
                q, exp = unpack_full(tens[L, w], eid)
                rows, cols = q.shape
                signed = np.where((q >> 3) == 1, -MAGVAL[q & 7], MAGVAL[q & 7]).astype(np.float32)
                t0 = time.time()
                U, S, Vt = np.linalg.svd(signed, full_matrices=False)
                svd_t = time.time() - t0
                total_e = float((S.astype(np.float64) ** 2).sum())
                mag = (q & 7).astype(np.int32); sgn = (q >> 3).astype(np.int32)
                sb6 = scale_bin(exp); sbe = np.repeat(sb6, 32, axis=1)
                for rank in (8, 16, 32):
                    if rank > len(S):
                        continue
                    approx = (U[:, :rank] * S[:rank]) @ Vt[:rank]
                    pred_mag = np.digitize(np.abs(approx), THRESH).astype(np.int32)
                    pred_sgn = (approx < 0).astype(np.int32)
                    delta = (mag - pred_mag) & 7
                    hh = np.bincount((sbe * 8 + delta).ravel(), minlength=48).reshape(6, 8).astype(float)
                    pr = hh / np.maximum(hh.sum(1, keepdims=True), 1)
                    ent = float(-(hh[hh > 0] * np.log2(pr[hh > 0])).sum())
                    sdelta = sgn ^ pred_sgn
                    ps = float(sdelta.mean())
                    sign_ent = float(-(ps * math.log2(max(ps, 1e-12)) + (1 - ps) * math.log2(max(1 - ps, 1e-12)))) * q.size if 0 < ps < 1 else 0.0
                    params_fp16 = rank * (rows + cols)
                    svd_rows.append({"layer": L, "tier": TIER_NAMES[tier], "eid": eid, "width": w, "rank": rank,
                                     "mag_hit": float((pred_mag == mag).mean()), "sign_hit": float((pred_sgn == sgn).mean()),
                                     "code_hit": float(((pred_mag == mag) & (pred_sgn == sgn)).mean()),
                                     "resid_mag_emp_bpw": ent / q.size, "resid_sign_emp_bpw": sign_ent / q.size,
                                     "energy_captured": float((S[:rank].astype(np.float64) ** 2).sum() / total_e),
                                     "params_fp16_bytes": int(params_fp16 * 2),
                                     "params_fp16_bpw": 8 * params_fp16 * 2 / q.size,
                                     "params_fp32_bpw": 8 * params_fp16 * 4 / q.size,
                                     "svd_seconds": svd_t})
                del q, exp, signed, U, Vt
                print("svd", svd_rows[-1], flush=True)

    # ---- aggregation tier-weighted
    def aggregate(rows, layers_filter):
        sel = [r for r in rows if r["layer"] in layers_filter]
        out = {}
        fields = ["g0_bits", "prof_row_bits", "prof_col_bits", "prof_b44_bits", "prof_b88_bits",
                  "mlp_mag_bits", "mlp_sign_bits", "sign_ms_bits", "scale_bits_frozen", "scale_bits_empirical",
                  "own_row_emp_bits", "own_col_emp_bits"]
        for f in fields:
            v = 0.0
            for ti, tn in enumerate(TIER_NAMES):
                sub = [r for r in sel if r["tier"] == tn]
                if not sub: continue
                v += TIER_W[ti] * (sum(r[f] for r in sub) / sum(r["n"] for r in sub))
            out[f + "_bpw"] = v
        for f in ["g0_hit", "prof_row_hit", "prof_col_hit", "prof_b44_hit", "prof_b88_hit", "mlp_mag_hit", "mlp_sign_hit", "mlp_code_hit"]:
            v = 0.0
            for ti, tn in enumerate(TIER_NAMES):
                sub = [r for r in sel if r["tier"] == tn]
                if not sub: continue
                v += TIER_W[ti] * (sum(r[f] for r in sub) / sum(r["n"] for r in sub))
            out[f + "_frac"] = v
        out["n_proj"] = len(sel); out["n_weights"] = int(sum(r["n"] for r in sel))
        out["layers"] = sorted(set(r["layer"] for r in sel))
        sb = out["scale_bits_frozen_bpw"]
        out["total_g0_screen_bpw"] = out["g0_bits_bpw"] + out["sign_ms_bits_bpw"] + sb
        out["total_prof_b88_screen_bpw"] = out["prof_b88_bits_bpw"] + out["sign_ms_bits_bpw"] + sb
        out["total_mlp_screen_bpw"] = out["mlp_mag_bits_bpw"] + out["mlp_sign_bits_bpw"] + sb
        out["total_mlp_fairsign_bpw"] = out["mlp_mag_bits_bpw"] + 1.0 + sb
        out["total_g0_fairsign_bpw"] = out["g0_bits_bpw"] + 1.0 + sb
        return out

    agg = {}
    for grp, layers in (("test3_heldout14", (14,)), ("test3_within1930", (19, 30)), ("test3_all", (14, 19, 30))):
        agg[grp] = aggregate([r for r in per_proj if r["group_set"] == "test3"], layers)
    for grp, layers in (("conf_heldout14", (14,)), ("conf_within1930", (19, 30)), ("conf_all", (14, 19, 30))):
        agg[grp] = aggregate([r for r in per_proj if r["group_set"] == "conf"], layers)
    # by width (test3, all layers, unweighted pooled for diagnostics)
    def by_width():
        out = {}
        for w in WIDTHS:
            sub = [r for r in per_proj if r["group_set"] == "test3" and r["width"] == w]
            nn = sum(r["n"] for r in sub)
            out[str(w)] = {f: sum(r[f] for r in sub) / nn for f in
                           ["g0_bits", "prof_b88_bits", "mlp_mag_bits", "mlp_sign_bits", "scale_bits_frozen"]}
            out[str(w)]["own_col_emp_bpw"] = sum(r["own_col_emp_bits"] for r in sub) / nn
            out[str(w)]["own_row_emp_bpw"] = sum(r["own_row_emp_bits"] for r in sub) / nn
        return out
    # generator accounting
    mlp_bytes = mlp_info["fp16_bytes"]
    hist_bytes = int(h_g0.size * 2 + h_scale_prev.size * 2 + h_sign_ms.size * 2 + h_both88.size * 2)
    prof_bytes = int(sum(profiles[w]["row_mean"].size + profiles[w]["col_mean"].size for w in WIDTHS) * 1)  # uint8 quantised profile
    gen_amort = {"mlp_fp16_bytes": mlp_bytes, "mlp_params": mlp_info["params"],
                 "mlp_bpw_over_bank": 8 * mlp_bytes / BANK_W,
                 "mlp_bpw_per_pair_14336": 8 * mlp_bytes / (14336 * PAIR_W),
                 "mlp_bpw_per_projection_standalone": 8 * mlp_bytes / PAIR_W * 2,
                 "mlp_bpw_x28_layers": 28 * 8 * mlp_bytes / BANK_W,
                 "hist_tables_bytes_once": hist_bytes, "hist_bpw_over_bank": 8 * hist_bytes / BANK_W,
                 "profile_uint8_bytes_once": prof_bytes, "profile_bpw_over_bank": 8 * prof_bytes / BANK_W}
    mlp_seconds_total = float(sum(r["mlp_seconds"] for r in per_proj))
    mlp_weights_total = int(sum(r["n"] for r in per_proj))
    result = {"schema": "q05-generative-residual-v1", "quick": bool(args.quick),
              "splits": {"train_layers": list(TRAIN_LAYERS), "train_draws": [0, 1, 2], "test_draw": 3,
                         "conf_draws": [6, 7], "heldout_layer_headline": 14,
                         "train_experts": [[L, d, TIER_NAMES[t], expert(L, d, t)] for L in TRAIN_LAYERS for d in (0, 1, 2) for t in range(3)]},
              "mlp": mlp_info, "gen_accounting": gen_amort, "aggregates_tierweighted": agg,
              "by_width_test3_pooled": by_width(), "per_proj": per_proj,
              "miss_structure_mlp": struct, "zlib_exact_rows": zlib_rows, "svd_rows": svd_rows,
              "throughput": {"mlp_predict_seconds_all_eval": mlp_seconds_total,
                             "mlp_predict_symbols": mlp_weights_total,
                             "mlp_predict_Msyms": mlp_weights_total / mlp_seconds_total / 1e6,
                             "mlp_predict_MBps_raw17": mlp_weights_total * 17 / 32 / mlp_seconds_total / 1e6,
                             "wall_seconds_total": time.time() - t_start},
              "features": {"F": F_DIM, "freqs": FREQS,
                           "base": ["scale_bin/5", "exp_norm", "pos_in_block/31", "block_frac", "row_frac", "col_frac", "width4096_flag"],
                           "fourier": "sin/cos(row_frac*f), sin/cos(col_frac*f), scale_bin one-hot(6)"},
              "notes": ["screening CE = held-out cross-entropy with train-fitted (0.5-smoothed) tables / fp16-rounded MLP; ideal entropy coding assumed, NOT actual bytes",
                        "zlib rows are actual bytes of a concrete exact scheme (scales zlib + argmax resid bytes zlib + packed sign resid zlib), params excluded there, charged in gen_accounting",
                        "SVD resid entropies are fitted empirical on the same projection (optimistic), params charged per record"]}
    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, indent=2))
    print("WROTE", out_path, flush=True)
    for k, v in agg.items():
        print(k, {kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in v.items() if "total" in kk or kk in ("g0_bits_bpw", "mlp_mag_bits_bpw", "prof_b88_bits_bpw", "mlp_sign_bits_bpw", "sign_ms_bits_bpw", "scale_bits_frozen_bpw")}, flush=True)


if __name__ == "__main__":
    main()
