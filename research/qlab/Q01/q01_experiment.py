"""Q01: quantisation-inspired codebook predictors for MXFP4 magnitudes, exact residuals.

Attack: magnitude term (sign stays raw at 1 bit/weight; scale uses the N04
two-context model). Hypotheses tested are discrete-representation predictors
that N04 did not test:
  CQ   channel-vector codebooks: per-channel magnitude-fraction vectors (or
       scalar channel-mean bins, or scale-profile vectors) are vector/scalar
       quantised to a codeword; magnitudes are coded conditional on
       (scale bin, codeword [, N04 peak state]). Assignment bits and codebook
       storage are charged in the all-in estimate.
  BQ   block vector quantisation: whole 32-magnitude blocks are predicted by
       a nearest codeword (lookahead index, charged), residual magnitudes
       coded conditional on (scale bin, predicted magnitude).
  AQ   two-stage additive/residual VQ over 32-blocks (sum of two codewords).
  LAT  value-space (E2M1 level) lattice-style VQ over 32-blocks.
Exactness: residual coding carries the full magnitude, so every original
code (including both signed zeros) is restored by construction; this is
verified by byte-exact repacking on a subset. No entropy-byte encoder is
built: encoded BPW is an idealised -sum log2 p estimate plus itemised
overhead, labelled as an estimate everywhere.

Splits (n04_probe.split, seed 400+layer): draws 0-2 train, draw 3 screen,
draws 6-7 confirmation. Layers {3,14,25,37}. Held-out-layer check: schemes
retrained excluding layer 37 and evaluated on layer 37 only.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "nemochonk"))

from n04_bank import inventory, routes, groups  # noqa: E402
from n04_probe import split, unpack as probe_unpack  # noqa: E402

LAYERS = [3, 14, 25, 37]
HELDOUT_LAYER = 37
WIDTHS = (768, 4096)
WEIGHTS_PER_PROJ = 3145728
BLOCKS = 98304
BANK_WEIGHTS = 90194313216
TIER_W = {"hot": 51, "warm": 205, "cold": 256}
LEVELS = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.float32)
MIDPOINTS = np.array([0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0], dtype=np.float32)
FQ_KS = [8, 32, 64, 128, 256]
MB_KS = [8, 32, 64, 128]
SP_KS = [8, 32]
BQ_KS = [16, 64, 256]
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- unpacking
def unpack_full(t, eid):
    raw = t.data.view(np.uint8).reshape(512, BLOCKS, 17)[eid]
    exp = raw[:, 0].copy()
    p = raw[:, 1:]
    q = np.empty((BLOCKS, 32), np.uint8)
    q[:, :16] = p & 15
    q[:, 16:] = p >> 4
    return q, exp, raw.copy()


def repack(q, exp):
    raw = np.empty((BLOCKS, 17), np.uint8)
    raw[:, 0] = exp.astype(np.uint8)
    raw[:, 1:] = q[:, :16] | (q[:, 16:] << 4)
    return raw


def matrices(q, exp, width):
    """Return mags M and ebin E as (samples, channels) for channel stats."""
    m = (q & 7).astype(np.int64)
    ebin = np.clip(exp.astype(np.int64) - 118, 0, 5)
    if width == 4096:
        M = m.reshape(768, 128, 32).reshape(768, 4096)
        E = np.repeat(ebin.reshape(768, 128), 32, axis=1)
    else:
        M = m.reshape(4096, 24, 32).reshape(4096, 768)
        E = np.repeat(ebin.reshape(4096, 24), 32, axis=1)
        M, E = M.T, E.T
    return M, E


def chan8_per_position(q, exp, width):
    """N04 channel class (0..7) broadcast to (BLOCKS,32)."""
    if width == 768:
        s = exp.reshape(4096, 24).sum(1).astype(np.int64)
        cuts = np.array([118 * 24, 119 * 24 + 16, 120 * 24, 120 * 24 + 4,
                         120 * 24 + 8, 120 * 24 + 12, 120 * 24 + 16])
        cls = (s[:, None] >= cuts[None, :]).sum(1)
        return np.repeat(np.repeat(cls, 24)[:, None], 32, axis=1).astype(np.int64)
    m = (q & 7).astype(np.int64)
    colmean = m.reshape(768, 128, 32).reshape(768, 4096).mean(0)
    cuts = np.array([0.25, 1.60, 2.45, 2.75, 3.00, 3.25, 3.55])
    cls = (colmean[:, None] >= cuts[None, :]).sum(1).astype(np.int64)
    return cls[BC_DOWN]


BC_DOWN = ((np.arange(BLOCKS) % 128)[:, None] * 32 + np.arange(32)[None, :]).astype(np.int32)


def ctx_both(q, exp, width, chan):
    m = (q & 7).astype(np.int64)
    ebin = np.clip(exp.astype(np.int64) - 118, 0, 5)
    peak = np.zeros(BLOCKS, dtype=np.int64)
    ctx = np.empty(m.shape, dtype=np.int64)
    for i in range(32):
        st = np.where(peak >= 6, peak - 6,
                      2 + (i >= 16) + (i >= 27) + (i == 31))
        ctx[:, i] = (ebin * 8 + chan[:, i]) * 6 + st
        peak = np.maximum(peak, m[:, i])
    return m, ctx, 288


def ctx_code_peak(q, exp, code_per_pos, ncode):
    m = (q & 7).astype(np.int64)
    ebin = np.clip(exp.astype(np.int64) - 118, 0, 5)
    peak = np.zeros(BLOCKS, dtype=np.int64)
    ctx = np.empty(m.shape, dtype=np.int64)
    for i in range(32):
        st = np.where(peak >= 6, peak - 6,
                      2 + (i >= 16) + (i >= 27) + (i == 31))
        ctx[:, i] = ((ebin * ncode + code_per_pos[:, i]) * 6 + st)
        peak = np.maximum(peak, m[:, i])
    return m, ctx, 6 * ncode * 6


def hist(ctx, y, K, C):
    return np.bincount((ctx * C + y).ravel(), minlength=K * C).reshape(K, C).astype(np.float64)


def logp_of(counts):
    p = counts + 0.5
    return np.log2(p / p.sum(1, keepdims=True))


def ce_bits(h, logp):
    return float(-(h * logp).sum())


def scale_ctx(exp):
    prev = np.empty_like(exp)
    prev[0] = 0
    prev[1:] = exp[:-1]
    return ((np.arange(len(exp)) != 0) & (prev < 118)).astype(np.int64)


# ------------------------------------------------------------------- k-means
def kmeans(X, K, seed, iters=15, chunk=20000):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(K, len(X)), replace=False)
    C = X[idx].astype(np.float32).copy()
    if len(C) < K:
        C = np.concatenate([C, C[rng.integers(0, len(C), K - len(C))]])
    assign = np.zeros(len(X), dtype=np.int64)
    for _ in range(iters):
        for s in range(0, len(X), chunk):
            xb = X[s:s + chunk]
            d = (xb * xb).sum(1)[:, None] - 2.0 * (xb @ C.T) + (C * C).sum(1)[None, :]
            assign[s:s + chunk] = d.argmin(1)
        cnt = np.bincount(assign, minlength=K).astype(np.float64)
        newC = C.copy()
        for d in range(X.shape[1]):
            sums = np.bincount(assign, weights=X[:, d].astype(np.float64), minlength=K)
            nz = cnt > 0
            newC[nz, d] = (sums[nz] / cnt[nz]).astype(np.float32)
        if np.allclose(newC, C):
            C = newC
            break
        C = newC
    return C, assign


def nearest(X, C):
    out = np.empty(len(X), dtype=np.int64)
    Cn = (C * C).sum(1)
    for s in range(0, len(X), 20000):
        xb = X[s:s + 20000]
        d = (xb * xb).sum(1)[:, None] - 2.0 * (xb @ C.T) + Cn[None, :]
        out[s:s + 20000] = d.argmin(1)
    return out


# ------------------------------------------------------------------- encoder
class Enc:
    def __init__(self, mags_blocks, centroids_list, mode):
        self.mode = mode
        self.cs = centroids_list
        X = mags_blocks.astype(np.float32)
        if mode == "bq":
            self.idx = nearest(X, self.cs[0])
            pred = self.cs[0][self.idx]
        elif mode == "lat":
            self.idx = nearest(LEVELS[mags_blocks], None) if False else None
            V = LEVELS[mags_blocks]
            self.idx = nearest(V, self.cs[0])
            pred = self.cs[0][self.idx]
        elif mode == "aq":
            i1 = nearest(X, self.cs[0])
            r = X - self.cs[0][i1]
            i2 = nearest(r, self.cs[1])
            # one refinement round (decoder still only sums the two indices)
            i1 = nearest(X - self.cs[1][i2], self.cs[0])
            r = X - self.cs[0][i1]
            i2 = nearest(r, self.cs[1])
            self.idx = (i1, i2)
            pred = self.cs[0][i1] + self.cs[1][i2]
        else:
            raise ValueError(mode)
        self.pred = np.clip(np.rint(pred), 0, 7).astype(np.int64) if mode != "lat" else \
            np.searchsorted(MIDPOINTS, pred).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--data-root", default=str(Path.home() / "fluxaeros-data"))
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    args = ap.parse_args()

    _, stats = routes(Path(args.data_root))
    tensors = inventory(args.checkpoint)
    splits = {L: split(L, stats) for L in LAYERS}  # (draw, tier) -> expert id
    log("inventory+routes done; layers", LAYERS)

    # verify unpack_full against n04_probe.unpack on slices (2 projections)
    for layer, width in [(3, 768), (14, 4096)]:
        eid = int(splits[layer][3][1])
        q, e, _ = unpack_full(tensors[layer, width], eid)
        qs, _es = probe_unpack(tensors[layer, width], eid)
        if width == 768:
            mine = q.reshape(4096, 24, 32)[128:512].reshape(qs.shape)
        else:
            mine = q.reshape(768, 128, 32)[:, 4:16].reshape(qs.shape)
        assert np.array_equal(mine, qs), (layer, width)
    log("unpack_full matches n04_probe.unpack slices")

    # ------------------------------------------------------------- train pass
    # per (layer,width) baseline hists; global-pooled per width; channel stats
    base_hist = {}      # (layer,width,mode) -> counts
    glob_hist = {}      # (width,mode) -> counts (all train layers)
    glob_hist_x = {}    # (width,mode) -> counts excluding HELDOUT_LAYER
    scale_hist_lw, scale_hist_g, scale_hist_gx = {}, {}, {}
    sign_hist_g = {}    # width -> (48,2) counts ctx=(ebin,mag)
    chan_store = []     # dicts per train projection
    block_pool = {}     # (layer,width) -> list of (8192,32) mag blocks

    def add_hist(store, key, h):
        store[key] = store.get(key, 0) + h

    for layer in LAYERS:
        for width in WIDTHS:
            for draw in (0, 1, 2):
                for tier_i, eid in enumerate(splits[layer][draw]):
                    q, e, _raw = unpack_full(tensors[layer, width], int(eid))
                    m = (q & 7).astype(np.int64)
                    ebin = np.clip(e.astype(np.int64) - 118, 0, 5)
                    chan = chan8_per_position(q, e, width)
                    modes = {
                        "scale": (np.broadcast_to(ebin[:, None], m.shape).copy(), 6),
                        "channel": (ebin[:, None] * 8 + chan, 48),
                    }
                    mm, ctxb, Kb = ctx_both(q, e, width, chan)
                    modes["both"] = (ctxb, Kb)
                    for mode_name, (ctx, K) in modes.items():
                        h = hist(ctx, m, K, 8)
                        add_hist(base_hist, (layer, width, mode_name), h)
                        add_hist(glob_hist, (width, mode_name), h)
                        if layer != HELDOUT_LAYER:
                            add_hist(glob_hist_x, (width, mode_name), h)
                    sc = scale_ctx(e)
                    hs = hist(sc, e.astype(np.int64), 2, 256)
                    add_hist(scale_hist_lw, (layer, width), hs)
                    add_hist(scale_hist_g, width, hs)
                    if layer != HELDOUT_LAYER:
                        add_hist(scale_hist_gx, width, hs)
                    sg = hist(ebin[:, None] * 8 + m, (q >> 3).astype(np.int64), 48, 2)
                    add_hist(sign_hist_g, width, sg)
                    # channel stats
                    M, E = matrices(q, e, width)
                    nch = M.shape[1]
                    col = np.arange(nch)[None, :]
                    cc = np.bincount(((col * 6 + E) * 8 + M).ravel(),
                                     minlength=nch * 48).reshape(nch, 6, 8).astype(np.int32)
                    cf = np.bincount((col * 8 + M).ravel(), minlength=nch * 8).reshape(nch, 8).astype(np.float32)
                    sp = np.bincount((col * 6 + E).ravel(), minlength=nch * 6).reshape(nch, 6).astype(np.float32)
                    chan_store.append(dict(layer=layer, width=width, counts=cc,
                                           frac=(cf / cf.sum(1, keepdims=True)),
                                           mean=cf @ np.arange(8) / max(M.shape[0], 1),
                                           scaleprof=(sp / sp.sum(1, keepdims=True))))
                    block_pool.setdefault((layer, width), []).append(
                        (m[::12].copy(), ebin[::12].copy()))
        log("train layer", layer)

    for k in block_pool:
        block_pool[k] = (np.concatenate([a for a, _ in block_pool[k]]),
                         np.concatenate([b for _, b in block_pool[k]]))

    # ------------------------------------------------------------ codebooks
    def pool_channels(width, exclude_layer=None):
        sel = [c for c in chan_store if c["width"] == width and c["layer"] != exclude_layer]
        frac = np.concatenate([c["frac"] for c in sel])
        mean = np.concatenate([c["mean"] for c in sel])
        sp = np.concatenate([c["scaleprof"] for c in sel])
        return sel, frac, mean, sp

    codebooks = {}   # (kind,width,K,scope) scope='all'|'x37'
    chan_tables = {}  # (kind,width,K,scope,tab_scope) tab_scope='global'|'perlayer' -> dict
    for scope, excl in [("all", None), ("x37", HELDOUT_LAYER)]:
        for width in WIDTHS:
            sel, frac, mean, sp = pool_channels(width, excl)
            for K in FQ_KS:
                C, _ = kmeans(frac, K, seed=1000 + width + K)
                codebooks[("frac", width, K, scope)] = C
            for K in MB_KS:
                edges = np.quantile(mean, np.linspace(0, 1, K + 1)[1:-1])
                codebooks[("meanbin", width, K, scope)] = np.unique(edges)
            for K in SP_KS:
                C, _ = kmeans(sp, K, seed=2000 + width + K)
                codebooks[("scaleprof", width, K, scope)] = C
            log("chan codebooks width", width, "scope", scope)

    def channel_assign(kind, width, K, scope, cdict):
        C = codebooks[(kind, width, K, scope)]
        if kind == "frac":
            return nearest(cdict["frac"], C)
        if kind == "meanbin":
            return np.searchsorted(C, cdict["mean"]).astype(np.int64)
        return nearest(cdict["scaleprof"], C)

    def build_chan_tables(kind, width, K, scope, tab_scope):
        """tab_scope global: single (K,6,8) table label 'global';
        perlayer: dict layer->table. Training channels: scope-excluded set."""
        excl = HELDOUT_LAYER if scope == "x37" else None
        out = {}
        for c in chan_store:
            if c["width"] != width or c["layer"] == excl:
                continue
            a = channel_assign(kind, width, K, scope, c)
            key = "global" if tab_scope == "global" else c["layer"]
            h = out.get(key)
            if h is None:
                h = np.zeros((max(K, int(a.max()) + 1), 6, 8))
                out[key] = h
            if h.shape[0] < int(a.max()) + 1:
                hh = np.zeros((int(a.max()) + 1, 6, 8)); hh[:h.shape[0]] = h; out[key] = h = hh
            np.add.at(h, a, c["counts"].astype(np.float64))
        # pad to exactly K (meanbin may produce K bins via searchsorted)
        for key in out:
            h = out[key]
            if h.shape[0] < K:
                hh = np.zeros((K, 6, 8)); hh[:h.shape[0]] = h; out[key] = hh
        return out

    for scope in ("all", "x37"):
        for width in WIDTHS:
            for K in FQ_KS:
                chan_tables[("frac", width, K, scope, "global")] = build_chan_tables("frac", width, K, scope, "global")
            for K in MB_KS:
                chan_tables[("meanbin", width, K, scope, "global")] = build_chan_tables("meanbin", width, K, scope, "global")
            for K in SP_KS:
                chan_tables[("scaleprof", width, K, scope, "global")] = build_chan_tables("scaleprof", width, K, scope, "global")
            if scope == "all":
                for K in (32, 64, 128):
                    chan_tables[("frac", width, K, scope, "perlayer")] = build_chan_tables("frac", width, K, scope, "perlayer")
                    chan_tables.setdefault(("meanbin", width, K, scope, "perlayer"), build_chan_tables("meanbin", width, K, scope, "perlayer"))
        log("chan tables scope", scope)

    # block / additive / lattice codebooks (global per width; x37 variant)
    def pool_blocks(width, excl_layer=None, cap=60000, seed=7):
        parts = [v for (L, w), v in block_pool.items() if w == width and L != excl_layer]
        X = np.concatenate([a for a, _ in parts])
        Eb = np.concatenate([b for _, b in parts])
        if len(X) > cap:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(X), cap, replace=False)
            X, Eb = X[sel], Eb[sel]
        return X, Eb

    block_cb = {}   # (kind,width,scope) -> centroids list + index bits per block
    block_tab = {}  # (kind,width,scope) -> (48,8) logp for ctx=(ebin,pred)
    for scope, excl in [("all", None), ("x37", HELDOUT_LAYER)]:
        for width in WIDTHS:
            Xraw, Ebpool = pool_blocks(width, excl)
            X = Xraw.astype(np.float32)
            for K in BQ_KS:
                C, _ = kmeans(X, K, seed=3000 + width + K, iters=12)
                block_cb[("bq", width, K, scope)] = [C]
            C, _ = kmeans(LEVELS[Xraw], 64, seed=4000 + width, iters=12)
            block_cb[("lat", width, 64, scope)] = [C]
            C1, _ = kmeans(X, 32, seed=5000 + width, iters=12)
            a1 = nearest(X, C1)
            C2, _ = kmeans(X - C1[a1], 32, seed=6000 + width, iters=12)
            block_cb[("aq", width, 32, scope)] = [C1, C2]
            log("block codebooks width", width, "scope", scope)
            # residual tables from the pool sample (train draws only):
            # ctx = (ebin, predicted magnitude), 48 contexts.
            ebin_pos_pool = np.repeat(Ebpool[:, None], 32, axis=1)
            for kind, K in [("bq", 16), ("bq", 64), ("bq", 256), ("lat", 64), ("aq", 32)]:
                enc = Enc(Xraw, block_cb[(kind, width, K, scope)], kind)
                h = hist(ebin_pos_pool * 8 + enc.pred, Xraw.astype(np.int64), 48, 8)
                block_tab[(kind, width, K, scope)] = logp_of(h)

    # CQ+peak tables for predeclared frac64 and meanbin64 (second train pass)
    peak_tables = {}  # (kind,width,K) -> dict layer->logp (6*K*6,8), scope all
    for kind, K in [("frac", 64), ("meanbin", 64)]:
        for width in WIDTHS:
            tabs = {}
            for layer in LAYERS:
                for draw in (0, 1, 2):
                    for eid in splits[layer][draw]:
                        q, e, _ = unpack_full(tensors[layer, width], int(eid))
                        M, E = matrices(q, e, width)
                        nch = M.shape[1]; col = np.arange(nch)[None, :]
                        cf = np.bincount((col * 8 + M).ravel(), minlength=nch * 8).reshape(nch, 8).astype(np.float32)
                        cd = dict(frac=cf / cf.sum(1, keepdims=True),
                                  mean=(cf @ np.arange(8)) / M.shape[0],
                                  scaleprof=None)
                        a = channel_assign(kind, width, K, "all", cd)
                        # code per position
                        if width == 4096:
                            codepos = a[BC_DOWN]
                        else:
                            codepos = np.repeat(np.repeat(a, 24)[:, None], 32, axis=1)
                        mm, ctx, KK = ctx_code_peak(q, e, codepos, K)
                        h = hist(ctx, mm, KK, 8)
                        key = layer
                        tabs[key] = tabs.get(key, 0) + h
            peak_tables[(kind, width, K)] = {L: logp_of(v) for L, v in tabs.items()}
        log("peak tables", kind)

    # ------------------------------------------------------------- evaluation
    def eval_proj(layer, width, eid, tier, draw, scope="all", heldout=False):
        q, e, raw = unpack_full(tensors[layer, width], int(eid))
        m = (q & 7).astype(np.int64)
        ebin = np.clip(e.astype(np.int64) - 118, 0, 5)
        chan = chan8_per_position(q, e, width)
        res = dict(layer=layer, width=width, eid=int(eid), tier=tier, draw=draw)
        # scale CE (per-layer frozen; x37 uses global-excl for heldout layer)
        if heldout:
            sh = scale_hist_gx[width]
        else:
            sh = scale_hist_lw[(layer, width)]
        slp = logp_of(sh)
        hs = hist(scale_ctx(e), e.astype(np.int64), 2, 256)
        res["scale_ce"] = ce_bits(hs, slp) / WEIGHTS_PER_PROJ
        res["scale_emp"] = ce_bits(hs, logp_of(hs)) / WEIGHTS_PER_PROJ
        # sign CE given (ebin,mag), global per width
        sgn_ctx = ebin[:, None] * 8 + m
        hsgn = hist(sgn_ctx, (q >> 3).astype(np.int64), 48, 2)
        res["sign_ce_mag_ebin"] = ce_bits(hsgn, logp_of(sign_hist_g[width])) / WEIGHTS_PER_PROJ
        # baselines frozen (per-layer) and global-x37 when heldout
        for mode_name, (ctx, K) in {
            "scale": (np.broadcast_to(ebin[:, None], m.shape).copy(), 6),
            "channel": (ebin[:, None] * 8 + chan, 48),
        }.items():
            h = hist(ctx, m, K, 8)
            if heldout:
                lp = logp_of(glob_hist_x[(width, mode_name)])
            else:
                lp = logp_of(base_hist[(layer, width, mode_name)])
            res[f"mag_{mode_name}"] = ce_bits(h, lp) / WEIGHTS_PER_PROJ
        mm, ctxb, Kb = ctx_both(q, e, width, chan)
        hb = hist(ctxb, mm, Kb, 8)
        if heldout:
            lp = logp_of(glob_hist_x[(width, "both")])
        else:
            lp = logp_of(base_hist[(layer, width, "both")])
        res["mag_both"] = ce_bits(hb, lp) / WEIGHTS_PER_PROJ
        res["mag_both_emp"] = ce_bits(hb, logp_of(hb)) / WEIGHTS_PER_PROJ
        # channel features for this projection
        M, E = matrices(q, e, width)
        nch = M.shape[1]; col = np.arange(nch)[None, :]
        cf = np.bincount((col * 8 + M).ravel(), minlength=nch * 8).reshape(nch, 8).astype(np.float32)
        sp = np.bincount((col * 6 + E).ravel(), minlength=nch * 6).reshape(nch, 6).astype(np.float32)
        cd = dict(frac=cf / cf.sum(1, keepdims=True),
                  mean=(cf @ np.arange(8)) / M.shape[0],
                  scaleprof=sp / sp.sum(1, keepdims=True))
        ebin_pos = np.repeat(ebin[:, None], 32, axis=1)
        # codebook position maps
        def codepos_of(a):
            if width == 4096:
                return a[BC_DOWN]
            return np.repeat(np.repeat(a, 24)[:, None], 32, axis=1)

        scp = scope
        for kind, Ks in [("frac", FQ_KS), ("meanbin", MB_KS), ("scaleprof", SP_KS)]:
            for K in Ks:
                a = channel_assign(kind, width, K, scp, cd)
                codepos = codepos_of(a)
                h = hist(codepos * 6 + ebin_pos, m, K * 6, 8).reshape(K * 6, 8)
                tab = chan_tables[(kind, width, K, scp, "global")]["global"]
                lp = logp_of(tab.reshape(-1, 8)) if tab.shape[0] == K else None
                # tab shape (K,6,8): ctx index = code*6+ebin matches reshape
                res[f"mag_cq_{kind}{K}"] = ce_bits(h, lp) / WEIGHTS_PER_PROJ
                if kind == "frac" and scope == "all" and not heldout and K in (32, 64, 128):
                    tabl = chan_tables[(kind, width, K, scope, "perlayer")].get(layer)
                    if tabl is not None:
                        res[f"mag_cq_{kind}{K}_perlayer"] = ce_bits(h, logp_of(tabl.reshape(-1, 8))) / WEIGHTS_PER_PROJ
                if kind == "meanbin" and scope == "all" and not heldout and K in (32, 64, 128):
                    tabl = chan_tables[(kind, width, K, scope, "perlayer")].get(layer)
                    if tabl is not None:
                        res[f"mag_cq_{kind}{K}_perlayer"] = ce_bits(h, logp_of(tabl.reshape(-1, 8))) / WEIGHTS_PER_PROJ
                # empirical (per-record fitted) for a few
                if K in (64, 128) and kind in ("frac", "meanbin"):
                    res[f"mag_cq_{kind}{K}_emp"] = ce_bits(h, logp_of(h)) / WEIGHTS_PER_PROJ
                # assignment entropy (diagnostic)
                cnt = np.bincount(a, minlength=K).astype(np.float64)
                pa = cnt[cnt > 0] / cnt.sum()
                res[f"assignH_{kind}{K}"] = float(-(pa * np.log2(pa)).sum() * nch / WEIGHTS_PER_PROJ)
        # CQ + peak (predeclared K=64 kinds), scope all, per-layer tables
        if scope == "all" and not heldout:
            for kind in ("frac", "meanbin"):
                K = 64
                a = channel_assign(kind, width, K, "all", cd)
                codepos = codepos_of(a)
                mm2, ctxp, KK = ctx_code_peak(q, e, codepos, K)
                h = hist(ctxp, mm2, KK, 8)
                res[f"mag_cqpeak_{kind}64"] = ce_bits(h, peak_tables[(kind, width, K)][layer]) / WEIGHTS_PER_PROJ
        # block schemes
        idx_bits = {"bq16": 4, "bq64": 6, "bq256": 8, "lat64": 6, "aq32": 10}
        for kind, K in [("bq", 16), ("bq", 64), ("bq", 256), ("lat", 64), ("aq", 32)]:
            enc = Enc(m, block_cb[(kind, width, K, scp)], kind)
            hh = hist((ebin_pos * 8 + enc.pred).ravel(), m.ravel(), 48, 8)
            key = f"{kind}{K}"
            res[f"mag_{key}"] = ce_bits(hh, block_tab[(kind, width, K, scp)]) / WEIGHTS_PER_PROJ
            res[f"idx_{key}"] = idx_bits[key] / 32.0
            # exactness of residual reconstruction (all positions)
            rec = np.where(enc.pred == m, m, (enc.pred + ((m - enc.pred) % 8)) % 8)
            res[f"recmiss_{key}"] = int((rec != m).sum())
        return res, q, e, raw

    def run_set(draws, scope="all", heldout=False, layers=None, tag=""):
        rows = []
        for layer in (layers or LAYERS):
            for width in WIDTHS:
                for draw in draws:
                    for tier_i, tier in enumerate(("hot", "warm", "cold")):
                        eid = int(splits[layer][draw][tier_i])
                        r, q, e, raw = eval_proj(layer, width, eid, tier, draw,
                                                 scope=scope, heldout=heldout)
                        rows.append(r)
            log(f"eval {tag} layer {layer} done")
        return rows

    screen_rows = run_set([3], scope="all", tag="screen")
    confirm_rows = run_set([6, 7], scope="all", tag="confirm")
    held_rows = run_set([3, 6, 7], scope="x37", heldout=True,
                        layers=[HELDOUT_LAYER], tag="heldoutL37")

    # ------------------------------------------------------- overhead model
    def cb_bytes_global(kind, K, peak=False):
        tot = 0
        for width in WIDTHS:
            if kind == "frac":
                tot += K * 8 * 2
            elif kind == "scaleprof":
                tot += K * 6 * 2
            else:
                tot += K * 2
            tot += K * 6 * 8 * 2 * (6 if peak else 1)
        return tot

    def amort_bpw(kind, K, peak=False, perlayer=False):
        b = cb_bytes_global(kind, K, peak) * (28 if perlayer else 1)
        return b * 8 / BANK_WEIGHTS

    header_bpw = 32 * 8 / WEIGHTS_PER_PROJ

    def totals(rows):
        """Return dict scheme -> tier-weighted all-in estimate BPW + mag CE."""
        def tw(key, rows_):
            vals = {}
            for tier in ("hot", "warm", "cold"):
                sel = [r[key] for r in rows_ if r["tier"] == tier]
                vals[tier] = float(np.mean(sel)) if sel else float("nan")
            return sum(vals[t] * TIER_W[t] for t in vals) / 512.0, vals

        out = {}
        scale_tw, _ = tw("scale_ce", rows)
        sign_tw, _ = tw("sign_ce_mag_ebin", rows)
        # baselines: frozen CE total (sign raw 1.0 + scale + mag)
        for name, mk in [("N04_scale", "mag_scale"), ("N04_channel", "mag_channel"),
                         ("N04_both", "mag_both")]:
            mtw, tiers = tw(mk, rows)
            out[name] = dict(mag_ce=mtw, frozen_ce=1.0 + scale_tw + mtw,
                             est_bpw=1.0 + scale_tw + mtw, tiers=tiers)
        out["N04_both"]["est_bpw_with_N04_metadata"] = out["N04_both"]["est_bpw"] + 0.00562 + 0.00016
        # CQ schemes
        cand = []
        for kind, Ks in [("frac", FQ_KS), ("meanbin", MB_KS), ("scaleprof", SP_KS)]:
            for K in Ks:
                key = f"mag_cq_{kind}{K}"
                if key not in rows[0]:
                    continue
                mtw, tiers = tw(key, rows)
                assign = 0.0 if kind == "scaleprof" else np.log2(K) * 4096 / WEIGHTS_PER_PROJ
                est = 1.0 + scale_tw + mtw + assign + header_bpw + amort_bpw(kind, K)
                est_pp = 1.0 + scale_tw + mtw + assign + header_bpw + cb_bytes_global(kind, K) * 8 / WEIGHTS_PER_PROJ
                name = f"CQ_{kind}{K}" + ("_scaleinfer" if kind == "scaleprof" else "_txassign")
                out[name] = dict(mag_ce=mtw, frozen_ce=1.0 + scale_tw + mtw,
                                 assign_bpw=float(assign), est_bpw=float(est),
                                 est_bpw_perproj_codebook=float(est_pp), tiers=tiers)
                cand.append(name)
        for kind in ("frac", "meanbin"):
            key = f"mag_cqpeak_{kind}64"
            if key in rows[0]:
                mtw, tiers = tw(key, rows)
                assign = np.log2(64) * 4096 / WEIGHTS_PER_PROJ
                est = 1.0 + scale_tw + mtw + assign + header_bpw + amort_bpw(kind, 64, peak=True)
                name = f"CQpeak_{kind}64"
                out[name] = dict(mag_ce=mtw, frozen_ce=1.0 + scale_tw + mtw,
                                 assign_bpw=float(assign), est_bpw=float(est), tiers=tiers)
                cand.append(name)
        for kind, K in [("frac", 32), ("frac", 64), ("frac", 128), ("meanbin", 32), ("meanbin", 64), ("meanbin", 128)]:
            key = f"mag_cq_{kind}{K}_perlayer"
            if key in rows[0]:
                mtw, tiers = tw(key, rows)
                assign = np.log2(K) * 4096 / WEIGHTS_PER_PROJ
                est = 1.0 + scale_tw + mtw + assign + header_bpw + amort_bpw(kind, K, perlayer=True)
                out[f"CQ_{kind}{K}_perlayertab"] = dict(mag_ce=mtw, frozen_ce=1.0 + scale_tw + mtw,
                                                       assign_bpw=float(assign), est_bpw=float(est), tiers=tiers)
        for kind, K in [("bq", 16), ("bq", 64), ("bq", 256), ("lat", 64), ("aq", 32)]:
            key = f"mag_{kind}{K}"
            if key not in rows[0]:
                continue
            mtw, tiers = tw(key, rows)
            itw, _ = tw(f"idx_{kind}{K}", rows)
            cb = (sum(c.size for c in block_cb[(kind, WIDTHS[0], K, "all")]) +
                  sum(c.size for c in block_cb[(kind, WIDTHS[1], K, "all")])) * 2
            est = 1.0 + scale_tw + mtw + itw + header_bpw + cb * 8 / BANK_WEIGHTS
            out[f"{kind.upper()}{K}"] = dict(mag_ce=mtw, idx_bpw=float(itw),
                                            frozen_ce=1.0 + scale_tw + mtw,
                                            est_bpw=float(est), tiers=tiers)
            est_pp = 1.0 + scale_tw + mtw + itw + header_bpw + cb * 8 / WEIGHTS_PER_PROJ
            out[f"{kind.upper()}{K}"]["est_bpw_perproj_codebook"] = float(est_pp)
        out["_diag"] = dict(scale_ce=scale_tw, sign_ce_mag_ebin=sign_tw)
        return out, cand

    screen_tot, cand = totals(screen_rows)
    # selection rule (predeclared): lowest screen all-in est among CQ candidates
    cq_names = [n for n in cand]
    best_cq = min(cq_names, key=lambda n: screen_tot[n]["est_bpw"]) if cq_names else None
    confirm_tot, _ = totals(confirm_rows)
    held_tot, _ = totals(held_rows)

    # ex-layer3 sensitivity for the selected scheme + baseline (typical layers)
    def tw_ex(rows, key, exclude_layer=3):
        vals = {}
        for tier in ("hot", "warm", "cold"):
            sel = [r[key] for r in rows if r["tier"] == tier and r["layer"] != exclude_layer]
            vals[tier] = float(np.mean(sel))
        return sum(vals[t] * TIER_W[t] for t in vals) / 512.0

    # round-trip exactness subset: repack bytes + BQ residual, timed
    rt_miss = 0
    rt_pos = 0
    rt_t0 = time.time()
    rt_bytes = 0
    for layer in LAYERS:
        for width in WIDTHS:
            eid = int(splits[layer][3][1])
            q, e, raw = unpack_full(tensors[layer, width], eid)
            rec = repack(q, e)
            rt_miss += int((rec != raw.reshape(BLOCKS, 17)).sum())
            rt_pos += raw.size
            rt_bytes += raw.nbytes
    rt_secs = max(time.time() - rt_t0, 1e-9)
    bq_miss = sum(r.get("recmiss_bq64", 0) for r in screen_rows + confirm_rows)
    bq_pos = (len(screen_rows) + len(confirm_rows)) * WEIGHTS_PER_PROJ

    result = dict(
        experiment="Q01 quantisation-inspired codebook predictors (magnitude attack)",
        checkpoint=str(args.checkpoint),
        layers=LAYERS, heldout_layer=HELDOUT_LAYER,
        splits=dict(train="draws 0-2", screen="draw 3", confirmation="draws 6-7",
                    method="n04_probe.split seed 400+layer, tiers hot/warm/cold"),
        coverage=dict(
            screen_pairs=12, screen_projections=len(screen_rows),
            screen_weights=len(screen_rows) * WEIGHTS_PER_PROJ,
            confirm_pairs=24, confirm_projections=len(confirm_rows),
            confirm_weights=len(confirm_rows) * WEIGHTS_PER_PROJ,
            heldoutL37_projections=len(held_rows),
            train_projections=len(chan_store)),
        accounting=dict(
            sign="raw 1.0 bit/weight in totals; sign CE given (ebin,mag) reported separately",
            scale="N04 two-context (prev exponent <118) frozen tables",
            codebook_global_bytes={f"{k}{K}": cb_bytes_global(k, K) for k, K in
                                   [("frac", 64), ("meanbin", 64), ("scaleprof", 32)]},
            amortised_global_K64_frac_bpw=amort_bpw("frac", 64),
            perproj_codebook_K64_frac_bpw=cb_bytes_global("frac", 64) * 8 / WEIGHTS_PER_PROJ,
            header_bpw=header_bpw,
            note="encoded BPW = idealised -sumlog2p + itemised overhead (estimate, no byte encoder built)"),
        screen=screen_tot, confirmation=confirm_tot, heldout_layer37=held_tot,
        selected_cq_on_screen=best_cq,
        ex_layer3_screen_mag=dict(
            N04_both=tw_ex(screen_rows, "mag_both"),
            **({best_cq: tw_ex(screen_rows, "mag_cq_" + best_cq[3:].split("_")[0])}
               if best_cq and best_cq.startswith("CQ_") else {})),
        roundtrip=dict(repack_mismatches=rt_miss, repack_positions=rt_pos,
                       repack_MBps=rt_bytes / rt_secs / 1e6,
                       bq_residual_mismatches=bq_miss, bq_residual_positions=bq_pos),
        baselines_N04_full_sample=dict(actual_bpw=3.81996, frozen_ce=3.81574,
                                       metadata_bpw=0.00562, padding_bpw=0.00016),
        wall_seconds=time.time() - T0,
        rows=dict(screen=screen_rows, confirmation=confirm_rows, heldout=held_rows),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    log("wrote", out_path)
    log("selected CQ:", best_cq)
    for nm in ["N04_both", "N04_channel"]:
        log(nm, "screen est", screen_tot[nm]["est_bpw"], "confirm est", confirm_tot[nm]["est_bpw"])
    if best_cq:
        log(best_cq, "screen est", screen_tot[best_cq]["est_bpw"],
            "confirm est", confirm_tot[best_cq]["est_bpw"],
            "heldL37 est", held_tot.get(best_cq, {}).get("est_bpw"))
    for nm in ["BQ16", "BQ64", "BQ256", "LAT64", "AQ32"]:
        if nm in screen_tot:
            log(nm, "screen est", screen_tot[nm]["est_bpw"], "confirm est", confirm_tot[nm]["est_bpw"])


if __name__ == "__main__":
    main()
