"""Q02 neural entropy modelling for MXFP4 symbols. Pure numpy, CPU, screening only.

Decode order assumed: all E8M0 scales first, then magnitudes/signs in row-major tiles, raster order within each tile. Features use only decoded scales, decoded magnitudes/signs at causal
positions, within-block causal summaries, and causal row/column summaries.
The N04 channel baseline is the sole exception: its down column class is
charged as side information (1536 B/down projection), exactly as in N04.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "nemochonk"))
from n04_bank import inventory, routes  # noqa: E402
from n04_probe import split  # noqa: E402

TRAIN_LAYERS = (3, 14, 25, 37)
HELD_LAYERS = (8, 19, 30)
TIER_W = np.array([51.0, 205.0, 256.0]) / 512.0
BANK_WEIGHTS = 90_194_313_216
CAUSAL_CUTS = np.array([0.25, 1.60, 2.45, 2.75, 3.00, 3.25, 3.55])
SCALE8 = np.arange(8)
EYE6 = np.eye(6, dtype=np.float32)


# ---------- data ----------
def unpack_full(t, eid):
    width = int(t.shape[0]); rows = int(t.shape[1])
    raw = t.data.view(np.uint8).reshape(512, 98304, 17)[int(eid)]
    p = raw[:, 1:]
    blk = np.empty((98304, 32), dtype=np.uint8)
    blk[:, :16] = p & 15; blk[:, 16:] = p >> 4
    q = blk.reshape(rows, width)
    e = np.ascontiguousarray(raw[:, 0].reshape(rows, width // 32))
    return q, e, raw


def repack(q, e):
    R, C = q.shape; B = C // 32
    raw = np.empty((R * B, 17), dtype=np.uint8)
    raw[:, 0] = e.reshape(-1)
    blk = q.reshape(R, B, 32)
    raw[:, 1:] = (blk[:, :, :16] | (blk[:, :, 16:] << 4)).reshape(-1, 16)
    return raw


class Prep:
    pass


def build_prep(q, e, width):
    pr = Prep(); pr.width = width
    R, C = q.shape; B = C // 32
    pr.R, pr.C, pr.B = R, C, B
    pr.m = (q & 7).astype(np.uint8); pr.s = (q >> 3).astype(np.uint8)
    pr.e = e
    sb = np.clip(e.astype(np.int32) - 118, 0, 5).astype(np.uint8)
    pr.scale_bin_block = sb
    pr.scale_bin = np.repeat(sb, 32, axis=1)
    blk = pr.m.reshape(R, B, 32)
    pb = np.arange(32, dtype=np.int32)
    acc_max = np.maximum.accumulate(blk, axis=2)
    prev_max = np.zeros_like(blk); prev_max[:, :, 1:] = acc_max[:, :, :-1]
    pr.prev_max = prev_max.reshape(R, C)

    def excl_cum(x):
        cs = np.cumsum(x.astype(np.int32), axis=2)
        out = np.zeros_like(cs); out[:, :, 1:] = cs[:, :, :-1]
        return out
    pr.block_sum_excl = excl_cum(blk).reshape(R, C).astype(np.float32)
    pr.block_seen7 = excl_cum(blk == 7).reshape(R, C).astype(np.float32)
    pr.block_seen_ge6 = excl_cum(blk >= 6).reshape(R, C).astype(np.float32)
    pr.block_zero = excl_cum(blk == 0).reshape(R, C).astype(np.float32)
    pr.pb_mat = np.broadcast_to(pb, (R, B, 32)).reshape(R, C).astype(np.int32)
    pr.peak_state = np.where(pr.prev_max >= 6, pr.prev_max.astype(np.int32) - 6,
                             2 + (pr.pb_mat >= 16).astype(np.int32) + (pr.pb_mat >= 27).astype(np.int32) + (pr.pb_mat == 31)).astype(np.uint8)

    def excl_cum_axis(x, axis):
        cs = np.cumsum(x.astype(np.int32), axis=axis)
        out = np.zeros_like(cs)
        idx = [slice(None)] * x.ndim; idx[axis] = slice(1, None)
        tgt = [slice(None)] * x.ndim; tgt[axis] = slice(None, -1)
        out[tuple(idx)] = cs[tuple(tgt)]
        return out
    row_idx = np.arange(R, dtype=np.float32)[:, None]
    col_idx = np.arange(C, dtype=np.float32)[None, :]
    col_mag_excl = excl_cum_axis(pr.m, 0).astype(np.float32)
    col_zero_excl = excl_cum_axis(pr.m == 0, 0).astype(np.float32)
    col_sign_excl = excl_cum_axis(pr.s, 0).astype(np.float32)
    pr.col_mean = ((col_mag_excl + 8 * 2.8) / (row_idx + 8.0)).astype(np.float32)
    pr.col_zero = ((col_zero_excl + 8 * 0.17) / (row_idx + 8.0)).astype(np.float32)
    pr.col_sign_c = (((col_sign_excl + 4.0) / (row_idx + 8.0)) - 0.5) * 2.0
    row_mag_excl = excl_cum_axis(pr.m, 1).astype(np.float32)
    row_sign_excl = excl_cum_axis(pr.s, 1).astype(np.float32)
    pr.row_mean = ((row_mag_excl + 8 * 2.8) / (col_idx + 8.0)).astype(np.float32)
    pr.row_sign_c = (((row_sign_excl + 4.0) / (col_idx + 8.0)) - 0.5) * 2.0
    axis_mean = pr.col_mean if width == 4096 else pr.row_mean
    pr.causal_class = np.sum(axis_mean[..., None] >= CAUSAL_CUTS, axis=2).astype(np.uint8)
    # neighbours with sentinel 8 (left/up magnitude)
    left = np.full((R, C), 8, dtype=np.uint8); left[:, 1:] = pr.m[:, :-1]; pr.left_sent = left
    up = np.full((R, C), 8, dtype=np.uint8); up[1:, :] = pr.m[:-1, :]; pr.up_sent = up
    pr.ctx_peak = (pr.scale_bin.astype(np.int32) * 6 + pr.peak_state.astype(np.int32))
    pr.row_scale_c = np.clip((e.astype(np.float32).mean(axis=1) - 118.0) / 8.0, -2, 2).astype(np.float32)
    pr.col_scale_c = np.clip((pr.scale_bin.astype(np.float32).mean(axis=0) - 2.5) / 2.5, -2, 2).astype(np.float32)
    if width == 768:  # up: decoder-available row class from scales (N04 cuts)
        ssum = e.astype(np.int32).sum(axis=1); Bv = B
        cuts = np.array([118 * Bv, 119 * Bv + 16, 120 * Bv, 120 * Bv + 4, 120 * Bv + 8, 120 * Bv + 12, 120 * Bv + 16])
        pr.row_class = np.sum(ssum[:, None] >= cuts[None, :], axis=1).astype(np.uint8)
        pr.col_class = np.zeros(C, dtype=np.uint8); pr.channel_vec = pr.row_class; pr.channel_axis = "row"
    else:  # down: column class from true magnitudes = transmitted side info in N04
        sums = pr.m.sum(axis=0, dtype=np.int32)
        cuts = np.array([25, 160, 245, 275, 300, 325, 355], dtype=np.int32)
        pr.col_class = np.sum(100 * sums[:, None] >= R * cuts[None, :], axis=1).astype(np.uint8)
        pr.row_class = np.zeros(R, dtype=np.uint8); pr.channel_vec = pr.col_class; pr.channel_axis = "col"
    return pr


def gather(mat, rr, cc, dr=0, dc=0):
    R, C = mat.shape
    r2 = rr + dr; c2 = cc + dc
    valid = (r2 >= 0) & (r2 < R) & (c2 >= 0) & (c2 < C)
    # In up projections the next 128-column tile is not yet available.
    if C == 768 and dc == 1:
        valid &= cc % 128 != 127
    vals = mat[np.clip(r2, 0, R - 1), np.clip(c2, 0, C - 1)].astype(np.float32)
    return vals * valid, valid.astype(np.float32)


MAG_NAMES = ["bias", "scale_bin", "scale_raw", "pb", "pb_ge16", "left_mag", "left2_mag",
             "up_mag", "upleft_mag", "upright_mag", "up2_mag", "partner_mag", "prev_max",
             "block_run_mean", "seen7", "seen_ge6", "block_zero", "col_mean", "col_zero",
             "row_mean", "col_sign_c", "row_sign_c", "up_scale", "left_scale",
             "row_scale_c", "col_scale_c", "left_sign_c", "up_sign_c", "is_col0", "is_row0",
             "row_frac"] + [f"scale_oh{i}" for i in range(6)] + [f"peak_oh{i}" for i in range(6)]
SIGN_NAMES = ["bias", "own_mag", "scale_bin", "scale_raw", "pb", "left_sign", "up_sign",
              "upleft_sign", "upright_sign", "left2_sign", "up2_sign", "partner_sign",
              "left_mag", "up_mag", "col_sign_c", "row_sign_c", "col_mean", "col_zero",
              "row_mean", "block_run_mean", "prev_max", "up_scale", "left_scale",
              "row_scale_c", "col_scale_c", "is_col0", "is_row0", "row_frac"] + [f"scale_oh{i}" for i in range(6)]


def _common(pr, rr, cc):
    bc = cc // 32
    scale_bin = pr.scale_bin[rr, cc].astype(np.float32)
    scale_raw = np.clip(pr.e[rr, bc].astype(np.float32) - 118.0, -8, 12) / 12.0
    up_scale = pr.scale_bin_block[np.clip(rr - 1, 0, pr.R - 1), bc].astype(np.float32) * (rr > 0) + scale_bin * (rr == 0)
    left_scale = pr.scale_bin_block[rr, np.clip(bc - 1, 0, pr.B - 1)].astype(np.float32) * (bc > 0) + scale_bin * (bc == 0)
    return scale_bin, scale_raw, up_scale / 5.0, left_scale / 5.0


def mag_features(pr, rr, cc):
    N = len(rr)
    sb, sraw, usc, lsc = _common(pr, rr, cc)
    pbv = pr.pb_mat[rr, cc].astype(np.float32)
    lm, _ = gather(pr.m, rr, cc, 0, -1); l2, _ = gather(pr.m, rr, cc, 0, -2)
    um, _ = gather(pr.m, rr, cc, -1, 0); ul, _ = gather(pr.m, rr, cc, -1, -1)
    ur, _ = gather(pr.m, rr, cc, -1, 1); u2, _ = gather(pr.m, rr, cc, -2, 0)
    pm, _ = gather(pr.m, rr, cc, 0, -16); pm = pm * (pbv >= 16)
    ls, lv = gather(pr.s, rr, cc, 0, -1); us, uv = gather(pr.s, rr, cc, -1, 0)
    block_run = (pr.block_sum_excl[rr, cc] + 2.8) / (pbv + 1.0)
    cols = [np.ones(N, np.float32), sb / 5.0, sraw, pbv / 31.0, (pbv >= 16).astype(np.float32),
            lm / 7, l2 / 7, um / 7, ul / 7, ur / 7, u2 / 7, pm / 7,
            pr.prev_max[rr, cc].astype(np.float32) / 7, block_run / 7,
            np.clip(pr.block_seen7[rr, cc], 0, 4) / 4, pr.block_seen_ge6[rr, cc] / 8,
            (pr.block_zero[rr, cc] + 0.17) / (pbv + 1.0),
            pr.col_mean[rr, cc] / 7, pr.col_zero[rr, cc], pr.row_mean[rr, cc] / 7,
            pr.col_sign_c[rr, cc], pr.row_sign_c[rr, cc], usc, lsc,
            pr.row_scale_c[rr], pr.col_scale_c[cc],
            (1 - 2 * ls) * lv, (1 - 2 * us) * uv,
            (cc == 0).astype(np.float32), (rr == 0).astype(np.float32),
            rr.astype(np.float32) / max(pr.R - 1, 1)]
    X = np.concatenate(
        [np.stack(cols, axis=1), EYE6[sb.astype(int)], EYE6[pr.peak_state[rr, cc].astype(int)]], axis=1)
    return X.astype(np.float32)


def sign_features(pr, rr, cc):
    N = len(rr)
    sb, sraw, usc, lsc = _common(pr, rr, cc)
    pbv = pr.pb_mat[rr, cc].astype(np.float32)

    def sc(dr, dc):
        v, valid = gather(pr.s, rr, cc, dr, dc)
        return (1 - 2 * v) * valid
    lm, _ = gather(pr.m, rr, cc, 0, -1); um, _ = gather(pr.m, rr, cc, -1, 0)
    partner = sc(0, -16) * (pbv >= 16)
    block_run = (pr.block_sum_excl[rr, cc] + 2.8) / (pbv + 1.0)
    cols = [np.ones(N, np.float32), pr.m[rr, cc].astype(np.float32) / 7, sb / 5.0, sraw, pbv / 31.0,
            sc(0, -1), sc(-1, 0), sc(-1, -1), sc(-1, 1), sc(0, -2), sc(-2, 0), partner,
            lm / 7, um / 7, pr.col_sign_c[rr, cc], pr.row_sign_c[rr, cc],
            pr.col_mean[rr, cc] / 7, pr.col_zero[rr, cc], pr.row_mean[rr, cc] / 7,
            block_run / 7, pr.prev_max[rr, cc].astype(np.float32) / 7, usc, lsc,
            pr.row_scale_c[rr], pr.col_scale_c[cc],
            (cc == 0).astype(np.float32), (rr == 0).astype(np.float32),
            rr.astype(np.float32) / max(pr.R - 1, 1)]
    X = np.concatenate([np.stack(cols, axis=1), EYE6[sb.astype(int)]], axis=1)
    return X.astype(np.float32)


def ctx_indices(pr, rr, cc):
    """PAQ expert contexts (flat) at positions."""
    sb = pr.scale_bin[rr, cc].astype(np.int32); pk = pr.peak_state[rr, cc].astype(np.int32)
    left = pr.left_sent[rr, cc].astype(np.int32); up = pr.up_sent[rr, cc].astype(np.int32)
    caus = pr.causal_class[rr, cc].astype(np.int32)
    return np.stack([sb, sb * 6 + pk, sb * 9 + left, sb * 9 + up, sb * 8 + caus,
                     (sb * 6 + pk) * 8 + caus], axis=1)


EXPERT_SIZES = [6, 36, 54, 54, 48, 288]  # contexts per expert


# ---------- softmax models (manual backprop, Adam) ----------
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=1, keepdims=True)


def init_params(F, K, hidden, seed, y):
    rng = np.random.default_rng(seed)
    prior = np.bincount(y, minlength=K).astype(np.float64) + 0.5
    b2 = np.log(prior / prior.sum())
    if hidden:
        W1 = rng.normal(0, np.sqrt(2.0 / F), size=(F, hidden)).astype(np.float64)
        W2 = rng.normal(0, np.sqrt(2.0 / hidden) * 0.5, size=(hidden, K)).astype(np.float64)
        return [W1, np.zeros(hidden), W2, b2]
    W = rng.normal(0, 0.01, size=(F, K)).astype(np.float64)
    return [W, b2]


def forward(params, X, hidden):
    if hidden:
        W1, b1, W2, b2 = params
        h = np.tanh(X @ W1 + b1)
        return h @ W2 + b2, h
    W, b = params
    return X @ W + b, None


def predict_probs(params, X, hidden, chunk=65536):
    out = []
    for i in range(0, len(X), chunk):
        z, _ = forward(params, X[i:i + chunk].astype(np.float64), hidden)
        out.append(softmax(z))
    return np.concatenate(out) if out else np.empty((0, params[-1].shape[0]))


def ce_of(params, X, y, hidden):
    if len(X) == 0:
        return float("nan")
    tot = 0.0
    for i in range(0, len(X), 65536):
        z, _ = forward(params, X[i:i + 65536].astype(np.float64), hidden)
        p = softmax(z)
        tot += -np.log2(np.maximum(p[np.arange(len(p)), y[i:i + 65536]], 1e-300)).sum()
    return float(tot / len(X))


def train_model(X, y, K, hidden, epochs, lr, wd, seed, Xv=None, yv=None, patience=3, batch=8192, fixed_epochs=None):
    params = init_params(X.shape[1], K, hidden, seed, y)
    m_adam = [np.zeros_like(p) for p in params]; v_adam = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(seed + 777)
    best_ce, best_ep, best_params, hist, bad = np.inf, 0, None, [], 0
    max_ep = fixed_epochs if fixed_epochs else epochs
    step = 0
    for ep in range(1, max_ep + 1):
        perm = rng.permutation(len(X))
        for bi in range(0, len(X), batch):
            idx = perm[bi:bi + batch]
            xb = X[idx].astype(np.float64); yb = y[idx]; n = len(idx)
            z, h = forward(params, xb, hidden)
            p = softmax(z)
            dz = p; dz[np.arange(n), yb] -= 1.0; dz /= n
            if hidden:
                W1, b1, W2, b2 = params
                gW2 = h.T @ dz + wd * W2; gb2 = dz.sum(axis=0)
                dh = (dz @ W2.T) * (1 - h * h)
                gW1 = xb.T @ dh + wd * W1; gb1 = dh.sum(axis=0)
                grads = [gW1, gb1, gW2, gb2]
            else:
                W, b = params
                grads = [xb.T @ dz + wd * W, dz.sum(axis=0)]
            step += 1
            for j in range(len(params)):
                m_adam[j] = 0.9 * m_adam[j] + 0.1 * grads[j]
                v_adam[j] = 0.999 * v_adam[j] + 0.001 * grads[j] ** 2
                mh = m_adam[j] / (1 - 0.9 ** step); vh = v_adam[j] / (1 - 0.999 ** step)
                params[j] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if Xv is not None and not fixed_epochs:
            vc = ce_of(params, Xv, yv, hidden); hist.append(vc)
            if vc < best_ce - 1e-6:
                best_ce, best_ep, bad = vc, ep, 0
                best_params = [p.copy() for p in params]
            else:
                bad += 1
                if bad >= patience:
                    break
        elif Xv is not None:
            hist.append(ce_of(params, Xv, yv, hidden))
    if fixed_epochs:
        return params, max_ep, hist
    if best_params is None:
        best_params, best_ep = params, max_ep
    return best_params, best_ep, hist


def n_params(params):
    return int(sum(p.size for p in params))


# ---------- PAQ geometric mixing ----------
def train_paq(ctxs, y, tables, seed=99, epochs=10, lr=0.05, batch=8192):
    E = len(tables)
    theta = np.zeros(E); m_ad = np.zeros(E); v_ad = np.zeros(E); step = 0
    rng = np.random.default_rng(seed)
    log_tables = [np.log(np.maximum(t, 1e-12)) for t in tables]
    for ep in range(epochs):
        perm = rng.permutation(len(y))
        for bi in range(0, len(y), batch):
            idx = perm[bi:bi + batch]; yb = y[idx]
            w = np.exp(theta - theta.max()); w /= w.sum()
            lp = np.stack([log_tables[e][ctxs[idx, e]] for e in range(E)], axis=1)  # n,E,K
            z = np.einsum("e,nek->nk", w, lp)
            p = softmax(z)
            dz = p; dz[np.arange(len(idx)), yb] -= 1.0
            dw = np.einsum("nk,nek->e", dz, lp) / len(idx)
            dtheta = w * (dw - (w * dw).sum())
            step += 1
            m_ad = 0.9 * m_ad + 0.1 * dtheta; v_ad = 0.999 * v_ad + 0.001 * dtheta ** 2
            theta -= lr * (m_ad / (1 - 0.9 ** step)) / (np.sqrt(v_ad / (1 - 0.999 ** step)) + 1e-8)
    w = np.exp(theta - theta.max()); w /= w.sum()
    return w


# ---------- calibration ----------
class Calib:
    def __init__(self, nb=10):
        self.nb = nb; self.cnt = np.zeros(nb); self.conf = np.zeros(nb); self.corr = np.zeros(nb); self.ll = np.zeros(nb)

    def add_top(self, p, y):
        conf = p.max(axis=1); pred = p.argmax(axis=1)
        b = np.minimum((conf * self.nb).astype(int), self.nb - 1)
        np.add.at(self.cnt, b, 1); np.add.at(self.conf, b, conf)
        np.add.at(self.corr, b, (pred == y).astype(float))
        np.add.at(self.ll, b, -np.log2(np.maximum(p[np.arange(len(y)), y], 1e-300)))

    def add_binary(self, p1, y):
        b = np.minimum((p1 * self.nb).astype(int), self.nb - 1)
        np.add.at(self.cnt, b, 1); np.add.at(self.conf, b, p1)
        np.add.at(self.corr, b, y.astype(float))
        pp = np.clip(p1, 1e-12, 1 - 1e-12)
        np.add.at(self.ll, b, -(y * np.log2(pp) + (1 - y) * np.log2(1 - pp)))

    def report(self):
        rows = []
        ece = 0.0; tot = self.cnt.sum()
        for i in range(self.nb):
            if self.cnt[i]:
                rows.append(dict(bin=i, n=int(self.cnt[i]), mean_conf=float(self.conf[i] / self.cnt[i]),
                                 freq=float(self.corr[i] / self.cnt[i]), logloss=float(self.ll[i] / self.cnt[i])))
                ece += self.cnt[i] / tot * abs(self.conf[i] / self.cnt[i] - self.corr[i] / self.cnt[i])
        return dict(ece=float(ece), bins=rows, n=int(tot))


def probs_from_counts(counts_list):
    return [(c + 0.5) / (c + 0.5).sum(axis=1, keepdims=True) for c in counts_list]


def tier_weighted(per_tier):
    return float(sum(TIER_W[t] * per_tier[t] for t in range(3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--root", default=str(Path.home() / "fluxaeros-data"))
    ap.add_argument("--out", default="research/qlab/Q02/results.json")
    ap.add_argument("--artifacts", default=str(Path.home() / "fluxaeros-data/qlab/Q02"))
    ap.add_argument("--ids", type=Path, help="Saved N04 split instead of private traces")
    ap.add_argument("--confirm", action="store_true", help="Full training; fixed A=32, draw 6 only on all seven layers")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    def log(*a):
        print(f"[{time.time()-t_start:7.1f}s]", *a, file=sys.stderr, flush=True)

    if args.quick and args.confirm:
        ap.error("choose either --quick or --confirm")
    if args.ids:
        splits = {int(k): np.array(v) for k, v in json.loads(args.ids.read_text()).items()}
    else:
        _, stats = routes(Path(args.root))
        splits = {L: split(L, stats) for L in TRAIN_LAYERS + HELD_LAYERS}
    tensors = inventory(args.gguf)

    # self-test repack on one projection
    q0, e0, raw0 = unpack_full(tensors[(3, 768)], int(splits[3][0, 0]))
    assert np.array_equal(repack(q0, e0), raw0), "repack mismatch"
    log("repack self-test ok")

    # ---------- pass over train layers: hists + samples ----------
    # hist contexts order: 0 scale(6) 1 scale_peak(36) 2 scale_left(54) 3 scale_up(54)
    # 4 scale_causal(48) 5 scale_peak_causal(288) 6 channel_peak(288)
    CTX_N = [6, 36, 54, 54, 48, 288, 288]
    def new_hist():
        return {w: [np.zeros((n, 8)) for n in CTX_N] for w in (768, 4096)}
    hist_fit, hist_pool = new_hist(), new_hist()
    hist_pool_lw = {}  # (layer,width) -> channel_peak counts only
    scale_hist_pool = {w: np.zeros((25, 256)) for w in (768, 4096)}
    scale_hist_global = {w: np.zeros(256) for w in (768, 4096)}
    sign_hist_counts = {w: np.zeros((48, 2)) for w in (768, 4096)}  # (scale_bin*8+mag) x sign
    samples_per_proj = 2048 if args.quick else 16384
    val_per_proj = 1024 if args.quick else 8192
    # sample stores per width: fit (draws0-1), val (draw2), pool (draws0-2)
    store = {w: {k: {"Xm": [], "ym": [], "Xs": [], "ys": [], "ctx": []} for k in ("fit", "val", "pool")} for w in (768, 4096)}
    rng_sample = np.random.default_rng(20261222)

    def add_samples(w, kind, pr, npos):
        rr = rng_sample.integers(0, pr.R, size=npos); cc = rng_sample.integers(0, pr.C, size=npos)
        d = store[w][kind]
        d["Xm"].append(mag_features(pr, rr, cc)); d["ym"].append(pr.m[rr, cc].copy())
        d["Xs"].append(sign_features(pr, rr, cc)); d["ys"].append(pr.s[rr, cc].copy())
        d["ctx"].append(ctx_indices(pr, rr, cc))

    for layer in TRAIN_LAYERS:
        for draw in (0, 1, 2):
            for tier in range(3):
                eid = int(splits[layer][draw, tier])
                for w in (768, 4096):
                    q, e, _ = unpack_full(tensors[(layer, w)], eid)
                    pr = build_prep(q, e, w)
                    # channel per position
                    if w == 768:
                        chan_mat = np.repeat(pr.row_class[:, None], pr.C, axis=1)
                    else:
                        chan_mat = np.repeat(pr.col_class[None, :], pr.R, axis=0)
                    ctxs_all = [pr.scale_bin.astype(np.int32), pr.ctx_peak.astype(np.int32),
                                pr.scale_bin.astype(np.int32) * 9 + pr.left_sent,
                                pr.scale_bin.astype(np.int32) * 9 + pr.up_sent,
                                pr.scale_bin.astype(np.int32) * 8 + pr.causal_class,
                                pr.ctx_peak.astype(np.int32) * 8 + pr.causal_class,
                                (pr.scale_bin.astype(np.int32) * 8 + chan_mat) * 6 + pr.peak_state]
                    for ci, cx in enumerate(ctxs_all):
                        flat = (cx.ravel().astype(np.int64) * 8 + pr.m.ravel()).astype(np.int64)
                        cnt = np.bincount(flat, minlength=CTX_N[ci] * 8).reshape(CTX_N[ci], 8).astype(float)
                        hist_pool[w][ci] += cnt
                        if draw in (0, 1):
                            hist_fit[w][ci] += cnt
                        if ci == 6:
                            key = (layer, w)
                            if key not in hist_pool_lw:
                                hist_pool_lw[key] = np.zeros((288, 8))
                            hist_pool_lw[key] += cnt
                    # scale hists
                    ee = e.astype(np.int32)
                    b5 = np.clip(ee - 118, 0, 4)
                    leftb = np.zeros_like(b5); leftb[:, 1:] = b5[:, :-1]
                    aboveb = np.zeros_like(b5); aboveb[1:, :] = b5[:-1, :]
                    sflat = (leftb * 5 + aboveb).ravel() * 256 + ee.ravel()
                    scale_hist_pool[w] += np.bincount(sflat, minlength=25 * 256).reshape(25, 256).astype(float)
                    scale_hist_global[w] += np.bincount(ee.ravel(), minlength=256).astype(float)
                    sflat = (pr.scale_bin.ravel().astype(np.int64) * 8 + pr.m.ravel()) * 2 + pr.s.ravel()
                    sign_hist_counts[w] += np.bincount(sflat, minlength=96).reshape(48, 2).astype(float)
                    kind = "fit" if draw in (0, 1) else "val"
                    add_samples(w, kind, pr, samples_per_proj if kind == "fit" else val_per_proj)
                    del pr, q, chan_mat, ctxs_all
            log(f"train pass layer {layer} draw {draw}")
    # pool samples = fit + val samples (draws0-2 positions, different draws per proj sets)
    for w in (768, 4096):
        for kk in ("Xm", "ym", "Xs", "ys", "ctx"):
            store[w]["pool"][kk] = store[w]["fit"][kk] + store[w]["val"][kk]
    data = {}
    for w in (768, 4096):
        data[w] = {}
        for kind in ("fit", "val", "pool"):
            d = store[w][kind]
            data[w][kind] = dict(Xm=np.concatenate(d["Xm"]), ym=np.concatenate(d["ym"]),
                                 Xs=np.concatenate(d["Xs"]), ys=np.concatenate(d["ys"]),
                                 ctx=np.concatenate(d["ctx"]))
        log(f"width {w} fit Xm {data[w]['fit']['Xm'].shape} val {data[w]['val']['Xm'].shape}")

    # ---------- train models on fit, select epoch on val (draw2, train layers only) ----------
    models_fit, models_final, train_info = {}, {}, {}
    epochs_cap = dict(mag_mlp=(3 if args.quick else 14), mag_lr=(3 if args.quick else 20),
                      sign_mlp=(3 if args.quick else 10), sign_lr=(3 if args.quick else 15))
    best_epochs = {}
    for w in (768, 4096):
        d = data[w]
        specs = [("mag_lr", d["fit"]["Xm"], d["fit"]["ym"], 8, 0, 0.005, 1e-4, d["val"]["Xm"], d["val"]["ym"]),
                 ("mag_mlp", d["fit"]["Xm"], d["fit"]["ym"], 8, 64, 0.003, 1e-4, d["val"]["Xm"], d["val"]["ym"]),
                 ("sign_lr", d["fit"]["Xs"], d["fit"]["ys"], 2, 0, 0.005, 1e-4, d["val"]["Xs"], d["val"]["ys"]),
                 ("sign_mlp", d["fit"]["Xs"], d["fit"]["ys"], 2, 32, 0.003, 1e-4, d["val"]["Xs"], d["val"]["ys"])]
        models_fit[w], models_final[w] = {}, {}
        for name, X, y, K, hidden, lr, wd, Xv, yv in specs:
            t0 = time.time()
            params, bep, vh = train_model(X, y, K, hidden, epochs_cap[name], lr, wd, seed=1000 + w + hidden, Xv=Xv, yv=yv)
            models_fit[w][name] = (params, hidden)
            best_epochs[f"{w}/{name}"] = bep
            train_info[f"{w}/{name}"] = dict(best_epoch=bep, val_ce_hist=[round(v, 6) for v in vh],
                                             val_ce_best=float(ce_of(params, Xv, yv, hidden)), secs=round(time.time() - t0, 1))
            log(f"fit {w} {name}: best epoch {bep} valCE {train_info[f'{w}/{name}']['val_ce_best']:.5f} ({time.time()-t0:.1f}s)")
        # PAQ weights on fit samples (expert tables from fit hists)
        tables_fit = probs_from_counts(hist_fit[w][:6])
        sub = rng_sample.integers(0, len(d["fit"]["ym"]), size=min(250000, len(d["fit"]["ym"])))
        paq_w_fit = train_paq(d["fit"]["ctx"][sub], d["fit"]["ym"][sub], tables_fit)
        train_info[f"{w}/paq"] = dict(weights_fit=[float(x) for x in paq_w_fit])
        log(f"fit {w} paq weights {np.round(paq_w_fit,3)}")
        # refit pooled (draws0-2) with selected epochs
        specs_p = [("mag_lr", d["pool"]["Xm"], d["pool"]["ym"], 8, 0), ("mag_mlp", d["pool"]["Xm"], d["pool"]["ym"], 8, 64),
                   ("sign_lr", d["pool"]["Xs"], d["pool"]["ys"], 2, 0), ("sign_mlp", d["pool"]["Xs"], d["pool"]["ys"], 2, 32)]
        lrs = {"mag_lr": 0.005, "mag_mlp": 0.003, "sign_lr": 0.005, "sign_mlp": 0.003}
        for name, X, y, K, hidden in specs_p:
            bep = max(1, best_epochs[f"{w}/{name}"])
            params, _, _ = train_model(X, y, K, hidden, 0, lrs[name], 1e-4, seed=1000 + w + hidden,
                                       Xv=None, yv=None, fixed_epochs=bep)
            models_final[w][name] = (params, hidden)
            log(f"refit {w} {name}: epochs {bep}")
        subp = rng_sample.integers(0, len(d["pool"]["ym"]), size=min(250000, len(d["pool"]["ym"])))
        tables_pool6 = probs_from_counts(hist_pool[w][:6])
        paq_w = train_paq(d["pool"]["ctx"][subp], d["pool"]["ym"][subp], tables_pool6)
        models_final[w]["paq_w"] = paq_w; models_fit[w]["paq_w"] = paq_w_fit
        train_info[f"{w}/paq_final"] = dict(weights_pool=[float(x) for x in paq_w])
    del data, store, specs, specs_p, d, X, Xv

    # hist prob tables (final, pooled draws0-2)
    hist_probs = {w: probs_from_counts(hist_pool[w]) for w in (768, 4096)}
    hist_probs_fit = {w: probs_from_counts(hist_fit[w]) for w in (768, 4096)}
    chan_lw_probs = {k: (v + 0.5) / (v + 0.5).sum(axis=1, keepdims=True) for k, v in hist_pool_lw.items()}
    scale_probs_pool = {w: (scale_hist_pool[w] + 0.5) / (scale_hist_pool[w] + 0.5).sum(axis=1, keepdims=True) for w in (768, 4096)}
    scale_probs_global = {w: (scale_hist_global[w] + 0.5) / (scale_hist_global[w] + 0.5).sum() for w in (768, 4096)}
    sign_probs = {w: (sign_hist_counts[w] + 0.5) / (sign_hist_counts[w] + 0.5).sum(axis=1, keepdims=True) for w in (768, 4096)}

    # ---------- adaptive tuning on val subset (train layers draw2, all tiers, layers 3&14) ----------
    A_GRID = [32] if args.quick else [8, 32, 128]
    adapt_choice = {}
    def adapt_eval_proj(pr, q0_func, A_axis, A_proj=512.0, w_proj=0.5):
        """Prequential chunk-adaptive CE for one projection. q0_func(pr,rr,cc)->(probs, ctx_peak).
        Returns bits, n. Chunk: down=16 rows; up=128 rows x 128 cols segments (row-axis adapt)."""
        R, C, w = pr.R, pr.C, pr.width
        n_axis = C if w == 4096 else R
        axis_counts = np.zeros((n_axis, 8)); axis_seen = np.zeros(n_axis)
        proj_counts = np.zeros((36, 8)); proj_seen = np.zeros(36)
        bits = 0.0; n = 0
        chunks = []
        if w == 4096:
            for r0 in range(0, R, 16):
                chunks.append((r0, min(R, r0 + 16), 0, C))
        else:
            for r0 in range(0, R, 128):
                for c0 in range(0, C, 128):
                    chunks.append((r0, min(R, r0 + 128), c0, min(C, c0 + 128)))
        for (r0, r1, c0, c1) in chunks:
            rr_g, cc_g = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
            rr = rr_g.ravel(); cc = cc_g.ravel()
            q0, ctxp = q0_func(pr, rr, cc)
            y = pr.m[rr, cc].astype(int)
            key = cc if w == 4096 else rr
            p_axis = (axis_counts[key] + A_axis * q0) / (axis_seen[key][:, None] + A_axis)
            p_proj = (proj_counts[ctxp] + A_proj * q0) / (proj_seen[ctxp][:, None] + A_proj)
            p = np.power(p_axis, 1 - w_proj) * np.power(p_proj, w_proj)
            p /= p.sum(axis=1, keepdims=True)
            bits += -np.log2(np.maximum(p[np.arange(len(y)), y], 1e-300)).sum(); n += len(y)
            # update after chunk
            flat = key.astype(np.int64) * 8 + y
            axis_counts += np.bincount(flat, minlength=n_axis * 8).reshape(n_axis, 8)
            if w == 4096:
                axis_seen += (r1 - r0)
            else:
                axis_seen[r0:r1] += (c1 - c0)
            flatp = ctxp.astype(np.int64) * 8 + y
            proj_counts += np.bincount(flatp, minlength=36 * 8).reshape(36, 8)
            proj_seen += np.bincount(ctxp, minlength=36)
        return bits, n

    def q0_hist_fit(w):
        tab = hist_probs_fit[w][1]
        return lambda pr, rr, cc: (tab[pr.ctx_peak[rr, cc].astype(int)], pr.ctx_peak[rr, cc].astype(int))
    def q0_mlp_fit(w):
        params, hidden = models_fit[w]["mag_mlp"]
        def f(pr, rr, cc):
            X = mag_features(pr, rr, cc)
            return predict_probs(params, X, hidden), pr.ctx_peak[rr, cc].astype(int)
        return f
    if not (args.quick or args.confirm):
        # tuning subset: layers 3,14 draw2 all tiers (6 pairs, 12 proj)
        tune_bits = {}
        for base_name, q0f in (("hist", q0_hist_fit), ("mlp", q0_mlp_fit)):
            for A in A_GRID:
                tot_b = tot_n = 0
                for layer in (3, 14):
                    for tier in range(3):
                        eid = int(splits[layer][2, tier])
                        for w in (768, 4096):
                            q, e, _ = unpack_full(tensors[(layer, w)], eid)
                            pr = build_prep(q, e, w)
                            b, n = adapt_eval_proj(pr, q0f(w), A)
                            tot_b += b; tot_n += n
                            del pr, q
                tune_bits[f"{base_name}/A{A}"] = tot_b / tot_n
                log(f"adapt tune {base_name} A={A}: valsubset CE {tot_b/tot_n:.5f}")
        for base_name in ("hist", "mlp"):
            bestA = min(A_GRID, key=lambda A: tune_bits[f"{base_name}/A{A}"])
            adapt_choice[base_name] = bestA
    else:
        adapt_choice = {"hist": 32, "mlp": 32}; tune_bits = {}
    log("adapt choices", adapt_choice)

    # ---------- evaluation sets ----------
    eval_sets = {
        "test_experts": [(L, 3) for L in TRAIN_LAYERS],
        "test_layers": [(L, 3) for L in HELD_LAYERS],
        "confirm_held_layers": [(L, d) for L in HELD_LAYERS for d in (6, 7)],
        "confirm_train_layers": [(L, d) for L in TRAIN_LAYERS for d in (6, 7)],
    }
    if args.confirm:
        eval_sets = {"held_layers": [(L, 6) for L in HELD_LAYERS], "unseen_experts": [(L, 6) for L in TRAIN_LAYERS]}
    elif args.quick:
        eval_sets = {k: v[:1] for k, v in eval_sets.items()}
    MAG_MODELS = ["hist_scale", "hist_peak", "hist_chanpeak_pool", "hist_chanpeak_lw", "paq", "logreg", "mlp", "adapt_hist", "mlp_adapt"]
    SIGN_MODELS = ["fair", "hist_magscale", "logreg", "mlp", "adapt_sign"]
    SCALE_MODELS = ["global", "leftabove", "adapt_global"]
    # sign hist_magscale: frozen P(sign|scale_bin,mag) table built in the train pass (sign_probs).

    results_sets = {}
    calib_store = {}
    total_proj_eval = 0
    for set_name, layer_draws in eval_sets.items():
        # accumulators [tier][width][model] -> [bits, n]
        acc_m = {t: {w: {m: [0.0, 0] for m in MAG_MODELS} for w in (768, 4096)} for t in range(3)}
        acc_s = {t: {w: {m: [0.0, 0] for m in SIGN_MODELS} for w in (768, 4096)} for t in range(3)}
        acc_sc = {t: {w: {m: [0.0, 0] for m in SCALE_MODELS} for w in (768, 4096)} for t in range(3)}
        emp_counts = {t: {w: [np.zeros((CTX_N[ci], 8)) for ci in (0, 1, 6)] for w in (768, 4096)} for t in range(3)}
        cal = {"mlp_mag": Calib(), "mlp_adapt_mag": Calib(), "mlp_sign": Calib(), "logreg_sign": Calib()}
        weights_set = 0; proj_set = 0; t_eval0 = time.time()
        def add(acc, t, w, model, bits, n):
            acc[t][w][model][0] += bits; acc[t][w][model][1] += n
        for (layer, draw) in layer_draws:
            for tier in range(3):
                eid = int(splits[layer][draw, tier])
                for w in (768, 4096):
                    q, e, raw = unpack_full(tensors[(layer, w)], eid)
                    pr = build_prep(q, e, w)
                    assert np.array_equal(repack(q, e), raw), "repack mismatch"
                    proj_set += 1; weights_set += pr.R * pr.C
                    # empirical counts
                    for ii, ci in enumerate((0, 1, 6)):
                        cx = [pr.scale_bin, pr.ctx_peak, (pr.scale_bin.astype(np.int32) * 8 + (np.repeat(pr.row_class[:, None], pr.C, axis=1) if w == 768 else np.repeat(pr.col_class[None, :], pr.R, axis=0))) * 6 + pr.peak_state][ii]
                        emp_counts[tier][w][ii] += np.bincount(cx.ravel().astype(np.int64) * 8 + pr.m.ravel(), minlength=CTX_N[ci] * 8).reshape(CTX_N[ci], 8)
                    # scale models (blocks)
                    ee = e.astype(np.int32); b5 = np.clip(ee - 118, 0, 4)
                    leftb = np.zeros_like(b5); leftb[:, 1:] = b5[:, :-1]
                    aboveb = np.zeros_like(b5); aboveb[1:, :] = b5[:-1, :]
                    ctx_sc = (leftb * 5 + aboveb).ravel()
                    pg = scale_probs_global[w][ee.ravel()]
                    add(acc_sc, tier, w, "global", float(-np.log2(np.maximum(pg, 1e-300)).sum()), ee.size)
                    pl = scale_probs_pool[w][ctx_sc, ee.ravel()]
                    add(acc_sc, tier, w, "leftabove", float(-np.log2(np.maximum(pl, 1e-300)).sum()), ee.size)
                    # adaptive global scale, chunk 16 block-rows
                    sc_counts = np.zeros(256); sc_seen = 0; bits_ad = 0.0
                    A_s = 128.0
                    for r0 in range(0, pr.R, 16):
                        blk_e = ee[r0:r0 + 16].ravel()
                        p_ad = (sc_counts[blk_e] + A_s * scale_probs_global[w][blk_e]) / (sc_seen + A_s)
                        bits_ad += -np.log2(np.maximum(p_ad, 1e-300)).sum()
                        sc_counts += np.bincount(blk_e, minlength=256); sc_seen += len(blk_e)
                    add(acc_sc, tier, w, "adapt_global", float(bits_ad), ee.size)
                    # magnitude/sign adaptive state
                    n_axis = pr.C if w == 4096 else pr.R
                    axis_counts = np.zeros((n_axis, 8)); axis_seen = np.zeros(n_axis)
                    proj_counts = np.zeros((36, 8)); proj_seen = np.zeros(36)
                    s_axis_counts = np.zeros(n_axis); s_axis_seen = np.zeros(n_axis)  # sign=1 counts per axis key
                    A_hist = adapt_choice["hist"]; A_mlp = adapt_choice["mlp"]; A_proj = 512.0
                    chunks = []
                    if w == 4096:
                        for r0 in range(0, pr.R, 16):
                            chunks.append((r0, min(pr.R, r0 + 16), 0, pr.C))
                    else:
                        for r0 in range(0, pr.R, 128):
                            for c0 in range(0, pr.C, 128):
                                chunks.append((r0, min(pr.R, r0 + 128), c0, min(pr.C, c0 + 128)))
                    chan_lw_tab = chan_lw_probs.get((layer, w), hist_probs[w][6])
                    log_tables_paq = [np.log(np.maximum(hist_probs[w][ei], 1e-12)) for ei in range(6)]
                    paq_w = models_final[w]["paq_w"]
                    for (r0, r1, c0, c1) in chunks:
                        rr_g, cc_g = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
                        rr = rr_g.ravel(); cc = cc_g.ravel(); y = pr.m[rr, cc].astype(int); ys = pr.s[rr, cc].astype(int)
                        sb = pr.scale_bin[rr, cc].astype(int); pk = pr.ctx_peak[rr, cc].astype(int)
                        if w == 768:
                            chan = pr.row_class[rr].astype(int)
                        else:
                            chan = pr.col_class[cc].astype(int)
                        ctx_chan = (sb * 8 + chan) * 6 + (pk % 6)
                        ctxs_e = ctx_indices(pr, rr, cc)
                        def bits_of(p):
                            return float(-np.log2(np.maximum(p[np.arange(len(y)), y], 1e-300)).sum())
                        p_scale = hist_probs[w][0][sb]
                        p_peak = hist_probs[w][1][pk]
                        add(acc_m, tier, w, "hist_scale", bits_of(p_scale), len(y))
                        add(acc_m, tier, w, "hist_peak", bits_of(p_peak), len(y))
                        add(acc_m, tier, w, "hist_chanpeak_pool", bits_of(hist_probs[w][6][ctx_chan]), len(y))
                        add(acc_m, tier, w, "hist_chanpeak_lw", bits_of(chan_lw_tab[ctx_chan]), len(y))
                        # PAQ
                        lp = np.stack([log_tables_paq[ei][ctxs_e[:, ei]] for ei in range(6)], axis=1)
                        zpaq = np.einsum("e,nek->nk", paq_w, lp); p_paq = softmax(zpaq)
                        add(acc_m, tier, w, "paq", bits_of(p_paq), len(y))
                        # learned
                        Xm = mag_features(pr, rr, cc); Xs = sign_features(pr, rr, cc)
                        p_lr = predict_probs(models_final[w]["mag_lr"][0], Xm, 0)
                        add(acc_m, tier, w, "logreg", bits_of(p_lr), len(y))
                        p_mlp = predict_probs(models_final[w]["mag_mlp"][0], Xm, 64)
                        add(acc_m, tier, w, "mlp", bits_of(p_mlp), len(y))
                        cal["mlp_mag"].add_top(p_mlp, y)
                        # adaptive (axis Dirichlet + proj blend)
                        key = cc if w == 4096 else rr
                        def adapt_p(q0, A_axis):
                            p_axis = (axis_counts[key] + A_axis * q0) / (axis_seen[key][:, None] + A_axis)
                            p_proj = (proj_counts[pk] + A_proj * q0) / (proj_seen[pk][:, None] + A_proj)
                            pp = np.sqrt(p_axis * p_proj)
                            return pp / pp.sum(axis=1, keepdims=True)
                        p_ah = adapt_p(p_peak, A_hist)
                        add(acc_m, tier, w, "adapt_hist", bits_of(p_ah), len(y))
                        p_ma = adapt_p(p_mlp, A_mlp)
                        add(acc_m, tier, w, "mlp_adapt", bits_of(p_ma), len(y))
                        cal["mlp_adapt_mag"].add_top(p_ma, y)
                        # signs
                        add(acc_s, tier, w, "fair", float(len(ys)), len(ys))
                        p_sh = sign_probs[w][sb * 8 + y, ys]
                        add(acc_s, tier, w, "hist_magscale", float(-np.log2(np.maximum(p_sh, 1e-300)).sum()), len(ys))
                        p_slr = predict_probs(models_final[w]["sign_lr"][0], Xs, 0)[:, 1]
                        bits_slr = float(-np.sum(ys * np.log2(np.maximum(p_slr, 1e-300)) + (1 - ys) * np.log2(np.maximum(1 - p_slr, 1e-300))))
                        add(acc_s, tier, w, "logreg", bits_slr, len(ys)); cal["logreg_sign"].add_binary(p_slr, ys)
                        p_smlp = predict_probs(models_final[w]["sign_mlp"][0], Xs, 32)[:, 1]
                        bits_smlp = float(-np.sum(ys * np.log2(np.maximum(p_smlp, 1e-300)) + (1 - ys) * np.log2(np.maximum(1 - p_smlp, 1e-300))))
                        add(acc_s, tier, w, "mlp", bits_smlp, len(ys)); cal["mlp_sign"].add_binary(p_smlp, ys)
                        # adaptive sign: per-axis Beta(8,8) posterior, blended 50/50 with mlp in log-odds? use posterior alone
                        s_key = key
                        p_sadapt = (s_axis_counts[s_key] + 8.0) / (s_axis_seen[s_key] + 16.0)
                        bits_sa = float(-np.sum(ys * np.log2(np.maximum(p_sadapt, 1e-300)) + (1 - ys) * np.log2(np.maximum(1 - p_sadapt, 1e-300))))
                        add(acc_s, tier, w, "adapt_sign", bits_sa, len(ys))
                        # updates after chunk
                        axis_counts += np.bincount(key.astype(np.int64) * 8 + y, minlength=n_axis * 8).reshape(n_axis, 8)
                        if w == 4096:
                            axis_seen += (r1 - r0)
                        else:
                            axis_seen[r0:r1] += (c1 - c0)
                        proj_counts += np.bincount(pk.astype(np.int64) * 8 + y, minlength=36 * 8).reshape(36, 8)
                        proj_seen += np.bincount(pk, minlength=36)
                        s_axis_counts += np.bincount(key, weights=ys.astype(float), minlength=n_axis)
                        if w == 4096:
                            s_axis_seen += (r1 - r0)
                        else:
                            s_axis_seen[r0:r1] += (c1 - c0)
                    del pr, q
                log(f"eval {set_name} layer {layer} draw {draw} tier {tier} done")
        total_proj_eval += proj_set
        def agg(acc, models, per_weight_scale=False):
            out = {}
            for model in models:
                per_tier = {}
                for t in range(3):
                    b = sum(acc[t][w][model][0] for w in (768, 4096)); n = sum(acc[t][w][model][1] for w in (768, 4096))
                    ce = b / n if n else float("nan")
                    if per_weight_scale:
                        ce = ce / 32.0
                    per_tier[str(t)] = ce
                out[model] = dict(per_tier=per_tier, tier_weighted=tier_weighted([per_tier[str(t)] for t in range(3)]),
                                  per_width={str(w): float(sum(acc[t][w][model][0] for t in range(3)) /
                                                           (sum(acc[t][w][model][1] for t in range(3)) * (32 if per_weight_scale else 1)))
                                             for w in (768, 4096)})
            return out
        mag_agg = agg(acc_m, MAG_MODELS); sign_agg = agg(acc_s, SIGN_MODELS); scale_agg = agg(acc_sc, SCALE_MODELS, True)
        # empirical fitted entropies (per tier, pooled widths weighted by counts within tier)
        emp = {}
        for name, ii in (("scale", 0), ("scale_peak", 1), ("channel_peak", 2)):
            per_tier = []
            for t in range(3):
                bits = 0.0; n = 0
                for w in (768, 4096):
                    c = emp_counts[t][w][ii]; tot = c.sum(axis=1, keepdims=True)
                    mask = c > 0
                    bits += float(-(c[mask] * np.log2(c[mask] / np.broadcast_to(tot, c.shape)[mask])).sum()); n += int(c.sum())
                per_tier.append(bits / n if n else float("nan"))
            emp[name] = dict(per_tier=[float(x) for x in per_tier], tier_weighted=float(sum(TIER_W[t] * per_tier[t] for t in range(3))))
        # combos
        combos = {}
        combo_defs = [("hist_chanpeak_lw+fair+leftabove", "hist_chanpeak_lw", "fair", "leftabove"),
                      ("hist_peak+fair+leftabove", "hist_peak", "fair", "leftabove"),
                      ("paq+sign_mlp+leftabove", "paq", "mlp", "leftabove"),
                      ("logreg+sign_logreg+leftabove", "logreg", "logreg", "leftabove"),
                      ("mlp+sign_mlp+leftabove", "mlp", "mlp", "leftabove"),
                      ("adapt_hist+fair+adaptscale", "adapt_hist", "fair", "adapt_global"),
                      ("mlp_adapt+sign_mlp+adaptscale", "mlp_adapt", "mlp", "adapt_global"),
                      ("mlp_adapt+fair+adaptscale", "mlp_adapt", "fair", "adapt_global")]
        for cname, mm, sm, scm in combo_defs:
            combos[cname] = mag_agg[mm]["tier_weighted"] + sign_agg[sm]["tier_weighted"] + scale_agg[scm]["tier_weighted"]
        results_sets[set_name] = dict(projections=proj_set, weights=weights_set, pairs=proj_set // 2,
                                      mag=mag_agg, sign=sign_agg, scale_per_weight=scale_agg,
                                      empirical_mag=emp, combos=combos,
                                      eval_secs=round(time.time() - t_eval0, 1))
        calib_store[set_name] = {k: v.report() for k, v in cal.items()}
        log(f"set {set_name}: mlp_adapt combo {combos['mlp_adapt+sign_mlp+adaptscale']:.5f} chanpeak_lw {combos['hist_chanpeak_lw+fair+leftabove']:.5f}")

    # Charge the evaluated float64 arrays, not a hypothetical quantized decoder.
    storage = {}
    for w in (768, 4096):
        storage[w] = {name: sum(p.nbytes for p in models_final[w][name][0])
                      for name in ("mag_lr", "sign_lr", "mag_mlp", "sign_mlp")}
        storage[w].update(paq=sum(t.nbytes for t in hist_probs[w][:6]) + models_final[w]["paq_w"].nbytes,
                          peak=hist_probs[w][1].nbytes, chanpeak=hist_probs[w][6].nbytes,
                          leftabove=scale_probs_pool[w].nbytes, adaptscale=scale_probs_global[w].nbytes)
    shared_bytes = {k: sum(storage[w][k] for w in storage) for k in storage[768]}
    est = {}
    for set_name, sd in results_sets.items():
        est[set_name] = {}
        nproj = sd["projections"]
        nwt = sd["weights"]
        layers = {layer for layer, draw in eval_sets[set_name]}
        chan_groups = len(layers.intersection(TRAIN_LAYERS)) + int(bool(layers.difference(TRAIN_LAYERS)))
        for cname, mm, sm, scm in combo_defs:
            mag_key = {"hist_chanpeak_lw": "chanpeak", "hist_peak": "peak", "adapt_hist": "peak",
                       "mlp_adapt": "mag_mlp", "mlp": "mag_mlp", "logreg": "mag_lr", "paq": "paq"}[mm]
            model_b = shared_bytes[mag_key] * (chan_groups if mag_key == "chanpeak" else 1)
            model_b += shared_bytes["leftabove" if scm == "leftabove" else "adaptscale"]
            if sm != "fair":
                model_b += shared_bytes["sign_mlp" if sm == "mlp" else "sign_lr"]
            if mm in ("adapt_hist", "mlp_adapt"):
                model_b += 8
            tot = sd["combos"][cname]
            perproj_b = 32 + 16 + 127 + (768 if mag_key == "chanpeak" else 0)
            bank_b = model_b + ((len(TRAIN_LAYERS) + 1 - chan_groups) * shared_bytes["chanpeak"] if mag_key == "chanpeak" else 0)
            est[set_name][cname] = dict(ce=tot, est_sample_allin=tot + 8 * (model_b + perproj_b * nproj) / nwt,
                                        est_bank_amortised=tot + 8 * bank_b / BANK_WEIGHTS + 8 * perproj_b * nproj / nwt,
                                        model_bytes_once=model_b, bank_model_bytes=bank_b, perproj_overhead_bytes=perproj_b)

    out = dict(meta=dict(assignment="Q02 neural entropy modelling", status="screening (no encoder built; BPW is idealised CE + itemised overhead)",
                         gguf=Path(args.gguf).name, confirm=args.confirm, quick=args.quick, wall_secs=round(time.time() - t_start, 1),
                         total_eval_projections=total_proj_eval,
                         features_mag=MAG_NAMES, features_sign=SIGN_NAMES,
                         train_layers=list(TRAIN_LAYERS), held_layers=list(HELD_LAYERS),
                         split_rule="n04_probe.split (seed 400+layer); ids[draw,tier]; fit draws0-1, val draw2 (train layers), refit draws0-2 at val-selected epochs; tests draw3 / draws6-7 untouched by fitting",
                         adapt_choices=adapt_choice, adapt_tune=tune_bits,
                         sign_hist_magscale_note="hist_magscale = frozen P(sign|scale_bin,mag) pooled per width (train draws0-2)",
                         decode_order="scales (all) -> magnitudes+signs in row-major tiles (128x128 up, 16x4096 down), raster within tile; features causal in mag/sign, scale-plane global stats allowed"),
             train=train_info, best_epochs=best_epochs, storage_per_width=storage, shared_storage=shared_bytes,
             sets=results_sets, calibration=calib_store, estimated_encoded=est)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    # save model params to artifacts
    art = Path(args.artifacts); art.mkdir(parents=True, exist_ok=True)
    save = {}
    for w in (768, 4096):
        for name in ("mag_lr", "mag_mlp", "sign_lr", "sign_mlp"):
            for i, p in enumerate(models_final[w][name][0]):
                save[f"{w}_{name}_{i}"] = p
        save[f"{w}_paq_w"] = models_final[w]["paq_w"]
    np.savez_compressed(art / "models_final.npz", **save)
    log(f"done {time.time()-t_start:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
