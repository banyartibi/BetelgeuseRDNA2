"""Q04 screening: held-out CE for mag/scale models + block constraint census + enumerative ideal costs.
Splits via n04_probe.split: fit draws {0,1,2}, screen {3}, test {6,7}; layers {3,19,37,30}.
Uses n04_probe.unpack submatrices (up rows128:512, down cols-blocks 4:16)."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "scripts/nemochonk")
sys.path.insert(0, "research/qlab/Q04")
import numpy as np
from pathlib import Path
from math import lgamma, log2
from n04_probe import split, unpack
from n04_bank import inventory, routes

LAYERS = (3, 19, 37, 30)
FACT = np.array([lgamma(i+1)/log2(2) if False else lgamma(i+1)/0.6931471805599453 for i in range(33)])
LOG2 = log2

def blockstate(magb):
    # magb: (nblocks,32) int. Returns state 0..9 seen-before-position (vectorised).
    n, _ = magb.shape
    seen7 = np.zeros_like(magb); seen6 = np.zeros_like(magb)
    # cumulative counts excluding current
    c7 = np.cumsum(magb == 7, axis=1); c6 = np.cumsum(magb == 6, axis=1)
    seen7[:, 1:] = c7[:, :-1]; seen6[:, 1:] = c6[:, :-1]
    pos = np.arange(32)[None, :]
    rem = 31 - pos
    st = np.empty_like(magb)
    nopeak = (seen7 == 0) & (seen6 == 0)
    only6 = (seen7 == 0) & (seen6 > 0)
    has7 = seen7 > 0
    # nopeak: deadline buckets 0..4 (rem>=8,>=4,>=2,>=1,==0)
    npst = np.where(rem >= 8, 0, np.where(rem >= 4, 1, np.where(rem >= 2, 2, np.where(rem >= 1, 3, 4))))
    st = np.where(nopeak, npst,
         np.where(only6, np.where(seen6 == 1, 5, 6),
                  np.where(seen7 == 1, 7, np.where(seen7 == 2, 8, 9))))
    return st.astype(np.int32)

def contexts(q, exp):
    # q: (rows, cols) codes 0..15 ; exp: (rows, nblocks)
    mag = (q & 7).astype(np.int32)
    rows, cols = mag.shape
    nb = exp.shape[1]
    magb = mag.reshape(-1, 32)
    scalebin = np.clip(exp - 118, 0, 5).astype(np.int32)  # (rows,nb)
    sb = np.repeat(scalebin, 32, axis=1).ravel()
    # prev row same col
    prev = np.zeros_like(mag); prev[1:] = mag[:-1]
    firstrow = np.zeros_like(mag); firstrow[0, :] = 1
    prevfull = prev.ravel()
    # prevcat: 0,1,2,3,4, >=5 ->5, firstrow ->6
    pcat = np.where(prevfull >= 5, 5, prevfull)
    pcat = np.where(firstrow.ravel() == 1, 6, pcat).astype(np.int32)
    pfull = np.where(firstrow.ravel() == 1, 8, prevfull).astype(np.int32)  # 0..7 + 8 first
    st = blockstate(magb).ravel()
    # channel: determined by width cols: 768 => up row class from scale sum (24 blocks)
    if cols == 768:
        s = exp.sum(axis=1)  # rows
        cuts = [118*24, 119*24+16, 120*24, 120*24+4, 120*24+8, 120*24+12, 120*24+16]
        rowcls = np.zeros(rows, dtype=np.int32)
        for c in cuts:
            rowcls += (s >= c)
        ch = np.repeat(rowcls, cols)
    else:
        sums = mag.sum(axis=0)  # 768 rows expected
        chcol = np.zeros(cols, dtype=np.int32)
        if rows == 768:
            for cut in (25, 160, 245, 275, 300, 325, 355):
                chcol += (100 * sums >= 768 * cut)
        else:
            # generic quantile fallback (should not happen for our slices)
            chcol = np.clip((sums * 8 // max(sums.max(), 1)), 0, 7).astype(np.int32)
        ch = np.tile(chcol, rows)
    pos = np.tile(np.arange(32), len(magb))
    return dict(mag=mag.ravel().astype(np.int32), sb=sb, st=st, pcat=pcat, pfull=pfull,
                ch=ch.astype(np.int32), pos=(pos // 1).astype(np.int32), exp=exp)

MAG_MODELS = {
    # name: (context builder, nctx)
    "scale6": lambda d: d['sb'],
    "scale6+blockstate": lambda d: d['sb'] * 10 + d['st'],
    "scale6+prevcat": lambda d: d['sb'] * 7 + d['pcat'],
    "scale6+prevfull": lambda d: d['sb'] * 9 + d['pfull'],
    "scale6+channel": lambda d: d['sb'] * 8 + d['ch'],
    "scale6+channel+blockstate": lambda d: (d['sb'] * 8 + d['ch']) * 10 + d['st'],
    "scale6+prevcat+blockstate": lambda d: (d['sb'] * 7 + d['pcat']) * 10 + d['st'],
    "scale6+channel+prevcat": lambda d: (d['sb'] * 8 + d['ch']) * 7 + d['pcat'],
    "scale6+channel+prevcat+blockstate": lambda d: ((d['sb'] * 8 + d['ch']) * 7 + d['pcat']) * 10 + d['st'],
    "scale6+channel+prevfull+blockstate": lambda d: ((d['sb'] * 8 + d['ch']) * 9 + d['pfull']) * 10 + d['st'],
    "scale4+channel+prevcat+blockstate": lambda d: (((np.clip(d['sb'], 0, 3)) * 8 + d['ch']) * 7 + d['pcat']) * 10 + d['st'],
    "scale6+prevcat+channel_coarse": lambda d: (d['sb'] * 7 + d['pcat']) * 4 + (d['ch'] // 2),
}
def nctx(name):
    return {"scale6":6,"scale6+blockstate":60,"scale6+prevcat":42,"scale6+prevfull":54,
    "scale6+channel":48,"scale6+channel+blockstate":480,"scale6+prevcat+blockstate":420,
    "scale6+channel+prevcat":336,"scale6+channel+prevcat+blockstate":3360,
    "scale6+channel+prevfull+blockstate":4320,"scale4+channel+prevcat+blockstate":2240,
    "scale6+prevcat+channel_coarse":168}[name]

def main():
    gguf = Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"
    root = Path.home() / "fluxaeros-data"
    _, stats = routes(root)
    tensors = inventory(gguf)
    splits = {"fit": (0,1,2), "screen": (3,), "test": (6,7)}
    # histograms: per split-fit? fit hist trained on fit; also empirical hist on test itself for entropy ref (aggregate only)
    fit_hist = {k: np.zeros(nctx(k)*8, dtype=np.float64) for k in MAG_MODELS}
    # scale models: contexts defined on exp blocks
    scale_fit = {
        "global": np.zeros(256),
        "prev_lt118": np.zeros(2*256),
        "leftbin": np.zeros(6*256),   # left bin 0..4, 5=first-in-row
        "left+above": np.zeros(36*256),
    }
    def scale_ctx(exp):
        e = exp.astype(np.int32)
        leftbin = np.full_like(e, 5); leftbin[:, 1:] = np.clip(e[:, :-1]-118, 0, 4)
        abovebin = np.full_like(e, 5); abovebin[1:, :] = np.clip(e[:-1, :]-118, 0, 4)
        prevlt = np.zeros_like(e); prevflat = np.concatenate([[0], (e.ravel()[:-1] < 118).astype(np.int32)])
        return {"global": np.zeros_like(e), "prev_lt118": prevflat.reshape(e.shape),
                "leftbin": leftbin, "left+above": leftbin*6+abovebin}
    scale_k = {"global":1, "prev_lt118":2, "leftbin":6, "left+above":36}
    # block census per split
    census = {s: dict(blocks=0, peak_hist=np.zeros(8, dtype=np.int64), n7_hist=np.zeros(33, dtype=np.int64),
                      n6_hist=np.zeros(33, dtype=np.int64), mag_hist=np.zeros(8, dtype=np.int64),
                      code_hist=np.zeros(16, dtype=np.int64)) for s in splits}
    # enumerative helpers: fit counts
    enum_fit = {}
    # counts ctx: count7 | scalebin(6) x33 ; count6 | scalebin x n7clip9 x33 ; rest<6 symbols | scale*25+n7clip5*5+n6clip5 (125 ctx, 6 sym)
    c7_fit = np.zeros(6*33); c6_fit = np.zeros(6*9*33); low6_fit = np.zeros(150*6)
    # full counts descending: for v=7..1 count_v | scale x aboveclip(33): ctx 6*33 per v? store list
    full_fit = [np.zeros(6*33*33) for _ in range(7)]  # index v-1 for v=1..7 (v=7 uses above=0 only but keep)
    test_data = []  # store per-expert small arrays for enumerative test eval: (magb, sb_block)
    # CE accumulators: for screen/test: sum -log2 p ; empirical: fit on test hist
    ce = {s: {k: 0.0 for k in MAG_MODELS} for s in ("screen","test")}
    ce_n = {"screen":0, "test":0}
    emp_hist = {k: np.zeros(nctx(k)*8, dtype=np.float64) for k in MAG_MODELS}
    scale_ce = {s: {k: 0.0 for k in scale_fit} for s in ("screen","test")}
    scale_ce_emp = {k: 0.0 for k in scale_fit}
    scale_n = {"screen":0, "test":0}
    scale_test_hist = {k: np.zeros(scale_k[k]*256) for k in scale_fit}
    enum_test_bits = 0.0; enum_test_n = 0  # accumulate bits for count67 & full using FITTED count models, empirical arrangement exact
    enum67_bits = 0.0; full_bits = 0.0
    for layer in LAYERS:
        ids = split(layer, stats)  # (3 tiers, 8 draws)
        print(f"layer {layer}", file=sys.stderr, flush=True)
        for wdt in (768, 4096):
            t = tensors[layer, wdt]
            for splitname, draws in splits.items():
                for dr in draws:
                    for tier in range(3):
                        eid = int(ids[dr, tier])  # split() shape (8 draws, 3 tiers)
                        q, exp = unpack(t, eid)
                        d = contexts(q, exp)
                        mag = d['mag']
                        # census
                        magb = mag.reshape(-1, 32)
                        cz = census[splitname]
                        cz['blocks'] += len(magb)
                        cz['peak_hist'] += np.bincount(magb.max(axis=1), minlength=8)
                        cz['n7_hist'] += np.bincount((magb == 7).sum(axis=1), minlength=33)
                        cz['n6_hist'] += np.bincount((magb == 6).sum(axis=1), minlength=33)
                        cz['mag_hist'] += np.bincount(mag, minlength=8)
                        cz['code_hist'] += np.bincount(q.ravel(), minlength=16)
                        # scale ctx
                        sctx = scale_ctx(exp)
                        eflat = exp.ravel().astype(np.int32)
                        if splitname == "fit":
                            for k in MAG_MODELS:
                                c = MAG_MODELS[k](d); fit_hist[k] += np.bincount(c*8+mag, minlength=nctx(k)*8)
                            for k in scale_fit:
                                scale_fit[k] += np.bincount(sctx[k].ravel()*256+eflat, minlength=scale_k[k]*256)
                            sb_block = np.clip(exp-118,0,5).ravel()
                            counts = np.stack([(magb==i).sum(1) for i in range(8)],1)
                            c7_fit += np.bincount(sb_block*33+counts[:,7], minlength=6*33)
                            c6_fit += np.bincount((sb_block*9+np.clip(counts[:,7],0,8))*33+counts[:,6], minlength=6*9*33)
                            n7c = np.clip(counts[:,7],0,4); n6c = np.clip(counts[:,6],0,4)
                            lowctx_block = sb_block*25 + n7c*5 + n6c
                            lowmag = magb[magb < 6]
                            lowctx = np.repeat(lowctx_block, 32)[(magb < 6).ravel()]
                            low6_fit += np.bincount(lowctx*6+lowmag, minlength=150*6)
                            above = 0
                            for vi, v in enumerate(range(7, 0, -1)):
                                full_fit[vi] += np.bincount((sb_block*33+above)*33+counts[:,v], minlength=6*33*33)
                                above = above + counts[:,v]
                        else:
                            ce_n[splitname] += mag.size
                            scale_n[splitname] += eflat.size
                            for k in MAG_MODELS:
                                c = MAG_MODELS[k](d)
                                htest = np.bincount(c*8+mag, minlength=nctx(k)*8).astype(np.float64)
                                if splitname == "test":
                                    emp_hist[k] += htest
                                p = fit_hist[k].reshape(nctx(k), 8) + 0.5
                                p = p / p.sum(axis=1, keepdims=True)
                                pl = p.ravel()[c*8+mag]
                                ce[splitname][k] += float(-np.log2(pl).sum())
                            for k in scale_fit:
                                sc = sctx[k].ravel()
                                ht = np.bincount(sc*256+eflat, minlength=scale_k[k]*256).astype(np.float64)
                                if splitname == "test":
                                    scale_test_hist[k] += ht
                                p = scale_fit[k].reshape(scale_k[k],256)+0.5
                                p = p/p.sum(axis=1,keepdims=True)
                                scale_ce[splitname][k] += float(-np.log2(p.ravel()[sc*256+eflat]).sum())
                            if splitname == "test":
                                sb_block = np.clip(exp-118,0,5).ravel()
                                counts = np.stack([(magb==i).sum(1) for i in range(8)],1)
                                n7 = counts[:,7]; n6 = counts[:,6]
                                # count67 bits
                                p7 = (c7_fit.reshape(6,33)+0.5); p7 /= p7.sum(1,keepdims=True)
                                b = float(-np.log2(p7[sb_block, n7]).sum())
                                p6 = (c6_fit.reshape(6*9,33)+0.5); p6 /= p6.sum(1,keepdims=True)
                                b += float(-np.log2(p6[sb_block*9+np.clip(n7,0,8), n6]).sum())
                                # arrangement exact uniform given counts (multinomial for 7/6/rest)
                                b += float((FACT[32]-FACT[n7]-FACT[n6]-FACT[32-n7-n6]).sum())
                                n7c = np.clip(n7,0,4); n6c = np.clip(n6,0,4)
                                lowctx_block = sb_block*25 + n7c*5 + n6c
                                mask = (magb < 6)
                                lowmag = magb[mask]
                                lowctx = np.repeat(lowctx_block,32)[mask.ravel()]
                                pl6 = (low6_fit.reshape(150,6)+0.5); pl6 /= pl6.sum(1,keepdims=True)
                                b += float(-np.log2(pl6.ravel()[lowctx*6+lowmag]).sum())
                                enum67_bits += b
                                # full counts descending + permutation
                                b2 = 0.0; above = np.zeros(len(magb), dtype=np.int32)
                                for vi, v in enumerate(range(7,0,-1)):
                                    pf = (full_fit[vi].reshape(6*33,33)+0.5); pf /= pf.sum(1,keepdims=True)
                                    b2 += float(-np.log2(pf[sb_block*33+above, counts[:,v]]).sum())
                                    above = above + counts[:,v]
                                b2 += float((FACT[32]-FACT[counts].sum(1)).sum())
                                full_bits += b2
                                enum_test_n += mag.size
    out = {}
    out['layers'] = list(LAYERS)
    for s in splits:
        cz = census[s]
        out[f'census_{s}'] = dict(blocks=int(cz['blocks']), peak_hist=cz['peak_hist'].tolist(),
            n7_hist=cz['n7_hist'].tolist(), n6_hist=cz['n6_hist'].tolist(),
            mag_hist=cz['mag_hist'].tolist(), code_hist=cz['code_hist'].tolist(),
            peak_below6=int(cz['peak_hist'][:6].sum()))
    out['mag_ce'] = {}
    for s in ("screen","test"):
        out['mag_ce'][s] = {k: ce[s][k]/ce_n[s] for k in MAG_MODELS}
        out['mag_ce'][s]['_n'] = ce_n[s]
    # empirical entropy on test (fit on test aggregate hist, in-sample)
    out['mag_empirical_test'] = {}
    for k in MAG_MODELS:
        h = emp_hist[k].reshape(nctx(k),8); tot = h.sum()
        ent = 0.0
        for row in h:
            r = row.sum()
            if r:
                p = row/r; p = p[p>0]; ent += r * float(-(p*np.log2(p)).sum())
        out['mag_empirical_test'][k] = ent/ce_n['test']
    out['scale_ce'] = {}
    for s in ("screen","test"):
        out['scale_ce'][s] = {k: scale_ce[s][k]/scale_n[s] for k in scale_fit}
        out['scale_ce'][s]['_nblocks'] = scale_n[s]
    out['scale_empirical_test'] = {}
    for k in scale_fit:
        h = scale_test_hist[k].reshape(scale_k[k],256); ent=0.0
        for row in h:
            r=row.sum()
            if r:
                p=row/r; p=p[p>0]; ent += r*float(-(p*np.log2(p)).sum())
        out['scale_empirical_test'][k] = ent/max(scale_n['test'],1)
    out['enumerative_test_ideal'] = dict(count67_bits_per_weight=enum67_bits/enum_test_n,
                                        fullcounts_bits_per_weight=full_bits/enum_test_n, n=enum_test_n)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
