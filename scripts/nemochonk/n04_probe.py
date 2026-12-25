"""Independent train, screening and final-test experts in each layer and routing tier."""
from collections import defaultdict
import json
from math import lgamma, log
from pathlib import Path
import sys

import numpy as np

from n04_bank import groups, inventory, routes


LAYERS = (3, 8, 14, 19, 25, 30, 37)
FACT = np.array([lgamma(i + 1) / log(2) for i in range(33)])


def split(layer, stats):
    rng = np.random.default_rng(400 + layer)
    return np.stack([rng.permutation(ids)[:8] for ids in groups(stats[layer]).values()], axis=1)


def unpack(t, eid):
    width = int(t.shape[0])
    raw = t.data.view(np.uint8).reshape(512, -1, width // 32, 17)[eid]
    # Corresponding submatrices. Keep whole scale groups on both axes.
    a = raw[128:512] if width == 768 else raw[:, 4:16]
    p = a[..., 1:]
    q = np.concatenate((p & 15, p >> 4), axis=-1).reshape(len(a), -1)
    return q, a[..., 0].astype(np.int32)


def models(q, exp, paired, refs, tier):
    m, s = q & 7, q >> 3
    e = np.clip(exp - 118, 0, 4)
    scale = e.repeat(32, axis=1)
    refs = np.stack(refs)
    best = np.argmin(np.count_nonzero((q ^ refs) & 8, axis=(1, 2)))
    sign_ctx = np.zeros_like(q)
    yield 'sign/fair_sample', s, 2, 0, 1
    yield 'sign/mag_scale', s, 2, scale * 8 + m, 40
    yield 'mag/scale', m, 8, scale, 5
    yield 'mag/scale_tier', m, 8, scale * 3 + tier, 15
    yield 'scale/global', exp, 256, 0, 1
    yield 'scale/left', exp, 256, np.roll(e, 1, 1) * (np.arange(e.shape[1]) != 0), 5
    yield 'scale/above', exp, 256, np.roll(e, 1, 0) * (np.arange(len(e))[:, None] != 0), 5
    yield 'scale/both', exp, 256, np.roll(e, 1, 1) * (np.arange(e.shape[1]) != 0) * 5 + np.roll(e, 1, 0) * (np.arange(len(e))[:, None] != 0), 25
    for name, dy, dx in [('left', 0, 1), ('vertical', 1, 0), ('diagonal', 1, 1), ('block', 0, 32), ('row8', 8, 0), ('packed', 0, 16)]:
        prev = np.roll(q, (dy, dx), (0, 1))
        prev[:dy] = 0
        prev[:, :dx] = 0
        sign_ctx = sign_ctx * 2 + (prev >> 3)
        yield 'sign/' + name, s, 2, prev >> 3, 2
        yield 'mag/' + name, m, 8, scale * 8 + (prev & 7), 40
    yield 'sign/spatial6', s, 2, sign_ctx, 64
    for name, prev in [('aligned', refs[0]), ('nearest', refs[best]), ('transpose', paired.T)]:
        yield 'sign/' + name, s, 2, prev >> 3, 2
        yield 'mag/' + name, m, 8, scale * 8 + (prev & 7), 40
        yield 'delta/' + name, (q - prev) & 15, 16, scale, 5
    # A binary rank-one prediction; send both factors, then the exact sign XOR.
    a = 1.0 - 2.0 * s
    v = np.ones(a.shape[1])
    for _ in range(8):
        v = a.T @ (a @ v)
        v /= max(np.linalg.norm(v), 1e-30)
    pred = ((a @ v < 0)[:, None] ^ (v < 0)).astype(np.uint8)
    yield 'sign/rank1_xor', s ^ pred, 2, m, 8
    b = m.reshape(-1, 32)
    counts = np.stack([(b == i).sum(1) for i in range(8)], 1)
    z = e.ravel()
    n7 = counts[:, 7]
    high = counts[:, 6] + n7
    yield 'block/max', b.max(1), 8, z, 5
    yield 'block/7', n7, 33, z, 5
    yield 'block/6', counts[:, 6], 33, z * 9 + n7.clip(max=8), 45
    for i in range(1, 6):
        above = counts[:, i + 1:].sum(1)
        yield 'block/' + str(i), counts[:, i], 33, z * 33 + above, 165
    for bound, ctx, k in [(7, z * 5 + n7.clip(max=4), 25), (6, z * 25 + n7.clip(max=4) * 5 + counts[:, 6].clip(max=4), 125)]:
        mask = b < bound
        yield 'low/' + str(bound), b[mask], bound, np.broadcast_to(ctx[:, None], b.shape)[mask], k
    yield 'rank/7', FACT[32] - FACT[n7] - FACT[32 - n7], 0, None, 0
    yield 'rank/67', FACT[32] - FACT[n7] - FACT[high - n7] - FACT[32 - high], 0, None, 0
    yield 'rank/all', FACT[32] - FACT[counts].sum(1), 0, None, 0


def probe(path, root):
    _, stats = routes(root)
    tensors = inventory(path)
    bits = defaultdict(float)
    n = 0
    for layer in LAYERS:
        print(layer, file=sys.stderr, flush=True)
        ids = split(layer, stats)
        samples = {w: [unpack(tensors[layer, w], i) for i in ids[:4].flat] for w in (768, 4096)}
        for w, items in samples.items():
            train = defaultdict(int)
            for i in range(3, 12):
                q, e = items[i]
                paired = samples[3145728 // w][i][0]
                if i >= 9:
                    n += q.size
                for name, y, classes, ctx, k in models(q, e, paired, [a[0] for a in items[:3]], i % 3):
                    if not classes:
                        if i >= 9:
                            bits[name] += y.sum()
                        continue
                    hist = np.bincount((np.asarray(ctx, dtype=np.int32) * classes + y).ravel(), minlength=k * classes).reshape(k, classes)
                    if i < 9:
                        train[name] += hist
                    else:
                        p = train[name] + 0.5
                        bits[name] -= (hist * np.log2(p / p.sum(1, keepdims=True))).sum()
    cost = {key: v / n for key, v in bits.items()}
    cost['rank1_factor_bpw'] = (384 + 768) / (384 * 768)
    cost['mag/count7'] = cost['block/7'] + cost['rank/7'] + cost['low/7']
    cost['mag/count67'] = cost['block/7'] + cost['block/6'] + cost['rank/67'] + cost['low/6']
    cost['mag/hist'] = sum(cost[f'block/{i}'] for i in range(1, 8)) + cost['rank/all']
    return dict(weights=n, screening_bpw=cost)


if __name__ == '__main__':
    print(json.dumps(probe(sys.argv[1], Path(sys.argv[2])), indent=2))
