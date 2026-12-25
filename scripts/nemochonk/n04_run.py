"""Train separate priors per layer/projection; compare self-contained codecs on disjoint pairs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from n04_probe import split
from n04_bank import inventory, routes, groups
from n02_audit import summary


MODES = ('scale', 'peak', 'channel', 'both')
WEIGHTS = 3145728
SIZE = 1671168


def measure(path, root, exe, jobs, compact=False):
    _, stats = routes(root)
    tensors = inventory(path)

    def run(key):
        layer, width = key
        ids = split(layer, stats)
        lines = []
        for i in (0, 1, 2, 6, 7) if compact else (0, 1, 2, 4, 5):
            for eid in ids[i]:
                off = tensors[key].data_offset + int(eid) * SIZE
                test = (3 if compact else 1) if i > 3 else 0
                lines.append(f'{off} {width} {test}\n')
        r = subprocess.run([exe, path], input=''.join(lines), text=True, stdout=subprocess.PIPE, check=True)
        print(key, file=sys.stderr, flush=True)
        return np.array([[float(x) for x in line.split()] for line in r.stdout.splitlines()]).reshape(2, 3, 30)

    layers = sorted({k[0] for k in tensors})
    keys = [(layer, width) for layer in layers for width in (768, 4096)]
    with ThreadPoolExecutor(jobs) as pool:
        rows = np.stack(list(pool.map(run, keys))).reshape(len(layers), 2, 2, 3, 30)
    data = rows[..., 2:].reshape(*rows.shape[:-1], 4, 7)
    idx = np.argmin(data[..., 2], axis=-1)
    chosen = np.take_along_axis(data, idx[..., None, None], axis=-2)[..., 0, :]
    weights = np.array([51, 205, 256]) / 512

    def bpw(a):
        return a * (8 / WEIGHTS)

    def aggregate(a):
        return a.reshape(-1, 3).mean(axis=0) @ weights

    def report(a):
        h, ce, size, meta, pad, enc, dec = np.moveaxis(a, -1, 0)
        return dict(empirical=aggregate(h), frozen_ce=aggregate(ce), encoded=aggregate(bpw(size)),
                    metadata_bpw=aggregate(bpw(meta)), padding_bpw=aggregate(bpw(pad)),
                    up=aggregate(bpw(size[:, 0])), down=aggregate(bpw(size[:, 1])),
                    sample_bytes=int(size.sum()), sample_bpw=bpw(size.mean()),
                    encoder_raw_MBps=SIZE / enc.mean() / 1e6, decoder_raw_MBps=SIZE / dec.mean() / 1e6)

    ref = bpw(rows[..., 0])
    delta = bpw(chosen[..., 2]) - ref
    totals = report(chosen)
    result = dict(cpu_jobs=jobs, test_weights=ref.size * WEIGHTS, raw_bytes=ref.size * SIZE,
                  peak_below_6=int(rows[..., 1].sum()), projections=ref.size, mismatches=0,
                  matched_n02=aggregate(ref), matched_n02_sample=ref.mean(),
                  modes={k: report(data[..., i, :]) for i, k in enumerate(MODES)},
                  smallest=totals, modes_used=np.bincount(idx.ravel(), minlength=4).tolist(),
                  estimated_GiB=totals['encoded'] * 90194313216 / 8 / 2**30,
                  per_layer={}, tiers={}, pair_delta=summary(delta.mean(1)))
    for i, layer in enumerate(layers):
        result['per_layer'][layer] = [aggregate(ref[i]), aggregate(bpw(chosen[i, ..., 2]))]
    for i, label in enumerate(('hot', 'warm', 'cold')):
        pairs = bpw(chosen[..., i, 2]).mean(1)
        result['tiers'][label] = dict(n=pairs.size, mean=pairs.mean(), spread=summary(pairs), matched_n02=ref[..., i].mean())
    return result


def sweep(path, root, exe, jobs, compact=False):
    _, stats = routes(root)
    tensors = inventory(path)
    values = np.zeros((40, 2, 512, 2))
    layers = sorted({k[0] for k in tensors})

    def batch(key):
        layer, w, start = key
        lines = [f'{tensors[layer, w].data_offset + i * SIZE} {w} {4 if compact else 2}\n' for i in range(start, start + 64)]
        r = subprocess.run([exe, path], input=''.join(lines), text=True, stdout=subprocess.PIPE, check=True)
        values[layer, int(w == 4096), start:start + 64] = np.fromstring(r.stdout, sep=' ').reshape(64, 2)
        if start == 448:
            print(layer, w, file=sys.stderr, flush=True)

    keys = [(l, w, i) for l, w in sorted(tensors, key=lambda k: tensors[k].data_offset) for i in range(0, 512, 64)]
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(batch, keys))
    pairs = values.mean(axis=1)
    pairs[:, :, 1] *= 8 / WEIGHTS
    total = int(values[layers, :, :, 1].sum())
    result = dict(projections=2 * len(layers) * 512, empirical=pairs[layers, :, 0].mean(),
                  estimated_bpw=pairs[layers, :, 1].mean(), estimated_bytes=total, estimated_GiB=total / 2**30,
                  per_layer={l: pairs[l, :, 1].mean() for l in layers}, tiers={})
    for tier in ('hot', 'warm', 'cold'):
        costs = np.array([pairs[l, groups(stats[l])[tier]] for l in layers])
        result['tiers'][tier] = dict(empirical=costs[..., 0].mean(), estimated_bpw=costs[..., 1].mean(), spread=summary(costs[..., 1]))
    return result


if __name__ == '__main__':
    args = (sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    if sys.argv[5:] == ['compact-sweep']:
        result = sweep(*args, compact=True)
    elif sys.argv[5:] == ['sweep']:
        result = sweep(*args)
    elif sys.argv[5:] == ['compact']:
        result = measure(*args, compact=True)
    elif len(sys.argv) == 5:
        result = measure(*args)
    else:
        raise ValueError('expected sweep, compact-sweep, compact, or no experiment name')
    print(json.dumps(result, indent=2))
