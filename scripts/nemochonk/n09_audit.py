#!/usr/bin/env python3
"""Audit forced Nano continuations; never compare logits from different token histories."""

import argparse
from pathlib import Path

import numpy as np

from n08_replay import requests


def capture(prefix):
    logits = np.memmap(prefix.with_suffix('.f32'), '<f4', 'r').reshape(-1, 262144)
    records = [r for _, r in requests(prefix.with_suffix('.nct1'))]
    if not records or len(records[0]) != 2 or not np.all(records[0]['phase'] == 1):
        raise ValueError('Missing two-token server initialization')
    return logits, records[1:]


def log_probs(row):
    x = row.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def report(name, kl, agree, overlap):
    print(name, len(kl), 'mean/median/p95/p99/max', *(f'{v:.9g}' for v in [np.mean(kl), *np.percentile(kl, [50, 95, 99, 100])]),
          'worst index', np.argmax(kl), 'top1', sum(agree), 'route %', round(100 * np.mean(overlap), 5))


def compare(base, test, names):
    ref, rt = capture(base)
    other, ot = capture(test)
    if len(ref) != len(other) or len(names) != len(rt) or len(rt) != len(ot):
        raise ValueError('Inconsistent capture size')
    kls, same, overlap, ranks, delta = [], [], [], [], []
    for name, a, b in zip(names, rt, ot):
        for key in ('pos', 'token_id', 'phase', 'layer'):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f'{name}: inconsistent {key}')
        pp = int(np.sum(a[:, 0]['phase'] == 1))
        if not pp or np.any(a[:pp]['phase'] != 1) or np.any(a[pp:]['phase'] != 0):
            raise ValueError('Invalid phases')
        start = len(kls)
        end = start + len(a) - pp + 1
        if end > len(ref) or not np.array_equal(ref[start:end-1].argmax(axis=1), a[pp:, 0]['token_id']):
            raise ValueError('Not the greedy teacher continuation')
        for x, y in zip(ref[start:end], other[start:end]):
            u, v = log_probs(x), log_probs(y)
            kl = np.sum(np.exp(u) * (u - v))
            if not np.isfinite(kl) or kl < -1e-10:
                raise ValueError('Invalid KLD')
            kls.append(kl)
            same.append(int(x.argmax() == y.argmax()))
        # Include the last prompt row that produced the first scored distribution.
        left, right = a[pp-1:], b[pp-1:]
        matches = left['ids'][..., None] == right['ids'][..., None, :]
        overlap.extend(matches.any(axis=-1).mean(axis=(1, 2)))
        ranks.extend((left['ids'] == right['ids']).mean(axis=(1, 2)))
        # Match scores by expert ID, not by rank after reordering.
        row, layer, i, j = np.nonzero(matches)
        diff = np.abs(left['scores'][row, layer, i] - right['scores'][row, layer, j])
        if not np.isfinite(diff).all():
            raise ValueError('Invalid router score')
        delta.append(diff)
        report(name, kls[start:], same[start:], overlap[start:])
    if len(kls) != len(ref):
        raise ValueError('Incomplete scores')
    report('pooled', kls, same, overlap)
    diff = np.concatenate(delta)
    print('rank %', round(100 * np.mean(ranks), 5), 'common', len(diff), 'abs score delta mean/max', diff.mean(dtype=np.float64), diff.max())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('workloads', nargs='*', default=['fib', 'fix', 'calc', 'fiction', 'tool'])
    args = p.parse_args()
    compare(args.reference, args.candidate, args.workloads)
