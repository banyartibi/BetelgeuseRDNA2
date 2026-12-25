#!/usr/bin/env python3
"""Estimate conditional reuse after a pair has already gone unused for a given age."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from n08_replay import requests
from n10c_p1_profiles import load_nct1_sessions

AGES = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96)
SHAPE = (3, 8, 8)
N = 28 * 512


def prior_bin(counts):
    return np.digitize(counts, [4, 8, 12, 18, 28, 45, 80])


def fit(path):
    sessions = load_nct1_sessions(path, path.with_suffix('.manifest.json'))
    train = [s for s in sessions if s['split'] == 'train']
    if len(train) < 2 or len(sessions) != len(json.loads(path.with_suffix('.manifest.json').read_text())['sessions']):
        raise ValueError('Missing sessions')
    blocks = next(requests(path))[1][0]['layer']
    seqs = [s['de_ids'] + np.arange(28)[None, :, None] * 512 for s in train]
    counts = np.array([np.bincount(x.ravel(), minlength=N) for x in seqs])
    base = counts.sum(axis=0)
    total = np.zeros((len(AGES), *SHAPE))
    hits = total.copy()
    group = np.digitize(np.arange(28), [6, 17])[:, None]
    for seq, local in zip(seqs, counts):
        # Exclude this session when constructing the prior for its training rows.
        prior = prior_bin((base - local) * len(train) / (len(train) - 1))
        last = np.full(N, -10000)
        freq = np.zeros(N)
        bins = np.empty_like(seq)
        gap = np.empty_like(seq)
        for t, ids in enumerate(seq):
            freq[ids] = 1 + freq[ids] * np.exp2((last[ids] - t) / 16)
            last[ids] = t
            burst = np.digitize(freq[ids], [1.01, 1.25, 1.6, 2, 2.75, 4, 7])
            bins[t] = (group * 8 + prior[ids]) * 8 + burst
        last.fill(10000)
        for t in reversed(range(len(seq))):
            gap[t] = last[seq[t]] - t
            last[seq[t]] = t
        for i, age in enumerate(AGES):
            horizon = 4 if age == 0 else 24
            valid = (gap > age) & (np.arange(len(seq))[:, None, None] + age + horizon < len(seq))
            for dest, mask in [(total, valid), (hits, valid & (gap <= age + horizon))]:
                dest[i] += np.bincount(bins[mask], minlength=np.prod(SHAPE)).reshape(SHAPE)
    # Shrink sparse cells towards the layer group and prior, then the layer group alone.
    rate = (hits.sum((2, 3), keepdims=True) + 1) / (total.sum((2, 3), keepdims=True) + 2)
    rate = (hits.sum(3, keepdims=True) + 150 * rate) / (total.sum(3, keepdims=True) + 150)
    rate = (hits + 100 * rate) / (total + 100)
    index = np.zeros((40, 512), dtype=np.uint8)
    index[blocks] = group * 8 + prior_bin(base.reshape(28, 512))
    return index, rate


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--trace', type=Path, default=Path.home() / 'bench/n10b/data/full19.nct1')
    args = ap.parse_args()
    os.umask(0o077)
    idx, table = fit(args.trace)
    with args.output.open('xb') as f:
        f.write(b'N11R')
        idx.tofile(f)
        np.rint(table * 255).astype('u1').tofile(f)
