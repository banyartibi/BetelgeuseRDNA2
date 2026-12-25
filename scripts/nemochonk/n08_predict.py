#!/usr/bin/env python3
"""Evaluate earlier sparse route signals on held-out Nano sessions, never dispatch experts."""

import argparse
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from n08_replay import requests


def train(samples, ranked):
    # One linear table per layer. Use one-hot preceding-layer IDs, not the target layer's logits.
    weights = np.zeros((27, 512, 512), np.float32)
    prior = np.zeros((28, 512), np.float32)
    target = np.linspace(1.5, 0.5, 10, dtype=np.float32) if ranked else np.ones(10, np.float32)
    for layer in range(28):
        ids = samples[:, layer].astype(np.int32)
        prior[layer] = np.bincount(ids.ravel(), np.tile(target, len(ids)), minlength=512)
        if layer:
            prev = samples[:, layer - 1].astype(np.int32)
            counts = np.bincount(prev.ravel(), minlength=512)
            table = weights[layer - 1]
            edges = 512 * prev[:, :, None] + ids[:, None, :]
            table[:] = np.bincount(edges.ravel(), np.tile(target, len(ids) * 10), minlength=512**2).reshape(512, 512)
            # Shrink rare associations towards the training prior.
            table -= counts[:, None] * (prior[layer] / len(samples))
            table /= counts[:, None] + 16
    if not np.allclose(prior.sum(axis=1), 10 * len(samples)) or not np.isfinite(weights).all():
        raise ValueError('Invalid training statistics')
    return weights, prior / len(samples)


def evaluate(group, weights, prior, slots):
    history = {}
    cache = OrderedDict()
    totals = np.zeros(6, dtype=np.int64)
    elapsed = 0
    layers = np.arange(28)[:, None]
    recent = np.zeros_like(prior)
    for row in group:
        ids = row['ids']
        token = int(row[0]['token_id'])
        if token < 0:
            raise ValueError('Need traced token IDs')
        decode = row[0]['phase'] == 0
        if decode:
            # Vectorized replay. Row j has no dependency on this token's routes at j or later.
            start = time.perf_counter_ns()
            scores = prior + 0.4 * recent
            scores[1:] += weights[layers[:-1], ids[:-1]].mean(axis=1)
            if token in history:
                scores[layers, history[token]] += 0.35
            prediction = np.argpartition(scores, -10, axis=1)[:, -10:]
            elapsed += time.perf_counter_ns() - start
        for layer, actual in enumerate(ids):
            keys = [512 * layer + int(e) for e in actual]
            if decode:
                requested = set(keys)
                predicted = {512 * layer + int(e) for e in prediction[layer]}
                missing = {k for k in requested if k not in cache}
                issued = {k for k in predicted if k not in cache}
                hits = len(requested & predicted)
                totals += (1, hits, hits == 10, len(missing), len(issued & missing), len(issued - missing))
            for k in keys:
                cache[k] = None
                cache.move_to_end(k)
                if len(cache) > slots:
                    cache.popitem(last=False)
        recent *= 0.85
        recent[layers, ids] += 0.15
        history[token] = ids
    n, hits, full, misses, useful, wasted = totals.tolist()
    if n:
        print(f'rows={n} precision=recall={hits / (10*n):.5f} complete={full/n:.5f} '
              f'proxy_misses={misses} useful={useful} wasted={wasted} predict_us/layer={elapsed / (1000*n):.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('test', type=Path)
    parser.add_argument('train', nargs='+', type=Path)
    parser.add_argument('--slots', type=int, default=4761)
    args = parser.parse_args()
    if any(p.samefile(args.test) for p in args.train) or args.slots <= 0:
        parser.error('Require distinct training traces, held-out test and positive capacity')
    train_ids = np.concatenate([g['ids'] for p in args.train for req, g in requests(p) if req != 1])
    for ranked in (False, True):
        print('train positions', len(train_ids), 'rank weighted', ranked)
        w, bias = train(train_ids, ranked)
        for req, group in requests(args.test):
            if (group['phase'] == 0).any():
                print('request', req)
                evaluate(group, w, bias, args.slots)
