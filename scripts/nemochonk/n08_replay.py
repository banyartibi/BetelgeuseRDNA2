#!/usr/bin/env python3
"""Offline bounds for complete single-slot Nano NCT1 and MCT1 traces. No model or prompts required."""

import argparse
import heapq
import runpy
from collections import OrderedDict
from pathlib import Path

import numpy as np

from export_trace import load_nct1


def requests(path):
    meta, records = load_nct1(path)
    if (meta['n_moe_layers'], meta['n_expert'], meta['topk']) != (28, 512, 10):
        raise ValueError('Expected Nano 28 x 512 top-10')
    if not len(records) or path.stat().st_size != 120 + len(records) * records.dtype.itemsize:
        raise ValueError('Empty or partial NCT1 record')
    rows = records.reshape(-1, 28)
    if not np.all(rows['layer'] == meta['moe_blocks']) or len(set(meta['moe_blocks'])) != 28:
        raise ValueError('Missing or reordered layer')
    for field in ('request_id', 'pos', 'phase', 'token_id'):
        if not np.all(rows[field] == rows[:, :1][field]):
            raise ValueError('Inconsistent token metadata')
    if np.any(rows['ids'] >= 512) or np.any(np.diff(np.sort(rows['ids'], axis=-1), axis=-1) == 0):
        raise ValueError('Invalid top-10')
    for req in np.unique(rows[:, 0]['request_id']):
        group = rows[rows[:, 0]['request_id'] == req]
        if np.any(np.diff(group[:, 0]['pos']) != 1):
            raise ValueError('Non-consecutive positions')
        yield req, group


def optimal(keys, capacity, initial):
    # MIN with bypass: the requested pair can stream without displacing a resident.
    # The initial set can also be chosen optimally from the supplied candidates.
    future = {}
    nxt = [len(keys)] * len(keys)
    for i in reversed(range(len(keys))):
        key = keys[i]
        nxt[i] = future.get(key, len(keys))
        future[key] = i
    heap = []
    for key in initial:
        if key in future:
            heapq.heappush(heap, (-future[key], key))
    while len(heap) > capacity:
        heapq.heappop(heap)
    resident = {key: -neg for neg, key in heap}
    misses = 0
    for i, key in enumerate(keys):
        misses += key not in resident
        resident[key] = nxt[i]
        heapq.heappush(heap, (-nxt[i], key))
        while len(resident) > capacity:
            neg, old = heapq.heappop(heap)
            if resident.get(old) == -neg:
                del resident[old]
        if len(heap) > 3 * capacity:
            heap = [(-pos, k) for k, pos in resident.items()]
            heapq.heapify(heap)
    return misses


def lru(keys, capacity, cache):
    misses = 0
    for k in keys:
        if k in cache:
            cache.move_to_end(k)
        else:
            misses += 1
            if len(cache) == capacity:
                cache.popitem(last=False)
            cache[k] = None
    return misses


def slot_requests(path):
    # For one slot, a multi-row plan after decode marks the next prompt.
    read = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'moe-cache-tune.py'))['read_trace']
    _, k, groups, records = read(path)
    if len(groups) != 1 or k != 10 or groups[0].n_expert != 512 or len(groups[0].layers) != 28 or len(records) % 28:
        raise ValueError('Expected one Nano expert bank')
    prompt, decode = [], []
    for i in range(0, len(records), 28):
        batch = records[i:i + 28]
        width = len(batch[0][2])
        if width == 0 or width % k or [r[0] for r in batch] != groups[0].layers:
            raise ValueError('Invalid layer sequence')
        if width > k and decode:
            yield prompt, decode
            prompt, decode = [], []
        for layer, (_, used, ids) in enumerate(batch):
            if used != k or len(ids) != width or min(ids) < 0 or max(ids) >= 512:
                raise ValueError('Invalid route')
            if any(len(set(ids[j:j+k])) != k for j in range(0, width, k)):
                raise ValueError('Duplicate expert')
            keys = [512 * layer + e for e in ids]
            if width == k:
                decode.extend(keys)
            elif i != 0 or width != 20:
                prompt.extend(dict.fromkeys(keys))
    if decode:
        yield prompt, decode


def report(prompt, decode, capacity):
    if not decode:
        return
    cache = OrderedDict()
    lru(prompt, capacity, cache)
    cold = lru(decode, capacity, cache)
    protected = lru(decode, capacity, cache.copy())
    lru(prompt, capacity, cache)
    repeat = lru(decode, capacity, cache)
    unique = set(decode)
    print('steps', len(decode) // 280, 'prompt distinct', len(set(prompt)), 'decode distinct', len(unique),
          'new', len(unique.difference(prompt)), 'MIN prompt/free', optimal(decode, capacity, set(prompt)),
          optimal(decode, capacity, unique), 'LRU first/repeat/skip-pp', cold, repeat, protected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--slots', type=int, default=4761)
    args = parser.parse_args()
    if args.slots < 1:
        parser.error('Need at least one slot')
    with args.trace.open('rb') as f:
        mct = f.read(4) == b'MCT1'
    if mct:
        for prompt, decode in slot_requests(args.trace):
            report(prompt, decode, args.slots)
    else:
        for request, group in requests(args.trace):
            pairs = group['ids'] + np.arange(28)[None, :, None] * 512
            pp = group[:, 0]['phase'] == 1
            report(pairs[pp].ravel().tolist(), pairs[~pp].ravel().tolist(), args.slots)
