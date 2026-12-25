#!/usr/bin/env python3
"""Causal joint-tier admission replay. Estimates useful record payload, not hardware traffic."""

import argparse
import heapq
import itertools
import json
import math
from pathlib import Path

import numpy as np

from n08_replay import optimal, requests, slot_requests

PAIR = 3342336


def predictive(keys, capacity, start, half, bonus, prior, strength):
    # Recency plus a decaying reuse count. New singleton keys can lose admission immediately.
    seen = {}
    resident = {}
    heap = []
    misses = 0
    for i, k in enumerate(keys):
        misses += i >= start and k not in resident
        prev, freq = seen.get(k, (i, 0))
        freq = 1 + freq * 2 ** ((prev - i) / (280 * half))
        seen[k] = i, freq
        score = i + 280 * bonus * math.log2(freq + strength * prior[k])
        resident[k] = score
        heapq.heappush(heap, (score, k))
        while len(resident) > capacity:
            score, key = heapq.heappop(heap)
            if resident.get(key) == score:
                del resident[key]
        if len(heap) > 3 * capacity:
            heap = [(v, k) for k, v in resident.items()]
            heapq.heapify(heap)
    sizes = [0] * 28
    for key in resident:
        sizes[key // 512] += 1
    return misses, min(sizes), max(sizes)


def measured(path, bench):
    profile = json.loads(path.with_suffix('.json').read_text())
    rows = profile['lookups']
    summary = profile['summary']
    disk = sum(r['misses'] - r['host_hits'] for r in rows)
    if not summary['direct_io'] or 2*disk != summary['uring_reads'] or sum(r['read_b'] for r in rows) != summary['uring_bytes']:
        raise ValueError('Incomplete direct reads')
    print('CQEs/bytes/wait_ms', summary['uring_reads'], summary['uring_bytes'], summary['exposed_wait_ms'])
    spans = [list(group) for decode, group in itertools.groupby(rows, lambda r: r['nt'] == 1) if decode]
    print('request steps tok/s gpu% combined% H2D D2H requested process device (MB/step)')
    for group, item in zip(spans, map(json.loads, bench.read_text().splitlines()), strict=True):
        steps = item['timings']['predicted_n'] - 1
        if len(group) != steps*28 or not steps or any(r['hits'] + r['misses'] != 10 for r in group):
            raise ValueError('Need complete decode spans separated by multi-token prompt plans')
        gpu = sum(r['hits'] for r in group)
        hits = gpu + sum(r['host_hits'] for r in group)
        sizes = (sum(r['h2d_b'] for r in group), PAIR*sum(r['saves'] for r in group), sum(r['read_b'] for r in group),
                 item['process_tg_bytes'], item['device_tg_bytes'])
        print(item['workload'], steps, round(item['timings']['predicted_per_second'], 3),
              round(100*gpu/(steps*280), 3), round(100*hits/(steps*280), 3), *(round(b/steps/1e6, 3) for b in sizes))


def run(path, capacities, train):
    prior = [0.] * (28 * 512)
    if train:
        ids = np.concatenate([g['ids'] for p in train for req, g in requests(p) if req != 1])
        count = np.bincount((ids + 512*np.arange(28)[:, None]).ravel(), minlength=len(prior))
        prior = (count / len(ids)).tolist()
        print('Training positions', len(ids))
    for i, (prompt, decode) in enumerate(slot_requests(path)):
        if len(decode) < 280 * 128:
            continue
        mb = 280 * PAIR / (len(decode) * 1e6)
        for cap in capacities:
            print(path.name, i, len(decode) // 280, cap, 'oracle', round(mb * optimal(decode, cap, set(prompt)), 2), end=' ')
            for half, bonus in [(1, 0), (32, 40), (96, 72), (128, 24), (128, 48)]:
                for strength in ([0, 16, 64, 256] if train and bonus else [0]):
                    count, lo, hi = predictive(prompt + decode, cap, len(prompt), half, bonus, prior, strength)
                    print(f'{half}/{bonus}/{strength}={mb * count:.2f}[{lo}:{hi}]', end=' ')
            print(flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('capacities', type=int, nargs='*')
    p.add_argument('--train', nargs='+', type=Path)
    p.add_argument('--bench', type=Path, help='Also check the matching profile JSON and live client output')
    args = p.parse_args()
    if any(n < 1 for n in args.capacities) or not (args.capacities or args.bench):
        p.error('Provide positive capacities or --bench')
    if args.bench:
        measured(args.trace, args.bench)
    if args.capacities:
        run(args.trace, args.capacities, args.train)
