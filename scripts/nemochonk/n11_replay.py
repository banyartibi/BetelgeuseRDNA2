#!/usr/bin/env python3
"""Compare two N11 process directories and bound decode misses given the observed prompt unions."""

import argparse
import filecmp
import json
import runpy
from collections import Counter
from pathlib import Path

import numpy as np

from n08_replay import optimal
from n10c_live_ab import EXPERT_BYTES
from n10c_residency import sim_belady_combined


def plans(directory, runs):
    reader = runpy.run_path(str(Path(__file__).parents[1] / 'moe-cache-tune.py'))['read_trace']
    _, k, groups, rows = reader(directory / 'routes.mct')
    if k != 10 or len(groups) != 1 or groups[0].n_expert != 512 or len(groups[0].layers) != 28:
        raise ValueError('Expected one Nano bank')
    pos = 0

    def take():
        nonlocal pos
        keys = []
        count = len(rows[pos][2]) // k
        for layer in groups[0].layers:
            il, used, ids = rows[pos]
            if il != layer or used != k or len(ids) != count * k or not count or min(ids) < 0 or max(ids) >= 512:
                raise ValueError('Invalid trace')
            keys.extend(il * 512 + e for e in sorted(set(ids)))
            pos += 1
        return count, keys

    count, init = take()
    if count != 2:
        raise ValueError('Unexpected graph probe')
    for run in runs:
        prompt, decode = init, []
        init = []
        left = run['prompt']
        while left > 0:
            count, keys = take()
            left -= count
            prompt.extend(keys)
        for _ in range(run['steps']):
            count, keys = take()
            if count != 1 or len(keys) != 280 or left:
                raise ValueError('Unexpected decode plan')
            decode.extend(keys)
        yield prompt, decode
    if pos != len(rows):
        raise ValueError('Trailing plans')


def gpu_times(directory, runs):
    path = directory / 'gpu.tsv'
    if not path.exists():
        return
    if 'CUPTI dropped' in (directory / 'server.log').read_text():
        raise ValueError('Incomplete CUPTI capture')
    bounds = []
    with path.open() as f:
        for line in f:
            fields = line.split('\t')
            if fields[0] == 'C' and fields[2] == '2' and fields[5] == '1048576':
                bounds.append(int(fields[4]))
    bounds.sort()
    if len(bounds) != 1 + sum(r['steps'] + 1 for r in runs):
        raise ValueError('Unexpected logit copy count')
    pos = 1
    for r in runs:
        n = r['steps']
        sums = Counter()
        with path.open() as f:
            for line in f:
                kind, _, op, start, end, size, name = line.split('\t', 6)
                if int(start) < bounds[pos] or int(end) > bounds[pos + n]:
                    continue
                if kind == 'K':
                    sums['kernel_ms'] += int(end) - int(start)
                    if 'nemo_window_native_mv' in name:
                        sums['window_ms'] += int(end) - int(start)
                elif op in ('1', '2'):
                    sums['h2d_mb' if op == '1' else 'd2h_mb'] += int(size)
        print(directory, r['name'], {k: round(v / n / 1e6, 3) for k, v in sums.items()})
        pos += n + 1


def compare(before, after, capacity):
    base, test = [json.loads((d / 'results.json').read_text()) for d in (before, after)]
    for name in ['routes.mct', 'logits.f32']:
        if name == 'routes.mct' or any((d / name).exists() for d in (before, after)):
            if filecmp.cmp(before / name, after / name, shallow=False):
                continue
            if name == 'routes.mct':
                # MCT1 stores two device memory split estimates before the first route.
                reader = runpy.run_path(str(Path(__file__).parents[1] / 'moe-cache-tune.py'))['read_trace']
                a, b = [reader(d / name) for d in (before, after)]
                if a[:2] == b[:2] and a[3] == b[3]:
                    print('MCT1 headers differ, all ordered plans identical')
                    continue
            raise ValueError(f'{name} mismatch')
    gpu_times(before, base['runs'])
    gpu_times(after, test['runs'])
    previous = set()
    reqs = []
    for (prompt, decode), a, b in zip(list(plans(before, base['runs'])), base['runs'], test['runs'], strict=True):
        if any(a[k] != b[k] for k in ['name', 'steps', 'digest', 'prompt']):
            raise ValueError('Workload or token mismatch')
        previous.update(prompt)
        unit = EXPERT_BYTES / 1e6 / a['steps']
        compulsory = len(set(decode) - previous) * unit
        bound = optimal(decode, capacity, previous) * unit
        previous.update(decode)
        # The N10-C simulator expects dense layer indices.
        layers = {layer: i for i, layer in enumerate(sorted({k // 512 for k in decode}))}

        def compact(keys):
            return np.array([layers[k // 512] * 512 + k % 512 for k in keys], dtype=np.int32)

        reqs.append((compact(prompt), compact(decode), None, None))
        print(f"{a['name']:12} compulsory {compulsory:5.2f} free-start MIN {bound:5.2f}", end='')
        for key in ('demand', 'physical', 'tps', 'median', 'p10', 'wait_ms', 'h2d', 'd2h'):
            print(f" {key} {a[key]:.2f}/{b[key]:.2f}", end='')
        print()
    result = sim_belady_combined(reqs, capacity)
    demand_a, demand_b = [sum(r['steps'] * (r['demand'] + r['pf']) for r in s['runs']) / result['tokens'] for s in (base, test)]
    gap = demand_a - result['ssd_mb_tok']
    closed = (demand_a - demand_b) / gap if gap else float('nan')
    print(f"Sequence MIN decode component at {capacity} slots: {result['ssd_mb_tok']:.2f} MB/step, gap closed {closed:.1%}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--capacity', type=int, default=5708)
    args = parser.parse_args()
    compare(args.before, args.after, args.capacity)
