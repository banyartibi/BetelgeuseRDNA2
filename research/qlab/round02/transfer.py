"""Rebuild detached Q04 group tables; compare charged bytes against N04 compact minimum."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from records import GGUF, TIERS, W, records

FIT = (3, 19, 37)
DRAWS = (6, 7, 8, 9)


def run(exe, offsets, train, test, mode):
    lines = ''.join(f'{offsets[key]} {key[1]} {flag}\n' for keys, flag in [(train, 0), (test, mode)] for key in keys)
    p = subprocess.run([exe, GGUF], input=lines, text=True, check=True, stdout=subprocess.PIPE)
    rows = [list(map(float, row.split())) for row in p.stdout.splitlines()]
    return dict(zip(test, rows, strict=True))


def main(build):
    offsets = records()
    layers = sorted({k[0] for k in offsets})
    test = [k for k in offsets if k[2] in DRAWS]
    train = [k for k in offsets if k[2] < 3]

    def group(lw):
        sub = [k for k in test if k[:2] == lw]
        fit = [k for k in train if k[:2] == lw]
        local = run(build / 'q', offsets, fit, sub, 1)
        n04 = run(build / 'n', offsets, fit, sub, 3)
        print(lw, file=sys.stderr, flush=True)
        return local, n04

    local, n04, shared = {}, {}, {}
    with ThreadPoolExecutor(4) as pool:
        for a, b in pool.map(group, sorted({k[:2] for k in test})):
            local.update(a)
            n04.update(b)
        for w in (768, 4096):
            fit = [k for k in train if k[0] in FIT and k[1] == w]
            shared.update(run(build / 'q', offsets, fit, [k for k in test if k[1] == w], 1))
    for model in (local, shared):
        assert all(row[10] == 0 and row[0] == 48 + sum(row[2:7]) for row in model.values())
    local_cost = {k[:2]: int(row[7]) for k, row in local.items() if row[7]}
    shared_cost = sum(int(row[7]) for row in shared.values())
    assert len(local_cost) == 56 and shared_cost > 0
    data = {k: [int(min(n04[k][4::7])), int(n04[k][25]), int(local[k][0]), int(shared[k][0])] for k in test}

    def summarize(ls, draws):
        x = np.array([data[k] for k in test if k[0] in ls and k[2] in draws]).reshape(-1, 3, 4)
        fees = np.array([0, 0, sum(v for (l, w), v in local_cost.items() if l in ls), shared_cost])
        n = x.shape[0] * 3
        return dict(n=n, sample_bytes=(x.sum((0, 1)) + fees).tolist(),
                    weighted_sample_bpw=((TIERS @ x.mean(0) + fees / n) * 8 / W).tolist(),
                    weighted_bank_bpw=((TIERS @ x.mean(0) + fees / [1, 1, len(ls) * 1024, 28672]) * 8 / W).tolist())

    sets = {'all': layers, 'transfer': sorted(set(layers) - set(FIT)), 'proposed': [30, 8, 14, 25],
            'q02_held': [8, 19, 30], 'q02_experts': [3, 14, 25, 37]}
    out = dict(columns=['n04_min', 'n04_both', 'q04_local', 'q04_frozen'], shared_bytes=shared_cost,
               local_bytes=sum(local_cost.values()), mismatches=0, frozen_train_layers=FIT,
               sets={name: summarize(ls, (6,) if name.startswith('q02') else DRAWS) for name, ls in sets.items()},
               splits={str(d): summarize(layers, (d, d + 1)) for d in (6, 8)},
               layers={l: summarize([l], DRAWS)['weighted_bank_bpw'] for l in layers},
               records_order='layer, width, draw, tier, then byte columns before group table charge',
               records=[list(k) + data[k] for k in test])
    print(json.dumps(out, separators=(',', ':')).replace('],[', '],\n['))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
