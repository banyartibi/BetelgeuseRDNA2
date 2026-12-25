"""Run the paired predictor and check every raw Q04 control against the matched transfer run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from records import GGUF, HERE, SIZE, TIERS, W, records
from transfer import FIT


def main():
    p = argparse.ArgumentParser()
    p.add_argument('exe', type=Path)
    p.add_argument('--mode', type=int, choices=[1, 3, 7, 15, 23], default=7)
    p.add_argument('--draws', nargs='+', type=int, default=[6, 7, 8, 9])
    p.add_argument('--shared', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    offsets = records()
    matched = json.loads((HERE / 'transfer.json').read_text())
    control = {tuple(r[:4]): r[4:] for r in matched['records']}
    layers = sorted({k[0] for k in offsets})
    widths = (768, 4096)
    index = 3 if args.shared else 2

    def run(layer):
        fit = FIT if args.shared else [layer]
        lines = []
        for w in widths:
            train = [str(offsets[l, w, d, t]) for l in fit for d in range(3) for t in range(3)]
            lines.append(' '.join([str(len(train)), *train]))
        keys = []
        for d in args.draws:
            for t in range(3):
                keys.extend((layer, w, d, t) for w in widths)
                lines.append(' '.join(str(offsets[k]) for k in keys[-2:]))
        proc = subprocess.run([args.exe, GGUF, str(args.mode)], input='\n'.join(lines) + '\n',
                              text=True, check=True, stdout=subprocess.PIPE)
        fees, *rows = proc.stdout.splitlines()
        out = []
        for key, row in zip(keys, rows, strict=True):
            old, n, sign, enc, dec, *beta = row.split()
            ref = control[key]
            if int(old) != ref[index]:
                raise ValueError((key, old, ref))
            out.append([*key, ref[0], int(old), int(n), int(sign), float(enc), float(dec), *map(int, beta)])
        print('checked layer', layer, file=sys.stderr, flush=True)
        return sum(map(int, fees.split())), out

    with ThreadPoolExecutor(args.workers) as pool:
        results = dict(zip(layers, pool.map(run, layers), strict=True))
    rows = [r for cost, batch in results.values() for r in batch]
    x = np.array(rows)
    fees = {l: results[l][0] for l in layers}
    fee = next(iter(fees.values())) if args.shared else sum(fees.values())
    assert fee == matched['shared_bytes' if args.shared else 'local_bytes']

    def summarize(ls, draws):
        a = x[np.isin(x[:, 0], ls) & np.isin(x[:, 2], draws)]
        n = len(a)
        tables = fee if args.shared else sum(fees[l] for l in ls)
        totals = np.array([0, tables, tables])
        means = np.stack([a[a[:, 3] == t, 4:8].mean(0) for t in range(3)])
        weighted = TIERS @ means * 8 / W
        bank = weighted[:3] + totals * 8 / (W * 1024 * (28 if args.shared else len(ls)))
        sample = weighted[:3] + totals * 8 / (W * n)
        actual = a[:, 4:7].sum(0).astype(int) + totals
        return dict(n=n, sample_bytes=actual.tolist(), plain_bpw=(actual * 8 / (W * n)).tolist(),
                    weighted_sample_bpw=sample.tolist(), weighted_bank_bpw=bank.tolist(),
                    weighted_sign_bpw=weighted[3], records_beating_q04=int((a[:, 6] < a[:, 5]).sum()),
                    records_beating_n04=int((a[:, 6] < a[:, 4]).sum()),
                    raw_MB_s=(SIZE / a[:, 8:10].mean(0) / 1.e6).tolist(),
                    ms_pair=(a[:, 8:10].mean(0) * 2000).tolist())

    held = sorted(set(layers) - set(FIT))
    fresh = sorted(set(held) - {5, 8, 14, 25, 30})
    out = dict(mode=args.mode, shared=args.shared, table_bytes=fee, mismatches=0, draws=args.draws,
               columns=['N04 minimum', 'Q04', 'Gram'], workers=args.workers,
               all=summarize(layers, args.draws), transfer=summarize(held, args.draws),
               outside_screen=summarize(fresh, args.draws), outside_screen_layers=fresh,
               splits={start: summarize(layers, sorted(set(args.draws) & {start, start + 1}))
                       for start in (6, 8) if set(args.draws) & {start, start + 1}},
               layer_bpw={l: summarize([l], args.draws)['weighted_bank_bpw'] for l in layers},
               row_order='layer,width,draw,tier,n04_B,q04_B,gram_B,sign_B,enc_s,dec_s,bias,self,cross', records=rows)
    print(json.dumps(out, separators=(',', ':')).replace('],[', '],\n['))


if __name__ == '__main__':
    main()
