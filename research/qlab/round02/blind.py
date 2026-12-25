"""Fresh uniform expert sample outside draws 0 through 9. No tier lookup or tuning."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
from records import GGUF, SIZE, SPLIT, W, records
from transfer import run


def main(build):
    base = records()
    ids = json.loads(SPLIT.read_text())
    layers = sorted({k[0] for k in base})

    def group(layer):
        rng = np.random.default_rng(2026122200 + layer)
        exclude = np.array(ids[str(layer)]).ravel()
        sample = rng.choice(np.setdiff1d(np.arange(512), exclude), size=8, replace=False)
        lines, n04, test = [], {}, {}
        for w in (768, 4096):
            fit = [k for k in base if k[0] == layer and k[1] == w and k[2] < 3]
            lines.append('9 ' + ' '.join(str(base[k]) for k in fit))
            start = base[layer, w, 0, 0] - int(exclude[0]) * SIZE
            new = {(int(e), w): start + int(e) * SIZE for e in sample}
            test.update(new)
            n04.update(run(build / 'n', {**base, **new}, fit, list(new), 3))
        for e in sample:
            lines.append(f'{test[e, 768]} {test[e, 4096]}')
        proc = subprocess.run([build / 'gram', GGUF, '15'], input='\n'.join(lines) + '\n',
                              text=True, check=True, stdout=subprocess.PIPE)
        fees, *rows = proc.stdout.splitlines()
        pairs = []
        assert len(rows) == 2 * len(sample)
        for i, e in enumerate(sample):
            pair = np.zeros(6)
            for j, w in enumerate((768, 4096)):
                old, size, sign, enc, dec, *_ = map(float, rows[2*i + j].split())
                pair += [min(n04[e, w][4::7]), old, size, sign, enc, dec]
            pairs.append([layer, int(e), *map(int, pair[:4]), *pair[4:]])
        print('blind', layer, file=sys.stderr, flush=True)
        return sum(map(int, fees.split())), pairs

    with ThreadPoolExecutor(5) as pool:
        fees, groups = zip(*pool.map(group, layers))
    rows = [p for group in groups for p in group]
    x = np.array(rows)
    sizes = x[:, 2:5].sum(0).astype(int) + [0, sum(fees), sum(fees)]
    out = dict(pairs=len(rows), mismatches=0, shared_bytes=sum(fees), bytes=sizes.tolist(),
               bpw=(8 * sizes / (2 * W * len(rows))).tolist(),
               sign_bpw=x[:, 5].mean() * 8 / (2 * W), ms_pair=(x[:, 6:].mean(0) * 1000).tolist(),
               row_order='layer,eid,n04_B,q04_B,rate_B,sign_B,enc_s,dec_s', records=rows)
    print(json.dumps(out, separators=(',', ':')).replace('],[', '],\n['))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
