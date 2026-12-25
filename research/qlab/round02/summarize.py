"""Reconcile sample bytes, matched gains and projections from the aggregate logs."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
W = 3145728
WT = np.array([51, 205, 256]) / 512
BASE = json.loads((HERE.parents[1] / 'nemochonk/n04/compact-sweep.json').read_text())['estimated_bpw']


def read(name):
    return json.loads((HERE / (name + '.json')).read_text())


def summarize(runs):
    a = np.concatenate([np.asarray(d['records']) for d in runs])
    assert all(d['table_bytes'] == runs[0]['table_bytes'] and not d['mismatches'] for d in runs)
    assert len(np.unique(a[:, :4], axis=0)) == len(a)
    tab = runs[0]['table_bytes']
    extra = np.array([0, tab, tab, 0])
    sample = extra + a[:, 4:8].sum(0).astype(int)
    n = len(a)
    by_tier = np.stack([a[a[:, 3] == t, 4:8].mean(0) for t in range(3)])
    sample_weighted = (WT @ by_tier + extra / n) * 8 / W
    bank = (by_tier + extra / 28672) * 8 / W
    bpw = WT @ bank
    draws = sorted(set(a[:, 2]))
    paired = a[np.lexsort((a[:, 1], a[:, 2], a[:, 3], a[:, 0]))]
    gains = (paired[:, 4] - paired[:, 6]).reshape(28, 3, len(draws), 2).mean(3) * 8 / W
    # Layer x tier stratification, clusters are pairs, never individual symbols.
    se = np.sqrt((gains.var(2, ddof=1) * WT**2).sum() / len(draws)) / 28
    return dict(n=n, sample_bytes=sample.tolist(), plain_bpw=(sample * 8 / (n * W)).tolist(),
                weighted_sample_bpw=sample_weighted.tolist(), weighted_bank_bpw=bpw.tolist(),
                bank_GiB=bpw[2] * 10.5, matched_gain_se=se, anchored_GiB=(BASE + bpw[2] - bpw[0]) * 10.5,
                tier_bank_bpw=bank.tolist(), ratio=4.25 / sample_weighted[2],
                relative_to_n04=1 - sample_weighted[2] / sample_weighted[0],
                raw_MB_s=(1671168 / a[:, 8:10].mean(0) / 1e6).tolist(), ms_pair=(a[:, 8:10].mean(0) * 2000).tolist())


if __name__ == '__main__':
    local = read('rate')
    shared = [read('rate_shared'), read('rate_held')]
    ablation = {}
    for name in ['ablate1', 'ablate3', 'gram', 'rate', 'null']:
        a = np.array(read(name)['records'])
        a = a[a[:, 2] == 6]
        ablation[name] = (WT @ np.stack([a[a[:, 3] == t, 6:8].mean(0) for t in range(3)]) * 8 / W + [8 * local['table_bytes'] / (W * len(a)), 0]).tolist()
    blind = read('blind')
    b = np.array(blind['records'])
    gain = (b[:, 2] - b[:, 4]).reshape(28, 8) * 4 / W
    test = dict(n=len(b), record_wins=int((gain > 0).sum()), matched_gain_se=np.sqrt(gain.var(1, ddof=1).sum()/8) / 28,
                anchored_GiB=(BASE - gain.mean() + 8 * blind['shared_bytes'] / (28672 * W)) * 10.5)
    print(json.dumps(dict(columns=['N04 minimum', 'Q04', 'combined', 'sign component'], local=summarize([local]),
                          shared=summarize(shared), blind=test, draw6_combined_and_sign=ablation), indent=2))
