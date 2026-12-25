"""Replay one N02 request. Never export token, expert or prompt data."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from export_trace import load_nct1


def select(values, eligible, cap, floor):
    # Give each routed layer a small floor. A global pool allocates the rest.
    v = np.where(eligible, values, -np.inf).reshape(28, 512)
    local = np.argpartition(-v, floor-1, axis=1)[:, :floor]
    ids = local + 512*np.arange(28)[:, None]
    v.flat[ids] = np.where(eligible[ids], np.inf, -np.inf)
    keep = np.zeros_like(eligible)
    keep[np.argpartition(-v.ravel(), cap-1)[:cap]] = True
    return keep & eligible


def simulate(ids, scores, alpha, prompt, seeded, costs):
    n = 28*512
    strength, last = np.zeros(n), np.full(n, -10000)
    hot, warm = np.zeros(n, bool), np.zeros(n, bool)
    counts = np.zeros(6)
    by_layer = np.zeros((28, 2))
    seed = [0, 0]
    for t, (keys, prob) in enumerate(zip(ids, scores)):
        if t >= prompt:
            # Only the pre-demand state may supply hits.
            hits = hot[keys].sum()
            wh = warm[keys].sum()
            counts[:3] += (hits, wh, 280-hits-wh)
            by_layer[:, 0] += hot[keys].reshape(28, 10).sum(axis=1)
            by_layer[:, 1] += (~(hot|warm)[keys]).reshape(28, 10).sum(axis=1)
        gap = t-last[keys]
        strength *= 2**(-1/32)
        strength[keys] += 0.8 + 0.2*prob + 0.5/(1 + gap/8)
        last[keys] = t
        if t < prompt-1 or (t == prompt-1 and not seeded):
            continue
        demand = strength*alpha/(1 + (t-last)/32)
        candidates = hot | warm
        candidates[keys] = True
        if t == prompt-1:
            candidates = last >= 0
        # No speculative loads: promote only the current exact demands or prefill seeds.
        admit = hot.copy()
        admit[keys] = True
        if t == prompt-1:
            admit = candidates
        new_hot = select(demand*(1+0.20*hot), admit, 1400, 10)
        new_warm = select(demand*(1+0.10*warm), candidates & ~new_hot, 3000, 16)
        if t >= prompt:
            counts[3:] += ((new_hot & ~hot).sum(), (hot & new_warm).sum(), (new_warm & ~(hot|warm)).sum())
        else:
            seed = [int(new_hot.sum()), int(new_warm.sum())]
        hot, warm = new_hot, new_warm
    steps = len(ids)-prompt
    counts /= steps
    hits, wh, cold, promos, demotes, new_warm = counts
    result = {'prefill_seed': seed, 'hot_hits_warm_hits_cold_misses_promote_demote_newwarm': counts.tolist(),
              'final_hot_range': [int(f(hot.reshape(28, 512).sum(1))) for f in (min, max)],
              'per_layer_hot_cold': (by_layer/steps).tolist()}
    for name, (h, w, c, dense) in costs.items():
        # Optimistic fused GPU conversion: cold->warm copies only for admitted misses; hot->warm returns via PCIe.
        ssd = cold*c
        h2d = wh*w + ssd
        d2h = (demotes + new_warm)*w
        ram = ssd + h2d + d2h
        gpu = dense + 280*h + 2*h2d + (280-hits)*h + demotes*h + 2*d2h
        result[name] = {'MB_per_token': dict(ssd=ssd, h2d=h2d, d2h=d2h, ram=ram, gpu=gpu),
                        'ms_at_roof': dict(ssd=ssd/1.676, h2d=h2d/23.46, ram=ram/19.27, gpu=gpu/366),
                        'ideal_overlap_tps': 1000/max(ssd/1.676, h2d/23.46, ram/19.27, gpu/366)}
    return result


def run(trace, exe, results):
    meta, a = load_nct1(trace)
    # The 2-token server initialization request is not part of the probe.
    a = a[a['request_id'] == a['request_id'].max()]
    layers = np.array(meta['moe_blocks'])
    assert len(layers) == 28 and (a['layer'].reshape(-1, 28) == layers).all()
    assert np.array_equal(a['pos'], np.repeat(np.arange(len(a)//28), 28))
    assert (a['ids'] < 512).all() and (np.diff(np.sort(a['ids'], axis=1), axis=1) != 0).all()
    assert (a['flags'] & 1).all() and np.isfinite(a['scores']).all()
    tok = (a['ids'].reshape(-1, 28, 10) + 512*np.arange(28)[None, :, None]).reshape(-1, 280)
    scores = a['scores'].reshape(-1, 280)
    pp = int((a['phase'] == 1).sum()//28)
    assert pp == 2145 and (a['phase'][:pp*28] == 1).all() and (a['phase'][pp*28:] == 0).all()
    decode = a[pp*28:]
    feed = ''.join(' '.join(str(v) for v in (r['layer'], *r['ids']))+'\n' for r in decode)
    replay = subprocess.run([exe], input=(feed+'-1\n')*4, capture_output=True, text=True, check=True)
    baseline = {}
    for line in replay.stdout.splitlines():
        cap, hits, misses = map(int, line.split())
        assert hits + misses == len(decode)*10
        baseline[cap] = dict(hits=hits, misses=misses, upload_MB_per_token=misses*3.342336/(len(decode)//28))
    samples = json.loads((results/'samples.json').read_text())['codec']
    bank = json.loads((results/'bank.json').read_text())
    h = bank['hot']['layout_bytes_including_index']/14336/1e6
    w = samples['MXFP4.warm']['bpw']*3.342336/4.25
    c = samples['MXFP4.cold']['bpw']*3.342336/4.25
    window = bank['BF16']['window_layout_bytes']
    dense = (window['body'] + window['output.weight'] + bank['tensor_bytes']['F32'])/1e6
    costs = {'rans': (h, w, c, dense), 'native_ssd': (h, w, 3.342336, dense)}
    alpha = np.repeat([1.12 if i in (3, 7, 12, 17, 22, 27, 32, 36) else 1 for i in layers], 512)
    seeds = np.unique(tok[:pp])
    selected = np.unique(tok[pp:])
    out = dict(prompt=pp, decode=len(tok)-pp, unique_prompt=len(seeds), unique_decode=len(selected),
               unseen_in_prompt=len(np.setdiff1d(selected, seeds)), class_lru=baseline,
               prefill_chunk_union=[len(np.unique(s)) for s in np.split(tok[:pp], [97, 2141])],
               MB_hot_warm_cold_dense=costs['rans'])
    for seeded in (False, True):
        out['seeded' if seeded else 'empty'] = simulate(tok, scores, alpha, pp, seeded, costs)
    return out


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])), indent=2))
