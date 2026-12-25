"""Full-bank scale-conditioned entropy vs observed route frequency. No trace export."""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np

from export_trace import load_nct1
from n02_audit import gguf, cond, h, summary


def inventory(path):
    reader = gguf.GGUFReader(str(path))
    out = {}
    for t in reader.tensors:
        if t.tensor_type.name != 'MXFP4':
            continue
        layer = int(t.name.split('.')[1])
        width = int(t.shape[0])
        if width not in (768, 4096) or list(t.shape) != [width, 3145728 // width, 512] or t.n_bytes != 512 * 98304 * 17:
            raise ValueError(t.name)
        out[layer, width] = t
    if len(out) != 56:
        raise ValueError('expected 28 pairs of MXFP4 tensors')
    return out


def routes(root):
    sources = [('nemochonk-n01/logs/parity2/traces/ov0', 3), ('nemochonk-n02/probe/probe_all', 2)]
    sources.extend(('n03/tr_' + name, 2) for name in ('agentic', 'coding', 'prose', 'reasoning'))
    stats = np.zeros((40, 512, 7))
    tokens = {}
    for name, first in sources:
        meta, rows = load_nct1(root / (name + '.nct1'))
        for req in np.unique(rows['request_id']):
            if req < first:
                continue
            batch = rows[rows['request_id'] == req]
            n = len(batch) // 28
            tokens[name] = tokens.get(name, 0) + n
            for layer in meta['moe_blocks']:
                r = batch[batch['layer'] == layer]
                r = r[np.argsort(r['pos'])]
                if not np.array_equal(r['pos'], np.arange(n)):
                    raise ValueError('incomplete or repeated positions')
                prev = {}
                for i, ids in enumerate(r['ids']):
                    stats[layer, ids, 0] += 1
                    stats[layer, ids, 1] += r['phase'][i] == 0
                    for eid in ids:
                        if eid in prev:
                            stats[layer, eid, 2] += i - prev[eid]
                            stats[layer, eid, 3] += 1
                        prev[eid] = i
                for eid, pos in prev.items():
                    stats[layer, eid, 4] += n - 1 - pos
                    stats[layer, eid, 5] += 1
                stats[layer, :, 6] += np.bincount(r['ids'].ravel(), minlength=512) / n
    return tokens, stats


def groups(s):
    # Break frequency ties by ID. Equal layer weights for each rank stratum.
    order = np.argsort(-s[:, 0], kind='stable')
    return {'hot': order[:51], 'warm': order[51:256], 'cold': order[256:]}


def census(path, root, lib):
    tokens, stats = routes(root)
    lib.mx_hist.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.mx_hist.restype = None
    tensors = inventory(path)
    costs = np.zeros((40, 512, 3))
    layers = sorted({k[0] for k in tensors})
    for (layer, width), t in sorted(tensors.items(), key=lambda item: item[1].data_offset):
        print(t.name, file=sys.stderr, flush=True)
        for eid, a in enumerate(t.data.view(np.uint8).reshape(512, 98304, 17)):
            hist = np.zeros((256, 16), np.uint32)
            lib.mx_hist(a.ctypes.data, hist.ctypes.data)
            e = h(hist.sum(1)) / 32
            costs[layer, eid] += np.array([h(hist.sum(0)), cond(hist), e]) / 2
    bpw = costs[:, :, 1:].sum(2)
    result = {'tokens': tokens, 'tiers': {}, 'pearson': {}, 'mean': costs[layers].mean((0, 1)).tolist()}
    for name in ('hot', 'warm', 'cold'):
        a = np.array([bpw[l, groups(stats[l])[name]] for l in layers])
        f = np.array([stats[l, groups(stats[l])[name], 0] for l in layers])
        result['tiers'][name] = dict(pairs=a.size, mean=a.mean(), spread=summary(a), hits=f.mean(), unseen=int((f == 0).sum()))
    s = stats[layers]
    for name, feature in [('hits', s[..., 0]), ('decode_hits', s[..., 1]), ('request_normalized', s[..., 6]),
                          ('mean_token_gap', s[..., 2] / np.where(s[..., 3], s[..., 3], np.nan)),
                          ('mean_end_age', s[..., 4] / np.where(s[..., 5], s[..., 5], np.nan))]:
        mask = np.isfinite(feature)
        x = feature - np.nanmean(feature, axis=1, keepdims=True)
        y = bpw[layers] - np.nanmean(np.where(mask, bpw[layers], np.nan), axis=1, keepdims=True)
        result['pearson'][name] = dict(n=int(mask.sum()), within_layer=np.corrcoef(x[mask], y[mask])[0, 1])
    return result


if __name__ == '__main__':
    print(json.dumps(census(sys.argv[1], Path(sys.argv[2]), ct.CDLL(sys.argv[3])), indent=2))
