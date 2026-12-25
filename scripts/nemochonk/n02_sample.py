"""Stratified conditional histograms, held-out dictionaries and in-memory codec round trips."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from n02_audit import cond, gguf, h, summary


def analyze(path, exe):
    r = gguf.GGUFReader(str(path))
    bins = defaultdict(lambda: np.zeros(256, np.uint64))
    order2 = np.zeros(4096, np.uint64)
    triples = np.zeros(512, np.uint64)
    dict_hits = defaultdict(int)
    dict_n = defaultdict(int)
    inputs = []
    n = 0
    scale_pairs = np.zeros((256, 256), np.uint64)
    zero_blocks = 0

    def pair(name, a, b):
        bins[name] += np.bincount((a.astype(np.int32)*16 + b).ravel(), minlength=256).astype(np.uint64)

    for t in r.tensors:
        typ = t.tensor_type.name
        if 'mtp' in t.name or 'nextn' in t.name or 'vision' in t.name:
            raise ValueError('not a text-only GGUF')
        if typ != 'MXFP4':
            if typ == 'F32' or t.n_bytes >= 65536:
                inputs.append(f'{typ} {t.data_offset} {min(t.n_bytes, 1048576)}')
            continue
        assert list(t.shape) in ([768, 4096, 512], [4096, 768, 512])
        raw = t.data.view(np.uint8).reshape(512, 98304, 17)
        width = int(t.shape[0])
        blocks = 3072
        samples = []
        payload = []
        for eid in (0, 127, 256, 511):
            inputs.append(f'{typ} {t.data_offset + eid*1671168} 1671168')
            p = raw[eid, :blocks, 1:]
            q = np.concatenate((p & 15, p >> 4), axis=1)
            exp = raw[eid, :blocks, 0].astype(np.int32)
            np.add.at(scale_pairs, (exp[:-1], exp[1:]), 1)
            zero_blocks += int(((q & 7) == 0).all(axis=1).sum())
            samples.append(q)
            payload.append(p.copy())
            n += q.size
            pair('adjacent', q[:, :-1], q[:, 1:])
            pair('packed', q[:, :16], q[:, 16:])
            rows = q.reshape(-1, width)
            pair('row', rows[:-1], rows[1:])
            pair('block', q[:-1], q[1:])
            q3 = q.astype(np.int32)
            index = q3[:, :-2]*256 + q3[:, 1:-1]*16 + q3[:, 2:]
            order2 += np.bincount(index.ravel(), minlength=4096).astype(np.uint64)
            m = q3 & 7
            tri = m[:, :-2]*64 + m[:, 1:-1]*8 + m[:, 2:]
            triples += np.bincount(tri.ravel(), minlength=512).astype(np.uint64)
        for prev, cur in zip(samples, samples[1:]):
            pair('expert', prev, cur)
        for length in (2, 4, 8, 16):
            train, test = [np.concatenate(parts).view(f'V{length}').ravel() for parts in (payload[:2], payload[2:])]
            codes, counts = np.unique(train, return_counts=True)
            for size in (256, 4096):
                key = f'{length}B_top{size}'
                selected = codes[np.argsort(-counts, kind='stable')[:size]]
                dict_hits[key] += int(np.isin(test, selected).sum())
                dict_n[key] += test.size
    result = {'correlation_sample_weights': n, 'conditional': {k: cond(v.reshape(16, 16)) for k, v in bins.items()},
              'order2': cond(order2.reshape(256, 16)), 'mag_triple_per_weight': h(triples)/3,
              'pair_per_weight': h(bins['adjacent'])/2, 'cross_expert_coverage': {k: v/dict_n[k] for k, v in dict_hits.items()}}
    pairs = bins['adjacent'].reshape(16, 16)
    zero = pairs[[0, 8]].sum(axis=0)
    ix = np.arange(16)
    result.update(code_h=h(pairs.sum(axis=0)), zero_blocks=zero_blocks,
                  p_zero_after_zero=float((zero[0]+zero[8])/zero.sum()),
                  sign_after_zero=h(zero.reshape(2, 8).sum(1)),
                  xor_previous=h(pairs[ix[:, None], ix[:, None] ^ ix].sum(axis=0)),
                  scale=h(scale_pairs.sum(axis=0)), scale_given_previous=cond(scale_pairs))
    print('running codec', file=sys.stderr, flush=True)
    res = subprocess.run([exe, path], text=True, input='\n'.join(inputs)+'\n', capture_output=True, check=True)
    totals = defaultdict(list)
    for row in res.stdout.splitlines():
        typ, name, *vals = row.split()
        totals[typ+'.'+name].append([float(x) for x in vals])
    result['codec'] = {}
    for key, entries in totals.items():
        raw, packed, enc, dec = np.array(entries).T
        factor = {'MXFP4': 4.25, 'BF16': 16, 'F32': 32}[key.split('.')[0]]
        result['codec'][key] = dict(count=len(entries), input=int(raw.sum()), packed=int(packed.sum()),
            bpw=factor*packed.sum()/raw.sum(), bpw_spread=summary(factor*packed/raw), encode_GBs=raw.sum()/enc.sum()/1e9,
            decode_GBs=raw.sum()/dec.sum()/1e9, byte_mismatches=0)
    return result


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1]), sys.argv[2]), indent=2))
