#!/usr/bin/env python3
"""Verify the frozen Nano GGUF and optionally compare bounded ranges of the original checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'research/nemochonk'
CANONICAL = '69025ff102c017183f6b3627eff73fc70a0d262df9856b28efe99f96dc13f5ee'
REVISION = '001e8a39c5a0559a4da5683056bcc5547f0a2a18'
SOURCE = f'https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/{REVISION}/'


def manifest(path, tensors):
    historical = json.loads((ROOT / 'precision_manifest.json').read_text())
    expected = {t['gguf_name']: t for t in historical['manifest']}
    if expected.keys() != tensors.keys() or len(tensors) != historical['gguf_tensor_count']:
        raise ValueError('Unexpected tensor inventory')
    lines = ['# offset bytes type ggml_shape sha256 name']
    whole = hashlib.sha256()
    with path.open('rb') as f:
        for name, t in sorted(tensors.items(), key=lambda pair: pair[1].data_offset):
            old = expected[name]
            if (t.tensor_type.name, t.shape.tolist(), t.n_bytes) != (old['gguf_dtype'], old['gguf_shape'], old['gguf_bytes']):
                raise ValueError(name)
            gap = int(t.data_offset) - f.tell()
            if gap < 0 or gap > historical['gguf_data_offset']:
                raise ValueError('Invalid offset')
            whole.update(f.read(gap))
            digest = hashlib.sha256()
            remaining = int(t.n_bytes)
            while remaining:
                block = f.read(min(remaining, 8 << 20))
                if not block:
                    raise EOFError(name)
                whole.update(block)
                digest.update(block)
                remaining -= len(block)
            shape = 'x'.join(map(str, t.shape))
            lines.append(f'{t.data_offset} {t.n_bytes} {t.tensor_type.name} {shape} {digest.hexdigest()} {name}')
        whole.update(f.read(32))
        if f.tell() != historical['gguf_size_bytes'] or f.read(1) or whole.hexdigest() != CANONICAL:
            raise ValueError('Not the canonical Nano file: ' + whole.hexdigest())
    return f'# SHA256 {CANONICAL}\n' + '\n'.join(lines) + '\n'


def official(tensors):
    import requests
    from test_layer_refs import repack_mxfp4_ggml

    session = requests.Session()
    index = session.get(SOURCE + 'consolidated.safetensors.index.json', timeout=30)
    index.raise_for_status()
    files = index.json()['weight_map']
    headers = {}

    def read(name):
        shard = files[name]

        def fetch(offset, size):
            if not 0 < size <= 32 << 20:
                raise ValueError('Oversized sample')
            span = f'{offset}-{offset + size - 1}'
            with session.get(SOURCE + shard, headers={'Range': 'bytes=' + span}, stream=True, timeout=45) as r:
                if r.status_code != 206 or not r.headers['Content-Range'].startswith('bytes ' + span + '/'):
                    raise IOError(f'Range not honored: {name} {r.status_code}')
                data = r.raw.read(size + 1)
                if len(data) != size:
                    raise EOFError(name)
                return data

        if shard not in headers:
            size = int.from_bytes(fetch(0, 8), 'little')
            headers[shard] = (8 + size, json.loads(fetch(8, size)))
        base, meta = headers[shard]
        start, end = meta[name]['data_offsets']
        data = fetch(base + start, end - start)
        print(name, meta[name]['dtype'], len(data), hashlib.sha256(data).hexdigest(), flush=True)
        return data

    def check(name, data, offset=0):
        row = tensors['blk.3.' + name].data.view(np.uint8).ravel()
        if row[offset:offset + len(data)].tobytes() != data:
            raise ValueError(name)

    prefix = 'layers.5.'
    check('ffn_latent_down.weight', read(prefix + 'routed_expert_down_proj.weight'))
    check('exp_probs_b.bias', read(prefix + 'router_biases'))
    gate = np.frombuffer(read(prefix + 'gate.weight'), '<u2')
    check('ffn_gate_inp.weight', (gate.astype('<u4') << 16).tobytes())
    for eid in (0, 511):
        for w, dst, rows, cols in [('w1', 'up', 4096, 768), ('w2', 'down', 768, 4096)]:
            name = f'{prefix}experts.{eid}.{w}.'
            raw = repack_mxfp4_ggml(read(name + 'weight'), read(name + 'weight_scale'), rows, cols)
            check(f'ffn_{dst}_exps.weight', raw, eid * len(raw))
    print('Official sample matches', REVISION)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gguf', type=Path)
    parser.add_argument('--create', action='store_true', help='Only create a missing manifest, never replace it')
    parser.add_argument('--official', action='store_true', help='Also compare official block 3 samples online')
    args = parser.parse_args()
    tensors = {t.name: t for t in gguf.GGUFReader(args.gguf).tensors}
    result = manifest(args.gguf, tensors)
    target = ROOT / 'N09.sha256'
    if args.create:
        with target.open('x') as out:
            out.write(result)
    if target.read_text() != result:
        raise ValueError('Tensor digest mismatch')
    print(len(tensors), CANONICAL, flush=True)
    if args.official:
        official(tensors)
