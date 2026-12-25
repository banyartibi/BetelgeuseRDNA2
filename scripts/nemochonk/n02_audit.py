"""Read-only text GGUF sweep. Run after building n02-hist.so (see N02.md)."""
import ctypes as ct
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from audit_checkpoint_manifest import SafetensorsReader, gguf


def h(counts):
    p = counts[counts > 0].astype(float)
    p /= p.sum()
    return float(-p @ np.log2(p))


def cond(counts):
    return h(counts) - h(counts.sum(axis=-1))


def summary(a):
    return dict(zip(('min', 'p05', 'median', 'p95', 'max'), np.percentile(a, (0, 5, 50, 95, 100)).tolist()))


def prefix(counts):
    import heapq
    heap = counts[counts > 0].tolist()
    heapq.heapify(heap)
    bits = 0
    while len(heap) > 1:
        v = heapq.heappop(heap) + heapq.heappop(heap)
        bits += v
        heapq.heappush(heap, v)
    return bits / float(counts.sum())


def source_sizes(path):
    src = SafetensorsReader(path)
    sizes, params = Counter(), Counter()
    for name in src.tensor_to_shard:
        if name.startswith(('mtp_', 'vision_encoder.', 'patch_merger.', 'pre_mm_projector_norm.', 'vision_language_adapter.')):
            continue
        dtype, shape, a, b = src.meta(name)
        if '.experts.' in name:
            kind = 'scales' if name.endswith('_scale') else 'nibbles'
        else:
            kind = 'aux' if name.endswith('.qscale_weight') else dtype
        sizes[kind] += b - a
        params[kind] += math.prod(shape) * (2 if kind == 'nibbles' else 1)
    src.close()
    return {'bytes': sizes, 'elements': params}


def dense(hist, prev, bits):
    e = hist.sum(axis=(0, 2))
    m = hist.sum(axis=(0, 1))
    return {'n': int(hist.sum()), 'sign': h(hist.sum(axis=(1, 2))), 'exp': h(e), 'exp_prefix': prefix(e),
            'exp_given_prev': cond(prev), 'mantissa_high7': h(m), 'mantissa_high7_given_exp': cond(hist.sum(axis=0)),
            'top16_entropy': h(hist), 'exp_split_estimate': bits - 8 + h(e)}


def run(path, lib):
    lib.mx_hist.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.bf_hist.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    lib.mx_hist.restype = lib.bf_hist.restype = None
    r = gguf.GGUFReader(str(path))
    manifest = json.loads((Path(__file__).resolve().parents[2] / 'research/nemochonk/precision_manifest.json').read_text())
    expected = {t['gguf_name']: (t['gguf_dtype'], t['gguf_bytes'], t['gguf_shape']) for t in manifest['manifest']}
    if {t.name: (t.tensor_type.name, t.n_bytes, t.shape.tolist()) for t in r.tensors} != expected or len(r.tensors) != len(expected):
        raise ValueError('expected N01 text-only inventory')
    result = {'source': source_sizes(path.with_suffix('')), 'file_bytes': path.stat().st_size}
    sizes, ne = Counter(), Counter()
    names = []
    mx = np.zeros((56, 512, 256, 16), np.uint32)
    bf = np.zeros((2, 256, 128), np.uint64)
    prev = np.zeros((256, 256), np.uint64)
    f32 = []
    bf_tensor_h = 0
    dense_bytes = Counter()
    dense_counts = Counter()
    for t in sorted(r.tensors, key=lambda t: t.data_offset):
        typ = t.tensor_type.name
        sizes[typ] += t.n_bytes
        ne[typ] += t.n_elements
        if typ == 'MXFP4':
            assert t.n_bytes == 512*98304*17 and t.data.flags.c_contiguous
            bins = mx[len(names)]
            names.append(t.name)
            for i, x in enumerate(bins):
                lib.mx_hist(t.data.ctypes.data + i*98304*17, x.ctypes.data)
            print(t.name, file=sys.stderr, flush=True)
        elif typ == 'BF16':
            hist = np.zeros_like(bf)
            lib.bf_hist(t.data.ctypes.data, t.n_elements, hist.ctypes.data, prev.ctypes.data)
            exponents = hist.sum(axis=(0, 2))
            bf_tensor_h += t.n_elements * h(exponents)
            n = t.n_elements
            if n % 256:
                raise ValueError('expected a whole number of 256-value tiles')
            escaped = n - int(np.convolve(exponents, np.ones(7, dtype=np.uint64), 'valid').max())
            size = 128 + n + 3*n//8 + 4*n//256 + (escaped+127)//128*128
            kind = t.name if t.name in ('output.weight', 'token_embd.weight') else 'body'
            dense_bytes[kind] += size
            dense_counts[kind] += escaped
            bf += hist
        else:
            f32.append(t.data.view(np.uint32).ravel().copy())
    result.update(tensor_bytes=sizes, elements=ne, non_tensor_bytes=path.stat().st_size - sum(sizes.values()))
    result['BF16'] = dense(bf, prev, 16)
    result['BF16']['window_layout_bytes'] = dense_bytes
    result['BF16']['escaped'] = dense_counts
    result['BF16']['exp_given_tensor'] = bf_tensor_h / ne['BF16']
    f = np.concatenate(f32)
    e = (f >> 23) & 255
    m = f & 0x7fffff
    result['F32'] = dense(np.bincount(f >> 16, minlength=65536).reshape(2, 256, 128),
                          np.bincount(e[1:] + 256*e[:-1], minlength=65536).reshape(256, 256), 32)
    result['F32']['mantissa'] = h(np.unique(m, return_counts=True)[1])
    result['F32']['mantissa_given_exp'] = h(np.unique(f & 0x7fffffff, return_counts=True)[1]) - h(np.bincount(e))
    result['F32']['low16_zero'] = float(((f & 65535) == 0).mean())
    by_proj = mx.sum(axis=1)
    joint = by_proj.sum(axis=0)
    q, scales = joint.sum(axis=0), joint.sum(axis=1) // 32
    assert int(q.sum()) == ne['MXFP4'] == 32*int(scales.sum())
    layers = {}
    by_layer = {}
    for name, hist, count in zip(names, by_proj, mx.sum(axis=2)):
        layer = name.split('.')[1]
        by_layer[layer] = by_layer.get(layer, 0) + count
        layers[name] = [h(hist.sum(axis=0)), h(hist.sum(axis=1)), cond(hist)]
    per_layer = {i: h(x.sum(axis=0)) for i, x in by_layer.items()}
    mag = q.reshape(2, 8).sum(axis=0)
    ix = np.arange(16)
    occupied = mx.any(axis=-1)
    ranges = 255 - occupied.argmax(axis=-1) - occupied[:, :, ::-1].argmax(axis=-1)
    widths = np.where(ranges < 4, 2, np.where(ranges < 16, 4, 8))
    result['hot'] = {'scale_width_counts': {str(i): int((widths == i).sum()) for i in (2, 4, 8)},
                     'layout_bytes_including_index': int((98304*16 + 98304*widths//8 + 128 + 16).sum())}
    result['MXFP4'] = dict(symbols=q.tolist(), scales={i: int(c) for i, c in enumerate(scales) if c},
        code=h(q), sign=h(q.reshape(2, 8).sum(axis=1)), magnitude=h(mag), scale=h(scales), code_given_scale=cond(joint),
        conditioned_bpw=cond(joint)+h(scales)/32, per_projection_conditioned_bpw=float(np.mean([x[2]+x[1]/32 for x in layers.values()])),
        planes=[h(np.array([q[ix >> i & 1 == b].sum() for b in range(2)])) for i in range(4)],
        huffman=prefix(q), triple_mag_plus_sign=1+prefix(np.einsum('i,j,k->ijk', *(3*[mag.astype(float)/mag.sum()])).ravel())/3,
        layer=per_layer, expert=summary([h(x) for v in by_layer.values() for x in v]), projections=layers)
    return result


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1]), ct.CDLL(sys.argv[2])), indent=2))
