#!/usr/bin/env python3
"""Screen exact representations using the local GGUF and NNS1. No weights are exported."""

import argparse
from pathlib import Path

import numpy as np


def blocks(data):
    words = data.reshape(-1, 17)
    codes = words[:, 1:]
    values = np.concatenate((codes & 15, codes >> 4), axis=1)
    return words[:, 0], values


def context(data, reference):
    up, down = data
    us, u = blocks(up)
    ds, d = blocks(down)
    _, ref = blocks(reference[1])
    mag = d & 7
    scales = np.clip(ds.astype('i4') - 118, 0, 5)[:, None]
    # The channel class must be sent. The up projections are already available to a paired decoder.
    col = np.digitize(mag.reshape(768, 4096).mean(0), [.25, 1.60, 2.45, 2.75, 3, 3.25, 3.55])
    channel = np.tile(col.astype('i4'), 768).reshape(mag.shape)
    energy = np.digitize(us.reshape(4096, 24).mean(1), [118.25, 118.75, 119.25])
    partner = np.tile(energy.astype('i4'), 768).reshape(mag.shape)
    aligned = u.reshape(4096, 768).T.copy().reshape(mag.shape)
    prev = np.maximum.accumulate(mag, axis=1)
    prev[:, 1:] = prev[:, :-1].copy()
    prev[:, 0] = 0
    peak = np.where(prev >= 6, prev - 2, np.digitize(np.arange(32), [16, 27, 31])).astype('i4')
    base = (scales * 8 + channel) * 6 + peak
    yield 'scale', scales, mag, 6, 8
    yield 'base', base, mag, 288, 8
    yield 'up-energy', base * 4 + partner, mag, 1152, 8
    yield 'up-magnitude', base * 4 + (aligned & 7) // 2, mag, 1152, 8
    yield 'ref-magnitude', base * 4 + (ref & 7) // 2, mag, 1152, 8
    yield 'sign', (mag.astype('i4') * 8 + (aligned & 7)) * 4 + (aligned >> 3) * 2 + (ref >> 3), d >> 3, 256, 2


def experts(path):
    train = {}
    test = {}
    repeated = 0
    count = 0
    # Separate experts and separate layers. The first expert of each layer is a paid reference.
    with path.open('rb') as f:
        if f.read(4) != b'NNS1':
            raise ValueError('Expected NNS1')
        for layer in [0, 2, 6, 10, 16, 24, 1, 3, 7, 11, 17, 25]:
            f.seek(4096 + layer * 512 * 3342336)
            data = np.fromfile(f, 'u1', count=4 * 3342336).reshape(4, 2, 98304, 17)
            for expert in data[1:]:
                for label, ctx, target, groups, size in context(expert, data[0]):
                    index = ctx * size + target
                    hist = np.bincount(index.ravel(), minlength=groups * size).reshape(groups, size)
                    dest = train if layer % 2 == 0 else test
                    dest[label] = dest.get(label, 0) + hist
                repeated += np.all(expert == data[0], axis=2).sum()
                count += expert.shape[0] * expert.shape[1]
                residual = expert ^ data[0]
                if not np.array_equal(residual ^ data[0], expert):
                    raise ValueError('Residual mismatch')
    print('aligned identical 17-byte records', repeated, '/', count)
    for name, hist in train.items():
        p = (hist + .5) / (hist.sum(axis=1, keepdims=True) + .5 * hist.shape[1])
        bits = -(test[name] * np.log2(p)).sum() / test[name].sum()
        print(name, 'held-out bits/symbol', round(bits, 6), 'uint32 count table bytes', hist.size * 4)


def dense(path):
    from gguf import GGUFReader

    total = raw = packed = low = nonzero = 0
    # Twelve radix-6 digits fit in one uint32. Digit 5 selects a literal exponent.
    powers = 6 ** np.arange(12, dtype=np.uint32)
    for t in GGUFReader(str(path)).tensors:
        if t.tensor_type.name == 'F32':
            words = t.data.view('<u4').reshape(-1)
            missing = (words & 65535) != 0
            n = np.count_nonzero(missing)
            nonzero += n
            low += words.size
            decoded = words & np.uint32(0xffff0000)
            decoded[np.unpackbits(np.packbits(missing), count=words.size).astype(bool)] |= words[missing] & 65535
            if not np.array_equal(decoded, words):
                raise ValueError(t.name)
        elif t.tensor_type.name == 'BF16' and len(t.shape) == 2 and t.name != 'token_embd.weight':
            words = t.data.view('<u2').reshape(-1)
            # Sample whole 3072-weight tiles, bounded even for the vocabulary matrix.
            size = min(64, words.size // 3072)
            if not size:
                continue
            offsets = np.linspace(0, words.size // 3072 - 1, size, dtype=int) * 3072
            sample = words[offsets[:, None] + np.arange(3072)]
            exp = ((sample >> 7) & 255).astype('i4')
            base = int(np.argmax(np.convolve(np.bincount(exp.ravel(), minlength=256), np.ones(5), 'valid')))
            literal = (exp < base) | (exp >= base + 5)
            digits = np.where(literal, 5, exp - base).reshape(-1, 12).astype('u4')
            codes = (digits * powers).sum(axis=1, dtype='u4')
            back = ((codes[:, None] // powers) % 6).reshape(sample.shape)
            recovered = back + int(base)
            recovered[back == 5] = exp[literal]
            rebuilt = (sample & 0x807f) | (recovered << 7)
            if not np.array_equal(sample, rebuilt):
                raise ValueError(t.name)
            # One 32-bit escape offset per tile, one 128-byte descriptor and 128-byte aligned literals.
            total += sample.size
            raw += sample.nbytes
            packed += 128 + sample.size + codes.nbytes + size * 4 + (literal.sum() + 127) // 128 * 128
    print('BF16 sample', total, 'words', raw, 'bytes', packed, 'radix6 bytes', round(packed * 8 / total, 5), 'BPW')
    print('F32', low, 'words', nonzero, 'exceptions, high16 + bitmap + low16 payload bytes', low * 2 + (low + 7) // 8 + nonzero * 2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nss', type=Path, default=Path.home() / 'bench/n10c/nemochonk_experts.nss')
    parser.add_argument('--gguf', type=Path, default=Path.home() / 'Models/NemoChonk-Nano-95B-A7B.gguf')
    args = parser.parse_args()
    experts(args.nss)
    dense(args.gguf)
