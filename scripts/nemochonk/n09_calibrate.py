#!/usr/bin/env python3
"""Small CPU-only Nano FFN calibration. No model export or full-model gradients."""

import argparse
import hashlib
import sys
from pathlib import Path
import time
import zlib

import numpy as np
import torch as t


def transform(x, r):
    return (x.reshape(-1, 32) @ r).reshape_as(x)


def norm_error(y, target):
    return (y - target).square().sum() / target.square().sum()


def peak(a):
    return a.abs().amax(1, keepdim=True).clamp_min(1e-12)


def hard_scale(v):
    return v.bfloat16().float() / 127


def entropy_pack(raw):
    # Byte rANS, 12-bit probabilities. Include the frequency table and final state in the measurement.
    counts = np.bincount(np.frombuffer(raw, 'u1'), minlength=256)
    mass = counts * (4096 - np.count_nonzero(counts)) / len(raw)
    freq = (counts > 0) + mass.astype(int)
    freq[np.argsort(mass.astype(int) - mass)[:4096 - freq.sum()]] += 1
    freq = freq.tolist()
    start = (np.cumsum(freq) - freq).tolist()
    data = bytearray()
    state = 1 << 23
    for v in reversed(raw):
        f = freq[v]
        while state >= f << 19:
            data.append(state & 255)
            state >>= 8
        state = (state // f << 12) + state % f + start[v]
    encoded = np.array(freq, '<u2').tobytes() + state.to_bytes(4, 'little') + data
    freq = np.frombuffer(encoded[:512], '<u2').tolist()
    state = int.from_bytes(encoded[512:516], 'little')
    start = (np.cumsum(freq) - freq).tolist()
    lookup = np.repeat(np.arange(256), freq).tolist()
    pos = len(encoded)
    out = bytearray()
    for _ in raw:
        residue = state & 4095
        v = lookup[residue]
        out.append(v)
        state = (state >> 12) * freq[v] + residue - start[v]
        while state < 1 << 23:
            pos -= 1
            state = (state << 8) + encoded[pos]
    if pos != 516 or state != 1 << 23 or out != raw:
        raise ValueError('Invalid rANS round trip')
    return encoded


def pack(q, scales):
    # Serialize the same 32-bit, little-endian BF16 peak delta stream as the runtime, including its guard word.
    vals = (127 * scales).bfloat16().view(t.int16).numpy().astype(np.uint32)
    base = int(vals.min()) - 1
    bits = max(1, (int(vals.max()) - base).bit_length())
    shifts = np.arange(bits, dtype=np.uint32)
    data = np.packbits(((vals - base).reshape(-1, 1) >> shifts) & 1, bitorder='little').tobytes()
    packed = data + bytes((-len(data)) % 4 + 4)
    check = np.unpackbits(np.frombuffer(packed, 'u1'), bitorder='little')[:vals.size * bits]
    assert np.array_equal(base + (check.reshape(-1, bits).astype('u4') << shifts).sum(1), vals.ravel())
    raw = q.to(t.int8).numpy().tobytes()
    entropy = entropy_pack(raw)
    return tuple(8 * size / len(raw) for size in (len(raw) + len(packed), len(entropy) + len(packed), len(zlib.compress(raw + packed, 3))))


def feedback(x, w, s):
    # Block-diagonal damped GPTQ within each group of 32.
    a = x.reshape(len(x), -1, 32).transpose(0, 1)
    h = a.transpose(1, 2) @ a
    h += 0.01 * h.diagonal(dim1=1, dim2=2).mean() * t.eye(32)
    u = t.linalg.cholesky(t.linalg.inv(h), upper=True)
    v = w.reshape(len(w), -1, 32).clone()
    q = t.empty_like(v)
    s = s.reshape(len(w), -1)
    for i in range(32):
        q[:, :, i] = (v[:, :, i] / s).round().clamp(-127, 127)
        diff = (v[:, :, i] - s * q[:, :, i]) / u[:, i, i]
        v[:, :, i:] -= diff.unsqueeze(-1) * u[:, i, i:]
    return q.reshape(-1, 32)


def fit(x, y, w, mode, steps):
    rotate = mode in ('rotation', 'joint', 'rate')
    discrete = mode in ('gumbel', 'learned', 'joint', 'rate')
    r = t.eye(32, requires_grad=rotate)
    gain = t.zeros(w.numel() // 32, 1, requires_grad=True)
    offsets = t.zeros(w.numel() // 32, 32, requires_grad=discrete)
    opt = t.optim.Adam([{'params': [gain], 'lr': 0.0005}, {'params': [offsets], 'lr': 0.09}])
    for step in range(steps + 1):
        opt.zero_grad()
        a = transform(w, r).reshape(-1, 32)
        p = peak(a).detach() * gain.exp()
        s = p / 127 + (hard_scale(p) - p / 127).detach()
        z = (a / s).clamp(-127, 127)
        if discrete:
            # Binary Concrete is a two-logit Gumbel-Softmax. Only adjacent levels are candidates.
            floor = z.detach().floor().clamp(-127, 126)
            logits = t.logit((z - floor).clamp(1e-5, 1 - 1e-5)) + offsets
            if step < steps and mode != 'learned':
                logits = logits + t.logit(t.rand_like(z).clamp(1e-6, 1 - 1e-6))
            prob = t.sigmoid(logits / (1.5 * 0.1 ** (step / steps)))
            q = floor + prob + ((prob >= 0.5).float() - prob).detach()
        else:
            q = z + (z.round() - z).detach()
        if step == steps:
            return q.detach().round(), s.detach(), r.detach()
        pred = transform(x, r) @ (q * s).reshape_as(w).T
        loss = norm_error(pred, y)
        if mode == 'rate':
            loss = loss + 2e-5 * t.log2(1 + q.abs()).mean()
        loss.backward()
        opt.step()
        if rotate:
            with t.no_grad():
                g = r.grad
                tangent = g - r @ ((r.T @ g + g.T @ r) / 2)
                nxt, upper = t.linalg.qr(r - 0.002 * tangent / tangent.norm().clamp_min(1e-12))
                r.copy_(nxt * upper.diagonal().sign())
                r.grad = None


def run(args):
    t.set_num_threads(2)
    t.manual_seed(9)
    x = t.from_numpy(np.fromfile(args.directory / 'up_input', '<f4').reshape(-1, 3072))
    y = t.from_numpy(np.fromfile(args.directory / 'ffn_up-0', '<f4').reshape(-1, 12288))
    if len(x) != len(y) or len(x) <= args.start + 256:
        raise ValueError('Need matching native activation pairs with held-out rows')
    x, y = x[args.start:], y[args.start:]
    manifest = Path(__file__).resolve().parents[2] / 'research/nemochonk/N09.sha256'
    offset, size, dtype, shape, digest, _ = next(line.split() for line in manifest.read_text().splitlines() if line.endswith(' blk.0.ffn_up.weight'))
    if (dtype, shape) != ('BF16', '3072x12288'):
        raise ValueError('Unexpected FFN shape')
    with args.model.open('rb') as f:
        f.seek(int(offset))
        if hashlib.sha256(f.read(int(size))).hexdigest() != digest:
            raise ValueError('Not the canonical FFN')
        f.seek(int(offset))
        rows = 12288 if args.tile else 128
        w = t.from_numpy(np.fromfile(f, '<u2', 3072 * rows).reshape(rows, -1)).view(t.bfloat16).float()
    if args.tile:
        def quantize(values):
            scale = peak(values) / 127
            q = (values / scale).round().clamp(-127, 127).to(t.int8)
            sys.stdout.buffer.write(q.numpy().tobytes())
            return q * scale

        b = quantize(w)
        a = quantize(x[-32:])
        print('row A8W8 NMSE', norm_error(a @ b.T, y[-32:]).item(), file=sys.stderr)
        return
    y = y[:, :128]
    split = 197
    print('train', split, 'holdout', len(x) - split, 'native vs fp32', norm_error(x[split:] @ w.T, y[split:]).item())
    print('mode trainNMSE testNMSE int8xNMSE pulsarBPW ansBPW zlibBPW fitSeconds')
    for mode in ('channel', 'g32', 'aware', 'gptq', 'learned', 'gumbel', 'hadamard', 'rotation', 'joint', 'rate', 'wide', 'centroids'):
        start = time.monotonic()
        t.manual_seed(9)
        r = t.eye(32)
        if mode == 'hadamard':
            r = t.ones(1, 1)
            while len(r) < 32:
                r = t.kron(r, t.tensor([[1., 1.], [1., -1.]])) / 2**0.5
        if mode in ('learned', 'rotation', 'gumbel', 'joint', 'rate'):
            q, s, r = fit(x[:split], y[:split], w, mode, args.steps)
        else:
            a = transform(w, r).reshape(-1, 3072 if mode in ('channel', 'wide') else 32)
            s = hard_scale(peak(a) * (2 if mode == 'wide' else 1))
            q = (a / s).round().clamp(-127, 127)
            if mode == 'centroids':
                # Shared Lloyd centers are signed bytes. The entropy table also identifies the occupied codes.
                z = a / s
                levels = t.linspace(-127, 127, 64).round()
                for _ in range(10):
                    ids = t.bucketize(z, (levels[1:] + levels[:-1]) / 2).flatten()
                    sums = t.zeros_like(levels).scatter_add_(0, ids, z.flatten())
                    counts = t.bincount(ids, minlength=len(levels))
                    levels = t.where(counts > 0, (sums / counts).round(), levels)
                q = levels[t.bucketize(z, (levels[1:] + levels[:-1]) / 2)]
            if mode == 'gptq':
                q = feedback(x[:split], w, s)
            if mode == 'aware':
                h = x[:split].square().mean(0).reshape(-1, 32).repeat(len(w), 1)
                for _ in range(4):
                    s = hard_scale(127 * (a * q * h).sum(1, True) / (q.square() * h).sum(1, True).clamp_min(1e-12))
                    q = (a / s).round().clamp(-127, 127)
        elapsed = time.monotonic() - start
        assert t.allclose(transform(x.double(), r.double()) @ transform(w.double(), r.double()).T, x.double() @ w.double().T, atol=3e-5, rtol=1e-5)
        b = transform(x, r)
        wy = (q * s).reshape_as(w)
        pred = b @ wy.T
        # The inherited DP4A path uses the activation peak for each group, not a global BF16 reconstruction.
        a = b.reshape(-1, 32)
        sx = peak(a) / 127
        joint = ((a / sx).round() * sx).reshape_as(b) @ wy.T
        print(mode, *(f'{v:.7g}' for v in (norm_error(pred[:split], y[:split]), norm_error(pred[split:], y[split:]),
              norm_error(joint[split:], y[split:]), *pack(q, s), elapsed)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--steps', type=int, default=48)
    parser.add_argument('--tile', action='store_true', help='Stream the integer FFN tile fixture to stdout')
    args = parser.parse_args()
    if args.steps <= 0 or args.start < 0:
        parser.error('Need positive steps and a nonnegative start')
    run(args)
