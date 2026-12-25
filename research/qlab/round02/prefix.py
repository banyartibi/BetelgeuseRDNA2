"""Length-limited Pulsar screen: signed pairs vs magnitude triples, not encoded bytes."""
import json
import numpy as np
from records import GGUF, HERE, TIERS, W, records
from transfer import FIT


def lengths(hist, limit):
    # Binary package-merge. Each package stores its constituent leaves.
    n = len(hist)
    leaves = sorted((int(v) + 1, (i,)) for i, v in enumerate(hist))
    items = leaves
    for _ in range(1, limit):
        pairs = [(a + b, i + j) for (a, i), (b, j) in zip(items[::2], items[1::2])]
        items = sorted(leaves + pairs)[:2 * n - 2]
    lens = np.bincount([i for value, seq in items for i in seq])
    assert len(lens) == n and lens.min() > 0 and lens.max() <= limit and sum(1 << (limit - lens)) == 1 << limit
    return lens


def symbols(f, offset):
    f.seek(offset)
    raw = np.frombuffer(f.read(W // 32 * 17), dtype=np.uint8).reshape(-1, 17)
    e, pair = raw[:, 0], raw[:, 1:]
    m = np.concatenate((pair & 7, (pair >> 4) & 7), axis=1).astype(np.int16)
    triple = m[:, :30:3] + 8 * m[:, 1:30:3] + 64 * m[:, 2:30:3]
    return e, np.clip(e.astype(np.int16) - 118, 0, 5), pair, triple


def main():
    off = records()
    match = {tuple(r[:4]): r[4] for r in json.loads((HERE / 'transfer.json').read_text())['records']}
    rows = []
    with GGUF.open('rb') as f:
        for w in (768, 4096):
            h = [np.zeros((6, n), dtype=np.int64) for n in (256, 512)]
            eh = np.zeros(256, dtype=np.int64)
            for l in FIT:
                for t in range(3):
                    e, scale, pair, triple = symbols(f, off[l, w, 0, t])
                    eh += np.bincount(e, minlength=256)
                    for hist, s in zip(h, (pair, triple)):
                        hist += np.bincount((scale[:, None] * hist.shape[1] + s).ravel(), minlength=hist.size).reshape(hist.shape)
            pl, tl = [np.stack([lengths(row, limit) for row in hist]) for hist, limit in zip(h, (11, 12))]
            el = lengths(eh, 12)
            for key, offset in off.items():
                if key[1] != w or key[2] != 8:
                    continue
                e, scale, pair, triple = symbols(f, offset)
                scale_bits = el[e].reshape(96, 1024).sum(1)
                vals = []
                for lens, idx, extra in [(pl, pair, 0), (tl, triple, 32 + 6)]:
                    tile_bits = lens[scale[:, None], idx].reshape(96, -1).sum(1) + scale_bits + 1024 * extra
                    payload = int(((tile_bits + 127) // 128 * 16).sum())
                    vals.append(16 + (32 + 96 * 4 + payload + 127) // 128 * 128)
                rows.append([*key, match[key], *vals])
    fees = np.array([0, 2 * (256 + 6 * 256), 2 * (256 + 6 * 512)])
    result = dict(columns=['N04', 'pair11', 'triple12'], code_lengths_bytes=fees.tolist())
    for split in ('all', 'held'):
        group = np.array([r for r in rows if split == 'all' or r[0] not in FIT])
        rate = TIERS @ np.stack([group[group[:, 3] == t, 4:].mean(0) for t in range(3)])
        result[split] = dict(projections=len(group), weighted_sample_bpw=((rate + fees / len(group)) * 8 / W).tolist())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
