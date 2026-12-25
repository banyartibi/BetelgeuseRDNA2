"""Diagnose long-range sign structure on draw 3. All results are cross-entropies."""
import json
import numpy as np
from records import GGUF, records, matrix


def vectors(f, off, w):
    q, e = matrix(f, off, w)
    scale = np.exp2(e.astype('f') - 120).repeat(32, axis=1)
    mag = np.array([0.25, 1, 2, 3, 4, 6, 8, 12], 'f')[q & 7] * scale
    if w == 4096:
        mag, q = mag.T.copy(), q.T.copy()
    return (1 - 2 * (q >> 3).astype('f')) * mag / np.sqrt((mag * mag).mean(1, keepdims=True))


def ce(y, pred):
    return float(np.logaddexp(0, -2 * y * pred).mean(dtype='d') / np.log(2))


def screen(x, prior, other):
    scores = {}
    b = np.zeros_like(x)
    g = np.zeros_like(x)
    cross = np.zeros_like(x)
    for r in range(512, 4096, 512):
        z = x[:r]
        y = x[r:r + 512]
        b[r:r + 512] = z.sum(0) / (r + 512)
        a = z.T @ z
        g[r:r + 512] = y @ np.triu(a, 1) / (r + 6144)
        if other is not None:
            cross[r:r + 512] = other[r:r + 512] @ (other[:r].T @ z) / (r + 6144)
    for label, p in [('mean', b), ('gram', g), ('gram_mean', g + b), ('cross', cross),
                     ('combined', g + b + cross), ('shared', x @ np.triu(prior, 1))]:
        scores[label] = ce(x, p)
    return scores


def main():
    a = records()
    with GGUF.open('rb') as f:
        for l in (3, 5, 8, 14, 19, 25, 30, 37):
            prior = {}
            for w in (768, 4096):
                z = vectors(f, a[l, w, 0, 0], w)
                prior[w] = (z.T @ z) / 10240
            for t in (0, 2):
                up = None
                for w in (768, 4096):
                    x = vectors(f, a[l, w, 3, t], w)
                    print(json.dumps(dict(layer=l, width=w, tier=t, ce=screen(x, prior[w], up))), flush=True)
                    up = x


if __name__ == '__main__':
    main()
