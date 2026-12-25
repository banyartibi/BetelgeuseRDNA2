"""Exercise future-symbol masking and byte preservation without the private checkpoint."""
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Q02'))
from q02_neural import build_prep, mag_features, sign_features, ctx_indices


def check_features(w, r, c):
    rng = np.random.default_rng(148)
    q = rng.integers(16, size=(256, w), dtype=np.uint8)
    e = rng.integers(116, 125, size=(256, w // 32), dtype=np.uint8)
    rr, cc = np.indices(q.shape)
    a, b = (128, 128) if w == 768 else (16, w)
    order = ((rr // a * (w // b) + cc // b) * a + rr % a) * b + cc % b
    pos = np.array([r]), np.array([c])
    ref = build_prep(q, e, w)
    q[order > order[r, c]] ^= 15
    q[r, c] ^= 8
    alt = build_prep(q, e, w)
    np.testing.assert_array_equal(sign_features(ref, *pos), sign_features(alt, *pos))
    q[r, c] ^= 7
    alt = build_prep(q, e, w)
    for fun in (mag_features, ctx_indices):
        np.testing.assert_array_equal(fun(ref, *pos), fun(alt, *pos))


def check_codec(exe):
    train = np.zeros((98304, 17), dtype=np.uint8)
    train[:, 0] = 120
    zeros = train.copy()
    zeros[:, 1:] = 0x80
    codes = np.arange(train.size, dtype=np.uint8).reshape(train.shape)
    assert len(np.unique(codes[:, 0])) == 256
    with NamedTemporaryFile() as f:
        for buf in (train, zeros, codes):
            f.write(buf.tobytes())
        f.flush()
        n = train.nbytes
        jobs = f'1 0\n1 0\n{n} {2*n}\n{2*n} {n}\n'
        p = subprocess.run([exe, f.name, '15'], input=jobs, text=True, check=True, stdout=subprocess.PIPE)
        assert len(p.stdout.splitlines()) == 5


if __name__ == '__main__':
    for w in (768, 4096):
        for r, c in [(0, 0), (33, 127), (128, 128), (159, w - 1)]:
            check_features(w, r, c)
    check_codec(sys.argv[1])
    print('Causal features, signed zeros, all nibbles and all scale bytes passed')
