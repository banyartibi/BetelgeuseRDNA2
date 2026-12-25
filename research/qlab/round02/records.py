"""Full native records. Only regenerating the aggregate split needs NCT1 inputs."""
from pathlib import Path
import json
import os
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'scripts/nemochonk'))
from n04_bank import inventory, routes, groups

GGUF = Path(os.getenv('NEMO_GGUF', Path.home() / 'Models/NemoChonk-Nano-95B-A7B.gguf'))
SPLIT = HERE / 'split.json'
W = 3145728
SIZE = 1671168
TIERS = np.array([51, 205, 256]) / 512


def records():
    tensors = inventory(GGUF)
    ids = json.loads(SPLIT.read_text())
    return {(layer, w, d, tier): int(t.data_offset + eid * SIZE)
            for (layer, w), t in sorted(tensors.items())
            for d, row in enumerate(ids[str(layer)]) for tier, eid in enumerate(row)}


def matrix(f, offset, w):
    f.seek(offset)
    raw = np.frombuffer(f.read(SIZE), dtype=np.uint8).reshape(-1, 17)
    p = raw[:, 1:]
    q = np.concatenate((p & 15, p >> 4), axis=1).reshape(-1, w)
    return q, raw[:, 0].reshape(-1, w // 32)


if __name__ == '__main__':
    _, stats = routes(Path.home() / 'fluxaeros-data')
    ids = {}
    for layer in sorted({l for l, w in inventory(GGUF)}):
        rng = np.random.default_rng(400 + layer)
        ids[layer] = np.stack([rng.permutation(g)[:10] for g in groups(stats[layer]).values()], axis=1).tolist()
    SPLIT.write_text('{\n' + ',\n'.join(f'  "{k}": {json.dumps(v)}' for k, v in ids.items()) + '\n}\n')
