"""Q03 common: sample tranche, streaming unpack, channel statistics.

Decode order / geometry (GGUF stored matrices, unpack = [ne1 rows x ne0 cols]):
  UP   width=768 : [4096 intermediate rows x 768 latent cols], 24 scale blocks/row
  DOWN width=4096: [768 latent rows x 4096 intermediate cols], 128 scale blocks/row
Latent axis (768): UP cols <-> DOWN rows (same latent index l).
Intermediate axis (4096): UP rows <-> DOWN cols (same intermediate index k).
Assignment wording uses [in x out] orientation; above is the stored unpack orientation.
"""
import json
from pathlib import Path

import numpy as np

GGUF = Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"
ROOT = Path.home() / "fluxaeros-data"
DATA = Path.home() / "fluxaeros-data/qlab/Q03"
PROJ_BYTES = 1671168  # 98304 blocks * 17
E2M1 = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.float64)
PRIMARY = (14, 25, 37)
GEN = (3, 8)
TIER_NAMES = ("hot", "warm", "cold")
TIER_W = np.array([51, 205, 256], dtype=np.float64) / 512.0


def get_split_ids():
    cache = DATA / "split_ids.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return {int(k): np.array(v) for k, v in d.items()}
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/nemochonk"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "gguf-py"))
    from n04_bank import routes
    from n04_probe import split

    _, stats = routes(ROOT)
    out = {}
    for layer in PRIMARY + GEN:
        out[layer] = split(layer, stats).tolist()
    DATA.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return {k: np.array(v) for k, v in out.items() if isinstance(k, int)} or \
        {int(k): np.array(v) for k, v in out.items()}


def pair_list(ids):
    """51 pairs: primary train draws0-2 (27), confirm draws6-7 (18), gen layers draw3 (6)."""
    pairs = []
    for layer in PRIMARY:
        for draw in (0, 1, 2):
            for tier in range(3):
                pairs.append(dict(layer=layer, tier=tier, tier_name=TIER_NAMES[tier],
                                  draw=draw, eid=int(ids[layer][draw][tier]), role="train"))
        for draw in (6, 7):
            for tier in range(3):
                pairs.append(dict(layer=layer, tier=tier, tier_name=TIER_NAMES[tier],
                                  draw=draw, eid=int(ids[layer][draw][tier]), role="confirm"))
    for layer in GEN:
        for tier in range(3):
            pairs.append(dict(layer=layer, tier=tier, tier_name=TIER_NAMES[tier],
                              draw=3, eid=int(ids[layer][3][tier]), role="gen"))
    return pairs


def inventory_offsets():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/nemochonk"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "gguf-py"))
    from n04_bank import inventory

    tensors = inventory(GGUF)
    return {(layer, width): int(t.data_offset) for (layer, width), t in tensors.items()}


def read_proj(f, offset, width, eid):
    """Return (q codes [rows x cols] uint8, exp scales [rows x nblocks] uint8)."""
    rows = 3145728 // width
    nblocks = width // 32
    f.seek(offset + eid * PROJ_BYTES)
    raw = f.read(PROJ_BYTES)
    if len(raw) != PROJ_BYTES:
        raise IOError("short read")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nblocks, 17)
    exp = arr[..., 0].copy()
    p = arr[..., 1:]
    q = np.concatenate((p & 15, p >> 4), axis=-1).reshape(rows, width)
    return q, exp


def channel_stats(q, exp):
    """Per-row and per-col stats for a [rows x cols] code matrix with block scales."""
    rows, cols = q.shape
    mag = (q & 7)
    sign = (q >> 3)
    magb = mag.reshape(rows, -1, 32)
    sf2 = (2.0 ** (exp.astype(np.float64) - 118.0)) ** 2  # [rows, nblocks]
    valsq = (E2M1[magb] ** 2) * sf2[:, :, None]
    rms_row = np.sqrt(valsq.sum(axis=(1, 2)) / cols)
    rms_col = np.sqrt(valsq.sum(axis=0).reshape(-1) / rows)
    exp_rep = np.repeat(exp, 32, axis=1)
    return dict(
        row_meanmag=mag.mean(axis=1).astype(np.float32),
        col_meanmag=mag.mean(axis=0).astype(np.float32),
        row_rmslog=np.log2(np.maximum(rms_row, 1e-300)).astype(np.float32),
        col_rmslog=np.log2(np.maximum(rms_col, 1e-300)).astype(np.float32),
        row_meanexp=exp.mean(axis=1).astype(np.float32),
        col_meanexp=exp_rep.mean(axis=0).astype(np.float32),
        row_signrate=sign.mean(axis=1).astype(np.float32),
        col_signrate=sign.mean(axis=0).astype(np.float32),
        row_frac7=(mag == 7).mean(axis=1).astype(np.float32),
        col_frac7=(mag == 7).mean(axis=0).astype(np.float32),
        row_frac0=(mag == 0).mean(axis=1).astype(np.float32),
        col_frac0=(mag == 0).mean(axis=0).astype(np.float32),
    )
