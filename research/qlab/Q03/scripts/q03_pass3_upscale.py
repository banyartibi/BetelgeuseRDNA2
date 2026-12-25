"""Q03 pass 3: UP scale CE (global / prev<118 contexts), primary-train frozen tables."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from q03_common import DATA, GGUF, PRIMARY, get_split_ids, inventory_offsets, pair_list, read_proj


def hist_ce(ht, htr):
    p = htr.astype(np.float64) + 0.5
    p /= p.sum(axis=1, keepdims=True)
    m = ht > 0
    return float(-(ht[m] * np.log2(p[m])).sum() / ht.sum())


def emp_ce(h):
    tot = h.sum()
    m = h > 0
    rs = np.broadcast_to(h.sum(axis=1, keepdims=True), h.shape)
    return float(-(h[m] * np.log2(h[m] / rs[m])).sum() / tot)


def main():
    t0 = time.time()
    pairs = pair_list(get_split_ids())
    offsets = inventory_offsets()
    train_g = {m: np.zeros((k, 256), dtype=np.int64) for m, k in
               (("global", 1), ("prev", 2))}
    train_L = {str(L): {m: np.zeros((k, 256), dtype=np.int64) for m, k in
                        (("global", 1), ("prev", 2))} for L in PRIMARY}
    out = []
    pairs = [p for p in pairs if p["role"] == "train"] + [p for p in pairs if p["role"] != "train"]
    with open(GGUF, "rb") as f:
        for pr in pairs:
            _, eu = read_proj(f, offsets[pr["layer"], 768], 768, pr["eid"])
            e = eu.ravel().astype(np.int32)
            prev = np.zeros(len(e), dtype=np.int32)
            prev[1:] = (e[:-1] < 118).astype(np.int32)
            h = {"global": np.bincount(e, minlength=256).reshape(1, 256).astype(np.int64),
                 "prev": np.bincount(prev * 256 + e, minlength=512).reshape(2, 256).astype(np.int64)}
            if pr["role"] == "train":
                for m in h:
                    train_g[m] += h[m]
                    train_L[str(pr["layer"])][m] += h[m]
                continue
            rec = dict(layer=pr["layer"], tier=pr["tier"], tier_name=pr["tier_name"],
                       draw=pr["draw"], eid=pr["eid"], role=pr["role"], up_scale={})
            for m in h:
                entry = dict(ce_global=hist_ce(h[m], train_g[m]), empirical=emp_ce(h[m]))
                if pr["role"] == "confirm":
                    th = sum(train_L[str(L)][m] for L in PRIMARY if L != pr["layer"])
                    entry["ce_holdlayer"] = hist_ce(h[m], th)
                rec["up_scale"][m] = entry
            out.append(rec)
    res = dict(per_pair=out, wall_s=time.time() - t0)
    (DATA / "pass3_upscale.json").write_text(json.dumps(res, indent=2))
    print("wall", time.time() - t0, "n", len(out))


if __name__ == "__main__":
    main()
