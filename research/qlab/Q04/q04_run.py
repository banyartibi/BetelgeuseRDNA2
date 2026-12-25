"""Q04 confirmation run on full projections.
Layers {3,19,37,30}; fit draws {0,1,2}, test draws {6,7} (24 pairs / 48 projections).
Frozen mode: per (layer,width) codec invocation, train lines test=0 then test=1.
Per-record mode: test=2. Matched N04: original codec test=3 (compact) per (layer,width).
Tier weights 51:205:256.
Usage: python q04_run.py <gguf> <fluxroot> <q04exe> <n04exe>  -> results json to stdout"""
import os, sys, json, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "scripts/nemochonk")
import numpy as np
from pathlib import Path
from n04_probe import split
from n04_bank import inventory, routes

LAYERS = (3, 19, 37, 30)
TIER_W = np.array([51, 205, 256]) / 512.0
WEIGHTS = 3145728
SIZE = 1671168

def bpw_of(nbytes):
    return 8.0 * nbytes / WEIGHTS

def run_lines(exe, gguf, lines):
    r = subprocess.run([exe, gguf], input="".join(lines), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} rc={r.returncode} stderr={r.stderr[:2000]} stdout_tail={r.stdout[-500:]}")
    return r.stdout

def main():
    gguf = sys.argv[1]; root = Path(sys.argv[2]); qexe = sys.argv[3]; nexe = sys.argv[4] if len(sys.argv) > 4 else None
    _, stats = routes(root)
    tensors = inventory(gguf)
    # records: dict key -> per record info list aligned [layer,width,tier,draw]
    records = []  # each: layer,width,tier,draw,offset
    for layer in LAYERS:
        ids = split(layer, stats)  # (8,3)
        for width in (768, 4096):
            for tier in range(3):
                for dr in (6, 7):
                    eid = int(ids[dr, tier])
                    records.append(dict(layer=layer, width=width, tier=tier, draw=dr,
                                        offset=tensors[layer, width].data_offset + eid * SIZE))
    W = WEIGHTS
    # ---- Q04 frozen + per-record
    # frozen per group
    qrows = {}  # (layer,width,tier,draw) -> row list
    cerows = {}
    frozen_bytes_total = 0
    for layer in LAYERS:
        ids = split(layer, stats)
        for width in (768, 4096):
            lines = []
            for dr in (0, 1, 2):
                for tier in range(3):
                    eid = int(ids[dr, tier])
                    lines.append(f"{tensors[layer,width].data_offset + eid*SIZE} {width} 0\n")
            test_keys = []
            for dr in (6, 7):
                for tier in range(3):
                    eid = int(ids[dr, tier])
                    off = tensors[layer, width].data_offset + eid * SIZE
                    lines.append(f"{off} {width} 1\n"); test_keys.append((layer, width, tier, dr))
            ce_lines = []
            for dr in (6, 7):
                for tier in range(3):
                    eid = int(ids[dr, tier]); off = tensors[layer, width].data_offset + eid * SIZE
                    ce_lines.append(f"{off} {width} 4\n")
            out = run_lines(qexe, gguf, lines + ce_lines)
            rows = [list(map(float, ln.split())) for ln in out.splitlines() if ln.strip()]
            assert len(rows) == 2 * len(test_keys), (len(rows), len(test_keys), out[:500])
            for k, row in zip(test_keys, rows[:len(test_keys)]):
                qrows[k] = row
                frozen_bytes_total += row[7]
            for k, row in zip(test_keys, rows[len(test_keys):]):
                cerows[k] = row  # [total_ce_bpw, mag_ce_bpw, scale_bits_per_block]
            print(f"q04 frozen layer {layer} w {width} done", file=sys.stderr, flush=True)
    # per-record (single invocation, tables per record)
    prows = {}
    lines = [f"{r['offset']} {r['width']} 2\n" for r in records]
    out = run_lines(qexe, gguf, lines)
    rows = [list(map(float, ln.split())) for ln in out.splitlines() if ln.strip()]
    assert len(rows) == len(records)
    for rcd, row in zip(records, rows):
        prows[(rcd['layer'], rcd['width'], rcd['tier'], rcd['draw'])] = row
    # ---- matched N04 per group
    n04 = {}
    if nexe:
        modes = ("scale", "peak", "channel", "both")
        for layer in LAYERS:
            ids = split(layer, stats)
            for width in (768, 4096):
                lines = []
                for dr in (0, 1, 2):
                    for tier in range(3):
                        eid = int(ids[dr, tier])
                        lines.append(f"{tensors[layer,width].data_offset + eid*SIZE} {width} 0\n")
                test_keys = []
                for dr in (6, 7):
                    for tier in range(3):
                        eid = int(ids[dr, tier])
                        off = tensors[layer, width].data_offset + eid * SIZE
                        lines.append(f"{off} {width} 3\n"); test_keys.append((layer, width, tier, dr))
                out = run_lines(nexe, gguf, lines)
                rows = [list(map(float, ln.split())) for ln in out.splitlines() if ln.strip()]
                assert len(rows) == len(test_keys), (len(rows), len(test_keys))
                for k, row in zip(test_keys, rows):
                    # row: n02_size, miss, then 4 modes x (emp,frozenCE,size+16,meta,pad,enc,dec)
                    n04[k] = dict(n02=row[0], miss=row[1],
                                  modes={modes[i]: row[2+i*7:2+(i+1)*7] for i in range(4)})
                print(f"n04 layer {layer} w {width} done", file=sys.stderr, flush=True)
    # ---- aggregate
    def tier_weighted(vals_by_key):
        # vals: dict key->value (BPW or bytes-derived BPW); mean over draws within tier, then tier weights; also plain mean
        tw = 0.0; plain = []
        for tier in range(3):
            vs = [v for (l, w, t, d), v in vals_by_key.items() if t == tier]
            tw += TIER_W[tier] * float(np.mean(vs)); plain += vs
        return float(tw), float(np.mean(plain))
    def agg_q04(rowsd, extra_bytes_per_key=None):
        # row indices: 0 total(+dir16) 1 unpadded 2 pad 3 embedded 4 channel 5 signs 6 rans 7 frozen_first 8 enc 9 dec 10 mism
        bpw = {k: bpw_of(v[0]) for k, v in rowsd.items()}
        tw, pl = tier_weighted(bpw)
        up = np.mean([bpw_of(v[0]) for k, v in rowsd.items() if k[1] == 768])
        dn = np.mean([bpw_of(v[0]) for k, v in rowsd.items() if k[1] == 4096])
        return dict(tier_weighted_bpw=tw, plain_mean_bpw=pl, up_bpw=float(up), down_bpw=float(dn),
                    total_bytes=int(sum(v[0] for v in rowsd.values())),
                    embedded_bpw=float(np.mean([bpw_of(v[3]) for v in rowsd.values()])),
                    channel_bpw=float(np.mean([bpw_of(v[4]) for v in rowsd.values()])),
                    signs_bpw=1.0, padding_bpw=float(np.mean([bpw_of(v[2]) for v in rowsd.values()])),
                    rans_bpw=float(np.mean([bpw_of(v[6]) for v in rowsd.values()])),
                    header_dir_bpw=float(np.mean([bpw_of(v[0] - v[2] - v[3] - v[4] - v[5] - v[6]) for v in rowsd.values()])),
                    enc_MB_s=float(SIZE / np.mean([v[8] for v in rowsd.values()]) / 1e6),
                    dec_MB_s=float(SIZE / np.mean([v[9] for v in rowsd.values()]) / 1e6),
                    mismatches=int(sum(v[10] for v in rowsd.values())))
    frozen = agg_q04(qrows)
    perrec = agg_q04(prows)
    # sample all-in frozen: include group frozen bytes once over test weights
    test_weights = len(records) * WEIGHTS
    frozen_sample_allin = (frozen['total_bytes'] + frozen_bytes_total) * 8 / test_weights
    # bank-amortised frozen: one model per (layer,width) serving 512 records
    bank_amort = frozen_bytes_total / 8.0  # 8 groups; per group bytes / (512 records * capacities...) -> avg per record = total/8 groups each serving 512
    frozen_bank_bpw = frozen['tier_weighted_bpw'] + (frozen_bytes_total / 8 / 512) * 8 / WEIGHTS
    result = dict(layers=list(LAYERS), pairs=len(records)//2, projections=len(records), test_weights=test_weights,
                  frozen_groups_bytes=int(frozen_bytes_total), frozen_per_group_bytes=int(frozen_bytes_total//8),
                  q04_frozen={**frozen, "sample_allin_bpw": float(frozen_sample_allin), "tier_weighted_plus_bank_amortised_frozen_bpw": float(frozen_bank_bpw)},
                  q04_perrecord=perrec,
                  q04_frozen_ce=dict(tier_weighted_bpw=tier_weighted({k: v[0] for k, v in cerows.items()})[0], plain_mean_bpw=tier_weighted({k: v[0] for k, v in cerows.items()})[1], tier_weighted_mag_bpw=tier_weighted({k: v[1] for k, v in cerows.items()})[0], tier_weighted_scale_bits_per_block=tier_weighted({k: v[2] for k, v in cerows.items()})[0]),
                  per_record_frozen={str(k): v for k, v in sorted(qrows.items())},
                  per_record_perrec={str(k): v for k, v in sorted(prows.items())})
    if nexe:
        modes = ("scale", "peak", "channel", "both")
        nd = {}
        for mode in modes:
            d = {k: bpw_of(v['modes'][mode][2]) for k, v in n04.items()}
            tw, pl = tier_weighted(d)
            nd[mode] = dict(tier_weighted_bpw=tw, plain_mean_bpw=pl,
                            frozen_ce_tier_weighted=tier_weighted({k: v['modes'][mode][1] for k, v in n04.items()})[0])
        best = {k: min(v['modes'][m][2] for m in modes) for k, v in n04.items()}
        twb, plb = tier_weighted({k: bpw_of(v) for k, v in best.items()})
        n02d = {k: bpw_of(v['n02']) for k, v in n04.items()}
        twn, _ = tier_weighted(n02d)
        nd['smallest_per_record'] = dict(tier_weighted_bpw=twb, plain_mean_bpw=plb)
        nd['matched_n02'] = dict(tier_weighted_bpw=twn)
        nd['peak_below6_blocks'] = int(sum(v['miss'] for v in n04.values()))
        nd['modes_used'] = {m: int(sum(1 for v in n04.values() if min(range(4), key=lambda i: v['modes'][modes[i]][2]) == modes.index(m))) for m in modes}
        result['n04_matched'] = nd
        result['per_record_n04'] = {str(k): v for k, v in sorted(n04.items())}
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
