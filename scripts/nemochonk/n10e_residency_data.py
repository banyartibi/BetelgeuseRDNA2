#!/usr/bin/env python3
"""P5: Build causal future-reuse residency dataset from NCT1 routing traces.

Preserves per-token routing sequences, expert reuse distances, simulated live
GPU/host LRU residency state, workload/domain/split metadata, and topic-transition
flags. Generates causal future-reuse binary labels and exact forward reuse
distances at horizons [4, 8, 16, 32, 64, 128, 256] tokens for Astra's subsequent
predictive residency research.

No production residency policy is modified here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from export_trace import load_nct1

HORIZONS = (4, 8, 16, 32, 64, 128, 256)
INF_DIST = 65535


def build_residency_labels_for_session(
    ids: np.ndarray,       # [T, L, K] int32/uint16
    scores: np.ndarray,    # [T, L, K] float32/float16
    gpu_cap: int = 1725,
    host_cap: int = 3662,
    decay: float = 0.95,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, np.ndarray]:
    """Compute causal features, LRU residency state, and future-reuse labels for one session."""
    T, L, K = ids.shape
    residency = np.zeros((T, L, K), dtype=np.uint8)     # 0=SSD miss, 1=host hit, 2=GPU hit
    past_gap = np.full((T, L, K), INF_DIST, dtype=np.uint16)
    past_freq = np.zeros((T, L, K), dtype=np.uint16)
    dec_freq = np.zeros((T, L, K), dtype=np.float16)
    fwd_dist = np.full((T, L, K), INF_DIST, dtype=np.uint16)

    # Forward pass: exact causal LRU state + backward reuse stats
    gpu: OrderedDict[tuple[int, int], int] = OrderedDict()
    host: OrderedDict[tuple[int, int], int] = OrderedDict()
    last_seen: dict[tuple[int, int], int] = {}
    freq_map: dict[tuple[int, int], int] = {}
    dfreq_map: dict[tuple[int, int], float] = {}
    dfreq_time: dict[tuple[int, int], int] = {}

    for t in range(T):
        for l in range(L):
            row = ids[t, l]
            for r in range(K):
                e = int(row[r])
                key = (l, e)
                if key in gpu:
                    residency[t, l, r] = 2
                elif key in host:
                    residency[t, l, r] = 1
                else:
                    residency[t, l, r] = 0

                if key in last_seen:
                    gap = t - last_seen[key]
                    past_gap[t, l, r] = min(gap, INF_DIST - 1)
                    f_prev = freq_map[key]
                    past_freq[t, l, r] = min(f_prev, 65535)
                    df = dfreq_map[key] * (decay ** (t - dfreq_time[key]))
                    dec_freq[t, l, r] = np.float16(df)
                    dfreq_map[key] = df + 1.0
                else:
                    dec_freq[t, l, r] = np.float16(0.0)
                    dfreq_map[key] = 1.0
                dfreq_time[key] = t
                last_seen[key] = t
                freq_map[key] = freq_map.get(key, 0) + 1

            # Update LRU after recording lookup residency at (t, l)
            for r in range(K):
                key = (l, int(row[r]))
                if key in gpu:
                    gpu.move_to_end(key)
                else:
                    if key in host:
                        del host[key]
                    gpu[key] = 1
                    if len(gpu) > gpu_cap:
                        evk, _ = gpu.popitem(last=False)
                        host[evk] = 1
                        if len(host) > host_cap:
                            host.popitem(last=False)

    # Backward pass: exact forward reuse distance (in decode tokens)
    next_seen: dict[tuple[int, int], int] = {}
    for t in range(T - 1, -1, -1):
        for l in range(L):
            row = ids[t, l]
            for r in range(K):
                key = (l, int(row[r]))
                if key in next_seen:
                    d = next_seen[key] - t
                    fwd_dist[t, l, r] = min(d, INF_DIST - 1)
                next_seen[key] = t

    # Packed binary future-reuse labels bitmask: bit h_i = 1 iff 0 < fwd_dist <= horizons[h_i]
    # Also note censor mask: valid_horizon[t, h_i] = (t + horizons[h_i] < T)
    reuse_bits = np.zeros((T, L, K), dtype=np.uint8)
    for hi, h in enumerate(horizons):
        reuse_bits |= ((fwd_dist <= h).astype(np.uint8) << hi)

    valid_h = np.zeros((T, len(horizons)), dtype=bool)
    for hi, h in enumerate(horizons):
        if T > h:
            valid_h[: T - h, hi] = True

    return {
        "ids": ids.astype(np.uint16),
        "scores": scores.astype(np.float16),
        "residency": residency,
        "past_gap": past_gap,
        "past_freq": past_freq,
        "dec_freq": dec_freq,
        "fwd_dist": fwd_dist,
        "reuse_bits": reuse_bits,
        "valid_h": valid_h,
    }


def extract_sessions_from_nct1(nct1_path: Path, manifest_path: Path | None = None):
    """Parse NCT1 decode records into contiguous per-session arrays."""
    meta, arr = load_nct1(nct1_path)
    dec = arr[arr["phase"] == 0]
    moe_blocks = [int(b) for b in meta["moe_blocks"]]
    blk_to_m = {b: i for i, b in enumerate(moe_blocks)}
    L = len(moe_blocks)
    K = int(meta["topk"])
    has_scores = "scores" in dec.dtype.names

    by_req: dict[int, dict[int, tuple[int, np.ndarray, np.ndarray]]] = {}
    for rec in dec:
        rid = int(rec["request_id"])
        pos = int(rec["pos"])
        m = blk_to_m.get(int(rec["layer"]))
        if m is None:
            continue
        rm = by_req.setdefault(rid, {})
        if pos not in rm:
            rm[pos] = (
                int(rec["token_id"]),
                np.full((L, K), -1, dtype=np.int32),
                np.zeros((L, K), dtype=np.float32),
            )
        rm[pos][1][m] = rec["ids"].astype(np.int32)
        if has_scores:
            rm[pos][2][m] = rec["scores"].astype(np.float32)

    sess_meta_by_req = {}
    if manifest_path and manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        slist = man.get("sessions", [])
        uniq_rids = sorted(by_req.keys())
        if len(uniq_rids) == len(slist):
            for rid, s in zip(uniq_rids, slist):
                sess_meta_by_req[rid] = s
        else:
            for s in slist:
                sess_meta_by_req[int(s["request_id"])] = s

    out = []
    for rid in sorted(by_req.keys()):
        pos_map = by_req[rid]
        positions = sorted(p for p, (_, ids_p, _) in pos_map.items() if (ids_p >= 0).all())
        if not positions:
            continue
        tok_ids = np.array([pos_map[p][0] for p in positions], dtype=np.int32)
        ids = np.stack([pos_map[p][1] for p in positions], axis=0)
        sc = np.stack([pos_map[p][2] for p in positions], axis=0)
        sm = sess_meta_by_req.get(rid, {})
        out.append({
            "request_id": rid,
            "name": sm.get("name", f"req_{rid}"),
            "split": sm.get("split", "unknown"),
            "domain": sm.get("domain", "unknown"),
            "transition_hint": bool(sm.get("transition_hint", False)),
            "degenerate": bool(sm.get("degenerate", False)),
            "positions": np.array(positions, dtype=np.int32),
            "token_ids": tok_ids,
            "ids": ids,
            "scores": sc,
        })
    return meta, out


def build_dataset_residency(
    sources: list[tuple[str, Path, Path]],  # (source_tag, nct1_path, manifest_path)
    out_path: Path,
    gpu_cap: int = 1725,
    host_cap: int = 3662,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict:
    """Build combined compressed .npz residency training dataset from one or more NCT1 sources."""
    chunks: dict[str, list[np.ndarray]] = {
        k: [] for k in (
            "ids", "scores", "residency", "past_gap", "past_freq", "dec_freq",
            "fwd_dist", "reuse_bits", "valid_h", "positions", "token_ids",
            "session_idx", "tok_in_session", "is_transition_window",
        )
    }
    session_table = []
    seen_session_keys = set()
    summary_rates = {str(h): {"hits": 0, "total": 0} for h in horizons}
    res_counts = [0, 0, 0]

    for src_tag, nct_p, man_p in sources:
        if not nct_p.exists():
            continue
        _, sessions = extract_sessions_from_nct1(nct_p, man_p)
        for s in sessions:
            skey = (src_tag, s["name"], s["request_id"])
            if skey in seen_session_keys:
                continue
            seen_session_keys.add(skey)
            if s["degenerate"]:
                continue
            sidx = len(session_table)
            lbl = build_residency_labels_for_session(
                s["ids"], s["scores"], gpu_cap=gpu_cap, host_cap=host_cap, horizons=horizons
            )
            T = s["ids"].shape[0]
            # Mark first 32 tokens of transition sessions (or first 16 after mid-prompt pivot)
            tw = np.zeros(T, dtype=np.uint8)
            if s["transition_hint"]:
                tw[: min(32, T)] = 1
                mid = T // 2
                tw[mid : min(mid + 16, T)] = 1
            else:
                tw[: min(16, T)] = 1  # session start transition window

            for k in ("ids", "scores", "residency", "past_gap", "past_freq", "dec_freq",
                      "fwd_dist", "reuse_bits", "valid_h"):
                chunks[k].append(lbl[k])
            chunks["positions"].append(s["positions"])
            chunks["token_ids"].append(s["token_ids"])
            chunks["session_idx"].append(np.full(T, sidx, dtype=np.int32))
            chunks["tok_in_session"].append(np.arange(T, dtype=np.int32))
            chunks["is_transition_window"].append(tw)

            res_vals, cnts = np.unique(lbl["residency"], return_counts=True)
            for rv, c in zip(res_vals.tolist(), cnts.tolist()):
                res_counts[rv] += c
            for hi, h in enumerate(horizons):
                vh = lbl["valid_h"][:, hi]
                if vh.any():
                    bits = (lbl["reuse_bits"][vh, :, :] >> hi) & 1
                    summary_rates[str(h)]["hits"] += int(bits.sum())
                    summary_rates[str(h)]["total"] += int(bits.size)

            session_table.append({
                "session_idx": sidx,
                "source": src_tag,
                "name": s["name"],
                "split": s["split"],
                "domain": s["domain"],
                "transition_hint": s["transition_hint"],
                "n_tokens": int(T),
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not session_table:
        summary = {"n_tokens": 0, "n_sessions": 0, "horizons": list(horizons)}
        out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
        return summary

    packed = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    packed["horizons"] = np.array(horizons, dtype=np.int32)
    packed["gpu_cap"] = np.array([gpu_cap], dtype=np.int32)
    packed["host_cap"] = np.array([host_cap], dtype=np.int32)
    tmp_p = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_p, **packed)
    tmp_p.replace(out_path)

    total_res = max(sum(res_counts), 1)
    summary = {
        "out_path": str(out_path),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "n_tokens": int(packed["ids"].shape[0]),
        "n_sessions": len(session_table),
        "gpu_cap": gpu_cap,
        "host_cap": host_cap,
        "horizons": list(horizons),
        "residency_frac": {
            "ssd_miss": round(res_counts[0] / total_res, 4),
            "host_hit": round(res_counts[1] / total_res, 4),
            "gpu_hit": round(res_counts[2] / total_res, 4),
        },
        "reuse_rate_by_horizon": {
            h: round(v["hits"] / max(v["total"], 1), 4) for h, v in summary_rates.items()
        },
        "censored_horizons_note": "Use valid_h[:, hi] mask during training so session tails are never mislabeled.",
        "sessions": session_table,
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="N10-E data directory")
    ap.add_argument("--include-full19", action="store_true", default=True)
    ap.add_argument("--full19-dir", type=Path, default=Path.home() / "bench/n10b/data")
    ap.add_argument("--gpu-cap", type=int, default=1725)
    ap.add_argument("--host-cap", type=int, default=3662)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sources: list[tuple[str, Path, Path]] = []
    if args.include_full19:
        fd = args.full19_dir.expanduser()
        if (fd / "full19.nct1").exists():
            sources.append(("full19", fd / "full19.nct1", fd / "full19.manifest.json"))

    dd = args.data_dir.expanduser()
    man_p = dd / "dataset_manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        for sh in man.get("shards", []):
            if sh.get("status") == "ok":
                sources.append((sh["shard_id"], Path(sh["nct1"]), Path(sh["manifest"])))

    out_p = args.out or (dd / "residency_dataset.npz")
    s = build_dataset_residency(sources, out_p, gpu_cap=args.gpu_cap, host_cap=args.host_cap)
    print(json.dumps({k: v for k, v in s.items() if k != "sessions"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
