#!/usr/bin/env python3
"""P1: Autonomous, resumable, budgeted NCH2+NCT1 trace collector for N10-E.

Features:
  - Reuses existing ~/bench/n10b/data/full19 read-only (never recollects it).
  - Selective NCH2 compaction (flags=5 = ATTN|SHORT, drops unused mix_out[40]):
    reduces storage from 0.664 MB/tok -> 0.418 MB/tok (-37.0%) with bit-exact fp16
    and zero C++ rebuild risk (standard NCH2 v2 readable by n10b_data.NCH2Dataset).
  - Strictly separated train / val / test_fixed splits with SHA-256 prompt dedup.
  - Token, disk, min-free-space, per-session length, and wall-time budgets.
  - Per-shard manifests, SHA-256 integrity checks, degeneracy flagging, stop-file.
  - Automatic interruption recovery and clean bel-server teardown.
  - Uses NNS1 sidecar + NO_SHADOW for fastest bit-exact collection (~12+ tok/s).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
from n10e_prompts import (
    TEST_FIXED_SESSIONS,
    VAL_SESSIONS,
    SessionSpec,
    build_train_pool,
    is_degenerate,
    verify_zero_leakage,
)

NCH2_HDR = struct.Struct("<4sIIIIII4xQ2Q")
NCH2_TOK = struct.Struct("<IIii")
FLAG_ATTN = 1
FLAG_MIX = 2
FLAG_SHORT = 4


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def compact_nch2_drop_mix(src_path: Path, dst_path: Path) -> dict:
    """Copy NCH2 v2 dropping mix_out[n_blocks] (flags=7 -> flags=5, ATTN|SHORT).

    Verifies exact token count, header fields, and output byte size before returning.
    Saves 40/108 = 37.0% disk per token with zero precision loss.
    """
    with open(src_path, "rb") as fi:
        raw_hdr = fi.read(NCH2_HDR.size)
        magic, ver, hdr_b, dim, n_blocks, n_moe, flags, n_tokens, r0, r1 = NCH2_HDR.unpack(raw_hdr)
        if magic != b"NCH2" or ver != 2:
            raise ValueError(f"Expected NCH2 v2 in {src_path}, got {magic} v{ver}")
        moe_blocks = fi.read(n_moe * 2)
        has_attn = bool(flags & FLAG_ATTN)
        has_mix = bool(flags & FLAG_MIX)
        has_short = bool(flags & FLAG_SHORT)
        if not has_mix:
            # Already compacted
            shutil.copy2(src_path, dst_path)
            return {
                "n_tokens": int(n_tokens),
                "flags": int(flags),
                "src_bytes": src_path.stat().st_size,
                "dst_bytes": dst_path.stat().st_size,
                "saved_pct": 0.0,
            }

        row_bytes = dim * 2
        n_attn = n_blocks if has_attn else 0
        n_mix = n_blocks if has_mix else 0
        n_short = n_moe if has_short else 0
        in_rec_bytes = NCH2_TOK.size + (n_attn + n_mix + n_short) * row_bytes
        file_bytes = src_path.stat().st_size
        actual_tok = (file_bytes - (NCH2_HDR.size + n_moe * 2)) // in_rec_bytes
        if n_tokens == 0 or actual_tok < n_tokens:
            n_tokens = actual_tok

        new_flags = (FLAG_ATTN if has_attn else 0) | (FLAG_SHORT if has_short else 0)
        tmp_dst = dst_path.with_suffix(".tmp.nch2")
        attn_bytes = n_attn * row_bytes
        mix_bytes = n_mix * row_bytes
        short_bytes = n_short * row_bytes

        with open(tmp_dst, "wb") as fo:
            fo.write(NCH2_HDR.pack(b"NCH2", 2, hdr_b, dim, n_blocks, n_moe, new_flags, actual_tok, r0, r1))
            fo.write(moe_blocks)
            for _ in range(actual_tok):
                hdr_t = fi.read(NCH2_TOK.size)
                if len(hdr_t) < NCH2_TOK.size:
                    break
                fo.write(hdr_t)
                if attn_bytes:
                    fo.write(fi.read(attn_bytes))
                if mix_bytes:
                    fi.seek(mix_bytes, os.SEEK_CUR)
                if short_bytes:
                    fo.write(fi.read(short_bytes))
        tmp_dst.replace(dst_path)

    expected = (NCH2_HDR.size + n_moe * 2) + actual_tok * (NCH2_TOK.size + attn_bytes + short_bytes)
    dst_bytes = dst_path.stat().st_size
    if dst_bytes != expected:
        raise RuntimeError(f"Compaction size mismatch: got {dst_bytes}, expected {expected}")
    return {
        "n_tokens": int(actual_tok),
        "flags": int(new_flags),
        "dim": int(dim),
        "n_blocks": int(n_blocks),
        "n_moe": int(n_moe),
        "src_bytes": int(file_bytes),
        "dst_bytes": int(dst_bytes),
        "mb_per_tok": round(dst_bytes / max(actual_tok, 1) / 1e6, 4),
        "saved_pct": round(100.0 * (1.0 - dst_bytes / max(file_bytes, 1)), 2),
    }


def verify_nch2_file(path: Path) -> tuple[bool, dict]:
    try:
        with open(path, "rb") as f:
            raw = f.read(NCH2_HDR.size)
            if len(raw) < NCH2_HDR.size:
                return False, {"error": "truncated header"}
            magic, ver, _, dim, n_blocks, n_moe, flags, n_tokens, *_ = NCH2_HDR.unpack(raw)
            if magic != b"NCH2" or ver != 2:
                return False, {"error": f"bad magic/ver {magic}/{ver}"}
        n_rows = (n_blocks if (flags & FLAG_ATTN) else 0) + (n_blocks if (flags & FLAG_MIX) else 0) + (n_moe if (flags & FLAG_SHORT) else 0)
        rec_b = NCH2_TOK.size + n_rows * dim * 2
        hdr_b = NCH2_HDR.size + n_moe * 2
        fsize = path.stat().st_size
        actual = (fsize - hdr_b) // rec_b
        rem = (fsize - hdr_b) % rec_b
        ok = (rem == 0) and (actual == n_tokens or n_tokens == 0) and actual > 0
        return ok, {"n_tokens": int(actual), "flags": int(flags), "remainder_bytes": int(rem), "bytes": int(fsize)}
    except Exception as exc:
        return False, {"error": str(exc)}


def disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024 ** 3)


def wait_health(port: int, proc: subprocess.Popen, timeout: int = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"bel-server exited early with code {proc.returncode}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError("bel-server health check timed out")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    except ProcessLookupError:
        pass


def load_or_init_manifest(out_dir: Path, full19_dir: Path, reuse_full19: bool) -> dict:
    man_p = out_dir / "dataset_manifest.json"
    if man_p.exists():
        return json.loads(man_p.read_text())
    man = {
        "schema": "n10e_dataset_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_full19": None,
        "shards": [],
        "collected_prompt_hashes": {},  # hash -> split
        "collected_names": [],
        "totals": {
            "train_tokens_clean": 0,
            "val_tokens_clean": 0,
            "test_fixed_tokens_clean": 0,
            "test_legacy_tokens_clean": 0,
            "degenerate_sessions": 0,
        },
    }
    if reuse_full19 and (full19_dir / "full19.nch2").exists():
        fman = json.loads((full19_dir / "full19.manifest.json").read_text())
        man["base_full19"] = {
            "nch2": str(full19_dir / "full19.nch2"),
            "nct1": str(full19_dir / "full19.nct1"),
            "manifest": str(full19_dir / "full19.manifest.json"),
            "n_sessions": len(fman.get("sessions", [])),
        }
        tr_t = va_t = te_t = 0
        for s in fman.get("sessions", []):
            toks = s.get("tokens", [])
            deg, _ = is_degenerate(toks) if toks else (s.get("name") == "te_agent", 0.0)
            n = int(s.get("tokens_predicted") or 0)
            man["collected_names"].append(f"full19:{s['name']}")
            if s["split"] == "train" and not deg:
                tr_t += n
            elif s["split"] == "val" and not deg:
                va_t += n
            elif s["split"] == "test" and not deg:
                te_t += n
            if deg:
                man["totals"]["degenerate_sessions"] += 1
        man["totals"]["train_tokens_clean"] = tr_t
        man["totals"]["val_tokens_clean"] = va_t
        man["totals"]["test_legacy_tokens_clean"] = te_t
    return man


def save_manifest(out_dir: Path, man: dict) -> None:
    tmp = out_dir / "dataset_manifest.tmp.json"
    tmp.write_text(json.dumps(man, indent=2))
    tmp.replace(out_dir / "dataset_manifest.json")


def recompute_totals(man: dict) -> None:
    tr = va = tf = tl = deg = 0
    if man.get("base_full19"):
        fman_p = Path(man["base_full19"]["manifest"])
        if fman_p.exists():
            fman = json.loads(fman_p.read_text())
            for s in fman.get("sessions", []):
                toks = s.get("tokens", [])
                is_deg, _ = is_degenerate(toks) if toks else (s.get("name") == "te_agent", 0.0)
                n = int(s.get("tokens_predicted") or 0)
                if is_deg:
                    deg += 1
                elif s["split"] == "train":
                    tr += n
                elif s["split"] == "val":
                    va += n
                elif s["split"] == "test":
                    tl += n
    for sh in man.get("shards", []):
        if sh.get("status") != "ok":
            continue
        sm = json.loads(Path(sh["manifest"]).read_text())
        for s in sm.get("sessions", []):
            n = int(s.get("tokens_predicted") or 0)
            if s.get("degenerate"):
                deg += 1
            elif s["split"] == "train":
                tr += n
            elif s["split"] == "val":
                va += n
            elif s["split"] == "test_fixed":
                tf += n
    man["totals"] = {
        "train_tokens_clean": tr,
        "val_tokens_clean": va,
        "test_fixed_tokens_clean": tf,
        "test_legacy_tokens_clean": tl,
        "degenerate_sessions": deg,
    }


def collect_shard(
    shard_id: str,
    sessions: list[SessionSpec],
    shards_dir: Path,
    server: str,
    model: str,
    nss: str | None,
    port: int,
    victim_mib: int,
    compact: bool,
    stop_file: Path | None,
) -> dict:
    shards_dir.mkdir(parents=True, exist_ok=True)
    raw_nch2 = shards_dir / f"{shard_id}.raw.nch2"
    nch2_p = shards_dir / f"{shard_id}.nch2"
    nct1_p = shards_dir / f"{shard_id}.nct1"
    log_p = shards_dir / f"{shard_id}.server.log"
    man_p = shards_dir / f"{shard_id}.json"

    env = {k: v for k, v in os.environ.items() if not k.startswith(("BEL_NEMO_", "N09_", "LLAMA_MOE_CACHE_TRACE"))}
    env.update(
        BEL_NEMO_PRESSURE="2",
        BEL_NEMO_SHADOW="1",
        BEL_NEMO_NO_SHADOW="1",
        BEL_NEMO_SINGLE_PASS="1",
        BEL_NEMO_VICTIM_MIB=str(victim_mib),
        BEL_NEMO_EARLY_ROUTE="1",
        BEL_NEMO_BF16_GEMV="1",
        BEL_NEMO_BF16_WINDOW="1",
        BEL_NEMO_BF16_DENSE="1",
        BEL_NEMO_BF16_EXACT="1",
        BEL_NEMO_BF16_PROJECTIONS="1",
        BEL_NEMO_TRACE=str(nct1_p),
        BEL_NEMO_TRACE_SCORES="1",
        BEL_NEMO_TRACE_SESSION="1",
        BEL_NEMO_HIDDEN=str(raw_nch2 if compact else nch2_p),
    )
    if nss and Path(nss).exists():
        env["BEL_NEMO_NSS"] = str(nss)

    cmd = [
        server, "-m", model, "-ngl", "99", "--cpu-moe",
        "-ot", "^blk[.][0-9]+[.]attn_(q|k|v|gate|output)[.]weight$=CPU",
        "--moe-cache-mib", "5504",
        "-c", "4096", "-b", "32", "-ub", "32", "-np", "1", "-t", "6",
        "--no-webui", "--no-warmup", "--port", str(port), "-lv", "4",
    ]

    shard_man = {
        "shard_id": shard_id,
        "status": "running",
        "nct1": str(nct1_p),
        "nch2": str(nch2_p),
        "manifest": str(man_p),
        "compacted_drop_mix": bool(compact),
        "sessions": [],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    t0 = time.time()
    interrupted = False
    with log_p.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            wait_health(port, proc)
            print(f"[{shard_id}] bel-server ready in {time.time() - t0:.1f}s ({len(sessions)} sessions)", flush=True)
            for idx, sp in enumerate(sessions, start=1):
                if stop_file and stop_file.exists():
                    print(f"[{shard_id}] stop file detected; stopping cleanly after {idx - 1} sessions", flush=True)
                    interrupted = True
                    break
                rt0 = time.time()
                resp = requests.post(
                    f"http://127.0.0.1:{port}/completion",
                    json={
                        "prompt": sp.prompt,
                        "n_predict": sp.n_predict,
                        "temperature": 0.0,
                        "seed": 42,
                        "ignore_eos": True,
                        "cache_prompt": False,
                        "return_tokens": True,
                    },
                    timeout=600,
                )
                resp.raise_for_status()
                j = resp.json()
                toks = j.get("tokens", [])
                deg, rep_ratio = is_degenerate(toks)
                tim = j.get("timings", {})
                rec = {
                    "request_id": idx,
                    "name": sp.name,
                    "split": sp.split,
                    "domain": sp.domain,
                    "prompt_hash": sp.prompt_hash,
                    "transition_hint": sp.transition_hint,
                    "n_predict": sp.n_predict,
                    "tokens_predicted": int(j.get("tokens_predicted") or len(toks)),
                    "prompt_n": int(tim.get("prompt_n") or 0),
                    "predicted_per_second": round(float(tim.get("predicted_per_second") or 0.0), 3),
                    "wall_s": round(time.time() - rt0, 2),
                    "degenerate": deg,
                    "repeat_4gram": rep_ratio,
                    "tokens": toks,
                }
                shard_man["sessions"].append(rec)
                print(
                    f"  [{shard_id} {idx}/{len(sessions)}] {sp.name:20s} ({sp.split}/{sp.domain:10s}) "
                    f"tok={rec['tokens_predicted']:3d} tps={rec['predicted_per_second']:5.2f} "
                    f"rep={rep_ratio:.2f}{' DEG' if deg else ''} wall={rec['wall_s']:.1f}s",
                    flush=True,
                )
        finally:
            stop_server(proc)

    if not shard_man["sessions"]:
        shard_man["status"] = "empty"
        if raw_nch2.exists():
            raw_nch2.unlink()
        man_p.write_text(json.dumps(shard_man, indent=2))
        return shard_man

    if compact and raw_nch2.exists():
        cinfo = compact_nch2_drop_mix(raw_nch2, nch2_p)
        ok, vinfo = verify_nch2_file(nch2_p)
        if not ok:
            raise RuntimeError(f"Compacted NCH2 failed verification: {vinfo}")
        # Safe to remove only our own temporary raw shard after verification
        raw_nch2.unlink()
        shard_man["compact_info"] = cinfo
        print(
            f"[{shard_id}] compacted NCH2 flags=5: {cinfo['mb_per_tok']:.4f} MB/tok "
            f"(saved {cinfo['saved_pct']:.1f}%, {cinfo['dst_bytes'] / 1e6:.2f} MB)",
            flush=True,
        )
    else:
        ok, vinfo = verify_nch2_file(nch2_p)
        if not ok:
            raise RuntimeError(f"NCH2 failed verification: {vinfo}")

    shard_man["verify_nch2"] = vinfo
    shard_man["sha256_nch2"] = sha256_file(nch2_p)
    shard_man["sha256_nct1"] = sha256_file(nct1_p)
    shard_man["nch2_mb"] = round(nch2_p.stat().st_size / 1e6, 2)
    shard_man["nct1_mb"] = round(nct1_p.stat().st_size / 1e6, 2)
    shard_man["elapsed_s"] = round(time.time() - t0, 1)
    shard_man["interrupted"] = interrupted
    shard_man["status"] = "ok"
    tmp_m = man_p.with_suffix(".tmp.json")
    tmp_m.write_text(json.dumps(shard_man, indent=2))
    tmp_m.replace(man_p)
    return shard_man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--full19-dir", type=Path, default=Path.home() / "bench/n10b/data")
    ap.add_argument("--no-reuse-full19", action="store_true")
    ap.add_argument("--splits", nargs="+", choices=("val", "test_fixed", "train"), default=["val", "test_fixed", "train"])
    ap.add_argument("--target-train-tokens", type=int, default=0, help="Stop once clean train tokens reach target")
    ap.add_argument("--max-new-tokens", type=int, default=0, help="Max new tokens to collect in this invocation")
    ap.add_argument("--max-per-session", type=int, default=128)
    ap.add_argument("--shard-sessions", type=int, default=8)
    ap.add_argument("--max-disk-gb", type=float, default=25.0)
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--no-compact", action="store_true", help="Keep unused mix_out[40] rows (0.66 MB/tok)")
    ap.add_argument("--server", default="build-nemo/bin/bel-server")
    ap.add_argument("--model", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--nss", default=str(Path.home() / "bench/n10c/nemochonk_experts.nss"))
    ap.add_argument("--victim-mib", type=int, default=11776)
    ap.add_argument("--port", type=int, default=18320)
    ap.add_argument("--stop-file", type=Path, default=None)
    ap.add_argument("--limit-val", type=int, default=0, help="Optional cap on val sessions for smoke/pilot")
    ap.add_argument("--limit-test", type=int, default=0, help="Optional cap on test_fixed sessions for smoke/pilot")
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    shards_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    train_pool = build_train_pool(max_sessions=700, default_n_predict=args.max_per_session)
    val_pool = [SessionSpec(s.name, s.split, s.domain, s.prompt, min(s.n_predict, args.max_per_session), s.prompt_hash, s.transition_hint)
                for s in VAL_SESSIONS]
    test_pool = [SessionSpec(s.name, s.split, s.domain, s.prompt, min(s.n_predict, args.max_per_session), s.prompt_hash, s.transition_hint)
                 for s in TEST_FIXED_SESSIONS]
    if args.limit_val > 0:
        val_pool = val_pool[: args.limit_val]
    if args.limit_test > 0:
        test_pool = test_pool[: args.limit_test]
    verify_zero_leakage(train_pool, val_pool, test_pool)

    man = load_or_init_manifest(out_dir, args.full19_dir.expanduser(), reuse_full19=not args.no_reuse_full19)
    recompute_totals(man)
    save_manifest(out_dir, man)

    done_hashes = set(man.get("collected_prompt_hashes", {}).keys())
    pending: list[SessionSpec] = []
    if "val" in args.splits:
        pending.extend(s for s in val_pool if s.prompt_hash not in done_hashes)
    if "test_fixed" in args.splits:
        pending.extend(s for s in test_pool if s.prompt_hash not in done_hashes)
    if "train" in args.splits:
        if args.target_train_tokens <= 0 or man["totals"]["train_tokens_clean"] < args.target_train_tokens:
            pending.extend(s for s in train_pool if s.prompt_hash not in done_hashes)

    # Filter out train if only val/test needed or target already reached
    if not pending:
        print("[n10e_collect] nothing pending; dataset up to date.", flush=True)
        print(json.dumps(man["totals"], indent=2), flush=True)
        return 0

    t_start = time.time()
    new_tok_collected = 0
    shard_idx = len(man["shards"])
    stop_file = args.stop_file.expanduser() if args.stop_file else (out_dir / "STOP")

    pos = 0
    while pos < len(pending):
        if stop_file.exists():
            print(f"[n10e_collect] stop file {stop_file} present; exiting cleanly.", flush=True)
            break
        if args.max_minutes > 0 and (time.time() - t_start) / 60.0 >= args.max_minutes:
            print(f"[n10e_collect] time budget {args.max_minutes}m reached; exiting cleanly.", flush=True)
            break
        if args.max_new_tokens > 0 and new_tok_collected >= args.max_new_tokens:
            print(f"[n10e_collect] max_new_tokens={args.max_new_tokens} reached.", flush=True)
            break
        if args.target_train_tokens > 0 and pending[pos].split == "train" and man["totals"]["train_tokens_clean"] >= args.target_train_tokens:
            print(f"[n10e_collect] target_train_tokens={args.target_train_tokens} reached.", flush=True)
            break

        free_gb = disk_free_gb(out_dir)
        used_gb = dir_size_gb(out_dir)
        if free_gb < args.min_free_gb:
            print(f"[n10e_collect] disk guard: free={free_gb:.2f} GiB < min={args.min_free_gb:.2f} GiB; stopping.", flush=True)
            break
        if used_gb >= args.max_disk_gb:
            print(f"[n10e_collect] disk budget: used={used_gb:.2f} GiB >= max={args.max_disk_gb:.2f} GiB; stopping.", flush=True)
            break

        # Build shard batch respecting split order and token budget
        cur_split = pending[pos].split
        batch: list[SessionSpec] = []
        est_tok = 0
        while pos < len(pending) and len(batch) < args.shard_sessions and pending[pos].split == cur_split:
            sp = pending[pos]
            if args.max_new_tokens > 0 and new_tok_collected + est_tok >= args.max_new_tokens:
                break
            batch.append(sp)
            est_tok += sp.n_predict
            pos += 1
        if not batch:
            break

        shard_id = f"shard_{shard_idx:04d}_{cur_split}"
        shard_idx += 1
        sh = collect_shard(
            shard_id=shard_id,
            sessions=batch,
            shards_dir=shards_dir,
            server=args.server,
            model=args.model,
            nss=args.nss,
            port=args.port,
            victim_mib=args.victim_mib,
            compact=not args.no_compact,
            stop_file=stop_file,
        )
        if sh["status"] == "ok":
            man["shards"].append({
                "shard_id": sh["shard_id"],
                "status": "ok",
                "split": cur_split,
                "nch2": sh["nch2"],
                "nct1": sh["nct1"],
                "manifest": sh["manifest"],
                "nch2_mb": sh["nch2_mb"],
                "nct1_mb": sh["nct1_mb"],
                "sha256_nch2": sh["sha256_nch2"],
                "sha256_nct1": sh["sha256_nct1"],
                "n_sessions": len(sh["sessions"]),
            })
            for s in sh["sessions"]:
                man["collected_prompt_hashes"][s["prompt_hash"]] = s["split"]
                man["collected_names"].append(f"{sh['shard_id']}:{s['name']}")
                new_tok_collected += int(s["tokens_predicted"])
            recompute_totals(man)
            save_manifest(out_dir, man)
            if sh.get("interrupted"):
                break

    print(f"[n10e_collect] finished new_tok={new_tok_collected} elapsed={time.time() - t_start:.1f}s", flush=True)
    print(json.dumps(man["totals"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
