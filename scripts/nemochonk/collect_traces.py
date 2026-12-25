#!/usr/bin/env python3
"""Collect Phase D NCT1 routing traces across independent train/val/test sessions
using a single persistent bel-server process (avoids 48s reload per session)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

NCT1_HDR = struct.Struct("<4sIIIHHHHIIQ3Q")
NCT1_REC_BASE = struct.Struct("<IIiiHBB10H")


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def post_completion(port: int, prompt: str, n_predict: int = 1, timeout: float = 900.0) -> dict:
    payload = {
        "prompt": prompt,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "n_predict": n_predict,
        "cache_prompt": False,
        "ignore_eos": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def split_nct1_by_session(all_path: Path, req_meta: list[dict], out_dir: Path) -> dict:
    """Split a merged all-requests NCT1 file into independent train/val/test NCT1 files by request_id."""
    with open(all_path, "rb") as f:
        raw_hdr = f.read(NCT1_HDR.size)
        magic, ver, hb, flags, n_blk, n_moe, n_exp, topk, exp_b, _sid, _nrec, *res = NCT1_HDR.unpack(raw_hdr)
        assert magic == b"NCT1"
        moe_blocks = f.read(n_moe * 2)
        rec_bytes = 40 + (topk * 4 if (flags & 1) else 0)
        body = f.read()

    n_total = len(body) // rec_bytes
    rid_to_split = {m["trace_req_id"]: m["split"] for m in req_meta}
    rid_to_sid = {m["trace_req_id"]: m["session_id"] for m in req_meta}

    out_fps = {}
    counts = {"train": 0, "val": 0, "test": 0}
    for idx, sp in enumerate(("train", "val", "test"), start=1):
        p = out_dir / f"{sp}.nct1"
        fp = open(p, "wb")
        fp.write(NCT1_HDR.pack(magic, ver, hb, flags, n_blk, n_moe, n_exp, topk, exp_b, idx, 0, *res))
        fp.write(moe_blocks)
        out_fps[sp] = (p, fp)

    for i in range(n_total):
        chunk = body[i * rec_bytes : (i + 1) * rec_bytes]
        sid, rid = struct.unpack_from("<II", chunk, 0)
        sp = rid_to_split.get(rid)
        if sp is None:
            continue
        new_sid = rid_to_sid[rid]
        out_fps[sp][1].write(struct.pack("<I", new_sid) + chunk[4:])
        counts[sp] += 1

    merged = {}
    for sp, (p, fp) in out_fps.items():
        fp.flush()
        fp.seek(struct.calcsize("<4sIIIHHHHII"))
        fp.write(struct.pack("<Q", counts[sp]))
        fp.close()
        merged[sp] = {
            "path": str(p),
            "records": counts[sp],
            "tokens": counts[sp] // n_moe,
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    return merged


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build-nemo/bin/bel-server")
    ap.add_argument("--model", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--manifest", type=Path, default=Path.home() / "fluxaeros-data/nemochonk-n01/corpus/manifest.json")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "fluxaeros-data/nemochonk-n01/traces")
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--cache-mib", type=int, default=256)
    ap.add_argument("--port", type=int, default=18200)
    ap.add_argument("--limit-sessions", type=int, default=0)
    ap.add_argument("--probe-file", type=Path)
    ap.add_argument("--probe-warm-repeat", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--prefill-stream", default="complete")
    ap.add_argument("--prefill-ubatch", type=int, default=0)
    ap.add_argument("--n-predict", type=int, default=1)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.probe_file:
        sessions = [{"session_id": 999, "split": "train", "domain": "probe", "path": str(args.probe_file), "est_tokens": args.probe_file.stat().st_size // 4}]
        if args.probe_warm_repeat:
            sessions.append({"session_id": 998, "split": "train", "domain": "probe_warm", "path": str(args.probe_file), "est_tokens": args.probe_file.stat().st_size // 4})
    else:
        sessions = json.loads(args.manifest.read_text(encoding="utf-8"))["sessions"]
        if args.limit_sessions > 0:
            sessions = sessions[: args.limit_sessions]

    all_trace = args.out_dir / ("probe_all.nct1" if args.probe_file else "all_sessions.nct1")
    log_path = args.out_dir / ("probe_server.log" if args.probe_file else "collect_server.log")
    env = os.environ.copy()
    env["BEL_NEMO_TRACE"] = str(all_trace)
    env["BEL_NEMO_TRACE_SCORES"] = "1"
    env["BEL_NEMO_TRACE_SESSION"] = "1"
    env["BEL_PREFILL_STREAM"] = args.prefill_stream
    if args.prefill_ubatch > 0:
        env["BEL_PREFILL_UBATCH"] = str(args.prefill_ubatch)
    cmd = [
        args.bin, "-m", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--no-webui", "-t", "6", "-np", "1",
        "-c", str(args.ctx), "-b", str(args.ubatch), "-ub", str(args.ubatch),
        "-ngl", "40", "--cpu-moe", "--moe-cache-mib", str(args.cache_mib),
        "-lv", "4",
    ]
    if args.no_warmup:
        cmd.append("--no-warmup")
    req_meta = []
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"CMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            t0 = time.monotonic()
            wait_health(args.port, proc)
            print(f"[collect] server ready in {time.monotonic()-t0:.1f}s (ub={args.ubatch}, ctx={args.ctx}, cache={args.cache_mib}MiB)", flush=True)
            # Track how many request_ids exist before each session (server warmup may bump req_id).
            for s in sessions:
                txt = Path(s["path"]).read_text(encoding="utf-8")
                # Snapshot n_records before posting to identify exact request_id(s) for this session.
                pre_sz = all_trace.stat().st_size if all_trace.exists() else 0
                t1 = time.monotonic()
                resp = post_completion(args.port, txt, n_predict=args.n_predict)
                dt = time.monotonic() - t1
                tm = resp.get("timings", {})
                pp_n = tm.get("prompt_n", 0)
                pp_s = tm.get("prompt_per_second", 0.0)
                # Peek first new record's request_id.
                rid = -1
                if all_trace.exists() and all_trace.stat().st_size > pre_sz:
                    with open(all_trace, "rb") as tf:
                        tf.seek(max(pre_sz, 64 + 28 * 2))
                        buf = tf.read(8)
                        if len(buf) == 8:
                            _, rid = struct.unpack("<II", buf)
                print(f"  s{s['session_id']} ({s['split']}/{s['domain']}): prompt_n={pp_n} dt={dt:.2f}s pp={pp_s:.2f} tok/s trace_rid={rid}", flush=True)
                req_meta.append({
                    **s,
                    "trace_req_id": rid,
                    "prompt_n": pp_n,
                    "prompt_ms": tm.get("prompt_ms", 0.0),
                    "pp_s": pp_s,
                    "wall_s": round(dt, 2),
                })
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    if not args.probe_file and all_trace.exists():
        # Split strictly by trace_req_id (and handle multi-chunk prompts sharing the same req_id or sequential rids).
        merged = split_nct1_by_session(all_trace, req_meta, args.out_dir)
        print("[merged]", json.dumps(merged, indent=2))
        out_m = Path("research/nemochonk/trace_dataset_manifest.json")
        out_m.write_text(json.dumps({
            "format": "NCT1",
            "ubatch": args.ubatch,
            "ctx": args.ctx,
            "cache_mib": args.cache_mib,
            "sessions": req_meta,
            "merged_splits": merged,
            "total_tokens": sum(m["tokens"] for m in merged.values()),
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
