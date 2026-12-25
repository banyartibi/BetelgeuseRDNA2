#!/usr/bin/env python3
"""Collect diverse session-tagged NCH2 hidden-state + NCT1 routing traces for N10-B.

Runs one bel-server under the validated projlive config (paired BF16-exact +
projection packing, 5504 MiB GPU expert cache, 10752 MiB pinned host tier).
Each prompt is assigned a distinct session manifest entry (train/val/test) so
downstream training uses strict session-level splits with zero leakage.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import requests

SESSIONS = [
    # TRAIN (12 diverse sessions)
    ("tr_math1", "train", "reasoning",
     "Solve step by step: A tank has two inlet pipes A and B. Pipe A fills the tank in 6 hours, Pipe B in 9 hours, and a drain empties it in 18 hours. If all three open when the tank is one-quarter full, how long until it is completely full?", 160),
    ("tr_math2", "train", "reasoning",
     "Prove whether the sum of the first n odd positive integers equals n squared using both mathematical induction and a geometric argument. Then compute the sum of all odd integers from 15 to 99 inclusive.", 160),
    ("tr_code1", "train", "coding",
     "Write a clean, well-documented Python implementation of an LRU cache using a doubly linked list and hash map, supporting get, put, delete, and resize operations in O(1) time. Include brief edge-case tests.", 160),
    ("tr_code2", "train", "coding",
     "Implement a lock-free single-producer single-consumer ring buffer in C++17 using std::atomic with acquire/release memory ordering. Explain why each atomic order is sufficient and prevent false sharing.", 160),
    ("tr_agent1", "train", "agentic",
     "You are a debugging agent with tools read_file(path), grep(pattern), edit(path, old, new), and run_tests(cmd). Issue: CI fails in auth/token.py when refreshing an expired JWT with clock skew of 5 seconds. Plan and emit sequential TOOL: calls with brief reasoning.", 160),
    ("tr_agent2", "train", "agentic",
     "You are a systems triage agent. Disk latency spiked on /dev/nvme0n1 while a database backup ran alongside inference. Tools: shell(cmd), read_log(path), tune(param, val). Emit a structured investigation plan and step-by-step tool calls.", 160),
    ("tr_prose1", "train", "prose",
     "Write a vivid literary scene set inside an old astronomical observatory during a winter blizzard. Focus on sensory details of brass instruments, frost on the dome slit, and the quiet patience of the night observer.", 160),
    ("tr_prose2", "train", "prose",
     "Write a thoughtful essay explaining how early maritime chronometers solved the longitude problem, connecting mechanical engineering craft to the transformation of global navigation and cartography.", 160),
    ("tr_json1", "train", "structured",
     "Generate a valid JSON document describing a distributed build cluster with 4 nodes, their hardware specs, current job queues, thermal readings, and retry policies. Include nested arrays and realistic metrics.", 160),
    ("tr_ret1", "train", "retrieval",
     "Context:\n[DOC-1] Server A uses 12 GiB VRAM, 1725 expert slots, 3357 host slots, NVMe random read 1.66 GB/s.\n[DOC-2] Server B uses 24 GiB VRAM, 3800 expert slots, 6000 host slots, NVMe random read 3.2 GB/s.\n[DOC-3] Latency target is 35 ms/tok total, requiring <= 55 MB/tok SSD reads at 1.66 GB/s.\nQuestion: Compare Server A and B against the latency target, cite the exact document IDs, and derive the maximum tolerable SSD miss count per token (3.342 MB/expert).", 160),
    ("tr_multi1", "train", "multiturn",
     "User: Explain the difference between io_uring SQPOLL and normal interrupt-driven submission.\nAssistant: With normal submission, each batch calls io_uring_enter; with SQPOLL, a kernel thread polls the submission ring so userspace avoids syscalls when busy.\nUser: When does SQPOLL hurt performance on a 6-core workstation running GPU inference?\nAssistant:", 160),
    ("tr_sql1", "train", "structured",
     "Design a normalized SQLite schema for tracking ML experiments, datasets, checkpoints, and latency benchmarks. Write three analytical SQL queries: top-5 runs by throughput under a memory cap, p10 latency regression across commits, and wasted I/O ratio per model family.", 160),

    # VALIDATION (3 distinct sessions)
    ("val_reason", "val", "reasoning",
     "Four servers (Alpha, Beta, Gamma, Delta) run four tasks (compile, train, eval, serve). Alpha cannot serve. The compiling server finishes before Beta. Gamma finishes immediately after the eval server. Delta is not training or serving. Determine the unique assignment and completion order step by step.", 160),
    ("val_code", "val", "coding",
     "Write a Python parser for a minimal INI configuration file supporting sections, comments (# and ;), quoted values, escape sequences, and duplicate-key errors. Keep it dependency-free and concise.", 160),
    ("val_prose", "val", "prose",
     "Describe the ecology and seasonal rhythms of a mountain cloud forest, tracing how fog drip sustains epiphytes, moss carpets, amphibians, and watershed streams far below the ridge.", 160),

    # HELD-OUT TEST (4 distinct sessions)
    ("te_reason", "test", "reasoning",
     "A warehouse stores crates in stacks holding at most 7 crates. Initially A=6, B=2, C=7. Monday: move 3 A->B, then 5 C->A. Tuesday: move 4 A->C, then 3 B->C. Overflowing moves split: as many as fit move and the rest stay. Compute exact final counts and state which moves split.", 160),
    ("te_code", "test", "coding",
     "Write a fast Python function that computes the top-k elements of each row of a 2D list without sorting the entire row, plus a short explanation of its time complexity and numerical edge cases like NaN or ties.", 160),
    ("te_agent", "test", "agentic",
     "You are a build-release agent with tools git_status(), run_cmd(s), write_file(p, c), verify(). A CMake CUDA build fails because nvcc is absent from PATH inside a systemd unit. Diagnose and fix safely without altering unrelated files, emitting one TOOL: action per step.", 160),
    ("te_prose", "test", "prose",
     "Continue this story in rich, grounded prose: At dawn the harbor bell rang twice instead of once, and the fog parted just long enough for the watchman to see a vessel nobody remembered building.", 160),
]

PILOT_NAMES = {"tr_math1", "tr_code1", "val_reason", "te_prose"}


def wait_health(port: int, proc: subprocess.Popen, timeout: int = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"bel-server exited early with code {proc.returncode}")
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if r.ok:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError("bel-server health check timed out")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("smoke", "pilot", "full"), default="full")
    ap.add_argument("--server", default="build-nemo/bin/bel-server")
    ap.add_argument("--model", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--port", type=int, default=18307)
    ap.add_argument("--no-hidden", action="store_true")
    ap.add_argument("--n-override", type=int, default=0)
    ap.add_argument("--tag", default="dataset")
    args = ap.parse_args()

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    nct_path = out / f"{args.tag}.nct1"
    hid_path = out / f"{args.tag}.nch2"
    log_path = out / f"{args.tag}.server.log"
    man_path = out / f"{args.tag}.manifest.json"

    if args.mode == "smoke":
        sel = [("smoke", "test", "reasoning", SESSIONS[0][3], args.n_override or 24)]
    elif args.mode == "pilot":
        sel = [(n, s, d, p, args.n_override or 96) for (n, s, d, p, k) in SESSIONS if n in PILOT_NAMES]
    else:
        sel = [(n, s, d, p, args.n_override or k) for (n, s, d, p, k) in SESSIONS]

    env = {k: v for k, v in os.environ.items() if not k.startswith(("BEL_NEMO_", "N09_", "LLAMA_MOE_CACHE_TRACE"))}
    env.update(
        BEL_NEMO_PRESSURE="2",
        BEL_NEMO_SHADOW="1",
        BEL_NEMO_SINGLE_PASS="1",
        BEL_NEMO_VICTIM_MIB="10752",
        BEL_NEMO_EARLY_ROUTE="1",
        BEL_NEMO_BF16_GEMV="1",
        BEL_NEMO_BF16_WINDOW="1",
        BEL_NEMO_BF16_DENSE="1",
        BEL_NEMO_BF16_EXACT="1",
        BEL_NEMO_BF16_PROJECTIONS="1",
        BEL_NEMO_TRACE=str(nct_path),
        BEL_NEMO_TRACE_SCORES="1",
        BEL_NEMO_TRACE_SESSION="1",
    )
    if not args.no_hidden:
        env["BEL_NEMO_HIDDEN"] = str(hid_path)

    cmd = [
        args.server, "-m", args.model, "-ngl", "99", "--cpu-moe",
        "-ot", "^blk[.][0-9]+[.]attn_(q|k|v|gate|output)[.]weight$=CPU",
        "--moe-cache-mib", "5504",
        "-c", "4096", "-b", "32", "-ub", "32", "-np", "1", "-t", "6",
        "--no-webui", "--no-warmup", "--port", str(args.port), "-lv", "4",
    ]

    manifest = {
        "tag": args.tag,
        "mode": args.mode,
        "nct1": str(nct_path),
        "nch2": None if args.no_hidden else str(hid_path),
        "server_log": str(log_path),
        "sessions": [],
    }
    t_start = time.time()
    with log_path.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            wait_health(args.port, proc)
            print(f"[{args.tag}] server ready in {time.time() - t_start:.1f}s", flush=True)
            for idx, (name, split, domain, prompt, n_pred) in enumerate(sel, start=1):
                req_t0 = time.time()
                resp = requests.post(
                    f"http://127.0.0.1:{args.port}/completion",
                    json={
                        "prompt": prompt,
                        "n_predict": n_pred,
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
                dt = time.time() - req_t0
                tim = j.get("timings", {})
                rec = {
                    "request_id": idx,
                    "name": name,
                    "split": split,
                    "domain": domain,
                    "n_predict": n_pred,
                    "tokens_predicted": j.get("tokens_predicted"),
                    "prompt_n": tim.get("prompt_n"),
                    "predicted_per_second": tim.get("predicted_per_second"),
                    "wall_s": round(dt, 2),
                    "tokens": j.get("tokens", []),
                    "content_prefix": j.get("content", "")[:120],
                }
                manifest["sessions"].append(rec)
                print(
                    f"  [{idx}/{len(sel)}] {name} ({split}/{domain}) tok={rec['tokens_predicted']} "
                    f"tps={rec['predicted_per_second'] or 0:.2f} wall={dt:.1f}s",
                    flush=True,
                )
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)

    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"[{args.tag}] done in {time.time() - t_start:.1f}s -> {man_path}", flush=True)
    if nct_path.exists():
        print(f"  NCT1: {nct_path.stat().st_size / 1e6:.2f} MB", flush=True)
    if not args.no_hidden and hid_path.exists():
        print(f"  NCH2: {hid_path.stat().st_size / 1e6:.2f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
