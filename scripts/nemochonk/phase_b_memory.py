#!/usr/bin/env python3
"""Phase B complete hardware, VRAM, and RAM accounting + fixed-tensor placement sweep.

Measures actual non-reclaimable memory vs file-backed RSS vs reclaimable page cache,
zram/swap pressure, and maximum sustainable GPU expert slots at 2K context (-np 1).
Never changes tensor precision.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


def read_proc_status(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            m = re.match(r"^(\w+):\s+(\d+)\s*kB", line)
            if m:
                out[m.group(1)] = int(m.group(2)) * 1024
    except FileNotFoundError:
        pass
    return out


def read_smaps_rollup(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            m = re.match(r"^(\w+):\s+(\d+)\s*kB", line)
            if m:
                out[m.group(1)] = int(m.group(2)) * 1024
    except (FileNotFoundError, PermissionError):
        pass
    return out


def read_meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        m = re.match(r"^(\w+)\(?(\w*)\)?:\s+(\d+)\s*kB", line)
        if m:
            key = m.group(1) + (f"_{m.group(2)}" if m.group(2) else "")
            out[key] = int(m.group(3)) * 1024
    return out


def read_vram_mib() -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        used, free = [int(x.strip()) for x in out.split(",")]
        return used, free
    except Exception:
        return 0, 0


def read_zram_used_bytes() -> int:
    try:
        out = subprocess.check_output(["zramctl", "--raw", "--noheadings", "--bytes", "-o", "DATA"], text=True).strip()
        return sum(int(x) for x in out.splitlines() if x.isdigit())
    except Exception:
        return 0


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
        time.sleep(0.4)
    raise RuntimeError("health timeout")


def post_completion(port: int, prompt: str, n_predict: int) -> dict[str, Any]:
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
    with urllib.request.urlopen(req, timeout=300.0) as r:
        return json.loads(r.read().decode("utf-8"))


def run_config(bin_path: str, model_path: str, port: int, name: str, args_extra: list[str], log_dir: Path) -> dict[str, Any]:
    log_path = log_dir / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        bin_path, "-m", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--no-webui", "-t", "6", "-c", "2048", "-np", "1",
        *args_extra,
    ]
    vram_before, _ = read_vram_mib()
    mem_before = read_meminfo()
    zram_before = read_zram_used_bytes()
    rec: dict[str, Any] = {
        "name": name,
        "cmd": " ".join(cmd),
        "ok": False,
        "vram_before_mib": vram_before,
        "mem_avail_before_mib": mem_before.get("MemAvailable", 0) / 1048576,
        "zram_before_mib": zram_before / 1048576,
    }
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        peak_vram = vram_before
        peak_rss = 0
        peak_anon = 0
        peak_file = 0
        min_avail = mem_before.get("MemAvailable", 0)
        peak_zram = zram_before
        peak_swap = 0
        snap_post_load: dict[str, Any] = {}
        try:
            t0 = time.monotonic()
            wait_health(port, proc, timeout=180.0)
            rec["load_s"] = round(time.monotonic() - t0, 3)

            st = read_proc_status(proc.pid)
            sm = read_smaps_rollup(proc.pid)
            mi = read_meminfo()
            vu, vf = read_vram_mib()
            snap_post_load = {
                "vram_used_mib": vu,
                "vram_free_mib": vf,
                "vm_rss_mib": st.get("VmRSS", 0) / 1048576,
                "vm_hwm_mib": st.get("VmHWM", 0) / 1048576,
                "rss_anon_mib": st.get("RssAnon", 0) / 1048576,
                "rss_file_mib": st.get("RssFile", 0) / 1048576,
                "vm_pin_mib": st.get("VmPin", 0) / 1048576,
                "vm_lck_mib": st.get("VmLck", 0) / 1048576,
                "vm_swap_mib": st.get("VmSwap", 0) / 1048576,
                "smaps_pss_mib": sm.get("Pss", 0) / 1048576,
                "smaps_pss_anon_mib": sm.get("Pss_Anon", 0) / 1048576,
                "smaps_pss_file_mib": sm.get("Pss_File", 0) / 1048576,
                "smaps_anon_mib": sm.get("Anonymous", 0) / 1048576,
                "smaps_ref_mib": sm.get("Referenced", 0) / 1048576,
                "mem_avail_mib": mi.get("MemAvailable", 0) / 1048576,
                "page_cache_mib": mi.get("Cached", 0) / 1048576,
                "active_file_mib": mi.get("Active_file", 0) / 1048576,
                "inactive_file_mib": mi.get("Inactive_file", 0) / 1048576,
            }
            peak_vram = max(peak_vram, vu)
            peak_rss = max(peak_rss, st.get("VmRSS", 0))
            peak_anon = max(peak_anon, st.get("RssAnon", 0))
            peak_file = max(peak_file, st.get("RssFile", 0))
            min_avail = min(min_avail, mi.get("MemAvailable", 0))

            # Issue a short decode request to allocate compute scratch + warm expert cache slots.
            import threading
            stop_ev = threading.Event()

            def sampler() -> None:
                nonlocal peak_vram, peak_rss, peak_anon, peak_file, min_avail, peak_zram, peak_swap
                while not stop_ev.is_set():
                    s = read_proc_status(proc.pid)
                    m = read_meminfo()
                    u, _ = read_vram_mib()
                    peak_vram = max(peak_vram, u)
                    peak_rss = max(peak_rss, s.get("VmRSS", 0))
                    peak_anon = max(peak_anon, s.get("RssAnon", 0))
                    peak_file = max(peak_file, s.get("RssFile", 0))
                    peak_swap = max(peak_swap, s.get("VmSwap", 0))
                    min_avail = min(min_avail, m.get("MemAvailable", 0))
                    peak_zram = max(peak_zram, read_zram_used_bytes())
                    time.sleep(0.25)

            th = threading.Thread(target=sampler, daemon=True)
            th.start()
            resp = post_completion(port, "The capital of France is", 8)
            stop_ev.set()
            th.join(timeout=2.0)

            rec["post_load"] = snap_post_load
            rec["peak_vram_mib"] = peak_vram
            rec["peak_rss_mib"] = round(peak_rss / 1048576, 2)
            rec["peak_anon_mib"] = round(peak_anon / 1048576, 2)
            rec["peak_file_mib"] = round(peak_file / 1048576, 2)
            rec["peak_swap_mib"] = round(peak_swap / 1048576, 2)
            rec["peak_zram_mib"] = round(peak_zram / 1048576, 2)
            rec["min_mem_avail_mib"] = round(min_avail / 1048576, 2)
            rec["timings"] = resp.get("timings", {})
            rec["content"] = resp.get("content", "")
            rec["ok"] = True
        except Exception as exc:
            rec["error"] = str(exc)
            rec["peak_vram_mib"] = peak_vram
            rec["peak_rss_mib"] = round(peak_rss / 1048576, 2)
            rec["min_mem_avail_mib"] = round(min_avail / 1048576, 2)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
    # Extract llama_moe_cache / llama_memory breakdown lines if present in log
    if log_path.exists():
        txt = log_path.read_text(errors="replace")
        rec["cache_lines"] = [ln for ln in txt.splitlines() if "moe_cache" in ln or "CUDA0 model buffer" in ln or "KV" in ln or "compute buffer" in ln or "out of memory" in ln.lower()][:25]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build-nemo/bin/bel-server")
    ap.add_argument("--model", default=str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"))
    ap.add_argument("--out", type=Path, default=Path("research/nemochonk/phase_b_memory.json"))
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "fluxaeros-data/nemochonk-n01/logs/phase_b")
    ap.add_argument("--port", type=int, default=18150)
    args = ap.parse_args()

    configs = [
        ("base_allgpu_c1024_np1", ["-ngl", "40", "--cpu-moe", "--moe-cache-mib", "1024", "-lv", "4"]),
        ("base_allgpu_c2048_np1", ["-ngl", "40", "--cpu-moe", "--moe-cache-mib", "2048", "-lv", "4"]),
        ("base_allgpu_c2560_np1", ["-ngl", "40", "--cpu-moe", "--moe-cache-mib", "2560", "-lv", "4"]),
        ("embd_cpu_c1024", ["-ngl", "40", "--cpu-moe", "-ot", r"token_embd\.weight=CPU", "--moe-cache-mib", "1024", "-lv", "4"]),
        ("embd_cpu_c3072", ["-ngl", "40", "--cpu-moe", "-ot", r"token_embd\.weight=CPU", "--moe-cache-mib", "3072", "-lv", "4"]),
        ("embd_cpu_c3840", ["-ngl", "40", "--cpu-moe", "-ot", r"token_embd\.weight=CPU", "--moe-cache-mib", "3840", "-lv", "4"]),
        ("embd_out_cpu_c4608", ["-ngl", "40", "--cpu-moe", "-ot", r"token_embd\.weight=CPU", "-ot", r"output\.weight=CPU", "--moe-cache-mib", "4608", "-lv", "4"]),
        ("embd_out_cpu_c5120", ["-ngl", "40", "--cpu-moe", "-ot", r"token_embd\.weight=CPU", "-ot", r"output\.weight=CPU", "--moe-cache-mib", "5120", "-lv", "4"]),
    ]

    results = []
    for i, (nm, extra) in enumerate(configs):
        print(f"[phase_b] running {nm}...", flush=True)
        r = run_config(args.bin, args.model, args.port + i, nm, extra, args.log_dir)
        results.append(r)
        if r["ok"]:
            tg = r["timings"].get("predicted_per_second", 0)
            print(f"  OK load={r['load_s']}s vram={r['peak_vram_mib']}MiB rss={r['peak_rss_mib']}MiB "
                  f"anon={r['peak_anon_mib']}MiB file={r['peak_file_mib']}MiB swap={r['peak_swap_mib']}MiB "
                  f"min_avail={r['min_mem_avail_mib']}MiB tg={tg:.2f}", flush=True)
        else:
            print(f"  FAIL: {r.get('error')} vram={r['peak_vram_mib']}MiB", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
