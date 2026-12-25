#!/usr/bin/env python3
"""Prepare independent coherent session corpora (coding, prose, reasoning, tool-use) for Phase D tracing.

Splits strictly by whole session into train / val / test with zero cross-split token leakage.
Uses only local repository technical files and synthetic structured reasoning/tool-use traces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_capped(paths: list[Path], target_chars: int) -> str:
    chunks: list[str] = []
    total = 0
    for p in paths:
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 200:
            continue
        hdr = f"\n\n### FILE: {p.name}\n"
        chunks.append(hdr + txt)
        total += len(hdr) + len(txt)
        if total >= target_chars:
            break
    return "".join(chunks)[:target_chars]


def build_reasoning_session(seed: int, n_problems: int) -> str:
    parts = []
    for i in range(n_problems):
        n = seed * 37 + i * 13 + 7
        m = seed * 19 + i * 11 + 5
        parts.append(
            f"Problem {seed}.{i}: Analyze the asymptotic complexity, memory bandwidth bound, and cache miss rate "
            f"of a paged MoE layer with E={512}, top-k={10}, record size S=3342336 bytes, VRAM capacity C={n % 900 + 300} slots, "
            f"and batch size B={2 ** (i % 6)}.\n"
            f"Step 1 (Storage lower bound): Each distinct expert read from NVMe transfers 3.342 MB. "
            f"At random miss rate p = {(m % 40 + 50) / 100:.2f}, a single token requests 28 * 10 = 280 experts, "
            f"yielding {280 * ((m % 40 + 50) / 100):.1f} misses = {280 * ((m % 40 + 50) / 100) * 3.342:.1f} MB/token.\n"
            f"Step 2 (Bandwidth ratio): With measured NVMe throughput R_ssd = 1.7 GB/s, the storage-only ceiling is "
            f"1700 / {280 * ((m % 40 + 50) / 100) * 3.342:.1f} = {1700 / (280 * ((m % 40 + 50) / 100) * 3.342):.2f} tok/s. "
            f"To reach 30 tok/s, bytes/token must drop below 56.67 MB/token, which requires <= {56.67 / 3.342:.2f} SSD misses/token "
            f"across 28 layers, i.e., a combined VRAM+RAM hit rate >= {1 - (56.67 / 3.342) / 280:.4f}.\n"
            f"Step 3 (Batched prefill trade-off): For batch B={2 ** (i % 6)}, assuming uniform routing, the expected union of distinct experts "
            f"per layer is 512 * (1 - (1 - 10/512)^{2 ** (i % 6)}) = {512 * (1 - (1 - 10 / 512) ** (2 ** (i % 6))):.1f}. "
            f"Dividing by B gives {512 * (1 - (1 - 10 / 512) ** (2 ** (i % 6))) / (2 ** (i % 6)):.2f} experts/layer/token.\n"
            f"Step 4 (Causal state invariant): Because 32 sub-layers use Householder-3 gated delta-net recurrence and 8 use sparse attention "
            f"with lightning indexer top-k=2048, layer-major expert grouping must iterate tokens strictly in causal order inside each mixer, "
            f"carrying forward the conv1d tail (3x16896 f32) and recurrent state (24x128x128 f32) across physical compute tiles.\n"
            f"Conclusion: Verify against Belady offline optimum on held-out sessions before claiming attainability.\n\n"
        )
    return "".join(parts)


def build_tool_use_session(seed: int, n_turns: int) -> str:
    parts = []
    tools = ["read_file", "run_command", "grep_search", "inspect_trace", "replay_cache"]
    for t in range(n_turns):
        tool = tools[(seed + t) % len(tools)]
        layer = (seed * 7 + t * 5) % 40
        cap = 512 + ((t * 256) % 3584)
        hit = 20.0 + ((seed * 13 + t * 17) % 65)
        parts.append(
            f"<|turn|>user\nCheck layer {layer} residency metrics for capacity {cap} MiB and compare LRU against LFU-age on session {seed}.\n"
            f"<|turn|>assistant\n"
            f"<tool_call>{{\"name\": \"{tool}\", \"arguments\": {{\"layer\": {layer}, \"capacity_mib\": {cap}, \"policy\": \"lfu_age\", \"session\": {seed}, \"turn\": {t}}}}}</tool_call>\n"
            f"<|tool_response|>{{\"status\": \"ok\", \"layer\": {layer}, \"slots\": {int(cap * 1048576 / 3342336)}, "
            f"\"hit_rate_pct\": {hit:.2f}, \"ssd_mib_per_tok\": {(100 - hit) * 0.89:.2f}, \"evictions\": {120 + t * 19}, "
            f"\"admissions\": {120 + t * 19}, \"p95_read_us\": {1850 + (t * 73) % 900}, \"read_amp\": {1.00 + ((t % 5) * 0.002):.3f}}}</|tool_response|>\n"
            f"Summary for turn {t}: Layer {layer} achieved {hit:.2f}% hit rate at {cap} MiB ({int(cap * 1048576 / 3342336)} slots), "
            f"evicting {120 + t * 19} experts with p95 read latency {1850 + (t * 73) % 900} us. Next step: inspect adjacent GDP mixer "
            f"and confirm whether shortcut routing overlaps the fetch window without violating sentinel bounds.\n\n"
        )
    return "".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "fluxaeros-data/nemochonk-n01/corpus")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    cpp_files = sorted((args.repo / "src").glob("*.cpp")) + sorted((args.repo / "src/models").glob("*.cpp"))
    py_files = sorted((args.repo / "conversion").glob("*.py")) + sorted((args.repo / "gguf-py/gguf").glob("*.py"))
    doc_files = (
        sorted((args.repo / "docs").glob("*.md"))
        + sorted((args.repo / "docs/development").glob("*.md"))
        + [args.repo / "README.md", args.repo / "CONTRIBUTING.md", args.repo / "RELEASE_NOTES-0.10.1.md"]
    )

    # Disjoint file subsets for independent train / val / test sessions (~24-30 KB/session => ~6K-8K tokens each).
    sessions = [
        # Train (6 sessions across all 4 workloads)
        {"id": 101, "split": "train", "domain": "coding", "text": read_capped(cpp_files[0::3], 28000)},
        {"id": 102, "split": "train", "domain": "coding", "text": read_capped(py_files[0::2], 26000)},
        {"id": 103, "split": "train", "domain": "prose", "text": read_capped(doc_files[0::4], 28000)},
        {"id": 104, "split": "train", "domain": "prose", "text": read_capped(doc_files[1::4], 26000)},
        {"id": 105, "split": "train", "domain": "reasoning", "text": build_reasoning_session(1, 24)},
        {"id": 106, "split": "train", "domain": "tool_use", "text": build_tool_use_session(1, 32)},
        # Val (4 sessions, completely disjoint files/seeds)
        {"id": 201, "split": "val", "domain": "coding", "text": read_capped(cpp_files[1::3], 18000)},
        {"id": 202, "split": "val", "domain": "prose", "text": read_capped(doc_files[2::4], 18000)},
        {"id": 203, "split": "val", "domain": "reasoning", "text": build_reasoning_session(2, 14)},
        {"id": 204, "split": "val", "domain": "tool_use", "text": build_tool_use_session(2, 18)},
        # Test / held-out (4 sessions, completely disjoint files/seeds)
        {"id": 301, "split": "test", "domain": "coding", "text": read_capped(cpp_files[2::3], 18000)},
        {"id": 302, "split": "test", "domain": "prose", "text": read_capped(doc_files[3::4], 18000)},
        {"id": 303, "split": "test", "domain": "reasoning", "text": build_reasoning_session(3, 14)},
        {"id": 304, "split": "test", "domain": "tool_use", "text": build_tool_use_session(3, 18)},
    ]

    manifest = []
    for s in sessions:
        p = out / f"{s['split']}_s{s['id']}_{s['domain']}.txt"
        p.write_text(s["text"], encoding="utf-8")
        h = hashlib.sha256(s["text"].encode("utf-8")).hexdigest()
        manifest.append({
            "session_id": s["id"],
            "split": s["split"],
            "domain": s["domain"],
            "path": str(p),
            "chars": len(s["text"]),
            "est_tokens": len(s["text"]) // 4,
            "sha256": h,
        })
        print(f"  {p.name:30s} chars={len(s['text']):6d} est_tok={len(s['text'])//4:5d}")

    mp = out / "manifest.json"
    mp.write_text(json.dumps({"sessions": manifest}, indent=2) + "\n", encoding="utf-8")
    print(f"Total est tokens: {sum(m['est_tokens'] for m in manifest)} -> {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
