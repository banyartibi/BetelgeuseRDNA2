# G11 production hardening - status 2026-12-24

Scope tonight: P0 fail-safety only. Persistent sessions, full cache
instrumentation and the 2h soak are open items listed at the end; nothing
below claims them done.

## P0 projector fail-safe (implemented, built, tested)

Root causes found this session:

1. A single oversized image chunk (pagoda, 4096 tokens) is encoded as one
   mtmd group; the 256-token sub-batch split cannot split inside a chunk.
   Its graph/workspace need exceeds the ~1.42 GiB free after the projector
   loads on the N=8 spill, and ggml aborts (SIGABRT) instead of returning
   an error.
2. The experimental linear-arena eviction copied the whole arena
   (capacity, ~8.5 GiB) to host RAM. On this 16 GiB box that plus pinned
   host buffers froze the machine (rebooted twice). It is now opt-in only
   (G11_ENABLE_LINEAR_EV=1) with MemAvailable admission control
   (stored bytes + 3 GiB headroom required) and a stored-sized backup.

Fix shipped in this build:

- Token-aware encode admission before every GPU encode group
  (256:700, 512:900, 1024:1150, 2048:1700, 4096:2400, >4096:3200 MiB
  free required after projector load). Below the requirement the group
  restores residency and falls back to the CPU projector; no GPU encode
  is attempted, so no abort.
- Linear eviction gated off by default (see above).
- Eager multi-image re-prepare removed; previous 256-token split and
  +200 MiB re-prepare behaviour restored.

Measured on this build (logs in this dir):

- Small image (448px): GPU encode, 1 GPU / 0 CPU, wall 3.39s.
- Pagoda at ~16k populated context: admission denied
  (tokens=4096 free=1423 required=2400), CPU encode completed, no OOM,
  wall 292s (CPU encode dominates; prefill is small at this size).
  This is the fail-safe path: slow, but it sustains.
- No out-of-memory/abort lines in pagoda, cache or slice logs.

Known limitation: pagoda-class single images still go to CPU. GPU
encoding them needs the linear eviction to actually run (opt-in, risks
host pressure) or a recoverable ggml OOM path; neither is enabled for
tonight's run.

## P0 systemd slice (implemented, verified live)

- scripts/g11/betelgeuse.slice: MemoryMax=14G, MemoryHigh=12.5G,
  MemorySwapMax=4G, OOMScoreAdjust=500. Installed to
  ~/.config/systemd/user/ and reloaded; systemctl shows
  MemoryMax=15032385536, MemoryHigh=13421772800, MemorySwapMax=4294967296.
- scripts/g11/run-production.sh launches via
  systemd-run --user --scope --slice=betelgeuse.slice (plain fallback).
- Live test: server ran under the slice; MemoryCurrent ~11.97 GiB,
  MemoryPeak 12.80 GiB (< 14 GiB), no cgroup kill, requests served.
  File-backed mmap pages are reclaimable under the cap; the cap protects
  the desktop from anon/pinned growth.

## Prompt cache (direct-API check; 190k harness misses not reproduced)

Deterministic harness-free test (4k-token prefix, repeat_penalty 1.08):
request 1 processed 4169 prompt tokens; request 2 (same prefix + answer +
next turn) processed 23 new tokens with 4169 cached. So penalty 1.08 does
not invalidate the prefix at this size via the direct API. The production
190k misses therefore likely come from harness-side mutation (system
prompt/template/tool serialization) or a large-context path not covered
here. Full per-request instrumentation (first-mismatch position, slot
reset reasons, Basin/recurrent state) is still TODO; do not treat the
190k issue as root-caused yet.

Text rates this build: counting prompt 140 tok/s (128 tok, highly
predictable); prose paragraph 19.5-21.5 tok/s (draft acceptance 0.15 on
that prompt). Text path is unchanged by the projector changes.

## Draft inventory (dry-run only, nothing deleted)

research/glimmer/g11/draft-manifest.tsv: 11 .gguf files in
~/.cache/glimmer-g05 + ~/.cache/glimmer, 15.75 GiB total. Production
43224.gguf (1.34 GiB) and packed projector (1.66 GiB) are in use. Largest
regenerable candidate is the f16 projector (3.85 GiB); sweep drafts
(2222x/4222x, draft.gguf, mix) total ~9.9 GiB but some are benchmark
references - confirm pins before deleting any. Disk: 50 GiB free of 471G.

## SSD session persistence (implemented, tested 2026-12-24)

Glimmer-native save/restore wired into the upstream slot API
(POST /slots/0?action=save|restore, body {"filename": "..."}), because
the upstream slot path rejects direct-mode tasks and would not capture
BasinKV state. The file persists the post-prefill checkpoint exactly as
the in-RAM reuse path holds it: prefix tokens, media descriptors,
target KV state, draft state, and a Basin OKVS1 slot snapshot
(export_slot_state/import_slot_state). Writes are temp-file + rename.
Basin is truncated to the prefix length before export so the snapshot
matches the checkpoint point; restore verifies the Basin seq_len.

Measured cycle (4169-token prefix): save wrote 48 MiB
(tgt 22.0 + draft 11.3 + basin 14.6 MiB) in 48 ms; after a full server
restart, restore took 91 ms and the continuation processed 23 new
tokens (4169 cached, prompt 437 ms vs 5893 ms cold) with the correct
answer. See g11_ssd1/ssd2 logs in this dir.

Not automatic yet: restore is an explicit API call (no auto-load on
boot, no longest-prefix session selection), and there is no 7-day
expiry, disk quota or GC. Session dir:
${XDG_CACHE_HOME:-~/.cache}/betelgeuse/sessions (created by hand;
--slot-save-path requires it to exist).

## Open items (not done, not claimed)

- Elastic GPU encoding of pagoda-class images (linear eviction opt-in
  exists but is unproven under host pressure; ggml abort path unfixed).
- Per-request cache-miss instrumentation and 32k/128k/190k/262k matrix.
- Automatic session restoration on boot, 7-day expiry and quota GC for
  the SSD session cache - manual save/restore works (above), automation
  does not.
- Draft registry/GC and deletion (manifest only).
- 2h mixed soak + extended production soak.
