# N10 handoff for Helium - NemoChonk performance (from N09 close-out)

Read `research/nemochonk/N09.md` first. Native baseline is commit `435480dd8`
on local `main` (paired BF16-exact + projection packing, bit-exact vs native,
11.42 tok/s / 75.7 MB-per-tok SSD read live). INT8 work is uncommitted:
`research/nemochonk/n09-int8-wip.patch` on top of `435480dd8`, plus harnesses in
`scripts/nemochonk/n09_*.py`, `n09-logits.cpp`, `n09-state.cpp`. Artefacts and
queue scripts: `~/bench/n09b` (index file there is Astra's resume log).
Constraints carry over: one GPU job at a time via `$D/next` flock under the
14 GiB systemd unit, reuse binaries/traces, no full-model downloads, no
speculative/MTP, no expert dropping or approximate routing, preserve N08 and
unrelated Glimmer work (their diffs are still in the working tree - do not
stage them).

## Priority order

1. **Head-only INT8 promotion gate (smallest, highest value).**
   Head-only W8A32 is the only candidate with clean quality (mean KLD
   1.1e-05..5.9e-05, max 1.4e-04..1.4e-03, 100% route match, all held-out
   tasks pass). But `intlive` measured late+mixed DP4A, which is rejected
   (max KLD 0.136, same-token route flip at fib:46). Measure head-only live:
   apply the patch, `BEL_NEMO_INT8=head` (+ exact/projections as in
   `~/bench/n09b/perf`), run `$D/test` fib/prose x512 non-repeat, compare
   tok/s and MB/tok against projlive 11.42 / 75.72. If net gain <2% or any
   held-out task/KLD gate fails, drop INT8 entirely and close the line.
   Do not export an INT8 GGUF unless both gates pass; keep MXFP4 + E8M0.

2. **Split decode/prefill INT8 kernels if (1) passes.**
   Tile fixture: DP4A T=1 0.107 ms vs WMMA 0.265 ms; WMMA T=32 0.598 ms vs
   DP4A 3.32 ms (`~/bench/n09b/tile.out`, `scripts/nemochonk/n09-int8-tile.cu`).
   Use DP4A for single-token decode, WMMA for batched prefill. Activation
   quantisation error (A8W8 NMSE 7.67e-04) is the floor - investigate
   per-token activation scaling before any wider quantisation.

3. **Attack exposed latency, not kernel time.**
   CUPTI kernel is 27-40 ms/tok but wall is 80-92 ms/tok; ~50-60 ms is
   between-token host/pager wait (H2D ~300 MB/tok, D2H ~140 MB/tok,
   SSD read ~76-86 MB/tok). Levers, in order: overlap H2D with compute
   (projection stages already 32), reduce sync/plan stalls in the pager
   profile (`profile.py` columns), then re-examine why the window kernel
   grows in the projections CUPTI trace (32.2 ms of 39.85 ms). Do not start
   a new residency redesign without profile evidence; the N09 pager-landing
   experiment was rejected and the N08 pager restored.

4. **Expert capacity.** Projection packing bought +26% GPU expert slots
   (1364 -> 1725). Next cheapest step is more of the same (pack remaining
   device-resident dense tensors) before touching the pager. Report with
   `checkprofiles.py` + projected-VRAM log lines as in N09.md.

5. **Calibration only if needed for (1)/(2).** Learned rounding and GPTQ
   are the best recorded modes (`$D/cal2`); rANS/Lloyd and the "wide"
   6.14 BPW modes are dead ends. No broad sweep - defer to a targeted run.

## Housekeeping inherited by Helium

- Fix or file the pre-existing `test-llama-archs` abort at qwen4exp/Meta
  (82 OK checks before it, both builds; `ggml-backend-meta.cpp` split abort).
- Canonicalise `indexer_top_k` ordering in the state harness so raw hash
  compares pass without filtering.
- systemd bench units need `PATH=/opt/cuda/bin:$PATH` for nvcc jobs
  (tile/runvariant failed on this only).
- `scripts/nemochonk/n09_probe.py` is unrelated Dec-23 WIP; left untracked
  deliberately. `MASTER-ROADMAP.md` / `conversion/muse_glimmer.py` /
  `dist-glimmer-rc1/` are Glimmer work - not N09, do not commit here.
