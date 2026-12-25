# N07 validation (2026-12-22, main dbf194362)

Owner request: run recommended N07 config with the actual production server (`bel-server`), native chat template, thinking enabled at low reasoning effort, temp 0, max 2048, no speculative decoding. Three conditions on the same Fibonacci prompt: A cold process/cold residency, B immediate warm repeat same process (no prompt/logit reuse), C different coding prompt same warm process. Measured physical OS I/O alongside internal pager counters. No major architectural changes. No new branches.

## Setup

- Host: i5-12400, RTX 3060 12 GB SM86, 15 GiB RAM, Btrfs NVMe, Linux. GPU idle before run (15 MiB used). `rustc 1.96.1` available.
- Build: `build-nemo/bin/bel-server` (Dec 22 21:42 local), SM86 Release, same N07 ccache build line as N05/N07.
- Model: `~/Models/NemoChonk-Nano-95B-A7B.gguf` (55 GiB).
- Server command (recommended N07, context raised to 4096 for the 2048-token cap):

```bash
export BEL_NEMO_BF16_GEMV=1 BEL_NEMO_SHADOW=1 BEL_NEMO_SINGLE_PASS=1
export BEL_NEMO_BF16_WINDOW=1 BEL_NEMO_BF16_DENSE=1 BEL_NEMO_VICTIM_MIB=10752 BEL_NEMO_EARLY_ROUTE=1
BEL_NEMO_PROFILE=/tmp/n07_val_profile.json \
  build-nemo/bin/bel-server -m ~/Models/NemoChonk-Nano-95B-A7B.gguf \
  -ngl 99 --cpu-moe --moe-cache-mib 4480 -c 4096 -b 32 -ub 32 -np 1 -t 6 \
  --no-webui --no-warmup --port 18305
```

- Server confirmed loaded: `reasoning` preserved by default in template; `/props` shows `n_ctx=4096`, `total_slots=1`.
- Native chat template check: GGUF `tokenizer.chat_template` contains `reasoning_effort | default('high', true)` and accepts only `low|high|max` (`raise_exception` otherwise). Request used `POST /v1/chat/completions` with `reasoning_effort: "low"`, `cache_prompt:false`, `temperature:0`, `n_predict:2048`, `stream:true`. The setting is supported by template and accepted by server code path (`server-common.cpp` parses `reasoning_effort` and validates against model levels; `low` is a valid level).

## Prompts

A/B prompt (exact): "Write a complete Rust program that generates the first 50 Fibonacci numbers using an iterative algorithm. Handle integer overflow correctly, explain the time and space complexity, and include unit tests for edge cases."

C prompt (different coding prompt, same warm process): "Write a complete Python program that implements a thread-safe LRU cache with O(1) get and put operations. Explain the design choices and include unit tests for eviction, updates, and concurrency edge cases."

## Measured results

Server timings are from the server JSON `timings` (authoritative). p10 decode is 10th percentile of per-token throughput from client-side SSE token timestamps (lower tail). Physical process I/O is `/proc/<pid>/io` delta (independent OS counter). Internal pager counters are from `BEL_NEMO_PROFILE` lookups (cumulative file, parsed line-wise; one truncated final line dropped).

| Condition | Finish | Prompt tok | Prefill tok/s | Prefill ms | Gen tok | Decode tok/s (server) | p10 decode tok/s (client) | E2E s | TTFT s | /proc read_bytes delta | /proc rchar delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A cold process+residency | length | 53 | 4.73 | 11200 | 2048 | 10.12 | 6.52 | 213.42 | 11.46 | 0 | 0 |
| B warm repeat same process | length | 53 | 6.06 | 8745 | 2048 | 10.14 | 6.50 | 210.87 | 9.09 | 0 | 0 |
| C different prompt warm process (partial, client timeout at 600s wall) | cancelled (client disconnect) | 57 (server log) | 6.50 | 8160 | 1660 seen (n_gen log) / 1725 n_tokens at cancel | ~10.05 (server log tg) | n/a (incomplete) | n/a | n/a | 0 (cumulative still 0) | n/a |

Notes: A and B both hit the 2048-token cap (`finish_reason: length`). All generated tokens were reasoning/thinking tokens (`reasoning_chars` 7375, `content_chars` 0 in both). No final Rust answer was emitted before the cap. B used `cache_prompt:false` and a fresh request (no completed-generation/logit reuse); prompt was reprocessed (53 prompt tokens, 8.75 s). C was interrupted by the 10-minute validation wall when the client script timed out; server was still generating normally (~10.0 tok/s) at cancellation.

## Generated output (A, cold)

Reasoning (all output was in reasoning channel; no final content):

```text
I'll craft a complete Rust program generating first 50 Fibonacci numbers iterative, handle integer overflow correctly, explain time space complexity, unit tests edge cases. Should decide semantics first 50: F0=0 through F49=12586269025 fits u64. Could use u128 or checked u64. Handle overflow correctly: use checked_add, return Result, error. Program prints 50. Iterative. Unit tests edge cases: first values, 50 count, last, overflow behavior, perhaps n=0, n=1, n=2, overflow at 94 for u64? F93=1220... (truncated in capture; full 7375-char reasoning saved in /tmp/n07_val_A_cold.json)
```

No Rust source file was produced by the model (content channel empty). `rustc` was available (`rustc 1.96.1`) but there was nothing to compile; compilation/test execution: N/A because generation produced no code.

B produced identical reasoning prefix/content state (same greedy prompt, same settings): 7375 reasoning chars, 0 content chars, same first 200 chars.

## Physical I/O and pager counter reconciliation

Independent OS counter (`/proc/<pid>/io`, whole process lifetime, server PID 63010): `read_bytes=65536`, `rchar=4484`, `write_bytes=0`. This is effectively zero physical storage read traffic from the process.

Internal pager profile (`BEL_NEMO_PROFILE`, 161,611 parsed lookup rows; cumulative A+B+C partial): 

| Scope | Lookups | Hits (GPU) | Misses | Host hits (on miss) | SSD misses (miss-host) | H2D bytes | Logical read_b | Pager phys_b | majflt | minflt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prefill total | 280 | 1,538 | 18,526 | 6,006 | 12,520 | 61,920,116,736 | 41,948,610,560 | 39,820,972,032 | 8 | 92 |
| Decode total | 161,331 | 1,076,562 | 536,748 | 354,759 | 181,989 | 1,793,992,163,328 | 609,759,240,192 | 16,859,136 | 27 | 31 |
| Grand total | 161,611 | 1,078,100 | 555,274 | 360,765 | 194,509 | 1,855,912,280,064 | 651,707,850,752 | 39,837,831,168 | 35 | 123 |

Per-condition decode split (by prefill-block boundaries in profile):

| Condition | Decode lookups | Decode steps (~28/layer) | Refs/step | GPU hits | Misses | Host hits | SSD misses | H2D MiB/step | Logical read_b MiB/step | Pager phys_b MiB/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A cold | 57,316 | 2,047 | 280.0 | 383,289 | 189,871 | 125,608 | 64,263 | 295.66 | 100.31 | 0.00293 |
| B warm repeat | 57,316 | 2,047 | 280.0 | 383,892 | 189,268 | 125,001 | 64,267 | 294.72 | 100.32 | 0.00293 |
| C partial warm other | 46,699 | 1,667 | 280.14 | 309,381 | 157,609 | 104,150 | 53,459 | 301.37 | 102.47 | 0.00244 |

Reconciliation:
- 28 layers * 10 experts = 280 routed expert selections per ordinary decode evaluation. Observed refs/step = 280.0 (A,B) and 280.14 (C partial, includes one incomplete boundary). No missing expert refs.
- Each miss corresponds to 3,342,336 bytes (3.342336 MB decimal, 3.1875 MiB) H2D per pair: A decode H2D = 189,871 * 3,342,336 B = 634,612,678,656 B, matches profile H2D exactly.
- A decode logical SSD read_b = 215,314,980,864 B (205,340 MiB) vs SSD-miss*pair = 214,788 MiB (small 4.4% gap consistent with read accounting/buffering boundaries).
- Pager `phys_b` total 39.8 GB (mostly prefill 39.8 GB) contradicts OS `/proc/io read_bytes=65536` B. This means pager `phys_b` is an internal/logical physical-read counter, not an OS block-I/O counter. The independent OS counter proves near-zero actual storage block I/O.
- OS page-cache effect: the 55 GiB model file was previously accessed on this host (recent N07 work); page cache likely served file pages. Therefore "cold process + cold expert residency" was satisfied (fresh process, no warm in-process GPU/host expert residency), but OS page cache was warm. The prompt's requested "cold process and cold expert residency" condition was met; "cold OS cache" was not requested and was not enforced.
- Because OS read_bytes is ~0, we cannot attribute SSD misses to physical NVMe traffic in this run; they were served from OS page cache / RAM file cache. The logical miss/H2D/read_b counters still show pager behavior.

## Expert execution audit (from profile)

- All 28 routed MoE layers executed top-10 selections per decode step: 280 refs/step observed across A and B (573,160 refs / 2,047 steps). C partial 280.14 due boundary.
- No silent skip evidence: every decode lookup row has hits+misses = 10 (per layer) and rows cover 28 layers per step.
- Cache identity correctness / stale weights / MXFP4+scale preservation: not re-proven by this short validation run; N07.md reports the matching N06-vs-combined-N07 audit (672x262144 FP32 logits, zero differing words, all 10,920 ranked route records identical including init/prefill, all 336 streamed tokens identical). This run used the same binary/config family.
- No additional quantisation or approximate routing enabled: config used N07 recommended flags only (`BEL_NEMO_BF16_GEMV/SHADOW/SINGLE_PASS/BF16_WINDOW/BF16_DENSE/VICTIM_MIB/EARLY_ROUTE`), no speculative decode, no new quantization flags.
- Token/routing comparison vs N05/N06 reference: not run as a separate managed-prefix audit in this 10-minute window; A/B greedy outputs were identical to each other (same reasoning text prefix and same 2048-token length stop), which is a weak consistency signal only.

## Why first-pass throughput barely improved (N05-N07 trace evidence)

From N07.md matched suite: first passes 9.18 -> 9.24 tok/s (N06->N07), warm repeats 20.09 -> 23.84, mixed 12.61 -> 13.32. Decode compute improved (BF16 packed 12.64 -> 9.45 ms/step warm CUPTI; total kernel 33.50 -> 29.34 ms/step) but first-pass wall throughput barely moved.

Dominant issue: **compulsory first-touch misses plus exposed SSD/page-cache miss latency on cold working sets**, not steady-state compute. Evidence:
- A cold decode still shows 64,263 SSD misses (11.2% of refs) and 189,871 total GPU misses (33.1%) despite warm OS page cache; B warm repeat shows almost identical miss counts (64,267 SSD misses, 189,268 GPU misses). This means the in-process expert cache did not retain/reuse the A working set effectively for the same prompt repeat at this cache size/behavior, or the working set exceeded reusable residency.
- H2D remained ~295 MiB/step in both A and B (same as miss volume), so transfer volume did not collapse on repeat. Logical read_b stayed ~100 MiB/step.
- N07 CUPTI showed all-copy H2D 56.73 -> 56.73 and D2H 59.49 -> 3.75 MB/step warm repeat (different measurement scope), but host/pager miss volume remained the bottleneck.
- Belady reference (N07.md): relaxed serial Belady at 4761 slots missed 736/0/1133/0/1368/0/1131/0 decode pairs in order; actual misses are far higher, indicating admission/eviction policy and compulsory misses, not just capacity minimum.
- Prefill is also expensive (4.73 tok/s cold, 6.06 tok/s warm for 53 tokens) and adds to first-pass latency.

Not dominant: BF16 GEMV compute (improved), graph overhead (graphs active), or D2H duplication (fixed in N07).

## Minimum achievable SSD traffic (offline optimal reference, current capacity)

Using N07's reported relaxed serial Belady at 4761 slots (1404 GPU + 3357 host, current capacity): missed 736/0/1133/0/1368/0/1131/0 decode pairs for the four traced prompts (ordered, including init/prefill in history). Per pair 3.342336 MB decimal:
- Sky: 736 * 3.342336 = 2,460.0 MB
- Code: 1,133 * 3.342336 = 3,786.9 MB
- Prose: 1,368 * 3.342336 = 4,572.3 MB
- Tool: 1,131 * 3.342336 = 3,780.2 MB

This is a relaxed serial lower-bound reference (no simultaneous pinning constraint modeled as online), not an achievable online guarantee. It shows the current capacity can in principle hold much more of the working set than the observed miss rates deliver.

## Recommended N08 priority (strongest causal improvement)

1. **Fix repeat/prefill residency retention so warm repeats actually reuse the in-process working set.** A/B show identical miss/H2D/read_b volumes (GPU hits 383k vs 384k, SSD misses 64,263 vs 64,267), so warm repeat got almost no pager reuse benefit; decode tok/s improved only 10.12->10.14. This points to eviction/admission behavior across the prefill->decode boundary or request boundary (cache_prompt false still reprocesses prompt; prompt prefill touches many experts and can pollute/age decode-resident set). Instrument per-request resident-set overlap and protect/deprioritize prefill-only touches.
2. **Reduce compulsory first-touch exposure.** For truly cold working sets, overlap SSD reads earlier (predictive/admission only when safe) and prioritize first-touch batches by earliest use; measure usefulness.
3. **Do not spend time on more GEMV micro-optimizations first.** Compute is no longer the first-pass limiter.

Small obvious fix implemented: none (no independently testable low-risk fix identified within the 10-minute window).

## Raw artifacts

- `/tmp/n07_val_server.log` (server log)
- `/tmp/n07_val_A_cold.json`, `/tmp/n07_val_B_warm_repeat.json` (full request/response captures)
- `/tmp/n07_val_profile.json` (cumulative pager profile)
- `/tmp/n07_val_all_summary.txt` (runner summary)
- This report: `research/nemochonk/N07_VALIDATION.md`
