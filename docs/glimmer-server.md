# Glimmer packed server and CLI

This is an opt-in, single-slot Linux x86-64 CUDA SM86 backend for `Muse-Glimmer-1.5-30B` (`FQ4_G256`).
The original [RC1](glimmer-rc1.md) describes the earlier generic executor. Pass `--glimmer-mode` to
`bel-server` or `bel-cli` to enable the packed MT12 / ZipVerify / BasinKV engine. Omitting
`--glimmer-mode` keeps the generic executor.

## Hardware requirements and model download

Validated reference machine: NVIDIA RTX 3060 12 GiB (SM86), Intel i5-12400, 16 GiB RAM, CUDA 13
runtime, driver 580+.

- Minimum GPU: idle 12 GiB CUDA SM86 card (startup guard requires >= 11,600 MiB free VRAM).
- Host RAM: ~4 GiB free for 4K native KV; ~6 GiB free for 256K INT8 BasinKV; ~12.3 GiB free for
  1,056,768-position INT8 BasinKV (6.92 GiB pinned KV + 1.83 GiB pinned weights + workspace headroom).
- Windows is not validated for v0.10.1.

Download the verified target and drafters from Hugging Face:

```bash
hf download Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF \
  --local-dir ~/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF
```

Checksums are in `SHA256SUMS`. Source licenses (all Apache-2.0) and Meta's `USAGE_POLICY.md` and
the SoloSpec `NOTICE.SoloSpec` are bundled in the model repository.

## Build from source

Use a clean [BasinKV](https://github.com/zellige-ai/basinkv) checkout at
`b57cbb9e32d259c71356d2ab4ae47db08f2a8854`. CMake verifies the three integration source hashes and
builds the CUDA source directly. BasinKV is Apache-2.0; CMake installs
`share/licenses/betelgeuse/LICENSE.BasinKV`. No weights are included.

```bash
cd ~/Betelgeuse
cmake -S . -B build-glimmer-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CCACHE=ON \
  -DLLAMA_BUILD_IS_DEV=OFF \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
cmake --build build-glimmer-rc1 -j4 --target llama-server llama-cli bel-monitor
```

CMake target names remain `llama-server` and `llama-cli` for upstream compatibility; product
binaries emitted in `build-glimmer-rc1/bin/` are `bel-server`, `bel-cli`, and `bel-monitor`.

## CLI options

| Flag | Values / meaning | Legacy env fallback |
| --- | --- | --- |
| `--glimmer-mode MODE` | `base`, `da2`, `agent`, `solo` (or `da` alternate controller) | `BEL_GLIMMER` |
| `--glimmer-draft PATH` | DFlash-2 draft GGUF (`mix`, `43224`, or `32223` for `agent`) | `BEL_GLIMMER_DRAFT` |
| `--glimmer-solo PATH` | SoloSpec F16 adapter GGUF (`--glimmer-mode solo` only) | `BEL_GLIMMER_SOLO` |
| `--glimmer-basin BITS` | Cold BasinKV bit width: `4` (WHT4) or `8` (INT8, default > 4096) | `BEL_GLIMMER_BASIN` |
| `--glimmer-ngram` / `--no-glimmer-ngram` | Optional code n-gram lookup before DFlash (`agent` only) | `BEL_GLIMMER_NGRAM` |
| `--glimmer-trace` / `--no-glimmer-trace` | Log per-round timing/phase counters to stderr (no prompt text) | `BEL_GLIMMER_TRACE` |
| `--mmproj PATH` | Image projector GGUF (not with `--glimmer-mode solo`) | none |

Explicit CLI flags always override legacy environment variables (a warning is logged). Paths
containing spaces are supported verbatim; quote them in your shell. Incompatible combinations
(for example `--glimmer-mode agent --glimmer-basin 4`, `--glimmer-mode base --glimmer-draft ...`,
or Glimmer options without `--glimmer-mode`) fail immediately at startup.

### Images

`--mmproj PATH` loads the Muse Glimmer 1.5 image projector and enables `image_url` parts in chat requests. By default the projector runs on the GPU and startup requires 11600 MiB + the projector file size + 1024 MiB free. Use `--no-mmproj-offload` to run it on the CPU, which is much slower but needs no extra GPU memory. `--image-max-tokens` limits the tokens used for each image. The prompt cache compares image content, so follow-up questions about the same image do not encode it again.

## Launch commands

```bash
B="$HOME/Betelgeuse/build-glimmer-rc1/bin"
R="$HOME/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF"
M="$R/Muse-Glimmer-1.5-30B-FQ4-G256.gguf"
MIX="$R/drafts/Muse-Glimmer-DFlash-mix.gguf"
D32223="$R/drafts/Muse-Glimmer-DFlash-32223.gguf"
D43224="$R/drafts/Muse-Glimmer-DFlash-43224.gguf"
SOLO="$R/drafts/Muse-Glimmer-SoloSpec-F16.gguf"

# Recommended daily agentic configuration (256K INT8 BasinKV, split prefill/decode, Pi-ready)
"$B/bel-server" -m "$M" -c 262144 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode agent --glimmer-draft "$MIX"

# Reasoning completely disabled (server-wide; also works per-request via reasoning_effort: "none")
"$B/bel-server" -m "$M" -c 262144 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 --reasoning off \
  --glimmer-mode agent --glimmer-draft "$MIX"

# Agent profile with edge Q3_K draft, optional prompt lookup, or stderr round trace
"$B/bel-server" -m "$M" -c 262144 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode agent --glimmer-draft "$D32223" --glimmer-ngram --glimmer-trace

# Short context, DFlash-2 only (native Q4_0 KV)
"$B/bel-server" -m "$M" -c 4096 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode da2 --glimmer-draft "$D43224"

# Maximum supported capacity (1,056,768 positions, INT8 BasinKV, 256-row prefill)
"$B/bel-server" -m "$M" -c 1056768 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode da2 --glimmer-draft "$D43224"

# Alternate controller + WHT4 cold tier
"$B/bel-server" -m "$M" -c 131072 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode da --glimmer-draft "$MIX" --glimmer-basin 4

# SoloSpec F16 fallback (one-pass depth 4)
"$B/bel-server" -m "$M" -c 4096 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode solo --glimmer-solo "$SOLO"

# Ordinary decode (no speculation, no draft allocation)
"$B/bel-server" -m "$M" -c 4096 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 --glimmer-mode base

# CLI (stop bel-server first; single GPU process at a time)
"$B/bel-cli" -m "$M" -c 4096 --glimmer-mode da2 --glimmer-draft "$D43224" \
  --temp 0 --single-turn --simple-io -n 32 -p 'Implement binary search in Python.'
```

Attach the redesigned terminal monitor in a second shell while `bel-server` runs:

```bash
"$B/bel-monitor" --url http://127.0.0.1:18080
```

## Disabling reasoning and Pi integration

Muse Glimmer's native ATEM chat template uses `to=self` for private reasoning and `to=user` (or
`to=<tool_name>`) for output, and only accepts `reasoning_effort` values `low`, `medium`, `high`,
and `xhigh` inside Jinja. Passing `--reasoning off` on `bel-server`/`bel-cli` (or sending
`"reasoning_effort": "none"` / `"chat_template_kwargs": {"enable_thinking": false}` per request)
disables reasoning generation itself rather than merely hiding `reasoning_content`:

- The template system directive is rewritten to `Reasoning strength: 0.`.
- Without tools or response schema, the prompt prefills `<|start|>assistant to=user<|message|>` so
  the model immediately generates the answer on the user channel with zero `to=self` tokens.
- With tools or response schema, the PEG grammar removes the `to=self` rule so the model emits
  tool calls or `to=user` responses directly without generating reasoning tokens.

For Pi, point the OpenAI-compatible provider at `http://127.0.0.1:18080/v1` with model ID
`Muse-Glimmer-1.5-30B` and any dummy API key (loopback server binds without auth). Use
`--glimmer-mode agent --glimmer-draft "$MIX"` at `-c 262144`. Use `reasoning_effort: "low"` for
concise thinking, or `reasoning_effort: "none"` (or server-side `--reasoning off`) to disable
reasoning completely.

```bash
curl -sS http://127.0.0.1:18080/health
curl -sS http://127.0.0.1:18080/v1/models
curl -sS -N http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"Say hello in one short sentence."}],"reasoning_effort":"low","temperature":0,"max_tokens":384,"stream":true}'
python3 scripts/glimmer/validate_server.py --agent --tokens 64
```

## Execution and limits

- The target is the validated 14,381,453,504-byte FQ4_G256 GGUF. The original token embedding remains mapped. The same MT12 codec used in G06 losslessly packs the other 417 projections. No target requantization. The [G05 audit](../research/glimmer/g05/REPORT.md) checked the weight bytes, not bitwise equivalence of floating-point execution.
- Use the specified mixed-precision drafts, not the original FQ4 assistant. The engine refuses other file sizes and FQ4 draft projections to avoid the large cuBLAS dequantization allocation. Do not also pass generic speculative flags. The profile owns layer placement, KV formats, batches and graph workspace. Use trusted local weights and leave research environment overrides unset.
- DMA4 and BasinKV use the existing non-capturable custom-op dispatch markers. There is no process-wide CUDA graph disable. Grouped prefill, compressed GEMV and ZipVerify reuse the G02E-G06 kernel headers. `da2` selects 7 or 15 proposals via cumulative confidence; `da` measures verification costs. Each accepted token must match the target sampler. Failed suffixes are removed from target KV before committed rows update BasinKV and the assistant.
- One active sequence. Requests beyond capacity are rejected or capped to remaining space, not shifted. Cancellation is polled between prefill chunks and verification rounds. A single in-memory prompt checkpoint can be restored for matching or extending prompts; unrelated prefixes reset all tiers. Exact repeats needing a fresh host sample are recomputed. This is not a general multi-prefix or disk KV cache.
- Native KV through 4096 positions. Above 4096, 13 global layers use async BasinKV (INT8 by default, WHT4 with `--glimmer-basin 4`). SoloSpec opens the provisional mask only for draft queries and commits only verified causal rows. Budget checks are conservative startup checks, not an OOM recovery system. Images need `--mmproj` (see [Images](#images)); no audio or video, embeddings, arbitrary LoRA, logprobs, user grammars or JSON schema mode. Tool-call grammar uses the common target sampler.

## Agent profile and round telemetry

`agent` is opt-in for INT8 BasinKV, 4097 through 262144 positions. It uses the same lossless target, four DMA slots, GPU DFlash and 7/15 confidence policy as `da2`. Keep `da2` for native short context, WHT4, the full 1056768-position profile or the original memory margin. The profiles use the same HTTP endpoints and Pi configuration.

- Prefill uses 512 rows. After prefill, the target scheduler releases its graph buffers and reserves 64 rows, without rebuilding the model, sampler, draft context or KV. The engine promotes a variable number of already packed gate projections into the freed space and rebuilds the DMA queue. It budgets 192 MiB of slack before allocator rounding and subsequent allocations, not a guaranteed minimum. Requests with larger uncached suffixes release the promoted copies before reserving prefill workspace again. Small suffixes keep the decode reservation. The agent profile extends ZipVerify through 47 rows for incremental prefill.
- Exact extensions can reuse the previous generated continuation up to the common prefix, checking the target and assistant windows first. On divergence the engine truncates all tiers together. It leaves one prompt token to regenerate logits. If the live range no longer covers the window, it restores the original prompt checkpoint instead. Unrelated requests still start clean.
- `--glimmer-ngram` optionally tries the existing simple lookup before DFlash in fenced source and code-like tool fields. It requires a 12-token match with 15 following non-special tokens in bounded request history. Only one drafter runs per round. The same target sampler verifies the proposal, and only committed features enter DFlash KV. A poor match disables lookup for four rounds. This is not a persistent prompt database or a second model. Disable by omitting the flag (or passing `--no-glimmer-ngram`).
- `--glimmer-trace` adds one `glimmer_round:` line per round to server stderr. It logs counts and timing, not token IDs or text. Keep server logs private. Capture stderr and run `python3 scripts/glimmer/rounds.py server.log` (optionally `--skip 1` to exclude a warmup). `python3 scripts/glimmer/validate_server.py --agent --tokens 64` checks HTTP, continuation branching, cancellation recovery and tools. Add `--long` for a bounded 32K passkey check.

Phase names use Glimmer recipient headers, code fences and tool content/newText fields, not a language classifier. Mixed rounds count as transitions, not as whole reasoning or code rounds. Source includes tool code, final content includes fenced code, natural language includes commentary, and tool arguments include their syntax. These groups overlap. Acceptance divides verified proposal matches by offered tokens, including unused suffixes. Throughput divides all committed tokens, including anchors and control tokens, by total round time including emission callbacks, rollback and draft injection. It is not client-visible text throughput. Timing covers proposal and target submission separately; SoloSpec proposals are fused into verification. Report whole-request wall time separately.

### Production long-context validation (v0.10.1, 2026-12-21)

Measured live over HTTP on `bel-server` (RTX 3060 12 GiB SM86, i5-12400, 16 GiB RAM, greedy, INT8 BasinKV, `mix` draft). Counts reflect actual populated tokens, not configured capacity alone.

| Populated tokens | Profile / capacity | Cold prefill (pp/s) | Repeat decode (tok/s) | Passkeys | Repeat cache | NVML used / free min | Peak RSS / avail min |
| ---: | --- | ---: | ---: | --- | --- | ---: | ---: |
| 32,768 | `agent` + `mix` (`-c 262144`) | 894.06 | 49.19 | 3/3 (15/50/85%) | Exact (`32,768`) | 11,731 / 179 MiB | 4,598.8 / 9,169.1 MiB |
| 131,072 | `agent` + `mix` (`-c 262144`) | 890.67 | 63.03 | 3/3 (15/50/85%) | Exact (`131,072`) | 11,731 / 179 MiB | 4,676.1 / 9,122.3 MiB |
| 261,120 | `agent` + `mix` (`-c 262144`) | 883.67 | 62.03 | see note | Exact (`261,120`) + cont. | 11,731 / 179 MiB | 4,676.1 / 9,122.3 MiB |
| 524,306 | `da2` + `mix` (`-c 1056768`) | 874.66 | 40.55 | 2/2 (12.5/37.5%) | Exact (`524,306`) | 11,599 / 311 MiB | 9,569.6 / 4,197.8 MiB |
| 1,048,576 | `da2` + `mix` (`-c 1056768`) | 858.47 (ext.) | 49.74 | 3/3 (12.5/37.5/85%) | Exact (`1,048,576`) | 11,599 / 311 MiB | 9,569.6 / 4,050.3 MiB |

- 261,120 cold prefill (`295.50 s`), exact cached repeat (`66.28 ms`), and live continuation reuse (`164.68 ms`, `+14` tokens) completed; the harness's second uncached 261K branch request hit its 300 s client timeout.
- 1,048,576 extended the cached 524,306-token prefix (`+524,270` new tokens in `611.69 s`), hit all three passkeys (`724913`, `381642`, `905274`), and matched exactly on repeat (`328.22 ms`).
- Every run recovered GPU memory to `15 MiB` used / `11,895 MiB` free after shutdown.
- `validate_server.py --agent --tokens 64`: three-domain emitted `94.39 tok/s`, SWA-boundary `2040` code `156.64` cold / `158.69` cached (`30/30` accepted), continuation/branch/disconnect/tool-call checks passed.

### Small Pi requests, 2026-12-21

One matched replay per profile on the RTX 3060 over streaming `/v1/chat/completions`, 262144 positions, one warmup, Pi low thinking, no reduction of the model's reasoning budget. Six turns covered algorithm choice, a small Rust example, a file-writing tool call and its follow-up, overflow and loop bounds. No private trace is distributed. These are short turns, not long-running agent throughput. The `mix` comparison returned matching hashes of reasoning, answer and tool argument fields across all six turns.

| Profile | Reasoning tok/s | Source tok/s | Total decode tok/s | Commit/round | Proposal / verify ms | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 11.47 | 11.61 | 11.47 | 1.00 | 0 / 86.89 | 109.56 |
| SoloSpec F16 | 29.25 | 34.79 | 28.61 | 2.53 | fused / 86.75 | 49.54 |
| Reasoning-only SoloSpec switching trial | 40.66 | 84.16 | 45.29 | 4.87 | 10.14 / 94.75 | 38.12 |
| da2 mix | 45.23 | 105.62 | 53.22 | 5.34 | 11.69 / 86.97 | 26.92 |
| da2 43224 | 52.33 | 113.18 | 57.40 | 5.72 | 10.93 / 87.03 | 28.53 |
| agent mix | 51.50 | 111.00 | 60.17 | 5.39 | 11.81 / 76.04 | 24.41 |
| agent 32223 | 57.85 | 108.02 | 62.27 | 5.59 | 11.00 / 77.11 | 28.38 |
| agent 43224 | 47.29 | 121.23 | 54.20 | 5.02 | 10.98 / 80.11 | 30.54 |

- On `mix`, eight-row verification improved from 86.12 to 69.18 ms, 16 rows from 88.03 to 84.88 ms. A Pi tool follow-up reused 1383 rather than 1149 of 1407 prompt tokens, cutting prompt time from 394 to 152 ms. Cold prompts can pay extra reservation and copy time. Total prompt time was flat at 5.14 s; uncached tokens processed per second fell from 716 to 670 as the number of tokens processed fell from 3679 to 3445. The 1158 generated tokens across the six turns went from 43.01 to 47.44 tok/s including prefill and HTTP.
- With both `da2` drafts at 256 prefill rows, `43224` achieved 40.4% reasoning acceptance against `mix` at 35.2%. With `agent` at 512 rows, `32223` (Q3_K at the first and last draft blocks) reached 40.2% against 35.7% for `mix`. Draft changes produced different continuations and lengths. This is not fixed-token attribution or an equivalence guarantee.
- Switching used short SoloSpec probes only after low measured reasoning rates, with a minimum dwell and cooldown. The 45 fused probe rounds managed 18.32 tok/s. An alternative rolling width threshold also lost to the existing policy on `mix` (50.04 vs 51.50 reasoning tok/s). Neither is enabled. A separate small Pi edit with the gated n-gram shortcut verified two full copied blocks, cutting decode from 1737 to 1714 ms at identical output; not a general speedup claim.

## Original local HTTP measurements, 2026-12-21

RTX 3060 SM86, i5-12400, 16 GiB. Single local runs, not a distribution. `/completion` with G06 synthetic tokenized prompts, greedy, one warmup, 128 uncached input tokens per task. The API reports `(predicted_n - 1) / predicted_seconds`. Emitted rates below count all generated tokens as G06 does. Aggregates divide summed counts by summed times. These are not chat-agent rates.

| Mode | Code API tok/s | Three-domain API tok/s | Three-domain emitted tok/s | Commit/round | Proposal ms/round | Verify ms/round | Peak RSS / NVML used MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary, 64 | 16.55 | 16.53 | 16.79 | 1.00 | 0 | 59.55 | 1125 / 11629 |
| DFlash da2, 64 | 134.66 | 106.28 | 107.96 | 9.60 | 10.52 | 77.34 | 3286 / 11745 |
| DFlash da2, 128 | 139.46 | 118.19 | 119.12 | 10.67 | 10.58 | 77.94 | 3286 / 11745 |
| SoloSpec, 64 | 33.77 | 37.01 | 37.60 | 3.20 | fused | 83.70 | 1156 / 11409 |
| Switching trial, 64 | 118.53 | 58.99 | 59.93 | 5.82 | 5.47 | 88.98 | 3678 / 11559 |
| Combined trial, 64 | 117.18 | 83.07 | 84.39 | 8.73 | 10.79 | 89.62 | 3680 / 11559 |

- The 128-output DFlash requests took 1.135, 1.453 and 1.311 seconds end to end for code/math/QA, or 98.49 emitted tok/s including prompt processing and HTTP. Free-form prose at the same length measured 23.99 API tok/s. Round timings exclude draft feature injection from proposal and include target sampling on GPU in verification. SoloSpec proposal work is inside verification. The combined and switching trials used the 43224 draft plus the F16 adapter with 156 spills, 9625 MiB arena and host selection. When DFlash chose its short width, both trials used four verification candidates and nine additional mask rows (14 rows including the anchor). Switching reused the SoloSpec proposal for up to two rounds. Combined replaced the first low-confidence disagreement and suffix using the previous joint output, then verified the single resulting prefix. Seven replacements on prose, none on the three short structured tasks. Neither trial beat DFlash alone, so neither is shipped.
- At 32,768 populated tokens, 262144 capacity with `mix` reached 900.71 pp/s, retrieved 724913 and repeated the answer with all 32768 prompt tokens cached. Full capacity with `43224` reached 757.31 pp/s on a fresh 32768-token coding request, 149.05 API decode tok/s (64 tokens, 16 commits/round) and 152.83 on repeat. Cold HTTP wall time 43.703 s, cached 0.436 s. 6917.62 MiB pinned KV, 229.59 MiB GPU KV, 1827.38 MiB pinned weights, 47.49 MiB staging. Peak RSS 10370 MiB, minimum MemAvailable 4252 MiB, 11663 MiB NVML used and 247 MiB free. NVML excludes driver-reserved memory; 12288 minus free is 12041 MiB. Measurements sampled approximately every 250 ms. No 1M server population claim: the [original G06 report](../research/glimmer/g06/REPORT.md) remains the full-population evidence.
- Greedy code/math/QA matched ordinary 192/192 at 64 outputs. The 128-token prose run reproduced the G06 mismatch at zero-based index 86 (4089 vs 21853). Switching the batch-one projection kernel to ZipVerify throughout, including final prefill projections, moved the first mismatch to index 39, not a fix; removed. This ablation does not isolate attention, activation quantization or accumulation order. Use `base` for ordinary decoding; do not assume universal speculative equivalence.
- Verified health, model listing, SSE, non-streaming reasoning and content, tool calls, sampled-to-greedy transitions, disconnect cancellation and next request, a repeated prompt crossing 2048, prefix extension, and capping a 4090-token prompt to six output tokens at 4096. A 4096-token prompt returned HTTP 400. Server components passed 64 tests, 281 assertions. No Windows or full cross-architecture model sweep.

### Local verification research (not a release)

See [G07](../research/glimmer/g07/REPORT.md) for the teacher replay, matched reasoning/story prompts and populated-context regression commands, and [G09](../research/glimmer/g09/REPORT.md) for the final v0.10.2 BasinKV isolation, FFN `SPLITS=1`, exact-size promotion, and `4K -> 524K` `mix:512` scaling results. For reference output use `--glimmer-mode base` with a fresh prompt. For experimental ordered verification on SM86 (`-c 4096`, `da2`, or row-0 parity under BasinKV), set both `G04_ZV_ORDERED=1` and `GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1` before starting the server. These are opt-in diagnostics, not a general guarantee of output equality. Native Q4 KV probes matched all ordinary logits, and BasinKV F16 row-0 matched bit-exact (`max_abs=0.0`); multi-row BasinKV still differs because `submit_lookahead_f32` refreshes sparse blocks per ordinary step. Leave both unset for the normal agent profile.
