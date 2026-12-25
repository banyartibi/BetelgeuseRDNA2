# G10/G11: Glimmer IQ3_XXS + hybrid residency, Pulsar audit, dynamic projector, speculative tuning

Local RTX 3060 12 GiB SM86, i5-12400, 16 GiB DDR4. Worktree `~/Betelgeuse-g10`,
branch `research/glimmer-g10` off `main` @ `ffc1b4429`. No target requantisation.
G09/FQ4 production path (`build-glimmer-rc1`) untouched; FQ4 mode in this build
is regression-tested below.

## Phase A: IQ3_XXS audit (`logs/audit_iq3.txt`, `logs/audit_others.txt`)

`~/Models/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` (11,285,113,248 B, 731 tensors,
arch `muse-glimmer`, 52 layers, 6656/19968, vocab 202048, ctx 1,048,576):

| type | tensors | elements | payload | BPW |
|---|---:|---:|---:|---:|
| IQ3_XXS (18) | 312 | 24,986,517,504 | 9,565,151,232 B | 3.0625 |
| Q4_K (12) embed+output | 2 | 2,689,662,976 | 1,512,935,424 B | 4.5000 |
| Q8_0 (8) attn_k/v | 104 | 177,209,344 | 188,284,928 B | 8.5000 |
| F32 (0) norms | 313 | 1,404,416 | 5,617,664 B | 32.0 |

File BPW 3.2411 vs FQ4_G256 4.1304. No DFlash/assistant tensors in target
(no `fc.weight`, selector, nextn; arch is plain `muse-glimmer`); draft is the
separate existing GGUFs (`43224`/`mix`/`32223`/... in `~/.cache/glimmer-g05/`).
Tokenizer tokens/merges are byte-identical to FQ4; `tokenizer.ggml.pre` differs
(`inkling2`/GPT4O vs FQ4 `llama-bpe`/LLAMA3): measured identical tokenisation
on code/CamelCase tests, differs on contractions (14 vs 17 tokens on the
test sentence). IQ3 file was left as-is.

Native baseline (llama-bench diagnostic only): tg 25.5 tok/s, pp512 729 pp/s,
pp16 (batch16 MMQ) 209 tok/s = 76ms/round at ngl 99.

## Phase B: Pulsar entropy audit (`scripts/glimmer/g10/entropy_*.py`)

IQ3_XXS block (256 weights, 98 B): fp16 `d` (16 b), 64 grid indices (512 b),
8x aux32 (256 b: per-32 local scale `ls` 4 b + 4x7 b sign codes).
Measured over the full corpus / 52-tensor stride sample:

- grid marginal H = 7.786 bit/sym; H(grid|ls) = 7.706; H(grid|ls,prev) = 7.70
- ls H = 3.36 bit (raw 4); sign codes H = 7.000 bit (uniform, incompressible)
- d joint H = 9.61 bit/block (raw 16)
- Independent sum 2.96 BPW; conditional bound ~2.94 BPW. Per-tensor grid H
  mean 7.786 (min 7.71). zlib separated streams: 3.00-3.01 BPW.

**2.5-2.7 BPW is not achievable byte-exact** for IQ3 orientations; no extra
quantisation was applied. Implemented v1 Pulsar (`pulsar_pack.cpp`): global
canonical Huffman grids (avg 7.80 bit), raw aux/d, 32-row segment tiles.
Full artifact `~/.cache/glimmer-g10/Muse-Glimmer-IQ3_XXS.pulsar`:
9,431,488,640 B, **3.0197 BPW** (saving 127 MiB vs raw IQ3 payload),
verified **0 mismatches over 9,565,151,232 bytes** (`logs/pulsar_verify_full.log`).

## Phase C: fused kernels (standalone benches, `bench_iq3*.cu`, `bench_pulsar.cu`)

Per-tensor (ffn_gate 19968x6656, 48.5 MiB) results:

| kernel | batch1 | batch16 |
|---|---:|---:|
| native MMQ (llama-bench pp16 aggregate) | 39ms/tok (full model) | ~0.34ms/unit |
| spill dp4a direct (`bench_iq3`) | 0.336ms (151 GB/s) | 4.0ms |
| spill panel dp4a (unpack+GEMM) | - | 2.30ms |
| mma.s8 shared-panel (`bench_iq3mma`) | - | 0.489ms |
| mma.s8 ZV-style (`bench_iq3zv`) | - | 0.547ms |
| Pulsar Huffman fused (`bench_pulsar`) | 3.32ms | 5.27ms |

All custom kernels are bit-accurate vs raw dequant (max_abs <= 1e-6 vs direct
kernel; <=0.005 vs float dequant). Ablation: decode-only 0.524ms vs mma-only
0.195ms — decode/load wavefronts dominate custom kernels. **None beats native
MMQ at batch16; Pulsar/custom paths are retained only for spilled tensors**
(panel path) and as research artifacts. This mirrors why FQ4 needs ZipVerify:
its MT12+mma path reaches ~65ms/round at batch8, while generic MMQ conversion
is the IQ3 bottleneck (~76ms batch16, ~104ms batch8 in server traces).

## Hybrid IQ3 production path (default for IQ3 in bel-glimmer)

`tools/server/glimmer/glimmer.cu` + `src/llama-graph.cpp` (magic `0x47313049`):
resident tensors stay native (loader CUDA buffers, tuned MMQ/MMVQ); a GGUF-meta
spill plan (VRAM budget incl. draft/basin/compute/headroom 256 MiB) pins the
remainder host-side with the DMA ring + decode-phase promotion (256 MiB guard).
Spilled tensors use the panel kernels above. FQ4 path unchanged.

## Phase D/G11: speculative tuning

Trace (agent, margin 0.25): proposal 10.6ms, verify 102.5ms (w8 103.8 / w16 91.5),
other ~1ms. Verify is batch-independent (conversion/memory bound): batch16
MMQ is cheaper than batch8. Basin cost ~0 (async), spill cost ~13ms per 300MiB.

- `G11_DFLASH_MARGIN=0` (always width 15): full G07 suite agent@262K
  **24.30 -> 27.41 tok/s** (verify 91.2ms all-width16). Env override kept;
  default remains 0.25 for FQ4. Recommended for IQ3 (see launch commands).
- Draft sweep on agent (reasoning subset): mix and 32223 >= 43224; 43224 is
  the largest draft (most spill). Agent+mix also has the smallest spill
  (249 MiB) via ubatch512/promotion.
- Ngram stacking (`--glimmer-ngram`, agent): Java DTO task reasoning-off:
  ngram rounds 65.9 tok/s vs dflash rounds 107.0 tok/s; net neutral
  (104.9 vs 103.2 tok/s, different trajectories). **Leave ngram off.**

## Dynamic GPU projector (`--glimmer-mmproj-mode cpu|gpu|dynamic|auto`)

Target+draft tensors are grouped into per-layer owned CUDA buffers (IQ3) /
draft model+ctx is released wholesale (FQ4, MT12 arena is monolithic).
At first uncached image: sync, evict draft (+target groups for IQ3) until
free >= projector_file + 640MiB, load transient GPU projector, encode the
whole remaining batch, copy embeddings to a host cache keyed by
SHA-256 chunk id + preprocessing params, release projector and restore
residency (draft KV preserved via scheduler invalidation / state save),
then resume prefill. CPU mctx stays resident for preprocessing; any failure
falls back to CPU encode. Telemetry/dashboard expose real phases
(preprocessing/evicting/loading/encoding/unloading/restoring) with backend,
image i/N, tokens, elapsed, per-phase totals/lasts, VRAM free — no fabricated
progress (mtmd exposes no per-block progress).

Measurements (packed projector, 1660MB file):

| workload | CPU projector | permanent GPU | dynamic GPU |
|---|---:|---:|---:|
| 256 tok encode | 11556ms | 399ms | 383ms (+evict 36ms, load 1200ms, restore 603-1011ms) |
| ~1024 tok encode | ~40s (user baseline) | ~1050ms class | 1056ms (+load 1307ms, restore 377-603ms) |

Dynamic total for ~900-1024 tok image: **~3.0s** (vs ~40s CPU). Repeat image:
cache hit, no swap. Multi-image request: one swap, both correct.
Dynamic-GPU embeddings are **bit-identical to permanent-GPU** (max_abs 0.0);
CPU-vs-GPU cosine 0.9886 (upstream kernel difference), same text answers.
Text throughput in dynamic mode matches non-dynamic (reasoning subset).

FQ4 dynamic with last-layer spill (da2@1M, 43224, default 4 layers): the
monolithic MT12 arena holds k/v/ffn_gate/ffn_down for the last four layers
(48-51) in separate GPU buffers; their attn_q/attn_gate/attn_output are
already host-pinned. At the first image those buffers are copied to host
pinned and freed (~751 MiB allocated, ~695 MiB packed), the draft is
released, and the projector loads/encodes on GPU; after the encode the
buffers are re-uploaded and the draft restored. The linear arena is
compacted at init by the same ~695 MiB. With 0 layers the old fallback
remains (1711 MiB free < 2223 needed) and one swap attempt is wasted.

FQ4 896px red image (1194 image tokens), greedy:

| | CPU projector | dynamic GPU (4 layers) |
|---|---:|---:|
| image encode | 54196ms | 1211-1230ms |
| prompt_ms | 56233ms | 6049ms |
| wall | 57.15s | 7.24s (6.79-7.24s across runs) |
| swap phases | - | evict 229-235ms, load 1045-1261ms, restore 1129-1312ms |

448px green (424 tok): CPU 14.64s / 11503ms encode; dynamic 3.49s / 214ms.
448px red: CPU 14.71s / 11777ms; dynamic 5.49s / 380ms. Dynamic evict0
fallback (448 green): 14.64s / 11503ms, CPU.
Text after an image is bit-identical to the no-image baseline and decode
speed matches: math prompt hash 0a9bd544..., 48.8-49.1 tok/s vs 48.9
baseline. The four layers are restored before the target prefill resumes,
so their importance does not affect output; the cost is the swap per distinct
image (repeat images hit the embedding cache). Host RAM peaks ~695 MiB higher
during the swap for the pinned copies.

### Multi-image GPU batch bug (fixed)

The GPU encode path accumulated all remaining media chunks into one mtmd
batch. If adding the next chunk failed because the batch was full, the code
treated that as an encode failure and fell back to CPU even though the
accumulated batch was valid. Fixed by stopping the batch add and encoding
the chunks that fit; the remaining images are encoded in subsequent GPU
batches and hit the embedding cache.

Reproduced with 3-4 images before the fix: 63.2s wall / 61.6s prompt, one
CPU encode and a "dynamic GPU encode failed" line. After the fix: 11.8s
wall / 11.4s prompt, 0 CPU encodes, 2 GPU encodes, 2 cache hits, correct
answer "Red, red, red, green", no failure line. The large 372k-token /
25-image prompt still pays the prefill cost; this fix removes the separate
CPU forcing caused by the batch-full bug. If a real encode OOM remains,
lower `--mtmd-batch-max-tokens` (default 1024) or raise
`G11_FQ4_EVICT_LAYERS` (6-8) for more headroom.

### FQ4 dynamic OOM / SIGSEGV on later images (fixed)

A later image could need an ~862 MiB GPU encode graph after the projector
load. With 4 evicted layers and the old f_mib+640 prepare headroom, only
~160 MiB remained, the allocation failed, and the process segfaulted
instead of falling back. The default FQ4 eviction is now 8 layers, the
FQ4 prepare headroom is f_mib+1200 (old +560), and a pre-encode check
requires >=1024 MiB free after the GPU projector load; if not, it restores
and falls back to CPU cleanly instead of crashing. A `vram_free_mib()`
helper exposes the free memory.

Tested with the default: normal text is identical (hash 0a9bd544...) at
49.1 tok/s (no decode slowdown). Dynamic 4 images: 13.15s wall / 12.82s
prompt, 0 CPU, 2 GPU encodes, correct answer, evicted 1502.8 MiB,
free 3078.9 vs needed 2783. A second request with 3 new images: 12.5s /
12.34s, 0 CPU, 5 cumulative GPU encodes, correct answer, no OOM/crash.
Post-restore free is tight (~87 MiB); if a new shape still OOMs after
this, lower `--mtmd-batch-max-tokens` or set `G11_FQ4_EVICT_LAYERS` to
10-12. The pre-encode check should convert an encode OOM into a CPU
fallback rather than a crash.

### FQ4 big-batch OOM / elastic split (fixed)

The 189k/25-image run OOM'd inside the mtmd encode of a ~1024-token batch:
after the N=8 evict/projector load the free was ~1488 MiB, below that
batch's graph. N>8 layer spill was tested but breaks the normal 1M text
(N=12/16 OOM normal decode/init), so N=8 is kept as the normal-safe spill.
Big batches (>768 tokens) now re-prepare with the N=8 all-evict headroom
(needed f_mib+1400, logged 2983) and encode in <=512-token sub-batches;
small batches stay single. Normal N=8 text is unchanged (hash
0a9bd544..., 48.8 tok/s); 4 images 12.9s / 0 CPU / 2 GPU; the fixed
binary completed a 176,591-token / 25-image request with 25 GPU / 0 CPU
encodes, no OOM, and the big re-prepare/split logs. The pre-elastic binary
OOMs at 19/25 as in your log.

### Whole fix: 256-token sub-batches + CPU last resort

The 512-token sub-batch still OOM'd, so the split threshold is 256. If the
free VRAM is below ~1100 MiB before a sub-batch, the batch/request falls
back to the CPU projector instead of letting ggml abort. Regression:
176,591 tokens / 25 images completed with 25 GPU / 0 CPU encodes, no OOM
(wall 324.86s, prompt 320.5s; big re-prepare needed 2983), and 4 images
14.53s / 2 GPU / 0 CPU / correct. The CPU last resort was not needed in
these runs; it is the fail-safe if the free is below the 256 reserve.

## Results tables

G07 suite (`bench_chat.py` default caps, greedy, decode tok/s):

| prompt | FQ4 G09 agent | IQ3 agent mix m0.25 | IQ3 agent mix m0 | IQ3 da2@1M 32223 |
|---|---:|---:|---:|---:|
| story | 25.94 | 17.2 | 20.1 | 16.3 |
| math | 43.26 | 30.3 | 37.3 | 30.3 |
| conversation | 25.16 | 17.7 | 19.2 | 16.4 |
| debug | 29.75 | 21.2 | 26.0 | 22.0 |
| rust | 62.32 | 33.7 | 32.8 | 26.4 |
| python | 53.12 | 37.2 | 33.7 | 27.5 |
| plan | 36.89 | 22.2 | 24.6 | 22.2 |
| tool | 95.56 | 82.4 | 85.6 | 89.1 |
| followup | 37.87 | 25.2 | 33.3 | 28.8 |
| **agg** | **36.66** | **24.30** | **27.41** | **22.89** |

Java DTO task (user prompt, temp0): reasoning-on IQ3 agent 86.8 tok/s;
reasoning-off IQ3 agent 103-105 tok/s (3578-4065 tok, completed) vs
user-reported FQ4 reasoning-off 154 tok/s.

Long context (validate_server, IQ3 da2@1M basin4): 32K key retrieval passed
(415 pp/s cold, cached repeat 15ms). 128K+ populated runs were not completed
in this session (prefill ~415pp/s legacy panel path for spilled tensors;
native resident prefill is ~700pp/s class). Context capacity 1,056,768 is
configured and allocated (BasinKV WHT4 host tier 3536MiB at 1M).

## Launch commands

Fastest validated (agent, 262144 cap, IQ3 + dynamic):

```bash
"$HOME/Betelgeuse-g10/build-glimmer-g10/bin/bel-server" \
  -m "$HOME/Models/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf" \
  -c 262144 --parallel 1 --host 127.0.0.1 --port 9931 \
  -a Muse-Glimmer-1.5-30B --glimmer-mode agent \
  --glimmer-draft "$HOME/.cache/glimmer-g05/mix.gguf" \
  --glimmer-basin 8 --repeat-penalty 1.08 \
  --mmproj "$HOME/.cache/glimmer/mmproj-Muse-Glimmer-1.5-30B-packed.gguf" \
  --glimmer-mmproj-mode dynamic --reasoning-effort xhigh
```

1M-preserving variant: `-c 1056768 --glimmer-mode da2
--glimmer-draft ~/.cache/glimmer-g05/32223.gguf --glimmer-basin 4`
(otherwise identical). Set `G11_DFLASH_MARGIN=0` in the environment for the
always-width-15 behaviour measured above (agent numbers). FQ4 @1M
(da2, 43224, basin4) now uses dynamic with the last-layer spill: add
`--glimmer-mmproj-mode dynamic` and drop `--no-mmproj-offload`.
`G11_FQ4_EVICT_LAYERS` defaults to 4 (layers 48-51); set 0 for the old CPU
fallback or a lower value if the model/VRAM changes. This needs the G10
build (rc1 rejects the dynamic flag); IQ3 dynamic works as above.

Logs: `logs/` in this directory. Reproduce benches:
`scripts/glimmer/bench_chat.py`, `scripts/glimmer/validate_server.py --long`,
`scripts/glimmer/g10/bench_iq3.cu`, `bench_iq3mma.cu`, `bench_iq3zv.cu`,
`bench_pulsar.cu`, `pulsar_pack.cpp` (build: `c++ -O3 -Iggml/include
-Iggml/src -Iinclude scripts/glimmer/g10/pulsar_pack.cpp -L<build>/bin
-lggml -lggml-base`).
