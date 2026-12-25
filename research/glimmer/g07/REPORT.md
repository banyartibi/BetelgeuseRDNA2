# G07: Glimmer correctness and sustained chat, initial v0.10.2 investigation

Local RTX 3060 12 GiB SM86, i5-12400, 16 GiB single-channel, Linux CUDA 13. Starting tree `6ead97b5e` on `main`. No release. No target repacking change, new target precision, weights, private sessions or raw traces in this report.

## What changes the answer?

`G06_TEACHER` saves ordinary logits, starts again with the identical prompt and compares all 202048 logits at every reachable prediction. It commits only the ordinary prefix even after different predictions. `da2` uses the real draft and rolls back suffixes; `fixed8` supplies the ordinary tokens in blocks of eight without rejected rows. Positions are zero-based next-token indices; the prompt prediction is checked separately. This tests common prefixes, not free-running similarity.

Original G06 paging prose, pp=128, tg=128, 43224, Q4_0 native KV, CPU argmax, 127 predictions after the anchor:

| Arithmetic | Attention | First logit difference | First greedy difference | Differences (da2/fixed8) | da2 verify ms |
|---|---|---:|---:|---:|---:|
| Original ZipVerify | default | 1 | 86 | 2/2 | 72.51 |
| Original panel G03 | default | 1 | 39 | 3/3 | 175.25 |
| Original ZipVerify | canonical rows | 1 | 39 | 1/1 | 70.79 |
| Original panel G03 | canonical rows | 3 | 39 | 3/3 | 176.76 |
| Rounded G03 | canonical rows | none | none | 0/0 | 172.74 |
| Ordered ZipVerify | canonical rows | none | none | 0/0 | 77.35 |

- At 86, ordinary token 4089 vs 21853 scored 13.178710 vs 12.859593. Original ZipVerify scored 12.663004 vs 12.997794, identically in both schedules. A 0.654 margin change is not a near tie. This happens without a cold tier, rollback or a cache restore.
- A temporary first-row projection probe found identical layer-0 input and G32 codes/scale pairs, but max Q difference 1.91e-6 and K difference 2.86e-6. The input to the first attention output projection differed by 0.022698 with 115 of 128 activation blocks changing codes. With single-row vector attention the input delta dropped to 1.79e-6 and zero blocks differed there; one block already differed by FFN-down. Replaying each row with ordinary GEMV alone still diverged; adding canonical attention gave zero logit difference on 128 predictions. No change to the model's fractional offsets.
- SM86 SASS showed GEMV rounds scale times integer dot then fuses the offset term. G03 could contract in the opposite direction. ZipVerify additionally consumes subblocks 0,2,4,6 then 1,3,5,7 and combines four partial sums. The ordered kernel buffers even subblocks, explicitly rounds the dot and uses one ordered K reduction. The opt-in CUDA attention path keeps the one-query vector kernel and split policy on 128-wide GQA-16 Q4_0 heads instead of switching to batched MMA.
- The same ordered test on paging prose starting at 2040 crossed SWA=2048 with all 64 predictions and all logits matching in both schedules. At **4096 populated with INT8 BasinKV forced on**, first logit drift was at 1 (max abs 0.45858 there), first greedy difference at 20, 4/64 mismatches adaptive and 5/64 fixed. Global layers assemble F16 hot KV and provisional tails, not Q4_0 vector attention. Isolate F16 MMA query tiling and the transition from provisional to committed KV before attributing this to sparse selection. The 8192 hot capacity was not exhausted. Ordered mode is not a universal parity guarantee.
- For the ordinary reference use `--glimmer-mode base`, no draft, greedy, fresh prompt (`cache_prompt:false`), matching context/KV configuration. Different prefill chunking and reuse can still change the prefilled state. Ordered short speculation is experimental, not a replacement for the reference.

## Performance

One warmup followed by nine greedy localhost requests, `agent`, `mix`, `-c 262144`, trace enabled, no lookup, synthetic public prompts in `scripts/glimmer/bench_chat.py`, no changes to thinking budgets. Baseline versus the activation layout change, **not** ordered mode. The response fingerprints (reasoning, content, function names/arguments) matched on all nine requests. Rates use emitted count divided by total decode time, not the API's n-1 convention. No confidence interval from one pair.

| Workload | Tokens | Baseline tok/s | Layout tok/s |
|---|---:|---:|---:|
| Lighthouse story, low | 768 | 24.73 | 24.95 |
| Die overshoot, high | 768 | 38.29 | 38.64 |
| Conversation, low | 384 | 23.72 | 23.17 |
| Debugging, high | 512 | 37.48 | 38.08 |
| Rust, low | 640 | 65.41 | 64.07 |
| Python, low | 512 | 47.39 | 48.17 |
| Migration plan, high | 512 | 30.72 | 31.36 |
| Required tool, low | 78 | 92.40 | 93.16 |
| Tool follow-up, low | 384 | 44.09 | 44.95 |
| All | 4558 | 35.67 | 35.89 |

Total HTTP wall 131.46 -> 130.71 s, decode 127.77 -> 127.00 s, prompt 3.66 -> 3.68 s. The follow-up reused 756/798 tokens, 217 -> 220 ms prompt time. Plan plus tool pair: 974 tokens, 37.14 -> 37.89 tok/s. These are not private Pi replays. Round phase groups: reasoning 35.74 -> 36.25, natural language 25.52 -> 25.52, source 59.68 -> 59.30 tok/s. Mixed rounds are transitions. Round p10 12.39 -> 12.55 tok/s. These differences are small; the conversation and Rust regressions are included. No general speedup claim.

1538 rounds, 2.96 committed/round, 3020 matches / 12478 offered for both. Proposal 11.65 -> 11.64 ms and verification 70.30 -> 69.76 ms. Of 1324 short rounds only 2.25 tokens/round committed on average; 214 wide rounds committed 7.38. Matches/offers by position 1..7: 67.10%, 38.49%, 23.54%, 15.60%, 10.86%, 8.52%, 6.76%. Positions 8..15 on the wide subset only: 35.98%, 33.18%, 27.57%, 21.96%, 19.63%, 17.29%, 14.95%, 12.62%. Unused and terminal suffixes count as offered. Candidate post-run NVML 11709 MiB used, process high water 5262 MiB RSS and host available 9390 MiB at the end. Minimum free reported by the engine at request ends was 179 MiB; not a continuous peak measurement.

The new layout stores both 16-byte MMA operands across tokens and separates scale pairs in the same buffer. Two isolated A/B/B/A kernel runs on layer 0 and a 32768-row head slice measured zero output difference, around 5% lower eight-row FFN time. Much less reaches the client. The default policy still spends a full target round per disagreement.

An eight-row best-first DFlash lattice tree replaced low-confidence tail positions with alternative prefixes. A temporary forced replay using the same target IDs on seven 256-token blocks cut 569 -> 529 rounds and 47.70 -> 44.79 s, but the target disagreed at 68/1792 positions compared with linear verification. Free-running hashes also changed. The trial is removed. That timing is **not** a valid output-equivalent speedup. Before retrying, compare every branch against a linear replay with the same logical positions, KV rows, attention reductions and committed features.

## SoloSpec decision

**Keep as a lower-memory fallback, not the default and not a training project yet.** Same 262144 capacity, same six prompts (story/math/conversation/Rust/tool/follow-up), same 256 cap and 1358 emitted tokens: `agent mix` 38.14 tok/s, 38.23 s HTTP vs `solo` 20.22 tok/s, 69.56 s. Free generations, not identical token sequences. On all nine capped SoloSpec turns (2126 tokens), reasoning 21.37 tok/s, natural language 17.61, aggregate 20.73, 1.82 commits/round at 86.46 ms verification. The smaller adapter does not make a 14-row backbone pass cheap. At 86.46 ms even 35.89 tok/s needs more than 3.10 commits per round including overhead.

- `solo` packed target on device 10594.92 MiB, pinned 842.31 MiB, free after request 578.94 MiB. `agent mix` 9609.84 MiB before promoting typically 36 gates (at most about 427 MiB more), pinned 1827.38 MiB. Both still stream weights. No other GPU workloads. `solo` does not use the agent's dynamic promotion or DFlash KV.
- A temporary one-pass pilot compared depth 4 (14 rows) to depth 2 (8 rows) using the depth-4 continuation as teacher on five 128-token requests. Fewer rows reduced target time from about 86 to 70 ms, but commits/round fell 1.95 -> 1.75. Forced rate 22.33 -> 24.53 tok/s, 27/640 depth-2 disagreements with depth 4. Math 31.16 -> 30.46, story 20.62 -> 22.24. This is a scheduling experiment, not a new default or adapter improvement.
- Populated record filler plus the story prompt, 96 tokens, depth 4 then forced depth 2 on its cached prefix: at 4096, 24.65 / 26.42 tok/s (87.11 / 71.71 ms verify), 5 disagreement positions. At 32768, 23.94 / 25.54 tok/s (87.70 / 72.76 ms), 2 disagreements. Cold prefill 5.40 / 43.54 s respectively. Contexts changed the continuations, so compare per-round costs, not retention of a fixed sequence. No SoloSpec million-token claim.
- [The paper](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf), sections 3.3 and 3.6, and [NVIDIA's SGLang one-pass integration](https://github.com/NVlabs/SoloSpec/tree/main/serving/sglang_qwen38_onepass) distinguish soft top-k carry from selecting tokens after a rejection. The latter implementation scores a tree with a trained head. [Upstream PR 35316](https://github.com/ggml-org/llama.cpp/pull/35316) packs 3d+2 rows in one pass; this fork verifies d+1 causal rows and uses 2d+1 provisional masks. [Oneiron's CUDA runner](https://huggingface.co/oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-GGUF) instead describes 8 causal, 4 sibling and 12 draft rows without carry. The local F16 SHA256 `45054cbd7390eecbcb4d06994cc46065415a27d9c06d97c5d75bda0dffbe2903` matches. Neither copying the rejected suffix nor switching every time DFlash is uncertain is supported by these results. Prior hybrid trials paid for more rows and/or both drafters on the hardest tokens.

### Continued training

[Original FP32 PEFT checkpoint](https://huggingface.co/oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-MLX/tree/87ebe3d491e56faa3f8abd901bf021ecfd0cd987): `adapter_model.safetensors`, Apache-2.0 with NOTICE, target usage policy separate. Card/config: step 1800, one-pass width 12, mask 201818, rank 64, alpha 128, dropout 0, q/k/v/o across 52 layers, about 117.6M parameters. The complete original optimizer schedule and corpus were not verified. The public [trainer](https://github.com/NVlabs/SoloSpec/blob/main/train/solospec_train/train.py) and [loss](https://github.com/NVlabs/SoloSpec/blob/main/train/solospec_train/loss.py) implement online frozen BF16 training, FP32 LoRA, AdamW, expected-length and decayed cross-entropy objectives. [Model Optimizer recipes](https://github.com/NVlabs/SoloSpec/blob/main/docs/TRAINING.md) also cover offline target continuations. These are not a ready native MT12 Glimmer backward implementation.

FP32 adapter, gradients and two Adam moments alone are about 1.75 GiB. The approximately 11.17 GiB packed projections alone already exceed the remaining GPU budget, before embeddings, activations, KV and CUDA overhead. Checkpointing does not fix weight residency. CPU optimizer offload is not a frozen-weight input-gradient implementation. No paid or remote job, no training steps, no measured training speed or quality claim. If revisited, first cache exact ordinary target continuations and layer inputs locally, train only a late adapter subset with short blocks and microbatch one, bound the step count, and compare held-out acceptance length and end-to-end time on unseen prompts. A soft carry or expected-length target additionally needs teacher distributions, not just token IDs. Keep private data local. Prefer fixing branch arithmetic and testing a width-matched inference schedule first.

## Reproduction and release gates

From the repo root, after building `llama-server` and `llama-cli` as in [the server guide](../../../docs/glimmer-server.md). Stop each GPU job before starting the next. Unset research overrides in normal service. The two environment variables below are experimental and both are needed for the native ordered comparison.

```bash
B="$PWD/build-glimmer-rc1/bin"
M="$HOME/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf"
D="$HOME/.cache/glimmer-g05"
S="$HOME/Models/Muse-Glimmer-1.5-30B-SoloSpec-F16.gguf"
OUT=$(mktemp -d)
BUILD_DIR=build-glimmer-rc1 OUT="$OUT" bash scripts/glimmer/g06/build.sh
G06_TEACHER=1 G06_ASSERT_PARITY=1 G05_GATE_SPILL=1 G04_ARENA_MIB=10040 G04_WARM_DF=1 G04_DRAFT_KV=q4_0 G04_DMA_SLOTS=4 \
  G04_ZV_ORDERED=1 GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1 \
  "$OUT/run" "$M" "$D/43224.gguf" 128 128 prose da2 121 128 6
```

Replace `128 128 prose` with `2040 65 prose` to cross SWA. Remove the two ordered settings and `G06_ASSERT_PARITY` to see default drift. For the failing BasinKV control, keep ordered settings, omit the assertion, add `G03_BASIN=8`, use `G04_ARENA_MIB=9625` and `4096 65 prose da2 156 128 6`. Leave `G05_GPU_PICK` unset to expose all logits. The teacher allocates (tg - 1) x 202048 floats on host; do not combine large tg with memory-constrained million-token runs.

```bash
# Each invocation is an alternative, not concurrent.
server() { "$B/bel-server" -m "$M" --parallel 1 --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B --temp 0 "$@"; }
server -c 262144 --glimmer-mode agent --glimmer-draft "$D/mix.gguf" --glimmer-trace 2>"$OUT/agent.log"
server -c 262144 --glimmer-mode solo --glimmer-solo "$S"
server -c 4096 --glimmer-mode base
G04_ZV_ORDERED=1 GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1 server -c 4096 --glimmer-mode da2 --glimmer-draft "$D/43224.gguf"
server -c 1056768 --glimmer-mode da2 --glimmer-draft "$D/mix.gguf" --glimmer-trace 2>"$OUT/long.log"
```

In another terminal while the selected server is running (use the same output directory):

```bash
python3 scripts/glimmer/bench_chat.py
python3 scripts/glimmer/rounds.py "$OUT/agent.log" --skip 1 --positions
python3 scripts/glimmer/validate_server.py --agent --tokens 128 --long
python3 scripts/glimmer/validate_server.py --populated 4096 16384 32768 131072 261120 --tokens 128
# Full-capacity da2 only, cold tests, may take over an hour in total:
python3 scripts/glimmer/validate_server.py --populated 262144 524288 1048576 --tokens 128
python3 scripts/glimmer/validate_server.py --populated 1048576 --task key --tokens 64
```

Check prompt counts, actual token fingerprints, free memory, repeated output equality and per-width milliseconds. The HTTP key probe uses one key; also rerun the continuous multi-needle and extension test in [G06](../g06/REPORT.md) against the new build before publication. Configured capacity is not population. No 128K, 256K, 512K or million-token revalidation in this pass. No release until full population, private agent testing and remaining numerical differences are reviewed.

## Final build checks

The activation byte check covered 2, 7, 8, 14, 16, 17, 31, 32 and 47 rows. The ordered CUDA comparison against rounded G03 passed for 6, 8, 11 and 16 rows across Q, gate, down and a head slice. The final native teacher rerun returned max absolute delta zero for both schedules, 77.77 ms adaptive / 75.77 ms fixed. The server passed `--agent --tokens 128 --long`, continuation/branch reuse, disconnect, streaming, tool and reasoning-off checks. The SWA code repeat was 158.46 API tok/s, 30/30 accepted. A separate 32768-token key prompt retrieved 724913, cold 887.36 pp/s, full repeat cache 14.13 ms.

`agent mix`, 128 output tokens, same code suffix. All three cold/repeat token comparisons passed. Different lengths produced different output fingerprints, so these rates are not fixed-output retention estimates.

| Populated | Cold pp/s | Cold HTTP s | Repeat prompt ms | Repeat emitted tok/s | Commits/round | Repeat proposal/verify ms |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 875.89 | 5.811 | 6.83 | 109.45 | 10.67 | 12.05 / 83.69 |
| 16384 | 882.85 | 19.635 | 11.76 | 121.45 | 11.64 | 12.24 / 81.71 |
| 32768 | 883.50 | 38.170 | 14.38 | 121.43 | 11.64 | 12.25 / 81.73 |

A later short chat recheck crossed midnight. The ATEM system date changed one token on every rendered single-turn input and output hashes changed. This was not counted as a matched comparison. `bench_chat.py` now pins `current_date` to 2026-12-21 by default. Re-rendering all seven prompts with that override reproduced the original input token lists exactly.

Final `/completion` with the unchanged pp=128 paging prose, `-c 4096`, 128 generated IDs: `base` 16.55 API tok/s, ordered `da2 43224` 25.29 cold / 26.69 cached API tok/s. All three selected 4089 at position 86 and returned the same full token-list SHA256 `7f4bdf84c98970f0484560caceb413c0fd3ba7c831023b3659c12cca5f72b40a`. The repeat restored 128/128 prompt tokens. This is a reference comparison, not an improvement against default speculative speed.
