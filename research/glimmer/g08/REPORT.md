# G08: SoloSpec carry and rejection coverage on SM86

Starting tree `e9ceeb86e`, RTX 3060 12 GiB, Muse Glimmer 1.5 30B FQ4_G256 and F16 SoloSpec. Single GPU job at a time. No training, release, changed target quantisation, attention, tree or KV semantics in the retained build. No full-population or ordinary parity claim. G07's BasinKV divergence is unresolved.

## Audit

- [NVIDIA paper](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf), sections 3.2.1, 3.3 and 3.6: soft carry is a shifted, renormalised top-k verifier distribution embedded before RMS, not a suffix of stale token IDs. Reported 2-4% acceptance-length benefit is not a Glimmer throughput result. [One-pass SGLang](https://github.com/NVlabs/SoloSpec/blob/main/serving/sglang_qwen38_onepass/qwen_onepass_runtime.py) uses verifier ancestry masks, a duplicate pending row for the recurrent lane, and a trained parent-conditioned scorer. LiteTree uses draft probabilities, hidden states and embeddings, not independent top-k enumeration. Its sampling-noise hedge is not needed for greedy replay. No matching Glimmer head was established.
- [Upstream 35316](https://github.com/ggml-org/llama.cpp/pull/35316) and this fork pack `3d+2`: at depth four, five causal base rows and nine bidirectional row-selective LoRA draft rows. Draft positions restart at anchor+1 and see the provisional block. The next four proposals start at physical row `5+committed`. No carry or sibling verification. The first draft logit is never selected; its hidden row still provides attention context. The last draft logit is only used after committing five. Do not just remove rows and assume equivalent arithmetic.
- [Oneiron reference](https://huggingface.co/oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-GGUF/blob/main/reference_muse15_onepass_np.py) confirms that shift. The [published fast setting](https://huggingface.co/oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-GGUF) instead uses V=8, S=4, D=12, no duplicate pending row, carry disabled. Training width 12 is not a request for local depth 12 (38 physical rows). The 24-row runner exceeds the current 16-row BasinKV verify buffer and cold SoloSpec output budget. Current placement: 10594.92 MiB packed on device, 842.31 MiB pinned projection spill, four DMA slots. Streaming overlaps compute; bytes do not establish stall time.

## Temporary experiment (removed)

For each verifier row `i=committed..3` in the five-row chain, exclude MASK 201818 and softmax the eight largest logits at T=1. Mix the corresponding raw 6656-wide token embeddings via the existing FQ4_G256 row decoder into draft slot `i-committed` of the next pass. Reset per request, leave remaining draft slots masked, and never commit draft KV. Used host raw-vector inputs for the whole pack. A no-carry raw-input control had zero greedy differences on the first 96 tokens of each prompt (four prefill anchors leave 380 tested predictions). No new tree or KV code.

Teacher-forced replay of baseline SoloSpec IDs, fresh prefill, same four 256-token prompts. Compare the next greedy prediction before forcing the reference ID. Instrument both arms for sibling coverage. The prefill anchor is not in the comparison; this is not a comparison to ordinary GEMV.

| Task | Baseline rounds | Carry rounds | Greedy disagreements / 255 | First (zero-based) | Baseline sibling hits |
|---|---:|---:|---:|---:|---:|
| Story | 161 | 160 | 17 | 75 | 58 |
| Math | 106 | 107 | 3 | 111 | 30 |
| Debug | 129 | 126 | 8 | 86 | 33 |
| Plan | 133 | 127 | 4 | 125 | 43 |

Forced totals: 529 -> 520 rounds, 46.113 -> 45.671 s, 1.936 -> 1.969 committed/round. The 32/1020 disagreements rule out claiming an equivalent speedup. A changed acceptance boundary can change batch arithmetic. This test does not isolate the numerical cause. The extra host selection and mixing also eat most of the saved time.

[Oneiron sibling layout](https://huggingface.co/oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-GGUF/blob/main/p124/cpp/solospec_spec.cpp): count only a first miss against the previous pass's aligned draft logits, excluding initial empty proposals and terminal rounds. Baseline depth-one ranks 2/3/4 caught 70/40/18; depth-two rank 2 caught 36. Total 164 hits over 529 rounds. These are alternative proposals, not verified tokens or saved rounds. Prioritise the two depth-one alternatives in the two spare rows of a 16-row tile. Test against a linear verifier with identical positions, masks, rollback and BasinKV before any default change. Selective training may help ranking, but this does not isolate an adapter defect from width or scheduling. No case to fund training yet.

## HTTP replay and retained optimisation

Greedy, fixed 2026-12-21 template date, 16-token warmup excluded, four G07 prompts with 256-token caps, SoloSpec, 262144 capacity, INT8 BasinKV. Prompt counts 186/185/203/183. One pair, no confidence interval. Weighted rates use emitted tokens / sum of decode time. Phase rates count whole trace rounds, with transitions separate. Not the full G07 suite.

| Metric | Original | Soft carry (removed) | Block selector (retained) |
|---|---:|---:|---:|
| Story low, tok/s | 18.39 | 19.32 | 18.36 |
| Math high | 27.89 | 24.91 | 27.90 |
| Debug high | 22.80 | 20.97 | 22.85 |
| Plan high | 22.18 | 24.70 | 22.22 |
| Weighted | 22.32 | 22.21 | 22.34 |
| Reasoning | 23.21 | 23.28 | 23.23 |
| Natural language | 16.28 | 17.13 | 16.26 |
| Round p10 tok/s | 11.56 | 11.49 | 11.57 |
| Rounds | 529 | 527 | 529 |
| Committed/round | 1.936 | 1.943 | 1.936 |
| Mean verify ms | 85.34 | 85.27 | 85.90 |
| Mean whole round ms | 86.706 | 87.462 | 86.644 |
| Mean non-proposal/non-verify ms | 1.367 | 2.193 | 0.746 |
| HTTP wall s | 47.081 | 47.274 | 47.058 |
| Host process high-water MiB | 3068.5 | 3169.2 | 3097.2 |
| Post-run GPU used MiB | 11331 | 11331 | 11331 |

The soft run changed all four response fingerprints and the phase mix. Not a matched speedup. Baseline and retained selector matched all four hashes (reasoning, content and calls), all 529 round positions, phases, widths and commit counts. Whole-round reasoning/prose tokens 902/100 in both vs 870/133 with carry. Positional prefix survival 48.77/22.50/14.37/7.94% before and after; carry 48.77/23.34/13.85/8.35%. Both baseline and retained needed 258 first-position matches and 42 full accepts. Proposal is folded into SoloSpec's forward; separate preparation under 0.001 ms. Endpoint readings are not continuous GPU peaks.

The host selector skips blocks with no improvement and rescans winning blocks in token order. A temporary 4000-case control against std::max_element covered ties, odd tails, nonfinite rows and MASK splits. Repeated 202048-value CPU scans took 194/195 us vs 85/86 us. The measured drop in residual time is real in this pair but verification varied in the opposite direction. No material end-to-end gain established. GPU-greedy DFlash is not changed.

## Java regression and reproduction

Exact wording in `scripts/glimmer/employee_payroll.txt` (remove only the file newline). Original vs retained `agent mix`, low effort, 458 prompt tokens, 2048-token cap reached in both runs. Same SHA256 `685b161e53742f1b5d673e1ecd65877c6181f56f320ea7d1eca9ce8454eef4ce` and same 220 round boundaries. 1743 source tokens at 152.80 -> 152.84 tok/s, 288 reasoning tokens at 34.75 -> 34.89 and 17 transition tokens. Weighted emitted rate 103.04 -> 103.23, HTTP 20.546 -> 20.511 s. Not proof of a finished or compilable program. No regression evident, not an acceleration claim.

From the repo root, start one server at a time. Use the same arguments and fixed date across builds. The removed experiment is described above, not selectable in production.

```bash
B="$PWD/build-glimmer-rc1/bin"
M="$HOME/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf"
S="$HOME/Models/Muse-Glimmer-1.5-30B-SoloSpec-F16.gguf"
server() { "$B/bel-server" -m "$M" -c 262144 --parallel 1 --host 127.0.0.1 --port 18089 -a Muse-Glimmer-1.5-30B --temp 0 --glimmer-trace "$@"; }
server --glimmer-mode solo --glimmer-solo "$S" 2>solo.log
# Alternatively, after stopping SoloSpec:
server --glimmer-mode agent --glimmer-draft "$HOME/.cache/glimmer-g05/mix.gguf" 2>agent.log
```

In a second shell, use `reasoning` with SoloSpec and `java` with agent:

```bash
python3 scripts/glimmer/bench_chat.py --url http://127.0.0.1:18089 --date 2026-12-21 --suite reasoning --cap 256
python3 scripts/glimmer/rounds.py solo.log --skip 1 --positions
python3 scripts/glimmer/bench_chat.py --url http://127.0.0.1:18089 --date 2026-12-21 --suite java --cap 2048
python3 scripts/glimmer/rounds.py agent.log --skip 1 --positions
```
