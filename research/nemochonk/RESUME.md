# Betelgeuse NemoChonk N01 - Pause & Resume Checkpoint

Current research: [N02 results and reproduction](N02.md). This file records the historical N01 state.

Paused on 2026-12-20 to prioritize Muse Glimmer INT4. No remote push was made. All completed implementations, measurements, regression tests, corpus files, and partial traces are preserved.

## 1. Branch, Commit, and Preserved Work

- Branch: `research/nemochonk-n01` (branched from `feat/nemochonk-nano` at `2c001ea98`)
- Base commit: `2c001ea98bfff3cac363a5663b33494f6657f1fa` (`feat/nemochonk-nano`)
- Checkpoint commit: `HEAD` on `research/nemochonk-n01` (this commit)
- Preserved read-only worktree: `~/.local/share/opencode/worktree/cc67a0/nemochonk-nano` (`feat/nemochonk-nano` @ `2c001ea98`, untouched)
- Preserved stash: `stash@{0}` (`wip: research/qwen4-native-heterogeneous before nemochonk N01` on `research/qwen4-native-heterogeneous`) - do not drop
- Build dir: `build-nemo/` (Ninja + `ccache`, Release, SM86, CUDA FA + Graphs, `LLAMA_BUILD_INKLING2_ENGINE=OFF`, `LLAMA_BUILD_SERVER=ON`, `LLAMA_BUILD_TESTS=ON`, `LLAMA_BUILD_UI=OFF`)
- Standalone tools compiled in `build-nemo/nemo-tools/`: `replay_cache`, `bench_nvme_mem`, `bench_compute`, `test_nemo_sentinel`, `test_layer_refs_ggml`
- Note: `bel-server` and `replay_cache` were just rebuilt with the two fixes below before pausing; the post-fix 2K probe was cancelled before execution.

## 2. Phase Status

- **Phase A - Correctness closure**: COMPLETE (except live end-to-end >2048-token sparse indexer smoke test, which was queued behind the 2K probe; unit-level `N_KV=2560` DSA indexer parity is verified).
- **Phase B - Hardware and memory accounting**: COMPLETE.
- **Phase C - Hardware microbenchmark suite**: COMPLETE (zero errors across all 24 `io_uring` runs).
- **Phase D - Expert routing trace ecosystem**: INFRASTRUCTURE COMPLETE, FULL COLLECTION PENDING. `NCT1`/`NCE1` opt-in binary tracing (`src/llama-nemochonk-trace.h`), hooks (`src/llama-context.cpp`, `src/llama-moe-cache.cpp`), exporter, comparator, 14-session disjoint corpus (75,850 est tokens), and collector (`scripts/nemochonk/collect_traces.py`) are ready. Full `train.nct1`/`val.nct1`/`test.nct1` collection has not yet been run.
- **Phase E - Cache replay and theoretical bounds**: TOOL READY (with Belady/LFU RAM-tier fix applied and rebuilt), RUN PENDING. Needs Phase D traces.
- **Phase F - Execution instrumentation and baseline architecture**: INSTRUMENTED AND PROFILED (`ov1_profile.json`, `phase_f_nodes.json`, `src/llama-nemochonk-trace.h` interfaces). `bel_nemo_trace_close()` bug fixed and rebuilt (not yet re-verified on `nodes.json`). Summary doc `phase_f_summary.md` not yet written.
- **Phase G - Prefill ecosystem**: `scripts/nemochonk/analyze_prefill.py` ready; NOT YET RUN. Live 2K/4K/8K cold/warm `pp/s` baselines pending.
- **Phase H - Astra N02 handoff**: DEFERRED until Phases D, E, G complete.

## 3. Verified Correctness Results (Phase A)

- **Tensor precision manifest** (`research/nemochonk/precision_manifest.{json,md}`, 1,048 tensors, 58,024,733,856 B GGUF, zero uncategorized tensors):
  - Category counts: `gdp=224`, `attention_or_gdp_proj=200`, `dense_ffn=40`, `wide_residual=245`, `router=56`, `routed_expert=56`, `shared_expert=56`, `moe_latent_projection=112`, `sparse_attention_indexer=56`, `embedding=1`, `output_head=1`, `output_norm=1`.
  - Direct byte-identical (BF16->BF16, F32->F32): **326/326** (0 mismatches).
  - Lossless BF16->F32 widening (bit-exact IEEE-754): **293/293** (0 mismatches).
  - Transformed vs FP64: **373** checked; only `blk.0.ssm_a.weight` (`-exp(x)`) exceeded `1e-6` abs (`max_abs=5.004e-05`, `max_rel=5.110e-08`, 1 F32 ULP).
  - Routed MXFP4 layout: `ggml_interleaved_16`, **647/647** experts (1,294 projections) byte-exact across all 28 MoE layers, including **all 512/512 experts (1,024 projections)** of Mistral layer 5 / GGUF block 3. Zero mismatches.
  - Companion `.qscale_weight` tensors (112 tensors): confirmed weights are true BF16 while `qscale_weight` are companion FP8 E4M3 scales (`med=2^-13`), so skipping them in `conversion/nemochonk.py` is correct.
- **512-expert top-10 & sentinel safety** (`scripts/nemochonk/test_nemo_sentinel.cpp`, PASSED):
  - 512-expert top-10 router: `id_mismatch=0`, `max_w_err=4.915e-08` (CPU) / `6.547e-08` (CUDA).
  - MXFP4 `mul_mat_id` `[768, 256, 512]`, `n_used=10`: `t=1..7` (MMVQ path) CPU vs CUDA `nmse=7.9e-15..8.8e-15`, sentinel-safe for `-1`. `t=8,16,32` (MMQ / `mmid.cu`) jumps to `nmse=4.9e-8..5.6e-8` and is **NOT sentinel-safe** for `-1` (`bad_zero=1024,1792,4352`). Safe today because `llama_moe_cache` caps `overlap_max_tokens=7` (`get_mmvq_mmid_max_batch(MXFP4, 86)`).
- **Layer-level reference parity** (`research/nemochonk/layer_refs.json`, original safetensors tensors from Mistral layer 5 / GGUF `blk.3`, experts `0` and `511`, GDP `T=8, R=3, H=24, D=128`, DSA indexer `N_KV=2560 > 2048`):
  - Router top-10 exact: `true` on CPU and CUDA (`logits_nmse`: CUDA `1.01e-14`, CPU `2.91e-06`, CPU `probs_max_abs=4.49e-04`).
  - Latent down/up & shared expert NMSE: CUDA `1.04e-14` / `2.59e-14` / `2.84e-11`; CPU `2.86e-06` / `5.14e-06` / `5.07e-06`.
  - MXFP4 expert 0 / 511 NMSE vs FP64 dequant (Q8_1 act quant): CPU `5.36e-05` / `5.75e-05`; CUDA `5.56e-05` / `4.95e-05`.
  - GDP recurrence: `chunk_vs_ref` CPU `1.17e-14` / CUDA `1.57e-14`; `chunk_vs_step = 0.0`; `state_vs_ref` CPU `6.30e-15` / CUDA `8.82e-15`.
  - DSA lightning indexer (`N_KV=2560`): `scores_finite_nmse` CPU `6.34e-15` / CUDA `6.04e-15`; `causal_violations=0`; `top2048_recall_min=1.0`.
- **E2E parity & ~0.026 logprob diff root cause** (`research/nemochonk/e2e_parity.json`, `research/nemochonk/cmp_ov1_vs_*.json`):
  - `repeated_req_same_proc`: `6/6`, `max_lp_diff=0.0`.
  - `ov1_vs_ov0_short` / `ov1_vs_ov0_long_mmq`: `6/6` and `4/4`, `max_lp_diff=0.0` (routing: 84/84 exact rank & set, score diff `0.0`).
  - `c1024_vs_c512_eviction`: `6/6`, `max_lp_diff=0.0` (routing: 84/84 exact rank & set, score diff `0.0`).
  - `graphs_vs_nographs`: `4/4` matched (`nographs` ran 4 tokens vs 6), `max_lp_diff=0.0`.
  - `ub512_vs_ub1_short`: `6/6`, `max_lp_diff=1.416907e-01` (routing: 77.4% rank, 95.2% set 80/84, mean Jaccard `0.9913`, max score diff `0.0309`).
  - `ub512_vs_ub1_long_mmq_vs_mmvq`: `4/4`, `max_lp_diff=1.196909e-01`.
  - `multiturn_prefix_reuse_vs_fresh`: `4/4`, `max_lp_diff=2.931104e-01`.
  - `gpu_pager_vs_cpu_ngl0`: `4/4` matched (CPU ran 4 tokens), `max_lp_diff=1.512828e-01` (routing: 73.8% rank, 90.5% set 76/84, mean Jaccard `0.9827`, max score diff `0.0322`).
  - Conclusion: synchronous fill order, eviction, repeated requests, and CUDA graphs produce `0.0` diff. Observed diffs come from MMVQ (`t<=7`) vs MMQ (`t>=8`) and CPU vs CUDA BF16 matmul accumulation.
- **Arch test regression**: `./build-nemo/bin/test-llama-archs -a nemochonk` passed (2/2) after trace hook edits (CUDA0 NMSE `3.86e-06`, mixed batch `2.63e-07`; CPU mixed batch `9.17e-15`). Re-run `-a nemochonk` and `-a llama` after the latest `llama-context.cpp` edits when resuming.

## 4. Actual Memory & Expert Cache Capacity (Phase B)

Source: `research/nemochonk/phase_b_memory.json` (RTX 3060 12 GiB: `11,909 MiB` usable VRAM; i5-12400; 16 GB single-channel DDR4: `MemTotal=16,151,200 kB`, `zram0` 15.4G zstd swap). Measured at `-c 2048 -np 1`:

- `token_embd.weight` (`1,536.00 MiB`) is already on `CPU_Mapped` by default.
- `CUDA0 model buffer`: `7,824.52 MiB` (`6,288.52 MiB` trunk + `1,536.00 MiB` `output.weight`).
- KV buffer: `16.00 MiB` (8 attn layers) + `4.00 MiB` (indexer K). RS buffer: `52.49 MiB` CUDA0 + `1.69 MiB` CPU.
- **Compute buffer win (`-b 32 -ub 32`)**: default `-b 512 -ub 512` reserved `1,013.51 MiB` CUDA0 compute buffer (`47.21 MiB` CUDA_Host); switching to `-b 32 -ub 32` dropped it to `75.75 MiB` (`3.13 MiB` CUDA_Host), reclaiming `937.76 MiB` VRAM.
- Key passing configs:
  - `base_allgpu_c1024_np1`: `vram=10,113 MiB`, `rss=9,423.93 MiB`, `anon=233.27 MiB`, `file=9,394.65 MiB`, `avail=13,432.21 MiB`, `tg=0.918 tok/s`.
  - `base_allgpu_c2048_np1`: `vram=11,137 MiB`, `anon=232.85 MiB`, `avail=13,590.29 MiB`, `tg=1.008 tok/s`.
  - `base_allgpu_c2560_np1`: `vram=11,649 MiB`, `anon=225.66 MiB`, `avail=13,581.55 MiB`, `tg=1.045 tok/s`.
  - `base_allgpu_ub32_c3200`: `vram=11,349 MiB`, `anon=303.66 MiB`, `avail=13,605.23 MiB`, `3,197.06 MiB` MoE cache (**1,002 GPU slots**, 7.0%), `tg=1.154 tok/s`.
  - `base_allgpu_ub32_c3584`: `vram=11,715 MiB`, `anon=227.01 MiB`, `avail=13,662.49 MiB`, `3,582.75 MiB` MoE cache (**1,123 GPU slots**, 7.8%), `tg=1.113 tok/s`.
  - `exact_out_cpu_ub32_c5120` (`-ot ^output\.weight=CPU`): `vram=11,715 MiB`, `anon=223.64 MiB`, `CUDA0 model=6,288.52 MiB`, `5,119.13 MiB` MoE cache (**1,605 GPU slots**, 11.2%), `tg=1.124 tok/s`. Note: CPU output head is 15.6x slower (69.0 ms vs 4.4 ms), so keep `output.weight` on GPU.
- Sustainable combined capacity at 2K context (reserving 1.5-2.0 GiB OS headroom from ~13.3 GiB `MemAvailable`):
  - **VRAM tier** (`output.weight` on GPU, `-np 1 -b 32 -ub 32`): **~3.50 GiB = 1,123 expert slots**.
  - **RAM tier**: **~11.2-11.7 GiB = ~3,600-3,750 unique expert slots**.
  - **Combined exclusive**: **~4,720-4,870 unique resident experts (~14.7-15.2 GiB, 32.9-34.0% of 14,336 routed experts)**.
  - Note: `zram` grew across runs (e.g. `347->805 MiB`, `361->1070 MiB`) due to desktop/background page reclaim pressure.

## 5. Hardware Microbenchmark Results (Phase C)

Sources: `research/nemochonk/hw_compute.json` and `research/nemochonk/hw_nvme_mem.json` (actual Nano shapes, expert record = `3,342,336 B`; all 14,336 experts are 4K-misaligned in GGUF offsets due to 32B alignment, giving `amp=1.0025` under `O_DIRECT`).

- **NVMe expert reads** (128 experts/run, `errors=0` on all 24 `io_uring` runs):
  - `pread_buffered` random / layer_grp QD=1: `1.093 / 1.852 GB/s` (`amp=1.0142 / 1.0000`).
  - `pread_odirect` random / layer_grp QD=1: `1.438 / 1.443 GB/s` (`amp=1.0025`).
  - `mmap_memcpy` random / layer_grp QD=1 (isolated): `1.097 / 1.821 GB/s` (`amp=1.0024 / 1.0000`); live `bel-server` mmap saw `amp=2.54x` decode / `3.25x` prefill.
  - `uring_odirect` random QD=1/2/4/8/16/32/64: `1.559 / 1.676 / 1.650 / 1.656 / 1.674 / 1.647 / 1.639 GB/s` (`amp=1.0025`, med latency `2.13 -> 104.12 ms`).
  - `uring_odirect` layer_grp QD=1/2/4/8/16/32/64: `1.484 / 1.773 / 1.721 / 1.742 / 1.687 / 1.711 / 1.761 GB/s` (`amp=1.0025`).
  - `uring_buffered` random QD=1/2/4/8/16: `1.300 / 1.605 / 1.659 / 1.677 / 1.653 GB/s`.
  - `uring_buffered` layer_grp QD=1/2/4/8/16: **`2.021 / 2.035 / 2.012 / 1.913 / 1.716 GB/s`** (`amp=1.0000`, peak NVMe ceiling).
- **RAM & PCIe H2D**:
  - `ram_read_1t`: `17.38 GB/s`; `ram_memcpy_1t`: `6.99 GB/s` (`14.0 GB/s` R+W); `ram_memcpy_6t`: `10.66 GB/s` (`21.3 GB/s` R+W).
  - `h2d_pageable` 1/10/32 exp: `10.34 / 8.00 / 7.28 GB/s`.
  - `h2d_pinned` 1/10/32 exp: **`23.09 / 23.45 / 23.35 GB/s`** (`144.2 us/exp`).
  - Sync overhead: empty stream `0.12 us`, D2H 40B route `3.44 us`, H2D 2048B slotmap `3.65 us`.
- **Compute** (median / p95):
  - GPU MXFP4 MoE (10 exp, `up+relu2c16+down`): `b=1: 142.8/143.3 us (234.1 GB/s)`, `b=4: 444.1/444.8 us (301.0 GB/s)`, `b=8: 804.5/807.9 us (265.9 GB/s)`, `b=32: 1040.4/1043.6 us (205.6 GB/s)`, `b=64: 1276.0/1278.0 us (167.7 GB/s)`.
  - CPU AVX2 MXFP4 MoE (`b=1`): 1T `1/2/5/10` exp = `246.3 / 542.8 / 1315.3 / 2963.0 us`; 6T `1/2/5/10` exp = `90.6 / 111.4 / 261.0 / 885.2 us` (`36.9-64.0 GB/s`, 18 MiB L3 fits <=5 experts).
  - Serial pinned H2D + 10-exp GPU (`b=1`): `1/2/5/10` misses = `292.0 / 433.3 / 862.0 / 1575.4 us`.
  - Fixed trunk CUDA (`b=1`): `router_512_top10: 33.4 us`, `latent_down: 19.5 us`, `latent_up: 26.4 us`, `shared_exp_w1/w2: 75.6/75.0 us`, `dense_ffn_w1/w2: 213.7/213.6 us`, `attn_wq/wo: 75.7/74.9 us`, `gdp_full_block: 398.9 us` (`b=32: 800.0 us`), `dsa_indexer_topk2048` (`n_kv=2048/2560/4096/8192`): `31.6 / 31.5 / 35.5 / 51.3 us`.
  - `output_head_262k` (BF16): CUDA **`4,414.3 us (364.86 GB/s)`** vs CPU-6T **`68,983.3 us (23.35 GB/s)`** (15.6x slower on CPU).
  - Pure GPU compute-only floor (`b=1`, 100% VRAM hit, zero I/O/sync): `~31.0 ms/tok` (**32.3 tok/s** ceiling). Weight-only 366 GB/s speed-of-light (`9.41 GB/tok`): `25.7 ms/tok` (**38.9 tok/s**, meaning **40 tok/s is physically impossible** on RTX 3060 under non-negotiable constraints).
- **Phase F critical path** (`~/fluxaeros-data/nemochonk-n01/logs/parity/traces/ov1_profile.json`):
  - `fill_upload` (synchronous `mmap` page-faulting) = **96.26%** of runtime (`129.68 s`), `read_amp=3.04x` overall (`2.54x` decode, `3.25x` prefill).
  - Deterministic shortcut-routing overlap window (`attn_norm -> ffn_moe_topk` before mixer runs): **~13.5 ms/tok** net (20 GDP+MoE layers `415.8 us` med, 8 Attn+MoE layers `171.0 us` med, plus shared expert `150.5 us` + latent down `19.5 us` minus router `33.4 us`).

## 6. Trace Collection Status (Phase D)

- Corpus prepared and saved at `~/fluxaeros-data/nemochonk-n01/corpus/manifest.json`: 14 strictly disjoint sessions (`train`: 6 sessions ~41.4K est tokens; `val`: 4 sessions ~17.2K; `test`: 4 sessions ~17.2K; total **75,850 est tokens** across coding, prose, reasoning, tool-use).
- Full `train.nct1` / `val.nct1` / `test.nct1` traces: **NOT YET COLLECTED**.
- Existing partial/parity traces preserved under `~/fluxaeros-data/nemochonk-n01/logs/parity*/traces/` and `~/fluxaeros-data/nemochonk-n01/traces/probe_all.nct1` (`12K`, aborted on pre-fix OOM).
- Fixes already applied and compiled (unverified at runtime because pause arrived before re-running probe):
  1. `src/llama-context.cpp:1774-1780`: moved `bel_nemo_trace_close()` outside the `LLM_ARCH_QWEN4EXP` guard so `NCT1`/`NCE1` headers and `nodes.json` flush/close cleanly on exit.
  2. `src/llama-context.cpp:5786-5793`: added `BEL_PREFILL_HEADROOM_MIB` (default `1792` for `LLM_ARCH_NEMOCHONK`, `512` for others) in `enter_prefill_phase()` so NemoChonk falls back from 2 staging slots (`3,264 MiB`) to 1 staging slot (`1,632 MiB`), leaving room for the `1,015-1,465 MiB` compute buffer.
  3. `scripts/nemochonk/replay_cache.cpp`: propagated eviction policy (`belady`/`lfu_age`) and exact `vp.cur_next_use[ev]` into the exclusive RAM tier on demotion.

## 7. Known Blockers

1. **Pre-fix `enter_prefill_phase()` OOM** (patched in `src/llama-context.cpp:5786-5793`, NOT yet runtime-verified): previously allocated `2 * 1,632 MiB = 3,264 MiB` staging buffers assuming only `512 MiB` headroom, leaving `568 MiB` free for a `1,015-1,465 MiB` compute buffer and causing HTTP 500 on any prompt `>= 512` tokens.
2. **Live >2048-token DSA sparse indexer smoke test**: not yet run end-to-end (unit parity at `N_KV=2560` already passed).
3. **`BEL_EXPERT_LAYOUT` fixed_layout in `src/llama-moe-cache.cpp`**: Qwen4-hardcoded (`40x256`, `uint8_t` expert IDs); cannot index `>= 256`. NemoChonk uses the generic dynamic path.
4. **MMQ `-1` sentinel hazard**: `mmid.cu` at `t>=8` is not `-1`-sentinel safe; keep `overlap_max_tokens <= 7`.
5. **Minor unused warning**: `src/llama-context.cpp:3072` unused variable `gf`.

## 8. Commands to Resume

```bash
cd /home/zyxciss/Betelgeuse
git status   # verify on research/nemochonk-n01

# 1. Quick regression check (after latest llama-context.cpp edits)
./build-nemo/bin/test-llama-archs -a nemochonk
./build-nemo/bin/test-llama-archs -a llama

# 2. Verify patched single-slot prefill streaming + live >2048 DSA indexer + 2K cold/warm baseline
python3 scripts/nemochonk/collect_traces.py \
  --probe-file ~/fluxaeros-data/nemochonk-n01/probe_2k.txt \
  --probe-warm-repeat --no-warmup \
  --prefill-stream complete --prefill-ubatch 2048 --ubatch 2048 \
  --ctx 4096 --cache-mib 256 --n-predict 2

# 3. Collect full 14-session dataset (~75.8K est tokens -> ~/fluxaeros-data/nemochonk-n01/traces/{train,val,test}.nct1)
python3 scripts/nemochonk/collect_traces.py \
  --no-warmup --prefill-stream complete --prefill-ubatch 2048 --ubatch 2048 \
  --ctx 12288 --cache-mib 256

# 4. Validate trace export (.npz / .jsonl)
python3 scripts/nemochonk/export_trace.py ~/fluxaeros-data/nemochonk-n01/traces/test.nct1 --format summary

# 5. Phase E - Cache replay & Belady bounds (exclusive & inclusive, test & val)
./build-nemo/nemo-tools/replay_cache \
  --train ~/fluxaeros-data/nemochonk-n01/traces/train.nct1 \
  --eval ~/fluxaeros-data/nemochonk-n01/traces/test.nct1 \
  --caps-slots 320,640,960,1123,1600,2240,2880,3520,4160,4800,6400,9600,14336 \
  --vram-slots 1123 --tier-mode exclusive --warmup-tokens 2048 \
  --nvme-gb-s 1.676 --h2d-gb-s 23.46 \
  --out research/nemochonk/replay_test_exclusive.json

./build-nemo/nemo-tools/replay_cache \
  --train ~/fluxaeros-data/nemochonk-n01/traces/train.nct1 \
  --eval ~/fluxaeros-data/nemochonk-n01/traces/test.nct1 \
  --caps-slots 320,640,960,1123,1600,2240,2880,3520,4160,4800,6400,9600,14336 \
  --vram-slots 1123 --tier-mode inclusive --warmup-tokens 2048 \
  --nvme-gb-s 1.676 --h2d-gb-s 23.46 \
  --out research/nemochonk/replay_test_inclusive.json

# 6. Phase G - Prefill expert-union & layer-major tiling analysis (2K..64K)
python3 scripts/nemochonk/analyze_prefill.py \
  ~/fluxaeros-data/nemochonk-n01/traces/{train,val,test}.nct1 \
  --nvme-gb-s 2.035 --out research/nemochonk/prefill_analysis.json
```

If rebuilding from scratch, always include `ccache`: `-DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache`.

## 9. Future Research Requirements (Added on Pause)

1. **Shannon-bound lossless compression of checkpoint weights and experts**:
   - Investigate Shannon-bound lossless compression using conditional ANS/rANS over native MXFP4 codes, original E8M0 scales, and BF16 bit patterns.
   - Establish actual checkpoint empirical entropy (marginal and conditional) on NemoChonk tensors before assuming any compression ratios.
   - Eventually integrate fused lossless reconstruction with heterogeneous execution (GPU/CPU) and SSD-backed expert paging, without altering tensor values or introducing extra quantization.
   - Reference: https://arxiv.org/abs/2606.15789
2. **Long-context weight and expert residency preservation**:
   - Future NemoChonk optimization must explicitly preserve weight and expert residency as context length grows (bounding KV/indexer/state/compute scratch growth so expert cache slots are not cannibalized).
   - Targets: **90-95%** of short-context decode throughput at populated **512K** context, and **80-85%** at populated **1M** context.

## 10. Artefact Locations

- In repo (`research/nemochonk/`): `RESUME.md`, `precision_manifest.{json,md}`, `layer_refs.json`, `e2e_parity.json`, `phase_b_memory.json`, `hw_compute.json`, `hw_nvme_mem.json`, `phase_f_nodes.json`, `cmp_ov1_vs_{ov0,c512,ub1,cpu}.json`.
- Scripts (`scripts/nemochonk/`): `audit_checkpoint_manifest.py`, `test_nemo_sentinel.cpp`, `test_layer_refs.{py,cpp}`, `test_e2e_parity.py`, `phase_b_memory.py`, `bench_nvme_mem.cpp`, `bench_compute.cpp`, `replay_cache.cpp`, `export_trace.py`, `compare_traces.py`, `prepare_trace_corpus.py`, `collect_traces.py`, `analyze_phase_f_nodes.py`, `analyze_prefill.py`.
- Engine files modified/added: `src/llama-nemochonk-trace.h`, `src/llama-context.cpp`, `src/llama-moe-cache.cpp`.
- Outside git (`~/fluxaeros-data/nemochonk-n01/`):
  - `corpus/`: 14 disjoint text files + `manifest.json` (75,850 est tokens)
  - `layer_fixtures/`: bounded layer-5 safetensors reference fixtures
  - `logs/parity/`, `logs/parity2/`, `logs/phase_b/`: full server logs, parity `NCT1`/`NCE1` traces, `ov1_profile.json`, `nodes_clean.json`
  - `traces/`: `probe_all.nct1` (12K partial), `probe_server.log`, `probe_ub512_nw.log`
  - `probe_2k.{txt,log,nct1}`: 2K probe input and pre-fix failure log/trace
- Model weights (untouched): `~/Models/NemoChonk-Nano-95B-A7B.gguf` and `~/Models/NemoChonk-Nano-95B-A7B/`.
- Compiled tools (git-ignored): `build-nemo/bin/{bel-cli,bel-server,test-llama-archs}` and `build-nemo/nemo-tools/`.
