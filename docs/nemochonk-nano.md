# NemoChonk Nano on SM86 (text-only)

Mistral NemoChonk Nano 95B-A7B text inference on RTX 3060 12 GB with 16 GB RAM:
greedy single-sequence decode at 2048 context through the Betelgeuse expert pager.

## Build

```sh
cmake -S . -B build-nemo -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DLLAMA_BUILD_INKLING2_ENGINE=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF \
  -DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build-nemo --target bel-cli bel-server test-llama-archs -j
./build-nemo/bin/test-llama-archs -a nemochonk
```

## Convert (bit-preserving repack)

The upstream converter packs the official MXFP4 codes and E8M0 scales directly
into ggml MXFP4 blocks (`repack_mxfp4_blocks`); no quantiser is run. BF16 stays
BF16 with `--outtype bf16`; small/1D tensors widen BF16 -> F32 exactly.
MTP and vision tensors are dropped for this text-only export.

```sh
python3 convert_hf_to_gguf.py ~/Models/NemoChonk-Nano-95B-A7B --mistral-format \
  --outtype bf16 --outfile ~/Models/NemoChonk-Nano-95B-A7B.gguf
```

## Run

```sh
./build-nemo/bin/bel-server -m ~/Models/NemoChonk-Nano-95B-A7B.gguf \
  -c 2048 -ngl 40 --cpu-moe --moe-cache-mib 1024 -t 6 \
  --host 127.0.0.1 --port 8080 --no-webui
```

Experts stay mmap-backed on the host; the pager keeps a bounded GPU slot cache
(1024 MiB = 320 MXFP4 expert slots) and fills misses synchronously on demand.
The full expert bank (45.7 GiB) is never materialised in RAM or VRAM.

Measured on RTX 3060: peak VRAM 10121 MiB, decode about 0.7 tok/s
(about 1.0 tok/s with a 2560 MiB cache at 11791 MiB peak VRAM).

## BF16 exponent-window dense weights (opt-in)

`BEL_NEMO_BF16_WINDOW=1` keeps the output head packed on device (sign/mantissa
bytes, 3-bit exponent codes in a 7-wide window, full-exponent escapes;
11.33 BPW vs 16) with the BF16 original mmap-resident on the host, and runs
the head through a fused kernel that reconstructs BF16 words in registers.
`BEL_NEMO_BF16_DENSE=1` does the same for shared-expert and latent FFN
projections. Packing verifies byte-exact reconstruction of every matrix
before upload and fails closed on mismatch. Router (`ffn_gate_inp`) stays
native BF16/F32 so routing inputs are unchanged.

Measured on RTX 3060 with the run above (cli, 2048 ctx): peak VRAM
10125 -> 9197 MiB with the window head (fixed-ubatch runs: 10569 -> 9675 MiB),
and 8623 MiB with head + dense packed. Greedy output tokens are unchanged
(head and dense); teacher-forced server logprobs match the BF16 baseline to
~1e-5. Router traces are bitwise identical within one configuration; across
configurations, records differ by adjacent-rank swaps at near-ties
(allocation-dependent kernel partitioning): head-only 251/5628, head+dense
1901/5628 with mean top-10 overlap 9.69 on differing records, no token
changes in either case.

## Prefill-seeded expert residency (opt-in, measured negative)

`BEL_NEMO_PREFILL_SEED=1` marks experts selected by repeated prefill plans
and discounts their effective age while planning decode ubatches, so the
bank at decode start preferentially keeps prefill-recurrent experts.
Measured on this workload at `--moe-cache-mib 1024` it *reduces* hits
(2910 -> ~2718 of ~10766 small-ubatch selections, server telemetry), so it
stays off by default; bank size remains the dominant lever. The offline
replay (`scripts/nemochonk/n03_feed.py` + `n03-replay.cpp`, production LRU
header) is the tool used to screen variants before server runs.
