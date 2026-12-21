# BetelgeuseRDNA2 - Glimmer mode on AMD RDNA2 (ROCm/HIP)

Community port of [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) to AMD GPUs through
ROCm/HIP. Reference target: **Radeon RX 6800 XT (gfx1030, 16 GiB)**. Other wave32 RDNA parts
(gfx103x, gfx11xx, gfx12xx) should build with `-DGPU_TARGETS=<arch>`.

Status: **runs on an RX 6800 XT** (ROCm 7.13 TheRock SDK, gfx1030): the kernel self-test passes
bit-exact, and `--glimmer-mode agent / da2 / solo` serve correct output with their drafters (see
[measured numbers](#measured-on-rx-6800-xt)). It also builds with ROCm 6.4.1.

## What is ported

| Part | Status on HIP |
| --- | --- |
| Generic executor (`bel-server` / `bel-cli` without `--glimmer-mode`), FQ4_G256 GGUF | builds |
| Packed Glimmer backend: `--glimmer-mode base / da2 / agent / solo` | runs on gfx1030 |
| MT12 lossless weight codec (pack + decode, GEMV) | runs, native dp4a (`v_dot4c_i32_i8`) |
| ZipVerify (fused MT12 decode + verification GEMM, batch 2-16) | runs, Tensor-Core MMA emulated |
| ZipGEMM s8 prefill (batch >= 48), verify_mm (batch <= 47) | runs, Tensor-Core MMA emulated |
| BasinKV INT8 / WHT4 cold KV tier (zellige-ai/basinkv b57cbb9) | runs (BasinKV's own HIP layer) |
| DFlash-2 drafters (`mix`, `32223`, `43224`) and SoloSpec F16 adapter | runs (generic ggml-hip) |
| Paged-MoE doorbell / QSA host store (Qwen4 512K path), native Inkling engine | CUDA only (compiled out) |

### How the SM86-only code was ported

The packed engine was written for SM86 Tensor Cores (`mma.sync.m16n8k32.s8`, `ldmatrix`,
`cp.async`). RDNA2 has no matrix cores, so `scripts/glimmer/glimmer_gpu_compat.cuh` provides
bit-exact replacements:

* `mma.sync.m16n8k32.row.col.s32.s8.s8.s32`: the PTX fragment layout is rebuilt with 32-lane
  shuffles and accumulated with `v_dot4c_i32_i8`. Integer accumulation means the result is
  identical to SM86, not just close.
* `ldmatrix.m8n8.x4.b16`: each lane loads the 32-bit word of the row address owned by the
  source lane.
* `cp.async` (including the zero-fill form): synchronous copies. Every call site already orders
  them with `__syncthreads()` / `__syncwarp()`.

On CUDA the original inline PTX is emitted unchanged: the SM86 PTX has the same instruction
counts before and after the port.

## Build (Linux, ROCm >= 6.3)

Two recipes are known to work: a system ROCm install (6.3 - 7.x), or the self-contained ROCm 7
SDK from AMD's TheRock Python wheels, which needs no system packages and leaves the system ROCm
alone. Common prerequisites:

```bash
sudo apt install liburing-dev ninja-build cmake
git clone https://github.com/banyartibi/BetelgeuseRDNA2 && cd BetelgeuseRDNA2
git clone https://github.com/zellige-ai/basinkv ~/basinkv
git -C ~/basinkv checkout b57cbb9e32d259c71356d2ab4ae47db08f2a8854
```

### A. ROCm 7 from the TheRock wheels (recommended, tested: 7.13.0 on Debian sid)

```bash
python3 -m venv ~/rocm7-venv
~/rocm7-venv/bin/pip install --index-url https://repo.amd.com/rocm/whl/gfx103X-all/ "rocm[libraries,devel]"
R=$(~/rocm7-venv/bin/rocm-sdk path --root)   # .../site-packages/_rocm_sdk_devel

cmake -S . -B build-rocm7 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$R" -DROCM_PATH="$R" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$R -isystem $R/include" \
  -DCMAKE_CXX_FLAGS="-isystem $R/include" -DCMAKE_C_FLAGS="-isystem $R/include" \
  -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
cmake --build build-rocm7 -j"$(nproc)" --target bel-server bel-cli test-glimmer-kernels
```

The `--rocm-path` / `-isystem $R/include` flags matter when the distribution also ships HIP
headers in `/usr/include` (Debian/Ubuntu `hipcc`, `libhipblas-dev`, ...): without them clang
picks up the older system headers first and fails with errors about `__AMDGCN_WAVEFRONT_SIZE`.
The binaries get an RUNPATH into `$R/lib`, so no `LD_LIBRARY_PATH` is needed at run time. If
`rocm-sdk path` is not available in your wheel version, use
`~/rocm7-venv/lib/python3.*/site-packages/_rocm_sdk_devel`.

### B. System ROCm (tested: ROCm 6.4.1 container)

```bash
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DLLAMA_BUILD_TESTS=OFF \
  -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
cmake --build build-hip -j"$(nproc)" --target bel-server bel-cli test-glimmer-kernels
```

Mixed-version distribution packages (for example Debian sid with HIP 6.4 headers next to
hipBLAS 7.x) are handled: `vendors/hip.h` follows the hipBLAS major version for the datatype
API, and GCC 16 hosts are fine. When in doubt, prefer recipe A.

The executables are `bin/bel-server` and `bin/bel-cli` (CMake targets `bel-server` / `bel-cli`,
or the underlying `llama-server` / `llama-cli`). Replace `build-hip` below with your build directory.

## 1. Kernel self-test (run this first)

```bash
./build-rocm7/bin/test-glimmer-kernels
```

This needs no model. It packs random FQ4_G256 weights with MT12 and checks every Glimmer kernel
path against a CPU reference built from the ggml FQ4_G256 definition. Expected output: `codec
roundtrip ... OK (bit-exact)`, every line `OK` with `max_rel_err` around 1e-6, and
`RESULT: all Glimmer kernel paths OK`. A wrong MMA or ldmatrix emulation would show an error
of order 1.

## 2. Run Glimmer mode with a drafter

```bash
R=~/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF
hf download Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF --local-dir "$R"

./build-rocm7/bin/bel-server -m "$R/Muse-Glimmer-1.5-30B-FQ4-G256.gguf" \
  -c 65536 --parallel 1 --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode agent --glimmer-draft "$R/drafts/Muse-Glimmer-DFlash-mix.gguf"
```

Other modes work as described in the [Glimmer server guide](glimmer-server.md): `da2` with
`Muse-Glimmer-DFlash-43224.gguf`, and `solo` with `--glimmer-solo
Muse-Glimmer-SoloSpec-F16.gguf`.

### 16 GiB memory profile

When the card reports at least 15000 MiB free at startup, the whole MT12 arena (about 11.45 GiB)
stays in VRAM. No projection is spilled to pinned host RAM, so there is no per-token PCIe DMA,
which the 12 GiB RTX 3060 profile has to do. With less free VRAM (for example a desktop running
on the same card), the original 12 GiB spill profile is used automatically.

You can override it:

| Variable | Meaning |
| --- | --- |
| `GLIMMER_OFFLOAD=N` | spill N projections to host RAM (12 GiB profile uses 24-156) |
| `GLIMMER_ARENA_MIB=M` | MT12 VRAM arena size in MiB (16 GiB default 11776) |

If startup fails with `OOM arena` or a HIP out-of-memory error, try for example
`GLIMMER_OFFLOAD=24 GLIMMER_ARENA_MIB=11174`.

## Measured on RX 6800 XT

ROCm 7.13.0 (TheRock), gfx1030, 16 GiB profile (arena 11776 MiB in VRAM, no offload), 65536
context, `--temp 0`, single slot, 204-token prompt, 256 generated tokens, two requests each
(the second reuses the cached prompt). Load time about 14 s from NVMe.

| Mode | Drafter | Prefill tok/s | Decode tok/s | Draft acceptance | Mean accepted len |
| --- | --- | --- | --- | --- | --- |
| `agent` | DFlash-mix | 97 | 24.3 / 29.9 | 34 - 41 % | 4.7 - 5.7 |
| `da2` | DFlash-43224 | 97 | 30.9 / 27.1 | 36 - 45 % | 5.2 - 5.8 |
| `solo` | SoloSpec F16 | 98 | 9.0 / 9.1 | 28 % | 2.1 |

A speculative round costs about 165 - 175 ms of verification and 17 - 25 ms of drafting
(`verify_ms/rd`, `proposal_ms/rd` in the `glimmer:` log line). The verification floor set by
memory bandwidth is about 25 ms (11.4 GiB of packed weights at ~512 GB/s), so the emulated
Tensor-Core paths are compute bound today; this is the tuning target.

## Known limitations / next steps

* ZipVerify and ZipGEMM still spill registers on gfx1030 (MMA emulation pressure). Results are
  correct, but verification and prefill are well below what the card can do (see above).
* Physical ceilings on an RX 6800 XT for this ~26.5 B-parameter dense model: prefill needs about
  53 GOP per token against a dp4a peak of roughly 74 - 83 TOPS, so about 1400 tok/s is the
  theoretical limit and 500 - 900 tok/s a realistic one. Plain (non-speculative) decode is bound
  at ~40 tok/s by bandwidth; speculative decode scales with the accepted length.
* The startup guard needs an idle device with >= 11600 MiB free (the same rule as upstream).
* Windows is not supported (BasinKV and the pager use Linux APIs).
