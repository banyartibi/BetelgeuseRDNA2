# BetelgeuseRDNA2 - Glimmer mode on AMD RDNA2 (ROCm/HIP)

Community port of [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) to AMD GPUs through
ROCm/HIP. Reference target: **Radeon RX 6800 XT (gfx1030, 16 GiB)**. Other wave32 RDNA parts
(gfx103x, gfx11xx, gfx12xx) should build with `-DGPU_TARGETS=<arch>`.

Status: **compile-tested** (ROCm 6.4.1, gfx1030) and verified by simulation; first on-GPU runs
pending. Run the kernel self-test below before anything else and report the output.

## What is ported

| Part | Status on HIP |
| --- | --- |
| Generic executor (`bel-server` / `bel-cli` without `--glimmer-mode`), FQ4_G256 GGUF | builds |
| Packed Glimmer backend: `--glimmer-mode base / da2 / agent / solo` | builds |
| MT12 lossless weight codec (pack + decode, GEMV) | builds, native dp4a (`v_dot4c_i32_i8`) |
| ZipVerify (fused MT12 decode + verification GEMM, batch 2-16) | builds, Tensor-Core MMA emulated |
| ZipGEMM s8 prefill (batch >= 48), verify_mm (batch <= 47) | builds, Tensor-Core MMA emulated |
| BasinKV INT8 / WHT4 cold KV tier (zellige-ai/basinkv b57cbb9) | builds (BasinKV's own HIP layer) |
| DFlash-2 drafters (`mix`, `32223`, `43224`) and SoloSpec F16 adapter | builds (generic ggml-hip) |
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

```bash
sudo apt install liburing-dev ninja-build
git clone https://github.com/banyartibi/BetelgeuseRDNA2 && cd BetelgeuseRDNA2
git clone https://github.com/zellige-ai/basinkv ~/basinkv
git -C ~/basinkv checkout b57cbb9e32d259c71356d2ab4ae47db08f2a8854

HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DLLAMA_BUILD_TESTS=OFF \
  -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
cmake --build build-hip -j"$(nproc)" --target llama-server llama-cli test-glimmer-kernels
```

## 1. Kernel self-test (run this first)

```bash
./build-hip/bin/test-glimmer-kernels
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

./build-hip/bin/bel-server -m "$R/Muse-Glimmer-1.5-30B-FQ4-G256.gguf" \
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

## Known limitations / next steps

* ZipVerify and ZipGEMM still spill registers on gfx1030 (MMA emulation pressure). Results are
  correct, but speculative verification is slower than it could be. Tuning needs on-GPU numbers.
* The startup guard needs an idle device with >= 11600 MiB free (the same rule as upstream).
* Windows is not supported (BasinKV and the pager use Linux APIs).
