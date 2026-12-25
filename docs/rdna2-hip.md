# BetelgeuseRDNA2 - Glimmer mode on AMD RDNA2 (ROCm/HIP)

Community port of [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) to AMD GPUs through
ROCm/HIP. Reference target: **Radeon RX 6800 XT (gfx1030, 16 GiB)**. Other wave32 RDNA parts
(gfx103x, gfx11xx, gfx12xx) should build with `-DGPU_TARGETS=<arch>`.

Status: **runs on an RX 6800 XT** (ROCm 7.13 TheRock SDK, gfx1030): the kernel self-test
passes (codec bit-exact, kernels within 4e-7 of the CPU reference), and `--glimmer-mode agent / da2 / solo` serve correct output with their drafters (see
[measured numbers](#measured-on-rx-6800-xt)). It also builds with ROCm 6.4.1.

## What is ported

| Part | Status on HIP |
| --- | --- |
| Generic executor (`bel-server` / `bel-cli` without `--glimmer-mode`), FQ4_G256 GGUF | builds |
| Packed Glimmer backend: `--glimmer-mode base / da2 / agent / solo` | runs on gfx1030 |
| MT12 lossless weight codec (pack + decode, GEMV) | runs, native dp4a (`v_dot4c_i32_i8`) |
| ZipVerify (fused MT12 decode + verification GEMM, batch 1-47) | runs, RDNA-native kernel |
| Verification on unpacked INT4 weights (no MT12 decode) | HIP only, fills spare VRAM |
| ZipGEMM s8 prefill (batch >= 48) | runs, RDNA-native kernel |
| verify_mm (fallback path, batch <= 47) | runs, Tensor-Core MMA emulated |
| BasinKV INT8 / WHT4 cold KV tier (zellige-ai/basinkv b57cbb9) | runs (BasinKV's own HIP layer) |
| DFlash-2 drafters (`mix`, `32223`, `43224`) and SoloSpec F16 adapter | runs (generic ggml-hip) |
| Paged-MoE doorbell / QSA host store (Qwen4 512K path), native Inkling engine | CUDA only (compiled out) |

### How the SM86-only code was ported

The packed engine was written for SM86 Tensor Cores (`mma.sync.m16n8k32.s8`, `ldmatrix`,
`cp.async`). RDNA2 has no matrix cores. The hot paths have their own RDNA kernels:

* `g02e/zip_s8_rdna.cuh` - prefill GEMM. Each thread owns an 8 x 8 output tile and feeds
  `v_dot4_i32_i8` straight from LDS. 7 -> 57 TOPS compared with emulated MMA fragments.
* `g04/zip_verify_rdna.cuh` - verification with fused MT12 decode. One lane decodes one row and
  takes dot products against activations held in scalar registers, so there is no transpose and
  no shuffle. Activations use a token-contiguous layout (`quantize_verify`).
* `g04/panel_verify_rdna.cuh` - the same math on weights kept as plain INT4 nibbles.

Their integer dot products are identical to the SM86 kernels; the float epilogue differs at
rounding level. The remaining paths go through `scripts/glimmer/glimmer_gpu_compat.cuh`, which
emulates the fragments bit for bit (32-lane shuffles plus `v_dot4c_i32_i8`, per-lane row loads
for `ldmatrix`, synchronous copies for `cp.async`).

On CUDA the original inline PTX is emitted unchanged: the SM86 PTX has the same instruction
counts before and after the port.

## Build (Linux, ROCm >= 6.3)

Two recipes are known to work: a system ROCm install (6.3 - 7.x), or the self-contained ROCm 7
SDK from AMD's TheRock Python wheels, which needs no system packages and leaves the system ROCm
alone. Common prerequisites:

```bash
sudo apt install git cmake ninja-build g++ python3-venv liburing-dev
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
  -DCMAKE_BUILD_RPATH="$R/lib" \
  -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
cmake --build build-rocm7 -j"$(nproc)" --target bel-server bel-cli test-glimmer-kernels bench-glimmer-kernels
```

The `--rocm-path` / `-isystem $R/include` flags matter when the distribution also ships HIP
headers in `/usr/include` (Debian/Ubuntu `hipcc`, `libhipblas-dev`, ...): without them clang
picks up the older system headers first and fails with errors about `__AMDGCN_WAVEFRONT_SIZE`.
`CMAKE_BUILD_RPATH` makes every library look in `$R/lib` first. Without it `libggml-hip.so` picks up
the distribution's hipBLAS and rocBLAS, and those load a second, older HIP runtime. To check:
`ldd build-rocm7/bin/bel-server | grep -E "blas|amdhip"` must only show paths under `$R/lib`. If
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

The executables are `bin/bel-server` and `bin/bel-cli`. Replace
`build-rocm7` below with your build directory.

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

MT12 exists to fit the model into 12 GiB. When the card reports at least 15000 MiB free at startup,
nothing is spilled to host RAM and the arena grows to fill the VRAM budget: as many projections as
fit stay unpacked (4.125 instead of ~3.62 bits per weight), which skips the entropy decode, more
than half of the verification work. The output head and the attention matrices go first. All 417
projections need 13064 MiB; the `raw_tensors=` startup line shows how many fit.

By default 2 GiB of the card is left to the desktop and other programs (what they already use at
startup counts towards it). On a headless machine set `GLIMMER_DESKTOP_MIB=0` for more speed.

| Variable | Meaning |
| --- | --- |
| `GLIMMER_DESKTOP_MIB=N` | VRAM kept for everything else (default 2048) |
| `GLIMMER_RAW=0` | keep every projection as MT12 |
| `GLIMMER_UBATCH=N` | prefill chunk (default 512; 1024 gains ~5 % prefill, its buffers cost ~10 % decode) |
| `GLIMMER_OFFLOAD=N` | spill N projections to host RAM (12 GiB profile uses 24-156) |
| `GLIMMER_ARENA_MIB=M` | weight arena size in MiB, overrides the budget |

Long contexts cost little VRAM, because BasinKV keeps cold KV in host RAM: 512K (`-c 524288`,
mode `da2`; `agent` stops at 262144) adds about 60 MiB of VRAM and 3.4 GiB of pinned RAM over 64K.

If startup fails with `OOM arena` or a HIP out-of-memory error, try for example
`GLIMMER_OFFLOAD=24 GLIMMER_ARENA_MIB=11174`.

## Measured on RX 6800 XT

ROCm 7.13.0 (TheRock), gfx1030, 272 W limit, `--glimmer-mode da2`, 524288 context, 2 GiB desktop
budget, greedy, single slot. "Before" is the first working port (emulated MMA). Code and text are
four prompts of 256 tokens each; the DTO is a 2048-token Java class, very predictable for a drafter.

| | Before, 43224 | Now, 43224 | Now, mix |
| --- | --- | --- | --- |
| Prefill, 6850 tokens | 122 tok/s | 634 tok/s | 652 tok/s |
| Decode, code | 22.1 tok/s | 56.8 tok/s | 54.9 tok/s |
| Decode, text | 15.8 tok/s | 39.3 tok/s | 37.6 tok/s |
| Decode, Java DTO | 59.0 tok/s | 126.5 tok/s | 143.4 tok/s |

Peak VRAM use was 15.6 of 16.4 GiB including a 1.4 GiB desktop. Needle retrieval was correct at
1.2K, 7K, 17K and 33K tokens; longer prompts were not tested. Greedy text can differ between memory
profiles: rounding differences flip int8 activation codes, and from there the continuation.

`bench-glimmer-kernels` times the kernels without a model.

## Keeping a session across a restart

Start the server with `--slot-save-path DIR` (the directory must exist), then:

```bash
curl -X POST 'http://127.0.0.1:8080/slots/0?action=save'    -H 'Content-Type: application/json' -d '{"filename": "work.bin"}'
curl -X POST 'http://127.0.0.1:8080/slots/0?action=restore' -H 'Content-Type: application/json' -d '{"filename": "work.bin"}'
```

Restore needs the same `-c` as the save. Measured in `da2` mode with 524288 context: a 12087-token
prompt took 114 MiB and 67 ms to save. After a server restart it was back in 80 ms, and the next
question processed 24 new tokens instead of the whole prompt.

## Known limitations / next steps

* Image input (`--mmproj`) compiles but was never run on RDNA. The projector counts against the VRAM budget.
* The IQ3_XXS target is rejected at startup: its kernels are not ported.
* NemoChonk's GPU kernels and pager are CUDA only.
* Physical ceilings for this ~26.5 B-parameter dense model on an RX 6800 XT: prefill needs about
  53 GOP per token and dp4a peaks at 82 TOPS at the clock the power limit allows, so ~1500 tok/s
  would need 100 % utilization with nothing but matrix math. The GEMM itself reaches ~57 TOPS.
* One verification round reads every weight once: about 28 ms at the 512 GB/s bus limit.
* Decode speed is mostly the drafter's hit rate: 3-4 accepted tokens per round on prose, 11-12 on
  boilerplate code.
* `solo` mode has not been measured again since the RDNA kernels landed; SoloSpec's F16 adapter
  uses generic ggml-hip kernels.
* The startup guard needs an idle device with >= 11600 MiB free (the same rule as upstream).
* Windows is not supported (BasinKV and the pager use Linux APIs).
