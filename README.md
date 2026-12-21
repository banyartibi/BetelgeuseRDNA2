<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/betelgeuse-brand-dark.svg">
    <img src="assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

> **BetelgeuseRDNA2: the AMD fork.** ROCm/HIP port for RDNA2 cards (reference: RX 6800 XT, gfx1030) that
> runs Muse Glimmer 1.5 30B with its drafters. **AMD users: start at [AMD Radeon (RDNA2)](#amd-radeon-rdna2)**;
> the rest of this README is the upstream text for NVIDIA cards. Not affiliated with Betelgeuse-AI.

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · LOCAL INFERENCE ENGINE</sub></p>

<p align="center"><b>More context. Less hardware. Extra Performance.</b><br>
High-performance local inference on the hardware you already own.</p>

<p align="center">
  <a href="#amd-radeon-rdna2">AMD</a> · <a href="#models">Models</a> · <a href="#install">Install</a> · <a href="#performance">Performance</a> · <a href="#hardware">Hardware</a> · <a href="#api">API</a> · <a href="#documentation">Documentation</a> · <a href="#support-betelgeuse">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest"><img src="https://img.shields.io/github/v/release/Betelgeuse-AI/Betelgeuse?label=release&color=B91C2E" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-success" alt="MIT licence"></a>
  <img src="https://img.shields.io/badge/Linux%20x86--64-CUDA%20SM86-981E32" alt="Linux x86-64 CUDA SM86">
  <a href="https://huggingface.co/Betelgeuse-AI"><img src="https://img.shields.io/badge/Hugging%20Face-Betelgeuse--AI-EDAA43" alt="Betelgeuse-AI on Hugging Face"></a>
  <a href="https://buymeacoffee.com/zyxciss"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Betelgeuse on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

Betelgeuse is a C++ inference engine based on llama.cpp, tuned to squeeze real throughput and very long context out of consumer GPUs. It runs Qwen4 GGUF models with host-backed NVFP4 KV cache (BasinKV) at up to 512K context on a 12 GB card, Muse Glimmer 1.5 30B INT4 with packed MT12 weights and DFlash-2 / SoloSpec decoding at up to 1,056,768 positions of context capacity, and Inkling 2 Mini natively from its original safetensors checkpoint — no conversion, no extra quantisation of target weights.

## AMD Radeon (RDNA2)

What works on AMD is **Muse Glimmer 1.5 30B** (dense, original INT4 weights) with DFlash-2 speculative
decoding, up to 512K context, the OpenAI and Anthropic APIs, tool calls and the dashboard. The Qwen4 and Inkling
accelerations described further down are CUDA only.

### Cards

| Card | Status |
| --- | --- |
| RX 6800 XT (16 GB) | Reference card, everything below was measured on it |
| RX 6800, RX 6900 XT, RX 6950 XT (16 GB) | Same gfx1030 target, expected to work, not tested |
| RX 6700 XT / 6750 XT (12 GB) | Not tested. Startup needs 11.6 GB of free VRAM, so little room is left for a desktop |
| RX 7000 / 9000 | Not tested. Build with your own `GPU_TARGETS`, run the self-test first |
| 8 GB cards | Not enough VRAM |

Also needed: x86-64 Linux with the `amdgpu` kernel driver, your user in the `render` and `video` groups, about
9 GB of free RAM for 512K context (6 GB for 64K), and 16 GB of disk for the model and one drafter. There are no
prebuilt packages, and the install script further down installs the NVIDIA build.

### Install

This uses AMD's ROCm 7 Python wheels, so no system ROCm is needed and an existing one is left alone.
Tested with ROCm 7.13 on Debian sid; package names are for Debian and Ubuntu.

```sh
sudo apt install git cmake ninja-build g++ python3-venv liburing-dev
git clone https://github.com/banyartibi/BetelgeuseRDNA2 && cd BetelgeuseRDNA2
git clone https://github.com/zellige-ai/basinkv ~/basinkv
git -C ~/basinkv checkout b57cbb9e32d259c71356d2ab4ae47db08f2a8854

python3 -m venv ~/rocm7-venv
~/rocm7-venv/bin/pip install --index-url https://repo.amd.com/rocm/whl/gfx103X-all/ "rocm[libraries,devel]"
R=$(~/rocm7-venv/bin/rocm-sdk path --root)

cmake -S . -B build-rocm7 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$R" -DROCM_PATH="$R" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$R -isystem $R/include" \
  -DCMAKE_CXX_FLAGS="-isystem $R/include" -DCMAKE_C_FLAGS="-isystem $R/include" \
  -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
cmake --build build-rocm7 -j"$(nproc)" --target bel-server bel-cli test-glimmer-kernels

./build-rocm7/bin/test-glimmer-kernels   # must end with: RESULT: all Glimmer kernel paths OK
```

A system ROCm install works too, see [the port guide](docs/rdna2-hip.md#b-system-rocm-tested-rocm-641-container).

### Run

```sh
M=~/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF
hf download Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF --local-dir "$M" \
  Muse-Glimmer-1.5-30B-FQ4-G256.gguf drafts/Muse-Glimmer-DFlash-mix.gguf

./build-rocm7/bin/bel-server -m "$M/Muse-Glimmer-1.5-30B-FQ4-G256.gguf" -a Muse-Glimmer-1.5-30B \
  -c 524288 --parallel 1 --host 127.0.0.1 --port 8080 --temp 0 \
  --glimmer-mode da2 --glimmer-draft "$M/drafts/Muse-Glimmer-DFlash-mix.gguf"
```

`hf` comes from `pipx install huggingface_hub`. The dashboard is at `http://127.0.0.1:8080/dashboard`, the API at
`http://127.0.0.1:8080/v1`. Close games and other GPU programs first.

By default 2 GiB of VRAM stays with the desktop, and the rest is filled with unpacked weights for speed.
`GLIMMER_DESKTOP_MIB` changes that share: `0` on a headless machine is faster, a larger value leaves more room.

### Speed

RX 6800 XT, ROCm 7.13, `da2` mode with the `mix` drafter, 512K context, 2 GiB desktop share, greedy:

| | tok/s |
| --- | --- |
| Prefill, 6850-token prompt | 652 |
| Decode, very predictable code (2048-token Java DTO class) | 143 |
| Decode, mixed code tasks | 55 |
| Decode, prose | 38 |

Decode speed follows how much of the draft is accepted, so it varies a lot with the text.

### Known limits

- One request at a time; text only, no images.
- Needle retrieval was checked up to 33K tokens; a full 512K prompt was not.
- `solo` mode runs but is slow, and has not been measured since the new kernels.
- Greedy output can differ from the NVIDIA build and between VRAM settings, because of rounding.

Kernels, memory profile, all settings and benchmarks: **[docs/rdna2-hip.md](docs/rdna2-hip.md)**.

## Models

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/64c115d1f661ace7c4022432/EbzfQisFJBEcKWDWLyV5O.png" width="20" alt="" align="middle"> &nbsp;<b>Muse-Glimmer-1.5-30B</b> (GGUF, FQ4_G256 / MT12)</summary>

Bit-exact **FQ4-G256** conversion of [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (Apache-2.0) paired with quantized DFlash-2 (`mix`, `32223`, `43224`) and SoloSpec F16 drafters in [Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF](https://huggingface.co/Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF). Original INT4 codes, FP16 scales, and FP16 offsets are preserved with zero target requantisation. Single-slot Linux x86-64 CUDA SM86 backend with split prefill/decode workspace, live continuation reuse, and BasinKV cold-tier storage up to 1,056,768 positions of context capacity.

```sh
hf download Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF \
  --local-dir ~/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF

bel-server -m ~/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF/Muse-Glimmer-1.5-30B-FQ4-G256.gguf \
  -c 262144 --parallel 1 --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode agent \
  --glimmer-draft ~/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF/drafts/Muse-Glimmer-DFlash-mix.gguf
```

Add `--reasoning off` to disable reasoning generation completely (or send `"reasoning_effort": "none"` per request).

[Glimmer launch guide](docs/glimmer-server.md) · [Model catalogue](docs/models.md#muse-glimmer-15-30b-gguf-fq4_g256--mt12)

</details>

<details open>
<summary><img src="assets/qwen.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> (GGUF)</summary>

Recommended: **UD-IQ4_XS** from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (20.5 GB + 11.5 GB shards), drafted by [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a) (our DFlash2 MXFP4 draft, 212 MB). Also runs GSQ-RCO IQ3_XXS builds. Validated on RTX 3060 12 GB + 16 GB RAM: fastest short-context profile (legacy, expert cache 4096 MiB) and 512K BasinKV profile (expert cache 2560 MiB, hot KV 64 MiB). GPU-resident KV at 512K+ does not fit 12 GB — use host-backed NVFP4 KV.

The v0.10.1 ordinary profile (`scripts/qwen4/route-pipeline.sh ordinary`) uses unified VMM expert addressing with a permanent-plus-dynamic expert bank (1000 permanent and 327 dynamic slots per ten-layer group), elastic NVFP4 history with direct-to-host migration, and improved SM86 kernels. It measures about 72 tok/s ordinary decode on the RTX 3060 12 GB — without speculative decoding — independently verified on six genuine Pi coding tasks. See the performance table and release notes for populated-context scaling and known limitations.

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[Sizes, configurations and launch commands](docs/models.md#qwen4-35b-a3b-gguf) · [512K manual](docs/betelgeuse-512k.md)

</details>

<details>
<summary><img src="assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b> (native safetensors)</summary>

The original mixed-precision checkpoint ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0) runs natively — original routing preserved, all routed experts evaluated. Optional acceleration sidecars: [routing oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle), [MLA latent projection](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) (experimental), [low-bit DSpark drafter](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark). Linux CUDA SM86 only for the native engine.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[Model catalogue](docs/models.md#inkling-2-mini-native-safetensors) · [Engine guide](docs/betelgeuse.md)

</details>

<details>
<summary><b>Any GGUF model</b></summary>

Local files and Hugging Face repositories work directly — Betelgeuse adds its acceleration only where the architecture matches, and never downloads Inkling-specific sidecars for other models:

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # raw bel-server passthrough
```

Not every upstream llama.cpp model is validated. See [supported models](docs/models.md).

</details>

## Install

> **AMD cards:** the installer below is the upstream NVIDIA build. Use [AMD Radeon (RDNA2)](#amd-radeon-rdna2) instead.

Linux (x86-64, NVIDIA SM86, driver 580+). No sudo needed; models and config live outside the install directory and survive upgrades.

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Pin a version instead: replace `latest` with a tag, e.g. `releases/download/v0.10.1/install.sh`, or pass `--version 0.10.1` to the installer. Then add the bin directory to your PATH (the installer prints the exact line for your shell):

- bash/zsh: `export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish: `fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows: GGUF packages via `install.ps1` from the release page (native Inkling execution is Linux-only). Source builds: [Building from source](docs/build.md).

## Running and serving models

```sh
betelgeuse models        # supported models + installed status
betelgeuse pull <model>  # download model (+ draft/sidecars where applicable)
betelgeuse run <model>   # terminal chat
betelgeuse serve <model> # OpenAI-compatible server + dashboard on 127.0.0.1:8080
betelgeuse launch        # interactive picker (detects GPU/RAM, auto-allocates)
betelgeuse -dev <flags>  # raw bel-server passthrough
```

`betelgeuse launch` detects your GPU/VRAM/RAM, shows compatible configurations first (validated recommendations vs estimates), and asks Chat or Server. Direct commands stay scriptable. Raw engine access remains available as `bel-server` / `bel-cli`.

## Performance

Upstream NVIDIA numbers. For AMD see [Speed](#speed) above.

Measured on the reference system — RTX 3060 12 GB, i5-12400, 16 GB single-channel DDR4 — greedy decoding unless stated. Prefill, ordinary decode and speculative throughput are different quantities; configurations are labelled, not mixed.

<p align="center"><img src="assets/perf-qwen4.svg" alt="Qwen4 performance highlights: prefill 2325 tok/s, batched coding up to 195 tok/s" width="760"></p>

| Workload | Result | Config |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy, phase ubatch 4096 (cold/warm varies) |
| Qwen4 prefill @8K, 512K BasinKV | 2033 tok/s warm | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 ordinary decode | 69.1 tok/s | legacy cache 4096 |
| Qwen4 ordinary decode, VMM banks (v0.10.1) | **71.97 tok/s weighted** | ordinary profile, no speculation; 72.14 @4K, 68.91 @8K, 64.16 @16K, 57.49 @32K direct, 38.85 @64K / 31.26 @128K host-backed populated |
| Qwen4 batched DFlash2 coding | 195.3 tok/s peak (~190 sustained) | legacy cache 4096 |
| Qwen4 BasinKV decode @8K populated | 128.9 tok/s | 512K capacity, cache 2560 MiB |
| Inkling 2 Mini (native, oracle) | 48.4 tok/s median | v0.8.0 validated suite |

512K is a validated *capacity* with BasinKV host-backed KV; populated generation is validated to 64K (UD target). Full tables with provenance: [Benchmarks](docs/benchmarks.md).

## Dashboard and terminal monitor

Start the server and open `/betelgeuse`; `bel-monitor` attaches to running servers for live telemetry without loading a second model.

### Interface preview

<p align="center"><img src="assets/betelgeuse-dashboard-preview.png" alt="Betelgeuse web dashboard with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<p align="center"><img src="assets/betelgeuse-monitor-preview.png" alt="Betelgeuse terminal monitor with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<sub>These previews use illustrative demo telemetry from the supplied interface references. Their sample values are not benchmark results.</sub>

The monitor finds Betelgeuse servers started by the current user. Use `--url URL` only to select a remote or otherwise undiscovered endpoint.

See [GUI and TUI](docs/gui-tui.md) for remote connections, API keys and controls.

## Hardware

| Supported hardware | Guide |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 series | [Hardware compatibility](docs/hardware.md) |
| AMD Radeon RDNA2, 16 GB (ROCm/HIP) | [AMD Radeon (RDNA2)](#amd-radeon-rdna2): Muse Glimmer with drafters |
| Other llama.cpp backends (Vulkan, Metal, SYCL, CPU) | Generic GGUF path; Betelgeuse Qwen4/Inkling speedups (BasinKV, NVFP4, native Inkling) are NVIDIA-validated, SM86 reference |

Validated minimums: 12 GiB VRAM, 16 GB RAM, driver 580+. See [hardware](docs/hardware.md).

## API

The server is OpenAI-compatible and binds to `127.0.0.1` by default.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a rust fibonacci function."}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a rust fibonacci function."}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

Coding agents (OpenCode, Continue, etc.) point at the same base URL with any API key. Capabilities such as tool calling depend on the model/template — see [server docs](tools/server/README.md) and [speculative decoding](docs/speculative.md) notes. Remote binding (`--host 0.0.0.0`) and `--api-key` are documented in [GUI/TUI](docs/gui-tui.md); don't expose an unauthenticated server beyond localhost.

## Documentation

- [Installation and upgrades](docs/installation.md)
- [Supported models](docs/models.md)
- [Qwen4 and 512K BasinKV](docs/betelgeuse-512k.md)
- [Inkling 2 Mini engine guide](docs/betelgeuse.md)
- [NVFP4 KV and host store](tools/qsa-host/README.md)
- [Speculative decoding (DFlash2, DSpark, ngram-mod)](docs/speculative.md)
- [MLA](docs/mla.md) · [Routing oracle](docs/oracle.md) · [ngram-mod](docs/ngram-mod.md)
- [Hardware compatibility](docs/hardware.md)
- [Server and API](tools/server/README.md)
- [Dashboard and terminal monitor](docs/gui-tui.md)
- [Benchmarks](docs/benchmarks.md)
- [Building from source](docs/build.md) · [Troubleshooting](docs/troubleshooting.md)

## Support Betelgeuse

**Help keep Betelgeuse open to everyone.** A coffee helps fund development and testing on more hardware.

<a href="https://buymeacoffee.com/zyxciss"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Betelgeuse" height="48"></a>

## Contributing, credits and licence

Betelgeuse is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) — see [AUTHORS](AUTHORS) and third-party notices in each release archive. Native Inkling components come from Strata lineage; provenance is kept in `tools/inkling2/LICENSE.Strata` and `tools/inkling2/CONTRIBUTING.md`. Target model weights remain under their own licences (Qwen, Thinking Machines Lab).

Contributions welcome: keep changes scoped, don't regress validated profiles, and add tests for CLI/config changes. AI-generated code is allowed; the submitting user owns every line (see [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md)).

Licence: MIT — see [LICENSE](LICENSE).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
