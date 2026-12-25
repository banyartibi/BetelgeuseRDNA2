# Betelgeuse v0.10.2

v0.10.2 wraps up the Muse-Glimmer-1.5-30B optimisation cycle on Linux x86-64 CUDA SM86 (`FQ4_G256` / `MT12` / `ZipVerify` / `BasinKV` / DFlash-2 / SoloSpec) with faster wide-batch verification, exact-size decode tensor promotion, BasinKV row-0 canonical parity, and updated populated context validation through 524K tokens.

## Highlights

- **Faster wide-batch verification (`dflash/16` and SoloSpec)**: `scripts/glimmer/g04/zip_verify.cuh` switches `ffn_gate`/`ffn_up` (`rows >= 19968`, `batch > 8`) from `SPLITS=4` to `SPLITS=1`, eliminating split-reduction overhead. Live `dflash/16` verify time dropped from `83.35 ms` to `79.80 ms` (`76.08 -> 84.02 tok/s`), and SoloSpec (`batch=14`) verify time dropped from `85.90 ms` to `84.10 ms` (`-1.80 ms`).
- **Exact-size decode promotion**: `tools/server/glimmer/glimmer.cu` promotes spilled tensors across layers using exact byte sizes (gates first, then `q`/`o`) with a `96 MiB` decode VRAM guard instead of `gws.largest` rounding with `192 MiB`. On `agent mix` (`-c 262144`), promoted tensors increased from `36` to `46` (`96.94 MiB` free steady), bringing `dflash/8` verify down to the `~65.3 ms` compute knee.
- **BasinKV row-0 canonical parity fix**: `ggml/src/ggml-cuda/fattn.cu` extends the opt-in `GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1` gate to `GGML_TYPE_F16` KV caches (`Q->ne[1] >= 1`) on SM86, eliminating 100% of BasinKV row-0 drift (`max_abs: 0.4586 -> 0.0000`). Stage dumps confirmed remaining multi-row drift is intrinsic to BasinKV's per-step `submit_lookahead_f32` sparse reselection rather than SWA or ZipVerify rounding. Both canonical flags remain opt-in; production defaults are unchanged.
- **Preserved production profile**: DFlash-2 (`agent mix`) remains the default; CLI, HTTP API, Pi integration, `bel-monitor`, `--reasoning off`, and other model architectures are preserved.

## Measured performance (RTX 3060 12 GiB SM86, i5-12400, 16 GiB DDR4)

### G07 9-prompt HTTP suite (`agent mix`, `-c 262144`, greedy, pinned date `2026-12-21`)

- All rounds: **`36.66 tok/s`** (`1558` rounds, `4558` tokens, `2.93` commit/rd, `11.59 ms` proposal, `67.11 ms` verify; G07: `35.89 tok/s`)
- Reasoning: **`36.29 tok/s`** (G07: `36.25 tok/s`); 4-prompt reasoning subset: `36.97 tok/s` (`mix`), `38.49 tok/s` (`32223`)
- Natural language: **`26.53 tok/s`** (G07: `25.52 tok/s`)
- Code / source: **`62.26 tok/s`** (G07: `59.30 tok/s`)
- Tool arguments: **`167.35 tok/s`** (`100.0%` accept)
- SWA code repeat (`validate_server.py --agent --tokens 128 --long`): **`161.94` cold / `164.01` cached API tok/s** (`30/30` accepted)
- Uncapped Java (`employee_payroll.txt`, natural stop at `3,203` tokens, `28.711 s`): **`145.42 tok/s`** source, **`114.24 tok/s`** weighted (static Java 8 check passed all requirements; `javac` not installed on test host)
- SoloSpec F16 fallback (4-prompt reasoning): **`22.87 tok/s`** (`84.10 ms` verify, down from `85.90 ms`)

### Populated context scaling (`4K -> 524K`, `mix:512`, `INT8` BasinKV)

| Populated | Prefill (`seg_tps` pp/s) | `base` 3-dom | `code da2` | `da2` 3-dom | `ver/rd` ms | `dft/rd` ms | `tot/rd` ms | VRAM free MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 902.47 | 11.794 | 127.33 (64/64) | 71.443 | 86.16 | 12.95 | 99.54 | 310.9 |
| 32,768 | 890.39 | 11.813 | 158.81 (64/64) | 46.024 | 86.08 | 12.93 | 99.33 | 310.9 |
| 131,072 | 886.89 | 11.791 | 126.80 (64/64) | 62.178 | 85.78 | 13.45 | 99.61 | 310.9 |
| 262,144 | 883.46 | 11.813 | 126.15 (64/64) | 67.124 | 85.76 | 14.39 | 100.56 | 310.9 |
| 524,288 | 870.68 | 11.797 | 124.55 (64/64) | 67.212 | 85.98 | 15.63 | 102.02 | 310.9 |

- `4K -> 524K` retention: prefill `96.5%` (`+18.4%` vs G06 `43224:256`), `base` decode `100.0%`, `ver/rd` `100.2%`, `tot/rd` `97.6%`.
- `524,288` multi-needle retrieval: `key_alpha` (`724913`) hit in both modes; `key_beta` (`391847`) exact `19/19` to `<|eot|>` (`46.93 tok/s` `da2`).
- HTTP 32K passkey (`validate_server.py --long`): `888.53 pp/s` cold, `14.26 ms` cached repeat.
- `1,048,576` was not re-run in v0.10.2 (carried forward from G06 and v0.10.1 validated runs).

## Recommended production launch command

```bash
"$HOME/Betelgeuse/build-glimmer-rc1/bin/bel-server" \
  -m "$HOME/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF/Muse-Glimmer-1.5-30B-FQ4-G256.gguf" \
  -c 262144 --parallel 1 --host 127.0.0.1 --port 18080 \
  -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode agent \
  --glimmer-draft "$HOME/Models/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF/drafts/Muse-Glimmer-DFlash-mix.gguf"
```

## Known limitations

- Reasoning (`36.29 tok/s` G07 suite; `38.49 tok/s` with `32223` draft on 4-prompt reasoning) and natural language (`26.53 tok/s`) remain slightly below the aspirational 40-54 / 35-45 tok/s targets due to the RTX 3060 `zip_verify_k<8>` (`~65.3 ms`) and DFlash proposal (`~11.6 ms`) floor.
- Multi-row BasinKV speculative-vs-ordinary equivalence differs due to per-step `submit_lookahead_f32` sparse reselection; use `--glimmer-mode base` for reference outputs.
- `topk_delta_select_evict_rebind_kernel` (`grid=2`) adds `+2.68 ms/rd` to draft latency from `4K` to `524K`.
- See `research/glimmer/g09/REPORT.md` for full details.
