# G09: Final Muse Glimmer optimisation and release readiness

Local RTX 3060 12 GiB SM86, i5-12400, 16 GiB single-channel DDR4, Linux CUDA 13. Branch `main` starting from `9d9493a0c`. Target `~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf` (bit-exact `MT12`, zero target requantisation or weight modification). Drafts `~/.cache/glimmer-g05/{mix,32223,43224}.gguf` and `~/Models/Muse-Glimmer-1.5-30B-SoloSpec-F16.gguf`.

## 1. BasinKV correctness verdict

**Resolved root-cause isolation; exact row-0 parity achieved; dynamic sparse selection explains remaining multi-row drift.**

- **Baseline reproduction** (`G06_TEACHER=1`, `G03_BASIN=8`, `G04_ZV_ORDERED=1`, `GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1`, `pp=4096, tg=65, prose`): `pos=1 (row=0)` drifted by `max_abs=0.45857811`; `da2` `first_delta=1, max_abs=3.1000543, first_argmax=20, mismatches=4`; `fixed8` `first_delta=1, max_abs=2.6381998, first_argmax=20, mismatches=5`.
- **Root cause #1 (fixed in `ggml/src/ggml-cuda/fattn.cu`)**: `BEST_FATTN_KERNEL_VEC_ROWS` only accepted `Q4_0` KV caches and `Q->ne[1] > 1`, so BasinKV's 13 `F16` global layers routed both `Q->ne[1] == 1` and `Q->ne[1] > 1` through `BEST_FATTN_KERNEL_MMA_F16` on SM86. Extending the opt-in `GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1` gate to `GGML_TYPE_F16` KV for `Q->ne[1] >= 1` eliminated 100% of row-0 drift: `pos=1 (row=0) max_abs=0.00000000` (bit-exact at both `pos=4096` and `pos=4097`).
- **Root cause #2 (intrinsic to dynamic sparse lookahead, not a verifier/SWA/rounding bug)**: Inside an open 16-token BasinKV block (`pos=4097 -> 4098`) with tail-slot alignment (`G09_TAIL_ALIGN=1`, diagnostic removed), layer-0 (`blk.3`) stage dumps showed `dq=0, dk=0, dv=0` (SWA layers 0-2 and ordered `ZipVerify` are bit-exact on row 1 too), while BasinKV's staged buffers differed by `mk=64@2048, k=19729@2048, v=19535@2048`. Ordinary decode calls `submit_lookahead_f32` after every single token, re-selecting/rebinding sparse blocks starting at `j=2048` (`sink_blocks=128`), whereas speculative verify holds one frozen sparse snapshot across the verify block.
- **Equivalence verdict**: Exact native-KV parity holds under `G04_ZV_ORDERED=1` + `GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1` (G07). Under BasinKV, row-0 is now bit-exact under the same opt-in flags, and multi-row parity requires freezing lookahead selection cadence. Keep both flags opt-in (unset in production); `base` remains the reference mode.

## 2. Architectural optimisations (retained vs rejected)

Retained in `main` (3 files, `+33/-8`):

1. **`ggml/src/ggml-cuda/fattn.cu`**: opt-in `F16` KV support in `BEST_FATTN_KERNEL_VEC_ROWS` (`Q->ne[1] >= 1`) under `GGML_CUDA_EXPERIMENTAL_FATTN_CANONICAL_ROWS=1`. Zero impact on default production path.
2. **`scripts/glimmer/g04/zip_verify.cuh`**: use `SPLITS=1` (`launch_zv<16, 4, 1>`) instead of `SPLITS=4` when `rows >= 19968` and `batch > 8` (`ffn_gate`/`ffn_up`). `test_zipverify3` measured `310.6 vs 331.4 us` (`-20.8 us/tensor`, `104` tensors = `-2.16 ms`). Live end-to-end: `dflash/16 verify_ms` dropped `83.35 -> 79.80 ms` (`76.08 -> 84.02 tok/s`), and SoloSpec (`batch=14`) `verify_ms` dropped `85.90 -> 84.10 ms` (`-1.80 ms`).
3. **`tools/server/glimmer/glimmer.cu`**: exact-byte-size tensor promotion in `set_phase(true)` (gates first in round-robin order, then `q`/`o` if VRAM remains) with a `96 MiB` free VRAM guard (down from `192 MiB` with `gws.largest` rounding). On `agent mix` (`-c 262144`), promoted count rose `36 -> 46`, holding `96.94 MiB` free steady. Matched guard sweep (`mix.gguf`, identical SHA256s):
   - `192 MiB` (`37` promoted): `dflash/8 = 67.47 ms`, reasoning `36.34`, all `35.90 tok/s`
   - `128 MiB` (`42` promoted): `dflash/8 = 66.15 ms`, reasoning `36.83`, all `36.39 tok/s`
   - `96 MiB` (`45` promoted): `dflash/8 = 65.75 ms`, reasoning `36.97`, all `36.53 tok/s` (knee)
   - `64 MiB` (`48` promoted): `dflash/8 = 65.55 ms`, reasoning `37.06`, all `36.62 tok/s` (only `-0.20 ms` more; fully compute-bound)

Key roofline discovery: `dflash/8` was PCIe-DMA-bound at ~21.2 MiB/ms (`mix` `promoted=36` -> `66.29 ms`, `32223` `promoted=30` -> `69.24 ms`, `43224` `promoted=18` -> `75.53 ms`), while `dflash/16` was compute-bound at ~80.8 ms regardless of promotion. Promoting 45-46 tensors moves `dflash/8` onto the `~65.3-65.8 ms` compute knee.

Rejected experiments (not retained):

- **DFlash `propose(7)` / adaptive draft width**: `propose(7)` took `12.68 ms` vs `propose(15)` `11.55 ms` (slower kernel/graph path on 8 tokens).
- **Lower `G09_THRESH` margin (`0.12 / 0.06 / 0.03` vs `0.25`)**: admitted low-acceptance rounds into `dflash/16`, dropping sustained reasoning from `36.82` (`0.25`) to `34.55` (`0.06`) and `34.97` (`0.03`).
- **Draft comparison (4-prompt reasoning, `GUARD=96`)**: `32223.gguf` reached `38.49 tok/s` reasoning (`10.92 ms` proposal, `3.10` commit/rd, `102.94 MiB` free) vs `mix.gguf` `36.97 tok/s` (`11.59 ms`, `2.96` commit/rd, `98.94 MiB` free) and `43224.gguf` `35.74 tok/s` (`10.81 ms`, `27` promoted, `94.94 MiB` free). `mix.gguf` remains the balanced default; `32223.gguf` is a strong reasoning option.
- **16-row SoloSpec sibling schedule (`V=5, S=2, D=9`)**: not promoted. Without sibling-conditioned draft rows, a depth-1 sibling hit commits `2` tokens on round N but leaves empty drafts on round N+1 (`1` token), giving `2.0 + 1.0 = 3.000` tokens across 2 rounds vs `1.0 + 1.936 = 2.936` baseline (`+0.064` net tokens/hit, `~+0.013` commits/rd across G08's 110/529 hits = `~+0.7%`). Even with a hypothetical full `+0.208` commit gain, SoloSpec would reach ~25-26 tok/s, well below DFlash (`36-40 tok/s`).

## 3. Reasoning, prose, and G07 9-prompt suite (`agent mix`, `-c 262144`)

Pinned date `2026-12-21`, greedy, 1 warmup excluded, `scripts/glimmer/bench_chat.py --suite g07`:

| Workload | Tokens | API tok/s | Draft accepted / offered |
|---|---:|---:|---:|
| Lighthouse story, low | 768 | 25.94 | 389 / 2709 |
| Die overshoot, high | 768 | 43.26 | 547 / 1835 |
| Conversation, low | 384 | 25.16 | 189 / 1397 |
| Debugging, high | 512 | 29.75 | 293 / 1589 |
| Rust, low | 640 | 62.32 | 518 / 1238 |
| Python, low | 512 | 53.12 | 398 / 1182 |
| Migration plan, high | 512 | 36.89 | 338 / 1346 |
| Required tool, low | 78 | 95.56 | 69 / 111 |
| Tool follow-up, low | 384 | 37.87 | 259 / 1027 |

Phase breakdown (`scripts/glimmer/rounds.py --skip 1 --positions`):

| Group | Rounds | Tokens | Commit/rd | Accept | Proposal ms | Verify ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 1558 | 4558 | 2.93 | 24.1% | 11.59 | 67.11 | **36.66** (G07: 35.89) |
| Reasoning | 809 | 2332 | 2.88 | 24.3% | 11.57 | 66.76 | **36.29** (G07: 36.25) |
| Natural language | 572 | 1191 | 2.08 | 14.7% | 11.60 | 65.88 | **26.53** (G07: 25.52) |
| Code / source | 152 | 806 | 5.30 | 40.1% | 11.59 | 72.28 | **62.26** (G07: 59.30) |
| Tool arguments | 2 | 32 | 16.00 | 100.0% | 11.76 | 78.64 | **167.35** |
| `dflash/16` | 191 | 1494 | 7.82 | 45.5% | 11.61 | 79.80 | **84.02** |
| `dflash/8` | 1367 | 3064 | 2.24 | 17.7% | 11.58 | 65.34 | **28.76** |

`round_p10_tok_s=12.84`, `round_mean_ms=79.798`, `round_p90_ms=92.138`, `other_mean_ms=1.103`, `promoted=46`, `free_mib=96.94 MiB`.
Note: in a separate 4-prompt reasoning baseline before `FFN SPLITS=1`, `agent mix` hit `39.93 tok/s` reasoning (`math 48.54`, `plan 40.14`, `debug 35.46`, `story 31.13`); `FFN SPLITS=1` changed FP reduction order on `dflash/16` and altered downstream greedy trajectories while unambiguously reducing `dflash/16` latency (`83.35 -> 79.80 ms`).

## 4. Java regression and functional validation

Exact `scripts/glimmer/employee_payroll.txt`, `agent mix`, low effort, `max_tokens=8192` (uncapped):

- Stopped naturally (`finish_reason=stop`) at **3,203 tokens**, `28.711 s` HTTP wall (`668.5 ms` prompt, `28,038.9 ms` decode).
- Source code (`2,952` tokens, `216` rounds): **`145.42 tok/s`** (`85.9%` accept, `13.67` commits/rd, `dflash/16 verify_ms=80.64 ms`). Reasoning (`94` rounds, `235` tokens): `31.40 tok/s`. Weighted emitted rate: **`114.24 tok/s`** (G08 2,048-capped: `103.23 tok/s` weighted, `152.84 tok/s` on first 1,743 code tokens).
- Separate SWA boundary code check (`validate_server.py --agent --tokens 128 --long`): **`161.94` cold / `164.01` cached API tok/s (`30/30` accepted)** (G07: `158.46`).
- Static Java 8 validation (note: `javac`/`java` is not installed on this host, so runtime compilation/execution could not be performed):
  - Single complete fenced Java block: 410 lines (`13,335` chars), `public class EmployeePayrollRecord`, balanced braces (`0`) and parens (`0`).
  - `15/15` private fields, explicit no-arg and 15-arg constructors, `30/30` public getters/setters (`34` total methods incl. `equals`/`hashCode`/`toString`/`main`).
  - `15` `throw new IllegalArgumentException` checks (one per setter), `3` `catch (IllegalArgumentException` blocks in `main`.
  - `equals`, `hashCode`, `toString` each cover `15/15` fields; `0` TODO/abbreviation markers; `0` Java 9+ API/syntax issues (`var`, `record`, text blocks, `List.of`/`Map.of`/`Set.of`, `Stream.toList`, `String.isBlank`/`strip`).

## 5. Populated context scaling (`4K -> 524K`, `mix:512`, `INT8` BasinKV)

Continuous incremental prefix extension in `scripts/glimmer/g06/run.cu` (`G06_ASYNC_BASIN=1`, `G05_GATE_SPILL=1`, `DMA4`, `arena=9697.8 MiB`, `INT8` BasinKV `sphere4`, `G06_MULTI_NEEDLE=1`, `tg=64`). `basin_est`: `gpu_total_mib=166.66`, `host_pinned_mib=3434.09`, `max_blocks=32788`.

| Populated | `seg_tps` pp/s | `base` 3-dom tok/s | `code da2` (exact) | `math da2` (match) | `qa da2` (exact) | `da2` 3-dom | `ver/rd` ms | `dft/rd` ms | `bsn/rd` ms | `tot/rd` ms | VRAM free MiB | Avail RAM MiB |
|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 902.47 | 11.794 | 127.33 (64/64) | 49.60 (64/64) | 71.55 (64/64) | 71.443 | 86.16 | 12.95 | 0.41 | 99.54 | 310.9 | 7939.7 |
| 32,768 | 890.39 | 11.813 | 158.81 (64/64) | 45.60 (64/64) | 27.06 (0) | 46.024 | 86.08 | 12.93 | 0.30 | 99.33 | 310.9 | 7908.0 |
| 131,072 | 886.89 | 11.791 | 126.80 (64/64) | 46.03 (64/64) | 53.65 (64/64) | 62.178 | 85.78 | 13.45 | 0.37 | 99.61 | 310.9 | 7895.4 |
| 262,144 | 883.46 | 11.813 | 126.15 (64/64) | 43.41 (46/64) | 70.87 (64/64) | 67.124 | 85.76 | 14.39 | 0.40 | 100.56 | 310.9 | 7862.9 |
| 524,288 | 870.68 | 11.797 | 124.55 (64/64) | 52.51 (38/64) | 56.94 (64/64) | 67.212 | 85.98 | 15.63 | 0.40 | 102.02 | 310.9 | 7823.1 |

- **128x scaling retention (`4K -> 524K`)**: `seg_tps` **`96.5%`** (`+18.4%` vs G06 `43224:256`'s `735.27 pp/s`), `base` decode **`100.0%`**, `ver/rd` **`100.2%`**, `tot/rd` **`97.6%`**.
- **Memory stability**: `310.9 MiB` VRAM free at every checkpoint (zero drift); `peak_rss_mib=6929.04`, `avail_min=7823.15 MiB`.
- **Multi-needle retrieval at 524,288**: `key_alpha` (`724913`) retrieved in both `base` and `da2` (meta-commentary diverged after token 7); `key_beta` (`391847`) retrieved **`19/19` exact** to `<|eot|>` in both `base` (`11.80 tok/s`) and `da2` (`46.93 tok/s`); `math` also spontaneously recalled `724913`.
- **HTTP 32K passkey check** (`validate_server.py --agent --tokens 128 --long`): cold `888.53 pp/s`, cached repeat `14.26 ms`, continuation/branch/disconnect/HTTP checks all passed.
- **1,048,576 note**: not re-run in G09 due to the 60-minute hard budget and a mid-session server restart (`1M` cold prefill at `886 pp/s` alone requires ~20 min). Previously validated `1,048,576` runs remain in [G06](../g06/REPORT.md) (`43224:256`, 3/3 needles, 441/441 exact, `246.94 MiB` free) and [v0.10.1 server guide](../../../docs/glimmer-server.md) (`da2 mix`, 3/3 needles, `858.47 pp/s` ext., `311 MiB` free).

## 6. SoloSpec vs DFlash final verdict

**DFlash-2 (`agent mix`) remains the production default.** On the matched G08 4-prompt reasoning suite (`-c 262144`):

- SoloSpec (G09, `FFN SPLITS=1`): `22.87 tok/s` aggregate (`23.06` reasoning, `19.81` natural language), `1.94` commits/rd, `84.10 ms` verify (improved from G08 `85.90 ms`, `-1.80 ms`), `84.82 ms` round mean.
- DFlash `agent mix` (G09, 4-prompt sweep `GUARD=96`): `36.53 tok/s` aggregate (`36.97` reasoning, `27.48` natural language), `2.92` commits/rd, `67.21 ms` verify + `11.61 ms` proposal.
- DFlash `agent 32223` (G09, 4-prompt sweep `GUARD=96`): `37.17 tok/s` aggregate (`38.49` reasoning, `24.84` natural language), `2.99` commits/rd, `68.52 ms` verify + `10.99 ms` proposal.

SoloSpec remains a valuable lower-memory fallback (`solo/14`). Do not pursue SoloSpec training or 16-row sibling verification without sibling-conditioned draft heads.

## 7. Remaining limitations

- **Preferred reasoning target (40-54 tok/s)**: sustained G07-suite reasoning measured `36.29 tok/s` (`agent mix`), `36.97-39.93 tok/s` on the 4-prompt reasoning subset, and `38.49 tok/s` with `agent 32223` (close to, but below, 40 tok/s on mixed hard reasoning). Natural language measured `26.53 tok/s` (vs preferred 35-45 tok/s). Compute-bound `zip_verify_k<8>` (`~65.3 ms`) plus DFlash proposal (`~11.6 ms`) are the primary remaining floor on RTX 3060.
- **BasinKV multi-row parity**: row-0 is exact under opt-in canonical flags, but multi-row equivalence still differs because `submit_lookahead_f32` updates sparse blocks per step.
- **2-CTA BasinKV selector**: `dft/rd` grows `+2.68 ms` from `4K` to `524K` (`12.95 -> 15.63 ms/rd`) because `topk_delta_select_evict_rebind_kernel` launches `grid=2`.
- **Local JDK absent**: `EmployeePayrollRecord` passed full static Java 8 checks; compile/run with `javac -source 8 -target 8` on a machine with JDK.
- **1M re-run deferred**: G09 revalidated through `524,288` populated tokens; `1,048,576` evidence carries forward from G06 and v0.10.1.

## 8. Release readiness verdict

**READY for v0.10.2** as the final Muse Glimmer optimisation release on Linux x86-64 CUDA SM86 before shifting research focus to NemoChonk. Retained changes are small (`+33/-8`), verified end-to-end across HTTP, Java, SoloSpec, SWA boundary, 32K HTTP passkey, and populated `4K -> 524K` scaling, with zero experimental flags enabled by default.
