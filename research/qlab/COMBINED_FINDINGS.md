# Q-Lab Round 01 — Combined findings

Coordinator synthesis, 2026-12-22. Baseline: N04 actual 3.81996 BPW
(bank-wide, 336 projections, 1.057B weights); frozen CE 3.81574 BPW.
All BPW figures below are all-inclusive unless labelled screening CE.

## What ran

| Agent | Status | Headline |
|---|---|---|
| Q01 codebook predictors | negative (salvaged) | best codebook 3.76323 est. vs N04 3.75740 CE before side costs (see audit) |
| Q02 neural entropy models | **not run** (session died) | script only; largest open gap |
| Q03 cross-projection (W2 from W1) | negative | joint CE 3.84981 vs N04 replication 3.84998 on identical bytes; gain 0.00017, not layer-robust |
| Q04 joint-block reversible coding | **measured improvement** | actual 3.75728 vs matched N04 smallest 3.76037 on identical bytes (4-layer slice) |
| Q05 generative + residual | negative | generator total 3.86581 vs scale-only 3.86457 on identical bytes (held-out layer 14) |
| Q06 wildcard (Haar lifting) | refuted | magnitude gain −0.06310 BPW vs replicated N04 (threshold +0.020) |

## The one robust conclusion: the sign term is the wall

Every Round 01 attack on magnitudes, scales, or cross-projection structure
moved the total by ≤0.006 BPW, and the only encoder-verified gain (Q04,
−0.0031 BPW) is within layer-selection uncertainty. Meanwhile the sign term
stayed at 1.000 bit/weight under every context tried across N02, N04 and
all six Q-Lab agents (6-neighbour joint, magnitude+scale, rank-1, nearest
expert, W1-derived, generator-derived). Arithmetic consequences:

- HOT 2.5 BPW requires magnitude+scale ≤ 1.5 BPW (a 1.32-bit magnitude gain
  from 2.82) — no tested predictor is within 0.01 bit of that.
- WARM 1.5 BPW requires magnitude+scale ≤ 0.5 BPW.
- COLD 0.6 BPW is **below the sign term alone** (1.0 bit). It is
  unreachable unless signs become >0.4 bit/weight predictable, which no
  measurement in this programme has ever hinted at.

These are failures of tested predictors, not impossibility proofs — but
Round 01 strengthens the case that the targets are not reachable by
refining per-symbol contexts. The remaining untested territory is exactly
what Q02 was supposed to cover (nonlinear learned predictors) plus
genuinely joint block-level structure beyond Q04's sequential factorisation.

## What Q04 actually established

A sequential joint-block factorisation — scalebin × channel ×
(seen6/seen7 counts + deadline) — with frozen group tables beats N04's
peak-state model in actual encoded bytes on 48 projections, with
0 mismatches and signed zeros/scale bytes preserved. The gain is small
and mostly from frozen-table amortisation + left-bin scale context, not
from the richer block state (0.006 mag BPW on slices). Enumerative
counts+permutation coding and bitplane schemes were measured and correctly
rejected. Q04's proposed gate — held-out-layer transfer of frozen tables —
is the correct next test before any bank-wide claim.

## What the negatives rule out (with evidence, not vibes)

- Codebook/lattice/additive predictors for magnitudes (Q01): index costs
  dominate; held-out-layer transfer fails.
- W1→W2 structural prediction (Q03): the only real correlation
  (intermediate-axis RMS, r≈0.70) is redundant with N04's own-column class;
  latent axis, signs, scales, transpose, low-rank all nil.
- Generative compression (Q05): generator-only size is not compression;
  exact-hit 18.9% (mode rate), signs 1.000 bit under every generator.
- Reversible transforms (Q06): row/column lifting loses because the
  vertical correlation is a stationary per-column property, not local
  smoothness (previous-row adds 0.0000065 BPW beyond channel class).

## Round 02 priorities (coordinator recommendation)

1. **Run Q02 for real.** It is the only assignment that could find
   nonlinear sign/magnitude structure. Pure-numpy script exists; run it
   first, then decide on a GPU exclusive slot.
2. **Q04 transfer test** (held-out layers, frozen tables, actual BPW).
   If it holds, Q04 becomes the new baseline for all comparisons.
3. **Joint-block structure beyond sequential factorisation** — e.g.
   block-level enumerative coding conditioned on channel classes (Q04
   measured the uniform-arrangement version and rejected it; the
   channel-conditioned version is the untested refinement).
4. **Sign-term attack, explicitly.** Any Round 02 proposal must state
   what mechanism could make signs predictable (they are not under any
   local, global, or cross-projection context tested). If none, say so
   and re-scope targets to magnitude-only gains (realistic ceiling
   ~3.75 BPW bank-wide, not 2.5).

## Bibliography (verified from repo files only)

- `research/nemochonk/N02.md` — Pulsar baseline; sign/magnitude/scale
  entropy measurements; bit-plane entropies.
- `research/nemochonk/N03.md` — Pulsar follow-up.
- `research/nemochonk/N04.md` — predictive MXFP4 baseline; reference
  audit (Heilper & Singer 2508.19263; Tan et al. 2606.15789; PTWM 1.1.0;
  QMoE 2310.16795; DeepZip; L3C 1811.12817; PAQ logistic mixing).
- `research/nemochonk/n04/*.json` — bank census, probe, run, compact,
  sweep measurements.
- `scripts/nemochonk/n04_probe.py`, `n04_bank.py`, `n04-codec.cpp`,
  `n02-codec.cpp` — split/unpack/model harness and rANS codecs.
- Q-Lab Round 01 reports: `research/qlab/Q01/REPORT.md` (salvaged),
  `Q02/STATUS.md` (not run), `Q03/REPORT.md`, `Q04/REPORT.md`,
  `Q05/REPORT.md`, `Q06/REPORT.md`.

No external literature was independently verified during Round 01; agent
reports that mention background sources (e.g. JPEG 2000 lifting, FPZIP/SZ)
flag them as background knowledge, not verified citations.

## Archive audit (before Round 02)

All six JSON artifacts parsed and all Python files compiled. Checked the archived negative summaries against their result files, not independent reruns. Q02 is untested code, not a result. Rebuilt the Q04 and N04 executables and reran `q04_run.py`: both Q04 modes matched the archived byte breakdown for all 48 records, with zero mismatches. Frozen tables total 21,562 B; 71,065,856 B of records including directory. N04 matched summary and Q04 CE reproduced exactly. The Q04 throughput timer excludes class extraction and reuses in-memory frozen tables. Q04's encoder comparison is not a transfer test.

Errata to the historical reports: Q01's 3.75740 is frozen CE, not an all-in baseline. Compare 3.7553305 + 6/768 vs 3.7574011 + 1.5/768 before common framing and table costs: the codebook loses 0.00379 BPW, not a demonstrated 0.00583. The layer-37 screen tested CQ without peak, not the selected peak variant. Q05's zlib payload excludes parameters and framing. Q06 checks the lifting inverse, not a compressed stream. N04's 3.81996 is a stratified sample, not a complete bank encode. Scale cost is about 0.03 BPW, not 0.5; there is no evidence for the latter claim. No sign result is a universal bound.
