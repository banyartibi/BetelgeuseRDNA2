# Q01: Quantisation-inspired codebook predictors — SALVAGED REPORT

> **Coordinator note:** the Q01 agent completed its experiments (screen + confirmation
> + held-out-layer + supplement, `results.json`, `results_supplement.json`) but the
> session died on the free-usage limit before writing this report. This file was
> written by the coordinator from the agent's own `results.json` / run logs only —
> no numbers were recomputed or invented. Treat as a salvaged record, not the
> agent's own write-up.

## Hypothesis

Discrete-representation predictors (shared codebooks over channel/block vectors,
additive/multi-codebook, lattice-style) can predict MXFP4 magnitude codes better
than N04's per-symbol scale-bin x channel-class x peak-state contexts, once
codebook storage and index/residual costs are charged.

## Method (from `q01_experiment.py`, `q01_supplement.py`)

- Subject: NemoChonk Nano MXFP4 expert bank, layers {3, 14, 25, 37}; splits via
  `n04_probe.split` (seed 400+layer): train draws 0-2, screen draw 3,
  confirmation draws 6-7; layer 37 held out entirely for the held-out-layer test.
- Coverage: screen 12 pairs / 75.5M weights; confirmation 24 pairs / 151.0M
  weights; held-out-layer-37 18 projections.
- Predictors: N04 baselines (scale-only, channel-only, scale+channel) vs
  codebook predictors CQ (channel/block codebooks, K=32/64/256, frac/meanbin
  variants, per-layer tables vs global) and BQ/LAT/AQ families. Totals =
  idealised `-sum log2 p` + itemised overhead (codebook bytes, assignment bits,
  header). **No byte encoder was built** — BPW figures are labelled estimates.
- Sign: raw 1.0 bit/weight in all totals (sign CE given (ebin,mag) reported
  separately in results). Scale: N04 two-context frozen tables.

## Results (confirmation, draws 6-7, tier-weighted)

| Model | Mag CE | Frozen CE | Est. all-in BPW |
|---|---:|---:|---:|
| N04 scale-only | 2.81952 | 3.85103 | 3.85103 |
| N04 scale+channel | 2.72589 | 3.75740 | 3.75740 |
| **CQpeak_frac64 (selected on screen)** | **2.72382** | 3.75533 | **3.76323** |
| CQ_frac32_txassign | 2.72400 | 3.75600 | 3.76500 |
| CQ_frac64_txassign | 2.72400 | 3.75600 | 3.76500 |
| BQ16 / BQ64 / BQ256 | 2.72-2.76 | 3.75-3.80 | 3.93-3.95 |
| LAT64 | 2.70 | 3.74 | 3.93 |
| AQ32 | 2.64 | 3.67 | 3.99 |

Screen (draw 3): CQpeak_frac64 mag 2.67192 vs N04_both 2.67262 — a 0.0007-bit
mag gain, already smaller than its 0.00781 BPW assignment overhead.

**Verdict: negative.** The best codebook predictor gains 0.00207 bit of
magnitude CE on confirmation but loses 0.00583 BPW all-in to N04 scale+channel
(3.76323 vs 3.75740). Held-out layer 37: CQ_frac64_txassign 3.86119 vs
N04_both 3.84790 — codebooks do not transfer across layers either. Block/lattice/
additive families lose by 0.17-0.23 BPW (index costs dominate).

## Supplement (`q01_supplement.py`)

Joint scale+channel+peak magnitude CE 2.81115 vs scale-only 2.81952
(gain 0.00837 bit) — consistent with N04's channel/peak gains; no new term
found. Codebook-index entropies (script definition) reported in
`results_supplement.json`.

## Exactness

Repack round-trip: 0 mismatches over 13,369,344 positions; block-quantisation
residual round-trip: 0 mismatches over 226,492,416 positions. (No full encoder,
so no encode/decode MB/s claim.)

## Limitations

- 4-layer subset; N04 bank-wide frozen CE is 3.81574 / actual 3.81996 — the
  3.75740 N04 figure here is on Q01's cheaper subset, not bank-wide.
- Idealised entropy estimates, not encoded bytes; assignment overhead is
  charged as idealised bits, not a real index stream.
- Sign term untouched (raw 1.0 bit) in all models.

## Next experiment (coordinator suggestion)

Combine Q04's joint-block sequential factorisation with Q01's codebook
predictors as *additional contexts* (not replacements): does a codebook
context add anything beyond scale x channel x blockstate on confirmation
draws? Q01's evidence says the marginal value is <=0.002 bit — test once,
then drop the codebook line if confirmed.
