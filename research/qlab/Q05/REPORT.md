# Q05: Generative and residual compression (COLD-leaning)

## Verdict

Negative. No tested shared generator beats the scale-only histogram on held-out
experts, on held-out layers, or after charging its parameters. On identical
bytes the best generator total is the scale-only baseline itself. A compact
generator's parameter cost is negligible when shared over the bank, but the
residual it leaves is not smaller: magnitudes stay at ~2.84 BPW given scale
and signs stay at 1.000 bit. The generator-only size (~1e-6 BPW amortised) is
**not** compression; it is a lossy predictor that gets 18.9% of magnitudes and
9.4% of full codes exactly right, with the remaining ~81% of magnitudes paid
for in exact corrections.

Term attacked: **magnitude** (primary, ~2.84 BPW given scale on these bytes),
sign secondary. This is a COLD-storage hypothesis because encode is expensive
and decode in the measured exact scheme is slow, but throughput is reported
below regardless. For scale: even a perfect magnitude generator leaves
sign 1.0 + scale ~0.024 = 1.024 BPW, above the 0.6 COLD aspiration. HOT 2.5
would require magnitude <= ~1.48 BPW at sign 1.0; nothing here moves magnitude
by more than 0.001 BPW (in the wrong direction).

## Hypothesis and generators

Hypothesis: a compact mathematical/learned generator shared across experts
(and layers) can predict part of each MXFP4 tensor - from coordinates, from
shared per-axis (row/column) magnitude profiles, or from a per-record low-rank
factorisation - well enough that the exact residual (magnitude delta under the
generator distribution, sign XOR, plus scales) is smaller than the N04
scale-conditioned residual (magnitude ~2.82 BPW given scale, sign 1.0) after
charging all generator parameters.

Three generator families were tested decisively, all as predictors only.
Every original nibble (including both signed zeros) is restored by the
correction; no lossy output is presented as storage anywhere in this report.

1. **Shared coordinate MLP (implicit neural representation).** One joint
   hand-rolled NumPy MLP (no torch): 49 inputs -> 64 (ReLU) -> 32 (ReLU) ->
   magnitude softmax (8) and sign logit heads. Inputs per symbol: scale_bin/5,
   clipped exponent offset, position-in-block/31, block fraction, row and
   column fractions, width flag, sin/cos Fourier features of row/column
   fraction at frequencies 1..256 (9 frequencies), and a 6-way scale_bin
   one-hot. The decoder knows all inputs: scales are decoded first, then the
   generator predicts, then corrections restore codes. 5,577 parameters,
   transmitted FP16 = 11,154 bytes, once for the whole bank.
2. **Shared per-axis profile lookup.** Per width (768 / 4096), pooled mean
   magnitude per row index and per column index over training experts,
   octile-binned. Magnitude contexts: scale_bin x row_bin, scale_bin x
   col_bin, scale_bin x row_bin4 x col_bin4, scale_bin x row_bin8 x col_bin8,
   with 0.5-smoothed train histograms. Profile vectors are 9,728 uint8 values
   once. This is the lookup-table limit of what a coordinate generator could
   memorise about shared axes, so it bounds the MLP's coordinate signal.
3. **Per-record low-rank SVD generator.** Per projection, rank-8/16/32 SVD of
   the signed scale-free value matrix (E2M1 values 0,1,2,3,4,6,8,12 with sign).
   Prediction: nearest E2M1 magnitude and sign of the truncated reconstruction.
   Factors are charged per record (FP16: rank x (rows+cols) x 2 bytes).
   Residual entropies here are fitted on the same projection (labelled
   empirical, optimistic), and predictions use unrounded factors while FP16
   bytes are charged (also optimistic).

Baselines on identical bytes: G0 = magnitude histogram conditioned on
scale_bin = clip(E8M0-118, 0, 5) (the N04 scale context), sign conditioned on
(magnitude, scale_bin), scales conditioned on previous block's scale_bin.
N04's published numbers (frozen CE 3.81574, actual 3.81996 BPW) are on a
different, all-layer confirmation sample that includes early layers where the
per-record channel effect is large; they are not directly comparable to the
late-layer bytes below, so all comparisons here are against G0 recomputed on
the same projections.

## Training protocol and splits

- Checkpoint (read-only): `~/Models/NemoChonk-Nano-95B-A7B.gguf`, via
  `n04_bank.inventory()`; full projections unpacked block = E8M0 byte + 16
  packed bytes (cols i, i+16), code = sign<<3 | magnitude.
- Splits from `n04_probe.split` (seed 400+layer, tiers hot/warm/cold =
  first 51 / next 205 / remaining 256 by route hits):
  train draws {0,1,2} on layers {19,30} (9 experts/layer, 36 projections);
  test draw 3; confirmation draws {6,7}. Layer **14 is never used in any
  fitting** (profiles, histograms, MLP) and is the headline held-out-layer
  test; layers 19/30 test draws are the within-layer held-out-expert test.
- Generator fitting subsample: 60,000 uniformly drawn symbols per training
  projection (2.16M symbols) for the MLP; profiles and histograms were
  accumulated over all symbols of the training projections. Corrections were
  evaluated on **full** projections: test 18 projections (56,623,104 weights),
  confirmation 36 projections (113,246,208 weights), 169,869,312 weights in
  total. Aggregates are tier-weighted 51:205:256.
- MLP training: hand-rolled Adam (lr 0.003, batch 16,384, 700 iterations,
  sign loss weighted 0.3), 100k-symbol internal validation slice (symbols from
  training experts; diagnostic only). Validation magnitude CE: MLP 2.8462
  vs G0 2.8451 BPW on the same slice - the MLP does not beat the histogram
  even before expert/layer holdout. Weights were FP16-rounded before all
  evaluation (validation CE unchanged at this precision).

## Exact-hit rates and correction entropy

Tier-weighted, test draw 3. "Hit" = generator argmax/nearest code equals the
true magnitude (or sign, or both for the full code).

| Generator | Mag hit | Sign hit | Code hit | Mag resid CE (BPW) | Sign resid CE (BPW) |
|---|---:|---:|---:|---:|---:|
| G0 scale histogram | 0.1894 (L14) / 0.1870 (L19+30) | - (sign\|mag,scale argmax ~0.50) | ~0.094 | 2.8406 / 2.8459 | 1.00000 / 0.99998 |
| Profile 8x8 lookup | 0.1894 / 0.1870 | same table | ~0.094 | 2.8409 / 2.8461 | same |
| Coordinate MLP | 0.1892 / 0.1868 | 0.4999 / 0.5003 | 0.0945 / 0.0934 | 2.8417 / 2.8470 | 1.00016 / 1.00013 |
| SVD rank 8 (per record) | 0.135 | 0.555 | 0.071 | 2.8965 (empirical) | 0.9909 (empirical) |
| SVD rank 16 | 0.145 | 0.575 | 0.078 | 2.9053 (empirical) | 0.9836 (empirical) |
| SVD rank 32 | 0.152 | 0.601 | 0.085 | 2.9144 (empirical) | 0.9701 (empirical) |

SVD rank 8 captures only 3.4% of matrix energy, rank 32 only 10.4% - these
matrices have essentially flat spectra at the scales that are affordable, and
the magnitude residual entropy *increases* with rank while the sign residual
improves slightly. The sign gain at rank 32 (0.030 BPW) is bought with
0.792 BPW of FP16 factors.

Exact-hit structure: MLP magnitude misses are ~81.1-81.5% of symbols with no
useful clustering. The miss bitmap costs 0.690-0.702 BPW at independent
Bernoulli entropy, 0.817-0.824 BPW under a fitted pooled run-length code, and
0.730-0.739 BPW under zlib on the packed bitmap. Run structure compresses
**worse** than the independence entropy suggests; there is no sparse-correction
free lunch. The scale-only predictor shows the same pattern (miss run code
~0.82 vs bitmap entropy ~0.69 BPW).

Per-record (own-expert) profile diagnostics, fitted on the test projection
itself and therefore optimistic, give only 2.8460/2.8203 BPW (width 768/4096,
own-column) vs G0 2.8488/2.8375 on these late layers - the per-record channel
signal that N04 exploits is concentrated in early layers, and in any case it
is per-record side information (already N04's design), not a shared generator.

## Three-number accounting (screening estimate)

Headline: held-out layer 14, test draw 3, tier-weighted, identical bytes.
Screening CE = held-out cross-entropy under train-fitted tables / FP16 MLP,
i.e. ideal entropy coding assumed. It is an **estimate**, not encoded bytes.
The only actual-bytes codec measured is the zlib scheme below.

| Quantity | MLP generator | Profile 8x8 | G0 scale-only (same bytes) |
|---|---:|---:|---:|
| (1) Generator-only size (params amortised over 90,194,313,216 weights / 14,336 pairs) | 11,154 B once = 0.0000010 BPW (lossy; 9.4% code-exact) | 9,728 B profiles + tables once = ~0.000002 BPW (lossy distributions) | - |
| (2) Correction payload: magnitude CE + sign CE | 2.84168 + 1.00016 = 3.84184 BPW | 2.84092 + 1.00000 = 3.84092 BPW | 2.84060 + 1.00000 = 3.84060 BPW |
| Scale CE (prev-bin context, frozen) | 0.02397 | 0.02397 | 0.02397 |
| Tables/headers (once over bank) | <0.000001 BPW | <0.000002 BPW | <0.000001 BPW |
| (3) TOTAL all-in (screening estimate) | **3.86581 BPW** | **3.86489 BPW** | **3.86457 BPW** |

The MLP is +0.00124 BPW and the profile lookup +0.00032 BPW vs scale-only on
the held-out layer; within-layer (19+30) and confirmation draws {6,7} show
the same ordering (MLP total 3.86771 / 3.86818 vs G0 3.86645 / 3.86679 BPW).
Amortisation sensitivity: the MLP charged per projection standalone would be
0.0284 BPW, per layer-group (x28) over the bank 0.000028 BPW - parameter cost
is never the binding term for shared generators; the residual is. For the
per-record SVD generator the binding term *is* the parameters: rank 8/16/32
totals (empirical residuals + FP16 factors + ~0.022 scale) are approximately
4.11 / 4.31 / 4.70 BPW, all worse than 4.25 native before any optimism is
removed.

Actual-bytes exact scheme (subset): argmax prediction + zlib(predicate
residuals), i.e. scales zlib-coded, magnitude delta-mod-8 bytes zlib-coded,
sign-XOR packed and zlib-coded, on 6 full projections (layers 14/19/30,
warm draw 3, both widths; 18,874,368 weights). Mean actual size
**4.3803 BPW excluding generator parameters** (4.4087 BPW if the MLP were
charged standalone per projection; +0.000001 BPW amortised over the bank),
**mismatches = 0** on all 6 projections (reconstruction recomputes predictions
from decoded scales and the FP16-rounded parameters, then applies residuals).
This concrete scheme is worse than native 4.25 BPW because zlib on raw delta
bytes cannot realise the conditional entropy in row (2); it exists to prove
exactness of the generator+correction mapping, not as a candidate codec. An
arithmetic/rANS coder driven by the generator probabilities would be needed
to realise the screening estimate - it was not built, and the estimate shows
it would only reproduce the scale-only total.

For reference, projected full-bank size at the screening estimate is
3.866 x 10.5 GiB = ~40.6 GiB, indistinguishable from scale-only on these
bytes and above N04's 40.08 GiB actual-bank estimate (different sample;
N04's gain comes from per-record channel/peak contexts, not from a shared
generator).

## Throughput (CPU, 1 thread, as measured)

- MLP training: 19.3 s for 700 iterations (11.47M sample passes).
- MLP prediction (encode-side or decode-side, identical work): 217.0 s over
  169,869,312 evaluated weights = 0.783 M symbols/s = 0.416 MB/s of native
  17-bytes-per-32-weights raw. Per projection ~4.0 s. This is ~170x slower
  than N04's rANS decode (70.9 MB/s); acceptable only for COLD screening,
  not for any warm/hot path.
- Exact zlib scheme: zlib compression alone 0.09 s/projection; total encode
  including prediction ~4.1 s/projection (~0.41 MB/s raw). Decode including
  re-prediction measured 3.82 s/projection mean (0.44 MB/s raw).
- SVD factorisation (encode only): ~1.09 s/projection (1.53 MB/s raw);
  reconstruction matmul at decode was not timed separately.
- Total script wall time: 349 s. GPU was not used (Round 01); a larger
  embedding-generator sweep would want a coordinator-approved exclusive GPU
  slot - requested here only as a future option, not used.

## Limitations

- Late layers only (14/19/30). N04's per-record channel gain is concentrated
  in early layers (e.g. layer 3); a shared generator trained and tested on
  early layers was not tested. The within-layer held-out-expert test on
  19/30 already fails, and the profile-lookup bound suggests shared-axis
  signal is absent there, but early-layer shared structure is not excluded.
- The coordinate MLP is small and trained briefly (700 iterations on a 2.16M
  symbol subsample). A much larger generator with per-coordinate embeddings
  could memorise shared-axis profiles, but the explicit profile-lookup test
  bounds that signal at ~0.0003 BPW on held-out experts/layer, so capacity is
  unlikely to be the binding constraint. No causal neighbour features were
  used (the generator sees only coordinates and decoded scales); neighbour
  conditioning is N04/Q02 territory and was already measured ~0 gain there.
- Screening totals assume ideal entropy coding of residuals under the
  generator distributions. The measured actual-bytes scheme (zlib) is far
  worse (4.38 BPW); no rANS/arithmetic coder was built.
- SVD residuals are fitted empirical entropies on the evaluated projection
  and use unrounded factors charged at FP16 rates - both optimistic; the true
  SVD totals would be higher.
- Scale CE here uses a previous-bin context on late layers (~0.022-0.024
  BPW); N04's bank-wide scale term is ~0.031 BPW. Totals are only compared
  on identical bytes.
- One held-out layer (14) and two training layers; layer-to-layer variance
  beyond this is unmeasured.

## Next experiment (one)

Repeat the shared profile-lookup and coordinate-MLP tests on early layers
{3,5,7} (where N04's per-record channel effect is large), training on draws
{0,1,2} of two of them and testing on held-out experts of the third, to
determine whether any *shared* generator signal exists where per-record
structure is known to exist - or whether that structure is purely
expert-specific, which would close the shared-generator direction for this
checkpoint. Charge parameters identically and keep the whole-layer holdout.

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 research/qlab/Q05/scripts/q05_gen.py \
  --out research/qlab/Q05/results.json
# ~350 s single-thread; writes results.json (screening aggregates, per-projection
# rows, SVD rows, zlib exact-scheme rows with mismatch counts, throughput).
# --quick runs a reduced smoke version (test draw 3 only, 120 MLP iterations).
```

Artifacts: `results.json` here; run log and a copy of the results under
`~/fluxaeros-data/qlab/Q05/`. No checkpoint writes, no production changes.
