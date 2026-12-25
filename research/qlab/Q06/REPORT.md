# Q06 Wildcard: reversible integer Haar lifting over magnitude rows

## Hypothesis (stated before results, in script header)

**H:** Multi-level reversible integer Haar lifting along the row axis
(axis 0, per column) applied to MXFP4 magnitude indices (0..7), with the
subband symbols coded by held-out conditional tables, beats the replicated
N04 magnitude model (scale-bin 6 x channel-class 8 x peak-state 6,
`scripts/nemochonk/n04-codec.cpp:36-78`) by **>= 0.020 BPW of held-out
magnitude cross-entropy** on confirmation draws {6,7}, layers {8,25},
tier-weighted 51:205:256.

- Success: baseline_mag_CE - lifting_mag_CE >= 0.020 BPW on confirmation.
- Failure: gain < 0.005 BPW (or negative). Between: small/inconclusive.
- Control: identical lifting along axis 1 (columns) on screening draw 3.
  N04 screening (`research/nemochonk/N04.md` table) showed a vertical
  magnitude gain (2.79016 vs 2.82181 scale-only) and no left gain
  (2.82177), so the control predicts axis0 >> axis1 if row structure is local.

Term attacked: magnitude. Required move: 0.020 BPW of the ~2.82 BPW
magnitude term (~0.7%). Sign and scale models are held identical to N04
(sign raw 1.0 bit; scale 2-context model), so the test isolates the transform.

## Domain source and transfer argument

Territory (a) from the assignment: scientific-data lossless compression.
Lossless image/scientific codecs (integer wavelet lifting as in JPEG 2000's
5/3 transform; FPZIP/SZ-style predict-correct arrays - background knowledge
from the assignment text, not independently verified here) exploit local
smoothness by transforming correlated samples into a lowpass plane that
carries the local mean and detail residuals that are cheaper to code.
Transfer bet: if magnitude columns have genuine row-to-row smoothness, the
lowpass plane captures each column's level implicitly (no 3-bit/channel
side information), and detail residuals conditioned on their lowpass partner
should cost less than coding raw magnitudes.

Why Pulsar would have missed it: N02/N04 measured first-order conditional
entropies (left, vertical, diagonal, one previous row) and a per-channel
mean class, but never applied a multi-level transform. A wavelet asks a
different question - is the correlation local and multi-scale, or is it a
stationary per-column property? The channel class can capture the latter;
only a transform (or multi-row contexts) can capture the former. Admission:
lifting is in spirit a predictor+residual scheme, so it borders Q01
territory; the distinction tested here is the multi-level transform
formulation with subband coding, which no prior Pulsar note measures.

## Method (exact spec, `q06_lifting.py`)

- Data: checkpoint `~/Models/NemoChonk-Nano-95B-A7B.gguf` (read-only),
  inventory via `n04_bank.inventory()` (56 MXFP4 tensors). Layers {8,25},
  both projections, full projections (no submatrix slicing).
  Experts: `n04_probe.split` (seed 400+layer), tiers hot/warm/cold.
  Train draws {0,1,2} (36 projections), screening draw 3 (12),
  confirmation draws {6,7} (24). 226,492,416 weights through the main
  pipeline. Held-out experts everywhere; no evaluation expert contributes
  to any fitted table. One layer (25) is barely used by prior probes.
- Transform per column, 3 Haar levels: pair (a,b) -> d = b-a,
  s = a + floor(d/2), recursed on s. Inverse a = s - floor(d/2), b = a+d.
  Coded symbols: s_top (rows/8), d3, d2, d1. Decoder-known contexts
  (scales decoded first, as in N04): s_top by scale-bin of original row
  8i; d_k by scale-bin of the second partner's first original row
  (rows 2i+1 / 4i+2 / 8i+4) x 8 + partner lowpass value. Separate tables
  per (layer, width, level), +0.5 smoothing, trained on draws 0-2.
- Baseline replication: N04 codec contexts exactly (scale-bin clip(e-118,0,5);
  channel class: up rows from exponent sums, down columns from magnitude
  sums with codec cuts; peak state from running block max). Same training
  pooling, same smoothing. Empirical (fit-on-test) entropy reported apart.
- Accounting: signs 1.0 bit raw; scale CE from the shared 2-context model.
  Estimated all-in BPW = tier-weighted CE + plain uint16 tables + 32 B
  header + 128 B alignment (+ 1536 B down channel class for baseline only),
  per projection. **No rANS stream was emitted** - this is a screening CE
  experiment with an N04-style cost estimate, not an encoder. Transform
  round-trip mismatches measured on every processed projection.

## Results

Held-out magnitude CE (BPW), tier-weighted on confirmation:

| model | screening (draw 3) | confirmation (draws 6-7) |
|---|---:|---:|
| replicated N04 baseline | 2.79618 | 2.80100 |
| Haar lifting axis0 | 2.86154 | 2.86410 |
| **gain (base - lift)** | **-0.06536** | **-0.06310** |

Verdict: **FAILURE** by the pre-stated threshold (gain -0.06310 < 0.005;
success needed +0.020). The loss is uniform: every confirmation projection
loses (per-projection deltas -0.032 to -0.176 BPW), worst on layer 8 down
projections where the N04 channel class is strongest (baseline mag CE
2.60-2.75 there vs lifting 2.78-2.86).

Control: axis1 lifting on screening draw 3 costs 2.83968 BPW mag CE -
slightly less bad than axis0 (2.86154), and roughly equal to plain
scale-bin conditioning (2.83995). The row axis is not special for the
transform; both axes lose to the baseline.

Diagnostic decomposition (screening draw 3, held-out CE, same tables):

| magnitude context | CE BPW |
|---|---:|
| scale-bin only | 2.83995 |
| scale-bin + channel | 2.80189 |
| scale-bin + previous-row mag | 2.83331 |
| scale-bin + channel + previous-row mag | 2.80189 |
| + peak state (full baseline) | 2.79618 |

Adding the previous row on top of channel changes CE by 0.0000065 BPW.
The vertical correlation seen in N04 screening is a stationary per-column
(channel) property, not local row-to-row smoothness - exactly the
alternative the hypothesis was designed to distinguish. A reversible
transform preserves joint entropy, so with no local structure to exploit,
the factorized subband model (which lacks channel and peak contexts) must
lose, and it does by 0.063 BPW. Pure lifting also loses to plain
scale-bin conditioning (2.86154 vs 2.83995 on screening).

Totals on confirmation (tier-weighted, layers 8/25 only): baseline frozen
CE = 2.80100 (mag) + 1.0 (sign) + 0.02596 (scale) = **3.82695 BPW**;
lifting = **3.89005 BPW**. Empirical fit-on-test baseline mag entropy
2.80048 confirms the frozen tables are not the bottleneck. Estimated
all-in (frozen plain tables charged): baseline **3.84364**, lifting
**3.90430** BPW. N04's published figures (all 28 layers, per-record fitted
compact tables) are frozen CE 3.81574 / actual 3.81996 BPW - different
coverage and accounting, so the honest comparator is the replicated
baseline on identical bytes above, not the headline N04 numbers.
Peak state is worth 2.80189 -> 2.79618 (0.0057 BPW) on screening draw 3.

Exactness: transform round-trip mismatches = **0** over all 226,492,416
processed weights. No encoder stream exists, so no encode/decode MB/s is
claimed; the screening pipeline (unpack + transform check + several CE
models) processed 226.5M weights in 38.7 s single-threaded.

## Limitations

- Two layers only ({8,25}); layer 8 down projections are unusually
  channel-structured, but layer 25 shows the same sign and similar size.
- Haar lifting on magnitude *indices* only. The 5/3 predict step and
  lifting on dequantized values were not tested. Row partners usually sit
  in different scale blocks; contexts use one partner's scale-bin.
- Pure lifting carried no channel/peak contexts. The diagnostics bound
  what that omission can explain for row locality (0.0000065 BPW beyond
  channel), but a lifting+channel hybrid was not run as a model.
- Frozen pooled tables, not N04's per-record compact tables; estimated
  BPW is therefore not an actual encoded size.
- No claim about signs: untouched, per N04 evidence (~1.000 bit).

## Next experiment (one)

Apply the same decisive test to the exponent plane: 2D reversible lifting
(MED-style left/above prediction residuals, coded by (left,above) bins)
vs the N04 2-context scale model, layers {14,30} held out, threshold
>= 0.005 BPW total gain. The scale term here is only 0.0260 BPW, so this
bounds any win to <= 0.026 BPW - worth one cheap screening run because the
exponent plane is the one plane with demonstrated neighbour correlation
that N04 models with a single previous-bin bit.

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 research/qlab/Q06/q06_lifting.py   # ~40 s, writes ~/fluxaeros-data/qlab/Q06/results.json
cp ~/fluxaeros-data/qlab/Q06/results.json research/qlab/Q06/results.json
```

Requires NumPy 2.5.3, `scripts/nemochonk/gguf-py`, route traces under
`~/fluxaeros-data` (for tier splits), checkpoint GGUF read-only.

## Bibliography (only sources actually used)

- `research/nemochonk/N02.md`, `N03.md`, `N04.md` (baselines, screening
  table, audit conclusions) and `research/nemochonk/n04/compact.json`
  (N04 frozen CE 3.81574, matched actual 3.81996).
- `scripts/nemochonk/n04-codec.cpp` lines 18-78 (scale-bin, channel-class
  cuts, peak-state contexts replicated for the baseline).
- `scripts/nemochonk/n04_probe.py` (`split`, unpack layout) and
  `scripts/nemochonk/n04_bank.py` (`inventory`, `groups`, tiers 51/205/256).
- Background only (from assignment text, not independently verified):
  integer wavelet lifting and FPZIP/SZ-style predict-correct scientific
  compression as the transfer source. No other literature is cited.
