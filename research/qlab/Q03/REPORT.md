# Q03: Structural / cross-projection prediction (W2 from decoded W1)

Round 01 screening experiment. **No encoder built; all rates below are held-out
cross-entropy (CE) or labelled CE-based estimates, not encoded files.**
Subject/baseline: NemoChonk Nano MXFP4 expert bank (90,194,313,216 symbols),
N04 frozen CE 3.81574 BPW / actual 3.81996 BPW bank-wide (up 3.86681,
down 3.77310 encoded). Sign term ~1.0 bit/weight.

## Hypothesis and required delta

Attacked term: **down-projection magnitudes** (2.82 BPW given scale), via
N04's own "next test" (N04.md): predict down magnitudes from the corresponding
already-decoded up projection of the same expert. To reach HOT 2.5 BPW with
signs at 1.0 bit, magnitudes+scales must fall to <=1.5 BPW, i.e. a ~1.3 bit
magnitude gain. Even a leaderboard-relevant gain needs >>0.01 BPW.
Achieved (confirm): 0.0051 bit free-standing, 0.00035 bit beyond N04's classes.

## Geometry (orientation note)

Assignment writes matrices as [in x out]. In GGUF stored unpack orientation
([ne1 rows x ne0 cols], `n04_probe.unpack` logic):

- UP = `ffn_up_exps`, width 768: [4096 intermediate rows x 768 latent cols]
- DOWN = `ffn_down_exps`, width 4096: [768 latent rows x 4096 intermediate cols]

Two candidate channel axes were tested (assignment's latent axis, plus the
intermediate axis, which is the one that carries signal):

- Latent (768): UP cols[l] <-> DOWN rows[l]
- Intermediate (4096): UP rows[k] <-> DOWN cols[k]

## Causal decode order (order A, the tested direction)

```
1. UP scales            (own payload; prev<118 context)
2. UP magnitudes        (N04: scale-bin x inferred-row-class x peak-state)
3. derive UP channel stats on the fly (row RMS/mag/exp per k, col stats per l)
4. DOWN scales          (prev context; optional up-block context charged below)
5. DOWN magnitudes      (scale-bin x [transmitted own-col class] x [UP-RMS class] x peak)
6. DOWN signs           (raw plane; all sign contexts tested nil -- see below)
```

Everything UP-derived is decoder-available after step 2; nothing from DOWN is
used to predict DOWN. Order B (DOWN first, predict UP from DOWN) was also
tested as a secondary axis and loses (below).

## Sample and splits

51 pairs total (<=56 cap), streamed pair-by-pair from the GGUF (3.34 MB/pair):

- Primary layers {14,25,37}: train draws {0,1,2} (27 pairs), confirm draws
  {6,7} (18 pairs), via `n04_probe.split` (tier-ordered).
- Generality layers {3,8}: draw {3} only (6 pairs), never trained on.
- Tier-weighted means use HOT:WARM:COLD = 51:205:256.
- Held-out-layer test: train on two primary layers, test on the third
  (all three rotations), in addition to held-out experts.
- Frozen tables: mean-bin edges, regression map and probability tables are
  fitted on train pairs only (smoothing 0.5, as in N04 screening).
  Confirm down-magnitude CE is over 18 x 3,145,728 = 56.6M weights.

## Relations tested

Pass 1 = per-pair channel statistics and correlations. Pass 2 = held-out CE
for magnitude/sign/scale contexts. Pass 3 = UP scale CE for totals.

### Intermediate axis: real correlation, redundant information

Per-pair correlations (train 27 pairs; confirm/gen in results.json):

| Relation | r (train) |
|---|---:|
| UP row RMSlog vs DOWN col RMSlog | +0.697 |
| UP row RMSlog vs DOWN col mean-mag | +0.541 |
| UP row mean-exp vs DOWN col mean-mag | +0.493 |
| UP row mean-mag vs DOWN col mean-mag | +0.126 |
| shifted-channel control | +0.002 |

Confirm pairs: r = 0.712 +/- 0.049. Gen layers {3,8}: r = 0.888. Partial
correlation of UP RMS with DOWN col mean-mag given DOWN col mean-exp is
+0.55, so this is not merely a scale proxy: intermediate channels have a
shared strength factor in both projections.

Held-out CE (confirm, tier-weighted, bits/weight) translates this into
mutual-information terms:

| Down magnitude model | CE | empirical |
|---|---:|---:|
| scale-bin only (`sb`) | 2.83836 | 2.83718 |
| `sb` + peak | 2.83262 | 2.83135 |
| `sb` x UP-row-RMS class (8, global bins) | 2.83319 | 2.83067 |
| `sb` x UP stats (regression-predicted class) + peak | 2.82944 | 2.82513 |
| N04 channel (`sb` x own-col class) | 2.82209 | 2.82083 |
| N04 both (`sb` x own-col x peak) | 2.81657 | 2.81513 |
| joint own-col x UP-RMS4 + peak | 2.81622 | 2.81451 |

- I(mag; UP-RMS class | sb) = 0.00517 bit (paired delta vs `sb`:
  +0.00517 tier-weighted, mean +0.00659 +/- 0.00196, 15/18 pairs better).
- I(mag; UP-RMS | sb, own-col, peak) = only 0.00035 bit
  (mean +0.00037 +/- 0.00011, 13/18 pairs better). Even per-record fitted
  (empirical) tables bound this family at 0.00062 bit. The UP information is
  almost entirely the same channel-strength information that N04's own
  transmitted column class already summarises.
- UP row mean-mag class alone: nil (+0.0003). Within-block relative RMS rank
  and within-expert rank classes: no better than global bins (2.83377 /
  2.83358 vs 2.83319). Regression to predicted DOWN col mean-mag: worse
  than the raw RMS class.
- Replacing the transmitted own-col class with the free UP-RMS class loses
  0.00544 bit CE vs N04 channel but saves the 0.00391 BPW class charge:
  net worse by 0.0035 BPW on the pair (see accounting).

### Latent axis: rigorous negative

- Correlations UP col stats vs DOWN row stats: |r| <= 0.015 for mean-mag,
  RMS, mean-exp, frac7, signrate (train); confirm RMS r = +0.009 +/- 0.009.
  Multi-feature R2 for DOWN row mean-mag from UP col features: 0.0047.
- CE: `sb` x UP-col-RMS class = 2.83838 vs `sb` 2.83836 (delta -0.00001).
  Even the diagnostic using DOWN's *own* latent-row class (transmitted,
  charged) gains only 0.00019 bit, and the two-way own row+col model gains
  0.00013 bit over N04 both. There is no latent-row effect to exploit:
  DOWN row mean-mag sd across channels is only 0.056 (vs 0.262 per column).

### Signs and scales

- Signs (confirm CE): fair 1.000000; mag+scale 0.99997; UP-RMS-rank,
  UP-row-signrate, UP-col-signrate, transposed-element sign: all 1.000000
  to 6 dp. Best diagnostic (own column sign-rate) is 0.99911. No sign
  information crosses projections at channel level or element level.
- DOWN scales (bits/scale): prev-context 0.74716 (= global; prev<118 almost
  never fires for DOWN). UP-block RMS context: 0.74130, i.e. +0.0059
  bits/scale = 0.00018 BPW, but it reverses on gen layers (1.213 vs 1.148).
  UP latent context: nil. Scale term is ~0.023 BPW total; ceiling is tiny.

### Secondary axes (all negative or nil)

- Elementwise transpose (k,l)<->(l,k), causal DOWN-only: CE delta
  +0.00001 bit. Replicates N04's pooled transpose screen in the causal
  direction only.
- Cross-expert / layer profiles: correlation of DOWN col mean-mag profiles
  between experts in the same layer = -0.0006 (321 expert pairs); UP row
  profiles likewise ~0. A layer-profile class model is *worse* than `sb`
  (2.83981). SVD of the channel x expert profile matrix (15 experts/layer)
  has no dominant component (top-PC variance fraction 0.12-0.18, consistent
  with noise at 14 dof). Latent profiles are weakly shared within a layer
  (r = 0.068 DOWN-row, 0.101 UP-col) but the corresponding CE models gain
  ~0.0009 bit within-layer and *lose* 0.038 bit under held-out-layer transfer.
- Reverse direction (decode DOWN first, predict UP from DOWN col RMS):
  gains 0.0025 bit over UP `sb`+peak but loses 0.0029 bit to N04's UP both
  model (2.84089 vs 2.83796); the joint reverse model is also worse.
  Order B total is worse than order A (below).
- Permutations: decoding DOWN elements in UP-RMS-relative order within each
  32-block (rel8 class) gives no gain over absolute/rank classes (above);
  DOWN rows are decoded independently in the N04 model, so latent-row
  permutation cannot change entropy (and the own-row diagnostic is nil).
- Low-rank factorisations: a per-expert rank-1 factor pair would cost
  (4096+768) x 16 bits / 3,145,728 = 0.0247 BPW charged, vs the measured
  transferable beyond-own-col information of 0.0004 bit/weight. The
  decoder-derived (free) version of exactly this factor was tested above
  and bounded by the empirical 0.0006 bit. Full-matrix factorisation
  predictors are therefore not viable for this term.

### Generality layers {3,8} (draw 3, never trained on)

Channel effects are much larger here (N04's per-layer table shows the same):
UP-RMS+peak gains +0.1096 bit over `sb`+peak (all 6 pairs better), but N04
both gains +0.7114 bit tier-weighted (mean +0.6245; dominated by layer-3
expert 402: `sb` 3.032 -> both 1.230). The joint model still adds only
+0.0030 bit over N04 both. Replacement of own-col by UP-RMS is far worse
here (2.787 vs 2.186 tier-weighted). UP scale tables trained on primary
layers also transfer badly to {3,8} (prev-context CE 2.70 vs empirical
2.10 bits/scale), so no gen-layer totals are quoted.

## Held-out results and accounting

Totals are frozen CE (train = primary draws 0-2), tier-weighted, confirm
pairs {14,25,37} draws {6,7}. Sign = 1.0, scale = CE/32. Our replication of
the N04 fixed model on these (expensive, late) layers: pair CE 3.84998
(up 3.86004 / down 3.83992), consistent with N04's per-layer encoded values
for layers 14/25/37 (3.850-3.858). Head-to-head deltas on identical bytes:

| Order A variant | Pair CE | + class charge* | vs N04 repl. |
|---|---:|---:|---:|
| N04 replication (own-col x peak) | 3.84998 | 3.85193 | - |
| replace own-col with UP-RMS+peak (free) | 3.85546 | 3.85546 | +0.00352 worse |
| joint own-col x UP-RMS4 x peak | 3.84981 | 3.85176 | -0.00017 |
| order B reverse (DOWN first) | 3.85145 | 3.85340 | +0.00147 worse |

*Class charge = 4096 cols x 3 bits = 1536 B per DOWN projection = 0.003906
BPW on that projection, 0.00195 BPW pair-averaged. Held-out-*layer* totals
(same table, train on other two layers): N04 replication 3.85063, joint
3.85051 (gain 0.00012), replace 3.85694. Per-layer held-out-layer joint
deltas (DOWN mag): L14 +0.00103, L25 +0.00037, L37 -0.00065 bit -- the
tiny joint gain is not layer-robust.

Charged side-information itemisation (joint model, per DOWN projection):

- Transmitted own-col classes: 1536 B raw (as N04). Note their empirical
  entropy is only 1.97 bits/col (1.55 given the UP-RMS class), so an
  entropy-coded class stream could save at most 0.0019 BPW -- not counted
  above (needs a class-stream coder; same charge would apply to N04).
- UP-derived classes: 0 B (computed from decoded UP).
- Bin edges (~7 arrays x 7 doubles) + regression coefficients (4 doubles):
  <0.5 KB stored once in the codec.
- Frozen probability tables: 1152 mag contexts x 8 x 2 B = 18,432 B +
  scale tables 1,024 B, stored once; amortised over the 90.19B-weight bank
  = 1.7e-6 BPW. Under N04's per-record-table deployment instead, quadrupling
  the context count would add several KB per record (~0.01 BPW class),
  which would swamp the 0.00035 bit gain. Either way: no material gain.
- Headers/padding/rANS rounding: excluded (screening). N04's actual-vs-frozen
  gap bank-wide is +0.0042 BPW; applying the same allowance to both models
  does not change any ordering above.

Empirical (per-record fitted) CE is reported alongside frozen CE in
`results.json`; the joint family's empirical bound (0.0006 bit) shows the
negative does not hinge on table training set size.

## Limitations

- Confirm layers {14,25,37} are late layers where N04's channel gain is
  smallest; early layers {4,5,7,9,10} have larger channel effects (gen
  layers {3,8} suggest joint gains there up to ~0.003 bit -- still two
  orders below the HOT requirement, and replacement fails badly there).
- Screening only: no encoder, no byte-exact round trip, no throughput.
  Estimated BPW = frozen CE + charged class bits (frozen-table deployment).
- Contexts are 8-bin discretisations; a continuous learned mixer might
  recover a fraction of the 0.0052 bit free-standing signal, but the
  empirical joint bound caps the beyond-N04 value at ~0.0006 bit.
- Tables trained on 27 pairs (85M weights); bank-scale training would
  sharpen all models slightly, including the baseline.
- Only channel-statistic and elementwise-transpose cross-projection
  relations were tested for signs; richer sign models were already
  rejected in N04 (rank-1 sign predictor rejected after charging factors).

## Verdict

W1 does carry information about W2, but on the **intermediate** axis
(channel strength, r = 0.70), not the latent axis (r = 0.00). Quantified
held-out: 0.0052 bit/weight free of charge, of which 0.0048 bit is already
contained in N04's transmitted column class. After charging all side
information there is **no usable gain**: replacement loses 0.0035 BPW
(pair), joint gains 0.0002 BPW pair CE under frozen-global tables and
nothing under per-record tables, and neither signs (1.000000) nor scales
(<=0.0002 BPW, layer-fragile) move. Cross-projection prediction does not
open a path toward 2.5 / 1.5 / 0.6 BPW.

## Next experiment (one)

Repeat the joint-vs-N04 comparison on the early layers where N04 channel
gains are largest ({4,5,7,9,10}, draws 0-2 train / 6-7 confirm, same
protocol), adding measured per-record table sizes from the N04 codec
extended with the UP-RMS context. If the joint gain there is <0.005 BPW
after per-record table charging, close the cross-projection line;
otherwise the class-stream entropy coding (1.97 -> 1.55 bits/col) is the
only remaining sub-0.002 BPW item worth a codec test.

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# reads ~/Models/NemoChonk-Nano-95B-A7B.gguf read-only and, on first run,
# ~/fluxaeros-data traces via scripts/nemochonk/n04_bank.routes (split ids
# are then cached in ~/fluxaeros-data/qlab/Q03/split_ids.json)
python3 research/qlab/Q03/scripts/q03_pass1.py   # channel stats + correlations (~20 s)
python3 research/qlab/Q03/scripts/q03_pass2.py   # held-out CE contexts     (~2 min)
python3 research/qlab/Q03/scripts/q03_pass3_upscale.py
python3 research/qlab/Q03/scripts/q03_analysis.py  # -> research/qlab/Q03/results.json
```

Artifacts: `~/fluxaeros-data/qlab/Q03/` (channel_stats.npz 4 MB, pass JSONs).
All numbers in this report are in `results.json`.
