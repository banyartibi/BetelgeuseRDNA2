# Q-Lab leaderboard - Round 02

[Research report](ROUND02.md) | [Reproduction](round02/README.md) | [Results](round02/summary.json). Actual BPW includes complete sample tables, directory and padding. Main rows are weighted 51:205:256 on the same 672 projections, draws 6-9 across 28 layers. Bank estimates use bank amortization. No production changes.

| Experiment | Actual BPW | Matched N04 | Sign BPW | Raw encode/decode MB/s per worker | Projected bank | Status |
|---|---:|---:|---:|---:|---:|---|
| Paired Gram + rate search, shared tables | **3.80392** | 3.81833 | 0.98984 | 5.54 / 6.84 | 39.941 GiB | 0 mismatches, best sample |
| Paired Gram + rate search, layer tables | 3.80415 | 3.81833 | 0.98984 | 5.51 / 6.83 | **39.938 GiB** | 0 mismatches |
| Paired Gram, layer Q04 | 3.80585 | 3.81833 | 0.98984 | 5.81 / 6.37 | 39.956 GiB | 0 mismatches |
| Layer Q04 | 3.81601 | 3.81833 | 1 | - | 40.062 GiB | 0 mismatches |
| Shared Q04, 25 held layers only, 600 projections | 3.82730 | 3.82873 | 1 | - | - | positive transfer |
| Combined shared, same 25 held layers | 3.81498 | 3.82873 | 0.99032 | - | - | 0 mismatches |
| Combined local, separate uniform blind 224 pairs | 3.80597 | 3.81924 | 0.99035 | 696 / 560 ms per pair | - | 0 mismatches |

Q02 corrected and run: held-layer MLP CE 3.83721 (sign 0.99947), 3.86235 with estimated charges vs matched N04 actual 3.83092. No neural encoder. Pair11 and MT12 screens lost. No demonstrated bank-wide sub-3.8 rate.

## Round 01 archive

Coordinator-owned. Agents submit rows via `research/qlab/Q0x/LEADERBOARD_ROW.md`;
coordinator merges after verification. BPW is always all-inclusive unless the
row explicitly says "screening CE" (held-out cross-entropy, no encoder).

| ID | Hypothesis (short) | Coverage | Held-out CE (BPW) | Actual all-in BPW | Predictor+metadata overhead | Mismatches | Enc/dec throughput | Projected full bank | Reproduction | Status |
|---|---|---|---:|---:|---:|---:|---|---:|---|---|
| N04 | scale+channel+peak conditional rANS (baseline) | 336 proj, 1.057B wt (confirm draws 6-7) | 3.81574 (frozen) | 3.81996 | 0.00479 BPW | 0 | 54.8 / 70.9 MB/s raw | 40.08 GiB (est. 3.81733) | N04.md reproduce | baseline |
| Q01 | codebook predictors (CQ/BQ/LAT/AQ) for magnitudes + exact residuals | layers 3/14/25/37, confirm draws 6-7: 24 pairs, 151.0M wt | 3.75533 screening CE (CQpeak_frac64, frozen) | 3.76323 est. all-in (no encoder; N04 CE only 3.75740 on identical bytes) | assignment 0.00781 BPW + codebook ~1e-6 BPW global (0.0365 per-proj) | 0 (repack 13.4M + residual 226.5M pos) | n/a no encoder | not projected (negative) | `python3 research/qlab/Q01/q01_experiment.py` | negative (salvaged) |
| Q02 | neural entropy modelling (MLP/CNN/AR predictors, held-out layers) | not run - session died before execution; script only | - | - | - | - | - | - | - | not run |
| Q03 | W2 magnitudes from decoded W1 channel stats (intermediate axis) | 51 pairs layers 14/25/37 train/confirm + gen {3,8}, 18 confirm pairs, tier-w. 51:205:256 | 3.84981 screening CE (joint, subset; N04 replication 3.84998) | not measured (screening); CE+class-charge est. 3.85176 vs N04 replication 3.85193 | own-col classes 1536 B/down proj (0.003906 BPW down); frozen tables 19.5 KB bank-wide | n/a no encoder | n/a no encoder | not extrapolated (primary-layer subset) | research/qlab/Q03/REPORT.md reproduction | negative / complete screening |
| Q04 | joint-block magnitude coding: scalebin x channel x (seen6/seen7 counts + deadline) sequential factorisation, frozen group tables | 48 proj (24 pairs, layers 3/19/37/30, draws 6-7), 150,994,944 wt | 3.75570 (frozen, tier-w.) | 3.75728 (tier-w., bank-amortised frozen tables; matched N04 smallest 3.76037 on identical bytes) | overhead itemised in REPORT (signs 1.0, channel 0.0020, embedded fallback 0.0001, header/dir+pad 0.0003, frozen bank-amort 0.00001 BPW) | 0 | 64.8 / 55.4 MB/s raw (frozen) | 39.45 GiB at 3.75728 BPW (4-layer sample, unvalidated bank-wide) | research/qlab/Q04/REPORT.md reproduction | measured |
| Q05 | Shared generators (coordinate MLP INR, per-axis profile lookup, per-record low-rank SVD) predict magnitudes; exact residuals charged (COLD, magnitude term) | Layers 14/19/30, draws 3 (test) + 6-7 (conf), 54 proj / 169.9M wt; headline = held-out layer 14 (never fitted) | 3.86581 screening est. (MLP, L14 test3) vs 3.86457 scale-only same bytes | 4.3803 (actual zlib exact scheme, 6-proj subset, excl. params) | MLP 11,154 B once = 1.0e-6 BPW over bank (0.0284 BPW standalone/proj); SVD r8 0.1979 BPW/record | 0 (zlib subset, 18.87M wt) | ~0.41 enc / 0.44 dec MB/s raw (pred+zlib); SVD enc 1.53 MB/s | ~40.6 GiB screening est. at 3.866 BPW (not built; = scale-only) | `python3 research/qlab/Q05/scripts/q05_gen.py` | negative |
| Q06 | 3-level reversible integer Haar lifting on magnitude rows, subband coding vs replicated N04 | layers 8/25, confirm draws 6-7: 24 proj, 75.5M weights (226.5M processed incl. train/screen) | screening CE: lifting total 3.89005 vs replicated baseline 3.82695 (mag gain -0.06310, threshold +0.020) | estimated only (no stream): lifting 3.90430 vs replicated baseline 3.84364, frozen plain tables | lifting tables+hdr 0.01424 BPW; baseline incl. 1536B down class | 0 (transform round-trip; no encoder) | n/a no stream; screening pipeline 226.5M wt / 38.7 s | not projected (refuted) | research/qlab/Q06/q06_lifting.py | refuted |

Milestones: <3.8 measurable progress; <3.5 substantial; <3.0 major result;
<2.5 HOT target; <1.5 WARM target; 0.6 COLD aspiration. A screening CE below
3.8 with no encoder is a lead, not a leaderboard BPW. Milestone comparisons
require matched bytes: Q04's 3.75728 is on layers {3,19,37,30} only (matched
N04 there is 3.76037, not the bank-wide 3.81996) - a real but small gain,
not a bank-wide sub-3.8 result. Bank-wide projection needs the held-out-layer
transfer test proposed in Q04 REPORT.
