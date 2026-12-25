# Q-Lab Round 02: sign prediction across an expert pair

2026-12-22. Owner: Astra. CPU-only, i5-12400, local `main`. [Reproduction](round02/README.md) | [Aggregate results](round02/summary.json) | [Codec](round02/gram.cpp) | [Leaderboard](LEADERBOARD.md)

**Signs are measurably predictable, but not nearly predictable enough.** A decoder can learn correlations between latent dimensions from earlier hidden channels of the same expert. It can also use similarity in the decoded up matrix to predict signs in the down matrix. This reduced the literal 1.00000 BPW sign plane to **0.98984 BPW including corrections and model data**. Directly optimizing probability class indices for bit cost brought the best broad sample to **3.80392 BPW**, versus 3.81833 for the smallest compact N04 record on the same bytes. The 0.01441 BPW difference saves 0.38% of N04 space. A fresh uniform confirmation of the per-layer version also won. This is an archival experiment, not a serving recommendation.

## Evidence and scope

Original `NemoChonk-Nano-95B-A7B.gguf`, read-only; 28 layers x 512 pairs x 2 projections x 3,145,728 E2M1 codes. A projection contains 98,304 scale-first blocks, each with 16 bytes packing positions i and i+16. The equality target is all 1,671,168 GGUF bytes, not equal floating point values. Both signs of zero and every E8M0 byte survive. We did not regenerate the GGUF or change inference, arithmetic or routing.

Rebuilt Q04 and N04 and reproduced the four-layer Round 01 comparison before archiving it in `d7483a609`. `transfer.py` repeats all four N04 compact modes and the Q04 controls on identical offsets. N04's original draws 6-7 reproduced 504,938,112 bytes and 3.81996 weighted BPW. Draws 8-9 extend the original seeded permutations. No test expert fitted a frozen table. In-record adaptation is allowed only with paid information or already decoded symbols. See [split](round02/split.json), [transfer](round02/transfer.json) and [N04](../nemochonk/N04.md).

- Main sample: draws 6-9, 4 experts per tier per layer, 336 pairs, 672 projections, 2,113,929,216 weights. Equal-size records; plain BPW is the actual sum of bytes, including shared data, times eight divided by weights. Weighted sample BPW reweights record means by 51:205:256 and still charges the complete tables once against this sample. No raw routing traces required to reproduce it.
- Local tables: fit draws 0-2, nine experts per layer per projection type. Shared tables: same draws but only layers 3, 19, 37, with one frozen table per width. The other 25 layers test transfer. Neither implies that individual record coefficients are fixed: those are transmitted.
- Separate [blind confirmation](round02/blind.json) after fixing the local design: eight distinct uniform experts per layer outside draws 0-9, 224 pairs. No tier selection. Local combined won on all 224 pairs before the common table charge, saving 2,338,935 bytes after it. No records were selected for low rate. Across the two disjoint samples, **3,523,215,360 weights and 110,100,480 scale bytes** compared byte-exact (1,871,708,160 native bytes). Repeated ablations do not increase coverage.

| Same 672 records, no CE estimates | Bytes with tables | Plain BPW | Weighted sample BPW | Weighted with bank table charge |
|---|---:|---:|---:|---:|
| N04 smallest | 1,008,764,800 | 3.81759 | 3.81833 | 3.81833 |
| Q04 frozen per layer | 1,008,142,217 | 3.81524 | 3.81601 | 3.81546 |
| Q04 shared | 1,008,384,569 | 3.81615 | 3.81689 | 3.81687 |
| Local + Gram signs | 1,005,447,177 | 3.80504 | 3.80585 | 3.80530 |
| Local + Gram + rate optimization | 1,004,998,409 | 3.80334 | 3.80415 | **3.80360** |
| Shared + Gram + rate optimization | **1,004,946,233** | **3.80314** | **3.80392** | 3.80390 |

Best broad actual sum: **1.11750:1** relative to 4.25 native, 10.51% smaller. The 8-9 split alone got 3.79889 plain with the shared variant, but 3.80258 weighted; not evidence of a bank-wide sub-3.8 rate. Projection and sample rankings differ because 149,385 B of local tables vs 6,585 B shared cost more in a small archive. Do not use the best layer or add gains from separate tests.

**Transfer:** on 600 records outside the frozen training layers, Q04 shared scored 3.82730 vs N04 3.82873 weighted sample BPW, improving on 20/25 layer means at bank charge. On just the originally proposed layers 30/8/14/25, 3.83557 vs 3.83656. The combined shared model reached **3.81498** on the 600 records, including its table once. Even excluding every layer used in the exploratory sign screen, 480 records gave 3.81926 vs 3.83273. [6-7](round02/rate_shared.json) and [8-9](round02/rate_held.json) were separate runs with the same tables. Local [combined](round02/rate.json) beat N04 in all 28 layer means. Uniform blind BPW was **3.80597** vs 3.81924 N04 and 3.81734 Q04, sign 0.99035. Estimated SE of the paired gain about 0.00033 BPW on either broad or blind test (variance across expert pairs within layer and tier, layer only for blind; not uncertainty about absolute bank rate or methodology).

## Why signs moved

A flat marginal does not rule out a higher-order relation. Take U = up and X = up or transposed down, both 4096 hidden rows by 768 latent coordinates. First recover the magnitudes and exponents. Only for prediction, map magnitudes to `[1,4,8,12,16,24,32,48]`, compensate scale relative to the row maximum with ten bits of range, normalize to about four RMS units and round and clamp absolute amplitudes to 1..16. The positive zero proxy lets the model distinguish zero signs. These integers never replace any weight. The sign correction restores an original nibble bit, not the sign of a reconstructed float.

With r complete rows and the current slab of 256 rows, use three predictors:

1. The earlier signed sum in each latent coordinate, shrunk by r+512. This is a different axis from the 4096 channel classes.
2. Predict the next 48 latent coordinates from already decoded coordinate groups of that row using the corresponding off-diagonal rectangle of `X_past.T @ X_past`.
3. For down only, use `U_current @ (U_past.T @ X_past)`. Equivalently, weight earlier down rows by their similarity to this up row. No direct elementwise transpose correlation is required. This cubic interaction is different from Q03's channel-energy prediction.

The decoder rebuilds these matrices, never receives a dense covariance or a training expert. Each Gram entry is rounded after division by 32 and limited to +/-1024. The matrix products use integer-valued FP32 operands; absolute partial sums are bounded by 4096 x 16 x 16 and 768 x 16 x 1024 respectively, below 2^24. No reduced precision GEMM. Remaining predictor operations are integer. Least squares is encoder-only; three signed int32 coefficients in units of 1/1024 are stored. Fold prediction sign into XOR errors, condition their frequency on 64 bins of absolute score times known normalized magnitude. Stream in reverse for rANS, decode forward; raw sign fallback if not smaller. The decoder recomputes up from restored bytes in a separate buffer, not the encoder's predictor.

[Screen](round02/sign_screen.jsonl): fixed cross-only logits on down ranged from 0.97771 to 1.01774 CE. A covariance from another expert was not a reliable prior. Hence the fitted, paid mixer and literal fallback. The following are **measured** ablations on draw 6 only, all 28 layers, with local tables charged to 168 projections. All configurations use the same Q04 contexts unless noted.

| Predictor | Sign BPW | Total weighted sample BPW |
|---|---:|---:|
| Q04 literal | 1 | 3.81726 |
| Earlier mean | 0.99911 | 3.81638 |
| Mean + within Gram | 0.99408 | 3.81135 |
| Both + paired Gram | 0.98972 | 3.80699 |
| All three + rate optimization | 0.98972 | 3.80520 |
| Randomized signs, original magnitudes and scales, all three without rate optimization | 1 | 3.81726 |

No [randomized control](round02/null.json) won over literal signs. This is not a proof of independence. It is a check against future-sign leakage and uncharged fitting. `check.py` also passed synthetic all-scale-byte, all-nibble, signed-zero and masked future-input tests.

## Rates, metadata and execution

Q04 models each magnitude using scale bin, channel and within-block peak counts/deadline. Instead of adding a large Q01 vector index, evaluate all eight existing channel probability classes on the actual sequence of contexts in each channel. Minimize negative log normalized frequency plus an index price, updating prices from assignment histograms for four passes. Send all 4096 labels with a 4 B state and 16 B frequency table plus rANS payload. Try a per-record scale model if the log loss improvement pays its Zstd blob or a shared symbol is missing. Keep the original Q04 option if the alternate unpadded bytes lose. This is discrete rate optimization, not GSQ weight fitting. The two changes were tested together; the extra gain cannot be attributed to either alone.

- 32 B record header, 16 B directory allowance, 128 B record alignment, one serial scale/magnitude stream. Normal Q04 down classes cost 1536 B and up classes are inferred. The alternate label stream replaces that charge. A flag and the sign offset identify its extent. Scale fallback carries its actual compressed length. Compressed signs cost 144 B fixed (state, coefficients, 64 uint16 frequencies) plus rANS output, or exactly 393,216 B literal. A length field in the header signals fallback. All signs including negative zeros count.
- Group frequency tables are self-delimiting Zstd frames in known group order, byte-packed without inter-frame alignment. Load and reconstruct them again for decoding. No extra model file, routing data, hyperprior or hidden class assignments. Same executable conventions assumed at both ends. Records and group frames were built and verified in memory; the 16 B per-record directory is charged, not persisted. No durable sidecar or full-bank stream.
- Shared combined: 5.54 / 6.84 decimal raw MB/s per worker encode/decode, about **603 / 489 ms per expert pair**, mixed two/four workers, including trial modes in encode, reloading frozen tables in decode, excluding training, file I/O and comparison. Blind local, five workers: 696 / 560 ms. Unoptimized CPU code uses transient dense Gram matrices and up-before-down ordering; 12 MiB for one normalized matrix, 36 MiB for encoder feature triples, plus other buffers. No free random tile access. Native pair SSD transfer at 1.7 GB/s is about 1.97 ms; saving about 0.21 ms in ideal sequential read time cannot pay this decode cost. Keep the live path unchanged.

## Q02 and the alternatives that lost

[Corrected Q02](Q02/q02_neural.py) and [results](round02/neural.json). The upper-right neighbor at the edge of a 128-wide up tile could come from an undecoded tile. Masked it consistently for training and testing. Fixed the geometric mixture that sharpened even two identical distributions, used exact integer down cuts, charged the actual float64 networks, probability arrays and all applicable scale/context tables, and checked repacking on every evaluation record. The script contains logistic, tanh MLP, histogram, geometric mixer and adaptive models, not a CNN. `--confirm` used full training with fixed adaptation strength 32, no grid search. Layers 3/14/25/37 draws 0-1 fit, 2 validation, 0-2 refit, draw 6 test. CPU, 587 s, 42 full projections. Scales first, then magnitude before sign within causal tiles.

| Q02 split | MLP sign CE | MLP magnitude CE | MLP total CE | CE + sample charges | Actual matched N04 |
|---|---:|---:|---:|---:|---:|
| Held layers 8/19/30 | 0.999470 | 2.81099 | 3.83721 | 3.86235 | 3.83092 |
| Unseen experts, training layers | 0.999468 | 2.75523 | 3.78613 | 3.80509 | 3.77943 |

MLP total includes left/above scale CE. Sample charge is 174,752 B for both widths including scale tables, plus 32+16+127 B per record (maximum pad allowance). No neural bitstream. On unseen layers, logistic sign CE 0.999523, Beta adaptation 1.00228, magnitude/scale sign histogram 1.000012. Histogram channel+peak magnitude CE 2.80151 beat MLP and the geometric mixer (2.81004); MLP + adaptation total CE 3.84816 was worse. Tiny predictive sign information is real but much smaller than the matrix effect. These CEs are model costs, not lower bounds.

[Original Glimmer](../glimmer/g02e/REPORT.md), [pairs](../../scripts/glimmer/g02c/pairs.cuh), [MT](../../scripts/glimmer/g02e/mt_codec.cuh) and [MX arithmetic](../../scripts/nemochonk/n02-mma.cu) informed a [fresh prefix screen](round02/prefix.json). Glimmer rotates codes with fractional offsets; MXFP4 has no such center. Use six decoded exponent bins instead. Train length-limited package-merge tables on draw 0 in 3/19/37 per width. Cost original split-half signed pairs with 11-bit lookup, or ten magnitude triples per block with 12-bit lookup plus two raw tail magnitudes and 32 signs. Include scale prefix lengths, 96 independent 32K-weight tiles, 16 B tile alignment, four-byte offsets, header, directory, record rounding and byte-per-length dictionaries. Draw 8 weighted **length estimates**: 3.91129 / 3.91299 vs actual matched N04 3.81299. No prefix bitstream or GPU speed claim. A FLUTE-style expanded register LUT from canonical lengths is transient, not a second stored dictionary. Extra parallel substream boundaries would cost more.

For arithmetic, signed twice-E2M1 magnitudes 0,1,2,3,4,6,8,12 are directly addressable in a small DP4A/S8 lookup, but that map alone merges zeros. Keep the original signed index until use. One affine S4 cannot cover the span at unit resolution. N02's two-plane MMA decomposition duplicates products; rebuilding a Gram history inside a tile is unlike Glimmer's register lookup. Do not spend CUDA work on this serial archival path. Q01's additive/lattice indices, Q05's coordinate generator and SVD corrections, and Q06 lifting lost for different reasons. The new predictor transmits neither factors nor full generator weights, and Q03's weak direct transpose does not test the cross-Gram interaction.

## Independent reference checks

Inspected primary papers and relevant source, including a new OpenAlex search, not third-party benchmark reproductions. No claims below are imported as NemoChonk rates.

- [Tan et al.](https://arxiv.org/abs/2606.15789), evaluation and effective-bit figure: tile ANS is lossless relative to the supplied format. The text's 0.6-1.0 comparison concerns INT4, not the E2M1 column or a guarantee about block scales. A code near marginal Shannon entropy can still lose to a joint predictor.
- [Heilper and Singer](https://arxiv.org/abs/2508.19263), sections 3.4 and 4.4: regrouped pairs of bits were ineffective; their scale result does not justify treating native signed E2M1 as unsigned numerical weights. [PTWM 1.1.0](https://pypi.org/project/ptwm/1.1.0/) source `mxfp4_deinterleave.rs` splits a scale-last 17-byte block. A reversible split is not itself entropy coding, and needs different packing here.
- [DFloat11](https://arxiv.org/abs/2504.11651) Huffman-codes BF16 exponents, leaves sign/mantissa raw. [ZipServ](https://arxiv.org/abs/2603.17435) uses triple bitmaps and fused reconstruction for BF16. [FLUTE](https://aclanthology.org/2024.findings-emnlp.724/) reorganizes and duplicates lookup tables for on-chip decoding of already quantized weights. These are not demonstrations of further lossless FP4 sign reduction.
- [GSQ](https://arxiv.org/abs/2604.18556) optimizes discrete weight choices and scales with Gumbel-Softmax; [QMoE](https://arxiv.org/abs/2310.16795) first changes weights (see [ternary threshold code](https://github.com/IST-DASLab/qmoe/blob/main/quant.py)). Only reassigning probability classes with original symbols retained meets this objective. Our hard rate search is not an implementation of GSQ.
- [DeepZip](https://arxiv.org/abs/1811.08162) couples a recurrent estimator to arithmetic coding, [L3C](https://arxiv.org/abs/1811.12817) codes a hierarchy of auxiliary variables, and [Mentzer et al.](https://arxiv.org/abs/2003.10184) condition an exact residual on a paid lossy image. The transferable criterion is total bits including predictors, not hit rate. Additional work: [Synchronizing Probabilities](https://arxiv.org/abs/2601.10678) highlights backend disagreement, motivating bounded integral products and transmitted frequencies. [Brevis](https://arxiv.org/abs/2608.02162) evaluates self-contained compression programs; optimizing the actual archive rather than marginal precision is applicable, not its reported corpus savings.

## Capacity and next decision

90,194,313,216 weights mean 10.5 GiB per BPW. Direct projection with tables charged over 28,672 records: **39.938 GiB local, 39.941 GiB shared**, experts only, vs native 44.625 GiB. As a sensitivity check, subtracting the matched local gain from the old 3.81733 full-bank estimate gives 39.927 GiB (blind delta: 39.934). This is not a full-bank encoding; the old sweep used fixed N04 both rather than the per-record minimum. Roughly 0.15 GiB gain over N04, not multiple GiB.

| Local, bank table charge | Sign | Total | Target | Additional reduction needed |
|---|---:|---:|---:|---:|
| HOT | 0.98958 | 3.79997 | 2.5 | 1.29997 |
| WARM | 0.99022 | 3.80597 | 1.5 | 2.30597 |
| COLD | 0.98958 | 3.80242 | 0.6 | 3.20242 |

Even deleting this entire sign payload would leave about 2.814 BPW. Conversely, COLD requires saving another 0.390 sign BPW even with everything else free. Those are conditional accounting statements, not impossibility proofs. The requested tier schedule averages 1.14961 BPW (12.07 GiB). Pooling nominal 12 + 16 GiB leaves room for only 2.667 BPW with no dense tensors, KV, OS, staging or scratch. At this rate that is about 70% coverage at average size, not a measured residency budget. N03's cache misses still matter. There is no reason to put this decoder on HOT misses. Next, test if conditioning on the magnitude of up-row similarity, not just its signed dot product, predicts down residuals after the linear cross term. Require held-layer byte savings against the paired codec, and account for the full dependency and computation cost.
