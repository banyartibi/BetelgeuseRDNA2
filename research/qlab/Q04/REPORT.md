# Q04: joint-block reversible coding of MXFP4 magnitudes

## Hypothesis and term attacked

Term attacked: **magnitude, jointly over each 32-weight block** (scale is left-binned as a
secondary improvement; signs are not attacked).

Hypothesis: the exact per-block constraint structure (peak magnitude always 6 or 7 in every
block measured here, counts of 6/7 seen so far, and slots remaining) plus a decoded channel
class makes the magnitude sequence inside a block predictable beyond an i.i.d. per-scale
model, and a sequential joint-block factorisation captures this with a small, transmissible
model. N04's peak state (peak seen = 6/7, else position bucket) is a coarse version of this.

Required movement (signs = 1.0 bit/weight measured everywhere here too):
HOT 2.5 BPW needs magnitude+scale <= 1.5 BPW (delta -1.22 from our 2.72 magnitude CE);
WARM 1.5 needs <= 0.5 (delta -2.22); COLD 0.6 is below the sign term alone and needs
>0.4 bit/weight of sign predictability that no measurement here or in N04 finds.
This experiment does not approach those targets; it tests whether joint-block structure
beats N04's block state in actual bytes.

## Representation implemented (real encoder/decoder)

`q04-codec.cpp` (standalone, ccache g++ -O3 -std=c++17, -lzstd; reuses the N02/N04 12-bit
byte rANS `model` logic). Input is one full MXFP4 projection (98304 blocks, 3,145,728 weights,
1,671,168 raw bytes) read from the GGUF at a byte offset; output is one record.

Record layout (32 B header, then): [optional zstd mag tables][optional zstd scale tables]
[down-channel side bytes, 1536 B if width 4096][sign plane, 4 B/block][rANS payload, growing
backwards from the end][pad to 128 B]. A 16 B directory charge per record is added in BPW
accounting. Header: flags, width, unpadded length, final rANS state, embedded blob lengths,
sign-plane offset.

Streams, decoded in this order:
1. Scales (256 symbols): rANS context = left-neighbour scale bin in the same row,
   `clip(prev_e-118,0,4)`, plus context 5 for first block in row (6 contexts).
2. Signs: raw literal plane, 1 bit/weight exactly. Both +0 (code 0) and -0 (code 8) round-trip
   because the sign bit is stored for every position including magnitude 0.
3. Magnitudes (8 symbols, codes 0..7): rANS with 480 contexts =
   scalebin `clip(e-118,0,5)` (6) x channel class (8) x joint-block state (10).
   Channel: up (width 768) = row class from the sum of the row's 24 decoded scale bytes
   (N04 thresholds, decoder-derived, free); down (width 4096) = per-column class from
   column magnitude sums (N04 thresholds), transmitted as 4096 x 3 bits.
   Joint-block state from (seen6, seen7) counts before position i, rem = 31-i:
   no 6/7 yet: rem>=8->0, >=4->1, >=2->2, >=1->3, ==0->4;
   only 6 seen: seen6==1->5 else 6; 7 seen: seen7==1->7, ==2->8, >=3->9.
   This is an exact sequential factorisation of the joint block distribution
   P(x0..x31) = prod P(xi | scale, channel_i, counts before i); the deadline states let the
   model express the peak>=6 constraint instead of enforcing it (no symbol is ever forbidden:
   magnitude tables are smoothed, so an exception block would still encode).

Two table modes:
- Frozen (headline): magnitude+scale counts trained on fit draws only, per (layer, width)
  group. Magnitude tables: counts+4 smoothing, quantised by the N02 `save()` rule (every
  magnitude encodable in every context). Scale tables: smoothed proportional allocation to
  4096 with min freq 1 for count>=20; symbols with freq 0 are forbidden, so a record containing
  a forbidden scale falls back to per-record scale tables embedded zstd-compressed in the
  record (flagged in the header). Frozen tables are a per-group file of 2,234-3,184 B
  (zstd of the freq arrays; 21,562 B total for the 8 groups here), charged once per group.
- Per-record: all tables fitted on the record itself, embedded zstd-compressed (self-contained
  records; robustness comparison).

## Constraint measurements (fresh slices, this run)

Slices via `n04_probe.unpack` submatrices, splits fit {0,1,2} / screen {3} / test {6,7},
layers {3,19,37,30}, tiers pooled. `q04_probe.py` -> `results.json:probe`.

| split | blocks | peak<6 | peak=6 % | peak=7 % | mean count7 | max count7 | P(count7=0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fit | 663,552 | 0 | 42.9 | 57.1 | 1.059 | 13 | 0.429 |
| screen | 221,184 | 0 | 43.9 | 56.1 | 1.025 | 13 | 0.439 |
| test | 442,368 | 0 | 44.0 | 56.0 | 1.028 | 13 | 0.440 |

No block with peak <=5 in 1,327,104 slice blocks, and none in the 4,718,592 blocks of the
48 full test projections (N04 codec miss counter on identical bytes). Verified here, not
assumed. Magnitude mix (test slices): codes 0..7 = 12.20/18.04/16.11/13.12/15.31/12.46/9.55/3.21%.
Signed zeros: +0 6.10%, -0 6.10% (test slices).

Bitplanes: unconditional plane entropies (LSB->MSB) on test slices are
0.99709/0.98143/0.97397, summing to 2.95249 vs joint H(magnitude)=2.89659. The 0.056 bit gap
is intra-symbol plane correlation. By the chain rule, plane-conditional coding with the same
contexts has identical ideal length to joint symbol coding; separate plane streams only add
12-bit quantisation loss x3. No plane codec was built for that reason; the plane structure is
captured by the joint 8-symbol tables. (Parsimony across planes was tested indirectly via the
prev-symbol contexts below; they added nothing over channel.)

## Screening cross-entropies (held-out, slices; fit draws -> test draws 6,7)

Magnitude bits/weight, +0.5 smoothing, trained only on fit draws:

| model | test CE |
|---|---:|
| scale6 | 2.83714 |
| scale6 + blockstate(10) | 2.83081 |
| scale6 + prev-row cat | 2.81174 |
| scale6 + prev-row full | 2.81167 |
| scale6 + channel | 2.74548 |
| **scale6 + channel + blockstate(10)** | **2.73955** |
| scale6 + channel + prevcat + blockstate | 2.73976 |
| scale6 + channel + prevfull + blockstate | 2.73992 |
| scale4 + channel + prevcat + blockstate | 2.73990 |

Enumerative ideal costs on the same test slices (fitted count models, exact arrangement
bits, tables excluded): count7+count6+uniform arrangement+rest(<6 | scale,count7,count6)
= 2.82916 mag BPW; full descending counts + multinomial permutation = 2.82455.
Both beat scale-only (2.83714) by 0.008-0.013 but lose to channel+blockstate by ~0.085.
The uniform-arrangement assumption is also wrong under per-position channel classes
(down-projection positions in a block belong to different column classes), which the
sequential state model handles position by position. This is why the implemented scheme is
the sequential joint-block factorisation rather than a counts+permutation code.

Scale models (test slices, bits/block): global 1.178, prev<118 (N04) 1.040,
leftbin 0.991, left+above 0.995 (fitted CE). Leftbin was implemented.

## Encoded sizes on identical full projections (headline)

48 projections (24 pairs, layers {3,19,37,30}, draws {6,7}, all tiers), 150,994,944 weights.
Tier-weighted 51:205:256. `q04_run.py`, all codecs run on the same offsets; every record
decoded and memcmp-verified in-process, mismatches = 0 in both Q04 modes.

| codec | held-out CE (tier-w.) | actual all-in BPW (tier-w.) |
|---|---:|---:|
| Q04 frozen joint-block | 3.75570 | **3.75728** (incl. bank-amortised frozen tables) |
| Q04 per-record joint-block | - (in-sample tables) | 3.76079 |
| N04 scale | 3.85184 | 3.84639 |
| N04 peak | 3.84558 | 3.84041 |
| N04 channel | 3.76298 | 3.76388 |
| N04 both (channel+peak6) | 3.75714 | 3.76040 |
| N04 smallest per record | - | 3.76037 |
| N02 matched | - | 3.85948 |

Q04 frozen beats matched N04 smallest-per-record by 0.0031 BPW on identical bytes.
Plain (untierweighted) sample numbers: Q04 frozen actual 3.76520 BPW, 3.76635 including the
8 group frozen files charged once over just these 48 records (conservative small-sample charge).
Projected full bank at 3.75728 BPW: 39.45 GiB (vs N04's own-sample 3.81996 / 40.08 GiB;
not a matched comparison).

Overhead itemisation, Q04 frozen, plain mean per record:

| term | BPW |
|---|---:|
| signs (raw plane) | 1.00000 |
| rANS payload (magnitudes+scales) | 2.76284 |
| down-channel side bytes (avg over up/down) | 0.00195 |
| embedded scale-fallback tables (21/48 records, 63-235 B each) | 0.00013 |
| header 32 B + directory 16 B | 0.00012 |
| padding to 128 B | 0.00016 |
| frozen group tables, bank-amortised (2.7 KB per 512 records) | 0.00001 |

Throughput (raw MB/s, SIZE/mean time; 5 agents were sharing the machine):
Q04 frozen encode 64.8 / decode 55.4; Q04 per-record encode 48.4 / decode 58.5.
N04 reported 54.8 / 70.9 on its larger sample. No random-access or GPU claim.

Frozen CE decomposition (tier-weighted): magnitude 2.72479 + sign 1.00000 +
scale 0.98918/32 = 0.03091 -> 3.75570. The actual-vs-CE gap is 0.0016 BPW
(12-bit quantisation + overheads, mostly offset in the frozen mode by amortisation).

## Limitations

- Coverage is 4 layers x 48 projections. Frozen tables are per (layer, width); bank-wide use
  needs 56 such group files and transfer to the other 24 layers is untested. N04 measured
  strong layer heterogeneity (layer 3 estimated 3.55 vs layer 33 3.86), so the matched
  -0.0031 BPW delta may not generalise; it is within layer-selection uncertainty.
- The gain over N04 is small: most of the actual-BPW gain vs N04-both comes from frozen-table
  amortisation and the leftbin scale context, not from the richer block state
  (CE gain of blockstate over channel alone on slices: 0.006 mag BPW).
- Records are not independently decodable within a projection in frozen mode: the 2.7 KB
  group table file is required (charged). Per-record mode is self-contained and essentially
  ties N04 (3.76079 vs 3.76037).
- Sequential rANS: decode is serial over the whole projection; no tile random access.
- Peak>=6 is measured, not enforced or assumed by the encoder (smoothing + scale fallback
  keep every symbol encodable). Enumerative and bitplane schemes were measured as ideal
  costs / entropy identities only, not built as codecs; the built scheme is the sequential
  joint-block factorisation.
- Slices (screening) are submatrices (up rows 128:512, down block-columns 4:16); slice CE
  numbers are not directly comparable to full-projection BPW. All headline numbers are
  full projections.

## One next experiment

Layer-held-out transfer of the frozen model: train the 480-context tables on layers
{3,19,37} fit draws only, encode layer 30 (and then layers 8/14/25) test draws 6,7 with no
retraining, and compare actual BPW against per-layer frozen tables and N04 on identical
bytes. This directly tests whether a single shared frozen model (charged once bank-wide)
keeps the gain, or whether per-layer tables are load-bearing.

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
G=~/Models/NemoChonk-Nano-95B-A7B.gguf
mkdir -p ~/fluxaeros-data/qlab/Q04/build
ccache g++ -O3 -std=c++17 -march=native -Wall -Wextra research/qlab/Q04/q04-codec.cpp -lzstd -o ~/fluxaeros-data/qlab/Q04/build/q04-codec
ccache g++ -O3 -std=c++17 -march=native -Wall -Wextra -I scripts/nemochonk -c scripts/nemochonk/n04-codec.cpp -o ~/fluxaeros-data/qlab/Q04/build/n04codec.o
ccache g++ ~/fluxaeros-data/qlab/Q04/build/n04codec.o -lzstd -o ~/fluxaeros-data/qlab/Q04/build/n04-codec
python3 research/qlab/Q04/q04_probe.py > ~/fluxaeros-data/qlab/Q04/probe.json
python3 research/qlab/Q04/q04_run.py "$G" ~/fluxaeros-data ~/fluxaeros-data/qlab/Q04/build/q04-codec ~/fluxaeros-data/qlab/Q04/build/n04-codec > ~/fluxaeros-data/qlab/Q04/run.json
```

Codec stdin protocol: `offset width test` per line; test 0 = train (frozen counts),
1 = frozen encode+verify, 2 = per-record encode+verify, 4 = frozen CE. Non-zero exit and
stderr message on any mismatch.
