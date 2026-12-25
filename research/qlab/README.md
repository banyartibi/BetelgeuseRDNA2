See [Round 02](ROUND02.md) for current results and [the leaderboard](LEADERBOARD.md) for matched comparisons. The instructions below are historical.

# Betelgeuse Q-Lab - Round 01

**Round 01 concluded 2026-12-22.** Q01 negative (salvaged), Q02 not run
(session died; script only), Q03 negative, Q04 measured improvement
(3.75728 BPW on a 4-layer slice vs matched N04 3.76037), Q05 negative,
Q06 refuted. Synthesis: `COMBINED_FINDINGS.md`.

Experimental low-bit research division. Exploratory, not production engineering.
Coordinator: this file + LEADERBOARD.md are coordinator-owned. Agents write only
inside their own `research/qlab/Q0x/` directory and `~/fluxaeros-data/qlab/Q0x/`.

## Subject and baseline

- Subject: NemoChonk Nano 95B-A7B native MXFP4 routed expert bank.
- Checkpoint (read-only): `~/Models/NemoChonk-Nano-95B-A7B` (safetensors) and
  `~/Models/NemoChonk-Nano-95B-A7B.gguf` (55 GB GGUF used by N02/N04 tooling).
- Bank: 28 layers x 512 experts x 2 projections x 3,145,728 weights =
  90,194,313,216 routed weight symbols. 1 BPW = 10.5 GiB for the full bank.
- Native MXFP4: 4.25 BPW (4-bit E2M1 code + 8-bit E8M0 scale per 32 weights).
- N04 baseline (main `3c0ea6c4b`): estimated full-bank 3.81733 BPW;
  actual population-weighted encoded result 3.81996 BPW
  (sample BPW 3.82180, 336 projections, 1,056,964,608 weights);
  matched N02 on same bytes 3.87476 BPW. Full bank after N04: ~40.08 GiB.
- Sign entropy ~1.000 bit/weight in every N02/N04 measurement. Magnitudes
  ~2.82 BPW after scale conditioning. Temperature vs compressibility:
  negligible correlation (N04).

## Aspirational targets (not established results)

HOT 2.5 BPW, WARM 1.5 BPW, COLD 0.6 BPW, with exact reconstruction of every
original weight and scale. Arithmetic check: with signs at 1.0 bit, HOT needs
magnitudes+scales <= 1.5 BPW; WARM needs <= 0.5 BPW; COLD at 0.6 BPW is below
the sign term alone, so it requires >0.4 bit/weight of sign predictability
that no N02/N04 context found. Agents must state which term their hypothesis
attacks (sign, magnitude, scale, or joint) and by how much it must move.

## Assignments

- Q01 Quantisation-inspired representations (predictor + exact residual).
- Q02 Neural entropy modelling (learned probabilities, held-out layers).
- Q03 Structural / cross-projection prediction (esp. W2 from decoded W1).
- Q04 Reversible representations and bit-level systems (joint 32-block coding).
- Q05 Generative and residual compression (compact generator + corrections).
- Q06 Wildcard (own falsifiable hypothesis, cross-domain transfer).

## Rules for all agents

1. Hypothesis first, then a small reproducible experiment on real weights.
2. Compare against N04 on identical bytes/splits where possible; state splits.
3. All-inclusive BPW: payload + tables/codebooks + predictor parameters +
   side information + headers/padding. Separate held-out cross-entropy,
   empirical fitted entropy, and actual encoded bytes. Never conflate them.
4. If an encoder/decoder is implemented, validate byte-exact reconstruction
   (mismatches = 0) and report encode/decode throughput.
5. Report negative results. Small favourable samples are not full-bank claims.
6. No checkpoint modification, no production inference changes, no git
   branches/worktrees/commits/pushes. Write only in your own Q0x directories.
   Do not edit README.md or LEADERBOARD.md; deliver your row as
   `research/qlab/Q0x/LEADERBOARD_ROW.md` for the coordinator to merge.
7. Resources: NumPy + stdlib only (no torch/scipy/sklearn in this environment;
   do not pip-install heavy packages). CPU-first, `OMP_NUM_THREADS=1
   OPENBLAS_NUM_THREADS=1`, at most 2 concurrent processes, <1.5 GB RAM per
   agent, streaming/mmap reads (never load the 47 GB bank), artifacts under
   `~/fluxaeros-data/qlab/Q0x/` capped at 2 GB. No GPU use in Round 01 without
   a coordinator-approved exclusive slot recorded in your report.
8. Every report ends with limitations and one concrete next experiment.

## Prior research to read before coding

- `research/nemochonk/N02.md`, `N03.md`, `N04.md`
- `scripts/nemochonk/n04_probe.py` (split/unpack/models screening harness)
- `scripts/nemochonk/n04_bank.py` (inventory/groups/routes tiers)
- `scripts/nemochonk/n04-codec.cpp`, `n02-codec.cpp` (N04/N02 rANS codecs)
- `research/nemochonk/n04/*.json` (bank census, probe, run, compact, sweeps)

Key MXFP4 facts: one native block = 1 E8M0 scale byte + 16 bytes packing
columns i and i+16 (GGUF `ggml_interleaved_16`). Code nibble = sign<<3 |
magnitude (E2M1 magnitudes 0..7, values 0,1,2,3,4,6,8,12 before scale;
both +0 and -0 exist and must round-trip). See `unpack()` in n04_probe.py.
