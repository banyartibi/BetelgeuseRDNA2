# Pulsar: Mutable Compression-Aware Weights Research

2026-12-22, `~/Betelgeuse` (base N05 `08bc6c71d`).

## Core research question

Conventional model compression treats pretrained weight distributions as immutable and builds increasingly complex entropy coders around them. Pulsar flips the framing: **can we transform the weights themselves to make them inherently easier to compress while preserving the model's function?**

Two strictly independent tracks are maintained. Results from Track B must never be labeled as Track A lossless equivalence.

| Track | Guarantee | Permitted transforms | Verification gate |
|---|---|---|---|
| **Track A (Exact)** | Bit-exact reconstruction of original weights | Reversible permutations, bijective encodings, window/centroid + complete exact residual + escapes | `memcmp(decode(encode(W)), W) == 0` for every tensor; byte-identical logits |
| **Track B (Mutable)** | Function-preserving or empirically negligible output change | Compensated scaling, orthogonal/basis rotations, Hessian-guided weight nudging, centroid attraction, entropy regularization, joint rate-distortion optimization | Routing stability (top-k overlap, rank flips), logit KL/max-abs/NMSE, perplexity delta, downstream task accuracy |

Research targets (aspirational, NOT achieved results):
- **BF16 trunk**: approach 5-6 BPW effective (vs 16.0 BPW raw, 11.33 BPW N03 window head, 11.30-11.89 BPW N03 dense).
- **MXFP4 experts**: investigate sub-4.0 BPW effective (vs 4.25 BPW native E2M1 + E8M0 scale).

## Distinction of guarantees

These guarantees are not interchangeable and must be reported separately:

1. **Bit-exact weight reconstruction**: every decoded BF16/MXFP4 word matches the original checkpoint bit-for-bit.
2. **Numerically equivalent computation**: reconstructed matmul matches reference within floating-point accumulation rounding (for example N03 `nemo_bf16win_mm` NMSE ~5.0e-14 at T=1 vs FP64).
3. **Certified exact greedy selection**: mathematically conservative residual bounds prove the argmax token matches the exact full head (does NOT imply full-logit parity, exact sampling, or zero KL divergence).
4. **Distribution-exact speculative decoding**: rejection sampling recovers the target model's exact sampling distribution.
5. **Empirically task-lossless quantization**: mutated weights pass perplexity/routing/benchmark thresholds without mathematical equivalence.

## Transform families to investigate

### 1. Function-preserving algebraic transforms (zero functional error in exact arithmetic)

- **Coordinated channel permutations**: permute output channels of layer `i` and matching input channels of layer `i+1` (or Q/K/V, gate/up/down pairs within MoE experts and shared FFN) to maximize spatial locality, run lengths, and block-level exponent/scale homogeneity. Zero runtime cost once stored permuted; requires tracking permutation invariants across residual joins, RMSNorm weights, and RoPE pairings.
- **Compensated diagonal scaling (SmoothQuant-style / Sinkhorn balancing)**: move per-channel scale factors `s` between adjacent compatible linear layers (`W2 * diag(s)` and `diag(1/s) * W1`) or across RMSNorm weights to collapse BF16 exponent spread into the 7-wide window or align MXFP4 E8M0 block scales.
- **Valid orthogonal / Hadamard basis transformations**: insert orthonormal rotations (`H * W`, `W * H^T`) where mathematically valid (between compatible linear layers or inside low-rank latent bottlenecks `ffn_latent_down` / `ffn_latent_up`) to concentrate energy and reduce outlier escape rates. Track inverse-transform FLOPs and numerical drift in BF16 rounding.

### 2. Mutable reparameterization & rate-distortion optimization (Track B)

- **Hessian-guided weight nudging**: using calibration second-order curvature `H = E[x x^T]`, perturb weights within low-sensitivity directions toward compressible lattice points (for example exponents inside `[base, base+6]`, shared centroids, or low-entropy mantissa prefixes). Measure exact delta in layer output `|| (W' - W) x ||^2`.
- **Centroid attraction and entropy regularization**: optimize `L(W') = L_func(W', X) + lambda * R(codec(W'))` where `R` is the actual byte length of the target codec (window escapes, codebook indices, ordinal deltas, alignment padding) — not a proxy entropy estimate.
- **Joint representation optimization**: co-optimize per-matrix or per-row window base, codebook centroids, permutation, and transformed weights under a hard reconstructed-size budget.
- **Exact residual correction for non-reversible transforms**: if a mutable transform `T(W)` yields large compression savings with small functional error, store the exact residual `R = W - T^{-1}(T(W))` in an optional progressive plane (RAM/SSD) to recover Track A bit-exactness on demand.

### 3. Progressive exact representation (Track A comparison baseline)

For every candidate representation, compare directly against N03's BF16 exponent-window codec (`src/nemochonk-bf16win.cpp`):
- Coarse centroid or bit-aligned base.
- Exact BF16 ordinal-delta residual (signed integer delta in BF16 monotonic order).
- Optional progressive residual planes (enabling certified greedy head refinement).
- Raw BF16 escape records.
- GPU-fused register reconstruction with no expanded weight buffer.

**Mandatory accounting**: every stored bit must be counted in effective BPW — payload, codes, codebooks, escapes, block offsets, row/column alignment padding, permutation tables, and scale vectors. Measure **actual end-to-end reconstruction throughput** (GB/s and matmul ms/call on SM86), never entropy alone.

## Application to NemoChonk weight classes

| Weight class | Shape / dtype | Key hypotheses |
|---|---|---|
| Output head `output.weight` | `[3072, 262144]` BF16 (1536 MiB raw) | Row-group exponent windows; compensated input scaling; Track A progressive residual planes for certified greedy sparse head; Track B centroid-attracted rows |
| Dense trunk (`shexp`, `latent`, dense FFN) | BF16 | Coordinated channel permutation across `up`/`down` and `latent_down`/`latent_up`; orthogonal basis rotation inside latent bottleneck; exponent-window base tightening via scaling |
| Native MXFP4 experts | `[d, f]` + `[f, d]`, 512/layer (1.67 MB/proj) | Cross-expert sign/scale alignment; paired Gram ordering (see `168d4d6b1`, `3c0ea6c4b`); block-local permutation to reduce E8M0 variance; Track B Hessian-guided E2M1 code nudging |

Note: NemoChonk's BF16 matvec compute already takes ~24.3 ms/tok on RTX 3060 (N05 CUPTI trace). Any transform that adds significant decoding instructions inside the fused matmul kernel can regress decode even if it saves VRAM. Conversely, VRAM saved by compression directly expands the GPU expert pool (reducing SSD stalls and H2D/D2H traffic). Evaluate **net end-to-end tok/s** and **peak VRAM**, not compression ratio in isolation.

## Experimental framework

Recommended harness sequence for every Pulsar experiment:

1. **Codec accounting (`scripts/nemochonk/test_bf16win.cpp` pattern)**:
   - Measure total encoded bytes (all metadata, codebooks, offsets, escapes, padding).
   - Verify exact round-trip for Track A (`exact=1`).
   - Report encode time (s), decode GB/s, and fused CUDA T=1 / T=3 / T=32 kernel latency vs native `ggml` BF16 and FP64 reference.
2. **Track B functional audit (when weights are mutated)**:
   - Single-layer output NMSE and max-abs error on diverse calibration activations (prose, code, reasoning, tool-call).
   - Whole-model router stability: top-10 expert overlap, rank-swap count, routing entropy delta.
   - Logit divergence: KL(P_ref || P_mut), top-1 argmax agreement, top-10 probability diff.
   - Perplexity on held-out validation text.
   - Downstream accuracy across reasoning/code/tool prompts.
3. **End-to-end server check (`bel-server`)**:
   - Peak VRAM (MiB) and resulting GPU expert slot capacity.
   - Cold, warm-diverse, and warm-repeated decode tok/s + p10 latency.
   - Physical SSD MB/tok and read amplification.

## Non-regression rule

Do not merge approximate (Track B) transforms into the exact default path. Keep Track A exact mode and native BF16/MXFP4 execution selectable and verified against reference logits.
