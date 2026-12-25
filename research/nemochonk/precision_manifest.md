# NemoChonk Nano Precision Manifest & Audit

- Checkpoint: `/home/zyxciss/Models/NemoChonk-Nano-95B-A7B`
- GGUF: `/home/zyxciss/Models/NemoChonk-Nano-95B-A7B.gguf` (58024733856 bytes, 1048 tensors, data_offset=19246336)
- Blocks: 40 GGUF blocks (28 MoE layers, 512 experts/layer, top-10)

## Category Breakdown (GGUF bytes)

| Category | Tensors | Bytes | GiB |
|---|---:|---:|---:|
| `attention_or_gdp_proj` | 200 | 4052189184 | 3.7739 |
| `dense_ffn` | 40 | 604372992 | 0.5629 |
| `embedding` | 1 | 1610612736 | 1.5000 |
| `gdp` | 224 | 329717760 | 0.3071 |
| `moe_latent_projection` | 112 | 264671232 | 0.2465 |
| `output_head` | 1 | 1610612736 | 1.5000 |
| `output_norm` | 1 | 12288 | 0.0000 |
| `routed_expert` | 56 | 47915728896 | 44.6250 |
| `router` | 56 | 176218112 | 0.1641 |
| `shared_expert` | 56 | 1409286144 | 1.3125 |
| `sparse_attention_indexer` | 56 | 32055296 | 0.0299 |
| `wide_residual` | 245 | 4668 | 0.0000 |

## Verification Summary

- Direct byte-identical tensors (BF16->BF16, F32->F32): 326/326 (mismatches: 0)
- Lossless BF16->F32 widened tensors (bit-exact IEEE-754): 293/293 (mismatches: 0)
- Transformed tensors checked vs FP64: 373 (1 with max_abs > 1e-6)
- Routed MXFP4 packing layout: `ggml_interleaved_16`
- Routed MXFP4 experts checked: 647 across 28 layers (mismatches: 0)
- Full layer audit: `{'mistral_layer': 5, 'gguf_block': 3, 'experts_verified': 512, 'projections_verified': 1024, 'all_byte_exact': True}`

## qscale_weight Audit (CRITICAL)

- Total `.qscale_weight` tensors in checkpoint: 104
- Weight dtypes: ['BF16']
- All-one count: 0, Non-one count: 104
- Global min/max: 4.235164736271502e-22 / 0.0078125

Sample non-one qscale tensors:
- `layers.1.ffn.ffn.w1.qscale_weight` (BF16 [12288, 3072]): min=4.23516e-22 max=0.000976562 n_unique=62
- `layers.1.ffn.ffn.w2.qscale_weight` (BF16 [3072, 12288]): min=3.05176e-05 max=0.00195312 n_unique=7
- `layers.12.attention.indexer.wq_b.qscale_weight` (BF16 [512, 3072]): min=6.10352e-05 max=0.000488281 n_unique=4
- `layers.12.attention.wk.qscale_weight` (BF16 [256, 3072]): min=6.10352e-05 max=0.000976562 n_unique=5
- `layers.12.attention.wo.qscale_weight` (BF16 [3072, 4096]): min=6.10352e-05 max=0.000488281 n_unique=4
- `layers.12.attention.wq.qscale_weight` (BF16 [4096, 3072]): min=6.10352e-05 max=0.000488281 n_unique=4
- `layers.12.attention.wv.qscale_weight` (BF16 [256, 3072]): min=6.10352e-05 max=0.000488281 n_unique=4
- `layers.12.shared_experts.w1.qscale_weight` (BF16 [4096, 3072]): min=4.23516e-22 max=0.000976562 n_unique=55
- `layers.12.shared_experts.w2.qscale_weight` (BF16 [3072, 4096]): min=6.10352e-05 max=0.00195312 n_unique=6
- `layers.14.shared_experts.w1.qscale_weight` (BF16 [4096, 3072]): min=4.23516e-22 max=0.000976562 n_unique=51

### Transformed tensors with max_abs_diff_vs_fp64 > 1e-6

- `blk.0.ssm_a.weight` (BF16->F32, -exp(x)): max_abs=5.004e-05 max_rel=5.110e-08
