#include "internal-ops.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

#if !defined(GGML_USE_HIP) // 32-bit warp masks; not ported, HIP leaves these ops to the CPU backend
// NemoChonk BF16 exponent-window fused matmul (see src/nemochonk-bf16win.h)
// dst[rows, T] = W[cols, rows] packed x x[cols, T]; one warp per output row,
// BF16 words reconstructed in registers once per BT-token tile, F32 FMA.
template<int BT, bool kNoPad>
static __global__ void nemo_bf16win_mm_kernel(const uint8_t * __restrict__ raw,
        const uint8_t * __restrict__ codes, const uint32_t * __restrict__ offsets,
        const uint8_t * __restrict__ escapes, const float * __restrict__ x,
        float * __restrict__ dst, const int64_t rows, const int64_t cols,
        const int64_t padded, const uint32_t base, const int64_t tokens) {
    const int64_t row = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const int32_t blocks_per_row = (int32_t) (padded / 256);
    const int32_t cols32 = (int32_t) cols;
    for (int64_t t0 = 0; t0 < tokens; t0 += BT) {
        float dot[BT];
        const float * xp[BT];
#pragma unroll
        for (int b = 0; b < BT; ++b) { dot[b] = 0.0f; xp[b] = x + (t0 + b) * cols; }
        for (int32_t blk_rel = 0; blk_rel < blocks_per_row; ++blk_rel) {
            const int32_t blk = (int32_t) row * blocks_per_row + blk_rel;
            uint32_t cursor = offsets[blk];
            const uint8_t * c = codes + blk * 96 + lane;
            const uint8_t * raw_blk = raw + blk * 256 + lane;
            const uint32_t bits = c[0] | (c[32] << 8) | (c[64] << 16);
            const int32_t col0 = blk_rel * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t col = col0 + 32 * i + (int32_t) lane;
                const unsigned code = (bits >> (3 * i)) & 7;
                const unsigned mask = __ballot_sync(~0u, code == 7);
                const unsigned pos = cursor + __popc(mask & ((1u << lane) - 1));
                const unsigned e = code == 7 ? escapes[pos] : base + code;
                const unsigned sm = raw_blk[32 * i];
                cursor += __popc(mask);
                if (kNoPad || col < cols32) {
                    const uint32_t v = ((sm & 128) << 8) | (e << 7) | (sm & 127);
                    const float w = __uint_as_float(v << 16);
#pragma unroll
                    for (int b = 0; b < BT; ++b) {
                        if (t0 + b < tokens) {
                            dot[b] = fmaf(w, xp[b][col], dot[b]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int b = 0; b < BT; ++b) {
            for (int i = 16; i > 0; i >>= 1) {
                dot[b] += __shfl_down_sync(~0u, dot[b], i);
            }
            if (lane == 0 && t0 + b < tokens) {
                dst[(t0 + b) * rows + row] = dot[b];
            }
        }
    }
}

// Decode only. Keep the same lane order and FMA chain as the tiled kernel.
static __global__ void nemo_bf16win_mv_kernel(const uint8_t * __restrict__ raw,
        const uint8_t * __restrict__ codes, const uint32_t * __restrict__ offsets,
        const uint8_t * __restrict__ escapes, const float * __restrict__ x,
        float * __restrict__ dst, int rows, int cols, unsigned base) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const int blocks_per_row = cols / 256;
    float dot = 0.0f;
#pragma unroll 1
    for (int j = 0; j < blocks_per_row; ++j) {
        const int blk = row * blocks_per_row + j;
        const unsigned cursor = offsets[blk];
        const uint8_t * c = codes + blk * 96 + lane;
        const uint8_t * r = raw + blk * 256 + lane;
        const unsigned bits = c[0] | (c[32] << 8) | (c[64] << 16);
        unsigned offset = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned code = (bits >> (3 * i)) & 7;
            const unsigned mask = __ballot_sync(~0u, code == 7);
            const unsigned pos = offset + __popc(mask & ((1u << lane) - 1));
            const unsigned e = code == 7 ? escapes[cursor + pos] : base + code;
            const unsigned sm = r[32 * i];
            offset += __popc(mask);
            const unsigned v = ((sm & 128) << 24) | (e << 23) | ((sm & 127) << 16);
            dot = fmaf(__uint_as_float(v), x[j * 256 + 32 * i + lane], dot);
        }
    }
    for (int i = 16; i > 0; i >>= 1) {
        dot += __shfl_down_sync(~0u, dot, i);
    }
    if (lane == 0) {
        dst[row] = dot;
    }
}

// One warp emulates the native SM86 MMVF block. Each logical lane consumes adjacent pairs.
static __device__ __forceinline__ void nemo_window_block(const uint8_t * raw, const uint8_t * codes,
        const uint32_t * offsets, const uint8_t * escapes, unsigned base, int block, unsigned (&words)[8]) {
    const int lane = threadIdx.x % 32;
    const uint8_t * c = codes + block * 96 + lane;
    const unsigned bits = c[0] | (c[32] << 8) | (c[64] << 16);
    unsigned cursor = offsets[block];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned code = (bits >> (3 * i)) & 7;
        const unsigned mask = __ballot_sync(~0u, code == 7);
        const unsigned pos = cursor + __popc(mask & ((1u << lane) - 1));
        const unsigned e = code == 7 ? escapes[pos] : base + code;
        const unsigned sm = raw[block * 256 + 32 * i + lane];
        words[i] = ((sm & 128) << 8) | (e << 7) | (sm & 127);
        cursor += __popc(mask);
    }
}

template<int warps>
static __global__ void nemo_window_native_mv(const uint8_t * raw, const uint8_t * codes, const uint32_t * offsets,
        const uint8_t * escapes, const float2 * x, float * dst, int rows, int cols, unsigned base) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    const int lane = threadIdx.x % 32;
    float sums[8] = {};
    constexpr int blocks = warps == 6 ? 3 : 2;
    for (int j = 0; j < cols / 256; j += blocks) {
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            unsigned words[8];
            nemo_window_block(raw, codes, offsets, escapes, base, row * (cols / 256) + j + b, words);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 v = x[(j + b) * 128 + i * 32 + lane];
                float & sum = sums[(4*b + i) % warps];
                sum = fmaf(__uint_as_float(words[2*i] << 16), v.x, sum);
                sum = fmaf(__uint_as_float(words[2*i + 1] << 16), v.y, sum);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < warps; ++i) {
        sums[i] = warp_reduce_sum(sums[i]);
    }
    if (lane == 0) {
        dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
    }
}

static __global__ void nemo_window_unpack(const uint8_t * raw, const uint8_t * codes, const uint32_t * offsets,
        const uint8_t * escapes, unsigned base, uint16_t * dst, int first, int count, int padded, int cols) {
    const int block = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (block >= count) {
        return;
    }
    unsigned words[8];
    nemo_window_block(raw, codes, offsets, escapes, base, first + block, words);
    const int row = block * 256 / padded;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = block * 256 % padded + (i / 2) * 64 + 2 * (threadIdx.x % 32) + i % 2;
        if (col < cols) {
            dst[row * cols + col] = words[i];
        }
    }
}

static bool nemo_bf16win_mm_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    return x != nullptr && op->src[1] != nullptr && op->src[2] != nullptr &&
        op->src[3] != nullptr && op->src[4] != nullptr &&
        x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        op->src[1]->type == GGML_TYPE_I8 && op->src[2]->type == GGML_TYPE_I8 &&
        op->src[3]->type == GGML_TYPE_I32 && op->src[4]->type == GGML_TYPE_I8 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(op) &&
        x->ne[0] > 0 && x->ne[1] == op->ne[1] && op->ne[0] > 0 &&
        x->ne[0] <= INT32_MAX && ggml_nelements(op->src[1]) <= INT32_MAX &&
        op->ne[0] * ((x->ne[0] + 255) / 256) <= INT32_MAX;
}

static void nemo_bf16win_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const int64_t rows = dst->ne[0];
    const int64_t cols = x->ne[0];
    const int64_t tokens = dst->ne[1];
    const uint32_t base = (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS];
    const int64_t padded = (int64_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int threads = 128;
    const int blocks = (int) ((rows * 32 + threads - 1) / threads);
    const uint8_t * raw_p = (const uint8_t *) dst->src[1]->data;
    const uint8_t * codes_p = (const uint8_t *) dst->src[2]->data;
    const uint32_t * offs_p = (const uint32_t *) dst->src[3]->data;
    const uint8_t * escs_p = (const uint8_t *) dst->src[4]->data;
    const float * x_p = (const float *) x->data;
    float * dst_p = (float *) dst->data;
    if (strcmp(ggml_internal_op_id(dst), "nemo_bf16win_native") == 0) {
        if (ggml_is_empty(dst)) {
            return;
        }
        if (tokens == 1 && padded == cols && cols % 512 == 0) {
            nemo_window_native_mv<8><<<blocks, threads, 0, ctx.stream()>>>(
                raw_p, codes_p, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base);
            return;
        }
        if (tokens == 1 && cols == 768 && padded == cols) {
            nemo_window_native_mv<6><<<blocks, threads, 0, ctx.stream()>>>(
                raw_p, codes_p, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base);
            return;
        }
        // Let native dispatch select activation precision and tensor-core math for prefill.
        const int64_t tile = std::min(rows, std::max<int64_t>(1, (72 << 20) / (2 * cols * 32)) * 32);
        ggml_cuda_pool_alloc<uint16_t> tmp(ctx.pool(), tile * cols);
        for (int64_t row = 0; row < rows; row += tile) {
            const int64_t n = std::min(tile, rows - row);
            const int count = n * (padded / 256);
            nemo_window_unpack<<<(count + 3) / 4, threads, 0, ctx.stream()>>>(
                raw_p, codes_p, offs_p, escs_p, base, tmp.get(), row * (padded / 256), count, padded, cols);
            ggml_tensor w = *dst->src[1];
            w.data = tmp.get();
            w.type = GGML_TYPE_BF16;
            w.ne[0] = cols;
            w.ne[1] = n;
            w.nb[0] = sizeof(uint16_t);
            w.nb[1] = cols * w.nb[0];
            w.nb[2] = w.nb[3] = n * w.nb[1];
            ggml_tensor out = *dst;
            out.data = dst_p + row;
            out.ne[0] = n;
            out.op = GGML_OP_MUL_MAT;
            memset(out.op_params, 0, sizeof(out.op_params));
            memset(out.src, 0, sizeof(out.src));
            out.src[0] = &w;
            out.src[1] = dst->src[0];
            ggml_cuda_mul_mat(ctx, &w, x, &out);
        }
        return;
    }
    static const bool use_mv = [] {
        const char * flag = std::getenv("BEL_NEMO_BF16_GEMV");
        return flag && std::atoi(flag) != 0;
    }();
    if (use_mv && tokens == 1 && padded == cols && cols % 256 == 0 && rows <= INT32_MAX / cols) {
        nemo_bf16win_mv_kernel<<<blocks, threads, 0, ctx.stream()>>>(
            raw_p, codes_p, offs_p, escs_p, x_p, dst_p, (int) rows, (int) cols, base);
        return;
    }
    auto launch = [&](auto bt) {
        if (padded == cols) {
            nemo_bf16win_mm_kernel<decltype(bt)::value, true><<<blocks, threads, 0, ctx.stream()>>>(
                raw_p, codes_p, offs_p, escs_p, x_p, dst_p, rows, cols, padded, base, tokens);
        } else {
            nemo_bf16win_mm_kernel<decltype(bt)::value, false><<<blocks, threads, 0, ctx.stream()>>>(
                raw_p, codes_p, offs_p, escs_p, x_p, dst_p, rows, cols, padded, base, tokens);
        }
    };
    switch (tokens < 8 ? tokens : 8) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        default: launch(std::integral_constant<int, 8>{}); break;
    }
}

#endif

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
#if !defined(GGML_USE_HIP)
    { "nemo_bf16win_native", nemo_bf16win_mm_supported, nemo_bf16win_mm },
    { "nemo_bf16win_mm", nemo_bf16win_mm_supported, nemo_bf16win_mm },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
