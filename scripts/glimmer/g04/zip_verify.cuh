#pragma once
// Fused MT12/MT11 decode + SM86 mma.sync.m16n8k32.s8 verification kernel (ZipVerify).
// The fused path uses G32 activation scaling and split-K reduction. Its addition order differs from GEMV.

#include "../g03/verify.cuh"
#include <type_traits>

namespace g04 {
using namespace g02e;
using namespace g03;

// Store the two 16-byte MMA operands across tokens, followed by the G32 scale/sum pairs.
static_assert(sizeof(activation) == 32 + sizeof(half2));
__global__ void quantize_zip(const float * x, activation * out, int kg, int batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.x / kg;
    const int sb = (blockIdx.x % kg) * 8 + threadIdx.x / 32;
    float a = x[i], vmax = fabsf(a);
    for (int s = 16; s; s >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, s));
    float d = vmax / 127.f;
    int q = vmax == 0 ? 0 : (int)roundf(a / d);
    reinterpret_cast<int8_t *>(out)[(sb * 2 + ((i >> 4) & 1)) * batch * 16 + t * 16 + (i & 15)] = q;
    int sum = __reduce_add_sync(~0u, q);
    if ((i & 31) == 0) {
        reinterpret_cast<half2 *>(out)[kg * 64 * batch + sb * batch + t] = __floats2half2_rn(d, d * sum);
    }
}

template<int COLS, int WARPS = 4, int SPLITS = 1, bool ORDERED = false>
__global__ void __launch_bounds__(WARPS * 32)
zip_verify_k(const u32 * __restrict__ packed, const activation * __restrict__ x,
             float * __restrict__ y, float * __restrict__ parts,
             int kg, int total_row_tiles, int batch, int stride) {
    static_assert(!ORDERED || SPLITS == 1);
    __shared__ __align__(16) u32 lut[MT::slots];
    __shared__ __align__(16) u32 scratch[WARPS][MT::scr_words];
    __shared__ __align__(16) uint4 s_q[WARPS][32];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row_tile = blockIdx.x * WARPS + warp;
    const int col0 = blockIdx.y * COLS;
    const int sp = SPLITS > 1 ? int(blockIdx.z) : 0;
    const int g_begin = SPLITS > 1 ? (kg * sp) / SPLITS : 0;
    const int g_end = SPLITS > 1 ? (kg * (sp + 1)) / SPLITS : kg;
    constexpr int NT = COLS / 8;

    const int r = lane >> 2, c = lane & 3;
    const u32 mask = 0x0f0f0f0fu;

    // Keep one directory entry per lane for short K splits.
    const u32 cached = row_tile < total_row_tiles && g_begin + lane < g_end ? packed[row_tile * kg + g_begin + lane] : 0;
    for (int j = tid * 4; j < MT::slots; j += WARPS * 128) cp_async_16(lut + j, mt_wide + j);
    GLIMMER_CP_ASYNC_WAIT_ALL();
    __syncthreads();

    if (row_tile >= total_row_tiles || g_begin >= g_end) return;
    float sum[2][NT][4] = {};

    auto head = [&](int group) {
        const u32 entry = g_end - g_begin <= 32 ? __shfl_sync(~0u, cached, group - g_begin) : packed[row_tile * kg + group];
        return packed[(entry & 0x7fffffff) + lane];
    };
    u32 initial = head(g_begin);
    for (int g = g_begin; g < g_end; ++g) {
        const u32 * data = nullptr;
        const u32 * sgn_ptr = nullptr;
        u32 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        u32 m255 = 0;
        half2 meta{};
        u32 bias = 0;
        u32 sw[8];

        const u32 entry = g_end - g_begin <= 32 ? __shfl_sync(~0u, cached, g - g_begin) : packed[row_tile * kg + g];
        const bool compact = entry >> 31;
        const u32 * tile = packed + (entry & 0x7fffffff);
        sgn_ptr = tile + (compact ? MT::hdr_c : MT::hdr_f);
        const u32 * payload = sgn_ptr + 256;
        int skip = (uintptr_t(payload) / 4) & 3;
        // A minimum 5-bit code gives at least 425 payload words per tile.
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int j = i * 128 + lane * 4;
            cp_async_16(&scratch[warp][j], payload - skip + j);
        }
        u32 raw = initial;
        if (g + 1 < g_end) initial = head(g + 1);
        int split, size;
        if (compact) {
            int s0_e = raw >> 24;
            int s1_e = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
            m255 = read_tail3(tile + 40, lane);
            raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16);
            split = (s0_e + 100) * 2;
            size = split + (s1_e + 100) * 2;
        } else {
            split = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
            size = reinterpret_cast<const uint16_t *>(tile + 48)[lane];
            m255 = read_tail3(tile + 64, lane);
        }
        meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
        int end = size;
#pragma unroll
        for (int i = 1; i < 32; i *= 2) {
            int add = __shfl_up_sync(~0u, end, i);
            if (lane >= i) end += add;
        }
        int start = end - size;
        int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
        data = scratch[warp] + skip;
        {
            for (int j = lane * 4 + 384; j < words + skip; j += 128) {
                glimmer_cp_async_16_zfill(&scratch[warp][j], payload - skip + j, min(16, (words + skip - j) * 4));
            }
        }
        p0 = start; p1 = -start - split; p2 = start + split; p3 = -end;
#pragma unroll
        for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];
        GLIMMER_CP_ASYNC_WAIT_ALL();
        __syncwarp();

        float2 mo = __half22float2(meta);

        bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;

        auto get_meta = [&](int row) { return __half22float2(__shfl_sync(~0u, meta, row)); };
        float2 mo0 = get_meta(r), mo1 = get_meta(r + 8);
        float2 mo2 = get_meta(r + 16), mo3 = get_meta(r + 24);

        float partial[2][NT][4] = {};
        u32 qp[4][4] = {};

        // Ordered verification delays the even subblocks to recover GEMV order 0,1,...,7.
        uint4 even[4];
        auto block_q = [&](int s) { return make_uint4(qp[s][0], qp[s][1], qp[s][2], qp[s][3]); };
        auto flush_sb = [&](uint4 q, int sb) {
            s_q[warp][lane] = q;
            __syncwarp();
            u32 v0, u0, v1, u1;
            ldmatrix_x4(v0, u0, v1, u1, &s_q[warp][lane]);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int * codes = reinterpret_cast<const int *>(x) + (g * 8 + sb) * batch * 8;
                const int off = 4 * min(col0 + j * 8 + r, batch - 1) + c;
                int b0 = codes[off];
                int b1 = codes[off + 4 * batch];
                const half2 * ds = reinterpret_cast<const half2 *>(x) + kg * 64 * batch + (g * 8 + sb) * batch;
                int d0[4] = {}, d1[4] = {};
                mma_s8(d0, v0 & mask, u0 & mask, (v0 >> 4) & mask, (u0 >> 4) & mask, b0, b1);
                mma_s8(d1, v1 & mask, u1 & mask, (v1 >> 4) & mask, (u1 >> 4) & mask, b0, b1);
                float2 ds0 = __half22float2(ds[min(col0 + j * 8 + 2 * c, batch - 1)]);
                float2 ds1 = __half22float2(ds[min(col0 + j * 8 + 2 * c + 1, batch - 1)]);
                auto term = [](float2 ds, int dot, float offset) {
                    if constexpr (ORDERED) return __fmaf_rn(offset, ds.y, __fmul_rn(ds.x, float(dot)));
                    return ds.x * dot + offset * ds.y;
                };
                partial[0][j][0] += term(ds0, d0[0], mo0.y);
                partial[0][j][1] += term(ds1, d0[1], mo0.y);
                partial[0][j][2] += term(ds0, d0[2], mo1.y);
                partial[0][j][3] += term(ds1, d0[3], mo1.y);
                partial[1][j][0] += term(ds0, d1[0], mo2.y);
                partial[1][j][1] += term(ds1, d1[1], mo2.y);
                partial[1][j][2] += term(ds0, d1[2], mo3.y);
                partial[1][j][3] += term(ds1, d1[3], mo3.y);
            }
            __syncwarp();
        };

        auto push_q = [&](int s, int j, u32 q) {
            if (j < 4) qp[s][j] = q;
            else qp[s][j & 3] |= (q << 4);
        };

#pragma unroll
        for (int g4 = 0; g4 < 5; ++g4) {
            u32 w[4][3];
            next12m_nib<false>(data, lut, p0, w[0][0], w[0][1], w[0][2]);
            next12m_nib<true >(data, lut, p1, w[1][0], w[1][1], w[1][2]);
            next12m_nib<false>(data, lut, p2, w[2][0], w[2][1], w[2][2]);
            next12m_nib<true >(data, lut, p3, w[3][0], w[3][1], w[3][2]);
#pragma unroll
            for (int r3 = 0; r3 < 3; ++r3) {
                int wi = g4 * 3 + r3;
                int half = wi >> 3, j = wi & 7;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int sb = 2 * s + half;
                    u32 q = ((w[s][r3] ^ (0x07070707u + ((sw[sb] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                    push_q(s, j, q);
                }
                if (half == 0 && j == 7) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if constexpr (ORDERED) even[s] = block_q(s);
                        else flush_sb(block_q(s), 2 * s);
                    }
                }
            }
        }
        u32 e3s[4];
        e3s[0] = next3m_nib<false>(data, lut, p0);
        e3s[1] = next3m_nib<true >(data, lut, p1);
        e3s[2] = next3m_nib<false>(data, lut, p2);
        e3s[3] = next3m_nib<true >(data, lut, p3);
        u32 br = next3m_nib<true>(data, lut, p3);
        u32 tails[4] = { br & 255u, (br >> 8) & 255u, (br >> 16) & 255u, m255 };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            u32 wf = e3s[s] | (tails[s] << 24);
            int sb1 = 2 * s + 1;
            u32 q = ((wf ^ (0x07070707u + ((sw[sb1] >> 7) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
            push_q(s, 7, q);
            if constexpr (ORDERED) flush_sb(even[s], 2 * s);
            flush_sb(block_q(s), sb1);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            sum[0][j][0] += __fmul_rn(partial[0][j][0], mo0.x);
            sum[0][j][1] += __fmul_rn(partial[0][j][1], mo0.x);
            sum[0][j][2] += __fmul_rn(partial[0][j][2], mo1.x);
            sum[0][j][3] += __fmul_rn(partial[0][j][3], mo1.x);
            sum[1][j][0] += __fmul_rn(partial[1][j][0], mo2.x);
            sum[1][j][1] += __fmul_rn(partial[1][j][1], mo2.x);
            sum[1][j][2] += __fmul_rn(partial[1][j][2], mo3.x);
            sum[1][j][3] += __fmul_rn(partial[1][j][3], mo3.x);
        }
        __syncwarp();
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int t = col0 + 8 * j + 2 * c + (i & 1);
                int row = (row_tile * 2 + h) * 16 + r + 8 * (i >> 1);
                if (t < batch) {
                    if constexpr (SPLITS > 1) parts[(size_t(t) * SPLITS + sp) * stride + row] = sum[h][j][i];
                    else y[size_t(t) * stride + row] = sum[h][j][i];
                }
            }
        }
    }
}

__global__ void reduce_splits(const float * __restrict__ parts, float * __restrict__ dst, int rows, int splits, int stride) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int t = blockIdx.y;
    float acc = 0.f;
    for (int s = 0; s < splits; ++s) acc += parts[(size_t(t) * splits + s) * rows + row];
    dst[size_t(t) * stride + row] = acc;
}

template<int COLS, int WARPS, int SPLITS, bool ORDERED = false>
static void launch_zv(const u32 * packed, const activation * q, float * parts, float * y,
                      int rows, int k, int batch, int stride, cudaStream_t stream) {
    const int kg = k / 256;
    const int total_tiles = rows / 32;
    dim3 grid((total_tiles + WARPS - 1) / WARPS, (batch + COLS - 1) / COLS, SPLITS);
    zip_verify_k<COLS, WARPS, SPLITS, ORDERED><<<grid, WARPS * 32, 0, stream>>>(
        packed, q, y, parts, kg, total_tiles, batch, SPLITS > 1 ? rows : stride);
    if constexpr (SPLITS > 1) {
        reduce_splits<<<dim3((rows + 127) / 128, batch), 128, 0, stream>>>(parts, y, rows, SPLITS, stride);
    }
}

// One-time SM86 SMEM carveout boost (100 KiB SMEM lets 3-4 CTAs/SM run concurrently).
static void init_zip_verify() {
    static bool done = false;
    if (done) return;
    done = true;
    CU(cudaFuncSetAttribute(zip_verify_k<8,  4, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<16, 4, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<8,  4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<16, 4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<8,  2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<16, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<8,  4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<16, 4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<8,  4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<16, 4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<8,  2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaFuncSetAttribute(zip_verify_k<16, 2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}

} // namespace g04

#if GLIMMER_HIP
#include "zip_verify_rdna.cuh"
#include "panel_verify_rdna.cuh"
#endif

namespace g04 {
// Activations for zip_verify(): G32 int8, in the layout the active backend's kernel reads.
static void quantize_verify(const float * x, activation * q, int batch, int kg, cudaStream_t stream) {
#if GLIMMER_HIP
    zv_dispatch(batch, [&](auto cols) {
        constexpr int C = decltype(cols)::value;
        quantize_zv<C><<<batch * kg, 256, 0, stream>>>(x, reinterpret_cast<zv_acts<C> *>(q), batch, kg);
    });
#else
    quantize_zip<<<batch * kg, 256, 0, stream>>>(x, q, kg, batch);
#endif
}

// Scratch parts only needs 16 * 4 * 6656 * 4 B = 1.63 MiB (vs G03's 28.64 MiB!).
static void zip_verify(const u32 * packed, const activation * q, float * parts, float * y,
                       int rows, int k, int batch, int stride, cudaStream_t stream, bool ordered = false) {
#if GLIMMER_HIP
    // RDNA: per-row dot products, no fragment transpose (see zip_verify_rdna.cuh).
    GGML_UNUSED(ordered); // SM86 diagnostic
    zip_verify_rdna(packed, q, parts, y, rows, k, batch, stride, stream);
#else
    init_zip_verify();
    const bool use8 = batch <= 8;
    if (ordered) {
        if (use8) launch_zv<8, 4, 1, true>(packed, q, nullptr, y, rows, k, batch, stride, stream);
        else launch_zv<16, 4, 1, true>(packed, q, nullptr, y, rows, k, batch, stride, stream);
    } else if (rows <= 19968 && parts) {
        if (use8) launch_zv<8, 4, 4>(packed, q, parts, y, rows, k, batch, stride, stream);
        else if (rows >= 19968) launch_zv<16, 4, 1>(packed, q, nullptr, y, rows, k, batch, stride, stream);
        else launch_zv<16, 4, 4>(packed, q, parts, y, rows, k, batch, stride, stream);
    } else {
        if (use8) launch_zv<8, 4, 1>(packed, q, nullptr, y, rows, k, batch, stride, stream);
        else launch_zv<16, 4, 1>(packed, q, nullptr, y, rows, k, batch, stride, stream);
    }
#endif
}

} // namespace g04
