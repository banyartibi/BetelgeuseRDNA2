#pragma once
#include "mt_codec.cuh"

namespace g02e {
// ZipGEMM-style SM86 Tensor-Core prefill kernel (m16n8k32.s8.s8, cp.async four-stage SMEM, ldmatrix.x4, zero-IMAD).
// Preserves exact original FQ4_G256 weight codes, FP16 scales and FP16 fractional offsets.
// Quantizes activations with group size 256 (matching G02-D fast prefill; G32 exact path kept separate).

__global__ void quantize_s8_g256(const float * __restrict__ src, uint4 * __restrict__ b_s8, float2 * __restrict__ b_stat, int batch, int kg) {
    int id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (id >= batch * kg) return;
    int g = id % kg, col = id / kg;
    const float4 * inp = reinterpret_cast<const float4 *>(src) + id * 64;
    float4 a = inp[lane * 2], b = inp[lane * 2 + 1];
    float vmax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&a)[i]));
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&b)[i]));
    }
    for (int i = 16; i; i >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, i));
    float inv = vmax > 0.f ? 127.f / vmax : 0.f;
    u32 lo = 0, hi = 0; int acc = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0 = __float2int_rn(reinterpret_cast<float *>(&a)[i] * inv);
        int q1 = __float2int_rn(reinterpret_cast<float *>(&b)[i] * inv);
        acc += q0 + q1;
        lo |= (q0 & 255u) << (8 * i);
        hi |= (q1 & 255u) << (8 * i);
    }
    int sum = __reduce_add_sync(~0u, acc);
    u32 lo1 = __shfl_down_sync(~0u, lo, 1), hi1 = __shfl_down_sync(~0u, hi, 1);
    if ((lane & 1) == 0) {
        int c16 = lane >> 1;
        size_t idx = ((size_t(g) * 8 + (c16 >> 1)) * batch + col) * 2 + (c16 & 1);
        b_s8[idx] = make_uint4(lo, hi, lo1, hi1);
    }
    if (lane == 0) {
        float dx = vmax / 127.f;
        b_stat[size_t(g) * batch + col] = make_float2(dx, dx * float(sum));
    }
}

// SM86: inline PTX; HIP/RDNA: bit-exact emulation (see glimmer_gpu_compat.cuh).
__device__ __forceinline__ void ldmatrix_x4(u32 & r0, u32 & r1, u32 & r2, u32 & r3, const void * p) {
    glimmer_ldmatrix_x4(r0, r1, r2, r3, p);
}
__device__ __forceinline__ void cp_async_16(void * s, const void * g) {
    glimmer_cp_async_16(s, g);
}
__device__ __forceinline__ void mma_s8(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    glimmer_mma_s8(d, a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ int swz(int r, int c) { return c ^ ((r >> 2) & 1); }

template<int BM, int BN, int WMW, int WNW, int STAGES>
__global__ void __launch_bounds__(WMW * WNW * 32)
zip_s8_gemm(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
            const uint4 * __restrict__ b_s8, const float2 * __restrict__ b_stat,
            float * __restrict__ y, int kg, int rows, int batch, int stride) {
    static_assert(STAGES == 4);
    constexpr int NT_TH = WMW * WNW * 32;
    constexpr int WM = BM / WMW, WN = BN / WNW;
    constexpr int MT = WM / 16, NT = WN / 8;
    constexpr int NW_LOAD = (BM * 2 + NT_TH - 1) / NT_TH;
    constexpr int NB_LOAD = (BN * 4 + NT_TH - 1) / NT_TH;

    __shared__ uint4 sW[STAGES][BM][2];
    __shared__ uint4 sB[STAGES][2][BN][2];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = warp / WNW, wx = warp % WNW;
    const int row0 = blockIdx.x * BM, col0 = blockIdx.y * BN;
    const int r16_base = row0 >> 4;
    const int ar = lane >> 2, sub = lane & 3;
    const int total_sb = kg * 4;
    const u32 mask = 0x0f0f0f0fu;

    const uint4 * w_src[NW_LOAD]; uint4 * w_dst_base[NW_LOAD];
#pragma unroll
    for (int k = 0; k < NW_LOAD; ++k) {
        int i = tid + k * NT_TH, c = i & 1, r = i >> 1;
        w_src[k] = w_data + (size_t(r16_base + (r >> 4)) * total_sb * 16 + (r & 15)) * 2 + c;
        w_dst_base[k] = &sW[0][r][swz(r, c)];
    }
    const uint4 * b_src[NB_LOAD]; uint4 * b_dst_base[NB_LOAD];
#pragma unroll
    for (int k = 0; k < NB_LOAD; ++k) {
        int i = tid + k * NT_TH, c = i & 1, half = i / (2 * BN), n = (i >> 1) % BN;
        int col = min(batch - 1, col0 + n);
        b_src[k] = b_s8 + (size_t(half) * batch + col) * 2 + c;
        b_dst_base[k] = &sB[0][half][n][swz(n, c)];
    }
    const size_t b_step_stride = size_t(4) * batch;
    constexpr size_t w_stage_elems = BM * 2;
    constexpr size_t b_stage_elems = 2 * BN * 2;

    int a_smem_off[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = wy * WM + mt * 16 + (lane & 15);
        a_smem_off[mt] = r * 2 + swz(r, (lane >> 4) & 1);
    }
    int b_smem_off[NT / 2];
#pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
        int n = wx * WN + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
        b_smem_off[nt >> 1] = n * 2 + swz(n, (lane >> 3) & 1);
    }
    const half2 * meta_ptr[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = row0 + wy * WM + mt * 16;
        meta_ptr[mt] = w_meta + (r / 32) * kg * 32 + (r & 31) + ar;
    }
    static_assert(NT_TH >= BN);
    __shared__ float2 stat_s[2][BN];
    auto issue = [&](int step, bool active = true) {
        int st = step % STAGES;
        if ((step & 3) == 0 && active && tid < BN) {
            const float2 * src = b_stat + (step / 4) * batch + min(batch - 1, col0 + tid);
            glimmer_cp_async_8(&stat_s[(step / 4) & 1][tid], src);
        }
#pragma unroll
        for (int k = 0; k < NW_LOAD; ++k) {
            if (active && tid + k * NT_TH < BM * 2) { cp_async_16(w_dst_base[k] + st * w_stage_elems, w_src[k]); w_src[k] += 32; }
        }
#pragma unroll
        for (int k = 0; k < NB_LOAD; ++k) {
            if (active && tid + k * NT_TH < BN * 4) { cp_async_16(b_dst_base[k] + st * b_stage_elems, b_src[k]); b_src[k] += b_step_stride; }
        }
        GLIMMER_CP_ASYNC_COMMIT();
    };

    float sum[MT][NT][4] = {};
    int d[MT][NT][4] = {};

#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) issue(i);
    for (int g = 0; g < kg; ++g) {
        float2 m0[MT], m1[MT];
        float mo0[MT], mo1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            m0[mt] = __half22float2(meta_ptr[mt][0]);
            m1[mt] = __half22float2(meta_ptr[mt][8]);
            mo0[mt] = m0[mt].x * m0[mt].y;
            mo1[mt] = m1[mt].x * m1[mt].y;
            meta_ptr[mt] += 32;
        }
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int step = g * 4 + sb;
            int st = step % STAGES;
            int pf = step + STAGES - 1;
            // Commit empty groups on the last iteration to drain the pipeline.
            GLIMMER_CP_ASYNC_WAIT(STAGES - 2);
            __syncthreads();
            issue(pf, pf < total_sb);
            const uint4 * swp = &sW[st][0][0];
            const uint4 * sbp0 = &sB[st][0][0][0];
            const uint4 * sbp1 = &sB[st][1][0][0];
            u32 alo[MT][4], ahi[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                u32 w0, w1, w2, w3;
                ldmatrix_x4(w0, w1, w2, w3, swp + a_smem_off[mt]);
                alo[mt][0] = w0 & mask; alo[mt][1] = w1 & mask; alo[mt][2] = (w0 >> 4) & mask; alo[mt][3] = (w1 >> 4) & mask;
                ahi[mt][0] = w2 & mask; ahi[mt][1] = w3 & mask; ahi[mt][2] = (w2 >> 4) & mask; ahi[mt][3] = (w3 >> 4) & mask;
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
                u32 b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, sbp0 + b_smem_off[nt >> 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_s8(d[mt][nt + 0], alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3], b0, b1);
                    mma_s8(d[mt][nt + 1], alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3], b2, b3);
                }
                ldmatrix_x4(b0, b1, b2, b3, sbp1 + b_smem_off[nt >> 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_s8(d[mt][nt + 0], ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b0, b1);
                    mma_s8(d[mt][nt + 1], ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b2, b3);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int n = wx * WN + nt * 8 + 2 * sub;
            float2 a0 = stat_s[g & 1][n], a1 = stat_s[g & 1][n + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                sum[mt][nt][0] += fmaf(m0[mt].x * a0.x, float(d[mt][nt][0]), mo0[mt] * a0.y);
                sum[mt][nt][1] += fmaf(m0[mt].x * a1.x, float(d[mt][nt][1]), mo0[mt] * a1.y);
                sum[mt][nt][2] += fmaf(m1[mt].x * a0.x, float(d[mt][nt][2]), mo1[mt] * a0.y);
                sum[mt][nt][3] += fmaf(m1[mt].x * a1.x, float(d[mt][nt][3]), mo1[mt] * a1.y);
                d[mt][nt][0] = d[mt][nt][1] = d[mt][nt][2] = d[mt][nt][3] = 0;
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = row0 + wy * WM + mt * 16 + ar;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int j0 = col0 + wx * WN + nt * 8 + 2 * sub, j1 = j0 + 1;
            if (j0 < batch) { y[size_t(j0) * stride + r0] = sum[mt][nt][0]; y[size_t(j0) * stride + r0 + 8] = sum[mt][nt][2]; }
            if (j1 < batch) { y[size_t(j1) * stride + r0] = sum[mt][nt][1]; y[size_t(j1) * stride + r0 + 8] = sum[mt][nt][3]; }
        }
    }
}

} // namespace g02e

#if GLIMMER_HIP
#include "zip_s8_rdna.cuh"
#endif

namespace g02e {
static void zip_s8_mm(const uint4 * w_data, const half2 * w_meta, const uint4 * b_s8, const float2 * b_stat,
                      float * y, int k, int rows, int batch, int stride, cudaStream_t stream) {
#if GLIMMER_HIP
    // RDNA: register-tiled v_dot4 GEMM instead of the emulated Tensor-Core fragments.
    if (zip_s8_mm_rdna(w_data, w_meta, b_s8, b_stat, y, k, rows, batch, stride, stream)) return;
#endif
    int kg = k / 256;
    if (rows % 128 == 0) {
        zip_s8_gemm<128, 64, 4, 2, 4><<<dim3(rows / 128, (batch + 63) / 64), 256, 0, stream>>>(w_data, w_meta, b_s8, b_stat, y, kg, rows, batch, stride);
    } else {
        zip_s8_gemm<64, 64, 2, 2, 4><<<dim3(rows / 64, (batch + 63) / 64), 128, 0, stream>>>(w_data, w_meta, b_s8, b_stat, y, kg, rows, batch, stride);
    }
}
}
