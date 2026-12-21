#pragma once
// RDNA (wave32, no matrix cores) prefill GEMM for the unpacked s8 panel.
//
// The SM86 kernel (zip_s8_gemm) is built around mma.sync.m16n8k32 fragments. Emulating those on RDNA
// costs ~8 cross-lane shuffles per 4 dot products, so on gfx1030 it reaches ~7 TOPS. This kernel
// computes the same thing with a classic register-tiled layout instead: every thread owns a TM x TN
// block of outputs and feeds v_dot4_i32_i8 straight from LDS, with no shuffles at all.
//
// Inputs are exactly those of zip_s8_gemm (same panel, meta, activation and stat layouts). The integer
// dot products are identical; the per-group float epilogue is refactored to save one operation per
// output, so results differ from the SM86 kernel only at rounding level.
//
//   panel  w_data : [row/16][step = 64 K][16 rows][2 chunks] uint4, chunk word c: low nibbles hold
//                   K = 32*chunk + 4c .. +3, high nibbles K = 32*chunk + 16 + 4c .. +3
//   acts   b_s8   : [group][unit of 32 K][batch][2 halves] uint4 (int8, natural K order)
//   LDS           : sA[kd][m] and sB[kd][n], four int8 each, kd = K/4 within the step

namespace g02e {

__device__ __forceinline__ int rdna_dot4(u32 a, u32 b, int c) {
#if GLIMMER_HIP
    return glimmer_dp4a(int(a), int(b), c);
#else
    return __dp4a(int(a), int(b), c);
#endif
}

// TM rows x TN cols per thread, 16 x 16 threads: BM = 16 * TM rows, BN = 16 * TN cols per block.
// Thread (tx, ty) owns rows m = tx + 16 * i (coalesced stores) and cols n = ty * TN + j.
template<int TM, int TN>
__global__ void __launch_bounds__(256)
zip_s8_gemm_rdna(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
                 const uint4 * __restrict__ b_s8, const float2 * __restrict__ b_stat,
                 float * __restrict__ y, int kg, int rows, int batch, int stride) {
    constexpr int BM = 16 * TM, BN = 16 * TN;
    constexpr int A_LD = (2 * BM + 255) / 256; // uint4 loads per thread per step
    constexpr int B_LD = (4 * BN + 255) / 256;
    static_assert(TN % 4 == 0, "B columns are read as uint4");

    __shared__ __align__(16) u32 sA[2][16][BM]; // nibbles expanded to bytes once, on the way into LDS
    __shared__ __align__(16) u32 sB[2][16][BN];

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.x * BM, col0 = blockIdx.y * BN;
    const int total = kg * 4;
    const u32 mask = 0x0f0f0f0fu;

    uint4 ra[A_LD], rb[B_LD];
    auto gload = [&](int step) {
#pragma unroll
        for (int i = 0; i < A_LD; ++i) {
            const int idx = tid + i * 256;
            if (idx < 2 * BM) {
                const int r = row0 + (idx >> 1), ch = idx & 1;
                ra[i] = w_data[((size_t(r >> 4) * total + step) * 16 + (r & 15)) * 2 + ch];
            }
        }
        const int g = step >> 2, s4 = step & 3;
#pragma unroll
        for (int i = 0; i < B_LD; ++i) {
            const int idx = tid + i * 256;
            if (idx < 4 * BN) {
                const int q = idx / BN, n = idx % BN;
                const int u = 2 * s4 + (q >> 1), half = q & 1;
                const int col = min(batch - 1, col0 + n);
                rb[i] = b_s8[((size_t(g) * 8 + u) * batch + col) * 2 + half];
            }
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int i = 0; i < A_LD; ++i) {
            const int idx = tid + i * 256;
            if (idx < 2 * BM) {
                const int m = idx >> 1, kd = (idx & 1) * 8;
                const u32 v[4] = { ra[i].x, ra[i].y, ra[i].z, ra[i].w };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sA[buf][kd + c][m] = v[c] & mask;
                    sA[buf][kd + 4 + c][m] = (v[c] >> 4) & mask;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < B_LD; ++i) {
            const int idx = tid + i * 256;
            if (idx < 4 * BN) {
                const int q = idx / BN, n = idx % BN, kd = (q >> 1) * 8 + (q & 1) * 4;
                sB[buf][kd + 0][n] = rb[i].x;
                sB[buf][kd + 1][n] = rb[i].y;
                sB[buf][kd + 2][n] = rb[i].z;
                sB[buf][kd + 3][n] = rb[i].w;
            }
        }
    };

    float sum[TM][TN] = {};
    int acc[TM][TN] = {};

    gload(0);
    sstore(0);
    __syncthreads();
    for (int step = 0; step < total; ++step) {
        const int buf = step & 1;
        if (step + 1 < total) gload(step + 1);
#pragma unroll
        for (int kd = 0; kd < 16; ++kd) {
            u32 a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = sA[buf][kd][tx + 16 * i];
#pragma unroll
            for (int j = 0; j < TN; j += 4) {
                const uint4 v = *reinterpret_cast<const uint4 *>(&sB[buf][kd][ty * TN + j]);
                b[j] = v.x; b[j + 1] = v.y; b[j + 2] = v.z; b[j + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = rdna_dot4(a[i], b[j], acc[i][j]);
            }
        }
        if ((step & 3) == 3) {
            const int g = step >> 2;
            float2 st[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) st[j] = b_stat[size_t(g) * batch + min(batch - 1, col0 + ty * TN + j)];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int r = row0 + tx + 16 * i;
                const float2 m = __half22float2(w_meta[size_t(r >> 5) * kg * 32 + g * 32 + (r & 31)]);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    sum[i][j] = fmaf(m.x, fmaf(st[j].x, float(acc[i][j]), m.y * st[j].y), sum[i][j]);
                    acc[i][j] = 0;
                }
            }
        }
        if (step + 1 < total) {
            sstore(buf ^ 1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = col0 + ty * TN + j;
        if (n >= batch) continue;
#pragma unroll
        for (int i = 0; i < TM; ++i) y[size_t(n) * stride + row0 + tx + 16 * i] = sum[i][j];
    }
}

// Returns false when the shape needs the generic kernel.
static bool zip_s8_mm_rdna(const uint4 * w_data, const half2 * w_meta, const uint4 * b_s8, const float2 * b_stat,
                           float * y, int k, int rows, int batch, int stride, cudaStream_t stream) {
    const int kg = k / 256;
    if (rows % 128 == 0) {
        zip_s8_gemm_rdna<8, 8><<<dim3(rows / 128, (batch + 127) / 128), 256, 0, stream>>>(w_data, w_meta, b_s8, b_stat, y, kg, rows, batch, stride);
        return true;
    }
    if (rows % 64 == 0) {
        zip_s8_gemm_rdna<4, 8><<<dim3(rows / 64, (batch + 127) / 128), 256, 0, stream>>>(w_data, w_meta, b_s8, b_stat, y, kg, rows, batch, stride);
        return true;
    }
    return false;
}

} // namespace g02e
