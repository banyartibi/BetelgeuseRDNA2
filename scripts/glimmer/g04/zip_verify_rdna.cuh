#pragma once
// RDNA (wave32, no matrix cores) variant of ZipVerify.
//
// The MT12 decode is unchanged: lane L of a warp decodes row L of a 32-row x 256-K tile. The SM86
// kernel then transposes the decoded nibbles through shared memory + ldmatrix into mma.sync
// fragments; on RDNA that transpose and the fragment emulation cost far more than the math. Here
// each lane simply keeps its own row and takes dot products against the activations, which are the
// same for the whole warp (wave-uniform loads, no shuffles):
//
//   dot(row L, token t, sub-block sb) = sum_k dp4a(lo(q[k]), act[t][sb].q[k]) + dp4a(hi(q[k]), act[t][sb].q[4 + k])
//
// The integer dot products are identical to zip_verify_k; the float epilogue sums the same terms in a
// slightly different order (rounding-level differences only).

// Activations are stored token-contiguous per (column block, group), so a whole tile
// reads through one base pointer with immediate offsets. With the [token][group][sub-block] layout
// of g02e::activation the 16 row pointers overflow the SGPR file and every load gets serialized.

// The offset term sum_sb(mo.y * ds.y) is mo.y times a wave-uniform value, so the quantizer sums ds.y per
// group once instead of every row doing it per sub-block.

namespace g04 {
using namespace g02e;
using namespace g03;

template<int COLS>
struct zv_acts { // one (column block, 256-K group)
    struct {
        int q[COLS][8];
        float d[COLS]; // FP16-rounded scale, as in g02e::activation
    } sb[8];
    float o[COLS];     // sum over sb of the FP16-rounded d * sum(q)
};

// Keep the scheduler from hoisting later scalar loads (that is what overflowed the SGPR file).
__device__ __forceinline__ void zv_sched_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}
// Wait for the outstanding scalar loads before issuing the next chunk: SMEM returns out of order, so
// the compiler could otherwise only wait for both chunks at once.
__device__ __forceinline__ void zv_wait_smem() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX10__)
    __builtin_amdgcn_s_waitcnt(0xC07F); // lgkmcnt(0)
#endif
}

static int zv_cols(int batch) {
    return batch == 1 ? 1 : batch <= 4 ? 4 : batch <= 8 ? 8 : batch <= 16 ? 16 : batch <= 24 ? 24 : batch <= 32 ? 16 : 24;
}

// Same arithmetic as g02e::quantize, different destination layout. One block = one (token, group).
template<int COLS>
__global__ void __launch_bounds__(256) quantize_zv(const float * __restrict__ x, zv_acts<COLS> * __restrict__ out, int batch, int kg) {
    __shared__ float so[8];
    const int id = blockIdx.x, tid = threadIdx.x, lane = tid & 31, sb = tid >> 5;
    if (id >= batch * kg) return;
    const int t = id / kg, g = id % kg;
    const float v = x[size_t(id) * 256 + tid];
    float vmax = fabsf(v);
    for (int s = 16; s; s >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, s));
    const float d = vmax / 127.f;
    const int q = vmax == 0 ? 0 : (int) roundf(v / d);
    zv_acts<COLS> & o = out[size_t(t / COLS) * kg + g];
    reinterpret_cast<int8_t *>(o.sb[sb].q[t % COLS])[lane] = q;
    const int sum = __reduce_add_sync(~0u, q);
    if (lane == 0) {
        const float2 ds = __half22float2(__floats2half2_rn(d, d * sum));
        o.sb[sb].d[t % COLS] = ds.x;
        so[sb] = ds.y;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0;
        for (int i = 0; i < 8; ++i) acc += so[i];
        o.o[t % COLS] = acc;
    }
}

// The activations are read-only while the kernel runs, so read them through the constant address
// space: uniform addresses then always become s_load, whatever barriers are around.
#if GLIMMER_HIP
#define ZV_CONST __attribute__((address_space(4)))
#else
#define ZV_CONST
#endif
typedef int zv_int8 __attribute__((ext_vector_type(8), aligned(4)));
typedef int zv_int16 __attribute__((ext_vector_type(16), aligned(4)));
typedef float zv_float4 __attribute__((ext_vector_type(4), aligned(4)));

template<int COLS>
struct zv_chunk { // CH tokens of one sub-block
    static constexpr int CH = 4, N = COLS / 4;
    zv_int16 q01, q23;
    zv_float4 ds;
    __device__ __forceinline__ void load(const zv_acts<COLS> * x, int sb, int t0) {
        const ZV_CONST int * q = (const ZV_CONST int *) (&x->sb[sb].q[t0][0]);
        q01 = *(const ZV_CONST zv_int16 *) q;
        q23 = *(const ZV_CONST zv_int16 *) (q + 16);
        ds = *(const ZV_CONST zv_float4 *) (const ZV_CONST float *) (&x->sb[sb].d[t0]);
    }
    __device__ __forceinline__ int q(int i, int k) const { return i < 2 ? q01[i * 8 + k] : q23[(i - 2) * 8 + k]; }
    __device__ __forceinline__ float d(int i) const { return ds[i]; }
};
template<>
struct zv_chunk<1> {
    static constexpr int CH = 1, N = 1;
    zv_int8 q0;
    float ds;
    __device__ __forceinline__ void load(const zv_acts<1> * x, int sb, int) {
        q0 = *(const ZV_CONST zv_int8 *) (const ZV_CONST int *) (&x->sb[sb].q[0][0]);
        ds = *(const ZV_CONST float *) (&x->sb[sb].d[0]);
    }
    __device__ __forceinline__ int q(int, int k) const { return q0[k]; }
    __device__ __forceinline__ float d(int) const { return ds; }
};

template<int COLS, int WARPS = 4, int SPLITS = 1>
__global__ void __launch_bounds__(WARPS * 32)
zip_verify_rdna_k(const u32 * __restrict__ packed, const zv_acts<COLS> * __restrict__ x,
                  float * __restrict__ y, float * __restrict__ parts,
                  int kg, int total_row_tiles, int batch, int stride) {
    __shared__ __align__(16) u32 lut[MT::slots];
    __shared__ __align__(16) u32 scratch[WARPS][MT::scr_words];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row_tile = blockIdx.x * WARPS + warp;
    const int col0 = blockIdx.y * COLS;
    const int sp = SPLITS > 1 ? int(blockIdx.z) : 0;
    const int g_begin = SPLITS > 1 ? (kg * sp) / SPLITS : 0;
    const int g_end = SPLITS > 1 ? (kg * (sp + 1)) / SPLITS : kg;
    const int ncols = min(COLS, batch - col0); // wave-uniform
    const u32 mask = 0x0f0f0f0fu;

    const u32 cached = row_tile < total_row_tiles && g_begin + lane < g_end ? packed[row_tile * kg + g_begin + lane] : 0;
    for (int j = tid * 4; j < MT::slots; j += WARPS * 128) cp_async_16(lut + j, mt_wide + j);
    GLIMMER_CP_ASYNC_WAIT_ALL();
    __syncthreads();

    if (row_tile >= total_row_tiles || g_begin >= g_end) return;
    float sum[COLS] = {};

    auto head = [&](int group) {
        const u32 entry = g_end - g_begin <= 32 ? __shfl_sync(~0u, cached, group - g_begin) : packed[row_tile * kg + group];
        return packed[(entry & 0x7fffffff) + lane];
    };
    u32 initial = head(g_begin);
    for (int g = g_begin; g < g_end; ++g) {
        u32 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        u32 m255 = 0;
        half2 meta{};
        u32 sw[8];

        const u32 entry = g_end - g_begin <= 32 ? __shfl_sync(~0u, cached, g - g_begin) : packed[row_tile * kg + g];
        const bool compact = entry >> 31;
        const u32 * tile = packed + (entry & 0x7fffffff);
        const u32 * sgn_ptr = tile + (compact ? MT::hdr_c : MT::hdr_f);
        const u32 * payload = sgn_ptr + 256;
        int skip = (uintptr_t(payload) / 4) & 3;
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
        const u32 * data = scratch[warp] + skip;
        for (int j = lane * 4 + 384; j < words + skip; j += 128) {
            glimmer_cp_async_16_zfill(&scratch[warp][j], payload - skip + j, min(16, (words + skip - j) * 4));
        }
        p0 = start; p1 = -start - split; p2 = start + split; p3 = -end;
#pragma unroll
        for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];
        GLIMMER_CP_ASYNC_WAIT_ALL();
        __syncwarp();

        const float2 mo = __half22float2(meta); // this lane's row: x = scale, y = offset
        const u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;

        float partial[COLS] = {};
        u32 qp[4][4] = {};

        const zv_acts<COLS> * xg = x + size_t(blockIdx.y) * kg + g;
        using chunk = zv_chunk<COLS>;
        chunk next; // double-buffered activations, always one chunk ahead of the math
        zv_sched_barrier();
        next.load(xg, 0, 0);
        zv_sched_barrier();
        // Flush order: sub-blocks 0 2 4 6 (first half), then 1 3 5 7.
        auto flush_sb = [&](int s, int sb) {
            u32 lo[4], hi[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) { lo[k] = qp[s][k] & mask; hi[k] = (qp[s][k] >> 4) & mask; }
#pragma unroll
            for (int n = 0; n < chunk::N; ++n) {
                zv_sched_barrier();
                zv_wait_smem();
                const chunk cur = next;
                if (n + 1 < chunk::N) next.load(xg, sb, (n + 1) * chunk::CH);
                else if (sb != 7) next.load(xg, sb == 6 ? 1 : sb + 2, 0);
                zv_sched_barrier();
#pragma unroll
                for (int i = 0; i < chunk::CH; ++i) {
                    int d = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) d = glimmer_dp4a(int(lo[k]), cur.q(i, k), d);
#pragma unroll
                    for (int k = 0; k < 4; ++k) d = glimmer_dp4a(int(hi[k]), cur.q(i, 4 + k), d);
                    float & acc = partial[n * chunk::CH + i];
                    acc = fmaf(cur.d(i), float(d), acc);
                }
            }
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
                    for (int s = 0; s < 4; ++s) flush_sb(s, 2 * s);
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
            flush_sb(s, sb1);
        }
#pragma unroll
        for (int t = 0; t < COLS; ++t) sum[t] = fmaf(fmaf(mo.y, *(const ZV_CONST float *) (&xg->o[t]), partial[t]), mo.x, sum[t]);
    }

    const int row = row_tile * 32 + lane;
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
        if (t >= ncols) break;
        if constexpr (SPLITS > 1) parts[(size_t(col0 + t) * SPLITS + sp) * stride + row] = sum[t];
        else y[size_t(col0 + t) * stride + row] = sum[t];
    }
}

template<int COLS, int WARPS, int SPLITS>
static void launch_zv_rdna(const u32 * packed, const void * q, float * parts, float * y,
                           int rows, int k, int batch, int stride, cudaStream_t stream) {
    const int kg = k / 256;
    const int total_tiles = rows / 32;
    dim3 grid((total_tiles + WARPS - 1) / WARPS, (batch + COLS - 1) / COLS, SPLITS);
    zip_verify_rdna_k<COLS, WARPS, SPLITS><<<grid, WARPS * 32, 0, stream>>>(
        packed, static_cast<const zv_acts<COLS> *>(q), y, parts, kg, total_tiles, batch, SPLITS > 1 ? rows : stride);
    if constexpr (SPLITS > 1) {
        reduce_splits<<<dim3((rows + 127) / 128, batch), 128, 0, stream>>>(parts, y, rows, SPLITS, stride);
    }
}

template<typename F>
static void zv_dispatch(int batch, F && f) {
    switch (zv_cols(batch)) {
        case 1:  f(std::integral_constant<int, 1>{});  break;
        case 4:  f(std::integral_constant<int, 4>{});  break;
        case 8:  f(std::integral_constant<int, 8>{});  break;
        case 16: f(std::integral_constant<int, 16>{}); break;
        default: f(std::integral_constant<int, 24>{}); break;
    }
}

// q must come from quantize_verify() with the same batch.
static void zip_verify_rdna(const u32 * packed, const void * q, float * parts, float * y,
                            int rows, int k, int batch, int stride, cudaStream_t stream) {
    zv_dispatch(batch, [&](auto cols) {
        constexpr int C = decltype(cols)::value;
        // 8 warps share one 16 KiB LUT, which doubles the waves that fit in LDS. The split counts are
        // measured on an RX 6800 XT; 24 columns stay at 4 splits to fit the engine's scratch panel.
        constexpr int S = C == 1 || C > 16 ? 4 : 8;
        if (rows <= 19968 && parts) launch_zv_rdna<C, 8, S>(packed, q, parts, y, rows, k, batch, stride, stream);
        else launch_zv_rdna<C, 8, 1>(packed, q, nullptr, y, rows, k, batch, stride, stream);
    });
}

} // namespace g04
