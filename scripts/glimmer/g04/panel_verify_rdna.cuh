#pragma once
// Verification GEMM (batch 1..47, G32 int8 activations) on weights that stay resident as an unpacked
// INT4 panel instead of MT12.
//
// MT12 exists to fit the model into 12 GiB. A 16 GiB card has room to keep most projections as plain
// nibbles (4.125 instead of ~3.62 bits per weight), which removes the entropy decode: more than half of
// the instructions of zip_verify_rdna_k. The nibbles, scales and offsets are the same, and so is the
// math: one lane = one row, dot products against wave-uniform activations (see zip_verify_rdna.cuh).
//
// The panel layout is the one zip_s8_gemm uses, so prefill reads the resident panel directly.

namespace g04 {

template<int COLS, int SPLITS>
__global__ void __launch_bounds__(128)
panel_verify_rdna_k(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
                    const zv_acts<COLS> * __restrict__ x, float * __restrict__ y, float * __restrict__ parts,
                    int kg, int total_row_tiles, int batch, int stride) {
    using chunk = zv_chunk<COLS>;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row_tile = blockIdx.x * 4 + warp;
    if (row_tile >= total_row_tiles) return;
    const int sp = SPLITS > 1 ? int(blockIdx.z) : 0;
    const int g_begin = (kg * sp) / SPLITS, g_end = (kg * (sp + 1)) / SPLITS;
    const int col0 = blockIdx.y * COLS, ncols = min(COLS, batch - col0);
    const int row = row_tile * 32 + lane;
    const u32 mask = 0x0f0f0f0fu;

    // [row/16][step = 64 K][16 rows][2 halves] uint4
    const uint4 * w_row = w_data + (size_t(row >> 4) * kg * 4 * 16 + (row & 15)) * 2;
    const half2 * m_row = w_meta + size_t(row_tile) * kg * 32 + lane;

    float sum[COLS] = {};
    for (int g = g_begin; g < g_end; ++g) {
        const zv_acts<COLS> * xg = x + size_t(blockIdx.y) * kg + g;
        uint4 w[8];
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) w[sb] = w_row[size_t(g) * 128 + (sb >> 1) * 32 + (sb & 1)];
        const float2 mo = __half22float2(m_row[size_t(g) * 32]);
        chunk next;
        next.load(xg, 0, 0);
        float partial[COLS] = {};
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const u32 q[4] = { w[sb].x, w[sb].y, w[sb].z, w[sb].w };
            u32 lo[4], hi[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) { lo[k] = q[k] & mask; hi[k] = (q[k] >> 4) & mask; }
#pragma unroll
            for (int n = 0; n < chunk::N; ++n) {
                zv_sched_barrier();
                zv_wait_smem();
                const chunk cur = next;
                if (n + 1 < chunk::N) next.load(xg, sb, (n + 1) * chunk::CH);
                else if (sb < 7) next.load(xg, sb + 1, 0);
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
        }
#pragma unroll
        for (int t = 0; t < COLS; ++t) {
            sum[t] = fmaf(fmaf(mo.y, *(const ZV_CONST float *) (&xg->o[t]), partial[t]), mo.x, sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
        if (t >= ncols) break;
        if constexpr (SPLITS > 1) parts[(size_t(col0 + t) * SPLITS + sp) * stride + row] = sum[t];
        else y[size_t(col0 + t) * stride + row] = sum[t];
    }
}

template<int COLS, int SPLITS>
static void launch_pv_rdna(const uint4 * w_data, const half2 * w_meta, const void * q, float * parts, float * y,
                           int rows, int k, int batch, int stride, cudaStream_t stream) {
    const int tiles = rows / 32;
    dim3 grid((tiles + 3) / 4, (batch + COLS - 1) / COLS, SPLITS);
    panel_verify_rdna_k<COLS, SPLITS><<<grid, 128, 0, stream>>>(w_data, w_meta, static_cast<const zv_acts<COLS> *>(q), y, parts,
        k / 256, tiles, batch, SPLITS > 1 ? rows : stride);
    if constexpr (SPLITS > 1) {
        reduce_splits<<<dim3((rows + 127) / 128, batch), 128, 0, stream>>>(parts, y, rows, SPLITS, stride);
    }
}

// q must come from quantize_verify() with the same batch.
static void panel_verify(const uint4 * w_data, const half2 * w_meta, const activation * q, float * parts, float * y,
                         int rows, int k, int batch, int stride, cudaStream_t stream) {
    zv_dispatch(batch, [&](auto cols) {
        constexpr int C = decltype(cols)::value;
        // Split counts measured on an RX 6800 XT with cold caches. parts holds batch * splits * rows floats
        // and shares the engine's 20 MiB panel buffer, which rules out 8 splits for wide batches of ffn rows.
        if (rows <= 6656 && parts) launch_pv_rdna<C, 8>(w_data, w_meta, q, parts, y, rows, k, batch, stride, stream);
        else if (rows <= 19968 && parts) launch_pv_rdna<C, (C > 16 ? 4 : 8)>(w_data, w_meta, q, parts, y, rows, k, batch, stride, stream);
        else launch_pv_rdna<C, 1>(w_data, w_meta, q, nullptr, y, rows, k, batch, stride, stream);
    });
}

} // namespace g04
