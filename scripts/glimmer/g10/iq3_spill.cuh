#pragma once
#include "iq3_tables.cuh"
#include "../glimmer_gpu_compat.cuh"
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <vector>
#include "ggml-cuda/custom-dispatch.h"

#ifndef CU
#define CU(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#endif

namespace g10 {

constexpr uint32_t IQ3_MAGIC = 0x47313049; // 'G10I'
constexpr int iq3_block_bytes = 98;
constexpr int iq3_sgmax = 624; // 19968/32

struct iq3_projection {
    int k = 0;
    int rows = 0;
    ggml_cuda_custom_dispatch dispatch;
};

__global__ void iq3_quantize_act(const float * __restrict__ x, int8_t * __restrict__ act,
                                 float * __restrict__ scale, int8_t * __restrict__ act_ts,
                                 float * __restrict__ scale_ts, int K, int tok_stride, int sgmax) {
    const int tok = blockIdx.x, sg = blockIdx.y, lane = threadIdx.x;
    float v = x[size_t(tok) * K + sg * 32 + lane];
    float vmax = fabsf(v);
    for (int s = 16; s; s >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, s));
    const float sc = vmax == 0.f ? 0.f : vmax / 127.f;
    int q = 0;
    if (sc > 0.f) {
        q = (int) lrintf(v / sc);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
    }
    act[(size_t(sg) * tok_stride + tok) * 32 + lane] = (int8_t) q;
    act_ts[(size_t(tok) * sgmax + sg) * 32 + lane] = (int8_t) q;
    if (lane == 0) {
        scale[size_t(sg) * tok_stride + tok] = sc;
        scale_ts[size_t(tok) * sgmax + sg] = sc;
    }
}

// Signed packed quad via SWAR: per-byte sign mask from sign bits (base..base+3) of sbyte.
__device__ __forceinline__ uint32_t iq3_signed_quad(uint32_t grid_u32, uint8_t sbyte, int base) {
    uint32_t e = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) e |= uint32_t((sbyte >> (base + j)) & 1) << (8 * j);
    const uint32_t mask = __vcmpne4((int) e, 0);
    return __vsub4((int) (grid_u32 ^ mask), (int) mask);
}

template<int NT>
__global__ void __launch_bounds__(128)
iq3_mm_kernel(const uint8_t * __restrict__ wts, const int8_t * __restrict__ act,
              const float * __restrict__ act_scale, float * __restrict__ y,
              int rows, int K, int batch, int tok0, int tok_stride) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = iq3_grid[i];
    for (int i = threadIdx.x; i < 128; i += 128) s_ksigns[i] = iq3_ksigns[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int nb = K / 256;
    const int tok_base = tok0 + blockIdx.y * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    const uint8_t * rowptr = wts + size_t(row) * nb * iq3_block_bytes;
    const int nsg = K / 32;
    for (int sg = lane; sg < nsg; sg += 32) {
        const int blk = sg >> 3, sgb = sg & 7;
        const uint8_t * b = rowptr + size_t(blk) * iq3_block_bytes;
        const float d = __half2float(__ushort_as_half(uint16_t(b[0] | (b[1] << 8))));
        const uint32_t aux = uint32_t(b[66 + 4 * sgb]) | (uint32_t(b[67 + 4 * sgb]) << 8) |
                             (uint32_t(b[68 + 4 * sgb]) << 16) | (uint32_t(b[69 + 4 * sgb]) << 24);
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        int dot[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) dot[t] = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sbyte = s_ksigns[(aux >> (7 * l)) & 127];
            const uint32_t g1 = s_grid[b[2 + sgb * 8 + 2 * l]];
            const uint32_t g2 = s_grid[b[2 + sgb * 8 + 2 * l + 1]];
            const uint32_t q0 = iq3_signed_quad(g1, sbyte, 0);
            const uint32_t q1 = iq3_signed_quad(g2, sbyte, 4);
            const int aoff = l * 8;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int tok = min(tok_base + t, batch - 1);
                const int8_t * a = act + (size_t(tok) * tok_stride + sg) * 32 + aoff;
                dot[t] = __dp4a((int) q0, (int) reinterpret_cast<const uint32_t *>(a)[0], dot[t]);
                dot[t] = __dp4a((int) q1, (int) reinterpret_cast<const uint32_t *>(a + 4)[0], dot[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = min(tok_base + t, batch - 1);
            acc[t] = fmaf((float) dot[t], db * act_scale[size_t(tok) * tok_stride + sg], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int s = 16; s; s >>= 1) v += __shfl_down_sync(~0u, v, s);
        const int tok = tok_base + t;
        if (lane == 0 && tok < batch) y[size_t(tok) * rows + row] = v;
    }
}

// Batched kernel: warp per row, lane%16 = token in chunk, lane/16 = K half. Weights broadcast, act coalesced.
__global__ void __launch_bounds__(128)
iq3_mm_batched(const uint8_t * __restrict__ wts, const int8_t * __restrict__ act,
               const float * __restrict__ act_scale, float * __restrict__ y,
               int rows, int K, int batch, int tok_stride) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = iq3_grid[i];
    for (int i = threadIdx.x; i < 128; i += 128) s_ksigns[i] = iq3_ksigns[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int tok_in_chunk = lane & 15;
    const int half = lane >> 4;
    const int tok = min(blockIdx.y * 16 + tok_in_chunk, batch - 1);
    const int nb = K / 256;
    const int nsg = K / 32;
    const int half_nsg = nsg / 2;
    float acc = 0.f;
    const uint8_t * rowptr = wts + size_t(row) * nb * iq3_block_bytes;
    const int8_t * act_tok = act + size_t(tok) * 32; // sg stride applied below via tok_stride*32
    for (int i = 0; i < half_nsg; ++i) {
        const int sg = half * half_nsg + i;
        const int blk = sg >> 3, sgb = sg & 7;
        const uint8_t * b = rowptr + size_t(blk) * iq3_block_bytes;
        const float d = __half2float(__ushort_as_half(uint16_t(b[0] | (b[1] << 8))));
        const uint32_t aux = uint32_t(b[66 + 4 * sgb]) | (uint32_t(b[67 + 4 * sgb]) << 8) |
                             (uint32_t(b[68 + 4 * sgb]) << 16) | (uint32_t(b[69 + 4 * sgb]) << 24);
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        const float scale = db * act_scale[size_t(sg) * tok_stride + tok];
        int dot = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sbyte = s_ksigns[(aux >> (7 * l)) & 127];
            const uint32_t q0 = iq3_signed_quad(s_grid[b[2 + sgb * 8 + 2 * l]], sbyte, 0);
            const uint32_t q1 = iq3_signed_quad(s_grid[b[2 + sgb * 8 + 2 * l + 1]], sbyte, 4);
            const int8_t * a = act_tok + size_t(sg) * tok_stride * 32 + l * 8;
            dot = __dp4a((int) q0, (int) reinterpret_cast<const uint32_t *>(a)[0], dot);
            dot = __dp4a((int) q1, (int) reinterpret_cast<const uint32_t *>(a + 4)[0], dot);
        }
        acc = fmaf((float) dot, scale, acc);
    }
    acc += __shfl_xor_sync(~0u, acc, 16);
    if (half == 0) {
        const int tok_out = blockIdx.y * 16 + tok_in_chunk;
        if (tok_out < batch) y[size_t(tok_out) * rows + row] = acc;
    }
}

// Unpack raw IQ3 blocks into signed int8 panel [rows][K] + fp16 scales [rows][K/32] (db per supergroup).
__global__ void __launch_bounds__(128)
iq3_unpack_panel(const uint8_t * __restrict__ wts, int8_t * __restrict__ panel,
                 __half * __restrict__ pscale, int rows, int K) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = iq3_grid[i];
    for (int i = threadIdx.x; i < 128; i += 128) s_ksigns[i] = iq3_ksigns[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int nb = K / 256;
    const int nsg = K / 32;
    const uint8_t * rowptr = wts + size_t(row) * nb * iq3_block_bytes;
    int8_t * prow = panel + size_t(row) * K;
    for (int sg = lane; sg < nsg; sg += 32) {
        const int blk = sg >> 3, sgb = sg & 7;
        const uint8_t * b = rowptr + size_t(blk) * iq3_block_bytes;
        const float d = __half2float(__ushort_as_half(uint16_t(b[0] | (b[1] << 8))));
        const uint32_t aux = uint32_t(b[66 + 4 * sgb]) | (uint32_t(b[67 + 4 * sgb]) << 8) |
                             (uint32_t(b[68 + 4 * sgb]) << 16) | (uint32_t(b[69 + 4 * sgb]) << 24);
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        pscale[size_t(row) * nsg + sg] = __float2half(db);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sbyte = s_ksigns[(aux >> (7 * l)) & 127];
            const uint32_t q0 = iq3_signed_quad(s_grid[b[2 + sgb * 8 + 2 * l]], sbyte, 0);
            const uint32_t q1 = iq3_signed_quad(s_grid[b[2 + sgb * 8 + 2 * l + 1]], sbyte, 4);
            reinterpret_cast<uint32_t *>(prow + sg * 32 + l * 8)[0] = q0;
            reinterpret_cast<uint32_t *>(prow + sg * 32 + l * 8 + 4)[0] = q1;
        }
    }
}

// Panel GEMM: warp per row, lane%16 = token in chunk, lane/16 = K half (panel weights broadcast, act coalesced).
__global__ void __launch_bounds__(128)
iq3_panel_batched(const int8_t * __restrict__ panel, const __half * __restrict__ pscale,
                  const int8_t * __restrict__ act, const float * __restrict__ act_scale,
                  float * __restrict__ y, int rows, int K, int batch, int tok_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int tok_in_chunk = lane & 15;
    const int half = lane >> 4;
    const int tok = min(blockIdx.y * 16 + tok_in_chunk, batch - 1);
    const int nsg = K / 32;
    const int half_nsg = nsg / 2;
    const int8_t * prow = panel + size_t(row) * K;
    const __half * srow = pscale + size_t(row) * nsg;
    const int8_t * act_tok = act + size_t(tok) * 32;
    float acc = 0.f;
    for (int i = 0; i < half_nsg; ++i) {
        const int sg = half * half_nsg + i;
        const float scale = __half2float(srow[sg]) * act_scale[size_t(sg) * tok_stride + tok];
        int dot = 0;
        const int8_t * w = prow + sg * 32;
        const int8_t * a = act_tok + size_t(sg) * tok_stride * 32;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = __dp4a((int) reinterpret_cast<const uint32_t *>(w + j * 4)[0],
                         (int) reinterpret_cast<const uint32_t *>(a + j * 4)[0], dot);
        }
        acc = fmaf((float) dot, scale, acc);
    }
    acc += __shfl_xor_sync(~0u, acc, 16);
    if (half == 0) {
        const int tok_out = blockIdx.y * 16 + tok_in_chunk;
        if (tok_out < batch) y[size_t(tok_out) * rows + row] = acc;
    }
}

// Shared-staged panel GEMM: block tile 8 rows x 16 tokens, K loop over 256-weight blocks.
__global__ void __launch_bounds__(128)
iq3_panel_gemm(const int8_t * __restrict__ panel, const __half * __restrict__ pscale,
               const int8_t * __restrict__ act, const float * __restrict__ act_scale,
               float * __restrict__ y, int rows, int K, int batch, int tok_stride) {
    __shared__ __align__(16) int8_t s_wgt[8 * 256];
    __shared__ __align__(16) int8_t s_act[8 * 16 * 36];
    __shared__ __half s_pscale[8 * 8];
    __shared__ float s_ascale[8 * 16];
    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * 8;
    const int tok0 = blockIdx.y * 16;
    const int nsg = K / 32;
    const int nb = K / 256;
    const int my_row = tid >> 4;
    const int my_tok = tid & 15;
    const int row = row0 + my_row;
    const int tok = min(tok0 + my_tok, batch - 1);
    float acc = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        // cooperative weight load: 128 threads x 16B (u32x4) -> [8 rows][256]
        {
            const int r = tid >> 4;
            const int off = (tid & 15) * 16;
            const int8_t * src = panel + size_t(row0 + r) * K + kb * 256 + off;
            reinterpret_cast<uint4 *>(s_wgt + r * 256 + off)[0] = reinterpret_cast<const uint4 *>(src)[0];
        }
        // cooperative act load: thread covers (sg, tok) pair index tid (8*16=128), 32B each in 2x u32x4
        {
            const int sg = tid >> 4;
            const int tk = tid & 15;
            const int gtok = min(tok0 + tk, batch - 1);
            const int8_t * src = act + (size_t(kb * 8 + sg) * tok_stride + gtok) * 32;
            int8_t * dst = s_act + (sg * 16 + tk) * 36;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                reinterpret_cast<uint32_t *>(dst)[j] = reinterpret_cast<const uint32_t *>(src)[j];
            s_ascale[sg * 16 + tk] = act_scale[size_t(kb * 8 + sg) * tok_stride + gtok];
        }
        // scales for weights: thread loads [row][sg] for its row: 8 rows x 8 sg = 64 values, threads 0..63
        if (tid < 64) {
            const int r = tid >> 3, sg = tid & 7;
            s_pscale[r * 8 + sg] = pscale[size_t(row0 + r) * nsg + kb * 8 + sg];
        }
        __syncthreads();
        const int8_t * wrow = s_wgt + my_row * 256;
#pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
            const int8_t * a = s_act + (sg * 16 + my_tok) * 36;
            const int8_t * w = wrow + sg * 32;
            int d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                d = __dp4a((int) reinterpret_cast<const uint32_t *>(w + j * 4)[0],
                           (int) reinterpret_cast<const uint32_t *>(a + j * 4)[0], d);
            acc = fmaf((float) d, __half2float(s_pscale[my_row * 8 + sg]) * s_ascale[sg * 16 + my_tok], acc);
        }
        __syncthreads();
    }
    if (tok0 + my_tok < batch) y[size_t(tok0 + my_tok) * rows + row] = acc;
}

struct iq3_spill {
    void * pinned = nullptr;
    size_t bytes = 0;
};

static struct iq3_workspace {
    int8_t * act = nullptr;
    float * act_scale = nullptr;
    int8_t * act_ts = nullptr;
    float * act_scale_ts = nullptr;
    int8_t * panel = nullptr;
    __half * panel_scale = nullptr;
    size_t panel_bytes = 0;
    int ubatch = 0;
    int tok_stride = 0;
    int sgmax = iq3_sgmax;
    std::map<const iq3_projection *, int> index;
    std::map<int, iq3_spill> host;
    std::map<int, const uint8_t *> promoted;
    size_t pinned = 0, largest = 0;
    int n_slots = 0, ring_head = 0, ring_enq = -1;
    cudaStream_t dma = nullptr;
    cudaEvent_t ready[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t consumed[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t * slots[4] = {nullptr, nullptr, nullptr, nullptr};
    int slot_id[4] = {-1, -1, -1, -1};
    bool has_consumed[4] = {false, false, false, false};
    std::vector<std::unique_ptr<iq3_projection>> owned;

    int next_after(int id) const {
        auto it = host.upper_bound(id);
        for (size_t steps = 0; steps < host.size(); ++steps) {
            if (it == host.end()) it = host.begin();
            if (!promoted.count(it->first)) return it->first;
            ++it;
        }
        return host.begin()->first;
    }
    void prefetch_into(int s, int id) {
        const auto & h = host.at(id);
        if (has_consumed[s]) CU(cudaStreamWaitEvent(dma, consumed[s]));
        CU(cudaMemcpyAsync(slots[s], h.pinned, h.bytes, cudaMemcpyHostToDevice, dma));
        CU(cudaEventRecord(ready[s], dma));
        slot_id[s] = id;
    }
    void reset_ring() {
        ring_head = 0;
        ring_enq = -1;
        if (!n_slots || host.empty()) return;
        // Keep at least one unpromoted tensor in the ring.
        for (int s = 0; s < n_slots; ++s) {
            ring_enq = next_after(ring_enq);
            prefetch_into(s, ring_enq);
        }
    }
    void init(int ubatch_req, int slots_req) {
        ubatch = ubatch_req;
        tok_stride = ubatch;
        CU(cudaMalloc(&act, size_t(ubatch) * sgmax * 32));
        CU(cudaMalloc(&act_scale, size_t(ubatch) * sgmax * sizeof(float)));
        CU(cudaMalloc(&act_ts, size_t(ubatch) * sgmax * 32));
        CU(cudaMalloc(&act_scale_ts, size_t(ubatch) * sgmax * sizeof(float)));
        if (panel_bytes) {
            CU(cudaMalloc(&panel, panel_bytes));
            CU(cudaMalloc(&panel_scale, panel_bytes / 16));
        }
        if (!host.empty()) {
            n_slots = slots_req > 0 ? slots_req : (largest <= size_t(16) * 1048576 ? 4 : 2);
            n_slots = std::min(n_slots, int(host.size()));
            if (n_slots < 1) n_slots = 1;
            if (n_slots > 4) n_slots = 4;
            CU(cudaStreamCreateWithFlags(&dma, cudaStreamNonBlocking));
            for (int s = 0; s < n_slots; ++s) {
                CU(cudaMalloc(&slots[s], largest));
                CU(cudaEventCreateWithFlags(&ready[s], cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&consumed[s], cudaEventDisableTiming));
            }
            reset_ring();
        }
        printf("iq3_spill: ubatch=%d spilled=%zu pinned_mib=%.2f largest_mib=%.2f slots=%d act_mib=%.2f\n",
               ubatch, host.size(), pinned / 1048576., largest / 1048576., n_slots,
               (size_t(ubatch) * sgmax * 32 + size_t(ubatch) * sgmax * sizeof(float)) / 1048576.);
    }
    void release() {
        if (dma) {
            CU(cudaDeviceSynchronize());
            CU(cudaStreamDestroy(dma));
            dma = nullptr;
            for (int s = 0; s < n_slots; ++s) {
                CU(cudaEventDestroy(ready[s]));
                CU(cudaEventDestroy(consumed[s]));
                CU(cudaFree(slots[s]));
                slots[s] = nullptr;
            }
        }
        for (auto & kv : host) CU(cudaFreeHost(kv.second.pinned));
        host.clear();
        if (act) CU(cudaFree(act));
        if (act_scale) CU(cudaFree(act_scale));
        if (act_ts) CU(cudaFree(act_ts));
        if (act_scale_ts) CU(cudaFree(act_scale_ts));
        if (panel) CU(cudaFree(panel));
        if (panel_scale) CU(cudaFree(panel_scale));
        panel = nullptr;
        panel_scale = nullptr;
        act = nullptr;
        act_scale = nullptr;
        act_ts = nullptr;
        act_scale_ts = nullptr;
    }
} g10ws;

static void iq3_matmul(ggml_tensor * dst, void * stream_ptr, void * user) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto & w = *static_cast<const iq3_projection *>(user);
    const int batch = int(dst->ne[1]);
    GGML_ASSERT(batch > 0 && batch <= g10ws.ubatch && dst->ne[0] == w.rows);
    const float * x = static_cast<const float *>(dst->src[0]->data);
    float * y = static_cast<float *>(dst->data);
    const uint8_t * data = nullptr;
    int hit_slot = -1;
    auto it = g10ws.index.find(&w);
    GGML_ASSERT(it != g10ws.index.end());
    const int id = it->second;
    auto pit = g10ws.promoted.find(id);
    if (pit != g10ws.promoted.end()) {
        data = pit->second;
    } else if (g10ws.n_slots >= 2) {
        for (int s = 0; s < g10ws.n_slots; ++s) if (g10ws.slot_id[s] == id) { hit_slot = s; break; }
        if (hit_slot < 0) {
            hit_slot = g10ws.ring_head;
            g10ws.prefetch_into(hit_slot, id);
            g10ws.ring_enq = id;
        }
        CU(cudaStreamWaitEvent(stream, g10ws.ready[hit_slot]));
        data = g10ws.slots[hit_slot];
    } else {
        if (g10ws.slot_id[0] != id) g10ws.prefetch_into(0, id);
        CU(cudaStreamWaitEvent(stream, g10ws.ready[0]));
        data = g10ws.slots[0];
        hit_slot = 0;
    }
    const int sg_tot = w.k / 32;
    {
        dim3 grid(batch, sg_tot);
        iq3_quantize_act<<<grid, 32, 0, stream>>>(x, g10ws.act, g10ws.act_scale, g10ws.act_ts, g10ws.act_scale_ts, w.k, g10ws.tok_stride, g10ws.sgmax);
    }
    const int row_blocks = (w.rows + 3) / 4;
    if (batch == 1) {
        dim3 grid(row_blocks, 1);
        iq3_mm_kernel<1><<<grid, 128, 0, stream>>>(data, g10ws.act_ts, g10ws.act_scale_ts, y, w.rows, w.k, batch, 0, g10ws.sgmax);
    } else {
        const int chunks = (batch + 15) / 16;
        if (g10ws.panel && size_t(w.rows) * size_t(w.k) <= g10ws.panel_bytes) {
            dim3 ugrid(row_blocks, 1);
            iq3_unpack_panel<<<ugrid, 128, 0, stream>>>(data, g10ws.panel, g10ws.panel_scale, w.rows, w.k);
            dim3 grid(row_blocks, chunks);
            if (w.rows % 8 == 0) {
                dim3 ggrid(w.rows / 8, chunks);
                iq3_panel_gemm<<<ggrid, 128, 0, stream>>>(g10ws.panel, g10ws.panel_scale, g10ws.act, g10ws.act_scale, y, w.rows, w.k, batch, g10ws.tok_stride);
            } else {
                iq3_panel_batched<<<grid, 128, 0, stream>>>(g10ws.panel, g10ws.panel_scale, g10ws.act, g10ws.act_scale, y, w.rows, w.k, batch, g10ws.tok_stride);
            }
        } else {
            dim3 grid(row_blocks, chunks);
            iq3_mm_batched<<<grid, 128, 0, stream>>>(data, g10ws.act, g10ws.act_scale, y, w.rows, w.k, batch, g10ws.tok_stride);
        }
    }
    CU(cudaGetLastError());
    if (hit_slot >= 0 && pit == g10ws.promoted.end()) {
        CU(cudaEventRecord(g10ws.consumed[hit_slot], stream));
        g10ws.has_consumed[hit_slot] = true;
        if (g10ws.n_slots == 1) {
            g10ws.prefetch_into(0, g10ws.next_after(it->second));
        } else {
            int next_id = g10ws.next_after(g10ws.ring_enq);
            g10ws.prefetch_into(hit_slot, next_id);
            g10ws.ring_enq = next_id;
            g10ws.ring_head = (hit_slot + 1) % g10ws.n_slots;
        }
    }
}

} // namespace g10
