#pragma once
#include "../g02e/model.cuh"
#include "../g02e/zip_s8.cuh"
#include <sys/mman.h>
#include <unistd.h>
#include <map>

namespace g03 {
using namespace g02e;

// Use the GEMV activation scales, sub-block order and group rounding for every verifier row.
template<int cols, bool split>
__global__ void verify_mm(const uint4 * panel, const half2 * meta, const activation * q, float * y,
                          int kg, int batch, int stride) {
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    const int tile = blockIdx.x * 4 + threadIdx.x / 32;
    const int col = blockIdx.y * cols;
    constexpr int n = cols / 8;
    float sum[n][4] = {};
    for (int g = split ? int(blockIdx.z) : 0; g < kg; g += split ? kg : 1) {
        const auto * m = meta + ((tile / 2) * kg + g) * 32 + (tile % 2) * 16 + r;
        float2 mo[2] = {__half22float2(m[0]), __half22float2(m[8])};
        float partial[n][4] = {};
#pragma unroll 2
        for (int s = 0; s < 8; ++s) {
            auto * a = reinterpret_cast<const u32 *>(panel + (((tile * kg + g) * 4 + s/2) * 16 + r) * 2 + s%2);
            u32 v = a[c], u = a[64+c];
#pragma unroll
            for (int j = 0; j < n; ++j) {
                const int first = col + 8*j;
                auto * x = q + g*8 + s;
                const auto & b = x[min(first + r, batch - 1)*kg*8];
                int d[4] = {};
                constexpr u32 mask = 0x0f0f0f0fu;
                mma_s8(d, v & mask, u & mask, (v >> 4) & mask, (u >> 4) & mask, b.q[c], b.q[4+c]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 ds = __half22float2(x[min(first + 2*c + i%2, batch - 1)*kg*8].ds);
                    // GEMV rounds the scaled integer dot before adding the fractional offset.
                    partial[j][i] += __fmaf_rn(mo[i/2].y, ds.y, __fmul_rn(ds.x, float(d[i])));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < n; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum[j][i] += __fmul_rn(partial[j][i], mo[i/2].x);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < n; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = col + 8*j + 2*c + i%2;
            int row = tile*16 + r + 8*(i/2);
            if (t < batch) {
                if (split) y[(t*kg + blockIdx.z)*stride + row] = sum[j][i];
                else y[t*stride + row] = sum[j][i];
            }
        }
    }
}

__global__ void finish_mm(const float * parts, float * dst, int rows, int kg, int stride) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float acc = 0;
    for (int g=0; g<kg; ++g) acc += parts[(blockIdx.y*kg+g)*rows+row];
    dst[blockIdx.y*stride + row] = acc;
}

struct spill {
    void * pinned;
    size_t bytes;
};

// One non-blocking DMA stream and one slot. Prefetch the next layer while the current FFN executes.
static struct workspace {
    const u32 * arena = nullptr;
    activation * q = nullptr;
    float * parts = nullptr;
    uint4 * panel = nullptr;
    half2 * meta = nullptr;
    u32 * slot = nullptr;
    std::map<const projection *, int> index;
    std::map<int, spill> host;
    size_t pinned = 0, largest = 0;
    int offload = 0, pending = -1, ubatch = 0;
    cudaStream_t dma;
    cudaEvent_t ready, consumed;

    void prefetch(int id) {
        const auto & h = host.at(id);
        CU(cudaMemcpyAsync(slot, h.pinned, h.bytes, cudaMemcpyHostToDevice, dma));
        CU(cudaEventRecord(ready, dma));
        pending = id;
    }

    void init(const residency & data) {
        arena = data.device;
        if (!getenv("G03_SERIAL_K")) CU(cudaMalloc(&parts, size_t(max_groups)*47*sizeof(float)));
        CU(cudaMalloc(&panel, std::max(size_t(max_groups) * 128, size_t(202048) * 26 * 4)));
        CU(cudaMalloc(&meta, max_groups * sizeof(half2)));
        CU(cudaMalloc(&q, size_t(ubatch) * (19968 / 32) * sizeof(activation)));
        GGML_ASSERT(int(host.size()) == offload);
        if (offload) {
            CU(cudaMalloc(&slot, largest));
            CU(cudaStreamCreateWithFlags(&dma, cudaStreamNonBlocking));
            CU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
            prefetch(host.begin()->first);
        }
        printf("arena_mib=%.3f packed_device_mib=%.3f pinned_mib=%.3f stage_mib=%.3f total_bpw=%.6f\n",
               data.capacity/mib, data.stored/mib, pinned/mib, largest/mib, 4.125*(data.stored+pinned)/data.logical);
    }

    void release() {
        CU(cudaDeviceSynchronize());
        if (offload) {
            CU(cudaStreamDestroy(dma));
            CU(cudaEventDestroy(ready));
            CU(cudaEventDestroy(consumed));
            for (auto & it : host) CU(cudaFreeHost(it.second.pinned));
        }
        CU(cudaFree(slot));
        CU(cudaFree(parts));
        CU(cudaFree(q));
        CU(cudaFree(panel));
        CU(cudaFree(meta));
    }
} ws;

static bool place(projection & w, ggml_tensor & t, const u32 * device, size_t bytes) {
    // All transfers from the read-only GGUF for this projection have finished.
    const size_t page = sysconf(_SC_PAGESIZE);
    uintptr_t start = (uintptr_t(t.data) + page - 1) & ~(page - 1);
    uintptr_t end = (uintptr_t(t.data) + ggml_nbytes(&t)) & ~(page - 1);
    if (end > start) GGML_ASSERT(madvise((void *) start, end - start, MADV_DONTNEED) == 0);
    int layer;
    char name[48] = {};
    if (sscanf(t.name, "blk.%d.%47s", &layer, name) != 2) return false;
    const bool is_q = !strcmp(name, "attn_q.weight");
    const bool is_o = !strcmp(name, "attn_output.weight");
    if (!is_q && !is_o && strcmp(name, "ffn_down.weight")) return false;
    // Spread the larger FFN transfers across the network.
    const int order = is_q ? layer : is_o ? layer+52 : 104+(layer*25)%52;
    if (order >= ws.offload) return false;
    const int id = 3*layer + (is_q ? 0 : is_o ? 1 : 2);
    void * ptr;
    CU(cudaMallocHost(&ptr, bytes));
    CU(cudaMemcpy(ptr, device, bytes, cudaMemcpyDeviceToHost));
    ws.index.emplace(&w, id);
    ws.host.emplace(id, spill{ptr, bytes});
    ws.pinned += bytes;
    ws.largest = std::max(ws.largest, bytes);
    return true;
}

static void matmul(ggml_tensor * dst, void * stream_ptr, void * user) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto & w = *static_cast<const projection *>(user);
    const int batch = int(dst->ne[1]), kg = w.k/256;
    GGML_ASSERT(batch > 0 && batch <= ws.ubatch && dst->ne[0] == w.rows);
    const float * x = static_cast<const float *>(dst->src[0]->data);
    float * y = static_cast<float *>(dst->data);
    const u32 * data = ws.arena + w.offset;
    auto it = ws.index.find(&w);
    if (it != ws.index.end()) {
        if (ws.pending != it->second) ws.prefetch(it->second);
        CU(cudaStreamWaitEvent(stream, ws.ready));
        data = ws.slot;
    }
    const bool small = batch <= 47;
    auto * b = reinterpret_cast<uint4 *>(ws.q);
    auto * stats = reinterpret_cast<float2 *>(b + size_t(batch) * kg * 16);
    if (small) quantize<<<batch * kg, 256, 0, stream>>>(x, ws.q, batch * w.k);
    else quantize_s8_g256<<<(batch * kg + 7) / 8, 256, 0, stream>>>(x, b, stats, batch, kg);
    if (batch == 1) {
        gemv_mt(data, ws.q, y, reinterpret_cast<float *>(ws.panel), w.rows, w.k, stream);
    } else {
        for (int row = 0; row < w.rows; row += chunk_rows) {
            int rows = std::min(chunk_rows, w.rows - row);
            unpack_mt_s8panel(data, ws.panel, ws.meta, row, rows, w.k, stream);
            if (small && ws.parts) {
                verify_mm<16,true><<<dim3(rows/64, (batch+15)/16, kg), 128, 0, stream>>>(ws.panel, ws.meta, ws.q, ws.parts, kg, batch, rows);
                finish_mm<<<dim3((rows+127)/128,batch),128,0,stream>>>(ws.parts, y+row, rows, kg, w.rows);
            } else if (small) {
                verify_mm<16,false><<<dim3(rows/64, (batch+15)/16), 128, 0, stream>>>(ws.panel, ws.meta, ws.q, y+row, kg, batch, w.rows);
            } else {
                zip_s8_mm(ws.panel, ws.meta, b, stats, y+row, w.k, rows, batch, w.rows, stream);
            }
        }
    }
    CU(cudaGetLastError());
    if (it != ws.index.end()) {
        CU(cudaEventRecord(ws.consumed, stream));
        CU(cudaStreamWaitEvent(ws.dma, ws.consumed));
        auto next = ws.host.upper_bound(it->second);
        ws.prefetch((next == ws.host.end() ? ws.host.begin() : next)->first);
    }
}
}
