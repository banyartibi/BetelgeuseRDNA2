#pragma once
#include "zip_verify.cuh"
#include <sys/mman.h>
#include <unistd.h>
#include <map>

namespace g04 {
using namespace g02e;
using namespace g03;

struct g04_spill {
    void * pinned;
    size_t bytes;
};

// Supports fused ZipVerify (B<=16, zero w_data round-trip, zero ws.parts) and 1- or 2-slot async DMA.
static struct g04_workspace {
    const u32 * arena = nullptr;
    activation * q = nullptr;
    float * parts = nullptr;
    uint4 * panel = nullptr;
    half2 * meta = nullptr;
    u32 * slots[4] = { nullptr, nullptr, nullptr, nullptr };
    int slot_id[4] = { -1, -1, -1, -1 };
    bool has_consumed[4] = { false, false, false, false };
    const u32 * promoted[4 * 52] = {};
    bool wide_zip = false;
    int n_slots = 0;
    int ring_head = 0;   // oldest in-flight slot
    int ring_enq = -1;   // last enqueued host id
    bool gate_spill = false;
    bool use_zv = true;
    bool zv_split = true;
    bool zv_ordered = false;
    bool dma_enabled = true;
    std::map<const projection *, int> index;
    std::map<int, g04_spill> host;
    size_t pinned = 0, largest = 0;
    int offload = 0, ubatch = 0;
    cudaStream_t dma = nullptr;
    cudaEvent_t ready[4] = { nullptr, nullptr, nullptr, nullptr };
    cudaEvent_t consumed[4] = { nullptr, nullptr, nullptr, nullptr };
    // Optional per-call timing (only if profile == true)
    bool profile = false;
    double prof_dma_wait_ms = 0, prof_mm_ms = 0;
    int prof_calls = 0;

    int next_after(int id) const {
        auto next = host.upper_bound(id);
        if (next == host.end()) next = host.begin();
        while (promoted[next->first]) {
            if (++next == host.end()) next = host.begin();
        }
        return next->first;
    }

    void prefetch_into(int s, int id) {
        const auto & h = host.at(id);
        if (has_consumed[s]) CU(cudaStreamWaitEvent(dma, consumed[s]));
        CU(cudaMemcpyAsync(slots[s], h.pinned, h.bytes, cudaMemcpyHostToDevice, dma));
        CU(cudaEventRecord(ready[s], dma));
        slot_id[s] = id;
    }

    void init(const residency & data) {
        arena = data.device;
        if (const char * v = getenv("G04_USE_ZV")) use_zv = atoi(v) != 0;
        u32 max_words;
        CU(cudaMemcpyFromSymbol(&max_words, mt_max_words, sizeof(max_words)));
        if (max_words + 3 > MT::scr_words || mt_min_length < 5) use_zv = false;
        printf("mt_payload_max=%u min_length=%d\n", max_words, mt_min_length);
        if (const char * v = getenv("G04_ZV_ORDERED")) zv_ordered = atoi(v) != 0;
        if (const char * v = getenv("G04_ZV_SPLIT")) zv_split = atoi(v) != 0;
        if (const char * v = getenv("G04_PROFILE")) profile = atoi(v) != 0;
        if (const char * v = getenv("G03_SERIAL_K")) {
            if (!use_zv) parts = nullptr;
        } else if (!use_zv) {
            CU(cudaMalloc(&parts, size_t(max_groups) * 47 * sizeof(float)));
        }
        // Reuse the panel for up to 47 x 4 x 19968 floats of ZipVerify split-K scratch.
        CU(cudaMalloc(&panel, std::max(size_t(max_groups) * 128, size_t(202048) * 26 * 4)));
        CU(cudaMalloc(&meta, max_groups * sizeof(half2)));
        CU(cudaMalloc(&q, size_t(ubatch) * (19968 / 32) * sizeof(activation)));
        init_zip_verify();
        GGML_ASSERT(int(host.size()) == offload);
        if (offload) {
            int req_dma = 0; // 0 = auto (4 slots if largest <= 16 MiB, else 1)
            if (const char * v = getenv("G04_DMA_SLOTS")) req_dma = atoi(v);
            n_slots = req_dma ? req_dma : (largest <= size_t(16) * 1024 * 1024 ? 4 : 1);
            n_slots = std::min(n_slots, offload);
            GGML_ASSERT(n_slots >= 1 && n_slots <= 4);
            CU(cudaStreamCreateWithFlags(&dma, cudaStreamNonBlocking));
            for (int s = 0; s < n_slots; ++s) {
                CU(cudaMalloc(&slots[s], largest));
                CU(cudaEventCreateWithFlags(&ready[s], cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&consumed[s], cudaEventDisableTiming));
            }
            auto it = host.begin();
            for (int s = 0; s < n_slots; ++s, ++it) {
                prefetch_into(s, it->first);
                ring_enq = it->first;
            }
            ring_head = 0;
        }
        printf("arena_mib=%.3f packed_device_mib=%.3f arena_slack_mib=%.3f pinned_mib=%.3f stage_mib=%.3f dma_slots=%d use_zv=%d total_bpw=%.6f\n",
               data.capacity / mib, data.stored / mib, (data.capacity - data.stored) / mib,
               pinned / mib, (largest * n_slots) / mib, n_slots, use_zv,
               4.125 * (data.stored + pinned) / data.logical);
    }

    void release() {
        CU(cudaDeviceSynchronize());
        if (offload) {
            CU(cudaStreamDestroy(dma));
            for (int s = 0; s < n_slots; ++s) {
                CU(cudaEventDestroy(ready[s]));
                CU(cudaEventDestroy(consumed[s]));
                CU(cudaFree(slots[s]));
            }
            for (auto & it : host) CU(cudaFreeHost(it.second.pinned));
        }
        if (parts) CU(cudaFree(parts));
        CU(cudaFree(q));
        CU(cudaFree(panel));
        CU(cudaFree(meta));
    }
} gws;

static bool g04_place(projection & w, ggml_tensor & t, const u32 * device, size_t bytes) {
    const size_t page = sysconf(_SC_PAGESIZE);
    uintptr_t start = (uintptr_t(t.data) + page - 1) & ~(page - 1);
    uintptr_t end = (uintptr_t(t.data) + ggml_nbytes(&t)) & ~(page - 1);
    if (end > start) GGML_ASSERT(madvise((void *) start, end - start, MADV_DONTNEED) == 0);
    int layer;
    char name[48] = {};
    if (sscanf(t.name, "blk.%d.%47s", &layer, name) != 2) return false;
    const bool is_q = !strcmp(name, "attn_q.weight");
    const bool is_o = !strcmp(name, "attn_output.weight");
    const bool is_gate = !strcmp(name, "attn_gate.weight");
    if (!is_q && !is_o && !is_gate && strcmp(name, "ffn_down.weight")) return false;
    if (!is_q && !is_o && is_gate != gws.gate_spill) return false;
    const int order = is_q ? layer : is_o ? layer + 52 : 104 + (layer * 25) % 52;
    if (order >= gws.offload || w.raw) return false;
    const int id = 4 * layer + (is_q ? 0 : is_gate ? 1 : is_o ? 2 : 3);
    void * ptr;
    CU(cudaMallocHost(&ptr, bytes));
    CU(cudaMemcpy(ptr, device, bytes, cudaMemcpyDeviceToHost));
    gws.index.emplace(&w, id);
    gws.host.emplace(id, g04_spill{ptr, bytes});
    gws.pinned += bytes;
    gws.largest = std::max(gws.largest, bytes);
    return true;
}

static void g04_matmul(ggml_tensor * dst, void * stream_ptr, void * user) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto & w = *static_cast<const projection *>(user);
    const int batch = int(dst->ne[1]), kg = w.k / 256;
    GGML_ASSERT(batch > 0 && batch <= gws.ubatch && dst->ne[0] == w.rows);
    const float * x = static_cast<const float *>(dst->src[0]->data);
    float * y = static_cast<float *>(dst->data);
    const u32 * data = w.base + w.offset;
    int hit_slot = -1;
    auto it = gws.index.find(&w);
    if (it != gws.index.end()) {
        const int id = it->second;
        if (gws.promoted[id]) {
            data = gws.promoted[id];
        } else if (gws.n_slots >= 2) {
            for (int s = 0; s < gws.n_slots; ++s) {
                if (gws.slot_id[s] == id) { hit_slot = s; break; }
            }
            if (hit_slot < 0) {
                hit_slot = gws.ring_head;
                gws.prefetch_into(hit_slot, id);
                gws.ring_enq = id;
            }
            CU(cudaStreamWaitEvent(stream, gws.ready[hit_slot]));
            data = gws.slots[hit_slot];
        } else {
            if (gws.slot_id[0] != id) gws.prefetch_into(0, id);
            CU(cudaStreamWaitEvent(stream, gws.ready[0]));
            data = gws.slots[0];
            hit_slot = 0;
        }
    }
    const bool small = batch <= 47;
    auto * b = reinterpret_cast<uint4 *>(gws.q);
    auto * stats = reinterpret_cast<float2 *>(b + size_t(batch) * kg * 16);
#if GLIMMER_HIP
    const bool zv = gws.use_zv && small && (batch <= 16 || gws.wide_zip); // also batch 1: faster than gemv_mt on RDNA
#else
    const bool zv = gws.use_zv && batch > 1 && (batch <= 16 || (gws.wide_zip && small));
#endif
    if (zv || (w.raw && small)) quantize_verify(x, gws.q, batch, kg, stream);
    else if (small) quantize<<<batch * kg, 256, 0, stream>>>(x, gws.q, batch * w.k);
    else quantize_s8_g256<<<(batch * kg + 7) / 8, 256, 0, stream>>>(x, b, stats, batch, kg);

#if GLIMMER_HIP
    if (w.raw) {
        const auto * base = reinterpret_cast<const uint8_t *>(data);
        const auto * meta = reinterpret_cast<const half2 *>(base);
        const auto * panel = reinterpret_cast<const uint4 *>(base + w.raw_panel_offset());
        if (small) panel_verify(panel, meta, gws.q, reinterpret_cast<float *>(gws.panel), y, w.rows, w.k, batch, w.rows, stream);
        else zip_s8_mm(panel, meta, b, stats, y, w.k, w.rows, batch, w.rows, stream);
        CU(cudaGetLastError());
        return;
    }
#endif
    if (zv) {
        float * sparts = gws.zv_split ? reinterpret_cast<float *>(gws.panel) : nullptr;
        zip_verify(data, gws.q, sparts, y, w.rows, w.k, batch, w.rows, stream, gws.zv_ordered);
    } else if (batch == 1) {
        gemv_mt(data, gws.q, y, reinterpret_cast<float *>(gws.panel), w.rows, w.k, stream);
    } else {
        const int panel_rows = small ? chunk_rows : (max_groups / kg / 128) * 128;
        for (int row = 0; row < w.rows; row += panel_rows) {
            int rows = std::min(panel_rows, w.rows - row);
            unpack_mt_s8panel(data, gws.panel, gws.meta, row, rows, w.k, stream);
            if (small && gws.parts) {
                verify_mm<16, true><<<dim3(rows / 64, (batch + 15) / 16, kg), 128, 0, stream>>>(gws.panel, gws.meta, gws.q, gws.parts, kg, batch, rows);
                finish_mm<<<dim3((rows + 127) / 128, batch), 128, 0, stream>>>(gws.parts, y + row, rows, kg, w.rows);
            } else if (small) {
                verify_mm<16, false><<<dim3(rows / 64, (batch + 15) / 16), 128, 0, stream>>>(gws.panel, gws.meta, gws.q, y + row, kg, batch, w.rows);
            } else {
                zip_s8_mm(gws.panel, gws.meta, b, stats, y + row, w.k, rows, batch, w.rows, stream);
            }
        }
    }
    CU(cudaGetLastError());
    if (hit_slot >= 0) {
        CU(cudaEventRecord(gws.consumed[hit_slot], stream));
        gws.has_consumed[hit_slot] = true;
        if (gws.n_slots == 1) {
            gws.prefetch_into(0, gws.next_after(it->second));
        } else {
            int next_id = gws.next_after(gws.ring_enq);
            gws.prefetch_into(hit_slot, next_id);
            gws.ring_enq = next_id;
            gws.ring_head = (hit_slot + 1) % gws.n_slots;
        }
    }
}

} // namespace g04
