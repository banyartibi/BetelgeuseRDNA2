#pragma once
#include "mt_codec.cuh"
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cuda/custom-dispatch.h"
#include <cstring>
#include <memory>
#include <string>
#include <utility>

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

namespace g02e {
constexpr int chunk_rows = 2048;
constexpr int max_groups = chunk_rows * 78;
constexpr double mib = 1048576.;

// Same 11432 MiB ceiling as G02-C/D; assert actual stored size fits!
constexpr size_t default_capacity = size_t(11432 * mib);

__global__ void rebase(const u32 * src, u32 * dst, int tiles, u32 delta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tiles) dst[i] = src[i] + delta;
}

struct projection {
    int k, rows;
    size_t offset;
    const u32 * base = nullptr;
    bool ev = false;
    ggml_cuda_custom_dispatch dispatch;
    bool raw = false; // resident as an unpacked INT4 panel (half2 meta, then uint4 panel) instead of MT12

    size_t groups() const { return size_t(rows) * (k / 256); }
    size_t raw_panel_offset() const { return (groups() * sizeof(half2) + 127) & ~size_t(127); }
    size_t raw_bytes() const { return raw_panel_offset() + groups() * 128; }
};

static void memory(const char * name) {
    size_t free_b, total_b;
    CU(cudaMemGetInfo(&free_b, &total_b));
    printf("%s used_mib=%.2f free_mib=%.2f\n", name, (total_b - free_b) / mib, free_b / mib);
}

struct residency {
    std::vector<std::unique_ptr<projection>> weights;
    size_t stored = 0;
    size_t logical = 0;
    size_t capacity = default_capacity;
    // Spend arena space beyond the MT12 size on projections that stay unpacked (no decode at run time).
    bool allow_raw = false;
    size_t raw_stored = 0;
    int raw_tensors = 0;
    u32 * device = nullptr;
    int evict_layers = 0;
    struct ev_buffer {
        void * dev = nullptr;
        size_t alloc_bytes = 0;
        size_t packed_bytes = 0;
        projection * w = nullptr;
        void * pinned = nullptr;
    };
    std::vector<ev_buffer> ev_buffers;
    void * linear_host = nullptr;
    bool linear_host_pinned = false;
    size_t linear_retained = 0;

    size_t ev_packed_bytes() const { size_t s = 0; for (const auto & b : ev_buffers) s += b.packed_bytes; return s; }
    size_t ev_alloc_bytes() const { size_t s = 0; for (const auto & b : ev_buffers) s += b.alloc_bytes; return s; }

    size_t evict_buffers() {
        size_t freed = 0;
        for (auto & b : ev_buffers) {
            if (b.pinned || !b.dev) continue;
            CU(cudaMallocHost(&b.pinned, b.packed_bytes));
            CU(cudaMemcpy(b.pinned, b.dev, b.packed_bytes, cudaMemcpyDeviceToHost));
            CU(cudaFree(b.dev));
            b.dev = nullptr;
            if (b.w) b.w->base = nullptr;
            freed += b.alloc_bytes;
        }
        return freed;
    }

    size_t evict_buffers_to(double needed_mib) {
        size_t freed = 0;
        auto free_mib_now = [] {
            size_t fb = 0, tb = 0;
            CU(cudaMemGetInfo(&fb, &tb));
            return double(fb) / mib;
        };
        for (auto & b : ev_buffers) {
            if (free_mib_now() >= needed_mib) break;
            if (b.pinned || !b.dev) continue;
            CU(cudaMallocHost(&b.pinned, b.packed_bytes));
            CU(cudaMemcpy(b.pinned, b.dev, b.packed_bytes, cudaMemcpyDeviceToHost));
            CU(cudaFree(b.dev));
            b.dev = nullptr;
            if (b.w) b.w->base = nullptr;
            freed += b.alloc_bytes;
        }
        return freed;
    }

    void restore_buffers() {
        for (auto & b : ev_buffers) {
            if (!b.pinned) continue;
            CU(cudaMalloc(&b.dev, b.alloc_bytes));
            CU(cudaMemcpy(b.dev, b.pinned, b.packed_bytes, cudaMemcpyHostToDevice));
            if (b.w) b.w->base = (const u32 *) b.dev;
            cudaFreeHost(b.pinned);
            b.pinned = nullptr;
        }
    }

    size_t evict_device_to(double needed_mib) {
        if (!device) return 0;
        size_t fb = 0, tb = 0;
        CU(cudaMemGetInfo(&fb, &tb));
        const double free_mib = double(fb) / mib;
        if (free_mib >= needed_mib) return 0;
        if (!linear_host) {
            // Host admission control: never risk a system-wide OOM for a GPU encode.
            double avail_mib = 0;
            {
                FILE * f = fopen("/proc/meminfo", "r");
                if (f) {
                    char line[128];
                    while (fgets(line, sizeof(line), f)) {
                        long kb = 0;
                        if (sscanf(line, "MemAvailable: %ld", &kb) == 1) { avail_mib = double(kb) / 1024.0; break; }
                    }
                    fclose(f);
                }
            }
            const double need_host_mib = double(stored) / mib + 3072.0;
            if (avail_mib > 0 && avail_mib < need_host_mib) {
                fprintf(stderr, "glimmer mmproj: linear eviction skipped, MemAvailable %.0f MiB < %.0f MiB\n", avail_mib, need_host_mib);
                return 0;
            }
            void * h = malloc(stored);
            linear_host_pinned = false;
            if (!h) throw std::runtime_error("cannot allocate host buffer for linear arena eviction");
            CU(cudaMemcpy(h, device, stored, cudaMemcpyDeviceToHost));
            linear_host = h;
        }
        const size_t want = size_t((needed_mib - free_mib) * mib);
        const size_t limit = capacity > want ? capacity - want : 0;
        std::vector<size_t> bounds;
        for (const auto & w : weights) if (!w->ev) bounds.push_back(w->offset * 4);
        bounds.push_back(stored);
        std::sort(bounds.begin(), bounds.end());
        size_t retain = 0;
        for (size_t v : bounds) if (v <= limit && v > retain && v <= linear_retained) retain = v;
        if (retain >= linear_retained) return 0;
        const size_t freed = linear_retained - retain;
        CU(cudaFree(device));
        device = nullptr;
        if (retain > 0) {
            CU(cudaMalloc(&device, retain));
            CU(cudaMemcpy(device, linear_host, retain, cudaMemcpyHostToDevice));
        }
        for (auto & w : weights) {
            if (w->ev) continue;
            w->base = (w->offset * 4 < retain) ? device : nullptr;
        }
        linear_retained = retain;
        return freed;
    }

    void restore_device() {
        if (!linear_host) return;
        if (device) CU(cudaFree(device));
        device = nullptr;
        CU(cudaMalloc(&device, capacity));
        CU(cudaMemcpy(device, linear_host, stored, cudaMemcpyHostToDevice));
        if (linear_host_pinned) cudaFreeHost(linear_host); else free(linear_host);
        linear_host = nullptr;
        linear_retained = capacity;
        for (auto & w : weights) if (!w->ev) w->base = device;
    }

    ~residency() {
        for (auto & b : ev_buffers) { if (b.dev) cudaFree(b.dev); if (b.pinned) cudaFreeHost(b.pinned); }
        if (linear_host) { if (linear_host_pinned) cudaFreeHost(linear_host); else free(linear_host); }
        if (device) CU(cudaFree(device));
    }

    using place_fn = bool (*)(projection &, ggml_tensor &, const u32 *, size_t);

    void load(llama_model * model, bool audit, ggml_cuda_custom_dispatch::callback fn, size_t cap_override = 0, place_fn place = nullptr, int evict_layers_ = 0) {
        evict_layers = evict_layers_;
        if (evict_layers < 0) evict_layers = 0;
        if (evict_layers > llama_model_n_layer(model)) evict_layers = llama_model_n_layer(model);
        size_t e_linear = 0;
        if (evict_layers > 0) { // leave headroom for the evicted layers' temporary spilled tensors
            const int n_layer = llama_model_n_layer(model);
            for (const auto & item : llama_internal_get_tensor_map(model)) {
                const ggml_tensor * t = item.second;
                if (t->type != GGML_TYPE_FQ4_G256) continue;
                int layer = 0; char kind[64] = {};
                if (sscanf(t->name, "blk.%d.%63s", &layer, kind) != 2) continue;
                if (layer < n_layer - evict_layers) continue;
                if (!strcmp(kind, "attn_k.weight") || !strcmp(kind, "attn_v.weight") ||
                    !strcmp(kind, "ffn_gate.weight") || !strcmp(kind, "ffn_down.weight") || !strcmp(kind, "ffn_up.weight"))
                    e_linear += (size_t)(ggml_nbytes(t) * 0.87);
            }
        }
        capacity = (cap_override ? cap_override : default_capacity) - e_linear;
        init_mt_codec();
        block * raw, * check;
        u32 * scratch, * cursor;
        CU(cudaMalloc(&raw, max_groups * sizeof(block)));
        check = nullptr;
        if (audit) CU(cudaMalloc(&check, max_groups * sizeof(block)));
        else CU(cudaMalloc(&device, capacity));
        CU(cudaMalloc(&scratch, size_t(max_groups / 32) * (1 + MT::hdr_f + 256 + MT::max_words) * 4));
        CU(cudaMalloc(&cursor, 4));
        std::vector<block> copy(audit ? max_groups : 0);
        size_t tested = 0, norms = 0;
        int num = 0;
        auto is_evict = [this, model](const ggml_tensor * t) {
            if (evict_layers <= 0 || t->type != GGML_TYPE_FQ4_G256) return false;
            int layer = 0; char kind[64] = {};
            if (sscanf(t->name, "blk.%d.%63s", &layer, kind) != 2) return false;
            if (layer < llama_model_n_layer(model) - evict_layers) return false;
            return !strcmp(kind, "attn_k.weight") || !strcmp(kind, "attn_v.weight") ||
                   !strcmp(kind, "ffn_gate.weight") || !strcmp(kind, "ffn_down.weight") || !strcmp(kind, "ffn_up.weight");
        };
        size_t pending = 0; // FQ4 bytes still to place in the arena
        for (const auto & item : llama_internal_get_tensor_map(model)) {
            if (item.second->type == GGML_TYPE_FQ4_G256 && item.first != "token_embd.weight" && !is_evict(item.second)) pending += ggml_nbytes(item.second);
        }
        auto tensors = llama_internal_get_tensor_map(model); // copy: the order decides which weights stay unpacked
        if (allow_raw) {
            // The output head runs for target and draft; attention gains more per MiB than the ffn matrices.
            auto rank = [](const std::string & name) {
                return name == "output.weight" ? 0 : name.find(".attn_") != std::string::npos ? 1 : 2;
            };
            std::stable_sort(tensors.begin(), tensors.end(), [&](const auto & a, const auto & b) { return rank(a.first) < rank(b.first); });
        }
        for (const auto & item : tensors) {
            ggml_tensor * t = item.second;
            if (t->type != GGML_TYPE_FQ4_G256) { norms += ggml_nbytes(t); continue; }
            const bool keep = item.first != "token_embd.weight";
            if (!keep && !audit) continue;
            GGML_ASSERT(ggml_is_matrix(t) && ggml_is_contiguous(t) && t->data && !t->extra);
            GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
            GGML_ASSERT(t->ne[0] == 6656 || t->ne[0] == 19968 || t->ne[0] == 4096);
            GGML_ASSERT(t->ne[1] > 0 && t->ne[1] <= 202048 && t->ne[1] % 64 == 0);
            auto w = std::make_unique<projection>();
            w->rows = int(t->ne[1]);
            w->k = int(t->ne[0]);
            const bool ev = evict_layers > 0 && is_evict(t);
            w->ev = ev;
            size_t alloc = 0;
            u32 * out = device;
            size_t dst = stored;
            if (ev) {
                alloc = (size_t)(ggml_nbytes(t) * 0.95); // packed size is ~0.88x raw
                CU(cudaMalloc(&out, alloc));
                dst = 0;
                w->base = (const u32 *) out;
                w->offset = 0;
            } else {
                w->base = device;
                w->offset = stored / 4;
            }
            size_t begin = stored;
            if (keep && !ev) {
                pending -= ggml_nbytes(t);
                // MT12 needs ~3.62 of 4.125 bpw (0.878); 0.885 plus 24 MiB leaves room for tensor variance.
                w->raw = allow_raw && !audit && stored + w->raw_bytes() + size_t(0.885 * pending) + size_t(24 * mib) <= capacity;
            }
            if (w->raw) {
                dst += w->raw_bytes();
                raw_stored += w->raw_bytes();
                ++raw_tensors;
            } else if (keep) dst += (w->rows / 32) * (w->k / 256) * sizeof(u32);
            for (int i = 0; i < w->rows; i += chunk_rows) {
                int n = std::min(chunk_rows, w->rows - i);
                int count = n * (w->k / 256);
                auto src = static_cast<const block *>(t->data) + i * (w->k / 256);
                size_t bytes = size_t(count) * sizeof(block);
                CU(cudaMemcpy(raw, src, bytes, cudaMemcpyHostToDevice));
                size_t size = encode_mt(raw, scratch, count, cursor, w->k);
                if (audit) {
                    unpack_mt_audit(scratch, check, 0, count, w->k, 0);
                    CU(cudaMemcpy(copy.data(), check, bytes, cudaMemcpyDeviceToHost));
                    if (memcmp(copy.data(), src, bytes)) {
                        fprintf(stderr, "FAIL %s row %d\n", t->name, i);
                        exit(2);
                    }
                    tested += bytes;
                }
                if (w->raw) {
                    // Same bit-exact decoder the prefill panel uses, written once into the arena.
                    auto * base = reinterpret_cast<uint8_t *>(device + w->offset);
                    const size_t first = size_t(i) * (w->k / 256);
                    unpack_mt_s8panel(scratch, reinterpret_cast<uint4 *>(base + w->raw_panel_offset()) + first * 8,
                                      reinterpret_cast<half2 *>(base) + first, 0, n, w->k, 0);
                    CU(cudaDeviceSynchronize());
                    logical += bytes;
                } else if (keep) {
                    const int tiles = count / 32;
                    size -= tiles * sizeof(u32);
                    if (!audit) {
                        const size_t cap = ev ? alloc : capacity;
                        if (dst + size > cap) {
                            fprintf(stderr, "OOM %s at %s: need %zu > cap %zu\n", ev ? "buffer" : "arena", t->name, dst + size, cap);
                            exit(3);
                        }
                        u32 * index = out + w->offset + i / 32 * (w->k / 256);
                        rebase<<<(tiles + 127) / 128, 128>>>(scratch, index, tiles, dst / 4 - w->offset - tiles);
                        CU(cudaMemcpy(out + dst / 4, scratch + tiles, size, cudaMemcpyDeviceToDevice));
                    }
                    dst += size;
                    logical += bytes;
                }
            }
            if (ev) {
                dst = (dst + 127) & ~size_t(127);
                ev_buffers.push_back({out, alloc, dst, w.get(), nullptr});
            } else {
                stored = (dst + 127) & ~size_t(127);
            }
            if (audit) {
                printf("tensor=%s raw=%zu resident=%zu\n", t->name, ggml_nbytes(t), dst - begin);
            } else {
                w->dispatch = {fn, w.get(), true};
                if (!ev && place && place(*w, *t, device + w->offset, stored - begin)) {
                    stored = begin;
                    w->dispatch.graph_safe = false;
                }
                t->extra = &w->dispatch;
                t->op_params[0] = 0x47303243;
            }
            ++num;
            weights.push_back(std::move(w));
        }
        CU(cudaFree(raw));
        CU(cudaFree(check));
        CU(cudaFree(scratch));
        CU(cudaFree(cursor));
        linear_retained = capacity;
        const size_t total_stored = stored + ev_packed_bytes();
        printf("codec=MT%d tensors=%d tested=%zu raw=%zu stored=%zu (linear %zu + ev %zu) bpw=%.6f norms=%zu resident_mib=%.3f\n",
               TBITS, num, tested, logical, total_stored, stored, ev_packed_bytes(),
               4.125 * total_stored / logical, norms, (total_stored + norms + sizeof(mt_enc) + sizeof(mt_dec)) / mib);
        if (allow_raw) printf("raw_tensors=%d raw_mib=%.1f mt12_mib=%.1f\n", raw_tensors, raw_stored / mib, (total_stored - raw_stored) / mib);
        GGML_ASSERT(num == (audit ? 418 : 417));
    }
};

static llama_model * open_model(const char * path, bool reference, bool populate = true) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model_tensor_buft_override rules[] = {
        {"^token_embd\\.weight$", ggml_backend_cpu_buffer_type()},
        {"^(output|blk\\.[0-9]+\\.(ffn_(gate|up|down)|attn_(q|k|v|gate|output)))\\.weight$", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr}
    };
    if (reference) rules[1] = {};
    mp.tensor_buft_overrides = rules;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.moe_direct_io = !populate; // suppress MAP_POPULATE in init_mappings
    mp.n_gpu_layers = reference ? 44 : 53;
    auto * model = llama_model_load_from_file(path, mp);
    return model;
}
}
