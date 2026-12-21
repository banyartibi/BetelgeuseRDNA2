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
    ~residency() { if (device) CU(cudaFree(device)); }

    using place_fn = bool (*)(projection &, ggml_tensor &, const u32 *, size_t);

    void load(llama_model * model, bool audit, ggml_cuda_custom_dispatch::callback fn, size_t cap_override = 0, place_fn place = nullptr) {
        if (cap_override) capacity = cap_override;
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
        size_t pending = 0; // FQ4 bytes still to place
        for (const auto & item : llama_internal_get_tensor_map(model)) {
            if (item.second->type == GGML_TYPE_FQ4_G256 && item.first != "token_embd.weight") pending += ggml_nbytes(item.second);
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
            w->offset = stored / 4;
            size_t begin = stored;
            if (keep) {
                pending -= ggml_nbytes(t);
                // MT12 needs ~3.62 of 4.125 bpw (0.878); 0.885 plus 24 MiB leaves room for tensor variance.
                w->raw = allow_raw && !audit && stored + w->raw_bytes() + size_t(0.885 * pending) + size_t(24 * mib) <= capacity;
            }
            if (w->raw) {
                stored += w->raw_bytes();
                raw_stored += w->raw_bytes();
                ++raw_tensors;
            } else if (keep) stored += (w->rows / 32) * (w->k / 256) * sizeof(u32);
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
                        if (stored + size > capacity) {
                            fprintf(stderr, "OOM arena at %s: need %zu > cap %zu\n", t->name, stored + size, capacity);
                            exit(3);
                        }
                        u32 * index = device + w->offset + i / 32 * (w->k / 256);
                        rebase<<<(tiles + 127) / 128, 128>>>(scratch, index, tiles, stored / 4 - w->offset - tiles);
                        CU(cudaMemcpy(device + stored / 4, scratch + tiles, size, cudaMemcpyDeviceToDevice));
                    }
                    stored += size;
                    logical += bytes;
                }
            }
            stored = (stored + 127) & ~size_t(127);
            if (audit) {
                printf("tensor=%s raw=%zu resident=%zu\n", t->name, ggml_nbytes(t), stored - begin);
            } else {
                w->dispatch = {fn, w.get(), true};
                if (place && place(*w, *t, device + w->offset, stored - begin)) {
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
        printf("codec=MT%d tensors=%d tested=%zu raw=%zu stored=%zu bpw=%.6f norms=%zu resident_mib=%.3f\n",
               TBITS, num, tested, logical, stored, 4.125 * stored / logical, norms, (stored + norms + sizeof(mt_enc) + sizeof(mt_dec)) / mib);
        if (allow_raw) printf("raw_tensors=%d raw_mib=%.1f mt12_mib=%.1f\n", raw_tensors, raw_stored / mib, (stored - raw_stored) / mib);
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
