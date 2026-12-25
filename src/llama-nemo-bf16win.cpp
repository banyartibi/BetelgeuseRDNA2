#include "llama-nemo-bf16win.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "nemochonk-bf16win.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool enabled(const char * name) {
    const char * value = std::getenv(name);
    return value && std::atoi(value) != 0;
}

struct llama_nemo_bf16win::impl {
    struct device_store {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
    };

    struct planned_matrix {
        ggml_tensor *            w = nullptr;
        nemo_bf16win_info        info;
        llama_nemo_bf16win_entry e;
    };

    std::unordered_map<ggml_backend_dev_t, device_store> by_device;
    std::unordered_map<const ggml_tensor *, llama_nemo_bf16win_entry> entries;
    std::vector<planned_matrix> planned;
    size_t packed = 0;
    size_t saved  = 0;

    static bool kernel_eligible(ggml_tensor * w) {
        if (w == nullptr || w->type != GGML_TYPE_BF16 || !ggml_is_contiguous(w) || !w->buffer || !w->data) {
            return false;
        }
        const int64_t cols   = w->ne[0];
        const int64_t rows   = w->ne[1];
        if (cols <= 0 || cols > INT32_MAX || rows <= 0) {
            return false;
        }
        const int64_t padded = ((cols + 255) / 256) * 256;
        return rows <= INT32_MAX / padded;
    }

    static const uint16_t * tensor_host_view(ggml_tensor * w, std::vector<uint16_t> & scratch) {
        if (ggml_backend_buffer_is_host(w->buffer)) {
            return (const uint16_t *) w->data;
        }
        const size_t n = (size_t) (w->ne[0] * w->ne[1]);
        scratch.resize(n);
        ggml_backend_tensor_get(w, scratch.data(), 0, n * sizeof(uint16_t));
        return scratch.data();
    }

    static void release_mmap_pages(ggml_tensor * w) {
#if defined(__linux__)
        if (!ggml_backend_buffer_is_host(w->buffer)) {
            return;
        }
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const uintptr_t addr = (uintptr_t) w->data;
        const size_t nbytes = ggml_nbytes(w);
        const uintptr_t start = (addr + page - 1) & ~(page - 1);
        const uintptr_t end = (addr + nbytes) & ~(page - 1);
        if (end > start) {
            madvise((void *) start, end - start, MADV_DONTNEED);
        }
#else
        (void) w;
#endif
    }

    void plan_one(ggml_tensor * w, device_store & ds) {
        const int64_t cols = w->ne[0];
        const int64_t rows = w->ne[1];

        std::vector<uint16_t> scratch;
        const uint16_t * src = tensor_host_view(w, scratch);

        nemo_bf16win_info info;
        if (!nemo_bf16win_probe(src, rows, cols, info)) {
            throw std::runtime_error("nemo_bf16win: probe failed for " + std::string(w->name));
        }

        const int64_t total = info.rows * info.padded;
        const uint64_t raw_bytes     = (uint64_t) total;
        const uint64_t codes_bytes   = (uint64_t) (total / 8 * 3);
        const uint64_t offsets_elems = (uint64_t) (total / 256);
        const uint64_t esc_bytes     = info.escapes;

        llama_nemo_bf16win_entry e;
        e.base    = info.base;
        e.padded  = info.padded;
        e.paired  = enabled("BEL_NEMO_BF16_EXACT");
        e.raw     = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) raw_bytes);
        e.codes   = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) codes_bytes);
        e.offsets = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I32, (int64_t) offsets_elems);
        e.escapes = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) std::max<uint64_t>(esc_bytes, 1));
        ggml_set_name(e.raw, (std::string(w->name) + ".bf16win_raw").c_str());
        ggml_set_name(e.codes, (std::string(w->name) + ".bf16win_codes").c_str());
        ggml_set_name(e.offsets, (std::string(w->name) + ".bf16win_offsets").c_str());
        ggml_set_name(e.escapes, (std::string(w->name) + ".bf16win_escapes").c_str());

        const uint64_t packed_bytes = raw_bytes + codes_bytes + esc_bytes + offsets_elems * sizeof(uint32_t);
        planned.push_back({ w, info, e });
        entries[w] = e;
        packed += packed_bytes;
        saved  += (size_t) (rows * cols * 2) - (size_t) packed_bytes;
        LLAMA_LOG_INFO("%s: %s cols=%lld rows=%lld base=%u packed=%.1f MiB (raw %.1f MiB)\n",
                       __func__, w->name, (long long) cols, (long long) rows, info.base,
                       packed_bytes / 1048576.0, rows * cols * 2 / 1048576.0);
    }

    // encode, verify, upload, and release one matrix at a time to bound transient RAM
    void upload_streaming() {
        for (const auto & pm : planned) {
            std::vector<uint16_t> scratch;
            const uint16_t * src = tensor_host_view(pm.w, scratch);

            nemo_bf16win_packed p;
            if (!nemo_bf16win_encode(src, pm.info.rows, pm.info.cols, p, pm.e.paired) || !nemo_bf16win_verify(p, src)) {
                throw std::runtime_error("nemo_bf16win: exact reconstruction failed for " + std::string(pm.w->name));
            }
            if (p.base != pm.info.base || p.escapes.size() != pm.info.escapes) {
                throw std::runtime_error("nemo_bf16win: probe mismatch for " + std::string(pm.w->name));
            }

            ggml_backend_tensor_set(pm.e.raw, p.raw.data(), 0, p.raw.size());
            ggml_backend_tensor_set(pm.e.codes, p.codes.data(), 0, p.codes.size());
            ggml_backend_tensor_set(pm.e.offsets, p.offsets.data(), 0, p.offsets.size() * sizeof(uint32_t));
            if (!p.escapes.empty()) {
                ggml_backend_tensor_set(pm.e.escapes, p.escapes.data(), 0, p.escapes.size());
            }
            release_mmap_pages(pm.w);
        }
        planned.clear();
        planned.shrink_to_fit();
    }
};

llama_nemo_bf16win::llama_nemo_bf16win(const llama_model & model,
                                       const std::vector<ggml_backend_t> & backends,
                                       const std::vector<ggml_backend_buffer_type_t> & bufts,
                                       bool pack_head, bool pack_dense, bool no_alloc) : pimpl(std::make_unique<impl>()) {
    if (no_alloc) {
        return; // memory-fit probe contexts carry dummy buffers; packing is a no-op there
    }
    struct target { ggml_tensor * w; ggml_backend_dev_t dev; };
    std::vector<target> targets;
    if (pack_head && impl::kernel_eligible(model.output)) {
        targets.push_back({ model.output, model.dev_output() });
    }
    if (pack_dense) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            for (ggml_tensor * w : { l.ffn_up_shexp, l.ffn_down_shexp, l.ffn_latent_down,
                                     l.ffn_latent_up, l.ffn_up, l.ffn_down }) {
                if (impl::kernel_eligible(w)) {
                    targets.push_back({ w, model.dev_layer((int) il) });
                }
            }
        }
    }
    const bool projections = enabled("BEL_NEMO_BF16_PROJECTIONS");
    if (projections && !enabled("BEL_NEMO_BF16_EXACT")) {
        throw std::runtime_error("BEL_NEMO_BF16_PROJECTIONS needs BEL_NEMO_BF16_EXACT");
    }
    if (projections) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            for (ggml_tensor * w : { l.wq, l.wk, l.wv, l.wo, l.wg }) {
                if (impl::kernel_eligible(w)) {
                    if (!ggml_backend_buffer_is_host(w->buffer)) {
                        throw std::runtime_error("Map projection to CPU before packing: " + std::string(w->name));
                    }
                    targets.push_back({ w, model.dev_layer((int) il) });
                }
            }
        }
    }
    if (targets.empty()) {
        return;
    }

    // one tensor context + buffer per target device
    std::unordered_map<ggml_backend_dev_t, size_t> count;
    for (const auto & t : targets) {
        count[t.dev]++;
    }
    for (const auto & [dev, n] : count) {
        ggml_backend_buffer_type_t buft = nullptr;
        for (size_t i = 0; i < backends.size(); ++i) {
            if (ggml_backend_get_device(backends[i]) == dev) {
                buft = bufts[i];
                break;
            }
        }
        if (!buft) {
            throw std::runtime_error("nemo_bf16win: no backend for target device");
        }
        auto & ds = pimpl->by_device[dev];
        ds.buft = buft;
        ggml_init_params params = { n * 4 * ggml_tensor_overhead(), nullptr, true };
        ds.ctx.reset(ggml_init(params));
        if (!ds.ctx) {
            throw std::runtime_error("nemo_bf16win: failed to create tensor context");
        }
    }

    for (const auto & t : targets) {
        if (enabled("BEL_NEMO_BF16_EXACT") && std::strcmp(ggml_backend_dev_name(t.dev), "CUDA0") != 0) {
            throw std::runtime_error("N09 requires CUDA0");
        }
        pimpl->plan_one(t.w, pimpl->by_device[t.dev]);
    }
    for (auto & [dev, ds] : pimpl->by_device) {
        (void) dev;
        ds.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ds.ctx.get(), ds.buft));
        if (!ds.buf) {
            throw std::runtime_error("nemo_bf16win: buffer allocation failed");
        }
    }
    pimpl->upload_streaming();
    LLAMA_LOG_INFO("%s: packed %zu matrices, %.1f MiB packed (saved %.1f MiB vs BF16)\n",
                   __func__, targets.size(), pimpl->packed / 1048576.0, pimpl->saved / 1048576.0);
}

llama_nemo_bf16win::~llama_nemo_bf16win() = default;

const llama_nemo_bf16win_entry * llama_nemo_bf16win::get(const ggml_tensor * w) const {
    const auto it = pimpl->entries.find(w);
    return it == pimpl->entries.end() ? nullptr : &it->second;
}

size_t llama_nemo_bf16win::packed_bytes() const { return pimpl->packed; }
size_t llama_nemo_bf16win::saved_bytes()  const { return pimpl->saved; }
