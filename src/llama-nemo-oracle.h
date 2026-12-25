#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// GPU-resident N10R frozen-router residual adapter weights (scale_only or scale_lr).
struct llama_nemo_oracle_gpu {
    struct layer_w {
        int32_t src_blk = -1;
        int32_t tgt_blk = -1;
        ggml_tensor * scale = nullptr; // F32 [dim]
        ggml_tensor * bias  = nullptr; // F32 [dim]
        ggml_tensor * down  = nullptr; // F16 [dim, rank] (optional)
        ggml_tensor * up    = nullptr; // F16 [rank, dim] (optional)
    };

    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    int32_t kind = 0; // 0=scale_only, 1=scale_lr
    int32_t dim = 0;
    int32_t rank = 0;
    int32_t n_moe = 0;
    std::vector<layer_w> entries;          // indexed by m = 0..n_moe-1
    std::vector<int32_t> entry_of_src_blk; // [n_layer_total] -> index in entries, or -1

    ~llama_nemo_oracle_gpu() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }

    bool load(const char * path, ggml_backend_t backend, int32_t n_layer_total) {
        FILE * f = std::fopen(path, "rb");
        if (!f) {
            return false;
        }
        char magic[4] = {};
        uint32_t hdr[7] = {};
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "N10R", 4) != 0 ||
            std::fread(hdr, sizeof(uint32_t), 7, f) != 7 || hdr[0] != 1) {
            std::fclose(f);
            return false;
        }
        kind  = (int32_t) hdr[1];
        dim   = (int32_t) hdr[2];
        rank  = (int32_t) hdr[3];
        n_moe = (int32_t) hdr[4];
        if (dim <= 0 || n_moe <= 0 || (kind == 1 && rank <= 0)) {
            std::fclose(f);
            return false;
        }
        std::vector<int32_t> src_blks(n_moe), tgt_blks(n_moe);
        if (std::fread(src_blks.data(), sizeof(int32_t), n_moe, f) != (size_t) n_moe ||
            std::fread(tgt_blks.data(), sizeof(int32_t), n_moe, f) != (size_t) n_moe) {
            std::fclose(f);
            return false;
        }

        const size_t n_tensors = (size_t) n_moe * (kind == 1 ? 4 : 2);
        ggml_init_params params = { ggml_tensor_overhead() * n_tensors + 1024, nullptr, true };
        ctx = ggml_init(params);
        if (!ctx) {
            std::fclose(f);
            return false;
        }
        entries.resize(n_moe);
        entry_of_src_blk.assign(std::max(1, n_layer_total), -1);
        for (int32_t m = 0; m < n_moe; ++m) {
            auto & e = entries[m];
            e.src_blk = src_blks[m];
            e.tgt_blk = tgt_blks[m];
            e.scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
            e.bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
            if (kind == 1) {
                e.down = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim, rank);
                e.up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rank, dim);
            }
            // Skip m==0 when src_blk is non-MoE (e.g., blk 2) if another MoE layer owns it; map m>=1.
            if (m > 0 && e.src_blk >= 0 && e.src_blk < (int32_t) entry_of_src_blk.size()) {
                entry_of_src_blk[e.src_blk] = m;
            }
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            std::fclose(f);
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> tmp_f(dim);
        std::vector<uint16_t> tmp_h((size_t) dim * (size_t) std::max(1, rank));
        for (int32_t m = 0; m < n_moe; ++m) {
            auto & e = entries[m];
            float temp = 1.0f;
            if (std::fread(tmp_f.data(), sizeof(float), dim, f) != (size_t) dim) { std::fclose(f); return false; }
            ggml_backend_tensor_set(e.scale, tmp_f.data(), 0, (size_t) dim * sizeof(float));
            if (std::fread(tmp_f.data(), sizeof(float), dim, f) != (size_t) dim) { std::fclose(f); return false; }
            ggml_backend_tensor_set(e.bias, tmp_f.data(), 0, (size_t) dim * sizeof(float));
            if (std::fread(&temp, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
            if (kind == 1) {
                const size_t n_el = (size_t) dim * (size_t) rank;
                if (std::fread(tmp_h.data(), sizeof(uint16_t), n_el, f) != n_el) { std::fclose(f); return false; }
                ggml_backend_tensor_set(e.down, tmp_h.data(), 0, n_el * sizeof(uint16_t));
                if (std::fread(tmp_h.data(), sizeof(uint16_t), n_el, f) != n_el) { std::fclose(f); return false; }
                ggml_backend_tensor_set(e.up, tmp_h.data(), 0, n_el * sizeof(uint16_t));
            }
        }
        std::fclose(f);
        return true;
    }

    const layer_w * for_src_blk(int32_t src_blk) const {
        if (src_blk < 0 || src_blk >= (int32_t) entry_of_src_blk.size()) return nullptr;
        const int32_t m = entry_of_src_blk[src_blk];
        return m >= 0 ? &entries[m] : nullptr;
    }
};
