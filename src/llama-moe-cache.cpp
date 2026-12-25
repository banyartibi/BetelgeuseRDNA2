#include "llama-moe-cache.h"
#include "llama-moe-cache-lru.h"
#include "llama-nemochonk-trace.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-backend-prefix.h"
#include "gguf.h"
#include <cerrno>
#ifndef _WIN32
#include <fcntl.h>
#endif
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
#include "moe-pull.h"
#include <cuda_runtime_api.h>
#ifdef __linux__
#include "llama-nemo-pager.h"
#include "llama-nemo-oracle.h"
#endif
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
#include <immintrin.h>
#endif

#ifndef _WIN32
#include <sys/resource.h>
#endif

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
    #endif
#endif

namespace {

struct moe_q4o3_oracle {
    static constexpr uint32_t k_magic   = 0x334F3451u; // "Q4O3"
    static constexpr uint32_t k_version = 1u;
    static constexpr int32_t  k_max_tok = 8;

    struct head_weights {
        int32_t src_il = -1;
        int32_t tgt_il = -1;
        std::vector<int8_t>  w_i8;   // [n_expert, d_in]
        std::vector<float>   scale;  // [n_expert]
        std::vector<float>   bias;   // [n_expert]
        std::vector<int32_t> zp_i32; // [n_expert] = 128 * sum_k w_i8[r, k]
    };

    int32_t d_in = 0;
    int32_t n_expert = 0;
    int32_t lead_k = 1;
    float   tau = 0.45f;
    float   logit_tau = 0.0f;
    bool    use_avx_vnni = false;
    std::vector<head_weights> heads;

    bool load(const char * path, float tau_override) {
        FILE * fp = std::fopen(path, "rb");
        if (!fp) {
            LLAMA_LOG_WARN("%s: failed to open oracle file '%s'\n", __func__, path);
            return false;
        }
        uint32_t hdr_u32[6] = {};
        float    def_tau = 0.45f;
        uint32_t flags = 0;
        uint8_t  res[16] = {};
        const bool ok_hdr = std::fread(hdr_u32, sizeof(uint32_t), 6, fp) == 6 &&
                            std::fread(&def_tau, sizeof(float), 1, fp) == 1 &&
                            std::fread(&flags, sizeof(uint32_t), 1, fp) == 1 &&
                            std::fread(res, 1, sizeof(res), fp) == sizeof(res);
        if (!ok_hdr || hdr_u32[0] != k_magic || hdr_u32[1] != k_version || hdr_u32[4] == 0 || (hdr_u32[2] % 32) != 0) {
            std::fclose(fp);
            LLAMA_LOG_WARN("%s: invalid Q4O3 header in '%s'\n", __func__, path);
            return false;
        }
        d_in     = (int32_t) hdr_u32[2];
        n_expert = (int32_t) hdr_u32[3];
        const uint32_t n_tgt = hdr_u32[4];
        lead_k   = (int32_t) hdr_u32[5];
        tau      = tau_override > 0.0f ? std::clamp(tau_override, 0.01f, 0.99f) : std::clamp(def_tau, 0.01f, 0.99f);
        logit_tau = std::log(tau / (1.0f - tau));

        std::vector<int32_t> src_l(n_tgt), tgt_l(n_tgt);
        if (std::fread(src_l.data(), sizeof(int32_t), n_tgt, fp) != n_tgt ||
            std::fread(tgt_l.data(), sizeof(int32_t), n_tgt, fp) != n_tgt) {
            std::fclose(fp);
            return false;
        }
        heads.resize(n_tgt);
        for (uint32_t hi = 0; hi < n_tgt; ++hi) {
            auto & h = heads[hi];
            h.src_il = src_l[hi];
            h.tgt_il = tgt_l[hi];
            h.w_i8.resize((size_t) n_expert * d_in);
            h.scale.resize((size_t) n_expert);
            h.bias.resize((size_t) n_expert);
            h.zp_i32.resize((size_t) n_expert);
            if (std::fread(h.w_i8.data(), 1, h.w_i8.size(), fp) != h.w_i8.size() ||
                std::fread(h.scale.data(), sizeof(float), n_expert, fp) != (size_t) n_expert ||
                std::fread(h.bias.data(), sizeof(float), n_expert, fp) != (size_t) n_expert) {
                std::fclose(fp);
                return false;
            }
            for (int32_t r = 0; r < n_expert; ++r) {
                int32_t wsum = 0;
                const int8_t * wr = h.w_i8.data() + (size_t) r * d_in;
                for (int32_t k = 0; k < d_in; ++k) {
                    wsum += (int32_t) wr[k];
                }
                h.zp_i32[r] = 128 * wsum;
            }
        }
        std::fclose(fp);
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
        use_avx_vnni = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("fma");
#endif
        LLAMA_LOG_INFO("llama_moe_cache: loaded Q4O3 oracle '%s' (heads=%u, lead_k=%d, d_in=%d, tau=%.2f, avx_vnni=%d)\n",
                path, n_tgt, lead_k, d_in, tau, use_avx_vnni ? 1 : 0);
        return true;
    }

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    __attribute__((target("avx2,avxvnni,fma")))
    static inline int32_t hsum_epi32(__m256i v) {
        const __m128i lo = _mm256_castsi256_si128(v);
        const __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        return _mm_cvtsi128_si32(s);
    }

    __attribute__((target("avx2,avxvnni,fma")))
    static float quant_rmsnorm_u8_avx2(const float * __restrict__ src, uint8_t * __restrict__ dst, int n) {
        __m256 ssq = _mm256_setzero_ps();
        for (int i = 0; i < n; i += 8) {
            __m256 v = _mm256_loadu_ps(src + i);
            ssq = _mm256_fmadd_ps(v, v, ssq);
        }
        __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(ssq), _mm256_extractf128_ps(ssq, 1));
        s1 = _mm_hadd_ps(s1, s1);
        s1 = _mm_hadd_ps(s1, s1);
        const float inv_rms = 1.0f / std::sqrt(_mm_cvtss_f32(s1) / (float) n + 1e-6f);
        const __m256 v_inv_rms = _mm256_set1_ps(inv_rms);
        __m256 v_max = _mm256_setzero_ps();
        const __m256 v_sign = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), v_inv_rms);
            v_max = _mm256_max_ps(v_max, _mm256_andnot_ps(v_sign, v));
        }
        __m128 m1 = _mm_max_ps(_mm256_castps256_ps128(v_max), _mm256_extractf128_ps(v_max, 1));
        m1 = _mm_max_ps(m1, _mm_permute_ps(m1, 0x4E));
        m1 = _mm_max_ps(m1, _mm_permute_ps(m1, 0xB1));
        const float amax = std::max(1e-6f, _mm_cvtss_f32(m1));
        const float scale = amax / 127.0f;
        const __m256 v_inv_q = _mm256_set1_ps(127.0f * inv_rms / amax);
        const __m256 v_128 = _mm256_set1_ps(128.0f);
        for (int i = 0; i < n; i += 8) {
            const __m256i qi = _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(src + i), v_inv_q, v_128));
            alignas(32) int32_t tmp[8];
            _mm256_store_si256((__m256i *) tmp, qi);
            for (int j = 0; j < 8; ++j) {
                const int q = tmp[j];
                dst[i + j] = (uint8_t) (q < 0 ? 0 : (q > 255 ? 255 : q));
            }
        }
        return scale;
    }

    template <int TB>
    __attribute__((target("avx2,avxvnni,fma")))
    static void lin_vnni_max(const head_weights & h, const uint8_t * __restrict__ X_u8,
                             const float * __restrict__ act_sc, float * __restrict__ max_out, int K, int R) {
        const uint8_t * xp[TB];
        for (int t = 0; t < TB; ++t) {
            xp[t] = X_u8 + (size_t) t * K;
        }
        const int8_t * W = h.w_i8.data();
        const float * rs = h.scale.data();
        const int32_t * zp = h.zp_i32.data();
        const float * bias = h.bias.data();
        int r = 0;
        for (; r + 1 < R; r += 2) {
            const int8_t * w0 = W + (size_t) (r + 0) * K;
            const int8_t * w1 = W + (size_t) (r + 1) * K;
            __m256i a0[TB], a1[TB];
            for (int t = 0; t < TB; ++t) {
                a0[t] = _mm256_setzero_si256();
                a1[t] = _mm256_setzero_si256();
            }
            for (int k = 0; k < K; k += 32) {
                const __m256i wv0 = _mm256_loadu_si256((const __m256i *) (w0 + k));
                const __m256i wv1 = _mm256_loadu_si256((const __m256i *) (w1 + k));
                for (int t = 0; t < TB; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i *) (xp[t] + k));
                    a0[t] = _mm256_dpbusd_epi32(a0[t], xv, wv0);
                    a1[t] = _mm256_dpbusd_epi32(a1[t], xv, wv1);
                }
            }
            float m0 = -1e30f;
            float m1 = -1e30f;
            const float rs0 = rs[r + 0], rs1 = rs[r + 1];
            const float b0 = bias[r + 0], b1 = bias[r + 1];
            const int32_t z0 = zp[r + 0], z1 = zp[r + 1];
            for (int t = 0; t < TB; ++t) {
                m0 = std::max(m0, (float) (hsum_epi32(a0[t]) - z0) * (act_sc[t] * rs0) + b0);
                m1 = std::max(m1, (float) (hsum_epi32(a1[t]) - z1) * (act_sc[t] * rs1) + b1);
            }
            max_out[r + 0] = m0;
            max_out[r + 1] = m1;
        }
        for (; r < R; ++r) {
            const int8_t * wr = W + (size_t) r * K;
            __m256i acc[TB];
            for (int t = 0; t < TB; ++t) acc[t] = _mm256_setzero_si256();
            for (int k = 0; k < K; k += 32) {
                const __m256i wv = _mm256_loadu_si256((const __m256i *) (wr + k));
                for (int t = 0; t < TB; ++t) {
                    acc[t] = _mm256_dpbusd_epi32(acc[t], _mm256_loadu_si256((const __m256i *) (xp[t] + k)), wv);
                }
            }
            float m = -1e30f;
            for (int t = 0; t < TB; ++t) {
                m = std::max(m, (float) (hsum_epi32(acc[t]) - zp[r]) * (act_sc[t] * rs[r]) + bias[r]);
            }
            max_out[r] = m;
        }
    }
#endif

    void predict_max_logits(int32_t head_idx, const float * cur_f32, int n_tokens, float * max_out) const {
        const head_weights & h = heads[head_idx];
        uint8_t x_u8[k_max_tok * 2048];
        float act_sc[k_max_tok];
        std::vector<uint8_t> dyn_u8;
        uint8_t * u8_ptr = x_u8;
        if (d_in > 2048) {
            dyn_u8.resize((size_t) n_tokens * d_in);
            u8_ptr = dyn_u8.data();
        }
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
        if (use_avx_vnni) {
            for (int t = 0; t < n_tokens; ++t) {
                act_sc[t] = quant_rmsnorm_u8_avx2(cur_f32 + (size_t) t * d_in, u8_ptr + (size_t) t * d_in, d_in);
            }
            switch (n_tokens) {
                case 1: lin_vnni_max<1>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 2: lin_vnni_max<2>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 3: lin_vnni_max<3>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 4: lin_vnni_max<4>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 5: lin_vnni_max<5>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 6: lin_vnni_max<6>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 7: lin_vnni_max<7>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 8: lin_vnni_max<8>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                default: break;
            }
        }
#endif
        for (int t = 0; t < n_tokens; ++t) {
            const float * src = cur_f32 + (size_t) t * d_in;
            uint8_t * dst = u8_ptr + (size_t) t * d_in;
            double ssq = 0.0;
            for (int k = 0; k < d_in; ++k) ssq += (double) src[k] * src[k];
            const float inv_rms = 1.0f / std::sqrt((float) (ssq / d_in) + 1e-6f);
            float amax = 1e-6f;
            for (int k = 0; k < d_in; ++k) amax = std::max(amax, std::fabs(src[k] * inv_rms));
            act_sc[t] = amax / 127.0f;
            const float inv_q = 127.0f * inv_rms / amax;
            for (int k = 0; k < d_in; ++k) {
                const int q = (int) std::lrintf(src[k] * inv_q) + 128;
                dst[k] = (uint8_t) std::clamp(q, 0, 255);
            }
        }
        std::fill(max_out, max_out + n_expert, -1e30f);
        for (int t = 0; t < n_tokens; ++t) {
            const uint8_t * xt = u8_ptr + (size_t) t * d_in;
            for (int r = 0; r < n_expert; ++r) {
                const int8_t * wr = h.w_i8.data() + (size_t) r * d_in;
                int32_t acc = 0;
                for (int k = 0; k < d_in; ++k) acc += (int32_t) xt[k] * (int32_t) wr[k];
                const float v = (float) (acc - h.zp_i32[r]) * (act_sc[t] * h.scale[r]) + h.bias[r];
                max_out[r] = std::max(max_out[r], v);
            }
        }
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    using copy_stream_set_t           = void (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t);
    using copy_stream_record_t        = void (*)(ggml_backend_t);
    using wait_copy_stream_t          = void (*)(ggml_backend_t);
    using overlap_max_batch_t         = int (*)(ggml_backend_t, ggml_type);
    using copy_stream_record_pf_t     = void (*)(ggml_backend_t);
    using copy_stream_query_pf_t      = bool (*)(ggml_backend_t);
    using stream_record_t             = void (*)(ggml_backend_t, void *, bool);

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        copy_stream_set_t       copy_set          = nullptr;
        copy_stream_record_t    copy_record       = nullptr;
        wait_copy_stream_t      wait_copy         = nullptr;
        overlap_max_batch_t     overlap_max_batch = nullptr;
        copy_stream_record_pf_t pf_record         = nullptr;
        copy_stream_query_pf_t  pf_query          = nullptr;
        stream_record_t         stream_record     = nullptr;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views (permanent/unified bank in ctx/buf, split dynamic suffix in ctx_dyn/buf_dyn)
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        ggml_context_ptr ctx_dyn;
        ggml_backend_buffer_ptr buf_dyn;
        size_t buf_dyn_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of permanent slots (or all slots if !split_banks)
        std::vector<ggml_tensor *> dyn_banks; // device storage of replaceable dynamic slots if split_banks
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        std::vector<llama_moe_cache_scales> dyn_scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t perm_slots = 0;
        int32_t dyn_slots = 0;
        int32_t max_slots = 0;
        int32_t max_cold_layer = 0;
        moe_cache_lru lru;
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
        ggml_backend_buffer_ptr directory;
#endif
        std::vector<std::vector<int32_t>> canonical_slots;
    };

    struct layer {
        int32_t ig = -1;                      // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;     // I32 [1, n_expert] in host memory (or dynamic map if split_banks)
        ggml_tensor * slot_map_perm = nullptr;// I32 [1, n_expert] resident on GPU for constant permanent slots if split_banks
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        bool compact_fill = false;
        ggml_tensor * slot_map_fill = nullptr;// I32 [1, n_expert] fill slots when overlapping hits and transfers
        ggml_tensor * cpu_map  = nullptr;     // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;     // experts set in cpu_map
        bool     has_fills          = false;
        bool     fill_dirty         = true;
        int32_t  overlap_max_tokens = 1;
        uint32_t cpu_acc = 0;                 // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                   // experts selected per token by the graph, set by build_lookup
        int32_t cold_count = 0;
        uint64_t telemetry_token_refs = 0;
        uint64_t telemetry_hits = 0;
        uint64_t telemetry_misses = 0;
        uint64_t telemetry_cpu_misses = 0;
        uint64_t telemetry_h2d_bytes = 0;
        uint64_t telemetry_exposed_wait_us = 0;
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
        moe_pull_layer pull{};
        ggml_cuda_custom_dispatch dispatch{};
#endif
        std::vector<int32_t> host_index;
        std::vector<ggml_backend_buffer_ptr> backing;
        std::vector<ggml_tensor *> experts;   // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        int32_t oracle_head = -1;
        int32_t oracle_tgt  = -1;
        mutable std::unordered_map<const ggml_tensor *, ggml_tensor *> cur_of_lookup;
        std::vector<moe_cache_lru::fill> pf_inflight;
        mutable int32_t       nemo_pred_tgt    = -1;
        mutable ggml_tensor * nemo_pred_ids    = nullptr;
        mutable ggml_tensor * nemo_pred_scores = nullptr;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the permanent/unified bank used in place of the host experts
        ggml_tensor * dyn_cached = nullptr; // view of the dynamic bank when split_banks is active
        llama_moe_cache_scales scales;
        llama_moe_cache_scales dyn_scales = {};
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    enum class cold_backing_mode { PIN, FILE, TIER1 };

    int32_t n_expert_used;
    bool no_alloc = false;
    bool overlap_enabled = true;
    bool nemo_single_pass = false;
    bool nemo_batch = false;
    bool fixed_layout = false;
    bool split_banks = false;
    size_t vmm_page = 0;
    using vmm_page_t = size_t (*)(ggml_backend_buffer_type_t);
    using vmm_alloc_t = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t, size_t, size_t);
    using vmm_resize_t = bool (*)(ggml_backend_buffer_t, size_t);
    vmm_alloc_t vmm_alloc = nullptr;
    vmm_resize_t vmm_resize = nullptr;
    std::vector<ggml_backend_buffer_ptr> vmm_buffers;

    size_t bank_bytes(const ggml_tensor * w, int32_t slots) const {
        return GGML_PAD(w->nb[2]*slots, vmm_page);
    }
    bool device_pull = false;
    int32_t decode_min_dyn = 0;
    cold_backing_mode backing_mode = cold_backing_mode::PIN;
    size_t backing_pin_mib = 400;
    int32_t hot_per_layer = 100;
    std::vector<uint8_t> layout_order;
    std::vector<uint8_t> tier1_layout_order;

    static std::vector<uint8_t> load_layout_file(const char * path, const char * err_msg) {
        std::ifstream file(path, std::ios::binary);
        std::vector<uint8_t> order(40*256);
        if (!file.read((char *) order.data(), order.size()) || file.peek() != EOF) {
            throw std::runtime_error(err_msg);
        }
        for (int32_t il = 0; il < 40; ++il) {
            std::array<bool, 256> seen{};
            for (int32_t i = 0; i < 256; ++i) {
                const uint8_t e = order[il*256 + i];
                if (seen[e]) {
                    throw std::runtime_error("duplicate expert in placement");
                }
                seen[e] = true;
            }
        }
        return order;
    }

    struct selective_backing {
        ggml_backend_buffer_ptr stage_buf;
        size_t stage_slots = 0;
        size_t expert_bytes = 0;
        std::array<size_t, 3> proj_bytes{};
        std::array<size_t, 3> proj_off{};
        uint8_t * stage_base = nullptr;
        mutable size_t stage_cursor = 0;
        mutable std::vector<void *> stage_ev;
        mutable std::vector<uint8_t> stage_busy;
        mutable size_t stage_copies = 0;
        mutable size_t stage_waits = 0;

        // opt-in buffered pread fills (BEL_EXPERT_FILE_PREAD=1 + BEL_EXPERT_GGUF_PATH):
        // per (layer, projection) shard fd + absolute slice base, indexed like moe_pager
        bool file_pread = false;
        struct pread_src { int fd = -1; uint64_t base = 0; };
        std::array<std::array<pread_src, 3>, 40> pread_tab{};
        std::vector<int> pread_fds;

        bool pread_full(int fd, uint8_t * dst, size_t bytes, uint64_t off) const {
#ifndef _WIN32
            size_t done = 0;
            while (done < bytes) {
                const ssize_t r = ::pread(fd, dst + done, bytes - done, (off_t) (off + done));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    return false;
                }
                done += (size_t) r;
            }
            return true;
#else
            GGML_UNUSED(fd); GGML_UNUSED(dst); GGML_UNUSED(bytes); GGML_UNUSED(off);
            return false;
#endif
        }
        void pread_close() {
            for (int fd : pread_fds) {
#ifndef _WIN32
                ::close(fd);
#endif
            }
            pread_fds.clear();
            file_pread = false;
        }

        ggml_backend_buffer_ptr tier1_buf;
        size_t tier1_slots = 0;
        uint8_t * tier1_base = nullptr;
        mutable std::vector<int32_t> tier1_slot_of; // [40*256], -1 if uncached
        mutable std::vector<int32_t> tier1_key_of;  // [tier1_slots], -1 if empty
        mutable std::vector<int32_t> tier1_prev;
        mutable std::vector<int32_t> tier1_next;
        mutable int32_t tier1_head = -1;
        mutable int32_t tier1_tail = -1;
        mutable std::vector<void *> tier1_ev;
        mutable std::vector<uint8_t> tier1_busy;
        mutable size_t tier1_hits = 0;
        mutable size_t tier1_misses = 0;
        mutable size_t tier1_evicts = 0;
        mutable size_t tier1_admits = 0;
        mutable size_t tier1_protected_hits = 0;
        size_t tier1_protected = 0;
        int tier1_admit_after = 2;
        mutable std::vector<uint8_t> tier1_count; // per-expert miss counts for probationary admission

        // opt-in transfer timing (BEL_EXPERT_BACKING_TIMING=1): aggregates only, no per-fill logging
        bool timing = false;
        mutable uint64_t tm_fills = 0;
        mutable uint64_t tm_memcpy_ns = 0;
        mutable uint64_t tm_memcpy_bytes = 0;
        mutable uint64_t tm_wait_ns = 0;
        mutable uint64_t tm_enqueue_ns = 0;
        mutable uint64_t tm_minor_faults = 0;
        mutable uint64_t tm_major_faults = 0;

        static uint64_t tm_now_ns() {
            return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        }
        static void tm_faults(long & minor, long & major) {
#ifndef _WIN32
            struct rusage ru {};
            if (getrusage(RUSAGE_SELF, &ru) == 0) {
                minor = ru.ru_minflt;
                major = ru.ru_majflt;
                return;
            }
#endif
            minor = 0;
            major = 0;
        }

        uint8_t * stage_ptr(size_t s, size_t ip) const {
            return stage_base + s*expert_bytes + proj_off[ip];
        }
        uint8_t * tier1_ptr(int32_t s, size_t ip) const {
            return tier1_base + (size_t) s*expert_bytes + proj_off[ip];
        }
        void touch(int32_t s) const {
            if ((size_t) s < tier1_protected) return;
            if (s == tier1_tail) return;
            if (tier1_prev[s] >= 0) tier1_next[tier1_prev[s]] = tier1_next[s];
            else tier1_head = tier1_next[s];
            if (tier1_next[s] >= 0) tier1_prev[tier1_next[s]] = tier1_prev[s];
            else tier1_tail = tier1_prev[s];
            tier1_prev[s] = tier1_tail;
            tier1_next[s] = -1;
            if (tier1_tail >= 0) tier1_next[tier1_tail] = s;
            else tier1_head = s;
            tier1_tail = s;
        }
        void wait_slot(const device & d, void * ev, uint8_t & busy, size_t * waits = nullptr) const {
            if (!busy) return;
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
            if (ev != nullptr) {
                if (waits && cudaEventQuery((cudaEvent_t) ev) == cudaErrorNotReady) {
                    (*waits)++;
                }
                cudaEventSynchronize((cudaEvent_t) ev);
            } else
#endif
            {
                if (waits) (*waits)++;
                ggml_backend_synchronize(d.backend);
            }
            busy = 0;
        }
        void record_slot(const device & d, void * ev, uint8_t & busy, bool use_copy_stream) const {
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
            if (ev != nullptr && d.stream_record != nullptr) {
                d.stream_record(d.backend, ev, use_copy_stream);
                busy = 1;
                return;
            }
#else
            GGML_UNUSED(ev);
            GGML_UNUSED(use_copy_stream);
#endif
            ggml_backend_synchronize(d.backend);
            busy = 0;
        }
        int32_t victim() const {
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
            int32_t s = tier1_head;
            for (int probe = 0; probe < 8 && s >= 0; ++probe, s = tier1_next[s]) {
                if (!tier1_busy[s] || (tier1_ev[s] != nullptr && cudaEventQuery((cudaEvent_t) tier1_ev[s]) == cudaSuccess)) {
                    return s;
                }
            }
#endif
            return tier1_head;
        }
        void release_events() {
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
            for (size_t s = 0; s < stage_ev.size(); ++s) {
                if (stage_ev[s]) {
                    cudaEventSynchronize((cudaEvent_t) stage_ev[s]);
                    cudaEventDestroy((cudaEvent_t) stage_ev[s]);
                    stage_ev[s] = nullptr;
                }
                stage_busy[s] = 0;
            }
            for (size_t s = 0; s < tier1_ev.size(); ++s) {
                if (tier1_ev[s]) {
                    cudaEventSynchronize((cudaEvent_t) tier1_ev[s]);
                    cudaEventDestroy((cudaEvent_t) tier1_ev[s]);
                    tier1_ev[s] = nullptr;
                }
                tier1_busy[s] = 0;
            }
#endif
        }
    };
    selective_backing sel_back;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part
    std::unordered_map<const ggml_tensor *, int32_t> layer_of_fill;

    std::vector<int32_t> ids;
    ggml_backend_buffer_ptr buf_ids_pin;
    int32_t * ids_pin = nullptr;
    size_t ids_pin_cap = 0;
    ggml_backend_buffer_ptr buf_cur_pin;
    float * cur_pin = nullptr;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
    std::unique_ptr<llama_nemo_pager> pager;
    std::unique_ptr<llama_nemo_oracle_gpu> nemo_oracle;
    float nemo_oracle_tau = 0.35f;
    int32_t nemo_oracle_budget = 4;
    std::array<int32_t, 10> nemo_pred_ids_buf{};
    std::array<float, 10> nemo_pred_sc_buf{};
#endif
    size_t nemo_host_hits = 0;
    size_t nemo_saves = 0;
    size_t nemo_read_bytes = 0;

    struct oracle_stats {
        size_t calls      = 0;
        size_t prefetched = 0;
        size_t hits       = 0;
        size_t bytes      = 0;
        double cpu_us     = 0.0;
    };
    moe_q4o3_oracle oracle;
    bool oracle_enabled     = false;
    bool oracle_sync        = false;
    int32_t oracle_min_tok  = 1;
    int32_t oracle_max_pf   = 8;
    oracle_stats stats_oracle;
    std::vector<std::pair<float, int32_t>> pf_cand;
    std::vector<int32_t> pf_selected;
    std::vector<moe_cache_lru::fill> pf_fills;
    std::vector<int32_t> pf_still_copying;

    mutable std::mutex pf_mu;
    mutable std::condition_variable pf_cv;
    std::thread pf_thread;
    bool pf_stop    = false;
    bool pf_busy    = false;
    int32_t pf_head = -1;
    int32_t pf_src_il = -1;
    int32_t pf_tgt_il = -1;
    int32_t pf_n_tok  = 0;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;
    bool telemetry_enabled = false;
    FILE * nemo_prof_fp = nullptr;
    bool nemo_prof_first = true;
    uint64_t nemo_last_copy_end_ns = 0;
    uint64_t nemo_sum_d2h_sync_ns = 0;
    uint64_t nemo_sum_plan_ns = 0;
    uint64_t nemo_sum_fill_upload_ns = 0;
    uint64_t nemo_sum_wait_ns = 0;
    uint64_t nemo_sum_between_ns = 0;
    uint64_t nemo_sum_phys_read_bytes = 0;
    uint64_t nemo_sum_minor_faults = 0;
    uint64_t nemo_sum_major_faults = 0;
    uint64_t nemo_lookups = 0;
    uint64_t nemo_hits = 0;
    uint64_t nemo_misses = 0;
    uint64_t nemo_h2d_bytes = 0;

    static uint64_t read_proc_io_bytes() {
#ifndef _WIN32
        std::ifstream f("/proc/self/io");
        std::string k;
        uint64_t v = 0;
        while (f >> k >> v) {
            if (k == "read_bytes:") return v;
        }
#endif
        return 0;
    }

    static uint64_t now_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), no_alloc(no_alloc), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        const char * layout = std::getenv("BEL_EXPERT_LAYOUT");
        fixed_layout = model.arch == LLM_ARCH_QWEN4EXP && layout && *layout;
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
        const char * pull = std::getenv("BEL_EXPERT_PULL");
        device_pull = fixed_layout && pull && !std::strcmp(pull, "1");
#endif
        if (fixed_layout && (cpu_share != 0 || std::getenv("BEL_QWEN4_ORACLE") || model.n_devices() != 1 ||
                model.hparams.n_layer() != 40 || n_expert_used != 8 || model.hparams.n_expert != 256)) {
            throw std::runtime_error("expert layout requires single-device Qwen4 35B with GPU-only computation and no oracle");
        }
        {
            const char * split_env = std::getenv("BEL_EXPERT_SPLIT_BANK");
            const char * d_env = std::getenv("BEL_QSA_DIRECT");
            const char * gh_env = std::getenv("BEL_QSA_GPU_HISTORY_MIB");
            const char * gov_env = std::getenv("BEL_MEM_GOVERNOR");
            const bool elastic_req = (d_env && std::strcmp(d_env, "1") == 0) ||
                                     (gh_env && *gh_env && std::strcmp(gh_env, "0") != 0) ||
                                     (gov_env && std::strcmp(gov_env, "1") == 0);
            split_banks = fixed_layout && !device_pull && (split_env ? std::strcmp(split_env, "0") != 0 : elastic_req);
            if (const char * dec_min_env = std::getenv("BEL_EXPERT_DECODE_MIN_DYN"); dec_min_env && *dec_min_env) {
                char * end = nullptr;
                const long parsed = std::strtol(dec_min_env, &end, 10);
                if (end == dec_min_env || *end != '\0' || parsed < n_expert_used || parsed > model.hparams.n_expert) {
                    throw std::runtime_error("invalid BEL_EXPERT_DECODE_MIN_DYN");
                }
                decode_min_dyn = (int32_t) parsed;
            }
        }
        if (fixed_layout) {
            if (const char * pin_env = std::getenv("BEL_EXPERT_BACKING_PIN_MIB"); pin_env && *pin_env) {
                char * end = nullptr;
                const long parsed = std::strtol(pin_env, &end, 10);
                if (end == pin_env || *end != '\0' || parsed < 0) {
                    throw std::runtime_error("invalid BEL_EXPERT_BACKING_PIN_MIB");
                }
                backing_pin_mib = (size_t) parsed;
            }
            const char * back_env = std::getenv("BEL_EXPERT_BACKING");
            if (back_env && *back_env) {
                if (!std::strcmp(back_env, "pin")) {
                    backing_mode = cold_backing_mode::PIN;
                } else if (!std::strcmp(back_env, "file")) {
                    backing_mode = cold_backing_mode::FILE;
                } else if (!std::strcmp(back_env, "tier1")) {
                    backing_mode = backing_pin_mib > 0 ? cold_backing_mode::TIER1 : cold_backing_mode::FILE;
                } else {
                    throw std::runtime_error("invalid BEL_EXPERT_BACKING (expected pin, file or tier1)");
                }
            } else {
                backing_mode = device_pull ? cold_backing_mode::PIN :
                    (backing_pin_mib > 0 ? cold_backing_mode::TIER1 : cold_backing_mode::FILE);
            }
            if (device_pull && backing_mode != cold_backing_mode::PIN) {
                throw std::runtime_error("BEL_EXPERT_PULL requires BEL_EXPERT_BACKING=pin");
            }
            if (const char * tm_env = std::getenv("BEL_EXPERT_BACKING_TIMING"); tm_env && *tm_env && std::strcmp(tm_env, "0") != 0) {
                sel_back.timing = true;
            }
            if (const char * hot_env = std::getenv("BEL_EXPERT_HOT_PER_LAYER"); hot_env && *hot_env) {
                char * end = nullptr;
                const long parsed = std::strtol(hot_env, &end, 10);
                if (end == hot_env || *end != '\0' || parsed < 0 || parsed > (long) model.hparams.n_expert) {
                    throw std::runtime_error("invalid BEL_EXPERT_HOT_PER_LAYER");
                }
                hot_per_layer = (int32_t) parsed;
            }
            layout_order = load_layout_file(layout, "expected 40 x 256 bytes of expert placement data");
            if (const char * t1_layout = std::getenv("BEL_EXPERT_TIER1_LAYOUT"); t1_layout && *t1_layout) {
                tier1_layout_order = load_layout_file(t1_layout, "expected 40 x 256 bytes of Tier-1 expert placement data");
            }
        }
        telemetry_enabled = std::getenv("BEL_EXEC_TELEMETRY_JSONL") != nullptr && *std::getenv("BEL_EXEC_TELEMETRY_JSONL") != '\0';
        if (const char * np = std::getenv("BEL_NEMO_PROFILE"); np != nullptr && *np != '\0') {
            nemo_prof_fp = std::fopen(np, "w");
            if (nemo_prof_fp) {
                std::fprintf(nemo_prof_fp, "{\"lookups\":[\n");
            }
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
                d.copy_set          = (copy_stream_set_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_tensor_copy_stream_async");
                d.copy_record       = (copy_stream_record_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_record");
                d.wait_copy         = (wait_copy_stream_t)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_wait_copy_stream");
                d.overlap_max_batch = (overlap_max_batch_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_cache_overlap_max_batch");
                d.pf_record         = (copy_stream_record_pf_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_record_prefetch");
                d.pf_query          = (copy_stream_query_pf_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_query_prefetch");
                d.stream_record     = (stream_record_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_stream_record");
            }
        }
        if (const char * ov = getenv("BEL_MOE_CACHE_OVERLAP"); ov != nullptr && *ov != '\0') {
            overlap_enabled = atoi(ov) != 0;
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return (!fixed_layout || g.layers.size() < 10) && g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (fixed_layout && (groups.size() != 4 || std::any_of(groups.begin(), groups.end(), [](const group & g) {
                return g.layers.size() != 10 || g.ref.size() != 3 || g.ref[0]->type != GGML_TYPE_IQ4_XS ||
                        g.ref[1]->type != GGML_TYPE_IQ4_XS || g.ref[2]->type != GGML_TYPE_Q4_K || g.n_scalar ||
                        g.host_bytes != 4160ULL*1024*1024;
            }))) {
            throw std::runtime_error("expert layout requires 40 mapped IQ4_XS/IQ4_XS/Q4_K layers");
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        const char * vmm = std::getenv("BEL_EXPERT_VMM");
        if (split_banks && !no_alloc && vmm && std::strcmp(vmm, "1") == 0) {
            const auto & d = devices.front();
            const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
            auto page = (vmm_page_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_page");
            vmm_alloc = (vmm_alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_alloc");
            vmm_resize = (vmm_resize_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_resize");
            vmm_page = page ? page(d.buft) : 0;
            if (!vmm_page || !vmm_alloc || !vmm_resize || devices.size() != 1) {
                throw std::runtime_error("BEL_EXPERT_VMM requires one CUDA device with VMM");
            }
            split_banks = false; // One slot space for both mappings.
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_perm_size = [&](const group & g) {
            if (!split_banks) return size_t(0);
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(g.perm_slots + 2), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(g.perm_slots + 2), alignment);
                    }
                }
            }
            res += g.layers.size()*GGML_PAD(g.ref[0]->ne[2]*sizeof(int32_t), alignment);
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };
        auto alloc_dyn_size = [&](const group & g, int32_t dyn_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            const int32_t extra = split_banks ? 2 : 1;
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(dyn_slots + n_zero + extra), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(dyn_slots + n_zero + extra), alignment);
                    }
                }
            }
            if (!split_banks) {
                res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            }
            return res;
        };
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            if (vmm_page) {
                size_t res = 0;
                for (const auto * w : g.ref) {
                    res += bank_bytes(w, n_slots + 1);
                }
                return res;
            }
            if (!split_banks) {
                return alloc_dyn_size(g, n_slots);
            }
            const int32_t d_slots = std::max<int32_t>(0, n_slots - g.perm_slots);
            return alloc_perm_size(g) + alloc_dyn_size(g, d_slots);
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        std::vector<size_t> n_tensors_dyn(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            g.max_slots = (int32_t) g.layers.size()*n_expert;
            if (fixed_layout) {
                g.perm_slots = (int32_t) g.layers.size()*hot_per_layer;
                g.max_cold_layer = 0;
                for (int32_t il : g.layers) {
                    layers[il].cold_count = n_expert - hot_per_layer;
                    g.max_cold_layer = std::max(g.max_cold_layer, layers[il].cold_count);
                }
            } else {
                g.perm_slots = 0;
                g.max_cold_layer = n_expert;
                for (int32_t il : g.layers) {
                    layers[il].cold_count = n_expert;
                }
            }
            while (g.n_slots < g.max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (fixed_layout) {
                const int32_t prefill_min_dyn = std::max<int32_t>(g.max_cold_layer > 0 ? n_expert_used : 0, g.max_cold_layer);
                const int32_t eff_min_dyn = decode_min_dyn > 0 ? std::min(decode_min_dyn, prefill_min_dyn) : prefill_min_dyn;
                const int32_t min_slots = g.perm_slots + eff_min_dyn;
                if (g.n_slots < min_slots) {
                    throw std::runtime_error("expert bank needs " + std::to_string(g.perm_slots) +
                        " permanent and at least " + std::to_string(eff_min_dyn) +
                        " replaceable slots (got " + std::to_string(g.n_slots) + ")");
                }
                g.dyn_slots = g.n_slots - g.perm_slots;
            } else {
                g.dyn_slots = g.n_slots;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                g.dyn_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            if (model.arch == LLM_ARCH_NEMOCHONK) {
                const char * seed_env = std::getenv("BEL_NEMO_PREFILL_SEED");
                if (seed_env && std::atoi(seed_env) != 0) {
                    g.lru.seed_protect = true;
                    LLAMA_LOG_INFO("%s: prefill-seeded expert residency enabled\n", __func__);
                }
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            if (vmm_page && n_scales) {
                throw std::runtime_error("BEL_EXPERT_VMM requires unscaled expert tensors");
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            if (split_banks) {
                n_tensors[g.id] += g.layers.size(); // permanent GPU slot maps
                n_tensors_dyn[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size());
            }
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 4 : 2); // slot maps, fill map, and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
            if (n_tensors_dyn[id] > 0) {
                devices[id].ctx_dyn = init_ctx(n_tensors_dyn[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            ggml_context * ctx_dyn = devices[g.id].ctx_dyn.get();
            const int32_t base_slots = split_banks ? g.perm_slots + 2 : g.n_slots + n_zero + 1;
            const int32_t base_view_slots = split_banks ? g.perm_slots + 1 : g.n_slots + n_zero;
            const int32_t dyn_bank_slots = g.dyn_slots + n_zero + 2;
            const int32_t dyn_view_slots = g.dyn_slots + n_zero + 1;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], base_slots);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, split_banks ? "moe_cache.perm.%zu.%s" : "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], base_slots);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
                if (split_banks) {
                    ggml_tensor * dyn_bank = ggml_new_tensor_3d(ctx_dyn, t->type, t->ne[0], t->ne[1], dyn_bank_slots);
                    GGML_ASSERT(dyn_bank->nb[2] == t->nb[2]);
                    ggml_format_name(dyn_bank, "moe_cache.dyn.%zu.%s", ig, t->name);
                    g.dyn_banks.push_back(dyn_bank);
                    llama_moe_cache_scales dyn_s = {};
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_rows[ip][k] > 0) {
                            dyn_s[k] = ggml_new_tensor_2d(ctx_dyn, GGML_TYPE_F32, g.scale_rows[ip][k], dyn_bank_slots);
                            ggml_format_name(dyn_s[k], "moe_cache.dyn.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        }
                    }
                    g.dyn_scale_banks.push_back(dyn_s);
                }
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], base_view_slots, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, split_banks ? "moe_cache.perm.%s" : "moe_cache.%s", l.experts[ip]->name);
                    ggml_tensor * dyn_cached = nullptr;
                    if (split_banks) {
                        ggml_tensor * dbank = g.dyn_banks[ip];
                        dyn_cached = ggml_view_3d(ctx_dyn, dbank, dbank->ne[0], dbank->ne[1], dyn_view_slots, dbank->nb[1], dbank->nb[2], 0);
                        ggml_format_name(dyn_cached, "moe_cache.dyn.%s", l.experts[ip]->name);
                    }
                    llama_moe_cache_scales bound = scales[ip];
                    llama_moe_cache_scales dyn_bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                                dyn_bound[k] = bound[k];
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, base_view_slots, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, base_view_slots, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                        if (split_banks && g.dyn_scale_banks[ip][k] != nullptr) {
                            ggml_tensor * dsbank = g.dyn_scale_banks[ip][k];
                            dyn_bound[k] = rows == 1 ? ggml_view_1d(ctx_dyn, dsbank, dyn_view_slots, 0) :
                                ggml_view_2d(ctx_dyn, dsbank, rows, dyn_view_slots, dsbank->nb[1], 0);
                            ggml_format_name(dyn_bound[k], "moe_cache.dyn.%s", scale->name);
                        }
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, dyn_cached, bound, dyn_bound };
                }
                if (split_banks) {
                    l.slot_map_perm = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_perm, "moe_cache.slot_map_perm-%d", il);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                l.slot_map_fill = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map_fill, "moe_cache.slot_map_fill-%d", il);
                layer_of_fill[l.slot_map_fill] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_fill), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            if (vmm_page) {
                device & d = devices[g.id];
                for (auto * bank : g.banks) {
                    const size_t prefix = bank_bytes(bank, g.perm_slots);
                    const size_t bytes = bank_bytes(bank, g.n_slots + 1);
                    auto & buf = vmm_buffers.emplace_back(vmm_alloc(d.buft, prefix, bytes, bank_bytes(bank, g.max_slots + 1)));
                    if (!buf || ggml_backend_tensor_alloc(buf.get(), bank, ggml_backend_buffer_get_base(buf.get())) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("failed to allocate VMM expert bank");
                    }
                    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    ggml_backend_buffer_clear(buf.get(), 0);
                    d.buf_size += prefix;
                    d.buf_dyn_size += bytes - prefix;
                }
                for (int32_t il : g.layers) {
                    for (const auto * w : layers[il].experts) {
                        if (ggml_backend_view_init(bindings.at(w).cached) != GGML_STATUS_SUCCESS) {
                            throw std::runtime_error("failed to initialize VMM expert view");
                        }
                    }
                }
            } else if (split_banks) {
                devices[g.id].buf_size += alloc_perm_size(g);
                devices[g.id].buf_dyn_size += alloc_dyn_size(g, g.dyn_slots);
            } else {
                devices[g.id].buf_size += alloc_size(g, g.n_slots);
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (d.ctx && !vmm_page) {
                d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, split_banks ? "MoE cache perm" : "MoE cache");
                if (!no_alloc) {
                    ggml_backend_buffer_clear(d.buf.get(), 0);
                    d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
                }
            }
            if (d.ctx_dyn) {
                d.buf_dyn = llama_memory_bufs::alloc_buf(d.ctx_dyn.get(), d.buft, no_alloc, "MoE cache dyn");
                if (!no_alloc) {
                    ggml_backend_buffer_clear(d.buf_dyn.get(), 0);
                    d.buf_dyn_size = ggml_backend_buffer_get_size(d.buf_dyn.get());
                }
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
                for (const auto & banks : g.dyn_scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                g.canonical_slots.resize(model.layers.size());
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.canonical_slots[il].assign(layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = g.canonical_slots[il].data();
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                    }
                }
            }
            if (auto * hbuft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[0].backend))) {
                const size_t cap = (size_t) max_batch * n_expert_used;
                if (auto * b = ggml_backend_buft_alloc_buffer(hbuft, std::max<size_t>(cap * sizeof(int32_t), 4096))) {
                    buf_ids_pin.reset(b);
                    ids_pin = (int32_t *) ggml_backend_buffer_get_base(b);
                    ids_pin_cap = cap;
                }
            }
            if (fixed_layout) {
                init_layout();
            }
            init_oracle(model);
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
            const char * budget = std::getenv("BEL_NEMO_VICTIM_MIB");
            if (model.arch == LLM_ARCH_NEMOCHONK && budget && std::atoi(budget) > 0) {
                const auto & g = groups.front();
                if (groups.size() != 1 || devices.size() != 1 || fixed_layout || cpu_share || oracle_enabled ||
                    g.ref.size() != 2 || g.lru.n_expert != 512 || !devices.front().copy_set) {
                    throw std::runtime_error("Nemo victim cache requires a single CUDA expert pool");
                }
                pager = std::make_unique<llama_nemo_pager>();
                pager->offsets.resize(layers.size());
                for (int il : g.layers) {
                    for (size_t i = 0; i < 2; ++i) {
                        const auto * w = layers[il].experts[i];
                        pager->fd = model.nemo_expert_file(w, pager->offsets[il][i]);
                        if (pager->fd < 0 || w->type != GGML_TYPE_MXFP4 || w->nb[2] != pager->projection ||
                            !ggml_is_contiguous(w) || g.scale_banks[i][0] || g.scale_banks[i][1]) {
                            throw std::runtime_error("Nemo pager requires a single mmap GGUF with native MXFP4 pairs");
                        }
                    }
                }
                pager->init(std::atoi(budget), g.lru, g.banks);
                const char * opath = std::getenv("BEL_NEMO_ORACLE");
                if (opath && *opath) {
                    auto no = std::make_unique<llama_nemo_oracle_gpu>();
                    if (no->load(opath, devices.front().backend, (int32_t) layers.size())) {
                        const char * otau = std::getenv("BEL_NEMO_ORACLE_TAU");
                        const char * obud = std::getenv("BEL_NEMO_ORACLE_BUDGET");
                        nemo_oracle_tau = otau ? std::strtof(otau, nullptr) : 0.35f;
                        nemo_oracle_budget = obud ? std::max(1, std::min(10, std::atoi(obud))) : 4;
                        LLAMA_LOG_INFO("Nemo oracle: loaded %s (kind=%d rank=%d n_moe=%d tau=%.3f budget=%d)\n",
                                opath, no->kind, no->rank, no->n_moe, nemo_oracle_tau, nemo_oracle_budget);
                        nemo_oracle = std::move(no);
                    } else {
                        LLAMA_LOG_WARN("Nemo oracle: failed to load %s\n", opath);
                    }
                }
                const char * single = std::getenv("BEL_NEMO_SINGLE_PASS");
                nemo_single_pass = single && std::atoi(single) != 0;
                const char * batch = std::getenv("BEL_NEMO_BATCH");
                nemo_batch = batch && std::atoi(batch) != 0;
                buf_host_size += pager->bytes;
            }
#endif
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
            if (d.buf_dyn) {
                ggml_backend_buffer_set_usage(d.buf_dyn.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB%s for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), (d.buf_size + d.buf_dyn_size)/1024.0/1024.0,
                vmm_page ? " (VMM)" : split_banks ? " (split perm+dyn)" : "", d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    bool reclaim_enabled() const {
        const char * reclaim = std::getenv("BEL_EXPERT_LAYOUT_RECLAIM");
        return !reclaim || std::strcmp(reclaim, "0") != 0;
    }

    size_t reclaim_expert_interior(const layer & l, int32_t e) const {
#ifdef _POSIX_MAPPED_FILES
        const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
        size_t dropped = 0;
        for (const ggml_tensor * w : l.experts) {
            const size_t bytes = w->nb[2];
            const uintptr_t raw = (uintptr_t) w->data + (size_t) e*bytes;
            const uintptr_t beg = (raw + page - 1) & ~(page - 1);
            const uintptr_t end = (raw + bytes) & ~(page - 1);
            if (end > beg && madvise((void *) beg, end - beg, MADV_DONTNEED) == 0) {
                dropped += end - beg;
            }
        }
        return dropped;
#else
        GGML_UNUSED(l);
        GGML_UNUSED(e);
        return 0;
#endif
    }

    // The layout is an expert permutation per layer. It affects placement only.
    void init_layout() {
        const int32_t hot = hot_per_layer;
        size_t total_cold = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            auto * buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            if (!buft) throw std::runtime_error("expert layout needs pinned memory");
            int32_t fixed = 0;
            for (int32_t il : g.layers) {
                if (il < 0 || il >= 40) throw std::runtime_error("unexpected expert layer");
                auto & l = layers[il];
                l.host_index.assign(256, -1);
                for (int32_t i = 0; i < 256; ++i) {
                    const int32_t e = layout_order[il*256 + i];
                    if (i < hot) {
                        g.lru.slot_map[il][e] = fixed;
                        g.lru.key_of[fixed++] = g.lru.make_key(il, e);
                    }
                }
                int32_t cold = 0;
                for (int32_t e = 0; e < 256; ++e) {
                    if (g.lru.slot_map[il][e] == g.lru.empty) l.host_index[e] = cold++;
                }
                GGML_ASSERT(cold == l.cold_count);
                total_cold += (size_t) cold;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const auto * w = l.experts[ip];
                    const size_t bytes = w->nb[2];
                    if (!ggml_is_contiguous(w) || w->ne[2] != 256 || bytes > 1024*1024 || !bytes) {
                        throw std::runtime_error("invalid expert tensor for placement");
                    }
                    if (backing_mode == cold_backing_mode::PIN) {
                        if (cold > 0) {
                            l.backing.emplace_back(ggml_backend_buft_alloc_buffer(buft, cold*bytes));
                            if (!l.backing.back()) throw std::runtime_error("cannot allocate cold expert backing");
                            buf_host_size += ggml_backend_buffer_get_size(l.backing.back().get());
                        }
                        auto * base = l.backing.empty() ? nullptr : (uint8_t *) ggml_backend_buffer_get_base(l.backing.back().get());
                        // The original mapping is lazy. Read ahead in bounded runs during the one-time packing pass.
                        for (int32_t e = 0; e < 256; ++e) {
                            const auto * src = (const uint8_t *) w->data + e*bytes;
                            if (e % 16 == 0) {
                                llama_prefetch({ { src, 16*bytes } });
                            }
                            if (l.host_index[e] >= 0) {
                                std::memcpy(base + l.host_index[e]*bytes, src, bytes);
                            } else {
                                ggml_backend_tensor_set(g.banks[ip], src, g.lru.slot_map[il][e]*bytes, bytes);
                            }
                        }
                    } else {
                        for (int32_t i = 0; i < hot; ++i) {
                            const int32_t e = layout_order[il*256 + i];
                            const auto * src = (const uint8_t *) w->data + e*bytes;
                            ggml_backend_tensor_set(g.banks[ip], src, g.lru.slot_map[il][e]*bytes, bytes);
                        }
                    }
                }
            }
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
            if (device_pull) {
                moe_pull_state state = {};
                state.next = fixed;
                std::fill_n(state.owner, 2560, -1);
                g.directory.reset(ggml_backend_buft_alloc_buffer(d.buft, sizeof(state)));
                if (!g.directory) throw std::runtime_error("cannot allocate expert directory");
                auto * directory = (moe_pull_state *) ggml_backend_buffer_get_base(g.directory.get());
                for (int i = 0; i < 10; ++i) {
                    const int il = g.layers[i];
                    auto & l = layers[il];
                    l.pull = { directory, i, fixed, g.n_slots, {}, {}, {} };
                    for (int ip = 0; ip < 3; ++ip) {
                        void * mapped = nullptr;
                        if (!l.backing.empty()) {
                            void * host = ggml_backend_buffer_get_base(l.backing[ip].get());
                            if (cudaHostGetDevicePointer(&mapped, host, 0) != cudaSuccess) {
                                throw std::runtime_error("expert backing is not mapped");
                            }
                        }
                        l.pull.host[ip] = mapped;
                        l.pull.bank[ip] = g.banks[ip]->data;
                        GGML_ASSERT(g.banks[ip]->nb[2] % 4096 == 0);
                        l.pull.vectors[ip] = g.banks[ip]->nb[2]/16;
                    }
                    for (int e = 0; e < 256; ++e) {
                        state.host[256*i + e] = l.host_index[e];
                        state.slot[256*i + e] = l.host_index[e] < 0 ? g.lru.slot_map[il][e] : -1;
                    }
                    l.dispatch = { moe_pull_launch, &l.pull, true };
                }
                if (cudaMemcpy(directory, &state, sizeof(state), cudaMemcpyHostToDevice) != cudaSuccess) {
                    throw std::runtime_error("cannot initialize expert directory");
                }
            }
#endif
            // Detach permanent slots from the free list.
            GGML_ASSERT(fixed == g.perm_slots);
            g.lru.set_fixed(fixed);
            if (split_banks) {
                for (int32_t il : g.layers) {
                    layer & l = layers[il];
                    std::vector<int32_t> perm_ids(256, g.perm_slots);
                    for (int32_t e = 0; e < 256; ++e) {
                        if (g.lru.slot_map[il][e] < g.perm_slots) {
                            perm_ids[e] = g.lru.slot_map[il][e];
                        }
                    }
                    ggml_backend_tensor_set(l.slot_map_perm, perm_ids.data(), 0, ggml_nbytes(l.slot_map_perm));
                }
            }
            LLAMA_LOG_INFO("%s: layers %d-%d, %d permanent, %d dynamic slots%s\n",
                    __func__, g.layers.front(), g.layers.back(), fixed, g.n_slots - fixed,
                    split_banks ? " (split)" : "");
        }

        if (backing_mode != cold_backing_mode::PIN) {
            const device & d = devices[0];
            auto * buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            if (!buft) throw std::runtime_error("selective expert backing needs pinned memory");
            const auto & ref = groups[0].ref;
            sel_back.proj_off[0] = 0;
            for (size_t ip = 0; ip < 3; ++ip) {
                sel_back.proj_bytes[ip] = ref[ip]->nb[2];
                if (ip > 0) sel_back.proj_off[ip] = sel_back.proj_off[ip - 1] + sel_back.proj_bytes[ip - 1];
            }
            sel_back.expert_bytes = sel_back.proj_off[2] + sel_back.proj_bytes[2];

            size_t n_stage = 16;
            if (const char * se = std::getenv("BEL_EXPERT_STAGE_SLOTS"); se && *se) {
                n_stage = (size_t) std::clamp(std::atoi(se), 4, 64);
            }
            sel_back.stage_slots = n_stage;
            sel_back.stage_buf.reset(ggml_backend_buft_alloc_buffer(buft, n_stage*sel_back.expert_bytes));
            if (!sel_back.stage_buf) throw std::runtime_error("cannot allocate expert staging buffer");
            sel_back.stage_base = (uint8_t *) ggml_backend_buffer_get_base(sel_back.stage_buf.get());
            buf_host_size += ggml_backend_buffer_get_size(sel_back.stage_buf.get());
            sel_back.stage_ev.assign(n_stage, nullptr);
            sel_back.stage_busy.assign(n_stage, 0);
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
            for (size_t s = 0; s < n_stage; ++s) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    throw std::runtime_error("cannot create expert staging event");
                }
                sel_back.stage_ev[s] = ev;
            }
#endif
            if (const char * pe = std::getenv("BEL_EXPERT_FILE_PREAD"); pe && *pe && std::strcmp(pe, "0") != 0) {
                const char * gpath = std::getenv("BEL_EXPERT_GGUF_PATH");
                bool ok = false;
                if (gpath && *gpath) {
                    struct gguf_init_params gp { true, nullptr };
                    struct shard_ent { struct gguf_context * ctx; int fd; int64_t data_off; };
                    std::vector<shard_ent> shards;
                    std::string first = gpath;
                    if (struct gguf_context * c0 = gguf_init_from_file(first.c_str(), gp)) {
                        int n_split = 1;
                        if (const int kid = gguf_find_key(c0, "split.count"); kid >= 0) {
                            n_split = gguf_get_val_u16(c0, kid);
                        }
                        std::vector<std::string> paths = { first };
                        const size_t pos = first.find("-00001-of-");
                        for (int i = 1; i < n_split; ++i) {
                            std::string pth = first;
                            if (pos != std::string::npos) {
                                char num[16];
                                std::snprintf(num, sizeof(num), "-%05d-of-", i + 1);
                                pth.replace(pos, 10, num);
                            }
                            paths.push_back(pth);
                        }
                        ok = true;
                        for (const std::string & pth : paths) {
                            struct gguf_context * ctx = pth == first ? c0 : gguf_init_from_file(pth.c_str(), gp);
#ifndef _WIN32
                            const int fd = ::open(pth.c_str(), O_RDONLY);
#else
                            const int fd = -1;
                            GGML_UNUSED(pth);
#endif
                            if (!ctx || fd < 0) {
                                if (ctx && ctx != c0) gguf_free(ctx);
                                ok = false;
                                break;
                            }
                            shards.push_back({ ctx, fd, (int64_t) gguf_get_data_offset(ctx) });
                            sel_back.pread_fds.push_back(fd);
                        }
                        if (ok) {
                            static const char * role_names[3] = { "gate", "up", "down" };
                            for (int32_t il = 0; il < 40 && ok; ++il) {
                                for (size_t ip = 0; ip < 3; ++ip) {
                                    char name[128];
                                    std::snprintf(name, sizeof(name), "blk.%d.ffn_%s_exps.weight", il, role_names[ip]);
                                    bool found = false;
                                    for (const auto & sh : shards) {
                                        const int64_t tid = gguf_find_tensor(sh.ctx, name);
                                        if (tid < 0) continue;
                                        const int64_t tbytes = (int64_t) gguf_get_tensor_size(sh.ctx, tid);
                                        if (tbytes % 256 != 0 || (size_t) (tbytes/256) != sel_back.proj_bytes[ip]) { ok = false; break; }
                                        sel_back.pread_tab[il][ip] = { sh.fd, (uint64_t) (sh.data_off + gguf_get_tensor_offset(sh.ctx, tid)) };
                                        found = true;
                                        break;
                                    }
                                    if (!found) { ok = false; break; }
                                }
                            }
                        }
                        for (auto & sh : shards) {
                            gguf_free(sh.ctx);
                        }
                    }
                }
                if (ok) {
                    sel_back.file_pread = true;
                    LLAMA_LOG_INFO("%s: buffered pread staging fills enabled (%zu fds)\n", __func__, sel_back.pread_fds.size());
                } else {
                    LLAMA_LOG_WARN("%s: BEL_EXPERT_FILE_PREAD requested but GGUF index init failed; using memcpy fills\n", __func__);
                    sel_back.pread_close();
                }
            }

            if (backing_mode == cold_backing_mode::TIER1) {
                const size_t cap_slots = std::min<size_t>(total_cold, (size_t) ((backing_pin_mib*1048576ULL)/sel_back.expert_bytes));
                if (cap_slots > 0) {
                    sel_back.tier1_slots = cap_slots;
                    sel_back.tier1_buf.reset(ggml_backend_buft_alloc_buffer(buft, cap_slots*sel_back.expert_bytes));
                    if (!sel_back.tier1_buf) throw std::runtime_error("cannot allocate Tier-1 pinned expert cache");
                    sel_back.tier1_base = (uint8_t *) ggml_backend_buffer_get_base(sel_back.tier1_buf.get());
                    buf_host_size += ggml_backend_buffer_get_size(sel_back.tier1_buf.get());
                    sel_back.tier1_slot_of.assign(40*256, -1);
                    sel_back.tier1_key_of.assign(cap_slots, -1);
                    sel_back.tier1_prev.resize(cap_slots);
                    sel_back.tier1_next.resize(cap_slots);
                    sel_back.tier1_ev.assign(cap_slots, nullptr);
                    sel_back.tier1_busy.assign(cap_slots, 0);
                    for (size_t s = 0; s < cap_slots; ++s) {
                        sel_back.tier1_prev[s] = (int32_t) s - 1;
                        sel_back.tier1_next[s] = s + 1 < cap_slots ? (int32_t) s + 1 : -1;
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
                        cudaEvent_t ev = nullptr;
                        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                            throw std::runtime_error("cannot create Tier-1 event");
                        }
                        sel_back.tier1_ev[s] = ev;
#endif
                    }
                    // Segmented Tier-1: a protected static segment seeded by layout rank
                    // (never evicted) plus a probationary LRU segment whose slots are
                    // the only victims. BEL_EXPERT_TIER1_PROTECTED_PCT (default 100:
                    // offline sim and the segmented live run both showed the
                    // probationary segment producing no hits while adding admission
                    // copy cost; set <100 to experiment).
                    int protected_pct = 100;
                    if (const char * pp = std::getenv("BEL_EXPERT_TIER1_PROTECTED_PCT"); pp && *pp) {
                        protected_pct = std::clamp(std::atoi(pp), 0, 100);
                    }
                    if (const char * aa = std::getenv("BEL_EXPERT_TIER1_ADMIT_AFTER"); aa && *aa) {
                        sel_back.tier1_admit_after = std::clamp(std::atoi(aa), 0, 255);
                    }
                    sel_back.tier1_protected = cap_slots*(size_t) protected_pct/100;
                    sel_back.tier1_count.assign(40*256, 0);
                    // build the probationary chain over [protected, cap_slots) only
                    for (size_t s = sel_back.tier1_protected; s < cap_slots; ++s) {
                        sel_back.tier1_prev[s] = s > sel_back.tier1_protected ? (int32_t) s - 1 : -1;
                        sel_back.tier1_next[s] = s + 1 < cap_slots ? (int32_t) s + 1 : -1;
                    }
                    if (sel_back.tier1_protected < cap_slots) {
                        sel_back.tier1_head = (int32_t) sel_back.tier1_protected;
                        sel_back.tier1_tail = (int32_t) cap_slots - 1;
                    } else {
                        sel_back.tier1_head = sel_back.tier1_tail = -1;
                    }

                    // Pre-warm the protected segment with the hottest cold experts by Tier-1 or layout rank.
                    const std::vector<uint8_t> & t1_order = tier1_layout_order.empty() ? layout_order : tier1_layout_order;
                    const int32_t rank_start = tier1_layout_order.empty() ? hot : 0;
                    size_t slot = 0;
                    for (int32_t rank = rank_start; rank < 256 && slot < sel_back.tier1_protected; ++rank) {
                        for (int32_t il = 0; il < 40 && slot < sel_back.tier1_protected; ++il) {
                            const int32_t e = t1_order[il*256 + rank];
                            const layer & l = layers[il];
                            if (l.host_index[e] < 0) {
                                continue;
                            }
                            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                const size_t bytes = sel_back.proj_bytes[ip];
                                std::memcpy(sel_back.tier1_ptr((int32_t) slot, ip),
                                        (const uint8_t *) l.experts[ip]->data + (size_t) e*bytes, bytes);
                            }
                            const int32_t key = il*256 + e;
                            sel_back.tier1_key_of[slot] = key;
                            sel_back.tier1_slot_of[key] = (int32_t) slot;
                            ++slot;
                        }
                    }
                }
            }
        }

        if (reclaim_enabled()) {
            for (auto & d : devices) {
                ggml_backend_synchronize(d.backend);
            }
            size_t dropped = 0;
            if (backing_mode == cold_backing_mode::PIN) {
#ifdef _POSIX_MAPPED_FILES
                const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
                for (group & g : groups) {
                    for (int32_t il : g.layers) {
                        for (const ggml_tensor * w : layers[il].experts) {
                            const uintptr_t beg = (uintptr_t) w->data & ~(page - 1);
                            const uintptr_t end = ((uintptr_t) w->data + ggml_nbytes(w) + page - 1) & ~(page - 1);
                            if (end > beg && madvise((void *) beg, end - beg, MADV_DONTNEED) == 0) {
                                dropped += end - beg;
                            }
                        }
                    }
                }
#endif
            } else {
                for (const group & g : groups) {
                    for (int32_t il : g.layers) {
                        const layer & l = layers[il];
                        for (int32_t e = 0; e < 256; ++e) {
                            if (l.host_index[e] < 0 || (!sel_back.tier1_slot_of.empty() && sel_back.tier1_slot_of[il*256 + e] >= 0)) {
                                dropped += reclaim_expert_interior(l, e);
                            }
                        }
                    }
                }
            }
            const char * mname = backing_mode == cold_backing_mode::PIN ? "pin" :
                (backing_mode == cold_backing_mode::TIER1 ? "tier1" : "file");
            LLAMA_LOG_INFO("%s: backing=%s, released %.2f MiB of mapped expert pages (tier1=%.2f MiB/%zu slots, staging=%.2f MiB/%zu slots)\n",
                    __func__, mname, dropped/1048576.0,
                    sel_back.tier1_slots*sel_back.expert_bytes/1048576.0, sel_back.tier1_slots,
                    sel_back.stage_slots*sel_back.expert_bytes/1048576.0, sel_back.stage_slots);
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        wait_pf_worker();
        if (pf_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_stop = true;
            }
            pf_cv.notify_one();
            pf_thread.join();
        }
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
        if (device_pull && telemetry_enabled) {
            for (auto & g : groups) {
                if (!g.directory) continue;
                moe_pull_state state;
                if (cudaMemcpy(&state, ggml_backend_buffer_get_base(g.directory.get()), sizeof(state), cudaMemcpyDeviceToHost) != cudaSuccess) continue;
                for (int i = 0; i < 10; ++i) {
                    auto & l = layers[g.layers[i]];
                    l.telemetry_token_refs = state.decode[i];
                    l.telemetry_misses = state.misses[i];
                    l.telemetry_hits = 8*state.decode[i] - state.misses[i];
                    l.telemetry_h2d_bytes = state.misses[i]*g.host_bytes/2560;
                }
            }
        }
#endif
        sel_back.pread_close();
        sel_back.release_events();
        log_stats();
        if (telemetry_enabled) {
            const char * path = std::getenv("BEL_EXEC_TELEMETRY_JSONL");
            FILE * output = path != nullptr ? std::fopen(path, "a") : nullptr;
            if (output != nullptr) {
                std::fprintf(output, "{\"record_type\":\"expert_cache_summary\",\"scope\":\"%s\",\"layers\":[",
                        device_pull ? "single_row_lookups" : "cache_instance");
                bool first = true;
                for (size_t il = 0; il < layers.size(); ++il) {
                    const layer & l = layers[il];
                    if (l.telemetry_token_refs == 0) continue;
                    std::fprintf(output, "%s{\"layer\":%zu,\"token_refs\":%llu,\"hits\":%llu,\"misses\":%llu,\"misses_per_token\":%.9f,\"cpu_misses\":%llu,\"h2d_bytes\":%llu,\"exposed_transfer_wait_us\":%llu}",
                        first ? "" : ",", il,
                        (unsigned long long) l.telemetry_token_refs,
                        (unsigned long long) l.telemetry_hits,
                        (unsigned long long) l.telemetry_misses,
                        (double) l.telemetry_misses / l.telemetry_token_refs,
                        (unsigned long long) l.telemetry_cpu_misses,
                        (unsigned long long) l.telemetry_h2d_bytes,
                        (unsigned long long) l.telemetry_exposed_wait_us);
                    first = false;
                }
                std::fprintf(output, "]}\n");
                std::fclose(output);
            }
        }
        if (trace != nullptr) {
            fclose(trace);
        }
        if (nemo_prof_fp != nullptr) {
            // The per-upload proc sample ends before asynchronous completions. Count successful reads separately.
            uint64_t reads = 0, bytes = 0;
            uint64_t pf_sub = 0, pf_b = 0, pf_h = 0, pf_on = 0, pf_lt = 0, pf_ws = 0;
            int direct = -1;
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
            if (pager) {
                reads = pager->completed_reads;
                bytes = pager->completed_bytes;
                pf_sub = pager->pf_submitted;
                pf_b = pager->pf_bytes;
                pf_h = pager->pf_hits;
                pf_on = pager->pf_ontime;
                pf_lt = pager->pf_late;
                pf_ws = pager->pf_wasted;
                const int flags = fcntl(pager->use_nss ? pager->nss_fd : pager->fd, F_GETFL);
                if (flags >= 0) {
                    direct = (flags & O_DIRECT) != 0;
                }
            }
#endif
            std::fprintf(nemo_prof_fp,
                "\n],\"summary\":{\"lookups\":%llu,\"hits\":%llu,\"misses\":%llu,"
                "\"h2d_bytes\":%llu,\"phys_read_bytes\":%llu,\"minor_faults\":%llu,\"major_faults\":%llu,"
                "\"uring_reads\":%llu,\"uring_bytes\":%llu,\"direct_io\":%d,"
                "\"pf_submitted\":%llu,\"pf_bytes\":%llu,\"pf_hits\":%llu,\"pf_ontime\":%llu,\"pf_late\":%llu,\"pf_wasted\":%llu,"
                "\"d2h_sync_ms\":%.3f,\"plan_ms\":%.3f,\"fill_upload_ms\":%.3f,\"exposed_wait_ms\":%.3f,\"between_lookups_ms\":%.3f}}\n",
                (unsigned long long) nemo_lookups, (unsigned long long) nemo_hits, (unsigned long long) nemo_misses,
                (unsigned long long) nemo_h2d_bytes, (unsigned long long) nemo_sum_phys_read_bytes,
                (unsigned long long) nemo_sum_minor_faults, (unsigned long long) nemo_sum_major_faults,
                (unsigned long long) reads, (unsigned long long) bytes, direct,
                (unsigned long long) pf_sub, (unsigned long long) pf_b, (unsigned long long) pf_h,
                (unsigned long long) pf_on, (unsigned long long) pf_lt, (unsigned long long) pf_ws,
                nemo_sum_d2h_sync_ns / 1e6, nemo_sum_plan_ns / 1e6, nemo_sum_fill_upload_ns / 1e6,
                nemo_sum_wait_ns / 1e6, nemo_sum_between_ns / 1e6);
            std::fclose(nemo_prof_fp);
            nemo_prof_fp = nullptr;
        }
    }

    void init_oracle(const llama_model & model) {
        if (!overlap_enabled || devices.size() != 1 || groups.empty()) {
            return;
        }
        const char * path = getenv("BEL_QWEN4_ORACLE");
        if (path == nullptr || *path == '\0') {
            return;
        }
        const device & d = devices[0];
        if (d.copy_set == nullptr || d.pf_record == nullptr || d.pf_query == nullptr) {
            return;
        }
        float tau_ov = -1.0f;
        if (const char * t = getenv("BEL_QWEN4_ORACLE_TAU"); t != nullptr && *t != '\0') {
            tau_ov = std::strtof(t, nullptr);
        }
        if (const char * m = getenv("BEL_QWEN4_ORACLE_MIN_TOKENS"); m != nullptr && *m != '\0') {
            oracle_min_tok = std::clamp(std::atoi(m), 1, moe_q4o3_oracle::k_max_tok);
        }
        if (const char * c = getenv("BEL_QWEN4_ORACLE_MAX_PREFETCH"); c != nullptr && *c != '\0') {
            oracle_max_pf = std::clamp(std::atoi(c), 1, 32);
        }
        if (const char * s = getenv("BEL_QWEN4_ORACLE_SYNC"); s != nullptr && *s != '\0') {
            oracle_sync = std::atoi(s) != 0;
        }
        if (!oracle.load(path, tau_ov)) {
            return;
        }
        const group & g0 = groups[0];
        if (oracle.n_expert != g0.ref[0]->ne[2] || oracle.d_in != (int32_t) model.hparams.n_embd) {
            LLAMA_LOG_WARN("%s: Q4O3 shape mismatch (oracle d_in=%d ne=%d vs model d_in=%u ne=%lld)\n",
                    __func__, oracle.d_in, oracle.n_expert, model.hparams.n_embd, (long long) g0.ref[0]->ne[2]);
            return;
        }
        for (size_t hi = 0; hi < oracle.heads.size(); ++hi) {
            const int32_t sil = oracle.heads[hi].src_il;
            const int32_t til = oracle.heads[hi].tgt_il;
            if (sil >= 0 && sil < (int32_t) layers.size() && til >= 0 && til < (int32_t) layers.size() &&
                layers[sil].ig == 0 && layers[til].ig == 0) {
                layers[sil].oracle_head = (int32_t) hi;
                layers[sil].oracle_tgt = til;
            }
        }
        if (auto * hbuft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend))) {
            const size_t bytes = (size_t) moe_q4o3_oracle::k_max_tok * oracle.d_in * sizeof(float);
            if (auto * b = ggml_backend_buft_alloc_buffer(hbuft, bytes)) {
                buf_cur_pin.reset(b);
                cur_pin = (float *) ggml_backend_buffer_get_base(b);
            }
        }
        if (!cur_pin) {
            return;
        }
        // pre-create CUDA copy stream and prefetch event on main thread before spawning worker
        d.pf_record(d.backend);
        oracle_enabled = true;
        if (!oracle_sync) {
            pf_thread = std::thread([this]() { pf_worker_loop(); });
        }
    }

    void wait_pf_worker() const {
        if (!oracle_enabled || oracle_sync) {
            return;
        }
        std::unique_lock<std::mutex> lk(pf_mu);
        pf_cv.wait(lk, [this]() { return !pf_busy; });
    }

    void run_pf_task(int32_t head_idx, int32_t src_il, int32_t tgt_il, int32_t n_tokens) {
        const auto t0 = std::chrono::steady_clock::now();
        layer & tgt_l = layers[tgt_il];
        group & g = groups[tgt_l.ig];
        const device & d = devices[g.id];

        std::array<float, 512> max_logits;
        GGML_ASSERT(oracle.n_expert <= (int32_t) max_logits.size());
        oracle.predict_max_logits(head_idx, cur_pin, n_tokens, max_logits.data());

        pf_cand.clear();
        const int32_t * tgt_slots = g.lru.slot_map[tgt_il];
        for (int32_t e = 0; e < oracle.n_expert; ++e) {
            if (tgt_slots[e] == g.lru.empty && max_logits[e] >= oracle.logit_tau) {
                pf_cand.emplace_back(max_logits[e], e);
            }
        }
        pf_selected.clear();
        if (!pf_cand.empty()) {
            const size_t keep = std::min<size_t>(pf_cand.size(), (size_t) oracle_max_pf);
            if (pf_cand.size() > keep) {
                std::partial_sort(pf_cand.begin(), pf_cand.begin() + keep, pf_cand.end(),
                    [](const auto & a, const auto & b) { return a.first > b.first; });
            }
            for (size_t i = 0; i < keep; ++i) {
                pf_selected.push_back(pf_cand[i].second);
            }
            std::sort(pf_selected.begin(), pf_selected.end());
            g.lru.prefetch(tgt_il, src_il, pf_selected, pf_fills);
            if (!pf_fills.empty()) {
                const size_t bytes = upload_fill_vec(pf_fills, tgt_il, tgt_l, g, d, true);
                d.pf_record(d.backend);
                tgt_l.pf_inflight = pf_fills;
                stats_oracle.bytes += bytes;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        stats_oracle.calls++;
        stats_oracle.cpu_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    void pf_worker_loop() {
        while (true) {
            int32_t h = -1, sil = -1, til = -1, nt = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mu);
                pf_cv.wait(lk, [this]() { return pf_stop || pf_busy; });
                if (pf_stop) {
                    return;
                }
                h = pf_head;
                sil = pf_src_il;
                til = pf_tgt_il;
                nt = pf_n_tok;
            }
            run_pf_task(h, sil, til, nt);
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_busy = false;
            }
            pf_cv.notify_one();
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        const int32_t dyn_slots = g.n_slots - g.perm_slots;
        const int64_t cold_cap  = fixed_layout ? l.cold_count : l.slot_map->ne[1];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // The Nano pager can stage the union of a whole layer once for grouped MMQ.
        const int64_t limit = nemo_batch ? 2048 : max_batch;
        if (n_tokens == 0 || (!fixed_layout && n_tokens > limit) || std::min(n_tokens*n_expert_used, cold_cap) > dyn_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) return nullptr;
        if (bank == LLAMA_MOE_CACHE_BANK_DYN && split_banks) {
            return it->second.dyn_cached;
        }
        return it->second.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) return nullptr;
        if (bank == LLAMA_MOE_CACHE_BANK_DYN && split_banks) {
            return it->second.dyn_scales[kind];
        }
        return it->second.scales[kind];
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        const bool is_perm = split_banks && slots[e] < g.perm_slots;
        const int32_t seg_end = is_perm ? g.perm_slots : g.n_slots;
        const int32_t base_off = (split_banks && !is_perm) ? g.perm_slots : 0;
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < seg_end && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = (split_banks && !is_perm) ? g.dyn_banks[b.ip] : g.banks[b.ip];
        const int32_t local_slot = slots[e] - base_off;
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], local_slot*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    size_t upload_cold_expert(int32_t il, int32_t expert, int32_t slot, const layer & l, group & g, const device & d, bool use_copy_stream) const {
        auto set_fn = use_copy_stream ? d.copy_set : ggml_backend_tensor_set_async;
        const int32_t target_slot = split_banks ? (slot - g.perm_slots) : slot;
        GGML_ASSERT(target_slot >= 0);
        size_t bytes = 0;
        const bool tm = sel_back.timing;
        long tm_minor0 = 0, tm_major0 = 0;
        if (tm) {
            sel_back.tm_faults(tm_minor0, tm_major0);
            sel_back.tm_fills++;
        }
        auto tm_seg = [&](uint64_t & counter, uint64_t t0) {
            if (tm) counter += sel_back.tm_now_ns() - t0;
        };
        if (backing_mode == cold_backing_mode::TIER1 && sel_back.tier1_slots > 0) {
            const int32_t key = il*256 + expert;
            int32_t ts = sel_back.tier1_slot_of[key];
            if (ts >= 0) {
                sel_back.touch(ts);
                sel_back.tier1_hits++;
                if ((size_t) ts < sel_back.tier1_protected) {
                    sel_back.tier1_protected_hits++;
                }
                const uint64_t te0 = tm ? sel_back.tm_now_ns() : 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t esz = sel_back.proj_bytes[ip];
                    ggml_tensor * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                    set_fn(d.backend, bank, sel_back.tier1_ptr(ts, ip), (size_t) target_slot*esz, esz);
                    bytes += esz;
                }
                tm_seg(sel_back.tm_enqueue_ns, te0);
                sel_back.record_slot(d, sel_back.tier1_ev[ts], sel_back.tier1_busy[ts], use_copy_stream);
                goto upload_scales;
            }
            sel_back.tier1_misses++;
            bool admit = false;
            if (use_copy_stream && sel_back.tier1_protected < sel_back.tier1_slots && !sel_back.tier1_count.empty()) {
                uint8_t & cnt = sel_back.tier1_count[key];
                if (cnt < 255) {
                    cnt++;
                }
                admit = sel_back.tier1_admit_after > 0 && cnt >= (uint8_t) sel_back.tier1_admit_after;
                if (admit) {
                    cnt = 0;
                }
            }
            if (admit) {
                ts = sel_back.victim();
                sel_back.tier1_admits++;
                const uint64_t tw0 = tm ? sel_back.tm_now_ns() : 0;
                sel_back.wait_slot(d, sel_back.tier1_ev[ts], sel_back.tier1_busy[ts]);
                tm_seg(sel_back.tm_wait_ns, tw0);
                const int32_t old_key = sel_back.tier1_key_of[ts];
                if (old_key >= 0) {
                    sel_back.tier1_slot_of[old_key] = -1;
                    sel_back.tier1_evicts++;
                }
                const uint64_t tm0 = tm ? sel_back.tm_now_ns() : 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t esz = sel_back.proj_bytes[ip];
                    std::memcpy(sel_back.tier1_ptr(ts, ip), (const uint8_t *) l.experts[ip]->data + (size_t) expert*esz, esz);
                    if (tm) sel_back.tm_memcpy_bytes += esz;
                }
                tm_seg(sel_back.tm_memcpy_ns, tm0);
                sel_back.tier1_key_of[ts] = key;
                sel_back.tier1_slot_of[key] = ts;
                sel_back.touch(ts);
                const uint64_t te0 = tm ? sel_back.tm_now_ns() : 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t esz = sel_back.proj_bytes[ip];
                    ggml_tensor * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                    set_fn(d.backend, bank, sel_back.tier1_ptr(ts, ip), (size_t) target_slot*esz, esz);
                    bytes += esz;
                }
                tm_seg(sel_back.tm_enqueue_ns, te0);
                sel_back.record_slot(d, sel_back.tier1_ev[ts], sel_back.tier1_busy[ts], use_copy_stream);
                goto upload_scales;
            }
        }
        {
            const size_t ss = sel_back.stage_cursor;
            sel_back.stage_cursor = (ss + 1)%sel_back.stage_slots;
            const uint64_t tw0 = tm ? sel_back.tm_now_ns() : 0;
            sel_back.wait_slot(d, sel_back.stage_ev[ss], sel_back.stage_busy[ss], &sel_back.stage_waits);
            tm_seg(sel_back.tm_wait_ns, tw0);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const size_t esz = sel_back.proj_bytes[ip];
                ggml_tensor * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                const uint64_t tm0 = tm ? sel_back.tm_now_ns() : 0;
                bool read_ok = false;
                if (sel_back.file_pread && sel_back.pread_tab[il][ip].fd >= 0) {
                    const auto & ps = sel_back.pread_tab[il][ip];
                    read_ok = sel_back.pread_full(ps.fd, sel_back.stage_ptr(ss, ip), esz, ps.base + (uint64_t) expert*esz);
                }
                if (!read_ok) {
                    std::memcpy(sel_back.stage_ptr(ss, ip), (const uint8_t *) l.experts[ip]->data + (size_t) expert*esz, esz);
                }
                tm_seg(sel_back.tm_memcpy_ns, tm0);
                if (tm) sel_back.tm_memcpy_bytes += esz;
                const uint64_t te0 = tm ? sel_back.tm_now_ns() : 0;
                set_fn(d.backend, bank, sel_back.stage_ptr(ss, ip), (size_t) target_slot*esz, esz);
                tm_seg(sel_back.tm_enqueue_ns, te0);
                bytes += esz;
            }
            sel_back.record_slot(d, sel_back.stage_ev[ss], sel_back.stage_busy[ss], use_copy_stream);
            sel_back.stage_copies++;
        }
    upload_scales:
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                ggml_tensor * scale_bank = split_banks ? g.dyn_scale_banks[ip][k] : g.scale_banks[ip][k];
                if (scale_bank != nullptr) {
                    const int64_t rows = g.scale_rows[ip][k];
                    const size_t scale_size = rows*sizeof(float);
                    set_fn(d.backend, scale_bank, l.scales[ip][k].data() + expert*rows, target_slot*scale_size, scale_size);
                    bytes += scale_size;
                }
            }
        }
        if (tm) {
            long tm_minor1 = 0, tm_major1 = 0;
            sel_back.tm_faults(tm_minor1, tm_major1);
            sel_back.tm_minor_faults += (uint64_t) (tm_minor1 - tm_minor0);
            sel_back.tm_major_faults += (uint64_t) (tm_major1 - tm_major0);
        }
        return bytes;
    }

    size_t upload_fill_vec(const std::vector<moe_cache_lru::fill> & fill_vec, int32_t il, const layer & l, group & g, const device & d, bool use_copy_stream) const {
        if (fixed_layout && backing_mode != cold_backing_mode::PIN) {
            size_t bytes = 0;
            for (const auto & f : fill_vec) {
                bytes += upload_cold_expert(il, f.expert, f.slot, l, g, d, use_copy_stream);
            }
            return bytes;
        }
        auto set_fn = use_copy_stream ? d.copy_set : ggml_backend_tensor_set_async;
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fill_vec.size();) {
                size_t n = 1;
                while (i + n < fill_vec.size() && fill_vec[i + n].expert == fill_vec[i].expert + (int32_t) n && fill_vec[i + n].slot == fill_vec[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * source = (const uint8_t *) w->data + fill_vec[i].expert*expert_size;
                if (fixed_layout) {
                    const int32_t index = l.host_index[fill_vec[i].expert];
                    GGML_ASSERT(index >= 0);
                    source = (const uint8_t *) ggml_backend_buffer_get_base(l.backing[ip].get()) + index*expert_size;
                }
                const int32_t target_slot = split_banks ? (fill_vec[i].slot - g.perm_slots) : fill_vec[i].slot;
                GGML_ASSERT(target_slot >= 0);
                set_fn(d.backend, bank, source, target_slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    ggml_tensor * scale_bank = split_banks ? g.dyn_scale_banks[ip][k] : g.scale_banks[ip][k];
                    if (scale_bank != nullptr) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        set_fn(d.backend, scale_bank, l.scales[ip][k].data() + fill_vec[i].expert*rows, target_slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }
        return bytes;
    }

    size_t upload_fills(int32_t il, layer & l, group & g, const device & d, bool use_copy_stream) {
        return upload_fill_vec(fills, il, l, g, d, use_copy_stream);
    }

    // Reuse the pinned router scratch after the synchronous readback. The next readback on this stream fences its reuse.
    int copy_prefix(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        static const bool enabled = std::getenv("BEL_EXPERT_COMPACT_IDS") && std::atoi(std::getenv("BEL_EXPERT_COMPACT_IDS")) != 0;
        if (!enabled || !vmm_page || !ids_pin || ids_pin_cap < 24 || oracle_enabled || n_zero || ggml_graph_n_nodes(graph) < 8) {
            return 0;
        }
        auto node = [&](int i) { return ggml_graph_node(graph, i); };
        auto * lookup = node(0);
        if (lookup->op != GGML_OP_GET_ROWS || lookup->src[0] != dst || lookup->type != GGML_TYPE_I32 ||
                ggml_nelements(lookup) != 8 || !ggml_is_contiguous(lookup)) {
            return 0;
        }
        auto fill = layer_of_fill.find(src);
        if (fill == layer_of_fill.end()) {
            auto hit = layer_of.find(src);
            if (hit == layer_of.end() || hit->second.second || layers[hit->second.first].n_used != 8 ||
                    layers[hit->second.first].overlap_max_tokens < 1) {
                return 0;
            }
            copy(backend, src, dst, graph, true);
            return 1;
        }
        auto & l = layers[fill->second];
        if (!l.compact_fill) {
            return 0;
        }
        l.compact_fill = false;
        // The fill contributes zeros. Only omit the merge when its result already aliases the resident output.
        static constexpr ggml_op ops[] = { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_MUL_MAT_ID,
            GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID, GGML_OP_ADD };
        if (!l.has_fills && ggml_backend_sched_can_fuse_prefix(graph, ops, 7) &&
                node(1)->src[0] == lookup && node(2)->src[2] == node(1) && node(3)->src[2] == node(1) &&
                node(4)->src[0] == node(2) && node(4)->src[1] == node(3) &&
                node(5)->src[1] == node(4) && node(5)->src[2] == node(1) &&
                node(6)->src[1] == node(5) && node(6)->data == node(6)->src[0]->data &&
                ggml_are_same_stride(node(6), node(6)->src[0]) && node(7)->op == GGML_OP_MUL && node(7)->src[0] == node(6)) {
            return 7;
        }
        copy(backend, src, dst, graph, true);
        return 1;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, bool compact = false) {
        if (const auto it_fill = layer_of_fill.find(src); it_fill != layer_of_fill.end()) {
            layer & l = layers[it_fill->second];
            const device & d = devices[groups[l.ig].id];
            GGML_ASSERT(backend == d.backend);
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
            if (pager && l.has_fills) {
                const auto start = now_ns();
                pager->finish();
                nemo_sum_wait_ns += now_ns() - start;
            } else
#endif
            if (l.has_fills && d.wait_copy != nullptr) {
                if (telemetry_enabled || nemo_prof_fp != nullptr || bel_nemo_events_enabled()) {
                    const uint64_t wait_t0 = now_ns();
                    d.wait_copy(backend);
                    const uint64_t wait_dt = now_ns() - wait_t0;
                    l.telemetry_exposed_wait_us += wait_dt / 1000;
                    nemo_sum_wait_ns += wait_dt;
                    if (bel_nemo_events_enabled()) {
                        uint32_t sid = 0, rid = 0;
                        bel_nemo_event_ctx(sid, rid);
                        bel_nce1_event ev{};
                        ev.session_id = sid;
                        ev.request_id = rid;
                        ev.layer = it_fill->second;
                        ev.expert_id = 0xffff;
                        ev.evicted_layer = 0xffff;
                        ev.tier = 0;
                        ev.flags = 1u << 2; // overlap_fill wait
                        ev.t_fill_wait_ns = wait_dt;
                        bel_nemo_emit_event(ev);
                    }
                } else {
                    d.wait_copy(backend);
                }
            }
            l.compact_fill = false;
            if (compact) {
                ggml_backend_tensor_set_async(backend, ggml_graph_node(graph, 0), ids_pin + 16, 0, 8*sizeof(int32_t));
            } else {
                ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
            }
            return true;
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];
        const device & d = devices[g.id];

        GGML_ASSERT(backend == d.backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_elem   = ggml_nelements(sel);
        const int64_t n_tokens = n_elem/n_used;

        wait_pf_worker();

        int32_t * ids_ptr = nullptr;
        if (ids_pin != nullptr && (size_t) n_elem <= ids_pin_cap) {
            ids_ptr = ids_pin;
        } else {
            ids.resize(n_elem);
            ids_ptr = ids.data();
        }
        ggml_backend_tensor_get_async(backend, sel, ids_ptr, 0, ggml_nbytes(sel));
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
        bool nemo_pred_copied = false;
        if (nemo_oracle && pager && n_tokens == 1 && l.nemo_pred_tgt >= 0 &&
            l.nemo_pred_ids && l.nemo_pred_scores &&
            l.nemo_pred_ids->buffer && l.nemo_pred_scores->buffer) {
            ggml_backend_tensor_get_async(backend, l.nemo_pred_ids, nemo_pred_ids_buf.data(), 0, 10 * sizeof(int32_t));
            ggml_backend_tensor_get_async(backend, l.nemo_pred_scores, nemo_pred_sc_buf.data(), 0, 10 * sizeof(float));
            nemo_pred_copied = true;
        }
#endif

        const bool overlap = n_tokens <= l.overlap_max_tokens && overlap_enabled && d.copy_set != nullptr;
        bool cur_copied = false;
        if (oracle_enabled && overlap && l.oracle_head >= 0 && n_tokens >= oracle_min_tok && n_tokens <= moe_q4o3_oracle::k_max_tok && cur_pin != nullptr) {
            const auto it_cur = l.cur_of_lookup.find(lookup);
            const ggml_tensor * cur_t = it_cur != l.cur_of_lookup.end() ? it_cur->second : nullptr;
            if (cur_t != nullptr && cur_t->data != nullptr && cur_t->type == GGML_TYPE_F32 &&
                cur_t->ne[0] == oracle.d_in && cur_t->ne[1] == n_tokens && ggml_is_contiguous(cur_t)) {
                ggml_backend_tensor_get_async(backend, cur_t, cur_pin, 0, (size_t) n_tokens * oracle.d_in * sizeof(float));
                cur_copied = true;
            }
        }
        const bool nemo_obs = (nemo_prof_fp != nullptr) || bel_nemo_events_enabled();
        const uint64_t nemo_t0 = nemo_obs ? now_ns() : 0;
        const uint64_t nemo_between = (nemo_obs && nemo_last_copy_end_ns > 0 && nemo_t0 > nemo_last_copy_end_ns) ? (nemo_t0 - nemo_last_copy_end_ns) : 0;
        ggml_backend_synchronize(backend);
        const uint64_t nemo_t_sync = nemo_obs ? now_ns() : 0;

        if (trace != nullptr) {
            if (ids_ptr != ids.data()) {
                ids.assign(ids_ptr, ids_ptr + n_elem);
            }
            write_trace(il, n_used);
        }

        // reconcile any speculative prefetches queued during the previous layer
        bool pf_done = true;
        pf_still_copying.clear();
        if (!l.pf_inflight.empty()) {
            pf_done = d.pf_query != nullptr ? d.pf_query(backend) : true;
            stats_oracle.prefetched += l.pf_inflight.size();
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        std::vector<int32_t> nemo_old_keys;
        if (bel_nemo_events_enabled()
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
                || pager
#endif
        ) {
            nemo_old_keys = g.lru.key_of;
        }
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids_ptr, (size_t) n_elem, n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        const uint64_t nemo_t_plan = nemo_obs ? now_ns() : 0;
        if (!l.pf_inflight.empty()) {
            for (const auto & pf : l.pf_inflight) {
                if (pf.expert >= 0 && pf.expert < g.lru.n_expert && g.lru.seen[pf.expert] == g.lru.seen_gen) {
                    stats_oracle.hits++;
                    // in-flight prefetch still transferring on copy stream must wait in split_C via slot_map_fill
                    if (!pf_done && g.lru.slot_map[il][pf.expert] == pf.slot) {
                        pf_still_copying.push_back(pf.expert);
                    }
                }
            }
            l.pf_inflight.clear();
        }
        if (!overlap && oracle_enabled) {
            for (auto & ly : layers) {
                ly.pf_inflight.clear();
            }
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        l.compact_fill = compact;
        l.has_fills = overlap && (!fills.empty() || !pf_still_copying.empty());
        long nemo_min0 = 0, nemo_maj0 = 0, nemo_min1 = 0, nemo_maj1 = 0;
        uint64_t nemo_io0 = 0;
        if (nemo_obs) {
            selective_backing::tm_faults(nemo_min0, nemo_maj0);
            nemo_io0 = read_proc_io_bytes();
        }
        // upload missing demand experts; if in-flight prefetches still run on copy_stream, record copy_event for fill wait
        size_t bytes;
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
        if (pager) {
            pager->start(il, g.lru, fills, nemo_old_keys, overlap, n_tokens == 1);
            if (nemo_pred_copied) {
                pager->prefetch_submit(il, l.nemo_pred_tgt, g.lru, nemo_pred_ids_buf.data(),
                        nemo_pred_sc_buf.data(), 10, nemo_oracle_tau, nemo_oracle_budget);
            }
            bytes = fills.size() * BEL_NEMO_EXPERT_BYTES;
            nemo_host_hits = pager->host_hits;
            nemo_saves = pager->saves;
            nemo_read_bytes = pager->read_bytes;
        } else
#endif
        {
            bytes = upload_fills(il, l, g, d, overlap && !fills.empty());
            if (overlap && l.has_fills && d.copy_record != nullptr) {
                d.copy_record(backend);
            }
        }
        if (nemo_obs) {
            const uint64_t nemo_t_up = now_ns();
            const uint64_t nemo_phys = read_proc_io_bytes() - nemo_io0;
            selective_backing::tm_faults(nemo_min1, nemo_maj1);
            const uint64_t d_min = (uint64_t) std::max(0L, nemo_min1 - nemo_min0);
            const uint64_t d_maj = (uint64_t) std::max(0L, nemo_maj1 - nemo_maj0);
            nemo_sum_d2h_sync_ns += (nemo_t_sync - nemo_t0);
            nemo_sum_plan_ns += (nemo_t_plan - nemo_t_sync);
            nemo_sum_fill_upload_ns += (nemo_t_up - nemo_t_plan);
            nemo_sum_between_ns += nemo_between;
            nemo_sum_phys_read_bytes += nemo_phys;
            nemo_sum_minor_faults += d_min;
            nemo_sum_major_faults += d_maj;
            nemo_lookups++;
            nemo_hits += n_hit;
            nemo_misses += fills.size() + cpu.size();
            nemo_h2d_bytes += bytes;
            nemo_last_copy_end_ns = nemo_t_up;
            if (nemo_prof_fp != nullptr) {
                size_t host_used = 0, duplicates = 0;
                uint64_t pf_bytes = 0;
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
                if (pager) {
                    host_used = pager->keys.size() - pager->free_slots.size();
                    duplicates = pager->reuse ? pager->reuse->loans.size() : pager->shadow_count;
                    pf_bytes = pager->pf_bytes;
                }
#endif
                // The fill fence runs after this lookup. Difference the next sample or the final summary.
                std::fprintf(nemo_prof_fp,
                    "%s{\"il\":%d,\"nt\":%lld,\"hits\":%zu,\"misses\":%zu,\"h2d_b\":%zu,\"phys_b\":%llu,"
                    "\"gpu_used\":%d,\"host_used\":%zu,\"duplicates\":%zu,\"pf_total_b\":%llu,\"wait_before_us\":%.3f,"
                    "\"host_hits\":%zu,\"saves\":%zu,\"read_b\":%zu,\"minflt\":%llu,\"majflt\":%llu,\"between_us\":%.1f,\"d2h_sync_us\":%.1f,\"plan_us\":%.1f,\"upload_us\":%.1f}\n",
                    nemo_prof_first ? "" : ",", il, (long long) n_tokens, n_hit, fills.size() + cpu.size(), bytes,
                    (unsigned long long) nemo_phys, g.lru.n_filled, host_used, duplicates, (unsigned long long) pf_bytes, nemo_sum_wait_ns / 1000.0,
                    nemo_host_hits, nemo_saves, nemo_read_bytes, (unsigned long long) d_min, (unsigned long long) d_maj,
                    nemo_between / 1000.0, (nemo_t_sync - nemo_t0) / 1000.0, (nemo_t_plan - nemo_t_sync) / 1000.0, (nemo_t_up - nemo_t_plan) / 1000.0);
                nemo_prof_first = false;
            }
            if (bel_nemo_events_enabled()) {
                uint32_t sid = 0, rid = 0;
                bel_nemo_event_ctx(sid, rid);
                for (int64_t i = 0; i < n_elem; ++i) {
                    const int32_t e = ids_ptr[i];
                    const bool is_fill = std::any_of(fills.begin(), fills.end(), [&](const auto & f) { return f.expert == e; });
                    if (!is_fill) {
                        bel_nce1_event ev{};
                        ev.session_id = sid; ev.request_id = rid; ev.layer = il;
                        ev.expert_id = (uint16_t) e; ev.slot = (uint16_t) g.lru.slot_map[il][e];
                        ev.evicted_layer = 0xffff; ev.tier = 0;
                        ev.t_lookup_start_ns = nemo_t0; ev.t_route_ready_ns = nemo_t_sync;
                        bel_nemo_emit_event(ev);
                    }
                }
                for (const auto & f : fills) {
                    bel_nce1_event ev{};
                    ev.session_id = sid; ev.request_id = rid; ev.layer = il;
                    ev.expert_id = (uint16_t) f.expert; ev.slot = (uint16_t) f.slot;
                    const int32_t oldk = (f.slot >= 0 && (size_t) f.slot < nemo_old_keys.size()) ? nemo_old_keys[f.slot] : -1;
                    ev.evicted_layer = oldk >= 0 ? (uint16_t) g.lru.key_layer(oldk) : 0xffff;
                    ev.evicted_expert = oldk >= 0 ? (uint16_t) g.lru.key_expert(oldk) : 0xffff;
                    ev.tier = (nemo_phys > 0 || d_maj > 0) ? 2u : 1u;
                    ev.flags = 1u | (oldk >= 0 ? 2u : 0u) | (overlap ? 4u : 0u);
                    ev.phys_bytes_read = fills.empty() ? 0 : nemo_phys / fills.size();
                    ev.t_route_ready_ns = nemo_t_sync; ev.t_lookup_start_ns = nemo_t0;
                    ev.t_read_done_ns = nemo_t_up; ev.t_h2d_done_ns = nemo_t_up;
                    ev.minor_faults = fills.empty() ? 0 : d_min / fills.size();
                    ev.major_faults = fills.empty() ? 0 : d_maj / fills.size();
                    bel_nemo_emit_event(ev);
                }
            }
        }

        stats & st = (size_t) n_elem <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        if (telemetry_enabled) {
            l.telemetry_token_refs += n_tokens;
            l.telemetry_hits += n_hit;
            l.telemetry_misses += fills.size() + cpu.size();
            l.telemetry_cpu_misses += cpu.size();
            l.telemetry_h2d_bytes += bytes;
        }

        const size_t n_exp = (size_t) l.slot_map->ne[1];
        if (overlap && nemo_single_pass && n_tokens == 1) {
            std::memcpy(l.slot_map_fill->data, g.lru.slot_map[il], ggml_nbytes(l.slot_map_fill));
            l.fill_dirty = true;
            ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
        } else if (overlap) {
            int32_t * hit_ptr  = (int32_t *) l.slot_map->data;
            int32_t * fill_ptr = (int32_t *) l.slot_map_fill->data;
            std::fill(hit_ptr, hit_ptr + n_exp, -1);
            if (l.fill_dirty || l.has_fills) {
                std::fill(fill_ptr, fill_ptr + n_exp, -1);
                l.fill_dirty = l.has_fills;
            }
            for (int64_t i = 0; i < n_elem; ++i) {
                const int32_t e = ids_ptr[i];
                const int32_t s = g.lru.slot_map[il][e];
                if (split_banks) {
                    if (s >= g.perm_slots && s < g.n_slots) {
                        hit_ptr[e] = s - g.perm_slots;
                    }
                } else if (s < g.n_slots) {
                    hit_ptr[e] = s;
                }
            }
            for (const auto & f : fills) {
                hit_ptr[f.expert]  = -1;
                fill_ptr[f.expert] = split_banks ? (f.slot - g.perm_slots) : f.slot;
            }
            for (int32_t e : pf_still_copying) {
                hit_ptr[e]  = -1;
                const int32_t s = g.lru.slot_map[il][e];
                fill_ptr[e] = split_banks ? (s - g.perm_slots) : s;
            }
            if (compact) {
                for (int i = 0; i < 8; ++i) {
                    ids_pin[8 + i] = hit_ptr[ids_ptr[i]];
                    ids_pin[16 + i] = fill_ptr[ids_ptr[i]];
                }
                ggml_backend_tensor_set_async(backend, ggml_graph_node(graph, 0), ids_pin + 8, 0, 8*sizeof(int32_t));
            } else {
                ggml_backend_tensor_set_async(backend, dst, hit_ptr, 0, ggml_nbytes(l.slot_map));
            }
        } else if (split_banks) {
            int32_t * dst_slots = (int32_t *) l.slot_map->data;
            const int32_t * src_slots = g.lru.slot_map[il];
            for (size_t e = 0; e < n_exp; ++e) {
                const int32_t s = src_slots[e];
                dst_slots[e] = s >= g.perm_slots ? (s - g.perm_slots) : g.dyn_slots;
            }
            ggml_backend_tensor_set_async(backend, dst, dst_slots, 0, ggml_nbytes(l.slot_map));
        } else {
            std::memcpy(l.slot_map->data, g.lru.slot_map[il], ggml_nbytes(l.slot_map));
            ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
        }

        if (cur_copied) {
            if (oracle_sync) {
                run_pf_task(l.oracle_head, il, l.oracle_tgt, (int32_t) n_tokens);
            } else {
                {
                    std::lock_guard<std::mutex> lk(pf_mu);
                    pf_head   = l.oracle_head;
                    pf_src_il = il;
                    pf_tgt_il = l.oracle_tgt;
                    pf_n_tok  = (int32_t) n_tokens;
                    pf_busy   = true;
                }
                pf_cv.notify_one();
            }
        }

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (stats_oracle.calls > 0) {
            const double prec = stats_oracle.prefetched > 0 ? 100.0 * stats_oracle.hits / stats_oracle.prefetched : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: oracle prefetch: calls = %zu, issued = %zu, hits = %zu (prec = %.1f%%), uploaded = %.2f MiB, avg_cpu_us = %.1f\n",
                stats_oracle.calls, stats_oracle.prefetched, stats_oracle.hits, prec, stats_oracle.bytes/1024.0/1024.0,
                stats_oracle.cpu_us / stats_oracle.calls);
        }
        if (fixed_layout && backing_mode != cold_backing_mode::PIN) {
            if (backing_mode == cold_backing_mode::TIER1) {
                LLAMA_LOG_INFO("llama_moe_cache: tier1: budget = %.2f MiB (%zu slots), hits = %zu, misses = %zu, evictions = %zu, admits = %zu, protected_hits = %zu, protected_slots = %zu\n",
                    sel_back.tier1_slots*sel_back.expert_bytes/1048576.0, sel_back.tier1_slots,
                    sel_back.tier1_hits, sel_back.tier1_misses, sel_back.tier1_evicts,
                    sel_back.tier1_admits, sel_back.tier1_protected_hits, sel_back.tier1_protected);
            }
            LLAMA_LOG_INFO("llama_moe_cache: staging: slots = %zu (%.2f MiB), copies = %zu, sync_waits = %zu\n",
                sel_back.stage_slots, sel_back.stage_slots*sel_back.expert_bytes/1048576.0,
                sel_back.stage_copies, sel_back.stage_waits);
            if (sel_back.timing) {
                LLAMA_LOG_INFO("llama_moe_cache: backing_timing: fills = %llu, memcpy_us = %.1f, wait_us = %.1f, enqueue_us = %.1f, memcpy_mib = %.1f, minor_faults = %llu, major_faults = %llu\n",
                    (unsigned long long) sel_back.tm_fills,
                    sel_back.tm_memcpy_ns/1000.0, sel_back.tm_wait_ns/1000.0, sel_back.tm_enqueue_ns/1000.0,
                    sel_back.tm_memcpy_bytes/1048576.0,
                    (unsigned long long) sel_back.tm_minor_faults, (unsigned long long) sel_back.tm_major_faults);
            }
        }
    }

    llama_moe_cache_snapshot export_snapshot() const {
        wait_pf_worker();
        llama_moe_cache_snapshot snap;
        snap.groups.resize(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            auto & sg = snap.groups[ig];
            sg.n_slots         = g.n_slots;
            sg.n_filled        = g.lru.n_filled;
            sg.key_of          = g.lru.key_of;
            sg.prev            = g.lru.prev;
            sg.next            = g.lru.next;
            std::copy(std::begin(g.lru.head), std::end(g.lru.head), sg.head.begin());
            std::copy(std::begin(g.lru.tail), std::end(g.lru.tail), sg.tail.begin());
            sg.list_of         = g.lru.list_of;
            sg.crf             = g.lru.crf;
            sg.last_use        = g.lru.last_use;
            sg.seed_until      = g.lru.seed_until;
            sg.pf_count        = g.lru.pf_count;
            sg.clock           = g.lru.clock;
            sg.canonical_slots = g.canonical_slots;
        }
        snap.cpu_acc.resize(layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            snap.cpu_acc[il] = layers[il].cpu_acc;
        }
        return snap;
    }

    void restore_snapshot(const llama_moe_cache_snapshot & snap) {
        wait_pf_worker();
        for (auto & ly : layers) {
            ly.pf_inflight.clear();
        }
        if (snap.groups.size() != groups.size()) {
            return;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const auto & sg = snap.groups[ig];
            if (sg.n_slots != g.n_slots || sg.n_filled <= 0 || g.n_slots <= 0) {
                continue;
            }
            const device & d = devices[g.id];
            auto set_fn = d.copy_set ? d.copy_set : ggml_backend_tensor_set_async;

            // upload active experts sorted by layer/expert to coalesce host reads
            struct entry {
                int32_t il;
                int32_t expert;
                int32_t slot;
            };
            std::vector<entry> items;
            items.reserve(sg.n_filled);
            for (int32_t s = 0; s < sg.n_slots; ++s) {
                const int32_t key = sg.key_of[s];
                if (key >= 0) {
                    items.push_back({ g.lru.key_layer(key), g.lru.key_expert(key), s });
                }
            }
            std::sort(items.begin(), items.end(), [](const entry & a, const entry & b) {
                if (a.il != b.il) return a.il < b.il;
                return a.expert < b.expert;
            });

            for (const entry & e : items) {
                const layer & l = layers[e.il];
                // fixed layout: permanent experts were already placed by init_layout
                // of this instance, and cold experts come from selective backing or pinned backing
                const int32_t cold_index = fixed_layout ? l.host_index[e.expert] : e.expert;
                if (cold_index < 0) {
                    continue;
                }
                if (fixed_layout && backing_mode != cold_backing_mode::PIN) {
                    upload_cold_expert(e.il, e.expert, e.slot, l, g, d, d.copy_set != nullptr);
                    continue;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank    = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                    const size_t esz      = w->nb[2];
                    const uint8_t * src   = fixed_layout ?
                        (const uint8_t *) ggml_backend_buffer_get_base(l.backing[ip].get()) + cold_index*esz :
                        (const uint8_t *) w->data + e.expert * esz;
                    const int32_t target_slot = split_banks ? (e.slot - g.perm_slots) : e.slot;
                    GGML_ASSERT(target_slot >= 0);
                    set_fn(d.backend, bank, src, target_slot * esz, esz);
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * sbank = split_banks ? g.dyn_scale_banks[ip][k] : g.scale_banks[ip][k];
                        if (sbank != nullptr) {
                            const int64_t rows  = g.scale_rows[ip][k];
                            const size_t  ssize = rows * sizeof(float);
                            set_fn(d.backend, sbank, l.scales[ip][k].data() + e.expert * rows, target_slot * ssize, ssize);
                        }
                    }
                }
            }
            if (d.copy_set && d.copy_record && d.wait_copy) {
                d.copy_record(d.backend);
                d.wait_copy(d.backend);
            }

            g.lru.n_filled = sg.n_filled;
            g.lru.key_of   = sg.key_of;
            g.lru.prev     = sg.prev;
            g.lru.next     = sg.next;
            std::copy(sg.head.begin(), sg.head.end(), std::begin(g.lru.head));
            std::copy(sg.tail.begin(), sg.tail.end(), std::begin(g.lru.tail));
            g.lru.list_of  = sg.list_of;
            g.lru.crf      = sg.crf;
            g.lru.last_use = sg.last_use;
            g.lru.seed_until = sg.seed_until;
            g.lru.pf_count   = sg.pf_count;
            g.lru.clock    = sg.clock;
            g.canonical_slots = sg.canonical_slots;
            for (int32_t il : g.layers) {
                g.lru.slot_map[il] = g.canonical_slots[il].data();
                if (layers[il].slot_map != nullptr && layers[il].slot_map->data != nullptr) {
                    if (split_banks) {
                        int32_t * dst_slots = (int32_t *) layers[il].slot_map->data;
                        const size_t n_exp = (size_t) layers[il].slot_map->ne[1];
                        for (size_t e = 0; e < n_exp; ++e) {
                            const int32_t s = g.canonical_slots[il][e];
                            dst_slots[e] = s >= g.perm_slots ? (s - g.perm_slots) : g.dyn_slots;
                        }
                    } else {
                        std::memcpy(layers[il].slot_map->data, g.canonical_slots[il].data(), ggml_nbytes(layers[il].slot_map));
                    }
                }
            }
        }
        for (size_t il = 0; il < layers.size() && il < snap.cpu_acc.size(); ++il) {
            layers[il].cpu_acc = snap.cpu_acc[il];
        }
    }
    bool rebuild_dynamic_banks(int32_t target_slots, bool allow_fail_hook) {
        std::vector<size_t> n_tensors_dyn(devices.size(), 0);
        for (const group & g : groups) {
            if (g.n_slots == 0) continue;
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors_dyn[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size());
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors_dyn[id] > 0) {
                ggml_init_params params = { n_tensors_dyn[id]*ggml_tensor_overhead(), nullptr, true };
                devices[id].ctx_dyn.reset(ggml_init(params));
                if (!devices[id].ctx_dyn) throw std::runtime_error("failed to resize dynamic MoE cache context");
            }
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) continue;
            g.dyn_slots = target_slots;
            g.n_slots = g.perm_slots + g.dyn_slots;
            ggml_context * ctx_dyn = devices[g.id].ctx_dyn.get();
            const int32_t dyn_bank_slots = g.dyn_slots + n_zero + 2;
            const int32_t dyn_view_slots = g.dyn_slots + n_zero + 1;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * dyn_bank = ggml_new_tensor_3d(ctx_dyn, t->type, t->ne[0], t->ne[1], dyn_bank_slots);
                GGML_ASSERT(dyn_bank->nb[2] == t->nb[2]);
                ggml_format_name(dyn_bank, "moe_cache.dyn.%zu.%s", ig, t->name);
                g.dyn_banks[ip] = dyn_bank;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        ggml_tensor * ds = ggml_new_tensor_2d(ctx_dyn, GGML_TYPE_F32, g.scale_rows[ip][k], dyn_bank_slots);
                        ggml_format_name(ds, "moe_cache.dyn.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        g.dyn_scale_banks[ip][k] = ds;
                    }
                }
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * dbank = g.dyn_banks[ip];
                    ggml_tensor * dyn_cached = ggml_view_3d(ctx_dyn, dbank, dbank->ne[0], dbank->ne[1], dyn_view_slots, dbank->nb[1], dbank->nb[2], 0);
                    ggml_format_name(dyn_cached, "moe_cache.dyn.%s", l.experts[ip]->name);
                    auto & b = bindings[l.experts[ip]];
                    b.dyn_cached = dyn_cached;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.dyn_scale_banks[ip][k] != nullptr) {
                            const int64_t rows = g.scale_rows[ip][k];
                            ggml_tensor * dsbank = g.dyn_scale_banks[ip][k];
                            b.dyn_scales[k] = rows == 1 ? ggml_view_1d(ctx_dyn, dsbank, dyn_view_slots, 0) :
                                ggml_view_2d(ctx_dyn, dsbank, rows, dyn_view_slots, dsbank->nb[1], 0);
                        }
                    }
                }
            }
        }
        if (allow_fail_hook) {
            if (const char * f = std::getenv("BEL_EXPERT_RESIZE_FAIL_GROW"); f && *f && std::strcmp(f, "0") != 0) {
                throw std::runtime_error("BEL_EXPERT_RESIZE_FAIL_GROW");
            }
        }
        for (device & d : devices) {
            if (!d.ctx_dyn) continue;
            d.buf_dyn = llama_memory_bufs::alloc_buf(d.ctx_dyn.get(), d.buft, false, "MoE cache dyn");
            ggml_backend_buffer_clear(d.buf_dyn.get(), 0);
            ggml_backend_buffer_set_usage(d.buf_dyn.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            d.buf_dyn_size = ggml_backend_buffer_get_size(d.buf_dyn.get());
        }
        for (group & g : groups) {
            if (g.n_slots == 0) continue;
            for (const auto & banks : g.dyn_scale_banks) {
                if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                    const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                    ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                }
            }
            g.lru.resize_dynamic(g.n_slots);
            for (int32_t il : g.layers) {
                if (layers[il].slot_map != nullptr && layers[il].slot_map->data != nullptr) {
                    int32_t * dst_slots = (int32_t *) layers[il].slot_map->data;
                    std::fill(dst_slots, dst_slots + layers[il].slot_map->ne[1], g.dyn_slots);
                }
                if (layers[il].slot_map_fill != nullptr && layers[il].slot_map_fill->data != nullptr) {
                    int32_t * fill_slots = (int32_t *) layers[il].slot_map_fill->data;
                    std::fill(fill_slots, fill_slots + layers[il].slot_map_fill->ne[1], -1);
                }
            }
        }
        return true;
    }

    bool resize_vmm(int32_t slots, int32_t previous) {
        auto & d = devices.front();
        if (d.copy_record && d.wait_copy) {
            d.copy_record(d.backend);
            d.wait_copy(d.backend);
        }
        ggml_backend_synchronize(d.backend);

        // Commit shapes and invalidate the LRU only after all projections have grown.
        const char * fail = std::getenv("BEL_EXPERT_RESIZE_FAIL_GROW");
        for (auto & g : groups) {
            for (auto * bank : g.banks) {
                if (!vmm_resize(bank->buffer, bank_bytes(bank, g.perm_slots + slots + 1)) ||
                        (slots > previous && fail && *fail && std::strcmp(fail, "0") != 0)) {
                    for (const auto & old : groups) {
                        for (auto * w : old.banks) {
                            GGML_ASSERT(vmm_resize(w->buffer, bank_bytes(w, old.n_slots + 1)));
                        }
                    }
                    return false;
                }
            }
        }
        auto resize = [](ggml_tensor * t, int32_t n) {
            t->ne[2] = n;
            t->nb[3] = n*t->nb[2];
        };
        for (auto & g : groups) {
            g.dyn_slots = slots;
            g.n_slots = g.perm_slots + slots;
            g.lru.resize_dynamic(g.n_slots);
            for (auto * bank : g.banks) {
                resize(bank, g.n_slots + 1);
                ggml_backend_tensor_memset(bank, 0, g.n_slots*bank->nb[2], bank->nb[2]);
            }
            for (int32_t il : g.layers) {
                for (auto * w : layers[il].experts) {
                    resize(bindings.at(w).cached, g.n_slots);
                }
            }
        }
        d.buf_dyn_size = estimate_device_dyn_bytes(0, slots);
        return true;
    }

    bool resize_dynamic(int32_t target_dyn_slots) {
        if ((!split_banks && !vmm_page) || no_alloc || groups.empty()) {
            return false;
        }
        const int32_t min_allowed = std::max<int32_t>(1, n_expert_used);
        int32_t clamped = std::max(target_dyn_slots, min_allowed);
        int32_t prev_dyn = 0;
        bool any_change = false;
        for (const group & g : groups) {
            if (g.n_slots == 0) continue;
            clamped = std::min(clamped, g.max_slots - g.perm_slots);
            prev_dyn = g.dyn_slots;
        }
        for (const group & g : groups) {
            if (g.n_slots > 0 && g.dyn_slots != clamped) {
                any_change = true;
                break;
            }
        }
        if (!any_change) {
            return true;
        }
        if (clamped > prev_dyn) {
            for (size_t id = 0; id < devices.size(); ++id) {
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[id].backend);
                if (!dev) continue;
                size_t free_mem = 0, tot_mem = 0;
                ggml_backend_dev_memory(dev, &free_mem, &tot_mem);
                const size_t want_bytes = estimate_device_dyn_bytes(id, clamped);
                if (tot_mem > 0 && free_mem + devices[id].buf_dyn_size < want_bytes) {
                    LLAMA_LOG_WARN("llama_moe_cache: insufficient memory to grow dynamic bank %d -> %d slots (free=%.2f MiB, need=%.2f MiB)\n",
                            prev_dyn, clamped, (free_mem + devices[id].buf_dyn_size)/1048576.0, want_bytes/1048576.0);
                    return false;
                }
            }
        }
        wait_pf_worker();
        for (auto & ly : layers) {
            ly.pf_inflight.clear();
            ly.has_fills = false;
            ly.fill_dirty = true;
            std::fill(ly.cpu_experts.begin(), ly.cpu_experts.end(), -1);
        }
        if (vmm_page) {
            return resize_vmm(clamped, prev_dyn);
        }
        for (device & d : devices) {
            ggml_backend_synchronize(d.backend);
            d.buf_dyn.reset();
            d.ctx_dyn.reset();
            d.buf_dyn_size = 0;
        }
        try {
            rebuild_dynamic_banks(clamped, clamped > prev_dyn);
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("llama_moe_cache: dynamic bank resize %d -> %d failed (%s), rolling back to %d slots\n",
                    prev_dyn, clamped, err.what(), prev_dyn);
            for (device & d : devices) {
                d.buf_dyn.reset();
                d.ctx_dyn.reset();
                d.buf_dyn_size = 0;
            }
            rebuild_dynamic_banks(prev_dyn, false);
            return false;
        }
        LLAMA_LOG_INFO("llama_moe_cache: resized dynamic bank to %d slots/group (perm=%d untouched, dyn=%.2f MiB)\n",
                clamped, groups.front().perm_slots, devices.front().buf_dyn_size/1048576.0);
        return true;
    }

    size_t estimate_device_dyn_bytes(size_t dev_idx, int32_t dyn_slots_per_group) const {
        size_t total = 0;
        const int32_t extra = split_banks ? 2 : 1;
        for (const group & g : groups) {
            if (g.n_slots == 0 || (size_t) g.id != dev_idx) continue;
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                if (vmm_page) {
                    total += bank_bytes(g.ref[ip], g.perm_slots + dyn_slots_per_group + 1) - bank_bytes(g.ref[ip], g.perm_slots);
                    continue;
                }
                total += GGML_PAD(g.ref[ip]->nb[2]*(dyn_slots_per_group + n_zero + extra), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        total += GGML_PAD(rows*sizeof(float)*(dyn_slots_per_group + n_zero + extra), alignment);
                    }
                }
            }
        }
        return total;
    }

    size_t estimate_dyn_bytes(int32_t dyn_slots_per_group) const {
        size_t total = 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            total += estimate_device_dyn_bytes(id, dyn_slots_per_group);
        }
        return total;
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, llama_moe_cache_bank bank) const {
    return pimpl->get_experts(w, bank);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) // CUDA-only Betelgeuse path
    if (pimpl->device_pull) {
        ggml_tensor * args[] = { ids };
        auto * slots = ggml_custom_4d(ctx0, GGML_TYPE_I32, ids->ne[0], ids->ne[1], 1, 1, args, 1,
                [](ggml_tensor *, int, int, void *) { GGML_ABORT("expert pull requires CUDA"); }, 1, nullptr);
        ggml_cuda_custom_dispatch::set(slots, &pimpl->layers[il].dispatch);
        if (!ggml_backend_supports_op(pimpl->backend(il), slots)) throw std::runtime_error("unsupported expert pull backend");
        ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
        g.cb(slots, "ffn_moe_pull", il);
        ggml_build_forward_expand(g.gf, slots);
        return { il, slots, nullptr, nullptr, nullptr };
    }
#endif
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
    if (pimpl->oracle_enabled && layer.cur != nullptr) {
        if (pimpl->layers[il].cur_of_lookup.size() > 64) {
            pimpl->layers[il].cur_of_lookup.clear();
        }
        pimpl->layers[il].cur_of_lookup[slots] = layer.cur;
    }

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    ggml_tensor * perm_slots = nullptr;
    if (pimpl->split_banks && pimpl->layers[il].slot_map_perm != nullptr) {
        ggml_tensor * ps = ggml_get_rows(ctx0, pimpl->layers[il].slot_map_perm, ids);
        if (ggml_backend_supports_op(pimpl->backend(il), ps)) {
            ggml_backend_sched_set_tensor_backend(g.sched, ps, pimpl->backend(il));
            g.cb(ps, "ffn_moe_perm_slots", il);
            ggml_build_forward_expand(g.gf, ps);
            perm_slots = ggml_reshape_2d(ctx0, ps, selected_experts->ne[0], selected_experts->ne[1]);
        }
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    ggml_tensor * fill_slots = nullptr;
    const auto & dev = pimpl->devices[pimpl->groups[pimpl->layers[il].ig].id];
    int32_t max_overlap = (pimpl->overlap_enabled && dev.copy_set != nullptr) ? 8 : 0;
    if (max_overlap > 0 && dev.overlap_max_batch != nullptr) {
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w != nullptr) {
                max_overlap = std::min(max_overlap, dev.overlap_max_batch(pimpl->backend(il), w->type));
            }
        }
    } else if (max_overlap > 0) {
        max_overlap = 1;
    }
    pimpl->layers[il].overlap_max_tokens = max_overlap;
    if (selected_experts->ne[1] <= max_overlap && pimpl->layers[il].slot_map_fill != nullptr) {
        ggml_tensor * fslots = ggml_get_rows(ctx0, pimpl->layers[il].slot_map_fill, ids);
        if (ggml_backend_supports_op(pimpl->backend(il), fslots)) {
            ggml_backend_sched_set_tensor_backend(g.sched, fslots, pimpl->backend(il));
            g.cb(fslots, "ffn_moe_fill_slots", il);
            fill_slots = ggml_reshape_2d(ctx0, fslots, selected_experts->ne[0], selected_experts->ne[1]);
        }
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), perm_slots, fill_slots, cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
        ggml_tensor * extra_overlap) const {
    GGML_ASSERT(lookup.slots != nullptr);

    // pre-expand cached weight views so gate/up/GLU stay adjacent for CUDA kernel fusion
    static const bool expand_views_first = []() {
        const char * e = getenv("BEL_MOE_PREEXPAND_VIEWS");
        return !e || atoi(e) != 0;
    }();
    const bool split = lookup.perm_slots != nullptr;
    if (expand_views_first) {
        for (const ggml_tensor * w : pimpl->layers[lookup.il].experts) {
            if (split) {
                if (ggml_tensor * perm = pimpl->get_experts(w, LLAMA_MOE_CACHE_BANK_PERM)) {
                    ggml_build_forward_expand(g.gf, perm);
                }
                if (ggml_tensor * dyn = pimpl->get_experts(w, LLAMA_MOE_CACHE_BANK_DYN)) {
                    ggml_build_forward_expand(g.gf, dyn);
                }
            } else if (ggml_tensor * cached = pimpl->get_experts(w)) {
                ggml_build_forward_expand(g.gf, cached);
            }
        }
    }

    const llama_moe_cache_bank slot_bank = split ? LLAMA_MOE_CACHE_BANK_DYN : LLAMA_MOE_CACHE_BANK_DEFAULT;
    if (pimpl->nemo_single_pass && selected_experts->ne[1] == 1 && lookup.fill_slots) {
        // Launch the mixer and shared FFN before the fence, then evaluate all routed experts together.
        if (extra_overlap) {
            ggml_build_forward_expand(g.gf, extra_overlap);
        }
        return build(cur, selected_experts, lookup.fill_slots, slot_bank, user_data);
    }
    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, slot_bank, user_data);
    if (split) {
        ggml_tensor * perm_out = build(cur, selected_experts, lookup.perm_slots, LLAMA_MOE_CACHE_BANK_PERM, user_data);
        ggml_build_forward_expand(g.gf, experts);
        ggml_build_forward_expand(g.gf, perm_out);
        experts = ggml_add(g.ctx0, experts, perm_out);
        g.cb(experts, "ffn_moe_perm_merged", lookup.il);
    }
    if (extra_overlap != nullptr) {
        // overlap independent GPU work (e.g. shared expert) alongside resident hits before fill transfers settle
        ggml_build_forward_expand(g.gf, experts);
        ggml_build_forward_expand(g.gf, extra_overlap);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, LLAMA_MOE_CACHE_BANK_OFF, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.fill_slots != nullptr) {
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.fill_slots, slot_bank, user_data));
        g.cb(experts, "ffn_moe_fill_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, llama_moe_cache_bank bank) const {
    return pimpl->get_scales(w, kind, bank);
}

int llama_moe_cache::copy_prefix(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy_prefix(backend, src, dst, graph);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (pimpl->vmm_page) {
            res[d.buft] += d.buf_size + d.buf_dyn_size;
        }
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
        if (d.buf_dyn) {
            res[ggml_backend_buffer_get_type(d.buf_dyn.get())] += d.buf_dyn_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

bool llama_moe_cache::has_fixed_layout() const {
    return pimpl->fixed_layout;
}

bool llama_moe_cache::has_split_banks() const {
    return pimpl->split_banks || pimpl->vmm_page;
}

int32_t llama_moe_cache::perm_slots_per_group() const {
    return pimpl->groups.empty() ? 0 : pimpl->groups.front().perm_slots;
}

int32_t llama_moe_cache::dyn_slots_per_group() const {
    return pimpl->groups.empty() ? 0 : pimpl->groups.front().dyn_slots;
}

int32_t llama_moe_cache::min_prefill_dyn_slots() const {
    int32_t res = 0;
    for (const auto & g : pimpl->groups) {
        if (g.n_slots == 0) continue;
        res = std::max(res, std::max<int32_t>(g.max_cold_layer > 0 ? pimpl->n_expert_used : 0, g.max_cold_layer));
    }
    return res;
}

int32_t llama_moe_cache::min_decode_dyn_slots() const {
    const int32_t prefill_min = min_prefill_dyn_slots();
    if (prefill_min == 0) {
        return 0;
    }
    if (pimpl->decode_min_dyn > 0) {
        const int32_t min_allowed = std::max<int32_t>(1, pimpl->n_expert_used);
        return std::max(min_allowed, std::min(pimpl->decode_min_dyn, prefill_min));
    }
    return prefill_min;
}

size_t llama_moe_cache::perm_bytes() const {
    if (!has_split_banks()) return 0;
    size_t res = 0;
    for (const auto & d : pimpl->devices) {
        res += d.buf_size;
    }
    return res;
}

size_t llama_moe_cache::dyn_bytes() const {
    size_t res = 0;
    for (const auto & d : pimpl->devices) {
        res += has_split_banks() ? d.buf_dyn_size : d.buf_size;
    }
    return res;
}

size_t llama_moe_cache::estimate_dyn_bytes(int32_t dyn_slots_per_group) const {
    return pimpl->estimate_dyn_bytes(dyn_slots_per_group);
}

uint32_t llama_moe_cache::max_safe_prefill_ubatch() const {
    if (!pimpl->fixed_layout || pimpl->groups.empty()) {
        return UINT32_MAX;
    }
    const int32_t d = dyn_slots_per_group();
    if (d >= min_prefill_dyn_slots()) {
        return UINT32_MAX;
    }
    return (uint32_t) std::max<int32_t>(1, d / std::max<int32_t>(1, pimpl->n_expert_used));
}

bool llama_moe_cache::resize_dynamic(int32_t target_dyn_slots_per_group) {
    return pimpl->resize_dynamic(target_dyn_slots_per_group);
}

llama_moe_cache_snapshot llama_moe_cache::export_snapshot() const {
    return pimpl->export_snapshot();
}

void llama_moe_cache::restore_snapshot(const llama_moe_cache_snapshot & snap) {
    pimpl->restore_snapshot(snap);
}

bool llama_moe_cache::nemo_oracle_get(int32_t src_blk, int32_t & tgt_blk,
        ggml_tensor *& scale, ggml_tensor *& bias,
        ggml_tensor *& down, ggml_tensor *& up) const {
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
    if (!pimpl->nemo_oracle) return false;
    const auto * e = pimpl->nemo_oracle->for_src_blk(src_blk);
    if (!e) return false;
    tgt_blk = e->tgt_blk;
    scale = e->scale;
    bias  = e->bias;
    down  = e->down;
    up    = e->up;
    return true;
#else
    (void) src_blk; (void) tgt_blk; (void) scale; (void) bias; (void) down; (void) up;
    return false;
#endif
}

void llama_moe_cache::nemo_oracle_set_pred(int32_t src_blk, int32_t tgt_blk,
        ggml_tensor * pred_ids, ggml_tensor * pred_scores) const {
#if defined(__linux__) && defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
    if (src_blk < 0 || src_blk >= (int32_t) pimpl->layers.size()) return;
    pimpl->layers[src_blk].nemo_pred_tgt = tgt_blk;
    pimpl->layers[src_blk].nemo_pred_ids = pred_ids;
    pimpl->layers[src_blk].nemo_pred_scores = pred_scores;
#else
    (void) src_blk; (void) tgt_blk; (void) pred_ids; (void) pred_scores;
#endif
}
