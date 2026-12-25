// Phase A regression test: 512-expert top-10 indexing, MXFP4 mul_mat_id sentinel safety,
// and sparse-fill kernel boundary check on CPU and CUDA.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void fill_mxfp4_deterministic(std::vector<uint8_t> & buf, int64_t ne0, int64_t ne1, int64_t ne2, uint32_t seed) {
    // block_mxfp4: 17 bytes per 32 elements (1B E8M0 scale + 16B packed nibbles)
    const int64_t n_blocks = (ne0 / 32) * ne1 * ne2;
    buf.resize((size_t) n_blocks * 17);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> exp_dist(121, 126); // 2^-6 .. 2^-1
    std::uniform_int_distribution<int> nib_dist(0, 255);
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t * p = buf.data() + (size_t) b * 17;
        p[0] = (uint8_t) exp_dist(rng);
        for (int j = 0; j < 16; ++j) {
            p[1 + j] = (uint8_t) nib_dist(rng);
        }
    }
}

static bool run_mul_mat_id_case(
    ggml_backend_t dev,
    const char * dev_name,
    const std::vector<uint8_t> & w_raw,
    int64_t ne00,
    int64_t ne01,
    int64_t ne02,
    int64_t n_used,
    int64_t n_tokens,
    bool use_sentinel,
    bool sparse_fill_name,
    const std::vector<float> & x_f32,
    const std::vector<int32_t> & ids_in,
    std::vector<float> & out_f32,
    bool expect_sentinel_safe) {

    ggml_init_params p = { 32 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, ne00, ne01, ne02);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne00, 1, n_tokens);
    // Use a slot-map GET_ROWS if sparse_fill_name is requested so mmvq.cu sees "moe_cache.slot_map_fill-".
    ggml_tensor * ids_src = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * smap = nullptr;
    ggml_tensor * raw_ids = nullptr;
    if (sparse_fill_name) {
        smap = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, ne02);
        ggml_set_name(smap, "moe_cache.slot_map_fill-3");
        raw_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_used * n_tokens);
        ids_src = ggml_get_rows(ctx, smap, raw_ids);
        ids = ggml_reshape_2d(ctx, ids_src, n_used, n_tokens);
    } else {
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    }
    ggml_tensor * dst = ggml_mul_mat_id(ctx, w, x, ids);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    if (!buf) {
        fprintf(stderr, "[%s] alloc failed\n", dev_name);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(w, w_raw.data(), 0, w_raw.size());
    ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
    if (sparse_fill_name) {
        std::vector<int32_t> identity(ne02);
        for (int64_t i = 0; i < ne02; ++i) {
            identity[i] = (int32_t) i;
        }
        // Map expert index 0 to -1 when use_sentinel is enabled; keep raw_ids valid [0..ne02-1].
        std::vector<int32_t> mapped_raw(ids_in.size());
        std::vector<int32_t> smap_data(ne02, -1);
        for (int64_t i = 0; i < ne02; ++i) {
            smap_data[i] = (int32_t) i;
        }
        if (use_sentinel) {
            // Reserve expert 509 (not present in valid ids_in) as the sentinel mapping to -1.
            smap_data[ne02 - 3] = -1;
        }
        for (size_t i = 0; i < ids_in.size(); ++i) {
            mapped_raw[i] = ids_in[i] < 0 ? (int32_t) (ne02 - 3) : ids_in[i];
        }
        ggml_backend_tensor_set(smap, smap_data.data(), 0, smap_data.size() * sizeof(int32_t));
        ggml_backend_tensor_set(raw_ids, mapped_raw.data(), 0, mapped_raw.size() * sizeof(int32_t));
    } else {
        ggml_backend_tensor_set(ids, ids_in.data(), 0, ids_in.size() * sizeof(int32_t));
    }

    ggml_status st = ggml_backend_graph_compute(dev, gf);
    ggml_backend_synchronize(dev);
    bool ok = (st == GGML_STATUS_SUCCESS);
    out_f32.resize((size_t) ne01 * n_used * n_tokens);
    if (ok) {
        ggml_backend_tensor_get(dst, out_f32.data(), 0, out_f32.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (!ok) {
        fprintf(stderr, "[%s] compute failed for t=%lld sent=%d sparse=%d\n",
                dev_name, (long long) n_tokens, (int) use_sentinel, (int) sparse_fill_name);
        return false;
    }

    int bad_zero = 0;
    int bad_nan = 0;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t eid = ids_in[t * n_used + k];
            for (int64_t r = 0; r < ne01; ++r) {
                const float v = out_f32[(t * n_used + k) * ne01 + r];
                if (!std::isfinite(v)) {
                    bad_nan++;
                }
                if (eid < 0 && v != 0.0f) {
                    bad_zero++;
                }
            }
        }
    }
    if (expect_sentinel_safe && (bad_nan > 0 || bad_zero > 0)) {
        fprintf(stderr, "[%s] FAIL sentinel check t=%lld sent=%d sparse=%d: bad_nan=%d bad_zero=%d\n",
                dev_name, (long long) n_tokens, (int) use_sentinel, (int) sparse_fill_name, bad_nan, bad_zero);
        return false;
    }
    if (!expect_sentinel_safe) {
        printf("[%s] PROBE t=%2lld sent=%d sparse=%d: bad_nan=%d bad_zero=%d (expected unsafe on MMQ/mmid.cu for -1)\n",
               dev_name, (long long) n_tokens, (int) use_sentinel, (int) sparse_fill_name, bad_nan, bad_zero);
    }
    return true;
}

static bool test_topk_512(ggml_backend_t dev, const char * dev_name) {
    constexpr int64_t N_EXP = 512;
    constexpr int64_t N_USED = 10;
    constexpr int64_t N_TOK = 4;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(N_EXP * N_TOK), bias(N_EXP);
    for (auto & v : logits) v = nd(rng);
    for (auto & v : bias) v = nd(rng) * 0.25f;
    // Force experts 511, 500, 256 to win clearly on token 0 after sigmoid+bias.
    logits[511] = 4.0f; bias[511] = 5.0f;
    logits[500] = 3.5f; bias[500] = 4.5f;
    logits[256] = 3.0f; bias[256] = 4.0f;

    ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EXP, N_TOK);
    ggml_tensor * t_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_EXP);
    ggml_tensor * t_probs = ggml_sigmoid(ctx, t_logits);
    ggml_tensor * t_sel_p = ggml_add(ctx, t_probs, t_bias); // score-space bias (NemoChonk)
    ggml_tensor * t_topk = ggml_cont(ctx, ggml_argsort_top_k(ctx, t_sel_p, N_USED));
    ggml_tensor * t_w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, t_probs, 1, N_EXP, N_TOK), t_topk);
    ggml_tensor * t_w2 = ggml_reshape_2d(ctx, t_w, N_USED, N_TOK);
    ggml_tensor * t_sum = ggml_clamp(ctx, ggml_sum_rows(ctx, t_w2), 6.103515625e-5f, INFINITY);
    ggml_tensor * t_wn = ggml_scale(ctx, ggml_div(ctx, t_w2, t_sum), 3.16f);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_topk);
    ggml_build_forward_expand(gf, t_wn);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    ggml_backend_tensor_set(t_logits, logits.data(), 0, logits.size() * sizeof(float));
    ggml_backend_tensor_set(t_bias, bias.data(), 0, bias.size() * sizeof(float));
    ggml_backend_graph_compute(dev, gf);
    ggml_backend_synchronize(dev);

    std::vector<int32_t> topk(N_USED * N_TOK);
    std::vector<float> wn(N_USED * N_TOK);
    ggml_backend_tensor_get(t_topk, topk.data(), 0, topk.size() * sizeof(int32_t));
    ggml_backend_tensor_get(t_wn, wn.data(), 0, wn.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    double max_w_err = 0.0;
    int id_mismatch = 0;
    for (int64_t t = 0; t < N_TOK; ++t) {
        std::vector<std::pair<double, int32_t>> ref;
        ref.reserve(N_EXP);
        for (int64_t e = 0; e < N_EXP; ++e) {
            double pr = 1.0 / (1.0 + std::exp(-(double) logits[t * N_EXP + e]));
            ref.push_back({ pr + (double) bias[e], (int32_t) e });
        }
        std::partial_sort(ref.begin(), ref.begin() + N_USED, ref.end(),
            [](const auto & a, const auto & b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        double s = 0.0;
        for (int64_t k = 0; k < N_USED; ++k) {
            const int32_t e = ref[k].second;
            s += 1.0 / (1.0 + std::exp(-(double) logits[t * N_EXP + e]));
            if (topk[t * N_USED + k] != e) {
                if (t == 1) printf("  [%s] t=1 k=%lld got=%d (%.6f) ref=%d (%.6f)\n", dev_name, (long long) k, topk[t*N_USED+k], wn[t*N_USED+k], e, 1.0/(1.0+std::exp(-(double)logits[t*N_EXP+e])) + bias[e]);
                id_mismatch++;
            }
        }
        for (int64_t k = 0; k < N_USED; ++k) {
            const int32_t e = ref[k].second;
            const double w_ref = (1.0 / (1.0 + std::exp(-(double) logits[t * N_EXP + e]))) / std::max(s, 6.103515625e-5) * 3.16;
            max_w_err = std::max(max_w_err, std::fabs(w_ref - (double) wn[t * N_USED + k]));
        }
    }
        const bool ok = (id_mismatch == 0 && max_w_err < 1e-5 && topk[0] == 511 && topk[1] == 500 && topk[2] == 256);
    printf("[%s] 512-expert top-10 router: %s (id_mismatch=%d max_w_err=%.3e top3=[%d,%d,%d])\n",
           dev_name, ok ? "PASS" : "FAIL", id_mismatch, max_w_err, topk[0], topk[1], topk[2]);
    return ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 6);
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (!cpu || !cuda) {
        fprintf(stderr, "Failed to init CPU/CUDA backends\n");
        return 1;
    }

    bool all_ok = true;
    all_ok &= test_topk_512(cpu, "CPU");
    all_ok &= test_topk_512(cuda, "CUDA");

    // Nano actual routed expert w1 shape: [768, 4096, 512] MXFP4 (~855 MB? Wait: 512*1.67MB = 855MB; use ne01=256 for fast exhaustive test + ne01=4096 for t=1,7,8!)
    constexpr int64_t NE00 = 768;
    constexpr int64_t NE01 = 256;
    constexpr int64_t NE02 = 512;
    constexpr int64_t N_USED = 10;

    std::vector<uint8_t> w_raw;
    fill_mxfp4_deterministic(w_raw, NE00, NE01, NE02, 777);

    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const std::vector<int64_t> batch_sizes = { 1, 2, 4, 6, 7, 8, 16, 32 };
    for (int64_t nt : batch_sizes) {
        std::vector<float> x_f32((size_t) NE00 * nt);
        for (auto & v : x_f32) v = nd(rng);
        std::vector<int32_t> ids_valid((size_t) N_USED * nt), ids_sent((size_t) N_USED * nt);
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t k = 0; k < N_USED; ++k) {
                int32_t eid = (int32_t) ((t * 37 + k * 53 + (k == 9 ? 511 : 0)) % NE02);
                if (eid == NE02 - 3) eid = 0;
                ids_valid[t * N_USED + k] = eid;
                // Mark half the slots (and all of slot 9 on token 0) as -1 sentinels.
                ids_sent[t * N_USED + k] = ((k % 2 == 1) || (t == 0 && k == 8)) ? -1 : eid;
            }
        }
        // Include expert 511 explicitly.
        ids_valid[0] = 511;
        ids_sent[0] = 511;

        std::vector<float> out_cpu_v, out_gpu_v, out_cpu_s, out_gpu_s, out_gpu_sp;
        all_ok &= run_mul_mat_id_case(cpu, "CPU", w_raw, NE00, NE01, NE02, N_USED, nt, false, false, x_f32, ids_valid, out_cpu_v, true);
        all_ok &= run_mul_mat_id_case(cuda, "CUDA", w_raw, NE00, NE01, NE02, N_USED, nt, false, false, x_f32, ids_valid, out_gpu_v, true);

        double max_abs_v = 0.0, num = 0.0, den = 0.0;
        for (size_t i = 0; i < out_cpu_v.size(); ++i) {
            double d = (double) out_cpu_v[i] - (double) out_gpu_v[i];
            max_abs_v = std::max(max_abs_v, std::fabs(d));
            num += d * d;
            den += (double) out_cpu_v[i] * (double) out_cpu_v[i];
        }
        double nmse_v = den > 0 ? num / den : 0.0;

        // Sentinel test: CPU and CUDA for nt <= 7 (MMVQ path) must be safe.
        const bool cuda_mmvq_path = (nt <= 7);
        all_ok &= run_mul_mat_id_case(cpu, "CPU", w_raw, NE00, NE01, NE02, N_USED, nt, true, false, x_f32, ids_sent, out_cpu_s, true);
        bool gpu_sent_ok = run_mul_mat_id_case(cuda, "CUDA", w_raw, NE00, NE01, NE02, N_USED, nt, true, false, x_f32, ids_sent, out_gpu_s, cuda_mmvq_path);
        if (cuda_mmvq_path) {
            all_ok &= gpu_sent_ok;
        }
        double max_abs_s = 0.0;
        if (gpu_sent_ok) {
            for (size_t i = 0; i < out_cpu_s.size(); ++i) {
                max_abs_s = std::max(max_abs_s, std::fabs((double) out_cpu_s[i] - (double) out_gpu_s[i]));
            }
        }
        // Sparse-fill kernel check (triggered when 1 < nt <= 7 and tensor name contains "moe_cache.slot_map_fill-").
        if (nt > 1 && nt <= 7) {
            all_ok &= run_mul_mat_id_case(cuda, "CUDA-sparse", w_raw, NE00, NE01, NE02, N_USED, nt, true, true, x_f32, ids_sent, out_gpu_sp, true);
            double max_abs_sp = 0.0;
            for (size_t i = 0; i < out_cpu_s.size(); ++i) {
                max_abs_sp = std::max(max_abs_sp, std::fabs((double) out_cpu_s[i] - (double) out_gpu_sp[i]));
            }
            printf("  t=%2lld valid nmse=%.3e max_abs=%.3e | sent max_abs=%.3e | sparse_fill max_abs=%.3e (%s)\n",
                   (long long) nt, nmse_v, max_abs_v, max_abs_s, max_abs_sp, nt * N_USED <= 64 ? "sparse_kernel" : "fallback_mmvq");
        } else {
            printf("  t=%2lld valid nmse=%.3e max_abs=%.3e | sent_safe=%d max_abs=%.3e\n",
                   (long long) nt, nmse_v, max_abs_v, (int) cuda_mmvq_path, max_abs_s);
        }
    }

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    printf("\nSUMMARY: %s\n", all_ok ? "ALL REQUIRED CHECKS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
