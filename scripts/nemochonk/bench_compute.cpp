// Phase C compute microbenchmarks using exact NemoChonk Nano tensor shapes and dtypes.
// Measures GPU-resident MXFP4 experts, CPU AVX2 MXFP4 experts, H2D+GPU staged execution,
// router, GDP, sparse attention + indexer, dense FFN, shared expert, latent projections, and output head.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * (double) (v.size() - 1);
    const size_t lo = (size_t) idx;
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] * (1.0 - (idx - lo)) + v[hi] * (idx - lo);
}

static void emit(FILE * jf, bool & first, const char * name, const char * device,
                 int batch, int extra, int reps, const std::vector<double> & lat_us,
                 uint64_t bytes_per_call, const char * note = "") {
    if (!first) fprintf(jf, ",\n");
    first = false;
    const double med = pct(lat_us, 0.5);
    const double p95 = pct(lat_us, 0.95);
    const double eff_gb_s = (bytes_per_call > 0 && med > 0) ? ((double) bytes_per_call / (med * 1e-6) / 1e9) : 0.0;
    fprintf(jf,
        "  {\"name\":\"%s\",\"device\":\"%s\",\"batch\":%d,\"extra\":%d,\"reps\":%d,"
        "\"med_us\":%.2f,\"p95_us\":%.2f,\"bytes_per_call\":%llu,\"eff_gb_s\":%.3f,\"note\":\"%s\"}",
        name, device, batch, extra, reps, med, p95,
        (unsigned long long) bytes_per_call, eff_gb_s, note);
    printf("  %-34s %-7s b=%2d x=%4d med=%8.1f us p95=%8.1f us bw=%7.2f GB/s %s\n",
           name, device, batch, extra, med, p95, eff_gb_s, note);
}

static void fill_mxfp4(ggml_tensor * t, ggml_backend_t dev) {
    const size_t nb = ggml_nbytes(t);
    std::vector<uint8_t> raw(nb);
    std::mt19937 rng(42);
    for (size_t i = 0; i < nb; i += 17) {
        raw[i] = 124; // 2^-3
        for (size_t j = 1; j < 17 && i + j < nb; ++j) raw[i + j] = (uint8_t) (rng() & 0xff);
    }
    ggml_backend_tensor_set(t, raw.data(), 0, nb);
    (void) dev;
}

static void fill_f32(ggml_tensor * t, float scale = 0.02f) {
    const size_t n = (size_t) ggml_nelements(t);
    std::vector<float> v(n);
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, scale);
    for (auto & x : v) x = nd(rng);
    ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(float));
}

static void fill_bf16(ggml_tensor * t) {
    const size_t nb = ggml_nbytes(t);
    std::vector<uint16_t> v(nb / 2);
    for (size_t i = 0; i < v.size(); ++i) v[i] = 0x3C00; // small ~0.0078125 in BF16 (0x3C00 = 1/128)
    ggml_backend_tensor_set(t, v.data(), 0, nb);
}

static std::vector<double> time_graph(ggml_backend_t dev, ggml_cgraph * gf, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(dev, gf);
    }
    ggml_backend_synchronize(dev);
    std::vector<double> lats;
    lats.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        const uint64_t t0 = now_ns();
        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        lats.push_back((double) (now_ns() - t0) / 1000.0);
    }
    return lats;
}

static ggml_tensor * relu_sqr_clamp16(ggml_context * ctx, ggml_tensor * x) {
    x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / 16.0f)), 16.0f);
    x = ggml_relu(ctx, x);
    return ggml_sqr(ctx, x);
}

static void bench_moe_experts(FILE * jf, bool & first, ggml_backend_t dev, const char * dev_name,
                              int n_tokens, int n_active, int n_pool, int reps) {
    constexpr int64_t D = 768;
    constexpr int64_t F = 4096;
    ggml_init_params p = { 32 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * up = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, D, F, n_pool);
    ggml_tensor * dn = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, F, D, n_pool);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_active, n_tokens);
    ggml_tensor * h = ggml_mul_mat_id(ctx, up, x, ids);
    h = relu_sqr_clamp16(ctx, h);
    ggml_tensor * y = ggml_mul_mat_id(ctx, dn, h, ids);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    fill_mxfp4(up, dev);
    fill_mxfp4(dn, dev);
    fill_f32(x);
    std::vector<int32_t> idv((size_t) n_active * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < n_active; ++k) {
            idv[t * n_active + k] = (t * 7 + k * 3) % n_pool;
        }
    }
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
    auto lats = time_graph(dev, gf, 3, reps);
    // Logical unique weights read in a token=1 layer = n_active * 3,342,336 B.
    const uint64_t bytes = (uint64_t) std::min(n_pool, n_active * n_tokens) * 3342336ULL;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    emit(jf, first, "moe_mxfp4_layer", dev_name, n_tokens, n_active, reps, lats, bytes, "up+relu2c16+down");
}

static void bench_staged_h2d_gpu(FILE * jf, bool & first, ggml_backend_t cuda, int n_miss, int reps) {
    constexpr int64_t D = 768;
    constexpr int64_t F = 4096;
    constexpr size_t UP_B = (D / 32) * 17 * F; // 1,671,168 B
    constexpr size_t DN_B = (F / 32) * 17 * D; // 1,671,168 B
    constexpr size_t EXP_B = UP_B + DN_B;

    ggml_init_params p = { 32 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * up = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, D, F, 10);
    ggml_tensor * dn = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, F, D, 10);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, 1);
    ggml_tensor * h = relu_sqr_clamp16(ctx, ggml_mul_mat_id(ctx, up, x, ids));
    ggml_tensor * y = ggml_mul_mat_id(ctx, dn, h, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    fill_mxfp4(up, cuda);
    fill_mxfp4(dn, cuda);
    fill_f32(x);
    std::vector<int32_t> idv = { 0,1,2,3,4,5,6,7,8,9 };
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));

    uint8_t * pin = nullptr;
    cudaHostAlloc((void **) &pin, (size_t) n_miss * EXP_B, cudaHostAllocDefault);
    std::memset(pin, 124, (size_t) n_miss * EXP_B);

    // Warmup
    ggml_backend_graph_compute(cuda, gf);
    ggml_backend_synchronize(cuda);

    std::vector<double> lats;
    for (int r = 0; r < reps; ++r) {
        const uint64_t t0 = now_ns();
        ggml_backend_tensor_set_async(cuda, up, pin, 0, (size_t) n_miss * UP_B);
        ggml_backend_tensor_set_async(cuda, dn, pin + (size_t) n_miss * UP_B, 0, (size_t) n_miss * DN_B);
        ggml_backend_graph_compute(cuda, gf);
        ggml_backend_synchronize(cuda);
        lats.push_back((double) (now_ns() - t0) / 1000.0);
    }
    cudaFreeHost(pin);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    emit(jf, first, "h2d_pinned_plus_gpu_moe", "CUDA", 1, n_miss, reps, lats, (uint64_t) n_miss * EXP_B, "serial H2D + 10-exp GPU");
}

static void bench_mm_bf16(FILE * jf, bool & first, ggml_backend_t dev, const char * dev_name,
                          const char * name, int64_t k, int64_t m, int n_tok, int reps) {
    ggml_init_params p = { 8 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, m);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    fill_bf16(w);
    fill_f32(x);
    auto lats = time_graph(dev, gf, 3, reps);
    const uint64_t bytes = (uint64_t) k * m * 2ULL;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    emit(jf, first, name, dev_name, n_tok, (int) m, reps, lats, bytes, "BF16 matmul");
}

static void bench_router(FILE * jf, bool & first, ggml_backend_t cuda, int n_tok, int reps) {
    ggml_init_params p = { 24 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 3072, 512);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, n_tok);
    ggml_tensor * logits = ggml_mul_mat(ctx, w, x);
    ggml_tensor * probs = ggml_sigmoid(ctx, logits);
    ggml_tensor * selp = ggml_add(ctx, probs, b);
    ggml_tensor * topk = ggml_argsort_top_k(ctx, selp, 10);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, topk);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    fill_bf16(w);
    fill_f32(b, 0.05f);
    fill_f32(x);
    auto lats = time_graph(cuda, gf, 5, reps);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    emit(jf, first, "router_512_top10", "CUDA", n_tok, 512, reps, lats, 3072ULL * 512 * 2, "BF16+sigmoid+bias+topk");
}

static void bench_gdp_block(FILE * jf, bool & first, ggml_backend_t cuda, int n_tok, int reps) {
    constexpr int64_t E = 3072, H = 24, D = 128, V = 64, R = 3, K = 4;
    constexpr int64_t CH = H * (D + R * (D + V)); // 16896
    ggml_init_params p = { 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, H * D);
    ggml_tensor * wk = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, H * D * R);
    ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, H * V * R);
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, H * V);
    ggml_tensor * wo = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H * V, E);
    ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, H * R);
    ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, H);
    ggml_tensor * convw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, CH);
    ggml_tensor * conv_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K - 1 + n_tok, CH);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, 1);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, n_tok);

    ggml_tensor * qkv = ggml_concat(ctx, ggml_mul_mat(ctx, wq, x), ggml_mul_mat(ctx, wk, x), 0);
    qkv = ggml_concat(ctx, qkv, ggml_mul_mat(ctx, wv, x), 0);
    ggml_tensor * mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, convw));
    auto part = [&](int64_t off, int64_t w, int64_t s) {
        return ggml_view_4d(ctx, mixed, w, H, s, n_tok, w * mixed->nb[0], w * H * mixed->nb[0], mixed->nb[1], off * mixed->nb[0]);
    };
    ggml_tensor * q = ggml_pad_ext(ctx, ggml_l2_norm(ctx, part(0, D, 1), 1e-6f), 0, 0, 0, 0, R - 1, 0, 0, 0);
    ggml_tensor * k = ggml_l2_norm(ctx, part(H * D, D, R), 1e-6f);
    ggml_tensor * v = ggml_pad(ctx, part(H * D * (1 + R), V, R), D - V, 0, 0, 0);
    ggml_tensor * beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wb, x));
    ggml_tensor * g = ggml_pad(ctx, ggml_reshape_3d(ctx, ggml_softplus(ctx, ggml_mul_mat(ctx, wa, x)), H, 1, n_tok), 0, R - 1, 0, 0);
    ggml_tensor * raw_out = ggml_gated_delta_net_ext(ctx,
        ggml_reshape_4d(ctx, q, D, H, n_tok * R, 1),
        ggml_reshape_4d(ctx, k, D, H, n_tok * R, 1),
        ggml_reshape_4d(ctx, v, D, H, n_tok * R, 1),
        ggml_reshape_4d(ctx, g, 1, H, n_tok * R, 1),
        ggml_reshape_4d(ctx, beta, 1, H, n_tok * R, 1),
        state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * out = ggml_view_4d(ctx, raw_out, D, H, n_tok * R, 1,
        ggml_row_size(raw_out->type, D),
        ggml_row_size(raw_out->type, D * H),
        ggml_row_size(raw_out->type, D * H * n_tok * R), 0);
    ggml_tensor * o2 = ggml_view_3d(ctx, out, V, H, n_tok, out->nb[1], R * out->nb[2], (R - 1) * out->nb[2]);
    ggml_tensor * o3 = ggml_mul(ctx, ggml_cont_2d(ctx, o2, H * V, n_tok), ggml_silu(ctx, ggml_mul_mat(ctx, wg, x)));
    ggml_tensor * y = ggml_mul_mat(ctx, wo, o3);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, qkv);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    for (ggml_tensor * t : { wq, wk, wv, wg, wo, wb, wa }) fill_bf16(t);
    for (ggml_tensor * t : { convw, conv_in, state, x }) fill_f32(t, 0.01f);
    auto lats = time_graph(cuda, gf, 3, reps);
    uint64_t wbytes = (ggml_nbytes(wq) + ggml_nbytes(wk) + ggml_nbytes(wv) + ggml_nbytes(wg) + ggml_nbytes(wo) + ggml_nbytes(wb) + ggml_nbytes(wa) + ggml_nbytes(convw) + ggml_nbytes(state));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    emit(jf, first, "gdp_full_block", "CUDA", n_tok, (int) H, reps, lats, wbytes, "qkv+conv+GDN(r=3)+gate+wo");
}

static void bench_sparse_indexer(FILE * jf, bool & first, ggml_backend_t cuda, int64_t n_kv, int reps) {
    constexpr int64_t H = 4, D = 128, TOPK = 2048;
    ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, 1, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, n_kv, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, 1, 1, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
    ggml_tensor * scores = ggml_lightning_indexer(ctx, q, k, w, mask);
    ggml_tensor * idx = ggml_top_k(ctx, scores, TOPK);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, idx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    fill_f32(q);
    fill_f32(k);
    fill_f32(w, 0.25f);
    std::vector<ggml_fp16_t> mz((size_t) n_kv, 0);
    ggml_backend_tensor_set(mask, mz.data(), 0, mz.size() * sizeof(ggml_fp16_t));
    auto lats = time_graph(cuda, gf, 5, reps);
    const uint64_t bytes = (uint64_t) n_kv * D * 4ULL;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    emit(jf, first, "dsa_indexer_topk2048", "CUDA", 1, (int) n_kv, reps, lats, bytes, "F32 K + lightning_indexer + top_k");
}

int main(int argc, char ** argv) {
    const char * out_json = argc > 1 ? argv[1] : "research/nemochonk/hw_compute.json";
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    ggml_backend_t cpu1 = ggml_backend_cpu_init();
    ggml_backend_t cpu6 = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu1, 1);
    ggml_backend_cpu_set_n_threads(cpu6, 6);
    if (!cuda || !cpu1 || !cpu6) {
        fprintf(stderr, "Failed to init backends\n");
        return 1;
    }

    FILE * jf = fopen(out_json, "w");
    fprintf(jf, "{\n  \"benchmarks\": [\n");
    bool first = true;

    printf("=== GPU-resident MXFP4 MoE expert execution (Nano shapes: 768x4096 + 4096x768) ===\n");
    for (int nt : { 1, 4, 8, 32, 64 }) {
        bench_moe_experts(jf, first, cuda, "CUDA", nt, 10, nt == 1 ? 16 : 64, nt <= 8 ? 40 : 15);
    }

    printf("\n=== CPU AVX2 MXFP4 MoE expert execution (1T vs 6T) ===\n");
    for (int na : { 1, 2, 5, 10 }) {
        bench_moe_experts(jf, first, cpu1, "CPU-1T", 1, na, 16, na <= 2 ? 15 : 8);
        bench_moe_experts(jf, first, cpu6, "CPU-6T", 1, na, 16, na <= 2 ? 20 : 10);
    }

    printf("\n=== H2D staging + GPU MoE execution (pinned, serial) ===\n");
    for (int nm : { 1, 2, 5, 10 }) {
        bench_staged_h2d_gpu(jf, first, cuda, nm, 20);
    }

    printf("\n=== Fixed trunk, router, GDP, indexer, output head ===\n");
    bench_router(jf, first, cuda, 1, 50);
    bench_router(jf, first, cuda, 32, 20);
    bench_mm_bf16(jf, first, cuda, "CUDA", "moe_latent_down", 3072, 768, 1, 40);
    bench_mm_bf16(jf, first, cuda, "CUDA", "moe_latent_up", 768, 3072, 1, 40);
    bench_mm_bf16(jf, first, cuda, "CUDA", "shared_exp_w1", 3072, 4096, 1, 40);
    bench_mm_bf16(jf, first, cuda, "CUDA", "shared_exp_w2", 4096, 3072, 1, 40);
    bench_mm_bf16(jf, first, cuda, "CUDA", "dense_ffn_w1", 3072, 12288, 1, 30);
    bench_mm_bf16(jf, first, cuda, "CUDA", "dense_ffn_w2", 12288, 3072, 1, 30);
    bench_mm_bf16(jf, first, cuda, "CUDA", "attn_wq", 3072, 4096, 1, 40);
    bench_mm_bf16(jf, first, cuda, "CUDA", "attn_wo", 4096, 3072, 1, 40);
    bench_gdp_block(jf, first, cuda, 1, 30);
    bench_gdp_block(jf, first, cuda, 32, 10);
    for (int64_t nkv : { 2048, 2560, 4096, 8192 }) {
        bench_sparse_indexer(jf, first, cuda, nkv, 30);
    }
    bench_mm_bf16(jf, first, cuda, "CUDA", "output_head_262k", 3072, 262144, 1, 20);
    bench_mm_bf16(jf, first, cpu6, "CPU-6T", "output_head_262k", 3072, 262144, 1, 5);

    fprintf(jf, "\n  ]\n}\n");
    fclose(jf);
    ggml_backend_free(cpu6);
    ggml_backend_free(cpu1);
    ggml_backend_free(cuda);
    printf("\nWrote %s\n", out_json);
    return 0;
}
