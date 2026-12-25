// Production-codec validation for nemo_bf16win_mm:
// 1. byte-exact BF16 reconstruction on real GGUF tensors (head + dense FFN)
// 2. odd-width synthetic (padding) round-trip
// 3. CUDA and CPU internal-op matmul vs ggml BF16 mul_mat (NMSE, argmax, timing)
#include "gguf.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#include "nemochonk-bf16win.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using u16 = uint16_t;
using u8 = uint8_t;
using u32 = uint32_t;

static bool read_tensor(const char * path, const char * name, std::vector<u16> & data,
                        int64_t & ne0, int64_t & ne1) {
    auto * meta = gguf_init_from_file(path, { true, nullptr });
    if (!meta) return false;
    const int id = gguf_find_tensor(meta, name);
    bool ok = id >= 0 && gguf_get_tensor_type(meta, id) == GGML_TYPE_BF16;
    if (ok) {
        const int64_t * ne = gguf_get_tensor_ne(meta, id);
        ne0 = ne[0];
        ne1 = ne[1];
        data.assign((size_t) (ne0 * ne1), 0);
        std::ifstream f(path, std::ios::binary);
        ok = f.seekg(gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, id)) &&
             f.read((char *) data.data(), data.size() * 2);
    }
    gguf_free(meta);
    return ok;
}

static ggml_backend_t make_backend(bool cuda) {
    if (!cuda) {
        return ggml_backend_cpu_init();
    }
#ifdef GGML_USE_CUDA
    static bool loaded = false;
    if (!loaded) {
        ggml_backend_load_all();
        loaded = true;
    }
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cuda_init(0);
#else
    return nullptr;
#endif
}

// run window-op and plain BF16 mul_mat for x [cols, T]; returns false on mismatch beyond tol
static bool check_mm(bool cuda, const std::vector<u16> & w, int64_t cols, int64_t rows,
                     const nemo_bf16win_packed & p, const std::vector<float> & x, int64_t T,
                     bool bench, double & nmse_out, double & maxabs_out) {
    auto * dev = make_backend(cuda);
    if (!dev) { printf("  no backend\n"); return false; }
    const size_t out_n = (size_t) (rows * T);
    std::vector<float> y_win(out_n, 0), y_ref(out_n, 0);

    auto build_and_run = [&](bool window, std::vector<float> & y, bool timing) -> double {
        auto * ctx = ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead() + (1 << 20), nullptr, true });
        auto * xin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, T);
        ggml_tensor * logits = nullptr;
        ggml_tensor * wt = nullptr;
        ggml_tensor * raw = nullptr, * codes = nullptr, * offs = nullptr, * escs = nullptr;
        if (!window) {
            wt = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows);
            logits = ggml_mul_mat(ctx, wt, xin);
        } else {
            raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) p.raw.size());
            codes = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) p.codes.size());
            offs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) p.offsets.size());
            escs = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) std::max<size_t>(p.escapes.size(), 1));
            ggml_tensor * args[5] = { xin, raw, codes, offs, escs };
            static char regular[] = "nemo_bf16win_mm";
            static char native[] = "nemo_bf16win_native";
            char * op_id = p.paired ? native : regular;
            logits = ggml_custom_4d(ctx, GGML_TYPE_F32, rows, T, 1, 1, args, 5, nullptr, 1, op_id);
            logits->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) p.base;
            logits->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) p.padded;
        }
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, logits);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        if (!buf) { printf("  alloc failed\n"); ggml_free(ctx); return -1; }
        ggml_backend_tensor_set(xin, x.data(), 0, (size_t) cols * (size_t) T * 4);
        if (window) {
            ggml_backend_tensor_set(raw, p.raw.data(), 0, p.raw.size());
            ggml_backend_tensor_set(codes, p.codes.data(), 0, p.codes.size());
            ggml_backend_tensor_set(offs, p.offsets.data(), 0, p.offsets.size() * 4);
            if (!p.escapes.empty()) ggml_backend_tensor_set(escs, p.escapes.data(), 0, p.escapes.size());
        } else {
            ggml_backend_tensor_set(wt, w.data(), 0, w.size() * 2);
        }
        using clk = std::chrono::steady_clock;
        std::vector<double> times;
        const int reps = timing ? 12 : 1;
        for (int i = 0; i < reps; ++i) {
            auto t0 = clk::now();
            if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS) { printf("  compute failed\n"); return -1; }
            ggml_backend_synchronize(dev);
            if (i >= 2) times.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
        }
        ggml_backend_tensor_get(logits, y.data(), 0, y.size() * 4);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (times.empty()) return 0.0;
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    const double ms_win = build_and_run(true, y_win, bench);
    const double ms_ref = build_and_run(false, y_ref, bench);
    if (ms_win < 0 || ms_ref < 0) { ggml_backend_free(dev); return false; }

    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const double d = (double) y_win[i] - y_ref[i];
        num += d * d; den += (double) y_ref[i] * y_ref[i]; mx = std::max(mx, std::abs(d));
    }
    nmse_out = den > 0 ? num / den : 0;
    maxabs_out = mx;
    bool argmax_ok = true;
    for (int64_t t = 0; t < T; ++t) {
        const float * a = &y_win[(size_t) t * rows];
        const float * b = &y_ref[(size_t) t * rows];
        if (std::max_element(a, a + rows) - a != std::max_element(b, b + rows) - b) argmax_ok = false;
    }
    printf("  %s rows=%lld cols=%lld T=%lld nmse=%.3g maxabs=%.3g argmax=%d win_ms=%.3f ref_ms=%.3f\n",
           cuda ? "cuda" : "cpu ", (long long) rows, (long long) cols, (long long) T,
           nmse_out, maxabs_out, (int) argmax_ok, ms_win, ms_ref);
    if (p.paired) {
        ggml_backend_free(dev);
        return memcmp(y_win.data(), y_ref.data(), out_n * sizeof(float)) == 0;
    }
    // FP64 reference (small matrices): window kernel uses exact F32 activations,
    // ggml BF16 vec quantizes activations, so window should be closer to FP64.
    if ((double) rows * cols <= 2e7) {
        double nw = 0, nr = 0, den = 0;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < rows; ++r) {
                double acc = 0;
                for (int64_t k = 0; k < cols; ++k) {
                    const uint32_t bits = (uint32_t) w[(size_t) r * cols + k] << 16;
                    float wf; memcpy(&wf, &bits, 4);
                    acc += (double) wf * (double) x[(size_t) t * cols + k];
                }
                const double dw = (double) y_win[(size_t) t * rows + r] - acc;
                const double dr = (double) y_ref[(size_t) t * rows + r] - acc;
                nw += dw * dw; nr += dr * dr; den += acc * acc;
            }
        }
        printf("    vs FP64: win_nmse=%.3g ggml_nmse=%.3g\n", nw / den, nr / den);
        ggml_backend_free(dev);
        return argmax_ok && nmse_out < 1e-4 && nw / den < 1e-9;
    }
    ggml_backend_free(dev);
    return argmax_ok && nmse_out < 1e-4;
}

int main(int argc, char ** argv) {
    const bool paired = argc == 3 && !strcmp(argv[2], "--paired");
    if (argc != 2 && !paired) { fprintf(stderr, "usage: %s model.gguf [--paired]\n", argv[0]); return 1; }
    const char * path = argv[1];
    int failures = 0;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    const struct { const char * name; bool bench; } cases[] = {
        { "output.weight", true },
        { "blk.3.ffn_up_shexp.weight", true },
        { "blk.3.ffn_down_shexp.weight", false },
        { "blk.3.ffn_latent_down.weight", false },
        { "blk.3.ffn_latent_up.weight", false },
    };
    for (const auto & c : cases) {
        std::vector<u16> w; int64_t cols = 0, rows = 0;
        if (!read_tensor(path, c.name, w, cols, rows)) { printf("%s: MISSING/not BF16\n", c.name); failures++; continue; }
        nemo_bf16win_packed p;
        auto t0 = std::chrono::steady_clock::now();
        nemo_bf16win_encode(w.data(), rows, cols, p, paired);
        const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool exact = nemo_bf16win_verify(p, w.data());
        printf("%s [cols=%lld rows=%lld] base=%u escapes=%zu packed=%zu B (%.3f BPW, raw %zu B) encode=%.2fs exact=%d\n",
               c.name, (long long) cols, (long long) rows, p.base, p.escapes.size(), (size_t) p.bytes(),
               p.bytes() * 8.0 / (double) (rows * cols), w.size() * 2, enc_s, (int) exact);
        if (!exact) failures++;
        const int64_t T = 3;
        std::vector<float> x((size_t) cols * T);
        for (auto & v : x) v = nd(rng);
        double nmse = 0, mx = 0;
        if (!check_mm(true, w, cols, rows, p, x, T, c.bench, nmse, mx)) { printf("  CUDA FAIL\n"); failures++; }
        if ((paired || c.bench) && !check_mm(true, w, cols, rows, p, x, 1, true, nmse, mx)) { printf("  CUDA T=1 FAIL\n"); failures++; }
        if (!paired && !check_mm(false, w, cols, rows, p, x, 1, false, nmse, mx)) { printf("  CPU FAIL\n"); failures++; }
    }

    // odd-width synthetic: rows=7 cols=1000 (padded 1024), escapes + zeros included
    {
        const int64_t rows = 7, cols = 1000;
        std::vector<u16> w((size_t) rows * cols);
        std::uniform_int_distribution<int> bd(0, 65535);
        for (auto & v : w) v = (u16) bd(rng);
        for (int i = 0; i < 50; ++i) w[i * 37 % w.size()] = 0;
        nemo_bf16win_packed p;
        nemo_bf16win_encode(w.data(), rows, cols, p, paired);
        const bool exact = nemo_bf16win_verify(p, w.data());
        printf("synthetic odd-width rows=%lld cols=%lld padded=%lld base=%u exact=%d\n",
               (long long) rows, (long long) cols, (long long) p.padded, p.base, (int) exact);
        std::vector<u16> decoded(w.size());
        nemo_bf16win_decode(p, decoded.data());
        if (!exact || p.padded != 1024 || w != decoded) failures++;
    }
    printf(failures ? "FAILURES=%d\n" : "ALL PASS\n", failures);
    return failures != 0;
}
