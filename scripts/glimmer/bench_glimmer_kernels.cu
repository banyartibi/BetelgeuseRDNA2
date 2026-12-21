// bench_glimmer_kernels - model-free timing of the packed Glimmer kernels at Muse Glimmer 1.5 30B
// projection shapes (n_embd 6656, n_ff 19968). Synthetic FQ4_G256 weights follow GLIMMER_PM, so
// the MT12 payload size and decode work match the real model closely.
//
//   gemv        batch 1 decode            (gemv_mt)
//   zip_verify  batch 2..47 verification  (zip_verify, split-K and single)
//   prefill     batch 512                 (unpack_mt_s8panel + quantize_s8_g256 + zip_s8_mm)
//
// usage: bench-glimmer-kernels [iters]
// Correctness is covered by test-glimmer-kernels; this only times.

#include "g04/zip_verify.cuh"

#include <chrono>
#include <cstring>
#include <random>
#include <vector>

using namespace g02e;
using namespace g03;
using namespace g04;

static int iters = 20;

template<typename F>
static double time_us(F && f) {
    for (int i = 0; i < 3; ++i) f();
    CU(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    CU(cudaEventRecord(a, 0));
    for (int i = 0; i < iters; ++i) f();
    CU(cudaEventRecord(b, 0));
    CU(cudaEventSynchronize(b));
    CU(cudaGetLastError());
    float ms = 0;
    CU(cudaEventElapsedTime(&ms, a, b));
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    return 1000.0 * ms / iters;
}

struct result { double gemv = 0, zv[64] = {}, pv[64] = {}, prefill = 0, unpack = 0; };

static void bench_shape(const char * name, int rows, int k, std::mt19937 & rng, result & res, double & bytes_out) {
    const int kg = k / 256, groups = rows * kg, tiles = groups / 32;

    // ---- synthetic weights (same distribution as the self-test, fast sampling) -----------------
    double cdf[8], acc = 0;
    for (int i = 0; i < 8; ++i) { acc += GLIMMER_PM[i]; cdf[i] = acc; }
    uint8_t mag_lut[1024];
    for (int i = 0; i < 1024; ++i) {
        const double u = (i + 0.5) / 1024 * acc;
        int m = 0;
        while (m < 7 && u > cdf[m]) ++m;
        mag_lut[i] = uint8_t(m);
    }
    std::vector<block> w(groups);
    uint64_t s = rng() | 1;
    auto next = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (int i = 0; i < groups; ++i) {
        block & b = w[i];
        const uint64_t h = next();
        const bool full = (h & 1023) < 51;
        const float o = full ? -0.25f : ((h >> 10) & 1 ? -8.5f : -7.5f);
        const float d = 0.0008f + 0.004f * float((h >> 11) & 1023) / 1023.f;
        b.meta = __halves2half2(__float2half(d), __float2half(o));
        const int shift = int(std::nearbyint(o + 7.5f));
        std::memset(b.codes, 0, sizeof(b.codes));
        for (int e = 0; e < 256; e += 4) {
            uint64_t r = next();
            for (int j = 0; j < 4; ++j, r >>= 16) {
                const int m = mag_lut[r & 1023], sg = (r >> 10) & 1;
                const int qr = sg ? m + 8 : 7 - m;
                b.codes[(e + j) / 8] |= uint32_t((qr - shift) & 15) << (4 * ((e + j) % 8));
            }
        }
    }

    block * raw;
    u32 * packed, * cursor;
    const size_t scratch_words = size_t(tiles) * (1 + MT::hdr_f + 256 + MT::max_words);
    CU(cudaMalloc(&raw, groups * sizeof(block)));
    CU(cudaMalloc(&packed, scratch_words * 4));
    CU(cudaMalloc(&cursor, 4));
    CU(cudaMemcpy(raw, w.data(), groups * sizeof(block), cudaMemcpyHostToDevice));
    const size_t pbytes = encode_mt(raw, packed, groups, cursor, k);
    CU(cudaFree(raw));
    u32 max_words = 0;
    CU(cudaMemcpyFromSymbol(&max_words, mt_max_words, sizeof(max_words)));
    const bool zv_ok = max_words + 3 <= u32(MT::scr_words) && mt_min_length >= 5;
    bytes_out += double(pbytes);

    const int max_batch = 512, chunk_rows = rows; // whole matrix per panel in the bench
    float * x_dev, * y_dev, * parts, * partial;
    activation * q_dev;
    uint4 * panel, * b_s8;
    half2 * meta;
    float2 * stats;
    CU(cudaMalloc(&x_dev, size_t(max_batch) * k * sizeof(float)));
    CU(cudaMalloc(&y_dev, size_t(max_batch) * rows * sizeof(float)));
    CU(cudaMalloc(&parts, size_t(64) * 16 * rows * sizeof(float)));
    CU(cudaMalloc(&partial, size_t(groups) * sizeof(float)));
    CU(cudaMalloc(&q_dev, size_t(64) * (k / 32) * sizeof(activation)));
    CU(cudaMalloc(&panel, size_t(groups) * 128));
    CU(cudaMalloc(&meta, size_t(groups) * sizeof(half2)));
    CU(cudaMalloc(&b_s8, size_t(max_batch) * kg * 16 * sizeof(uint4)));
    CU(cudaMalloc(&stats, size_t(max_batch) * kg * sizeof(float2)));
    {
        std::vector<float> x(size_t(max_batch) * k);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = nd(rng);
        CU(cudaMemcpy(x_dev, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    quantize<<<64 * kg, 256>>>(x_dev, q_dev, 64 * k);
    CU(cudaDeviceSynchronize());

    const double gb = double(pbytes) / 1e9;
    printf("%-10s rows=%-6d k=%-6d packed=%.1f MiB bpw=%.3f zv=%s\n", name, rows, k, pbytes / 1048576.0,
           8.0 * pbytes / (double(rows) * k), zv_ok ? "yes" : "no");

    double t = time_us([&]() { gemv_mt(packed, q_dev, y_dev, partial, rows, k, 0); });
    res.gemv += t;
    printf("  gemv        b=1    %9.1f us  %6.1f GB/s\n", t, gb / (t * 1e-6));
    for (int batch : {1, 4, 8, 16, 24, 32, 47}) {
        if (!zv_ok || (!GLIMMER_HIP && batch == 1)) continue;
        quantize_verify(x_dev, q_dev, batch, kg, 0);
        double ts = time_us([&]() { zip_verify(packed, q_dev, parts, y_dev, rows, k, batch, rows, 0); });
        double t1 = time_us([&]() { zip_verify(packed, q_dev, nullptr, y_dev, rows, k, batch, rows, 0); });
        const bool split = rows <= 19968; // what zip_verify() picks with parts != nullptr
        res.zv[batch] += split ? ts : t1;
        printf("  zip_verify  b=%-4d split %8.1f us  single %8.1f us  %6.1f GB/s  %5.2f TOPS\n", batch, ts, t1,
               gb / (std::min(ts, t1) * 1e-6), 2.0 * rows * k * batch / (std::min(ts, t1) * 1e-6) / 1e12);
    }
#if GLIMMER_HIP && defined(ZV_TUNE)
    // block/split sweep behind the zip_verify_rdna() dispatch
    for (int batch : {1, 8, 16}) {
        quantize_verify(x_dev, q_dev, batch, kg, 0);
        zv_dispatch(batch, [&](auto cols) {
            constexpr int C = decltype(cols)::value;
            auto t = [&](auto w, auto sp) {
                constexpr int W = decltype(w)::value, S = decltype(sp)::value;
                printf("  tune b=%-3d warps=%d splits=%d %8.1f us\n", batch, W, S,
                       time_us([&]() { launch_zv_rdna<C, W, S>(packed, q_dev, parts, y_dev, rows, k, batch, rows, 0); }));
            };
            using i2 = std::integral_constant<int, 2>; using i4 = std::integral_constant<int, 4>; using i8 = std::integral_constant<int, 8>;
            using i1 = std::integral_constant<int, 1>; using i6 = std::integral_constant<int, 6>;
            t(i4{}, i2{}); t(i4{}, i4{}); t(i4{}, i6{}); t(i4{}, i8{});
            t(i8{}, i1{}); t(i8{}, i2{}); t(i8{}, i4{}); t(i8{}, i6{}); t(i8{}, i8{});
        });
    }
#endif
#if GLIMMER_HIP
    // Weights resident as an unpacked INT4 panel (16 GiB profile). RDNA2 has a 128 MiB last-level cache
    // that would hold a whole projection, so cycle through copies to measure real memory reads.
    unpack_mt_s8panel(packed, panel, meta, 0, rows, k, 0);
    const size_t pn = size_t(groups) * 128;
    const int copies = int(300ull * 1048576 / pn) + 1;
    uint8_t * many;
    CU(cudaMalloc(&many, pn * copies));
    for (int i = 0; i < copies; ++i) CU(cudaMemcpy(many + pn * i, panel, pn, cudaMemcpyDeviceToDevice));
    int turn = 0;
    auto next_panel = [&]() { return reinterpret_cast<const uint4 *>(many + pn * (turn++ % copies)); };
    for (int batch : {1, 4, 8, 16, 24, 32, 47}) {
        quantize_verify(x_dev, q_dev, batch, kg, 0);
        const double tp = time_us([&]() { panel_verify(next_panel(), meta, q_dev, parts, y_dev, rows, k, batch, rows, 0); });
        res.pv[batch] += tp;
        printf("  panel       b=%-4d %8.1f us  %6.1f GB/s  %5.2f TOPS", batch, tp, groups * 132.0 / 1e9 / (tp * 1e-6), 2.0 * rows * k * batch / (tp * 1e-6) / 1e12);
        zv_dispatch(batch, [&](auto cols) {
            constexpr int C = decltype(cols)::value;
            printf("   splits 1/2/4/8/16: %.1f %.1f %.1f %.1f %.1f\n",
                time_us([&]() { launch_pv_rdna<C, 1>(next_panel(), meta, q_dev, nullptr, y_dev, rows, k, batch, rows, 0); }),
                time_us([&]() { launch_pv_rdna<C, 2>(next_panel(), meta, q_dev, parts, y_dev, rows, k, batch, rows, 0); }),
                time_us([&]() { launch_pv_rdna<C, 4>(next_panel(), meta, q_dev, parts, y_dev, rows, k, batch, rows, 0); }),
                time_us([&]() { launch_pv_rdna<C, 8>(next_panel(), meta, q_dev, parts, y_dev, rows, k, batch, rows, 0); }),
                time_us([&]() { launch_pv_rdna<C, 16>(next_panel(), meta, q_dev, parts, y_dev, rows, k, batch, rows, 0); }));
        });
    }
    CU(cudaFree(many));
#endif
    const int pb = 512;
    double tu = time_us([&]() { unpack_mt_s8panel(packed, panel, meta, 0, chunk_rows, k, 0); });
    double tq = time_us([&]() { quantize_s8_g256<<<(pb * kg + 7) / 8, 256>>>(x_dev, b_s8, stats, pb, kg); });
    double tg = time_us([&]() { zip_s8_mm(panel, meta, b_s8, stats, y_dev, k, rows, pb, rows, 0); });
    res.prefill += tu + tq + tg;
    res.unpack += tu;
    printf("  prefill     b=%d  unpack %8.1f us  quant %6.1f us  gemm %9.1f us  gemm %5.2f TOPS\n", pb, tu, tq, tg,
           2.0 * rows * k * pb / (tg * 1e-6) / 1e12);

    CU(cudaFree(packed)); CU(cudaFree(cursor));
    CU(cudaFree(x_dev)); CU(cudaFree(y_dev)); CU(cudaFree(parts)); CU(cudaFree(partial));
    CU(cudaFree(q_dev)); CU(cudaFree(panel)); CU(cudaFree(meta)); CU(cudaFree(b_s8)); CU(cudaFree(stats));
}

int main(int argc, char ** argv) {
    if (argc > 1) iters = std::max(1, atoi(argv[1]));
    cudaDeviceProp prop{};
    CU(cudaGetDeviceProperties(&prop, 0));
#if GLIMMER_HIP
    printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
#else
    printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
#endif
    init_mt_codec();
    init_zip_verify();
    std::mt19937 rng(1234);
    // One Muse Glimmer 1.5 30B layer, approximated as q/k/v/o (4 x 6656^2), gate+up (2 x 19968x6656),
    // down (6656x19968). The per-layer totals below scale these timings to the whole model.
    result tmp;
    double b1 = 0, b2 = 0, b3 = 0;
    bench_shape("attn", 6656, 6656, rng, tmp, b1);   result attn = tmp; tmp = result{};
    bench_shape("gate/up", 19968, 6656, rng, tmp, b2); result up = tmp;   tmp = result{};
    bench_shape("down", 6656, 19968, rng, tmp, b3);  result down = tmp;
    auto layer = [&](double a, double u, double d) { return 4 * a + 2 * u + d; };
    const double lbytes = 4 * b1 + 2 * b2 + b3;
    const int layers = int(std::lround(11.44 * 1048576.0 * 1024.0 / lbytes));
    printf("\nper layer (4 attn + 2 gate/up + 1 down), scaled to %d layers (11.44 GiB packed):\n", layers);
    const double g = layer(attn.gemv, up.gemv, down.gemv);
    printf("  gemv        b=1    %8.1f us/layer  model %7.2f ms  -> %6.1f tok/s plain decode\n", g, g * layers / 1e3, 1e6 / (g * layers));
    for (int batch : {1, 4, 8, 16, 24, 32, 47}) {
        const double v = layer(attn.zv[batch], up.zv[batch], down.zv[batch]);
        if (v > 0) printf("  zip_verify  b=%-4d %8.1f us/layer  model %7.2f ms per verify round\n", batch, v, v * layers / 1e3);
    }
    for (int batch : {1, 4, 8, 16, 24, 32, 47}) {
        const double v = layer(attn.pv[batch], up.pv[batch], down.pv[batch]);
        if (v > 0) printf("  panel       b=%-4d %8.1f us/layer  model %7.2f ms per verify round\n", batch, v, v * layers / 1e3);
    }
    const double p = layer(attn.prefill, up.prefill, down.prefill);
    printf("  prefill     b=512  %8.1f us/layer  model %7.2f ms  -> %6.1f tok/s (GEMMs only)\n", p, p * layers / 1e3, 512e6 / (p * layers));
    return 0;
}
