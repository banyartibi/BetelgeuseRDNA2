// test_glimmer_kernels - self-test for the packed Glimmer kernels (CUDA SM86 and HIP/RDNA).
//
// No model needed. Builds random FQ4_G256 blocks with Glimmer-like magnitude statistics,
// MT12-packs them on the GPU and checks every kernel path the packed engine uses against a CPU
// reference that uses the ggml FQ4_G256 definition (w = (nibble + o) * d):
//   codec     : pack_mt -> decode_mt(mode 1) must reproduce the original blocks bit-exactly
//   gemv      : batch 1, dp4a GEMV (decode_mt mode 0)
//   zipverify : fused MT12 decode + mma.m16n8k32.s8 (batch 2..16, split-K and single)
//   verify_mm : s8 panel + mma (batch <= 47, split and non-split)
//   zip_s8    : ZipGEMM prefill, ldmatrix + mma + cp.async pipeline (batch >= 48)
// On HIP the Tensor-Core instructions are emulated (glimmer_gpu_compat.cuh); a layout error shows
// up here as a relative error of order 1, a correct port stays at float rounding level.

#include "g04/zip_verify.cuh"

#include <cinttypes>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace g02e;
using namespace g03;
using namespace g04;

static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(float(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(float(m | 1024), int(e) - 25);
    return s ? -v : v;
}
static uint16_t f2h(float f) { // round to nearest even, normal range only (enough for scales/offsets)
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000;
    int e = int((x >> 23) & 255) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0) return uint16_t(s);
    uint32_t h = (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;
    return uint16_t(s | h);
}

struct host_block { uint16_t d, o; uint32_t codes[32]; };
static_assert(sizeof(host_block) == sizeof(block));

static int failures = 0;
static void report(const char * name, int batch, double err, double tol) {
    const bool ok = err <= tol;
    if (!ok) ++failures;
    printf("  %-28s batch=%-4d max_rel_err=%.3e  %s\n", name, batch, err, ok ? "OK" : "FAIL");
}

// max |a-b| / max |ref| over a [batch][rows] matrix
static double rel_err(const std::vector<float> & got, const std::vector<double> & ref) {
    double num = 0, den = 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        num = std::max(num, std::fabs(double(got[i]) - ref[i]));
        den = std::max(den, std::fabs(ref[i]));
    }
    return num / den;
}

static void run_shape(int rows, int k, std::mt19937 & rng) {
    const int kg = k / 256, groups = rows * kg, tiles = groups / 32;
    printf("shape rows=%d k=%d\n", rows, k);

    // ---- weights: Glimmer-like centered magnitudes, mostly compact headers --------------------
    std::discrete_distribution<int> mag(std::begin(GLIMMER_PM), std::end(GLIMMER_PM));
    std::uniform_real_distribution<float> uni(0.f, 1.f);
    std::vector<host_block> w(groups);
    std::vector<float> wd(size_t(rows) * k); // dequantized reference, [rows][k]
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < kg; ++g) {
            host_block & b = w[size_t(r) * kg + g];
            const bool full = uni(rng) < 0.05f;               // exercise the 68-word full header too
            const float o = full ? -0.25f : -7.5f - (uni(rng) < 0.5f ? 0.f : 1.f);
            b.d = f2h(0.0008f + 0.004f * uni(rng));
            b.o = f2h(o);
            const int shift = int(std::nearbyint(h2f(b.o) + 7.5f));
            std::memset(b.codes, 0, sizeof(b.codes));
            for (int e = 0; e < 256; ++e) {
                const int m = mag(rng), s = uni(rng) < 0.5f;
                const int qr = s ? m + 8 : 7 - m;
                const int nib = (qr - shift) & 15;
                b.codes[e / 8] |= uint32_t(nib) << (4 * (e % 8));
                wd[size_t(r) * k + g * 256 + e] = (float(nib) + h2f(b.o)) * h2f(b.d);
            }
        }
    }

    // ---- MT12 pack + bit-exact audit ---------------------------------------------------------------
    block * raw, * check;
    u32 * packed, * cursor;
    const size_t scratch_words = size_t(tiles) * (1 + MT::hdr_f + 256 + MT::max_words);
    CU(cudaMalloc(&raw, groups * sizeof(block)));
    CU(cudaMalloc(&check, groups * sizeof(block)));
    CU(cudaMalloc(&packed, scratch_words * 4));
    CU(cudaMalloc(&cursor, 4));
    CU(cudaMemcpy(raw, w.data(), groups * sizeof(block), cudaMemcpyHostToDevice));
    // pack_mt walks tiles of 32 rows x 1 group; encode_mt expects rows grouped by 32
    const size_t pbytes = encode_mt(raw, packed, groups, cursor, k);
    unpack_mt_audit(packed, check, 0, groups, k, 0);
    CU(cudaDeviceSynchronize());
    std::vector<host_block> back(groups);
    CU(cudaMemcpy(back.data(), check, groups * sizeof(block), cudaMemcpyDeviceToHost));
    const bool exact = std::memcmp(back.data(), w.data(), groups * sizeof(block)) == 0;
    if (!exact) ++failures;
    u32 max_words = 0;
    CU(cudaMemcpyFromSymbol(&max_words, mt_max_words, sizeof(max_words)));
    printf("  %-28s packed_bpw=%.3f max_words=%u min_len=%d  %s\n", "codec roundtrip",
           8.0 * pbytes / (double(rows) * k), max_words, mt_min_length, exact ? "OK (bit-exact)" : "FAIL");
    const bool zv_ok = max_words + 3 <= u32(MT::scr_words) && mt_min_length >= 5;

    // ---- buffers ---------------------------------------------------------------------------------------
    const int max_batch = 256;
    float * x_dev, * y_dev, * parts, * partial;
    activation * q_dev;
    uint4 * panel, * b_s8;
    half2 * meta;
    float2 * stats;
    CU(cudaMalloc(&x_dev, size_t(max_batch) * k * sizeof(float)));
    CU(cudaMalloc(&y_dev, size_t(max_batch) * rows * sizeof(float)));
    CU(cudaMalloc(&parts, size_t(max_batch) * std::max(kg, 4) * rows * sizeof(float)));
    CU(cudaMalloc(&partial, size_t(groups) * sizeof(float)));
    CU(cudaMalloc(&q_dev, size_t(max_batch) * (k / 32) * sizeof(activation)));
    CU(cudaMalloc(&panel, size_t(groups) * 128));
    CU(cudaMalloc(&meta, size_t(groups) * sizeof(half2)));
    CU(cudaMalloc(&b_s8, size_t(max_batch) * kg * 16 * sizeof(uint4)));
    CU(cudaMalloc(&stats, size_t(max_batch) * kg * sizeof(float2)));
    unpack_mt_s8panel(packed, panel, meta, 0, rows, k, 0);

    std::normal_distribution<float> nd(0.f, 1.f);
    auto run = [&](int batch) {
        std::vector<float> x(size_t(batch) * k);
        for (auto & v : x) v = nd(rng);
        CU(cudaMemcpy(x_dev, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> y(size_t(batch) * rows);
        auto fetch = [&]() {
            CU(cudaGetLastError());
            CU(cudaDeviceSynchronize());
            CU(cudaMemcpy(y.data(), y_dev, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        };

        if (batch <= 47) {
            // G32 activations as produced on the device: reference = exact formula on those values
            quantize<<<batch * kg, 256>>>(x_dev, q_dev, batch * k);
            CU(cudaDeviceSynchronize());
            std::vector<uint8_t> qa(size_t(batch) * (k / 32) * sizeof(activation));
            CU(cudaMemcpy(qa.data(), q_dev, qa.size(), cudaMemcpyDeviceToHost));
            std::vector<double> ref(size_t(batch) * rows);
            for (int t = 0; t < batch; ++t) {
                for (int r = 0; r < rows; ++r) {
                    double acc = 0;
                    for (int a = 0; a < k / 32; ++a) {
                        const uint8_t * ap = qa.data() + (size_t(t) * (k / 32) + a) * sizeof(activation);
                        const int8_t * qv = reinterpret_cast<const int8_t *>(ap);
                        uint16_t dsx, dsy;
                        std::memcpy(&dsx, ap + 32, 2);
                        std::memcpy(&dsy, ap + 34, 2);
                        const host_block & b = w[size_t(r) * kg + a / 8];
                        const double d = h2f(b.d), o = h2f(b.o);
                        double dot = 0;
                        for (int i = 0; i < 32; ++i) {
                            const int e = (a % 8) * 32 + i;
                            const int nib = (b.codes[e / 8] >> (4 * (e % 8))) & 15;
                            dot += double(nib) * qv[i];
                        }
                        acc += d * (h2f(dsx) * dot + o * h2f(dsy));
                    }
                    ref[size_t(t) * rows + r] = acc;
                }
            }
            if (batch == 1) {
                gemv_mt(packed, q_dev, y_dev, partial, rows, k, 0);
                fetch(); report("gemv (dp4a)", batch, rel_err(y, ref), 1e-4);
            }
            if (batch >= (GLIMMER_HIP ? 1 : 2)) {
                if (zv_ok) {
                    quantize_verify(x_dev, q_dev, batch, kg, 0);
                    zip_verify(packed, q_dev, parts, y_dev, rows, k, batch, rows, 0);
                    fetch(); report("zip_verify split-K", batch, rel_err(y, ref), 1e-4);
                    zip_verify(packed, q_dev, nullptr, y_dev, rows, k, batch, rows, 0);
                    fetch(); report("zip_verify single", batch, rel_err(y, ref), 1e-4);
#if GLIMMER_HIP
                    panel_verify(panel, meta, q_dev, parts, y_dev, rows, k, batch, rows, 0);
                    fetch(); report("panel_verify split-K", batch, rel_err(y, ref), 1e-4);
                    panel_verify(panel, meta, q_dev, nullptr, y_dev, rows, k, batch, rows, 0);
                    fetch(); report("panel_verify single", batch, rel_err(y, ref), 1e-4);
#endif
                } else {
                    printf("  zip_verify skipped (payload exceeds scratch, engine falls back to verify_mm)\n");
                }
            }
            if (batch >= 2) {
                quantize<<<batch * kg, 256>>>(x_dev, q_dev, batch * k); // back to the generic layout
                verify_mm<16, false><<<dim3(rows / 64, (batch + 15) / 16), 128>>>(panel, meta, q_dev, y_dev, kg, batch, rows);
                fetch(); report("verify_mm", batch, rel_err(y, ref), 1e-4);
                verify_mm<16, true><<<dim3(rows / 64, (batch + 15) / 16, kg), 128>>>(panel, meta, q_dev, parts, kg, batch, rows);
                finish_mm<<<dim3((rows + 127) / 128, batch), 128>>>(parts, y_dev, rows, kg, rows);
                fetch(); report("verify_mm split", batch, rel_err(y, ref), 1e-4);
            }
        } else {
            // ZipGEMM prefill: G256 s8 activations; reference replays that quantization on the CPU
            quantize_s8_g256<<<(batch * kg + 7) / 8, 256>>>(x_dev, b_s8, stats, batch, kg);
            zip_s8_mm(panel, meta, b_s8, stats, y_dev, k, rows, batch, rows, 0);
            fetch();
            std::vector<double> ref(size_t(batch) * rows);
            std::vector<int> q(k);
            std::vector<float> dx(kg);
            std::vector<int> qs(kg);
            for (int t = 0; t < batch; ++t) {
                for (int g = 0; g < kg; ++g) {
                    float vmax = 0.f;
                    for (int i = 0; i < 256; ++i) vmax = std::max(vmax, std::fabs(x[size_t(t) * k + g * 256 + i]));
                    const float inv = vmax > 0.f ? 127.f / vmax : 0.f;
                    int s = 0;
                    for (int i = 0; i < 256; ++i) { q[g * 256 + i] = int(std::nearbyint(x[size_t(t) * k + g * 256 + i] * inv)); s += q[g * 256 + i]; }
                    dx[g] = vmax / 127.f;
                    qs[g] = s;
                }
                for (int r = 0; r < rows; ++r) {
                    double acc = 0;
                    for (int g = 0; g < kg; ++g) {
                        const host_block & b = w[size_t(r) * kg + g];
                        long dot = 0;
                        for (int e = 0; e < 256; ++e) dot += long((b.codes[e / 8] >> (4 * (e % 8))) & 15) * q[g * 256 + e];
                        acc += double(h2f(b.d)) * dx[g] * (double(dot) + double(h2f(b.o)) * qs[g]);
                    }
                    ref[size_t(t) * rows + r] = acc;
                }
            }
            report("zip_s8_gemm (prefill)", batch, rel_err(y, ref), 1e-4);
        }
    };
    for (int batch : {1, 2, 3, 8, 13, 16, 24, 31, 47, 48, 64, 130, 200}) run(batch);

    CU(cudaFree(raw)); CU(cudaFree(check)); CU(cudaFree(packed)); CU(cudaFree(cursor));
    CU(cudaFree(x_dev)); CU(cudaFree(y_dev)); CU(cudaFree(parts)); CU(cudaFree(partial));
    CU(cudaFree(q_dev)); CU(cudaFree(panel)); CU(cudaFree(meta)); CU(cudaFree(b_s8)); CU(cudaFree(stats));
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CU(cudaGetDevice(&dev));
    CU(cudaGetDeviceProperties(&prop, dev));
#if GLIMMER_HIP
    printf("device: %s (%s, warpSize=%d)\n", prop.name, prop.gcnArchName, prop.warpSize);
#else
    printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
#endif
    init_mt_codec();
    init_zip_verify();
    std::mt19937 rng(1234);
    run_shape(512, 6656, rng);   // attention q/k/v/gate/out (K = n_embd)
    run_shape(576, 4096, rng);   // 64-row ZipGEMM tile path, K = 4096
    run_shape(256, 19968, rng);  // ffn_down (K = n_ff)
    printf(failures ? "RESULT: %d FAILURE(S)\n" : "RESULT: all Glimmer kernel paths OK\n", failures);
    return failures ? 1 : 0;
}
