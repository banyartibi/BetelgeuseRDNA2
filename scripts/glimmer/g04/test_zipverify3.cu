#include "zip_verify.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using namespace g02e;
using namespace g03;
using namespace g04;

static float time_ms(int reps, std::function<void()> fn) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    fn(); fn(); CU(cudaDeviceSynchronize());
    CU(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) fn();
    CU(cudaEventRecord(b)); CU(cudaEventSynchronize(b));
    float ms = 0; CU(cudaEventElapsedTime(&ms, a, b));
    CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
    return ms / reps;
}

static void check_layout() {
    constexpr int kg = 78;
    std::mt19937 rng(76);
    std::normal_distribution<float> dist(0.f, 0.25f);
    for (int batch : {2, 7, 8, 14, 16, 17, 31, 32, 47}) {
        const int count = kg * batch * 8;
        std::vector<float> input(count * 32);
        for (size_t i = 32; i < input.size(); ++i) input[i] = dist(rng);
        float * x;
        activation * q;
        CU(cudaMalloc(&x, input.size() * sizeof(float)));
        CU(cudaMalloc(&q, count * sizeof(activation)));
        CU(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<activation> ref(count);
        std::vector<uint8_t> packed(count * sizeof(activation));
        quantize<<<batch * kg, 256>>>(x, q, int(input.size()));
        CU(cudaMemcpy(ref.data(), q, packed.size(), cudaMemcpyDeviceToHost));
        quantize_zip<<<batch * kg, 256>>>(x, q, kg, batch);
        CU(cudaMemcpy(packed.data(), q, packed.size(), cudaMemcpyDeviceToHost));
        for (int sb = 0; sb < kg * 8; ++sb) {
            for (int t = 0; t < batch; ++t) {
                const auto & a = ref[t * kg * 8 + sb];
                const int i = sb * batch + t;
                GGML_ASSERT(!memcmp(a.q, packed.data() + (2 * sb * batch + t) * 16, 16));
                GGML_ASSERT(!memcmp(a.q + 4, packed.data() + ((2 * sb + 1) * batch + t) * 16, 16));
                GGML_ASSERT(!memcmp(&a.ds, packed.data() + count * 32 + i * sizeof(half2), sizeof(half2)));
            }
        }
        CU(cudaFree(x));
        CU(cudaFree(q));
    }
    printf("ZipVerify activation layout matches GEMV\n");
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_zipverify3 target.gguf\n");
        return 1;
    }
    auto * model = open_model(argv[1], false, false);
    init_mt_codec();
    init_zip_verify();
    check_layout();
    int b1 = 0, b2 = 0, b4 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, zip_verify_k<16, 4, 1>, 128, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, zip_verify_k<16, 2, 2>, 64, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b4, zip_verify_k<16, 2, 4>, 64, 0));
    printf("occ blocks/SM: w4_s1=%d w2_s2=%d w2_s4=%d\n", b1, b2, b4);

    const char * names[] = { "blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "output.weight" };
    for (const char * nm : names) {
        ggml_tensor * t = nullptr;
        for (const auto & item : llama_internal_get_tensor_map(model)) if (item.first == nm) { t = item.second; break; }
        GGML_ASSERT(t);
        const int rows = int(t->ne[1]), k = int(t->ne[0]), kg = k / 256, groups = rows * kg;
        const int rchunk = std::min(rows, 16384); // output.weight too big? no, 661 MiB fits fine, slice 16K for speed
        const int test_rows = (rows > 32768) ? 32768 : rows;
        const int tgroups = test_rows * kg;
        block * raw; u32 * scratch, * packed, * cursor;
        CU(cudaMalloc(&raw, size_t(tgroups) * sizeof(block)));
        CU(cudaMalloc(&scratch, size_t(tgroups / 32) * (1 + MT::hdr_f + 256 + MT::max_words) * 4));
        CU(cudaMalloc(&cursor, 4));
        CU(cudaMemcpy(raw, t->data, size_t(tgroups) * sizeof(block), cudaMemcpyHostToDevice));
        size_t pbytes = encode_mt(raw, scratch, tgroups, cursor, k);
        u32 max_words;
        CU(cudaMemcpyFromSymbol(&max_words, mt_max_words, sizeof(max_words)));
        GGML_ASSERT(mt_min_length >= 5 && max_words + 3 <= MT::scr_words);
        CU(cudaMalloc(&packed, pbytes));
        CU(cudaMemcpy(packed, scratch, pbytes, cudaMemcpyDeviceToDevice));
        CU(cudaFree(raw)); CU(cudaFree(scratch)); CU(cudaFree(cursor));

        uint4 * panel; half2 * meta; float * parts, * sparts, * y_ref, * y_new, * x_dev; activation * q_dev, * q_zip;
        CU(cudaMalloc(&panel, size_t(std::min(test_rows, chunk_rows)) * kg * 128));
        CU(cudaMalloc(&meta, size_t(std::min(test_rows, chunk_rows)) * kg * sizeof(half2)));
        CU(cudaMalloc(&parts, size_t(std::min(test_rows, chunk_rows)) * kg * 16 * sizeof(float)));
        CU(cudaMalloc(&sparts, size_t(test_rows) * 16 * 4 * sizeof(float)));
        CU(cudaMalloc(&y_ref, size_t(16) * test_rows * sizeof(float)));
        CU(cudaMalloc(&y_new, size_t(16) * test_rows * sizeof(float)));
        CU(cudaMalloc(&x_dev, size_t(16) * k * sizeof(float)));
        CU(cudaMalloc(&q_zip, size_t(16) * kg * 8 * sizeof(activation)));
        CU(cudaMalloc(&q_dev, size_t(16) * kg * 8 * sizeof(activation)));
        std::mt19937 rng(42); std::normal_distribution<float> dist(0.f, 0.25f);
        std::vector<float> xh(size_t(16) * k); for (float & v : xh) v = dist(rng);
        CU(cudaMemcpy(x_dev, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
        (void)rchunk; (void)groups;

        for (int batch : { 6, 8, 11, 16 }) {
            quantize<<<batch * kg, 256>>>(x_dev, q_dev, batch * k);
            quantize_zip<<<batch * kg, 256>>>(x_dev, q_zip, kg, batch);
            auto run_ref = [&]() {
                for (int r0 = 0; r0 < test_rows; r0 += chunk_rows) {
                    int nr = std::min(chunk_rows, test_rows - r0);
                    unpack_mt_s8panel(packed, panel, meta, r0, nr, k, 0);
                    verify_mm<16, true><<<dim3(nr / 64, (batch + 15) / 16, kg), 128>>>(panel, meta, q_dev, parts, kg, batch, nr);
                    finish_mm<<<dim3((nr + 127) / 128, batch), 128>>>(parts, y_ref + r0, nr, kg, test_rows);
                }
            };
            auto w4s1 = [&]() { if (batch <= 8) launch_zv<8, 4, 1>(packed, q_zip, nullptr, y_new, test_rows, k, batch, test_rows, 0); else launch_zv<16, 4, 1>(packed, q_zip, nullptr, y_new, test_rows, k, batch, test_rows, 0); };
            auto w4s2 = [&]() { if (batch <= 8) launch_zv<8, 4, 2>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); else launch_zv<16, 4, 2>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); };
            auto w4s4 = [&]() { if (batch <= 8) launch_zv<8, 4, 4>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); else launch_zv<16, 4, 4>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); };
            auto w2s2 = [&]() { if (batch <= 8) launch_zv<8, 2, 2>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); else launch_zv<16, 2, 2>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); };
            auto w2s4 = [&]() { if (batch <= 8) launch_zv<8, 2, 4>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); else launch_zv<16, 2, 4>(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0); };
            auto run_b1 = [&]() { gemv_mt(packed, q_dev, y_ref, parts, test_rows, k, 0); };
            run_ref();
            zip_verify(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0);
            std::vector<float> hr(size_t(batch) * test_rows), hn(size_t(batch) * test_rows);
            CU(cudaMemcpy(hr.data(), y_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(hn.data(), y_new, hn.size() * 4, cudaMemcpyDeviceToHost));
            double maxd = 0;
            for (size_t i = 0; i < hr.size(); ++i) {
                GGML_ASSERT(std::isfinite(hr[i]) && std::isfinite(hn[i]));
                maxd = std::max(maxd, std::abs(double(hr[i]) - double(hn[i])));
            }
            GGML_ASSERT(maxd <= 1e-5);
            zip_verify(packed, q_zip, sparts, y_new, test_rows, k, batch, test_rows, 0, true);
            CU(cudaMemcpy(hn.data(), y_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
            GGML_ASSERT(hr == hn);
            float t_ref = time_ms(20, run_ref) * 1000.f;
            float t_b1 = time_ms(20, run_b1) * 1000.f;
            float t1 = time_ms(20, w4s1) * 1000.f;
            float t2 = time_ms(20, w4s2) * 1000.f;
            float t3 = time_ms(20, w4s4) * 1000.f;
            float t4 = time_ms(20, w2s2) * 1000.f;
            float t5 = time_ms(20, w2s4) * 1000.f;
            float best = std::min({t1, t2, t3, t4, t5});
            printf("%-21s B=%2d ref=%6.1f  b1=%5.1f  w4s1=%5.1f  w4s2=%5.1f  w4s4=%5.1f  w2s2=%5.1f  w2s4=%5.1f  best=%.1f (%.1f GB/s, %.2fx) maxd=%.1e\n",
                   nm, batch, t_ref, t_b1, t1, t2, t3, t4, t5, best, (pbytes / 1e9) / (best / 1e6), t_ref / best, maxd);
        }
        CU(cudaFree(packed)); CU(cudaFree(panel)); CU(cudaFree(meta)); CU(cudaFree(parts)); CU(cudaFree(sparts));
        CU(cudaFree(y_ref)); CU(cudaFree(y_new)); CU(cudaFree(x_dev)); CU(cudaFree(q_dev)); CU(cudaFree(q_zip));
    }
    llama_model_free(model); llama_backend_free();
}
