// Standalone benchmark for raw IQ3_XXS dp4a kernels (g10 spill kernel core).
// Usage: bench_iq3 <gguf> <tensor> <batch> <iters> [out_prefix]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "gguf.h"
#include "g10/iq3_spill.cuh"

using namespace g10;
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s gguf tensor batch iters [out_prefix]\n", argv[0]); return 2; }
    const char * path = argv[1];
    const char * tname = argv[2];
    const int batch = atoi(argv[3]);
    const int iters = atoi(argv[4]);
    const char * prefix = argc > 5 ? argv[5] : "/tmp/opencode/g10/bench_iq3";

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st{};
    fstat(fd, &st);
    const uint8_t * base = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    gguf_context * ctx = gguf_init_from_file(path, {true, nullptr});
    if (!ctx) { fprintf(stderr, "gguf init failed\n"); return 1; }
    const size_t data_off = gguf_get_data_offset(ctx);
    int rows = 0, k = 0;
    uint64_t toff = 0, tsize = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
        if (gguf_get_tensor_type(ctx, i) != GGML_TYPE_IQ3_XXS) continue;
        if (strcmp(gguf_get_tensor_name(ctx, i), tname)) continue;
        const int64_t * ne = gguf_get_tensor_ne(ctx, i);
        k = (int) ne[0]; rows = (int) ne[1];
        toff = data_off + gguf_get_tensor_offset(ctx, i);
        tsize = gguf_get_tensor_size(ctx, i);
    }
    if (!rows) { fprintf(stderr, "tensor %s not found\n", tname); return 1; }
    printf("tensor=%s rows=%d k=%d bytes=%llu batch=%d\n", tname, rows, k, (unsigned long long) tsize, batch);

    uint8_t * d_w = nullptr;
    CU(cudaMalloc(&d_w, tsize));
    CU(cudaMemcpy(d_w, base + toff, tsize, cudaMemcpyHostToDevice));

    // deterministic pseudo-random activations
    float * h_x = (float *) malloc(size_t(batch) * k * sizeof(float));
    for (int t = 0; t < batch; ++t)
        for (int i = 0; i < k; ++i) {
            float v = sinf(float(t * 1315423911u + i * 2654435761u) * 0.0000001f) + 0.3f * sinf(float(i) * 0.01f + float(t));
            h_x[size_t(t) * k + i] = v;
        }
    float * d_x = nullptr, * d_y = nullptr;
    CU(cudaMalloc(&d_x, size_t(batch) * k * sizeof(float)));
    CU(cudaMalloc(&d_y, size_t(batch) * rows * sizeof(float)));
    CU(cudaMemcpy(d_x, h_x, size_t(batch) * k * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemset(d_y, 0, size_t(batch) * rows * sizeof(float)));

    const int tok_stride = 256;
    const int sgmax = 624;
    int8_t * d_act = nullptr;
    float * d_scale = nullptr;
    int8_t * d_act_ts = nullptr;
    float * d_scale_ts = nullptr;
    CU(cudaMalloc(&d_act, size_t(sgmax) * tok_stride * 32));
    CU(cudaMalloc(&d_scale, size_t(sgmax) * tok_stride * sizeof(float)));
    CU(cudaMalloc(&d_act_ts, size_t(tok_stride) * sgmax * 32));
    CU(cudaMalloc(&d_scale_ts, size_t(tok_stride) * sgmax * sizeof(float)));

    int8_t * d_panel = nullptr;
    __half * d_pscale = nullptr;
    const bool use_panel = getenv("PANEL") != nullptr;
    if (use_panel) {
        CU(cudaMalloc(&d_panel, size_t(rows) * k));
        CU(cudaMalloc(&d_pscale, size_t(rows) * (k / 32) * sizeof(__half)));
    }
    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));
    auto quantize = [&]() {
        dim3 g(batch, k / 32);
        iq3_quantize_act<<<g, 32, 0, stream>>>(d_x, d_act, d_scale, d_act_ts, d_scale_ts, k, tok_stride, sgmax);
    };
    quantize();
    CU(cudaStreamSynchronize(stream));

    // warmup + parity dump (first launch writes y)
    const int row_blocks = (rows + 3) / 4;
    auto launch = [&](int b) {
        if (b == 1) {
            dim3 g(row_blocks, 1);
            iq3_mm_kernel<1><<<g, 128, 0, stream>>>(d_w, d_act_ts, d_scale_ts, d_y, rows, k, b, 0, sgmax);
        } else if (use_panel) {
            dim3 ug(row_blocks, 1);
            iq3_unpack_panel<<<ug, 128, 0, stream>>>(d_w, d_panel, d_pscale, rows, k);
            if (rows % 8 == 0) {
                dim3 g(rows / 8, (b + 15) / 16);
                iq3_panel_gemm<<<g, 128, 0, stream>>>(d_panel, d_pscale, d_act, d_scale, d_y, rows, k, b, tok_stride);
            } else {
                dim3 g(row_blocks, (b + 15) / 16);
                iq3_panel_batched<<<g, 128, 0, stream>>>(d_panel, d_pscale, d_act, d_scale, d_y, rows, k, b, tok_stride);
            }
        } else {
            dim3 g(row_blocks, (b + 15) / 16);
            iq3_mm_batched<<<g, 128, 0, stream>>>(d_w, d_act, d_scale, d_y, rows, k, b, tok_stride);
        }
    };
    launch(batch);
    CU(cudaStreamSynchronize(stream));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "kernel err: %s\n", cudaGetErrorString(err)); return 1; }

    float * h_y = (float *) malloc(size_t(batch) * rows * sizeof(float));
    CU(cudaMemcpy(h_y, d_y, size_t(batch) * rows * sizeof(float), cudaMemcpyDeviceToHost));
    {
        std::string xp = std::string(prefix) + ".x.bin";
        std::string yp = std::string(prefix) + ".y.bin";
        FILE * fx = fopen(xp.c_str(), "wb"); fwrite(h_x, 4, size_t(batch) * k, fx); fclose(fx);
        FILE * fy = fopen(yp.c_str(), "wb"); fwrite(h_y, 4, size_t(batch) * rows, fy); fclose(fy);
        printf("wrote %s %s y[0..3]=%f %f %f %f\n", xp.c_str(), yp.c_str(), h_y[0], h_y[1], h_y[2], h_y[3]);
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    quantize();
    CU(cudaStreamSynchronize(stream));
    CU(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) launch(batch);
    CU(cudaEventRecord(e1, stream));
    CU(cudaStreamSynchronize(stream));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= iters;
    double macs = double(rows) * k * batch;
    printf("RESULT tensor=%s batch=%d rows=%d k=%d time_ms=%.4f macs=%.3fG throughput_TOPS=%.3f weight_GBps=%.2f (raw %.2f MiB in %.4f ms)\n",
           tname, batch, rows, k, ms, macs / 1e9, macs / (ms * 1e-3) / 1e12, double(tsize) / (ms * 1e-3) / 1e9, tsize / 1048576.0, ms);
    return 0;
}
