#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

static void ck(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(e)); std::exit(1); }
}

int main() {
    const size_t proj = 1671168; // 1.67 MB projection
    const size_t exp_b = proj * 2; // 3.34 MB expert
    const int n_ops = 82; // ~81.27 misses/token
    const size_t total_b = size_t(n_ops) * exp_b;

    char * d_src = nullptr, * d_dst = nullptr;
    char * h_src = nullptr, * h_dst = nullptr;
    ck(cudaMalloc(&d_src, total_b), "d_src");
    ck(cudaMalloc(&d_dst, total_b), "d_dst");
    ck(cudaMallocHost(&h_src, total_b), "h_src");
    ck(cudaMallocHost(&h_dst, total_b), "h_dst");
    for (size_t i = 0; i < total_b; i += 4096) h_src[i] = (char)(i >> 12);
    ck(cudaMemcpy(d_src, h_src, total_b, cudaMemcpyHostToDevice), "init");

    cudaStream_t s1, s2;
    ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "s1");
    ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "s2");

    auto bench = [&](const char * name, auto fn) {
        fn(); // warmup
        ck(cudaDeviceSynchronize(), "sync");
        double sum_ms = 0;
        const int iters = 10;
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            ck(cudaDeviceSynchronize(), "sync");
            sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        double ms = sum_ms / iters;
        double gbs_one = (total_b / 1e9) / (ms / 1e3);
        std::printf("%-34s: %6.2f ms  (%5.2f GB/s 1-dir)\n", name, ms, gbs_one);
    };

    bench("H2D only (82 experts, 1 stream)", [&]() {
        for (int i = 0; i < n_ops; ++i)
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(d_dst + (i*2+p)*proj, h_src + (i*2+p)*proj, proj, cudaMemcpyHostToDevice, s1);
    });
    bench("D2H only (82 experts, 1 stream)", [&]() {
        for (int i = 0; i < n_ops; ++i)
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(h_dst + (i*2+p)*proj, d_src + (i*2+p)*proj, proj, cudaMemcpyDeviceToHost, s1);
    });
    bench("D2H+H2D same stream (pager cur)", [&]() {
        for (int i = 0; i < n_ops; ++i) {
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(h_dst + (i*2+p)*proj, d_src + (i*2+p)*proj, proj, cudaMemcpyDeviceToHost, s1);
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(d_dst + (i*2+p)*proj, h_src + (i*2+p)*proj, proj, cudaMemcpyHostToDevice, s1);
        }
    });
    bench("D2H(s1)+H2D(s2) dual stream", [&]() {
        for (int i = 0; i < n_ops; ++i) {
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(h_dst + (i*2+p)*proj, d_src + (i*2+p)*proj, proj, cudaMemcpyDeviceToHost, s1);
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(d_dst + (i*2+p)*proj, h_src + (i*2+p)*proj, proj, cudaMemcpyHostToDevice, s2);
        }
    });
    bench("H2D(s2) 20 + D2H(s1) 82 (shadow)", [&]() {
        for (int i = 0; i < 20; ++i)
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(d_dst + (i*2+p)*proj, h_src + (i*2+p)*proj, proj, cudaMemcpyHostToDevice, s2);
        for (int i = 0; i < n_ops; ++i)
            for (int p = 0; p < 2; ++p)
                cudaMemcpyAsync(h_dst + (i*2+p)*proj, d_src + (i*2+p)*proj, proj, cudaMemcpyDeviceToHost, s1);
    });
    cudaFree(d_src); cudaFree(d_dst); cudaFreeHost(h_src); cudaFreeHost(h_dst);
    cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    return 0;
}
