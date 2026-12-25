// Integer compute only. Inputs are rowwise INT8 from the local FFN activation probe.
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace nvcuda;
static constexpr int rows = 12288;
static constexpr int cols = 3072;
static constexpr int tokens = 32;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        exit(1);
    }
}

static __global__ void dot(const int * w, const int * x, int * out) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int sum = 0;
    for (int c = threadIdx.x % 32; c < cols/4; c += 32) {
        sum = __dp4a(w[row * (cols/4) + c], x[blockIdx.y * (cols/4) + c], sum);
    }
    for (int i = 16; i > 0; i >>= 1) {
        sum += __shfl_down_sync(~0u, sum, i);
    }
    if (threadIdx.x % 32 == 0) {
        out[blockIdx.y * rows + row] = sum;
    }
}

static __global__ void tile(const signed char * w, const signed char * x, int * out) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16;
    const int tok = blockIdx.y * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc;
    wmma::fill_fragment(acc, 0);
    for (int c = 0; c < cols; c += 16) {
        wmma::load_matrix_sync(a, w + row * cols + c, cols);
        wmma::load_matrix_sync(b, x + tok * cols + c, cols);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(out + tok * rows + row, acc, rows, wmma::mem_col_major);
}

static signed char * upload(int n) {
    std::vector<signed char> data(n);
    if (fread(data.data(), 1, n, stdin) != data.size()) {
        fprintf(stderr, "Need the full weight and activation matrices on stdin\n");
        exit(1);
    }
    signed char * p;
    check(cudaMalloc(&p, n));
    check(cudaMemcpy(p, data.data(), n, cudaMemcpyHostToDevice));
    return p;
}

int main() {
    auto * w = upload(rows * cols);
    auto * x = upload(tokens * cols);
    int * dst;
    check(cudaMalloc(&dst, rows * tokens * sizeof(int)));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int n : { 1, 16, 32 }) {
        std::vector<int> ref(rows*n), out(rows*n);
        for (bool tc : { false, true }) {
            std::vector<float> times;
            for (int rep = 0; rep < 35; ++rep) {
                check(cudaEventRecord(start));
                if (tc) {
                    tile<<<dim3(rows/64, (n + 15)/16), 128>>>(w, x, dst);
                } else {
                    dot<<<dim3(rows/4, n), 128>>>((const int *) w, (const int *) x, dst);
                }
                check(cudaGetLastError());
                check(cudaEventRecord(stop));
                check(cudaEventSynchronize(stop));
                float ms;
                check(cudaEventElapsedTime(&ms, start, stop));
                if (rep >= 4) {
                    times.push_back(ms);
                }
            }
            std::sort(times.begin(), times.end());
            printf("%s T=%d median_ms=%f\n", tc ? "wmma" : "dp4a", n, times[times.size()/2]);
            check(cudaMemcpy(out.data(), dst, out.size() * sizeof(int), cudaMemcpyDeviceToHost));
            if (!tc) {
                ref = out;
                check(cudaMemset(dst, 0, out.size() * sizeof(int)));
            } else if (ref != out) {
                fprintf(stderr, "Integer mismatch\n");
                return 1;
            }
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(w));
    check(cudaFree(x));
    check(cudaFree(dst));
}
