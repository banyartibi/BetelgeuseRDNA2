// Prototype: ZipVerify-style IQ3 verification kernel.
// Warp per 32-row tile (lane=row). Raw blocks staged cooperatively (u16 loads),
// decoded from shared into registers, transposed via shared + ldmatrix, mma.s8.
// Usage: bench_iq3zv <gguf> <tensor> <batch> <iters> [out_prefix]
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

__device__ __forceinline__ void mma_s8x4(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(unsigned(__cvta_generic_to_shared(p))));
}

// Block: 128 threads (4 warps x 32-row tiles = 128 rows), 16 tokens.
__global__ void __launch_bounds__(128, 6)
iq3_zv_kernel(const uint8_t * __restrict__ wts, const int8_t * __restrict__ act,
              const float * __restrict__ act_scale, float * __restrict__ y,
              int rows, int K, int batch, int tok_stride) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    __shared__ __align__(16) uint8_t s_raw[128 * 100];
    __shared__ __align__(16) uint4 s_q[4][64];
    __shared__ __align__(16) int8_t s_act[8 * 16 * 36];
    __shared__ float s_ascale[8 * 16];
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = iq3_grid[i];
    for (int i = threadIdx.x; i < 128; i += 128) s_ksigns[i] = iq3_ksigns[i];
    __syncthreads();
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * 128;
    const int tok0 = blockIdx.y * 16;
    const int nb = K / 256;
    const int gid = lane >> 2, tig = lane & 3;
    float acc[2][2][4] = {}; // [ntile][h][4]

    for (int kb = 0; kb < nb; ++kb) {
        // stage raw blocks for 128 rows: u16 cooperative loads (6272 halfwords)
#pragma unroll
        for (int u = tid; u < 128 * 49; u += 128) {
            const int r = u / 49, off = (u % 49) * 2;
            const uint16_t * src = reinterpret_cast<const uint16_t *>(wts + (size_t(row0 + r) * nb + kb) * 98) + off / 2;
            reinterpret_cast<uint16_t *>(s_raw + r * 100)[off / 2] = __ldg(src);
        }
        // act tile
        {
            const int sg = tid >> 4, tk = tid & 15;
            const int gtok = min(tok0 + tk, batch - 1);
            const int gsg = kb * 8 + sg;
            const int8_t * src = act + (size_t(gsg) * tok_stride + gtok) * 32;
            int8_t * dst = s_act + (sg * 16 + tk) * 36;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                reinterpret_cast<uint32_t *>(dst)[j] = reinterpret_cast<const uint32_t *>(src)[j];
            s_ascale[sg * 16 + tk] = act_scale[size_t(gsg) * tok_stride + gtok];
        }
        __syncthreads();
        // decode this warp's 32 rows, sg by sg
        const uint8_t * myraw = s_raw + (warp * 32 + lane) * 100;
        float db[8];
#pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
            const float d = __half2float(__ushort_as_half(uint16_t(myraw[0] | (myraw[1] << 8))));
            const uint32_t aux = uint32_t(myraw[66 + 4 * sg]) | (uint32_t(myraw[67 + 4 * sg]) << 8) |
                                 (uint32_t(myraw[68 + 4 * sg]) << 16) | (uint32_t(myraw[69 + 4 * sg]) << 24);
            db[sg] = d * (0.5f + float(aux >> 28)) * 0.5f;
            uint32_t quads[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint8_t sbyte = s_ksigns[(aux >> (7 * l)) & 127];
                quads[2 * l] = iq3_signed_quad(s_grid[myraw[2 + sg * 8 + 2 * l]], sbyte, 0);
                quads[2 * l + 1] = iq3_signed_quad(s_grid[myraw[2 + sg * 8 + 2 * l + 1]], sbyte, 4);
            }
            s_q[warp][lane * 2] = make_uint4(quads[0], quads[1], quads[2], quads[3]);
            s_q[warp][lane * 2 + 1] = make_uint4(quads[4], quads[5], quads[6], quads[7]);
            __syncwarp();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int base_idx = h * 32 + (((lane & 7) + ((lane >> 3) & 1) * 8) * 2 + (lane >> 4));
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &s_q[warp][base_idx]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int8_t * ap = s_act + (sg * 16 + nt * 8 + gid) * 36;
                    const uint32_t b0 = reinterpret_cast<const uint32_t *>(ap + tig * 4)[0];
                    const uint32_t b1 = reinterpret_cast<const uint32_t *>(ap + 16 + tig * 4)[0];
                    int c[4] = {0, 0, 0, 0};
                    mma_s8x4(c, a0, a1, a2, a3, b0, b1);
                    // rows for this fragment: h*16 + gid (+8); db index by lane-row is NOT fragment row:
                    // scale uses db of fragment rows gid/gid+8 within this h tile: need db of rows
                    // (h*16+gid) and (h*16+gid+8) of this warp = lanes (h*16+gid) and (h*16+gid+8) decode values.
                    // db[] here is per-lane own row; fetch via shuffle:
                    const float db0 = __shfl_sync(~0u, db[sg], h * 16 + gid);
                    const float db1 = __shfl_sync(~0u, db[sg], h * 16 + gid + 8);
                    const float as0 = s_ascale[sg * 16 + nt * 8 + tig * 2];
                    const float as1 = s_ascale[sg * 16 + nt * 8 + tig * 2 + 1];
                    acc[nt][h][0] = fmaf((float) c[0], db0 * as0, acc[nt][h][0]);
                    acc[nt][h][1] = fmaf((float) c[1], db0 * as1, acc[nt][h][1]);
                    acc[nt][h][2] = fmaf((float) c[2], db1 * as0, acc[nt][h][2]);
                    acc[nt][h][3] = fmaf((float) c[3], db1 * as1, acc[nt][h][3]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
    const int rbase = row0 + warp * 32;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = tok0 + nt * 8 + tig * 2 + (i & 1);
                const int row = rbase + h * 16 + gid + ((i >> 1) ? 8 : 0);
                if (tok < batch) y[size_t(tok) * rows + row] = acc[nt][h][i];
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s gguf tensor batch iters [out_prefix]\n", argv[0]); return 2; }
    const char * path = argv[1];
    const char * tname = argv[2];
    const int batch = atoi(argv[3]);
    const int iters = atoi(argv[4]);
    const char * prefix = argc > 5 ? argv[5] : "/tmp/opencode/g10/bench_zv";
    int fd = open(path, O_RDONLY);
    struct stat st{};
    fstat(fd, &st);
    const uint8_t * base = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    gguf_context * ctx = gguf_init_from_file(path, {true, nullptr});
    const size_t data_off = gguf_get_data_offset(ctx);
    int rows = 0, k = 0;
    uint64_t toff = 0, tsize = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
        if (gguf_get_tensor_type(ctx, i) != GGML_TYPE_IQ3_XXS || strcmp(gguf_get_tensor_name(ctx, i), tname)) continue;
        const int64_t * ne = gguf_get_tensor_ne(ctx, i);
        k = (int) ne[0]; rows = (int) ne[1];
        toff = data_off + gguf_get_tensor_offset(ctx, i);
        tsize = gguf_get_tensor_size(ctx, i);
    }
    if (!rows || rows % 128) { fprintf(stderr, "tensor %s rows=%d not multiple of 128\n", tname, rows); return 1; }
    uint8_t * d_w = nullptr;
    CU(cudaMalloc(&d_w, tsize));
    CU(cudaMemcpy(d_w, base + toff, tsize, cudaMemcpyHostToDevice));
    float * h_x = (float *) malloc(size_t(batch) * k * sizeof(float));
    for (int t = 0; t < batch; ++t)
        for (int i = 0; i < k; ++i)
            h_x[size_t(t) * k + i] = sinf(float(t * 1315423911u + i * 2654435761u) * 0.0000001f) + 0.3f * sinf(float(i) * 0.01f + float(t));
    float * d_x = nullptr, * d_y = nullptr;
    CU(cudaMalloc(&d_x, size_t(batch) * k * sizeof(float)));
    CU(cudaMalloc(&d_y, size_t(batch) * rows * sizeof(float)));
    CU(cudaMemcpy(d_x, h_x, size_t(batch) * k * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemset(d_y, 0, size_t(batch) * rows * sizeof(float)));
    const int tok_stride = 256, sgmax = 624;
    int8_t * d_act = nullptr, * d_act_ts = nullptr;
    float * d_scale = nullptr, * d_scale_ts = nullptr;
    CU(cudaMalloc(&d_act, size_t(sgmax) * tok_stride * 32));
    CU(cudaMalloc(&d_scale, size_t(sgmax) * tok_stride * sizeof(float)));
    CU(cudaMalloc(&d_act_ts, size_t(tok_stride) * sgmax * 32));
    CU(cudaMalloc(&d_scale_ts, size_t(tok_stride) * sgmax * sizeof(float)));
    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));
    {
        dim3 g(batch, k / 32);
        iq3_quantize_act<<<g, 32, 0, stream>>>(d_x, d_act, d_scale, d_act_ts, d_scale_ts, k, tok_stride, sgmax);
    }
    auto launch = [&](int b) {
        dim3 g(rows / 128, (b + 15) / 16);
        iq3_zv_kernel<<<g, 128, 0, stream>>>(d_w, d_act, d_scale, d_y, rows, k, b, tok_stride);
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
    CU(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) launch(batch);
    CU(cudaEventRecord(e1, stream));
    CU(cudaStreamSynchronize(stream));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= iters;
    double macs = double(rows) * k * batch;
    printf("RESULT zv tensor=%s batch=%d time_ms=%.4f macs=%.3fG throughput_TOPS=%.3f weight_GBps=%.2f\n",
           tname, batch, ms, macs / 1e9, macs / (ms * 1e-3) / 1e12, double(tsize) / (ms * 1e-3) / 1e9);
    return 0;
}
