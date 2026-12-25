// Standalone benchmark: fused Pulsar-IQ3 tile decode + GEMV / batched16 dot.
// Usage: bench_pulsar <gguf> <pulsar> <tensor> <batch> <iters> [out_prefix]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "gguf.h"
#include "g10/iq3_spill.cuh"
using namespace g10;

__device__ uint16_t g_lut[4096];
__device__ uint64_t g_tile_off[1 << 20];

__device__ __forceinline__ uint32_t rev12(uint32_t v) {
    return __brev(v & 4095u) >> 20;
}

template<int NT>
__global__ void __launch_bounds__(128)
pulsar_kernel(const uint8_t * __restrict__ payload, const int8_t * __restrict__ act,
              const float * __restrict__ scale, float * __restrict__ y,
              int rows, int K, int batch, int sgmax_or_stride, int act_layout_ts) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    __shared__ uint16_t s_bitlen[4][32];
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = iq3_grid[i];
    for (int i = threadIdx.x; i < 128; i += 128) s_ksigns[i] = iq3_ksigns[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K / 256;
    const int tile_id = blockIdx.x * (blockDim.x >> 5) + warp;
    const int row0 = tile_id * 32;
    const int row = row0 + lane;
    if (row >= rows) return;
    const uint8_t * tile = payload + g_tile_off[tile_id];
    const uint16_t * bitlen = reinterpret_cast<const uint16_t *>(tile);
    s_bitlen[warp][lane] = bitlen[lane];
    __syncwarp();
    uint32_t row_bit_start = 0;
    for (int i = 0; i < lane; ++i) row_bit_start += s_bitlen[warp][i];
    const uint8_t * aux_row = tile + 64 + size_t(lane) * 34 * nb;
    const uint8_t * grid_base = tile + 64 + size_t(32) * 34 * nb;
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    size_t bytepos = row_bit_start >> 3;
    {
        const int skip = row_bit_start & 7;
        if (skip) {
            bitbuf = uint32_t(grid_base[bytepos]) >> skip;
            bitcnt = 8 - skip;
            bytepos += 1;
        }
    }
    auto refill = [&]() {
        while (bitcnt <= 24) {
            bitbuf |= uint32_t(grid_base[bytepos++]) << bitcnt;
            bitcnt += 8;
        }
    };
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * aux = aux_row + size_t(b) * 34;
        const float d = __half2float(__ushort_as_half(uint16_t(aux[0] | (aux[1] << 8))));
#pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
            const uint32_t aux32 = uint32_t(aux[2 + 4 * sg]) | (uint32_t(aux[3 + 4 * sg]) << 8) |
                                   (uint32_t(aux[4 + 4 * sg]) << 16) | (uint32_t(aux[5 + 4 * sg]) << 24);
            const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
            const int gsg = b * 8 + sg;
            uint32_t quads[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint8_t g1 = 0, g2 = 0;
                {
                    refill();
                    uint32_t key = rev12(bitbuf & 4095u);
                    uint16_t e = g_lut[key];
                    g1 = uint8_t(e & 255); bitbuf >>= (e >> 8); bitcnt -= (e >> 8);
                    refill();
                    key = rev12(bitbuf & 4095u);
                    e = g_lut[key];
                    g2 = uint8_t(e & 255); bitbuf >>= (e >> 8); bitcnt -= (e >> 8);
                }
                const uint8_t sbyte = s_ksigns[(aux32 >> (7 * l)) & 127];
                quads[2 * l] = iq3_signed_quad(s_grid[g1], sbyte, 0);
                quads[2 * l + 1] = iq3_signed_quad(s_grid[g2], sbyte, 4);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int tok = min(t, batch - 1);
                const int8_t * a = act_layout_ts
                    ? act + (size_t(tok) * sgmax_or_stride + gsg) * 32
                    : act + (size_t(gsg) * sgmax_or_stride + tok) * 32;
                const float sc = scale[act_layout_ts ? (size_t(tok) * sgmax_or_stride + gsg)
                                                      : (size_t(gsg) * sgmax_or_stride + tok)];
                int dot = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    dot = __dp4a((int) quads[q], (int) reinterpret_cast<const uint32_t *>(a + (q / 2) * 8 + (q % 2) * 4)[0], dot);
                acc[t] = fmaf((float) dot, db * sc, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < batch) atomicAdd(y + size_t(t) * rows + row, acc[t]);
    }
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s gguf pulsar tensor batch iters [out_prefix]\n", argv[0]); return 2; }
    const char * gguf_path = argv[1];
    const char * pulsar_path = argv[2];
    const char * tname = argv[3];
    const int batch = atoi(argv[4]);
    const int iters = atoi(argv[5]);
    const char * prefix = argc > 6 ? argv[6] : "/tmp/opencode/g10/bench_pulsar";

    // tensor shape from gguf
    int fd = open(gguf_path, O_RDONLY);
    struct stat st{};
    fstat(fd, &st);
    const uint8_t * gbase = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    gguf_context * ctx = gguf_init_from_file(gguf_path, {true, nullptr});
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
    if (!rows) { fprintf(stderr, "tensor not found\n"); return 1; }
    const int nb = k / 256;
    // activations (same deterministic x as bench_iq3)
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

    // pulsar file parse
    int pfd = open(pulsar_path, O_RDONLY);
    struct stat pst{};
    fstat(pfd, &pst);
    const uint8_t * pbase = (const uint8_t *) mmap(nullptr, pst.st_size, PROT_READ, MAP_PRIVATE, pfd, 0);
    if (memcmp(pbase, "PULSAR10", 8)) { fprintf(stderr, "bad pulsar magic\n"); return 1; }
    uint32_t ver = 0, nt = 0;
    memcpy(&ver, pbase + 8, 4);
    memcpy(&nt, pbase + 12, 4);
    const uint8_t * lens = pbase + 16;
    const uint8_t * dir = pbase + 272;
    uint64_t poff = 0, pcomp = 0;
    for (uint32_t i = 0; i < nt; ++i) {
        uint16_t nl;
        memcpy(&nl, dir, 2);
        std::string name((const char *) dir + 2, nl);
        const uint8_t * e = dir + 2 + nl;
        uint32_t r2, k2;
        memcpy(&r2, e, 4); memcpy(&k2, e + 4, 4);
        uint64_t sz, comp, off;
        memcpy(&sz, e + 8, 8); memcpy(&comp, e + 16, 8); memcpy(&off, e + 24, 8);
        if (name == tname) { poff = off; pcomp = comp; if (int(r2) != rows || int(k2) != k) { fprintf(stderr, "shape mismatch\n"); return 1; } }
        dir = e + 32;
    }
    if (!pcomp) { fprintf(stderr, "tensor not in pulsar file\n"); return 1; }
    printf("tensor=%s rows=%d k=%d pulsar_bytes=%llu batch=%d\n", tname, rows, k, (unsigned long long) pcomp, batch);
    // canonical codes -> LUT
    {
        int counts_len[256] = {0};
        for (int s = 0; s < 256; ++s) counts_len[s] = lens[s];
        int bl[16] = {0};
        for (int s = 0; s < 256; ++s) if (counts_len[s]) bl[counts_len[s]]++;
        uint32_t next[16] = {0};
        uint32_t code = 0;
        for (int bits = 1; bits < 16; ++bits) { code = (code + bl[bits - 1]) << 1; next[bits] = code; }
        std::vector<uint16_t> lut(4096, 0);
        for (int s = 0; s < 256; ++s) if (counts_len[s]) {
            uint32_t c = next[counts_len[s]]++;
            int shift = 12 - counts_len[s];
            for (uint32_t i = c << shift; i < ((c + 1) << shift) && i < 4096; ++i) lut[i] = uint16_t(s | (counts_len[s] << 8));
        }
        CU(cudaMemcpyToSymbol(g_lut, lut.data(), 4096 * sizeof(uint16_t)));
    }
    // tile offsets by walking headers (payload-relative)
    std::vector<uint64_t> tile_off;
    {
        uint64_t cur = 0;
        const int rt = (rows + 31) / 32;
        tile_off.reserve(size_t(rt));
        const uint8_t * pp = pbase + poff;
        for (int t = 0; t < rt; ++t) {
            tile_off.push_back(cur);
            const uint16_t * bitlen = reinterpret_cast<const uint16_t *>(pp + cur);
            uint32_t bits = 0;
            for (int i = 0; i < 32; ++i) bits += bitlen[i];
            cur += 64 + size_t(32) * 34 * nb + ((bits + 31) / 32) * 4;
            cur = (cur + 7) & ~uint64_t(7);
        }
        if (cur != pcomp && rt > 0) fprintf(stderr, "warning: walked tiles bytes %llu != comp %llu\n", (unsigned long long) cur, (unsigned long long) pcomp);
    }
    if (tile_off.size() > (1u << 20)) { fprintf(stderr, "too many tiles for symbol table\n"); return 1; }
    CU(cudaMemcpyToSymbol(g_tile_off, tile_off.data(), tile_off.size() * sizeof(uint64_t)));
    uint8_t * d_payload = nullptr;
    CU(cudaMalloc(&d_payload, pcomp));
    CU(cudaMemcpy(d_payload, pbase + poff, pcomp, cudaMemcpyHostToDevice));

    auto launch = [&](int b) {
        const int tiles = int(tile_off.size());
        dim3 g((tiles + 3) / 4);
        if (b == 1) pulsar_kernel<1><<<g, 128, 0, stream>>>(d_payload, d_act_ts, d_scale_ts, d_y, rows, k, b, sgmax, 1);
        else pulsar_kernel<16><<<g, 128, 0, stream>>>(d_payload, d_act, d_scale, d_y, rows, k, b, tok_stride, 0);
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
    for (int i = 0; i < iters; ++i) { CU(cudaMemsetAsync(d_y, 0, size_t(batch) * rows * sizeof(float), stream)); launch(batch); }
    CU(cudaEventRecord(e1, stream));
    CU(cudaStreamSynchronize(stream));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= iters;
    double macs = double(rows) * k * batch;
    printf("RESULT pulsar tensor=%s batch=%d time_ms=%.4f macs=%.3fG throughput_TOPS=%.3f comp_GBps=%.2f (raw %.2f MiB)\n",
           tname, batch, ms, macs / 1e9, macs / (ms * 1e-3) / 1e12, double(pcomp) / (ms * 1e-3) / 1e9, tsize / 1048576.0);
    (void) gbase;
    return 0;
}
