// A 3-bit exponent window with exact escapes. Test the whole BF16 text output head.
#include "gguf.h"
#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#define CU(op) do { cudaError_t cuda_status = (op); if (cuda_status != cudaSuccess) { fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(cuda_status)); exit(1); } } while (0)
constexpr int rows = 262144, width = 3072, count = rows*width, threads = 128;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;

struct dense {
    const u8 * raw;
    const u8 * codes;
    const u32 * offsets;
    const u8 * escapes;
    unsigned base;
};

enum mode { check, checksum, fused, plain };

template<mode kind>
__global__ void matvec(dense w, const u16 * native, const float * x, float * y, u32 * errors) {
    const int row = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    const unsigned lane = threadIdx.x%32;
    float dot = 0;
    unsigned result = 0;
#pragma unroll 2
    for (int k = 0; k < width; k += 256) {
        int first = row*width + k;
        unsigned cursor = 0, bits = 0;
        if constexpr (kind != plain) {
            cursor = w.offsets[first/256];
            auto * c = w.codes + first/256*96 + lane;
            bits = c[0] | (c[32] << 8) | (c[64] << 16);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int id = first + 32*i + lane;
            u32 value;
            if constexpr (kind == plain) {
                value = native[id];
            } else {
                unsigned code = (bits >> (3*i)) & 7;
                unsigned mask = __ballot_sync(~0u, code == 7);
                unsigned pos = cursor + __popc(mask & ((1u << lane)-1));
                unsigned e = code == 7 ? w.escapes[pos] : w.base+code;
                unsigned sm = w.raw[id];
                value = ((sm & 128) << 8) | (e << 7) | (sm & 127);
                cursor += __popc(mask);
            }
            if constexpr (kind == check) {
                result += value != native[id];
            } else if constexpr (kind == checksum) {
                result += value;
            } else {
                dot = fmaf(__uint_as_float(value << 16), x[k+32*i+lane], dot);
            }
        }
    }
    for (int i = 16; i; i /= 2) {
        dot += __shfl_down_sync(~0u, dot, i);
        result += __shfl_down_sync(~0u, result, i);
    }
    if (lane == 0) {
        if constexpr (kind == check || kind == checksum) {
            errors[row] = result;
        } else {
            y[row] = dot;
        }
    }
}

template<class T> static T * copy(const std::vector<T> & v) {
    T * ptr;
    CU(cudaMalloc(&ptr, v.size()*sizeof(T)));
    CU(cudaMemcpy(ptr, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        return 1;
    }
    auto * meta = gguf_init_from_file(argv[1], {true, nullptr});
    auto id = meta ? gguf_find_tensor(meta, "output.weight") : -1;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<u16> data(count);
    std::vector<float> input(width), output(rows), reference(rows);
    if (id < 0 || gguf_get_tensor_type(meta, id) != GGML_TYPE_BF16 || gguf_get_tensor_size(meta, id) != count*2 ||
        !f.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta, id)).read((char *) data.data(), count*2) ||
        !std::ifstream(argv[2], std::ios::binary).read((char *) input.data(), width*4)) {
        return 2;
    }
    gguf_free(meta);
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    unsigned hist[256] = {}, best = 0, base = 0;
    for (u16 v : data) {
        ++hist[(v >> 7) & 255];
    }
    for (unsigned b = 0; b <= 249; ++b) {
        unsigned score = 0;
        for (int i = 0; i < 7; ++i) {
            score += hist[b+i];
        }
        if (score > best) {
            base = b;
            best = score;
        }
    }
    std::vector<u8> raw(count), codes(count/8*3), escapes;
    std::vector<u32> offsets(count/256), totals(rows);
    escapes.reserve(count-best);
    for (int k = 0; k < count; k += 256) {
        offsets[k/256] = escapes.size();
        u32 bits[32] = {};
        for (int i = 0; i < 256; ++i) {
            u16 v = data[k+i];
            raw[k+i] = (v & 127) | ((v >> 8) & 128);
            unsigned e = (v >> 7) & 255;
            unsigned code = e-base;
            if (code >= 7) {
                code = 7;
                escapes.push_back(e);
            }
            bits[i%32] |= code << (3*(i/32));
        }
        for (int j = 0; j < 96; ++j) {
            codes[k/256*96+j] = bits[j%32] >> (8*(j/32));
        }
    }
    double seconds = std::chrono::duration<double>(clock::now()-t0).count();
    size_t size = 128 + raw.size() + codes.size() + offsets.size()*4 + ((escapes.size()+127)/128)*128;
    printf("elements=%d base=%u escapes=%zu bytes=%zu bpw=%.6f encode_s=%.4f raw_GBs=%.3f\n", count, base, escapes.size(), size, size*8.0/count, seconds, count*2e-9/seconds);
    dense w{copy(raw), copy(codes), copy(offsets), copy(escapes), base};
    auto * native = copy(data);
    auto * x = copy(input);
    auto * y = copy(output);
    auto * err = copy(totals);
    matvec<check><<<rows*32/threads, threads>>>(w, native, x, y, err);
    CU(cudaMemcpy(totals.data(), err, rows*4, cudaMemcpyDeviceToHost));
    size_t mistakes = 0;
    for (u32 n : totals) {
        mistakes += n;
    }
    printf("different_bf16_words=%zu\n", mistakes);
    auto bench = [&](const char * name, auto fn, auto kernel, size_t bytes) {
        cudaEvent_t a, b;
        CU(cudaEventCreate(&a));
        CU(cudaEventCreate(&b));
        std::vector<float> times;
        for (int i = 0; i < 24; ++i) {
            CU(cudaEventRecord(a));
            fn();
            CU(cudaEventRecord(b));
            CU(cudaEventSynchronize(b));
            float ms;
            CU(cudaEventElapsedTime(&ms, a, b));
            if (i >= 3) {
                times.push_back(ms);
            }
        }
        CU(cudaEventDestroy(a));
        CU(cudaEventDestroy(b));
        cudaFuncAttributes attr;
        int blocks;
        CU(cudaFuncGetAttributes(&attr, kernel));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
        std::sort(times.begin(), times.end());
        double ms = times[times.size()/2];
        printf("%s ms=%.5f physical_GBs=%.2f equiv_GBs=%.2f reg=%d local=%zu warps=%d\n", name, ms, bytes*1e-6/ms, count*2e-6/ms, attr.numRegs, attr.localSizeBytes, blocks*threads/32);
    };
#define BENCH(mode, bytes) bench(#mode, [&] { matvec<mode><<<rows*32/threads,threads>>>(w,native,x,y,err); }, matvec<mode>, bytes)
    BENCH(plain, count*2);
    CU(cudaMemcpy(reference.data(), y, rows*4, cudaMemcpyDeviceToHost));
    BENCH(checksum, size);
    BENCH(fused, size);
    CU(cudaMemcpy(output.data(), y, rows*4, cudaMemcpyDeviceToHost));
    bool equal = !std::memcmp(output.data(), reference.data(), rows*4);
    printf("gemv_bit_identical=%d\n", int(equal));
    auto dev = ggml_backend_cuda_init(0);
    auto * ctx = ggml_init({32*ggml_tensor_overhead()+ggml_graph_overhead()+65536, nullptr, true});
    auto * wt = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, width, rows);
    auto * in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto * logits = ggml_mul_mat(ctx, wt, in);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, logits);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    ggml_backend_tensor_set(wt, data.data(), 0, data.size()*2);
    ggml_backend_tensor_set(in, input.data(), 0, input.size()*4);
    std::vector<double> times;
    for (int i = 0; i < 24; ++i) {
        auto start = clock::now();
        if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS) {
            return 4;
        }
        ggml_backend_synchronize(dev);
        if (i >= 3) {
            times.push_back(std::chrono::duration<double, std::milli>(clock::now()-start).count());
        }
    }
    std::sort(times.begin(), times.end());
    ggml_backend_tensor_get(logits, reference.data(), 0, rows*4);
    double diff = 0, norm = 0, worst = 0;
    for (int i = 0; i < rows; ++i) {
        double delta = double(output[i])-reference[i];
        diff += delta*delta;
        norm += double(reference[i])*reference[i];
        worst = std::max(worst, std::abs(delta));
    }
    printf("ggml_host_ms=%.5f nmse=%.6g max_abs=%.6g same_argmax=%d\n", times[times.size()/2], diff/norm, worst,
        int(std::max_element(reference.begin(), reference.end())-reference.begin() == std::max_element(output.begin(), output.end())-output.begin()));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(dev);
    CU(cudaFree((void *) w.raw));
    CU(cudaFree((void *) w.codes));
    CU(cudaFree((void *) w.offsets));
    CU(cudaFree((void *) w.escapes));
    CU(cudaFree(native));
    CU(cudaFree(x));
    CU(cudaFree(y));
    CU(cudaFree(err));
    return mistakes || !equal ? 3 : 0;
}
