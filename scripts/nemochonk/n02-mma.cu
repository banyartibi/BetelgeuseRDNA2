// Standalone SM86 up-projection ablation, not a runtime dispatch.
#include "ggml.h"
#include "gguf.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "n02-hot.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>

#define CU(op) do { cudaError_t err = (op); if (err != cudaSuccess) { fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)
using u32 = uint32_t;
using bytes = std::vector<uint8_t>;
constexpr int experts = 10, rows = 4096, kdim = 768, groups = kdim/32, nblocks = rows*groups;
constexpr int threads = 128;

struct panel {
    const u32 * codes;
    const uint8_t * scales;
    int width, base;

    __device__ float scale(int block) const {
        int pos = block*width;
        int e = base + ((scales[pos/8] >> (pos%8)) & ((1 << width) - 1));
        return __int_as_float((e-1) << 23); // 2^(e-127)/2 for the observed 61..125 range
    }
};

__device__ __forceinline__ u32 lookup(u32 a, u32 p0, u32 p1, u32 n0, u32 n1) {
    u32 mask = __byte_perm(0, ~0u, a >> 1);
    return (__byte_perm(p0, p1, a) & ~mask) | (__byte_perm(n0, n1, a) & mask);
}

__device__ __forceinline__ u32 signed8(u32 a) {
    return lookup(a, 0x03020100, 0x0c080604, 0xfcfaf8f4, 0x00fffefd);
}

__device__ __forceinline__ u32 residual(u32 a) {
    return lookup(a, 0, 0x05020100, 0x01000f0c, 0x01010101);
}

__device__ __forceinline__ u32 pack(u32 a, u32 b) {
    a = (a & 0x0f0f0f0f) | ((a & 0x0f0f0f0f) >> 4);
    b = (b & 0x0f0f0f0f) | ((b & 0x0f0f0f0f) >> 4);
    return __byte_perm(a, b, 0x6420);
}

__device__ __forceinline__ u32 bf_pair(u32 a) {
    float v = float(int8_t(a));
    float w = float(int8_t(a >> 8));
    return (__float_as_uint(v) >> 16) | (__float_as_uint(w) & 0xffff0000);
}

// Match MMVQ rounding and half scale. MMQ uses a float scale instead.
template<bool planes>
__global__ void quant(const float * x, uint2 * q, float * d, int n, bool half_scale) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = x[i];
    float a = fabsf(v);
    for (int j = 16; j; j /= 2) {
        a = fmaxf(a, __shfl_xor_sync(~0u, a, j));
    }
    float scale = a / 127.0f;
    u32 b = a ? uint8_t(int(roundf(v/scale))) : 0;
    b |= __shfl_down_sync(~0u, b, 1) << 8;
    b |= __shfl_down_sync(~0u, b, 2) << 16;
    u32 c = __shfl_down_sync(~0u, b, 16);
    if ((i & 31) == 0) {
        d[i/32] = half_scale ? __half2float(__float2half(scale)) : scale;
    }
    if ((i & 19) == 0) {
        q[i/32*4 + (i%16)/4] = planes ? make_uint2(pack(b, c), pack(b >> 4, c >> 4)) : make_uint2(b, c);
    }
}

__global__ void gemv(const panel * bank, const uint2 * q, const float * d, float * out) {
    int row = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    int g = threadIdx.x%32;
    panel w = bank[blockIdx.z];
    float v = 0;
    if (g < groups) {
        int idx = row*groups + g;
        int dot = 0;
        uint4 a = reinterpret_cast<const uint4 *>(w.codes)[idx];
        u32 words[] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 x = q[4*(blockIdx.y*groups + g)+j];
            dot = __dp4a(int(signed8(words[j])), int(x.x), dot);
            dot = __dp4a(int(signed8(words[j] >> 16)), int(x.y), dot);
        }
        v = dot*w.scale(idx)*d[blockIdx.y*groups + g];
    }
    for (int j = 16; j; j /= 2) {
        v += __shfl_down_sync(~0u, v, j);
    }
    if (g == 0) {
        out[(blockIdx.y*experts+blockIdx.z)*rows+row] = v;
    }
}

enum path { s4, s8, bf, no_correction, no_scale };

// One warp computes 16 rows x 8 tokens. Each 32-weight group has its own scale.
template<path mode>
__global__ void gemm(const panel * bank, const uint2 * q, const float * d, const float * input, float * out, int batch) {
    const panel w = bank[blockIdx.z];
    int lane = threadIdx.x & 31, r = lane/4, j = lane%4;
    int row = 16*((blockIdx.x*blockDim.x+threadIdx.x)/32)+r;
    int col = blockIdx.y*8;
    int src = (col + r)%batch;
    float y[4] = {};
#pragma unroll 2
    for (int g = 0; g < groups; ++g) {
        int idx = row*groups + g;
        u32 a = w.codes[4*idx + j], b = w.codes[4*(idx+8*groups) + j];
        uint2 x = q[4*(src*groups+g)+j];
        float v[4];
        if constexpr (mode == s8) {
            int z[4] = {};
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
                : "r"(signed8(a)), "r"(signed8(b)), "r"(signed8(a>>16)), "r"(signed8(b>>16)), "r"(x.x), "r"(x.y));
            for (int i = 0; i < 4; ++i) {
                v[i] = z[i];
            }
        } else if constexpr (mode == bf) {
            for (float & f : v) {
                f = 0;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                u32 aa = signed8(a >> (h*16)), bb = signed8(b >> (h*16));
                float4 f = reinterpret_cast<const float4 *>(input)[(src*groups+g)*8+4*h+j];
                u32 p = __bfloat16_as_ushort(__float2bfloat16(f.x)) | (u32(__bfloat16_as_ushort(__float2bfloat16(f.y))) << 16);
                u32 t = __bfloat16_as_ushort(__float2bfloat16(f.z)) | (u32(__bfloat16_as_ushort(__float2bfloat16(f.w))) << 16);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                    : "r"(bf_pair(aa)), "r"(bf_pair(bb)), "r"(bf_pair(aa>>16)), "r"(bf_pair(bb>>16)), "r"(p), "r"(t));
            }
        } else {
            u32 c = mode == no_correction ? a : pack(residual(a), residual(a>>16));
            u32 e = mode == no_correction ? b : pack(residual(b), residual(b>>16));
            int lo[4] = {}, hi[4] = {};
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%8}, {%0,%1,%2,%3};"
                : "+r"(lo[0]), "+r"(lo[1]), "+r"(lo[2]), "+r"(lo[3])
                : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x.x));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%8}, {%0,%1,%2,%3};"
                : "+r"(hi[0]), "+r"(hi[1]), "+r"(hi[2]), "+r"(hi[3])
                : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x.y));
            for (int i = 0; i < 4; ++i) {
                v[i] = lo[i] + 16*hi[i];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = (col + 2*j + i%2)%batch;
            float sw = mode == no_scale ? 1 : w.scale(idx + (i/2)*8*groups);
            float sx = mode == no_scale || mode == bf ? 1 : d[t*groups+g];
            y[i] += v[i]*(sw*sx);
        }
    }
    for (int i = 0; i < 4; ++i) {
        int t = col + 2*j + i%2;
        if (t < batch) {
            out[(t*experts + blockIdx.z)*rows + row + (i/2)*8] = y[i];
        }
    }
}

using vec = std::vector<float>;

template<class T> static T * device(size_t n, const T * src = nullptr) {
    T * p;
    CU(cudaMalloc(&p, n*sizeof(T)));
    if (src) {
        CU(cudaMemcpy(p, src, n*sizeof(T), cudaMemcpyHostToDevice));
    }
    return p;
}

template<class F> static double measure(F fn, bool host = false) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    for (int i = 0; i < 4; ++i) {
        fn();
    }
    CU(cudaDeviceSynchronize());
    std::vector<double> lat;
    for (int i = 0; i < 21; ++i) {
        if (host) {
            auto t = std::chrono::steady_clock::now();
            fn();
            CU(cudaDeviceSynchronize());
            lat.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t).count());
        } else {
            CU(cudaEventRecord(a));
            fn();
            CU(cudaEventRecord(b));
            CU(cudaEventSynchronize(b));
            float ms;
            CU(cudaEventElapsedTime(&ms, a, b));
            lat.push_back(ms*1000);
        }
    }
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    std::sort(lat.begin(), lat.end());
    return lat[lat.size()/2];
}

static double nmse(const vec & a, const vec & ref, size_t stride = 1) {
    double diff = 0, power = 0;
    for (size_t i = 0; i < a.size(); i += stride) {
        double delta = double(a[i])-ref[i];
        diff += delta*delta;
        power += double(ref[i])*ref[i];
    }
    if (!std::isfinite(diff) || !(power > 0)) {
        throw std::runtime_error("non-finite or empty output");
    }
    return diff/power;
}

static vec native(ggml_backend_t dev, const bytes & raw, const vec & x, int batch, double & us) {
    auto * ctx = ggml_init({32*ggml_tensor_overhead()+ggml_graph_overhead()+65536, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, kdim, rows, experts);
    auto * in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kdim, 1, batch);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts, batch);
    auto * y = ggml_mul_mat_id(ctx, w, in, ids);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    std::vector<int> idx(batch*experts);
    for (int i = 0; i < batch*experts; ++i) {
        idx[i] = i%experts;
    }
    ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
    ggml_backend_tensor_set(in, x.data(), 0, x.size()*4);
    ggml_backend_tensor_set(ids, idx.data(), 0, idx.size()*4);
    us = measure([&] {
        if (ggml_backend_graph_compute(dev, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("native graph failed");
        }
        ggml_backend_synchronize(dev);
    }, true);
    vec result(rows*experts*batch);
    ggml_backend_tensor_get(y, result.data(), 0, result.size()*4);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

// Independent FP64 check on strided outputs, from original interleaved MXFP4 bytes and unquantized input.
static vec reference(const bytes & raw, const vec & x, int batch) {
    const int mag[] = {0, 1, 2, 3, 4, 6, 8, 12};
    vec ref(batch*experts*rows);
    for (size_t i = 0; i < ref.size(); i += 257) {
        double dot = 0;
        auto * src = raw.data() + i%(experts*rows)*groups*17;
        auto * input = x.data() + i/(experts*rows)*kdim;
        for (int g = 0; g < groups; ++g, src += 17) {
            double scale = std::ldexp(1.0, int(src[0])-128);
            for (int k = 0; k < 32; ++k) {
                auto c = src[1+k%16] >> (k/16*4);
                dot += scale*mag[c & 7]*(c & 8 ? -1 : 1)*input[g*32+k];
            }
        }
        ref[i] = float(dot);
    }
    return ref;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 1;
    }
    std::ifstream gguf(argv[1], std::ios::binary | std::ios::ate);
    vec fixture(kdim);
    bytes raw(experts*nblocks*17);
    auto * meta = gguf_init_from_file(argv[1], {true, nullptr});
    std::string tensor = "blk." + std::to_string(std::stoi(argv[3])) + ".ffn_up_exps.weight";
    int64_t id = meta ? gguf_find_tensor(meta, tensor.c_str()) : -1;
    if (id < 0 || gguf_get_tensor_type(meta, id) != GGML_TYPE_MXFP4 || gguf_get_tensor_size(meta, id) != 512*nblocks*17 ||
        !gguf.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta, id)).read((char *) raw.data(), raw.size()) ||
        !std::ifstream(argv[2], std::ios::binary).read((char *) fixture.data(), fixture.size()*4)) {
        return 2;
    }
    gguf_free(meta);
    printf("tensor=%s\n", tensor.c_str());
    int persist, window, l2;
    CU(cudaDeviceGetAttribute(&persist, cudaDevAttrMaxPersistingL2CacheSize, 0));
    CU(cudaDeviceGetAttribute(&window, cudaDevAttrMaxAccessPolicyWindowSize, 0));
    CU(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    printf("L2=%d max_persist=%d max_window=%d\n", l2, persist, window);
    auto dev = ggml_backend_cuda_init(0);
    std::vector<panel> bank;
    size_t size = 0;
    for (int e = 0; e < experts; ++e) {
        auto begin = raw.begin() + e*nblocks*17;
        bytes src(begin, begin + nblocks*17), data(16), check(src.size());
        data.reserve(src.size()+128);
        encode_hot(data, src);
        decode_hot(check, data);
        if (check != src || data[9] < 2) {
            return 3;
        }
        data.resize((data.size()+127)/128*128);
        auto * p = device(data.size(), data.data());
        bank.push_back({reinterpret_cast<u32 *>(p+16), p+16+16*nblocks, data[8], data[9]});
        size += data.size();
    }
    panel * gpu = device(bank.size(), bank.data());
    for (const auto & p : bank) {
        printf("%d ", p.width);
    }
    printf("panels=%zu descriptor=%zu bytes\n", size, bank.size()*sizeof(panel));
    bool pass = true;
    for (int batch : {1, 32, 128}) {
        vec x(kdim*batch);
        for (int i = 0; i < int(x.size()); ++i) {
            x[i] = fixture[(i+37*(i/kdim))%kdim];
        }
        double ops = 2.0*batch*kdim*rows*experts/1e6;
        double us;
        vec ref = reference(raw, x, batch);
        vec baseline = native(dev, raw, x, batch, us);
        printf("B=%d native_host_us=%.3f useful_TOPS=%.4f nmse_fp64=%.4g\n", batch, us, ops/us, nmse(baseline, ref, 257));
        float * in = device(x.size(), x.data());
        float * out = device<float>(ref.size());
        uint2 * q = device<uint2>(batch*groups*4);
        float * d = device<float>(batch*groups);
        dim3 grid(rows*32/(16*threads), (batch+7)/8, experts);
        vec test(ref.size()), int8_result;
        auto prepare = [&](bool planes) {
            if (planes) {
                quant<true><<<x.size()/threads, threads>>>(in, q, d, x.size(), batch == 1);
            } else {
                quant<false><<<x.size()/threads, threads>>>(in, q, d, x.size(), batch == 1);
            }
        };
        auto run = [&](const char * name, auto kernel, auto launch, bool planes, bool fp, bool ablation) {
            auto setup = [&] { if (!fp) { prepare(planes); } };
            double setup_us = fp ? 0 : measure(setup);
            auto latency = measure(launch);
            auto host = measure([&] { setup(); launch(); }, true);
            cudaFuncAttributes attr;
            int blocks;
            CU(cudaFuncGetAttributes(&attr, kernel));
            CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
            printf("%-14s gpu_us=%8.3f prep_us=%6.3f host_us=%8.3f reg=%d smem=%zu local=%zu warps=%d", name,
                   latency, setup_us, host, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, blocks*threads/32);
            if (!ablation) {
                CU(cudaMemcpy(test.data(), out, test.size()*4, cudaMemcpyDeviceToHost));
                const double err = nmse(test, baseline);
                const double err64 = nmse(test, ref, 257);
                printf(" useful_TOPS=%.4f nmse_native=%.4g nmse_fp64=%.4g", ops/latency, err, err64);
                if (std::string(name) == "s8") {
                    int8_result = test;
                } else if (planes) {
                    bool equal = !std::memcmp(test.data(), int8_result.data(), test.size()*4);
                    printf(" identical_s8=%d", int(equal));
                    pass &= equal;
                }
                pass &= err64 < 0.001 && (fp || err < 1e-5);
            }
            puts("");
        };
        if (batch <= 32) {
            run("dp4a", gemv, [&] { gemv<<<dim3(rows*32/threads,batch,experts),threads>>>(gpu,q,d,out); }, false, false, false);
        }
#define RUN(mode) run(#mode, gemm<mode>, [&] { gemm<mode><<<grid,threads>>>(gpu,q,d,in,out,batch); }, mode != s8 && mode != bf, mode == bf, mode == no_scale || mode == no_correction)
        RUN(s8);
        RUN(s4);
        RUN(no_correction);
        RUN(no_scale);
        RUN(bf);
#undef RUN
        CU(cudaFree(in));
        CU(cudaFree(out));
        CU(cudaFree(q));
        CU(cudaFree(d));
    }
    for (panel p : bank) {
        CU(cudaFree((void *) (p.codes-4)));
    }
    CU(cudaFree(gpu));
    ggml_backend_free(dev);
    return pass ? 0 : 4;
}
