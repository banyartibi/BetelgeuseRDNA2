#pragma once
// glimmer_gpu_compat.cuh - CUDA / ROCm-HIP portability layer for the packed Glimmer engine
// (MT12 codec, ZipVerify, ZipGEMM s8 prefill, verifier, BasinKV staging).
//
// CUDA (nvcc): the original SM86 code paths are used unchanged (inline PTX for ldmatrix,
// mma.sync.m16n8k32.s8, cp.async).
//
// HIP (gfx1030 / RDNA2 and other wave32 RDNA parts): there are no Tensor Cores, no ldmatrix and
// no cp.async. They are replaced by bit-exact emulations:
//   * mma.sync.m16n8k32.row.col.s32.s8.s8.s32 -> PTX fragment layout reproduced with 32-lane
//     shuffles + v_dot4_i32_i8 (integer accumulation, so the result is identical to SM86).
//   * ldmatrix.m8n8.x4.b16 -> each lane fetches the row address owning its fragment word.
//   * cp.async (incl. the src-size zero-fill form) -> synchronous copies; commit/wait are no-ops
//     because every caller already orders the copies with __syncthreads()/__syncwarp().
// All kernels in this engine use 32-lane logical warps (lane = tid & 31); RDNA is compiled for
// wave32 (the HIP default for gfx10+), so one logical warp == one hardware wavefront.

#if defined(__HIP_PLATFORM_AMD__) || defined(GGML_USE_HIP) || defined(__HIP__)
#define GLIMMER_HIP 1
#else
#define GLIMMER_HIP 0
#endif

#include <cstdint>

// Launch bounds that only apply on HIP: without them hipcc assumes 1024-thread blocks and caps
// wave32 kernels at 128 VGPRs (spilling); CUDA register allocation is left exactly as before.
#if GLIMMER_HIP
#define GLIMMER_HIP_LAUNCH_BOUNDS(n) __launch_bounds__(n)
#else
#define GLIMMER_HIP_LAUNCH_BOUNDS(n)
#endif

#if GLIMMER_HIP

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// ---- Runtime API ------------------------------------------------------------------------------
#ifndef cudaError_t
#define cudaError_t hipError_t
#endif
#ifndef cudaSuccess
#define cudaSuccess hipSuccess
#endif
#ifndef cudaGetErrorString
#define cudaGetErrorString hipGetErrorString
#endif
#ifndef cudaGetLastError
#define cudaGetLastError hipGetLastError
#endif
#ifndef cudaStream_t
#define cudaStream_t hipStream_t
#endif
#ifndef cudaEvent_t
#define cudaEvent_t hipEvent_t
#endif
#ifndef cudaDeviceProp
#define cudaDeviceProp hipDeviceProp_t
#endif
#ifndef cudaMalloc
#define cudaMalloc hipMalloc
#endif
#ifndef cudaFree
#define cudaFree hipFree
#endif
#ifndef cudaMallocHost
#define cudaMallocHost(ptr, size) hipHostMalloc(ptr, size, hipHostMallocDefault)
#endif
#ifndef cudaFreeHost
#define cudaFreeHost hipHostFree
#endif
#ifndef cudaMemcpy
#define cudaMemcpy hipMemcpy
#endif
#ifndef cudaMemcpyAsync
#define cudaMemcpyAsync hipMemcpyAsync
#endif
#ifndef cudaMemset
#define cudaMemset hipMemset
#endif
#ifndef cudaMemGetInfo
#define cudaMemGetInfo hipMemGetInfo
#endif
#ifndef cudaMemcpyHostToDevice
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#endif
#ifndef cudaMemcpyDeviceToHost
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#endif
#ifndef cudaMemcpyDeviceToDevice
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#endif
#ifndef cudaMemcpyToSymbol
#define cudaMemcpyToSymbol(sym, src, ...) hipMemcpyToSymbol(HIP_SYMBOL(sym), src, __VA_ARGS__)
#endif
#ifndef cudaMemcpyFromSymbol
#define cudaMemcpyFromSymbol(dst, sym, ...) hipMemcpyFromSymbol(dst, HIP_SYMBOL(sym), __VA_ARGS__)
#endif
#ifndef cudaDeviceSynchronize
#define cudaDeviceSynchronize hipDeviceSynchronize
#endif
#ifndef cudaGetDevice
#define cudaGetDevice hipGetDevice
#endif
#ifndef cudaGetDeviceProperties
#define cudaGetDeviceProperties hipGetDeviceProperties
#endif
#ifndef cudaStreamCreateWithFlags
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#endif
#ifndef cudaStreamDestroy
#define cudaStreamDestroy hipStreamDestroy
#endif
#ifndef cudaStreamSynchronize
#define cudaStreamSynchronize hipStreamSynchronize
#endif
#ifndef cudaStreamWaitEvent
#define cudaStreamWaitEvent(stream, event, ...) hipStreamWaitEvent(stream, event, 0)
#endif
#ifndef cudaStreamNonBlocking
#define cudaStreamNonBlocking hipStreamNonBlocking
#endif
#ifndef cudaEventCreateWithFlags
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#endif
#ifndef cudaEventCreate
#define cudaEventCreate hipEventCreate
#endif
#ifndef cudaEventSynchronize
#define cudaEventSynchronize hipEventSynchronize
#endif
#ifndef cudaEventElapsedTime
#define cudaEventElapsedTime hipEventElapsedTime
#endif
#ifndef cudaEventQuery
#define cudaEventQuery hipEventQuery
#endif
#ifndef cudaEventDestroy
#define cudaEventDestroy hipEventDestroy
#endif
#ifndef cudaEventRecord
#define cudaEventRecord hipEventRecord
#endif
#ifndef cudaEventDisableTiming
#define cudaEventDisableTiming hipEventDisableTiming
#endif
// SM86 shared-memory carveout hint: RDNA has a fixed 64 KiB LDS per workgroup, nothing to tune.
#define cudaFuncSetAttribute(...) hipSuccess

// ---- Warp primitives (32-lane logical warps, mask ignored like BasinKV's HIP layer) ------------
template <typename T>
static __device__ __forceinline__ T glimmer_shfl_impl(T v, int arg, int width, int kind) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "glimmer shuffle supports 32/64-bit values");
    if constexpr (sizeof(T) == 4) {
        int x;
        __builtin_memcpy(&x, &v, 4);
        switch (kind) {
            case 0:  x = __shfl(x, arg, width);      break;
            case 1:  x = __shfl_xor(x, arg, width);  break;
            case 2:  x = __shfl_up(x, arg, width);   break;
            default: x = __shfl_down(x, arg, width); break;
        }
        T r;
        __builtin_memcpy(&r, &x, 4);
        return r;
    } else {
        int x[2];
        __builtin_memcpy(x, &v, 8);
        for (int i = 0; i < 2; ++i) {
            switch (kind) {
                case 0:  x[i] = __shfl(x[i], arg, width);      break;
                case 1:  x[i] = __shfl_xor(x[i], arg, width);  break;
                case 2:  x[i] = __shfl_up(x[i], arg, width);   break;
                default: x[i] = __shfl_down(x[i], arg, width); break;
            }
        }
        T r;
        __builtin_memcpy(&r, x, 8);
        return r;
    }
}
template <typename T> static __device__ __forceinline__ T glimmer_shfl(T v, int src, int width = 32)      { return glimmer_shfl_impl(v, src, width, 0); }
template <typename T> static __device__ __forceinline__ T glimmer_shfl_xor(T v, int m, int width = 32)    { return glimmer_shfl_impl(v, m, width, 1); }
template <typename T> static __device__ __forceinline__ T glimmer_shfl_up(T v, int d, int width = 32)     { return glimmer_shfl_impl(v, d, width, 2); }
template <typename T> static __device__ __forceinline__ T glimmer_shfl_down(T v, int d, int width = 32)   { return glimmer_shfl_impl(v, d, width, 3); }

static __device__ __forceinline__ int glimmer_reduce_add(int v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += glimmer_shfl_xor(v, o);
    return v;
}
static __device__ __forceinline__ void glimmer_syncwarp() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
static __device__ __forceinline__ bool glimmer_all(bool p) {
    // 32-lane logical warp: AND over the lanes of this half/full wavefront segment
    int v = p ? 1 : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) v &= glimmer_shfl_xor(v, o);
    return v != 0;
}

static __device__ __forceinline__ int glimmer_dp4a(int a, int b, int c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    const int8_t * va = reinterpret_cast<const int8_t *>(&a);
    const int8_t * vb = reinterpret_cast<const int8_t *>(&b);
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
}

// Per-byte SIMD helpers of the IQ3 kernels: 0xff where the bytes differ, and wrapping a - b.
static __device__ __forceinline__ unsigned glimmer_vcmpne4(unsigned a, unsigned b) {
    const unsigned x = a ^ b;
    return ((((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) >> 7 & 0x01010101u) * 0xffu;
}
static __device__ __forceinline__ unsigned glimmer_vsub4(unsigned a, unsigned b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}

#define __shfl_sync(mask, ...)      glimmer_shfl(__VA_ARGS__)
#define __vcmpne4(a, b)             glimmer_vcmpne4(a, b)
#define __vsub4(a, b)               glimmer_vsub4(a, b)
#define __shfl_xor_sync(mask, ...)  glimmer_shfl_xor(__VA_ARGS__)
#define __shfl_up_sync(mask, ...)   glimmer_shfl_up(__VA_ARGS__)
#define __shfl_down_sync(mask, ...) glimmer_shfl_down(__VA_ARGS__)
#define __reduce_add_sync(mask, v)  glimmer_reduce_add(v)
#define __all_sync(mask, p)         glimmer_all(p)
#define __syncwarp(...)             glimmer_syncwarp()
#define __dp4a(a, b, c)             glimmer_dp4a(a, b, c)

// ---- cp.async replacements ----------------------------------------------------------------------
static __device__ __forceinline__ void glimmer_cp_async_16(void * s, const void * g) {
    *reinterpret_cast<uint4 *>(s) = *reinterpret_cast<const uint4 *>(g);
}
static __device__ __forceinline__ void glimmer_cp_async_8(void * s, const void * g) {
    *reinterpret_cast<uint2 *>(s) = *reinterpret_cast<const uint2 *>(g);
}
// cp.async.cg.shared.global [s], [g], 16, src_bytes: copy src_bytes, zero-fill the rest of 16 B.
static __device__ __forceinline__ void glimmer_cp_async_16_zfill(void * s, const void * g, int src_bytes) {
    if (src_bytes >= 16) {
        glimmer_cp_async_16(s, g);
        return;
    }
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    const uint8_t * gb = reinterpret_cast<const uint8_t *>(g);
    uint8_t * wb = reinterpret_cast<uint8_t *>(w);
    for (int i = 0; i < src_bytes; ++i) wb[i] = gb[i];
    *reinterpret_cast<uint4 *>(s) = make_uint4(w[0], w[1], w[2], w[3]);
}
#define GLIMMER_CP_ASYNC_COMMIT()    ((void) 0)
#define GLIMMER_CP_ASYNC_WAIT_ALL()  ((void) 0)
#define GLIMMER_CP_ASYNC_WAIT(n)     ((void) 0)

// ---- ldmatrix.sync.aligned.m8n8.x4.shared.b16 ---------------------------------------------------
// Lane i supplies the address of row (i & 7) of matrix (i >> 3). Lane L receives, for matrix m,
// the 32-bit word (L & 3) of row (L >> 2) of that matrix.
static __device__ __forceinline__ void glimmer_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
    const int lane = threadIdx.x & 31;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const int row = lane >> 2, word = lane & 3;
    uint32_t out[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uintptr_t a = glimmer_shfl(addr, m * 8 + row);
        out[m] = reinterpret_cast<const uint32_t *>(a)[word];
    }
    r0 = out[0]; r1 = out[1]; r2 = out[2]; r3 = out[3];
}

// ---- mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 -------------------------------------------
// Fragment layout (PTX ISA, m16n8k32 .s8): groupID g = lane >> 2, t = lane & 3
//   A: a0 = A[g][4t..4t+3]     a1 = A[g+8][4t..4t+3]   a2 = A[g][16+4t..]   a3 = A[g+8][16+4t..]
//   B: b0 = B[4t..4t+3][g]     b1 = B[16+4t..16+4t+3][g]
//   D: d0 = D[g][2t]  d1 = D[g][2t+1]  d2 = D[g+8][2t]  d3 = D[g+8][2t+1]
static __device__ __forceinline__ void glimmer_mma_s8(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    int acc0 = d[0], acc1 = d[1], acc2 = d[2], acc3 = d[3];
#pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        const int la = 4 * g + tp;            // owner of rows g / g+8, k-slice tp
        const int lb0 = 4 * (2 * t) + tp;     // owner of column 2t, k-slice tp
        const int lb1 = 4 * (2 * t + 1) + tp; // owner of column 2t+1, k-slice tp
        const int A0 = int(glimmer_shfl(a0, la)), A1 = int(glimmer_shfl(a1, la));
        const int A2 = int(glimmer_shfl(a2, la)), A3 = int(glimmer_shfl(a3, la));
        const int B00 = int(glimmer_shfl(b0, lb0)), B10 = int(glimmer_shfl(b1, lb0));
        const int B01 = int(glimmer_shfl(b0, lb1)), B11 = int(glimmer_shfl(b1, lb1));
        acc0 = glimmer_dp4a(A2, B10, glimmer_dp4a(A0, B00, acc0));
        acc1 = glimmer_dp4a(A2, B11, glimmer_dp4a(A0, B01, acc1));
        acc2 = glimmer_dp4a(A3, B10, glimmer_dp4a(A1, B00, acc2));
        acc3 = glimmer_dp4a(A3, B11, glimmer_dp4a(A1, B01, acc3));
    }
    d[0] = acc0; d[1] = acc1; d[2] = acc2; d[3] = acc3;
}

#else // CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

static __device__ __forceinline__ void glimmer_cp_async_16(void * s, const void * g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                 "r"(unsigned(__cvta_generic_to_shared(s))), "l"(g) : "memory");
}
static __device__ __forceinline__ void glimmer_cp_async_8(void * s, const void * g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                 "r"(unsigned(__cvta_generic_to_shared(s))), "l"(g) : "memory");
}
static __device__ __forceinline__ void glimmer_cp_async_16_zfill(void * s, const void * g, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(unsigned(__cvta_generic_to_shared(s))), "l"(g), "r"(src_bytes) : "memory");
}
#define GLIMMER_CP_ASYNC_COMMIT()    asm volatile("cp.async.commit_group;\n" ::: "memory")
#define GLIMMER_CP_ASYNC_WAIT_ALL()  asm volatile("cp.async.wait_all;" ::: "memory")
#define GLIMMER_CP_ASYNC_WAIT(n)     asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory")

static __device__ __forceinline__ void glimmer_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(unsigned(__cvta_generic_to_shared(p))));
}
static __device__ __forceinline__ void glimmer_mma_s8(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif
