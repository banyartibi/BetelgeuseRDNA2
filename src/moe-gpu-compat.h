#pragma once

// GPU runtime shim for the host-side MoE pager (moe_pager.cpp / moe_pager.h).
// CUDA builds use the CUDA runtime directly; HIP/ROCm builds map the small set
// of cuda* runtime symbols the pager uses onto their hip* equivalents.

#if defined(GGML_USE_HIP)

// Host-only API header: <hip/hip_runtime.h> defines __noinline__ etc. as macros, which breaks
// libstdc++ >= 16 (<format>/<chrono> use [[__gnu__::__noinline__]]) in host C++ translation units.
#include <hip/hip_runtime_api.h>
// Even the API header pulls in HIP's host_defines.h on some ROCm releases. Drop its __noinline__
// macro in plain host C++ translation units: nothing here needs it, and it would break any
// <chrono>/<format> included afterwards.
#if !defined(__HIPCC__) && !defined(__HIP__) && defined(__noinline__)
#undef __noinline__
#endif

#define cudaError_t               hipError_t
#define cudaSuccess               hipSuccess
#define cudaErrorNotReady         hipErrorNotReady
#define cudaErrorUnknown          hipErrorUnknown
#define cudaGetErrorString        hipGetErrorString

#define cudaEvent_t               hipEvent_t
#define cudaEventCreate           hipEventCreate
#define cudaEventCreateWithFlags  hipEventCreateWithFlags
#define cudaEventDestroy          hipEventDestroy
#define cudaEventDisableTiming    hipEventDisableTiming
#define cudaEventQuery            hipEventQuery
#define cudaEventRecord           hipEventRecord
#define cudaEventSynchronize      hipEventSynchronize

#define cudaStream_t              hipStream_t
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking     hipStreamNonBlocking
#define cudaStreamSynchronize     hipStreamSynchronize
#define cudaStreamWaitEvent       hipStreamWaitEvent

#define cudaHostAlloc             hipHostMalloc
#define cudaHostAllocDefault      hipHostMallocDefault
#define cudaFreeHost              hipHostFree
#define cudaHostRegister          hipHostRegister
#define cudaHostRegisterDefault   hipHostRegisterDefault
#define cudaHostUnregister        hipHostUnregister

#define cudaMemcpy                hipMemcpy
#define cudaMemcpyAsync           hipMemcpyAsync
#define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice    hipMemcpyHostToDevice

#else

#include <cuda_runtime.h>

#endif
