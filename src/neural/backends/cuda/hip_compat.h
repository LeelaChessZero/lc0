/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2024 The LCZero Authors
  Copyright (c) 2026 Advanced Micro Devices, Inc.

  Author: Jeff Daily <jeff.daily@amd.com>

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
*/

// Single CUDA->HIP/ROCm compatibility shim for the cuda backend. It is
// force-included into every HIP translation unit by the meson -Dhip build and
// is pulled in by cuda_common.h under USE_HIP, so the rest of the backend keeps
// its CUDA spelling. The NVIDIA build never sees this file.
#pragma once

#if defined(USE_HIP)

// Pull host string/memory functions in before the HIP runtime so plain memcpy/
// memset resolve to the host overloads, not HIP device builtins.
#include <cstdlib>
#include <cstring>

// hip_runtime.h must come first: with ROCm 5.x headers hip_fp16.h/hip_bf16.h
// depend on macros (e.g. __HIP_CLANG_ONLY__) that only hip_runtime.h defines,
// and including them first leaves the ockl dot-product builtins undeclared.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_version.h>
#include <hip/library_types.h>

// fp16_kernels.cu and the fp16 bodies in winograd_helper.inc gate their device
// code on HAS_FP16_SUPPORT. The NVIDIA build defines it only for compute
// capability >= 5.3, where native fp16 arithmetic exists. Every AMD GPU that ROCm
// targets has native fp16 (GCN 5.0 / gfx900 and newer), so define it
// unconditionally here. Without it those fp16 SE / fused conv-transform kernels
// would compile to empty bodies and leave their output uninitialized.
#define HAS_FP16_SUPPORT 1

// The bf16 path needs a CUDA-like __hip_bfloat16 (arithmetic and float
// conversion operators) in the host code as well. <hip/hip_bf16.h> provides it
// for clang from ROCm 7.1 on, and for other host compilers such as g++ from HIP
// 7.13 on (e.g. ROCm 10); before that it uses clang-only builtins and vector
// types. Older releases (ROCm 5.x / 6.x) only have a plain storage struct.
// Where the header can't be used, the hip-bf16 backend is left out.
#if HIP_VERSION_MAJOR > 7 ||                                 \
    (HIP_VERSION_MAJOR == 7 && (HIP_VERSION_MINOR >= 13 ||   \
                                (HIP_VERSION_MINOR >= 1 && defined(__clang__))))
#include <hip/hip_bf16.h>
#define LC0_CUDA_BF16_SUPPORTED 1
#else
#define LC0_CUDA_BF16_SUPPORTED 0
#endif

// hipBLAS 2.x (ROCm 6.x) exposes the hipDataType / hipblasComputeType_t
// flavour of the *GemmEx API (the one hipBLAS 3.x / ROCm 7.x uses by default)
// only when HIPBLAS_V2 is defined. Newer hipBLAS ignores the macro. hipBLAS
// older than 2.0 (ROCm 5.x) only has the hipblasDatatype_t API; the GEMM shims
// below translate to it.
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>

#if defined(hipblasVersionMajor)
#if hipblasVersionMajor >= 2
#define LC0_HIPBLAS_V2_API 1
#else
#define LC0_HIPBLAS_V2_API 0
#endif
#elif HIP_VERSION_MAJOR >= 6
#define LC0_HIPBLAS_V2_API 1
#else
#define LC0_HIPBLAS_V2_API 0
#endif

// Deliberately report a pre-11.0 CUDA runtime so every `CUDART_VERSION >= 11000`
// / `>= 11010` block in the backend (NVIDIA L2-persistence cache hints, CUDA
// graph external-event flags, the >= 13000 clock-rate path) compiles out, while
// the plain arithmetic uses of CUDART_VERSION in showInfo() still work. There
// is no ROCm equivalent for those NVIDIA-only features.
#ifndef CUDART_VERSION
#define CUDART_VERSION 10020
#endif

// --- runtime: types ---------------------------------------------------------
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorInitializationError hipErrorNotInitialized
#define cudaErrorInsufficientDriver hipErrorInsufficientDriver
#define cudaErrorNoDevice hipErrorNoDevice
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamCaptureMode hipStreamCaptureMode
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t

// --- runtime: enums / flags -------------------------------------------------
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaDevAttrClockRate hipDeviceAttributeClockRate

// --- runtime: device / stream / event / memory ------------------------------
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaMemGetInfo hipMemGetInfo

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
// Pinned host memory. ROCm 6.4+ has the CUDA-style hipHostAlloc (typed
// template overload, hipHostAllocMapped flag, non-deprecated hipFreeHost).
// Older releases (e.g. the ROCm 5.7 / 6.x many gfx906 systems run) only have
// the equivalent hipHostMalloc / hipHostMallocMapped / hipHostFree. The
// wrapper takes any T** like CUDA's templated cudaHostAlloc does.
#if defined(hipHostAllocMapped)
#define LC0_HIP_HOST_ALLOC hipHostAlloc
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaFreeHost hipFreeHost
#else
#define LC0_HIP_HOST_ALLOC hipHostMalloc
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaFreeHost hipHostFree
#endif
template <typename T>
inline hipError_t lc0HipHostAlloc(T** ptr, size_t size, unsigned int flags) {
  return LC0_HIP_HOST_ALLOC(reinterpret_cast<void**>(ptr), size, flags);
}
#define cudaHostAlloc lc0HipHostAlloc

#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture

#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventRecordWithFlags hipEventRecordWithFlags
#define cudaEventSynchronize hipEventSynchronize

#define cudaGraphInstantiate hipGraphInstantiate
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload

// hipFuncSetAttribute only takes the kernel as a const void* (CUDA also has a
// templated T* overload). The single call site casts its kernel pointer.
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize \
  hipFuncAttributeMaxDynamicSharedMemorySize

// --- device intrinsics ------------------------------------------------------
// HIP's device runtime does not declare CUDA's __trap(); the builtin is the
// portable device-abort and is accepted by both nvcc and hipcc.
#define __trap __builtin_trap

// --- fp16 -------------------------------------------------------------------
// __half / __half_raw / half come from <hip/hip_fp16.h> with matching names.

// --- bf16 -------------------------------------------------------------------
#if LC0_CUDA_BF16_SUPPORTED
using __nv_bfloat16 = __hip_bfloat16;
#endif

// --- library data types -----------------------------------------------------
// hipDataType from <hip/library_types.h>. These are correct in the GEMM *data*
// type positions; the compute-type position is handled by the GEMM shims below.
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F
#if LC0_HIPBLAS_V2_API
// Only used by the bf16 path, which needs ROCm 7 (and so hipBLAS 3) anyway.
#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#endif

// --- cuBLAS: handle / ops / status ------------------------------------------
#define cublasHandle_t hipblasHandle_t
#define cublasStatus_t hipblasStatus_t
#define cublasOperation_t hipblasOperation_t
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_C HIPBLAS_OP_C
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_NOT_INITIALIZED HIPBLAS_STATUS_NOT_INITIALIZED
#define CUBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED
#define CUBLAS_STATUS_INVALID_VALUE HIPBLAS_STATUS_INVALID_VALUE
#define CUBLAS_STATUS_ARCH_MISMATCH HIPBLAS_STATUS_ARCH_MISMATCH
#define CUBLAS_STATUS_MAPPING_ERROR HIPBLAS_STATUS_MAPPING_ERROR
#define CUBLAS_STATUS_EXECUTION_FAILED HIPBLAS_STATUS_EXECUTION_FAILED
#define CUBLAS_STATUS_INTERNAL_ERROR HIPBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_NOT_SUPPORTED HIPBLAS_STATUS_NOT_SUPPORTED
// hipBLAS has no LICENSE_ERROR; fold it into the catch-all status code.
#define CUBLAS_STATUS_LICENSE_ERROR HIPBLAS_STATUS_UNKNOWN

// --- cuBLAS: plain GEMM entry points (1:1) ----------------------------------
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasSgemm hipblasSgemm
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasSgemmBatched hipblasSgemmBatched
#define cublasGemmEx hipblasGemmEx
#define cublasGemmBatchedEx hipblasGemmBatchedEx

#define NS_BACKEND hip_backend
#define BACKEND_NAME "HIP"
#define BACKEND_NAME_LC "hip"
namespace lczero {
namespace hip_backend {

// CUDA's cublasHgemm / cublasHgemmBatched take __half*, but hipBLAS types its
// fp16 GEMMs on hipblasHalf (uint16_t). The bit layouts are identical; these
// shims accept the __half* the call sites already cast to and reinterpret to
// hipblasHalf so the call sites stay unchanged.
inline hipblasStatus_t lc0HipHgemm(hipblasHandle_t handle,
                                   hipblasOperation_t transa,
                                   hipblasOperation_t transb, int m, int n,
                                   int k, const __half* alpha, const __half* A,
                                   int lda, const __half* B, int ldb,
                                   const __half* beta, __half* C, int ldc) {
  return hipblasHgemm(handle, transa, transb, m, n, k,
                      reinterpret_cast<const hipblasHalf*>(alpha),
                      reinterpret_cast<const hipblasHalf*>(A), lda,
                      reinterpret_cast<const hipblasHalf*>(B), ldb,
                      reinterpret_cast<const hipblasHalf*>(beta),
                      reinterpret_cast<hipblasHalf*>(C), ldc);
}

inline hipblasStatus_t lc0HipHgemmBatched(
    hipblasHandle_t handle, hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k, const __half* alpha, __half* const A[], int lda,
    __half* const B[], int ldb, const __half* beta, __half* const C[], int ldc,
    int batchCount) {
  return hipblasHgemmBatched(
      handle, transa, transb, m, n, k,
      reinterpret_cast<const hipblasHalf*>(alpha),
      reinterpret_cast<const hipblasHalf* const*>(A), lda,
      reinterpret_cast<const hipblasHalf* const*>(B), ldb,
      reinterpret_cast<const hipblasHalf*>(beta),
      reinterpret_cast<hipblasHalf* const*>(C), ldc, batchCount);
}

// The cublas*Ex calls pass CUDA_R_16F / CUDA_R_32F in BOTH the data-type and the
// compute-type argument slots. With the hipBLAS v2 API (hipBLAS >= 2.0 with
// HIPBLAS_V2, the default from ROCm 7) the data-type slots take hipDataType
// (CUDA_R_* already maps there) but the compute-type slot takes a distinct
// hipblasComputeType_t. The older API (hipBLAS < 2.0, ROCm 5.x) takes
// hipblasDatatype_t in all four slots. These shims accept every type argument as
// the hipDataType the macro expansion produces and translate it, so the call
// sites stay in CUDA spelling and pick the precision-correct compute type.
#if LC0_HIPBLAS_V2_API
inline hipDataType lc0HipblasDataType(hipDataType t) { return t; }

inline hipblasComputeType_t lc0HipblasComputeType(hipDataType t) {
  switch (t) {
    case HIP_R_16F:
      return HIPBLAS_COMPUTE_16F;
    case HIP_R_32F:
    default:
      return HIPBLAS_COMPUTE_32F;
  }
}
#else
inline hipblasDatatype_t lc0HipblasDataType(hipDataType t) {
  switch (t) {
    case HIP_R_16F:
      return HIPBLAS_R_16F;
    case HIP_R_16BF:
      return HIPBLAS_R_16B;
    case HIP_R_32F:
    default:
      return HIPBLAS_R_32F;
  }
}

inline hipblasDatatype_t lc0HipblasComputeType(hipDataType t) {
  return lc0HipblasDataType(t);
}
#endif

inline hipblasStatus_t lc0HipGemmStridedBatchedEx(
    hipblasHandle_t handle, hipblasOperation_t transa,
    hipblasOperation_t transb, int m, int n, int k, const void* alpha,
    const void* A, hipDataType aType, int lda, long long int strideA,
    const void* B, hipDataType bType, int ldb, long long int strideB,
    const void* beta, void* C, hipDataType cType, int ldc,
    long long int strideC, int batchCount, hipDataType computeType,
    hipblasGemmAlgo_t algo) {
  return hipblasGemmStridedBatchedEx(
      handle, transa, transb, m, n, k, alpha, A, lc0HipblasDataType(aType),
      lda, strideA, B, lc0HipblasDataType(bType), ldb, strideB, beta, C,
      lc0HipblasDataType(cType), ldc, strideC, batchCount,
      lc0HipblasComputeType(computeType), algo);
}

}  // namespace hip_backend
}  // namespace lczero

#define cublasGemmStridedBatchedEx \
  ::lczero::hip_backend::lc0HipGemmStridedBatchedEx
#define cublasHgemm ::lczero::hip_backend::lc0HipHgemm
#define cublasHgemmBatched ::lczero::hip_backend::lc0HipHgemmBatched

#endif  // USE_HIP
