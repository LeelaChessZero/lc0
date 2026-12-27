/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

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

#pragma once

#if defined(USE_HIP) && defined(USE_HIPBLASLT)

#include <hip/hip_runtime.h>
#include <hip/library_types.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

namespace lczero {
namespace hip_backend {

inline void DrainHipState(hipStream_t stream = nullptr) {
  if (stream != nullptr) {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) == hipSuccess &&
        status == hipStreamCaptureStatusActive) {
      (void)hipGetLastError();
      return;
    }
  }
  hipStreamCaptureMode mode = hipStreamCaptureModeGlobal;
  (void)hipThreadExchangeStreamCaptureMode(&mode);
  for (int i = 0; i < 10; ++i) {
    hipError_t e1 = stream != nullptr ? hipStreamSynchronize(stream)
                                      : hipDeviceSynchronize();
    hipError_t e2 = hipGetLastError();
    if (e1 == hipSuccess && e2 == hipSuccess) break;
  }
}

// Dispatches GEMM and strided-batched GEMM calls directly through hipBLASLt
// with per-shape heuristic selection and plan caching.
//
// On newer AMD architectures (e.g. RDNA 4 / gfx1200), rocBLAS ships only
// fallback Tensile kernels while tuned WMMA kernels live in hipBLASLt.
// Calling hipBLASLt directly (with FP32 accumulation for FP16/BF16) unlocks
// full matrix-core throughput.
//
// Returns HIPBLAS_STATUS_SUCCESS on success, or an error code indicating the
// caller should fall back to hipBLAS.
hipblasStatus_t HipblasLtGemm(
    hipblasHandle_t handle, hipblasOperation_t transa,
    hipblasOperation_t transb, int m, int n, int k, float alpha, const void* A,
    hipDataType aType, int lda, long long int strideA, const void* B,
    hipDataType bType, int ldb, long long int strideB, float beta, void* C,
    hipDataType cType, int ldc, long long int strideC, int batchCount);

}  // namespace hip_backend
}  // namespace lczero

#endif  // defined(USE_HIP) && defined(USE_HIPBLASLT)
