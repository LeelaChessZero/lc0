/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018 The LCZero Authors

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

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/
#pragma once

#if defined(USE_HIP)
#include "hip_compat.h"
#else
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define NS_BACKEND cudnn_backend
#define BACKEND_NAME "CUDA"
#define BACKEND_NAME_LC "cuda"

#if CUDART_VERSION >= 11000
#include <cuda_bf16.h>
#define LC0_CUDA_BF16_SUPPORTED 1
#else
#define LC0_CUDA_BF16_SUPPORTED 0
#endif
#endif

#include "utils/fp16_utils.h"

#ifdef USE_CUDNN
#include <cudnn.h>
#else
typedef void* cudnnHandle_t;
#endif

#if !defined(USE_HIP) && CUBLAS_VER_MAJOR < 11
#define CUBLAS_PEDANTIC_MATH CUBLAS_DEFAULT_MATH
#endif

namespace lczero {
namespace NS_BACKEND {

static constexpr int kNumOutputPolicy = 1858;

// max supported filter count for fast path
// TODO: extend it to cover bigger networks!
// (We are limited by no of registers per thread)
static constexpr int kMaxResBlockFusingChannels = 384;  // limit on num_filters
static constexpr int kMaxResBlockFusingSeKFp16Ampere =
    512;  // (use a different kernel with reduced register pressure)
static constexpr int kMaxResBlockFusingSeK =
    128;  // limit on (num_filters / se_ratio)
static constexpr int kMaxResBlockFusingSeFp16AmpereSmem =
    72 * kMaxResBlockFusingSeKFp16Ampere *
    sizeof(half);  // shared memory used by the special
                   // kernel

#ifdef USE_CUDNN
void CudnnError(cudnnStatus_t status, const char* file, const int& line);
#endif
void CublasError(cublasStatus_t status, const char* file, const int& line);
void CudaError(cudaError_t status, const char* file, const int& line);

#ifdef USE_CUDNN
#define ReportCUDNNErrors(status) CudnnError(status, __FILE__, __LINE__)
#endif
#define ReportCUBLASErrors(status) CublasError(status, __FILE__, __LINE__)
#define ReportCUDAErrors(status) CudaError(status, __FILE__, __LINE__)

inline int DivUp(int a, int b) { return (a + b - 1) / b; }

#if !defined(USE_HIP)
// Turing GPUs all report compute capability 7.5, but only the TU102/TU104/
// TU106 based ones have tensor cores. The TU116/TU117 based ones (GTX 16xx,
// MX450/MX550, Quadro T1000/T2000, T400-T1200) don't, and tensor op math on
// them works but is very very slow (likely because the system emulates it).
// CUDA can't be queried for tensor cores, but the L2 cache size tells them
// apart: full TU116 and TU117 dies have 1.5 MB and 1 MB, while TU10x products
// have at least 3 MB (512 KB per 32-bit memory channel, 192-bit bus or wider).
// The SM count would work too, but under CUDA MPS it reports the client's
// limit rather than the physical count. Other GPUs with compute capability
// 7.0+ are assumed to have tensor cores, as before.
inline bool GpuHasTensorCores(const cudaDeviceProp& prop) {
  if (prop.major < 7) return false;
  if (prop.major == 7 && prop.minor == 5 && prop.l2CacheSize <= 1536 * 1024) {
    return false;
  }
  return true;
}
#endif

}  // namespace cudnn_backend
}  // namespace lczero
