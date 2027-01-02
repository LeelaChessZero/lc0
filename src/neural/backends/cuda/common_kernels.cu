/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2019 The LCZero Authors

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

#include <algorithm>
#include <cassert>

#include "cuda_common.h"
#include "kernels.h"
#include "neural/tables/activation_function.h"
#include "neural/tables/attention_policy_map.h"
#include "utils/exception.h"

// This translation unit only instantiates the fp32 winograd transforms, which
// are valid on every architecture, so enable the shared transform bodies
// unconditionally. (fp16_kernels.cu gates the same bodies on native fp16
// support because it instantiates the half versions.)
#ifndef HAS_FP16_SUPPORT
#define HAS_FP16_SUPPORT 1
#endif
#include "winograd_helper.inc"

namespace lczero {
namespace NS_BACKEND {
namespace {
constexpr int kInputPlanes = 112;
}  // namespace

/////////////////////////////////////////////////////////////////////////////
//          Simple CUDA kernels used by certain layers                     //
/////////////////////////////////////////////////////////////////////////////

template <typename T>
__global__ void addVectors_kernel(T* c, T* a, T* b, int size, int asize,
                                  int bsize, ActivationFunction activation) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  if (i < size) {
    float aVal = 0;
    float bVal = 0;
    if (a) aVal = (float)(a[i % asize]);
    if (b) bVal = (float)(b[i % bsize]);

    float cVal = aVal + bVal;

    cVal = activate(cVal, activation);

    c[i] = (T)cVal;
  }
}

// Adds two vectors (possibly of different sizes), also do optional relu
// activation.
template <typename T>
void addVectors(T* c, T* a, T* b, int size, int asize, int bsize,
                ActivationFunction activation, cudaStream_t stream) {
  const int kBlockSize = 256;
  int blocks = DivUp(size, kBlockSize);

  addVectors_kernel<<<blocks, kBlockSize, 0, stream>>>(c, a, b, size, asize,
                                                       bsize, activation);
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
__global__ void blendPolicyLogits_kernel(T* main, PolicyBlendHeads<T> heads,
                                         float w_main, int count) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  if (i < count) {
    float val = w_main * (float)main[i];
    for (int k = 0; k < heads.count; k++) {
      val += heads.weight[k] * (float)heads.head[k][i];
    }
    main[i] = (T)val;
  }
}

// Pools the policy heads geometrically, which in log space is a weighted sum
// of their logits.
template <typename T>
void blendPolicyLogits(T* main, const PolicyBlendHeads<T>& heads,
                       float w_main, int count, cudaStream_t stream) {
  const int kBlockSize = 256;
  int blocks = DivUp(count, kBlockSize);

  blendPolicyLogits_kernel<<<blocks, kBlockSize, 0, stream>>>(main, heads,
                                                              w_main, count);
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
__global__ void addVectorsHNC_NHC_kernel(T* a, T* b, int N, int H, int C) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  if (i < N * H * C) {
    int orig_i = i;
    int c = i % C;
    i /= C;
    int n = i % N;
    i /= N;
    int h = i;
    float aVal = (float)a[orig_i];
    float bVal = (float)b[n * H * C + h * C + c];

    float cVal = aVal + bVal;

    a[orig_i] = (T)cVal;
  }
}

template <typename T>
void addVectorsHNC_NHC(T* a, T* b, int N, int H, int C, cudaStream_t stream) {
  const int kBlockSize = 256;
  int blocks = DivUp(N * H * C, kBlockSize);
  addVectorsHNC_NHC_kernel<<<blocks, kBlockSize, 0, stream>>>(a, b, N, H, C);

  ReportCUDAErrors(cudaGetLastError());
}

template <typename T, ActivationFunction act>
__global__ void addBiasBatched_kernel(T* output, const T* input, const T* bias,
                                      int N, int C) {
  int batch = blockIdx.y;
  int n = blockIdx.x * blockDim.y + threadIdx.y;
  if (n >= N) return;
  int c = threadIdx.x * 4;

  int biasIndex = batch * C + c;
  int tensorIndex = batch * N * C + n * C + c;

  float val[4];
  float b[4];

  // Load from memory
  constexpr bool is_16bit = sizeof(T) == 2;
  if constexpr (is_16bit) {
    T inp[4];
    copyAs<uint2>(&inp[0], &input[tensorIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) val[i] = (float)inp[i];

    copyAs<uint2>(&inp[0], &bias[biasIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) b[i] = (float)inp[i];
  } else {
    copyAs<uint4>(&val[0], &input[tensorIndex]);
    copyAs<uint4>(&b[0], &bias[biasIndex]);
  }

  // Perform bias add and activation
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float x = val[i] + b[i];
    x = activate(x, act);
    val[i] = x;
  }

  // write to memory
  if constexpr (is_16bit) {
    T op[4];
#pragma unroll
    for (int i = 0; i < 4; i++) op[i] = (T)val[i];
    copyAs<uint2>(&output[tensorIndex], &op[0]);
  } else {
    copyAs<uint4>(&output[tensorIndex], &val[0]);
  }
}

// Input/output tensors are Batch * N * C
// bias tensor is N * C (i.e, different bias for each Batch dimension)
template <typename T>
void addBiasBatched(T* output, const T* input, const T* bias, int Batch, int N,
                    int C, ActivationFunction activation, cudaStream_t stream) {
  // process 4 elements per thread to achieve close to peak memory bandwidth
  if (C % 4 != 0) throw Exception("unsupported filter size");
  if (C > 4096) throw Exception("unsupported filter size");

  dim3 blockDim, gridDim;
  blockDim.x = C / 4;
  blockDim.y = std::min(std::max(512 / blockDim.x, 1u), (unsigned int)N);
  blockDim.z = 1;
  gridDim.x = DivUp(N, blockDim.y);
  gridDim.y = Batch;
  gridDim.z = 1;

  switch (activation) {
    case ACTIVATION_NONE:
      addBiasBatched_kernel<T, ACTIVATION_NONE>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      break;
    case ACTIVATION_SELU:
      addBiasBatched_kernel<T, ACTIVATION_SELU>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      break;
    case ACTIVATION_MISH:
      addBiasBatched_kernel<T, ACTIVATION_MISH>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      break;
    case ACTIVATION_RELU:
      addBiasBatched_kernel<T, ACTIVATION_RELU>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      break;
    case ACTIVATION_SWISH:
      addBiasBatched_kernel<T, ACTIVATION_SWISH>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      break;
    case ACTIVATION_RELU_2:  // square relu
      addBiasBatched_kernel<T, ACTIVATION_RELU_2>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C);
      break;
    default:
      throw Exception(
          "unsupported activation in addBiasBatched. Add in switch-case here");
  }

  ReportCUDAErrors(cudaGetLastError());
}

template <typename T, ActivationFunction act>
__global__ void addBiasBatched_kernel(T* output, const T* input, const T* bias,
                                      int N, int C, int Nstride) {
  int batch = blockIdx.y;
  int n = blockIdx.x * blockDim.y + threadIdx.y;
  if (n >= N) return;
  int c = threadIdx.x * 4;

  int biasIndex = batch * C + c;
  int tensorIndex = batch * Nstride * C + n * C + c;

  float val[4];
  float b[4];

  // Load from memory
  constexpr bool is_16bit = sizeof(T) == 2;
  if constexpr (is_16bit) {
    T inp[4];
    copyAs<uint2>(&inp[0], &input[tensorIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) val[i] = (float)inp[i];

    copyAs<uint2>(&inp[0], &bias[biasIndex]);
#pragma unroll
    for (int i = 0; i < 4; i++) b[i] = (float)inp[i];
  } else {
    copyAs<uint4>(&val[0], &input[tensorIndex]);
    copyAs<uint4>(&b[0], &bias[biasIndex]);
  }

  // Perform bias add and activation
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float x = val[i] + b[i];
    x = activate(x, act);
    val[i] = x;
  }

  // write to memory
  if constexpr (is_16bit) {
    T op[4];
#pragma unroll
    for (int i = 0; i < 4; i++) op[i] = (T)val[i];
    copyAs<uint2>(&output[tensorIndex], &op[0]);
  } else {
    copyAs<uint4>(&output[tensorIndex], &val[0]);
  }
}

// Input/output tensors are Batch * N * C
// bias tensor is N * C (i.e, different bias for each Batch dimension)
template <typename T>
void addBiasBatched(T* output, const T* input, const T* bias, int Batch, int N,
                    int C, int Nstride, ActivationFunction activation,
                    cudaStream_t stream) {
  // process 4 elements per thread to achieve close to peak memory bandwidth
  if (C % 4 != 0) throw Exception("unsupported filter size");
  if (C > 4096) throw Exception("unsupported filter size");

  dim3 blockDim, gridDim;
  blockDim.x = C / 4;
  blockDim.y = std::min(std::max(512 / blockDim.x, 1u), (unsigned int)N);
  blockDim.z = 1;
  gridDim.x = DivUp(N, blockDim.y);
  gridDim.y = Batch;
  gridDim.z = 1;

  switch (activation) {
    case ACTIVATION_NONE:
      addBiasBatched_kernel<T, ACTIVATION_NONE>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
                                             Nstride);
      break;
    case ACTIVATION_SELU:
      addBiasBatched_kernel<T, ACTIVATION_SELU>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
                                             Nstride);
      break;
    case ACTIVATION_MISH:
      addBiasBatched_kernel<T, ACTIVATION_MISH>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
                                             Nstride);
      break;
    case ACTIVATION_RELU:
      addBiasBatched_kernel<T, ACTIVATION_RELU>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
                                             Nstride);
      break;
    case ACTIVATION_SWISH:
      addBiasBatched_kernel<T, ACTIVATION_SWISH>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
                                             Nstride);
      break;
    case ACTIVATION_RELU_2:  // square relu
      addBiasBatched_kernel<T, ACTIVATION_RELU_2>
          <<<gridDim, blockDim, 0, stream>>>(output, input, bias, N, C,
                                             Nstride);
      break;
    default:
      throw Exception(
          "unsupported activation in addBiasBatched. Add in switch-case here");
  }

  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
__global__ void addBias_NCHW_kernel(T* c, T* a, T* b, int N, int C, int H,
                                    int W, ActivationFunction activation) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  int size = N * C * H * W;
  if (i < size) {
    float aVal = (float)a[i];

    // All this math can be optimized, but the kernel is memory bound anyway.
    int biasIndex = (i / (H * W)) % C;
    float bVal = (float)b[biasIndex];

    float cVal = aVal + bVal;

    cVal = activate(cVal, activation);

    c[i] = (T)cVal;
  }
}

// Add bias to convolution's output.
template <typename T>
void addBias_NCHW(T* c, T* a, T* b, int N, int C, int H, int W,
                  ActivationFunction activation, cudaStream_t stream) {
  int size = N * C * H * W;
  const int kBlockSize = 256;
  int blocks = DivUp(size, kBlockSize);

  addBias_NCHW_kernel<<<blocks, kBlockSize, 0, stream>>>(c, a, b, N, C, H, W,
                                                         activation);
  ReportCUDAErrors(cudaGetLastError());
}

template <typename dT, typename sT>
__device__ dT readNCHW(const sT* input_tensor, int n, int c, int h, int w,
                       int Nin, int Cin, int H, int W) {
  if (n >= Nin || c >= Cin) return static_cast<dT>(0.0f);

  int index;
  index = n;
  index *= Cin;
  index += c;
  index *= H;
  index += h;
  index *= W;
  index += w;

  return (dT)(input_tensor[index]);
}

template <typename dT, typename sT>
__global__ void NCHWtoNHWC_kernel(dT* output_tensor, const sT* input_tensor,
                                  int Nin, int Cin, int Nout, int Cout, int H,
                                  int W) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;

  if (tid >= Nout * Cout * H * W) return;

  int index = tid;

  int c = (index % Cout);
  index /= Cout;
  int w = index % W;
  index /= W;
  int h = index % H;
  index /= H;
  int n = index;

  output_tensor[tid] =
      readNCHW<dT, sT>(input_tensor, n, c, h, w, Nin, Cin, H, W);
}

template <typename DstType, typename SrcType>
void convertNCHWtoNHWC(DstType* output_tensor, const SrcType* input_tensor,
                       int Nin, int Cin, int Nout, int Cout, int H, int W,
                       cudaStream_t stream) {
  size_t numElements = Nout * Cout * H * W;
  const int blockSize = 256;
  int blocks = DivUp(numElements, blockSize);
  NCHWtoNHWC_kernel<<<blocks, blockSize, 0, stream>>>(
      output_tensor, input_tensor, Nin, Cin, Nout, Cout, H, W);
}

template <typename DstType, typename SrcType>
__global__ void copyTypeConverted_kernel(DstType* op, SrcType* ip, int N) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;

  if (tid >= N) return;

  DstType el = (DstType)ip[tid];
  op[tid] = el;
}

template <typename DstType, typename SrcType>
void copyTypeConverted(DstType* op, SrcType* ip, int N, cudaStream_t stream) {
  const int kBlockSize = 256;
  int blocks = DivUp(N, kBlockSize);
  copyTypeConverted_kernel<<<blocks, kBlockSize, 0, stream>>>(op, ip, N);
}

template <typename T>
__global__ void batchNorm_kernel(T* output, const T* input, const T* skipInput,
                                 int N, int C, int H, int W, const float* means,
                                 const float* varMultipliers,
                                 ActivationFunction activation) {
  int index = threadIdx.x + blockDim.x * blockIdx.x;

  int wIndex = 0;
  if (sizeof(T) == sizeof(float))
    wIndex = (index / (H * W)) % C;  // NCHW for fp32.
  else
    wIndex = index % C;  // NHWC for fp16.

  float el = input[index];
  float mean = means[wIndex];
  float varMulti = varMultipliers[wIndex];

  el -= mean;
  el *= varMulti;

  if (skipInput) el += (float)skipInput[index];

  el = activate(el, activation);

  output[index] = (T)el;
}

// Every thread processes single element.
template <typename T>
void batchNorm(T* output, const T* input, const T* skipInput, int N, int C,
               int H, int W, float* means, float* var_multipliers,
               ActivationFunction activation, cudaStream_t stream) {
  const int total_elements = N * C * H * W;
  const int kBlockSize = 256;
  int blocks = DivUp(total_elements, kBlockSize);

  batchNorm_kernel<<<blocks, kBlockSize, 0, stream>>>(
      output, input, skipInput, N, C, H, W, means, var_multipliers, activation);

  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
__global__ void expandPlanes_kernel_NHWC(T* output, const uint64_t* masks,
                                         const T* values, int n) {
  const int index = threadIdx.x + blockDim.x * blockIdx.x;
  if (index >= n * 8 * 8) return;

  const int planeIndex = index % kInputPlanes;
  const int boardIndex = index / (kInputPlanes * 8 * 8);
  const int sqIndex = (index / kInputPlanes) & 0x3F;

  uint64_t mask = masks[boardIndex * kInputPlanes + planeIndex];

  T op = static_cast<T>(0.0f);
  bool set = !!(mask & (1ull << sqIndex));
  if (set) {
    op = values[boardIndex * kInputPlanes + planeIndex];
  }
  output[index] = op;
}

template <typename T>
void expandPlanes_NHWC(T* output, const uint64_t* masks, const T* values, int n,
                       cudaStream_t stream) {
  int threads = n * 8 * 8;  // Each thread writes a single element.
  const int kBlockSize = 256;
  int blocks = DivUp(threads, kBlockSize);
  expandPlanes_kernel_NHWC<<<blocks, kBlockSize, 0, stream>>>(output, masks,
                                                              values, n);
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
__global__ void expandPlanes_kernel_NCHW(T* output, const uint64_t* masks,
                                         const T* values, unsigned n) {
  unsigned index = threadIdx.x + blockDim.x * blockIdx.x;

  index *= 2;
  unsigned planeIndex = index >> 6;

  if (planeIndex >= n) return;

  uint64_t mask = masks[planeIndex];

  int sqIndex = index & 0x3F;
  T op[2] = {static_cast<T>(0.0f), static_cast<T>(0.0f)};

  bool set = !!(mask & (1ull << sqIndex));
  if (set) {
    op[0] = values[planeIndex];
  }
  sqIndex++;
  set = !!(mask & (1ull << sqIndex));
  if (set) {
    op[1] = values[planeIndex];
  }
  output[index + 0] = op[0];
  output[index + 1] = op[1];
}

template <typename T>
void expandPlanes_NCHW(T* output, const uint64_t* masks, const T* values,
                            int n, cudaStream_t stream) {
  unsigned threads = n * 8 * 8 / 2;  // each thread writes two elements.
  const int blockSize = 256;
  unsigned blocks = DivUp(threads, blockSize);
  expandPlanes_kernel_NCHW<<<blocks, blockSize, 0, stream>>>(output, masks,
                                                             values, n);
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
__global__ void globalScale_kernel(T* output, const T* input,
                                   const T* scaleBias, const T* prevLayerBias,
                                   int inputSize, int C,
                                   ActivationFunction activation) {
  const int kPlaneSize = 64;

  int tid = blockIdx.x * blockDim.x + threadIdx.x;

  if (tid > inputSize) return;

  int nc = tid / kPlaneSize;
  int n = nc / C;
  int c = nc % C;

  float val1 = input[tid];   // Output of residual block to be scaled.
  float val2 = output[tid];  // Skip connection to be added directly.

  if (prevLayerBias) {
    val1 += (float)(prevLayerBias[c]);
  }

  int startIdx = n * 2 * C;  // Scale and bias interleaved.

  float s = scaleBias[startIdx + c];
  s = 1.0f / (1.0f + exp(-s));  // Sigmoid on scale.

  float b = scaleBias[startIdx + c + C];

  float op = val1 * s + val2 + b;
  op = activate(op, activation);
  output[tid] = (T)op;
}

__global__ void globalScale_kernel_fp16_nhwc(half* output, const half* input,
                                             const half* scaleBias,
                                             const half* prevLayerBias,
                                             int inputSize, int C, int HWC,
                                             ActivationFunction activation) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;

  if (tid > inputSize) return;

  int c = tid % C;
  int n = tid / (HWC);

  float val1 = (float)input[tid];   // Output of residual block to be scaled.
  float val2 = (float)output[tid];  // Skip connection to be added directly.
  if (prevLayerBias) {
    val1 += (float)prevLayerBias[c];
  }

  int startIdx = n * 2 * C;  // Scale and bias interleaved.

  float s = scaleBias[startIdx + c];
  s = 1.0f / (1.0f + exp(-s));  // Sigmoid on scale.

  float b = scaleBias[startIdx + c + C];

  float op = val1 * s + val2 + b;
  op = activate(op, activation);

  output[tid] = (half)op;
}

// N blocks.
// C threads per block.
// 'HWC' input data processed by thread block.
// Each thread writes a single output.
__global__ void globalAvgPool_kernel_NHWC_fp16(half* output, const half* input,
                                               const half* prevLayerBias,
                                               int inputSize, int outputSize) {
  const int elementsPerThread = 64;  // 8x8 board.

  int blockStart = blockIdx.x * blockDim.x;

  float S = 0;

#pragma unroll
  for (int i = 0; i < elementsPerThread; i++) {
    int localIndex = i * blockDim.x + threadIdx.x;
    int inputIndex = blockStart * elementsPerThread + localIndex;
    if (inputIndex < inputSize) S += (float)(input[inputIndex]);
  }

  float avg = S / elementsPerThread;

  // Add bias from previous layer.
  if (prevLayerBias) avg += (float)(prevLayerBias[threadIdx.x]);

  int opIndex = blockStart + threadIdx.x;
  if (opIndex < outputSize) output[opIndex] = (half)avg;
}

// Each thread reads 2 inputs (8x8/32), and each warp writes a single output.
template <typename T>
__global__ void globalAvgPool_kernel(T* output, const T* input,
                                     const T* prevLayerBias, int inputSize,
                                     int outputSize, int C) {
  const int elementsPerWarp = 64;
  const int elementsPerThread = 2;

  int tid = blockIdx.x * blockDim.x + threadIdx.x;

  int laneId = threadIdx.x & 0x1F;
  int laneStartIndex = (tid - laneId) * elementsPerThread;

  // Compute per-thread sum for elementsPerThread elements.
  float S = 0;

#pragma unroll
  for (int i = 0; i < elementsPerWarp; i += 32) {
    int index = laneStartIndex + laneId + i;
    if (index < inputSize) S += (float)(input[index]);
  }

// Compute warp wide sum (for entire plane - elementsPerWarp elements).
// offsets stay < 32 so each 32-lane subgroup reduces its own plane; only lane 0
// of the subgroup (laneId==0) reads the result, so the down-shuffle's upper-half
// reads are discarded and a 64-lane wavefront yields two correct plane sums.
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    S += __shfl_down_sync(LC0_FULL_WARP_MASK, S, offset);
  }

  float avg = S / elementsPerWarp;
  int opIndex = tid >> 5;

  // First thread in warp has the sum, write it in output.
  if (laneId == 0) {
    if (opIndex < outputSize) {
      if (prevLayerBias) avg += (float)prevLayerBias[opIndex % C];
      output[opIndex] = (T)avg;
    }
  }
}

template <typename T>
void globalAvgPool(int N, int C, T* output, const T* input,
                   const T* prevLayerBias, bool nhwc, cudaStream_t stream) {
  const int kPlaneSize = 64;
  if (nhwc) {
    assert((std::is_same<half, T>::value));
    // For NHWC fp16, simply launch N blocks, each with C threads.
    globalAvgPool_kernel_NHWC_fp16<<<N, C, 0, stream>>>(
        (half*)output, (half*)input, (half*)prevLayerBias, N * C * kPlaneSize,
        N * C);
  } else {
    // For NCHW layout (used with fp32),
    // each warp processes a full plane (64 elements), and writes a single
    // average N*C warps are launched.

    const int kTotalWarps = N * C;
    const int kWarpsPerBlock = 8;
    const int kBlockSize = kWarpsPerBlock * 32;

    int blocks = DivUp(kTotalWarps, kWarpsPerBlock);
    globalAvgPool_kernel<<<blocks, kBlockSize, 0, stream>>>(
        output, input, prevLayerBias, N * C * kPlaneSize, N * C, C);
  }
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
void globalScale(int N, int C, T* output, const T* input, const T* scaleBias,
                 const T* prevLayerBias, bool nhwc,
                 ActivationFunction activation, cudaStream_t stream) {
  // Each thread writes one output.
  const int kBlockSize = 256;
  const int kBlocks = DivUp(N * 8 * 8 * C, kBlockSize);

  if (nhwc) {
    assert((std::is_same<half, T>::value));
    globalScale_kernel_fp16_nhwc<<<kBlocks, kBlockSize, 0, stream>>>(
        (half*)output, (half*)input, (half*)scaleBias, (half*)prevLayerBias,
        N * C * 8 * 8, C, 8 * 8 * C, activation);
  } else {
    globalScale_kernel<<<kBlocks, kBlockSize, 0, stream>>>(
        output, input, scaleBias, prevLayerBias, N * C * 8 * 8, C, activation);
  }
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
__global__ void policyMap_kernel(T* output, const T* input,
                                 const short* indices, int N, int inputSize,
                                 int usedSize, int outputSize) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;

  int n = tid / usedSize;
  int i = tid % usedSize;

  if (n >= N) return;

  int j = indices[i];

  if (j >= 0) {
    output[n * outputSize + j] = input[n * inputSize + i];
  }
}

template <typename T>
void PolicyMap(int N, T* output, const T* input, const short* indices,
               int inputSize, int usedSize, int outputSize,
               cudaStream_t stream) {
  // Each thread processes one input element
  // Only some of the threads (with valid mapping) write output
  const int kBlockSize = 256;
  const int kBlocks = DivUp(N * usedSize, kBlockSize);

  policyMap_kernel<T><<<kBlocks, kBlockSize, 0, stream>>>(
      (T*)output, (T*)input, (short*)indices, N, inputSize, usedSize,
      outputSize);
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T = float, bool use_se, ActivationFunction activation,
          bool use_bias, bool use_skip>
void OutputInputTransform(int N, int C, int se_K, T* output, const T* input,
                          const T* skip, const T* bias, const T* w1,
                          const T* b1, const T* w2, const T* b2,
                          cudaStream_t stream) {
  // Each thread processes entire chess board
  if (use_se == false) {
    dim3 grid_dim(DivUp(C, kOpInpTransformBlockSize), N, 1);
    OutputTransform_relu_InputTransform_kernel<float, activation, use_bias,
                                               use_skip>
        <<<grid_dim, kOpInpTransformBlockSize, 0, stream>>>(N, C, output, input,
                                                            (float*)skip, bias);
  } else if (C > kMaxResBlockFusingChannels) {
    throw Exception(
        "res block fusing opt not supported for the given data type and no "
        "of filters\n");
  } else {
    OutputTransform_SE_relu_InputTransform_kernel<float, activation, use_bias,
                                                  use_skip>
        <<<N, C, 0, stream>>>(N, C, se_K, output, input, (float*)skip, bias, w1,
                              b1, w2, b2);
  }

  ReportCUDAErrors(cudaGetLastError());
}

__device__ __forceinline__ float clamp(float val, float low, float high) {
  if (__builtin_expect(isnan(val), 0)) return val;
  return fminf(fmaxf(val, low), high);
}

namespace {
constexpr float kTwiceHalfMax = 131008.0f;  // Twice the max finite fp16 value.
}  // namespace

// softmax along C dimension which is assumed to be 64
// each thread processes two elements. Each warp computes a sum (over 64
// elements)
template <typename T>
__global__ void softmax_opt_64_kernel(T* output, const T* input,
                                      const T* input2, int N) {
  int index = blockDim.x * blockIdx.x + threadIdx.x;
  if (index >= N) return;

  float x[4];
  float ex[2];

  // Load from memory
  constexpr bool is_16bit = sizeof(T) == 2;
  if constexpr (is_16bit) {
    T inp[2];
    copyAs<int>(&inp[0], &input[index * 2]);
    x[0] = (float)inp[0];
    x[1] = (float)inp[1];
    if (input2 != nullptr) {
      copyAs<int>(&inp[0], &input2[index * 2]);
      x[2] = (float)inp[0];
      x[3] = (float)inp[1];
    }
  } else {
    copyAs<uint2>(&x[0], &input[index * 2]);
    if (input2 != nullptr) {
      copyAs<uint2>(&x[2], &input2[index * 2]);
    }
  }

  if (input2 != nullptr) {
    x[0] += x[2];
    x[1] += x[3];
  }
  if constexpr (std::is_same<half, T>::value) {
    // Guard against Inf from fp16 overflow.
    x[0] = clamp(x[0], -kTwiceHalfMax, kTwiceHalfMax);
    x[1] = clamp(x[1], -kTwiceHalfMax, kTwiceHalfMax);
  }
  float threadMax = fmaxf(x[0], x[1]);
  float maxval = warpMax(threadMax);

  ex[0] = __expf(x[0] - maxval);
  ex[1] = __expf(x[1] - maxval);

  float threadSum = ex[0] + ex[1];
  float Sum = warpReduce(threadSum);

  const float inv_sum = __frcp_rn(Sum);
  ex[0] = ex[0] * inv_sum;
  ex[1] = ex[1] * inv_sum;

  // Store to memory
  if constexpr (is_16bit) {
    T op[2];
    op[0] = (T)ex[0];
    op[1] = (T)ex[1];
    copyAs<int>(&output[index * 2], &op[0]);
  } else {
    copyAs<uint2>(&output[index * 2], &ex[0]);
  }
}

// N * C Tensors
// performs softmax along the C dimension
// Each thread processes one element
// Sums are computed in shared memory
// C threads per block, N blocks
template <typename T>
__global__ void softmax_kernel(T* output, const T* input, const T* input2) {
  int n = blockIdx.x;
  int c = threadIdx.x;
  int C = blockDim.x;
  int index = n * C + c;

  // softmax = tf.exp(logits) / tf.reduce_sum(tf.exp(logits), axis)

  float x = (float)input[index];
  if (input2 != nullptr) x += (float)input2[index];
  if (std::is_same<half, T>::value) {
    // Guard against Inf from fp16 overflow.
    x = clamp(x, -kTwiceHalfMax, kTwiceHalfMax);
  }

  __shared__ float sum, maxval;
  if (c == 0) {
    sum = 0;
    maxval = x;
  }

  lc0SyncThreads();

  // Get max across warp first, and then update across C dimension
  float warpmax = warpMax(x);
  if ((c & 0x1F) == 0) atomicMaxFloat(&maxval, warpmax);

  lc0SyncThreads();

  float ex = exp(x - maxval);

  // compute warp wide sums first
  float val = warpReduce(ex);

  // update shared memory sum across C dimension
  if ((c & 0x1F) == 0) atomicAdd(&sum, val);

  lc0SyncThreads();

  float op = ex / sum;

  output[index] = (T)op;
}

template <typename T>
void Softmax(int N, int C, T* output, const T* input, const T* input2,
             cudaStream_t stream) {
  if (C == 64) {
    int size = N * 32;  // Total no of threads needed
    const int kBlockSize = 128;  // Four independent softmax rows per block.
    int blocks = DivUp(size, kBlockSize);
    softmax_opt_64_kernel<T>
        <<<blocks, kBlockSize, 0, stream>>>(output, input, input2, size);
  } else {
    softmax_kernel<T><<<N, C, 0, stream>>>(output, input, input2);
  }

  ReportCUDAErrors(cudaGetLastError());
}

// Block-wide reduction of a (sum, sum-of-squares) pair for layer_norm_kernel.
// Replaces two calls to the old shared_sum_for_layer_norm() (mean pass +
// variance pass = 4 barriers); this does both values in ONE butterfly plus a
// single barrier. The y-dimension fold is done locally by every thread
// (blockDim.y <= 16) instead of a write-then-reduce round, removing the
// second barrier entirely.
__device__ __forceinline__ void shared_sumsq_for_layer_norm(float x, float x2,
                                                            float* sum_out,
                                                            float* sumsq_out) {
  // Warp-wide butterfly for both values; interleaving the two chains hides
  // shuffle latency. Full butterfly leaves identical sums in all lanes.
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    x += warpShflXor(x, mask);
    x2 += warpShflXor(x2, mask);
  }
  if (blockDim.y == 1) {
    *sum_out = x;
    *sumsq_out = x2;
    return;
  }

  // Max product of the two dimensions for the below arrays is 16 (512/32),
  // but we make each dimension 16 for simplicity.
  __shared__ float sum[16][16];
  __shared__ float sumsq[16][16];

  if (threadIdx.x == 0) {
    sum[threadIdx.z][threadIdx.y] = x;
    sumsq[threadIdx.z][threadIdx.y] = x2;
  }
  lc0SyncThreads();

  // Every thread folds the y partial sums locally — no second barrier needed.
  float s = 0, s2 = 0;
  for (int j = 0; j < blockDim.y; j++) {
    s += sum[threadIdx.z][j];
    s2 += sumsq[threadIdx.z][j];
  }
  *sum_out = s;
  *sumsq_out = s2;
}

// Each thread processes 4 elements
// 1. Perform Bias add, and skip add
// 2. Perform layer norm (normalize across C dimension)
template <typename T>
__global__ void layer_norm_kernel(int N, int C, T* output, const T* input,
                                  const T* bias, const T* skip, const T* gammas,
                                  const T* betas, float ep, float alpha,
                                  ActivationFunction act) {
  int n = blockIdx.x * blockDim.z + threadIdx.z;
  int c = (threadIdx.y * 32 + threadIdx.x) * 16;
  // An out-of-range row (n >= N) must NOT early-return:
  // shared_sumsq_for_layer_norm calls lc0SyncThreads(), and on a 64-lane
  // wavefront two threadIdx.z rows share one wavefront, so returning the
  // padding row while its partner survives is a partial-wavefront barrier ->
  // GPU fault on AMD (it is benign on NVIDIA only because whole 32-lane warps
  // exit). Instead fold it into oobThread so the padding row skips every
  // load/store (each guarded by !oobThread) yet still reaches both barriers.
  // Padding rows own their own sum[threadIdx.z] slot, so valid rows are never
  // corrupted. Arch-unified: identical results on NVIDIA.
  bool oobThread = (c >= C) || (n >= N);
  if (n >= N) n = N - 1;  // keep index arithmetic in-bounds; loads are guarded

  int biasIndex = c;
  int tensorIndex = n * C + c;

  float val[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  float oth[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  constexpr bool is_16bit = sizeof(T) == 2;
  if (!oobThread) {
    // Load from memory (16 elements a time)
    if constexpr (is_16bit) {
      T inp[8];
      copyAs<uint4>(&inp[0], &input[tensorIndex]);
      for (int i = 0; i < 8; i++) val[i] = (float)inp[i];
      copyAs<uint4>(&inp[0], &input[tensorIndex + 8]);
      for (int i = 0; i < 8; i++) val[i + 8] = (float)inp[i];
      copyAs<uint4>(&inp[0], &bias[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<uint4>(&inp[0], &bias[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
      for (int i = 0; i < 16; i++) val[i] += oth[i];
    } else {
      copyAs<uint4>(&val[0], &input[tensorIndex]);
      copyAs<uint4>(&val[4], &input[tensorIndex + 4]);
      copyAs<uint4>(&val[8], &input[tensorIndex + 8]);
      copyAs<uint4>(&val[12], &input[tensorIndex + 12]);
      copyAs<uint4>(&oth[0], &bias[biasIndex]);
      copyAs<uint4>(&oth[4], &bias[biasIndex + 4]);
      copyAs<uint4>(&oth[8], &bias[biasIndex + 8]);
      copyAs<uint4>(&oth[12], &bias[biasIndex + 12]);
      for (int i = 0; i < 16; i++) val[i] += oth[i];
    }
  }

  if (!oobThread) {
    if (skip != nullptr) {
      // Load from memory (16 elements a time)
      if constexpr (is_16bit) {
        T inp[8];
        copyAs<uint4>(&inp[0], &skip[tensorIndex]);
        for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
        copyAs<uint4>(&inp[0], &skip[tensorIndex + 8]);
        for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
      } else {
        copyAs<uint4>(&oth[0], &skip[tensorIndex]);
        copyAs<uint4>(&oth[4], &skip[tensorIndex + 4]);
        copyAs<uint4>(&oth[8], &skip[tensorIndex + 8]);
        copyAs<uint4>(&oth[12], &skip[tensorIndex + 12]);
      }
    }
  }

  // 1+2. Compute mean and variance in a single pass (sum + sum of squares),
  // using one block-wide reduction instead of two.
  float s = 0, s2 = 0;
  if (!oobThread) {
    if (skip != nullptr) {
      for (int i = 0; i < 16; i++) {
        val[i] = activate(val[i], act) * alpha + oth[i];
        s += val[i];
        s2 += val[i] * val[i];
      }
    } else {
      for (int i = 0; i < 16; i++) {
        val[i] = activate(val[i], act) * alpha;
        s += val[i];
        s2 += val[i] * val[i];
      }
    }
  }

  float rowSum, rowSqSum;
  shared_sumsq_for_layer_norm(s, s2, &rowSum, &rowSqSum);
  float mean = rowSum / C;
  // E[x^2] - mean^2 with fp32 accumulation: the cancellation error is a few
  // ulps of mean^2, far below half-precision output resolution for LN inputs
  // of this magnitude. Clamp guards against negative rounding artifacts.
  float var = fmaxf(rowSqSum / C - mean * mean, 0.0f);

  if (!oobThread) {
    // Load from memory (16 elements a time)
    if constexpr (is_16bit) {
      T inp[8];
      copyAs<uint4>(&inp[0], &gammas[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<uint4>(&inp[0], &gammas[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
    } else {
      copyAs<uint4>(&oth[0], &gammas[biasIndex]);
      copyAs<uint4>(&oth[4], &gammas[biasIndex + 4]);
      copyAs<uint4>(&oth[8], &gammas[biasIndex + 8]);
      copyAs<uint4>(&oth[12], &gammas[biasIndex + 12]);
    }
  }

  // 3. Normalize
  const float inv_std = rsqrtf(var + ep);
#pragma unroll
  for (int i = 0; i < 16; i++) {
    val[i] = (val[i] - mean) * inv_std * oth[i];
  }

  if (!oobThread) {
    // Load from memory (16 elements a time)
    if constexpr (is_16bit) {
      T inp[8];
      copyAs<uint4>(&inp[0], &betas[biasIndex]);
      for (int i = 0; i < 8; i++) oth[i] = (float)inp[i];
      copyAs<uint4>(&inp[0], &betas[biasIndex + 8]);
      for (int i = 0; i < 8; i++) oth[i + 8] = (float)inp[i];
    } else {
      copyAs<uint4>(&oth[0], &betas[biasIndex]);
      copyAs<uint4>(&oth[4], &betas[biasIndex + 4]);
      copyAs<uint4>(&oth[8], &betas[biasIndex + 8]);
      copyAs<uint4>(&oth[12], &betas[biasIndex + 12]);
    }
  }

  for (int i = 0; i < 16; i++) {
    val[i] += oth[i];
  }

  if (!oobThread) {
    // Write to memory
    if constexpr (is_16bit) {
      T op[8];
      for (int i = 0; i < 8; i++) op[i] = (T)val[i];
      copyAs<uint4>(&output[tensorIndex], &op[0]);
      for (int i = 0; i < 8; i++) op[i] = (T)val[i + 8];
      copyAs<uint4>(&output[tensorIndex + 8], &op[0]);
    } else {
      copyAs<uint4>(&output[tensorIndex], &val[0]);
      copyAs<uint4>(&output[tensorIndex + 4], &val[4]);
      copyAs<uint4>(&output[tensorIndex + 8], &val[8]);
      copyAs<uint4>(&output[tensorIndex + 12], &val[12]);
    }
  }
}

// add (optional) skip connection to input, and then perform Layer normalization
// normalization is done across C dimension (i.e, sums and std deviations taken
// over elements in C dim)
template <typename T>
void LayerNorm(int N, int C, T* output, const T* input, const T* bias,
               const T* skip, const T* gammas, const T* betas, float ep,
               float alpha, ActivationFunction act, cudaStream_t stream) {
  // process 4 elements per thread to achieve close to peak memory bandwidth
  if (C % 16 != 0) throw Exception("unsupported filter size");
  if (C > 16384) throw Exception("unsupported filter size");

  dim3 blockDim, gridDim;
  blockDim.x = 32;
  blockDim.y = DivUp(C / 16, 32);
  blockDim.z =
      std::min(std::max(512 / (blockDim.x * blockDim.y), 1u), (unsigned int)N);
  gridDim.x = DivUp(N, blockDim.z);
  gridDim.y = 1;
  gridDim.z = 1;

  layer_norm_kernel<T><<<gridDim, blockDim, 0, stream>>>(
      N, C, output, input, bias, skip, gammas, betas, ep, alpha, act);

  ReportCUDAErrors(cudaGetLastError());
}

// Compute promotion logits in a single kernel
// keys matrix is of N * 64 * C (but we use only last 8 from the 'rows'
// dimension, so N * 8 * C)
// ppo matrix is 4 * C (weights for dense layer / matrix multiplication)
// policy_attn_logits matrix is N * 64 * 64, but we use only 8x8 part of it
// from each batch dimension (so, N * 8 * 8)
// output matrix (promotion logits) is of N * 8 * 24 size
template <typename T>
__global__ void promotion_logits_kernel(int C, T* output, const T* keys,
                                        const T* ppo,
                                        const T* policy_attn_logits) {
  constexpr int output_stride = 64 * 64 + 8 * 24;
  int n = blockIdx.x;   // [0..N)
  int y = threadIdx.y;  // [0..8)
  int x = threadIdx.x;  // [0..24)     // Can split into 8 * 3

  int threadInGroup = threadIdx.y * 24 + threadIdx.x;

  // Phase 1: cooperatively compute the 4x8 promotion-offset matrix. The 192
  // threads form 32 groups of 6 workers, one group per output dot product.
  const T* keys_start =
      keys + n * 64 * C + C * 56;  // we are interested only in last 8 out of 64
                                   // 'rows' of keys matrix
  constexpr int kPromotionOffsets = 4 * 8;
  constexpr int kWorkersPerOffset = 6;
  __shared__ float promotion_partials[kPromotionOffsets][kWorkersPerOffset];

  const int offset = threadInGroup / kWorkersPerOffset;
  const int worker = threadInGroup % kWorkersPerOffset;
  const int ppo_row = offset % 4;
  const int keys_row = offset / 4;

  float partial = 0;
  for (int i = worker; i < C; i += kWorkersPerOffset) {
    const float a = (float)keys_start[keys_row * C + i];
    const float b = (float)ppo[ppo_row * C + i];
    partial += a * b;
  }
  // This layout makes the 192 worker writes contiguous in linear thread order.
  promotion_partials[offset][worker] = partial;

  lc0SyncThreads();

  // Add the knight offset while consuming the promotion offsets, avoiding a
  // separate shared-memory update phase and block-wide synchronization.
  // Then add the 8x8 chunk of policy_attn_logits to the resulting offsets.
  //          the output is 3x8x8 (written as 8 * 24)
  // All threads are active in this phase and they compute one element each
  int w = x / 3;
  int c = x % 3;

  // n_promo_logits = matmul_qk[:, -16:-8, -8:]  # default traversals from rank
  // 7 to rank 8
  float n_promo_logit =
      (float)policy_attn_logits[n * output_stride + (48 + y) * 64 + (56 + w)];
  const int promotion_offset = w * 4 + c;
  const int knight_offset = w * 4 + 3;
  float promotion_sum = 0;
  float knight_sum = 0;
#pragma unroll
  for (int i = 0; i < kWorkersPerOffset; i++) {
    promotion_sum += promotion_partials[promotion_offset][i];
    knight_sum += promotion_partials[knight_offset][i];
  }
  float promo_offset = promotion_sum + knight_sum;

  float op = n_promo_logit + promo_offset;

  output[n * output_stride + threadInGroup] = (T)op;
}

template <typename T>
void ComputePromotionLogits(int N, int C, T* output, const T* keys,
                            const T* ppo, const T* policy_attn_logits,
                            cudaStream_t stream) {
  // N blocks
  // 8 * 24 threads
  // Each thread computes a single output element
  dim3 blockDim(24, 8, 1);
  promotion_logits_kernel<T>
      <<<N, blockDim, 0, stream>>>(C, output, keys, ppo, policy_attn_logits);
}

template <typename T>
__global__ void preprocess_for_attention_body_kernel(
    T* output, const T* input, const T* encoding, int input_size,
    int encoding_size, bool is_pe_dense_embedding) {
  int n = blockIdx.x;
  int hw = blockIdx.y;
  int c = threadIdx.x;

  T op;
  if (c >= input_size) {
    // concatenate from position encoding array
    if (is_pe_dense_embedding) {
      op = (T)(encoding[n * 64 * encoding_size + hw * encoding_size +
                        (c - input_size)]);
    } else {
      op = (T)(encoding[64 * hw + (c - input_size)]);
    }
  } else {
    op = input[n * input_size * 64 + c * 64 + hw];  // nchw
  }

  int outputC = input_size + encoding_size;

  // convert to nhwc
  output[n * 64 * outputC + hw * outputC + c] = op;
}

__global__ void preprocess_for_attention_body_fp16x8_kernel(
    half* output, const half* input, const half* encoding, int input_size,
    int encoding_size) {
  constexpr int kContextSize = 64;
  constexpr int kElementsPerThread = 8;

  const int n = blockIdx.x;
  const int hw = blockIdx.y;
  const int c = threadIdx.x * kElementsPerThread;
  const int output_size = input_size + encoding_size;
  const int output_index =
      n * kContextSize * output_size + hw * output_size + c;

  half values[kElementsPerThread];
  if (c < input_size) {
    const int input_base =
        n * input_size * kContextSize + c * kContextSize + hw;
#pragma unroll
    for (int i = 0; i < kElementsPerThread; i++) {
      values[i] = input[input_base + i * kContextSize];
    }
  } else {
    const int encoding_index = n * kContextSize * encoding_size +
                               hw * encoding_size + c - input_size;
    copyAs<uint4>(&values[0], &encoding[encoding_index]);
  }

  copyAs<uint4>(&output[output_index], &values[0]);
}

template <typename T>
void inputPreprocessForAttentionBody(T* output, const T* input,
                                     const T* encoding, int N, int input_size,
                                     int encoding_size,
                                     bool is_pe_dense_embedding,
                                     cudaStream_t stream) {
  // N * 64 blocks
  // (kInputPlanes + kNumPosEncodingChannels) threads
  // Each thread computes a single output element
  dim3 gridSize = dim3(N, 64);
  int blockSize = input_size + encoding_size;
  if constexpr (std::is_same<half, T>::value) {
    constexpr int kElementsPerThread = 8;
    // Keep every vector wholly within either the input or encoding region.
    const bool use_vector_dense =
        is_pe_dense_embedding && input_size > 0 && encoding_size > 0 &&
        input_size % kElementsPerThread == 0 &&
        encoding_size % kElementsPerThread == 0 &&
        blockSize % kElementsPerThread == 0;
    if (use_vector_dense) {
      preprocess_for_attention_body_fp16x8_kernel
          <<<gridSize, blockSize / kElementsPerThread, 0, stream>>>(
              output, input, encoding, input_size, encoding_size);
      return;
    }
  }

  preprocess_for_attention_body_kernel<T><<<gridSize, blockSize, 0, stream>>>(
      output, input, encoding, input_size, encoding_size,
      is_pe_dense_embedding);
}

// Each thread processes 16 bytes. area is the size of mult and add, [HW, C].
template <typename T>
__global__ void input_gating_kernel(T* output, const T* input, const T* mult,
                                    const T* add, int size, int area) {
  constexpr int kCount = 16 / sizeof(T);
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * kCount;
  if (idx >= size) return;
  T x[kCount], m[kCount], a[kCount];
  copyAs<uint4>(x, input + idx);
  copyAs<uint4>(m, mult + idx % area);
  copyAs<uint4>(a, add + idx % area);
#pragma unroll
  for (int i = 0; i < kCount; ++i) {
    x[i] = (T)((float)x[i] * (float)m[i] + (float)a[i]);
  }
  copyAs<uint4>(output + idx, x);
}

template <typename T>
void applyInputGating(T* output, const T* input, const T* mult, const T* add,
                      int N, int HW, int C, cudaStream_t stream) {
  const int size = N * HW * C;
  const int kBlockSize = 256;
  input_gating_kernel<T>
      <<<DivUp(size * sizeof(T), 16 * kBlockSize), kBlockSize, 0, stream>>>(
          output, input, mult, add, size, HW * C);

  ReportCUDAErrors(cudaGetLastError());
}

// output = (input + bias) * sigmoid(gate): the gated FFN (ACTIVATION_GLU).
// input, gate and output are [N, C]; bias is [C].
template <typename T>
__global__ void addBiasSwiGLU_kernel(T* output, const T* input, const T* bias,
                                     const T* gate, int size, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const float x = (float)input[i] + (float)bias[i % C];
  const float g = (float)gate[i];
  output[i] = (T)(x / (1.0f + __expf(-g)));
}

template <typename T>
void addBiasSwiGLU(T* output, const T* input, const T* bias, const T* gate,
                   int N, int C, cudaStream_t stream) {
  const int size = N * C;
  const int kBlockSize = 256;
  addBiasSwiGLU_kernel<T><<<DivUp(size, kBlockSize), kBlockSize, 0, stream>>>(
      output, input, bias, gate, size, C);
  ReportCUDAErrors(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Attack graph and static pair stream (NETWORK_ATTENTIONBODY_V2).
//
// The attack graph E [kAttackGraphChannels, 64, 64] holds binary channels over
// square pairs (i, j), computed from the piece planes of the position and of
// the position before it. It is stored as one uint64 per (position, i, j):
// bit c < 17 is base channel c at (i, j), bit 17 + c is base channel c at
// (j, i) (the "_T" channels). The base channels, in the order of
// NetworkFormat.attention_body.edge_channel: attacks_stm, attacks_opp,
// defends_stm, defends_opp, xray_stm, xray_opp, pinray_stm, pinray_opp,
// kingring1_opp, kingring1_own, kingring2_opp, kingring2_own, blockescape,
// gained_stm, gained_opp, lost_stm, lost_opp.

namespace {
__device__ __forceinline__ uint64_t SquareBit(int r, int c) {
  return (r >= 0 && r < 8 && c >= 0 && c < 8) ? (1ull << (8 * r + c)) : 0ull;
}

__device__ uint64_t KnightAttacks(int s) {
  const int r = s >> 3, c = s & 7;
  return SquareBit(r + 1, c + 2) | SquareBit(r + 2, c + 1) |
         SquareBit(r - 1, c + 2) | SquareBit(r - 2, c + 1) |
         SquareBit(r + 1, c - 2) | SquareBit(r + 2, c - 1) |
         SquareBit(r - 1, c - 2) | SquareBit(r - 2, c - 1);
}

__device__ uint64_t KingAttacks(int s) {
  const int r = s >> 3, c = s & 7;
  return SquareBit(r + 1, c) | SquareBit(r - 1, c) | SquareBit(r, c + 1) |
         SquareBit(r, c - 1) | SquareBit(r + 1, c + 1) |
         SquareBit(r + 1, c - 1) | SquareBit(r - 1, c + 1) |
         SquareBit(r - 1, c - 1);
}

// The squares at king distance exactly 2 from s.
__device__ uint64_t KingRing2(int s) {
  const int r = s >> 3, c = s & 7;
  uint64_t m = 0;
  for (int dr = -2; dr <= 2; ++dr) {
    for (int dc = -2; dc <= 2; ++dc) {
      if (max(abs(dr), abs(dc)) == 2) m |= SquareBit(r + dr, c + dc);
    }
  }
  return m;
}

// Directions 0-3 diagonal, 4-7 orthogonal; kOppositeDir[d] points back.
__constant__ int kDirRank[8] = {1, 1, -1, -1, 1, -1, 0, 0};
__constant__ int kDirFile[8] = {1, -1, 1, -1, 0, 0, 1, -1};
__constant__ int kOppositeDir[8] = {3, 2, 1, 0, 5, 4, 7, 6};

struct SquareRays {
  uint64_t reach[8];  // up to and including the first occupied square
  uint64_t xray[8];   // beyond it, up to and including the second
  uint64_t first[8];  // the first occupied square (or 0)
};

__device__ void ComputeSquareRays(int s, uint64_t occ, SquareRays& out) {
  const int r0 = s >> 3, c0 = s & 7;
  for (int d = 0; d < 8; ++d) {
    uint64_t reach = 0, xray = 0, first = 0;
    int blockers = 0;
    int r = r0 + kDirRank[d], c = c0 + kDirFile[d];
    while (r >= 0 && r < 8 && c >= 0 && c < 8 && blockers < 2) {
      const uint64_t b = 1ull << (8 * r + c);
      if (blockers == 0) {
        reach |= b;
      } else {
        xray |= b;
      }
      if (occ & b) {
        if (blockers == 0) first = b;
        ++blockers;
      }
      r += kDirRank[d];
      c += kDirFile[d];
    }
    out.reach[d] = reach;
    out.xray[d] = xray;
    out.first[d] = first;
  }
}

// The squares attacked from s by the side whose pieces are the six planes
// m[base .. base + 5] (pawn, knight, bishop, rook, queen, king).
__device__ uint64_t SideAttacksFrom(int s, const uint64_t* m, int base,
                                    bool us, uint64_t diag, uint64_t orth) {
  const uint64_t b = 1ull << s;
  const int r = s >> 3, c = s & 7;
  uint64_t a = 0;
  if (m[base + 0] & b) {
    a |= us ? (SquareBit(r + 1, c - 1) | SquareBit(r + 1, c + 1))
            : (SquareBit(r - 1, c - 1) | SquareBit(r - 1, c + 1));
  }
  if (m[base + 1] & b) a |= KnightAttacks(s);
  if (m[base + 5] & b) a |= KingAttacks(s);
  if ((m[base + 2] | m[base + 4]) & b) a |= diag;
  if ((m[base + 3] | m[base + 4]) & b) a |= orth;
  return a;
}
}  // namespace

// One block of 64 threads per position; thread = square. planes is the NCHW
// input [N, input_planes, 64]; planes 0-11 are the position's pieces and
// 13-24 those of the position before it.
template <typename T>
__global__ void computeAttackGraph_kernel(uint64_t* bits, const T* planes,
                                          int input_planes) {
  constexpr int kPlanesRead = 25;
  __shared__ unsigned long long plane_masks[kPlanesRead];
  __shared__ uint64_t rows[17][64];
  const int n = blockIdx.x;
  const int i = threadIdx.x;
  const T* p = planes + static_cast<size_t>(n) * input_planes * 64;
  if (i < kPlanesRead) plane_masks[i] = 0;
  __syncthreads();
  // (Shared atomics rather than a warp ballot: independent of the warp size.)
  for (int k = 0; k < kPlanesRead; ++k) {
    if ((float)p[k * 64 + i] > 0.5f) atomicOr(&plane_masks[k], 1ull << i);
  }
  __syncthreads();
  uint64_t m[kPlanesRead];
  for (int k = 0; k < kPlanesRead; ++k) m[k] = plane_masks[k];
  const uint64_t bi = 1ull << i;

  // The position (planes 0-11).
  uint64_t occ_us = 0, occ_them = 0;
  for (int k = 0; k < 6; ++k) occ_us |= m[k];
  for (int k = 6; k < 12; ++k) occ_them |= m[k];
  const uint64_t occ = occ_us | occ_them;
  SquareRays ry;
  ComputeSquareRays(i, occ, ry);
  const uint64_t diag = ry.reach[0] | ry.reach[1] | ry.reach[2] | ry.reach[3];
  const uint64_t orth = ry.reach[4] | ry.reach[5] | ry.reach[6] | ry.reach[7];
  const uint64_t xdiag = ry.xray[0] | ry.xray[1] | ry.xray[2] | ry.xray[3];
  const uint64_t xorth = ry.xray[4] | ry.xray[5] | ry.xray[6] | ry.xray[7];
  const uint64_t a_stm = SideAttacksFrom(i, m, 0, true, diag, orth);
  const uint64_t a_opp = SideAttacksFrom(i, m, 6, false, diag, orth);
  uint64_t x_stm = 0, x_opp = 0;
  if ((m[2] | m[4]) & bi) x_stm |= xdiag;
  if ((m[3] | m[4]) & bi) x_stm |= xorth;
  if ((m[8] | m[10]) & bi) x_opp |= xdiag;
  if ((m[9] | m[10]) & bi) x_opp |= xorth;

  // pinray (i, t): a slider of the matching kind is the first piece behind i
  // (seen from i in the opposite direction) and t is the first piece beyond.
  uint64_t pin_stm = 0, pin_opp = 0;
  if (occ & bi) {
    for (int d = 0; d < 8; ++d) {
      const uint64_t f = ry.first[d];
      const uint64_t g = ry.first[kOppositeDir[d]];
      if (!f || !g) continue;
      const bool diagonal = d < 4;
      const uint64_t s_us = diagonal ? (m[2] | m[4]) : (m[3] | m[4]);
      const uint64_t s_them = diagonal ? (m[8] | m[10]) : (m[9] | m[10]);
      if (s_us & g) pin_stm |= f;
      if (s_them & g) pin_opp |= f;
    }
  }

  // King rings: attacker -> king when the attacker covers a ring square.
  uint64_t kr1_opp = 0, kr1_own = 0, kr2_opp = 0, kr2_own = 0;
  for (uint64_t k = m[11]; k; k &= k - 1) {
    const int ks = __ffsll(static_cast<long long>(k)) - 1;
    if (a_stm & KingAttacks(ks)) kr1_opp |= 1ull << ks;
    if (a_stm & KingRing2(ks)) kr2_opp |= 1ull << ks;
  }
  for (uint64_t k = m[5]; k; k &= k - 1) {
    const int ks = __ffsll(static_cast<long long>(k)) - 1;
    if (a_opp & KingAttacks(ks)) kr1_own |= 1ull << ks;
    if (a_opp & KingRing2(ks)) kr2_own |= 1ull << ks;
  }
  const uint64_t blockescape =
      (occ & bi) ? (KingAttacks(i) & (m[5] | m[11])) : 0;

  // The position before (planes 13-24): attacks only.
  const uint64_t* mp = m + 13;
  uint64_t occ_p = 0;
  for (int k = 0; k < 12; ++k) occ_p |= mp[k];
  SquareRays rp;
  ComputeSquareRays(i, occ_p, rp);
  const uint64_t diag_p =
      rp.reach[0] | rp.reach[1] | rp.reach[2] | rp.reach[3];
  const uint64_t orth_p =
      rp.reach[4] | rp.reach[5] | rp.reach[6] | rp.reach[7];
  const uint64_t ap_stm = SideAttacksFrom(i, mp, 0, true, diag_p, orth_p);
  const uint64_t ap_opp = SideAttacksFrom(i, mp, 6, false, diag_p, orth_p);

  const uint64_t own[17] = {a_stm,          a_opp,         a_stm & occ_us,
                            a_opp & occ_them, x_stm,       x_opp,
                            pin_stm,        pin_opp,       kr1_opp,
                            kr1_own,        kr2_opp,       kr2_own,
                            blockescape,    a_stm & ~ap_stm, a_opp & ~ap_opp,
                            ap_stm & ~a_stm, ap_opp & ~a_opp};
#pragma unroll
  for (int c = 0; c < 17; ++c) rows[c][i] = own[c];
  __syncthreads();

  // Thread j writes column j of every row r (coalesced).
  const int j = i;
  uint64_t* out = bits + static_cast<size_t>(n) * 64 * 64;
  for (int r = 0; r < 64; ++r) {
    uint64_t b = 0;
#pragma unroll
    for (int c = 0; c < 17; ++c) {
      b |= ((rows[c][r] >> j) & 1ull) << c;
      b |= ((own[c] >> r) & 1ull) << (17 + c);
    }
    out[r * 64 + j] = b;
  }
}

template <typename T>
void computeAttackGraph(uint64_t* bits, const T* planes, int N,
                        int input_planes, cudaStream_t stream) {
  computeAttackGraph_kernel<T><<<N, 64, 0, stream>>>(bits, planes,
                                                     input_planes);
  ReportCUDAErrors(cudaGetLastError());
}

// z[n, i * 64 + j, :] = rms(sum over the set bits c of p_in[c, :]
//                          + t_off[rel(i, j), :]), eps 1e-6, in float.
template <typename T, int kDe>
__global__ void computePairStream_kernel(T* z, const uint64_t* bits,
                                         const float* p_in,
                                         const float* t_off, int total) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int i = (idx >> 6) & 63, j = idx & 63;
  const int rel = 15 * ((i >> 3) - (j >> 3) + 7) + ((i & 7) - (j & 7) + 7);
  float v[kDe];
#pragma unroll
  for (int d = 0; d < kDe; d += 4) {
    copyAs<uint4>(&v[d], t_off + rel * kDe + d);
  }
  for (uint64_t b = bits[idx]; b; b &= b - 1) {
    const int c = __ffsll(static_cast<long long>(b)) - 1;
#pragma unroll
    for (int d = 0; d < kDe; d += 4) {
      float p[4];
      copyAs<uint4>(p, p_in + c * kDe + d);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[d + i] += p[i];
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int d = 0; d < kDe; ++d) ss += v[d] * v[d];
  const float scale = rsqrtf(ss / kDe + 1e-6f);
  T* out = z + static_cast<size_t>(idx) * kDe;
  constexpr int kCount = 16 / sizeof(T);
#pragma unroll
  for (int d = 0; d < kDe; d += kCount) {
    T x[kCount];
#pragma unroll
    for (int i = 0; i < kCount; ++i) x[i] = (T)(v[d + i] * scale);
    copyAs<uint4>(out + d, x);
  }
}

template <typename T>
void computePairStream(T* z, const uint64_t* bits, const float* p_in,
                       const float* t_off, int N, int pair_d_e,
                       cudaStream_t stream) {
  const int total = N * 64 * 64;
  const int kBlockSize = 256;
  const int blocks = DivUp(total, kBlockSize);
  switch (pair_d_e) {
    case 8:
      computePairStream_kernel<T, 8>
          <<<blocks, kBlockSize, 0, stream>>>(z, bits, p_in, t_off, total);
      break;
    case 16:
      computePairStream_kernel<T, 16>
          <<<blocks, kBlockSize, 0, stream>>>(z, bits, p_in, t_off, total);
      break;
    case 32:
      computePairStream_kernel<T, 32>
          <<<blocks, kBlockSize, 0, stream>>>(z, bits, p_in, t_off, total);
      break;
    default:
      throw Exception("Unsupported pair stream width (8, 16 or 32).");
  }
  ReportCUDAErrors(cudaGetLastError());
}

// One block of 64 threads per (position, head). logits [N, heads, 64, 64]
// gets, at (i, j), the sum over the attack-graph channels c set at (i, j) of
//   attack_w[h, c] + q[n, i, h, :] . gate_q[h, c, :]
//                  + k[n, j, h, :] . gate_k[h, c, :].
// q and k are [N, 64, d_model] with head h at columns h * depth.
template <typename T>
__global__ void addAttackGraphBias_kernel(T* logits, const uint64_t* bits,
                                          const T* q, const T* k,
                                          const float* attack_w,
                                          const float* gate_q,
                                          const float* gate_k, int heads,
                                          int depth, int d_model,
                                          bool accumulate) {
  constexpr int C = kAttackGraphChannels;
  constexpr int kLd = C + 1;
  __shared__ float s_gq[64 * kLd];
  __shared__ float s_gk[64 * kLd];
  __shared__ float s_aw[C];
  const int n = blockIdx.x / heads;
  const int h = blockIdx.x % heads;
  const int t = threadIdx.x;
  if (t < C) s_aw[t] = attack_w[h * C + t];

  // Row t of q . gate_q[h]^T and of k . gate_k[h]^T.
  {
    float aq[C], ak[C];
#pragma unroll
    for (int c = 0; c < C; ++c) aq[c] = ak[c] = 0.0f;
    const size_t row = (static_cast<size_t>(n) * 64 + t) * d_model + h * depth;
    const float* wq = gate_q + static_cast<size_t>(h) * C * depth;
    const float* wk = gate_k + static_cast<size_t>(h) * C * depth;
    for (int d = 0; d < depth; ++d) {
      const float qv = (float)q[row + d];
      const float kv = (float)k[row + d];
#pragma unroll
      for (int c = 0; c < C; ++c) {
        aq[c] += qv * wq[c * depth + d];
        ak[c] += kv * wk[c * depth + d];
      }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
      s_gq[t * kLd + c] = aq[c];
      s_gk[t * kLd + c] = ak[c];
    }
  }
  __syncthreads();

  const int j = t;
  const uint64_t* b = bits + static_cast<size_t>(n) * 64 * 64 + j;
  T* out = logits + static_cast<size_t>(blockIdx.x) * 64 * 64 + j;
  for (int i = 0; i < 64; ++i) {
    float acc = 0.0f;
    for (uint64_t m = b[i * 64]; m; m &= m - 1) {
      const int c = __ffsll(static_cast<long long>(m)) - 1;
      acc += s_aw[c] + s_gq[i * kLd + c] + s_gk[j * kLd + c];
    }
    if (accumulate) acc += (float)out[i * 64];
    out[i * 64] = (T)acc;
  }
}

template <typename T>
void addAttackGraphBias(T* logits, const uint64_t* bits, const T* q,
                        const T* k, const float* attack_w, const float* gate_q,
                        const float* gate_k, int N, int heads, int depth,
                        int d_model, bool accumulate, cudaStream_t stream) {
  addAttackGraphBias_kernel<T><<<N * heads, 64, 0, stream>>>(
      logits, bits, q, k, attack_w, gate_q, gate_k, heads, depth, d_model,
      accumulate);
  ReportCUDAErrors(cudaGetLastError());
}

// x = x * scale * sigmoid(gate), elementwise: the attention output gate.
template <typename T>
__global__ void applySigmoidGate_kernel(T* x, const T* gate, float scale,
                                        int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const float g = (float)gate[i];
  x[i] = (T)((float)x[i] * scale / (1.0f + __expf(-g)));
}

template <typename T>
void applySigmoidGate(T* x, const T* gate, float scale, int size,
                      cudaStream_t stream) {
  const int kBlockSize = 256;
  applySigmoidGate_kernel<T><<<DivUp(size, kBlockSize), kBlockSize, 0,
                               stream>>>(x, gate, scale, size);
  ReportCUDAErrors(cudaGetLastError());
}

// logits[n * stride + p] += factor * (u . z[n, p, :]) for p < 64 * 64: the
// pair stream term of an attention policy head.
template <typename T>
__global__ void addPairPolicyLogits_kernel(T* logits, const T* z,
                                           const float* u, float factor,
                                           int pair_d_e, int stride,
                                           int total) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const T* zr = z + static_cast<size_t>(idx) * pair_d_e;
  float s = 0.0f;
  constexpr int kCount = 16 / sizeof(T);
  for (int d = 0; d < pair_d_e; d += kCount) {
    T x[kCount];
    copyAs<uint4>(x, zr + d);
#pragma unroll
    for (int i = 0; i < kCount; ++i) s += u[d + i] * (float)x[i];
  }
  T* o = logits + static_cast<size_t>(idx >> 12) * stride + (idx & 4095);
  *o = (T)((float)*o + factor * s);
}

template <typename T>
void addPairPolicyLogits(T* logits, const T* z, const float* u, float factor,
                         int N, int pair_d_e, int stride,
                         cudaStream_t stream) {
  const int total = N * 64 * 64;
  const int kBlockSize = 256;
  addPairPolicyLogits_kernel<T>
      <<<DivUp(total, kBlockSize), kBlockSize, 0, stream>>>(
          logits, z, u, factor, pair_d_e, stride, total);
  ReportCUDAErrors(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Pre-norm encoder blocks: the residual stream is kept in float.

namespace {
// Sum over the block (blockDim.x a power of two, at most 256), by a
// shared-memory tree: no assumption on the warp size.
__device__ float BlockSum256(float v, float* red) {
  red[threadIdx.x] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float r = red[0];
  __syncthreads();
  return r;
}
}  // namespace

// One block per row: v = (in + bias) * alpha + skip (bias and skip optional),
// residual_out = v (optional; may alias skip), out = (v - mean) /
// sqrt(var + eps) * gammas + betas. The row and its statistics are in float.
template <typename TIn, typename TSkip, typename TOut, typename T>
__global__ void layerNormRows_kernel(TOut* out, float* residual_out,
                                     const TIn* in, const T* bias,
                                     const TSkip* skip, const T* gammas,
                                     const T* betas, int C, float eps,
                                     float alpha) {
  extern __shared__ float row[];  // C floats
  __shared__ float red[256];
  const size_t base = static_cast<size_t>(blockIdx.x) * C;
  float s = 0.0f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float v = (float)in[base + c];
    if (bias) v += (float)bias[c];
    v *= alpha;
    if (skip) v += (float)skip[base + c];
    if (residual_out) residual_out[base + c] = v;
    row[c] = v;
    s += v;
  }
  const float mean = BlockSum256(s, red) / C;
  float q = 0.0f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float d = row[c] - mean;
    q += d * d;
  }
  const float rstd = rsqrtf(BlockSum256(q, red) / C + eps);
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    out[base + c] =
        (TOut)((row[c] - mean) * rstd * (float)gammas[c] + (float)betas[c]);
  }
}

template <typename TIn, typename TSkip, typename TOut, typename T>
void layerNormRows(TOut* out, float* residual_out, const TIn* in,
                   const T* bias, const TSkip* skip, const T* gammas,
                   const T* betas, int N, int C, float eps, float alpha,
                   cudaStream_t stream) {
  if (C > 8192) throw Exception("unsupported layer norm width");
  const int kBlockSize = 256;
  layerNormRows_kernel<TIn, TSkip, TOut, T>
      <<<N, kBlockSize, C * sizeof(float), stream>>>(
          out, residual_out, in, bias, skip, gammas, betas, C, eps, alpha);
  ReportCUDAErrors(cudaGetLastError());
}

// residual += alpha * (y + bias), bias [C] broadcast over the rows.
template <typename T>
__global__ void addToResidual_kernel(float* residual, const T* y,
                                     const T* bias, float alpha, int size,
                                     int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  residual[i] += alpha * ((float)y[i] + (float)bias[i % C]);
}

template <typename T>
void addToResidual(float* residual, const T* y, const T* bias, float alpha,
                   int N, int C, cudaStream_t stream) {
  const int size = N * C;
  const int kBlockSize = 256;
  addToResidual_kernel<T><<<DivUp(size, kBlockSize), kBlockSize, 0, stream>>>(
      residual, y, bias, alpha, size, C);
  ReportCUDAErrors(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Edge stream: a float state e [N, 64 * 64, d_e] (square pair (i, j), channels
// last) that the attention of a block reads through its doors and that the
// sites update.

namespace {
// Sum and max over a block of 64 threads in x (any blockDim.y): shared-memory
// tree over red[threadIdx.y][64], no assumption on the warp size.
__device__ float RowSum64(float v, float* red) {
  float* r = red + threadIdx.y * 64;
  r[threadIdx.x] = v;
  __syncthreads();
  for (int s = 32; s > 0; s >>= 1) {
    if (threadIdx.x < s) r[threadIdx.x] += r[threadIdx.x + s];
    __syncthreads();
  }
  const float out = r[0];
  __syncthreads();
  return out;
}

__device__ float RowMax64(float v, float* red) {
  float* r = red + threadIdx.y * 64;
  r[threadIdx.x] = v;
  __syncthreads();
  for (int s = 32; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      r[threadIdx.x] = fmaxf(r[threadIdx.x], r[threadIdx.x + s]);
    __syncthreads();
  }
  const float out = r[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

constexpr int kDoorHeadsPerBlock = 4;
}  // namespace

// One block per (n, i), threads (j, y), head h = y, y + 4, ...: the doors,
// the softmax over j and the G gate of row (n, h, i); with o_e the readback
// e[n, i, j, :] += sum_h L[n, h, i, j] o_e[h, :] of the final logits L.
template <typename T, int kDe>
__global__ void edgeDoorSoftmax_kernel(T* logits, const T* bias, float* e,
                                       const float* doors, const float* o_e,
                                       float gate_scale, int heads) {
  constexpr int kRec = 3 * kDe + 3;
  extern __shared__ float s_doors[];  // [heads][kRec], then o_e [heads][kDe]
  __shared__ float red[kDoorHeadsPerBlock * 64];
  __shared__ float s_rb[kDoorHeadsPerBlock][64][9];  // readback, 8 at a time
  const int tid = threadIdx.y * 64 + threadIdx.x;
  const int nthreads = 64 * kDoorHeadsPerBlock;
  float* s_oe = s_doors + heads * kRec;
  for (int k = tid; k < heads * kRec; k += nthreads) s_doors[k] = doors[k];
  if (o_e) {
    for (int k = tid; k < heads * kDe; k += nthreads) s_oe[k] = o_e[k];
  }
  __syncthreads();

  const int n = blockIdx.x >> 6;
  const int i = blockIdx.x & 63;
  const int j = threadIdx.x;
  float* ep = e + (static_cast<size_t>(n) * 4096 + i * 64 + j) * kDe;
  float ev[kDe], rb[kDe];
#pragma unroll
  for (int c = 0; c < kDe; c++) {
    ev[c] = ep[c];
    rb[c] = 0.0f;
  }
  // Every y-row of threads runs the same number of heads, so the block-wide
  // barriers in the reductions line up.
  const int rounds = (heads + kDoorHeadsPerBlock - 1) / kDoorHeadsPerBlock;
  for (int r = 0; r < rounds; r++) {
    const int h = r * kDoorHeadsPerBlock + threadIdx.y;
    const bool active = h < heads;
    float L = 0.0f, g = 0.0f;
    size_t idx = 0;
    if (active) {
      const float* w = s_doors + h * kRec;
      float et = 0.0f, m = 0.0f;
      g = w[3 * kDe + 2];
#pragma unroll
      for (int c = 0; c < kDe; c++) {
        et += w[c] * ev[c];
        m += w[kDe + c] * ev[c];
        g += w[2 * kDe + c] * ev[c];
      }
      idx = ((static_cast<size_t>(n) * heads + h) * 64 + i) * 64 + j;
      L = (float)logits[idx];
      if (bias) L += (float)bias[idx];
      L = (w[3 * kDe] * L + w[3 * kDe + 1] * et) * (1.0f + m);
      if (o_e) {
#pragma unroll
        for (int c = 0; c < kDe; c++) rb[c] += L * s_oe[h * kDe + c];
      }
    }
    const float mx = RowMax64(active ? L : -INFINITY, red);
    const float ex = active ? __expf(L - mx) : 0.0f;
    const float sum = RowSum64(ex, red);
    if (active) {
      logits[idx] = (T)(ex / sum * gate_scale * SigmoidF(g));
    }
  }
  if (o_e) {
    // The heads' readback sums, 8 channels at a time (fixed order: the
    // result does not depend on scheduling).
#pragma unroll
    for (int c0 = 0; c0 < kDe; c0 += 8) {
#pragma unroll
      for (int c = 0; c < 8; c++) s_rb[threadIdx.y][j][c] = rb[c0 + c];
      __syncthreads();
      if (threadIdx.y == 0) {
#pragma unroll
        for (int c = 0; c < 8; c++) {
          float acc = ev[c0 + c];
          for (int y = 0; y < kDoorHeadsPerBlock; y++) acc += s_rb[y][j][c];
          ep[c0 + c] = acc;
        }
      }
      __syncthreads();
    }
  }
}

template <typename T>
void edgeDoorSoftmax(T* logits, const T* bias, float* e, const float* doors,
                     const float* o_e, float gate_scale, int N, int heads,
                     int d_e, cudaStream_t stream) {
  const dim3 block(64, kDoorHeadsPerBlock);
  const size_t smem =
      static_cast<size_t>(heads) * (3 * d_e + 3 + d_e) * sizeof(float);
  switch (d_e) {
    case 8:
      edgeDoorSoftmax_kernel<T, 8><<<N * 64, block, smem, stream>>>(
          logits, bias, e, doors, o_e, gate_scale, heads);
      break;
    case 16:
      edgeDoorSoftmax_kernel<T, 16><<<N * 64, block, smem, stream>>>(
          logits, bias, e, doors, o_e, gate_scale, heads);
      break;
    case 32:
      edgeDoorSoftmax_kernel<T, 32><<<N * 64, block, smem, stream>>>(
          logits, bias, e, doors, o_e, gate_scale, heads);
      break;
    default:
      throw Exception("unsupported edge stream width");
  }
  ReportCUDAErrors(cudaGetLastError());
}

// ---- edge stream site: triplet, then the edge FFN.

// Per pair p: n = rms(e[p]); v[p] = n tri_v; eg[p] = n tri_eg + tri_eg_b.
template <int kDe>
__global__ void edgeTripletIn_kernel(int pairs, const float* e,
                                     const float* tri_v, const float* tri_eg,
                                     const float* tri_eg_b, int eg_width,
                                     float* v, float* eg) {
  extern __shared__ float s_w[];  // tri_v [kDe][2 kDe], tri_eg, tri_eg_b
  float* s_eg = s_w + kDe * 2 * kDe;
  float* s_b = s_eg + kDe * eg_width;
  for (int k = threadIdx.x; k < kDe * 2 * kDe; k += blockDim.x) {
    s_w[k] = tri_v[k];
  }
  for (int k = threadIdx.x; k < kDe * eg_width; k += blockDim.x) {
    s_eg[k] = tri_eg[k];
  }
  for (int k = threadIdx.x; k < eg_width; k += blockDim.x) s_b[k] = tri_eg_b[k];
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  float x[kDe];
  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < kDe; c++) {
    x[c] = e[static_cast<size_t>(p) * kDe + c];
    ss += x[c] * x[c];
  }
  const float sc = rsqrtf(ss / kDe + 1e-6f);
#pragma unroll
  for (int c = 0; c < kDe; c++) x[c] *= sc;
  for (int o = 0; o < 2 * kDe; o++) {
    float a = 0.0f;
#pragma unroll
    for (int c = 0; c < kDe; c++) a += x[c] * s_w[c * 2 * kDe + o];
    v[static_cast<size_t>(p) * 2 * kDe + o] = a;
  }
  for (int o = 0; o < eg_width; o++) {
    float a = s_b[o];
#pragma unroll
    for (int c = 0; c < kDe; c++) a += x[c] * s_eg[c * eg_width + o];
    eg[static_cast<size_t>(p) * eg_width + o] = a;
  }
}

// One block of 64 threads per (n, h, i), eg = [a_in | g_in | a_out | g_out]
// (triplet_heads each): a_in[n, h, i, k] = softmax_k(eg[n, (i, k), h]) *
// sigmoid(eg[n, (i, k), ht + h]) and a_out[n, h, k, i] = softmax over the
// source square k of eg[n, (k, i), 2 ht + h] * sigmoid(eg[n, (k, i), 3 ht +
// h]).
__global__ void edgeTripletAttention_kernel(const float* eg, int ht,
                                            float* a_in, float* a_out) {
  __shared__ float red[64];
  const int i = blockIdx.x & 63;
  const int h = (blockIdx.x >> 6) % ht;
  const size_t n = (blockIdx.x >> 6) / ht;
  const int k = threadIdx.x;
  const int w = 4 * ht;
  const float* g = eg + n * 4096 * w;
  {
    const float x = g[(i * 64 + k) * w + h];
    const float mx = RowMax64(x, red);
    const float ex = __expf(x - mx);
    const float sum = RowSum64(ex, red);
    a_in[((n * ht + h) * 64 + i) * 64 + k] =
        ex / sum * SigmoidF(g[(i * 64 + k) * w + ht + h]);
  }
  {
    const float x = g[(k * 64 + i) * w + 2 * ht + h];
    const float mx = RowMax64(x, red);
    const float ex = __expf(x - mx);
    const float sum = RowSum64(ex, red);
    a_out[(n * ht + h) * 4096 + k * 64 + i] =
        ex / sum * SigmoidF(g[(k * 64 + i) * w + 3 * ht + h]);
  }
}

// One block of 256 threads per (n, h): thread (j, row group) computes
// va_in[n, (i, j), h kDot + d] = sum_k A_in[i, k] v_in[(k, j) | (j, k)] and
// va_out[n, (i, j), kDe + h kDot + d] = sum_k A_out[k, i] v_out[(j, k) |
// (k, j)] (path form | TGT-Ag form) for 16 rows i.
template <int kDe, int kDot>
__global__ void __launch_bounds__(256)
    edgeTripletContract_kernel(const float* v, const float* a_in,
                               const float* a_out, int ht, bool path,
                               float* va) {
  __shared__ float s_ain[64 * 64], s_aout[64 * 64];
  const size_t n = blockIdx.x / ht;
  const int h = blockIdx.x % ht;
  const float* ai = a_in + static_cast<size_t>(blockIdx.x) * 4096;
  const float* ao = a_out + static_cast<size_t>(blockIdx.x) * 4096;
  for (int k = threadIdx.x; k < 4096; k += 256) {
    s_ain[k] = ai[k];
    s_aout[k] = ao[k];
  }
  __syncthreads();
  const int j = threadIdx.x & 63;
  const int ib = (threadIdx.x >> 6) * 16;
  const float* vn = v + n * 4096 * 2 * kDe;
  float* out = va + n * 4096 * 2 * kDe;
  float acc[16][kDot];
  for (int side = 0; side < 2; side++) {
#pragma unroll
    for (int r = 0; r < 16; r++) {
#pragma unroll
      for (int d = 0; d < kDot; d++) acc[r][d] = 0.0f;
    }
    const int ch = side * kDe + h * kDot;
    for (int k = 0; k < 64; k++) {
      const bool kj = (side == 0) == path;
      const int pr = kj ? (k * 64 + j) : (j * 64 + k);
      float x[kDot];
#pragma unroll
      for (int d = 0; d < kDot; d++) x[d] = vn[pr * 2 * kDe + ch + d];
#pragma unroll
      for (int r = 0; r < 16; r++) {
        const float a =
            side == 0 ? s_ain[(ib + r) * 64 + k] : s_aout[k * 64 + ib + r];
#pragma unroll
        for (int d = 0; d < kDot; d++) acc[r][d] += a * x[d];
      }
    }
#pragma unroll
    for (int r = 0; r < 16; r++) {
#pragma unroll
      for (int d = 0; d < kDot; d++) {
        out[((ib + r) * 64 + j) * 2 * kDe + ch + d] = acc[r][d];
      }
    }
  }
}

// Per pair p: e[p] += va[p] tri_o; nrm[p] = rms(e[p]).
template <int kDe>
__global__ void edgeTripletOut_kernel(int pairs, const float* va,
                                      const float* tri_o, float* e,
                                      float* nrm) {
  __shared__ float s_o[2 * kDe * kDe];
  for (int k = threadIdx.x; k < 2 * kDe * kDe; k += blockDim.x) {
    s_o[k] = tri_o[k];
  }
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  float y[kDe];
#pragma unroll
  for (int c = 0; c < kDe; c++) y[c] = e[static_cast<size_t>(p) * kDe + c];
  for (int o = 0; o < 2 * kDe; o++) {
    const float a = va[static_cast<size_t>(p) * 2 * kDe + o];
#pragma unroll
    for (int c = 0; c < kDe; c++) y[c] += a * s_o[o * kDe + c];
  }
  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < kDe; c++) {
    e[static_cast<size_t>(p) * kDe + c] = y[c];
    ss += y[c] * y[c];
  }
  const float sc = rsqrtf(ss / kDe + 1e-6f);
#pragma unroll
  for (int c = 0; c < kDe; c++)
    nrm[static_cast<size_t>(p) * kDe + c] = y[c] * sc;
}

// Per pair p = (n, i, j), with n_ = nrm and pt = (n, j, i): e[p] = rms(e[p] +
// relu(n_[p] ffn_in + ffn_in_b + n_[pt] ffn_rev) ffn_out).
template <int kDe>
__global__ void edgeFfn_kernel(int pairs, const float* nrm, const float* ffn_in,
                               const float* ffn_in_b, const float* ffn_rev,
                               const float* ffn_out, int hidden, float* e) {
  extern __shared__ float s_w[];  // in [kDe][hid], rev, b [hid], out [hid][kDe]
  float* s_rev = s_w + kDe * hidden;
  float* s_b = s_rev + kDe * hidden;
  float* s_out = s_b + hidden;
  for (int k = threadIdx.x; k < kDe * hidden; k += blockDim.x) {
    s_w[k] = ffn_in[k];
    s_rev[k] = ffn_rev ? ffn_rev[k] : 0.0f;
    s_out[k] = ffn_out[k];
  }
  for (int k = threadIdx.x; k < hidden; k += blockDim.x) s_b[k] = ffn_in_b[k];
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  const int ij = p & 4095;
  const int pt = (p - ij) + ((ij & 63) << 6) + (ij >> 6);
  float x[kDe], a[kDe], at[kDe];
#pragma unroll
  for (int c = 0; c < kDe; c++) {
    x[c] = e[static_cast<size_t>(p) * kDe + c];
    a[c] = nrm[static_cast<size_t>(p) * kDe + c];
    at[c] = nrm[static_cast<size_t>(pt) * kDe + c];
  }
  for (int m = 0; m < hidden; m++) {
    float t = s_b[m];
#pragma unroll
    for (int c = 0; c < kDe; c++) {
      t += a[c] * s_w[c * hidden + m] + at[c] * s_rev[c * hidden + m];
    }
    t = fmaxf(t, 0.0f);
#pragma unroll
    for (int c = 0; c < kDe; c++) x[c] += t * s_out[m * kDe + c];
  }
  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < kDe; c++) ss += x[c] * x[c];
  const float sc = rsqrtf(ss / kDe + 1e-6f);
#pragma unroll
  for (int c = 0; c < kDe; c++) e[static_cast<size_t>(p) * kDe + c] = x[c] * sc;
}

size_t edgeStreamUpdateScratchBytes(int N, int d_e, int triplet_heads) {
  const size_t pairs = static_cast<size_t>(N) * 4096;
  // v (later the normalised state) [2 d_e], eg [4 ht], va [2 d_e] per pair;
  // a_in, a_out [ht, 64, 64] per position.
  return pairs * (4 * d_e + 6 * triplet_heads) * sizeof(float);
}

template <int kDe, int kDot>
static void edgeStreamUpdateImpl(float* e, float* scratch,
                                 const EdgeStreamUpdateWeights& w, int N,
                                 cudaStream_t stream) {
  constexpr int ht = kDe / kDot;
  const int pairs = N * 4096;
  float* v = scratch;
  float* eg = v + static_cast<size_t>(pairs) * 2 * kDe;
  float* va = eg + static_cast<size_t>(pairs) * 4 * ht;
  float* a_in = va + static_cast<size_t>(pairs) * 2 * kDe;
  float* a_out = a_in + static_cast<size_t>(pairs) * ht;
  float* nrm = v;  // v is dead once va is written
  const int kBlock = 128;
  const int blocks = DivUp(pairs, kBlock);
  const size_t ffn_smem = (3 * kDe * w.hidden + w.hidden) * sizeof(float);
  if (ffn_smem > 48 * 1024) throw Exception("unsupported edge FFN width");
  edgeTripletIn_kernel<kDe>
      <<<blocks, kBlock,
         (kDe * 2 * kDe + kDe * 4 * ht + 4 * ht) * sizeof(float), stream>>>(
          pairs, e, w.tri_v, w.tri_eg, w.tri_eg_b, 4 * ht, v, eg);
  edgeTripletAttention_kernel<<<N * ht * 64, 64, 0, stream>>>(eg, ht, a_in,
                                                              a_out);
  edgeTripletContract_kernel<kDe, kDot>
      <<<N * ht, 256, 0, stream>>>(v, a_in, a_out, ht, w.path, va);
  edgeTripletOut_kernel<kDe>
      <<<blocks, kBlock, 0, stream>>>(pairs, va, w.tri_o, e, nrm);
  edgeFfn_kernel<kDe><<<blocks, kBlock, ffn_smem, stream>>>(
      pairs, nrm, w.ffn_in, w.ffn_in_b, w.ffn_rev, w.ffn_out, w.hidden, e);
  ReportCUDAErrors(cudaGetLastError());
}

void edgeStreamUpdate(float* e, void* scratch, const EdgeStreamUpdateWeights& w,
                      int N, int d_e, cudaStream_t stream) {
  float* s = static_cast<float*>(scratch);
  const int dot = w.triplet_heads > 0 ? d_e / w.triplet_heads : 0;
  if (d_e == 16 && dot == 4) {
    edgeStreamUpdateImpl<16, 4>(e, s, w, N, stream);
  } else if (d_e == 32 && dot == 4) {
    edgeStreamUpdateImpl<32, 4>(e, s, w, N, stream);
  } else if (d_e == 32 && dot == 8) {
    edgeStreamUpdateImpl<32, 8>(e, s, w, N, stream);
  } else {
    throw Exception("unsupported edge stream width / triplet heads");
  }
}

template <typename T, int kWorkPerThread>
__global__ void genOffsetPointers_kernel(T** offsets, int heads, int block_size,
                                         int depth, int d_model, T* k, T* q,
                                         T* b1, T* v, T* b2) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * kWorkPerThread;
  if (i >= block_size) return;
  const int h = i % heads;
  const int n = i / heads;
  int w;
  T* res[kWorkPerThread];
  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = k + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = q + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w + block_size] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = b1 + i * 64 * 64 + w * 64 * 64;
    offsets[i + w + 2 * block_size] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = v + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w + 3 * block_size] = res[w];
  }

  for (w = 0; w < kWorkPerThread; w++) {
    res[w] = b2 + h * depth + 64 * d_model * n + w * depth;
    offsets[i + w + 4 * block_size] = res[w];
  }
}

template <typename T>
void genOffsetPointers(T** offsets, int heads, int max_batch, int depth,
                       int d_model, T* k, T* q, T* b1, T* v, T* b2,
                       cudaStream_t stream) {
  const int block_size = heads * max_batch;
  // Process two elements per thread to use 128 bit store instructions.
  constexpr int kWorkPerThread = 2;
  constexpr int kWorkGroupSize = 128;
  if (block_size % kWorkPerThread != 0) {
    // Handle odd block sizes.
    int grid = DivUp(block_size, kWorkGroupSize);
    genOffsetPointers_kernel<T, 1><<<grid, kWorkGroupSize, 0, stream>>>(
        offsets, heads, block_size, depth, d_model, k, q, b1, v, b2);
  } else {
    // Handle even block size
    int grid = DivUp(block_size, kWorkGroupSize * kWorkPerThread);
    genOffsetPointers_kernel<T, kWorkPerThread>
        <<<grid, kWorkGroupSize, 0, stream>>>(offsets, heads, block_size, depth,
                                              d_model, k, q, b1, v, b2);
  }
}

// Template instantiation.
template void copyTypeConverted<half, float>(half* op, float* ip, int N,
                                             cudaStream_t stream);
template void copyTypeConverted<float, half>(float* op, half* ip, int N,
                                             cudaStream_t stream);
template void copyTypeConverted<float, float>(float* op, float* ip, int N,
                                              cudaStream_t stream);
template void copyTypeConverted<half, half>(half* op, half* ip, int N,
                                            cudaStream_t stream);

template void batchNorm<float>(float* output, const float* input,
                               const float* skipInput, int N, int C, int H,
                               int W, float* means, float* var_multipliers,
                               ActivationFunction activation,
                               cudaStream_t stream);
template void batchNorm<half>(half* output, const half* input,
                              const half* skipInput, int N, int C, int H, int W,
                              float* means, float* var_multipliers,
                              ActivationFunction activation,
                              cudaStream_t stream);

template void addVectors<float>(float* c, float* a, float* b, int size,
                                int asize, int bsize, ActivationFunction act,
                                cudaStream_t stream);
template void addVectors<half>(half* c, half* a, half* b, int size, int asize,
                               int bsize, ActivationFunction act,
                               cudaStream_t stream);

template void blendPolicyLogits<float>(float* main,
                                       const PolicyBlendHeads<float>& heads,
                                       float w_main, int count,
                                       cudaStream_t stream);
template void blendPolicyLogits<half>(half* main,
                                      const PolicyBlendHeads<half>& heads,
                                      float w_main, int count,
                                      cudaStream_t stream);

template void addVectorsHNC_NHC<float>(float* a, float* b, int N, int H, int C,
                                       cudaStream_t stream);
template void addVectorsHNC_NHC<half>(half* a, half* b, int N, int H, int C,
                                      cudaStream_t stream);

template void addBiasBatched<float>(float* output, const float* input,
                                    const float* bias, int Batch, int N, int C,
                                    ActivationFunction activation,
                                    cudaStream_t stream);
template void addBiasBatched<half>(half* output, const half* input,
                                   const half* bias, int Batch, int N, int C,
                                   ActivationFunction activation,
                                   cudaStream_t stream);

template void addBiasBatched<float>(float* output, const float* input,
                                    const float* bias, int Batch, int N, int C,
                                    int Nstride, ActivationFunction activation,
                                    cudaStream_t stream);
template void addBiasBatched<half>(half* output, const half* input,
                                   const half* bias, int Batch, int N, int C,
                                   int Nstride, ActivationFunction activation,
                                   cudaStream_t stream);

template void addBias_NCHW<float>(float* c, float* a, float* b, int N, int C,
                                  int H, int W, ActivationFunction activation,
                                  cudaStream_t stream);

template void addBias_NCHW<half>(half* c, half* a, half* b, int N, int C, int H,
                                 int W, ActivationFunction activation,
                                 cudaStream_t stream);

template void globalAvgPool<float>(int N, int C, float* output,
                                   const float* input,
                                   const float* prevLayerBias, bool nhwc,
                                   cudaStream_t stream);
template void globalAvgPool<half>(int N, int C, half* output, const half* input,
                                  const half* prevLayerBias, bool nhwc,
                                  cudaStream_t stream);

template void expandPlanes_NHWC<float>(float* output, const uint64_t* masks,
                                       const float* values, int n,
                                       cudaStream_t stream);
template void expandPlanes_NHWC<half>(half* output, const uint64_t* masks,
                                      const half* values, int n,
                                      cudaStream_t stream);

template void expandPlanes_NCHW<float>(float* output, const uint64_t* masks,
                                       const float* values, int n,
                                       cudaStream_t stream);
template void expandPlanes_NCHW<half>(half* output, const uint64_t* masks,
                                      const half* values, int n,
                                      cudaStream_t stream);

template void globalScale<float>(int N, int C, float* output,
                                 const float* input, const float* scaleBias,
                                 const float* prevLayerBias, bool nhwc,
                                 ActivationFunction activation,
                                 cudaStream_t stream);
template void globalScale<half>(int N, int C, half* output, const half* input,
                                const half* scaleBias,
                                const half* prevLayerBias, bool nhwc,
                                ActivationFunction activation,
                                cudaStream_t stream);

template void PolicyMap<float>(int N, float* output, const float* input,
                               const short* indices, int inputSize,
                               int usedSize, int outputSize,
                               cudaStream_t stream);

template void PolicyMap<half>(int N, half* output, const half* input,
                              const short* indices, int inputSize, int usedSize,
                              int outputSize, cudaStream_t stream);

template void FilterTransform<float>(int N, int C, float* transformedFilter,
                                     const float* filter, cudaStream_t stream);

template void InputTransform<float, true>(int N, int C,
                                          float* transformed_input,
                                          const float* input,
                                          cudaStream_t stream);

template void InputTransform<float, false>(int N, int C,
                                           float* transformed_input,
                                           const float* input,
                                           cudaStream_t stream);

template void OutputTransform<float, true, ACTIVATION_RELU, true, true, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void
OutputTransform<float, false, ACTIVATION_RELU, true, true, false, false>(

    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, cudaStream_t stream);

template void OutputTransform<float, true, ACTIVATION_RELU, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_RELU, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_RELU, true, false, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_RELU, true, false, false,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, cudaStream_t stream);

template void OutputTransform<float, true, ACTIVATION_RELU, true, true, true,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, cudaStream_t stream);

template void OutputTransform<float, true, ACTIVATION_MISH, true, true, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_MISH, true, true, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, true, ACTIVATION_MISH, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_MISH, true, true, true,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_MISH, true, false, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_MISH, true, false, false,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, cudaStream_t stream);

template void OutputTransform<float, true, ACTIVATION_MISH, true, true, true,
                              true>(int N, int C, int se_K, float* output,
                                    const float* input, const float* skip,
                                    const float* bias, const float* w1,
                                    const float* b1, const float* w2,
                                    const float* b2, cudaStream_t stream);

template void OutputTransform<float, false, ACTIVATION_NONE, true, false, false,
                              false>(int N, int C, int se_K, float* output,
                                     const float* input, const float* skip,
                                     const float* bias, const float* w1,
                                     const float* b1, const float* w2,
                                     const float* b2, cudaStream_t stream);

template void OutputInputTransform<float, true, ACTIVATION_RELU, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, cudaStream_t stream);

template void OutputInputTransform<float, false, ACTIVATION_RELU, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, cudaStream_t stream);

template void OutputInputTransform<float, false, ACTIVATION_RELU, true, false>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, cudaStream_t stream);

template void OutputInputTransform<float, true, ACTIVATION_MISH, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, cudaStream_t stream);

template void OutputInputTransform<float, false, ACTIVATION_MISH, true, true>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, cudaStream_t stream);

template void OutputInputTransform<float, false, ACTIVATION_MISH, true, false>(
    int N, int C, int se_K, float* output, const float* input,
    const float* skip, const float* bias, const float* w1, const float* b1,
    const float* w2, const float* b2, cudaStream_t stream);

template void Softmax<half>(int N, int C, half* output, const half* input,
                            const half* input2, cudaStream_t stream);
template void Softmax<float>(int N, int C, float* output, const float* input,
                             const float* input2, cudaStream_t stream);

template void LayerNorm<half>(int N, int C, half* output, const half* input,
                              const half* bias, const half* skip,
                              const half* gammas, const half* betas, float ep,
                              float alpha, ActivationFunction act,
                              cudaStream_t stream);
template void LayerNorm<float>(int N, int C, float* output, const float* input,
                               const float* bias, const float* skip,
                               const float* gammas, const float* betas,
                               float ep, float alpha, ActivationFunction act,
                               cudaStream_t stream);

template void ComputePromotionLogits<half>(int N, int C, half* output,
                                           const half* keys, const half* ppo,
                                           const half* policy_attn_logits,
                                           cudaStream_t stream);
template void ComputePromotionLogits<float>(int N, int C, float* output,
                                            const float* keys, const float* ppo,
                                            const float* policy_attn_logits,
                                            cudaStream_t stream);

template void convertNCHWtoNHWC<half, float>(half* output_tensor,
                                             const float* input_tensor, int Nin,
                                             int Cin, int Nout, int Cout, int H,
                                             int W, cudaStream_t stream);
template void convertNCHWtoNHWC<float, float>(float* output_tensor,
                                              const float* input_tensor,
                                              int Nin, int Cin, int Nout,
                                              int Cout, int H, int W,
                                              cudaStream_t stream);
template void convertNCHWtoNHWC<half, half>(half* output_tensor,
                                            const half* input_tensor, int Nin,
                                            int Cin, int Nout, int Cout, int H,
                                            int W, cudaStream_t stream);

template void inputPreprocessForAttentionBody<half>(
    half* output, const half* input, const half* encoding, int N,
    int input_size, int encoding_size, bool is_pe_dense_embedding,
    cudaStream_t stream);

template void inputPreprocessForAttentionBody<float>(
    float* output, const float* input, const float* encoding, int N,
    int input_size, int encoding_size, bool is_pe_dense_embedding,
    cudaStream_t stream);

template void applyInputGating<half>(half* output, const half* input,
                                     const half* mult, const half* add, int N,
                                     int C, int output_size,
                                     cudaStream_t stream);

template void applyInputGating<float>(float* output, const float* input,
                                      const float* mult, const float* add,
                                      int N, int C, int output_size,
                                      cudaStream_t stream);

template void addBiasSwiGLU<half>(half* output, const half* input,
                                  const half* bias, const half* gate, int N,
                                  int C, cudaStream_t stream);
template void addBiasSwiGLU<float>(float* output, const float* input,
                                   const float* bias, const float* gate, int N,
                                   int C, cudaStream_t stream);

template void computeAttackGraph<half>(uint64_t* bits, const half* planes,
                                      int N, int input_planes,
                                      cudaStream_t stream);
template void computePairStream<half>(half* z, const uint64_t* bits,
                                     const float* p_in, const float* t_off,
                                     int N, int pair_d_e, cudaStream_t stream);
template void addAttackGraphBias<half>(
    half* logits, const uint64_t* bits, const half* q, const half* k,
    const float* attack_w, const float* gate_q, const float* gate_k, int N,
    int heads, int depth, int d_model, bool accumulate, cudaStream_t stream);
template void applySigmoidGate<half>(half* x, const half* gate, float scale,
                                      int size, cudaStream_t stream);
template void addPairPolicyLogits<half>(half* logits, const half* z,
                                       const float* u, float factor, int N,
                                       int pair_d_e, int stride,
                                       cudaStream_t stream);
// Pre-norm blocks: the embedding's last norm writes the float residual;
// the block norms read it; the attention's dense adds into it.
template void layerNormRows<half, half, float, half>(
    float* out, float* residual_out, const half* in, const half* bias,
    const half* skip, const half* gammas, const half* betas, int N, int C,
    float eps, float alpha, cudaStream_t stream);
template void layerNormRows<float, float, half, half>(
    half* out, float* residual_out, const float* in, const half* bias,
    const float* skip, const half* gammas, const half* betas, int N, int C,
    float eps, float alpha, cudaStream_t stream);
template void layerNormRows<half, float, half, half>(
    half* out, float* residual_out, const half* in, const half* bias,
    const float* skip, const half* gammas, const half* betas, int N, int C,
    float eps, float alpha, cudaStream_t stream);
template void addToResidual<half>(float* residual, const half* y,
                                  const half* bias, float alpha, int N, int C,
                                  cudaStream_t stream);
template void edgeDoorSoftmax<half>(half* logits, const half* bias, float* e,
                                    const float* doors, const float* o_e,
                                    float gate_scale, int N, int heads, int d_e,
                                    cudaStream_t stream);

template void computeAttackGraph<float>(uint64_t* bits, const float* planes,
                                      int N, int input_planes,
                                      cudaStream_t stream);
template void computePairStream<float>(float* z, const uint64_t* bits,
                                     const float* p_in, const float* t_off,
                                     int N, int pair_d_e, cudaStream_t stream);
template void addAttackGraphBias<float>(
    float* logits, const uint64_t* bits, const float* q, const float* k,
    const float* attack_w, const float* gate_q, const float* gate_k, int N,
    int heads, int depth, int d_model, bool accumulate, cudaStream_t stream);
template void applySigmoidGate<float>(float* x, const float* gate,
                                       float scale, int size,
                                       cudaStream_t stream);
template void addPairPolicyLogits<float>(float* logits, const float* z,
                                       const float* u, float factor, int N,
                                       int pair_d_e, int stride,
                                       cudaStream_t stream);
// The three uses above coincide for float.
template void layerNormRows<float, float, float, float>(
    float* out, float* residual_out, const float* in, const float* bias,
    const float* skip, const float* gammas, const float* betas, int N, int C,
    float eps, float alpha, cudaStream_t stream);
template void addToResidual<float>(float* residual, const float* y,
                                   const float* bias, float alpha, int N, int C,
                                   cudaStream_t stream);
template void edgeDoorSoftmax<float>(float* logits, const float* bias, float* e,
                                     const float* doors, const float* o_e,
                                     float gate_scale, int N, int heads,
                                     int d_e, cudaStream_t stream);

template void genOffsetPointers<float>(float** offsets, int heads,
                                       int max_batch, int depth, int d_model,
                                       float* k, float* q, float* b1, float* v,
                                       float* b2, cudaStream_t stream);
template void genOffsetPointers<half>(half** offsets, int heads, int max_batch,
                                      int depth, int d_model, half* k, half* q,
                                      half* b1, half* v, half* b2,
                                      cudaStream_t stream);

#if LC0_CUDA_BF16_SUPPORTED
template void copyTypeConverted<__nv_bfloat16, float>(__nv_bfloat16* op,
                                                      float* ip, int N,
                                                      cudaStream_t stream);
template void copyTypeConverted<float, __nv_bfloat16>(float* op,
                                                      __nv_bfloat16* ip, int N,
                                                      cudaStream_t stream);
template void copyTypeConverted<__nv_bfloat16, __nv_bfloat16>(
    __nv_bfloat16* op, __nv_bfloat16* ip, int N, cudaStream_t stream);

template void batchNorm<__nv_bfloat16>(
    __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* skipInput, int N, int C, int H, int W, float* means,
    float* var_multipliers, ActivationFunction activation,
    cudaStream_t stream);

template void addVectors<__nv_bfloat16>(
    __nv_bfloat16* c, __nv_bfloat16* a, __nv_bfloat16* b, int size, int asize,
    int bsize, ActivationFunction act, cudaStream_t stream);
template void blendPolicyLogits<__nv_bfloat16>(
    __nv_bfloat16* main, const PolicyBlendHeads<__nv_bfloat16>& heads,
    float w_main, int count, cudaStream_t stream);

template void addVectorsHNC_NHC<__nv_bfloat16>(__nv_bfloat16* a,
                                               __nv_bfloat16* b, int N, int H,
                                               int C, cudaStream_t stream);

template void addBiasBatched<__nv_bfloat16>(
    __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* bias, int Batch, int N, int C,
    ActivationFunction activation, cudaStream_t stream);

template void addBiasBatched<__nv_bfloat16>(
    __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* bias, int Batch, int N, int C, int Nstride,
    ActivationFunction activation, cudaStream_t stream);

template void addBias_NCHW<__nv_bfloat16>(
    __nv_bfloat16* c, __nv_bfloat16* a, __nv_bfloat16* b, int N, int C, int H,
    int W, ActivationFunction activation, cudaStream_t stream);

template void globalAvgPool<__nv_bfloat16>(
    int N, int C, __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* prevLayerBias, bool nhwc, cudaStream_t stream);

template void expandPlanes_NHWC<__nv_bfloat16>(__nv_bfloat16* output,
                                               const uint64_t* masks,
                                               const __nv_bfloat16* values,
                                               int n, cudaStream_t stream);

template void expandPlanes_NCHW<__nv_bfloat16>(__nv_bfloat16* output,
                                               const uint64_t* masks,
                                               const __nv_bfloat16* values,
                                               int n, cudaStream_t stream);

template void globalScale<__nv_bfloat16>(
    int N, int C, __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* scaleBias, const __nv_bfloat16* prevLayerBias,
    bool nhwc, ActivationFunction activation, cudaStream_t stream);

template void PolicyMap<__nv_bfloat16>(
    int N, __nv_bfloat16* output, const __nv_bfloat16* input,
    const short* indices, int inputSize, int usedSize, int outputSize,
    cudaStream_t stream);

template void Softmax<__nv_bfloat16>(int N, int C, __nv_bfloat16* output,
                                     const __nv_bfloat16* input,
                                     const __nv_bfloat16* input2,
                                     cudaStream_t stream);

template void LayerNorm<__nv_bfloat16>(int N, int C, __nv_bfloat16* output,
                                       const __nv_bfloat16* input,
                                       const __nv_bfloat16* bias,
                                       const __nv_bfloat16* skip,
                                       const __nv_bfloat16* gammas,
                                       const __nv_bfloat16* betas, float ep,
                                       float alpha, ActivationFunction act,
                                       cudaStream_t stream);

template void ComputePromotionLogits<__nv_bfloat16>(
    int N, int C, __nv_bfloat16* output, const __nv_bfloat16* keys,
    const __nv_bfloat16* ppo, const __nv_bfloat16* policy_attn_logits,
    cudaStream_t stream);

template void convertNCHWtoNHWC<__nv_bfloat16, float>(
    __nv_bfloat16* output_tensor, const float* input_tensor, int Nin, int Cin,
    int Nout, int Cout, int H, int W, cudaStream_t stream);

template void convertNCHWtoNHWC<__nv_bfloat16, __nv_bfloat16>(
    __nv_bfloat16* output_tensor, const __nv_bfloat16* input_tensor, int Nin,
    int Cin, int Nout, int Cout, int H, int W, cudaStream_t stream);

template void inputPreprocessForAttentionBody<__nv_bfloat16>(
    __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* encoding, int N, int input_size, int encoding_size,
    bool is_pe_dense_embedding, cudaStream_t stream);

template void applyInputGating<__nv_bfloat16>(__nv_bfloat16* output,
                                             const __nv_bfloat16* input,
                                             const __nv_bfloat16* mult,
                                             const __nv_bfloat16* add, int N,
                                             int C, int output_size,
                                             cudaStream_t stream);

template void genOffsetPointers<__nv_bfloat16>(
    __nv_bfloat16** offsets, int heads, int max_batch, int depth, int d_model,
    __nv_bfloat16* k, __nv_bfloat16* q, __nv_bfloat16* b1, __nv_bfloat16* v,
    __nv_bfloat16* b2, cudaStream_t stream);

template void addBiasSwiGLU<__nv_bfloat16>(
    __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* bias, const __nv_bfloat16* gate, int N, int C,
    cudaStream_t stream);

template void computeAttackGraph<__nv_bfloat16>(
    uint64_t* bits, const __nv_bfloat16* planes, int N, int input_planes,
    cudaStream_t stream);
template void computePairStream<__nv_bfloat16>(__nv_bfloat16* z,
                                              const uint64_t* bits,
                                              const float* p_in,
                                              const float* t_off, int N,
                                              int pair_d_e,
                                              cudaStream_t stream);
template void addAttackGraphBias<__nv_bfloat16>(
    __nv_bfloat16* logits, const uint64_t* bits, const __nv_bfloat16* q,
    const __nv_bfloat16* k, const float* attack_w, const float* gate_q,
    const float* gate_k, int N, int heads, int depth, int d_model,
    bool accumulate, cudaStream_t stream);
template void applySigmoidGate<__nv_bfloat16>(__nv_bfloat16* x,
                                               const __nv_bfloat16* gate,
                                               float scale, int size,
                                               cudaStream_t stream);
template void addPairPolicyLogits<__nv_bfloat16>(
    __nv_bfloat16* logits, const __nv_bfloat16* z, const float* u, float factor,
    int N, int pair_d_e, int stride, cudaStream_t stream);
template void layerNormRows<__nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>(
    float* out, float* residual_out, const __nv_bfloat16* in,
    const __nv_bfloat16* bias, const __nv_bfloat16* skip,
    const __nv_bfloat16* gammas, const __nv_bfloat16* betas, int N, int C,
    float eps, float alpha, cudaStream_t stream);
template void layerNormRows<float, float, __nv_bfloat16, __nv_bfloat16>(
    __nv_bfloat16* out, float* residual_out, const float* in,
    const __nv_bfloat16* bias, const float* skip, const __nv_bfloat16* gammas,
    const __nv_bfloat16* betas, int N, int C, float eps, float alpha,
    cudaStream_t stream);
template void layerNormRows<__nv_bfloat16, float, __nv_bfloat16, __nv_bfloat16>(
    __nv_bfloat16* out, float* residual_out, const __nv_bfloat16* in,
    const __nv_bfloat16* bias, const float* skip, const __nv_bfloat16* gammas,
    const __nv_bfloat16* betas, int N, int C, float eps, float alpha,
    cudaStream_t stream);
template void addToResidual<__nv_bfloat16>(float* residual,
                                           const __nv_bfloat16* y,
                                           const __nv_bfloat16* bias,
                                           float alpha, int N, int C,
                                           cudaStream_t stream);
template void edgeDoorSoftmax<__nv_bfloat16>(__nv_bfloat16* logits,
                                             const __nv_bfloat16* bias,
                                             float* e, const float* doors,
                                             const float* o_e, float gate_scale,
                                             int N, int heads, int d_e,
                                             cudaStream_t stream);
#endif
}  // namespace cudnn_backend
}  // namespace lczero
