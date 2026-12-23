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

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

// The kernels of the INT8 path of the cuda-fp16 backend and their launchers
// (see INT8.md). They need sm_75 or newer.

#include "neural/backends/cuda/int8.h"
#include "neural/backends/cuda/int8_attention.cuh"
#include "neural/backends/cuda/int8_gemm.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

// A lane's part of a row of FP16 values: V vectors of eight channels, 32
// vectors apart, so that a warp loads 512 contiguous bytes at a time.
template <int V>
struct LaneRow {
  uint4 raw[V];
  __device__ __forceinline__ explicit LaneRow(const half* row) {
#pragma unroll
    for (int j = 0; j < V; ++j) {
      copyAs<uint4>(&raw[j], row + (j * 32 + threadIdx.x % 32) * 8);
    }
  }
  __device__ __forceinline__ float operator[](int i) const {
    return __half2float(reinterpret_cast<const half*>(raw)[i]);
  }
};

// Eight values as INT8. They need no clamp: the scale comes from the maximum of
// these very values.
__device__ __forceinline__ void store_codes(int8_t* dst, const float* v,
                                            float scale) {
  const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
  int8_t codes[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) codes[i] = __float2int_rn(v[i] * inv);
  copyAs<uint2>(dst, codes);
}

// Calibration: sum[c] += sum over the rows of the INT8 tensor [rows, K] of a
// GEMM with M rows.
__global__ void column_sum_kernel(const int8_t* codes, const float* scale,
                                  int rows, int M, int K, float* sum) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  float s = 0.0f;
  for (int r = 0; r < rows; ++r) {
    s += codes[Int8Offset(kCpAsync, r, c, M, K)] *
         scale[static_cast<size_t>(c / kChunk) * M + r];
  }
  sum[c] += s;
}

// LayerNorm and the INT8 input of the next GEMM, for the C = 32 E channels of
// each row:
//   x = LayerNorm(x * alpha + skip) * gammas + betas, in place
//   codes [M, C], scale [C / 128, M] = INT8 form of x - mu
// Without gammas only the second step is done, without codes only the first.
// One warp per row, so its statistics and maxima are warp reductions.
constexpr int kLayerNormRows = 8;  // per thread block
template <int E>
__global__ void layer_norm_int8_kernel(
    int N, half* x, const half* __restrict__ skip,
    const half* __restrict__ gammas, const half* __restrict__ betas, float eps,
    float alpha, const half* __restrict__ mu, int8_t* __restrict__ codes,
    float* __restrict__ scale, int M, bool row_scale) {
  constexpr int C = E * 32;
  constexpr int V = E / 8;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kLayerNormRows + threadIdx.x / 32;
  if (n >= N) return;
  x += static_cast<size_t>(n) * C;
  const LaneRow<V> in(x);
  float val[E];
  if (gammas == nullptr) {
#pragma unroll
    for (int i = 0; i < E; ++i) val[i] = in[i];
  } else {
    // All are requested before anything is computed.
    const LaneRow<V> add(skip + static_cast<size_t>(n) * C);
    const LaneRow<V> gamma(gammas), beta(betas);
    float sum = 0.0f, squares = 0.0f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
      val[i] = __fmaf_rn(in[i], alpha, add[i]);
      sum += val[i];
      squares = __fmaf_rn(val[i], val[i], squares);
    }
    const float mean = warpReduce(sum) * (1.0f / C);
    const float var =
        fmaxf(__fmaf_rn(-mean, mean, warpReduce(squares) * (1.0f / C)), 0.0f);
    const float rs = rsqrtf(var + eps);
#pragma unroll
    for (int j = 0; j < V; ++j) {
      half h[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int e = 8 * j + i;
        val[e] = __fmaf_rn((val[e] - mean) * rs, gamma[e], beta[e]);
        h[i] = __float2half_rn(val[e]);
      }
      copyAs<uint4>(x + (j * 32 + lane) * 8, h);
    }
  }
  if (codes == nullptr) return;

  // Vector j of a lane lies in the 128 channels 2 j (lanes 0 to 15) or 2 j + 1
  // (the others), whose maximum is a reduction over half a warp.
  const LaneRow<V> center(mu);
  float top[V] = {};
#pragma unroll
  for (int i = 0; i < E; ++i) {
    val[i] -= center[i];
    top[i / 8] = fmaxf(top[i / 8], fabsf(val[i]));
  }
#pragma unroll
  for (int j = 0; j < V; ++j) {
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
      top[j] = fmaxf(top[j], __shfl_xor_sync(0xffffffffu, top[j], d));
    }
  }
  if (row_scale) {
#pragma unroll
    for (int j = 1; j < V; ++j) top[0] = fmaxf(top[0], top[j]);
    top[0] = fmaxf(top[0], __shfl_xor_sync(0xffffffffu, top[0], 16));
#pragma unroll
    for (int j = 1; j < V; ++j) top[j] = top[0];
  }
#pragma unroll
  for (int j = 0; j < V; ++j) {
    const float s = top[j] * (1.0f / 127.0f);
    if (lane % 16 == 0) {
      scale[static_cast<size_t>(2 * j + lane / 16) * M + n] = s;
    }
    store_codes(codes + Int8Offset(kCpAsync, n, (j * 32 + lane) * 8, M, C),
                &val[8 * j], s);
  }
}

// LayerNorm(activation(in + bias)) * gammas + betas for the C channels of each
// row: to out, or if codes != null as INT8 with mu subtracted, codes [M, 256]
// and scale [2, M] with 256 channels per row. One thread block per row and
// eight channels per thread, so that a warp has one row of the INT8 output.
// For such tensors it takes less than half the time of LayerNorm() in
// common_kernels.cu.
__global__ void smolgen_layer_norm_kernel(
    int C, half* __restrict__ out, const half* __restrict__ in,
    const half* __restrict__ bias, const half* __restrict__ gammas,
    const half* __restrict__ betas, ActivationFunction activation,
    const half* __restrict__ mu, int8_t* __restrict__ codes,
    float* __restrict__ scale, int M) {
  __shared__ float parts[2][32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  // The first of the 256 channels of a warp.
  const int first = warp * 256;
  const auto mean = [&](float x, float* part) {
    x = warpReduce(x);
    if (lane == 0) part[warp] = x;
    __syncthreads();
    x = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) x += part[w];
    return x / C;
  };

  const size_t row = static_cast<size_t>(blockIdx.x) * C;
  const LaneRow<1> x(in + row + first), b(bias + first);
  const LaneRow<1> gamma(gammas + first), beta(betas + first);
  float v[8];
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = activate(x[i] + b[i], activation);
    s += v[i];
  }
  const float m = mean(s, parts[0]);
  s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] -= m;
    s += v[i] * v[i];
  }
  const float rs = rsqrtf(mean(s, parts[1]) + 1e-3f);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = v[i] * rs * gamma[i] + beta[i];
  if (codes == nullptr) {
    half y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = __float2half_rn(v[i]);
    copyAs<uint4>(out + row + first + lane * 8, y);
    return;
  }
  const LaneRow<1> center(mu);
  float top = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] -= center[i];
    top = fmaxf(top, fabsf(v[i]));
  }
  s = warpMax(top) * (1.0f / 127.0f);
  const int n = blockIdx.x * (C / 256) + warp;
  if (lane < 2) scale[static_cast<size_t>(lane) * M + n] = s;
  store_codes(codes + Int8Offset(kCpAsync, n, lane * 8, M, 256), v, s);
}

// ---- launchers -------------------------------------------------------------

// The rows of a GEMM that computes `rows` rows. Those beyond hold stale data,
// and what comes out for them is not read.
int PadRows(int rows) { return DivUp(rows, 128) * 128; }

// Launches a GEMM kernel, for 128 or 64 rows per tile, on the layer's output of
// `rows` rows and n / slabs columns. If tiles of 64 rows leave a quarter of the
// SMs free they are faster: more thread blocks with less work each.
// `args`: the kernel's arguments behind those that all GEMM kernels share.
template <class... Params, class... Args>
void LaunchGemm(void (*kernel128)(Params...), void (*kernel64)(Params...),
                const Int8Device& device, const Int8Tensor& a,
                const Int8Dense& layer, int slabs, int rows,
                cudaStream_t stream, Args... args) {
  int blocks = layer.n / slabs / kTile * (PadRows(rows) / 128);
  const bool small = 2 * blocks <= device.sms * 3 / 4;
  if (small) {
    blocks *= 2;
  } else if (device.cp_async && slabs == 1) {
    // These blocks compute several tiles each. There are as many as finish in
    // the number of rounds that one block per SM needs. A block takes a whole
    // SM. If a GEMM took them all, the kernels of the two halves of a batch
    // (Int8Body::Eval) could not run side by side.
    blocks = DivUp(blocks, DivUp(blocks, device.sms));
    if (blocks == device.sms) blocks -= blocks * 3 / 16;
  }
  const auto kernel = small ? kernel64 : kernel128;
  const int bytes = SmemBytes(device.cp_async);
  ReportCUDAErrors(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  kernel<<<blocks, small ? 128 : 256, bytes, stream>>>(
      a.codes, layer.weight.get(), a.scale, layer.weight_scale.get(),
      layer.bias.get(), PadRows(rows), layer.n, layer.k, args...);
  ReportCUDAErrors(cudaGetLastError());
}

}  // namespace int8

using namespace int8;

Int8Device Int8GetDevice() {
  Int8Device device;
  int index;
  ReportCUDAErrors(cudaGetDevice(&index));
  ReportCUDAErrors(cudaDeviceGetAttribute(
      &device.sms, cudaDevAttrMultiProcessorCount, index));
  // A build can hold the kernels for several architectures; this is that of
  // the code which the device runs, __CUDA_ARCH__ / 10.
  cudaFuncAttributes attributes;
  ReportCUDAErrors(cudaFuncGetAttributes(&attributes, column_sum_kernel));
  device.cp_async = attributes.ptxVersion >= 80;
  return device;
}

void Int8ColumnSum(const Int8Tensor& x, int rows, int k, float* sum,
                   cudaStream_t stream) {
  column_sum_kernel<<<k / 128, 128, 0, stream>>>(x.codes, x.scale, rows,
                                                 PadRows(rows), k, sum);
  ReportCUDAErrors(cudaGetLastError());
}

void Int8Gemm(const Int8Device& device, const Int8Tensor& a,
              const Int8Dense& layer, half* out, int rows,
              cudaStream_t stream) {
  if (layer.row_scale) {
    LaunchGemm(gemm_fp16_kernel<128, true>, gemm_fp16_kernel<64, true>, device,
               a, layer, 1, rows, stream, out);
  } else {
    LaunchGemm(gemm_fp16_kernel<128, false>, gemm_fp16_kernel<64, false>,
               device, a, layer, 1, rows, stream, out);
  }
}

void Int8GemmMish(const Int8Device& device, const Int8Tensor& a,
                  const Int8Dense& layer, const Int8Dense& next,
                  const Int8Tensor& out, int rows, cudaStream_t stream) {
  LaunchGemm(gemm_mish_int8_kernel<128>, gemm_mish_int8_kernel<64>, device, a,
             layer, 1, rows, stream, next.mu.get(), out.codes, out.scale);
}

void Int8Attention(const Int8Device& device, const Int8Tensor& a,
                   const Int8Dense& kqv, const half* smolgen,
                   const Int8Dense& next, const Int8Tensor& out, int rows,
                   cudaStream_t stream) {
  LaunchGemm(attention_int8_kernel<128>, attention_int8_kernel<64>, device, a,
             kqv, 3, rows, stream, smolgen, next.mu.get(), out.codes,
             out.scale);
}

void Int8LayerNorm(int rows, int c, half* x, const half* skip,
                   const half* gammas, const half* betas, float eps,
                   float alpha, const Int8Dense* next, const Int8Tensor& out,
                   cudaStream_t stream) {
  const auto kernel = c == 1024  ? layer_norm_int8_kernel<32>
                      : c == 768 ? layer_norm_int8_kernel<24>
                                 : layer_norm_int8_kernel<16>;
  kernel<<<DivUp(rows, kLayerNormRows), kLayerNormRows * 32, 0, stream>>>(
      rows, x, skip, gammas, betas, eps, alpha, next ? next->mu.get() : nullptr,
      next ? out.codes : nullptr, out.scale, PadRows(rows),
      next && next->row_scale);
  ReportCUDAErrors(cudaGetLastError());
}

void Int8SmolgenLayerNorm(int rows, int c, half* out, const half* in,
                          const half* bias, const half* gammas,
                          const half* betas, ActivationFunction activation,
                          const Int8Dense* next, const Int8Tensor& q,
                          cudaStream_t stream) {
  smolgen_layer_norm_kernel<<<rows, c / 8, 0, stream>>>(
      c, out, in, bias, gammas, betas, activation,
      next ? next->mu.get() : nullptr, next ? q.codes : nullptr, q.scale,
      PadRows(rows * (c / 256)));
  ReportCUDAErrors(cudaGetLastError());
}

}  // namespace NS_BACKEND
}  // namespace lczero
