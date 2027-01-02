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

// INT8 path of the cuda-fp16 backend (backend option int8=true): tensors,
// layers and the launchers of the kernels. See INT8.md.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "neural/backends/cuda/cuda_common.h"
#include "neural/tables/activation_function.h"

namespace lczero {
namespace NS_BACKEND {

struct CudaDeleter {
  void operator()(void* p) const { ReportCUDAErrors(cudaFree(p)); }
};
template <typename T>
using DevicePtr = std::unique_ptr<T, CudaDeleter>;

struct Int8Device {
  // Whether its kernels have cp.async (sm_80 and newer), which decides how the
  // GEMMs load their operands.
  bool cp_async;
  int sms;
};

// Where element (row, col) of an INT8 matrix [rows, k] lies: in row-major
// order, or without cp.async in pieces of 64 columns, [k / 64][rows][64], so
// that a warp can load a piece of eight rows as whole cache lines.
__host__ __device__ inline size_t Int8Offset(bool cp_async, size_t row,
                                             size_t col, int rows, int k) {
  return cp_async ? row * k + col : (col / 64 * rows + row) * 64 + col % 64;
}

// An INT8 activation: x[r, c] ~ codes[r, c] * scale[c / 128, r].
struct Int8Tensor {
  int8_t* codes = nullptr;  // [rows, k]
  float* scale = nullptr;   // [k / 128, rows]
};

// A dense layer y = x @ W^T + b evaluated as
//   y = (x - mu) @ Wq^T + bias,   bias = b + mu @ W^T
// where mu is the mean of the layer's input, measured at load: what produces x
// subtracts it before it quantizes, so that the int8 range covers the spread
// of x and not its offset.
struct Int8Dense {
  int n = 0;  // outputs
  int k = 0;  // inputs
  // Whether the input has one scale per row or one per (row, 128 inputs).
  bool row_scale = false;
  DevicePtr<int8_t> weight;       // [n, k]
  DevicePtr<float> weight_scale;  // [n]: w[j, i] ~ weight[j, i] * scale[j]
  DevicePtr<half> mu;             // [k], zero until Calibrate()
  DevicePtr<half> bias;           // [n]
  DevicePtr<float> input_sum;     // [k], over input_rows rows; until then
  int input_rows = 0;

  // w is [n, k], b may be empty.
  void Init(const Int8Device& device, const std::vector<float>& w,
            const std::vector<float>& b, int inputs, bool per_row);
  void Calibrate(const std::vector<float>& w, const std::vector<float>& b);
};

// The current device.
Int8Device Int8GetDevice();

// What follows works on `rows` rows and may write to the ones after them, up to
// a multiple of 128. An INT8 output is the input of the layer `next`, which
// knows its mu and what scales it wants.

// sum[c] += sum over the rows of x [rows, k].
void Int8ColumnSum(const Int8Tensor& x, int rows, int k, float* sum,
                   cudaStream_t stream);

// out = layer(a) in FP16
void Int8Gemm(const Int8Device& device, const Int8Tensor& a,
              const Int8Dense& layer, half* out, int rows, cudaStream_t stream);

// out = mish(layer(a))
void Int8GemmMish(const Int8Device& device, const Int8Tensor& a,
                  const Int8Dense& layer, const Int8Dense& next,
                  const Int8Tensor& out, int rows, cudaStream_t stream);

// out = softmax(Q K^T / sqrt(32) + smolgen) V with [K, Q, V] = kqv(a), for 64
// tokens (rows) per position and a head depth of 32. smolgen is [positions,
// heads, 64, 64].
void Int8Attention(const Int8Device& device, const Int8Tensor& a,
                   const Int8Dense& kqv, const half* smolgen,
                   const Int8Dense& next, const Int8Tensor& out, int rows,
                   cudaStream_t stream);

// x = LayerNorm(x * alpha + skip) * gammas + betas for c = 512, 768 or 1024
// channels, in place, and out = x. Without gammas only the latter; without
// next only the former.
void Int8LayerNorm(int rows, int c, half* x, const half* skip,
                   const half* gammas, const half* betas, float eps,
                   float alpha, const Int8Dense* next, const Int8Tensor& out,
                   cudaStream_t stream);

// LayerNorm(activation(in + bias)) * gammas + betas for the c <= 8192 channels
// of smolgen's hidden layers: to out, or with next to q, as rows of 256.
void Int8SmolgenLayerNorm(int rows, int c, half* out, const half* in,
                          const half* bias, const half* gammas,
                          const half* betas, ActivationFunction activation,
                          const Int8Dense* next, const Int8Tensor& q,
                          cudaStream_t stream);

}  // namespace NS_BACKEND
}  // namespace lczero
