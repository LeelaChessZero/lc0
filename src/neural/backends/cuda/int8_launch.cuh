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

// What the files with INT8 kernels share besides the GEMM.
#pragma once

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

constexpr int kLayerNormRows = 8;  // per thread block of a LayerNorm

// The rows of a GEMM that computes `rows` rows. Those beyond hold stale data,
// and what comes out for them is not read.
inline int PadRows(int rows) { return DivUp(rows, 128) * 128; }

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
}  // namespace NS_BACKEND
}  // namespace lczero
