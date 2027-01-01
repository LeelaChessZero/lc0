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

// The large products of a BT6 network with NVFP4 operands (nvfp4_file, see
// INT8.md): the operands and the kernels. They need compute capability 12.0.
#pragma once

#include "neural/backends/cuda/fp4_file.h"
#include "neural/backends/cuda/int8_bt6.h"

namespace lczero {
namespace NS_BACKEND {

// An activation: x[r, c] ~ code * scale (fp4_math.cuh).
struct Fp4Tensor {
  uint8_t* codes;   // [k / 128][rows][64], see Fp4CodePlace()
  uint8_t* scales;  // [k / 128][rows / 64][512], see Fp4ScalePlaceA()
};

// y = (x - mu) @ W^T + bias. Weight j, i is code * scale * factor[j].
struct Fp4Dense {
  int n = 0;  // outputs
  int k = 0;  // inputs
  DevicePtr<uint8_t> codes, scales;
  DevicePtr<float> factor;  // [n]
  DevicePtr<half> mu;       // [k]
  DevicePtr<half> bias;     // [n]
};

// For a row the numbers -m' unit and -s' unit of its guess (Fp4RowGuess).
struct alignas(4) Fp4RowOffsets {
  half mean, sd;
};

// See Fp4RowGuess: what a kernel that packs r needs.
struct Fp4Pack {
  Fp4RowOffsets* offsets;  // [rows]
  const half* mu;          // [1024]
  half2* parts;  // [8][rows]: the sums of z and of z^2 over 128 channels
  half2* rows;   // [rows]: set to zero
  Fp4Tensor out;
  float unit;
};
// And what the product needs, which does the rest of the norm. Its first blocks
// only finish the rows: from the sums they find m and s.
struct Fp4RowNorm {
  const Fp4RowOffsets* offsets;  // with which its input was packed
  const half2* parts;
  half2* rows;  // [rows]: 1 / (s unit) and s' / s - 1; zero: not yet there
  const half* shift;  // [n]: W mu
  float unit, eps;
  // For the kernel that packs the next input the offsets for its guess.
  Fp4RowOffsets* next_offsets;
  Fp4RowGuess next;
};

// What follows works on `rows` rows and may write to the ones after them, up to
// a multiple of 128.

// Packs r as it is, for the product behind it. Here pack.offsets is an output:
// those for the rows' own m and s.
void Bt6Pack(const Int8Device& device, int rows, const half* r,
             const Fp4Pack& pack, float eps, cudaStream_t stream);
// out = layer(norm), the heads
void Bt6GemmHeads(const Int8Device& device, const Fp4Tensor& a,
                  const Fp4Dense& layer, const Fp4RowNorm& norm,
                  const Bt6Heads& out, int rows, cudaStream_t stream);
// out = the attention; logits [N, 32, 64, 64] or null
void Bt6Attention(int N, const Bt6Heads& heads, const Bt6PairList& pairs,
                  const Bt6Edge& edge, const Bt6AttentionWeights& w,
                  const Fp4Dense& next, const Fp4Tensor& out, half* logits,
                  cudaStream_t stream);
// The tiles of these two have 256 x 128 or 128 x 256 outputs. If that leaves
// SMs without work, they are cut in 2 or 4 pieces, which takes less time for
// more traffic: share is how much of the GPU a kernel may have for that. The
// same bits.
//
// r += layer(a); and packs r for the next product, if there is a pack.
void Bt6GemmResidual(const Int8Device& device, const Fp4Tensor& a,
                     const Fp4Dense& layer, half* r, const Fp4Pack* pack,
                     int rows, float share, cudaStream_t stream);
// out = (x @ w^T + bias) * sigmoid(x @ g^T) for the norm x. The layer's rows
// are 32 of w, 32 of g, the next 32 of w, ...
void Bt6GemmGated(const Int8Device& device, const Fp4Tensor& a,
                  const Fp4Dense& layer, const Fp4RowNorm& norm,
                  const Fp4Dense& next, const Fp4Tensor& out, int rows,
                  float share, cudaStream_t stream);

}  // namespace NS_BACKEND
}  // namespace lczero
