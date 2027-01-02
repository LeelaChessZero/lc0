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

// The kernels for the heads of a BT6 network (Bt6Outputs, bt6_layers.h).
#pragma once

#include <cstdint>

#include "neural/backends/cuda/int8_bt6.h"

namespace lczero {
namespace NS_BACKEND {

// What the first layer of all heads writes, for M rows (squares).
struct Bt6Embeddings {
  half* policy;  // [M][512]
  half* value;   // [2][max rows][128]: value, the value's error
  half* moves;   // [M][8]: moves left
};

// The policy from the embedding e of the 64 squares:
//   logit[i, j] = t_i . e_j + r_i + constant + pair . z[i, j]
// with t_i = e_i @ m^T + bias, r_i = row . e_i. The logits of the promotions to
// bishop, rook and queen have more: offset_c . e_j + shift_c.
struct Bt6PolicyWeights {
  // [32 steps][32 lanes]: offset_0, 1, 2, row and twelve rows of zeros as A
  // fragments of an m16n8k16.
  const uint4* rows;
  const uint16_t* moves;  // [1858]: where a move is in [64 * 64] [8][8][3]
  float scale;            // of the products, which are larger by 1 / scale
  float constant;
  float shift[3];
};

struct Bt6HiddenWeights {
  // The second layer of value, error and moves left, 128 outputs each, in
  // pieces of 256 inputs: [66][128][256]; its bias [3][128].
  const half* weight;
  const float* bias;
  // The last layer: [5][128], win, draw, loss, error, moves left; bias [5].
  const float* last;
  const float* last_bias;
};

// out = mish(x @ w^T + bias) for x [rows, 1024], w [784, 1024]: 512 columns for
// the policy, 128 for the value, 128 for its error, 8 for moves left. max_rows:
// so many rows x and out have.
void Bt6OutputsEmbedding(const Int8Device& device, int rows, int max_rows,
                         const half* x, const half* w, const half* bias,
                         const Bt6Embeddings& out, cudaStream_t stream);
// t = e @ m^T + bias, all [rows, 512]
void Bt6OutputsQuery(const Int8Device& device, int rows, const half* e,
                     const half* m, const half* bias, half* t,
                     cudaStream_t stream);
// pairs [N, 64, 64]: pair . z, from Bt6Board(). policy [N, 1858]
void Bt6OutputsPolicy(int N, const half* t, const half* e, const float* pairs,
                      const Bt6PolicyWeights& w, half* policy,
                      cudaStream_t stream);
// The sums over the pieces of the second layer's inputs, [N][66][128]; then
// what follows, [N][5]: win, draw, loss, error, moves left.
void Bt6OutputsHidden(const Int8Device& device, int N, int max_rows,
                      const Bt6Embeddings& x, const Bt6HiddenWeights& w,
                      float* sums, cudaStream_t stream);
void Bt6OutputsLast(int N, const float* sums, const Bt6HiddenWeights& w,
                    half* numbers, cudaStream_t stream);

}  // namespace NS_BACKEND
}  // namespace lczero
