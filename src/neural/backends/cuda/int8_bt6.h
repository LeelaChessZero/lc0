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

// The kernels of the INT8 path for BT6 networks (see INT8.md).
#pragma once

#include "neural/backends/cuda/int8.h"

namespace lczero {
namespace NS_BACKEND {

constexpr int kBt6EdgeWidth = 16;
// Of a position's list. The longest one that a search over legal material
// found, with 18 queens, has 1,072 pairs. More would be left out.
constexpr int kBt6MaxPairs = 1120;

// The square pairs (i, j) of each position with attack-graph channels. They are
// numbered in the order of i.
struct Bt6PairList {
  // [N][kBt6MaxPairs]: x: the channels 0 to 31; y: the last two, i from bit 2,
  // j from bit 8, the pair's number from bit 14. Those with the most channels
  // come first: the lanes of a warp then have about as many each.
  uint2* pairs;
  int* end;  // [N][8]: where the numbers of i < 8, i < 16, ... end
  // The pair stream minus that of a pair without channels, as the A fragments
  // of an m16n8k16 for each 16 pairs: [N][kBt6MaxPairs / 16][32 lanes].
  uint4* deltas;
};

// Q, K, V and the output gate (the parts 0 to 3) of all heads as INT8, with a
// scale per position, head and part.
struct Bt6Heads {
  int8_t* codes;  // [N][4 parts][32 heads][64][32]
  float* scale;   // [N][32 heads][4 parts]
};
// Output c of the 32 that a layer computes for a head goes to this place in a
// row: the four that a lane has for n and n + 1 (c = 8 n + 2 q, + 1) are one
// word there. The layer's outputs are permuted, which gives the natural order.
constexpr int Bt6HeadOrder(int c) {
  return c / 16 * 16 + c % 8 / 2 * 4 + c / 8 % 2 * 2 + c % 2;
}

// The attention weights of an encoder block besides those of Q, K, V and the
// gate (int8_bt6_fragments.h). What adds to the logits is times log2(e), as
// they become powers of two.
constexpr int kBt6DoorWeights = 52;
constexpr float kBt6AttackUnit = 1024.0f;
struct Bt6AttentionWeights {
  // [32][kBt6DoorWeights]: t_edge E, M and G / 2 [16 each], the bias of G / 2,
  // t_node / sqrt(32).
  const float* doors;
  // pair . Z0 for a difference of ranks from -7 and files from 7 down to -7;
  // the second copy begins with the second file, for loads of two at any place.
  const half* offset;  // [32][15][2][16]
  const uint2* gate;   // [32][Q, K][5][32]: B fragments for 8 channels each
  // [32][Q, K][5][4][4]: the scales of two channels, times kBt6AttackUnit, and
  // their biases.
  const half* attack;
  const uint2* pair;  // [4][32]: B fragments, the pair weights of 8 heads
};

// The edge state as INT8.
struct Bt6Edge {
  // [N][8 of i / 8][8 of j / 8][words 0, 1 | 2, 3][their second][j % 2][i % 8]
  // [4 of j % 8 / 2]: words of four channels, so that two ldmatrix hand a lane
  // the A fragments with its two pairs.
  uint32_t* codes;
  float* scale;  // [N][16]
};

// The weights of an update of the edge stream as fragments of m16n8k16s, 32
// lanes each (int8_bt6_fragments.h).
struct Bt6EdgeWeights {
  const uint4* o_e;       // [2]: A, 16 channels x 32 heads
  const uint4* tri_in;    // [3]: A, v_in, v_out, attention logits x 16 channels
  const float* tri_bias;  // [16]
  const uint4* tri_o;     // [2]: B, 2 x 16 inputs for 8 channels
  const uint4* ffn_in;    // [8]: B, 2 x 16 inputs for 8 hidden units
  const float* ffn_bias;  // [64]
  const uint4* ffn_out;   // [4]: B, 16 hidden units for 2 x 8 channels
};

struct Bt6NormWeights {
  const float* gammas;  // [1024]
  const float* betas;   // [1024], minus the mu of the layer that reads the norm
};

// What follows the first layer of the input embedding, in FP16.
struct Bt6EmbeddingWeights {
  const half* bias;  // [1024], of that layer
  const half* gammas;
  const half* betas;
  const half* mult;  // [64][1024]: the input gating
  const half* add;
};

// x = LayerNorm(mish(x + bias)) * mult + add, for rows of 64 squares, and in q
// minus the mean of the layer `next`.
void Bt6Embedding(int rows, half* x, const Bt6EmbeddingWeights& w, float eps,
                  const Int8Dense& next, const Int8Tensor& q,
                  cudaStream_t stream);

// The list for the channels `bits` [N, 64, 64] and the pair stream z [N, 64,
// 64, 16]; z0 [225, 16]: z of a pair without channels.
void Bt6Pairs(int N, const uint64_t* bits, const half* z, const half* z0,
              const Bt6PairList& list, cudaStream_t stream);

// out = e [N, 64, 64, 16] in INT8
void Bt6EdgeCodes(int N, const half* e, const Bt6Edge& out,
                  cudaStream_t stream);

// x in FP16, or if it is null q in INT8 = the norm of r
void Bt6Norm(const Int8Device& device, int rows, const half* r,
             const Bt6NormWeights& w, float eps, half* x, const Int8Tensor& q,
             cudaStream_t stream);

// out = layer(a), the heads, for row-scaled a
void Bt6GemmHeads(const Int8Device& device, const Int8Tensor& a,
                  const Int8Dense& layer, const Bt6Heads& out, int rows,
                  cudaStream_t stream);

// r [rows, 1024] += layer(a)
void Bt6GemmResidual(const Int8Device& device, const Int8Tensor& a,
                     const Int8Dense& layer, half* r, int rows,
                     cudaStream_t stream);

// The update of the edge stream after a block with the given logits: e [N, 64,
// 64, 16] in place, and its INT8 form.
size_t Bt6EdgeScratchBytes(int N);
void Bt6EdgeUpdate(int N, half* e, const half* logits, const Bt6EdgeWeights& w,
                   const Bt6Edge& out, void* scratch, cudaStream_t stream);

// sum[c] += the sum over the rows of x [rows, C]
void Bt6ColumnSum(const half* x, int rows, int C, float* sum,
                  cudaStream_t stream);

// out = the attention; logits [N, 32, 64, 64] or null
void Bt6Attention(int N, const Bt6Heads& heads, const Bt6PairList& pairs,
                  const Bt6Edge& edge, const Bt6AttentionWeights& w,
                  const Int8Dense& next, const Int8Tensor& out, half* logits,
                  cudaStream_t stream);

// out = (x @ w^T + bias) * sigmoid(x @ g^T). The layer's rows are 32 of w, 32
// of g, the next 32 of w, ...
void Bt6GemmGated(const Int8Device& device, const Int8Tensor& a,
                  const Int8Dense& layer, const Int8Dense& next,
                  const Int8Tensor& out, int rows, cudaStream_t stream);

}  // namespace NS_BACKEND
}  // namespace lczero
