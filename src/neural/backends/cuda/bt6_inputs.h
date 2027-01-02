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

// The kernels for the input of a BT6 network (Bt6Inputs, bt6_layers.h).
#pragma once

#include <cstdint>

#include "neural/backends/cuda/int8_bt6.h"

namespace lczero {
namespace NS_BACKEND {

constexpr int kBt6Planes = 112;
constexpr int kBt6PiecePlanes = 12;  // of the position itself, the first ones
constexpr int kBt6AuxPlanes = 8;     // the last ones, which have values
constexpr int kBt6UnitPlanes = kBt6Planes - kBt6AuxPlanes;
constexpr int kBt6InputGroup =
    64;  // positions that go through a kernel together

// The first two layers of the input embedding are linear, and the first one
// reads nothing but the pieces on the board. So together they are a sum of rows
// of a table, one for each piece on its square, and of the second layer's own
// rows, one for each plane that is set on the square of the output:
//   h[n, s] = bias[s] + sum over the pieces (p, q) of n of row[s, 12 q + p]
//                     + sum over the planes p of n on s of row[s, 768 + p]
//                     + sum over the last planes of n of value * aux
// with 1024 channels for each square s. The rows are INT8 with a scale for each
// square s and channel; channels come in chunks of 128.
constexpr int kBt6InputRows = 64 * kBt6PiecePlanes + kBt6UnitPlanes;
struct Bt6InputWeights {
  const int8_t* rows;  // [64 squares][8 chunks][kBt6InputRows][128]
  const float* scale;  // [64][1024]
  // [16][32 lanes][2]: for 64 channels the rows of the last planes as the B
  // fragments of eight m16n8k16, of which the first two registers of a lane are
  // for the even and the odd ones of 16 channels, and so on; without those of
  // the planes 8 to 15, which are not there.
  const uint4* aux;
  const float* bias;  // [64][1024]
};

// who[group][square][plane]: a bit for each of the group's positions that have
// the plane set on the square. masks [N, 112].
void Bt6InputBits(int N, const uint64_t* masks, uint64_t* who,
                  cudaStream_t stream);

// h [N, 64, 1024]. values [N, 112]: those of the planes, which count for the
// last eight; the others are ones where they are set.
void Bt6InputSum(const Int8Device& device, int N, const uint64_t* who,
                 const half* values, const Bt6InputWeights& w, half* h,
                 cudaStream_t stream);

// Copies between the GPU and pinned memory of the host by a kernel, which is
// sooner done than by the GPU's copy engines, for the few KB of a position.
void Bt6CopyBytes(void* to, const void* from, size_t bytes,
                  cudaStream_t stream);

// What the blocks and the policy need from the board of a position: the list of
// the square pairs (i, j) with attack-graph channels, the seed of the edge
// stream and the pair stream's part of the policy. `offset` stands for the 225
// differences between two squares.
struct Bt6BoardWeights {
  // The pair stream: a row for each channel and each offset, the values of a
  // pair without channels in FP16, and the weights for the policy.
  const float* pair_in;      // [34][16]
  const float* pair_offset;  // [225][16]
  const half* pair_plain;    // [225][16]
  const float* policy;       // [16]
  // The same for the seed of the edge stream.
  const float* edge_in;
  const float* edge_offset;
  const half* edge_plain;
};
// masks [N, 112]; e [N, 64, 64, 16] and its INT8 form; policy [N, 64, 64]:
// w.policy . z[i, j].
void Bt6Board(const Int8Device& device, int N, const uint64_t* masks,
              const Bt6BoardWeights& w, const Bt6PairList& list, half* e,
              const Bt6Edge& edge, float* policy, cudaStream_t stream);

}  // namespace NS_BACKEND
}  // namespace lczero
