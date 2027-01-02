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

// The rounded weights of a BT6 network for products of four bits (option
// nvfp4_file, see INT8.md): the file that comes with the network, and where the
// numbers of an operand lie on the GPU.
//
// The file: "LC0NVFP4"; uint32 version 1, number of blocks, 1; then the blocks,
// each with uint32 15, twice an order of the channels (uint16[1024]: 0, 1,
// ...), 1024 ones and 1024 numbers, minus the mean of the first and of the
// third layer's input, and four layers of 4096, 1024, 2048 and 1024 outputs:
// mean, factor, bias, scales, codes. "NORMROWS" and two Fp4RowGuess for each
// block. "EMBMEANS" and two means. All else is FP32.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define LC0_HOST_DEVICE __host__ __device__
#else
#define LC0_HOST_DEVICE
#endif

namespace lczero {

// The norms of the blocks need no kernels of their own. For the product behind
// a norm, x = (r - m) / s, with the mean m and the standard deviation s of a
// row of the residual stream r, the kernel that adds to r packs
//   y = z - s' unit mu,  z = r unit - m' unit
// where mu is the mean of x over many positions, by far the larger part of x,
// and
//   s' = ratio s0, m' = m0 + step s0
// are guesses from the row before the addition. The product knows s:
//   x = (y / unit + s' mu) / s, but for m' - m, which is next to nothing.
// The kernels compute z and y in FP16; unit, a power of two near 1 / s, keeps
// them in its range.
struct Fp4RowGuess {
  float ratio, step, unit;
};
struct Fp4File {
  // y = (x - mean) @ W^T + bias. Weight j, i is code * scale * factor[j], and a
  // scale is for 16 neighbours i.
  struct Layer {
    std::vector<float> mean;             // [k]
    std::vector<float> factor;           // [n]
    std::vector<float> bias;             // [n]
    std::vector<uint8_t> scales, codes;  // [n][k / 16], [n][k / 2]
  };
  struct Block {
    Layer heads;  // Q, K, V, gate
    Layer attention_out;
    Layer gated;  // the values, then the gates
    Layer gated_out;
    Fp4RowGuess guess[2];  // for the norms before the heads and the gated layer
  };
  std::vector<Block> blocks;
  // The means of the inputs of the input embedding's gated layer and of the
  // layer behind it, which are evaluated in INT8.
  std::vector<float> embedding_mean, embedding_out_mean;

  // Throws if it is not such a file.
  explicit Fp4File(const std::string& path);
  // Throws if the first block's attention_out and gated_out have little in
  // common with these weights of a network: then the file is for another one,
  // or for the same with its inner channels in another order.
  void CheckNetwork(const std::vector<float>& attention_out,
                    const std::vector<float>& gated_out) const;

 private:
  const std::string path_;
};

// Where the codes of a row from this channel on lie. Those of 128 channels are
// together for all M rows, 64 bytes each: so a product reads whole lines of the
// cache.
LC0_HOST_DEVICE inline size_t Fp4CodePlace(int M, size_t row, int channel) {
  return (static_cast<size_t>(channel / 128) * M + row) * 64 +
         channel % 128 / 2;
}
// Where the scale of a block lies, from the first of a chunk of 128 channels (8
// blocks) and a part of 64 rows on, 512 bytes. A product instruction takes four
// blocks for each of 16 rows of a, or of 8 rows of b: a word. It finds them in
// two lanes of a quad, or in one, and which is up to us. So every lane has
// other words, those of a chunk that it needs in 16 bytes: of rows of a that
// are 32 apart, or of rows of b.
LC0_HOST_DEVICE inline int Fp4ScalePlaceA(int row, int block) {
  return row % 16 * 32 + row / 16 % 2 * 16 + block / 4 * 8 + row / 32 * 4 +
         block % 4;
}
LC0_HOST_DEVICE inline int Fp4ScalePlaceB(int row, int block) {
  return row % 8 * 64 + row / 8 % 4 * 16 + block / 4 * 8 + row / 32 * 4 +
         block % 4;
}
}  // namespace lczero
