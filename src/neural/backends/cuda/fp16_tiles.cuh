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

// Products of FP16 matrices on the tensor cores, as those of
// int8_bt6_gemm.cuh.
#pragma once

#include "neural/backends/cuda/int8_bt6_math.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace fp16 {

using namespace int8;

// c += a b^T for 16 rows, 8 columns and 16 channels, sums in FP16 too: with
// sums in FP32 (mma_f16()) the tensor cores of some GPUs have half the rate.
// c[0]: row lane / 4, columns 2 (lane % 4) and the next; c[1]: the row 8 below.
__device__ __forceinline__ void mma_half(uint32_t (&c)[2],
                                         const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

constexpr int kStageChannels = 64;
constexpr int kStageRowBytes = kStageChannels * 2;
constexpr int kTilesSmem = 98304;

// Tiles of kRows x kCols of a product of rows a and columns b with K channels.
// Each of a block's eight warps has a quarter of the rows and half of the
// columns, kM x kN MMAs of 16 rows and 8 columns. Origin says for tile j of the
// block where its first elements of a and b are, and how many values the rows
// of a are apart; those of b are b_step.
//
// The operands come 64 channels at a time through stages in shared memory. All
// that a warp does between its MMAs is done while other MMAs run: it takes the
// operands of a step from shared memory before the MMAs of the step before, and
// of the two warps that share a tensor core one copies the next operands before
// its MMAs, the other one after them.
template <int kRows, int kCols, class Origin>
struct HalfTiles {
  static constexpr int kPartRows = kRows / 4;
  static constexpr int kPartCols = kCols / 2;
  static constexpr int kM = kPartRows / 16;
  static constexpr int kN = kPartCols / 8;
  static constexpr int kLines = kRows + kCols;
  static constexpr int kStageBytes = kLines * kStageRowBytes;
  static constexpr int kStages = kLines <= 256 ? 3 : 2;
  static_assert(kRows % 64 == 0 && kCols % 16 == 0);
  static_assert(kStages * kStageBytes <= kTilesSmem);
  using Sum = uint32_t[kM][kN][2];
  struct Fragments {
    uint32_t a[kM][4], b[kN][2];
  };

  const Origin& origin;
  const size_t b_step;
  const int chunks, tiles;
  uint8_t* const smem;
  // The chunk that fetch() copies next: its tile, the chunks from it to the
  // tile's end, this thread's first vectors of it; and the stage for it.
  int tile = 0;
  int left = 0;
  const half *a_src, *b_src;
  size_t a_step;
  int to = 0;
  int from = 0;  // the stage of the chunk whose products are next

  __device__ __forceinline__ HalfTiles(const Origin& origin, size_t b_step,
                                       int K, int tiles, uint8_t* smem)
      : origin(origin),
        b_step(b_step),
        chunks(K / kStageChannels),
        tiles(tiles),
        smem(smem) {
#pragma unroll
    for (int i = 0; i < kStages; ++i) fetch();
  }
  __device__ static __forceinline__ int next(int stage) {
    return stage == kStages - 1 ? 0 : stage + 1;
  }
  // Byte i of a stage: in other memory banks for the eight rows that an
  // ldmatrix reads together.
  __device__ __forceinline__ uint8_t* at(int stage, int i) const {
    return smem + stage * kStageBytes + (i ^ (i & 896) >> 3);
  }
  // Each thread copies vectors of 16 bytes, from every 32nd row.
  __device__ __forceinline__ void fetch() {
    if (left == 0 && tile < tiles) {
      const half *a, *b;
      origin(tile, a, b, a_step);
      const int line = threadIdx.x / 8;
      a_src = a + line * a_step + threadIdx.x % 8 * 8;
      b_src = b + line * b_step + threadIdx.x % 8 * 8;
      left = chunks;
      ++tile;
    }
    if (left > 0) {
      uint8_t* dst = at(to, threadIdx.x * 16);
#pragma unroll
      for (int i = 0; i < kRows / 32; ++i) {
        async_copy16(dst + i * 32 * kStageRowBytes, a_src + i * 32 * a_step);
      }
#pragma unroll
      for (int i = 0; i < kCols / 32; ++i) {
        async_copy16(dst + (kRows + i * 32) * kStageRowBytes,
                     b_src + i * 32 * b_step);
      }
      if (kCols % 32 != 0 && threadIdx.x / 8 < kCols % 32) {
        constexpr int i = kCols / 32;
        async_copy16(dst + (kRows + i * 32) * kStageRowBytes,
                     b_src + i * 32 * b_step);
      }
      a_src += kStageChannels;
      b_src += kStageChannels;
      --left;
    }
    async_commit();
    to = next(to);
  }
  template <int kStep>
  __device__ __forceinline__ void load(int stage, Fragments& f) const {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const uint8_t* a =
        at(stage, (warp / 2 * kPartRows + lane % 16) * kStageRowBytes +
                      lane / 16 * 16 + kStep * 32);
    const uint8_t* b =
        at(stage, (kRows + warp % 2 * kPartCols + lane % 8) * kStageRowBytes +
                      lane / 8 % 2 * 16 + kStep * 32);
#pragma unroll
    for (int m = 0; m < kM; ++m)
      ldmatrix_x4(f.a[m], a + m * 16 * kStageRowBytes);
#pragma unroll
    for (int n = 0; n < kN; ++n)
      ldmatrix_x2(f.b[n], b + n * 8 * kStageRowBytes);
  }
  __device__ static __forceinline__ void add(const Fragments& f, Sum& sum) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
#pragma unroll
      for (int n = 0; n < kN; ++n) mma_half(sum[m][n], f.a[m], f.b[n]);
    }
  }
  // The products of the next tile, for the warp's part. Then free_stage() is
  // the warps' to use as soon as all of them are there (__syncthreads()), until
  // they call release().
  __device__ __forceinline__ void multiply(Sum& sum) {
    const bool first = threadIdx.x < 128;
    Fragments f[2];
    asm volatile("cp.async.wait_group %0;" : : "n"(kStages - 1) : "memory");
    __syncthreads();
    load<0>(from, f[0]);
    for (int i = chunks;;) {
      load<1>(from, f[1]);
      add(f[0], sum);
      load<2>(from, f[0]);
      add(f[1], sum);
      load<3>(from, f[1]);
      add(f[0], sum);
      from = next(from);
      if (--i == 0) break;
      // Every warp has taken all of the last chunk: the next copy may have its
      // place.
      asm volatile("cp.async.wait_group %0;" : : "n"(kStages - 2) : "memory");
      __syncthreads();
      load<0>(from, f[0]);
      if (first) fetch();
      add(f[1], sum);
      if (!first) fetch();
    }
    add(f[1], sum);
  }
  __device__ __forceinline__ uint8_t* free_stage() const {
    return smem + to * kStageBytes;
  }
  __device__ __forceinline__ void release() {
    __syncthreads();
    fetch();
  }
};

// The warp's part of a tile of an M x N output that is cut into tiles row by
// row; the block has the tiles blockIdx.x, + gridDim.x, ...
template <int kRows, int kCols>
struct TileGrid {
  const int M, across;
  __device__ __forceinline__ TileGrid(int M, int N)
      : M(M), across((N + kCols - 1) / kCols) {}
  __device__ __forceinline__ int count() const {
    const int all = (M + kRows - 1) / kRows * across;
    return (all + gridDim.x - 1 - blockIdx.x) / gridDim.x;
  }
  __device__ __forceinline__ void tile(int j, int& row, int& col) const {
    const int t = blockIdx.x + j * gridDim.x;
    row = t / across * kRows;
    col = t % across * kCols;
  }
  __device__ __forceinline__ void part(int j, int& row, int& col) const {
    tile(j, row, col);
    row += threadIdx.x / 64 * (kRows / 4);
    col += threadIdx.x / 32 % 2 * (kCols / 2);
  }
};

__device__ __forceinline__ float2 unpack_h2(uint32_t x) {
  return __half22float2(*reinterpret_cast<const half2*>(&x));
}

// The values of a warp's part of a tile to global memory: f(row, n, v) makes
// two of them from the sums v of row `row` and MMA n of the part, where(row, n)
// is the place of the eight columns of n. st: 2 KB of shared memory.
template <int kM, int kN, class F, class Where>
__device__ __forceinline__ void store_part(const uint32_t (&sum)[kM][kN][2],
                                           uint8_t* st, const F& f,
                                           const Where& where) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int n = 0; n < kN; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        put_word(st, (lane / 4 + e * 8) * 8 + n, lane % 4, f(n, sum[m][n][e]));
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t x[4];
      take_vector(st, i, x);
      if (lane % 8 < kN) {
        half* to = where(m * 16 + i * 4 + lane / 8, lane % 8);
        if (to != nullptr) copyAs<uint4>(to, x);
      }
    }
    __syncwarp();
  }
}

}  // namespace fp16
}  // namespace NS_BACKEND
}  // namespace lczero
