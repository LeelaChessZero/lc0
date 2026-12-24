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

// The GEMMs of the BT6 blocks that int8_gemm.cuh does not have (see INT8.md):
// one that adds its output to the residual stream, and the gated layer of the
// feed-forward network.
#pragma once

#include "neural/backends/cuda/int8_bt6.h"
#include "neural/backends/cuda/int8_bt6_math.cuh"
#include "neural/backends/cuda/int8_gemm.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

// r += x @ w^T + bias in FP16, for block-scaled x. The norm that follows then
// has less to load and store.
template <int kRows>
__global__ __launch_bounds__(2 * kRows, 1) void gemm_residual_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ scale_A, const float* __restrict__ scale_B,
    const half* __restrict__ bias, int M, int N, int K, half* residual) {
  gemm<kRows, false>(
      A, B, scale_A, M, N, K,
      [=](Part& v, int row0, int col0, int lane, uint8_t* smem) {
        const auto at = [&](int i) {
          return residual + static_cast<size_t>(row0 + i * 8 + lane / 4) * N +
                 col0 + lane % 4 * 8;
        };
        half2 sum[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) copyAs<uint4>(sum[i], at(i));
        uint8_t* st = smem + kStagingOffset +
                      threadIdx.x / 32 * kPartRows * kPartCols * sizeof(half);
        apply_bias(scale_B + col0, bias + col0, lane, v);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
          for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
              put_word(st, (m * 16 + lane / 4 + e * 4) * 4 + n, lane % 4,
                       pack_h2(v[m][n][e], v[m][n][e + 1]));
            }
          }
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint32_t add[4];
          take_vector(st, i, add);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            sum[i][k] =
                __hadd2_rn(sum[i][k], *reinterpret_cast<const half2*>(&add[k]));
          }
          copyAs<uint4>(at(i), sum[i]);
        }
      });
}

// Larger tiles than those of int8_gemm.cuh, for row-scaled x: kRows x kCols is
// 256 x 128 or 128 x 256. The tensor cores wait for operands, of which such a
// tile needs a quarter less per operation. Each of the eight warps of a block
// has 64 rows and 64 columns, so that it also reads each operand from shared
// memory for twice as many products.
constexpr int kLargeStage = (256 + 128) * kChunk;
constexpr int kLargeSmemBytes = kStagingOffset + 2 * kLargeStage;
using LargePart = int[4][8][4];

template <int kRows, int kCols>
struct LargeTiles {
  static_assert(kRows + kCols == 384);
  static constexpr int kRowParts = kRows / 64;
  static constexpr int kColParts = kCols / 64;
  const int8_t* A;
  const int8_t* B;
  int M, N, K;
  uint8_t* smem;
  int chunks, tiles;
  int g = 0;

  __device__ __forceinline__ LargeTiles(const int8_t* A, const int8_t* B, int M,
                                        int N, int K, uint8_t* smem)
      : A(A), B(B), M(M), N(N), K(K), smem(smem) {
    chunks = K / kChunk;
    tiles =
        (N / kCols * DivUpOnDevice(M, kRows) - 1 - blockIdx.x) / gridDim.x + 1;
    fetch(0);
  }
  __device__ static __forceinline__ int DivUpOnDevice(int a, int b) {
    return (a + b - 1) / b;
  }
  // The first row and column of the block's tile j, and of the warp's part.
  __device__ __forceinline__ void tile(int j, int& row, int& col) const {
    const int t = blockIdx.x + j * gridDim.x;
    row = t / (N / kCols) * kRows;
    col = t % (N / kCols) * kCols;
  }
  __device__ __forceinline__ void part(int j, int& row, int& col) const {
    tile(j, row, col);
    row += threadIdx.x / 32 / kColParts * 64;
    col += threadIdx.x / 32 % kColParts * 64;
  }
  __device__ __forceinline__ uint8_t* stage(int g, int i) const {
    return smem + kStagingOffset + g % 2 * kLargeStage + (i ^ (i & 896) >> 3);
  }
  // The stage that the last chunk has left.
  __device__ __forceinline__ uint8_t* free_stage() const {
    return smem + kStagingOffset + (g + 1) % 2 * kLargeStage;
  }
  // Chunk g: each thread copies twelve vectors of the 384 rows of 128 bytes.
  __device__ __forceinline__ void fetch(int g) const {
    if (g < tiles * chunks) {
      int row, col;
      tile(g / chunks, row, col);
      const size_t k = g % chunks * kChunk + threadIdx.x % 8 * 16;
      const int8_t* a = A + static_cast<size_t>(row + threadIdx.x / 8) * K + k;
      const int8_t* b = B + static_cast<size_t>(col + threadIdx.x / 8) * K + k;
      uint8_t* dst = stage(g, threadIdx.x * 16);
      const auto copy = [](uint8_t* dst, const int8_t* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :
                     : "l"(__cvta_generic_to_shared(dst)), "l"(src)
                     : "memory");
      };
#pragma unroll
      for (int i = 0; i < kRows / 32; ++i) {
        copy(dst + i * 32 * kChunk, a + static_cast<size_t>(i) * 32 * K);
      }
#pragma unroll
      for (int i = 0; i < kCols / 32; ++i) {
        copy(dst + (kRows + i * 32) * kChunk,
             b + static_cast<size_t>(i) * 32 * K);
      }
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
  }
  // The integer products of the next tile, for the warp's part.
  __device__ __forceinline__ void multiply(LargePart& sum) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    for (int i = 0; i < chunks; ++i, ++g) {
      asm volatile("cp.async.wait_group 0;" : : : "memory");
      __syncthreads();
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        uint32_t a[4][4], b[8][2];
        const uint8_t* as =
            stage(g, (warp / kColParts * 64 + lane % 16) * kChunk + step * 32 +
                         lane / 16 * 16);
        const uint8_t* bs =
            stage(g, (kRows + warp % kColParts * 64 + lane % 8) * kChunk +
                         step * 32 + lane / 8 % 2 * 16);
#pragma unroll
        for (int m = 0; m < 4; ++m) ldmatrix_x4(a[m], as + m * 16 * kChunk);
#pragma unroll
        for (int n = 0; n < 8; ++n) ldmatrix_x2(b[n], bs + n * 8 * kChunk);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
          for (int n = 0; n < 8; ++n) mma_s8(sum[m][n], a[m], b[n]);
        }
        if (step == 0) fetch(g + 1);
      }
    }
  }
};

// Bt6Heads: a head's 32 columns of a position, which a warp has as its part of
// a tile, v, as INT8 with one scale. st: 2 KB of shared memory.
__device__ __forceinline__ void store_head(const Part& v, int row0, int col0,
                                           uint8_t* st, const Bt6Heads& out) {
  const int lane = threadIdx.x & 31;
  const size_t position = row0 / kTokens;
  const int part = col0 / 1024;
  const int head = col0 % 1024 / kDepth;
  float top = 0.0f;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) top = fmaxf(top, fabsf(v[m][n][e]));
    }
  }
  const float s = fmaxf(warpMax(top), 1e-20f) * (1.0f / 127.0f);
  const float inv = fast_rcp(s);
  if (lane == 0) out.scale[(position * 32 + head) * 4 + part] = s;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
#pragma unroll
      for (int n = 0; n < 4; n += 2) {
        // The places Bt6HeadOrder(8 n + 2 (lane % 4)) and the next three.
        const uint32_t word = pack4(
            code_bits(v[m][n][e], inv), code_bits(v[m][n][e + 1], inv),
            code_bits(v[m][n + 1][e], inv), code_bits(v[m][n + 1][e + 1], inv));
        put_word(st, (m * 16 + lane / 4 + e * 4) * 2 + n / 2, lane % 4, word);
      }
    }
  }
  __syncwarp();
  int8_t* codes =
      out.codes + ((position * 4 + part) * 32 + head) * kBt6HeadBytes;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t x[4];
    take_vector(st, i, x);
    copyAs<uint4>(codes + (i * 32 + lane) * 16, x);
  }
}

// The heads = x @ w^T + bias for row-scaled x, with tiles of 256 rows and 128
// columns, two heads for each warp.
__global__ __launch_bounds__(256, 1) void gemm_heads_large_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ scale_A, const float* __restrict__ scale_B,
    const half* __restrict__ bias, int M, int N, int K, const Bt6Heads out) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31;
  LargeTiles<256, 128> tiles(A, B, M, N, K, smem);
  for (int j = 0; j < tiles.tiles; ++j) {
    LargePart sum = {};
    tiles.multiply(sum);
    // Every warp has read its last operands: their stage takes the output.
    __syncthreads();
    int row0, col0;
    tiles.part(j, row0, col0);
    if (row0 >= M) continue;
    float s[4][2];
    load_row_scales(scale_A + row0, lane, s);
    uint8_t* st = tiles.free_stage() + threadIdx.x / 32 * 2 * kBt6HeadBytes;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      Part v;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int col = col0 + h * kDepth + n * 8 + lane % 4 * 2;
        const float2 sw = *reinterpret_cast<const float2*>(scale_B + col);
        const float2 bw =
            __half22float2(*reinterpret_cast<const half2*>(bias + col));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            v[m][n][e] = __fmaf_rn(
                static_cast<float>(sum[m][h * 4 + n][e]) * s[m][e / 2],
                e % 2 == 0 ? sw.x : sw.y, e % 2 == 0 ? bw.x : bw.y);
          }
        }
      }
      store_head(v, row0, col0 + h * kDepth, st + h * kBt6HeadBytes, out);
    }
  }
}

// The same with the tiles of int8_gemm.cuh, one head for each warp.
template <int kRows>
__global__ __launch_bounds__(2 * kRows, 1) void gemm_heads_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ scale_A, const float* __restrict__ scale_B,
    const half* __restrict__ bias, int M, int N, int K, const Bt6Heads out) {
  gemm<kRows, true>(
      A, B, scale_A, M, N, K,
      [=](Part& v, int row0, int col0, int lane, uint8_t* smem) {
        apply_bias(scale_B + col0, bias + col0, lane, v);
        store_head(v, row0, col0,
                   smem + kStagingOffset + threadIdx.x / 32 * kBt6HeadBytes,
                   out);
      });
}

// The gated layer:
//   out = (x @ w^T + bias) * sigmoid(x @ g^T) - mu, as block-scaled INT8
// A tile has 128 rows and 256 columns: 32 of w, the same 32 of g, the next 32
// of w, ... That is the order of the rows of B. So each warp has 32 columns of
// both.
// As stage_int8() and store_int8(), with the codes staged in the stage of the
// operands that the last MMAs have read.
__device__ __forceinline__ void stage_gated_int8(const Part& v, int row0,
                                                 int col0, uint8_t* smem,
                                                 uint8_t* free_stage,
                                                 int8_t* codes, float* scale,
                                                 int M, int N) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  float* row_max = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
      float top = 0.0f;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        top = fmaxf(top, fmaxf(fabsf(v[m][n][e]), fabsf(v[m][n][e + 1])));
      }
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
      if (lane % 4 == 0) {
        row_max[warp * kPartRows + m * 16 + lane / 4 + e * 4] = top;
      }
    }
  }
  // Also: every warp has read its last operands.
  __syncthreads();
  row_max += warp / 4 * 4 * kPartRows;
  uint8_t* st = free_stage + warp * kPartRows * kPartCols;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
      const int r = m * 16 + lane / 4 + e * 4;
      float top = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) top = fmaxf(top, row_max[w * kPartRows + r]);
      const float s = fmaxf(top, 1e-20f) * (1.0f / 127.0f);
      const float inv = fast_rcp(s);
      if (warp % 4 == 0 && lane % 4 == 0) {
        scale[static_cast<size_t>(col0 / kTile) * M + row0 + r] = s;
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int at = r * kPartCols + n * 8 + lane % 4 * 2;
        const uint16_t two = __byte_perm(
            code_bits(v[m][n][e], inv), code_bits(v[m][n][e + 1], inv), 0x0040);
        copyAs<uint16_t>(&st[at], &two);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = i * 16 + lane / 2;
    const int c = lane % 2 * 16;
    copyAs<uint4>(codes + static_cast<size_t>(row0 + r) * N + col0 + c,
                  &st[r * kPartCols + c]);
  }
}

__global__ __launch_bounds__(256, 1) void gemm_gated_int8_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ scale_A, const float* __restrict__ scale_B,
    const half* __restrict__ bias, int M, int N, int K,
    const half* __restrict__ mu, int8_t* __restrict__ codes,
    float* __restrict__ scale) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31;
  LargeTiles<128, 256> tiles(A, B, M, N, K, smem);
  for (int j = 0; j < tiles.tiles; ++j) {
    LargePart sum = {};
    tiles.multiply(sum);
    int row0, b_col0;
    tiles.part(j, row0, b_col0);
    const int col0 = b_col0 / 2;
    // Row scales: one for all channels of a row. Both products are halved:
    // sigmoid(y) = (1 + tanh(y / 2)) / 2.
    float s[4][2];
    load_row_scales(scale_A + row0, lane, s);
#pragma unroll
    for (int m = 0; m < 8; ++m) s[m / 2][m % 2] *= 0.5f;
    Part v;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int col = n * 8 + lane % 4 * 2;
      const int b_col = b_col0 + col;
      const float2 sw = *reinterpret_cast<const float2*>(scale_B + b_col);
      const float2 sg = *reinterpret_cast<const float2*>(scale_B + b_col + 32);
      float2 bw = __half22float2(*reinterpret_cast<const half2*>(bias + b_col));
      float2 bg =
          __half22float2(*reinterpret_cast<const half2*>(bias + b_col + 32));
      bw = make_float2(bw.x * 0.5f, bw.y * 0.5f);
      bg = make_float2(bg.x * 0.5f, bg.y * 0.5f);
      const float2 c =
          __half22float2(*reinterpret_cast<const half2*>(mu + col0 + col));
#pragma unroll
      for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x = __fmaf_rn(static_cast<float>(sum[m][n][e]),
                                    s[m][e / 2] * (e % 2 == 0 ? sw.x : sw.y),
                                    e % 2 == 0 ? bw.x : bw.y);
          const float y = __fmaf_rn(static_cast<float>(sum[m][n + 4][e]),
                                    s[m][e / 2] * (e % 2 == 0 ? sg.x : sg.y),
                                    e % 2 == 0 ? bg.x : bg.y);
          v[m][n][e] = __fmaf_rn(x, fast_tanh(y), x - (e % 2 == 0 ? c.x : c.y));
        }
      }
    }
    stage_gated_int8(v, row0, col0, smem, tiles.free_stage(), codes, scale, M,
                     N / 2);
  }
}

}  // namespace int8
}  // namespace NS_BACKEND
}  // namespace lczero
