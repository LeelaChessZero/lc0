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

// The kernels of the BT6 heads (bt6_outputs.h) and their launchers.

#include <algorithm>

#include "neural/backends/cuda/bt6_outputs.h"
#include "neural/backends/cuda/fp16_tiles.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace fp16 {

constexpr int kOutputs = 784;  // 512 + 128 + 128 + 8, and 8 that nobody needs
constexpr int kPolicyWidth = 512;
constexpr int kMoves = 1858;
constexpr int kPieceInputs = 256;
constexpr int kPieces = 66;  // of 256 inputs: 32 for each value head, 2
constexpr int kHidden = 128;

// See Bt6OutputsEmbedding().
template <int kRows>
__global__ __launch_bounds__(256, 1) void outputs_embedding_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    const half* __restrict__ bias, int M, int max_rows,
    const Bt6Embeddings out) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kCols = 112;
  constexpr int K = 1024;
  const TileGrid<kRows, kCols> grid(M, kOutputs);
  const auto origin = [&](int j, const half*& a, const half*& b, size_t& step) {
    int row, col;
    grid.tile(j, row, col);
    a = x + static_cast<size_t>(row) * K;
    b = w + static_cast<size_t>(col) * K;
    step = K;
  };
  using Tiles = HalfTiles<kRows, kCols, decltype(origin)>;
  Tiles tiles(origin, K, K, grid.count(), smem);
  for (int j = 0; j < tiles.tiles; ++j) {
    typename Tiles::Sum sum = {};
    tiles.multiply(sum);
    __syncthreads();
    int row0, col0;
    grid.part(j, row0, col0);
    float2 add[Tiles::kN];
#pragma unroll
    for (int n = 0; n < Tiles::kN; ++n) {
      add[n] = __half22float2(*reinterpret_cast<const half2*>(
          bias + col0 + n * 8 + threadIdx.x % 4 * 2));
    }
    if (row0 < M)
      store_part(
          sum, tiles.free_stage() + threadIdx.x / 32 * 2048,
          [&](int n, uint32_t v) {
            const float2 y = unpack_h2(v);
            return pack_h2(mishActivate(y.x + add[n].x),
                           mishActivate(y.y + add[n].y));
          },
          [&](int r, int n) -> half* {
            const size_t row = row0 + r;
            const int eight = col0 / 8 + n;
            if (eight < 64) return out.policy + row * kPolicyWidth + eight * 8;
            if (eight < 96) {
              return out.value +
                     (static_cast<size_t>(eight / 16 - 4) * max_rows + row) *
                         128 +
                     eight % 16 * 8;
            }
            return eight == 96 ? out.moves + row * 8 : nullptr;
          });
    tiles.release();
  }
}

// See Bt6OutputsQuery().
template <int kRows>
__global__ __launch_bounds__(256, 1) void outputs_query_kernel(
    const half* __restrict__ e, const half* __restrict__ w,
    const half* __restrict__ bias, int M, half* __restrict__ out) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kCols = 128;
  constexpr int K = kPolicyWidth;
  const TileGrid<kRows, kCols> grid(M, kPolicyWidth);
  const auto origin = [&](int j, const half*& a, const half*& b, size_t& step) {
    int row, col;
    grid.tile(j, row, col);
    a = e + static_cast<size_t>(row) * K;
    b = w + static_cast<size_t>(col) * K;
    step = K;
  };
  using Tiles = HalfTiles<kRows, kCols, decltype(origin)>;
  Tiles tiles(origin, K, K, grid.count(), smem);
  for (int j = 0; j < tiles.tiles; ++j) {
    typename Tiles::Sum sum = {};
    tiles.multiply(sum);
    __syncthreads();
    int row0, col0;
    grid.part(j, row0, col0);
    float2 add[Tiles::kN];
#pragma unroll
    for (int n = 0; n < Tiles::kN; ++n) {
      add[n] = __half22float2(*reinterpret_cast<const half2*>(
          bias + col0 + n * 8 + threadIdx.x % 4 * 2));
    }
    if (row0 < M)
      store_part(
          sum, tiles.free_stage() + threadIdx.x / 32 * 2048,
          [&](int n, uint32_t v) {
            const float2 y = unpack_h2(v);
            return pack_h2(y.x + add[n].x, y.y + add[n].y);
          },
          [&](int r, int n) {
            return out + static_cast<size_t>(row0 + r) * kPolicyWidth + col0 +
                   n * 8;
          });
    tiles.release();
  }
}

// See Bt6PolicyWeights. A thread block has a position, each of its warps the
// products with the embeddings of eight squares j.
__global__ __launch_bounds__(256, 1) void outputs_policy_kernel(
    const half* __restrict__ t, const half* __restrict__ e,
    const float* __restrict__ pairs, const Bt6PolicyWeights w,
    half* __restrict__ out) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kStages = 3;
  constexpr int kStageBytes = 128 * kStageRowBytes;
  constexpr int kChunks = kPolicyWidth / kStageChannels;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const size_t n = blockIdx.x;
  t += n * 64 * kPolicyWidth;
  e += n * 64 * kPolicyWidth;
  pairs += n * 4096;
  out += n * kMoves;
  const auto stage = [&](int g, int i) {
    return smem + g % kStages * kStageBytes + (i ^ (i & 896) >> 3);
  };
  const auto fetch = [&](int g) {
    if (g < kChunks) {
      const int line = threadIdx.x / 8;
      const int at =
          line * kPolicyWidth + g * kStageChannels + threadIdx.x % 8 * 8;
      uint8_t* dst = stage(g, threadIdx.x * 16);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        async_copy16(dst + i * 32 * kStageRowBytes,
                     t + at + i * 32 * kPolicyWidth);
        async_copy16(dst + (64 + i * 32) * kStageRowBytes,
                     e + at + i * 32 * kPolicyWidth);
      }
    }
    async_commit();
  };
  fetch(0);
  fetch(1);
  // What the logits need besides the products is requested now and arrives
  // while they are computed: a thread has the moves 2 v and 2 v + 1, v = its
  // number + 0, 256, 512, 768.
  int source[8];
  float parts[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int move = m / 2 * 512 + threadIdx.x * 2 + m % 2;
    source[m] = w.moves[move < kMoves ? move : 0];
  }
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int s = source[m] < 4096
                      ? source[m]
                      : 48 * 64 + 56 + (source[m] - 4096) / 24 * 64 +
                            (source[m] - 4096) % 24 / 3;
    parts[m] = pairs[s];
  }
  float sum[5][4] = {};
  for (int g = 0; g < kChunks; ++g) {
    asm volatile("cp.async.wait_group 1;" : : : "memory");
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      uint32_t a[5][4], b[2];
      copyAs<uint4>(a[4], w.rows + (g * 4 + step) * 32 + lane);
      const uint8_t* as =
          stage(g, lane % 16 * kStageRowBytes + step * 32 + lane / 16 * 16);
#pragma unroll
      for (int m = 0; m < 4; ++m)
        ldmatrix_x4(a[m], as + m * 16 * kStageRowBytes);
      ldmatrix_x2(b, stage(g, (64 + warp * 8 + lane % 8) * kStageRowBytes +
                                  step * 32 + lane / 8 % 2 * 16));
#pragma unroll
      for (int m = 0; m < 5; ++m) mma_f16(sum[m], a[m], b);
      if (step == 0) fetch(g + 2);
    }
  }
  // The products: rows of 64 squares i, then those of w.rows, each with the 64
  // squares j. Columns are swapped in eights, against conflicts of the banks.
  float* const products =
      reinterpret_cast<float*>(smem + kStages * kStageBytes);
  const auto product = [](int row, int j) {
    return row * 64 + (j ^ row % 8 * 8);
  };
#pragma unroll
  for (int m = 0; m < 5; ++m) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = m * 16 + lane / 4 + h * 8;
      if (row >= 68) continue;
      *reinterpret_cast<float2*>(products +
                                 product(row, warp * 8 + lane % 4 * 2)) =
          make_float2(sum[m][h * 2] * w.scale, sum[m][h * 2 + 1] * w.scale);
    }
  }
  __syncthreads();
  const auto logit = [&](int m) {
    int i = source[m] / 64, j = source[m] % 64;
    float x = w.constant;
    if (source[m] >= 4096) {
      // [i - 48][j - 56][bishop, rook, queen]
      const int p = source[m] - 4096;
      i = 48 + p / 24;
      j = 56 + p % 24 / 3;
      x += products[product(64 + p % 3, j)] + w.shift[p % 3];
    }
    x += products[product(i, j)] + products[product(67, i)];
    return x + parts[m];
  };
#pragma unroll
  for (int m = 0; m < 8; m += 2) {
    const int move = m / 2 * 512 + threadIdx.x * 2;
    const uint32_t two = pack_h2(logit(m), logit(m + 1));
    if (move < kMoves) copyAs<uint32_t>(out + move, &two);
  }
}

// See Bt6OutputsHidden(). A tile has a piece and 64 positions; the block has
// the tiles blockIdx.x, + gridDim.x, ...
__global__ __launch_bounds__(256, 1) void outputs_hidden_kernel(
    int N, int max_rows, const Bt6Embeddings x, const half* __restrict__ weight,
    float* __restrict__ sums) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int count =
      ((N + 63) / 64 * kPieces + gridDim.x - 1 - blockIdx.x) / gridDim.x;
  const auto place = [&](int j, int& first, int& piece) {
    const int t = blockIdx.x + j * gridDim.x;
    first = t / kPieces * 64;
    piece = t % kPieces;
  };
  const auto origin = [&](int j, const half*& a, const half*& b, size_t& step) {
    int first, piece;
    place(j, first, piece);
    const int head = piece / 32;
    step = head < 2 ? 64 * 128 : 64 * 8;
    a = (head < 2 ? x.value + static_cast<size_t>(head) * max_rows * 128
                  : x.moves) +
        first * step + piece % 32 * kPieceInputs;
    b = weight + static_cast<size_t>(piece) * kHidden * kPieceInputs;
  };
  using Tiles = HalfTiles<64, kHidden, decltype(origin)>;
  Tiles tiles(origin, kPieceInputs, kPieceInputs, count, smem);
  const int lane = threadIdx.x & 31;
  for (int j = 0; j < count; ++j) {
    Tiles::Sum sum = {};
    tiles.multiply(sum);
    int first, piece;
    place(j, first, piece);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int position = first + threadIdx.x / 64 * 16 + lane / 4 + h * 8;
      if (position >= N) continue;
      float* to = sums +
                  (static_cast<size_t>(position) * kPieces + piece) * kHidden +
                  threadIdx.x / 32 % 2 * 64 + lane % 4 * 2;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        *reinterpret_cast<float2*>(to + n * 8) = unpack_h2(sum[0][n][h]);
      }
    }
    tiles.release();
  }
}

// See Bt6OutputsLast(). A thread block has a position, a thread a hidden unit
// of each of the three heads.
__global__ void outputs_last_kernel(const float* __restrict__ sums,
                                    const Bt6HiddenWeights w,
                                    half* __restrict__ numbers) {
  __shared__ float part[4][5];
  const int unit = threadIdx.x;
  const size_t n = blockIdx.x;
  sums += n * kPieces * kHidden + unit;
  float part_sums[kPieces], x[3];
#pragma unroll
  for (int p = 0; p < kPieces; ++p) part_sums[p] = sums[p * kHidden];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    float s = w.bias[h * kHidden + unit];
#pragma unroll
    for (int p = 0; p < (h < 2 ? 32 : 2); ++p) s += part_sums[h * 32 + p];
    x[h] = mishActivate(s);
  }
  float y[5];
#pragma unroll
  for (int o = 0; o < 5; ++o) {
    y[o] = warpReduce(x[o < 3 ? 0 : o - 2] * w.last[o * kHidden + unit]);
    if (unit % 32 == 0) part[unit / 32][o] = y[o];
  }
  __syncthreads();
  if (unit >= 5) return;
  float s = part[0][unit] + part[1][unit] + part[2][unit] + part[3][unit] +
            w.last_bias[unit];
  if (unit == 3) s = 1.0f / (1.0f + __expf(-s));
  if (unit == 4) s = fmaxf(s, 0.0f);
  numbers[n * 5 + unit] = __float2half_rn(s);
}

// Which GEMM kernel a launch takes: rows of a tile and thread blocks.
struct TileChoice {
  int rows, blocks;
};
// The rows of a tile, and as many blocks as finish in the rounds that one block
// for each SM needs, for the soonest end. Tiles may read rows beyond the last
// one, but not beyond max_rows.
TileChoice Choose(const Int8Device& device, int rows, int max_rows,
                  int across) {
  TileChoice best{64, 0};
  int least = 0;
  for (const int r : {64, 128, 192, 256}) {
    if (r > 64 && DivUp(rows, r) * r > max_rows) continue;
    const int tiles = DivUp(rows, r) * across;
    const int rounds = DivUp(tiles, device.sms);
    // The 16 stand for what a tile takes besides its products.
    const int cost = rounds * (r + 16);
    if (least == 0 || cost < least) {
      least = cost;
      best = {r, DivUp(tiles, rounds)};
    }
  }
  return best;
}

template <class... Params, class... Args>
void Launch(void (*kernel)(Params...), dim3 blocks, int smem,
            cudaStream_t stream, Args... args) {
  ReportCUDAErrors(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  kernel<<<blocks, 256, smem, stream>>>(args...);
  ReportCUDAErrors(cudaGetLastError());
}

}  // namespace fp16

using namespace fp16;

void Bt6OutputsEmbedding(const Int8Device& device, int rows, int max_rows,
                         const half* x, const half* w, const half* bias,
                         const Bt6Embeddings& out, cudaStream_t stream) {
  const auto choice = Choose(device, rows, max_rows, kOutputs / 112);
  const auto kernel = choice.rows == 64    ? outputs_embedding_kernel<64>
                      : choice.rows == 128 ? outputs_embedding_kernel<128>
                      : choice.rows == 192 ? outputs_embedding_kernel<192>
                                           : outputs_embedding_kernel<256>;
  Launch(kernel, choice.blocks, kTilesSmem, stream, x, w, bias, rows, max_rows,
         out);
}

void Bt6OutputsQuery(const Int8Device& device, int rows, const half* e,
                     const half* m, const half* bias, half* t,
                     cudaStream_t stream) {
  const auto choice = Choose(device, rows, rows + 256, kPolicyWidth / 128);
  const auto kernel = choice.rows == 64    ? outputs_query_kernel<64>
                      : choice.rows == 128 ? outputs_query_kernel<128>
                      : choice.rows == 192 ? outputs_query_kernel<192>
                                           : outputs_query_kernel<256>;
  Launch(kernel, choice.blocks, kTilesSmem, stream, e, m, bias, rows, t);
}

void Bt6OutputsPolicy(int N, const half* t, const half* e, const float* pairs,
                      const Bt6PolicyWeights& w, half* policy,
                      cudaStream_t stream) {
  Launch(outputs_policy_kernel, N,
         3 * 128 * kStageRowBytes + 68 * 64 * static_cast<int>(sizeof(float)),
         stream, t, e, pairs, w, policy);
}

void Bt6OutputsHidden(const Int8Device& device, int N, int max_rows,
                      const Bt6Embeddings& x, const Bt6HiddenWeights& w,
                      float* sums, cudaStream_t stream) {
  // On the SMs that Bt6OutputsQuery(), which runs at the same time, leaves.
  const auto other = Choose(device, N * 64, N * 64 + 256, kPolicyWidth / 128);
  const int blocks =
      std::min(DivUp(N, 64) * kPieces,
               std::max(device.sms - other.blocks, device.sms / 5));
  Launch(outputs_hidden_kernel, blocks, kTilesSmem, stream, N, max_rows, x,
         w.weight, sums);
}

void Bt6OutputsLast(int N, const float* sums, const Bt6HiddenWeights& w,
                    half* numbers, cudaStream_t stream) {
  outputs_last_kernel<<<N, kHidden, 0, stream>>>(sums, w, numbers);
  ReportCUDAErrors(cudaGetLastError());
}

}  // namespace NS_BACKEND
}  // namespace lczero
