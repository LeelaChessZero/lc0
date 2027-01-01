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

// The kernels for the input of BT6 networks (bt6_inputs.h) and their launchers.

#include <algorithm>

#include "neural/backends/cuda/bt6_inputs.h"
#include "neural/backends/cuda/fp16_tiles.cuh"
// Needs the above.
#include "neural/backends/cuda/bt6_board.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace fp16 {

// See Bt6CopyBytes(). A thread copies 16 bytes at once.
constexpr int kCopyThreads = 256;
__global__ void copy_bytes_kernel(uint8_t* __restrict__ to,
                                  const uint8_t* __restrict__ from,
                                  size_t bytes) {
  const int t = threadIdx.x;
  const size_t whole = bytes / 16;
  for (size_t i = blockIdx.x * kCopyThreads + t; i < whole;
       i += gridDim.x * kCopyThreads) {
    copyAs<uint4>(to + i * 16, from + i * 16);
  }
  if (blockIdx.x == 0 && t < static_cast<int>(bytes % 16)) {
    to[whole * 16 + t] = from[whole * 16 + t];
  }
}

// See Bt6InputBits(). A thread block has four planes of a group, a thread one
// square.
__global__ void inputs_bits_kernel(int N, const uint64_t* __restrict__ masks,
                                   uint64_t* __restrict__ who) {
  const int square = threadIdx.x % 64;
  const int plane = blockIdx.x * 4 + threadIdx.x / 64;
  const int first = blockIdx.y * kBt6InputGroup;
  const uint32_t* from =
      reinterpret_cast<const uint32_t*>(masks + first * kBt6Planes + plane) +
      square / 32;
  uint32_t w[64], out[2] = {};
#pragma unroll
  for (int n = 0; n < 64; ++n) w[n] = from[n * kBt6Planes * 2];
#pragma unroll
  for (int n = 0; n < 64; ++n) {
    out[n / 32] |= (w[n] >> square % 32 & 1u) << n % 32;
  }
  // What stands behind the last position is from another batch.
  const int count = min(N - first, kBt6InputGroup);
  const uint64_t valid = count == 64 ? ~0ull : (1ull << count) - 1;
  who[(static_cast<size_t>(blockIdx.y) * 64 + square) * kBt6Planes + plane] =
      (static_cast<uint64_t>(out[1]) << 32 | out[0]) & valid;
}

constexpr int kInputChannels = 128;  // of a chunk
constexpr int kInputChunks = 8;
constexpr int kStepFeatures = 32;
constexpr int kInputStages = 4;
constexpr int kInputCols = 64;  // channels of a warp
constexpr int kInputStageBytes = kStepFeatures * kInputCols;

struct InputSmem {
  // Of each warp.
  uint8_t stages[8][kInputStages][kInputStageBytes];
  uint8_t staging[8][2048];
  // What the group's positions have, as the features of a matrix product:
  // pieces on squares, then planes that are set on the block's square.
  uint64_t
      who[kBt6InputRows + kStepFeatures];  // the positions with the feature
  uint16_t row[kBt6InputRows + kStepFeatures];  // its row in the table
  half aux[kBt6InputGroup][kBt6AuxPlanes];
  int count[64];
};

// The lists for square s from `who` of the group. Returns the number of
// features, a multiple of 32 and not zero, also for empty boards.
__device__ __forceinline__ int list_features(const uint64_t* who,
                                             const half* values, int s,
                                             InputSmem& smem) {
  const int t = threadIdx.x;
  // The last planes. Thread t < 128 has half of the values of position t / 2.
  if (t < 2 * kBt6InputGroup) {
    const int n = t / 2, q = t % 2 * 4;
    half v[4];
    copyAs<uint2>(v, values + n * kBt6Planes + kBt6UnitPlanes + q);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if ((who[s * kBt6Planes + kBt6UnitPlanes + q + i] >> n & 1) == 0) {
        v[i] = __float2half_rn(0.0f);
      }
    }
    copyAs<uint2>(&smem.aux[n][q], v);
  }
  // The pieces: thread t < 64 has square t.
  uint64_t x[kBt6PiecePlanes] = {};
  if (t < 64) {
    uint32_t any = 0;
#pragma unroll
    for (int p = 0; p < kBt6PiecePlanes; p += 2) {
      copyAs<uint4>(&x[p], who + t * kBt6Planes + p);
    }
#pragma unroll
    for (int p = 0; p < kBt6PiecePlanes; ++p) any |= (x[p] != 0 ? 1u : 0u) << p;
    smem.count[t] = __popc(any);
  }
  // The other planes of the square: thread t has plane t.
  const uint64_t y = t < kBt6UnitPlanes ? who[s * kBt6Planes + t] : 0;
  const uint32_t set = __ballot_sync(0xffffffffu, y != 0);
  __syncthreads();
  int at = 0, pieces = 0;
#pragma unroll 8
  for (int i = 0; i < 64; ++i) {
    const int c = smem.count[i];
    at += i < t ? c : 0;
    pieces += c;
  }
  if (t < 64) {
#pragma unroll
    for (int p = 0; p < kBt6PiecePlanes; ++p) {
      if (x[p] == 0) continue;
      smem.who[at] = x[p];
      smem.row[at] = t * kBt6PiecePlanes + p;
      ++at;
    }
  }
  __syncthreads();
  if (t % 32 == 0) smem.count[t / 32] = __popc(set);
  __syncthreads();
  at = pieces;
  int all = pieces;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    at += i < t / 32 ? smem.count[i] : 0;
    all += smem.count[i];
  }
  if (y != 0) {
    at += __popc(set & ((1u << t % 32) - 1));
    smem.who[at] = y;
    smem.row[at] = 64 * kBt6PiecePlanes + t;
  }
  const int full =
      max((all + kStepFeatures - 1) / kStepFeatures, 1) * kStepFeatures;
  if (all + t < full) {
    smem.who[all + t] = 0;
    smem.row[all + t] = 0;
  }
  __syncthreads();
  return full;
}

// See Bt6InputSum(). For a square and 64 channels the output of a group's
// positions is the product of a matrix [positions, features] of ones and zeros
// with the features' rows. A warp does that by itself; its thread block has all
// channels of a square, 512 after the other 512, or with two blocks for a
// square half of them.
__global__ __launch_bounds__(256) void inputs_sum_kernel(
    int N, int parts, const uint64_t* __restrict__ who,
    const half* __restrict__ values, const Bt6InputWeights w,
    half* __restrict__ out) {
  extern __shared__ __align__(128) uint8_t shared[];
  InputSmem& smem = *reinterpret_cast<InputSmem*>(shared);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int square = blockIdx.x / (3 - parts);
  const int first = blockIdx.y * kBt6InputGroup;
  const int column = blockIdx.x % (3 - parts) * 512 + warp * kInputCols;
  who += static_cast<size_t>(blockIdx.y) * 64 * kBt6Planes;
  values += static_cast<size_t>(first) * kBt6Planes;
  const int features = list_features(who, values, square, smem);

  // Row r of a stage has the 64 channels of a feature, in vectors of 16 bytes
  // that lie in other memory banks for the eight rows that an ldmatrix reads
  // together.
  uint8_t* const ring = &smem.stages[warp][0][0];
  const auto place = [&](int stage, int r, int c) {
    return ring + stage * kInputStageBytes + (r * 4 + (c ^ r >> 1 & 3)) * 16;
  };
  // The rows of 32 features: each lane copies a vector of four of them. The
  // copies are three stages ahead of the products, also from part to part.
  int next = 0, next_part = 0, to = 0;
  const int8_t* rows =
      w.rows +
      (static_cast<size_t>(square) * kInputChunks + column / kInputChannels) *
          kBt6InputRows * kInputChannels +
      column % kInputChannels + lane % 4 * 16;
  const auto fetch = [&]() {
    if (next_part < parts) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = lane / 4 + i * 8;
        async_copy16(
            place(to, r, lane % 4),
            rows + static_cast<int>(smem.row[next + r]) * kInputChannels);
      }
      next += kStepFeatures;
      if (next >= features) {
        next = 0;
        ++next_part;
        rows += static_cast<size_t>(4) * kBt6InputRows * kInputChannels;
      }
    }
    async_commit();
    to = (to + 1) % kInputStages;
  };
#pragma unroll
  for (int i = 0; i < kInputStages - 1; ++i) fetch();

  int stage = 0;
  for (int part = 0; part < parts; ++part) {
    const int col0 = column + part * 512;
    // For n and n + 1, n even, a lane has the channels 8 n + 4 (lane % 4) + 0
    // to 3 of a row: n, n + 1, n, n + 1.
    float4 scale[4], bias[4];
    uint4 aux[2];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int at = square * 1024 + col0 + n * 16 + lane % 4 * 4;
      scale[n] = *reinterpret_cast<const float4*>(w.scale + at);
      bias[n] = *reinterpret_cast<const float4*>(w.bias + at);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      aux[i] = w.aux[(col0 / kInputCols * 32 + lane) * 2 + i];
    }

    int sum[4][8][4] = {};
    for (int k0 = 0; k0 < features; k0 += kStepFeatures) {
      asm volatile("cp.async.wait_group %0;"
                   :
                   : "n"(kInputStages - 2)
                   : "memory");
      __syncwarp();
      // A lane gets two features of each eight for the channels 2 j and 2 j +
      // 1, j = lane / 4: for an MMA on the even channels of 16 and one on the
      // odd ones, with the features in another order than in the lists.
      uint32_t b[8][2], a[4][4];
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        uint32_t x[4];
        ldmatrix_x4_trans(x, place(stage, lane, n / 2));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          b[n][h] = __byte_perm(x[2 * h], x[2 * h + 1], 0x6420);
          b[n + 1][h] = __byte_perm(x[2 * h], x[2 * h + 1], 0x7531);
        }
      }
      // The same features for the positions lane / 4 + 0, 8, 16, ...: a bit of
      // each byte of their words.
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 p[2];
        const uint64_t* from = &smem.who[k0 + h * 16 + lane % 4 * 2];
        copyAs<uint4>(&p[0], from);
        copyAs<uint4>(&p[1], from + 8);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          const auto bits = [&](uint32_t x) {
            return x >> lane / 4 & 0x01010101u;
          };
          const uint32_t x0 = bits(g == 0 ? p[0].x : p[0].y);
          const uint32_t x1 = bits(g == 0 ? p[0].z : p[0].w);
          const uint32_t x2 = bits(g == 0 ? p[1].x : p[1].y);
          const uint32_t x3 = bits(g == 0 ? p[1].z : p[1].w);
          const uint32_t t0 = __byte_perm(x0, x1, 0x5140);
          const uint32_t t1 = __byte_perm(x0, x1, 0x7362);
          const uint32_t u0 = __byte_perm(x2, x3, 0x5140);
          const uint32_t u1 = __byte_perm(x2, x3, 0x7362);
          a[g * 2][h * 2] = __byte_perm(t0, u0, 0x5410);
          a[g * 2][h * 2 + 1] = __byte_perm(t0, u0, 0x7632);
          a[g * 2 + 1][h * 2] = __byte_perm(t1, u1, 0x5410);
          a[g * 2 + 1][h * 2 + 1] = __byte_perm(t1, u1, 0x7632);
        }
      }
      // Behind the last use of the stage by the other lanes.
      __syncwarp();
      fetch();
#pragma unroll
      for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int n = 0; n < 8; ++n) mma_s8(sum[m][n], a[m], b[n]);
      }
      stage = (stage + 1) % kInputStages;
    }

    // From here on in FP32, 16 rows at a time: the scales, the last planes, the
    // bias.
    uint8_t* const st = smem.staging[warp];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      uint32_t a[4] = {};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        copyAs<uint32_t>(&a[e],
                         &smem.aux[m * 16 + lane / 4 + e * 8][lane % 4 * 2]);
      }
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        const float4 s = scale[n / 2], y = bias[n / 2];
        float v[2][4];
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
          v[0][e] = __fmaf_rn(static_cast<float>(sum[m][n][e]), s.x, y.x);
          v[1][e] = __fmaf_rn(static_cast<float>(sum[m][n + 1][e]), s.y, y.y);
          v[0][e + 1] =
              __fmaf_rn(static_cast<float>(sum[m][n][e + 1]), s.z, y.z);
          v[1][e + 1] =
              __fmaf_rn(static_cast<float>(sum[m][n + 1][e + 1]), s.w, y.w);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint32_t* from = reinterpret_cast<const uint32_t*>(aux);
          const uint32_t b[2] = {from[n + i], 0};
          mma_f16(v[i], a, b);
        }
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
          const int vector = (lane / 4 + e * 4) * 8 + n + lane % 4 / 2;
          put_word(st, vector, lane % 2 * 2, pack_h2(v[0][e], v[1][e]));
          put_word(st, vector, lane % 2 * 2 + 1,
                   pack_h2(v[0][e + 1], v[1][e + 1]));
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t x[4];
        take_vector(st, i, x);
        const int n = first + m * 16 + i * 4 + lane / 8;
        if (n < N) {
          copyAs<uint4>(out + (static_cast<size_t>(n) * 64 + square) * 1024 +
                            col0 + lane % 8 * 8,
                        x);
        }
      }
      __syncwarp();
    }
  }
}

constexpr int kWidth = 16;  // of the pair and the edge stream
constexpr int kOffsets = 225;

struct BoardSmem {
  // A row for each channel: of the pair stream, then of the edge stream.
  float in[kAttackGraphBase * 2][2][kWidth];
  // Of pairs without channels: the edge stream's values, their codes, and the
  // part of the policy.
  alignas(16) half plain[kOffsets][kWidth];
  alignas(16) uint32_t codes[kOffsets][kWidth / 4];
  float policy[kOffsets];
  alignas(16) float weights[kWidth];  // of the policy
  // Of a position: the channels of the pairs (i, j) as rows [i][channel] of
  // squares j. The channels from 17 on are the first ones of the pair (j, i).
  alignas(16) uint64_t rows[64][kAttackGraphBase + 1];
  uint64_t any[64];  // the j for which (i, j) has a channel
  int before[65];    // pairs of the squares before i
  uint64_t bits[kBt6MaxPairs];
  uint16_t where[kBt6MaxPairs];  // i, and j from bit 6
  int classes[9];                // of pairs by the number of their channels
  int offsets[kOffsets];         // pairs with channels that have this offset
  float top[8][kWidth];
};

__device__ __forceinline__ int offset_of(int i, int j) {
  return 15 * (i / 8 - j / 8 + 7) + (i % 8 - j % 8 + 7);
}

// v = rms(v), as PairStreamValue().
__device__ __forceinline__ void normalize(float (&v)[kWidth]) {
  float ss = 0.0f;
#pragma unroll
  for (int d = 0; d < kWidth; ++d) ss += v[d] * v[d];
  const float scale = rsqrtf(ss / kWidth + 1e-6f);
#pragma unroll
  for (int d = 0; d < kWidth; ++d) v[d] *= scale;
}

// See Bt6Board(). A thread block has the positions blockIdx.x, + gridDim.x, ...
// one after the other.
__global__ __launch_bounds__(256) void board_kernel(
    int N, const uint64_t* __restrict__ all_masks, const Bt6BoardWeights w,
    const Bt6PairList list, half* __restrict__ all_e,
    uint32_t* __restrict__ all_codes, float* __restrict__ scale,
    float* __restrict__ all_policy) {
  extern __shared__ __align__(128) uint8_t shared[];
  BoardSmem& sm = *reinterpret_cast<BoardSmem*>(shared);
  const int t = threadIdx.x;
  const int lane = t & 31;

  // What all positions need.
  if (t < kWidth / 4) copyAs<uint4>(&sm.weights[t * 4], w.policy + t * 4);
  __syncthreads();
  const auto policy_of = [&](const half* z) {
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kWidth; c += 4) {
      float weights[4];
      copyAs<uint4>(weights, &sm.weights[c]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        sum = __fmaf_rn(__half2float(z[c + k]), weights[k], sum);
      }
    }
    return sum;
  };
  if (t < kAttackGraphBase * 2 * 4) {
    copyAs<uint4>(&sm.in[t / 4][0][t % 4 * 4], w.pair_in + t * 4);
    copyAs<uint4>(&sm.in[t / 4][1][t % 4 * 4], w.edge_in + t * 4);
  }
  if (t < kOffsets) {
    half x[2][kWidth];
#pragma unroll
    for (int c = 0; c < kWidth; c += 8) {
      copyAs<uint4>(&x[0][c], w.edge_plain + t * kWidth + c);
      copyAs<uint4>(&x[1][c], w.pair_plain + t * kWidth + c);
    }
#pragma unroll
    for (int c = 0; c < kWidth; c += 8) {
      copyAs<uint4>(&sm.plain[t][c], &x[0][c]);
    }
    sm.policy[t] = policy_of(x[1]);
  }

  for (size_t n = blockIdx.x; n < static_cast<size_t>(N); n += gridDim.x) {
    const uint64_t* const masks = all_masks + n * kBt6Planes;
    half* const e = all_e + n * 4096 * kWidth;
    uint32_t* const codes = all_codes + n * 4096 * kWidth / 4;
    float* const policy = all_policy + n * 4096;
    // Thread t < 64 has square t.
    if (t < 64) {
      uint64_t m[kAttackGraphPlanes], own[kAttackGraphBase], any = 0;
#pragma unroll
      for (int p = 0; p < kAttackGraphPlanes; ++p) m[p] = masks[p];
      AttackGraphRows(t, m, own);
#pragma unroll
      for (int c = 0; c < kAttackGraphBase; ++c) {
        sm.rows[t][c] = own[c];
        any |= own[c];
      }
      sm.any[t] = any;
    }
    if (t < 9) sm.classes[t] = 0;
    if (t < kOffsets) sm.offsets[t] = 0;
    __syncthreads();
    uint64_t any = 0;
    if (t < 64) {
      any = sm.any[t];
      uint32_t back[2] = {};
#pragma unroll
      for (int j = 0; j < 64; ++j) {
        const uint32_t x =
            reinterpret_cast<const uint32_t*>(&sm.any[j])[t / 32];
        back[j / 32] |= (x >> t % 32 & 1u) << j % 32;
      }
      any |= static_cast<uint64_t>(back[1]) << 32 | back[0];
    }
    __syncthreads();
    if (t < 64) {
      sm.any[t] = any;
      sm.before[t + 1] = __popcll(any);
    }
    __syncthreads();
    int sum = 0;
    if (t < 65) {
#pragma unroll 8
      for (int i = 0; i < 64; ++i) sum += i < t ? sm.before[i + 1] : 0;
    }
    __syncthreads();
    if (t < 65) {
      sm.before[t] = sum;
      if (t % 8 == 0 && t > 0) {
        list.end[n * 8 + t / 8 - 1] = min(sum, kBt6MaxPairs);
      }
    }
    __syncthreads();
    const int all = sm.before[64];
    const int listed = min(all, kBt6MaxPairs);

    // The pairs with channels, numbered in the order of i and j: thread t has
    // the pairs t, t + 256, ... Their values are kept for the codes, of the
    // first two in registers.
    const auto find = [&](int p, int& i, int& j) {
      i = 0;
#pragma unroll
      for (int s = 32; s > 0; s /= 2) {
        if (sm.before[i + s] <= p) i += s;
      }
      // The square j of the (p - before[i])-th bit.
      int skip = p - sm.before[i];
      uint64_t x = sm.any[i];
      j = 0;
#pragma unroll
      for (int s = 32; s > 0; s /= 2) {
        const int c = __popcll(x & ((1ull << s) - 1));
        if (skip >= c) {
          skip -= c;
          x >>= s;
          j += s;
        }
      }
    };
    float top[kWidth] = {};
    uint4 kept[2][2];
    for (int p = t; p < all; p += 256) {
      int i, j;
      find(p, i, j);
      const int offset = offset_of(i, j);
      float v[2][kWidth];  // of the pair stream, of the edge stream
      half x[kWidth], y[kWidth];
#pragma unroll
      for (int c = 0; c < kWidth; c += 4) {
        copyAs<uint4>(&v[0][c], w.pair_offset + offset * kWidth + c);
        copyAs<uint4>(&v[1][c], w.edge_offset + offset * kWidth + c);
      }
      copyAs<uint4>(&y[0], w.pair_plain + offset * kWidth);
      copyAs<uint4>(&y[8], w.pair_plain + offset * kWidth + 8);
      uint64_t b = 0;
#pragma unroll
      for (int c = 0; c < kAttackGraphBase + 1; c += 2) {
        uint64_t to[2], from[2];
        copyAs<uint4>(to, &sm.rows[i][c]);
        copyAs<uint4>(from, &sm.rows[j][c]);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          if (c + k == kAttackGraphBase) continue;
          b |= (to[k] >> j & 1ull) << (c + k) |
               (from[k] >> i & 1ull) << (kAttackGraphBase + c + k);
        }
      }
      for (uint64_t rest = b; rest; rest &= rest - 1) {
        const int c = __ffsll(static_cast<long long>(rest)) - 1;
        float in[2][kWidth];
#pragma unroll
        for (int d = 0; d < kWidth; d += 4) {
          copyAs<uint4>(&in[0][d], &sm.in[c][0][d]);
          copyAs<uint4>(&in[1][d], &sm.in[c][1][d]);
        }
#pragma unroll
        for (int d = 0; d < kWidth; ++d) {
          v[0][d] += in[0][d];
          v[1][d] += in[1][d];
        }
      }
      normalize(v[0]);
      normalize(v[1]);
#pragma unroll
      for (int c = 0; c < kWidth; ++c) x[c] = __float2half_rn(v[0][c]);
      policy[i * 64 + j] = policy_of(x);
      if (p < kBt6MaxPairs) {
        sm.bits[p] = b;
        sm.where[p] = static_cast<uint16_t>(i | j << 6);
        atomicAdd(&sm.classes[8 - min(__popcll(b), 8) + 1], 1);
        // The channels 2 q, 2 q + 1 (+ 8) of a pair are with lane 4 (row % 8) +
        // q of the fragments.
        const int row = p % 16;
        half2* dst =
            reinterpret_cast<half2*>(list.deltas + n * kBt6MaxPairs * 2 +
                                     p / 16 * 32 + row % 8 * 4) +
            row / 8;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          dst[c % 4 * 4 + c / 4 * 2] =
              __hsub2(reinterpret_cast<const half2*>(x)[c],
                      reinterpret_cast<const half2*>(y)[c]);
        }
      }
#pragma unroll
      for (int c = 0; c < kWidth; ++c) {
        x[c] = __float2half_rn(v[1][c]);
        top[c] = fmaxf(top[c], fabsf(__half2float(x[c])));
      }
      uint4 two[2];
      copyAs<uint4>(&two[0], &x[0]);
      copyAs<uint4>(&two[1], &x[8]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        *reinterpret_cast<uint4*>(e + (i * 64 + j) * kWidth + k * 8) = two[k];
        if (p < 256) kept[0][k] = two[k];
        if (p >= 256 && p < 512) kept[1][k] = two[k];
      }
      atomicAdd(&sm.offsets[offset], 1);
    }
    __syncthreads();
    // The values of the other pairs depend on their offset only; they count for
    // the scales if there are such pairs.
    if (t < kOffsets) {
      const int pairs = (8 - abs(t / 15 - 7)) * (8 - abs(t % 15 - 7));
      if (sm.offsets[t] < pairs) {
#pragma unroll
        for (int c = 0; c < kWidth; ++c) {
          top[c] = fmaxf(top[c], fabsf(__half2float(sm.plain[t][c])));
        }
      }
    }
#pragma unroll
    for (int c = 0; c < kWidth; ++c) {
      const float x = warpMax(top[c]);
      if (lane == c) sm.top[t / 32][c] = x;
    }
    // The places of the list: first the pairs with 8 or more channels, then
    // those with 7, ...
    if (t == 0) {
#pragma unroll
      for (int k = 1; k < 9; ++k) sm.classes[k] += sm.classes[k - 1];
    }
    __syncthreads();
    float inv[kWidth];
#pragma unroll
    for (int c = 0; c < kWidth; ++c) {
      float x = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) x = fmaxf(x, sm.top[k][c]);
      const float s = fmaxf(x, 1e-6f) * (1.0f / 127.0f);
      if (t == c) scale[n * kWidth + c] = s;
      inv[c] = 1.0f / s;
    }
    if (t < kOffsets) {
#pragma unroll
      for (int c = 0; c < kWidth; c += 4) {
        sm.codes[t][c / 4] =
            pack4(code_bits(__half2float(sm.plain[t][c]), inv[c]),
                  code_bits(__half2float(sm.plain[t][c + 1]), inv[c + 1]),
                  code_bits(__half2float(sm.plain[t][c + 2]), inv[c + 2]),
                  code_bits(__half2float(sm.plain[t][c + 3]), inv[c + 3]));
      }
    }
    for (int p = t; p < all; p += 256) {
      int i, j;
      if (p < listed) {
        i = sm.where[p] & 63;
        j = sm.where[p] >> 6;
        const uint64_t b = sm.bits[p];
        const int place = atomicAdd(&sm.classes[8 - min(__popcll(b), 8)], 1);
        list.pairs[n * kBt6MaxPairs + place] = make_uint2(
            static_cast<uint32_t>(b),
            static_cast<uint32_t>(b >> 32) | i << 2 | j << 8 | p << 14);
      } else {
        find(p, i, j);
      }
      uint4 two[2];
      if (p < 512) {
#pragma unroll
        for (int k = 0; k < 2; ++k) two[k] = p < 256 ? kept[0][k] : kept[1][k];
      } else {
        copyAs<uint4>(&two[0], e + (i * 64 + j) * kWidth);
        copyAs<uint4>(&two[1], e + (i * 64 + j) * kWidth + 8);
      }
      // Where edge_pair() has this pair.
      const int at =
          i / 8 * 512 + j / 8 * 64 + j % 2 * 32 + i % 8 * 4 + j % 8 / 2;
      store_edge_codes(reinterpret_cast<const half*>(two), inv, at, codes);
    }
    __syncthreads();
    // The pairs without channels.
#pragma unroll 4
    for (int k = 0; k < 16; ++k) {
      const int i = k * 4 + t / 64, j = t % 64;
      if (sm.any[i] >> j & 1) continue;
      const int offset = offset_of(i, j);
      copyAs<uint4>(e + (i * 64 + j) * kWidth, &sm.plain[offset][0]);
      copyAs<uint4>(e + (i * 64 + j) * kWidth + 8, &sm.plain[offset][8]);
      policy[i * 64 + j] = sm.policy[offset];
    }
#pragma unroll 4
    for (int k = 0; k < 16; ++k) {
      const int at = k * 256 + t;
      int i, j;
      edge_pair(at, i, j);
      if (sm.any[i] >> j & 1) continue;
      const int offset = offset_of(i, j);
      uint4 x;
      copyAs<uint4>(&x, sm.codes[offset]);
      uint32_t* dst = codes + at / 64 * 256 + at % 64;
      dst[0] = x.x;
      dst[64] = x.y;
      dst[128] = x.z;
      dst[192] = x.w;
    }
    __syncthreads();
  }
}

}  // namespace fp16

using namespace fp16;

void Bt6CopyBytes(void* to, const void* from, size_t bytes,
                  cudaStream_t stream) {
  constexpr size_t kBlockBytes = 32768;
  const int blocks = std::clamp<size_t>(bytes / kBlockBytes, 1, 16);
  copy_bytes_kernel<<<blocks, kCopyThreads, 0, stream>>>(
      static_cast<uint8_t*>(to), static_cast<const uint8_t*>(from), bytes);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6InputBits(int N, const uint64_t* masks, uint64_t* who,
                  cudaStream_t stream) {
  inputs_bits_kernel<<<dim3(kBt6Planes / 4, DivUp(N, kBt6InputGroup)), 256, 0,
                       stream>>>(N, masks, who);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6InputSum(const Int8Device& device, int N, const uint64_t* who,
                 const half* values, const Bt6InputWeights& w, half* h,
                 cudaStream_t stream) {
  const int groups = DivUp(N, kBt6InputGroup);
  // One block for each square, or if there are SMs for that two.
  const int parts = device.sms >= 2 * 64 * groups ? 1 : 2;
  ReportCUDAErrors(cudaFuncSetAttribute(
      inputs_sum_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(InputSmem))));
  inputs_sum_kernel<<<dim3(64 * (3 - parts), groups), 256, sizeof(InputSmem),
                      stream>>>(N, parts, who, values, w, h);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6Board(const Int8Device& device, int N, const uint64_t* masks,
              const Bt6BoardWeights& w, const Bt6PairList& list, half* e,
              const Bt6Edge& edge, float* policy, cudaStream_t stream) {
  // On the SMs that Bt6InputSum(), which runs at the same time, leaves: that
  // one is what the blocks wait for.
  const int others = 64 * DivUp(N, kBt6InputGroup) *
                     (device.sms >= 2 * 64 * DivUp(N, kBt6InputGroup) ? 2 : 1);
  const int blocks = std::min(N, std::max(device.sms - others, device.sms / 5));
  ReportCUDAErrors(cudaFuncSetAttribute(
      board_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(BoardSmem))));
  board_kernel<<<blocks, 256, sizeof(BoardSmem), stream>>>(
      N, masks, w, list, e, edge.codes, edge.scale, policy);
  ReportCUDAErrors(cudaGetLastError());
}

}  // namespace NS_BACKEND
}  // namespace lczero
