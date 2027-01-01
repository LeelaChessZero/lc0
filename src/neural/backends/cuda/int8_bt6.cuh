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

// The attention of a BT6 encoder block (see INT8.md): for 64 tokens and heads
// of depth 32, with e the edge state and Z the pair stream of a square pair,
//   L = (t_node (Q K^T / sqrt(32) + attack + pair . Z) + t_edge E . e)
//       (1 + M . e)
//   P = softmax(L) 2 sigmoid(G . e + g)
//   out = P V  2 sigmoid(gate)
// attack is the sum over the attack-graph channels c set at the pair (i, j) of
// a[c] + q_i . gate_q[c] + k_j . gate_k[c].
//
// A thread block has one position and eight heads. Two warps share a head; each
// has 32 of the 64 squares i and takes eight of them at a time, for which the
// block shares the edge state. The next edge state arrives meanwhile, and in
// the last round V and the output gate.
//
// Only about 250 of the 4,096 pairs have a channel set. For the others Z
// depends on the offset of the squares only: a table. What the pairs with
// channels add comes from a list of them (Bt6PairList).
#pragma once

#include "neural/backends/cuda/fp4_math.cuh"
#include "neural/backends/cuda/int8_attention.cuh"
#include "neural/backends/cuda/int8_bt6.h"
#include "neural/backends/cuda/int8_bt6_math.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

constexpr int kBt6Heads = 8;  // of a thread block
constexpr int kBt6Warps = 2 * kBt6Heads;
constexpr int kBt6Rows = 8;        // squares i of a warp's round
constexpr int kBt6GateBytes = 36;  // the 34 channels, padded
constexpr int kBt6HeadBytes = kTokens * kDepth;

// Shared memory of a thread block. What shares a place in the union follows in
// time.
struct Bt6Smem {
  alignas(128) int8_t k[kBt6Heads][kBt6HeadBytes];  // K, then the output gate
  union {
    int8_t q[kBt6Heads][kBt6HeadBytes];
    struct {
      // What each square i or j gets from each channel, for Q and for K.
      int8_t gate[kBt6Heads][2][kTokens][kBt6GateBytes];
      // The edge state for even rounds, then the codes of V.
      uint8_t edge0[2 * kBt6Rows * kTokens * kBt6EdgeWidth];
    };
    struct {
      uint8_t edge1[2 * kBt6Rows * kTokens * kBt6EdgeWidth];  // for odd rounds
      half rows[kBt6Warps][kBt6Rows * kTokens];  // the list's part of logits
    };
    int8_t codes[kBt6Warps][32 * kDepth];
  };
  uint2 pairs[kBt6MaxPairs];             // the list,
  half listed[kBt6MaxPairs][kBt6Heads];  // what it adds to the logits
  uint16_t place[kBt6MaxPairs];          // and where in `rows`
  int8_t doors[kBt6Warps][3][kBt6EdgeWidth];
  float peak[kBt6Warps];
  uint32_t row_peak[kTokens];  // the bits of floats
};
static_assert(sizeof(Bt6Smem) <= 101376);

// Part i of 8 KB of a copy by all threads of the block, a vector each. A warp
// waits when it requests more than the memory system takes at the time. So the
// parts are spread over the computations before the data are needed.
constexpr int kCopyPart = kBt6Warps * 32 * 16;
__device__ __forceinline__ void async_copy_part(void* dst, const void* src,
                                                int i) {
  const int at = i * kCopyPart + threadIdx.x * 16;
  async_copy16(static_cast<char*>(dst) + at,
               static_cast<const char*>(src) + at);
}
// The A fragments of an m16n8k32 for 16 rows of 32 bytes in shared memory.
__device__ __forceinline__ void a_fragments(const int8_t* rows,
                                            uint32_t (&a)[4]) {
  const int lane = threadIdx.x & 31;
  ldmatrix_x4(a, rows + lane % 16 * 32 + lane / 16 * 16);
}

// The products of a head's E, M and G with the edge state of a lane's pairs.
//
// For E and M: in an m16n8k32 the 32 channels of a row of A come from four
// lanes, eight from each. If a lane fills them with eight channels of its own
// pair, and the columns 2 q, 2 q + 1 of B are zero but for the channels of lane
// q, then what lane q gets in them are the products of its pair with two
// vectors. For G there are the integer dot products: both units are busy then.
struct Doors {
  uint32_t em[2][2];  // B fragments for the channels 0 to 7 and from 8
  uint32_t g[4];
  // E . e = scale_e (x - kMagic) for a sum x that began with kMagicBits, ...
  float scale_e, scale_m, scale_g;
  __device__ __forceinline__ Doors(const float* weights,
                                   const float* edge_scale,
                                   int8_t (&st)[3][kBt6EdgeWidth]) {
    const int lane = threadIdx.x & 31;
    // Eight lanes quantize a vector, two channels each.
    const int type = min(lane / 8, 2);
    const int c = lane % 8 * 2;
    const float2 e = *reinterpret_cast<const float2*>(edge_scale + c);
    const float2 w =
        *reinterpret_cast<const float2*>(weights + type * kBt6EdgeWidth + c);
    const float x = w.x * e.x, y = w.y * e.y;
    float top = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
    for (int d = 1; d < 8; d *= 2) {
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, d));
    }
    const float s = fmaxf(top, 1e-20f) * (1.0f / 127.0f);
    const float inv = fast_rcp(s);
    if (lane < 24) {
      const uint16_t two =
          __byte_perm(code_bits(x, inv), code_bits(y, inv), 0x0040);
      *reinterpret_cast<uint16_t*>(&st[type][c]) = two;
    }
    scale_e = __shfl_sync(0xffffffffu, s, 0);
    scale_m = __shfl_sync(0xffffffffu, s, 8);
    scale_g = __shfl_sync(0xffffffffu, s, 16);
    __syncwarp();
    // Lane 4 col + q has the channels of lane q in the column col.
    const uint4 mine = *reinterpret_cast<const uint4*>(st[lane / 4 % 2]);
    const bool own = lane % 4 == lane / 8;
    em[0][0] = own ? mine.x : 0;
    em[0][1] = own ? mine.y : 0;
    em[1][0] = own ? mine.z : 0;
    em[1][1] = own ? mine.w : 0;
    const uint4 all = *reinterpret_cast<const uint4*>(st[2]);
    g[0] = all.x;
    g[1] = all.y;
    g[2] = all.z;
    g[3] = all.w;
  }
  // x: the A fragments with a lane's two pairs. em_out: E and M for the first,
  // then for the second.
  __device__ __forceinline__ void operator()(const uint32_t (&x)[2][4],
                                             const int (&zero)[4],
                                             int (&em_out)[4],
                                             int (&g_out)[2]) const {
    int half_sum[4];
    mma_8bit(half_sum, x[0], em[0], zero);
    mma_8bit(em_out, x[1], em[1], half_sum);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      int sum = dot4(x[0][k], g[0], kMagicBits);
      sum = dot4(x[0][2 + k], g[1], sum);
      sum = dot4(x[1][k], g[2], sum);
      g_out[k] = dot4(x[1][2 + k], g[3], sum);
    }
  }
};

// The 32 channels of a head for a row as NVFP4: two blocks d, of which each
// lane of the row's four has v[4 d] to v[4 d + 3], the channels 4 (lane % 4) to
// 4 (lane % 4) + 3, and the largest magnitude of these in top. st: 16 bytes for
// the codes of the row.
__device__ __forceinline__ void store_fp4_blocks(const float (&v)[8],
                                                 const float (&top)[2],
                                                 int head, size_t row, int M,
                                                 uint8_t* scales, int8_t* st) {
  const int quad = threadIdx.x % 4;
  const uint32_t two =
      fp4::scale_pair(fp4::scale_of_quad(top[0]), fp4::scale_of_quad(top[1]));
  if (quad == 0) {
    *reinterpret_cast<uint16_t*>(scales + fp4::scale_place(M, row, head * 2)) =
        static_cast<uint16_t>(two);
  }
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    const float inv = fast_rcp(fp4::scale_value(two >> d * 8 & 255u));
    const float* x = &v[d * 4];
    *reinterpret_cast<uint16_t*>(st + d * 8 + quad * 2) =
        fp4::code_pairs({x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv});
  }
}

// codes [M, 1024], scale [8, M]: the block-scaled INT8 form of out - mu, the
// input of the output projection. logits, if not null: L as FP16 [positions,
// heads, 64, 64]. kFp4: codes and scale are those of an Fp4Tensor (fp4_bt6.h).
template <bool kLogits, bool kFp4 = false>
__global__ __launch_bounds__(kBt6Warps * 32, 1) void bt6_attention_kernel(
    const Bt6Heads heads, const Bt6PairList list,
    const uint32_t* __restrict__ edge, const float* __restrict__ edge_scale,
    const Bt6AttentionWeights w, const half* __restrict__ mu, int M,
    int8_t* __restrict__ codes, float* __restrict__ scale,
    half* __restrict__ logits) {
  extern __shared__ __align__(128) uint8_t smem[];
  Bt6Smem& sm = *reinterpret_cast<Bt6Smem*>(smem);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int r = lane / 4;
  const int quad = lane % 4;
  const int h = warp % kBt6Heads;
  const int side = warp / kBt6Heads;  // of the two warps of a head
  const size_t position = blockIdx.x / (32 / kBt6Heads);
  const int first_head = blockIdx.x % (32 / kBt6Heads) * kBt6Heads;
  const int head = first_head + h;
  const int8_t* parts =
      heads.codes + (position * 4 * 32 + first_head) * kBt6HeadBytes;
  constexpr int kPart = 32 * kBt6HeadBytes;
  constexpr int kBlockPart = kBt6Heads * kBt6HeadBytes;
  // The edge state of the eight squares i of group g is 8 KB from g * 8 KB.
  constexpr int kGroup = kBt6Rows * kTokens * kBt6EdgeWidth;
  const char* edges =
      reinterpret_cast<const char*>(edge) + position * 8 * kGroup;
  if (threadIdx.x < kTokens) sm.row_peak[threadIdx.x] = 0;
  // Everything that is needed first is requested at once.
  static_assert(kBlockPart == 2 * kCopyPart && kGroup == kCopyPart);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    async_copy_part(sm.q, parts, i);
    async_copy_part(sm.k, parts + kPart, i);
  }
  // The channels' weights for Q (side 0) or K, in five MMAs of eight channels,
  // of which the last has two.
  uint32_t gate_b[5][2];
  half attack[5][4];
#pragma unroll
  for (int n = 0; n < 5; ++n) {
    const uint2* src = w.gate + ((head * 2 + side) * 5 + n) * 32 + lane;
    const uint2 b = n < 4 || lane < 8 ? *src : make_uint2(0, 0);
    gate_b[n][0] = b.x;
    gate_b[n][1] = b.y;
    copyAs<uint2>(attack[n],
                  w.attack + (((head * 2 + side) * 5 + n) * 4 + quad) * 4);
  }
  const float* door_weights = w.doors + head * kBt6DoorWeights;
  const float4 s = *reinterpret_cast<const float4*>(
      heads.scale + (position * 32 + head) * 4);  // of Q, K, V, the gate
  const float2 factors = *reinterpret_cast<const float2*>(door_weights + 48);
  int end[8];
  copyAs<uint4>(&end[0], list.end + position * 8);
  copyAs<uint4>(&end[4], list.end + position * 8 + 4);
  // The edge state for round n: that of the groups n % 2 + n / 2 * 4 for the
  // warps of side 0 (part 0), and + 2 for those of side 1.
  const auto request_edges = [&](int n, int part) {
    async_copy16(
        (n % 2 == 0 ? sm.edge0 : sm.edge1) + part * kGroup + threadIdx.x * 16,
        edges + (n % 2 + n / 2 * 4 + part * 2) * kGroup + threadIdx.x * 16);
  };
  for (int i = threadIdx.x * 2; i < end[7]; i += 2 * kBt6Warps * 32) {
    async_copy16(&sm.pairs[i], list.pairs + position * kBt6MaxPairs + i);
  }
  async_commit();
  const Doors doors(door_weights, edge_scale + position * kBt6EdgeWidth,
                    sm.doors[warp]);
  // The pair stream's part of the list, 16 pairs and all heads of the block
  // with an MMA.
  {
    const uint4* deltas = list.deltas + position * kBt6MaxPairs * 2 + lane;
    const uint2 pair = w.pair[first_head / kBt6Heads * 32 + lane];
    const uint32_t b[2] = {pair.x, pair.y};
#pragma nounroll
    for (int group = warp; group * 16 < end[7]; group += kBt6Warps) {
      const uint4 d = deltas[group * 32];
      const uint32_t a[4] = {d.x, d.y, d.z, d.w};
      float v[4] = {};
      mma_f16(v, a, b);
      const uint32_t up = pack_h2(v[0], v[1]);
      const uint32_t down = pack_h2(v[2], v[3]);
      copyAs<uint32_t>(&sm.listed[group * 16 + r][quad * 2], &up);
      copyAs<uint32_t>(&sm.listed[group * 16 + r + 8][quad * 2], &down);
    }
  }
  async_wait();
  __syncthreads();

  // The warp's rows of Q: 16 from 16 side, 16 from 32 + 16 side. K stays in
  // shared memory.
  uint32_t q[2][4];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    a_fragments(sm.q[h] + (side + 2 * t) * 16 * kDepth, q[t]);
  }
  const int zero[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
  // Q or K times the gates of the channels, plus their bias.
  float gate_scale;
  {
    const float own_scale = side == 0 ? s.x : s.y;
    const int8_t* own = side == 0 ? sm.q[h] : sm.k[h];
    uint32_t table[4][5][2];
    float tops[4] = {};
    float f[5][4];
#pragma unroll
    for (int n = 0; n < 5; ++n) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        f[n][k] = __fmul_rn(__fmul_rn(own_scale, 1.0f / kBt6AttackUnit),
                            __half2float(attack[n][k]));
        f[n][2 + k] =
            __fmaf_rn(f[n][k], -kMagic, __half2float(attack[n][2 + k]));
      }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      uint32_t a[4];
      a_fragments(own + m * 16 * kDepth, a);
#pragma unroll
      for (int n = 0; n < 5; ++n) {
        int c[4];
        mma_8bit(c, a, gate_b[n], zero);
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = __fmaf_rn(__int_as_float(c[e]), f[n][e % 2], f[n][2 + e % 2]);
          tops[m] = fmaxf(tops[m], fabsf(v[e]));
        }
        table[m][n][0] = pack_h2(v[0], v[1]);
        table[m][n][1] = pack_h2(v[2], v[3]);
      }
      if (m % 2 == 0) request_edges(0, m / 2);
    }
    async_commit();
    const float top = fmaxf(fmaxf(tops[0], tops[1]), fmaxf(tops[2], tops[3]));
    const float peak = warpMax(top);
    if (lane == 0) sm.peak[warp] = peak;
    __syncthreads();  // also: all have read Q
    // Not less than what has an inverse in FP16. Halves near 1536 have the
    // nearest integer in the low bits.
    gate_scale = fmaxf(fmaxf(sm.peak[h], sm.peak[h + kBt6Heads]), 2.5e-3f) *
                 (1.0f / 127.0f);
    const half2 inv = __float2half2_rn(fast_rcp(gate_scale));
    const half2 magic = __float2half2_rn(1536.0f);
    const auto code = [&](uint32_t x) {
      const half2 y = __hfma2(*reinterpret_cast<const half2*>(&x), inv, magic);
      return *reinterpret_cast<const uint32_t*>(&y);
    };
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        int8_t* row = sm.gate[h][side][m * 16 + r + e * 8];
#pragma unroll
        for (int n = 0; n < 4; n += 2) {
          *reinterpret_cast<uint32_t*>(row + n * 8 + quad * 4) = __byte_perm(
              code(table[m][n][e]), code(table[m][n + 1][e]), 0x6420);
        }
        if (quad == 0) {
          *reinterpret_cast<uint32_t*>(row + 32) =
              __byte_perm(code(table[m][4][e]), 0, 0x4420);
        }
      }
    }
    __syncthreads();
  }

  // What the pairs with channels add to the logits.
#pragma nounroll
  for (int i = side * 32 + lane; i < end[7]; i += 64) {
    const uint2 pair = sm.pairs[i];
    const uint32_t row = pair.y >> 2 & 63u, col = pair.y >> 8 & 63u;
    const uint32_t number = pair.y >> 14;
    const int8_t* from_q = sm.gate[h][0][row];
    const int8_t* from_k = sm.gate[h][1][col];
    int sum = 0;
#pragma nounroll
    for (uint32_t channels = pair.x; channels != 0;) {
      const int c = 31 - __clz(channels);
      channels ^= 1u << c;
      sum += from_q[c] + from_k[c];
    }
    if ((pair.y & 1u) != 0) sum += from_q[32] + from_k[32];
    if ((pair.y & 2u) != 0) sum += from_q[33] + from_k[33];
    half& listed = sm.listed[number][h];
    listed = __float2half_rn(
        __fmaf_rn(static_cast<float>(sum), gate_scale, __half2float(listed)));
    // Swizzled, so that an ldmatrix finds its rows in different memory banks.
    if (h == 0) {
      sm.place[number] = (row & 7u) * kTokens + (col ^ (row & 7u) << 3);
    }
  }
  __syncthreads();

  // Of the logits L log2(e) - kShift is taken, which keeps the powers of two
  // and their sum within the range of a float for the largest logit of a row
  // from -45 to 115; kTop holds larger ones.
  constexpr float kShift = 48.0f;
  constexpr float kTop = 120.0f;
  // Where the order of products or a fused operation matters it is said
  // explicitly, here and below: otherwise the compiler decides, for each round
  // anew, and the last bits with it.
  const float scale_s = __fmul_rn(__fmul_rn(s.x, s.y), factors.y);
  const float scale_se = __fadd_rn(scale_s, doors.scale_e);
  const float base_m = __fmaf_rn(-kMagic, doors.scale_m, 1.0f);
  const float base_g = __fmaf_rn(-kMagic, doors.scale_g, factors.x);
  // The table's values for the squares j = 8 n + 2 quad and the next, a rank
  // each.
  const int file = 7 - r + 2 * quad;
  const half* offsets =
      w.offset + (head * 15 + 2 * side) * 32 + file % 2 * 16 + file / 2 * 2;
  // softmax times gate as unsigned bytes with a scale per row, as A fragments
  // for 32 squares j each.
  uint32_t p[2][2][4];
  float p_scale[2][2];
  int sums[8][4];
#pragma unroll
  for (int round = 0; round < 4; ++round) {
    const int t = round / 2;  // which 16 rows of the warp
    const int e = round % 2;  // the first or the second eight of them
    const int group = 2 * side + 4 * t + e;
    half* rows = sm.rows[warp];
    half2 fixed[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      copyAs<half2>(&fixed[n], offsets + (4 * t + e + 7 - n) * 32);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      *reinterpret_cast<uint4*>(rows + (i * 32 + lane) * 8) =
          make_uint4(0, 0, 0, 0);
    }
    __syncwarp();
#pragma nounroll
    for (int i = (group > 0 ? end[group - 1] : 0) + lane; i < end[group];
         i += 32) {
      rows[sm.place[i]] = sm.listed[i][h];
    }
    __syncwarp();
    if (e == 0) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        uint32_t b[2];
        ldmatrix_x2(b,
                    sm.k[h] + (n * 8 + lane % 8) * kDepth + lane / 8 % 2 * 16);
        mma_8bit(sums[n], q[t], b, zero);
      }
    }
    uint32_t listed[2][4];  // four times eight squares j each
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      ldmatrix_x4(listed[i], rows + lane % 8 * kTokens +
                                 ((i * 4 + lane / 8) ^ lane % 8) * 8);
    }
    async_wait();
    __syncthreads();
    const uint8_t* edge_rows =
        (e == 0 ? sm.edge0 : sm.edge1) + side * kGroup + lane * 16;
    // What the next round needs. In the last one all have read K and the edge
    // state of the round before: V and the gate take their places.
    const auto request = [&](int n) {
      if (round < 3) {
        if (n % 2 == 0 && n < 4) request_edges(round + 1, n / 2);
        if (n == 3) async_commit();
      } else {
        if (n < 2) async_copy_part(sm.edge0, parts + 2 * kPart, n);
        if (n >= 2 && n < 4) async_copy_part(sm.k, parts + 3 * kPart, n - 2);
        if (n == 4) async_commit();
      }
    };

    float y[8][2];
    float total = 0.0f, top = 0.0f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      uint32_t x[2][4];
      ldmatrix_x4(x[0], edge_rows + n * 1024);
      ldmatrix_x4(x[1], edge_rows + n * 1024 + 512);
      int em[4], g[2];
      doors(x, zero, em, g);
      request(n);
      const half2 add = __hadd2_rn(
          fixed[n], *reinterpret_cast<const half2*>(&listed[n / 4][n % 4]));
      const float2 adds = __half22float2(add);
      [[maybe_unused]] float logit[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        float l = __fmaf_rn(__int_as_float(sums[n][e * 2 + k]), scale_s,
                            k == 0 ? adds.x : adds.y);
        l = __fmaf_rn(__int_as_float(em[k * 2]), doors.scale_e, l);
        l = __fmaf_rn(-kMagic, scale_se, l);
        const float m =
            __fmaf_rn(__int_as_float(em[k * 2 + 1]), doors.scale_m, base_m);
        l = fminf(__fmaf_rn(l, m, -kShift), kTop);
        logit[k] = l;
        l = fast_exp2(l);
        total += l;
        const float gate =
            fast_tanh(__fmaf_rn(__int_as_float(g[k]), doors.scale_g, base_g));
        y[n][k] = __fmaf_rn(l, gate, l);
        top = fmaxf(top, y[n][k]);
      }
      if constexpr (kLogits) {
        const uint32_t two = pack_h2((logit[0] + kShift) * (1.0f / kLog2E),
                                     (logit[1] + kShift) * (1.0f / kLog2E));
        copyAs<uint32_t>(rows + r * kTokens + n * 8 + quad * 2, &two);
      }
    }
    if constexpr (kLogits) {
      __syncwarp();
      half* dst =
          logits + ((position * 32 + head) * kTokens + group * 8) * kTokens;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        copyAs<uint4>(dst + (i * 32 + lane) * 8, rows + (i * 32 + lane) * 8);
      }
    }
    total += __shfl_xor_sync(0xffffffffu, total, 1);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
    top = fmaxf(top, 1e-37f);
    p_scale[t][e] = __fmul_rn(__fmul_rn(top, fast_rcp(fmaxf(total, 1e-37f))),
                              1.0f / 255.0f);
    const float inv = 255.0f * fast_rcp(top);
#pragma unroll
    for (int n = 0; n < 8; n += 2) {
      p[t][n / 4][n % 4 + e] =
          pack4(code_bits(y[n][0], inv), code_bits(y[n][1], inv),
                code_bits(y[n + 1][0], inv), code_bits(y[n + 1][1], inv));
    }
  }

  async_wait();
  __syncthreads();
  // Q, K, V and the gate of the block's heads have been read.
  static_assert(4 * kBlockPart == kBt6Warps * 32 * 128);
  discard_line(parts + threadIdx.x / 128 * kPart + threadIdx.x % 128 * 128);
  // P V. The B fragments want words of V over four squares j, a transposing
  // ldmatrix gives such of two j and two channels.
  int out[2][2][2][4];  // [which 16 rows][16 channels][the even or odd of them]
#pragma unroll
  for (int d = 0; d < 2; ++d) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t x[4];
      ldmatrix_x4_trans(
          x, sm.edge0 + h * kBt6HeadBytes + (j * 32 + lane) * kDepth + d * 16);
      const uint32_t even[2] = {__byte_perm(x[0], x[1], 0x6420),
                                __byte_perm(x[2], x[3], 0x6420)};
      const uint32_t odd[2] = {__byte_perm(x[0], x[1], 0x7531),
                               __byte_perm(x[2], x[3], 0x7531)};
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if (j == 0) {
          mma_8bit<true>(out[t][d][0], p[t][0], even, zero);
          mma_8bit<true>(out[t][d][1], p[t][0], odd, zero);
        } else {
          mma_8bit<true>(out[t][d][0], p[t][1], even, out[t][d][0]);
          mma_8bit<true>(out[t][d][1], p[t][1], odd, out[t][d][1]);
        }
      }
    }
  }
  // Times the output gate, minus the mean: the channels 4 quad to 4 quad + 3 of
  // each 16. The scale is one for the row's 256 channels of the block, which
  // are two blocks of 128 for the next layer.
  float v[2][2][8];
  const float half_gate = s.w * 0.5f;
  float mean[2][4];
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    half c[4];
    copyAs<uint2>(c, mu + head * kDepth + d * 16 + quad * 4);
#pragma unroll
    for (int k = 0; k < 4; ++k) mean[d][k] = __half2float(c[k]);
  }
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    uint32_t g[4];
    a_fragments(sm.k[h] + (side + 2 * t) * 16 * kDepth, g);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float f = p_scale[t][e] * s.z;
      const float f0 = f * -kMagic;
      float top = 0.0f;
      float block_top[2];
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        if constexpr (kFp4) top = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int8_t code = static_cast<int8_t>(g[d * 2 + e] >> k * 8);
          const float gate = fast_tanh(static_cast<float>(code) * half_gate);
          const float x =
              __fmaf_rn(__int_as_float(out[t][d][k % 2][e * 2 + k / 2]), f, f0);
          const float z = __fmaf_rn(x, gate, x - mean[d][k]);
          v[t][e][d * 4 + k] = z;
          top = fmaxf(top, fabsf(z));
        }
        block_top[d] = top;
      }
      if constexpr (kFp4) {
        store_fp4_blocks(v[t][e], block_top, head,
                         position * kTokens + (side + 2 * t) * 16 + e * 8 + r,
                         M, reinterpret_cast<uint8_t*>(scale),
                         &sm.codes[warp][(t * 16 + e * 8 + r) * 16]);
        continue;
      }
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
      if (quad == 0) {
        atomicMax(&sm.row_peak[(side + 2 * t) * 16 + e * 8 + r],
                  __float_as_uint(top));
      }
    }
  }
  if constexpr (kFp4) {
    __syncwarp();
    const int row = (side + 2 * (lane / 16)) * 16 + lane % 16;
    copyAs<uint4>(codes + Fp4CodePlace(M, position * kTokens + row, head * 32),
                  sm.codes[warp] + lane * 16);
    return;
  }
  __syncthreads();
  int8_t* st = sm.codes[warp];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = (side + 2 * t) * 16 + e * 8 + r;
      const float s_row =
          fmaxf(__uint_as_float(sm.row_peak[row]), 1e-20f) * (1.0f / 127.0f);
      const float inv = fast_rcp(s_row);
      if (quad == 0 && h < 2) {
        scale[static_cast<size_t>(first_head / 4 + h) * M + position * kTokens +
              row] = s_row;
      }
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const float* x = &v[t][e][d * 4];
        *reinterpret_cast<uint32_t*>(
            &st[(t * 16 + e * 8 + r) * kDepth + d * 16 + quad * 4]) =
            pack4(code_bits(x[0], inv), code_bits(x[1], inv),
                  code_bits(x[2], inv), code_bits(x[3], inv));
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int row = lane / 2;
    const int col = lane % 2 * 16;
    copyAs<uint4>(codes +
                      (position * kTokens + (side + 2 * t) * 16 + row) * 1024 +
                      head * kDepth + col,
                  st + (t * 16 + row) * kDepth + col);
  }
}

}  // namespace int8
}  // namespace NS_BACKEND
}  // namespace lczero
