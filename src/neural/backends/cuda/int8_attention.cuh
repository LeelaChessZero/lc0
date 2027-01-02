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

// The QKV projection (INT8 GEMM, row-scaled input) and the attention of an
// encoder block in one kernel (see INT8.md):
//   P = softmax(Q K^T / sqrt(32) + smolgen),  out = P V
// for 64 tokens and a head depth of 32. It writes the block-scaled INT8 input
// of the output projection; Q, K, V and out never go to global memory.
//
// A thread block takes two positions or one (kRows = 128 or 64 rows) and four
// heads (128 columns of each of K, Q and V), and each of its warps one head of
// one position. The GEMM runs as three passes over the same rows: K goes to
// shared memory, Q stays in registers, where the logits and the softmax follow
// at once, and V goes over K.
#pragma once

#include "neural/backends/cuda/int8_gemm.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

constexpr int kTokens = kPartRows;
constexpr int kDepth = kPartCols;

// c += a b^T for 16 rows, 8 columns and 16 FP16 channels, on the fragments of
// m16n8k16. sm_75 computes it as two m16n8k8.
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4],
                                        const uint32_t (&b)[2]) {
  if constexpr (kCpAsync) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      asm volatile(
          "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
          "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
          : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
          : "r"(a[2 * i]), "r"(a[2 * i + 1]), "r"(b[i]));
    }
  }
}

// As ldmatrix_x2(), transposed.
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t* d, const void* p) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0,%1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1])
      : "r"(shared_address(p))
      : "memory");
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  const half2 h = __float22half2_rn(make_float2(lo, hi));
  return *reinterpret_cast<const uint32_t*>(&h);
}

// p = softmax(q K^T / sqrt(32) + bias) for 16 query rows, bias [16, 64]. A lane
// has row i = lane / 4 (q[n][0], q[n][1]) and row i + 8 (q[n][2], q[n][3]), and
// in each the elements 8 n + 2 (lane % 4) and the next. p is packed as the FP16
// fragments of the A operand of P V.
__device__ __forceinline__ void softmax_rows(const float (&q)[4][4],
                                             const half* k, const half* bias,
                                             uint32_t (&p)[4][4]) {
  const int lane = threadIdx.x & 31;
  // Requested before the MMAs, during which it arrives.
  half2 w[8][2];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      copyAs<half2>(&w[n][e],
                    &bias[(lane / 4 + e * 8) * kTokens + n * 8 + lane % 4 * 2]);
    }
  }
  float v[8][4] = {};
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const uint32_t a[4] = {pack_h2(q[2 * s][0], q[2 * s][1]),
                           pack_h2(q[2 * s][2], q[2 * s][3]),
                           pack_h2(q[2 * s + 1][0], q[2 * s + 1][1]),
                           pack_h2(q[2 * s + 1][2], q[2 * s + 1][3])};
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      uint32_t b[2];
      ldmatrix_x2(
          b, k + staged_offset(8 * n + lane % 8, 16 * s + lane / 8 % 2 * 8));
      mma_f16(v[n], a, b);
    }
  }
  constexpr float kFactor = 0.17677669f;  // 1 / sqrt(kDepth)
#pragma unroll
  for (int e = 0; e < 4; e += 2) {
    float top = -3.0e38f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float2 b = __half22float2(w[n][e / 2]);
      v[n][e] = __fmaf_rn(v[n][e], kFactor, b.x);
      v[n][e + 1] = __fmaf_rn(v[n][e + 1], kFactor, b.y);
      top = fmaxf(top, fmaxf(v[n][e], v[n][e + 1]));
    }
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
    float sum = 0.0f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      v[n][e] = __expf(v[n][e] - top);
      v[n][e + 1] = __expf(v[n][e + 1] - top);
      sum += v[n][e] + v[n][e + 1];
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      p[n / 2][n % 2 * 2 + e / 2] = pack_h2(v[n][e] * inv, v[n][e + 1] * inv);
    }
  }
}

// A [M, K] with row scales, M = 64 * positions; B [N, K], N = 3 * d_model: the
// K, the Q and the V rows; smolgen [positions, heads, 64, 64]. codes [M,
// d_model], scale [d_model / 128, M] = INT8 form of out - mu. Each thread block
// computes one of the M / kRows x d_model / 128 tiles, numbered row by row.
template <int kRows>
__global__ __launch_bounds__(2 * kRows, 1) void attention_int8_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ scale_A, const float* __restrict__ scale_B,
    const half* __restrict__ bias, int M, int N, int K,
    const half* __restrict__ smolgen, const half* __restrict__ mu,
    int8_t* __restrict__ codes, float* __restrict__ scale) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int d_model = N / 3;
  const int chunks = K / kChunk;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  // The first row and column of the block's tile, and of this warp's part.
  const int tile_row = blockIdx.x / (d_model / kTile) * kRows;
  const int tile_col = blockIdx.x % (d_model / kTile) * kTile;
  const int row0 = tile_row + warp / 4 * kPartRows;
  const int col0 = tile_col + warp % 4 * kPartCols;

  const auto where = [&](int g, int& k, int& a_row, int& b_row) {
    k = g % chunks * kChunk;
    a_row = tile_row;
    b_row = g / chunks * d_model + tile_col;
  };
  OperandStream<kRows, decltype(where)> ops{A, B,     M,    N,
                                            K, where, smem, 3 * chunks};
  ops.start();
  float s[4][2];
  load_row_scales(scale_A + row0, lane, s);
  half* kv = reinterpret_cast<half*>(smem + kStagingOffset) +
             warp * kPartRows * kPartCols;
  uint32_t p[4][4][4];
  for (int pass = 0, g = 0; pass < 3; ++pass) {
    IntPart sum = {};
    for (int i = 0; i < chunks; ++i, ++g) {
      ops.wait(g);
      mma_chunk(ops, g, sum);
    }
    ops.rest();
    Part v = {};
    const int col = pass * d_model + col0;
    fold(sum, s, v);
    apply_bias(scale_B + col, bias + col, lane, v);
    if (pass != 1) {
      stage_fp16(v, lane, kv);
      __syncwarp();
      continue;
    }
    const half* smolgen_head =
        smolgen + static_cast<size_t>(row0 / kTokens * (d_model / kDepth) +
                                      col0 / kDepth) *
                      (kTokens * kTokens);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      softmax_rows(v[m], kv, smolgen_head + m * 16 * kTokens, p[m]);
    }
  }

  Part out = {};
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        uint32_t b[2];
        ldmatrix_x2_trans(b, kv + staged_offset(16 * t + lane % 16, 8 * n));
        mma_f16(out[m][n], p[m][t], b);
      }
    }
  }
  center(mu + col0, lane, out);
  store_int8(out, row0, col0, smem, codes, scale, M, d_model);
}

}  // namespace int8
}  // namespace NS_BACKEND
}  // namespace lczero
