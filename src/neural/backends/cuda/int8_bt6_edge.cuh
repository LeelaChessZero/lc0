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

// The updates of the edge stream of a BT6 network (see INT8.md, and net.proto:
// EdgeStreamUpdate), with FP16 tensor-core products. For the state e of the
// square pairs (i, j), 16 channels each, and the logits L of the block before:
//   e += sum_h L[h] o_e[h]                                      bt6_edge_in
//   v, a = rms(e) (tri_v, tri_eg) + (0, tri_eg_b)
//   A = softmax(a) sigmoid(g), over k for "in" (i, k) and "out" (k, i)
//   t[i, j] = (sum_k A_in[i, k] v_in[k, j],
//              sum_k A_out[k, i] v_out[j, k])                   bt6_triplet
//   e += t tri_o                                                bt6_edge_out
//   e = rms(e + relu(rms(e) (ffn_in, transposed: ffn_rev) + b) ffn_out)
//   codes = INT8 form of e                                      bt6_edge_codes
// The triplet has four heads of four channels on each side: "slices" s = 4 side
// + head, stored as matrices [s][64][64][4].
#pragma once

#include "neural/backends/cuda/int8_bt6.h"
#include "neural/backends/cuda/int8_bt6_math.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

__device__ __forceinline__ float fast_sigmoid(float x) {
  return __fmaf_rn(fast_tanh(x * 0.5f), 0.5f, 0.5f);
}
// Sum over the lanes that share lane % 4.
__device__ __forceinline__ float sum_rows(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 4);
  x += __shfl_xor_sync(0xffffffffu, x, 8);
  return x + __shfl_xor_sync(0xffffffffu, x, 16);
}
// Sum and maximum over the lanes that share lane / 4.
__device__ __forceinline__ float sum_quad(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1);
  return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
__device__ __forceinline__ float max_quad(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
__device__ __forceinline__ void put_half(half* p, float x) {
  *p = __float2half_rn(x);
}

// Element (row, col) of a matrix with rows of 2^k * 64 values in shared memory:
// the 16-byte pieces of eight rows at the same column are in different banks.
__device__ __forceinline__ int swizzled(int row, int col, int width) {
  return row * width + (col ^ ((row & 7) << 3));
}

// One warp per position and square i, eight in a block. e += the readback
// [N, 64, 64, 16], v [N, 8 slices, 64, 64, 4], a_in: the attention A_in; a_out:
// the logits of A_out, without the bias, and gate_out: its gates, all [N, 4
// heads, 64, 64].
__global__ __launch_bounds__(256) void bt6_edge_in_kernel(
    half* e, const half* __restrict__ logits, const Bt6EdgeWeights w,
    half* __restrict__ v, half* __restrict__ a_in, half* __restrict__ a_out,
    half* __restrict__ gate_out) {
  __shared__ __align__(128) half s_l[8][32 * 64];  // also: v, 8 slices
  __shared__ __align__(128) half s_e[8][64 * 16];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int r = lane / 4;
  const int q = lane % 4;
  const size_t n = blockIdx.x / 8;
  const int i = blockIdx.x % 8 * 8 + warp;
  half* l = s_l[warp];
  half* x = s_e[warp];
  logits += (n * 32 * 64 + i) * 64;
  const size_t row = (n * 64 + i) * 64 * 16;

  uint4 lv[8], ev[4], wa[2], wt[3];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    copyAs<uint4>(
        &lv[k],
        logits + static_cast<size_t>(k * 4 + lane / 8) * 4096 + lane % 8 * 8);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    copyAs<uint4>(&ev[k], e + row + (k * 32 + lane) * 8);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) wa[k] = w.o_e[k * 32 + lane];
#pragma unroll
  for (int k = 0; k < 3; ++k) wt[k] = w.tri_in[k * 32 + lane];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    copyAs<uint4>(l + swizzled(k * 4 + lane / 8, lane % 8 * 8, 64), &lv[k]);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) copyAs<uint4>(x + (k * 32 + lane) * 8, &ev[k]);
  __syncwarp();
  discard_line(logits + static_cast<size_t>(lane) * 4096);

  // The new e for the channels r, r + 8 (rows) and the squares j = 8 n + 2 q,
  // + 1.
  float c1[8][4] = {};
  const auto words = [](const uint4& u, uint32_t(&a)[4]) {
    a[0] = u.x;
    a[1] = u.y;
    a[2] = u.z;
    a[3] = u.w;
  };
  float inv[8][2];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t a[4], b[2];
      words(wa[s], a);
      ldmatrix_x2_trans(b, l + swizzled(16 * s + lane % 16, 8 * j, 64));
      mma_f16(c1[j], a, b);
    }
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      const half* at = x + (j * 8 + q * 2 + o) * 16 + r;
      c1[j][o] += __half2float(at[0]);
      c1[j][o + 2] += __half2float(at[8]);
      inv[j][o] = fast_rsqrt(
          sum_rows(c1[j][o] * c1[j][o] + c1[j][o + 2] * c1[j][o + 2]) *
              (1.0f / 16) +
          1e-6f);
    }
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      half* at = x + (j * 8 + q * 2 + o) * 16 + r;
      put_half(at, c1[j][o]);
      put_half(at + 8, c1[j][o + 2]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    copyAs<uint4>(e + row + (k * 32 + lane) * 8, x + (k * 32 + lane) * 8);
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      half* at = x + (j * 8 + q * 2 + o) * 16 + r;
      put_half(at, c1[j][o] * inv[j][o]);
      put_half(at + 8, c1[j][o + 2] * inv[j][o]);
    }
  }
  __syncwarp();

  // The outputs 16 m + r, + 8 of the triplet's projections (rows): v_in, v_out
  // and a_in, g_in, a_out, g_out, each of four heads.
  float c[3][8][4] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t b[2];
    ldmatrix_x2(b, x + (8 * j + lane % 8) * 16 + lane / 8 % 2 * 8);
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      uint32_t a[4];
      words(wt[m], a);
      mma_f16(c[m][j], a, b);
    }
  }
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int y = 0; y < 4; ++y) {
        const int out = m * 16 + r + y / 2 * 8;
        put_half(l + (out / 4 * 64 + j * 8 + q * 2 + y % 2) * 4 + out % 4,
                 c[m][j][y]);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    copyAs<uint4>(v + (((n * 8 + s) * 64 + i) * 64) * 4 + lane * 8,
                  l + s * 256 + lane * 8);
  }

  // Lanes with r < 4 have a_in and a_out of head r, those with r >= 4 the
  // gates.
  const int head = r % 4;
  const float2 bias = {w.tri_bias[4 + head], w.tri_bias[12 + head]};
  float top = -3.0e38f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    top = fmaxf(top, fmaxf(c[2][j][0], c[2][j][1]));
  }
  top = max_quad(top);
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      float& y = c[2][j][o];
      y = r < 4 ? fast_exp2((y - top) * kLog2E) : fast_sigmoid(y + bias.x);
      sum += y;
    }
  }
  const float scale = fast_rcp(sum_quad(sum));
  const size_t at = ((n * 4 + head) * 64 + i) * 64;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float g0 = __shfl_xor_sync(0xffffffffu, c[2][j][0], 16);
    const float g1 = __shfl_xor_sync(0xffffffffu, c[2][j][1], 16);
    const int col = j * 8 + q * 2;
    if (r < 4) {
      const uint32_t p =
          pack_h2(c[2][j][0] * scale * g0, c[2][j][1] * scale * g1);
      const uint32_t o = pack_h2(c[2][j][2], c[2][j][3]);
      copyAs<uint32_t>(a_in + at + col, &p);
      copyAs<uint32_t>(a_out + at + col, &o);
    } else {
      const uint32_t g = pack_h2(fast_sigmoid(c[2][j][2] + bias.y),
                                 fast_sigmoid(c[2][j][3] + bias.y));
      copyAs<uint32_t>(gate_out + at + col, &g);
    }
  }
}

// One block per position and head: t [N, 8 slices, 64, 64, 4], for both sides
// the product of a matrix [64, 64] and one of [64, 64 * 4].
struct Bt6TripletSmem {
  alignas(128) half v[64 * 256];
  alignas(128) half a[64 * 64];
  half raw[64 * 64];
  float part[4][64];
};
__global__ __launch_bounds__(128) void bt6_triplet_kernel(
    const half* __restrict__ v, const half* __restrict__ a_in,
    const half* __restrict__ a_out, const half* __restrict__ gate_out,
    half* __restrict__ t) {
  extern __shared__ __align__(128) uint8_t smem[];
  Bt6TripletSmem& sm = *reinterpret_cast<Bt6TripletSmem*>(smem);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int head = blockIdx.x % 4;
  const size_t n = blockIdx.x / 4;
  const size_t own = (n * 4 + head) * 4096;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const size_t slice = (n * 8 + side * 4 + head) * 4096 * 4;
    // Vectors of eight values: 512 of a matrix [64, 64], 2,048 of v.
    if (side == 0) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int at = k * 128 + threadIdx.x;
        copyAs<uint4>(&sm.a[swizzled(at / 8, at % 8 * 8, 64)],
                      a_in + own + at * 8);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int at = k * 128 + threadIdx.x;
        copyAs<uint4>(&sm.raw[at * 8], a_out + own + at * 8);
      }
    }
    uint4 x[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      copyAs<uint4>(&x[k], v + slice + (k * 128 + threadIdx.x) * 8);
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int at = k * 128 + threadIdx.x;
      if (side == 0) {
        copyAs<uint4>(&sm.v[swizzled(at / 32, at % 32 * 8, 256)], &x[k]);
      } else {
        // v_out[j][k] goes to row k, column j: two squares k in a vector.
        const int j = at / 32;
        const int sq = at % 32 * 2;
        copyAs<uint2>(&sm.v[swizzled(sq, j * 4, 256)], &x[k].x);
        copyAs<uint2>(&sm.v[swizzled(sq + 1, j * 4, 256)], &x[k].z);
      }
    }
    __syncthreads();
    // 32 KB of v and 8 KB of a have been read.
    discard_line(v + slice + threadIdx.x * 64);
    discard_line(v + slice + (128 + threadIdx.x) * 64);
    if (threadIdx.x < 64) {
      discard_line((side == 0 ? a_in : a_out) + own + threadIdx.x * 64);
    }
    if (side == 1) {
      // The softmax of a_out[k][i] over k. A thread has the squares i = lane
      // and lane + 32 and 16 squares k.
      float y[2][16];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float top = -3.0e38f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          y[c][k] = __half2float(sm.raw[(warp * 16 + k) * 64 + c * 32 + lane]);
          top = fmaxf(top, y[c][k]);
        }
        sm.part[warp][c * 32 + lane] = top;
      }
      __syncthreads();
      float sum[2] = {};
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float top = sm.part[0][c * 32 + lane];
#pragma unroll
        for (int k = 1; k < 4; ++k) {
          top = fmaxf(top, sm.part[k][c * 32 + lane]);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          y[c][k] = fast_exp2((y[c][k] - top) * kLog2E);
          sum[c] += y[c][k];
        }
      }
      // The gates may take the place of the logits.
      uint4 g[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        copyAs<uint4>(&g[k], gate_out + own + (k * 128 + threadIdx.x) * 8);
      }
      __syncthreads();
#pragma unroll
      for (int c = 0; c < 2; ++c) sm.part[warp][c * 32 + lane] = sum[c];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        copyAs<uint4>(&sm.raw[(k * 128 + threadIdx.x) * 8], &g[k]);
      }
      __syncthreads();
      if (threadIdx.x < 64) discard_line(gate_out + own + threadIdx.x * 64);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float all = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) all += sm.part[k][c * 32 + lane];
        const float scale = fast_rcp(all);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const int i = c * 32 + lane;
          const int sq = warp * 16 + k;
          put_half(&sm.a[swizzled(i, sq, 64)],
                   y[c][k] * scale * __half2float(sm.raw[sq * 64 + i]));
        }
      }
      __syncthreads();
    }
    // A warp has 64 of the 256 columns.
    float c[4][8][4] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t a[4][4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        ldmatrix_x4(
            a[m],
            &sm.a[swizzled(16 * m + lane % 16, 16 * s + lane / 16 * 8, 64)]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b[2];
        ldmatrix_x2_trans(
            b, &sm.v[swizzled(16 * s + lane % 16, warp * 64 + 8 * j, 256)]);
#pragma unroll
        for (int m = 0; m < 4; ++m) mma_f16(c[m][j], a[m], b);
      }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int y = 0; y < 4; y += 2) {
          const uint32_t p = pack_h2(c[m][j][y], c[m][j][y + 1]);
          copyAs<uint32_t>(
              &sm.v[swizzled(16 * m + lane / 4 + y * 4,
                             warp * 64 + 8 * j + lane % 4 * 2, 256)],
              &p);
        }
      }
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      // Rows of 64 values of this warp: eight vectors.
      const int row = k * 4 + lane / 8;
      const int col = warp * 64 + lane % 8 * 8;
      copyAs<uint4>(t + slice + row * 256 + col,
                    &sm.v[swizzled(row, col, 256)]);
    }
    __syncthreads();
  }
}

// e = rms(e2 + relu(...) ffn_out) with e2 = e + t tri_o; peak [N, 2, 16]: the
// largest value of each channel. A block has half of a position's pairs: the
// two tiles of 32 x 32 on the diagonal, or the other two, which are each
// other's transposes, so that every pair's transpose is in the block.
__global__ __launch_bounds__(256, 1) void bt6_edge_out_kernel(
    const half* __restrict__ t, const Bt6EdgeWeights w, half* e,
    float* __restrict__ peak) {
  extern __shared__ __align__(128) uint8_t smem[];
  half* x = reinterpret_cast<half*>(smem);  // rms(e2) [2 tiles][32][32][16]
  float* tops = reinterpret_cast<float*>(smem + 2 * 1024 * 16 * sizeof(half));
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int r = lane / 4;
  const int q = lane % 4;
  const size_t n = blockIdx.x / 2;
  const int off = blockIdx.x % 2;
  // Piece h (0, 8) of the channels of pair (row, col) of a tile. The two pieces
  // of eight rows, and of eight columns, are spread over the banks.
  const auto at = [&](int tile, int row, int col, int h) {
    const int piece = (row * 32 + col) * 2 + h / 8;
    return x + (tile * 2048 + (piece ^ (row & 7))) * 8;
  };
  // Group g of the warp: the pairs (row, 16 half .. + 15) of a tile.
  const int tile = warp / 4;
  const auto group = [&](int g, int& row, int& col) {
    row = warp % 4 * 8 + g / 2;
    col = g % 2 * 16;
  };
  e += n * 4096 * 16;
  t += n * 8 * 4096 * 4;

  uint4 wo[2], wi[8], wf[4];
#pragma unroll
  for (int k = 0; k < 2; ++k) wo[k] = w.tri_o[k * 32 + lane];
  float v[16][2][4];
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    int row, col;
    group(g, row, col);
    const int i = tile * 32 + row;
    const int j = (tile ^ off) * 32 + col + r;
    uint2 s0[2], s1[2];
    half2 own[2][2];
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      const size_t pair = i * 64 + j + y * 8;
      copyAs<uint2>(&s0[y], t + (static_cast<size_t>(q) * 4096 + pair) * 4);
      copyAs<uint2>(&s1[y], t + (static_cast<size_t>(q + 4) * 4096 + pair) * 4);
      copyAs<half2>(&own[y][0], e + pair * 16 + q * 2);
      copyAs<half2>(&own[y][1], e + pair * 16 + q * 2 + 8);
    }
    const uint32_t a0[4] = {s0[0].x, s0[1].x, s0[0].y, s0[1].y};
    const uint32_t a1[4] = {s1[0].x, s1[1].x, s1[0].y, s1[1].y};
    float ss[2] = {};
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const uint32_t b0[2] = {wo[c].x, wo[c].y};
      const uint32_t b1[2] = {wo[c].z, wo[c].w};
      const float2 u = __half22float2(own[0][c]);
      const float2 d = __half22float2(own[1][c]);
      v[g][c][0] = u.x;
      v[g][c][1] = u.y;
      v[g][c][2] = d.x;
      v[g][c][3] = d.y;
      mma_f16(v[g][c], a0, b0);
      mma_f16(v[g][c], a1, b1);
      ss[0] += v[g][c][0] * v[g][c][0] + v[g][c][1] * v[g][c][1];
      ss[1] += v[g][c][2] * v[g][c][2] + v[g][c][3] * v[g][c][3];
    }
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      const float inv = fast_rsqrt(sum_quad(ss[y]) * (1.0f / 16) + 1e-6f);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint32_t p =
            pack_h2(v[g][c][y * 2] * inv, v[g][c][y * 2 + 1] * inv);
        copyAs<uint32_t>(at(tile, row, col + r + y * 8, c * 8) + q * 2, &p);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) wi[k] = w.ffn_in[k * 32 + lane];
#pragma unroll
  for (int k = 0; k < 4; ++k) wf[k] = w.ffn_out[k * 32 + lane];
  float2 bias[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    bias[k] = *reinterpret_cast<const float2*>(w.ffn_bias + k * 8 + q * 2);
  }
  __syncthreads();
  // The block's part of t has been read: of each slice and square i 32 squares
  // j, two lines.
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int line = k * 256 + threadIdx.x;
    const int i = line / 2 % 64;
    discard_line(t + (static_cast<size_t>(line / 128) * 4096 + i * 64 +
                      (i / 32 ^ off) * 32 + line % 2 * 16) *
                         4);
  }

  float top[4] = {};
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    int row, col;
    group(g, row, col);
    // The pairs' channels, and those of the transposes, which are in the same
    // tile on the diagonal and in the other one off it.
    uint32_t a[2][4];
    ldmatrix_x4(a[0], at(tile, row, col + lane % 16, lane / 16 * 8));
    ldmatrix_x4(a[1], at(tile ^ off, col + lane % 16, row, lane / 16 * 8));
    float h[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      h[k][0] = h[k][2] = bias[k].x;
      h[k][1] = h[k][3] = bias[k].y;
      const uint32_t b0[2] = {wi[k].x, wi[k].y};
      const uint32_t b1[2] = {wi[k].z, wi[k].w};
      mma_f16(h[k], a[0], b0);
      mma_f16(h[k], a[1], b1);
#pragma unroll
      for (int y = 0; y < 4; ++y) h[k][y] = fmaxf(h[k][y], 0.0f);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t f[4] = {pack_h2(h[2 * s][0], h[2 * s][1]),
                             pack_h2(h[2 * s][2], h[2 * s][3]),
                             pack_h2(h[2 * s + 1][0], h[2 * s + 1][1]),
                             pack_h2(h[2 * s + 1][2], h[2 * s + 1][3])};
      const uint32_t b0[2] = {wf[s].x, wf[s].y};
      const uint32_t b1[2] = {wf[s].z, wf[s].w};
      mma_f16(v[g][0], f, b0);
      mma_f16(v[g][1], f, b1);
    }
    const int i = tile * 32 + row;
    const int j = (tile ^ off) * 32 + col + r;
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      const float* u = &v[g][0][y * 2];
      const float* d = &v[g][1][y * 2];
      const float inv = fast_rsqrt(
          sum_quad(u[0] * u[0] + u[1] * u[1] + d[0] * d[0] + d[1] * d[1]) *
              (1.0f / 16) +
          1e-6f);
      const float z[4] = {u[0] * inv, u[1] * inv, d[0] * inv, d[1] * inv};
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(z[c]));
      const uint32_t p0 = pack_h2(z[0], z[1]);
      const uint32_t p1 = pack_h2(z[2], z[3]);
      half* to = e + (i * 64 + j + y * 8) * 16 + q * 2;
      copyAs<uint32_t>(to, &p0);
      copyAs<uint32_t>(to + 8, &p1);
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
#pragma unroll
    for (int d = 4; d < 32; d *= 2) {
      top[c] = fmaxf(top[c], __shfl_xor_sync(0xffffffffu, top[c], d));
    }
    if (r == 0) tops[warp * 16 + c / 2 * 8 + q * 2 + c % 2] = top[c];
  }
  __syncthreads();
  if (threadIdx.x < 16) {
    float z = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) z = fmaxf(z, tops[k * 16 + threadIdx.x]);
    peak[blockIdx.x * 16 + threadIdx.x] = z;
  }
}
constexpr int kEdgeOutSmem = 2 * 1024 * 16 * sizeof(half) + 8 * 16 * 4;

// The pair of squares `at` of 4,096, and with it all that the lanes of a warp
// store into the 256 words of Bt6Edge from at / 64 * 256.
__device__ __forceinline__ void edge_pair(int at, int& i, int& j) {
  i = at / 512 * 8 + at / 4 % 8;
  j = at / 64 % 8 * 8 + at % 4 * 2 + at / 32 % 2;
}
// The 16 channels x of pair `at` of a position's codes as INT8.
__device__ __forceinline__ void store_edge_codes(const half* x,
                                                 const float* inv, int at,
                                                 uint32_t* codes) {
  uint32_t* dst = codes + at / 64 * 256 + at % 64;
#pragma unroll
  for (int c = 0; c < 16; c += 4) {
    dst[(c / 8 * 2 + c / 4 % 2) * 64] =
        pack4(code_bits(__half2float(x[c]), inv[c]),
              code_bits(__half2float(x[c + 1]), inv[c + 1]),
              code_bits(__half2float(x[c + 2]), inv[c + 2]),
              code_bits(__half2float(x[c + 3]), inv[c + 3]));
  }
}

// codes, scale = INT8 form of e [N, 64, 64, 16], with the peaks of the two
// halves of a position.
__global__ __launch_bounds__(256) void bt6_edge_quantize_kernel(
    const half* __restrict__ e, const float* __restrict__ peak,
    uint32_t* __restrict__ codes, float* __restrict__ scale) {
  const size_t n = blockIdx.x / 4;
  float inv[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const float s =
        fmaxf(fmaxf(peak[n * 32 + c], peak[n * 32 + 16 + c]), 1e-6f) *
        (1.0f / 127.0f);
    if (threadIdx.x == 0 && blockIdx.x % 4 == 0) scale[n * 16 + c] = s;
    inv[c] = 1.0f / s;
  }
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int to = blockIdx.x % 4 * 1024 + p * 256 + threadIdx.x;
    int i, j;
    edge_pair(to, i, j);
    uint4 raw[2];
    copyAs<uint4>(&raw[0], e + ((n * 64 + i) * 64 + j) * 16);
    copyAs<uint4>(&raw[1], e + ((n * 64 + i) * 64 + j) * 16 + 8);
    store_edge_codes(reinterpret_cast<const half*>(raw), inv, to,
                     codes + n * 4096 * 4);
  }
}

}  // namespace int8
}  // namespace NS_BACKEND
}  // namespace lczero
