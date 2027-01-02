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

// Host side: weights in the order in which the kernels of int8_bt6.cuh load
// them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "neural/backends/cuda/int8_bt6.h"

namespace lczero {
namespace NS_BACKEND {

// Two FP16 values as the word of a fragment.
inline uint32_t HalfPair(float a, float b) {
  const half h[2] = {__float2half(a), __float2half(b)};
  uint32_t word;
  std::memcpy(&word, h, 4);
  return word;
}

// The pair stream of a pair of squares without channels, [225][16].
inline std::vector<float> Bt6PairOffsets(const std::vector<float>& t_off) {
  std::vector<float> z(225 * 16);
  for (int o = 0; o < 225; ++o) {
    double s = 0.0;
    for (int c = 0; c < 16; ++c)
      s += double(t_off[o * 16 + c]) * t_off[o * 16 + c];
    const double inv = 1.0 / std::sqrt(s / 16 + 1e-6);
    for (int c = 0; c < 16; ++c) z[o * 16 + c] = float(t_off[o * 16 + c] * inv);
  }
  return z;
}

// Bt6AttentionWeights. The inputs are [32 heads], times [16], [34 channels] or
// [34][32], z0 is [225][16].
struct Bt6AttentionFragments {
  std::vector<float> doors;
  std::vector<half> offset;
  std::vector<uint2> gate;
  std::vector<half> attack;
  std::vector<uint2> pair;

  using Values = const std::vector<float>&;
  Bt6AttentionFragments(Values e_w, Values m_w, Values g_w, Values g_b,
                        Values t_node, Values t_edge, Values pair_w, Values z0,
                        Values attack_w, Values gate_q, Values gate_k)
      : doors(32 * kBt6DoorWeights),
        offset(32 * 15 * 32),
        gate(32 * 2 * 5 * 32),
        attack(32 * 2 * 5 * 16),
        pair(4 * 32) {
    constexpr float kLog2E = 1.44269504f;
    for (int h = 0; h < 32; ++h) {
      const float node = t_node[h] * kLog2E;
      float* d = &doors[h * kBt6DoorWeights];
      for (int c = 0; c < 16; ++c) {
        d[c] = e_w[h * 16 + c] * t_edge[h] * kLog2E;
        d[16 + c] = m_w[h * 16 + c];
        d[32 + c] = g_w[h * 16 + c] * 0.5f;
      }
      d[48] = g_b[h] * 0.5f;
      d[49] = node / std::sqrt(32.0f);
      for (int k = 0; k < 225; ++k) {
        double s = 0.0;  // in float the last bit depends on the compiler
        for (int c = 0; c < 16; ++c)
          s += double(pair_w[h * 16 + c]) * z0[k * 16 + c];
        half* row = &offset[(h * 15 + k / 15) * 32];
        const int file = 14 - k % 15;
        row[file] = __float2half(float(s * node));
        if (file > 0) row[16 + file - 1] = row[file];
      }
      for (int k = 0; k < 4; ++k) {
        const auto two = [&](int c) {
          return HalfPair(pair_w[h * 16 + c] * node,
                          pair_w[h * 16 + c + 1] * node);
        };
        pair[h / 8 * 32 + h % 8 * 4 + k] =
            make_uint2(two(2 * k), two(8 + 2 * k));
      }
      for (int side = 0; side < 2; ++side) {
        InitGates(h, side, side == 0 ? gate_q : gate_k,
                  side == 0 ? &attack_w[h * 34] : nullptr, node);
      }
    }
  }

 private:
  void InitGates(int h, int side, Values w, const float* bias, float factor) {
    // Column c of the MMAs has the channel whose place in a row it gets.
    const auto channel = [](int c) { return c < 32 ? Bt6HeadOrder(c) : c; };
    std::vector<int8_t> codes(40 * 32);
    for (int c = 0; c < 34; ++c) {
      const float* row = &w[(h * 34 + channel(c)) * 32];
      float top = 1e-20f;
      for (int k = 0; k < 32; ++k) top = std::max(top, std::fabs(row[k]));
      const float scale = top / 127.0f;
      for (int k = 0; k < 32; ++k) {
        codes[c * 32 + k] = static_cast<int8_t>(std::lrint(row[k] / scale));
      }
      half* f = &attack[(((h * 2 + side) * 5 + c / 8) * 4 + c % 8 / 2) * 4];
      f[c % 2] = __float2half(scale * factor * kBt6AttackUnit);
      f[2 + c % 2] =
          __float2half(bias != nullptr ? bias[channel(c)] * factor : 0.0f);
    }
    for (int n = 0; n < 5; ++n) {
      for (int lane = 0; lane < 32; ++lane) {
        const int8_t* row = &codes[(n * 8 + lane / 4) * 32 + lane % 4 * 4];
        uint2& out = gate[((h * 2 + side) * 5 + n) * 32 + lane];
        std::memcpy(&out.x, row, 4);
        std::memcpy(&out.y, row + 16, 4);
      }
    }
  }
};

// For a matrix w(row, k): the A fragments of m16n8k16s, 16 rows and 16 k each,
// as [row group][k group][32 lanes].
template <class W>
std::vector<uint4> Bt6AFragments(int row_groups, int k_groups, const W& w) {
  std::vector<uint4> out;
  for (int m = 0; m < row_groups; ++m) {
    for (int s = 0; s < k_groups; ++s) {
      for (int lane = 0; lane < 32; ++lane) {
        const auto pair = [&](int row, int k) {
          row += m * 16 + lane / 4;
          k += s * 16 + lane % 4 * 2;
          return HalfPair(w(row, k), w(row, k + 1));
        };
        out.push_back(
            make_uint4(pair(0, 0), pair(8, 0), pair(0, 8), pair(8, 8)));
      }
    }
  }
  return out;
}

// For w(k, col): the B fragments of two m16n8k16s, for (k0, col0) and (k1,
// col1).
template <class W>
void Bt6BFragments(int k0, int col0, int k1, int col1, const W& w,
                   std::vector<uint4>& out) {
  for (int lane = 0; lane < 32; ++lane) {
    const auto pair = [&](int k, int col) {
      k += lane % 4 * 2;
      col += lane / 4;
      return HalfPair(w(k, col), w(k + 1, col));
    };
    out.push_back(make_uint4(pair(k0, col0), pair(k0 + 8, col0), pair(k1, col1),
                             pair(k1 + 8, col1)));
  }
}

// The weights of an update of the edge stream, row-major [inputs, outputs].
struct Bt6EdgeFragments {
  std::vector<uint4> o_e, tri_in, tri_o, ffn_in, ffn_out;
  Bt6EdgeFragments(const std::vector<float>& oe,
                   const std::vector<float>& tri_v,
                   const std::vector<float>& tri_eg,
                   const std::vector<float>& tri_out,
                   const std::vector<float>& in, const std::vector<float>& rev,
                   const std::vector<float>& ffn) {
    o_e = Bt6AFragments(1, 2, [&](int c, int h) { return oe[h * 16 + c]; });
    tri_in = Bt6AFragments(3, 1, [&](int o, int c) {
      return o < 32 ? tri_v[c * 32 + o] : tri_eg[c * 16 + o - 32];
    });
    // Input k of the MMA: lane q brings the four channels of the slices q and,
    // in the second MMA, q + 4.
    const auto tri = [&](int k, int c) {
      const int slice = k / 16 * 4 + k % 8 / 2;
      return tri_out[(slice * 4 + k % 16 / 8 * 2 + k % 2) * 16 + c];
    };
    for (int n = 0; n < 2; ++n) Bt6BFragments(0, n * 8, 16, n * 8, tri, tri_o);
    const auto both = [&](int k, int m) {
      return k < 16 ? in[k * 64 + m] : rev[(k - 16) * 64 + m];
    };
    for (int n = 0; n < 8; ++n)
      Bt6BFragments(0, n * 8, 16, n * 8, both, ffn_in);
    const auto last = [&](int m, int c) { return ffn[m * 16 + c]; };
    for (int s = 0; s < 4; ++s)
      Bt6BFragments(s * 16, 0, s * 16, 8, last, ffn_out);
  }
};

}  // namespace NS_BACKEND
}  // namespace lczero
