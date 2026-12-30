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

#pragma once

#include <cstddef>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(_MSC_VER)
#include <immintrin.h>
#define LC0_SMOLGEN_AVX512
#endif

#include "neural/backends/shared/activation.h"

namespace lczero {

class PackedSmolgen {
 public:
  void Pack(const std::vector<float>& basis) {
#ifdef LC0_SMOLGEN_AVX512
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("fma") ||
        basis.empty() || basis.size() % kPlane != 0) {
      return;
    }
    width_ = basis.size() / kPlane;
    weights_.resize(basis.size());
    // Store each 32-destination strip in coefficient-major order. Each
    // coefficient then consumes one contiguous pair of vector loads.
    for (size_t i = 0; i < kPlane; i += kStrip) {
      for (size_t d = 0; d < width_; ++d) {
        for (size_t j = 0; j < kStrip; ++j) {
          weights_[i * width_ + d * kStrip + j] = basis[(i + j) * width_ + d];
        }
      }
    }
#else
    (void)basis;
#endif
  }

  bool CanUse(size_t batch, int heads, int outputs) const {
    return batch == 1 && heads > 0 && heads % kTile == 0 && outputs > 0 &&
           outputs % heads == 0 && static_cast<size_t>(outputs / heads) == width_;
  }

  // Called only after CanUse. Tile the head dimension to bound register use
  // independently of network size. QK is [head][source][destination].
#ifdef LC0_SMOLGEN_AVX512
  __attribute__((target("avx512f,fma")))
#endif
  void AddAndSoftmax([[maybe_unused]] int heads,
                     [[maybe_unused]] const float* coefficients,
                     [[maybe_unused]] float* qk) const {
#ifdef LC0_SMOLGEN_AVX512
    for (int first = 0; first < heads; first += kTile) {
      for (size_t row = 0; row < kPlane; row += kSquares) {
        for (size_t col = row; col < row + kSquares; col += kStrip) {
          __m512 lo[kTile] = {}, hi[kTile] = {};
          const float* w = weights_.data() + col * width_;
          for (size_t d = 0; d < width_; ++d, w += kStrip) {
            const __m512 a = _mm512_loadu_ps(w);
            const __m512 b = _mm512_loadu_ps(w + 16);
            for (int h = 0; h < kTile; ++h) {
              const __m512 x =
                  _mm512_set1_ps(coefficients[(first + h) * width_ + d]);
              lo[h] = _mm512_fmadd_ps(x, a, lo[h]);
              hi[h] = _mm512_fmadd_ps(x, b, hi[h]);
            }
          }
          for (int h = 0; h < kTile; ++h) {
            float* p = qk + (first + h) * kPlane + col;
            _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), lo[h]));
            _mm512_storeu_ps(p + 16,
                             _mm512_add_ps(_mm512_loadu_ps(p + 16), hi[h]));
          }
        }
        for (int h = 0; h < kTile; ++h) {
          float* p = qk + (first + h) * kPlane + row;
          SoftmaxActivation(kSquares, p, p);
        }
      }
    }
#endif
  }

 private:
  static constexpr int kTile = 8;
  static constexpr size_t kStrip = 32;
  static constexpr size_t kSquares = 64;
  static constexpr size_t kPlane = kSquares * kSquares;
  size_t width_ = 0;
  std::vector<float> weights_;
};

#ifdef LC0_SMOLGEN_AVX512
#undef LC0_SMOLGEN_AVX512
#endif

}  // namespace lczero
