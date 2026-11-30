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

#include <vector>

#include "neural/backends/blas/blas.h"
#include "neural/backends/shared/activation.h"

namespace lczero {

// The shared Smolgen basis is identical across encoder layers of one network.
// Pack its destination-square dimension contiguously for a row of all heads.
class PackedSmolgen {
 public:
  static constexpr int kHeads = 8;
  static constexpr int kCoefficients = 256;
  static constexpr int kSquares = 64;
  void Pack([[maybe_unused]] const std::vector<float>& basis) {
#if defined(EIGEN_VECTORIZE_AVX512) && defined(__FMA__)
    if (basis.size() != kSquares * kSquares * kCoefficients) return;
    weights_.resize(basis.size());
    for (int row = 0; row < kSquares; ++row) {
      for (int d = 0; d < kCoefficients; ++d) {
        for (int col = 0; col < kSquares; ++col) {
          weights_[(row * kCoefficients + d) * kSquares + col] =
              basis[(row * kSquares + col) * kCoefficients + d];
        }
      }
    }
#endif
  }
  bool available() const { return !weights_.empty(); }

  // QK is [head][source square][destination square]. Apply softmax before
  // moving to the next row so a second full attention tensor is unnecessary.
  void AddAndSoftmax([[maybe_unused]] const float* coefficients,
                     [[maybe_unused]] float* qk) const {
#if defined(EIGEN_VECTORIZE_AVX512) && defined(__FMA__)
    for (int row = 0; row < kSquares; ++row) {
      for (int col = 0; col < kSquares; col += 16) {
        __m512 sums[kHeads];
        for (auto& sum : sums) sum = _mm512_setzero_ps();
        const float* basis =
            weights_.data() + row * kCoefficients * kSquares + col;
        for (int d = 0; d < kCoefficients; ++d) {
          const __m512 weight = _mm512_loadu_ps(basis + d * kSquares);
          for (int h = 0; h < kHeads; ++h) {
            sums[h] = _mm512_fmadd_ps(
                _mm512_set1_ps(coefficients[h * kCoefficients + d]), weight,
                sums[h]);
          }
        }
        for (int h = 0; h < kHeads; ++h) {
          float* target = qk + (h * kSquares + row) * kSquares + col;
          _mm512_storeu_ps(target,
                           _mm512_add_ps(_mm512_loadu_ps(target), sums[h]));
        }
      }
      for (int h = 0; h < kHeads; ++h) {
        float* target = qk + (h * kSquares + row) * kSquares;
        SoftmaxActivation(kSquares, target, target);
      }
    }
#endif
  }

 private:
  std::vector<float> weights_;
};
}  // namespace lczero
