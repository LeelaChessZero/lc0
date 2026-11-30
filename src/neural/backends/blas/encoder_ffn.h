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

#include <algorithm>
#include <vector>

#include "neural/backends/blas/blas.h"
#include "neural/backends/shared/activation.h"
#include "neural/network_legacy.h"

namespace lczero {

// The final 16 rows use Eigen's own reduction order. These internal packing
// interfaces are specific to Eigen 3.4.0 and its single-threaded 48x4 kernel.
#if defined(EIGEN_VECTORIZE_AVX512) && defined(__FMA__) &&    \
    !defined(EIGEN_HAS_OPENMP) && EIGEN_WORLD_VERSION == 3 && \
    EIGEN_MAJOR_VERSION == 4 && EIGEN_MINOR_VERSION == 0
#define LC0_EIGEN_PACKED_FFN
#endif

class PackedFfnMatrix {
 public:
  using Buffer = std::vector<float, Eigen::aligned_allocator<float>>;
#ifdef LC0_EIGEN_PACKED_FFN
  PackedFfnMatrix(const std::vector<float>& weights, int inputs, int outputs)
      : inputs_(inputs), outputs_(outputs), kc_(inputs), mc_(outputs) {
    if (!((inputs == 256 && outputs == 1024) ||
          (inputs == 1024 && outputs == 256)) ||
        weights.size() != static_cast<size_t>(inputs * outputs))
      return;
    Index nc = 64;
    Eigen::internal::computeProductBlockingSizes<float, float>(kc_, mc_, nc);
    if (Traits::mr != 48 || Traits::nr != 4 || kc_ <= 0 || mc_ <= 0 ||
        (mc_ != outputs && mc_ % 48 != 0) || nc != 64)
      return;

    packed_.resize(weights.size());
    tail_.resize(inputs * 16);
    for (int o = 0; o < outputs; o += 64) {
      for (int j = 0; j < inputs; ++j) {
        for (int lane = 0; lane < 64; ++lane) {
          packed_[o * inputs + j * 64 + lane] =
              weights[(o + lane) * inputs + j];
        }
      }
    }
    LhsMapper original(weights.data(), inputs);
    for (Index s = 0; s < inputs; s += kc_) {
      PackWeights()(tail_.data() + s * 16,
                    original.getSubMapper(outputs - 16, s),
                    std::min<Index>(kc_, inputs - s), 16);
    }
  }

  bool CanMultiply(size_t batch) const {
    if (packed_.empty()) return false;
    Index kc = inputs_, mc = outputs_, nc = 64 * batch;
    Eigen::internal::computeProductBlockingSizes<float, float>(kc, mc, nc);
    // Interior row blocks must end on a full Eigen 48-row microtile.
    // With a 4-column boundary, the last 16 rows always take Eigen's
    // same four-column reduction, including when nc splits a board.
    return kc == kc_ && (mc == outputs_ || mc % 48 == 0) && nc % 4 == 0;
  }

  // One board is 64 square tokens. The caller owns the input packing scratch.
  void Multiply(const float* input, float* output, Buffer& scratch,
                bool wide) const {
    RhsMapper input_map(input, inputs_);
    OutMapper output_map(output, outputs_, 1);
    scratch.resize(kc_ * 64);
    for (int i = 0; i < 64; ++i) {
      std::fill_n(output + i * outputs_ + outputs_ - 16, 16, 0.0f);
    }
    for (Index s = 0; s < inputs_; s += kc_) {
      const int chunk = std::min<Index>(kc_, inputs_ - s);
      for (int o = 0; o < outputs_; o += 64) {
        const float* weights = packed_.data() + o * inputs_ + s * 64;
        int i = 0;
        if (wide) {
          for (; i + 6 <= 64; i += 6) {
            const float* x = input + i * inputs_ + s;
            float* y = output + i * outputs_ + o;
            if (o + 64 == outputs_) {
              MultiplyTile<3, 6>(x, weights, y, s != 0, chunk);
            } else {
              MultiplyTile<4, 6>(x, weights, y, s != 0, chunk);
            }
          }
        }
        for (; i < 64; i += 4) {
          const float* x = input + i * inputs_ + s;
          float* y = output + i * outputs_ + o;
          if (o + 64 == outputs_) {
            MultiplyTile<3>(x, weights, y, s != 0, chunk);
          } else {
            MultiplyTile<4>(x, weights, y, s != 0, chunk);
          }
        }
      }
      PackInput()(scratch.data(), input_map.getSubMapper(s, 0), chunk, 64);
      MultiplyTail()(output_map.getSubMapper(outputs_ - 16, 0),
                     tail_.data() + s * 16, scratch.data(), 16, chunk, 64,
                     1.0f);
    }
  }

 private:
  using Index = Eigen::Index;
  using Traits = Eigen::internal::gebp_traits<float, float>;
  using LhsMapper =
      Eigen::internal::const_blas_data_mapper<float, Index, Eigen::RowMajor>;
  using RhsMapper =
      Eigen::internal::const_blas_data_mapper<float, Index, Eigen::ColMajor>;
  using OutMapper =
      Eigen::internal::blas_data_mapper<float, Index, Eigen::ColMajor,
                                        Eigen::Unaligned, 1>;
  using PackWeights = Eigen::internal::gemm_pack_lhs<
      float, Index, LhsMapper, Traits::mr, Traits::LhsProgress,
      typename Traits::LhsPacket4Packing, Eigen::RowMajor>;
  using PackInput = Eigen::internal::gemm_pack_rhs<float, Index, RhsMapper,
                                                   Traits::nr, Eigen::ColMajor>;
  using MultiplyTail =
      Eigen::internal::gebp_kernel<float, float, Index, OutMapper, Traits::mr,
                                   Traits::nr, false, false>;
  template <int Vectors, int Rows = 4>
  void MultiplyTile(const float* input, const float* weights, float* output,
                    bool add, int chunk) const {
    __m512 sums[Rows][Vectors];
    for (auto& row : sums)
      for (auto& sum : row) sum = _mm512_setzero_ps();
    for (int j = 0; j < chunk; ++j) {
      __m512 panel[Vectors];
      for (int v = 0; v < Vectors; ++v)
        panel[v] = _mm512_loadu_ps(weights + j * 64 + v * 16);
      for (int row = 0; row < Rows; ++row) {
        const __m512 x = _mm512_set1_ps(input[row * inputs_ + j]);
        for (int v = 0; v < Vectors; ++v)
          sums[row][v] = _mm512_fmadd_ps(x, panel[v], sums[row][v]);
      }
    }
    for (int row = 0; row < Rows; ++row) {
      for (int v = 0; v < Vectors; ++v) {
        float* y = output + row * outputs_ + v * 16;
        const auto sum = sums[row][v];
        _mm512_storeu_ps(y, add ? _mm512_add_ps(_mm512_loadu_ps(y), sum) : sum);
      }
    }
  }
  int inputs_, outputs_;
  Index kc_, mc_;
  Buffer packed_, tail_;
#endif
};

class PackedEncoderFfn {
 public:
  using Buffer = PackedFfnMatrix::Buffer;
#ifdef LC0_EIGEN_PACKED_FFN
  PackedEncoderFfn(const BaseWeights::FFN& ffn, int embedding)
      : first_(ffn.dense1_w, embedding, ffn.dense1_b.size()),
        second_(ffn.dense2_w, ffn.dense1_b.size(), ffn.dense2_b.size()) {}
  bool Forward(size_t batch, const BaseWeights::FFN& ffn,
               ActivationFunction activation, const float* input, float* hidden,
               float* output, Buffer& scratch) const {
    if (!first_.CanMultiply(batch) || !second_.CanMultiply(batch)) return false;
    const size_t input_stride = 64 * ffn.dense2_b.size();
    const size_t hidden_stride = 64 * ffn.dense1_b.size();
    for (size_t b = 0; b < batch; ++b) {
      float* h = hidden + b * hidden_stride;
      float* y = output + b * input_stride;
      first_.Multiply(input + b * input_stride, h, scratch, batch != 1);
      ApplyBias(ffn.dense1_b, activation, h);
      second_.Multiply(h, y, scratch, batch != 1);
      ApplyBias(ffn.dense2_b, ACTIVATION_NONE, y);
    }
    return true;
  }

 private:
  static void ApplyBias(const std::vector<float>& bias, ActivationFunction act,
                        float* output) {
    for (int token = 0; token < 64; ++token) {
      float* row = output + token * bias.size();
      Activate(bias.size(), row, bias.data(), row, act);
    }
  }
  PackedFfnMatrix first_, second_;
#else
  bool Forward(size_t, const BaseWeights::FFN&, ActivationFunction,
               const float*, float*, float*, Buffer&) const {
    return false;
  }
#endif
};
}  // namespace lczero
