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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

#include "neural/backends/cuda/bt6_layers.h"
#include "neural/tables/attention_policy_map.h"
#include "utils/exception.h"

namespace lczero {
namespace NS_BACKEND {
namespace {

using Vec = std::vector<float>;

constexpr int kModel = 1024;
constexpr int kPolicyWidth = 512;
constexpr int kOutputs = 784;
constexpr int kHidden = 128;
constexpr int kValueInputs = 64 * 128;
constexpr int kMovesInputs = 64 * 8;
constexpr int kPieceInputs = 256;
constexpr int kPieces = 66;
constexpr int kPairWidth = 16;
constexpr int kSteps = kPolicyWidth / 16;

void Check(bool ok) {
  if (!ok) {
    throw Exception("nvfp4_file does not support the heads of this network.");
  }
}

// The policy of all heads together. With the embedding e of a square, a head of
// width d and weight f has the logits
//   f / sqrt(d) ((Q e_i + p) . (K e_j + k) + u . z[i, j])
// which is a bilinear form of e_i and e_j. The sum of such forms is one more:
//   e_i M e_j + column . e_j + row . e_i + constant + pair . z[i, j]
struct PolicySum {
  std::vector<double> form = std::vector<double>(kPolicyWidth * kPolicyWidth);
  std::vector<double> column = std::vector<double>(kPolicyWidth);
  std::vector<double> row = std::vector<double>(kPolicyWidth);
  double constant = 0.0;
  std::vector<double> pair = std::vector<double>(kPairWidth);
  // Of a promotion, for the square j: offset . e_j + shift. The network has a
  // term for each of knight, bishop, rook and queen, the last four of [4], and
  // adds that of the knight to the others'; the knight's move itself is the
  // plain one.
  std::vector<double> offset = std::vector<double>(3 * kPolicyWidth);
  double shift[3] = {};

  void Add(const MultiHeadWeights::PolicyHead& head, double weight) {
    const int d = static_cast<int>(head.ip2_pol_b.size());
    const auto& q = head.ip2_pol_w;
    const auto& k = head.ip3_pol_w;
    Check(d > 0 && head.pol_encoder.empty() &&
          head.ip_pol_b.size() == kPolicyWidth &&
          q.size() == static_cast<size_t>(d) * kPolicyWidth &&
          k.size() == q.size() &&
          head.ip3_pol_b.size() == head.ip2_pol_b.size() &&
          head.ip4_pol_w.size() == static_cast<size_t>(4 * d) &&
          (head.pair_u.empty() || head.pair_u.size() == kPairWidth));
    const double f = weight / std::sqrt(static_cast<double>(d));
    std::vector<double> part(kPolicyWidth);
    for (int h = 0; h < d; ++h) {
      const float* qh = &q[static_cast<size_t>(h) * kPolicyWidth];
      const float* kh = &k[static_cast<size_t>(h) * kPolicyWidth];
      const double qb = head.ip2_pol_b[h], kb = head.ip3_pol_b[h];
      for (int j = 0; j < kPolicyWidth; ++j) part[j] = f * kh[j];
      for (int i = 0; i < kPolicyWidth; ++i) {
        const double x = qh[i];
        double* to = &form[static_cast<size_t>(i) * kPolicyWidth];
        for (int j = 0; j < kPolicyWidth; ++j) to[j] += x * part[j];
        row[i] += x * f * kb;
        column[i] += qb * part[i];
      }
      constant += f * qb * kb;
      for (int c = 0; c < 3; ++c) {
        const double p =
            weight * (static_cast<double>(head.ip4_pol_w[c * d + h]) +
                      head.ip4_pol_w[3 * d + h]);
        for (int j = 0; j < kPolicyWidth; ++j) {
          offset[c * kPolicyWidth + j] += p * kh[j];
        }
        shift[c] += p * kb;
      }
    }
    for (size_t c = 0; c < head.pair_u.size(); ++c)
      pair[c] += f * head.pair_u[c];
  }
};

}  // namespace

Bt6Outputs::Bt6Outputs(const MultiHeadWeights& weights,
                       const std::vector<Policy>& policy,
                       const MultiHeadWeights::ValueHead& value,
                       const MultiHeadWeights::ValueHead* value_error,
                       bool moves_left)
    : device_(Int8GetDevice()) {
  // The first layer of all heads.
  {
    Vec w(static_cast<size_t>(kOutputs) * kModel), bias(kOutputs);
    const auto put = [&](const Vec& from, const Vec& from_bias, int first,
                         int count) {
      Check(from_bias.size() == static_cast<size_t>(count) &&
            from.size() == static_cast<size_t>(count) * kModel);
      std::copy(from.begin(), from.end(),
                w.begin() + static_cast<size_t>(first) * kModel);
      std::copy(from_bias.begin(), from_bias.end(), bias.begin() + first);
    };
    const auto& first = *policy[0].head;
    for (const auto& p : policy) {
      Check(&p.head->ip_pol_w == &first.ip_pol_w &&
            &p.head->ip_pol_b == &first.ip_pol_b);
    }
    put(first.ip_pol_w, first.ip_pol_b, 0, kPolicyWidth);
    put(value.ip_val_w, value.ip_val_b, 512, 128);
    if (value_error)
      put(value_error->ip_val_w, value_error->ip_val_b, 640, 128);
    if (moves_left) put(weights.ip_mov_w, weights.ip_mov_b, 768, 8);
    embedding_ = Upload(ToHalf(w));
    embedding_bias_ = Upload(ToHalf(bias));
  }
  {
    PolicySum sum;
    for (const auto& p : policy) sum.Add(*p.head, p.weight);
    // The form's elements are small. A power of two brings them to where FP16
    // has its full precision.
    double top = 0.0;
    for (const double x : sum.form) top = std::max(top, std::fabs(x));
    Check(top > 0.0);
    const double up = std::exp2(std::round(-2.0 - std::log2(top)));
    Vec m(kPolicyWidth * kPolicyWidth), bias(kPolicyWidth);
    for (int j = 0; j < kPolicyWidth; ++j) {
      for (int i = 0; i < kPolicyWidth; ++i) {
        m[static_cast<size_t>(j) * kPolicyWidth + i] = static_cast<float>(
            up * sum.form[static_cast<size_t>(i) * kPolicyWidth + j]);
      }
      bias[j] = static_cast<float>(up * sum.column[j]);
    }
    query_ = Upload(ToHalf(m));
    query_bias_ = Upload(ToHalf(bias));
    // Rows of 512 values as A fragments: lane l has row l / 4 and that 8 below,
    // channels 2 (l % 4), the next, and both 8 further.
    std::vector<uint4> rows(kSteps * 32);
    const auto two = [&](int r, int c) -> unsigned {
      if (r >= 4) return 0;
      const double* from = r < 3 ? &sum.offset[r * kPolicyWidth] : &sum.row[0];
      const half2 h =
          __float22half2_rn(make_float2(static_cast<float>(up * from[c]),
                                        static_cast<float>(up * from[c + 1])));
      unsigned bits;
      std::memcpy(&bits, &h, sizeof(bits));
      return bits;
    };
    for (int s = 0; s < kSteps; ++s) {
      for (int l = 0; l < 32; ++l) {
        const int r = l / 4, c = s * 16 + l % 4 * 2;
        rows[s * 32 + l] = make_uint4(two(r, c), two(r + 8, c), two(r, c + 8),
                                      two(r + 8, c + 8));
      }
    }
    rows_ = Upload(rows);
    pair_ = Upload(Vec(sum.pair.begin(), sum.pair.end()));
    std::vector<uint16_t> from(kNumOutputPolicy, 0xffff);
    for (size_t i = 0; i < std::size(kAttnPolicyMap); ++i) {
      if (kAttnPolicyMap[i] >= 0) {
        from[kAttnPolicyMap[i]] = static_cast<uint16_t>(i);
      }
    }
    Check(std::count(from.begin(), from.end(), 0xffff) == 0);
    moves_ = Upload(from);
    policy_ = {
        rows_.get(),
        moves_.get(),
        static_cast<float>(1.0 / up),
        static_cast<float>(sum.constant),
        {static_cast<float>(sum.shift[0]), static_cast<float>(sum.shift[1]),
         static_cast<float>(sum.shift[2])}};
  }
  {
    Vec w(static_cast<size_t>(kPieces) * kHidden * kPieceInputs),
        bias(3 * kHidden), last(5 * kHidden), last_bias(5);
    const auto put = [&](const Vec& from, const Vec& from_bias, int head,
                         int inputs) {
      Check(from_bias.size() == kHidden &&
            from.size() == static_cast<size_t>(inputs) * kHidden);
      for (int p = 0; p < inputs / kPieceInputs; ++p) {
        for (int u = 0; u < kHidden; ++u) {
          std::copy_n(&from[static_cast<size_t>(u) * inputs + p * kPieceInputs],
                      kPieceInputs,
                      &w[(static_cast<size_t>(head * 32 + p) * kHidden + u) *
                         kPieceInputs]);
        }
      }
      std::copy_n(from_bias.begin(), kHidden, bias.begin() + head * kHidden);
    };
    const auto put_last = [&](const Vec& from, const Vec& from_bias, int first,
                              int count) {
      Check(from_bias.size() == static_cast<size_t>(count) &&
            from.size() == static_cast<size_t>(count) * kHidden);
      std::copy(from.begin(), from.end(), last.begin() + first * kHidden);
      std::copy(from_bias.begin(), from_bias.end(), last_bias.begin() + first);
    };
    put(value.ip1_val_w, value.ip1_val_b, 0, kValueInputs);
    put_last(value.ip2_val_w, value.ip2_val_b, 0, 3);
    if (value_error) {
      put(value_error->ip1_val_w, value_error->ip1_val_b, 1, kValueInputs);
      put_last(value_error->ip_val_err_w, value_error->ip_val_err_b, 3, 1);
    }
    if (moves_left) {
      put(weights.ip1_mov_w, weights.ip1_mov_b, 2, kMovesInputs);
      put_last(weights.ip2_mov_w, weights.ip2_mov_b, 4, 1);
    }
    hidden_ = Upload(ToHalf(w));
    hidden_bias_ = Upload(bias);
    last_ = Upload(last);
    last_bias_ = Upload(last_bias);
  }
}

void Bt6Outputs::Eval(int n, int N, const half* x, const float* pairs,
                      const Arrays& a, half* policy, half* numbers,
                      SideStream& side, cudaStream_t stream) const {
  Bt6OutputsEmbedding(device_, n * 64, N * 64, x, embedding_.get(),
                      embedding_bias_.get(), a.embedding, stream);
  side.Fork(stream);
  const Bt6HiddenWeights h{hidden_.get(), hidden_bias_.get(), last_.get(),
                           last_bias_.get()};
  Bt6OutputsHidden(device_, n, N * 64, a.embedding, h, a.sums, side);
  Bt6OutputsLast(n, a.sums, h, numbers, side);
  Bt6OutputsQuery(device_, n * 64, a.embedding.policy, query_.get(),
                  query_bias_.get(), a.query, stream);
  Bt6OutputsPolicy(n, a.query, a.embedding.policy, pairs, policy_, policy,
                   stream);
}

}  // namespace NS_BACKEND
}  // namespace lczero
