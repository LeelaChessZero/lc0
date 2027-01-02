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

#include "neural/backends/cuda/bt6_layers.h"
#include "neural/backends/cuda/int8_bt6_fragments.h"
#include "utils/exception.h"

namespace lczero {
namespace NS_BACKEND {
namespace {

constexpr int kModel = 1024;
constexpr int kChannels = 128;
}  // namespace

Bt6Inputs::Bt6Inputs(const MultiHeadWeights& weights, const float* policy_pairs)
    : device_(Int8GetDevice()) {
  constexpr int kPieces = 64 * kBt6PiecePlanes;
  // The first layer: [64 squares][width] outputs from [64][12 planes] inputs;
  // the second: 1024 outputs from the 112 planes of a square and its `width`.
  const auto& first = weights.ip_emb_preproc_w;
  const auto& first_bias = weights.ip_emb_preproc_b;
  const auto& second = weights.ip_emb_w;
  const int width = static_cast<int>(first_bias.size() / 64);
  const int inputs = kBt6Planes + width;
  if (width == 0 || first.size() != first_bias.size() * kPieces ||
      weights.ip_emb_b.size() != kModel ||
      second.size() != static_cast<size_t>(inputs) * kModel ||
      weights.pair_p_in.size() != 34 * 16 ||
      weights.edge_p_in.size() != 34 * 16) {
    throw Exception("nvfp4_file does not support this network's inputs.");
  }
  std::vector<float> scale(64 * kModel);
  {
    // A square's rows: the products of both layers' weights for the pieces, the
    // second layer's weights for the planes. The products are computed in FP64:
    // the last digit of a sum in FP32 depends on the GPU, and with it some of
    // the codes.
    cublasHandle_t cublas;
    ReportCUBLASErrors(cublasCreate(&cublas));
    const auto a = Upload(std::vector<double>(second.begin(), second.end()));
    std::vector<double> sums(static_cast<size_t>(kPieces) * kModel);
    const auto product = Allocate<double>(sums.size());
    std::vector<float> row(static_cast<size_t>(kBt6InputRows) * kModel);
    for (int p = 0; p < kBt6UnitPlanes; ++p) {
      for (int c = 0; c < kModel; ++c) {
        row[static_cast<size_t>(kPieces + p) * kModel + c] =
            second[c * inputs + p];
      }
    }
    const size_t bytes = row.size();  // of a square, in INT8
    std::vector<int8_t> codes(bytes);
    rows_ = Allocate<int8_t>(64 * bytes);
    const double one = 1.0, zero = 0.0;
    const size_t part = static_cast<size_t>(width) * kPieces;
    for (int s = 0; s < 64; ++s) {
      const auto b = Upload(std::vector<double>(
          first.begin() + s * part, first.begin() + (s + 1) * part));
      ReportCUBLASErrors(cublasDgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_T, kModel,
                                     kPieces, width, &one, a.get() + kBt6Planes,
                                     inputs, b.get(), kPieces, &zero,
                                     product.get(), kModel));
      ReportCUDAErrors(cudaMemcpy(sums.data(), product.get(),
                                  sums.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost));
      std::transform(sums.begin(), sums.end(), row.begin(),
                     [](double x) { return static_cast<float>(x); });
      float* const top = &scale[s * kModel];
      for (int r = 0; r < kBt6InputRows; ++r) {
        const float* x = &row[static_cast<size_t>(r) * kModel];
        for (int c = 0; c < kModel; ++c)
          top[c] = std::max(top[c], std::fabs(x[c]));
      }
      std::vector<float> inverse(kModel);
      for (int c = 0; c < kModel; ++c) {
        top[c] = std::max(top[c], 1e-20f) / 127.0f;
        inverse[c] = 1.0f / top[c];
      }
      for (int r = 0; r < kBt6InputRows; ++r) {
        const float* x = &row[static_cast<size_t>(r) * kModel];
        for (int c = 0; c < kModel; ++c) {
          codes[(static_cast<size_t>(c / kChannels) * kBt6InputRows + r) *
                    kChannels +
                c % kChannels] =
              static_cast<int8_t>(std::lrint(x[c] * inverse[c]));
        }
      }
      ReportCUDAErrors(cudaMemcpy(rows_.get() + s * bytes, codes.data(), bytes,
                                  cudaMemcpyHostToDevice));
    }
    ReportCUBLASErrors(cublasDestroy(cublas));
  }
  scale_ = Upload(scale);
  // Of a lane l and the MMA n on 64 channels: the planes 2 (l % 4) and the next
  // for the channel 2 (l / 4) + n % 2 of the 16 from 16 (n / 2) on.
  std::vector<uint4> aux(kModel / 64 * 32 * 2);
  half2* const fragments = reinterpret_cast<half2*>(aux.data());
  for (int part = 0; part < kModel / 64; ++part) {
    for (int l = 0; l < 32; ++l) {
      for (int n = 0; n < 8; ++n) {
        const int c = part * 64 + n / 2 * 16 + l / 4 * 2 + n % 2;
        const float* x = &second[c * inputs + kBt6UnitPlanes + l % 4 * 2];
        fragments[(part * 32 + l) * 8 + n] =
            __float22half2_rn(make_float2(x[0], x[1]));
      }
    }
  }
  aux_ = Upload(aux);
  std::vector<float> bias(64 * kModel);
  for (int s = 0; s < 64; ++s) {
    for (int c = 0; c < kModel; ++c) {
      double x = 0.0;
      for (int d = 0; d < width; ++d) {
        x += static_cast<double>(first_bias[s * width + d]) *
             second[c * inputs + kBt6Planes + d];
      }
      bias[s * kModel + c] = static_cast<float>(x);
    }
  }
  bias_ = Upload(bias);
  pair_in_ = Upload(weights.pair_p_in);
  pair_offset_ = Upload(weights.pair_t_off);
  pair_plain_ = Upload(ToHalf(Bt6PairOffsets(weights.pair_t_off)));
  edge_in_ = Upload(weights.edge_p_in);
  edge_offset_ = Upload(weights.edge_t_off);
  edge_plain_ = Upload(ToHalf(Bt6PairOffsets(weights.edge_t_off)));
  board_ = {pair_in_.get(), pair_offset_.get(), pair_plain_.get(), policy_pairs,
            edge_in_.get(), edge_offset_.get(), edge_plain_.get()};
}

void Bt6Inputs::EvalPlanes(int N, const uint64_t* masks, const half* values,
                           uint64_t* bits, half* h, cudaStream_t stream) const {
  Bt6InputBits(N, masks, bits, stream);
  Bt6InputSum(device_, N, bits, values,
              {rows_.get(), scale_.get(), aux_.get(), bias_.get()}, h, stream);
}

}  // namespace NS_BACKEND
}  // namespace lczero
