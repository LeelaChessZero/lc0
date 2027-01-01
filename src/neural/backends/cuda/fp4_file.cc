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

#include "neural/backends/cuda/fp4_file.h"

#include <cmath>
#include <fstream>

#include "utils/bit.h"
#include "utils/exception.h"

namespace lczero {
namespace {
constexpr int kModel = 1024;
constexpr int kEmbeddingHidden = 2048;
}  // namespace

Fp4File::Fp4File(const std::string& path) : path_(path) {
  const auto refuse = [&](const std::string& why) {
    throw Exception("nvfp4_file: " + path + " " + why);
  };
  std::ifstream file(path, std::ios::binary);
  if (!file) refuse("cannot be opened.");
  const auto read = [&](void* p, size_t bytes) {
    if (!file.read(static_cast<char*>(p), bytes)) {
      refuse("ends too soon. Copy it once more.");
    }
  };
  const auto array = [&](auto& v, size_t size) {
    v.resize(size);
    read(v.data(), size * sizeof(v[0]));
  };
  const auto name = [&] {
    std::string s(8, ' ');
    read(s.data(), s.size());
    return s;
  };
  const auto layer = [&](Layer& l, size_t n) {
    array(l.mean, kModel);
    array(l.factor, n);
    array(l.bias, n);
    array(l.scales, n * (kModel / 16));
    array(l.codes, n * (kModel / 2));
  };

  if (name() != "LC0NVFP4") refuse("is not a file of rounded weights.");
  uint32_t head[3];
  read(head, sizeof(head));
  if (head[0] != 1 || head[1] == 0 || head[1] > 1000 || head[2] != 1) {
    refuse("is for another version of this program.");
  }
  blocks.resize(head[1]);
  for (Block& b : blocks) {
    uint32_t products;  // Which of the layers have four bits.
    read(&products, sizeof(products));
    bool usual = products == 15;
    std::vector<float> means[2];
    for (auto& mean : means) {
      std::vector<uint16_t> order;
      std::vector<float> gammas;
      array(order, kModel);
      array(gammas, kModel);
      array(mean, kModel);
      for (int c = 0; c < kModel; ++c) {
        usual &= order[c] == c && gammas[c] == 1.0f;
        mean[c] = -mean[c];
      }
    }
    if (!usual) refuse("is for another version of this program.");
    layer(b.heads, 4 * kModel);
    layer(b.attention_out, kModel);
    layer(b.gated, 2 * kModel);
    layer(b.gated_out, kModel);
    b.heads.mean = means[0];
    b.gated.mean = means[1];
  }
  if (name() != "NORMROWS") refuse("is for another version of this program.");
  for (Block& b : blocks) read(b.guess, sizeof(b.guess));
  if (file.peek() == std::ifstream::traits_type::eof()) {
    refuse(
        "is for an older version of this program: it has no means for the "
        "input embedding. Take the file that came with this version.");
  }
  if (name() != "EMBMEANS") refuse("is for a later version of this program.");
  array(embedding_mean, kModel);
  array(embedding_out_mean, kEmbeddingHidden);
  if (file.peek() != std::ifstream::traits_type::eof()) {
    refuse("is for a later version of this program.");
  }
}

void Fp4File::CheckNetwork(const std::vector<float>& attention_out,
                           const std::vector<float>& gated_out) const {
  // The cosine between the first rows. Rounding leaves 0.99 of it.
  const auto alike = [](const Layer& layer, const std::vector<float>& w) {
    constexpr float kCodes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    double ab = 0.0, aa = 1e-30, bb = 1e-30;
    for (int c = 0; c < kModel; ++c) {
      const int code = layer.codes[c / 2] >> c % 2 * 4;
      const uint32_t scale = layer.scales[c / 16];
      const double a = kCodes[code & 7] * (code & 8 ? -1.0f : 1.0f) *
                       bit_cast<float>((scale << 20) + (120u << 23));
      const double b = w.at(c);
      ab += a * b;
      aa += a * a;
      bb += b * b;
    }
    return ab > 0.8 * std::sqrt(aa * bb);
  };
  if (!alike(blocks[0].attention_out, attention_out) ||
      !alike(blocks[0].gated_out, gated_out)) {
    throw Exception(
        "nvfp4_file: " + path_ +
        " is for another network. Each network needs its own file.");
  }
}

}  // namespace lczero
