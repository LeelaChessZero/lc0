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

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>

#include "utils/exception.h"

namespace lczero {
namespace {

constexpr int kModel = 1024;

// A file with one block of numbers that tell where they stand.
class Fp4FileTest : public testing::Test {
 protected:
  void SetUp() override {
    Add("LC0NVFP4", 8);
    for (const uint32_t x : {1u, 1u, 1u, 15u}) Add(&x, 4);
    for (int norm = 0; norm < 2; ++norm) {
      for (int c = 0; c < kModel; ++c) AddValue(static_cast<uint16_t>(c));
      for (int c = 0; c < kModel; ++c) AddValue(1.0f);
      for (int c = 0; c < kModel; ++c) AddValue(-(1e4f * norm + c));
    }
    for (int l = 0; l < 4; ++l) {
      const int n = kOutputs[l];
      for (int c = 0; c < kModel; ++c) AddValue(Number(l, 0, c));
      for (int j = 0; j < n; ++j) AddValue(Number(l, 1, j));
      for (int j = 0; j < n; ++j) AddValue(Number(l, 2, j));
      codes_at_[l] = bytes_.size();
      for (int i = 0; i < n * 64; ++i) AddValue(static_cast<uint8_t>(i % 113));
      for (int i = 0; i < n * 512; ++i) AddValue(static_cast<uint8_t>(i % 251));
    }
    Add("NORMROWS", 8);
    for (int i = 0; i < 6; ++i) AddValue(0.5f + i);
    means_at_ = bytes_.size();
    Add("EMBMEANS", 8);
    for (int c = 0; c < 3 * kModel; ++c) AddValue(c * 0.25f);
  }
  void TearDown() override { std::filesystem::remove(path_); }

  static float Number(int layer, int kind, int i) {
    return layer * 1e6f + kind * 1e5f + i;
  }
  void Add(const void* p, size_t bytes) {
    const char* c = static_cast<const char*>(p);
    bytes_.insert(bytes_.end(), c, c + bytes);
  }
  template <typename T>
  void AddValue(T x) {
    Add(&x, sizeof(x));
  }
  Fp4File Read() {
    std::ofstream(path_, std::ios::binary).write(bytes_.data(), bytes_.size());
    return Fp4File(path_.string());
  }
  // What is said about a file that is refused, empty if it is not.
  std::string Refusal(const std::function<void()>& f) {
    try {
      f();
    } catch (const Exception& e) {
      return e.what();
    }
    return "";
  }
  std::string Refusal() {
    return Refusal([&] { Read(); });
  }

  static constexpr int kOutputs[4] = {4096, 1024, 2048, 1024};
  const std::filesystem::path path_ =
      std::filesystem::temp_directory_path() / "lc0_fp4_file_test.nvfp4";
  std::vector<char> bytes_;
  size_t codes_at_[4] = {}, means_at_ = 0;
};

TEST_F(Fp4FileTest, Reads) {
  const Fp4File file = Read();
  ASSERT_EQ(file.blocks.size(), 1u);
  const auto& b = file.blocks[0];
  const Fp4File::Layer* layers[] = {&b.heads, &b.attention_out, &b.gated,
                                    &b.gated_out};
  for (int l = 0; l < 4; ++l) {
    const size_t n = kOutputs[l];
    ASSERT_EQ(layers[l]->mean.size(), size_t{kModel});
    ASSERT_EQ(layers[l]->factor.size(), n);
    ASSERT_EQ(layers[l]->bias.size(), n);
    ASSERT_EQ(layers[l]->scales.size(), n * 64);
    ASSERT_EQ(layers[l]->codes.size(), n * 512);
    // Behind a norm it is the norm that has the mean.
    EXPECT_EQ(layers[l]->mean[7], l == 0   ? 7.0f
                                  : l == 2 ? 10007.0f
                                           : Number(l, 0, 7));
    EXPECT_EQ(layers[l]->factor[n - 1], Number(l, 1, n - 1));
    EXPECT_EQ(layers[l]->bias[3], Number(l, 2, 3));
    EXPECT_EQ(layers[l]->scales[200], 200 % 113);
    EXPECT_EQ(layers[l]->codes[n * 512 - 1], (n * 512 - 1) % 251);
  }
  EXPECT_EQ(b.guess[0].ratio, 0.5f);
  EXPECT_EQ(b.guess[1].step, 4.5f);
  EXPECT_EQ(b.guess[1].unit, 5.5f);
  ASSERT_EQ(file.embedding_mean.size(), size_t{kModel});
  ASSERT_EQ(file.embedding_out_mean.size(), size_t{2 * kModel});
  EXPECT_EQ(file.embedding_mean[1023], 1023 * 0.25f);
  EXPECT_EQ(file.embedding_out_mean[0], 1024 * 0.25f);
}

TEST_F(Fp4FileTest, RefusesWithAReason) {
  EXPECT_EQ(Refusal(), "");
  EXPECT_NE(Refusal([] { Fp4File("no such file"); }).find("cannot be opened"),
            std::string::npos);
  const std::vector<char> whole = bytes_;
  bytes_.resize(whole.size() - 1);
  EXPECT_NE(Refusal().find("ends too soon"), std::string::npos);
  bytes_.resize(means_at_);
  EXPECT_NE(Refusal().find("older version"), std::string::npos);
  bytes_ = whole;
  bytes_.push_back(0);
  EXPECT_NE(Refusal().find("later version"), std::string::npos);
  bytes_ = whole;
  bytes_[0] = 'l';
  EXPECT_NE(Refusal().find("not a file of rounded weights"), std::string::npos);
  bytes_ = whole;
  bytes_[20] = 7;  // Only three layers of four bits.
  EXPECT_NE(Refusal().find("another version"), std::string::npos);
}

TEST_F(Fp4FileTest, RefusesAnotherNetwork) {
  // The first rows of the second and the fourth layer: codes 1/2, 1, 3/2, ...
  // with 1, and all scales 1.
  std::vector<float> own(kModel);
  constexpr float kCodes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (const size_t at : {codes_at_[1], codes_at_[3]}) {
    std::memset(&bytes_[at], 7 << 3, 64);
    for (int c = 0; c < kModel; c += 2) {
      const int code = c / 2 % 7 + 1, minus = c / 2 % 8 < 4 ? 0 : 8;
      bytes_[at + 1024 * 64 + c / 2] =
          static_cast<char>(code | (2 | minus) << 4);
      own[c] = 0.01f * kCodes[code];
      own[c + 1] = minus ? -0.01f : 0.01f;
    }
  }
  const Fp4File file = Read();
  EXPECT_EQ(Refusal([&] { file.CheckNetwork(own, own); }), "");
  std::vector<float> other = own;
  for (int c = 0; c < kModel; c += 4) other[c] = -other[c];
  EXPECT_NE(
      Refusal([&] { file.CheckNetwork(other, own); }).find("another network"),
      std::string::npos);
  EXPECT_NE(
      Refusal([&] { file.CheckNetwork(own, other); }).find("another network"),
      std::string::npos);
}

// Every code and every scale has a place of its own, ...
TEST(Fp4Places, AreOneToOne) {
  constexpr int kRows = 128;
  std::set<size_t> places;
  for (int row = 0; row < kRows; ++row) {
    for (int c = 0; c < kModel; c += 2) {
      places.insert(Fp4CodePlace(kRows, row, c));
    }
  }
  EXPECT_EQ(places.size(), size_t{kRows * kModel / 2});
  EXPECT_EQ(*places.rbegin(), size_t{kRows * kModel / 2 - 1});
  for (const auto place : {Fp4ScalePlaceA, Fp4ScalePlaceB}) {
    std::set<int> scales;
    for (int row = 0; row < 64; ++row) {
      for (int block = 0; block < 8; ++block) scales.insert(place(row, block));
    }
    EXPECT_EQ(scales.size(), 512u);
    EXPECT_EQ(*scales.rbegin(), 511);
  }
}

// ... and the four that an instruction takes for a row are a word.
TEST(Fp4Places, FourScalesAreAWord) {
  for (const auto place : {Fp4ScalePlaceA, Fp4ScalePlaceB}) {
    for (int row = 0; row < 64; ++row) {
      for (int block = 0; block < 8; ++block) {
        EXPECT_EQ(place(row, block), place(row, block / 4 * 4) + block % 4);
        EXPECT_EQ(place(row, block / 4 * 4) % 4, 0);
      }
    }
  }
}

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
