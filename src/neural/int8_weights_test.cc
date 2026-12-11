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
*/

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "neural/network_legacy.h"
#include "utils/exception.h"

namespace lczero {
namespace {

using Layer = pblczero::Weights::Layer;

void SetInt8(Layer* layer, const std::string& data,
             const std::vector<float>& scales = {}) {
  layer->set_encoding(Layer::INT8);
  layer->set_params(data);
  *layer->mutable_scales() = scales;
}

void SetFloats(Layer* layer, const std::vector<float>& values) {
  layer->set_encoding(Layer::FLOAT32);
  layer->set_params(
      std::string_view(reinterpret_cast<const char*>(values.data()),
                       values.size() * sizeof(float)));
}

TEST(Int8Weights, ConvolutionDecodesSignedPerOutputChannelWeights) {
  const std::string data("\x80\xff\x00\x02", 4);
  const std::vector<float> scales{0.5f, 2.0f};
  const std::vector<float> biases{1.0f, 2.0f};
  pblczero::Weights::ConvBlock block;
  SetInt8(block.mutable_weights(), data, scales);
  SetFloats(block.mutable_biases(), biases);
  const BaseWeights::ConvBlock decoded(block);
  EXPECT_EQ(decoded.weights, (std::vector<float>{-64.0f, -0.5f, 0.0f, 4.0f}));
  EXPECT_EQ(decoded.biases, biases);
}

TEST(Int8Weights, AttentionAndFfnDecodeMixedEncodingsIndependently) {
  const std::string data("\x01\xff\x02\xfe", 4);
  const std::vector<float> scales{0.5f, 2.0f};
  const std::vector<float> fp{3.0f, 4.0f};
  pblczero::Weights::MHA mha;
  SetInt8(mha.mutable_q_w(), data, scales);
  SetFloats(mha.mutable_k_w(), fp);
  SetInt8(mha.mutable_v_w(), data, scales);
  SetInt8(mha.mutable_dense_w(), data, scales);
  const BaseWeights::MHA decoded_mha(mha);
  const std::vector<float> expected{0.5f, -0.5f, 4.0f, -4.0f};
  EXPECT_EQ(decoded_mha.q_w, expected);
  EXPECT_EQ(decoded_mha.k_w, fp);
  EXPECT_EQ(decoded_mha.v_w, expected);
  EXPECT_EQ(decoded_mha.dense_w, expected);

  pblczero::Weights::FFN ffn;
  SetInt8(ffn.mutable_dense1_w(), data, scales);
  SetInt8(ffn.mutable_dense2_w(), data, scales);
  const BaseWeights::FFN decoded_ffn(ffn);
  EXPECT_EQ(decoded_ffn.dense1_w, expected);
  EXPECT_EQ(decoded_ffn.dense2_w, expected);
}

TEST(Int8Weights, RejectsInvalidScalesAndUnfoldedBatchNorm) {
  const std::string data("\x01\x02\x03\x04", 4);
  const std::vector<float> scales{1.0f, 2.0f};
  const std::vector<float> wrong_count{1.0f, 2.0f, 3.0f};
  const std::vector<float> invalid_scales{1.0f, 0.0f};
  pblczero::Weights::ConvBlock block;
  SetInt8(block.mutable_weights(), data);
  EXPECT_THROW(BaseWeights::ConvBlock decoded(block), Exception);
  *block.mutable_weights()->mutable_scales() = wrong_count;
  EXPECT_THROW(BaseWeights::ConvBlock decoded(block), Exception);
  *block.mutable_weights()->mutable_scales() = invalid_scales;
  EXPECT_THROW(BaseWeights::ConvBlock decoded(block), Exception);
  *block.mutable_weights()->mutable_scales() = scales;
  SetFloats(block.mutable_biases(), wrong_count);
  EXPECT_THROW(BaseWeights::ConvBlock decoded(block), Exception);
  SetFloats(block.mutable_biases(), scales);
  SetFloats(block.mutable_bn_means(), scales);
  EXPECT_THROW(BaseWeights::ConvBlock decoded(block), Exception);
}

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
