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

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "neural/network_legacy.h"
#include "utils/exception.h"
#include "utils/weights_adapter.h"

namespace lczero {
namespace {

using Int8Site = pblczero::Weights::Int8Site;
using Layer = pblczero::Weights::Layer;

class ScopedCerrCapture {
 public:
  ScopedCerrCapture() : old_buf_(std::cerr.rdbuf(stream_.rdbuf())) {}
  ~ScopedCerrCapture() { std::cerr.rdbuf(old_buf_); }

  std::string str() const { return stream_.str(); }
  size_t LineCount() const {
    const std::string s = stream_.str();
    if (s.empty()) return 0;
    return static_cast<size_t>(std::count(s.begin(), s.end(), '\n'));
  }

 private:
  std::ostringstream stream_;
  std::streambuf* old_buf_;
};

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

void PopulateConvSite(pblczero::Weights* weights, uint32_t block,
                      Int8Site::Kind kind, const std::vector<float>& r,
                      const std::vector<float>* m = nullptr,
                      const std::vector<float>* s = nullptr) {
  auto* site = weights->mutable_int8_calibration()->add_site();
  site->set_block(block);
  site->set_kind(kind);
  SetFloats(site->mutable_r(), r);
  if (m != nullptr) SetFloats(site->mutable_m(), *m);
  if (s != nullptr) SetFloats(site->mutable_s(), *s);
}

std::string EncodeVarint(uint64_t val) {
  std::string out;
  while (true) {
    uint8_t byte = val & 0x7f;
    val >>= 7;
    if (val) byte |= 0x80;
    out.push_back(static_cast<char>(byte));
    if (!val) return out;
  }
}

std::string EncodePackedFloatsField(int field_id,
                                    const std::vector<float>& vals) {
  std::string raw(vals.size() * sizeof(float), '\0');
  std::memcpy(raw.data(), vals.data(), raw.size());
  return EncodeVarint(static_cast<uint64_t>((field_id << 3) | 2)) +
         EncodeVarint(raw.size()) + raw;
}

TEST(Int8Weights, LayerAdapterDecodesInt8AndThrowsWithLayerName) {
  Layer layer;
  SetInt8(&layer, std::string("\x80\xff\x00\x02", 4), {0.5f, 2.0f});
  const LayerAdapter adapter(layer, "residual[0].conv1.weights");
  EXPECT_EQ(adapter.encoding(), Layer::INT8);
  EXPECT_EQ(adapter.size(), 4u);
  EXPECT_EQ(adapter.as_int8_vector(), (std::vector<int8_t>{-128, -1, 0, 2}));
  const std::vector<float> expected{-64.0f, -0.5f, 0.0f, 4.0f};
  EXPECT_EQ(adapter.as_vector(), expected);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(adapter[i], expected[i]);
  }

  auto expect_throw_naming_layer = [&](const Layer& bad_layer) {
    try {
      LayerAdapter bad(bad_layer, "residual[0].conv1.weights");
      FAIL() << "Expected Exception";
    } catch (const Exception& e) {
      EXPECT_NE(std::string(e.what()).find("residual[0].conv1.weights"),
                std::string::npos);
    }
  };

  Layer empty_scales;
  SetInt8(&empty_scales, std::string("\x01\x02", 2));
  expect_throw_naming_layer(empty_scales);

  Layer non_divisible;
  SetInt8(&non_divisible, std::string("\x01\x02\x03", 3), {1.0f, 2.0f});
  expect_throw_naming_layer(non_divisible);

  Layer zero_scale;
  SetInt8(&zero_scale, std::string("\x01\x02\x03\x04", 4), {1.0f, 0.0f});
  expect_throw_naming_layer(zero_scale);

  Layer neg_scale;
  SetInt8(&neg_scale, std::string("\x01\x02\x03\x04", 4), {1.0f, -0.5f});
  expect_throw_naming_layer(neg_scale);

  Layer nan_scale;
  SetInt8(&nan_scale, std::string("\x01\x02\x03\x04", 4),
          {1.0f, std::numeric_limits<float>::quiet_NaN()});
  expect_throw_naming_layer(nan_scale);
}

TEST(Int8Weights, LayerScalesParsePackedAndUnpackedWireFormats) {
  const std::vector<float> scales{0.25f, 0.5f, 1.5f};

  // Unpacked serialization emitted by ProtoMessage::OutputAsString().
  Layer original;
  SetInt8(&original, std::string("\x01\x02\x03", 3), scales);
  Layer unpacked_roundtrip;
  unpacked_roundtrip.ParseFromString(original.OutputAsString());
  EXPECT_EQ(unpacked_roundtrip.scales(), scales);

  // Packed wire-type 2 serialization for field 6 (Layer.scales).
  Layer base;
  base.set_encoding(Layer::INT8);
  base.set_params(std::string("\x01\x02\x03", 3));
  const std::string packed_wire =
      base.OutputAsString() + EncodePackedFloatsField(6, scales);
  Layer packed_roundtrip;
  packed_roundtrip.ParseFromString(packed_wire);
  EXPECT_EQ(packed_roundtrip.scales(), scales);
  EXPECT_EQ(LayerAdapter(packed_roundtrip, "packed.layer").as_vector(),
            (std::vector<float>{0.25f, 1.0f, 4.5f}));
}

TEST(Int8Weights, FpDecodeWithoutSiteWorksSilently) {
  pblczero::Weights weights;
  auto* res = weights.add_residual();
  const std::string conv_bytes(18, '\x01');  // 2 out_ch * 1 in_ch * 9
  SetInt8(res->mutable_conv1()->mutable_weights(), conv_bytes, {0.5f, 1.5f});
  SetFloats(res->mutable_conv1()->mutable_biases(), {0.1f, 0.2f});

  ScopedCerrCapture cerr;
  const BaseWeights parsed(weights);
  EXPECT_EQ(cerr.LineCount(), 0u);
  EXPECT_FALSE(parsed.residual[0].conv1.has_int8);
  ASSERT_EQ(parsed.residual[0].conv1.weights.size(), 18u);
  EXPECT_FLOAT_EQ(parsed.residual[0].conv1.weights[0], 0.5f);
  EXPECT_FLOAT_EQ(parsed.residual[0].conv1.weights[9], 1.5f);
  EXPECT_FALSE(WeightsHaveInt8(weights));
}

TEST(Int8Weights, ConvBlockOmittedBiasesMaterializesZeros) {
  pblczero::Weights weights;
  auto* res = weights.add_residual();
  const std::string conv_bytes(18, '\x02');  // 2 out_ch * 1 in_ch * 9
  SetInt8(res->mutable_conv1()->mutable_weights(), conv_bytes, {0.5f, 1.0f});
  // Deliberately omit conv1 biases and all BatchNorm fields.
  SetInt8(res->mutable_conv2()->mutable_weights(), conv_bytes, {0.25f, 0.5f});
  // Deliberately omit conv2 biases (no calibration site -> FP32 fallback).
  PopulateConvSite(&weights, 0, Int8Site::RESIDUAL_CONV1, {4.0f});

  ScopedCerrCapture cerr;
  const BaseWeights parsed(weights);
  EXPECT_EQ(cerr.LineCount(), 0u);
  EXPECT_TRUE(parsed.residual[0].conv1.has_int8);
  EXPECT_EQ(parsed.residual[0].conv1.biases, (std::vector<float>{0.0f, 0.0f}));
  EXPECT_FALSE(parsed.residual[0].conv2.has_int8);
  EXPECT_EQ(parsed.residual[0].conv2.biases, (std::vector<float>{0.0f, 0.0f}));
}

TEST(Int8Weights, MapsResidualAndTransformerCalibrationSites) {
  pblczero::Weights weights;

  // Residual block 0 with conv1 (m omitted -> zp=128) and conv2 (explicit m,
  // s=1).
  auto* res = weights.add_residual();
  // out=2, in=2 -> 36 bytes per conv
  SetInt8(res->mutable_conv1()->mutable_weights(), std::string(36, '\x02'),
          {0.5f, 1.0f});
  SetFloats(res->mutable_conv1()->mutable_biases(), {0.0f, 0.0f});
  SetInt8(res->mutable_conv2()->mutable_weights(), std::string(36, '\xfe'),
          {0.25f, 0.5f});
  SetFloats(res->mutable_conv2()->mutable_biases(), {0.0f, 0.0f});

  PopulateConvSite(&weights, 0, Int8Site::RESIDUAL_CONV1, {4.0f, 4.0f});
  const std::vector<float> conv2_m{(128.0f - 100.0f) * 0.5f,
                                   (128.0f - 100.0f) * 0.5f};
  const std::vector<float> s_ones{1.0f, 1.0f};
  PopulateConvSite(&weights, 0, Int8Site::RESIDUAL_CONV2, {2.0f, 2.0f},
                   &conv2_m, &s_ones);

  // Encoder block 0: out=2, in=3 (QKV) and out=2, in=2 (dense) etc.
  auto* enc = weights.add_encoder();
  auto* mha = enc->mutable_mha();
  SetInt8(mha->mutable_q_w(), std::string(6, '\x01'), {0.5f, 1.0f});
  SetInt8(mha->mutable_k_w(), std::string(6, '\x01'), {0.5f, 1.0f});
  SetInt8(mha->mutable_v_w(), std::string(6, '\x01'), {0.5f, 1.0f});
  SetInt8(mha->mutable_dense_w(), std::string(4, '\x02'), {0.25f, 0.5f});
  auto* ffn = enc->mutable_ffn();
  SetInt8(ffn->mutable_dense1_w(), std::string(6, '\x01'), {0.5f, 1.0f});
  SetInt8(ffn->mutable_dense2_w(), std::string(4, '\xff'), {0.5f, 1.0f});

  const std::vector<float> m_in_zero{0.0f, 0.0f, 0.0f};
  PopulateConvSite(&weights, 0, Int8Site::ATTN_IN, {10.0f, 10.0f, 10.0f},
                   &m_in_zero);
  const std::vector<float> m_out_118{(128.0f - 118.0f) * 0.2f,
                                     (128.0f - 118.0f) * 0.2f};
  PopulateConvSite(&weights, 0, Int8Site::ATTN_OUT, {5.0f, 5.0f}, &m_out_118);
  const std::vector<float> m_ffn_in{(128.0f - 42.0f) * 0.25f,
                                    (128.0f - 42.0f) * 0.25f,
                                    (128.0f - 42.0f) * 0.25f};
  PopulateConvSite(&weights, 0, Int8Site::FFN_IN, {4.0f, 4.0f, 4.0f},
                   &m_ffn_in);
  PopulateConvSite(&weights, 0, Int8Site::FFN_MID, {8.0f, 8.0f});

  EXPECT_TRUE(WeightsHaveInt8Residual(weights));
  EXPECT_TRUE(WeightsHaveInt8Encoders(weights));
  EXPECT_TRUE(WeightsHaveInt8(weights));

  ScopedCerrCapture cerr;
  const BaseWeights parsed(weights);
  EXPECT_EQ(cerr.LineCount(), 0u);

  EXPECT_TRUE(parsed.residual[0].conv1.has_int8);
  EXPECT_FLOAT_EQ(parsed.residual[0].conv1.act_scale, 0.25f);
  EXPECT_EQ(parsed.residual[0].conv1.act_zp, 128);

  EXPECT_TRUE(parsed.residual[0].conv2.has_int8);
  EXPECT_FLOAT_EQ(parsed.residual[0].conv2.act_scale, 0.5f);
  EXPECT_EQ(parsed.residual[0].conv2.act_zp, 100);

  EXPECT_TRUE(parsed.encoder[0].mha.has_qkv_int8);
  EXPECT_TRUE(parsed.encoder[0].mha.has_dense_int8);
  EXPECT_FLOAT_EQ(parsed.encoder[0].mha.qkv_act_scale, 0.1f);
  EXPECT_EQ(parsed.encoder[0].mha.qkv_act_zp, 128);
  EXPECT_FLOAT_EQ(parsed.encoder[0].mha.dense_act_scale, 0.2f);
  EXPECT_EQ(parsed.encoder[0].mha.dense_act_zp, 118);

  EXPECT_TRUE(parsed.encoder[0].ffn.has_dense1_int8);
  EXPECT_TRUE(parsed.encoder[0].ffn.has_dense2_int8);
  EXPECT_FLOAT_EQ(parsed.encoder[0].ffn.dense1_act_scale, 0.25f);
  EXPECT_EQ(parsed.encoder[0].ffn.dense1_act_zp, 42);
  EXPECT_FLOAT_EQ(parsed.encoder[0].ffn.dense2_act_scale, 0.125f);
  EXPECT_EQ(parsed.encoder[0].ffn.dense2_act_zp, 128);
}

TEST(Int8Weights, InvalidOrUnsupportedSitesFallBackToFp32WithOneLine) {
  auto make_int8_conv_weights = []() {
    pblczero::Weights weights;
    auto* res = weights.add_residual();
    SetInt8(res->mutable_conv1()->mutable_weights(), std::string(36, '\x01'),
            {0.5f, 1.0f});
    SetFloats(res->mutable_conv1()->mutable_biases(), {0.0f, 0.0f});
    return weights;
  };

  auto check_single_fallback = [](const pblczero::Weights& weights,
                                  const char* expected_layer,
                                  const char* expected_substring) {
    ScopedCerrCapture cerr;
    const BaseWeights parsed(weights);
    EXPECT_EQ(cerr.LineCount(), 1u) << cerr.str();
    EXPECT_NE(cerr.str().find(expected_layer), std::string::npos) << cerr.str();
    if (expected_substring != nullptr) {
      EXPECT_NE(cerr.str().find(expected_substring), std::string::npos)
          << cerr.str();
    }
    if (!parsed.residual.empty()) {
      EXPECT_FALSE(parsed.residual[0].conv1.has_int8);
    }
    if (!parsed.encoder.empty()) {
      EXPECT_FALSE(parsed.encoder[0].mha.has_qkv_int8);
      EXPECT_FALSE(parsed.encoder[0].mha.has_dense_int8);
    }
  };

  // Missing r.
  {
    auto w = make_int8_conv_weights();
    auto* site = w.mutable_int8_calibration()->add_site();
    site->set_block(0);
    site->set_kind(Int8Site::RESIDUAL_CONV1);
    check_single_fallback(w, "residual[0].conv1", "missing");
  }

  // Wrong r length (3 vs 2).
  {
    auto w = make_int8_conv_weights();
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {2.0f, 2.0f, 2.0f});
    check_single_fallback(w, "residual[0].conv1", "length");
  }

  // Non-constant r -> not supported by this backend yet.
  {
    auto w = make_int8_conv_weights();
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {2.0f, 3.0f});
    check_single_fallback(w, "residual[0].conv1",
                          "not supported by this backend yet");
  }

  // Non-constant m -> not supported by this backend yet.
  {
    auto w = make_int8_conv_weights();
    const std::vector<float> bad_m{1.0f, 2.0f};
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {2.0f, 2.0f}, &bad_m);
    check_single_fallback(w, "residual[0].conv1",
                          "not supported by this backend yet");
  }

  // s != 1 -> not supported by this backend yet.
  {
    auto w = make_int8_conv_weights();
    const std::vector<float> bad_s{1.0f, 2.0f};
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {2.0f, 2.0f}, nullptr,
                     &bad_s);
    check_single_fallback(w, "residual[0].conv1",
                          "not supported by this backend yet");
  }

  // Out-of-range zero-point.
  {
    auto w = make_int8_conv_weights();
    const std::vector<float> huge_m{1000.0f, 1000.0f};
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {1.0f, 1.0f}, &huge_m);
    check_single_fallback(w, "residual[0].conv1", "zero-point");
  }

  // Float weights at a site -> not supported by this backend yet, FP32 runs.
  {
    pblczero::Weights w;
    auto* res = w.add_residual();
    SetFloats(res->mutable_conv1()->mutable_weights(),
              std::vector<float>(36, 1.0f));
    SetFloats(res->mutable_conv1()->mutable_biases(), {0.0f, 0.0f});
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {2.0f, 3.0f});
    EXPECT_FALSE(WeightsHaveInt8(w));
    check_single_fallback(w, "residual[0].conv1",
                          "not supported by this backend yet");
  }

  // Partial MHA sites: ATTN_IN without ATTN_OUT keeps Q/K/V INT8 and dense
  // FP32.
  {
    pblczero::Weights w;
    auto* mha = w.add_encoder()->mutable_mha();
    SetInt8(mha->mutable_q_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    SetInt8(mha->mutable_k_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    SetInt8(mha->mutable_v_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    SetInt8(mha->mutable_dense_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    PopulateConvSite(&w, 0, Int8Site::ATTN_IN, {4.0f, 4.0f});
    EXPECT_TRUE(WeightsHaveInt8Encoders(w));
    ScopedCerrCapture cerr;
    const BaseWeights parsed(w);
    EXPECT_EQ(cerr.LineCount(), 0u) << cerr.str();
    EXPECT_TRUE(parsed.encoder[0].mha.has_qkv_int8);
    EXPECT_FALSE(parsed.encoder[0].mha.has_dense_int8);
  }

  // ATTN_IN valid + ATTN_OUT float/unsupported: keeps Q/K/V INT8, warns once
  // for dense.
  {
    pblczero::Weights w;
    auto* mha = w.add_encoder()->mutable_mha();
    SetInt8(mha->mutable_q_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    SetInt8(mha->mutable_k_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    SetInt8(mha->mutable_v_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    SetFloats(mha->mutable_dense_w(), {1.0f, 2.0f, 3.0f, 4.0f});
    PopulateConvSite(&w, 0, Int8Site::ATTN_IN, {4.0f, 4.0f});
    PopulateConvSite(&w, 0, Int8Site::ATTN_OUT, {4.0f, 4.0f});
    EXPECT_TRUE(WeightsHaveInt8Encoders(w));
    ScopedCerrCapture cerr;
    const BaseWeights parsed(w);
    EXPECT_EQ(cerr.LineCount(), 1u) << cerr.str();
    EXPECT_NE(cerr.str().find("encoder[0].mha.dense"), std::string::npos)
        << cerr.str();
    EXPECT_TRUE(parsed.encoder[0].mha.has_qkv_int8);
    EXPECT_FALSE(parsed.encoder[0].mha.has_dense_int8);
  }

  // ATTN_OUT only keeps dense INT8 and Q/K/V FP32.
  {
    pblczero::Weights w;
    auto* mha = w.add_encoder()->mutable_mha();
    SetFloats(mha->mutable_q_w(), {1.0f, 2.0f, 3.0f, 4.0f});
    SetFloats(mha->mutable_k_w(), {1.0f, 2.0f, 3.0f, 4.0f});
    SetFloats(mha->mutable_v_w(), {1.0f, 2.0f, 3.0f, 4.0f});
    SetInt8(mha->mutable_dense_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    PopulateConvSite(&w, 0, Int8Site::ATTN_OUT, {4.0f, 4.0f});
    EXPECT_TRUE(WeightsHaveInt8Encoders(w));
    ScopedCerrCapture cerr;
    const BaseWeights parsed(w);
    EXPECT_EQ(cerr.LineCount(), 0u) << cerr.str();
    EXPECT_FALSE(parsed.encoder[0].mha.has_qkv_int8);
    EXPECT_TRUE(parsed.encoder[0].mha.has_dense_int8);
  }

  // Partial FFN sites: FFN_IN valid + FFN_MID unsupported keeps dense1 INT8,
  // warns once for dense2; and FFN_MID only keeps dense2 INT8.
  {
    pblczero::Weights w;
    auto* ffn = w.add_encoder()->mutable_ffn();
    SetInt8(ffn->mutable_dense1_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    SetInt8(ffn->mutable_dense2_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    PopulateConvSite(&w, 0, Int8Site::FFN_IN, {4.0f, 4.0f});
    PopulateConvSite(&w, 0, Int8Site::FFN_MID, {4.0f, 5.0f});
    EXPECT_TRUE(WeightsHaveInt8Encoders(w));
    ScopedCerrCapture cerr;
    const BaseWeights parsed(w);
    EXPECT_EQ(cerr.LineCount(), 1u) << cerr.str();
    EXPECT_NE(cerr.str().find("encoder[0].ffn.dense2"), std::string::npos)
        << cerr.str();
    EXPECT_TRUE(parsed.encoder[0].ffn.has_dense1_int8);
    EXPECT_FALSE(parsed.encoder[0].ffn.has_dense2_int8);
  }
  {
    pblczero::Weights w;
    auto* ffn = w.add_encoder()->mutable_ffn();
    SetFloats(ffn->mutable_dense1_w(), {1.0f, 2.0f, 3.0f, 4.0f});
    SetInt8(ffn->mutable_dense2_w(), std::string(4, '\x01'), {0.5f, 1.0f});
    PopulateConvSite(&w, 0, Int8Site::FFN_MID, {4.0f, 4.0f});
    EXPECT_TRUE(WeightsHaveInt8Encoders(w));
    ScopedCerrCapture cerr;
    const BaseWeights parsed(w);
    EXPECT_EQ(cerr.LineCount(), 0u) << cerr.str();
    EXPECT_FALSE(parsed.encoder[0].ffn.has_dense1_int8);
    EXPECT_TRUE(parsed.encoder[0].ffn.has_dense2_int8);
  }
}

TEST(Int8Weights, RejectsDuplicateOrOutOfRangeSitesAndIgnoresUnknownKind) {
  // Duplicate site throws.
  {
    pblczero::Weights w;
    auto* res = w.add_residual();
    SetInt8(res->mutable_conv1()->mutable_weights(), std::string(18, '\x01'),
            {0.5f, 1.0f});
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {2.0f});
    PopulateConvSite(&w, 0, Int8Site::RESIDUAL_CONV1, {2.0f});
    EXPECT_THROW(BaseWeights parsed(w), Exception);
  }

  // Out-of-range block throws.
  {
    pblczero::Weights w;
    w.add_residual();
    PopulateConvSite(&w, 1, Int8Site::RESIDUAL_CONV1, {2.0f});
    EXPECT_THROW(BaseWeights parsed(w), Exception);
  }

  // Unknown site kind logs 1 line and is ignored.
  {
    pblczero::Weights w;
    auto* site = w.mutable_int8_calibration()->add_site();
    site->set_kind(Int8Site::KIND_UNKNOWN);
    ScopedCerrCapture cerr;
    const BaseWeights parsed(w);
    EXPECT_EQ(cerr.LineCount(), 1u) << cerr.str();
  }
}

TEST(Int8Weights, RejectsBadBiasesAndUnfoldedBatchNorm) {
  const std::string data("\x01\x02\x03\x04", 4);
  const std::vector<float> scales{1.0f, 2.0f};
  const std::vector<float> wrong_count{1.0f, 2.0f, 3.0f};
  pblczero::Weights::ConvBlock block;
  SetInt8(block.mutable_weights(), data, scales);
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
