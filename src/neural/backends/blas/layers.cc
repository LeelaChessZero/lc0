/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2018-2026 The LCZero Authors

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
 */

#include "neural/backends/blas/layers.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

#include "neural/backends/blas/blas.h"
#include "neural/backends/blas/convolution1.h"
#include "neural/backends/blas/encoder.h"
#include "neural/backends/blas/fully_connected_layer.h"
#include "neural/backends/blas/se_unit.h"
#include "neural/tables/attention_policy_map.h"
#include "utils/exception.h"

#ifdef USE_ISPC
#include "activation_ispc.h"
#endif

namespace lczero {
namespace blas_backend {
namespace {

template <typename T>
using EigenMatrixMap =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>;
template <typename T>
using ConstEigenMatrixMap =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>;
template <typename T>
using EigenStridedMatrixMap =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0,
               Eigen::OuterStride<>>;
template <typename T>
using ConstEigenStridedMatrixMap =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0,
               Eigen::OuterStride<>>;

// The 64*64 move logits plus 8*24 promotion logits of the attention policy.
constexpr size_t kAttentionPolicyOutputs = 64 * 64 + 8 * 24;

// Copies an NCHW tensor into NHWC order.
void NchwToNhwc(size_t batch_size, size_t channels, const float* input,
                float* output) {
  for (size_t batch = 0; batch < batch_size; batch++) {
    for (size_t square = 0; square < kSquares; square++) {
      for (size_t channel = 0; channel < channels; channel++) {
        output[batch * kSquares * channels + square * channels + channel] =
            input[batch * kSquares * channels + channel * kSquares + square];
      }
    }
  }
}

}  // namespace

template <bool use_eigen>
Workspace<use_eigen>::Workspace(size_t max_convolution_input_channels,
                                size_t max_convolution_output_channels)
    : max_convolution_input_channels_(max_convolution_input_channels),
      max_convolution_output_channels_(max_convolution_output_channels) {}

template <bool use_eigen>
WinogradConvolution3<use_eigen>& Workspace<use_eigen>::Winograd(
    size_t batch_size) {
  if (batch_size > winograd_batch_size_) {
    winograd_ = std::make_unique<WinogradConvolution3<use_eigen>>(
        batch_size, max_convolution_input_channels_,
        max_convolution_output_channels_);
    winograd_batch_size_ = batch_size;
  }
  return *winograd_;
}

template <bool use_eigen>
ConvLayer<use_eigen>::ConvLayer(const MultiHeadWeights::ConvBlock& weights,
                                size_t input_channels, size_t filter_size,
                                ActivationFunction activation,
                                const std::vector<float>* raw_int8_weights,
                                float plane109_scale, bool dynamic_int8_nhwc,
                                bool convert_output_to_nchw, bool input_is_nhwc,
                                bool use_avx512_fp32, Int8Kernel int8_kernel,
                                bool use_avx2_fp32)
    : BaseLayer<use_eigen>(weights.biases.size() * kSquares),
      weights_(weights),
      input_channels_(input_channels),
      output_channels_(weights.biases.size()),
      filter_size_(filter_size),
      activation_(activation),
      plane109_scale_(plane109_scale),
      convert_output_to_nchw_(convert_output_to_nchw),
      input_is_nhwc_(input_is_nhwc),
      use_avx512_fp32_(
#ifdef LC0_HAS_AVX512_VNNI
          !use_eigen && use_avx512_fp32 && CpuSupportsAvx512Vnni()
#else
          false
#endif
      ) {
  assert(filter_size == 1 || filter_size == 3);
  const bool use_avx2_simd =
#ifdef LC0_HAS_AVX2_INT8
      !use_eigen && !use_avx512_fp32_ && use_avx2_fp32 && CpuSupportsAvx2();
#else
      false;
#endif
  if (filter_size == 1 && input_is_nhwc_ &&
      (use_avx512_fp32_ || use_avx2_simd) &&
      weights_.weights.size() == output_channels_ * input_channels_) {
    nhwc_1x1_w_t_.resize(input_channels_ * output_channels_);
    for (size_t o = 0; o < output_channels_; ++o) {
      for (size_t c = 0; c < input_channels_; ++c) {
        nhwc_1x1_w_t_[c * output_channels_ + o] =
            weights_.weights[o * input_channels_ + c];
      }
    }
    return;
  }
  const bool int8_direct_supported =
      (int8_kernel == Int8Kernel::kVnniAvx512 && CpuSupportsAvx512Vnni()) ||
      (int8_kernel == Int8Kernel::kAvx2 && CpuSupportsAvx2());
  if (dynamic_int8_nhwc && raw_int8_weights != nullptr && filter_size == 3 &&
      int8_direct_supported &&
      raw_int8_weights->size() == output_channels_ * input_channels_ * 9) {
    dyn_int8_conv_.emplace(raw_int8_weights->data(), output_channels_,
                           input_channels_, int8_kernel);
    return;
  }
  if (raw_int8_weights != nullptr && filter_size == 3 &&
      int8_direct_supported &&
      raw_int8_weights->size() == output_channels_ * input_channels_ * 9) {
    const size_t row_len = input_channels_ * 9;
    int8_w_storage_.assign(raw_int8_weights->size(), 0);
    int8_s_storage_.assign(output_channels_, 0.0f);
    const float inv_p109 =
        (plane109_scale_ > 0.0f) ? (1.0f / plane109_scale_) : 1.0f;
    for (size_t o = 0; o < output_channels_; ++o) {
      const float* src = raw_int8_weights->data() + o * row_len;
      float max_abs = 0.0f;
      for (size_t c = 0; c < input_channels_; ++c) {
        const float mul = (c == 109) ? inv_p109 : 1.0f;
        for (size_t t = 0; t < 9; ++t) {
          max_abs = std::max(max_abs, std::abs(src[c * 9 + t] * mul));
        }
      }
      if (max_abs == 0.0f) continue;
      int8_s_storage_[o] = max_abs / 127.0f;
      const float inv_s = 127.0f / max_abs;
      int8_t* dst = int8_w_storage_.data() + o * row_len;
      for (size_t c = 0; c < input_channels_; ++c) {
        const float mul = (c == 109) ? inv_p109 : 1.0f;
        for (size_t t = 0; t < 9; ++t) {
          const float qf =
              std::clamp(src[c * 9 + t] * mul * inv_s, -127.0f, 127.0f);
          dst[c * 9 + t] = static_cast<int8_t>(std::lround(qf));
        }
      }
    }
    int8_conv_.emplace(
        int8_w_storage_, int8_s_storage_, 1.0f / 255.0f, uint8_t{0},
        int8_kernel,
        /*is_conv3x3=*/true,
        /*allow_nr48=*/
        (int8_kernel == Int8Kernel::kVnniAvx512 && output_channels_ % 48 == 0));
  }
  (void)raw_int8_weights;
  (void)dynamic_int8_nhwc;
  (void)use_avx512_fp32;
  (void)use_avx2_fp32;
}

template <bool use_eigen>
void ConvLayer<use_eigen>::Eval(size_t batch_size, float* output,
                                const float* input, const float* /*input2*/,
                                Workspace<use_eigen>& workspace) const {
  if (!nhwc_1x1_w_t_.empty()) {
    RunGemmFp32(batch_size * kSquares, output_channels_, input_channels_, input,
                nhwc_1x1_w_t_.data(), weights_.biases.data(), activation_,
                output, workspace.int8.pool, use_avx512_fp32_);
    return;
  }
  if (dyn_int8_conv_) {
    if (convert_output_to_nchw_) {
      workspace.int8.nhwc_output.Resize(batch_size * kSquares *
                                        output_channels_);
      dyn_int8_conv_->ForwardNhwc(
          batch_size, input, weights_.biases.data(), activation_,
          workspace.int8.nhwc_output.data(), workspace.int8);
      NhwcToNchwFast(batch_size, output_channels_,
                     workspace.int8.nhwc_output.data(), output,
                     workspace.int8.pool,
                     dyn_int8_conv_->kernel() != Int8Kernel::kAvx2);
    } else {
      dyn_int8_conv_->ForwardNhwc(batch_size, input, weights_.biases.data(),
                                  activation_, output, workspace.int8);
    }
    return;
  }
  if (int8_conv_) {
    int8_conv_->Convolve3NchwToNhwc(batch_size, input, plane109_scale_, output,
                                    workspace.int8, weights_.biases.data(),
                                    activation_);
    return;
  }
  if (filter_size_ == 3) {
    workspace.Winograd(batch_size)
        .Forward(batch_size, input_channels_, output_channels_, input,
                 weights_.weights.data(), output);
  } else {
    Convolution1<use_eigen>::Forward(batch_size, input_channels_,
                                     output_channels_, input,
                                     weights_.weights.data(), output);
  }
  BiasActivate(batch_size, output_channels_, output, weights_.biases.data(),
               activation_);
}

template <bool use_eigen>
ResidualBlock<use_eigen>::ResidualBlock(
    const MultiHeadWeights::Residual& weights, size_t channels,
    ActivationFunction activation, bool use_int8, Int8Kernel int8_kernel,
    bool nhwc_layout)
    : BaseLayer<use_eigen>(channels * kSquares),
      weights_(weights),
      channels_(channels),
      activation_(activation),
      nhwc_layout_(nhwc_layout) {
  if (!use_int8) return;
  const auto& conv1 = weights.conv1;
  const auto& conv2 = weights.conv2;
  const bool allow_nr48 = nhwc_layout_ && conv1.has_int8 && conv2.has_int8;
  if (conv1.has_int8) {
    conv1_int8_.emplace(conv1.weights_i8, conv1.w_scales, conv1.act_scale,
                        conv1.act_zp, int8_kernel, /*is_conv3x3=*/true,
                        allow_nr48);
  }
  if (conv2.has_int8) {
    conv2_int8_.emplace(conv2.weights_i8, conv2.w_scales, conv2.act_scale,
                        conv2.act_zp, int8_kernel, /*is_conv3x3=*/true,
                        allow_nr48);
  }
  if (allow_nr48 && weights.has_se && !weights.se.w1.empty() &&
      !weights.se.w2.empty()) {
    const size_t fc = weights.se.b1.size();
    se_w1_t_.resize(channels_ * fc);
    for (size_t o = 0; o < fc; ++o) {
      for (size_t i = 0; i < channels_; ++i) {
        se_w1_t_[i * fc + o] = weights.se.w1[o * channels_ + i];
      }
    }
    se_w2_t_.resize(fc * 2 * channels_);
    for (size_t o = 0; o < 2 * channels_; ++o) {
      for (size_t i = 0; i < fc; ++i) {
        se_w2_t_[i * 2 * channels_ + o] = weights.se.w2[o * fc + i];
      }
    }
  }
}

template <bool use_eigen>
void ResidualBlock<use_eigen>::Eval(size_t batch_size, float* output,
                                    const float* input, const float* /*input2*/,
                                    Workspace<use_eigen>& workspace) const {
  const size_t tensor_size = batch_size * channels_ * kSquares;
  // The skip connection is added into `output` in place.
  if (output != input) std::memcpy(output, input, tensor_size * sizeof(float));

  const auto& conv1 = weights_.conv1;
  const auto& conv2 = weights_.conv2;
  if (nhwc_layout_ && conv1_int8_ && conv2_int8_) {
    ResidualSeParams se_params;
    if (weights_.has_se) {
      se_params.has_se = true;
      se_params.se_fc_outputs = weights_.se.b1.size();
      se_params.w1 = weights_.se.w1.data();
      se_params.b1 = weights_.se.b1.data();
      se_params.w2 = weights_.se.w2.data();
      se_params.b2 = weights_.se.b2.data();
      if (!se_w1_t_.empty() && !se_w2_t_.empty()) {
        se_params.w1_t = se_w1_t_.data();
        se_params.w2_t = se_w2_t_.data();
      }
    }
    Int8Weights::RunResidualBlockNhwc(batch_size, channels_, output,
                                      *conv1_int8_, conv1.biases.data(),
                                      *conv2_int8_, conv2.biases.data(),
                                      activation_, se_params, workspace.int8);
    return;
  }

  std::vector<float>& conv1_output = workspace.buffers[0];
  std::vector<float>& conv2_output = workspace.buffers[1];
  GrowBuffer(conv1_output, tensor_size);
  GrowBuffer(conv2_output, tensor_size);

  if (conv1_int8_) {
    conv1_int8_->Convolve3(batch_size, output, conv1_output.data(),
                           workspace.int8);
  } else {
    workspace.Winograd(batch_size)
        .Forward(batch_size, channels_, channels_, output, conv1.weights.data(),
                 conv1_output.data());
  }
  BiasActivate(batch_size, channels_, conv1_output.data(), conv1.biases.data(),
               activation_);
  if (conv2_int8_) {
    conv2_int8_->Convolve3(batch_size, conv1_output.data(), conv2_output.data(),
                           workspace.int8);
  } else {
    workspace.Winograd(batch_size)
        .Forward(batch_size, channels_, channels_, conv1_output.data(),
                 conv2.weights.data(), conv2_output.data());
  }

  if (weights_.has_se) {
    // No activation here: the SE unit adds the bias and the skip connection
    // and activates.
    const auto& se = weights_.se;
    ApplySEUnit<use_eigen>(batch_size, channels_, se.b1.size(),
                           conv2_output.data(), conv2.biases.data(), output,
                           se.w1.data(), se.b1.data(), se.w2.data(),
                           se.b2.data(), output, activation_);
  } else {
    BiasResidual(batch_size, channels_, output, conv2.biases.data(),
                 conv2_output.data(), activation_);
  }
}

template <bool use_eigen>
DenseLayer<use_eigen>::DenseLayer(
    const std::vector<float>& weights, const std::vector<float>& biases,
    size_t input_size, ActivationFunction activation, bool use_avx512_fp32,
    size_t nhwc_reorder_channels, bool use_avx2_fp32)
    : BaseLayer<use_eigen>(biases.size()),
      weights_(weights),
      biases_(biases),
      input_size_(input_size),
      activation_(activation),
      use_avx512_fp32_(
#ifdef LC0_HAS_AVX512_VNNI
          !use_eigen && use_avx512_fp32 && CpuSupportsAvx512Vnni()
#else
          false
#endif
      ) {
  const bool use_avx2_simd =
#ifdef LC0_HAS_AVX2_INT8
      !use_eigen && !use_avx512_fp32_ && use_avx2_fp32 && CpuSupportsAvx2();
#else
      false;
#endif
  const size_t outputs = biases_.size();
  if ((use_avx512_fp32_ || use_avx2_simd) && outputs > 0 && input_size_ > 0 &&
      weights_.size() == outputs * input_size_) {
    weights_t_.resize(input_size_ * outputs);
    if (nhwc_reorder_channels > 0 &&
        input_size_ == nhwc_reorder_channels * kSquares) {
      for (size_t o = 0; o < outputs; ++o) {
        for (size_t c = 0; c < nhwc_reorder_channels; ++c) {
          for (size_t sq = 0; sq < kSquares; ++sq) {
            weights_t_[(sq * nhwc_reorder_channels + c) * outputs + o] =
                weights_[o * input_size_ + c * kSquares + sq];
          }
        }
      }
    } else {
      for (size_t o = 0; o < outputs; ++o) {
        for (size_t k = 0; k < input_size_; ++k) {
          weights_t_[k * outputs + o] = weights_[o * input_size_ + k];
        }
      }
    }
  }
  (void)use_avx512_fp32;
  (void)use_avx2_fp32;
}

template <bool use_eigen>
void DenseLayer<use_eigen>::Eval(size_t batch_size, float* output,
                                 const float* input, const float* /*input2*/,
                                 Workspace<use_eigen>& workspace) const {
  if (!weights_t_.empty()) {
    RunGemmFp32(batch_size, biases_.size(), input_size_, input,
                weights_t_.data(), biases_.data(), activation_, output,
                workspace.int8.pool, use_avx512_fp32_);
    return;
  }
  FullyConnectedLayer<use_eigen>::Forward1D(
      batch_size, input_size_, biases_.size(), input, weights_.data(),
      biases_.data(), activation_, output);
}

template <bool use_eigen>
EmbeddingLayer<use_eigen>::EmbeddingLayer(const std::vector<float>& weights,
                                          const std::vector<float>& biases,
                                          size_t input_channels,
                                          ActivationFunction activation,
                                          bool use_avx512_fp32,
                                          bool use_avx2_fp32)
    : BaseLayer<use_eigen>(biases.size() * kSquares),
      weights_(weights),
      biases_(biases),
      input_channels_(input_channels),
      activation_(activation),
      use_avx512_fp32_(
#ifdef LC0_HAS_AVX512_VNNI
          !use_eigen && use_avx512_fp32 && CpuSupportsAvx512Vnni()
#else
          false
#endif
      ) {
  const bool use_avx2_simd =
#ifdef LC0_HAS_AVX2_INT8
      !use_eigen && !use_avx512_fp32_ && use_avx2_fp32 && CpuSupportsAvx2();
#else
      false;
#endif
  if (use_avx512_fp32_ || use_avx2_simd) {
    const size_t outputs = biases_.size();
    weights_t_.resize(input_channels_ * outputs);
    for (size_t o = 0; o < outputs; ++o) {
      for (size_t k = 0; k < input_channels_; ++k) {
        weights_t_[k * outputs + o] = weights_[o * input_channels_ + k];
      }
    }
  }
  (void)use_avx512_fp32;
  (void)use_avx2_fp32;
}

template <bool use_eigen>
void EmbeddingLayer<use_eigen>::Eval(size_t batch_size, float* output,
                                     const float* input,
                                     const float* /*input2*/,
                                     Workspace<use_eigen>& workspace) const {
  if (!weights_t_.empty()) {
    RunGemmFp32(batch_size * kSquares, biases_.size(), input_channels_, input,
                weights_t_.data(), biases_.data(), activation_, output,
                workspace.int8.pool, use_avx512_fp32_);
    return;
  }
  FullyConnectedLayer<use_eigen>::Forward1D(
      batch_size * kSquares, input_channels_, biases_.size(), input,
      weights_.data(), biases_.data(), activation_, output);
}

template <bool use_eigen>
PolicyMapLayer<use_eigen>::PolicyMapLayer(const short* map, size_t used_inputs,
                                          size_t input_stride)
    : BaseLayer<use_eigen>(kNumOutputPolicy),
      map_(map),
      used_inputs_(used_inputs),
      input_stride_(input_stride) {}

template <bool use_eigen>
void PolicyMapLayer<use_eigen>::Eval(
    size_t batch_size, float* output, const float* input,
    const float* /*input2*/, Workspace<use_eigen>& /*workspace*/) const {
  for (size_t batch = 0; batch < batch_size; batch++) {
    float* policy = output + batch * kNumOutputPolicy;
    const float* logits = input + batch * input_stride_;
    std::fill(policy, policy + kNumOutputPolicy, 0.0f);
    for (size_t i = 0; i < used_inputs_; i++) {
      const auto j = map_[i];
      if (j >= 0) policy[j] = logits[i];
    }
  }
}

template <bool use_eigen>
EncoderBlock<use_eigen>::EncoderBlock(
    const MultiHeadWeights::EncoderLayer& weights,
    const std::vector<float>& smolgen_global_weights, size_t embedding_size,
    size_t heads, ActivationFunction smolgen_activation,
    ActivationFunction ffn_activation, float alpha, float default_epsilon,
    bool use_int8, Int8Kernel int8_kernel,
    const DynamicInt8Weights* smolgen_global_int8)
    : weights_(weights),
      smolgen_global_weights_(smolgen_global_weights),
      embedding_size_(embedding_size),
      heads_(heads),
      smolgen_activation_(smolgen_activation),
      ffn_activation_(ffn_activation),
      alpha_(alpha),
      default_epsilon_(default_epsilon),
      use_avx512_simd_(
#ifdef LC0_HAS_AVX512_VNNI
          CpuSupportsAvx512Vnni() &&
          (!use_int8 || int8_kernel != Int8Kernel::kAvx2)
#else
          false
#endif
              ),
      use_avx2_simd_(
#ifdef LC0_HAS_AVX2_INT8
          !use_avx512_simd_ && CpuSupportsAvx2()
#else
          false
#endif
              ),
      smolgen_global_int8_(smolgen_global_int8) {
  if (!use_int8) return;
  const auto& mha = weights.mha;
  if (mha.has_qkv_int8) {
    q_int8_.emplace(mha.q_w_i8, mha.q_w_scales, mha.qkv_act_scale,
                    mha.qkv_act_zp, int8_kernel);
    k_int8_.emplace(mha.k_w_i8, mha.k_w_scales, mha.qkv_act_scale,
                    mha.qkv_act_zp, int8_kernel);
    v_int8_.emplace(mha.v_w_i8, mha.v_w_scales, mha.qkv_act_scale,
                    mha.qkv_act_zp, int8_kernel);
  }
  if (mha.has_dense_int8) {
    dense_int8_.emplace(mha.dense_w_i8, mha.dense_w_scales, mha.dense_act_scale,
                        mha.dense_act_zp, int8_kernel);
  }
  if ((mha.has_qkv_int8 || mha.has_dense_int8) && mha.has_smolgen &&
      ((int8_kernel == Int8Kernel::kVnniAvx512 && CpuSupportsAvx512Vnni()) ||
       (int8_kernel == Int8Kernel::kAvx2 && CpuSupportsAvx2()))) {
    const size_t hidden_channels = mha.smolgen.compress.size() / embedding_size;
    const size_t hidden_size = mha.smolgen.dense1_b.size();
    const size_t generated_size = mha.smolgen.dense2_b.size();
    smolgen_compress_int8_.emplace(mha.smolgen.compress.data(), hidden_channels,
                                   embedding_size, int8_kernel);
    smolgen_dense1_int8_.emplace(mha.smolgen.dense1_w.data(), hidden_size,
                                 kSquares * hidden_channels, int8_kernel);
    smolgen_dense2_int8_.emplace(mha.smolgen.dense2_w.data(), generated_size,
                                 hidden_size, int8_kernel);
  }
  const auto& ffn = weights.ffn;
  if (ffn.has_dense1_int8) {
    ffn_dense1_int8_.emplace(ffn.dense1_w_i8, ffn.dense1_w_scales,
                             ffn.dense1_act_scale, ffn.dense1_act_zp,
                             int8_kernel);
  }
  if (ffn.has_dense2_int8) {
    ffn_dense2_int8_.emplace(ffn.dense2_w_i8, ffn.dense2_w_scales,
                             ffn.dense2_act_scale, ffn.dense2_act_zp,
                             int8_kernel);
  }
}

template <bool use_eigen>
bool EncoderBlock<use_eigen>::Eval(
    size_t batch_size, std::vector<float>& flow, std::vector<float>& buffer2,
    std::vector<float>& buffer3, std::vector<float>& buffer4,
    Int8Scratch& int8_scratch, bool qkv_already_quantized,
    const Int8Weights* next_qkv_int8, bool smol_compress_already_quantized,
    bool next_has_smol_compress, bool* next_smol_compress_quantized) const {
  const auto& mha = weights_.mha;
  const auto& ffn = weights_.ffn;
  const size_t d_model = mha.q_b.size();
  const size_t dff_size = ffn.dense1_b.size();
  const size_t hidden_channels =
      mha.has_smolgen ? mha.smolgen.compress.size() / embedding_size_ : 0;
  const size_t hidden_size = mha.has_smolgen ? mha.smolgen.dense1_b.size() : 0;
  const size_t generated_size =
      mha.has_smolgen ? mha.smolgen.dense2_b.size() : 0;
  const size_t heads = heads_;
  Int8ThreadPool* pool = int8_scratch.pool;

  auto run_ln = [&](size_t ln_rows, size_t channels, float* data, float alpha,
                    const float* skip, const float* gammas, const float* betas,
                    float eps, uint8_t* quant_out = nullptr,
                    int16_t* quant_out_i16 = nullptr, float inv_scale = 0.0f,
                    float zp = 0.0f, uint8_t* dyn_q = nullptr,
                    int16_t* dyn_q_i16 = nullptr, float* dyn_s = nullptr,
                    float* dyn_m = nullptr) {
#ifdef LC0_HAS_AVX512_VNNI
    if (use_avx512_simd_) {
      if (pool && pool->num_threads() > 1 && ln_rows >= 64) {
        pool->ParallelFor(ln_rows, 16, [&](size_t r0, size_t r1, size_t) {
          LayerNorm2DWithSkipAndQuantizeAvx512(
              r1 - r0, channels, data + r0 * channels, alpha,
              skip ? skip + r0 * channels : nullptr, gammas, betas, eps,
              quant_out ? quant_out + r0 * channels : nullptr, inv_scale, zp,
              dyn_q ? dyn_q + r0 * channels : nullptr,
              dyn_s ? dyn_s + r0 : nullptr, dyn_m ? dyn_m + r0 : nullptr);
        });
      } else {
        LayerNorm2DWithSkipAndQuantizeAvx512(
            ln_rows, channels, data, alpha, skip, gammas, betas, eps, quant_out,
            inv_scale, zp, dyn_q, dyn_s, dyn_m);
      }
      return;
    }
#endif
#ifdef LC0_HAS_AVX2_INT8
    if (use_avx2_simd_) {
      if (pool && pool->num_threads() > 1 && ln_rows >= 64) {
        pool->ParallelFor(ln_rows, 16, [&](size_t r0, size_t r1, size_t) {
          LayerNorm2DWithSkipAndQuantizeAvx2I16(
              r1 - r0, channels, data + r0 * channels, alpha,
              skip ? skip + r0 * channels : nullptr, gammas, betas, eps,
              quant_out_i16 ? quant_out_i16 + r0 * channels : nullptr,
              inv_scale, zp, dyn_q_i16 ? dyn_q_i16 + r0 * channels : nullptr,
              dyn_s ? dyn_s + r0 : nullptr, dyn_m ? dyn_m + r0 : nullptr);
        });
      } else {
        LayerNorm2DWithSkipAndQuantizeAvx2I16(
            ln_rows, channels, data, alpha, skip, gammas, betas, eps,
            quant_out_i16, inv_scale, zp, dyn_q_i16, dyn_s, dyn_m);
      }
      return;
    }
#endif
    (void)quant_out;
    (void)quant_out_i16;
    (void)inv_scale;
    (void)zp;
    (void)dyn_q;
    (void)dyn_q_i16;
    (void)dyn_s;
    (void)dyn_m;
    if (pool && pool->num_threads() > 1 && ln_rows >= 64) {
      pool->ParallelFor(ln_rows, 16, [&](size_t r0, size_t r1, size_t) {
        LayerNorm2DWithSkipConnection(
            r1 - r0, channels, data + r0 * channels, alpha,
            skip ? skip + r0 * channels : nullptr, gammas, betas, eps);
      });
    } else {
      LayerNorm2DWithSkipConnection(ln_rows, channels, data, alpha, skip,
                                    gammas, betas, eps);
    }
  };

  GrowBuffer(flow, batch_size * d_model * kSquares);
  GrowBuffer(buffer2, batch_size * std::max(std::max(d_model, hidden_channels) *
                                                kSquares,
                                            generated_size));
  GrowBuffer(buffer3, batch_size * std::max(d_model * kSquares, hidden_size));
  GrowBuffer(buffer4,
             batch_size * kSquares * std::max(kSquares * heads, dff_size));

  // Smolgen + MHA fast path on AVX-512 / AVX2 when head depth == 32:
  // Defer `smolgen_global` GEMM into the per-head MHA parallel region so each
  // core computes its slice of `qk` in L2 and immediately fuses
  // `Q*K^T + smolgen -> Softmax64 -> Attn*V` inside L1d!
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
  const bool use_fused_mha_32 = !use_eigen && (d_model / heads == 32) &&
                                (d_model % heads == 0) &&
                                (use_avx512_simd_ || use_avx2_simd_);
#else
  const bool use_fused_mha_32 = false;
#endif

  // Smolgen.
  if (mha.has_smolgen) {
    float* qk = buffer4.data();

    // Compress.
    if (smolgen_compress_int8_) {
      if (smol_compress_already_quantized) {
        smolgen_compress_int8_->ForwardPrepared(batch_size * kSquares, nullptr,
                                                ACTIVATION_NONE, buffer2.data(),
                                                int8_scratch);
      } else {
        smolgen_compress_int8_->Forward(batch_size * kSquares, flow.data(),
                                        nullptr, ACTIVATION_NONE,
                                        buffer2.data(), int8_scratch);
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, embedding_size_, hidden_channels, flow.data(),
          mha.smolgen.compress.data(), (const float*)nullptr, ACTIVATION_NONE,
          buffer2.data());
    }

    // Dense 1.
    if (smolgen_dense1_int8_) {
      smolgen_dense1_int8_->Forward(
          batch_size, buffer2.data(), mha.smolgen.dense1_b.data(),
          smolgen_activation_, buffer3.data(), int8_scratch);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size, kSquares * hidden_channels, hidden_size, buffer2.data(),
          mha.smolgen.dense1_w.data(), mha.smolgen.dense1_b.data(),
          smolgen_activation_, buffer3.data());
    }
    // Layer Norm 1 + Dense 2.
    if (smolgen_dense2_int8_) {
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
      if (int8_scratch.dynamic_scales.size() < batch_size) {
        int8_scratch.dynamic_scales.resize(batch_size);
      }
      if (int8_scratch.dynamic_mins.size() < batch_size) {
        int8_scratch.dynamic_mins.resize(batch_size);
      }
#ifdef LC0_HAS_AVX2_INT8
      if (smolgen_dense2_int8_->kernel() == Int8Kernel::kAvx2) {
        int8_scratch.quantized_input2_i16.Resize(batch_size * hidden_size);
        LayerNormAndDynamicQuantizeAvx2I16(
            batch_size, hidden_size, hidden_size, buffer3.data(),
            mha.smolgen.ln1_gammas.data(), mha.smolgen.ln1_betas.data(), 1e-3f,
            int8_scratch.quantized_input2_i16.data(),
            int8_scratch.dynamic_scales.data(),
            int8_scratch.dynamic_mins.data());
      } else
#endif
      {
#ifdef LC0_HAS_AVX512_VNNI
        int8_scratch.quantized_input2.Resize(batch_size * hidden_size);
        LayerNormAndDynamicQuantizeAvx512(
            batch_size, hidden_size, hidden_size, buffer3.data(),
            mha.smolgen.ln1_gammas.data(), mha.smolgen.ln1_betas.data(), 1e-3f,
            int8_scratch.quantized_input2.data(),
            int8_scratch.dynamic_scales.data(),
            int8_scratch.dynamic_mins.data());
#endif
      }
      smolgen_dense2_int8_->ForwardPrepared(
          batch_size, mha.smolgen.dense2_b.data(), smolgen_activation_,
          buffer2.data(), int8_scratch);
#endif
    } else {
      run_ln(batch_size, hidden_size, buffer3.data(), 1.0f, nullptr,
             mha.smolgen.ln1_gammas.data(), mha.smolgen.ln1_betas.data(),
             1e-3f);
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size, hidden_size, generated_size, buffer3.data(),
          mha.smolgen.dense2_w.data(), mha.smolgen.dense2_b.data(),
          smolgen_activation_, buffer2.data());
    }

    // Layer Norm 2 + Global smolgen weights.
    if (smolgen_global_int8_) {
      const size_t total_heads = batch_size * heads;
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
      const size_t gen_per_head = generated_size / heads;
      if (int8_scratch.dynamic_scales.size() < total_heads) {
        int8_scratch.dynamic_scales.resize(total_heads);
      }
      if (int8_scratch.dynamic_mins.size() < total_heads) {
        int8_scratch.dynamic_mins.resize(total_heads);
      }
#ifdef LC0_HAS_AVX2_INT8
      if (smolgen_global_int8_->kernel() == Int8Kernel::kAvx2) {
        int8_scratch.quantized_input2_i16.Resize(batch_size * generated_size);
        auto run_ln2_dyn = [&](size_t b0, size_t b1, size_t) {
          LayerNormAndDynamicQuantizeAvx2I16(
              b1 - b0, generated_size, gen_per_head,
              buffer2.data() + b0 * generated_size,
              mha.smolgen.ln2_gammas.data(), mha.smolgen.ln2_betas.data(),
              1e-3f,
              int8_scratch.quantized_input2_i16.data() + b0 * generated_size,
              int8_scratch.dynamic_scales.data() + b0 * heads,
              int8_scratch.dynamic_mins.data() + b0 * heads);
        };
        if (pool && pool->num_threads() > 1 && batch_size >= 2 &&
            batch_size * generated_size >= 8192) {
          pool->ParallelFor(batch_size, 1, run_ln2_dyn);
        } else {
          run_ln2_dyn(0, batch_size, 0);
        }
      } else
#endif
      {
#ifdef LC0_HAS_AVX512_VNNI
        int8_scratch.quantized_input2.Resize(batch_size * generated_size);
        auto run_ln2_dyn = [&](size_t b0, size_t b1, size_t) {
          LayerNormAndDynamicQuantizeAvx512(
              b1 - b0, generated_size, gen_per_head,
              buffer2.data() + b0 * generated_size,
              mha.smolgen.ln2_gammas.data(), mha.smolgen.ln2_betas.data(),
              1e-3f, int8_scratch.quantized_input2.data() + b0 * generated_size,
              int8_scratch.dynamic_scales.data() + b0 * heads,
              int8_scratch.dynamic_mins.data() + b0 * heads);
        };
        if (pool && pool->num_threads() > 1 && batch_size >= 2 &&
            batch_size * generated_size >= 8192) {
          pool->ParallelFor(batch_size, 1, run_ln2_dyn);
        } else {
          run_ln2_dyn(0, batch_size, 0);
        }
#endif
      }
#endif
      if (!use_fused_mha_32) {
        smolgen_global_int8_->ForwardPrepared(
            total_heads, nullptr, ACTIVATION_NONE, qk, int8_scratch);
      }
    } else {
      run_ln(batch_size, generated_size, buffer2.data(), 1.0f, nullptr,
             mha.smolgen.ln2_gammas.data(), mha.smolgen.ln2_betas.data(),
             1e-3f);
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * heads, generated_size / heads, kSquares * kSquares,
          buffer2.data(), smolgen_global_weights_.data(), (const float*)nullptr,
          ACTIVATION_NONE, qk);
    }
  }

  // Q, K, V share the same input tensor `flow` and (qkv_act_scale, qkv_act_zp),
  // so quantize `flow` once and reuse across all three projections (or reuse
  // the fused quantized output written by the preceding LayerNorm).
  const size_t rows = batch_size * kSquares;
  const uint8_t* qkv_quantized = nullptr;
  const int16_t* qkv_quantized_i16 = nullptr;
  if (q_int8_) {
    if (q_int8_->kernel() == Int8Kernel::kAvx2) {
      if (!qkv_already_quantized) {
        int8_scratch.quantized_input_i16.Resize(rows * embedding_size_);
        q_int8_->QuantizeInputI16(rows * embedding_size_, flow.data(),
                                  int8_scratch.quantized_input_i16.data(),
                                  int8_scratch.pool);
      }
      qkv_quantized_i16 = int8_scratch.quantized_input_i16.data();
    } else {
      if (!qkv_already_quantized) {
        int8_scratch.quantized_input.Resize(rows * embedding_size_);
        q_int8_->QuantizeInput(rows * embedding_size_, flow.data(),
                               int8_scratch.quantized_input.data(),
                               int8_scratch.pool);
      }
      qkv_quantized = int8_scratch.quantized_input.data();
    }
  }

  // Q
  if (q_int8_) {
    if (qkv_quantized_i16) {
      q_int8_->ForwardI16(rows, qkv_quantized_i16, mha.q_b.data(),
                          ACTIVATION_NONE, buffer2.data(), int8_scratch);
    } else {
      q_int8_->Forward(rows, qkv_quantized, mha.q_b.data(), ACTIVATION_NONE,
                       buffer2.data(), int8_scratch);
    }
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        rows, embedding_size_, d_model, flow.data(), mha.q_w.data(),
        mha.q_b.data(), ACTIVATION_NONE, buffer2.data());
  }
  // K
  if (k_int8_) {
    if (qkv_quantized_i16) {
      k_int8_->ForwardI16(rows, qkv_quantized_i16, mha.k_b.data(),
                          ACTIVATION_NONE, buffer3.data(), int8_scratch);
    } else {
      k_int8_->Forward(rows, qkv_quantized, mha.k_b.data(), ACTIVATION_NONE,
                       buffer3.data(), int8_scratch);
    }
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        rows, embedding_size_, d_model, flow.data(), mha.k_w.data(),
        mha.k_b.data(), ACTIVATION_NONE, buffer3.data());
  }

  // MHA (Q, K, V)
  const int depth = static_cast<int>(d_model / heads);
  const int row_stride = static_cast<int>(d_model);  // heads * depth
  const float scaling = 1.0f / sqrtf(static_cast<float>(depth));

#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
  if (use_fused_mha_32) {
    GrowBuffer(int8_scratch.mha_v, rows * d_model);
    if (v_int8_) {
      if (qkv_quantized_i16) {
        v_int8_->ForwardI16(rows, qkv_quantized_i16, mha.v_b.data(),
                            ACTIVATION_NONE, int8_scratch.mha_v.data(),
                            int8_scratch);
      } else {
        v_int8_->Forward(rows, qkv_quantized, mha.v_b.data(), ACTIVATION_NONE,
                         int8_scratch.mha_v.data(), int8_scratch);
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          rows, embedding_size_, d_model, flow.data(), mha.v_w.data(),
          mha.v_b.data(), ACTIVATION_NONE, int8_scratch.mha_v.data());
    }

    const size_t total_heads = batch_size * heads;
    auto run_fused_heads = [&](size_t bh0, size_t bh1, size_t) {
      if (mha.has_smolgen && smolgen_global_int8_) {
        smolgen_global_int8_->ForwardPreparedRange(
            bh0, bh1, nullptr, ACTIVATION_NONE, buffer4.data(), int8_scratch);
      }
      for (size_t bh = bh0; bh < bh1; ++bh) {
        const size_t batch = bh / heads;
        const size_t h = bh % heads;
        const size_t batch_start = batch * kSquares * d_model;
        const float* smol_ptr =
            mha.has_smolgen ? &buffer4[bh * kSquares * kSquares] : nullptr;
#ifdef LC0_HAS_AVX512_VNNI
        if (use_avx512_simd_) {
          MhaAttentionHead32Avx512(d_model, scaling, &buffer2[batch_start],
                                   &buffer3[batch_start],
                                   &int8_scratch.mha_v[batch_start], smol_ptr,
                                   h, &buffer2[batch_start]);
          continue;
        }
#endif
#ifdef LC0_HAS_AVX2_INT8
        if (use_avx2_simd_) {
          MhaAttentionHead32Avx2(d_model, scaling, &buffer2[batch_start],
                                 &buffer3[batch_start],
                                 &int8_scratch.mha_v[batch_start], smol_ptr, h,
                                 &buffer2[batch_start]);
          continue;
        }
#endif
      }
    };
    if (pool && pool->num_threads() > 1 && total_heads >= 4) {
      pool->ParallelFor(total_heads, 1, run_fused_heads);
    } else {
      run_fused_heads(0, total_heads, 0);
    }
  } else
#endif
  {
    // MHA is done per batch since there's a fourth dimension introduced.
    auto run_qk_batches = [&](size_t b0, size_t b1, size_t) {
#ifdef USE_MKL
      if (pool && pool->num_threads() > 1 && batch_size > 1) {
        mkl_set_num_threads_local(1);
      }
#endif
      for (size_t batch = b0; batch < b1; batch++) {
        const size_t batch_start = batch * kSquares * d_model;
        float* qk = &buffer4[batch * kSquares * kSquares * heads];
        const float* q = &buffer2[batch_start];
        const float* k = &buffer3[batch_start];

        for (size_t h = 0; h < heads; h++) {
          const float* a = &q[h * depth];
          const float* b = &k[h * depth];
          float* c = &qk[h * kSquares * kSquares];
          const float beta = mha.has_smolgen ? 1.0f : 0.0f;
          if (use_eigen) {
            auto c_mat = EigenMatrixMap<float>(c, kSquares, kSquares);
            c_mat.noalias() =
                beta * c_mat +
                scaling *
                    ConstEigenStridedMatrixMap<float>(
                        b, depth, kSquares, Eigen::OuterStride<>(row_stride))
                        .transpose() *
                    ConstEigenStridedMatrixMap<float>(
                        a, depth, kSquares, Eigen::OuterStride<>(row_stride));
          } else {
#ifdef USE_BLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, kSquares,
                        kSquares, depth, scaling, a, row_stride, b, row_stride,
                        beta, c, kSquares);
#else
            throw Exception("Blas backend internal error");
#endif
          }
        }
      }
#ifdef USE_MKL
      if (pool && pool->num_threads() > 1 && batch_size > 1) {
        mkl_set_num_threads_local(0);
      }
#endif
    };
    if (pool && pool->num_threads() > 1 && batch_size > 1) {
      pool->ParallelFor(batch_size, 1, run_qk_batches);
    } else {
      run_qk_batches(0, batch_size, 0);
    }

    // Apply Softmax.
    float* qk = buffer4.data();
    const size_t total_heads = batch_size * heads;
    auto run_softmax = [&](size_t h0, size_t h1, size_t) {
#ifdef LC0_HAS_AVX512_VNNI
      if (use_avx512_simd_) {
        Softmax64Avx512((h1 - h0) * kSquares, qk + h0 * kSquares * kSquares);
        return;
      }
#endif
#ifdef LC0_HAS_AVX2_INT8
      if (use_avx2_simd_) {
        Softmax64Avx2((h1 - h0) * kSquares, qk + h0 * kSquares * kSquares);
        return;
      }
#endif
      for (size_t bh = h0; bh < h1; ++bh) {
        float* head_qk = qk + bh * kSquares * kSquares;
        for (size_t sq = 0; sq < kSquares; ++sq) {
#if defined(USE_ISPC)
          if (!use_eigen) {
            ispc::SoftmaxActivation(kSquares, head_qk + sq * kSquares,
                                    head_qk + sq * kSquares);
            continue;
          }
#endif
          SoftmaxActivation(kSquares, head_qk + sq * kSquares,
                            head_qk + sq * kSquares);
        }
      }
    };
    if (pool && pool->num_threads() > 1 && total_heads >= 4) {
      pool->ParallelFor(total_heads, 1, run_softmax);
    } else {
      run_softmax(0, total_heads, 0);
    }

    // V (reuses `qkv_quantized` from Q and K).
    if (v_int8_) {
      if (qkv_quantized_i16) {
        v_int8_->ForwardI16(rows, qkv_quantized_i16, mha.v_b.data(),
                            ACTIVATION_NONE, buffer3.data(), int8_scratch);
      } else {
        v_int8_->Forward(rows, qkv_quantized, mha.v_b.data(), ACTIVATION_NONE,
                         buffer3.data(), int8_scratch);
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          rows, embedding_size_, d_model, flow.data(), mha.v_w.data(),
          mha.v_b.data(), ACTIVATION_NONE, buffer3.data());
    }

    auto run_sv_batches = [&](size_t b0, size_t b1, size_t) {
#ifdef USE_MKL
      if (pool && pool->num_threads() > 1 && batch_size > 1) {
        mkl_set_num_threads_local(1);
      }
#endif
      for (size_t batch = b0; batch < b1; batch++) {
        const size_t batch_start = batch * kSquares * d_model;
        float* attention = &buffer2[batch_start];
        const float* v = &buffer3[batch_start];
        const float* batch_qk = &buffer4[batch * kSquares * kSquares * heads];
        for (size_t h = 0; h < heads; h++) {
          const float* a = &batch_qk[h * kSquares * kSquares];
          const float* b = &v[h * depth];
          float* c = &attention[h * depth];
          if (use_eigen) {
            auto c_mat = EigenStridedMatrixMap<float>(
                c, depth, kSquares, Eigen::OuterStride<>(row_stride));
            c_mat.noalias() =
                ConstEigenStridedMatrixMap<float>(
                    b, depth, kSquares, Eigen::OuterStride<>(row_stride)) *
                ConstEigenMatrixMap<float>(a, kSquares, kSquares);
          } else {
#ifdef USE_BLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kSquares,
                        depth, kSquares, 1.0f, a, kSquares, b, row_stride, 0.0f,
                        c, row_stride);
#endif
          }
        }
      }
#ifdef USE_MKL
      if (pool && pool->num_threads() > 1 && batch_size > 1) {
        mkl_set_num_threads_local(0);
      }
#endif
    };
    if (pool && pool->num_threads() > 1 && batch_size > 1) {
      pool->ParallelFor(batch_size, 1, run_sv_batches);
    } else {
      run_sv_batches(0, batch_size, 0);
    }
  }

  // Fully connected final MHA layer.
  if (dense_int8_) {
    dense_int8_->Forward(rows, buffer2.data(), mha.dense_b.data(),
                         ACTIVATION_NONE, buffer3.data(), int8_scratch);
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        rows, d_model, embedding_size_, buffer2.data(), mha.dense_w.data(),
        mha.dense_b.data(), ACTIVATION_NONE, buffer3.data());
  }

  // Layer Norm + skip connection, fused with FFN1 input quantization on
  // AVX-512 / AVX2.
  bool ffn1_prequantized = false;
  if (ffn_dense1_int8_ && (use_avx512_simd_ || use_avx2_simd_)) {
    if (ffn_dense1_int8_->kernel() == Int8Kernel::kAvx2 && use_avx2_simd_) {
      int8_scratch.quantized_input_i16.Resize(rows * embedding_size_);
      run_ln(rows, embedding_size_, buffer3.data(), alpha_, flow.data(),
             weights_.ln1_gammas.data(), weights_.ln1_betas.data(),
             default_epsilon_, nullptr, int8_scratch.quantized_input_i16.data(),
             ffn_dense1_int8_->inverse_input_scale(),
             static_cast<float>(ffn_dense1_int8_->input_zero_point()));
      ffn1_prequantized = true;
    } else if (ffn_dense1_int8_->kernel() == Int8Kernel::kVnniAvx512 &&
               use_avx512_simd_) {
      int8_scratch.quantized_input.Resize(rows * embedding_size_);
      run_ln(rows, embedding_size_, buffer3.data(), alpha_, flow.data(),
             weights_.ln1_gammas.data(), weights_.ln1_betas.data(),
             default_epsilon_, int8_scratch.quantized_input.data(), nullptr,
             ffn_dense1_int8_->inverse_input_scale(),
             static_cast<float>(ffn_dense1_int8_->input_zero_point()));
      ffn1_prequantized = true;
    }
  }
  if (!ffn1_prequantized) {
    run_ln(rows, embedding_size_, buffer3.data(), alpha_, flow.data(),
           weights_.ln1_gammas.data(), weights_.ln1_betas.data(),
           default_epsilon_);
  }
  std::swap(buffer3, flow);

  // FFN: on AVX-512 / AVX2 when both FFN layers use matching kernels, fuse FFN1
  // activation + requantization directly into `quantized_input2` so FFN2
  // skips FP32 buffer4 write/read and the 2048-wide QuantizeInput pass.
  const bool fuse_ffn_avx512 =
#ifdef LC0_HAS_AVX512_VNNI
      use_avx512_simd_ && ffn_dense1_int8_ && ffn_dense2_int8_ &&
      ffn_dense1_int8_->kernel() == Int8Kernel::kVnniAvx512 &&
      ffn_dense2_int8_->kernel() == Int8Kernel::kVnniAvx512;
#else
      false;
#endif
  const bool fuse_ffn_avx2 =
#ifdef LC0_HAS_AVX2_INT8
      use_avx2_simd_ && ffn_dense1_int8_ && ffn_dense2_int8_ &&
      ffn_dense1_int8_->kernel() == Int8Kernel::kAvx2 &&
      ffn_dense2_int8_->kernel() == Int8Kernel::kAvx2;
#else
      false;
#endif
  if (fuse_ffn_avx2) {
    if (!ffn1_prequantized) {
      int8_scratch.quantized_input_i16.Resize(rows * embedding_size_);
      ffn_dense1_int8_->QuantizeInputI16(
          rows * embedding_size_, flow.data(),
          int8_scratch.quantized_input_i16.data(), pool);
    }
    int8_scratch.quantized_input2_i16.Resize(rows * dff_size);
    ffn_dense1_int8_->ForwardQuantizedI16(
        rows, int8_scratch.quantized_input_i16.data(), ffn.dense1_b.data(),
        ffn_activation_, ffn_dense2_int8_->inverse_input_scale(),
        ffn_dense2_int8_->input_zero_point(),
        int8_scratch.quantized_input2_i16.data(), int8_scratch);
    ffn_dense2_int8_->ForwardI16(rows, int8_scratch.quantized_input2_i16.data(),
                                 ffn.dense2_b.data(), ACTIVATION_NONE,
                                 buffer3.data(), int8_scratch);
  } else if (fuse_ffn_avx512) {
    if (!ffn1_prequantized) {
      int8_scratch.quantized_input.Resize(rows * embedding_size_);
      ffn_dense1_int8_->QuantizeInput(rows * embedding_size_, flow.data(),
                                      int8_scratch.quantized_input.data(),
                                      pool);
    }
    int8_scratch.quantized_input2.Resize(rows * dff_size);
    ffn_dense1_int8_->ForwardQuantized(
        rows, int8_scratch.quantized_input.data(), ffn.dense1_b.data(),
        ffn_activation_, ffn_dense2_int8_->inverse_input_scale(),
        ffn_dense2_int8_->input_zero_point(),
        int8_scratch.quantized_input2.data(), int8_scratch);
    ffn_dense2_int8_->Forward(rows, int8_scratch.quantized_input2.data(),
                              ffn.dense2_b.data(), ACTIVATION_NONE,
                              buffer3.data(), int8_scratch);
  } else {
    if (ffn_dense1_int8_) {
      if (ffn1_prequantized) {
        if (ffn_dense1_int8_->kernel() == Int8Kernel::kAvx2) {
          ffn_dense1_int8_->ForwardI16(rows,
                                       int8_scratch.quantized_input_i16.data(),
                                       ffn.dense1_b.data(), ffn_activation_,
                                       buffer4.data(), int8_scratch);
        } else {
          ffn_dense1_int8_->Forward(rows, int8_scratch.quantized_input.data(),
                                    ffn.dense1_b.data(), ffn_activation_,
                                    buffer4.data(), int8_scratch);
        }
      } else {
        ffn_dense1_int8_->Forward(rows, flow.data(), ffn.dense1_b.data(),
                                  ffn_activation_, buffer4.data(),
                                  int8_scratch);
      }
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          rows, embedding_size_, dff_size, flow.data(), ffn.dense1_w.data(),
          ffn.dense1_b.data(), ffn_activation_, buffer4.data());
    }

    if (ffn_dense2_int8_) {
      ffn_dense2_int8_->Forward(rows, buffer4.data(), ffn.dense2_b.data(),
                                ACTIVATION_NONE, buffer3.data(), int8_scratch);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          rows, dff_size, ffn.dense2_b.size(), buffer4.data(),
          ffn.dense2_w.data(), ffn.dense2_b.data(), ACTIVATION_NONE,
          buffer3.data());
    }
  }

  // Layer Norm + skip connection, optionally fused with next encoder's QKV
  // and smolgen_compress input quantization.
  bool next_qkv_quantized = false;
  if (next_smol_compress_quantized) *next_smol_compress_quantized = false;
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
  if (next_qkv_int8) {
    if (next_qkv_int8->kernel() == Int8Kernel::kAvx2 && use_avx2_simd_) {
      int8_scratch.quantized_input_i16.Resize(rows * embedding_size_);
      int16_t* dyn_q_i16 = nullptr;
      float* dyn_s = nullptr;
      float* dyn_m = nullptr;
      if (next_has_smol_compress && next_smol_compress_quantized &&
          embedding_size_ == 256) {
        int8_scratch.quantized_input2_i16.Resize(rows * embedding_size_);
        if (int8_scratch.dynamic_scales.size() < rows) {
          int8_scratch.dynamic_scales.resize(rows);
        }
        if (int8_scratch.dynamic_mins.size() < rows) {
          int8_scratch.dynamic_mins.resize(rows);
        }
        dyn_q_i16 = int8_scratch.quantized_input2_i16.data();
        dyn_s = int8_scratch.dynamic_scales.data();
        dyn_m = int8_scratch.dynamic_mins.data();
        *next_smol_compress_quantized = true;
      }
      run_ln(rows, embedding_size_, buffer3.data(), alpha_, flow.data(),
             weights_.ln2_gammas.data(), weights_.ln2_betas.data(),
             default_epsilon_, nullptr, int8_scratch.quantized_input_i16.data(),
             next_qkv_int8->inverse_input_scale(),
             static_cast<float>(next_qkv_int8->input_zero_point()), nullptr,
             dyn_q_i16, dyn_s, dyn_m);
      next_qkv_quantized = true;
    } else if (next_qkv_int8->kernel() == Int8Kernel::kVnniAvx512 &&
               use_avx512_simd_) {
      int8_scratch.quantized_input.Resize(rows * embedding_size_);
      uint8_t* dyn_q = nullptr;
      float* dyn_s = nullptr;
      float* dyn_m = nullptr;
      if (next_has_smol_compress && next_smol_compress_quantized &&
          embedding_size_ == 256) {
        int8_scratch.quantized_input2.Resize(rows * embedding_size_);
        if (int8_scratch.dynamic_scales.size() < rows) {
          int8_scratch.dynamic_scales.resize(rows);
        }
        if (int8_scratch.dynamic_mins.size() < rows) {
          int8_scratch.dynamic_mins.resize(rows);
        }
        dyn_q = int8_scratch.quantized_input2.data();
        dyn_s = int8_scratch.dynamic_scales.data();
        dyn_m = int8_scratch.dynamic_mins.data();
        *next_smol_compress_quantized = true;
      }
      run_ln(rows, embedding_size_, buffer3.data(), alpha_, flow.data(),
             weights_.ln2_gammas.data(), weights_.ln2_betas.data(),
             default_epsilon_, int8_scratch.quantized_input.data(), nullptr,
             next_qkv_int8->inverse_input_scale(),
             static_cast<float>(next_qkv_int8->input_zero_point()), dyn_q,
             nullptr, dyn_s, dyn_m);
      next_qkv_quantized = true;
    }
  }
#else
  (void)next_qkv_int8;
  (void)next_has_smol_compress;
#endif
  if (!next_qkv_quantized) {
    run_ln(rows, embedding_size_, buffer3.data(), alpha_, flow.data(),
           weights_.ln2_gammas.data(), weights_.ln2_betas.data(),
           default_epsilon_);
  }
  std::swap(buffer3, flow);
  return next_qkv_quantized;
}

template <bool use_eigen>
AttentionBody<use_eigen>::AttentionBody(const MultiHeadWeights& weights,
                                        size_t input_channels,
                                        bool has_residual_tower,
                                        bool is_pe_dense_embedding,
                                        ActivationFunction default_activation,
                                        ActivationFunction smolgen_activation,
                                        ActivationFunction ffn_activation,
                                        bool use_int8, Int8Kernel int8_kernel)
    : BaseLayer<use_eigen>(weights.ip_emb_b.size() * kSquares),
      weights_(weights),
      input_channels_(input_channels),
      embedding_size_(weights.ip_emb_b.size()),
      position_encoding_channels_(
          is_pe_dense_embedding ? weights.ip_emb_preproc_b.size() / kSquares
                                : kNumPosEncodingChannels),
      has_residual_tower_(has_residual_tower),
      is_pe_dense_embedding_(is_pe_dense_embedding),
      default_activation_(default_activation),
      ffn_activation_(ffn_activation),
      alpha_(static_cast<float>(pow(2.0 * weights.encoder.size(), -0.25))),
      use_avx512_simd_(
#ifdef LC0_HAS_AVX512_VNNI
          CpuSupportsAvx512Vnni() &&
          (!use_int8 || int8_kernel != Int8Kernel::kAvx2)
#else
          false
#endif
              ),
      use_avx2_simd_(
#ifdef LC0_HAS_AVX2_INT8
          !use_avx512_simd_ && CpuSupportsAvx2()
#else
          false
#endif
      ) {
  assert(embedding_size_ > 0);
  const DynamicInt8Weights* smolgen_global_ptr = nullptr;
  if (use_int8 &&
      ((int8_kernel == Int8Kernel::kVnniAvx512 && CpuSupportsAvx512Vnni()) ||
       (int8_kernel == Int8Kernel::kAvx2 && CpuSupportsAvx2())) &&
      !weights.smolgen_w.empty()) {
    bool any_int8_smolgen = false;
    size_t gen_per_head = 0;
    for (const auto& layer : weights.encoder) {
      if ((layer.mha.has_qkv_int8 || layer.mha.has_dense_int8) &&
          layer.mha.has_smolgen) {
        any_int8_smolgen = true;
        gen_per_head =
            layer.mha.smolgen.dense2_b.size() / weights.encoder_head_count;
        break;
      }
    }
    if (any_int8_smolgen && gen_per_head > 0 &&
        weights.smolgen_w.size() == kSquares * kSquares * gen_per_head) {
      smolgen_global_int8_.emplace(weights.smolgen_w.data(),
                                   kSquares * kSquares, gen_per_head,
                                   int8_kernel);
      smolgen_global_ptr = &(*smolgen_global_int8_);
    }
    bool any_int8_enc = false;
    for (const auto& layer : weights.encoder) {
      if (layer.mha.has_qkv_int8 || layer.mha.has_dense_int8 ||
          layer.ffn.has_dense1_int8 || layer.ffn.has_dense2_int8) {
        any_int8_enc = true;
        break;
      }
    }
    if (any_int8_enc && is_pe_dense_embedding &&
        !weights.ip_emb_ffn.dense1_b.empty()) {
      const auto& ffn = weights.ip_emb_ffn;
      const size_t dff_size = ffn.dense1_b.size();
      ip_emb_ffn_d1_int8_.emplace(ffn.dense1_w.data(), dff_size,
                                  embedding_size_, int8_kernel);
      ip_emb_ffn_d2_int8_.emplace(ffn.dense2_w.data(), ffn.dense2_b.size(),
                                  dff_size, int8_kernel);
    }
  }
  if (!use_eigen && (use_avx512_simd_ || use_avx2_simd_)) {
    const size_t emb_in = has_residual_tower_
                              ? input_channels_
                              : input_channels_ + position_encoding_channels_;
    if (weights_.ip_emb_w.size() == embedding_size_ * emb_in) {
      ip_emb_w_t_.resize(emb_in * embedding_size_);
      for (size_t o = 0; o < embedding_size_; ++o) {
        for (size_t k = 0; k < emb_in; ++k) {
          ip_emb_w_t_[k * embedding_size_ + o] =
              weights_.ip_emb_w[o * emb_in + k];
        }
      }
    }
    if (!weights_.ip_mult_gate.empty() && !weights_.ip_add_gate.empty()) {
      ip_mult_gate_nhwc_.resize(kSquares * embedding_size_);
      ip_add_gate_nhwc_.resize(kSquares * embedding_size_);
      for (size_t sq = 0; sq < kSquares; ++sq) {
        for (size_t c = 0; c < embedding_size_; ++c) {
          ip_mult_gate_nhwc_[sq * embedding_size_ + c] =
              weights_.ip_mult_gate[c * kSquares + sq];
          ip_add_gate_nhwc_[sq * embedding_size_ + c] =
              weights_.ip_add_gate[c * kSquares + sq];
        }
      }
    }
  }
  for (const auto& layer : weights.encoder) {
    encoders_.emplace_back(layer, weights.smolgen_w, embedding_size_,
                           weights.encoder_head_count, smolgen_activation,
                           ffn_activation, alpha_,
                           is_pe_dense_embedding ? 1e-3f : 1e-6f, use_int8,
                           int8_kernel, smolgen_global_ptr);
  }
}

template <bool use_eigen>
void AttentionBody<use_eigen>::Eval(size_t batch_size, float* output,
                                    const float* input, const float* /*input2*/,
                                    Workspace<use_eigen>& workspace) const {
  std::vector<float>& flow = workspace.buffers[0];
  std::vector<float>& buffer2 = workspace.buffers[1];
  std::vector<float>& buffer3 = workspace.buffers[2];
  std::vector<float>& buffer4 = workspace.buffers[3];

  // The embedding's input: the residual tower's output, or the planes with
  // the position encoding appended, in NHWC order.
  const size_t embedding_input_size =
      has_residual_tower_ ? input_channels_
                          : input_channels_ + position_encoding_channels_;
  GrowBuffer(buffer3, batch_size * kSquares * embedding_input_size);
  float* embedding_input = buffer3.data();

  Int8ThreadPool* pool = workspace.int8.pool;
  if (has_residual_tower_) {
    if (!use_eigen) {
      NchwToNhwcFast(batch_size, input_channels_, input, embedding_input, pool,
                     use_avx512_simd_);
    } else {
      NchwToNhwc(batch_size, input_channels_, input, embedding_input);
    }
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
  } else if (!is_pe_dense_embedding_ && !use_eigen &&
             (use_avx512_simd_ || use_avx2_simd_)) {
    auto run_prep = [&](size_t b0, size_t b1, size_t) {
#ifdef LC0_HAS_AVX512_VNNI
      if (use_avx512_simd_) {
        PrepAttentionInputPeMapAvx512(
            b1 - b0, input_channels_, position_encoding_channels_,
            input + b0 * kSquares * input_channels_, &kPosEncoding[0][0],
            embedding_input + b0 * kSquares * embedding_input_size);
        return;
      }
#endif
#ifdef LC0_HAS_AVX2_INT8
      if (use_avx2_simd_) {
        PrepAttentionInputPeMapAvx2(
            b1 - b0, input_channels_, position_encoding_channels_,
            input + b0 * kSquares * input_channels_, &kPosEncoding[0][0],
            embedding_input + b0 * kSquares * embedding_input_size);
        return;
      }
#endif
    };
    if (pool && pool->num_threads() > 1 && batch_size > 1) {
      pool->ParallelFor(batch_size, 1, run_prep);
    } else {
      run_prep(0, batch_size, 0);
    }
#endif
  } else {
    if (is_pe_dense_embedding_) {
      // NCHW to NHWC conversion of 12-channel slice of input.
      GrowBuffer(buffer4, batch_size * kSquares * 12);
      for (size_t batch = 0; batch < batch_size; batch++) {
        for (size_t i = 0; i < kSquares; i++) {
          for (size_t j = 0; j < 12; j++) {
            buffer4[batch * kSquares * 12 + i * 12 + j] =
                input[batch * kSquares * input_channels_ + j * kSquares + i];
          }
        }
      }
      // Dense embedding preprocess layer.
      GrowBuffer(buffer2, batch_size * weights_.ip_emb_preproc_b.size());
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size, kSquares * 12, weights_.ip_emb_preproc_b.size(),
          buffer4.data(), weights_.ip_emb_preproc_w.data(),
          weights_.ip_emb_preproc_b.data(), ACTIVATION_NONE, buffer2.data());
    }

    const size_t channels = position_encoding_channels_;
    for (size_t batch = 0; batch < batch_size; batch++) {
      for (size_t i = 0; i < kSquares; i++) {
        float* row =
            embedding_input + (batch * kSquares + i) * embedding_input_size;
        // Input NCHW to NHWC conversion.
        for (size_t j = 0; j < input_channels_; j++) {
          row[j] = input[batch * kSquares * input_channels_ + j * kSquares + i];
        }
        // Position encoding concat.
        for (size_t j = 0; j < channels; j++) {
          row[input_channels_ + j] =
              is_pe_dense_embedding_
                  ? buffer2[batch * kSquares * channels + i * channels + j]
                  : kPosEncoding[i][j];
        }
      }
    }
  }

  // Input embedding.
  GrowBuffer(flow, batch_size * kSquares * embedding_size_);
  if (!ip_emb_w_t_.empty()) {
    RunGemmFp32(batch_size * kSquares, embedding_size_, embedding_input_size,
                embedding_input, ip_emb_w_t_.data(), weights_.ip_emb_b.data(),
                default_activation_, flow.data(), pool, use_avx512_simd_);
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size * kSquares, embedding_input_size, embedding_size_,
        embedding_input, weights_.ip_emb_w.data(), weights_.ip_emb_b.data(),
        default_activation_, flow.data());
  }

  // Layer norm for new encoding.
  if (is_pe_dense_embedding_) {
    const size_t ln_rows = batch_size * kSquares;
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
    if (use_avx512_simd_ || use_avx2_simd_) {
#ifdef LC0_HAS_AVX2_INT8
      if (use_avx2_simd_) {
        if (pool && pool->num_threads() > 1 && ln_rows >= 64) {
          pool->ParallelFor(ln_rows, 16, [&](size_t r0, size_t r1, size_t) {
            LayerNorm2DWithSkipAndQuantizeAvx2I16(
                r1 - r0, embedding_size_, flow.data() + r0 * embedding_size_,
                1.0f, nullptr, weights_.ip_emb_ln_gammas.data(),
                weights_.ip_emb_ln_betas.data(), 1e-3f, nullptr, 0.0f, 0.0f);
          });
        } else {
          LayerNorm2DWithSkipAndQuantizeAvx2I16(
              ln_rows, embedding_size_, flow.data(), 1.0f, nullptr,
              weights_.ip_emb_ln_gammas.data(), weights_.ip_emb_ln_betas.data(),
              1e-3f, nullptr, 0.0f, 0.0f);
        }
      } else
#endif
      {
#ifdef LC0_HAS_AVX512_VNNI
        if (pool && pool->num_threads() > 1 && ln_rows >= 64) {
          pool->ParallelFor(ln_rows, 16, [&](size_t r0, size_t r1, size_t) {
            LayerNorm2DWithSkipAndQuantizeAvx512(
                r1 - r0, embedding_size_, flow.data() + r0 * embedding_size_,
                1.0f, nullptr, weights_.ip_emb_ln_gammas.data(),
                weights_.ip_emb_ln_betas.data(), 1e-3f, nullptr, 0.0f, 0.0f);
          });
        } else {
          LayerNorm2DWithSkipAndQuantizeAvx512(
              ln_rows, embedding_size_, flow.data(), 1.0f, nullptr,
              weights_.ip_emb_ln_gammas.data(), weights_.ip_emb_ln_betas.data(),
              1e-3f, nullptr, 0.0f, 0.0f);
        }
#endif
      }
    } else
#endif
    {
      LayerNorm2DWithSkipConnection(ln_rows, embedding_size_, flow.data(), 1.0f,
                                    (const float*)nullptr,
                                    weights_.ip_emb_ln_gammas.data(),
                                    weights_.ip_emb_ln_betas.data(), 1e-3f);
    }
  }

  // Input gating
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
  if (!ip_mult_gate_nhwc_.empty() && !ip_add_gate_nhwc_.empty()) {
    auto run_gate = [&](size_t b0, size_t b1, size_t) {
#ifdef LC0_HAS_AVX512_VNNI
      if (use_avx512_simd_) {
        ApplyInputGatingAvx512(b1 - b0, embedding_size_,
                               flow.data() + b0 * kSquares * embedding_size_,
                               ip_mult_gate_nhwc_.data(),
                               ip_add_gate_nhwc_.data());
        return;
      }
#endif
#ifdef LC0_HAS_AVX2_INT8
      if (use_avx2_simd_) {
        ApplyInputGatingAvx2(b1 - b0, embedding_size_,
                             flow.data() + b0 * kSquares * embedding_size_,
                             ip_mult_gate_nhwc_.data(),
                             ip_add_gate_nhwc_.data());
        return;
      }
#endif
    };
    if (pool && pool->num_threads() > 1 && batch_size > 1) {
      pool->ParallelFor(batch_size, 1, run_gate);
    } else {
      run_gate(0, batch_size, 0);
    }
  } else
#endif
      if (weights_.ip_mult_gate.size() > 0 && weights_.ip_add_gate.size() > 0) {
    for (size_t batch = 0; batch < batch_size; batch++) {
      for (size_t i = 0; i < kSquares; i++) {
        for (size_t j = 0; j < embedding_size_; j++) {
          const size_t index =
              batch * kSquares * embedding_size_ + i * embedding_size_ + j;
          flow[index] = flow[index] * weights_.ip_mult_gate[j * kSquares + i] +
                        weights_.ip_add_gate[j * kSquares + i];
        }
      }
    }
  }

  // FFN in embedding for new encoding.
  if (is_pe_dense_embedding_) {
    const auto& ffn = weights_.ip_emb_ffn;
    const size_t dff_size = ffn.dense1_b.size();
    GrowBuffer(buffer3, batch_size * kSquares * dff_size);
    GrowBuffer(buffer2, batch_size * kSquares * ffn.dense2_b.size());
    // FFN dense 1.
    if (ip_emb_ffn_d1_int8_) {
      ip_emb_ffn_d1_int8_->Forward(batch_size * kSquares, flow.data(),
                                   ffn.dense1_b.data(), ffn_activation_,
                                   buffer3.data(), workspace.int8);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, embedding_size_, dff_size, flow.data(),
          ffn.dense1_w.data(), ffn.dense1_b.data(), ffn_activation_,
          buffer3.data());
    }

    // FFN dense 2.
    if (ip_emb_ffn_d2_int8_) {
      ip_emb_ffn_d2_int8_->Forward(batch_size * kSquares, buffer3.data(),
                                   ffn.dense2_b.data(), ACTIVATION_NONE,
                                   buffer2.data(), workspace.int8);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, dff_size, ffn.dense2_b.size(), buffer3.data(),
          ffn.dense2_w.data(), ffn.dense2_b.data(), ACTIVATION_NONE,
          buffer2.data());
    }

    // Layer Norm (optionally fused with encoder[0]'s QKV quantization).
    bool qkv_quantized = false;
#if defined(LC0_HAS_AVX512_VNNI) || defined(LC0_HAS_AVX2_INT8)
    const Int8Weights* first_qkv =
        !encoders_.empty() ? encoders_[0].q_int8() : nullptr;
    if (use_avx512_simd_ || use_avx2_simd_) {
      const size_t ln_rows = batch_size * kSquares;
      const size_t ln_c = ffn.dense2_b.size();
      float inv_s = 0.0f;
      float zp = 0.0f;
      if (first_qkv && ln_c == embedding_size_) {
        inv_s = first_qkv->inverse_input_scale();
        zp = static_cast<float>(first_qkv->input_zero_point());
      }
#ifdef LC0_HAS_AVX2_INT8
      if (use_avx2_simd_) {
        int16_t* q_out = nullptr;
        if (first_qkv && first_qkv->kernel() == Int8Kernel::kAvx2 &&
            ln_c == embedding_size_) {
          workspace.int8.quantized_input_i16.Resize(ln_rows * ln_c);
          q_out = workspace.int8.quantized_input_i16.data();
          qkv_quantized = true;
        }
        if (pool && pool->num_threads() > 1 && ln_rows >= 64) {
          pool->ParallelFor(ln_rows, 16, [&](size_t r0, size_t r1, size_t) {
            LayerNorm2DWithSkipAndQuantizeAvx2I16(
                r1 - r0, ln_c, buffer2.data() + r0 * ln_c, alpha_,
                flow.data() + r0 * ln_c, weights_.ip_emb_ffn_ln_gammas.data(),
                weights_.ip_emb_ffn_ln_betas.data(), 1e-3f,
                q_out ? q_out + r0 * ln_c : nullptr, inv_s, zp);
          });
        } else {
          LayerNorm2DWithSkipAndQuantizeAvx2I16(
              ln_rows, ln_c, buffer2.data(), alpha_, flow.data(),
              weights_.ip_emb_ffn_ln_gammas.data(),
              weights_.ip_emb_ffn_ln_betas.data(), 1e-3f, q_out, inv_s, zp);
        }
      } else
#endif
      {
#ifdef LC0_HAS_AVX512_VNNI
        uint8_t* q_out = nullptr;
        if (first_qkv && first_qkv->kernel() == Int8Kernel::kVnniAvx512 &&
            ln_c == embedding_size_) {
          workspace.int8.quantized_input.Resize(ln_rows * ln_c);
          q_out = workspace.int8.quantized_input.data();
          qkv_quantized = true;
        }
        if (pool && pool->num_threads() > 1 && ln_rows >= 64) {
          pool->ParallelFor(ln_rows, 16, [&](size_t r0, size_t r1, size_t) {
            LayerNorm2DWithSkipAndQuantizeAvx512(
                r1 - r0, ln_c, buffer2.data() + r0 * ln_c, alpha_,
                flow.data() + r0 * ln_c, weights_.ip_emb_ffn_ln_gammas.data(),
                weights_.ip_emb_ffn_ln_betas.data(), 1e-3f,
                q_out ? q_out + r0 * ln_c : nullptr, inv_s, zp);
          });
        } else {
          LayerNorm2DWithSkipAndQuantizeAvx512(
              ln_rows, ln_c, buffer2.data(), alpha_, flow.data(),
              weights_.ip_emb_ffn_ln_gammas.data(),
              weights_.ip_emb_ffn_ln_betas.data(), 1e-3f, q_out, inv_s, zp);
        }
#endif
      }
    } else
#endif
    {
      LayerNorm2DWithSkipConnection(batch_size * kSquares, ffn.dense2_b.size(),
                                    buffer2.data(), alpha_, flow.data(),
                                    weights_.ip_emb_ffn_ln_gammas.data(),
                                    weights_.ip_emb_ffn_ln_betas.data(), 1e-3f);
    }

    std::swap(flow, buffer2);

    // Attention body encoders.
    bool smol_quantized = false;
    for (size_t i = 0; i < encoders_.size(); ++i) {
      const Int8Weights* next_qkv =
          (i + 1 < encoders_.size()) ? encoders_[i + 1].q_int8() : nullptr;
      const bool next_smol = (i + 1 < encoders_.size()) &&
                             encoders_[i + 1].has_smolgen_compress_int8();
      bool next_smol_quantized = false;
      qkv_quantized =
          encoders_[i].Eval(batch_size, flow, buffer2, buffer3, buffer4,
                            workspace.int8, qkv_quantized, next_qkv,
                            smol_quantized, next_smol, &next_smol_quantized);
      smol_quantized = next_smol_quantized;
    }
  } else {
    // Attention body encoders.
    bool qkv_quantized = false;
    bool smol_quantized = false;
    for (size_t i = 0; i < encoders_.size(); ++i) {
      const Int8Weights* next_qkv =
          (i + 1 < encoders_.size()) ? encoders_[i + 1].q_int8() : nullptr;
      const bool next_smol = (i + 1 < encoders_.size()) &&
                             encoders_[i + 1].has_smolgen_compress_int8();
      bool next_smol_quantized = false;
      qkv_quantized =
          encoders_[i].Eval(batch_size, flow, buffer2, buffer3, buffer4,
                            workspace.int8, qkv_quantized, next_qkv,
                            smol_quantized, next_smol, &next_smol_quantized);
      smol_quantized = next_smol_quantized;
    }
  }

  std::memcpy(output, flow.data(),
              batch_size * kSquares * embedding_size_ * sizeof(float));
}

template <bool use_eigen>
AttentionPolicyHead<use_eigen>::AttentionPolicyHead(
    const MultiHeadWeights::PolicyHead& weights,
    const std::vector<float>& smolgen_global_weights, size_t input_channels,
    bool attention_body, ActivationFunction default_activation,
    ActivationFunction smolgen_activation, ActivationFunction ffn_activation,
    bool use_int8, Int8Kernel int8_kernel, bool input_is_nhwc)
    : BaseLayer<use_eigen>(kAttentionPolicyOutputs),
      weights_(weights),
      input_channels_(input_channels),
      attention_body_(attention_body),
      input_is_nhwc_(input_is_nhwc || attention_body),
      default_activation_(default_activation),
      use_avx512_simd_(
#ifdef LC0_HAS_AVX512_VNNI
          CpuSupportsAvx512Vnni() &&
          (!use_int8 || int8_kernel != Int8Kernel::kAvx2)
#else
          false
#endif
              ),
      use_avx2_simd_(
#ifdef LC0_HAS_AVX2_INT8
          !use_avx512_simd_ && CpuSupportsAvx2()
#else
          false
#endif
      ) {
  const size_t policy_embedding_size = weights.ip_pol_b.size();
  if (use_int8 &&
      ((int8_kernel == Int8Kernel::kVnniAvx512 && CpuSupportsAvx512Vnni()) ||
       (int8_kernel == Int8Kernel::kAvx2 && CpuSupportsAvx2())) &&
      !weights.ip_pol_w.empty()) {
    const size_t policy_d_model = weights.ip2_pol_b.size();
    ip_pol_int8_.emplace(weights.ip_pol_w.data(), policy_embedding_size,
                         input_channels_, int8_kernel);
    ip2_pol_int8_.emplace(weights.ip2_pol_w.data(), policy_d_model,
                          policy_embedding_size, int8_kernel);
    ip3_pol_int8_.emplace(weights.ip3_pol_w.data(), policy_d_model,
                          policy_embedding_size, int8_kernel);
  }
  for (const auto& layer : weights.pol_encoder) {
    encoders_.emplace_back(
        layer, smolgen_global_weights, policy_embedding_size,
        weights.pol_encoder_head_count,
        attention_body ? smolgen_activation : ACTIVATION_NONE,
        attention_body ? ffn_activation : ACTIVATION_SELU, 1.0f, 1e-6f,
        use_int8, int8_kernel);
  }
}

template <bool use_eigen>
void AttentionPolicyHead<use_eigen>::Eval(
    size_t batch_size, float* output, const float* input,
    const float* /*input2*/, Workspace<use_eigen>& workspace) const {
  std::vector<float>& flow = workspace.buffers[0];
  std::vector<float>& buffer2 = workspace.buffers[1];
  std::vector<float>& buffer3 = workspace.buffers[2];
  std::vector<float>& buffer4 = workspace.buffers[3];

  const float* embedding_input = input;
  if (!input_is_nhwc_) {
    GrowBuffer(buffer2, batch_size * kSquares * input_channels_);
    NchwToNhwcFast(batch_size, input_channels_, input, buffer2.data(),
                   workspace.int8.pool, use_avx512_simd_);
    embedding_input = buffer2.data();
  }

  const size_t policy_embedding_size = weights_.ip_pol_b.size();
  GrowBuffer(flow, batch_size * kSquares * policy_embedding_size);
  const ActivationFunction pol_act =
      attention_body_ ? default_activation_ : ACTIVATION_SELU;
  // Policy Embedding.
  if (ip_pol_int8_) {
    ip_pol_int8_->Forward(batch_size * kSquares, embedding_input,
                          weights_.ip_pol_b.data(), pol_act, flow.data(),
                          workspace.int8);
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size * kSquares, input_channels_, policy_embedding_size,
        embedding_input, weights_.ip_pol_w.data(), weights_.ip_pol_b.data(),
        pol_act, flow.data());
  }

  for (const auto& encoder : encoders_) {
    encoder.Eval(batch_size, flow, buffer2, buffer3, buffer4, workspace.int8);
  }

  const size_t policy_d_model = weights_.ip2_pol_b.size();
  GrowBuffer(buffer2, batch_size * kSquares * policy_d_model);
  GrowBuffer(buffer3, batch_size * kSquares * policy_d_model);

  if (ip2_pol_int8_ && ip3_pol_int8_) {
    ip2_pol_int8_->PrepareDynamicRows(batch_size * kSquares, flow.data(),
                                      workspace.int8);
    ip2_pol_int8_->ForwardPrepared(batch_size * kSquares,
                                   weights_.ip2_pol_b.data(), ACTIVATION_NONE,
                                   buffer2.data(), workspace.int8);
    ip3_pol_int8_->ForwardPrepared(batch_size * kSquares,
                                   weights_.ip3_pol_b.data(), ACTIVATION_NONE,
                                   buffer3.data(), workspace.int8);
  } else {
    // Q
    if (ip2_pol_int8_) {
      ip2_pol_int8_->Forward(batch_size * kSquares, flow.data(),
                             weights_.ip2_pol_b.data(), ACTIVATION_NONE,
                             buffer2.data(), workspace.int8);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, policy_embedding_size, policy_d_model,
          flow.data(), weights_.ip2_pol_w.data(), weights_.ip2_pol_b.data(),
          ACTIVATION_NONE, buffer2.data());
    }
    // K
    if (ip3_pol_int8_) {
      ip3_pol_int8_->Forward(batch_size * kSquares, flow.data(),
                             weights_.ip3_pol_b.data(), ACTIVATION_NONE,
                             buffer3.data(), workspace.int8);
    } else {
      FullyConnectedLayer<use_eigen>::Forward1D(
          batch_size * kSquares, policy_embedding_size, policy_d_model,
          flow.data(), weights_.ip3_pol_w.data(), weights_.ip3_pol_b.data(),
          ACTIVATION_NONE, buffer3.data());
    }
  }
  const int d_model = static_cast<int>(policy_d_model);
  const float scaling = 1.0f / sqrtf(static_cast<float>(d_model));
  Int8ThreadPool* pool = workspace.int8.pool;
  auto run_pol_qk = [&](size_t b0, size_t b1, size_t) {
#ifdef USE_MKL
    if (pool && pool->num_threads() > 1 && batch_size > 1) {
      mkl_set_num_threads_local(1);
    }
#endif
    for (size_t batch = b0; batch < b1; batch++) {
      const float* a = &buffer2[batch * kSquares * policy_d_model];
      const float* b = &buffer3[batch * kSquares * policy_d_model];
      float* c = output + batch * kAttentionPolicyOutputs;
      if (use_eigen) {
        auto c_mat = EigenMatrixMap<float>(c, kSquares, kSquares);
        c_mat.noalias() =
            scaling *
            ConstEigenMatrixMap<float>(b, d_model, kSquares).transpose() *
            ConstEigenMatrixMap<float>(a, d_model, kSquares);
      } else {
#ifdef USE_BLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, kSquares, kSquares,
                    d_model, scaling, a, d_model, b, d_model, 0.0f, c,
                    kSquares);
#else
        // Should never get here.
        throw Exception("Blas backend internal error");
#endif
      }
#ifdef LC0_HAS_AVX512_VNNI
      if (!use_eigen && use_avx512_simd_) {
        AttentionPolicyPromoAvx512(policy_d_model, b, weights_.ip4_pol_w.data(),
                                   c);
        continue;
      }
#endif
#ifdef LC0_HAS_AVX2_INT8
      if (!use_eigen && use_avx2_simd_) {
        AttentionPolicyPromoAvx2(policy_d_model, b, weights_.ip4_pol_w.data(),
                                 c);
        continue;
      }
#endif
      float promotion_offsets[4][8];
      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
          float sum = 0;
          for (size_t k = 0; k < policy_d_model; k++) {
            sum += b[(56 + j) * policy_d_model + k] *
                   weights_.ip4_pol_w[i * policy_d_model + k];
          }
          promotion_offsets[i][j] = sum;
        }
      }
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 8; j++) {
          promotion_offsets[i][j] += promotion_offsets[3][j];
        }
      }
      for (int k = 0; k < 8; k++) {      // y in cuda
        for (int j = 0; j < 8; j++) {    // w in cuda
          for (int i = 0; i < 3; i++) {  // c in cuda
            c[64 * 64 + 24 * k + 3 * j + i] =
                c[(48 + k) * 64 + 56 + j] + promotion_offsets[i][j];
          }
        }
      }
    }
#ifdef USE_MKL
    if (pool && pool->num_threads() > 1 && batch_size > 1) {
      mkl_set_num_threads_local(0);
    }
#endif
  };
  if (pool && pool->num_threads() > 1 && batch_size > 1) {
    pool->ParallelFor(batch_size, 1, run_pol_qk);
  } else {
    run_pol_qk(0, batch_size, 0);
  }
}

template <bool use_eigen>
ValueHead<use_eigen>::ValueHead(const MultiHeadWeights::ValueHead& weights,
                                size_t input_channels, bool attention_body,
                                bool wdl, ActivationFunction default_activation,
                                bool input_is_nhwc, bool use_avx512_fp32,
                                bool use_avx2_fp32)
    : BaseLayer<use_eigen>(wdl ? 3 : 1),
      weights_(weights),
      input_channels_(input_channels),
      attention_body_(attention_body),
      wdl_(wdl),
      default_activation_(default_activation),
      use_avx512_fp32_(
#ifdef LC0_HAS_AVX512_VNNI
          !use_eigen && use_avx512_fp32 && CpuSupportsAvx512Vnni()
#else
          false
#endif
              ),
      nhwc_simd_(!use_eigen && (attention_body || input_is_nhwc) &&
                 (use_avx512_fp32_ ||
#ifdef LC0_HAS_AVX2_INT8
                  (use_avx2_fp32 && CpuSupportsAvx2())
#else
                  false
#endif
                      )) {
  if (nhwc_simd_) {
    const size_t input_planes = attention_body_ ? weights_.ip_val_b.size()
                                                : weights_.value.biases.size();
    const size_t value_channels = weights_.ip1_val_b.size();
    const auto& ip_w =
        attention_body_ ? weights_.ip_val_w : weights_.value.weights;
    conv_w_t_.resize(input_channels_ * input_planes);
    for (size_t o = 0; o < input_planes; ++o) {
      for (size_t c = 0; c < input_channels_; ++c) {
        conv_w_t_[c * input_planes + o] = ip_w[o * input_channels_ + c];
      }
    }
    fc1_w_t_.resize(input_planes * kSquares * value_channels);
    if (attention_body_) {
      for (size_t o = 0; o < value_channels; ++o) {
        for (size_t k = 0; k < input_planes * kSquares; ++k) {
          fc1_w_t_[k * value_channels + o] =
              weights_.ip1_val_w[o * (input_planes * kSquares) + k];
        }
      }
    } else {
      for (size_t o = 0; o < value_channels; ++o) {
        for (size_t p = 0; p < input_planes; ++p) {
          for (size_t sq = 0; sq < kSquares; ++sq) {
            fc1_w_t_[(sq * input_planes + p) * value_channels + o] =
                weights_.ip1_val_w[o * (input_planes * kSquares) +
                                   p * kSquares + sq];
          }
        }
      }
    }
  }
  (void)input_is_nhwc;
  (void)use_avx512_fp32;
  (void)use_avx2_fp32;
}

template <bool use_eigen>
void ValueHead<use_eigen>::Eval(size_t batch_size, float* output,
                                const float* input, const float* /*input2*/,
                                Workspace<use_eigen>& workspace) const {
  const size_t input_planes =
      attention_body_ ? weights_.ip_val_b.size() : weights_.value.biases.size();
  const size_t value_channels = weights_.ip1_val_b.size();
  std::vector<float>& head = workspace.buffers[0];
  std::vector<float>& hidden = workspace.buffers[1];
  GrowBuffer(head, batch_size * input_planes * kSquares);
  GrowBuffer(hidden, batch_size * value_channels);

  if (nhwc_simd_) {
    const float* ip_b = attention_body_ ? weights_.ip_val_b.data()
                                        : weights_.value.biases.data();
    RunGemmFp32(batch_size * kSquares, input_planes, input_channels_, input,
                conv_w_t_.data(), ip_b, default_activation_, head.data(),
                workspace.int8.pool, use_avx512_fp32_);
  } else if (attention_body_) {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size * kSquares, input_channels_, input_planes, input,
        weights_.ip_val_w.data(), weights_.ip_val_b.data(), default_activation_,
        head.data());
  } else {
    Convolution1<use_eigen>::Forward(batch_size, input_channels_, input_planes,
                                     input, weights_.value.weights.data(),
                                     head.data());
    BiasActivate(batch_size, input_planes, head.data(),
                 weights_.value.biases.data(), default_activation_);
  }

  if (nhwc_simd_) {
    RunGemmFp32(batch_size, value_channels, input_planes * kSquares,
                head.data(), fc1_w_t_.data(), weights_.ip1_val_b.data(),
                default_activation_, hidden.data(), workspace.int8.pool,
                use_avx512_fp32_);
  } else {
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size, input_planes * kSquares, value_channels, head.data(),
        weights_.ip1_val_w.data(), weights_.ip1_val_b.data(),
        default_activation_,  // Activation On
        hidden.data());
  }

  // Now get the score
  if (wdl_) {
    std::vector<float>& wdl = workspace.buffers[2];
    GrowBuffer(wdl, 3 * batch_size);
    FullyConnectedLayer<use_eigen>::Forward1D(
        batch_size, value_channels, 3, hidden.data(), weights_.ip2_val_w.data(),
        weights_.ip2_val_b.data(),
        ACTIVATION_NONE,  // Activation Off
        wdl.data());
    for (size_t j = 0; j < batch_size; j++) {
      SoftmaxActivation(3, &wdl[j * 3], output + j * 3);
    }
  } else {
    for (size_t j = 0; j < batch_size; j++) {
      const double winrate = FullyConnectedLayer<use_eigen>::Forward0D(
                                 value_channels, weights_.ip2_val_w.data(),
                                 &hidden[j * value_channels]) +
                             weights_.ip2_val_b[0];
      output[j] = static_cast<float>(std::tanh(winrate));
    }
  }
}

template class Workspace<true>;
template class ConvLayer<true>;
template class ResidualBlock<true>;
template class DenseLayer<true>;
template class EmbeddingLayer<true>;
template class PolicyMapLayer<true>;
template class EncoderBlock<true>;
template class AttentionBody<true>;
template class AttentionPolicyHead<true>;
template class ValueHead<true>;
#ifdef USE_BLAS
template class Workspace<false>;
template class ConvLayer<false>;
template class ResidualBlock<false>;
template class DenseLayer<false>;
template class EmbeddingLayer<false>;
template class PolicyMapLayer<false>;
template class EncoderBlock<false>;
template class AttentionBody<false>;
template class AttentionPolicyHead<false>;
template class ValueHead<false>;
#endif

}  // namespace blas_backend
}  // namespace lczero
