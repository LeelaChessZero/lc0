/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2022 The LCZero Authors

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
#include <cassert>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda_common.h"
#include "inputs_outputs.h"
#include "int8_bt6_layers.h"
#include "int8_layers.h"
#include "kernels.h"
#include "layers.h"
#include "network_bt6.h"
#include "neural/factory.h"
#include "neural/network_legacy.h"
#include "neural/tables/attention_policy_map.h"
#include "neural/tables/policy_map.h"
#include "utils/exception.h"
#include "utils/fp16_utils.h"
#include "utils/trace.h"

#if CUDART_VERSION >= 11010
#define CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS 1
#else
#define CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS 0
#undef cudaEventWaitExternal
#undef cudaEventRecordExternal
#endif

namespace lczero {
using namespace NS_BACKEND;
namespace {

template <typename DataType>
class CudaNetwork;

// The error for a head the net does not offer; a head of the file that needs
// features this backend lacks says so.
static std::string MissingHeadMessage(
    const std::string& kind, const std::string& name,
    const std::vector<std::string>& unsupported, const std::string& features) {
  if (std::find(unsupported.begin(), unsupported.end(), name) !=
      unsupported.end()) {
    return "The " + kind + " head '" + name + "' needs features (" + features +
           ") that this backend does not support.";
  }
  return "The " + kind + " head you specified '" + name +
         "' does not exist in this net.";
}

static size_t getMaxAttentionHeadSize(
    const MultiHeadWeights::PolicyHead& weights, int N) {
  const size_t embedding_op_size = weights.ip_pol_b.size();
  const size_t policy_d_model = weights.ip2_pol_b.size();
  assert(policy_d_model == weights.ip3_pol_b.size());

  size_t encoder_d_model = 0;
  size_t encoder_dff = 0;

  if (weights.pol_encoder.size() > 0) {
    encoder_d_model = weights.pol_encoder[0].mha.q_b.size();
    encoder_dff = weights.pol_encoder[0].ffn.dense1_b.size();

    assert(encoder_d_model == weights.pol_encoder[0].mha.k_b.size());
    assert(encoder_d_model == weights.pol_encoder[0].mha.v_b.size());
    assert(embedding_op_size == weights.pol_encoder[0].ffn.dense2_b.size());
  }

  const size_t encoder_heads = weights.pol_encoder_head_count;

  size_t size =
      N * 64 *
      std::max(std::max(embedding_op_size, encoder_dff), policy_d_model);

  // size of matmul_qk matrix = encoder_heads_ * Batch * 64 * 64
  const size_t matmul_qk_size = encoder_heads * N * 64 * 64;
  const size_t output_size = N * (64 * 64 + 8 * 24);
  size = std::max(size, std::max(matmul_qk_size, output_size));

  size_t qkv_size = N * 64 * encoder_d_model;
  // We store qkv in single allocation, and other intermediate tensors are
  // sometimes stored by splitting an allocation into two halves.
  size = std::max(2 * size, 3 * qkv_size);
  return size;
}

// The parts of a NETWORK_ATTENTIONBODY_V2 file this backend runs: the SwiGLU
// FFN, the attack-graph attention terms, the static pair stream, the
// attention output gate, pre-norm blocks and the edge stream. Other BT6 parts
// are refused by name rather than ignored.
void CheckBt6Format(const pblczero::Net& file) {
  const auto& nf = file.format().network_format();
  if (!nf.has_attention_body()) {
    throw Exception("NETWORK_ATTENTIONBODY_V2 file without attention_body.");
  }
  const auto& bt6 = nf.attention_body();
  const auto& w = file.weights();
  auto refuse = [](const std::string& what) {
    throw Exception(what + " is not supported by the " BACKEND_NAME
                           " backend yet.");
  };
  if (bt6.prenorm() != w.has_encoder_final_norm()) {
    throw Exception(
        "attention_body.prenorm and encoder_final_norm must be given "
        "together.");
  }
  if (bt6.kv_heads() != 0 && bt6.kv_heads() != bt6.heads()) {
    refuse("Grouped KV heads (attention_body.kv_heads)");
  }
  if (bt6.edge_update_after_size() != w.edge_stream().update_size()) {
    throw Exception(
        "attention_body.edge_update_after does not match the edge stream.");
  }
  // The attack-graph channels must be those computeAttackGraph produces:
  // the base channels, then their transposes.
  static const char* const kBaseChannels[] = {
      "attacks_stm",   "attacks_opp",   "defends_stm",   "defends_opp",
      "xray_stm",      "xray_opp",      "pinray_stm",    "pinray_opp",
      "kingring1_opp", "kingring1_own", "kingring2_opp", "kingring2_own",
      "blockescape",   "gained_stm",    "gained_opp",    "lost_stm",
      "lost_opp"};
  constexpr int kBase = sizeof(kBaseChannels) / sizeof(kBaseChannels[0]);
  static_assert(2 * kBase == kAttackGraphChannels);
  const int channels = static_cast<int>(bt6.edge_channel_size());
  if (channels == 0) return;
  if (channels != kAttackGraphChannels) {
    throw Exception("The net's attack graph has " + std::to_string(channels) +
                    " channels; this backend computes " +
                    std::to_string(kAttackGraphChannels) + ".");
  }
  for (int c = 0; c < kAttackGraphChannels; c++) {
    const std::string expected = c < kBase ? std::string(kBaseChannels[c])
                                           : kBaseChannels[c - kBase] +
                                                 std::string("_T");
    if (bt6.edge_channel(c) != expected) {
      throw Exception("Attack-graph channel " + std::to_string(c) + " is '" +
                      std::string(bt6.edge_channel(c)) + "', expected '" +
                      expected + "'.");
    }
  }
}

static size_t getMaxAttentionBodySize(const MultiHeadWeights& weights, int N) {
  const size_t embedding_op_size = weights.ip_emb_b.size();
  // The embedding FFN's hidden width can exceed the encoder's.
  const size_t embedding_dff = weights.ip_emb_ffn.dense1_b.size();

  size_t encoder_d_model = 0;
  size_t encoder_dff = 0;

  if (weights.encoder.size() > 0) {
    encoder_d_model = weights.encoder[0].mha.q_b.size();
    encoder_dff = weights.encoder[0].ffn.dense1_b.size();

    assert(encoder_d_model == weights.encoder[0].mha.k_b.size());
    assert(encoder_d_model == weights.encoder[0].mha.v_b.size());
    assert(embedding_op_size == weights.encoder[0].ffn.dense2_b.size());
  }

  const size_t encoder_heads = weights.encoder_head_count;

  size_t size =
      N * 64 *
      std::max({embedding_op_size, embedding_dff, encoder_dff,
                encoder_d_model});

  // size of matmul_qk matrix = encoder_heads_ * Batch * 64 * 64
  const size_t matmul_qk_size = encoder_heads * N * 64 * 64;
  const size_t output_size = N * (64 * 64 + 8 * 24);
  size = std::max(size, std::max(matmul_qk_size, output_size));

  size_t qkv_size = N * 64 * encoder_d_model;
  // q, k, v (and the attention output gate's input) share one allocation.
  size_t qkv_slices = 3;
  if (weights.encoder.size() > 0 &&
      !weights.encoder[0].mha.output_gate_w.empty()) {
    qkv_slices = 4;
  }
  // We store qkv in single allocation, and other intermediate tensors are
  // sometimes stored by splitting an allocation into two halves.
  size = std::max(2 * size, qkv_slices * qkv_size);
  return size;
}

template <typename DataType>
class CudaNetworkComputation : public NetworkComputation {
 public:
  CudaNetworkComputation(CudaNetwork<DataType>* network, bool wdl, bool wdl_err,
                         bool moves_left);
  ~CudaNetworkComputation();

  void AddInput(InputPlanes&& input) override {
    const auto iter_mask =
        &inputs_outputs_->input_masks_mem_[batch_size_ * kInputPlanes];
    const auto iter_val =
        &inputs_outputs_->input_val_mem_[batch_size_ * kInputPlanes];

    assert(input.size() == kInputPlanes);
    for (int i = 0; i < kInputPlanes; i++) {
      const auto& plane = input[i];
      iter_mask[i] = plane.mask;
      ToType(iter_val[i], plane.value);
    }

    batch_size_++;
  }

  void ComputeBlocking() override;

  void CaptureGraph(std::unique_lock<std::mutex>&& lock = {});

  int GetBatchSize() const override { return batch_size_; }

  float GetQVal(int sample) const override {
    if (wdl_) {
      const float* wdl =
          sizeof(inputs_outputs_->op_value_mem_[0]) == sizeof(float)
              ? (float*)inputs_outputs_->op_value_mem_
              : inputs_outputs_->wdl_cpu_softmax_.get();
      return wdl[2 * sample];
    }
    return FromType(inputs_outputs_->op_value_mem_[sample]);
  }

  float GetDVal(int sample) const override {
    if (wdl_) {
      const float* wdl =
          sizeof(inputs_outputs_->op_value_mem_[0]) == sizeof(float)
              ? (float*)inputs_outputs_->op_value_mem_
              : inputs_outputs_->wdl_cpu_softmax_.get();
      return wdl[2 * sample + 1];
    }
    return 0.0f;
  }

  float GetEVal(int sample) const override {
    if (wdl_err_) {
      return FromType(inputs_outputs_->op_value_err_mem_[sample]);
    }
    return 0.0f;
  }

  float GetPVal(int sample, int move_id) const override {
    return FromType(
        inputs_outputs_->op_policy_mem_[sample * kNumOutputPolicy + move_id]);
  }

  float GetMVal(int sample) const override {
    if (moves_left_) {
      return FromType(inputs_outputs_->op_moves_left_mem_[sample]);
    }
    return 0.0f;
  }

 private:
  // Memory holding inputs, outputs.
  std::unique_ptr<InputsOutputs<DataType>> inputs_outputs_;
  int batch_size_;
  bool wdl_;
  bool wdl_err_;
  bool moves_left_;

  CudaNetwork<DataType>* network_;
};

template <typename DataType>
class CudaNetwork : public Network {
 public:
  CudaNetwork(const WeightsFile& file, const OptionsDict& options)
      : capabilities_{file.format().network_format().input(),
                      file.format().network_format().output(),
                      file.format().network_format().moves_left()} {
    MultiHeadWeights weights(file.weights());
    gpu_id_ = options.GetOrDefault<int>("gpu", 0);
    enable_graph_capture_ = options.GetOrDefault<bool>("graph_capture", true);

    const auto nf = file.format().network_format();
    using NF = pblczero::NetworkFormat;
    conv_policy_ = nf.policy() == NF::POLICY_CONVOLUTION;
    attn_policy_ = nf.policy() == NF::POLICY_ATTENTION;
    attn_body_ =
        nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT ||
        nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT ||
        nf.network() == NF::NETWORK_ATTENTIONBODY_V2;
    if (nf.network() == NF::NETWORK_ATTENTIONBODY_V2) CheckBt6Format(file);

    max_batch_size_ = options.GetOrDefault<int>("max_batch", 1024);
    // min_batch_size_ is chosen as 4 as it is common that for sizes less than
    // 4 that there is no performance gain, but there is variance in the
    // outputs, which means that there is extra non-determinism in some
    // scenarios, including using the multiplexing backend.
    min_batch_size_ =
        options.GetOrDefault<int>("min_batch", std::min(4, max_batch_size_));
    if (max_batch_size_ < min_batch_size_)
      throw Exception("Max batch must not be less than min_batch setting.");

    showInfo();

#ifdef USE_CUTLASS
    CERR << "Compiled with CUTLASS enabled";
#endif

    int total_gpus;
    ReportCUDAErrors(cudaGetDeviceCount(&total_gpus));

    if (gpu_id_ >= total_gpus)
      throw Exception("Invalid GPU Id: " + std::to_string(gpu_id_));

    cudaDeviceProp deviceProp = {};
    ReportCUDAErrors(cudaGetDeviceProperties(&deviceProp, gpu_id_));
    showDeviceInfo(deviceProp, gpu_id_);

    l2_cache_size_ = deviceProp.l2CacheSize;
    const int kNumFilters = (int)weights.input.biases.size();
    size_t model_size = kNumFilters;
    if (!weights.encoder.empty()) {
      model_size = weights.ip_emb_b.size() - 1;
    }

    model_size = (std::bit_width(model_size) + 1) / 2;

    if (model_size > 5) {
      opt_batch_size_ = deviceProp.multiProcessorCount / (model_size - 4);
    } else {
      opt_batch_size_ = deviceProp.multiProcessorCount * (6 - model_size);
    }
    opt_batch_size_ = options.GetOrDefault("opt_batch", opt_batch_size_);

    opt_batch_size_ = std::clamp(opt_batch_size_, min_batch_size_, max_batch_size_);

    allow_cache_opt_ = options.GetOrDefault<bool>("cache_opt", false);

    // Select GPU to run on (for *the current* thread).
    ReportCUDAErrors(cudaSetDevice(gpu_id_));

    multi_stream_ = options.GetOrDefault<bool>("multi_stream", false);

    // layout used by cuda backend is nchw.
    has_tensor_cores_ = false;
    constexpr bool fp16 = std::is_same<half, DataType>::value;
#if LC0_CUDA_BF16_SUPPORTED
    constexpr bool is_bf16 = std::is_same<__nv_bfloat16, DataType>::value;
#else
    constexpr bool is_bf16 = false;
#endif

    if (is_bf16) {
      if (deviceProp.major >= 8) {
        has_tensor_cores_ = true;
      } else {
        throw Exception(
            "Your GPU doesn't support BF16 (requires Compute Capability >= 8.0)");
      }
    } else if (fp16) {
#if defined(USE_HIP)
      // hipDeviceProp_t.major/minor do not follow CUDA SM numbering, so the SM
      // checks below misfire. Every ROCm GPU lc0 targets (gfx9 CDNA and gfx10/11
      // RDNA) has native FP16 with matrix acceleration (MFMA / WMMA), so enable
      // the FP16 path and the tensor-core math unconditionally.
      has_tensor_cores_ = true;
#else
      // Check if the GPU support FP16.

      if ((deviceProp.major == 6 && deviceProp.minor != 1) ||
          (deviceProp.major == 5 && deviceProp.minor == 3)) {
        // FP16 without tensor cores supported on GP100 (SM 6.0) and Jetson
        // (SM 5.3 and 6.2). SM 6.1 GPUs also have FP16, but slower than FP32.
        ;
      } else if (deviceProp.major >= 7) {
        // Some Turing GPUs (GTX 16xx, Quadro T2000, ...) don't have tensor
        // cores, see GpuHasTensorCores().
        has_tensor_cores_ = GpuHasTensorCores(deviceProp);
      } else {
        throw Exception("Your GPU doesn't support FP16");
      }
#endif
    }

    // int8=true: the encoder blocks are evaluated in INT8 (INT8.md).
    const bool int8 = options.GetOrDefault<bool>("int8", false);
    Int8Body* int8_body = nullptr;
    Int8Bt6Body* int8_bt6 = nullptr;
    if (int8 && (!kHasInt8<DataType> || !has_tensor_cores_ || multi_stream_ ||
                 deviceProp.major * 10 + deviceProp.minor < 75)) {
      throw Exception(
          "int8=true needs the fp16 backend, built with the INT8 kernels, a "
          "GPU with tensor cores and compute capability 7.5 or higher, and "
          "multi_stream=false.");
    }
    // The kernels of an INT8 graph run side by side. With such graphs, drivers
    // older than 620 (CUDA 13.5) can crash when another process uses the GPU.
    if (int8 && !options.Exists<bool>("graph_capture")) {
      int version;
      ReportCUDAErrors(cudaDriverGetVersion(&version));
      if (version < 13050) {
        enable_graph_capture_ = false;
        CERR << "WARNING: graph capture disabled, this driver can crash with "
                "INT8. Update it to 620 or newer.";
      }
    }

    if (!multi_stream_) {
      ReportCUDAErrors(
          cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
      ReportCUDAErrors(
          cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking));
      ReportCUDAErrors(
          cudaStreamCreateWithFlags(&download_stream_, cudaStreamNonBlocking));
      ReportCUDAErrors(cudaEventCreateWithFlags(&compute_ordering_event_,
                                                cudaEventDisableTiming));
      ReportCUBLASErrors(cublasCreate(&cublas_));
      ReportCUBLASErrors(cublasSetStream(cublas_, compute_stream_));
#if !defined(USE_HIP)
      // hipBLAS has no equivalent of the math modes below.
#if CUDART_VERSION < 11010
      if (has_tensor_cores_)
        ReportCUBLASErrors(cublasSetMathMode(
            cublas_,
            CUBLAS_TENSOR_OP_MATH));  // Deprecated on CUDA 11.0 and later
#endif
      // By default cuBLAS uses tensor core math for fp16 GEMMs even on TU11x
      // GPUs that don't have tensor cores, which is very slow. This is still
      // the case with CUDA 13 (hgemm ~12x slower on a Quadro T2000), so
      // explicitly set PEDANTIC_MATH for them.
      if (fp16 && !has_tensor_cores_)
        ReportCUBLASErrors(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
#endif
    }

    const int kNumInputPlanes = kInputPlanes;
    numBlocks_ = (int)weights.residual.size();
    numFilters_ = kNumFilters;

    num_encoder_blocks_ = (int)weights.encoder.size();
    if (attn_body_) {
      assert(weights.ip_emb_b.size() > 0);
    }

    // Warn if the memory required for storing transformed weights is
    // going to exceed 40% of total video memory, force custom_winograd off
    // if it's going to exceed 50% of memory.
    size_t residual_single_layer_weight_size =
        3 * 3 * kNumFilters * kNumFilters * sizeof(DataType);
    size_t residual_weight_size =
        residual_single_layer_weight_size * numBlocks_ * 2;
    size_t transformed_residual_weight_size = residual_weight_size * 4;

    if (transformed_residual_weight_size > 0.4 * deviceProp.totalGlobalMem) {
      CERR << "WARNING: Low GPU video memory. You may run into OOM errors. Try "
              "using a smaller network.";
    }

    // Disable res block fusing for fp32 for now (not worth it)
    // TODO: make it work for filters not a multiple of 32.
    // Note that when used with SE, the optimization
    // works only when filter count is <= 384 (pre-Ampere), or less than 512
    // (Ampere)
    // It turns dynamically off based on filter count (see
    // ResidualBlock<DataType>::Eval)
    if (kNumFilters % 32 == 0 && std::is_same<half, DataType>::value) {
      use_res_block_winograd_fuse_opt_ = true;
    } else {
      use_res_block_winograd_fuse_opt_ = false;
    }
    // Override if set in backend-opts.
    if (options.Exists<bool>("res_block_fusing")) {
      use_res_block_winograd_fuse_opt_ = options.Get<bool>("res_block_fusing");
    }

    bool use_fused_mha = false;
#if !defined(USE_HIP)
    // The fused-MHA kernel is CUTLASS-only (USE_CUTLASS), which does not build on
    // ROCm; HIP always takes the cuBLAS attention fallback, so keep this false.
    if (deviceProp.major >= 8 && (fp16 || is_bf16)) {
      use_fused_mha = options.GetOrDefault<bool>(
          "fused_mha",
          is_bf16 || file.format().network_format().ffn_activation() !=
                      pblczero::NetworkFormat::ACTIVATION_RELU_2);
    }
#endif

    const bool use_gemm_ex = deviceProp.major >= 5;

    // 0. Check for SE.
    has_se_ = false;
    if (numBlocks_ && weights.residual[0].has_se) {
      has_se_ = true;
    }

    // Have some minumum as we also use this for transforming weights.
    size_t max_weight_size = 128 * 1024 * 1024;

    // parts from scratch allocation are suballocated to hold various weights
    // and biases when transforming winograd weights (one layer at a time), 128
    // MB is way more than that what we need but make sure it's at least 3x of
    // single layer's weight size to be safe.
    if (max_weight_size < 3 * residual_single_layer_weight_size)
      max_weight_size = 3 * residual_single_layer_weight_size;

    scratch_size_ = max_weight_size;

    // Need additional space for transformed input/outputs which are 36/16
    // times size (4x4 block transformed into 6x6).
    if (numBlocks_ > 0) {
      const size_t transformed_tensor_size =
          (size_t)(max_batch_size_ * kNumFilters * 64 * (36.0 / 16.0) *
                   sizeof(DataType));
      scratch_size_ = std::max(scratch_size_, 2 * transformed_tensor_size);
    }

    std::string policy_head =
        options.GetOrDefault<std::string>("policy_head", "vanilla");
    // Check that selected policy head exists.
    if (!weights.policy_heads.contains(policy_head)) {
      throw Exception(MissingHeadMessage("policy", policy_head,
                                         weights.unsupported_policy_heads,
                                         "child-Q bins or depth attention"));
    }
    std::string value_head =
        options.GetOrDefault<std::string>("value_head", "winner");
    // Check that selected value head exists.
    if (!weights.value_heads.contains(value_head)) {
      throw Exception(MissingHeadMessage("value", value_head,
                                         weights.unsupported_value_heads,
                                         "depth attention"));
    }
    const size_t pair_d_e = weights.pair_t_off.size() / 225;
    if (!weights.policy_heads.at(policy_head).pair_u.empty() &&
        weights.policy_heads.at(policy_head).pair_u.size() != pair_d_e) {
      throw Exception("The policy head's pair_u does not match the net's "
                      "pair stream.");
    }

    // Pooling the policy heads here rather than anywhere downstream. Geometric
    // pooling is a sum of logits, and the logits are exactly what this backend
    // hands over, so the whole blend fits in the gap before the output is
    // copied out -- and what leaves the backend is one policy vector,
    // indistinguishable from an unblended one to everything downstream, which
    // is why nothing outside this file has to know about it.
    // The backend-opts lexer sorts `1` into the integer dictionary and `0.55`
    // into the float one, so reading a weight as a float only would silently
    // ignore any whole-number value. Both dictionaries are read and the float
    // wins, which is also the precedence the UCI option needs: it is written
    // as a float on top of whatever the backend options said. Reading both
    // also leaves the key marked as read either way, and an unread key is a
    // hard error.
    auto blend_weight = [&options](const char* key) {
      float weight = 0.0f;
      if (options.Exists<int>(key)) weight = options.Get<int>(key);
      if (options.Exists<float>(key)) weight = options.Get<float>(key);
      return weight;
    };
    // Any head of the net other than the selected one joins the blend with
    // policy_blend_<name>=weight; the selected head takes what is left. The
    // heads are taken in name order, which fixes the order of the sum.
    const std::string kBlendPrefix = "policy_blend_";
    if (options.Exists<int>(kBlendPrefix + policy_head) ||
        options.Exists<float>(kBlendPrefix + policy_head)) {
      throw Exception("The selected policy head '" + policy_head +
                      "' takes the rest of the blend (1 - the other weights); "
                      "drop " + kBlendPrefix + policy_head + ".");
    }
    std::vector<std::string> head_names;
    for (const auto& entry : weights.policy_heads) {
      head_names.push_back(entry.first);
    }
    std::sort(head_names.begin(), head_names.end());
    for (const auto& name : head_names) {
      if (name == policy_head) continue;
      const float weight = blend_weight((kBlendPrefix + name).c_str());
      if (weight < 0.0f || weight > 1.0f) {
        throw Exception("The policy blend weight for the '" + name +
                        "' head must be between 0 and 1.");
      }
      // A head stays in the blend however small its weight is, so that moving
      // the weight cannot move the cost of a search.
      if (weight > 0.0f) {
        extra_policy_heads_.emplace_back();
        extra_policy_heads_.back().name = name;
        extra_policy_heads_.back().weight = weight;
      }
    }
    blend_active_ = !extra_policy_heads_.empty();
    if (blend_active_) {
      if (!attn_policy_ || !attn_body_) {
        throw Exception(
            "The policy blend needs an attention policy network with an "
            "attention body (multihead format).");
      }
      if (extra_policy_heads_.size() >
          static_cast<size_t>(PolicyBlendHeads<DataType>::kMax)) {
        throw Exception("The policy blend takes at most " +
                        std::to_string(PolicyBlendHeads<DataType>::kMax) +
                        " heads besides the selected one.");
      }
      // Weights past the simplex would scale every logit by the same factor,
      // which is a temperature rather than a blend. Renormalize onto itself.
      float w_sum = 0.0f;
      for (const auto& extra : extra_policy_heads_) w_sum += extra.weight;
      if (w_sum > 1.0f) {
        for (auto& extra : extra_policy_heads_) extra.weight /= w_sum;
      }
      float w_main = 1.0f;
      for (const auto& extra : extra_policy_heads_) w_main -= extra.weight;
      blend_w_main_ = std::max(0.0f, w_main);
      for (const auto& extra : extra_policy_heads_) {
        const auto& pair_u = weights.policy_heads.at(extra.name).pair_u;
        if (!pair_u.empty() && pair_u.size() != pair_d_e) {
          throw Exception("The policy head '" + extra.name +
                          "''s pair_u does not match the net's pair stream.");
        }
      }
    }
    std::string error_head =
        options.GetOrDefault<std::string>("error_head", "st");

    // Attention policy head or body may need more memory
    size_t attentionPolicySize =
        getMaxAttentionHeadSize(weights.policy_heads.at(policy_head),
                                max_batch_size_) *
        sizeof(DataType);
    // The extra policy heads run over the same scratch allocation, so it has
    // to fit the largest of them too.
    for (const auto& extra : extra_policy_heads_) {
      attentionPolicySize = std::max(
          attentionPolicySize,
          getMaxAttentionHeadSize(weights.policy_heads.at(extra.name),
                                  max_batch_size_) *
              sizeof(DataType));
    }

    const size_t attentionBodySize =
        getMaxAttentionBodySize(weights, max_batch_size_) * sizeof(DataType);
    scratch_size_ = std::max(scratch_size_,
                             std::max(attentionPolicySize, attentionBodySize));

    // The attack-graph state lives after the scratch area (layers.h).
    attack_graph_bytes_ =
        UsesAttackGraph(weights)
            ? AttackGraphState<DataType>::Bytes(max_batch_size_, pair_d_e)
            : 0;
    // Pre-norm blocks: the float residual stream after that; the edge
    // stream's state after that (layers.h).
    if (nf.network() == NF::NETWORK_ATTENTIONBODY_V2 &&
        nf.attention_body().prenorm()) {
      prenorm_residual_bytes_ =
          PrenormResidual::Bytes(max_batch_size_, weights.ip_emb_b.size());
    }
    const int edge_d_e = weights.edge_t_off.size() / 225;
    if (edge_d_e > 0) {
      size_t site_scratch = 0;
      for (const auto& u : weights.edge_updates) {
        site_scratch = std::max(site_scratch, edgeStreamUpdateScratchBytes(
                                                  max_batch_size_, edge_d_e,
                                                  u.tri_eg_b.size() / 4));
      }
      edge_state_bytes_ =
          EdgeStreamState::Bytes(max_batch_size_, edge_d_e, site_scratch);
    }
    ReportCUDAErrors(cudaMalloc(
        &scratch_mem_, scratch_size_ + attack_graph_bytes_ +
                           prenorm_residual_bytes_ + edge_state_bytes_));

    const bool mish_net = file.format().network_format().default_activation() ==
                          pblczero::NetworkFormat::DEFAULT_ACTIVATION_MISH;

    ActivationFunction act = mish_net ? ACTIVATION_MISH : ACTIVATION_RELU;

    // 2. Build the network, and copy the weights to GPU memory.

    // Input conv only used if there are residual blocks in the network
    if (numBlocks_ > 0) {
#if LC0_CUDA_BF16_SUPPORTED
      if constexpr (std::is_same<__nv_bfloat16, DataType>::value) {
        throw Exception(
            "CNN residual networks are not supported on cuda-bf16 backend. "
            "Please use cuda-fp16.");
      } else
#endif
      {
        // Input.
        {
          auto inputConv = std::make_unique<FusedWinogradConvSELayer<DataType>>(
              nullptr, kNumFilters, 8, 8, kNumInputPlanes, act, true, false,
              false, 0, use_gemm_ex, use_res_block_winograd_fuse_opt_);
          inputConv->LoadWeights(&weights.input.weights[0],
                                 &weights.input.biases[0], scratch_mem_);
          network_.emplace_back(std::move(inputConv));
        }

      // Residual block.
      for (int block = 0; block < numBlocks_; block++) {
        bool has_se = weights.residual[block].has_se;
        int se_k = (int)weights.residual[block].se.b1.size();

        if (use_res_block_winograd_fuse_opt_) {
          auto layer = std::make_unique<ResidualBlock<DataType>>(
              getLastLayer(), kNumFilters, has_se, se_k, use_gemm_ex,
              block == 0, block == (numBlocks_ - 1), act,
              deviceProp.sharedMemPerBlockOptin);
          layer->LoadWeights0(&weights.residual[block].conv1.weights[0],
                              &weights.residual[block].conv1.biases[0],
                              scratch_mem_);
          layer->LoadWeights1(&weights.residual[block].conv2.weights[0],
                              &weights.residual[block].conv2.biases[0],
                              scratch_mem_);
          if (has_se)
            layer->LoadSEWeights(&weights.residual[block].se.w1[0],
                                 &weights.residual[block].se.b1[0],
                                 &weights.residual[block].se.w2[0],
                                 &weights.residual[block].se.b2[0],
                                 scratch_mem_);
          network_.emplace_back(std::move(layer));
        } else {
          auto conv1 = std::make_unique<FusedWinogradConvSELayer<DataType>>(
              getLastLayer(), kNumFilters, 8, 8, kNumFilters, act, true, false,
              false, 0, use_gemm_ex);
          conv1->LoadWeights(&weights.residual[block].conv1.weights[0],
                             &weights.residual[block].conv1.biases[0],
                             scratch_mem_);
          network_.emplace_back(std::move(conv1));

          auto conv2 = std::make_unique<FusedWinogradConvSELayer<DataType>>(
              getLastLayer(), kNumFilters, 8, 8, kNumFilters, act, true, true,
              has_se, se_k, use_gemm_ex);
          conv2->LoadWeights(&weights.residual[block].conv2.weights[0],
                             &weights.residual[block].conv2.biases[0],
                             scratch_mem_);
          if (has_se)
            conv2->LoadSEWeights(&weights.residual[block].se.w1[0],
                                 &weights.residual[block].se.b1[0],
                                 &weights.residual[block].se.w2[0],
                                 &weights.residual[block].se.b2[0],
                                 scratch_mem_);
          network_.emplace_back(std::move(conv2));
        }
      }
      resi_last_ = getLastLayer();
      }
    }

    if (attn_body_) {
      Activations activations;
      const auto smolgen_activation =
          file.format().network_format().smolgen_activation();
      activations.smolgen_activation =
          smolgen_activation == pblczero::NetworkFormat::ACTIVATION_DEFAULT
              ? act
              : static_cast<ActivationFunction>(smolgen_activation);
      const auto ffn_activation =
          file.format().network_format().ffn_activation();
      activations.ffn_activation =
          ffn_activation == pblczero::NetworkFormat::ACTIVATION_DEFAULT
              ? act
              : static_cast<ActivationFunction>(ffn_activation);
      activations.default_activation = act;

      AttentionBodyConstants constants;
      if (nf.network() == NF::NETWORK_ATTENTIONBODY_V2) {
        const auto& bt6 = nf.attention_body();
        constants.encoder_alpha =
            bt6.has_residual_alpha() ? bt6.residual_alpha() : 1.0f;
        constants.embedding_ffn_alpha = bt6.embedding_ffn_alpha();
        constants.epsilon = bt6.norm_epsilon();
        constants.input_gate_relu = true;
        constants.output_gate_scale =
            bt6.has_output_gate_scale() ? bt6.output_gate_scale() : 1.0f;
        constants.prenorm = bt6.prenorm();
        constants.edge_update_after.assign(bt6.edge_update_after().begin(),
                                           bt6.edge_update_after().end());
        constants.triplet_path = bt6.triplet_path();
        constants.edge_gate_scale =
            bt6.has_edge_gate_scale() ? bt6.edge_gate_scale() : 1.0f;
      }

      auto attention_body = std::make_unique<AttentionBody<DataType>>(
          weights, scratch_mem_, activations, numBlocks_,
          numBlocks_ > 0 ? kNumFilters : kInputPlanes, max_batch_size_,
          static_cast<InputEmbedding>(
              file.format().network_format().input_embedding()) ==
              InputEmbedding::INPUT_EMBEDDING_PE_DENSE,
          use_gemm_ex, use_fused_mha, int8, constants);
      int8_body = attention_body->int8();
      int8_bt6 = attention_body->int8_bt6();
      network_.emplace_back(std::move(attention_body));

      encoder_last_ = getLastLayer();
    }

    // Policy head.
    {
      MultiHeadWeights::PolicyHead& head = weights.policy_heads.at(policy_head);
      if (attn_policy_) {
        auto AttentionPolicy = std::make_unique<AttentionPolicyHead<DataType>>(
            getLastLayer(), head, scratch_mem_, attn_body_, act,
            max_batch_size_, use_gemm_ex);
        network_.emplace_back(std::move(AttentionPolicy));

        auto policymap = std::make_unique<PolicyMapLayer<DataType>>(
            getLastLayer(), kNumOutputPolicy, 1, 1, 64 * 64 + 8 * 24, true);
        policymap->LoadWeights(kAttnPolicyMap, scratch_mem_);
        network_.emplace_back(std::move(policymap));

      } else {
#if LC0_CUDA_BF16_SUPPORTED
        if constexpr (std::is_same<__nv_bfloat16, DataType>::value) {
          throw Exception(
              "Non-attention policy heads are not supported on cuda-bf16 backend. "
              "Please use cuda-fp16.");
        } else
#endif
        {
          if (conv_policy_) {
            assert(!attn_body_);  // not supported with attention body
            auto conv1 = std::make_unique<FusedWinogradConvSELayer<DataType>>(
                resi_last_, kNumFilters, 8, 8, kNumFilters, act, true, false,
                false, 0, use_gemm_ex);
            conv1->LoadWeights(&head.policy1.weights[0], &head.policy1.biases[0],
                               scratch_mem_);
            network_.emplace_back(std::move(conv1));

            auto pol_channels = head.policy.biases.size();

            // No relu
            auto conv2 = std::make_unique<FusedWinogradConvSELayer<DataType>>(
                getLastLayer(), pol_channels, 8, 8, kNumFilters, ACTIVATION_NONE,
                true, false, false, 0, use_gemm_ex);
            conv2->LoadWeights(&head.policy.weights[0], &head.policy.biases[0],
                               scratch_mem_);
            network_.emplace_back(std::move(conv2));

            auto policymap = std::make_unique<PolicyMapLayer<DataType>>(
                getLastLayer(), kNumOutputPolicy, 1, 1, 73 * 8 * 8, false);
            policymap->LoadWeights(kConvPolicyMap, scratch_mem_);

            network_.emplace_back(std::move(policymap));
          } else {
            assert(!attn_body_);  // not supported with attention body
            auto convPol = std::make_unique<Conv1Layer<DataType>>(
                resi_last_, head.policy.biases.size(), 8, 8, kNumFilters, act,
                true, use_gemm_ex);
            convPol->LoadWeights(&head.policy.weights[0], &head.policy.biases[0],
                                 scratch_mem_);
            network_.emplace_back(std::move(convPol));

            auto FCPol = std::make_unique<FCLayer<DataType>>(
                getLastLayer(), head.ip_pol_b.size(), 1, 1, true,
                ACTIVATION_NONE);
            FCPol->LoadWeights(&head.ip_pol_w[0], &head.ip_pol_b[0],
                               scratch_mem_);
            network_.emplace_back(std::move(FCPol));
          }
        }
      }
    }

    // Extra policy heads, for the blend below. They read the same attention
    // body output as the selected head, so they are kept out of network_
    // (which forwardEval walks in order) and evaluated separately, after it.
    if (attn_policy_ && attn_body_) {
      // Reusing the selected head's policy embedding is what makes an extra
      // head cheap. Turned off, every extra head recomputes its own
      // Exposed so the two can be compared, and as a way out if a
      // future net trips the detection below.
      const bool allow_shared_embedding =
          options.GetOrDefault<bool>("shared_policy_embedding", true);
      const MultiHeadWeights::PolicyHead& main_head =
          weights.policy_heads.at(policy_head);
      for (auto& extra : extra_policy_heads_) {
        const MultiHeadWeights::PolicyHead& head =
            weights.policy_heads.at(extra.name);
        // Multihead nets keep a single policy embedding for all heads: the
        // weights loader binds every head's ip_pol_w to the same vector unless
        // the head carries its own. When it is shared, the extra head can pick
        // up the embedding the selected head already computed and pay only for
        // its own query/key projections.
        extra.shares_embedding =
            allow_shared_embedding && &head.ip_pol_w == &main_head.ip_pol_w &&
            &head.ip_pol_b == &main_head.ip_pol_b && head.pol_encoder.empty() &&
            main_head.pol_encoder.empty();
        extra.head = std::make_unique<AttentionPolicyHead<DataType>>(
            encoder_last_, head, scratch_mem_, attn_body_, act, max_batch_size_,
            use_gemm_ex, extra.shares_embedding);
        auto policymap = std::make_unique<PolicyMapLayer<DataType>>(
            extra.head.get(), kNumOutputPolicy, 1, 1, 64 * 64 + 8 * 24, true);
        policymap->LoadWeights(kAttnPolicyMap, scratch_mem_);
        extra.map = std::move(policymap);
      }
      extra_head_offset_pointers_.assign(extra_policy_heads_.size(), nullptr);
    }

    if (blend_active_) {
      std::string pooled = policy_head + "=" + std::to_string(blend_w_main_);
      for (const auto& extra : extra_policy_heads_) {
        pooled += " " + extra.name + "=" + std::to_string(extra.weight);
      }
      CERR << "GPU policy blend: " << pooled
           << " (geometric/logit-space, pre-softmax); extra policy heads are "
              "consumed internally.";
    }

    // Value heads.
    {
      const MultiHeadWeights::ValueHead& head =
          weights.value_heads.at(value_head);
      wdl_ = file.format().network_format().value() ==
             pblczero::NetworkFormat::VALUE_WDL;
      BaseLayer<DataType>* lastlayer = attn_body_ ? encoder_last_ : resi_last_;
      auto value_main = std::make_unique<ValueHead<DataType>>(
          lastlayer, head, scratch_mem_, attn_body_, wdl_, false, act,
          max_batch_size_, use_gemm_ex);
      network_.emplace_back(std::move(value_main));

      if (weights.value_heads.contains(error_head)) {
        const MultiHeadWeights::ValueHead& err_head =
            weights.value_heads.at(error_head);
        wdl_err_ = !err_head.ip_val_err_b.empty();
        capabilities_.has_err = wdl_err_;
        if (wdl_err_) {
          auto value_err = std::make_unique<ValueHead<DataType>>(
              lastlayer, err_head, scratch_mem_, attn_body_, wdl_, true, act,
              max_batch_size_, use_gemm_ex);
          network_.emplace_back(std::move(value_err));
        }
      }
    }

    // Moves left head
    moves_left_ = (file.format().network_format().moves_left() ==
                   pblczero::NetworkFormat::MOVES_LEFT_V1) &&
                  options.GetOrDefault<bool>("mlh", true);
    if (moves_left_) {
      if (attn_body_) {
        auto embedded_mov = std::make_unique<EmbeddingLayer<DataType>>(
            encoder_last_, weights.ip_mov_w, weights.ip_mov_b, scratch_mem_,
            act);
        network_.emplace_back(std::move(embedded_mov));
      } else {
        auto convMov = std::make_unique<Conv1Layer<DataType>>(
            resi_last_, weights.moves_left.biases.size(), 8, 8, kNumFilters,
            act, true, use_gemm_ex);
        convMov->LoadWeights(&weights.moves_left.weights[0],
                             &weights.moves_left.biases[0], scratch_mem_);
        network_.emplace_back(std::move(convMov));
      }
      auto FCMov1 = std::make_unique<FCLayer<DataType>>(
          getLastLayer(), weights.ip1_mov_b.size(), 1, 1, true, act);
      FCMov1->LoadWeights(&weights.ip1_mov_w[0], &weights.ip1_mov_b[0],
                          scratch_mem_);
      network_.emplace_back(std::move(FCMov1));

      auto FCMov2 = std::make_unique<FCLayer<DataType>>(getLastLayer(), 1, 1, 1,
                                                        true, ACTIVATION_RELU);
      FCMov2->LoadWeights(&weights.ip2_mov_w[0], &weights.ip2_mov_b[0],
                          scratch_mem_);
      network_.emplace_back(std::move(FCMov2));
    }

    // 3. Allocate GPU memory for running the network:
    //    - three buffers of max size are enough (one to hold input, second to
    //      hold output and third to hold skip connection's input).

    // size of input to the network
    size_t maxSize = max_batch_size_ * kNumInputPlanes * 64 * sizeof(DataType);

    // take max size of all layers
    for (auto& layer : network_) {
      maxSize = std::max(maxSize, layer->GetOutputSize(max_batch_size_));
    }
    for (const auto& extra : extra_policy_heads_) {
      maxSize = std::max(maxSize, extra.head->GetOutputSize(max_batch_size_));
      maxSize = std::max(maxSize, extra.map->GetOutputSize(max_batch_size_));
    }

    if ((attn_policy_ || use_res_block_winograd_fuse_opt_ || attn_body_) &&
        (scratch_size_ > maxSize)) {
      maxSize = scratch_size_;
    }

    if (!multi_stream_) {
      for (auto& mem : tensor_mem_) {
        ReportCUDAErrors(cudaMalloc(&mem, maxSize));
        ReportCUDAErrors(cudaMemset(mem, 0, maxSize));
      }
    }

    tensor_mem_size_ = multi_stream_ ? maxSize : 0;

    // Make sure that weight upload has stopped using scratch memory before
    // compute may use it.
    ReportCUDAErrors(cudaDeviceSynchronize());

    if constexpr (kHasInt8<DataType>) {
      if (int8) {
        if (int8_bt6 != nullptr) {
          CalibrateInt8(int8_bt6, file, weights);
        } else {
          CalibrateInt8(int8_body, file, weights);
        }
      }
    }

    if (!options.GetOrDefault("capture_graphs_onload", true)) {
      return;
    }

    // pre-allocate cuda graphs for search threads
    auto allocateCudaGraphs = [&] {
      ReportCUDAErrors(cudaSetDevice(gpu_id_));
      CudaNetworkComputation<DataType> comp(this, wdl_, wdl_err_, moves_left_);
      comp.AddInput(InputPlanes{(size_t)kNumInputPlanes});
      // Make sure cublas is initialized in this thread.
      comp.ComputeBlocking();
      for (int i = 1; i < GetMiniBatchSize(); i++) {
        comp.AddInput(InputPlanes{(size_t)kNumInputPlanes});
        auto lock = LockEval();
        comp.CaptureGraph(std::move(lock));
      }
    };
    std::thread t2(allocateCudaGraphs);
    allocateCudaGraphs();
    t2.join();
  }

  std::unique_lock<std::mutex> LockEval() {
    if (multi_stream_) {
      return {};
    } else {
      return std::unique_lock<std::mutex>{lock_};
    }
  }

  bool GetGraphCaptureEnabled() const { return enable_graph_capture_; }

  // Evaluates positions from random play, on which the INT8 layers measure the
  // mean of their inputs.
  template <class Body>
  void CalibrateInt8(Body* body, const WeightsFile& file,
                     const MultiHeadWeights& weights) {
    if (body == nullptr) {
      throw Exception("int8=true needs a network with an attention body.");
    }
    const bool capture = enable_graph_capture_;
    enable_graph_capture_ = false;
    const int batch = std::min(max_batch_size_, 64);
    auto planes = Int8CalibrationPositions(
        file.format().network_format().input(), 4 * batch);
    for (int first = 0; first < 4 * batch; first += batch) {
      CudaNetworkComputation<DataType> computation(this, wdl_, wdl_err_,
                                                   moves_left_);
      for (int i = first; i < first + batch; ++i) {
        computation.AddInput(std::move(planes[i]));
      }
      computation.ComputeBlocking();
    }
    body->FinishCalibration(weights);
    enable_graph_capture_ = capture;
  }

  CudaGraphCapture<DataType> BeginCapture(InputsOutputs<DataType>& io) {
    if (!multi_stream_) {
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
      return {io, upload_stream_, download_stream_};
#else
      return {io, compute_stream_, download_stream_};
#endif
    } else {
      return {io, io.upload_stream_, io.download_stream_};
    }
  }

  void UploadInputs(InputsOutputs<DataType>* io, int batchSize) {
    // Multu-stream can capture uploads without external events.
    if (multi_stream_) return;
    ReportCUDAErrors(
        cudaMemcpyAsync(io->input_masks_mem_gpu_, io->input_masks_mem_,
                        batchSize * kInputPlanes * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, upload_stream_));
    ReportCUDAErrors(cudaMemcpyAsync(
        io->input_val_mem_gpu_, io->input_val_mem_,
        batchSize * kInputPlanes * sizeof(io->input_val_mem_[0]),
        cudaMemcpyHostToDevice, upload_stream_));
    ReportCUDAErrors(cudaEventRecord(io->upload_done_event_, upload_stream_));
    ReportCUDAErrors(
        cudaStreamWaitEvent(compute_stream_, io->upload_done_event_, 0));
  }

  void GraphLaunch(InputsOutputs<DataType>* io, int batchSize) {
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
    io->cuda_graphs_[batchSize - 1].Launch(io->exec_stream_);
#else
    if (!multi_stream_) {
      UploadInputs(io, batchSize);

      io->cuda_graphs_[batchSize - 1].Launch(compute_stream_);
      ReportCUDAErrors(
          cudaEventRecord(io->download_done_event_, compute_stream_));
    } else {
      io->cuda_graphs_[batchSize - 1].Launch(io->exec_stream_);
      ReportCUDAErrors(
          cudaEventRecord(io->download_done_event_, io->exec_stream_));
    }
#endif
  }

  void forwardEval(InputsOutputs<DataType>* io, int batchSize,
                   [[maybe_unused]] bool capture = false) {
    // It is safe to evaluate larger than the batchSize
    // as all buffers are designed to handle max_batch_size
    // and the extra invalid results are never read.
    if (batchSize < min_batch_size_) batchSize = min_batch_size_;

#ifdef DEBUG_RAW_NPS
    auto t_start = std::chrono::high_resolution_clock::now();
#endif

    // Expand packed planes to full planes.
    uint64_t* ipDataMasks = io->input_masks_mem_gpu_;
    auto* ipDataValues = io->input_val_mem_gpu_;

    DataType* tensor_mem[3];
    void* scratch_mem;
    DataType*** offset_pointers;
    DataType*** head_offset_pointers;
    void*** extra_head_offset_pointers;
    cudaStream_t compute_stream, upload_stream, download_stream;
    cublasHandle_t cublas;
    if (multi_stream_) {
      // We use tensor and scratch memory from InputOutputs (so that multiple
      // requests can run in parallel)
      for (int i = 0; i < 3; i++) tensor_mem[i] = (DataType*)io->tensor_mem_[i];
      scratch_mem = io->scratch_mem_;
      offset_pointers = (DataType***)&io->offset_pointers_;
      head_offset_pointers = (DataType***)&io->head_offset_pointers_;
      extra_head_offset_pointers = io->extra_head_offset_pointers_.data();
      compute_stream = io->compute_stream_;
      upload_stream = io->upload_stream_;
      download_stream = io->download_stream_;
      cublas = io->cublas_;
    } else {
      for (int i = 0; i < 3; i++) tensor_mem[i] = tensor_mem_[i];
      scratch_mem = scratch_mem_;
      offset_pointers = (DataType***)&offset_pointers_;
      head_offset_pointers = (DataType***)&head_offset_pointers_;
      extra_head_offset_pointers = extra_head_offset_pointers_.data();
      compute_stream = compute_stream_;
      upload_stream = upload_stream_;
      download_stream = download_stream_;
      cublas = cublas_;
    }

    if (multi_stream_ || CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS) {
      ReportCUDAErrors(
          cudaMemcpyAsync(io->input_masks_mem_gpu_, io->input_masks_mem_,
                          batchSize * kInputPlanes * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, upload_stream));
      ReportCUDAErrors(cudaMemcpyAsync(
          io->input_val_mem_gpu_, io->input_val_mem_,
          batchSize * kInputPlanes * sizeof(io->input_val_mem_[0]),
          cudaMemcpyHostToDevice, upload_stream));
      ReportCUDAErrors(cudaEventRecord(io->upload_done_event_, upload_stream));
      ReportCUDAErrors(
          cudaStreamWaitEvent(compute_stream, io->upload_done_event_, 0));
    }

    if (!multi_stream_) {
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
      ReportCUDAErrors(
          cudaStreamWaitEvent(compute_stream, compute_ordering_event_,
                              capture ? cudaEventWaitExternal : 0));
#endif
    }

    expandPlanes_NCHW(tensor_mem[0], ipDataMasks, ipDataValues,
                      batchSize * kInputPlanes, compute_stream);

    auto* opPol = io->op_policy_mem_gpu_;
    auto* opVal = io->op_value_mem_gpu_;
    auto* opValErr = io->op_value_err_mem_gpu_;
    auto* opMov = io->op_moves_left_mem_gpu_;

    // Figure out if the memory requirment for running the res block would fit
    // in the L2 cache.
    bool enableCacheOpt = false;
    DataType* skip_connection =
        use_res_block_winograd_fuse_opt_ ? tensor_mem[1] : tensor_mem[2];

#if CUDART_VERSION >= 11000
    const int pre_transform_tensor_size =
        batchSize * numFilters_ * 8 * 8 * sizeof(DataType);
    const int transformed_tensor_size = pre_transform_tensor_size * 36 / 16;
    const int res_block_mem =
        transformed_tensor_size * 2 + pre_transform_tensor_size;

    cudaStreamAttrValue stream_attribute = {};
    stream_attribute.accessPolicyWindow.base_ptr = tensor_mem[2];
    stream_attribute.accessPolicyWindow.num_bytes = res_block_mem;
    stream_attribute.accessPolicyWindow.hitRatio = 1.0f;
    stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

    if (allow_cache_opt_ && use_res_block_winograd_fuse_opt_ &&
        (static_cast<size_t>(res_block_mem) <= scratch_size_) &&
        (res_block_mem <= l2_cache_size_)) {
      // we can use a single alloc to hold all the required tensors, and enable
      // persistent L2 caching on it
      ReportCUDAErrors(cudaStreamSetAttribute(
          compute_stream, cudaStreamAttributeAccessPolicyWindow,
          &stream_attribute));

      enableCacheOpt = true;
      skip_connection =
          tensor_mem[2] + 2 * transformed_tensor_size / sizeof(DataType);
    }
#endif

    int l = 0;

    DataType* flow = tensor_mem[0];
    DataType* spare1 = tensor_mem[1];
    DataType* spare2 = tensor_mem[2];

    if (numBlocks_ > 0) {
      // Input.
      network_[l++]->Eval(batchSize, skip_connection, tensor_mem[0], nullptr,
                          scratch_mem, scratch_size_, nullptr, cublas,
                          compute_stream);  // input conv

      // Residual block.
      for (int block = 0; block < numBlocks_; block++) {
        if (use_res_block_winograd_fuse_opt_) {
          network_[l++]->Eval(batchSize, tensor_mem[2], skip_connection,
                              nullptr, enableCacheOpt ? nullptr : scratch_mem,
                              scratch_size_, nullptr, cublas,
                              compute_stream);  // block
        } else {
          network_[l++]->Eval(batchSize, tensor_mem[0], tensor_mem[2], nullptr,
                              scratch_mem, scratch_size_, nullptr, cublas,
                              compute_stream);  // conv1

          network_[l++]->Eval(batchSize, tensor_mem[2], tensor_mem[0],
                              tensor_mem[2], scratch_mem, scratch_size_,
                              nullptr, cublas, compute_stream);  // conv2
        }
      }

      flow = tensor_mem[2];
      spare1 = tensor_mem[0];
      spare2 = tensor_mem[1];
    }

    if (attn_body_) {
      network_[l++]->Eval(
          batchSize, tensor_mem[1],
          (numBlocks_ > 0) ? tensor_mem[2] : tensor_mem[0],
          (numBlocks_ > 0) ? tensor_mem[0] : tensor_mem[2], scratch_mem,
          scratch_size_, nullptr, cublas, compute_stream,
          offset_pointers);  // Entire attention body of the network

      flow = tensor_mem[1];
      spare1 = tensor_mem[0];
      spare2 = tensor_mem[2];
    }

#if CUDART_VERSION >= 11000
    if (enableCacheOpt) {
      // reset the cache settings
      stream_attribute.accessPolicyWindow.num_bytes = 0;
      cudaStreamSetAttribute(compute_stream,
                             cudaStreamAttributeAccessPolicyWindow,
                             &stream_attribute);
      cudaCtxResetPersistingL2Cache();
    }
#endif

    // Policy head.
    if (attn_policy_) {
      network_[l++]->Eval(
          batchSize, spare1, flow, spare2, scratch_mem, scratch_size_, nullptr,
          cublas, compute_stream,
          head_offset_pointers);  // Entire Attention policy head except for the
                                  // policy map
      network_[l++]->Eval(
          batchSize, (DataType*)opPol, spare1, nullptr, scratch_mem,
          scratch_size_, nullptr, cublas,
          compute_stream);  // policy map layer  // POLICY output

      if (blend_active_) {
        // The pooled heads run over the same body output. spare1 and spare2 are
        // free again now that the policy map has consumed them, and `flow` is
        // untouched by the attention policy head, so each extra head is just
        // its own query/key projections plus a policy map.
        //
        // extra_policy_heads_ holds exactly the heads with weight, so every
        // head evaluated is pooled and every buffer pooled was written.
        // spare2 still holds the policy embedding the selected head computed.
        // A head that has to recompute its own embedding overwrites it, so the
        // heads that reuse it go first.
        for (int pass = 0; pass < 2; pass++) {
          const bool shared_pass = pass == 0;
          for (size_t i = 0; i < extra_policy_heads_.size(); i++) {
            const auto& extra = extra_policy_heads_[i];
            if (extra.shares_embedding != shared_pass) continue;
            extra.head->Eval(batchSize, spare1, flow, spare2, scratch_mem,
                             scratch_size_, nullptr, cublas, compute_stream,
                             (DataType***)&extra_head_offset_pointers[i]);
            extra.map->Eval(
                batchSize, (DataType*)io->op_policy_extra_mem_gpu_[i], spare1,
                nullptr, scratch_mem, scratch_size_, nullptr, cublas,
                compute_stream);
          }
        }

        // Folding the heads together here, before the policy output is copied
        // out, is what keeps the rest of the engine on its vanilla path: one
        // download, one softmax, one prior per position.
        PolicyBlendHeads<DataType> blended;
        for (size_t i = 0; i < extra_policy_heads_.size(); i++) {
          blended.head[i] = io->op_policy_extra_mem_gpu_[i];
          blended.weight[i] = extra_policy_heads_[i].weight;
        }
        blended.count = static_cast<int>(extra_policy_heads_.size());
        blendPolicyLogits<DataType>((DataType*)opPol, blended, blend_w_main_,
                                    batchSize * kNumOutputPolicy,
                                    compute_stream);
      }

    } else if (conv_policy_) {
      network_[l++]->Eval(batchSize, spare1, flow, nullptr, scratch_mem,
                          scratch_size_, nullptr, cublas,
                          compute_stream);  // policy conv1

      network_[l++]->Eval(batchSize, spare2, spare1, nullptr, scratch_mem,
                          scratch_size_, nullptr, cublas,
                          compute_stream);  // policy conv2

      network_[l++]->Eval(
          batchSize, (DataType*)opPol, spare2, nullptr, scratch_mem,
          scratch_size_, nullptr, cublas,
          compute_stream);  // policy map layer  // POLICY output
    } else {
      network_[l++]->Eval(batchSize, spare1, flow, nullptr, scratch_mem,
                          scratch_size_, nullptr, cublas,
                          compute_stream);  // pol conv

      network_[l++]->Eval(batchSize, (DataType*)opPol, spare1, nullptr,
                          scratch_mem, scratch_size_, nullptr, cublas,
                          compute_stream);  // pol FC  // POLICY
    }
    ReportCUDAErrors(cudaEventRecord(io->policy_done_event_, compute_stream));
    ReportCUDAErrors(
        cudaStreamWaitEvent(download_stream, io->policy_done_event_, 0));

    // Copy policy output from device memory to host memory.
    ReportCUDAErrors(cudaMemcpyAsync(
        io->op_policy_mem_, io->op_policy_mem_gpu_,
        sizeof(io->op_policy_mem_[0]) * kNumOutputPolicy * batchSize,
        cudaMemcpyDeviceToHost, download_stream));

    auto record_compute_ordering = [&]() {
      if (!multi_stream_) {
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
        ReportCUDAErrors(
            cudaEventRecordWithFlags(compute_ordering_event_, compute_stream,
                                     capture ? cudaEventRecordExternal : 0));
#endif
      }
    };

    // value head
    network_[l++]->Eval(batchSize, (DataType*)opVal, flow, spare2, scratch_mem,
                        scratch_size_, nullptr, cublas,
                        compute_stream);  // value head
    if (!wdl_err_ && !moves_left_) record_compute_ordering();
    ReportCUDAErrors(cudaEventRecord(io->value_done_event_, compute_stream));
    ReportCUDAErrors(
        cudaStreamWaitEvent(download_stream, io->value_done_event_, 0));
    ReportCUDAErrors(cudaMemcpyAsync(
        io->op_value_mem_, io->op_value_mem_gpu_,
        sizeof(io->op_value_mem_[0]) * (wdl_ ? 3 : 1) * batchSize,
        cudaMemcpyDeviceToHost, download_stream));

    if (wdl_) {
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
      ReportCUDAErrors(cudaEventRecordWithFlags(
          io->wdl_download_done_event_, download_stream,
          capture ? cudaEventRecordExternal : 0));
#endif
    }

    if (wdl_err_) {
      // value error head
      network_[l++]->Eval(batchSize, (DataType*)opValErr, flow, spare2,
                          scratch_mem, scratch_size_, nullptr, cublas,
                          compute_stream);  // value error head
      if (!moves_left_) record_compute_ordering();
      ReportCUDAErrors(
          cudaEventRecord(io->value_err_done_event_, compute_stream));
      ReportCUDAErrors(
          cudaStreamWaitEvent(download_stream, io->value_err_done_event_, 0));
      ReportCUDAErrors(
          cudaMemcpyAsync(io->op_value_err_mem_, io->op_value_err_mem_gpu_,
                          sizeof(io->op_value_err_mem_[0]) * batchSize,
                          cudaMemcpyDeviceToHost, download_stream));
    }

    if (moves_left_) {
      // Moves left head
      network_[l++]->Eval(batchSize, spare1, flow, nullptr, scratch_mem,
                          scratch_size_, nullptr, cublas,
                          compute_stream);  // moves conv or embedding

      network_[l++]->Eval(batchSize, spare2, spare1, nullptr, scratch_mem,
                          scratch_size_, nullptr, cublas,
                          compute_stream);  // moves FC1

      // Moves left FC2
      network_[l++]->Eval(batchSize, (DataType*)opMov, spare2, nullptr,
                          scratch_mem, scratch_size_, nullptr, cublas,
                          compute_stream);
      record_compute_ordering();
      ReportCUDAErrors(
          cudaEventRecord(io->moves_left_done_event_, compute_stream));
      ReportCUDAErrors(
          cudaStreamWaitEvent(download_stream, io->moves_left_done_event_, 0));
      ReportCUDAErrors(
          cudaMemcpyAsync(io->op_moves_left_mem_, io->op_moves_left_mem_gpu_,
                          sizeof(io->op_moves_left_mem_[0]) * batchSize,
                          cudaMemcpyDeviceToHost, download_stream));
    }
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
    ReportCUDAErrors(
        cudaEventRecordWithFlags(io->download_done_event_, download_stream,
                                 capture ? cudaEventRecordExternal : 0));
#else
    if (!capture) {
      ReportCUDAErrors(
          cudaEventRecord(io->download_done_event_, download_stream));
    }
#endif
  }

  void finishEval(InputsOutputs<DataType>* io, int batchSize) {
#if !CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
    ReportCUDAErrors(cudaEventSynchronize(io->download_done_event_));
#endif
    if (wdl_) {
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
      ReportCUDAErrors(cudaEventSynchronize(io->wdl_download_done_event_));
#endif
      // Value softmax done cpu side.
      for (int i = 0; i < batchSize; i++) {
        float* wdl = sizeof(io->op_value_mem_[0]) == sizeof(float)
                         ? (float*)io->op_value_mem_
                         : io->wdl_cpu_softmax_.get();
        float w = FromType(io->op_value_mem_[3 * i + 0]);
        float d = FromType(io->op_value_mem_[3 * i + 1]);
        float l = FromType(io->op_value_mem_[3 * i + 2]);
        float m = std::max({w, d, l});
        w = std::exp(w - m);
        d = std::exp(d - m);
        l = std::exp(l - m);
        float sum = w + d + l;
        w /= sum;
        l /= sum;
        d /= sum;
        wdl[2 * i + 0] = w - l;
        wdl[2 * i + 1] = d;
      }
    }
#if CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
    ReportCUDAErrors(cudaEventSynchronize(io->download_done_event_));
#endif
  }

  ~CudaNetwork() {
    if (scratch_mem_) ReportCUDAErrors(cudaFree(scratch_mem_));
    if (!multi_stream_) {
      for (auto mem : tensor_mem_) {
        if (mem) ReportCUDAErrors(cudaFree(mem));
      }
      if (offset_pointers_) ReportCUDAErrors(cudaFree(offset_pointers_));
      if (head_offset_pointers_)
        ReportCUDAErrors(cudaFree(head_offset_pointers_));
      for (auto ptrs : extra_head_offset_pointers_) {
        if (ptrs) ReportCUDAErrors(cudaFree(ptrs));
      }
      ReportCUBLASErrors(cublasDestroy(cublas_));
      ReportCUDAErrors(cudaStreamDestroy(compute_stream_));
      ReportCUDAErrors(cudaStreamDestroy(upload_stream_));
      ReportCUDAErrors(cudaStreamDestroy(download_stream_));
      ReportCUDAErrors(cudaEventDestroy(compute_ordering_event_));
    }
  }

  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }

  int GetMiniBatchSize() const override {
    // Simple heuristic that seems to work for a wide range of GPUs.
    return opt_batch_size_;
  }

  int GetPreferredBatchStep() const override {
    int preferred_split = 7;
    while (opt_batch_size_ % preferred_split != 0) preferred_split++;
    return preferred_split;
  }

  int GetThreads() const override { return 1 + multi_stream_; }

  std::unique_ptr<NetworkComputation> NewComputation() override {
    // Set correct gpu id for this computation (as it might have been called
    // from a different thread).
    int device = -1;
    ReportCUDAErrors(cudaGetDevice(&device));
    if (device != gpu_id_) {
      ReportCUDAErrors(cudaSetDevice(gpu_id_));
    }
    return std::make_unique<CudaNetworkComputation<DataType>>(
        this, wdl_, wdl_err_, moves_left_);
  }

  std::unique_ptr<InputsOutputs<DataType>> GetInputsOutputs() {
    std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
    if (free_inputs_outputs_.empty()) {
      constexpr bool is_fp16 = std::is_same<half, DataType>::value;
      return std::make_unique<InputsOutputs<DataType>>(
          max_batch_size_, wdl_, wdl_err_, moves_left_, tensor_mem_size_,
          scratch_size_ + attack_graph_bytes_ + prenorm_residual_bytes_ +
              edge_state_bytes_,
          !has_tensor_cores_ && is_fp16,
          static_cast<int>(extra_policy_heads_.size()));
    } else {
      std::unique_ptr<InputsOutputs<DataType>> resource =
          std::move(free_inputs_outputs_.front());
      free_inputs_outputs_.pop_front();
      return resource;
    }
  }

  void ReleaseInputsOutputs(std::unique_ptr<InputsOutputs<DataType>> resource) {
    std::lock_guard<std::mutex> lock(inputs_outputs_lock_);
    free_inputs_outputs_.push_back(std::move(resource));
  }

  // Apparently nvcc doesn't see constructor invocations through make_unique.
  // This function invokes constructor just to please complier and silence
  // warning. Is never called (but compiler thinks that it could).
  void UglyFunctionToSilenceNvccWarning() {
    InputsOutputs<DataType> io(0, false, false, false);
  }

 private:
  NetworkCapabilities capabilities_;
  int gpu_id_;
  int l2_cache_size_;
  int opt_batch_size_;
  int max_batch_size_;
  int min_batch_size_;
  bool enable_graph_capture_;
  bool wdl_;
  bool wdl_err_ = false;
  bool moves_left_;
  bool use_res_block_winograd_fuse_opt_;  // fuse operations inside the residual
                                          // tower
  bool multi_stream_;                     // run multiple parallel network evals
  bool allow_cache_opt_;  // try to fit residual block activations in L2 cache

  // Currently only one NN Eval can happen a time (we can fix this if needed
  // by allocating more memory).
  mutable std::mutex lock_;

  int numBlocks_;
  int numFilters_;
  bool has_se_;
  bool conv_policy_;
  bool attn_policy_;
  bool attn_body_;
  int num_encoder_blocks_;
  std::vector<std::unique_ptr<BaseLayer<DataType>>> network_;
  BaseLayer<DataType>* getLastLayer() { return network_.back().get(); }

  // The heads pooled into the selected one, in name order: only heads with
  // weight, each with its own attention policy head and policy map.
  struct ExtraPolicyHead {
    std::string name;
    float weight = 0.0f;
    // Reuses the selected head's policy embedding (see the constructor).
    bool shares_embedding = false;
    std::unique_ptr<BaseLayer<DataType>> head;
    std::unique_ptr<BaseLayer<DataType>> map;
  };
  std::vector<ExtraPolicyHead> extra_policy_heads_;

  // Geometric pooling of the policy heads inside the backend. Fixed at load,
  // which is what lets the captured cuda graphs bake the weights in: the heads
  // to evaluate are the ones carrying weight, and the weights sum to one.
  bool blend_active_ = false;
  float blend_w_main_ = 1.0f;

  BaseLayer<DataType>* resi_last_;
  BaseLayer<DataType>* encoder_last_;

  size_t tensor_mem_size_;
  size_t scratch_size_;
  size_t attack_graph_bytes_ = 0;  // after the scratch area (layers.h)
  size_t prenorm_residual_bytes_ = 0;  // after the attack graph (layers.h)
  size_t edge_state_bytes_ = 0;        // after the residual (layers.h)

  // this copy is used only for initialization when multi-stream is enabled
  void* scratch_mem_;
  // this is only used when multi-stream is disabled
  void** offset_pointers_ = nullptr;
  void** head_offset_pointers_ = nullptr;
  std::vector<void**> extra_head_offset_pointers_;  // one per extra head

  bool has_tensor_cores_;

  // not used when multi-steam is enabled
  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t upload_stream_ = nullptr;
  cudaStream_t download_stream_ = nullptr;
  cudaEvent_t compute_ordering_event_ = nullptr;
  cublasHandle_t cublas_;
  DataType* tensor_mem_[3];

  mutable std::mutex inputs_outputs_lock_;
  std::list<std::unique_ptr<InputsOutputs<DataType>>> free_inputs_outputs_;

  void showInfo() const {
    int version;
    int ret = cudaRuntimeGetVersion(&version);
    switch (ret) {
      case cudaErrorInitializationError:
        throw Exception(BACKEND_NAME " driver and/or runtime could not be initialized");
      case cudaErrorInsufficientDriver:
        throw Exception("No " BACKEND_NAME " driver, or one older than the " BACKEND_NAME " library");
      case cudaErrorNoDevice:
        throw Exception("No " BACKEND_NAME "-capable devices detected");
    }
    int major = version / 1000;
    int minor = (version - major * 1000) / 10;
    int pl = version - major * 1000 - minor * 10;
    CERR << BACKEND_NAME " Runtime version: " << major << "." << minor << "." << pl;
#ifdef USE_HIP
    const size_t build_version = HIP_VERSION;
#else
    const size_t build_version = CUDART_VERSION;
#endif
    if (version != build_version) {
      major = build_version / 1000;
      minor = (build_version - major * 1000) / 10;
      pl = build_version - major * 1000 - minor * 10;
      // After cuda 11, newer version with same major is OK.
      if (major < 11 || (major != version / 1000) || version < CUDART_VERSION) {
        CERR << "WARNING: " BACKEND_NAME " Runtime version mismatch, was "
                "compiled with version "
             << major << "." << minor << "." << pl;
      }
    }
    ReportCUDAErrors(cudaDriverGetVersion(&version));
    major = version / 1000;
    minor = (version - major * 1000) / 10;
    pl = version - major * 1000 - minor * 10;
    CERR << "Latest version of " BACKEND_NAME " supported by the driver: "
         << major << "." << minor << "." << pl;
    if (version < CUDART_VERSION) {
      CERR << "WARNING: code was compiled with unsupported " BACKEND_NAME " version.";
    }
  }

  void showDeviceInfo(const cudaDeviceProp& deviceProp,
                      [[maybe_unused]] int deviceId) const {
    CERR << "GPU: " << deviceProp.name;
    CERR << "GPU memory: " << deviceProp.totalGlobalMem / std::pow(2.0f, 30)
         << " Gb";
    // Get clock rate
    float clockRateMHz;
#if CUDART_VERSION >= 13000
    int clockRatekHz;
    cudaError_t err =
        cudaDeviceGetAttribute(&clockRatekHz, cudaDevAttrClockRate, deviceId);
    if (err != cudaSuccess) {
      CERR << "Error getting clock rate: " << cudaGetErrorString(err);
      clockRateMHz = 0.0f;  // Fallback value
    } else {
      clockRateMHz = clockRatekHz / 1e3f;
    }
#else
    clockRateMHz = deviceProp.clockRate / 1e3f;
#endif
    CERR << "GPU clock frequency: " << clockRateMHz << " MHz";
    CERR << "GPU compute capability: " << deviceProp.major << "."
         << deviceProp.minor;
    CERR << "L2 cache capacity: " << deviceProp.l2CacheSize;
    if (std::is_same<float, DataType>::value && deviceProp.major >= 7) {
      CERR << "WARNING: you will probably get better performance from the "
              BACKEND_NAME_LC "-fp16 backend.";
    }
  }
};

template <typename DataType>
CudaNetworkComputation<DataType>::CudaNetworkComputation(
    CudaNetwork<DataType>* network, bool wdl, bool wdl_err, bool moves_left)
    : wdl_(wdl), wdl_err_(wdl_err), moves_left_(moves_left), network_(network) {
  batch_size_ = 0;
  inputs_outputs_ = network_->GetInputsOutputs();
}

template <typename DataType>
CudaNetworkComputation<DataType>::~CudaNetworkComputation() {
  network_->ReleaseInputsOutputs(std::move(inputs_outputs_));
}

template <typename DataType>
void CudaNetworkComputation<DataType>::CaptureGraph(
    std::unique_lock<std::mutex>&& lock) {
  if (!network_->GetGraphCaptureEnabled()) return;
  if (!CudaGraphCapture<DataType>::EnsureEnoughFreeMemory()) {
    static std::once_flag flag;
    std::call_once(flag, []() {
      CERR << "WARNING: Not enough GPU memory to capture " BACKEND_NAME " graphs.";
    });
    return;
  }
  auto capture = network_->BeginCapture(*inputs_outputs_);
  network_->forwardEval(inputs_outputs_.get(), GetBatchSize(), true);
  capture.EndCapture();
  if (lock.owns_lock()) lock.unlock();
  inputs_outputs_->cuda_graphs_[GetBatchSize() - 1] = capture;
}

template <typename DataType>
void CudaNetworkComputation<DataType>::ComputeBlocking() {
  LCTRACE_FUNCTION_SCOPE;
  if (GetBatchSize() == 0) return;
  if (inputs_outputs_->cuda_graphs_[GetBatchSize() - 1]) {
    std::unique_lock<std::mutex> lock = network_->LockEval();
    network_->GraphLaunch(inputs_outputs_.get(), GetBatchSize());
  } else {
    std::unique_lock<std::mutex> lock = network_->LockEval();
#if !CUDA_GRAPH_SUPPORTS_EXTERNAL_EVENTS
    network_->UploadInputs(inputs_outputs_.get(), GetBatchSize());
#endif
    network_->forwardEval(inputs_outputs_.get(), GetBatchSize());
    CaptureGraph(std::move(lock));
  }
  network_->finishEval(inputs_outputs_.get(), GetBatchSize());
}

template <typename DataType>
std::unique_ptr<Network> MakeCudaNetwork(const std::optional<WeightsFile>& w,
                                         const OptionsDict& options) {
  if (!w) {
    std::string backend_name = BACKEND_NAME_LC;
    if constexpr (std::is_same<half, DataType>::value) {
      backend_name = BACKEND_NAME_LC "-fp16";
    }
#if LC0_CUDA_BF16_SUPPORTED
    else if constexpr (std::is_same<__nv_bfloat16, DataType>::value) {
      backend_name = BACKEND_NAME_LC "-bf16";
    }
#endif
    throw Exception("The " + backend_name + " backend requires a network file.");
  }
  const WeightsFile& weights = *w;
  auto nf = weights.format().network_format();
  using NF = pblczero::NetworkFormat;

  switch (nf.network()) {
    case NF::NETWORK_CLASSICAL_WITH_HEADFORMAT:
    case NF::NETWORK_SE_WITH_HEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_V2:
      break;
    default:
      throw Exception("Network format " +
                      NF::NetworkStructure_Name(nf.network()) +
                      " is not supported by the " BACKEND_NAME " backend.");
  }
  switch (nf.policy()) {
    case NF::POLICY_CLASSICAL:
    case NF::POLICY_CONVOLUTION:
    case NF::POLICY_ATTENTION:
      break;
    default:
      throw Exception("Policy format " + NF::PolicyFormat_Name(nf.policy()) +
                      " is not supported by the " BACKEND_NAME " backend.");
  }
  switch (nf.value()) {
    case NF::VALUE_CLASSICAL:
    case NF::VALUE_WDL:
      break;
    default:
      throw Exception("Value format " + NF::ValueFormat_Name(nf.value()) +
                      " is not supported by the " BACKEND_NAME " backend.");
  }
  switch (nf.moves_left()) {
    case NF::MOVES_LEFT_NONE:
    case NF::MOVES_LEFT_V1:
      break;
    default:
      throw Exception("Moves left head format " +
                      NF::MovesLeftFormat_Name(nf.moves_left()) +
                      " is not supported by the " BACKEND_NAME " backend.");
  }
  switch (nf.default_activation()) {
    case NF::DEFAULT_ACTIVATION_RELU:
    case NF::DEFAULT_ACTIVATION_MISH:
      break;
    default:
      throw Exception("Default activation " +
                      NF::DefaultActivation_Name(nf.default_activation()) +
                      " is not supported by the " BACKEND_NAME " backend.");
  }
  switch (nf.input_embedding()) {
    case NF::INPUT_EMBEDDING_NONE:
    case NF::INPUT_EMBEDDING_PE_MAP:
    case NF::INPUT_EMBEDDING_PE_DENSE:
      break;
    default:
      throw Exception("Input embedding " +
                      NF::InputEmbeddingFormat_Name(nf.input_embedding()) +
                      " is not supported by the " BACKEND_NAME " backend.");
  }
  // nvfp4_file=<file>: BT6 with 4-bit products, a network of its own (INT8.md).
  if (options.Exists<std::string>("nvfp4_file")) {
#ifdef USE_CUDA_NVFP4
    if (nf.network() == NF::NETWORK_ATTENTIONBODY_V2) {
      CheckBt6Format(weights);
      return MakeBt6Network(weights, options);
    }
#endif
    throw Exception(
        "nvfp4_file needs a BT6 network and a build for compute capability "
        "12.0.");
  }
  return std::make_unique<CudaNetwork<DataType>>(weights, options);
}

std::unique_ptr<Network> MakeCudaNetworkAuto(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  int gpu_id = options.GetOrDefault<int>("gpu", 0);
  cudaDeviceProp deviceProp = {};
  ReportCUDAErrors(cudaGetDeviceProperties(&deviceProp, gpu_id));

  // Check if the GPU supports FP16.
  if (deviceProp.major >= 7 ||
      (deviceProp.major == 6 && deviceProp.minor != 1) ||
      (deviceProp.major == 5 && deviceProp.minor == 3)) {
    CERR << "Switching to [" BACKEND_NAME_LC "-fp16]...";
    return MakeCudaNetwork<half>(weights, options);
  }
  CERR << "Switching to [" BACKEND_NAME_LC "]...";
  return MakeCudaNetwork<float>(weights, options);
}
#if LC0_CUDA_BF16_SUPPORTED
std::unique_ptr<Network> MakeCudaNetworkBf16(
    const std::optional<WeightsFile>& weights, const OptionsDict& options) {
  int gpu_id = options.GetOrDefault<int>("gpu", 0);
  cudaDeviceProp deviceProp = {};
  ReportCUDAErrors(cudaGetDeviceProperties(&deviceProp, gpu_id));

  // Check if the GPU supports bfloat16 (Compute Capability >= 8.0).
#if !defined(USE_HIP)
  if (deviceProp.major < 8) {
    CERR << "WARNING: " BACKEND_NAME_LC "-bf16 backend requires " BACKEND_NAME " GPU with Compute Capability >= 8.0 (Ampere or newer). "
            "Selected GPU has Compute Capability " << deviceProp.major << "." << deviceProp.minor
         << ". Switching to [" BACKEND_NAME_LC "-fp16]...";
    return MakeCudaNetwork<half>(weights, options);
  }
#endif
  if (weights) {
    auto nf = weights->format().network_format();
    using NF = pblczero::NetworkFormat;
    if (nf.network() != NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT &&
        nf.network() != NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT &&
        nf.network() != NF::NETWORK_ATTENTIONBODY_V2) {
      CERR << "WARNING: The " BACKEND_NAME_LC "-bf16 backend currently only supports transformer networks (BT2/BT3/BT4). "
              "Switching to [" BACKEND_NAME_LC "-fp16]...";
      return MakeCudaNetwork<half>(weights, options);
    }
  }
  return MakeCudaNetwork<__nv_bfloat16>(weights, options);
}
#endif
}

REGISTER_NETWORK(BACKEND_NAME_LC "-auto", MakeCudaNetworkAuto, 104)
REGISTER_NETWORK(BACKEND_NAME_LC, MakeCudaNetwork<float>, 103)
REGISTER_NETWORK(BACKEND_NAME_LC "-fp16", MakeCudaNetwork<half>, 102)
#if LC0_CUDA_BF16_SUPPORTED
REGISTER_NETWORK(BACKEND_NAME_LC "-bf16", MakeCudaNetworkBf16, 101)
#endif

}  // namespace lczero
