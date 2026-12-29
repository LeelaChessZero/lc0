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
*/

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "neural/backends/opencl/opencl_graph.h"
#include "neural/backends/opencl/opencl_runtime.h"
#include "neural/factory.h"
#include "neural/network.h"
#include "neural/network_legacy.h"
#include "neural/tables/activation_function.h"
#include "neural/tables/attention_policy_map.h"
#include "neural/tables/policy_map.h"
#include "utils/exception.h"
#include "utils/logging.h"

namespace lczero {
namespace {

using namespace opencl_backend;

constexpr int kConvPolicyPlanes = 73;
constexpr int kAttnPolicyLogits = 64 * 64 + 8 * 24;

class OpenCLNetwork;

// Everything a computation needs that is worth keeping between computations:
// the executor with its device buffers (unless the network has one for all
// the computations, see OpenCLNetwork::Evaluate()) and the host side input
// and output arrays.
struct IoBuffers {
  IoBuffers(const Graph& graph, int max_batch, bool with_executor) {
    if (with_executor) executor = std::make_unique<Executor>(graph, max_batch);
  }

  std::unique_ptr<Executor> executor;
  std::vector<uint64_t> masks;
  std::vector<float> values;
  std::vector<float> policy;
  std::vector<float> value;
  std::vector<float> moves_left;
};

class OpenCLComputation : public NetworkComputation {
 public:
  explicit OpenCLComputation(OpenCLNetwork* network);
  ~OpenCLComputation() override;

  void AddInput(InputPlanes&& input) override {
    assert(input.size() == kInputPlanes);
    for (const auto& plane : input) {
      io_->masks.push_back(plane.mask);
      io_->values.push_back(plane.value);
    }
    batch_size_++;
  }

  void ComputeBlocking() override;

  int GetBatchSize() const override { return batch_size_; }

  float GetQVal(int sample) const override {
    return io_->value[wdl_ ? 3 * sample : sample];
  }

  float GetDVal(int sample) const override {
    return wdl_ ? io_->value[3 * sample + 1] : 0.0f;
  }

  float GetPVal(int sample, int move_id) const override {
    return io_
        ->policy[static_cast<size_t>(sample) * kNumOutputPolicy + move_id];
  }

  float GetMVal(int sample) const override {
    return moves_left_ ? io_->moves_left[sample] : 0.0f;
  }

 private:
  OpenCLNetwork* const network_;
  const bool wdl_;
  const bool moves_left_;
  std::unique_ptr<IoBuffers> io_;
  int batch_size_ = 0;
};

// Flattened conv -> fully connected: the weights file assumes [C][64] (NCHW)
// activations, this backend keeps them as [64][C].
std::vector<float> PermuteFcInputs(const std::vector<float>& w, int channels) {
  const size_t in_size = static_cast<size_t>(channels) * kSquares;
  if (in_size == 0 || w.size() % in_size != 0) {
    throw Exception("OpenCL: unexpected size of the weights of a layer.");
  }
  std::vector<float> result(w.size());
  for (size_t base = 0; base < w.size(); base += in_size) {
    for (int c = 0; c < channels; c++) {
      for (int sq = 0; sq < kSquares; sq++) {
        result[base + sq * channels + c] = w[base + c * kSquares + sq];
      }
    }
  }
  return result;
}

std::vector<float> Concat(std::initializer_list<const std::vector<float>*> v) {
  std::vector<float> result;
  for (const auto* part : v) {
    result.insert(result.end(), part->begin(), part->end());
  }
  return result;
}

class OpenCLNetwork : public Network {
 public:
  OpenCLNetwork(const WeightsFile& file, const OptionsDict& options, bool fp16)
      : capabilities_{file.format().network_format().input(),
                      file.format().network_format().output(),
                      file.format().network_format().moves_left()} {
    MultiHeadWeights weights(file.weights());
    const auto nf = file.format().network_format();
    using NF = pblczero::NetworkFormat;
    const bool conv_policy = nf.policy() == NF::POLICY_CONVOLUTION;
    const bool attn_policy = nf.policy() == NF::POLICY_ATTENTION;
    const bool attn_body =
        nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT ||
        nf.network() == NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT;
    const bool pe_dense = static_cast<InputEmbedding>(nf.input_embedding()) ==
                          InputEmbedding::INPUT_EMBEDDING_PE_DENSE;
    wdl_ = nf.value() == NF::VALUE_WDL;
    moves_left_ = nf.moves_left() == NF::MOVES_LEFT_V1 &&
                  options.GetOrDefault<bool>("mlh", true);

    const int num_blocks = static_cast<int>(weights.residual.size());
    const int filters = static_cast<int>(weights.input.biases.size());
    const int embedding = static_cast<int>(weights.ip_emb_b.size());
    if (attn_body && embedding == 0) {
      throw Exception("OpenCL: attention body network without embedding.");
    }
    if (!attn_body && num_blocks == 0) {
      throw Exception("OpenCL: network without residual blocks or encoders.");
    }

    const std::string policy_head =
        options.GetOrDefault<std::string>("policy_head", "vanilla");
    if (!weights.policy_heads.contains(policy_head)) {
      throw Exception("The policy head you specified '" + policy_head +
                      "' does not exist in this net.");
    }
    const std::string value_head =
        options.GetOrDefault<std::string>("value_head", "winner");
    if (!weights.value_heads.contains(value_head)) {
      throw Exception("The value head you specified '" + value_head +
                      "' does not exist in this net.");
    }

    runtime_ = std::make_unique<OpenCLRuntime>(
        options, fp16, attn_body ? embedding : filters, !attn_body);
    graph_ = std::make_unique<Graph>(*runtime_);
    Graph& g = *graph_;

    const ActivationFunction act =
        nf.default_activation() == NF::DEFAULT_ACTIVATION_MISH
            ? ACTIVATION_MISH
            : ACTIVATION_RELU;

    // The activations ("flow") of the body end up in this slot, with this
    // many channels.
    int flow = kSlotFlow;
    int flow_c = filters;

    // Residual tower.
    if (num_blocks > 0) {
      g.ExpandPlanes(kSlotInput, kInputPlanes);
      g.Conv3x3(kSlotInput, kSlotFlow, kInputPlanes, filters,
                weights.input.weights, weights.input.biases, act);
      for (const auto& block : weights.residual) {
        g.Conv3x3(kSlotFlow, kSlotFlow2, filters, filters, block.conv1.weights,
                  block.conv1.biases, act);
        if (block.has_se) {
          // The SE unit adds the skip connection and applies the activation.
          g.Conv3x3(kSlotFlow2, kSlotFlow2, filters, filters,
                    block.conv2.weights, block.conv2.biases, ACTIVATION_NONE);
          g.SqueezeExcitation(kSlotFlow2, kSlotFlow, filters, block.se.w1,
                              block.se.b1, block.se.w2, block.se.b2, act);
        } else {
          g.Conv3x3(kSlotFlow2, kSlotFlow, filters, filters,
                    block.conv2.weights, block.conv2.biases, act, kSlotFlow);
        }
      }
    }

    // Attention body.
    if (attn_body) {
      const auto smolgen_activation = nf.smolgen_activation();
      const ActivationFunction smolgen_act =
          smolgen_activation == NF::ACTIVATION_DEFAULT
              ? act
              : static_cast<ActivationFunction>(smolgen_activation);
      const auto ffn_activation = nf.ffn_activation();
      const ActivationFunction ffn_act =
          ffn_activation == NF::ACTIVATION_DEFAULT
              ? act
              : static_cast<ActivationFunction>(ffn_activation);

      int in_slot = kSlotFlow;
      int in_c = filters;
      int scratch = kSlotFlow;
      flow = kSlotFlow2;
      if (num_blocks == 0) {
        // Pure transformer: the input of the embedding layer is the input
        // planes concatenated with a position encoding.
        if (pe_dense) {
          // The position encoding is a dense layer fed with the first 12
          // input planes.
          const int enc_c =
              static_cast<int>(weights.ip_emb_preproc_b.size()) / kSquares;
          g.ExpandPlanes(kSlotPreproc1, 12);
          g.Dense(kSlotPreproc1, kSlotPreproc2, 1, kSquares * 12,
                  kSquares * enc_c, weights.ip_emb_preproc_w,
                  weights.ip_emb_preproc_b, ACTIVATION_NONE);
          g.ExpandPlanes(kSlotInput, kInputPlanes + enc_c, nullptr,
                         kSlotPreproc2, enc_c);
          in_c = kInputPlanes + enc_c;
        } else {
          const std::vector<float> table(
              &kPosEncoding[0][0],
              &kPosEncoding[0][0] + kSquares * kNumPosEncodingChannels);
          g.ExpandPlanes(kSlotInput, kInputPlanes + kNumPosEncodingChannels,
                         g.Weights(table), kSlotNone, kNumPosEncodingChannels);
          in_c = kInputPlanes + kNumPosEncodingChannels;
        }
        in_slot = kSlotInput;
        flow = kSlotFlow;
        scratch = kSlotFlow2;
      }

      const float alpha =
          static_cast<float>(std::pow(2.0 * weights.encoder.size(), -0.25));
      // Square embedding.
      g.Dense(in_slot, flow, kSquares, in_c, embedding, weights.ip_emb_w,
              weights.ip_emb_b, act);
      if (pe_dense) {
        g.LayerNorm(flow, flow, kSquares, embedding, weights.ip_emb_ln_gammas,
                    weights.ip_emb_ln_betas, 1.0f, 1e-3f, false);
      }
      if (!weights.ip_mult_gate.empty() && !weights.ip_add_gate.empty()) {
        g.InputGating(flow, embedding, weights.ip_mult_gate,
                      weights.ip_add_gate);
      }
      if (pe_dense) {
        // Embedding feed-forward network.
        const int dff = static_cast<int>(weights.ip_emb_ffn.dense1_b.size());
        g.Dense(flow, kSlotHidden, kSquares, embedding, dff,
                weights.ip_emb_ffn.dense1_w, weights.ip_emb_ffn.dense1_b,
                ffn_act);
        g.Dense(kSlotHidden, scratch, kSquares, dff, embedding,
                weights.ip_emb_ffn.dense2_w, weights.ip_emb_ffn.dense2_b,
                ACTIVATION_NONE);
        g.LayerNorm(scratch, flow, kSquares, embedding,
                    weights.ip_emb_ffn_ln_gammas, weights.ip_emb_ffn_ln_betas,
                    alpha, 1e-3f, true);
      }

      // Encoder stack. The smolgen weights generator is shared by all the
      // layers.
      cl_mem smolgen_global = nullptr;
      if (weights.has_smolgen && !weights.encoder.empty()) {
        const auto& smolgen = weights.encoder[0].mha.smolgen;
        const size_t gen =
            weights.encoder_head_count > 0
                ? smolgen.dense2_b.size() / weights.encoder_head_count
                : 0;
        if (gen == 0 || weights.smolgen_w.size() != gen * kSquares * kSquares) {
          throw Exception("OpenCL: unexpected size of smolgen weights.");
        }
        smolgen_global = g.GemmWeights(
            weights.smolgen_w, static_cast<int>(weights.encoder_head_count), 1,
            kSquares * kSquares, static_cast<int>(gen));
      }
      for (const auto& encoder : weights.encoder) {
        AddEncoder(encoder, flow, scratch, embedding,
                   weights.encoder_head_count, alpha, pe_dense ? 1e-3f : 1e-6f,
                   smolgen_act, ffn_act, smolgen_global,
                   weights.smolgen_w.size());
      }
      flow_c = embedding;
    }

    // Policy head.
    {
      const MultiHeadWeights::PolicyHead& head =
          weights.policy_heads.at(policy_head);
      if (attn_policy) {
        // Old networks without attention body (e.g. T79) use hardcoded SELU
        // activations.
        const ActivationFunction pol_act = attn_body ? act : ACTIVATION_SELU;
        const int pol_embedding = static_cast<int>(head.ip_pol_b.size());
        const int pol_d_model = static_cast<int>(head.ip2_pol_b.size());
        if (head.ip3_pol_b.size() != head.ip2_pol_b.size()) {
          throw Exception("OpenCL: unexpected size of policy head weights.");
        }
        g.Dense(flow, kSlotHead1, kSquares, flow_c, pol_embedding,
                head.ip_pol_w, head.ip_pol_b, pol_act);
        for (const auto& encoder : head.pol_encoder) {
          // Attention body nets don't have policy encoders, so the old
          // epsilon is used for backward compatibility with T78.
          AddEncoder(encoder, kSlotHead1, kSlotHead2, pol_embedding,
                     head.pol_encoder_head_count, 1.0f, 1e-6f, ACTIVATION_SWISH,
                     pol_act, nullptr, 0);
        }
        // Queries and keys are computed by one layer, side by side.
        g.Dense(kSlotHead1, kSlotHidden, kSquares, pol_embedding,
                2 * pol_d_model, Concat({&head.ip2_pol_w, &head.ip3_pol_w}),
                Concat({&head.ip2_pol_b, &head.ip3_pol_b}), ACTIVATION_NONE);
        // Invert the policy map: source logit of each policy output.
        std::vector<short> src(kNumOutputPolicy, -1);
        for (int i = 0; i < kAttnPolicyLogits; i++) {
          if (kAttnPolicyMap[i] >= 0) {
            src[kAttnPolicyMap[i]] = static_cast<short>(i);
          }
        }
        g.AttentionPolicy(kSlotHidden, kSlotPolicyOut, pol_d_model,
                          head.ip4_pol_w, src);
      } else if (conv_policy) {
        if (attn_body) {
          throw Exception(
              "OpenCL: convolution policy with attention body is not "
              "supported.");
        }
        const int pol_channels = static_cast<int>(head.policy.biases.size());
        // The policy map index must fit in a short.
        if (pol_channels < kConvPolicyPlanes || pol_channels > 500) {
          throw Exception("OpenCL: unexpected size of policy head weights.");
        }
        g.Conv3x3(flow, kSlotHead1, filters, filters, head.policy1.weights,
                  head.policy1.biases, act);
        g.Conv3x3(kSlotHead1, kSlotHead2, filters, pol_channels,
                  head.policy.weights, head.policy.biases, ACTIVATION_NONE);
        // Invert the policy map, which assumes [73][64] activations.
        std::vector<short> src(kNumOutputPolicy, -1);
        for (int plane = 0; plane < kConvPolicyPlanes; plane++) {
          for (int sq = 0; sq < kSquares; sq++) {
            const int output = kConvPolicyMap[plane * kSquares + sq];
            if (output >= 0) {
              src[output] = static_cast<short>(sq * pol_channels + plane);
            }
          }
        }
        g.PolicyGather(kSlotHead2, kSlotPolicyOut, kSquares * pol_channels,
                       src);
      } else {
        if (attn_body) {
          throw Exception(
              "OpenCL: classical policy with attention body is not "
              "supported.");
        }
        const int pol_channels = static_cast<int>(head.policy.biases.size());
        g.Dense(flow, kSlotHead1, kSquares, filters, pol_channels,
                head.policy.weights, head.policy.biases, act);
        g.Dense(kSlotHead1, kSlotPolicyOut, 1, kSquares * pol_channels,
                kNumOutputPolicy, PermuteFcInputs(head.ip_pol_w, pol_channels),
                head.ip_pol_b, ACTIVATION_NONE);
      }
    }

    // Value head.
    {
      const MultiHeadWeights::ValueHead& head =
          weights.value_heads.at(value_head);
      const int hidden = static_cast<int>(head.ip1_val_b.size());
      value_size_ = wdl_ ? 3 : 1;
      int channels;
      if (attn_body) {
        channels = static_cast<int>(head.ip_val_b.size());
        g.Dense(flow, kSlotHead1, kSquares, flow_c, channels, head.ip_val_w,
                head.ip_val_b, act);
      } else {
        channels = static_cast<int>(head.value.biases.size());
        g.Dense(flow, kSlotHead1, kSquares, flow_c, channels,
                head.value.weights, head.value.biases, act);
      }
      g.Dense(kSlotHead1, kSlotHead2, 1, kSquares * channels, hidden,
              attn_body ? head.ip1_val_w
                        : PermuteFcInputs(head.ip1_val_w, channels),
              head.ip1_val_b, act);
      g.Dense(kSlotHead2, kSlotValueOut, 1, hidden, value_size_, head.ip2_val_w,
              head.ip2_val_b, wdl_ ? ACTIVATION_NONE : ACTIVATION_TANH);
    }

    // Moves left head.
    if (moves_left_) {
      const int hidden = static_cast<int>(weights.ip1_mov_b.size());
      int channels;
      if (attn_body) {
        channels = static_cast<int>(weights.ip_mov_b.size());
        g.Dense(flow, kSlotHead1, kSquares, flow_c, channels, weights.ip_mov_w,
                weights.ip_mov_b, act);
      } else {
        channels = static_cast<int>(weights.moves_left.biases.size());
        g.Dense(flow, kSlotHead1, kSquares, flow_c, channels,
                weights.moves_left.weights, weights.moves_left.biases, act);
      }
      g.Dense(kSlotHead1, kSlotHead2, 1, kSquares * channels, hidden,
              attn_body ? weights.ip1_mov_w
                        : PermuteFcInputs(weights.ip1_mov_w, channels),
              weights.ip1_mov_b, act);
      g.Dense(kSlotHead2, kSlotMovesLeftOut, 1, hidden, 1, weights.ip2_mov_w,
              weights.ip2_mov_b, ACTIVATION_RELU);
    }

    g.Finish();

    // Batch sizes. The work buffers are allocated on demand for the batch
    // sizes actually seen, max_batch only bounds them. Larger batches are
    // evaluated in several passes.
    max_batch_size_ = options.GetOrDefault<int>("max_batch", 256);
    size_t largest_slot = 0;
    size_t total = 0;
    for (int slot = 0; slot < kNumSlots; slot++) {
      largest_slot = std::max(largest_slot, g.slot_size(slot));
      total += g.slot_size(slot);
    }
    const size_t alloc_limit =
        runtime_->max_alloc_size() / (largest_slot * sizeof(float));
    if (alloc_limit < 1) {
      throw Exception("OpenCL: the network is too large for this device.");
    }
    if (static_cast<size_t>(max_batch_size_) > alloc_limit) {
      max_batch_size_ = static_cast<int>(alloc_limit);
      CERR << "OpenCL: max_batch limited to " << max_batch_size_
           << " by the largest allocation the device supports.";
    }
    if (max_batch_size_ < 1) throw Exception("OpenCL: max_batch must be > 0.");

    threads_ = std::max(1, options.GetOrDefault<int>("threads", 1));
    queue_ = runtime_->serialize();
    merge_ = options.GetOrDefault<bool>("merge", true);
    stats_ = options.GetOrDefault<bool>("stats", false);

    SelectBatchTiles(options.GetOrDefault<bool>("tune_verbose", false));

    std::string measured;
    if (options.Exists<int>("opt_batch")) {
      opt_batch_size_ = options.Get<int>("opt_batch");
    } else if (runtime_->is_cpu()) {
      // An OpenCL cpu device is not fast enough for large batches to pay off
      // in search.
      opt_batch_size_ = std::clamp(2 * runtime_->compute_units(), 8, 32);
    } else {
      opt_batch_size_ = MeasureMinibatch(&measured);
    }
    opt_batch_size_ = std::clamp(opt_batch_size_, 1, max_batch_size_);

    CERR << "OpenCL: " << g.ops().size() << " kernel launches per evaluation, "
         << (total * sizeof(float) >> 10)
         << " KiB of work buffers per position, max batch size "
         << max_batch_size_ << ", suggested minibatch size " << opt_batch_size_
         << measured << ".";
  }

  ~OpenCLNetwork() override {
    if (stats_) PrintStats();
  }

  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }

  std::unique_ptr<NetworkComputation> NewComputation() override {
    return std::make_unique<OpenCLComputation>(this);
  }

  int GetThreads() const override { return threads_; }
  bool IsCpu() const override { return runtime_->is_cpu(); }
  int GetMiniBatchSize() const override { return opt_batch_size_; }

  // Evaluates @count positions: the bit masks and values of their input
  // planes, and where the results go.
  struct Request {
    Executor* executor;
    int count;
    const uint64_t* masks;
    const float* values;
    float* policy;
    float* value;
    float* moves_left;
    std::chrono::steady_clock::time_point arrived;
    bool done = false;
    std::exception_ptr error;
  };

  // Evaluates a request. A device that only runs one evaluation at a time
  // (a GPU) has one executor for all the search threads: whoever finds the
  // device free evaluates what is waiting, as one batch unless the "merge"
  // option says otherwise. Two small batches one after the other take a GPU
  // longer than both together.
  void Evaluate(Request* request) {
    request->arrived = std::chrono::steady_clock::now();
    if (!queue_) {
      Run(request->executor, *request);
      if (stats_) {
        const auto done = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(queue_mutex_);
        NoteEvaluation(request->arrived, done, request->count, 1, 0.0);
      }
      return;
    }
    std::unique_lock<std::mutex> lock(queue_mutex_);
    pending_.push_back(request);
    queue_cv_.notify_all();
    while (!request->done) {
      if (busy_) {
        queue_cv_.wait(lock);
        continue;
      }
      busy_ = true;
      // As many of the waiting requests as fit into a batch, oldest first.
      std::vector<Request*> group;
      int total = 0;
      double waited = 0.0;
      const auto start = std::chrono::steady_clock::now();
      while (!pending_.empty() &&
             (group.empty() ||
              (merge_ && total + pending_.front()->count <= max_batch_size_))) {
        Request* member = pending_.front();
        pending_.pop_front();
        group.push_back(member);
        total += member->count;
        waited +=
            std::chrono::duration<double>(start - member->arrived).count();
      }
      lock.unlock();
      std::exception_ptr error;
      try {
        RunGroup(group, total);
      } catch (...) {
        error = std::current_exception();
      }
      const auto done = std::chrono::steady_clock::now();
      lock.lock();
      if (stats_) {
        NoteEvaluation(start, done, total, static_cast<int>(group.size()),
                       waited);
      }
      for (Request* member : group) {
        member->error = error;
        member->done = true;
      }
      busy_ = false;
      queue_cv_.notify_all();
    }
    if (request->error) std::rethrow_exception(request->error);
  }

  std::unique_ptr<IoBuffers> AcquireBuffers() {
    {
      std::lock_guard<std::mutex> lock(buffers_lock_);
      if (!free_buffers_.empty()) {
        auto buffers = std::move(free_buffers_.front());
        free_buffers_.pop_front();
        return buffers;
      }
    }
    return std::make_unique<IoBuffers>(*graph_, max_batch_size_, !queue_);
  }

  void ReleaseBuffers(std::unique_ptr<IoBuffers> buffers) {
    std::lock_guard<std::mutex> lock(buffers_lock_);
    free_buffers_.push_front(std::move(buffers));
  }

  int max_batch_size() const { return max_batch_size_; }
  int value_size() const { return value_size_; }
  bool wdl() const { return wdl_; }
  bool moves_left() const { return moves_left_; }

 private:
  void Run(Executor* executor, const Request& request) {
    executor->Run(request.count, request.masks, request.values, request.policy,
                  request.value, value_size_, request.moves_left);
  }

  // Evaluates @n empty positions and returns the seconds it took.
  double TimeEvaluation(Executor* executor, int n) {
    const size_t planes = static_cast<size_t>(n) * kInputPlanes;
    merge_io_.masks.assign(planes, 0);
    merge_io_.values.assign(planes, 0.0f);
    merge_io_.policy.resize(static_cast<size_t>(n) * kNumOutputPolicy);
    merge_io_.value.resize(static_cast<size_t>(n) * value_size_);
    merge_io_.moves_left.resize(n);
    const auto start = std::chrono::steady_clock::now();
    executor->Run(n, merge_io_.masks.data(), merge_io_.values.data(),
                  merge_io_.policy.data(), merge_io_.value.data(), value_size_,
                  moves_left_ ? merge_io_.moves_left.data() : nullptr);
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    return elapsed.count();
  }

  // Chooses the gemm tiles of the small batches by timing evaluations of
  // this network, see OpenCLRuntime::batch_candidates().
  void SelectBatchTiles(bool verbose) {
    // How fast the card is changes a little over seconds, so the things to
    // compare are timed in turns, three times, and the median counts. One
    // round has to do where an evaluation takes long: the differences that
    // matter are far larger than that drift then.
    constexpr int kRounds = 3;
    constexpr double kSlowEvaluation = 0.15;
    auto median = [](std::vector<double> v) {
      std::nth_element(v.begin(), v.begin() + (v.size() - 1) / 2, v.end());
      return v[(v.size() - 1) / 2];
    };
    // The times of something for the batch sizes of a step, as fractions of
    // the times of a reference, averaged.
    auto score = [](const std::vector<double>& times,
                    const std::vector<double>& reference) {
      double sum = 0.0;
      for (size_t i = 0; i < times.size(); i++) sum += times[i] / reference[i];
      return sum / times.size();
    };
    auto describe = [](const std::vector<double>& times) {
      std::ostringstream text;
      for (size_t i = 0; i < times.size(); i++) {
        text << (i ? ", " : "") << times[i] * 1e3 << " ms";
      }
      return text.str();
    };
    // Nothing to choose for conv_tail in a network that has no residual
    // tower: both of its variants would be timed without ever running.
    const bool has_conv_tail = std::any_of(
        graph_->ops().begin(), graph_->ops().end(),
        [](const Op& op) { return op.type == Op::Type::kConvTail; });
    bool selected = false;
    for (int step = 0; step < OpenCLRuntime::kGemmBatchSteps; step++) {
      // The batch sizes of the step: both ends are timed.
      const bool large = step + 1 == OpenCLRuntime::kGemmBatchSteps;
      const int low = OpenCLRuntime::BatchStepFirst(step);
      // The large batches are timed at 32 and at 64 positions: what the
      // order of a launch is worth grows with the batch.
      const int high = large ? 32 : OpenCLRuntime::kGemmBatchBounds[step];
      if (high > max_batch_size_) continue;
      std::vector<int> sizes = {large ? high : low};
      if (!large && high > low) sizes.push_back(high);
      if (large && 64 <= max_batch_size_) sizes.push_back(64);
      std::ostringstream label;
      for (size_t i = 0; i < sizes.size(); i++) {
        label << (i == 0                  ? ""
                  : i + 1 == sizes.size() ? " and "
                                          : ", ")
              << sizes[i];
      }
      label << " positions, in the network: ";
      // The medians of the rounds for every batch size.
      auto measure = [&](const std::function<void(int)>& prepare, size_t count,
                         const std::function<Executor*(size_t)>& executor_of) {
        std::vector<std::vector<std::vector<double>>> rounds(
            count, std::vector<std::vector<double>>(sizes.size()));
        for (int round = 0; round < kRounds; round++) {
          double longest = 0.0;
          for (size_t i = 0; i < count; i++) {
            prepare(static_cast<int>(i));
            Executor* executor = executor_of(i);
            for (size_t size = 0; size < sizes.size(); size++) {
              const double time = MedianEvaluation(executor, sizes[size]);
              rounds[i][size].push_back(time);
              longest = std::max(longest, time);
            }
          }
          if (longest > kSlowEvaluation) break;
        }
        std::vector<std::vector<double>> times(
            count, std::vector<double>(sizes.size()));
        for (size_t i = 0; i < count; i++) {
          for (size_t size = 0; size < sizes.size(); size++) {
            times[i][size] = median(rounds[i][size]);
          }
        }
        return times;
      };
      const std::vector<GemmConfig> candidates =
          runtime_->batch_candidates(step);
      if (candidates.size() >= 2) {
        // The kernels of an executor are those of the tiles in use when it
        // is made.
        std::unique_ptr<Executor> executor;
        const auto times = measure(
            [&](int i) {
              runtime_->SetBatchConfig(step, candidates[i]);
              executor = std::make_unique<Executor>(*graph_, max_batch_size_);
            },
            candidates.size(), [&](size_t) { return executor.get(); });
        // The first one is the main tile. It stays unless another one is
        // faster by more than what two runs of one tile differ by.
        size_t best = 0;
        double best_score = 0.98;
        for (size_t i = 0; i < candidates.size(); i++) {
          if (verbose) {
            CERR << "OpenCL tuner: " << label.str()
                 << OpenCLRuntime::DescribeGemmConfig(candidates[i]) << ": "
                 << describe(times[i]);
          }
          if (i > 0 && score(times[i], times[0]) < best_score) {
            best = i;
            best_score = score(times[i], times[0]);
          }
        }
        runtime_->SetBatchConfig(step, candidates[best]);
        selected = true;
      }
      if (!runtime_->select_tail_scalar() || large || !has_conv_tail) continue;
      // conv_tail with a channel per work item, see scalar_program().
      Executor executor(*graph_, max_batch_size_);
      const auto times = measure(
          [&](int scalar) { runtime_->SetTailScalar(step, scalar != 0); }, 2,
          [&](size_t) { return &executor; });
      if (verbose) {
        CERR << "OpenCL tuner: " << label.str() << "conv_tail with vectors "
             << describe(times[0]) << ", with single channels "
             << describe(times[1]);
      }
      runtime_->SetTailScalar(step, score(times[1], times[0]) < 0.99);
      selected = true;
    }
    if (!selected) return;
    runtime_->SaveBatchConfigs();
    CERR << "OpenCL: gemm tiles after timing them in the network:";
    runtime_->LogBatchConfigs();
    runtime_->LogTailScalar();
  }

  // The median time of some evaluations of @n positions.
  double MedianEvaluation(Executor* executor, int n) {
    // Seven runs after two that do not count, fewer where that would take
    // more than a third of a second or so.
    const double first = TimeEvaluation(executor, n);
    const int runs = first > 0.1 ? 3 : first > 0.04 ? 5 : 7;
    if (first <= 0.1) TimeEvaluation(executor, n);
    std::vector<double> times(runs);
    for (double& time : times) time = TimeEvaluation(executor, n);
    std::nth_element(times.begin(), times.begin() + runs / 2, times.end());
    return times[runs / 2];
  }

  // The minibatch to suggest to the search on a GPU: the largest batch that
  // the device evaluates in about a third of a second, at most
  // kMaxSuggestedBatch. Larger batches would give more nodes per second,
  // but a search that seldom hears from the network plays worse. How fast
  // the device is with this network is measured, OpenCL has no way to
  // tell: two batch sizes, one twice the other, are timed, small enough to
  // take well under a second in all.
  int MeasureMinibatch(std::string* description) {
    constexpr double kTargetSeconds = 0.33;
    constexpr double kBudgetSeconds = 0.16;
    constexpr int kMaxSuggestedBatch = 256;
    constexpr int kMinSuggestedBatch = 4;
    std::unique_ptr<Executor> own;
    Executor* executor;
    if (queue_) {
      shared_executor_ = std::make_unique<Executor>(*graph_, max_batch_size_);
      executor = shared_executor_.get();
    } else {
      own = std::make_unique<Executor>(*graph_, max_batch_size_);
      executor = own.get();
    }
    const auto time = [&](int n) { return TimeEvaluation(executor, n); };
    // The first evaluation of a size allocates the work buffers and may
    // have the driver generate code, it is not timed.
    time(1);
    const double one = time(1);
    int small = 8;
    while (small > 1 && small * one > kBudgetSeconds) small /= 2;
    small = std::min(small, std::max(1, max_batch_size_ / 2));
    const int large = std::min(2 * small, max_batch_size_);
    time(large);
    const double small_time = std::min(time(small), time(small));
    const double large_time =
        large > small ? std::min(time(large), time(large)) : small_time;
    double per_position = large > small
                              ? (large_time - small_time) / (large - small)
                              : small_time / small;
    if (per_position <= 0.0) per_position = large_time / large;
    const double fixed = std::max(0.0, small_time - small * per_position);
    int batch = kMaxSuggestedBatch;
    if (per_position * kMaxSuggestedBatch > kTargetSeconds - fixed) {
      batch =
          std::max(kMinSuggestedBatch,
                   static_cast<int>((kTargetSeconds - fixed) / per_position));
      if (batch >= 16) batch -= batch % 8;
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << " (" << small
        << " positions took " << small_time * 1e3 << " ms, " << large << " "
        << large_time * 1e3 << " ms)";
    *description = out.str();
    return batch;
  }

  // Evaluates the requests of @group, @total positions, as one batch.
  void RunGroup(const std::vector<Request*>& group, int total) {
    if (!shared_executor_) {
      shared_executor_ = std::make_unique<Executor>(*graph_, max_batch_size_);
    }
    if (group.size() == 1) {
      Run(shared_executor_.get(), *group[0]);
      return;
    }
    merge_io_.masks.clear();
    merge_io_.values.clear();
    for (const Request* member : group) {
      const size_t planes = static_cast<size_t>(member->count) * kInputPlanes;
      merge_io_.masks.insert(merge_io_.masks.end(), member->masks,
                             member->masks + planes);
      merge_io_.values.insert(merge_io_.values.end(), member->values,
                              member->values + planes);
    }
    merge_io_.policy.resize(static_cast<size_t>(total) * kNumOutputPolicy);
    merge_io_.value.resize(static_cast<size_t>(total) * value_size_);
    merge_io_.moves_left.resize(total);
    shared_executor_->Run(total, merge_io_.masks.data(),
                          merge_io_.values.data(), merge_io_.policy.data(),
                          merge_io_.value.data(), value_size_,
                          moves_left_ ? merge_io_.moves_left.data() : nullptr);
    size_t first = 0;
    for (const Request* member : group) {
      const size_t count = member->count;
      std::copy_n(&merge_io_.policy[first * kNumOutputPolicy],
                  count * kNumOutputPolicy, member->policy);
      std::copy_n(&merge_io_.value[first * value_size_], count * value_size_,
                  member->value);
      if (moves_left_) {
        std::copy_n(&merge_io_.moves_left[first], count, member->moves_left);
      }
      first += count;
    }
  }

  // For the "stats" option; called with queue_mutex_ held. @waited is the
  // time the @requests spent between arriving and @start, summed.
  void NoteEvaluation(std::chrono::steady_clock::time_point start,
                      std::chrono::steady_clock::time_point done, int positions,
                      int requests, double waited) {
    if (stats_evaluations_ == 0) stats_first_ = start;
    stats_last_ = done;
    stats_evaluations_++;
    stats_positions_ += positions;
    stats_requests_ += requests;
    if (requests > 1) stats_merged_++;
    stats_busy_ += std::chrono::duration<double>(done - start).count();
    stats_waited_ += waited;
    int bin = 0;
    while (bin + 1 < kStatsBins && positions > (1 << bin)) bin++;
    stats_bins_[bin]++;
  }

  void PrintStats() const {
    if (stats_evaluations_ == 0) return;
    static const char* const kBins[kStatsBins] = {
        "1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129+"};
    const double span =
        std::chrono::duration<double>(stats_last_ - stats_first_).count();
    std::ostringstream out;
    out << std::fixed << std::setprecision(1);
    out << "OpenCL stats: " << stats_evaluations_ << " evaluations of "
        << static_cast<double>(stats_positions_) / stats_evaluations_
        << " positions on average (" << stats_positions_ << " positions, "
        << stats_requests_ << " requests, " << stats_merged_
        << " evaluations of more than one request).\n  evaluations by "
        << "batch size:";
    for (int i = 0; i < kStatsBins; i++) {
      if (stats_bins_[i] == 0) continue;
      out << "  " << kBins[i] << ": " << stats_bins_[i];
    }
    out << "\n  " << stats_busy_ << " s inside evaluations within " << span
        << " s (" << (span > 0.0 ? stats_busy_ / span * 100.0 : 0.0) << "%), "
        << std::setprecision(2) << stats_busy_ * 1e3 / stats_evaluations_
        << " ms per evaluation, " << stats_busy_ * 1e3 / stats_positions_
        << " ms per position";
    if (queue_) {
      out << "; a request waited "
          << stats_waited_ * 1e3 / std::max(1L, stats_requests_)
          << " ms on average for the device";
    }
    out << ".";
    CERR << out.str();
  }

  // Adds an encoder layer operating in place on @x[N * 64][embedding], with
  // @y as a scratch buffer of the same size.
  void AddEncoder(const MultiHeadWeights::EncoderLayer& encoder, int x, int y,
                  int embedding, int heads, float alpha, float eps,
                  ActivationFunction smolgen_act, ActivationFunction ffn_act,
                  cl_mem smolgen_global, size_t smolgen_global_size) {
    Graph& g = *graph_;
    const auto& mha = encoder.mha;
    const int d_model = static_cast<int>(mha.q_b.size());
    if (heads <= 0 || d_model % heads != 0 ||
        mha.k_b.size() != mha.q_b.size() || mha.v_b.size() != mha.q_b.size()) {
      throw Exception("OpenCL: unexpected size of encoder weights.");
    }
    const int depth = d_model / heads;
    const int dff = static_cast<int>(encoder.ffn.dense1_b.size());

    // Smolgen: attention logits bias generated from the whole position. It
    // only needs x, so it is computed first.
    int smolgen_slot = kSlotNone;
    if (mha.has_smolgen) {
      const auto& smolgen = mha.smolgen;
      const int compressed =
          static_cast<int>(smolgen.compress.size()) / embedding;
      const int hidden = static_cast<int>(smolgen.dense1_b.size());
      const int gen_total = static_cast<int>(smolgen.dense2_b.size());
      const int gen = gen_total / heads;
      if (!smolgen_global || gen * heads != gen_total ||
          smolgen_global_size !=
              static_cast<size_t>(gen) * kSquares * kSquares) {
        throw Exception("OpenCL: unexpected size of smolgen weights.");
      }
      // [N * 64][embedding] -> [N * 64][compressed]
      g.Dense(x, kSlotSmolgen1, kSquares, embedding, compressed,
              smolgen.compress, {}, ACTIVATION_NONE);
      // [N][64 * compressed] -> [N][hidden]
      g.Dense(kSlotSmolgen1, kSlotSmolgen2, 1, kSquares * compressed, hidden,
              smolgen.dense1_w, smolgen.dense1_b, smolgen_act);
      g.LayerNorm(kSlotSmolgen2, kSlotSmolgen2, 1, hidden, smolgen.ln1_gammas,
                  smolgen.ln1_betas, 1.0f, 1e-3f, false);
      // [N][hidden] -> [N][heads * gen]
      g.Dense(kSlotSmolgen2, kSlotSmolgen3, 1, hidden, gen_total,
              smolgen.dense2_w, smolgen.dense2_b, smolgen_act);
      g.LayerNorm(kSlotSmolgen3, kSlotSmolgen3, 1, gen_total,
                  smolgen.ln2_gammas, smolgen.ln2_betas, 1.0f, 1e-3f, false);
      // [N * heads][gen] -> [N * heads][64 * 64]
      g.Gemm(kSlotSmolgen3, kSlotSmolgenLogits, heads, gen, kSquares * kSquares,
             smolgen_global, nullptr, ACTIVATION_NONE, gen,
             kSquares * kSquares);
      smolgen_slot = kSlotSmolgenLogits;
    }

    // Queries, keys and values are computed by one layer, side by side.
    g.Dense(x, kSlotHidden, kSquares, embedding, 3 * d_model,
            Concat({&mha.q_w, &mha.k_w, &mha.v_w}),
            Concat({&mha.q_b, &mha.k_b, &mha.v_b}), ACTIVATION_NONE);
    g.Attention(kSlotHidden, smolgen_slot, kSlotAttention, heads, depth);
    g.Dense(kSlotAttention, y, kSquares, d_model, embedding, mha.dense_w,
            mha.dense_b, ACTIVATION_NONE);
    // Skip connection and layer normalization.
    g.LayerNorm(y, x, kSquares, embedding, encoder.ln1_gammas,
                encoder.ln1_betas, alpha, eps, true);

    // Feed-forward network.
    g.Dense(x, kSlotHidden, kSquares, embedding, dff, encoder.ffn.dense1_w,
            encoder.ffn.dense1_b, ffn_act);
    g.Dense(kSlotHidden, y, kSquares, dff, embedding, encoder.ffn.dense2_w,
            encoder.ffn.dense2_b, ACTIVATION_NONE);
    g.LayerNorm(y, x, kSquares, embedding, encoder.ln2_gammas,
                encoder.ln2_betas, alpha, eps, true);
  }

  const NetworkCapabilities capabilities_;
  std::unique_ptr<OpenCLRuntime> runtime_;
  std::unique_ptr<Graph> graph_;
  bool wdl_;
  bool moves_left_;
  int value_size_;
  int max_batch_size_;
  int opt_batch_size_;
  int threads_;

  std::mutex buffers_lock_;
  std::list<std::unique_ptr<IoBuffers>> free_buffers_;

  // See Evaluate().
  bool queue_ = false;
  bool merge_ = false;
  bool stats_ = false;
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<Request*> pending_;
  bool busy_ = false;
  // Only used by the thread that set busy_.
  std::unique_ptr<Executor> shared_executor_;
  struct MergeIo {
    std::vector<uint64_t> masks;
    std::vector<float> values;
    std::vector<float> policy;
    std::vector<float> value;
    std::vector<float> moves_left;
  } merge_io_;

  static constexpr int kStatsBins = 9;
  long stats_evaluations_ = 0;
  long stats_positions_ = 0;
  long stats_requests_ = 0;
  long stats_merged_ = 0;
  double stats_busy_ = 0.0;
  double stats_waited_ = 0.0;
  int stats_bins_[kStatsBins] = {};
  std::chrono::steady_clock::time_point stats_first_;
  std::chrono::steady_clock::time_point stats_last_;
};

OpenCLComputation::OpenCLComputation(OpenCLNetwork* network)
    : network_(network),
      wdl_(network->wdl()),
      moves_left_(network->moves_left()),
      io_(network->AcquireBuffers()) {
  io_->masks.clear();
  io_->values.clear();
}

OpenCLComputation::~OpenCLComputation() {
  network_->ReleaseBuffers(std::move(io_));
}

void OpenCLComputation::ComputeBlocking() {
  if (batch_size_ == 0) return;
  const int value_size = network_->value_size();
  const int max_batch = network_->max_batch_size();
  io_->policy.resize(static_cast<size_t>(batch_size_) * kNumOutputPolicy);
  io_->value.resize(static_cast<size_t>(batch_size_) * value_size);
  if (moves_left_) io_->moves_left.resize(batch_size_);

  for (int start = 0; start < batch_size_; start += max_batch) {
    OpenCLNetwork::Request request;
    request.executor = io_->executor.get();
    request.count = std::min(max_batch, batch_size_ - start);
    request.masks = &io_->masks[static_cast<size_t>(start) * kInputPlanes];
    request.values = &io_->values[static_cast<size_t>(start) * kInputPlanes];
    request.policy =
        &io_->policy[static_cast<size_t>(start) * kNumOutputPolicy];
    request.value = &io_->value[static_cast<size_t>(start) * value_size];
    request.moves_left = moves_left_ ? &io_->moves_left[start] : nullptr;
    network_->Evaluate(&request);
  }

  if (wdl_) {
    // Value softmax is done on the cpu; keep q and d in place of the logits.
    for (int i = 0; i < batch_size_; i++) {
      float* v = &io_->value[3 * i];
      const float m = std::max({v[0], v[1], v[2]});
      const float w = std::exp(v[0] - m);
      const float d = std::exp(v[1] - m);
      const float l = std::exp(v[2] - m);
      const float sum = w + d + l;
      v[0] = (w - l) / sum;
      v[1] = d / sum;
    }
  }
}

template <bool fp16>
std::unique_ptr<Network> MakeOpenCLNetwork(const std::optional<WeightsFile>& w,
                                           const OptionsDict& options) {
  const std::string name = fp16 ? "opencl-fp16" : "opencl";
  if (!w) {
    throw Exception("The " + name + " backend requires a network file.");
  }
  const WeightsFile& weights = *w;
  const auto nf = weights.format().network_format();
  using NF = pblczero::NetworkFormat;
  switch (nf.network()) {
    case NF::NETWORK_CLASSICAL_WITH_HEADFORMAT:
    case NF::NETWORK_SE_WITH_HEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_WITH_HEADFORMAT:
    case NF::NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT:
      break;
    default:
      throw Exception("Network format " +
                      NF::NetworkStructure_Name(nf.network()) +
                      " is not supported by the OpenCL backend.");
  }
  switch (nf.policy()) {
    case NF::POLICY_CLASSICAL:
    case NF::POLICY_CONVOLUTION:
    case NF::POLICY_ATTENTION:
      break;
    default:
      throw Exception("Policy format " + NF::PolicyFormat_Name(nf.policy()) +
                      " is not supported by the OpenCL backend.");
  }
  switch (nf.value()) {
    case NF::VALUE_CLASSICAL:
    case NF::VALUE_WDL:
      break;
    default:
      throw Exception("Value format " + NF::ValueFormat_Name(nf.value()) +
                      " is not supported by the OpenCL backend.");
  }
  switch (nf.moves_left()) {
    case NF::MOVES_LEFT_NONE:
    case NF::MOVES_LEFT_V1:
      break;
    default:
      throw Exception("Moves left head format " +
                      NF::MovesLeftFormat_Name(nf.moves_left()) +
                      " is not supported by the OpenCL backend.");
  }
  switch (nf.default_activation()) {
    case NF::DEFAULT_ACTIVATION_RELU:
    case NF::DEFAULT_ACTIVATION_MISH:
      break;
    default:
      throw Exception("Default activation " +
                      NF::DefaultActivation_Name(nf.default_activation()) +
                      " is not supported by the OpenCL backend.");
  }
  switch (nf.input_embedding()) {
    case NF::INPUT_EMBEDDING_NONE:
    case NF::INPUT_EMBEDDING_PE_MAP:
    case NF::INPUT_EMBEDDING_PE_DENSE:
      break;
    default:
      throw Exception("Input embedding " +
                      NF::InputEmbeddingFormat_Name(nf.input_embedding()) +
                      " is not supported by the OpenCL backend.");
  }
  return std::make_unique<OpenCLNetwork>(weights, options, fp16);
}

REGISTER_NETWORK("opencl", MakeOpenCLNetwork<false>, 100)
REGISTER_NETWORK("opencl-fp16", MakeOpenCLNetwork<true>, 99)

}  // namespace
}  // namespace lczero
