/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2021-2026 The LCZero Authors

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

#include <rknn_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "neural/backend.h"
#include "neural/encoder.h"
#include "neural/network.h"
#include "neural/register.h"
#include "neural/shared_params.h"
#include "utils/atomic_vector.h"
#include "utils/bititer.h"
#include "utils/exception.h"
#include "utils/fastmath.h"

namespace lczero {
namespace {

constexpr uint32_t kPolicySize = 1858;
constexpr size_t kInputSize = kInputPlanes * 64;
constexpr uint32_t kOutputCount = 3;
constexpr size_t kMaxBatchSize = 1024;

void CheckRknn(int ret, const char* operation) {
  if (ret != RKNN_SUCC) {
    throw Exception(std::string("RKNN error in ") + operation + ": " +
                    std::to_string(ret));
  }
}

// All supported encodings share the same tensor dimensions. Use the
// original network's format name as printed by lc0 describenet.
pblczero::NetworkFormat::InputFormat ParseInputFormat(const std::string& name) {
  using Format = pblczero::NetworkFormat;
  for (const auto format : Format::InputFormat_AllValues) {
    if (format != Format::INPUT_UNKNOWN &&
        Format::InputFormat_Name(format) == name) {
      return format;
    }
  }
  throw Exception("Unknown RKNN input_format: " + name);
}

FillEmptyHistory ParseHistoryFill(const std::string& value) {
  if (value == "no") return FillEmptyHistory::NO;
  if (value == "fen_only") return FillEmptyHistory::FEN_ONLY;
  if (value == "always") return FillEmptyHistory::ALWAYS;

  throw Exception("Unknown history-fill value: " + value);
}

class RknnComputation;

class RknnBackend final : public Backend {
 public:
  explicit RknnBackend(const OptionsDict& options)
      : weights_path_(
            options.Get<std::string>(SharedBackendParams::kWeightsId)),
        backend_opts_(
            options.Get<std::string>(SharedBackendParams::kBackendOptionsId)) {
    if (weights_path_ == SharedBackendParams::kAutoDiscover ||
        weights_path_ == SharedBackendParams::kEmbed || weights_path_.empty()) {
      throw Exception("RKNN backend requires an explicit .rknn model path.");
    }

    OptionsDict opts;
    opts.AddSubdictFromString(backend_opts_);
    const int core = opts.GetOrDefault<int>("core", -1);
    input_format_ = ParseInputFormat(opts.GetOrDefault<std::string>(
        "input_format", "INPUT_CLASSICAL_112_PLANE"));
    opts.CheckAllOptionsRead("rknn");
    if (core < -1 || core > 2) {
      throw Exception("RKNN core must be -1 (automatic), 0, 1 or 2.");
    }

    UpdateConfiguration(options);

    try {
      InitializeModel(core);
    } catch (...) {
      if (context_ != 0) {
        rknn_destroy(context_);
        context_ = 0;
      }
      throw;
    }
  }

  ~RknnBackend() override {
    std::lock_guard<std::mutex> lock(context_mutex_);
    if (context_ != 0) {
      rknn_destroy(context_);
    }
  }

  BackendAttributes GetAttributes() const override {
    return BackendAttributes{
        .has_mlh = true,
        .has_wdl = true,
        .runs_on_cpu = false,
        .suggested_num_search_threads = 1,
        .recommended_batch_size = 1,
        .maximum_batch_size = static_cast<int>(kMaxBatchSize),
    };
  }

  std::unique_ptr<BackendComputation> CreateComputation() override;

  UpdateConfigurationResult UpdateConfiguration(
      const OptionsDict& options) override {
    Backend::UpdateConfiguration(options);

    if (weights_path_ !=
        options.Get<std::string>(SharedBackendParams::kWeightsId)) {
      return NEED_RESTART;
    }

    if (backend_opts_ !=
        options.Get<std::string>(SharedBackendParams::kBackendOptionsId)) {
      return NEED_RESTART;
    }

    const float temperature =
        options.Get<float>(SharedBackendParams::kPolicySoftmaxTemp);

    if (!(temperature > 0.0f)) {
      throw Exception("Policy softmax temperature must be positive.");
    }

    inv_softmax_temp_ = 1.0f / temperature;

    history_fill_ = ParseHistoryFill(
        options.Get<std::string>(SharedBackendParams::kHistoryFill));

    return UPDATE_OK;
  }

 private:
  void InitializeModel(int core) {
    // With size == 0, RKNN Runtime interprets the pointer as a file path.
    CheckRknn(rknn_init(&context_, const_cast<char*>(weights_path_.c_str()), 0,
                        0, nullptr),
              "rknn_init");

    // Leave scheduling to the runtime unless a specific core was requested.
    // Demux can assign one independent backend to each NPU core.
    if (core >= 0) {
      constexpr rknn_core_mask masks[] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1,
                                          RKNN_NPU_CORE_2};
      CheckRknn(rknn_set_core_mask(context_, masks[core]),
                "rknn_set_core_mask");
    }

    rknn_input_output_num io_num{};

    CheckRknn(
        rknn_query(context_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)),
        "RKNN_QUERY_IN_OUT_NUM");

    if (io_num.n_input != 1 || io_num.n_output != kOutputCount) {
      throw Exception("Unexpected RKNN model input/output count.");
    }

    // Validate the model input.
    rknn_tensor_attr input_attr{};
    input_attr.index = 0;

    CheckRknn(rknn_query(context_, RKNN_QUERY_INPUT_ATTR, &input_attr,
                         sizeof(input_attr)),
              "RKNN_QUERY_INPUT_ATTR");

    if (input_attr.n_dims != 4 || input_attr.dims[0] != 1 ||
        input_attr.dims[1] != 8 || input_attr.dims[2] != 8 ||
        input_attr.dims[3] != kInputPlanes ||
        input_attr.n_elems != kInputSize ||
        input_attr.fmt != RKNN_TENSOR_NHWC) {
      throw Exception(
          "Unexpected RKNN input tensor. "
          "Expected NHWC [1,8,8,112].");
    }

    if (input_attr.type != RKNN_TENSOR_FLOAT16 &&
        input_attr.type != RKNN_TENSOR_FLOAT32) {
      throw Exception("Unsupported RKNN input data type.");
    }

    // Discover output indices by their names.
    policy_output_ = -1;
    wdl_output_ = -1;
    mlh_output_ = -1;

    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      rknn_tensor_attr attr{};
      attr.index = i;

      CheckRknn(
          rknn_query(context_, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)),
          "RKNN_QUERY_OUTPUT_ATTR");

      const std::string name(attr.name);

      if (name == "/output/policy") {
        if (attr.n_elems != kPolicySize || attr.n_dims != 2 ||
            attr.dims[0] != 1 || attr.dims[1] != kPolicySize) {
          throw Exception("Unexpected RKNN policy output shape.");
        }
        policy_output_ = static_cast<int>(i);
      } else if (name == "/output/wdl") {
        if (attr.n_elems != 3 || attr.n_dims != 2 || attr.dims[0] != 1 ||
            attr.dims[1] != 3) {
          throw Exception("Unexpected RKNN WDL output shape.");
        }
        wdl_output_ = static_cast<int>(i);
      } else if (name == "/output/mlh") {
        if (attr.n_elems != 1) {
          throw Exception("Unexpected RKNN MLH output shape.");
        }
        mlh_output_ = static_cast<int>(i);
      }
    }

    if (policy_output_ < 0 || wdl_output_ < 0 || mlh_output_ < 0) {
      throw Exception("Could not identify all RKNN output tensors.");
    }
  }

  rknn_context context_ = 0;
  std::mutex context_mutex_;

  int policy_output_ = -1;
  int wdl_output_ = -1;
  int mlh_output_ = -1;

  const std::string weights_path_;
  const std::string backend_opts_;

  float inv_softmax_temp_ = 1.0f;
  pblczero::NetworkFormat::InputFormat input_format_;
  FillEmptyHistory history_fill_ = FillEmptyHistory::FEN_ONLY;

  friend class RknnComputation;
};

class RknnComputation final : public BackendComputation {
 public:
  explicit RknnComputation(RknnBackend* backend)
      : backend_(backend), entries_(kMaxBatchSize) {}

  size_t UsedBatchSize() const override { return entries_.size(); }

  AddInputResult AddInput(const EvalPosition& pos,
                          EvalResultPtr result) override {
    if (computed_) {
      throw Exception("Cannot add input after RKNN computation.");
    }

    // The RKNN model has physical batch size 1.
    // Multiple inputs are evaluated sequentially in ComputeBlocking().

    if (pos.pos.empty()) {
      throw Exception("RKNN received an empty position history.");
    }

    int transform = 0;

    InputPlanes input =
        EncodePositionForNN(backend_->input_format_, pos.pos, kMoveHistory,
                            backend_->history_fill_, &transform);

    if (input.size() != kInputPlanes) {
      throw Exception("Lc0 produced an unexpected number of input planes.");
    }

    Entry entry;
    entry.input = std::move(input);
    entry.legal_moves.assign(pos.legal_moves.begin(), pos.legal_moves.end());
    entry.result = result;
    entry.transform = transform;

    entries_.emplace_back(std::move(entry));

    return ENQUEUED_FOR_EVAL;
  }

  void ComputeBlocking() override {
    if (computed_) {
      throw Exception("RKNN computation was already executed.");
    }

    computed_ = true;

    std::vector<float> input_nhwc(kInputSize);
    for (const Entry& entry : entries_) {
      std::fill(input_nhwc.begin(), input_nhwc.end(), 0.0f);
      ComputeOne(entry, input_nhwc);
    }
  }

 private:
  struct Entry {
    InputPlanes input;
    std::vector<Move> legal_moves;
    EvalResultPtr result;
    int transform = 0;
  };

  struct OutputsGuard {
    rknn_context context;
    rknn_output* outputs;
    uint32_t count;

    ~OutputsGuard() { rknn_outputs_release(context, count, outputs); }
  };

  void ComputeOne(const Entry& entry, std::span<float> input_nhwc) {
    // Convert Lc0's NCHW planes into RKNN's NHWC layout.
    for (size_t plane_idx = 0; plane_idx < entry.input.size(); ++plane_idx) {
      const InputPlane& plane = entry.input[plane_idx];

      for (int square : IterateBits(plane.mask)) {
        input_nhwc[static_cast<size_t>(square) * kInputPlanes + plane_idx] =
            plane.value;
      }
    }

    rknn_input input{};
    input.index = 0;
    input.buf = input_nhwc.data();
    input.size = static_cast<uint32_t>(input_nhwc.size_bytes());
    input.pass_through = 0;
    input.type = RKNN_TENSOR_FLOAT32;
    input.fmt = RKNN_TENSOR_NHWC;

    // RKNN context is shared by all computations.
    // Protect the complete input -> run -> output sequence.
    std::lock_guard<std::mutex> lock(backend_->context_mutex_);

    CheckRknn(rknn_inputs_set(backend_->context_, 1, &input),
              "rknn_inputs_set");

    CheckRknn(rknn_run(backend_->context_, nullptr), "rknn_run");

    std::array<rknn_output, kOutputCount> outputs{};

    for (uint32_t i = 0; i < kOutputCount; ++i) {
      outputs[i].index = i;
      outputs[i].want_float = 1;
      outputs[i].is_prealloc = 0;
    }

    CheckRknn(rknn_outputs_get(backend_->context_, kOutputCount, outputs.data(),
                               nullptr),
              "rknn_outputs_get");

    OutputsGuard guard{backend_->context_, outputs.data(), kOutputCount};

    const float* policy =
        static_cast<const float*>(outputs[backend_->policy_output_].buf);

    const float* wdl =
        static_cast<const float*>(outputs[backend_->wdl_output_].buf);

    const float* mlh =
        static_cast<const float*>(outputs[backend_->mlh_output_].buf);

    if (!policy || !wdl || !mlh) {
      throw Exception("RKNN returned an empty output buffer.");
    }

    // The exported model already contains WDL softmax.
    if (entry.result.q) {
      *entry.result.q = wdl[0] - wdl[2];
    }

    if (entry.result.d) {
      *entry.result.d = wdl[1];
    }

    if (entry.result.m) {
      *entry.result.m = mlh[0];
    }

    // Convert policy logits into probabilities over legal moves only.
    if (!entry.result.p.empty()) {
      if (entry.result.p.size() != entry.legal_moves.size()) {
        throw Exception("Policy result size does not match legal moves.");
      }

      float max_logit = -std::numeric_limits<float>::infinity();

      size_t i = 0;
      for (const Move& move : entry.legal_moves) {
        const uint16_t index = MoveToNNIndex(move, entry.transform);

        if (index >= kPolicySize) {
          throw Exception("Policy index is outside RKNN output.");
        }

        const float value = policy[index];
        entry.result.p[i++] = value;
        max_logit = std::max(max_logit, value);
      }

      float total = 0.0f;

      for (float& value : entry.result.p) {
        value = FastExp((value - max_logit) * backend_->inv_softmax_temp_);
        total += value;
      }

      if (total > 0.0f) {
        const float scale = 1.0f / total;

        for (float& value : entry.result.p) {
          value *= scale;
        }
      }
    }
  }

  RknnBackend* backend_;
  AtomicVector<Entry> entries_;
  bool computed_ = false;
};

std::unique_ptr<BackendComputation> RknnBackend::CreateComputation() {
  return std::make_unique<RknnComputation>(this);
}

class RknnBackendFactory final : public BackendFactory {
 public:
  int GetPriority() const override { return 0; }

  std::string_view GetName() const override { return "rknn"; }

  std::unique_ptr<Backend> Create(const OptionsDict& options) override {
    return std::make_unique<RknnBackend>(options);
  }
};

REGISTER_BACKEND(RknnBackendFactory)

}  // namespace
}  // namespace lczero
