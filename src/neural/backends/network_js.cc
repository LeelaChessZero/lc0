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
#include <cstdint>
#include <emscripten.h>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "neural/backend.h"
#include "neural/encoder.h"
#include "neural/loader.h"
#include "neural/network.h"
#include "neural/onnx/converter.h"
#include "neural/register.h"
#include "neural/shared_params.h"
#include "utils/atomic_vector.h"
#include "utils/bititer.h"
#include "utils/exception.h"
#include "utils/fastmath.h"

namespace lczero {
namespace {

constexpr int kSquares = 64;
constexpr int kPolicySize = 1858;

extern "C" {

EM_JS(int, lc0web_is_cpu, (int id), { return globalThis.lc0web_is_cpu(id) });
EM_JS(int, lc0web_remove, (int id), { return globalThis.lc0web_remove(id) });
EM_ASYNC_JS(int, lc0web_network,
            (const char* data, size_t length, int data_type, const char* input,
             const char* wdl, const char* value, const char* policy,
             const char* mlh),
            { return globalThis.lc0web_network(data, length, data_type,
                  UTF8ToString(input), UTF8ToString(wdl), UTF8ToString(value),
                  UTF8ToString(policy), UTF8ToString(mlh));
            });
EM_ASYNC_JS(void, lc0web_compute,
            (int network_id, const float* input, int batch, float* q, float* d,
             float* policy, float* m),
            { return globalThis.lc0web_compute(network_id, input, batch, q, d,
                                               policy, m) });

}

int CreateJSNetwork(const WeightsFile& w) {
  std::optional<WeightsFile> converted;
  const pblczero::OnnxModel* onnx;
  if (w.has_onnx_model()) {
    onnx = &w.onnx_model();
  } else {
    WeightsToOnnxConverterOptions onnx_options;
    onnx_options.alt_mish = true;
    onnx_options.alt_selu = true;
    converted = ConvertWeightsToOnnx(w, onnx_options);
    onnx = &converted->onnx_model();
  }

  const std::string input(onnx->input_planes());
  const std::string wdl(onnx->output_wdl());
  const std::string value(onnx->output_value());
  const std::string policy(onnx->output_policy());
  const std::string mlh(onnx->output_mlh());
  const auto model = onnx->model();
  return lc0web_network(model.data(), model.size(),
                        static_cast<int>(onnx->data_type()), input.c_str(),
                        wdl.c_str(), value.c_str(), policy.c_str(),
                        mlh.c_str());
}

FillEmptyHistory EncodeHistoryFill(const std::string& history_fill) {
  if (history_fill == "fen_only") return FillEmptyHistory::FEN_ONLY;
  if (history_fill == "always") return FillEmptyHistory::ALWAYS;
  return FillEmptyHistory::NO;
}

class JSBackend : public Backend {
 public:
  JSBackend(const WeightsFile& w, const OptionsDict& options)
      : id_(CreateJSNetwork(w)),
        backend_opts_(
            options.Get<std::string>(SharedBackendParams::kBackendOptionsId)),
        weights_path_(
            options.Get<std::string>(SharedBackendParams::kWeightsId)) {
    UpdateConfiguration(options);
    const auto& nf = w.format().network_format();
    const NetworkCapabilities caps = {nf.input(), nf.output(),
                                      nf.moves_left()};
    input_format_ = caps.input_format;
    attrs_ = BackendAttributes{
        .has_mlh = caps.has_mlh(),
        .has_wdl = caps.has_wdl(),
        .runs_on_cpu = lc0web_is_cpu(id_) != 0,
        .suggested_num_search_threads = 1,
        .recommended_batch_size = 256,
        .maximum_batch_size = 1024,
    };
  }
  ~JSBackend() override { lc0web_remove(id_); }

  BackendAttributes GetAttributes() const override { return attrs_; }
  std::unique_ptr<BackendComputation> CreateComputation() override;

  UpdateConfigurationResult UpdateConfiguration(
      const OptionsDict& options) override {
    Backend::UpdateConfiguration(options);
    if (backend_opts_ !=
        options.Get<std::string>(SharedBackendParams::kBackendOptionsId)) {
      return NEED_RESTART;
    }
    if (weights_path_ !=
        options.Get<std::string>(SharedBackendParams::kWeightsId)) {
      return NEED_RESTART;
    }
    softmax_policy_temperature_ =
        1.0f / options.Get<float>(SharedBackendParams::kPolicySoftmaxTemp);
    fill_empty_history_ = EncodeHistoryFill(
        options.Get<std::string>(SharedBackendParams::kHistoryFill));
    return UPDATE_OK;
  }

 private:
  int id_;
  BackendAttributes attrs_;
  pblczero::NetworkFormat::InputFormat input_format_;
  float softmax_policy_temperature_;
  FillEmptyHistory fill_empty_history_;
  const std::string backend_opts_;
  const std::string weights_path_;

  friend class JSComputation;
};

class JSComputation : public BackendComputation {
 public:
    explicit JSComputation(JSBackend* backend)
      : backend_(backend),
        entries_(backend->attrs_.maximum_batch_size) {}

  size_t UsedBatchSize() const override { return entries_.size(); }

  AddInputResult AddInput(const EvalPosition& pos,
                          EvalResultPtr result) override {
    int transform;
    InputPlanes planes =
        EncodePositionForNN(backend_->input_format_, pos.pos, 8,
                            backend_->fill_empty_history_, &transform);
    entries_.emplace_back(
        Entry{std::move(planes),
              MoveList(pos.legal_moves.begin(), pos.legal_moves.end()), result,
              transform});
    return ENQUEUED_FOR_EVAL;
  }

  void ComputeBlocking() override {
    const int batch = static_cast<int>(entries_.size());
    if (batch == 0) return;
    input_.assign(static_cast<size_t>(batch) * kInputPlanes * kSquares, 0.0f);
    float* out = input_.data();
    for (const Entry& entry : entries_) {
      for (const auto& plane : entry.input) {
        for (const int sq : IterateBits(plane.mask)) out[sq] = plane.value;
        out += kSquares;
      }
    }
    q_.resize(batch);
    d_.resize(batch);
    m_.resize(batch);
    policy_.resize(static_cast<size_t>(batch) * kPolicySize);
    lc0web_compute(backend_->id_, input_.data(), batch, q_.data(), d_.data(),
                   policy_.data(), m_.data());

    for (int i = 0; i < batch; ++i) {
      const EvalResultPtr& result = entries_[i].result;
      if (result.q) *result.q = q_[i];
      if (result.d) *result.d = d_[i];
      if (result.m) *result.m = m_[i];
      if (!result.p.empty()) SoftmaxPolicy(result.p, i);
    }
  }

 private:
  struct Entry {
    InputPlanes input;
    MoveList legal_moves;
    EvalResultPtr result;
    int transform;
  };

  void SoftmaxPolicy(std::span<float> dst, int idx) {
    const float* src = policy_.data() + static_cast<size_t>(idx) * kPolicySize;
    const Entry& entry = entries_[idx];
    size_t counter = 0;
    float max_p = -std::numeric_limits<float>::infinity();
    for (const Move& move : entry.legal_moves) {
      max_p = std::max(
          max_p, dst[counter++] = src[MoveToNNIndex(move, entry.transform)]);
    }
    const float temperature = backend_->softmax_policy_temperature_;
    float total = 0.0f;
    for (float& val : dst) {
      val = FastExp((val - max_p) * temperature);
      total += val;
    }
    const float scale = total > 0.0f ? 1.0f / total : 1.0f;
    for (float& val : dst) val *= scale;
  }

  JSBackend* backend_;
  std::vector<float> input_, q_, d_, m_, policy_;
  AtomicVector<Entry> entries_;
};

std::unique_ptr<BackendComputation> JSBackend::CreateComputation() {
  return std::make_unique<JSComputation>(this);
}

class JSBackendFactory : public BackendFactory {
 public:
  int GetPriority() const override { return 1000; }
  std::string_view GetName() const override { return "js"; }
  std::unique_ptr<Backend> Create(const OptionsDict& options) override {
    OptionsDict backend_options;
    backend_options.AddSubdictFromString(
        options.Get<std::string>(SharedBackendParams::kBackendOptionsId));
    std::optional<WeightsFile> weights =
        LoadWeights(options.Get<std::string>(SharedBackendParams::kWeightsId));
    if (!weights) throw Exception("The JS backend requires a network file.");
    backend_options.CheckAllOptionsRead(std::string(GetName()));
    return std::make_unique<JSBackend>(*weights, options);
  }
};

REGISTER_BACKEND(JSBackendFactory)

}  // namespace
}  // namespace lczero