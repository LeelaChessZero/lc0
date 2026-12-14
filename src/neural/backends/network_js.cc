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

#include <cstdint>
#include <emscripten.h>
#include <memory>
#include <string_view>
#include <vector>

#include "neural/factory.h"
#include "neural/loader.h"
#include "neural/network.h"
#include "neural/onnx/converter.h"
#include "utils/bititer.h"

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

int CreateJSNetwork(const pblczero::OnnxModel& onnx) {
  const std::string input(onnx.input_planes());
  const std::string wdl(onnx.output_wdl());
  const std::string value(onnx.output_value());
  const std::string policy(onnx.output_policy());
  const std::string mlh(onnx.output_mlh());
  const auto model = onnx.model();
  return lc0web_network(model.data(), model.size(),
                        static_cast<int>(onnx.data_type()), input.c_str(),
                        wdl.c_str(), value.c_str(), policy.c_str(),
                        mlh.c_str());
}

class JSComputation : public NetworkComputation {
 public:
  explicit JSComputation(int network_id) : network_id_(network_id) {}
  void AddInput(InputPlanes&& input) override;
  int GetBatchSize() const override { return batch_size_; }
  void ComputeBlocking() override;
  float GetQVal(int sample) const override { return q_[sample]; }
  float GetDVal(int sample) const override { return d_[sample]; }
  float GetPVal(int sample, int move_id) const override {
    return policy_[static_cast<size_t>(sample) * kPolicySize + move_id];
  }
  float GetMVal(int sample) const override { return m_[sample]; }

 private:
  int network_id_;
  int batch_size_ = 0;
  std::vector<float> input_, q_, d_, m_, policy_;
};

class JSNetwork : public Network {
 public:
  JSNetwork(const pblczero::OnnxModel& onnx,
            const NetworkCapabilities& capabilities);
  ~JSNetwork() override;
  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }
  std::unique_ptr<NetworkComputation> NewComputation() override;
  bool IsCpu() const override;
 private:
  int id_;
  NetworkCapabilities capabilities_;
};

std::unique_ptr<Network> MakeJSNetwork(const std::optional<WeightsFile>& w,
                                       const OptionsDict& opts) {
  (void)opts;
  if (!w) {
    throw Exception("The JS backend requires a network file.");
  }

  const auto& format = w->format();
  NetworkCapabilities capabilities = {
      format.network_format().input(),
      format.network_format().output(),
      format.network_format().moves_left(),
  };

  if (w->has_onnx_model()) {
    return std::make_unique<JSNetwork>(w->onnx_model(), capabilities);
  }

  WeightsToOnnxConverterOptions onnx_options;
  onnx_options.alt_mish = true;
  onnx_options.alt_selu = true;

  auto weights = ConvertWeightsToOnnx(*w, onnx_options);
  return std::make_unique<JSNetwork>(weights.onnx_model(), capabilities);
}

void JSComputation::AddInput(InputPlanes&& input) {
  const size_t base = input_.size();
  input_.resize(base + static_cast<size_t>(kInputPlanes) * kSquares);

  float* out = input_.data() + base;
  for (const auto& plane : input) {
    for (const int sq : IterateBits(plane.mask)) {
      out[sq] = plane.value;
    }
    out += kSquares;
  }
  ++batch_size_;
}

void JSComputation::ComputeBlocking() {
  q_.resize(batch_size_);
  d_.resize(batch_size_);
  m_.resize(batch_size_);
  policy_.resize(static_cast<size_t>(batch_size_) * kPolicySize);
  lc0web_compute(network_id_, input_.data(), batch_size_, q_.data(),
                 d_.data(), policy_.data(), m_.data());
}

bool JSNetwork::IsCpu() const { return lc0web_is_cpu(id_); }

std::unique_ptr<NetworkComputation> JSNetwork::NewComputation() {
  return std::make_unique<JSComputation>(id_);
}

JSNetwork::JSNetwork(const pblczero::OnnxModel& onnx,
                     const NetworkCapabilities& capabilities)
    : id_(CreateJSNetwork(onnx)), capabilities_(capabilities) {}

JSNetwork::~JSNetwork() {
  lc0web_remove(id_);
}

REGISTER_NETWORK("js", MakeJSNetwork, 1000)

}  // namespace
}  // namespace lczero