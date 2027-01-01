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

#include "neural/backends/cuda/network_bt6.h"

#include <algorithm>
#include <cmath>
#include <list>
#include <mutex>

#include "neural/backends/cuda/bt6_layers.h"
#include "neural/network_legacy.h"
#include "utils/bit.h"
#include "utils/logging.h"

namespace lczero {
namespace NS_BACKEND {
namespace {

constexpr int kMaxBatch = 1024;
constexpr int kRound = 128;  // larger batches go in rounds of so many positions
constexpr int kLanes = 4;    // batches at a time that everything is meant for
constexpr int kUsualBatch = 32;
// The blocks of a batch begin when the batch before has done so many of its
// own: so the GPU is never without work, and does not have two whole batches in
// its caches.
constexpr int kStartAfter = 4;
// How a thread waits for its batch. Asleep it leaves the processor to others
// for the same speed, but under Windows it spins all the same, or wakes up
// late.
#ifdef _WIN32
constexpr unsigned kWait = 0;
#else
constexpr unsigned kWait = cudaEventBlockingSync;
#endif

template <typename T>
class HostArray {
 public:
  explicit HostArray(size_t count) {
    ReportCUDAErrors(cudaHostAlloc(&p_, count * sizeof(T), 0));
  }
  ~HostArray() { ReportCUDAErrors(cudaFreeHost(p_)); }
  HostArray(const HostArray&) = delete;
  T* get() const { return p_; }

 private:
  T* p_ = nullptr;
};

// What all lanes share: the weights, and what puts their batches in order.
struct Shared {
  Shared(const MultiHeadWeights& weights,
         const std::vector<Bt6Outputs::Policy>& policy,
         const MultiHeadWeights::ValueHead& value,
         const MultiHeadWeights::ValueHead* error, bool moves_left,
         const pblczero::AttentionBodyFormat& format, const std::string& file)
      : outputs(weights, policy, value, error, moves_left),
        inputs(weights, outputs.pair_weights()),
        blocks(weights,
               {format.edge_update_after().begin(),
                format.edge_update_after().end()},
               format.norm_epsilon(), format.embedding_ffn_alpha(), file) {}
  Bt6Outputs outputs;
  Bt6Inputs inputs;
  Bt6Blocks blocks;
  int sms;
  size_t window;        // bytes that a part of the L2 cache can be kept for
  bool graphs;          // or the kernels one by one
  std::mutex mutex;     // for launches
  cudaEvent_t started;  // the last batch has done kStartAfter blocks
};

// The arrays of an evaluation in a workspace.
struct Arrays {
  Arrays(char* workspace, int positions) {
    const int filled = DivUp(positions, 4) * 4;
    const size_t N = filled, M = N * 64;
    char* next = workspace;
    const auto take = [&](auto*& p, size_t count) {
      p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(next);
      next += (count * sizeof(*p) + 255) / 256 * 256;
    };
    // First those of the blocks, side by side, for the L2 cache.
    auto& b = blocks;
    take(b.heads.codes, M * 4096);
    take(b.heads.scale, N * 32 * 4);
    uint8_t* const hidden = reinterpret_cast<uint8_t*>(b.heads.codes);
    b.hidden = {hidden, hidden + M * 512};
    b.hidden8 = {b.heads.codes, reinterpret_cast<float*>(hidden + M * 2048)};
    take(b.logits, N * 32 * 4096);
    take(b.input.codes, M * 1024);
    take(b.input.scale, M * 8);
    uint8_t* const input = reinterpret_cast<uint8_t*>(b.input.codes);
    b.norm = {input, input + M * 512};
    take(b.attention.codes, M * 512);
    take(b.attention.scales, M * 64);
    take(b.edge.codes, N * 4096 * 4);
    take(b.edge.scale, N * 16);
    take(b.list.pairs, N * kBt6MaxPairs);
    take(b.list.deltas, N * kBt6MaxPairs * 2);
    take(b.list.end, N * 8);
    take(b.r, M * 1024);
    take(b.e, N * 4096 * 16);
    char* scratch;
    take(scratch, Bt6EdgeScratchBytes(std::min(filled, Bt6Blocks::kEdgePiece)));
    b.edge_scratch = scratch;
    take(b.parts, M * 8);
    take(b.rows, M);
    for (auto& p : b.offsets) take(p, M);
    window = next - workspace;
    take(masks, N * kInputPlanes);
    take(values, N * kInputPlanes);
    take(bits, Bt6Inputs::BitsSize(filled));
    take(pairs, N * 4096);
    take(outputs.embedding.policy, (M + 256) * 512);
    take(outputs.embedding.value, M * 128 * 2);
    take(outputs.embedding.moves, M * 8);
    take(outputs.query, (M + 256) * 512);
    take(outputs.sums, N * 66 * 128);
    take(numbers, N * 5);
    take(policy, N * kNumOutputPolicy);
    bytes = next - workspace;
  }
  Bt6Blocks::Arrays blocks;
  uint64_t *masks, *bits;
  half* values;
  float* pairs;  // the pair stream's part of the policy
  Bt6Outputs::Arrays outputs;
  half *numbers, *policy;
  size_t window, bytes;
};

// What a batch needs on the way: memory of the host and of the GPU, streams and
// a graph for each number of positions.
class Lane {
 public:
  explicit Lane(Shared* net)
      : masks(kMaxBatch * kInputPlanes),
        values(kMaxBatch * kInputPlanes),
        numbers(kMaxBatch * 5),
        policy(kMaxBatch * kNumOutputPolicy),
        net_(*net),
        workspace_(Allocate<char>(Arrays(nullptr, kRound).bytes)),
        graphs_(kMaxBatch + 1) {
    ReportCUDAErrors(
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    ReportCUDAErrors(
        cudaEventCreateWithFlags(&done_, cudaEventDisableTiming | kWait));
  }
  ~Lane() {
    for (cudaGraphExec_t graph : graphs_) {
      if (graph) ReportCUDAErrors(cudaGraphExecDestroy(graph));
    }
    ReportCUDAErrors(cudaEventDestroy(done_));
    ReportCUDAErrors(cudaStreamDestroy(stream_));
  }

  // Evaluates the first N positions of the arrays below.
  void Evaluate(int N) {
    {
      std::lock_guard<std::mutex> lock(net_.mutex);
      if (net_.graphs) {
        Capture(N);
        ReportCUDAErrors(cudaGraphLaunch(graphs_[N], stream_));
      } else {
        Launch(N, false);
      }
    }
    ReportCUDAErrors(cudaEventSynchronize(done_));
  }
  // Makes the graph for N positions if there is none.
  void Capture(int N) {
    if (graphs_[N]) return;
    cudaGraph_t graph;
    ReportCUDAErrors(
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    Launch(N, true);
    ReportCUDAErrors(cudaStreamEndCapture(stream_, &graph));
    ReportCUDAErrors(
        cudaGraphInstantiate(&graphs_[N], graph, nullptr, nullptr, 0));
    ReportCUDAErrors(cudaGraphDestroy(graph));
    ReportCUDAErrors(cudaGraphUpload(graphs_[N], stream_));
  }

  HostArray<uint64_t> masks;  // [kMaxBatch, 112]
  HostArray<half> values;     // [kMaxBatch, 112]
  HostArray<half> numbers;    // [kMaxBatch, 5], see Bt6OutputsLast()
  HostArray<half> policy;     // [kMaxBatch, 1858]

 private:
  void Launch(int N, bool capture) {
    for (int first = 0; first < N; first += kRound) {
      const int n = std::min(kRound, N - first);
      const Arrays a(workspace_.get(), n);
      UseWindow(a.window);
      Bt6CopyBytes(a.masks, masks.get() + first * kInputPlanes,
                   n * kInputPlanes * sizeof(uint64_t), stream_);
      Bt6CopyBytes(a.values, values.get() + first * kInputPlanes,
                   n * kInputPlanes * sizeof(half), stream_);
      board_.Fork(stream_);
      net_.inputs.EvalPlanes(n, a.masks, a.values, a.bits, a.blocks.r, stream_);
      net_.inputs.EvalBoard(n, a.masks, a.blocks.list, a.blocks.e,
                            a.blocks.edge, a.pairs, board_);
      // Smaller tiles make a kernel faster if there are SMs for all of them,
      // and cost up to 30% more SM time: a gain for few positions only.
      const float per_sm = static_cast<float>(N) * kLanes / net_.sms;
      const float share = per_sm <= 0.22f   ? 1.0f
                          : per_sm <= 0.33f ? 0.5f
                                            : 0.0f;
      net_.blocks.EvalEmbedding(n, a.blocks, stream_);
      board_.Join(stream_);
      if (first == 0) {
        ReportCUDAErrors(cudaStreamWaitEvent(
            stream_, net_.started, capture ? cudaEventWaitExternal : 0));
      }
      for (int i = 0; i < net_.blocks.size(); ++i) {
        net_.blocks.EvalBlock(i, n, a.blocks, share, edges_, stream_);
        if (i + 1 == kStartAfter && first + n == N)
          Record(net_.started, capture);
      }
      net_.blocks.EvalNorm(n, a.blocks, stream_);
      net_.outputs.Eval(n, DivUp(n, 4) * 4, a.blocks.r, a.pairs, a.outputs,
                        a.policy, a.numbers, side_, stream_);
      Bt6CopyBytes(numbers.get() + first * 5, a.numbers, n * 5 * sizeof(half),
                   side_);
      Bt6CopyBytes(policy.get() + first * kNumOutputPolicy, a.policy,
                   n * kNumOutputPolicy * sizeof(half), stream_);
      side_.Join(stream_);
    }
    Record(done_, capture);
  }
  // Between batches, or for the host: in a graph it is an event from outside.
  void Record(cudaEvent_t event, bool capture) {
    ReportCUDAErrors(cudaEventRecordWithFlags(
        event, stream_, capture ? cudaEventRecordExternal : 0));
  }
  // Keeps the first bytes of the workspace in the persisting part of the L2
  // cache. Outside of that part the cache holds only about a third of its size
  // as data that differ from the memory, and writes back what is beyond.
  void UseWindow(size_t bytes) {
    cudaStreamAttrValue window = {};
    window.accessPolicyWindow.base_ptr = workspace_.get();
    window.accessPolicyWindow.num_bytes = bytes <= net_.window ? bytes : 0;
    window.accessPolicyWindow.hitRatio = 1.0f;
    window.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    window.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    for (const cudaStream_t s : {stream_, cudaStream_t(board_),
                                 cudaStream_t(edges_), cudaStream_t(side_)}) {
      ReportCUDAErrors(cudaStreamSetAttribute(
          s, cudaStreamAttributeAccessPolicyWindow, &window));
    }
  }

  Shared& net_;
  DevicePtr<char> workspace_;
  cudaStream_t stream_;
  SideStream board_, edges_, side_;
  cudaEvent_t done_;
  std::vector<cudaGraphExec_t> graphs_;
};

class Bt6Network : public Network {
 public:
  Bt6Network(const WeightsFile& file, const OptionsDict& options);
  ~Bt6Network() {
    lanes_.clear();
    ReportCUDAErrors(cudaEventDestroy(net_->started));
  }
  const NetworkCapabilities& GetCapabilities() const override {
    return capabilities_;
  }
  int GetThreads() const override { return kLanes; }
  int GetMiniBatchSize() const override { return kUsualBatch; }
  int GetPreferredBatchStep() const override { return 4; }
  std::unique_ptr<NetworkComputation> NewComputation() override;

  bool has_error() const { return capabilities_.has_err; }
  // There are as many lanes as computations at the same time.
  std::unique_ptr<Lane> TakeLane() {
    std::lock_guard<std::mutex> lock(lanes_mutex_);
    if (lanes_.empty()) return std::make_unique<Lane>(net_.get());
    std::unique_ptr<Lane> lane = std::move(lanes_.front());
    lanes_.pop_front();
    return lane;
  }
  void GiveBack(std::unique_ptr<Lane> lane) {
    std::lock_guard<std::mutex> lock(lanes_mutex_);
    lanes_.push_front(std::move(lane));
  }

 private:
  NetworkCapabilities capabilities_;
  const int gpu_;
  std::unique_ptr<Shared> net_;
  std::mutex lanes_mutex_;
  std::list<std::unique_ptr<Lane>> lanes_;  // those that are free
};

class Bt6Computation : public NetworkComputation {
 public:
  explicit Bt6Computation(Bt6Network* network)
      : network_(network), lane_(network->TakeLane()) {}
  ~Bt6Computation() { network_->GiveBack(std::move(lane_)); }

  void AddInput(InputPlanes&& input) override {
    if (size_ == kMaxBatch) throw Exception("Too many positions in a batch.");
    uint64_t* masks = lane_->masks.get() + size_ * kInputPlanes;
    half* values = lane_->values.get() + size_ * kInputPlanes;
    for (int p = 0; p < kInputPlanes; ++p) {
      masks[p] = input[p].mask;
      values[p] = bit_cast<half>(FP32toFP16(input[p].value));
    }
    ++size_;
  }
  void ComputeBlocking() override {
    if (size_ == 0) return;
    lane_->Evaluate(size_);
    values_.resize(size_);
    for (int i = 0; i < size_; ++i) {
      float w = Number(i, 0), d = Number(i, 1), l = Number(i, 2);
      const float most = std::max({w, d, l});
      w = std::exp(w - most);
      d = std::exp(d - most);
      l = std::exp(l - most);
      const float sum = w + d + l;
      values_[i] = {w / sum - l / sum, d / sum};
    }
  }
  int GetBatchSize() const override { return size_; }
  float GetQVal(int sample) const override { return values_[sample].q; }
  float GetDVal(int sample) const override { return values_[sample].d; }
  float GetPVal(int sample, int move_id) const override {
    return ToFloat(lane_->policy.get()[sample * kNumOutputPolicy + move_id]);
  }
  float GetMVal(int sample) const override { return Number(sample, 4); }
  float GetEVal(int sample) const override {
    return network_->has_error() ? Number(sample, 3) : 0.0f;
  }

 private:
  struct Value {
    float q, d;
  };
  static float ToFloat(half x) { return FP16toFP32(bit_cast<uint16_t>(x)); }
  float Number(int sample, int i) const {
    return ToFloat(lane_->numbers.get()[sample * 5 + i]);
  }

  Bt6Network* const network_;
  std::unique_ptr<Lane> lane_;
  int size_ = 0;
  std::vector<Value> values_;
};

std::unique_ptr<NetworkComputation> Bt6Network::NewComputation() {
  // The threads of a search are not those that made the network.
  ReportCUDAErrors(cudaSetDevice(gpu_));
  return std::make_unique<Bt6Computation>(this);
}

template <typename Heads>
const typename Heads::mapped_type& Head(const Heads& heads,
                                        const std::string& name) {
  const auto head = heads.find(name);
  if (head == heads.end()) throw Exception("The network has no head " + name);
  return head->second;
}

// The policy head and the heads that are blended with it, with their weights:
// policy_head=<name>, policy_blend_<name>=<weight> as for other networks
// (network_cuda.cc). Without any of these options what plays best with
// BT6-1024x24x32h-swa-7000000.
std::vector<Bt6Outputs::Policy> PolicyHeads(const MultiHeadWeights& weights,
                                            const OptionsDict& options) {
  std::vector<std::pair<std::string, float>> blend;
  for (const auto& head : weights.policy_heads) {
    const std::string key = "policy_blend_" + head.first;
    float weight = 0.0f;
    if (options.Exists<int>(key))
      weight = static_cast<float>(options.Get<int>(key));
    if (options.Exists<float>(key)) weight = options.Get<float>(key);
    if (weight != 0.0f) blend.emplace_back(head.first, weight);
  }
  std::sort(blend.begin(), blend.end());
  std::string selected = options.GetOrDefault<std::string>("policy_head", "");
  if (selected.empty() && blend.empty() &&
      weights.policy_heads.contains("grill") &&
      weights.policy_heads.contains("optimistic")) {
    selected = "grill";
    blend = {{"optimistic", 0.5685f}};
  }
  if (selected.empty()) selected = "vanilla";

  std::vector<Bt6Outputs::Policy> heads = {
      {&Head(weights.policy_heads, selected), 1.0f}};
  float sum = 0.0f;
  for (const auto& [name, weight] : blend) {
    if (weight < 0.0f || weight > 1.0f || name == selected) {
      throw Exception("policy_blend_" + name +
                      " is between 0 and 1, and not for the policy_head.");
    }
    sum += weight;
  }
  for (const auto& [name, weight] : blend) {
    heads.push_back({&Head(weights.policy_heads, name),
                     sum > 1.0f ? weight / sum : weight});
    heads[0].weight -= heads.back().weight;
  }
  heads[0].weight = std::max(0.0f, heads[0].weight);
  return heads;
}

Bt6Network::Bt6Network(const WeightsFile& file, const OptionsDict& options)
    : capabilities_{file.format().network_format().input(),
                    file.format().network_format().output(),
                    file.format().network_format().moves_left()},
      gpu_(options.GetOrDefault<int>("gpu", 0)) {
  using NF = pblczero::NetworkFormat;
  const auto& format = file.format().network_format();
  const auto& bt6 = format.attention_body();
  if (format.value() != NF::VALUE_WDL ||
      format.default_activation() != NF::DEFAULT_ACTIVATION_MISH ||
      format.ffn_activation() != NF::ACTIVATION_GLU ||
      format.input_embedding() != NF::INPUT_EMBEDDING_PE_DENSE ||
      !bt6.prenorm() || !bt6.triplet_path() ||
      (bt6.has_residual_alpha() && bt6.residual_alpha() != 1.0f) ||
      bt6.output_gate_scale() != 2.0f || bt6.edge_gate_scale() != 2.0f) {
    throw Exception("nvfp4_file does not support this kind of network.");
  }
  ReportCUDAErrors(cudaSetDevice(gpu_));
  cudaDeviceProp gpu;
  ReportCUDAErrors(cudaGetDeviceProperties(&gpu, gpu_));
  CERR << "GPU: " << gpu.name;
  if (gpu.major != 12 || gpu.minor != 0) {
    throw Exception("nvfp4_file needs a GPU with compute capability 12.0.");
  }
  // As much of the L2 cache as possible keeps what it is told to.
  ReportCUDAErrors(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                                      gpu.persistingL2CacheMaxSize));

  const MultiHeadWeights weights(file.weights());
  const std::string value_head =
      options.GetOrDefault<std::string>("value_head", "winner");
  const auto& value = Head(weights.value_heads, value_head);
  // The error of the value belongs to another value head.
  const auto error = weights.value_heads.find(
      options.GetOrDefault<std::string>("error_head", "st"));
  capabilities_.has_err = error != weights.value_heads.end() &&
                          error->second.ip_val_err_b.size() == 1;
  net_ = std::make_unique<Shared>(
      weights, PolicyHeads(weights, options), value,
      capabilities_.has_err ? &error->second : nullptr,
      capabilities_.has_mlh(), bt6,
      options.GetOrDefault<std::string>("nvfp4_file", ""));
  net_->sms = gpu.multiProcessorCount;
  net_->window = gpu.accessPolicyMaxWindowSize;
  // The kernels of a graph run side by side. With such graphs, drivers older
  // than 620 (CUDA 13.5) can crash when another process uses the GPU.
  int driver;
  ReportCUDAErrors(cudaDriverGetVersion(&driver));
  net_->graphs = driver >= 13050;
  if (!net_->graphs) {
    CERR << "WARNING: no CUDA graphs with this driver, which could crash with "
            "them. Update it to 620 or newer.";
  }
  ReportCUDAErrors(
      cudaEventCreateWithFlags(&net_->started, cudaEventDisableTiming));
  for (int i = 0; i < kLanes; ++i) {
    auto lane = std::make_unique<Lane>(net_.get());
    for (int n = 1; n <= kUsualBatch && net_->graphs; ++n) lane->Capture(n);
    lanes_.push_back(std::move(lane));
  }
}

}  // namespace
}  // namespace NS_BACKEND

std::unique_ptr<Network> MakeBt6Network(const WeightsFile& weights,
                                        const OptionsDict& options) {
  return std::make_unique<NS_BACKEND::Bt6Network>(weights, options);
}

}  // namespace lczero
