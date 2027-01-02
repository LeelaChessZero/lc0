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

#include "neural/backends/opencl/opencl_graph.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <mutex>
#include <sstream>

#include "neural/backends/shared/winograd_filter.h"
#include "neural/network.h"
#include "utils/exception.h"
#include "utils/logging.h"

namespace lczero {
namespace opencl_backend {

namespace {

constexpr int kWinogradTiles = 16;     // 4x4 tiles of 2x2 outputs on the board.
constexpr int kWinogradMatrices = 16;  // 4x4 transformed tile.
// The limits of the se_excite kernel (SE_MAX_C, SE_MAX_K and SE_MAX_PART)
// and the local memory it needs.
constexpr int kSeExciteMaxChannels = 1024;
constexpr int kSeExciteMaxHidden = 512;
constexpr int kSeExciteMaxPart = 2048;
constexpr size_t kSeExciteLocalBytes =
    sizeof(float) *
    (kSeExciteMaxChannels + kSeExciteMaxHidden + kSeExciteMaxPart);
// Batches up to this size split the sums of se_excite between the items of
// a large work group.
constexpr int kSeExciteSplitBatch = 16;

// Whether a matrix multiplication with @rows rows per position in each of
// @batch matrices is a small one, see OpenCLRuntime::gemm_small_config().
// The layers that work on squares or Winograd tiles are not, the ones that
// work on whole positions are.
bool IsSmallGemm(int rows, int batch) { return rows * batch < 16; }

// Sets the arguments of a kernel in order.
class Args {
 public:
  explicit Args(cl_kernel kernel) : kernel_(kernel) {}
  Args& Mem(cl_mem value) {
    error_ |= clSetKernelArg(kernel_, index_++, sizeof(cl_mem), &value);
    return *this;
  }
  Args& Int(cl_int value) {
    error_ |= clSetKernelArg(kernel_, index_++, sizeof(cl_int), &value);
    return *this;
  }
  Args& Float(cl_float value) {
    error_ |= clSetKernelArg(kernel_, index_++, sizeof(cl_float), &value);
    return *this;
  }
  // Local memory of @bytes for a __local pointer argument.
  Args& Local(size_t bytes) {
    error_ |= clSetKernelArg(kernel_, index_++, bytes, nullptr);
    return *this;
  }
  void Check() const { ClCheck(error_, "clSetKernelArg"); }

 private:
  cl_kernel kernel_;
  cl_uint index_ = 0;
  cl_int error_ = CL_SUCCESS;
};

ClKernel MakeKernel(cl_program program, const char* name) {
  cl_int error;
  ClKernel kernel(clCreateKernel(program, name, &error));
  ClCheck(error, "clCreateKernel");
  return kernel;
}

}  // namespace

Graph::Graph(const OpenCLRuntime& runtime)
    : runtime_(runtime), dummy_(runtime.CreateBuffer(0)) {}

void Graph::Need(int slot, size_t elements) {
  assert(slot >= 0 && slot < kNumSlots);
  slot_sizes_[slot] = std::max(slot_sizes_[slot], elements);
}

cl_mem Graph::Weights(const std::vector<float>& data) {
  buffers_.push_back(runtime_.CreateFloatBuffer(data));
  return buffers_.back().get();
}

cl_mem Graph::Indices(const std::vector<short>& data) {
  buffers_.push_back(
      runtime_.CreateBuffer(data.size() * sizeof(short), data.data()));
  return buffers_.back().get();
}

void Graph::ExpandPlanes(int out, int out_c, cl_mem enc, int enc_slot,
                         int enc_c) {
  Op op;
  op.type = Op::Type::kExpandPlanes;
  op.out = out;
  op.out_size = out_c;
  op.weights = enc;
  op.in = enc_slot;
  op.in_size = enc_c;
  op.flag = enc_slot != kSlotNone;
  Need(out, static_cast<size_t>(kSquares) * out_c);
  ops_.push_back(op);
}

void Graph::Dense(int in, int out, int rows, int in_size, int out_size,
                  const std::vector<float>& w, const std::vector<float>& b,
                  ActivationFunction act) {
  if (w.size() != static_cast<size_t>(in_size) * out_size ||
      (!b.empty() && b.size() != static_cast<size_t>(out_size))) {
    throw Exception("OpenCL: unexpected size of the weights of a layer.");
  }
  Gemm(in, out, rows, in_size, out_size,
       GemmWeights(w, rows, 1, out_size, in_size),
       b.empty() ? nullptr : Weights(PadGemmBias(b, GemmConfigFor(rows, 1))),
       act, in_size, out_size);
}

const GemmConfig& Graph::GemmConfigFor(int rows, int batch) const {
  return IsSmallGemm(rows, batch) ? runtime_.gemm_small_config()
                                  : runtime_.gemm_config();
}

cl_mem Graph::GemmWeights(const std::vector<float>& w, int rows, int batch,
                          int out_size, int in_size) {
  buffers_.push_back(runtime_.CreateGemmWeightsBuffer(
      PackGemmWeights(w, batch, out_size, in_size,
                      runtime_.GemmPackWidth(GemmConfigFor(rows, batch)))));
  return buffers_.back().get();
}

void Graph::Gemm(int in, int out, int rows, int in_size, int out_size, cl_mem w,
                 cl_mem b, ActivationFunction act, int x_stride, int y_stride,
                 int batch) {
  Op op;
  op.type = Op::Type::kGemm;
  op.in = in;
  op.out = out;
  op.rows = rows;
  op.in_size = in_size;
  op.out_size = out_size;
  op.x_stride = x_stride;
  op.y_stride = y_stride;
  op.batch = batch;
  op.weights = w;
  op.biases = b;
  op.act = act;
  op.small = IsSmallGemm(rows, batch);
  Need(out, static_cast<size_t>(batch) * rows * y_stride);
  ops_.push_back(op);
}

void Graph::Conv3x3(int in, int out, int in_c, int out_c,
                    const std::vector<float>& w, const std::vector<float>& b,
                    ActivationFunction act, int skip) {
  if (w.size() != static_cast<size_t>(in_c) * out_c * 9 ||
      b.size() != static_cast<size_t>(out_c)) {
    throw Exception("OpenCL: unexpected size of the weights of a layer.");
  }
  // Winograd transformed filters, U[16][in_c][out_c]. The gemm kernel wants
  // the rows of the weight matrix to be the outputs: [16][out_c][in_c].
  const std::vector<float> u = WinogradFilterTransformF(w, out_c, in_c);
  std::vector<float> filters(u.size());
  const size_t matrix_size = static_cast<size_t>(in_c) * out_c;
  for (int m = 0; m < kWinogradMatrices; m++) {
    for (int o = 0; o < out_c; o++) {
      for (int c = 0; c < in_c; c++) {
        filters[m * matrix_size + static_cast<size_t>(o) * in_c + c] =
            u[m * matrix_size + static_cast<size_t>(c) * out_c + o];
      }
    }
  }

  Op in_transform;
  in_transform.type = Op::Type::kInTransform;
  in_transform.in = in;
  in_transform.out = kSlotWinogradIn;
  in_transform.in_size = in_c;
  Need(kSlotWinogradIn,
       static_cast<size_t>(kWinogradMatrices) * kWinogradTiles * in_c);
  ops_.push_back(in_transform);

  Gemm(kSlotWinogradIn, kSlotWinogradOut, kWinogradTiles, in_c, out_c,
       GemmWeights(filters, kWinogradTiles, kWinogradMatrices, out_c, in_c),
       nullptr, ACTIVATION_NONE, in_c, out_c, kWinogradMatrices);

  Op out_transform;
  out_transform.type = Op::Type::kOutTransform;
  out_transform.in = kSlotWinogradOut;
  out_transform.in2 = skip;
  out_transform.out = out;
  out_transform.out_size = out_c;
  out_transform.biases = Weights(b);
  out_transform.act = act;
  out_transform.flag = skip != kSlotNone;
  Need(out, static_cast<size_t>(kSquares) * out_c);
  ops_.push_back(out_transform);
}

void Graph::SqueezeExcitation(int in, int inout, int c,
                              const std::vector<float>& w1,
                              const std::vector<float>& b1,
                              const std::vector<float>& w2,
                              const std::vector<float>& b2,
                              ActivationFunction act) {
  const int k = static_cast<int>(b1.size());
  if (b2.size() != static_cast<size_t>(2 * c)) {
    throw Exception("OpenCL: SE-unit output bias is not right size.");
  }
  if (runtime_.gpu_kernels() && c <= kSeExciteMaxChannels &&
      k <= kSeExciteMaxHidden &&
      runtime_.local_mem_size() >= kSeExciteLocalBytes) {
    // The pool and the two layers in one launch.
    if (w1.size() != static_cast<size_t>(k) * c ||
        w2.size() != static_cast<size_t>(2 * c) * k) {
      throw Exception("OpenCL: unexpected size of SE-unit weights.");
    }
    Op excite;
    excite.type = Op::Type::kSeExcite;
    excite.in = in;
    excite.out = kSlotSe1;
    excite.in_size = c;
    excite.out_size = k;
    excite.weights = Weights(w1);
    excite.biases = Weights(b1);
    excite.weights2 = Weights(w2);
    excite.biases2 = Weights(b2);
    excite.act = act;
    Need(kSlotSe1, 2 * c);
    ops_.push_back(excite);
  } else {
    Op pool;
    pool.type = Op::Type::kGlobalAvgPool;
    pool.in = in;
    pool.out = kSlotSe1;
    pool.in_size = c;
    Need(kSlotSe1, c);
    ops_.push_back(pool);

    Dense(kSlotSe1, kSlotSe2, 1, c, k, w1, b1, act);
    Dense(kSlotSe2, kSlotSe1, 1, k, 2 * c, w2, b2, ACTIVATION_NONE);
  }

  Op scale;
  scale.type = Op::Type::kSeScale;
  scale.in = in;
  scale.in2 = kSlotSe1;
  scale.out = inout;
  scale.in_size = c;
  scale.act = act;
  ops_.push_back(scale);
}

void Graph::LayerNorm(int in, int inout, int rows, int c,
                      const std::vector<float>& gammas,
                      const std::vector<float>& betas, float alpha, float eps,
                      bool skip) {
  if (gammas.size() != static_cast<size_t>(c) ||
      betas.size() != static_cast<size_t>(c)) {
    throw Exception("OpenCL: unexpected size of layer norm weights.");
  }
  Op op;
  op.type = Op::Type::kLayerNorm;
  op.in = in;
  op.out = inout;
  op.rows = rows;
  op.in_size = c;
  op.weights = Weights(gammas);
  op.biases = Weights(betas);
  op.alpha = alpha;
  op.eps = eps;
  op.flag = skip;
  Need(inout, static_cast<size_t>(rows) * c);
  ops_.push_back(op);
}

void Graph::InputGating(int inout, int c, const std::vector<float>& mult,
                        const std::vector<float>& add) {
  if (mult.size() != static_cast<size_t>(c) * kSquares ||
      add.size() != mult.size()) {
    throw Exception("OpenCL: unexpected size of input gating weights.");
  }
  // The gates are stored [C][64], the activations are [64][C].
  auto transpose = [c](const std::vector<float>& from) {
    std::vector<float> to(from.size());
    for (int sq = 0; sq < kSquares; sq++) {
      for (int i = 0; i < c; i++) to[sq * c + i] = from[i * kSquares + sq];
    }
    return to;
  };
  Op op;
  op.type = Op::Type::kInputGating;
  op.out = inout;
  op.in_size = c;
  op.weights = Weights(transpose(mult));
  op.biases = Weights(transpose(add));
  ops_.push_back(op);
}

void Graph::Attention(int qkv, int smolgen, int out, int heads, int depth) {
  // The plain attention kernel reads the keys transposed, the one that
  // shares them through local memory (in2 unset) takes them as they are.
  const bool group = runtime_.AttentionGroup(depth);
  if (!group) {
    Op transpose;
    transpose.type = Op::Type::kTransposeKeys;
    transpose.in = qkv;
    transpose.out = kSlotKeys;
    transpose.in_size = heads * depth;
    Need(kSlotKeys, static_cast<size_t>(kSquares) * heads * depth);
    ops_.push_back(transpose);
  }

  Op op;
  op.type = Op::Type::kAttention;
  op.in = qkv;
  op.in2 = group ? kSlotNone : kSlotKeys;
  op.in3 = smolgen;
  op.out = out;
  op.heads = heads;
  op.depth = depth;
  op.flag = smolgen != kSlotNone;
  Need(out, static_cast<size_t>(kSquares) * heads * depth);
  ops_.push_back(op);
}

void Graph::AttentionPolicy(int qk, int out, int d_model,
                            const std::vector<float>& ppo,
                            const std::vector<short>& src) {
  if (ppo.size() != static_cast<size_t>(4 * d_model)) {
    throw Exception("OpenCL: unexpected size of promotion offset weights.");
  }
  Op op;
  op.type = Op::Type::kAttentionPolicy;
  op.in = qk;
  op.out = out;
  op.in_size = d_model;
  op.out_size = static_cast<int>(src.size());
  op.weights = Weights(ppo);
  op.extra = Indices(src);
  Need(out, src.size());
  ops_.push_back(op);
}

void Graph::PolicyGather(int in, int out, int in_stride,
                         const std::vector<short>& src) {
  Op op;
  op.type = Op::Type::kPolicyGather;
  op.in = in;
  op.out = out;
  op.in_size = in_stride;
  op.out_size = static_cast<int>(src.size());
  op.extra = Indices(src);
  Need(out, src.size());
  ops_.push_back(op);
}

bool Graph::IsRead(int slot, size_t first) const {
  for (size_t i = first; i < ops_.size(); i++) {
    const Op& op = ops_[i];
    if (op.in == slot || op.in2 == slot || op.in3 == slot) return true;
    if (op.out != slot) continue;
    // The slot is written. These kernels update it in place, the others
    // replace what was there.
    return op.type == Op::Type::kSeScale || op.type == Op::Type::kLayerNorm ||
           op.type == Op::Type::kInputGating;
  }
  return slot == kSlotPolicyOut || slot == kSlotValueOut ||
         slot == kSlotMovesLeftOut;
}

void Graph::Finish() {
  if (!runtime_.fuse()) return;
  std::vector<Op> fused;
  fused.reserve(ops_.size());
  for (size_t i = 0; i < ops_.size();) {
    Op op = ops_[i++];
    if (op.type != Op::Type::kOutTransform) {
      fused.push_back(op);
      continue;
    }
    bool tail = false;
    // Convolution, squeeze-and-excitation: the pool can be taken before the
    // output transform, which then moves into the kernel that applies the
    // result.
    if (i + 1 < ops_.size() && !op.flag && op.act == ACTIVATION_NONE) {
      const Op& excite = ops_[i];
      const Op& scale = ops_[i + 1];
      if (excite.type == Op::Type::kSeExcite && excite.in == op.out &&
          excite.in_size == op.out_size && scale.type == Op::Type::kSeScale &&
          scale.in == op.out && scale.in2 == excite.out &&
          scale.out != op.out && !IsRead(op.out, i + 2)) {
        Op pooled = excite;
        pooled.in = op.in;
        pooled.extra = op.biases;
        pooled.flag = true;
        fused.push_back(pooled);
        op.in2 = scale.out;
        op.in3 = scale.in2;
        op.out = scale.out;
        op.act = scale.act;
        op.flag = true;
        tail = true;
        i += 2;
      }
    }
    // The input transform of the next convolution.
    if (i < ops_.size() && ops_[i].type == Op::Type::kInTransform &&
        ops_[i].in == op.out && ops_[i].in_size == op.out_size) {
      op.out2 = ops_[i].out;
      tail = true;
      i++;
    }
    if (tail) {
      op.type = Op::Type::kConvTail;
      op.store = op.out2 == kSlotNone || IsRead(op.out, i);
    }
    fused.push_back(op);
  }
  ops_ = std::move(fused);
}

namespace {
// The kinds of kernels, in the order of Op::Type.
const char* const kOpNames[] = {"expand_planes",  "gemm",       "in_transform",
                                "out_transform",  "avg_pool",   "se_excite",
                                "se_scale",       "layer_norm", "input_gating",
                                "transpose_keys", "attention",  "attn_policy",
                                "policy_gather",  "conv_tail"};
}  // namespace

Executor::Executor(const Graph& graph, int max_batch)
    : graph_(graph), runtime_(graph.runtime()), max_batch_(max_batch) {
  std::unique_lock<std::mutex> lock;
  if (runtime_.serialize()) {
    lock = std::unique_lock<std::mutex>(runtime_.device_mutex());
  }
  cl_int error;
  queue_ = ClQueue(clCreateCommandQueue(
      runtime_.context(), runtime_.device(),
      runtime_.profile() == 1 ? CL_QUEUE_PROFILING_ENABLE : 0, &error));
  ClCheck(error, "clCreateCommandQueue");
  gemm_ = MakeKernel(runtime_.gemm_program(), "gemm");
  gemm_small_ = MakeKernel(runtime_.gemm_small_program(), "gemm");
  gemm_variants_.resize(runtime_.gemm_variants());
  for (int i = 1; i < runtime_.gemm_variants(); i++) {
    gemm_variants_[i] = MakeKernel(runtime_.gemm_variant_program(i), "gemm");
  }
  const cl_program layers = runtime_.layers_program();
  expand_planes_ = MakeKernel(layers, "expand_planes");
  in_transform_ = MakeKernel(layers, "in_transform");
  out_transform_ = MakeKernel(layers, "out_transform");
  conv_tail_ = MakeKernel(layers, "conv_tail");
  if (runtime_.scalar_program()) {
    conv_tail_scalar_ = MakeKernel(runtime_.scalar_program(), "conv_tail");
  }
  global_avg_pool_ = MakeKernel(layers, "global_avg_pool");
  se_excite_ = MakeKernel(layers, "se_excite");
  se_scale_ = MakeKernel(layers, "se_scale");
  layer_norm_ = MakeKernel(
      layers, runtime_.gpu_kernels() ? "layer_norm_group" : "layer_norm");
  input_gating_ = MakeKernel(layers, "input_gating");
  transpose_keys_ = MakeKernel(layers, "transpose_keys");
  attention_ = MakeKernel(layers, "attention");
  if (runtime_.gpu_kernels()) {
    attention_group_ = MakeKernel(layers, "attention_group");
  }
  attention_policy_ = MakeKernel(layers, "attention_policy");
  policy_gather_ = MakeKernel(layers, "policy_gather");
}

Executor::~Executor() {
  for (const cl_event event : events_) clReleaseEvent(event);
  if (profile_runs_ == 0) return;
  static const char* const kBins[kNumBatchBins] = {
      "1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65+"};
  int launches[kNumOpTypes] = {};
  for (const Op& op : graph_.ops()) launches[static_cast<int>(op.type)]++;
  const int total_launches = static_cast<int>(graph_.ops().size());
  double total = 0.0;
  static_assert(std::size(kOpNames) == kNumOpTypes);
  for (const double seconds : profile_seconds_) total += seconds;
  const double runs = profile_runs_;
  std::ostringstream out;
  out << std::fixed << std::setprecision(1);
  out << "OpenCL profile: " << profile_runs_ << " evaluations of "
      << profile_positions_ / runs << " positions on average, "
      << total_launches << " kernel launches each.\n  evaluations by batch "
      << "size:";
  for (int i = 0; i < kNumBatchBins; i++) {
    if (profile_bins_[i] == 0) continue;
    out << "  " << kBins[i] << ": " << profile_bins_[i];
  }
  out << std::setprecision(3) << "\n  host: " << profile_host_ * 1e3 / runs
      << " ms per evaluation, after " << profile_wait_ * 1e3 / runs
      << " ms of waiting for another thread to release the device.";
  if (runtime_.profile() == 1) {
    // What the driver reports as the start and the end of each launch.
    out << "\n  device: " << profile_span_ * 1e3 / runs
        << " ms from the start of the first kernel to the end of the last, "
        << total * 1e3 / runs << " ms of that inside the kernels, "
        << std::setprecision(1)
        << (profile_span_ - total) * 1e6 / runs / total_launches
        << " us per launch outside of them.";
    if (profile_failed_) {
      out << "\n  The driver did not provide all of the timestamps.";
    }
  } else {
    out << "\n  " << total * 1e3 / runs
        << " ms per evaluation when the host waits for every launch.";
  }
  for (int i = 0; i < kNumOpTypes; i++) {
    if (launches[i] == 0) continue;
    out << "\n  " << kOpNames[i] << ": " << std::setprecision(3)
        << profile_seconds_[i] * 1e3 / runs << " ms (" << std::setprecision(1)
        << (total > 0.0 ? profile_seconds_[i] / total * 100.0 : 0.0) << "%), "
        << launches[i] << " launches, "
        << profile_seconds_[i] * 1e6 / runs / launches[i] << " us each";
  }
  CERR << out.str();
}

void Executor::EnsureCapacity(int n) {
  if (n <= capacity_) return;
  // Grow in powers of two so that a search which slowly ramps up the batch
  // size doesn't reallocate all the time. Nothing has to be preserved, the
  // buffers only hold data during a Run().
  int capacity = std::max(capacity_, 1);
  while (capacity < n) capacity *= 2;
  capacity = std::min(capacity, max_batch_);
  masks_ = runtime_.CreateBuffer(static_cast<size_t>(capacity) * kInputPlanes *
                                 sizeof(uint64_t));
  values_ = runtime_.CreateBuffer(static_cast<size_t>(capacity) * kInputPlanes *
                                  sizeof(float));
  for (int slot = 0; slot < kNumSlots; slot++) {
    slots_[slot].Reset();
    if (graph_.slot_size(slot) == 0) continue;
    slots_[slot] = runtime_.CreateBuffer(graph_.slot_size(slot) * capacity *
                                         sizeof(float));
  }
  capacity_ = capacity;
}

void Executor::Enqueue(cl_kernel kernel, int dims, size_t g0, size_t g1,
                       size_t g2, size_t l0, size_t l1, size_t l2) {
  size_t global[3] = {g0, g1, g2};
  size_t local[3] = {l0, l1, l2};
  runtime_.FitWorkSizes(dims, global, local);
  EnqueueSized(kernel, dims, global, local);
}

void Executor::EnqueueSized(cl_kernel kernel, int dims, const size_t* global,
                            const size_t* local) {
  cl_event event = nullptr;
  ClCheck(clEnqueueNDRangeKernel(queue_.get(), kernel, dims, nullptr, global,
                                 local, 0, nullptr,
                                 runtime_.profile() == 1 ? &event : nullptr),
          "clEnqueueNDRangeKernel");
  if (event) events_.push_back(event);
}

void Executor::RunOp(const Op& op, int n) {
  auto slot = [this](int index) {
    return index == kSlotNone ? graph_.dummy() : slots_[index].get();
  };
  auto mem = [this](cl_mem buffer) { return buffer ? buffer : graph_.dummy(); };
  // Number of work items for @channels in the kernels that handle a vector
  // of channels per work item.
  const int vw = runtime_.vector_width();
  auto vectors = [vw](int channels) { return (channels + vw - 1) / vw; };
  switch (op.type) {
    case Op::Type::kExpandPlanes: {
      Args(expand_planes_.get())
          .Mem(masks_.get())
          .Mem(values_.get())
          .Mem(op.flag ? slot(op.in) : mem(op.weights))
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.out_size)
          .Int(op.in_size)
          .Int(op.flag)
          .Check();
      Enqueue(expand_planes_.get(), 3, op.out_size, kSquares, n, 16, 16, 1);
      break;
    }
    case Op::Type::kGemm: {
      // See OpenCLRuntime for the kernels.
      const int variant = op.small ? 0 : runtime_.gemm_variant(n);
      const GemmConfig& config = op.small
                                     ? runtime_.gemm_small_config()
                                     : runtime_.gemm_variant_config(variant);
      const cl_kernel kernel = op.small       ? gemm_small_.get()
                               : variant == 0 ? gemm_.get()
                                              : gemm_variants_[variant].get();
      const int rows = op.rows * n;
      Args(kernel)
          .Mem(slot(op.in))
          .Mem(op.weights)
          .Mem(mem(op.biases))
          .Mem(slot(op.out))
          .Int(rows)
          .Int(op.in_size)
          .Int(op.out_size)
          .Int(op.x_stride)
          .Int(op.y_stride)
          .Int(op.act)
          .Int(op.biases != nullptr)
          .Check();
      size_t global[3] = {
          static_cast<size_t>((rows + config.tb - 1) / config.tb),
          static_cast<size_t>((op.out_size + config.tile_width() - 1) /
                              config.tile_width()),
          static_cast<size_t>(op.batch)};
      size_t local[3];
      runtime_.GemmWorkSizes(config, global, local);
      EnqueueSized(kernel, 3, global, local);
      break;
    }
    case Op::Type::kInTransform: {
      Args(in_transform_.get())
          .Mem(slot(op.in))
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.in_size)
          .Check();
      Enqueue(in_transform_.get(), 3, vectors(op.in_size), kWinogradTiles, n,
              16, 16, 1);
      break;
    }
    case Op::Type::kOutTransform: {
      Args(out_transform_.get())
          .Mem(slot(op.in))
          .Mem(op.biases)
          .Mem(slot(op.in2))
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.out_size)
          .Int(op.act)
          .Int(op.flag)
          .Check();
      Enqueue(out_transform_.get(), 3, vectors(op.out_size), kWinogradTiles, n,
              16, 16, 1);
      break;
    }
    case Op::Type::kGlobalAvgPool: {
      Args(global_avg_pool_.get())
          .Mem(slot(op.in))
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.in_size)
          .Check();
      Enqueue(global_avg_pool_.get(), 2, vectors(op.in_size), n, 1, 16, 4, 1);
      break;
    }
    case Op::Type::kSeExcite: {
      // One work group per position. See the kernel for the parts.
      const bool split = n <= kSeExciteSplitBatch;
      const size_t group = runtime_.GroupSize(split ? 256 : 64);
      const size_t vectors = (op.in_size + 3) / 4;
      int pool_parts = 1;
      int layer_parts = 1;
      if (split) {
        while (pool_parts < 8 && 2 * pool_parts * vectors <= group &&
               2 * pool_parts * op.in_size <= kSeExciteMaxPart) {
          pool_parts *= 2;
        }
        while (layer_parts < 8 &&
               2 * layer_parts * static_cast<size_t>(op.out_size) <= group) {
          layer_parts *= 2;
        }
      }
      Args(se_excite_.get())
          .Mem(slot(op.in))
          .Mem(op.weights)
          .Mem(op.biases)
          .Mem(op.weights2)
          .Mem(op.biases2)
          .Mem(slot(op.out))
          .Mem(mem(op.extra))
          .Int(n)
          .Int(op.in_size)
          .Int(op.out_size)
          .Int(op.act)
          .Int(op.flag)
          .Int(pool_parts)
          .Int(layer_parts)
          .Check();
      Enqueue(se_excite_.get(), 2, group, n, 1, group, 1, 1);
      break;
    }
    case Op::Type::kConvTail: {
      // The tiles are the first dimension: a work group has all 16 of them.
      const bool scalar = conv_tail_scalar_ && runtime_.tail_scalar(n);
      const cl_kernel kernel =
          scalar ? conv_tail_scalar_.get() : conv_tail_.get();
      Args(kernel)
          .Mem(slot(op.in))
          .Mem(op.biases)
          .Mem(slot(op.in3))
          .Mem(slot(op.in2))
          .Mem(slot(op.out))
          .Mem(slot(op.out2))
          .Int(n)
          .Int(op.out_size)
          .Int(op.act)
          .Int(op.flag)
          .Int(op.in3 != kSlotNone)
          .Int(op.store)
          .Int(op.out2 != kSlotNone)
          .Check();
      Enqueue(kernel, 3, kWinogradTiles,
              scalar ? op.out_size : vectors(op.out_size), n, kWinogradTiles,
              runtime_.tail_vectors(), 1);
      break;
    }
    case Op::Type::kSeScale: {
      Args(se_scale_.get())
          .Mem(slot(op.in))
          .Mem(slot(op.in2))
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.in_size)
          .Int(op.act)
          .Check();
      Enqueue(se_scale_.get(), 2, vectors(op.in_size),
              static_cast<size_t>(n) * kSquares, 1, 16, 16, 1);
      break;
    }
    case Op::Type::kLayerNorm: {
      const int rows = op.rows * n;
      Args(layer_norm_.get())
          .Mem(slot(op.in))
          .Mem(slot(op.out))
          .Mem(op.weights)
          .Mem(op.biases)
          .Int(rows)
          .Int(op.in_size)
          .Float(op.alpha)
          .Float(op.eps)
          .Int(op.flag)
          .Check();
      if (runtime_.gpu_kernels()) {
        // One work group per row.
        const size_t group = runtime_.GroupSize(64);
        Enqueue(layer_norm_.get(), 2, group, rows, 1, group, 1, 1);
      } else {
        Enqueue(layer_norm_.get(), 1, rows, 1, 1, 16, 1, 1);
      }
      break;
    }
    case Op::Type::kInputGating: {
      const int rows = n * kSquares;
      Args(input_gating_.get())
          .Mem(slot(op.out))
          .Mem(op.weights)
          .Mem(op.biases)
          .Int(rows)
          .Int(op.in_size)
          .Check();
      Enqueue(input_gating_.get(), 2, vectors(op.in_size), rows, 1, 16, 16, 1);
      break;
    }
    case Op::Type::kTransposeKeys: {
      Args(transpose_keys_.get())
          .Mem(slot(op.in))
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.in_size)
          .Check();
      Enqueue(transpose_keys_.get(), 3, vectors(op.in_size), kSquares, n, 16,
              16, 1);
      break;
    }
    case Op::Type::kAttention: {
      const float scale = 1.0f / std::sqrt(static_cast<float>(op.depth));
      if (op.in2 == kSlotNone) {
        Args(attention_group_.get())
            .Mem(slot(op.in))
            .Mem(slot(op.in3))
            .Mem(slot(op.out))
            .Local(OpenCLRuntime::AttentionLocalBytes(op.depth))
            .Int(n)
            .Int(op.heads)
            .Int(op.depth)
            .Float(scale)
            .Int(op.flag)
            .Check();
        // A group is the squares of a head, see the kernel.
        const size_t global[3] = {kSquares, static_cast<size_t>(op.heads),
                                  static_cast<size_t>(n)};
        const size_t local[3] = {kSquares, 1, 1};
        EnqueueSized(attention_group_.get(), 3, global, local);
        break;
      }
      Args(attention_.get())
          .Mem(slot(op.in))
          .Mem(slot(op.in2))
          .Mem(slot(op.in3))
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.heads)
          .Int(op.depth)
          .Float(scale)
          .Int(op.flag)
          .Check();
      Enqueue(attention_.get(), 3, kSquares, op.heads, n, 64, 1, 1);
      break;
    }
    case Op::Type::kAttentionPolicy: {
      Args(attention_policy_.get())
          .Mem(slot(op.in))
          .Mem(op.weights)
          .Mem(op.extra)
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.in_size)
          .Int(op.out_size)
          .Float(1.0f / std::sqrt(static_cast<float>(op.in_size)))
          .Check();
      Enqueue(attention_policy_.get(), 2, op.out_size, n, 1, 64, 1, 1);
      break;
    }
    case Op::Type::kPolicyGather: {
      Args(policy_gather_.get())
          .Mem(slot(op.in))
          .Mem(op.extra)
          .Mem(slot(op.out))
          .Int(n)
          .Int(op.in_size)
          .Int(op.out_size)
          .Check();
      Enqueue(policy_gather_.get(), 2, op.out_size, n, 1, 64, 1, 1);
      break;
    }
  }
}

namespace {
// A rough estimate of the work of an op for a batch of @n, in GFLOP. Only
// the matrix multiplications are counted, the other kernels are cheap.
double OpWork(const Op& op, int n) {
  if (op.type != Op::Type::kGemm) return 0.05;
  return 2e-9 * op.rows * n * op.in_size * op.out_size * op.batch;
}
}  // namespace

void Executor::RunProfiled(int n) {
  // Time every kernel on its own.
  ClCheck(clFinish(queue_.get()), "clFinish");
  for (const Op& op : graph_.ops()) {
    const auto start = std::chrono::steady_clock::now();
    RunOp(op, n);
    ClCheck(clFinish(queue_.get()), "clFinish");
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    // The first evaluation is a warm-up, it may include code generation.
    if (profile_warm_) {
      profile_seconds_[static_cast<int>(op.type)] += elapsed.count();
    }
  }
}

void Executor::Run(int n, const uint64_t* masks, const float* values,
                   float* policy, float* value, int value_size,
                   float* moves_left) {
  assert(n > 0 && n <= max_batch_);
  const auto arrived = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock;
  if (runtime_.serialize()) {
    lock = std::unique_lock<std::mutex>(runtime_.device_mutex());
  }
  const auto started = std::chrono::steady_clock::now();
  EnsureCapacity(n);
  const size_t planes = static_cast<size_t>(n) * kInputPlanes;
  ClCheck(clEnqueueWriteBuffer(queue_.get(), masks_.get(), CL_FALSE, 0,
                               planes * sizeof(uint64_t), masks, 0, nullptr,
                               nullptr),
          "clEnqueueWriteBuffer");
  ClCheck(
      clEnqueueWriteBuffer(queue_.get(), values_.get(), CL_FALSE, 0,
                           planes * sizeof(float), values, 0, nullptr, nullptr),
      "clEnqueueWriteBuffer");

  if (runtime_.profile() == 2) {
    RunProfiled(n);
  } else {
    // Flush whenever enough work has been queued, see OpenCLRuntime.
    double flush_work = runtime_.flush_work();
    if (runtime_.flushes() > 0) {
      double total = 0.0;
      for (const Op& op : graph_.ops()) total += OpWork(op, n);
      const double share = total / runtime_.flushes();
      flush_work = flush_work > 0.0 ? std::min(flush_work, share) : share;
    }
    double queued = 0.0;
    for (const Op& op : graph_.ops()) {
      RunOp(op, n);
      if (flush_work <= 0.0) continue;
      queued += OpWork(op, n);
      if (queued >= flush_work) {
        ClCheck(clFlush(queue_.get()), "clFlush");
        queued = 0.0;
      }
    }
  }

  // Read the results; the reads are queued behind the kernels.
  struct Output {
    int slot;
    size_t elements;
    float* dst;
  };
  const Output outputs[] = {
      {kSlotPolicyOut, static_cast<size_t>(n) * kNumOutputPolicy, policy},
      {kSlotValueOut, static_cast<size_t>(n) * value_size, value},
      {kSlotMovesLeftOut, static_cast<size_t>(n), moves_left},
  };
  for (const auto& output : outputs) {
    if (!output.dst) continue;
    ClCheck(clEnqueueReadBuffer(queue_.get(), slots_[output.slot].get(),
                                CL_FALSE, 0, output.elements * sizeof(float),
                                output.dst, 0, nullptr, nullptr),
            "clEnqueueReadBuffer");
  }
  ClCheck(clFinish(queue_.get()), "clFinish");
  if (runtime_.profile() == 0) return;

  // The first evaluation is a warm-up, it may include code generation.
  const bool count = profile_warm_;
  profile_warm_ = true;
  if (runtime_.profile() == 1) {
    // Every op is one launch, the events are in the order of the ops.
    assert(events_.size() == graph_.ops().size());
    cl_ulong first = ~static_cast<cl_ulong>(0);
    cl_ulong last = 0;
    for (size_t i = 0; i < events_.size(); i++) {
      cl_ulong start = 0;
      cl_ulong end = 0;
      if (clGetEventProfilingInfo(events_[i], CL_PROFILING_COMMAND_START,
                                  sizeof(start), &start,
                                  nullptr) != CL_SUCCESS ||
          clGetEventProfilingInfo(events_[i], CL_PROFILING_COMMAND_END,
                                  sizeof(end), &end, nullptr) != CL_SUCCESS ||
          end < start) {
        profile_failed_ = true;
        start = end = 0;
      } else {
        first = std::min(first, start);
        last = std::max(last, end);
      }
      clReleaseEvent(events_[i]);
      if (count && i < graph_.ops().size()) {
        profile_seconds_[static_cast<int>(graph_.ops()[i].type)] +=
            (end - start) * 1e-9;
      }
    }
    events_.clear();
    if (count && last > first) profile_span_ += (last - first) * 1e-9;
  }
  if (!count) return;
  const auto done = std::chrono::steady_clock::now();
  profile_host_ += std::chrono::duration<double>(done - started).count();
  profile_wait_ += std::chrono::duration<double>(started - arrived).count();
  profile_positions_ += n;
  int bin = 0;
  while (bin + 1 < kNumBatchBins && n > (1 << bin)) bin++;
  profile_bins_[bin]++;
  profile_runs_++;
}

}  // namespace opencl_backend
}  // namespace lczero
