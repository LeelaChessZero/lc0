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

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "neural/backends/opencl/opencl_common.h"
#include "neural/backends/opencl/opencl_runtime.h"
#include "neural/tables/activation_function.h"

namespace lczero {
namespace opencl_backend {

constexpr int kSquares = 64;
constexpr int kNumOutputPolicy = 1858;

// Work buffers of a computation. Every operation of the graph reads from and
// writes to these, a slot holds "elements per sample" x "batch size" values.
enum Slot : int {
  kSlotNone = -1,
  kSlotInput = 0,  // Expanded input planes (plus position encoding).
  kSlotPreproc1,   // Input of the embedding preprocess layer.
  kSlotPreproc2,   // Output of the embedding preprocess layer.
  kSlotFlow,       // Main activations [N][64][C].
  kSlotFlow2,      // Second activation buffer.
  kSlotHidden,     // Wide intermediate (qkv, ffn hidden layer).
  kSlotKeys,       // Transposed attention keys [N][D][64].
  kSlotAttention,  // Output of the attention kernel.
  kSlotSmolgen1,   // Smolgen temporaries.
  kSlotSmolgen2,
  kSlotSmolgen3,
  kSlotSmolgenLogits,  // Smolgen attention bias [N * heads][64][64].
  kSlotWinogradIn,     // Transformed convolution input [16][N * 16][C].
  kSlotWinogradOut,    // Transformed convolution output [16][N * 16][K].
  kSlotSe1,            // Squeeze-and-excitation temporaries.
  kSlotSe2,
  kSlotHead1,  // Head temporaries.
  kSlotHead2,
  kSlotPolicyOut,     // [N][1858]
  kSlotValueOut,      // [N][3] (WDL) or [N][1]
  kSlotMovesLeftOut,  // [N][1]
  kNumSlots
};

// One kernel invocation.
struct Op {
  enum class Type {
    kExpandPlanes,
    kGemm,
    kInTransform,
    kOutTransform,
    kGlobalAvgPool,
    kSeExcite,
    kSeScale,
    kLayerNorm,
    kInputGating,
    kTransposeKeys,
    kAttention,
    kAttentionPolicy,
    kPolicyGather,
    kConvTail,
  };
  Type type;
  int in = kSlotNone;
  int in2 = kSlotNone;
  int in3 = kSlotNone;
  int out = kSlotNone;
  // kConvTail: the transformed input of the next convolution.
  int out2 = kSlotNone;
  cl_mem weights = nullptr;
  cl_mem biases = nullptr;
  // The second layer of kSeExcite.
  cl_mem weights2 = nullptr;
  cl_mem biases2 = nullptr;
  // Indices; kSeExcite: the bias of the convolution it pools (with flag).
  cl_mem extra = nullptr;
  int rows = 0;  // Rows per sample.
  int in_size = 0;
  int out_size = 0;
  int x_stride = 0;
  int y_stride = 0;
  int batch = 1;  // Number of matrices (batched gemm).
  int act = ACTIVATION_NONE;
  int heads = 0;
  int depth = 0;
  float alpha = 1.0f;
  float eps = 0.0f;
  bool flag = false;
  // kConvTail: whether anything reads @out.
  bool store = true;
  // Gemm: use the kernel for layers with only a few rows, see
  // OpenCLRuntime::gemm_small_config().
  bool small = false;
};

// The network as a flat list of kernel invocations together with the weights
// they use. Built once per network, shared (read-only) by all computations.
class Graph {
 public:
  explicit Graph(const OpenCLRuntime& runtime);

  // Uploads floats (biases, tables, ...); the returned buffer is owned by the
  // graph.
  cl_mem Weights(const std::vector<float>& data);
  cl_mem Indices(const std::vector<short>& data);
  // Uploads [batch][out_size][in_size] weights packed for Gemm().
  // @rows is the number of rows per position of the layer that uses them.
  cl_mem GemmWeights(const std::vector<float>& w, int rows, int batch,
                     int out_size, int in_size);

  // out[N][64][out_c]: the input planes followed by the position encoding,
  // which comes either from a static table (@enc) or from the per sample
  // output of the preprocess layer (@enc_slot).
  void ExpandPlanes(int out, int out_c, cl_mem enc = nullptr,
                    int enc_slot = kSlotNone, int enc_c = 0);
  // Fully connected layer on @rows rows per sample, see kernels/gemm.opencl.
  // Pass an empty @b for no bias.
  void Dense(int in, int out, int rows, int in_size, int out_size,
             const std::vector<float>& w, const std::vector<float>& b,
             ActivationFunction act);
  // Same, with weights from GemmWeights(), bias padded with PadGemmBias() and
  // explicit row strides.
  void Gemm(int in, int out, int rows, int in_size, int out_size, cl_mem w,
            cl_mem b, ActivationFunction act, int x_stride, int y_stride,
            int batch = 1);
  // 3x3 convolution (Winograd) of [N][64][in_c], followed by the bias, the
  // optional skip connection add and the activation. @skip may be the same
  // slot as @out.
  void Conv3x3(int in, int out, int in_c, int out_c,
               const std::vector<float>& w, const std::vector<float>& b,
               ActivationFunction act, int skip = kSlotNone);
  // Squeeze-and-excitation: inout = act(sigmoid(gamma) * in + beta + inout).
  void SqueezeExcitation(int in, int inout, int c, const std::vector<float>& w1,
                         const std::vector<float>& b1,
                         const std::vector<float>& w2,
                         const std::vector<float>& b2, ActivationFunction act);
  // inout = LayerNorm(in * alpha (+ inout)).
  void LayerNorm(int in, int inout, int rows, int c,
                 const std::vector<float>& gammas,
                 const std::vector<float>& betas, float alpha, float eps,
                 bool skip);
  void InputGating(int inout, int c, const std::vector<float>& mult,
                   const std::vector<float>& add);
  // Multi-head attention, qkv[N * 64][3 * heads * depth] ->
  // out[N * 64][heads * depth].
  void Attention(int qkv, int smolgen, int out, int heads, int depth);
  void AttentionPolicy(int qk, int out, int d_model,
                       const std::vector<float>& ppo,
                       const std::vector<short>& src);
  void PolicyGather(int in, int out, int in_stride,
                    const std::vector<short>& src);
  // Call once all the layers are added: merges kernel launches where the
  // device gains from fewer of them, see OpenCLRuntime::fuse().
  void Finish();

  const std::vector<Op>& ops() const { return ops_; }
  // Elements per sample needed in @slot.
  size_t slot_size(int slot) const { return slot_sizes_[slot]; }
  cl_mem dummy() const { return dummy_.get(); }
  const OpenCLRuntime& runtime() const { return runtime_; }

 private:
  void Need(int slot, size_t elements);
  // Whether an op from @first on reads what the ops before left in @slot.
  bool IsRead(int slot, size_t first) const;
  // The gemm tile of a layer with @rows rows per position in @batch
  // matrices.
  const GemmConfig& GemmConfigFor(int rows, int batch) const;

  const OpenCLRuntime& runtime_;
  std::vector<Op> ops_;
  std::vector<ClMem> buffers_;
  ClMem dummy_;
  size_t slot_sizes_[kNumSlots] = {};
};

// Per computation state: command queue, kernel objects (their arguments are
// not thread safe, hence one set per executor) and the work buffers.
class Executor {
 public:
  Executor(const Graph& graph, int max_batch);
  ~Executor();

  // Evaluates @n <= max_batch samples. @masks and @values are the packed
  // input planes [n][112]; the outputs are written to @policy [n][1858],
  // @value [n][value_size] and, if not null, @moves_left [n].
  void Run(int n, const uint64_t* masks, const float* values, float* policy,
           float* value, int value_size, float* moves_left);

 private:
  void EnsureCapacity(int n);
  void RunOp(const Op& op, int n);
  void Enqueue(cl_kernel kernel, int dims, size_t g0, size_t g1, size_t g2,
               size_t l0, size_t l1, size_t l2);
  // The same with the work sizes as they are.
  void EnqueueSized(cl_kernel kernel, int dims, const size_t* global,
                    const size_t* local);
  void RunProfiled(int n);

  const Graph& graph_;
  const OpenCLRuntime& runtime_;
  const int max_batch_;
  int capacity_ = 0;
  ClQueue queue_;
  ClKernel expand_planes_;
  ClKernel gemm_;
  ClKernel gemm_small_;
  // The kernels for small batches, see OpenCLRuntime::gemm_variant(); the
  // first entry is not used.
  std::vector<ClKernel> gemm_variants_;
  ClKernel in_transform_;
  ClKernel out_transform_;
  ClKernel conv_tail_;
  ClKernel global_avg_pool_;
  ClKernel se_excite_;
  ClKernel se_scale_;
  ClKernel layer_norm_;
  ClKernel input_gating_;
  ClKernel transpose_keys_;
  ClKernel conv_tail_scalar_;
  ClKernel attention_;
  ClKernel attention_group_;
  ClKernel attention_policy_;
  ClKernel policy_gather_;
  ClMem masks_;
  ClMem values_;
  ClMem slots_[kNumSlots];
  // The rest is only used with the "profile" option: time per kernel type,
  // from the first launch of an evaluation to the end of the last one and
  // on the host, and the batch sizes.
  static constexpr int kNumOpTypes = 14;
  static constexpr int kNumBatchBins = 8;
  std::vector<cl_event> events_;
  double profile_seconds_[kNumOpTypes] = {};
  double profile_span_ = 0.0;
  double profile_host_ = 0.0;
  double profile_wait_ = 0.0;
  long profile_positions_ = 0;
  int profile_bins_[kNumBatchBins] = {};
  int profile_runs_ = 0;
  bool profile_warm_ = false;
  bool profile_failed_ = false;
};

}  // namespace opencl_backend
}  // namespace lczero
