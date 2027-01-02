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

// A BT6 network with 4-bit products (nvfp4_file, see INT8.md) in three parts:
// what comes before the blocks, the blocks, the heads. Each has the weights and
// launches the kernels; the arrays are the caller's.
#pragma once

#include <string>
#include <vector>

#include "neural/backends/cuda/bt6_inputs.h"
#include "neural/backends/cuda/bt6_outputs.h"
#include "neural/backends/cuda/fp4_bt6.h"
#include "neural/network_legacy.h"

namespace lczero {
namespace NS_BACKEND {

template <typename T>
DevicePtr<T> Allocate(size_t count) {
  T* p = nullptr;
  ReportCUDAErrors(cudaMalloc(&p, count * sizeof(T)));
  return DevicePtr<T>(p);
}
template <typename T>
DevicePtr<T> Upload(const std::vector<T>& values) {
  auto p = Allocate<T>(values.size());
  ReportCUDAErrors(cudaMemcpy(p.get(), values.data(), values.size() * sizeof(T),
                              cudaMemcpyHostToDevice));
  return p;
}
inline std::vector<half> ToHalf(const std::vector<float>& values) {
  std::vector<half> h(values.size());
  for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half(values[i]);
  return h;
}

// A stream that runs beside another one for a while.
class SideStream {
 public:
  SideStream();
  ~SideStream();
  // What follows here waits for what the other stream has now, ...
  void Fork(cudaStream_t other);
  // ... and what follows there for what this one has.
  void Join(cudaStream_t other);
  operator cudaStream_t() const { return stream_; }

 private:
  cudaStream_t stream_;
  cudaEvent_t fork_, join_;
};

// The first two layers of the input embedding as a sum of table rows, and what
// the blocks and the policy need of the attack graph.
class Bt6Inputs {
 public:
  // policy_pairs: Bt6Outputs::pair_weights().
  Bt6Inputs(const MultiHeadWeights& weights, const float* policy_pairs);

  // h [N * 64, 1024] = the output of the embedding's second layer without its
  // bias, from the planes as they come from the host, masks and values [N,
  // 112]. bits: an array of BitsSize(N).
  static size_t BitsSize(int N) {
    return static_cast<size_t>(DivUp(N, kBt6InputGroup)) * 64 * kBt6Planes;
  }
  void EvalPlanes(int N, const uint64_t* masks, const half* values,
                  uint64_t* bits, half* h, cudaStream_t stream) const;
  // See Bt6Board().
  void EvalBoard(int N, const uint64_t* masks, const Bt6PairList& list, half* e,
                 const Bt6Edge& edge, float* policy,
                 cudaStream_t stream) const {
    Bt6Board(device_, N, masks, board_, list, e, edge, policy, stream);
  }

 private:
  const Int8Device device_;
  DevicePtr<int8_t> rows_;
  DevicePtr<float> scale_, bias_;
  DevicePtr<uint4> aux_;
  DevicePtr<float> pair_in_, pair_offset_, edge_in_, edge_offset_;
  DevicePtr<half> pair_plain_, edge_plain_;
  Bt6BoardWeights board_;
};

// The rest of the input embedding, the blocks and the last norm.
class Bt6Blocks {
 public:
  // edge_update_after: the blocks that updates of the edge stream follow;
  // embedding_alpha: a factor of the feed-forward network's output in the input
  // embedding; path: of the rounded weights (Fp4File).
  Bt6Blocks(const MultiHeadWeights& weights,
            const std::vector<int>& edge_update_after, float eps,
            float embedding_alpha, const std::string& path);
  int size() const { return static_cast<int>(blocks_.size()); }

  // For N positions, a multiple of four: a tile has 256 rows.
  struct Arrays {
    half* r;       // [N * 64, 1024], the residual stream
    half* e;       // [N, 64, 64, 16], the edge stream
    Bt6Edge edge;  // and its INT8 form
    Bt6PairList list;
    Bt6Heads heads;
    half* logits;    // [N, 32, 64, 64]
    Fp4Tensor norm;  // the input of the heads and of the gated layers
    Fp4Tensor attention;
    Fp4Tensor hidden;           // where the heads are, which nobody needs then
    Int8Tensor input, hidden8;  // the same two places for the input embedding
    void* edge_scratch;         // Bt6EdgeScratchBytes(min(N, kEdgePiece))
    half2 *parts, *rows;        // of Fp4Pack and Fp4RowNorm
    Fp4RowOffsets* offsets[2];
  };
  static constexpr int kEdgePiece = 32;

  // All for the first n positions. r: from Bt6Inputs::EvalPlanes() to the input
  // of the first block.
  void EvalEmbedding(int n, const Arrays& a, cudaStream_t stream) const;
  // One after the other, i from 0 on. share: see Bt6GemmResidual(); edges: for
  // the updates of the edge stream, beside the kernels that do not need them.
  void EvalBlock(int i, int n, const Arrays& a, float share, SideStream& edges,
                 cudaStream_t stream) const;
  // The last norm of r, in place.
  void EvalNorm(int n, const Arrays& a, cudaStream_t stream) const;

 private:
  // A norm of r and the layer that reads it.
  struct NormedLayer {
    Fp4Dense layer;
    DevicePtr<half> shift;
    Fp4RowGuess guess;
  };
  struct Block {
    NormedLayer heads, gated;
    Fp4Dense attention_out, gated_out;
    DevicePtr<float> doors;
    DevicePtr<half> offset, attack;
    DevicePtr<uint2> gate, pair;
  };
  struct EdgeUpdate {
    DevicePtr<uint4> o_e, tri_in, tri_o, ffn_in, ffn_out;
    DevicePtr<float> tri_bias, ffn_bias;
  };
  // Norm k is that before the heads of block k / 2 or before its gated layer.
  const NormedLayer& norm(int k) const {
    return k % 2 == 0 ? blocks_[k / 2].heads : blocks_[k / 2].gated;
  }
  Fp4Pack Pack(int k, const Arrays& a) const;
  Fp4RowNorm RowNorm(int k, const Arrays& a) const;

  const Int8Device device_;
  const float eps_;
  std::vector<Block> blocks_;
  std::vector<std::unique_ptr<EdgeUpdate>> updates_;  // [blocks], some null
  struct {
    DevicePtr<half> bias, gammas, betas, mult, add;
    Int8Dense gated, gated_out;  // 2048 channels between them
    DevicePtr<float> out_gammas, out_betas;
  } embedding_;
  DevicePtr<float> final_gammas_, final_betas_;
};

// The heads in five kernels: the policy, also a blend of several policy heads,
// value, the value's error and moves left.
class Bt6Outputs {
 public:
  struct Policy {
    const MultiHeadWeights::PolicyHead* head;
    float weight;
  };
  // value_error may be null.
  Bt6Outputs(const MultiHeadWeights& weights, const std::vector<Policy>& policy,
             const MultiHeadWeights::ValueHead& value,
             const MultiHeadWeights::ValueHead* value_error, bool moves_left);
  // [16], see Bt6BoardWeights::policy.
  const float* pair_weights() const { return pair_.get(); }

  // For N positions, a multiple of four.
  struct Arrays {
    Bt6Embeddings embedding;  // the policy's with room for 256 rows more
    half* query;              // [N * 64 + 256][512]
    float* sums;              // [N][66][128]
  };
  // policy [n, 1858] and numbers [n, 5] (Bt6OutputsLast()) for the first n of N
  // positions, from the output x [N * 64, 1024] of the blocks and pairs [n, 64,
  // 64] of Bt6Inputs::EvalBoard(). The numbers are there when `side` is done.
  void Eval(int n, int N, const half* x, const float* pairs, const Arrays& a,
            half* policy, half* numbers, SideStream& side,
            cudaStream_t stream) const;

 private:
  const Int8Device device_;
  DevicePtr<half> embedding_, embedding_bias_, query_, query_bias_, hidden_;
  DevicePtr<uint4> rows_;
  DevicePtr<float> pair_, hidden_bias_, last_, last_bias_;
  DevicePtr<uint16_t> moves_;
  Bt6PolicyWeights policy_;
};

}  // namespace NS_BACKEND
}  // namespace lczero
