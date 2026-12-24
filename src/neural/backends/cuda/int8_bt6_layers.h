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

// INT8 evaluation of the encoder blocks of a BT6 network. See INT8.md.
#pragma once

#include <vector>

#include "neural/backends/cuda/int8_bt6.h"
#include "neural/network_legacy.h"

namespace lczero {
namespace NS_BACKEND {

// Where an encoder block reads the input of a quantized layer.
enum Bt6Input { kBt6Qkvg, kBt6MhaOut, kBt6FfnIn, kBt6FfnOut, kBt6Inputs };

class Int8Bt6Body {
 public:
  // edge_update_after: the blocks that updates of the edge stream follow;
  // embedding_alpha: a factor of the feed-forward network's output in the input
  // embedding; relu_gate: whether negative factors of the input gating are
  // zero.
  Int8Bt6Body(const MultiHeadWeights& weights,
              const std::vector<int>& edge_update_after, float eps,
              float embedding_alpha, bool relu_gate);
  ~Int8Bt6Body();

  // Until FinishCalibration() the blocks are evaluated in FP16, and hand over
  // the inputs of their layers, of which this measures the means.
  bool calibrating() const { return calibrating_; }
  void Collect(int block, Bt6Input input, const half* x, int rows,
               cudaStream_t stream);
  // The same for the first or second layer of the embedding's network.
  void CollectEmbedding(int layer, const half* x, int rows,
                        cudaStream_t stream);
  void FinishCalibration(const MultiHeadWeights& weights);

  // Evaluates the network from the output r [N * 64, 1024] of the embedding's
  // first layer, without its bias, to the final norm, in place. bits [N, 64,
  // 64]: the attack-graph channels; z and e [N, 64, 64, 16]: the pair stream
  // and the seed of the edge stream, which is overwritten.
  void Eval(int N, half* r, const uint64_t* bits, const half* z, half* e,
            cudaStream_t stream);

 private:
  struct Block {
    Int8Dense qkvg, mha_out, ffn_in, ffn_out;
    DevicePtr<float> gammas[2], betas[2];
    DevicePtr<float> doors;
    DevicePtr<half> offset, attack;
    DevicePtr<uint2> gate, pair;
    std::vector<float> sum[kBt6Inputs];  // host copies of the layers' means
  };
  // For N positions from `first`, with the workspace from that of number
  // `place`.
  void EvalPart(int first, int place, int N, half* r, const uint64_t* bits,
                const half* z, half* e, cudaStream_t stream);

  struct EdgeUpdate {
    int after_block;
    DevicePtr<uint4> o_e, tri_in, tri_o, ffn_in, ffn_out;
    DevicePtr<float> tri_bias, ffn_bias;
  };
  std::vector<EdgeUpdate> updates_;
  // The input embedding from the bias of its first layer. The feed-forward
  // network's output is multiplied by embedding_alpha_ in its weights.
  struct Embedding {
    DevicePtr<half> bias, gammas, betas, mult, add;
    Int8Dense ffn_in, ffn_out;
    DevicePtr<float> out_gammas, out_betas;
  };
  Embedding embedding_;
  const float embedding_alpha_;
  const Int8Device device_;
  const float eps_;
  std::vector<Block> blocks_;
  DevicePtr<half> z0_;
  DevicePtr<float> final_gammas_, final_betas_;
  // [blocks][kBt6Inputs][1024], then the inputs of the embedding's network.
  DevicePtr<float> input_sum_;
  std::vector<int> input_rows_;
  DevicePtr<char> workspace_;
  bool calibrating_ = true;
  // Where the parts of a batch behind the first one run.
  static constexpr int kMaxParts = 3;
  static constexpr int kMaxAtOnce = 160;  // positions of a round
  cudaStream_t streams_[kMaxParts - 1];
  cudaEvent_t fork_, joins_[kMaxParts - 1];
};

}  // namespace NS_BACKEND
}  // namespace lczero
