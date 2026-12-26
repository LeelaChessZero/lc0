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

// INT8 evaluation of the encoder blocks of an attention body (backend option
// int8=true). See INT8.md.

#pragma once

#include <vector>

#include "neural/backends/cuda/int8.h"
#include "neural/backends/cuda/layers.h"
#include "neural/network.h"
#include "proto/net.pb.h"

namespace lczero {
namespace NS_BACKEND {

class Int8Body {
 public:
  // Throws if the shape of a block is not supported. Takes over `blocks`:
  // frees the FP16 weights that INT8 layers replace, uses the others.
  Int8Body(const std::vector<EncoderBlock<half>*>& blocks,
           const MultiHeadWeights& weights, int max_batch_size);
  ~Int8Body();

  // Evaluates the blocks on x [N * 64, c], in place. The other buffers are
  // those of AttentionBody::Eval(), whose content is not needed any more.
  void Eval(int N, half* x, half* input, half* scratch, half* buffer1,
            half* buffer2, cublasHandle_t cublas, cudaStream_t stream);

  // Until this call Eval() collects the mean of every layer's input.
  void FinishCalibration(const MultiHeadWeights& weights);

 private:
  struct Layers {
    Int8Dense smolgen_gen, kqv, mha_dense, ffn1, ffn2;
  };
  template <typename Fn>
  void ForEachLayer(const MultiHeadWeights& weights, Fn fn);
  void EvalPart(int N, half* x, half* buffer, half* tmp1, half* tmp2,
                char* workspace, cublasHandle_t cublas, cudaStream_t stream);

  const std::vector<EncoderBlock<half>*>& blocks_;
  const Int8Device device_;
  std::vector<Layers> layers_;
  int c_ = 0;
  int heads_ = 0;
  int max_dff_ = 0;
  bool calibrating_ = true;
  // Where the second half of a batch runs.
  cudaStream_t stream_;
  cublasHandle_t cublas_;
  cudaEvent_t event_;
};

// Positions from random legal play, to calibrate on.
std::vector<InputPlanes> Int8CalibrationPositions(
    pblczero::NetworkFormat::InputFormat input_format, int count);

}  // namespace NS_BACKEND
}  // namespace lczero
