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

#include "neural/backends/cuda/int8_layers.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include "chess/position.h"
#include "neural/encoder.h"
#include "utils/exception.h"

namespace lczero {
namespace NS_BACKEND {
namespace {

template <typename T>
DevicePtr<T> Upload(const std::vector<T>& values) {
  T* p = nullptr;
  ReportCUDAErrors(cudaMalloc(&p, values.size() * sizeof(T)));
  ReportCUDAErrors(cudaMemcpy(p, values.data(), values.size() * sizeof(T),
                              cudaMemcpyHostToDevice));
  return DevicePtr<T>(p);
}

DevicePtr<half> UploadHalf(const std::vector<float>& values) {
  std::vector<half> h(values.size());
  for (size_t i = 0; i < values.size(); ++i) h[i] = __float2half(values[i]);
  return Upload(h);
}

std::vector<float> Concat(std::vector<float> a, const std::vector<float>& b,
                          const std::vector<float>& c) {
  a.insert(a.end(), b.begin(), b.end());
  a.insert(a.end(), c.begin(), c.end());
  return a;
}

// out [batch, outputs] = in [batch, inputs] @ w^T with cuBLAS.
void DenseFp16(cublasHandle_t cublas, int outputs, int batch, int inputs,
               const half* w, const half* in, half* out) {
  const half one = __float2half(1.0f);
  const half zero = __float2half(0.0f);
  ReportCUBLASErrors(cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, outputs,
                                 batch, inputs, &one, w, inputs, in, inputs,
                                 &zero, out, outputs));
}

}  // namespace

// ---- Int8Dense -------------------------------------------------------------

void Int8Dense::Init(const Int8Device& device, const std::vector<float>& w,
                     const std::vector<float>& b, int inputs, bool per_row) {
  k = inputs;
  n = w.size() / k;
  row_scale = per_row;
  std::vector<int8_t> codes(w.size());
  std::vector<float> scale(n);
  for (int j = 0; j < n; ++j) {
    const float* row = &w[static_cast<size_t>(j) * k];
    for (int i = 0; i < k; ++i) {
      scale[j] = std::max(scale[j], std::fabs(row[i]));
    }
    scale[j] /= 127.0f;
    const float inv = scale[j] > 0.0f ? 1.0f / scale[j] : 0.0f;
    for (int i = 0; i < k; ++i) {
      codes[Int8Offset(device.cp_async, j, i, n, k)] = static_cast<int8_t>(
          std::clamp(std::nearbyint(row[i] * inv), -127.0f, 127.0f));
    }
  }
  weight = Upload(codes);
  weight_scale = Upload(scale);
  mu = UploadHalf(std::vector<float>(k));
  bias = UploadHalf(b.empty() ? std::vector<float>(n) : b);
  input_sum = Upload(std::vector<float>(k));
}

void Int8Dense::Calibrate(const std::vector<float>& w,
                          const std::vector<float>& b) {
  std::vector<float> mean(k);
  ReportCUDAErrors(cudaMemcpy(mean.data(), input_sum.get(), k * sizeof(float),
                              cudaMemcpyDeviceToHost));
  input_sum.reset();
  // The kernels subtract the FP16 value, so that is what the bias makes up for.
  for (float& m : mean) m = __half2float(__float2half(m / input_rows));
  std::vector<float> folded(n);
  for (int j = 0; j < n; ++j) {
    double y = b.empty() ? 0.0 : b[j];
    for (int i = 0; i < k; ++i) {
      y += static_cast<double>(mean[i]) * w[static_cast<size_t>(j) * k + i];
    }
    folded[j] = static_cast<float>(y);
  }
  mu = UploadHalf(mean);
  bias = UploadHalf(folded);
}

// ---- Int8Body --------------------------------------------------------------

template <typename Fn>
void Int8Body::ForEachLayer(const MultiHeadWeights& weights, Fn fn) {
  for (size_t i = 0; i < layers_.size(); ++i) {
    const auto& w = weights.encoder[i];
    const int dff = w.ffn.dense1_b.size();
    // Row scales make a GEMM cheaper, block scales are more accurate.
    fn(layers_[i].smolgen_gen, weights.smolgen_w, {}, 256, true);
    fn(layers_[i].kqv, Concat(w.mha.k_w, w.mha.q_w, w.mha.v_w),
       Concat(w.mha.k_b, w.mha.q_b, w.mha.v_b), c_, true);
    fn(layers_[i].mha_dense, w.mha.dense_w, w.mha.dense_b, c_, false);
    fn(layers_[i].ffn1, w.ffn.dense1_w, w.ffn.dense1_b, c_, false);
    fn(layers_[i].ffn2, w.ffn.dense2_w, w.ffn.dense2_b, dff, false);
  }
}

Int8Body::Int8Body(const std::vector<EncoderBlock<half>*>& blocks,
                   const MultiHeadWeights& weights, int max_batch_size)
    : blocks_(blocks), device_(Int8GetDevice()), layers_(blocks.size()) {
  for (EncoderBlock<half>* b : blocks) {
    c_ = b->embedding_op_size_;
    heads_ = b->encoder_heads_;
    max_dff_ = std::max({max_dff_, c_, b->ffn_dense1_size_});
    if (!b->has_smolgen_ || b->ffn_activation_ != ACTIVATION_MISH ||
        (c_ != 512 && c_ != 768 && c_ != 1024) || c_ != heads_ * 32 ||
        b->mha_q_size_ != c_ || b->ffn_dense1_size_ % 128 != 0 ||
        b->smol_dense_1_size_ % 256 != 0 || b->smol_dense_1_size_ > 8192 ||
        b->smol_dense_2_size_ != heads_ * 256 ||
        b->smol_global_size_ != 64 * 64 || max_batch_size % 16 != 0) {
      throw Exception(
          "int8=true needs encoder blocks with smolgen, Mish, an embedding "
          "size of 512, 768 or 1024 and a head depth of 32, and a max_batch "
          "that is a multiple of 16.");
    }
    for (half** w : {&b->mha_q_w, &b->mha_k_w, &b->mha_v_w, &b->mha_qkv_w,
                     &b->mha_dense_w, &b->ffn_dense1_w, &b->ffn_dense2_w}) {
      ReportCUDAErrors(cudaFree(*w));
      *w = nullptr;
    }
  }
  ForEachLayer(weights,
               [this](Int8Dense& layer, const std::vector<float>& w,
                      const std::vector<float>& b, int inputs, bool row_scale) {
                 layer.Init(device_, w, b, inputs, row_scale);
               });
  ReportCUDAErrors(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  ReportCUDAErrors(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
  ReportCUBLASErrors(cublasCreate(&cublas_));
  ReportCUBLASErrors(cublasSetStream(cublas_, stream_));
}

Int8Body::~Int8Body() {
  ReportCUBLASErrors(cublasDestroy(cublas_));
  ReportCUDAErrors(cudaEventDestroy(event_));
  ReportCUDAErrors(cudaStreamDestroy(stream_));
}

void Int8Body::FinishCalibration(const MultiHeadWeights& weights) {
  ForEachLayer(weights, [](Int8Dense& layer, const std::vector<float>& w,
                           const std::vector<float>& b, int,
                           bool) { layer.Calibrate(w, b); });
  calibrating_ = false;
}

// A batch is evaluated as two halves on two streams. A thread block of the
// INT8 GEMM takes a whole SM, so a kernel leaves SMs idle whenever its blocks
// do not fill the GPU; the kernels of the other half use them.
void Int8Body::Eval(int N, half* x, half* input, half* scratch, half* buffer1,
                    half* buffer2, cublasHandle_t cublas, cudaStream_t stream) {
  // The INT8 tensors of EvalPart() with their scales, per position. They fit
  // in `input`, which like all buffers can hold two attention biases.
  const size_t workspace = (64 * (c_ + max_dff_) + 256 * heads_) / 32 * 33;
  const auto part = [&](size_t at, int n, cublasHandle_t cublas,
                        cudaStream_t stream) {
    EvalPart(n, x + at * 64 * c_, buffer1 + at * heads_ * 64 * 64,
             scratch + at * 64 * c_, buffer2 + at * 64 * c_,
             reinterpret_cast<char*>(input) + at * workspace, cublas, stream);
  };
  // The first half fills whole tiles of 128 rows, of which smolgen has `heads`
  // per position: the padding of a tile must not reach into the second half.
  const int step = 128 / std::gcd(heads_, 128);
  const int first = DivUp(N / 2, step) * step;
  if (N < 16 || first >= N || calibrating_) return part(0, N, cublas, stream);
  ReportCUDAErrors(cudaEventRecord(event_, stream));
  ReportCUDAErrors(cudaStreamWaitEvent(stream_, event_, 0));
  part(0, first, cublas, stream);
  part(first, N - first, cublas_, stream_);
  ReportCUDAErrors(cudaEventRecord(event_, stream_));
  ReportCUDAErrors(cudaStreamWaitEvent(stream, event_, 0));
}

// Every INT8 tensor is written by the kernel that computes its values. Where
// possible an output goes over a tensor that was just read: a store to a line
// that has left the L2 costs a transfer from DRAM.
void Int8Body::EvalPart(int N, half* x, half* buffer, half* tmp1, half* tmp2,
                        char* workspace, cublasHandle_t cublas,
                        cudaStream_t stream) {
  const int rows = N * 64;
  const auto take = [&](int n, int k) {
    const size_t codes = static_cast<size_t>(DivUp(n, 128) * 128) * k;
    const Int8Tensor t{reinterpret_cast<int8_t*>(workspace),
                       reinterpret_cast<float*>(workspace + codes)};
    workspace += codes / 32 * 33;
    return t;
  };
  const Int8Tensor a = take(rows, c_);
  const Int8Tensor b = take(rows, max_dff_);
  const Int8Tensor s = take(N * heads_, 256);
  const auto calibrate = [&](Int8Dense& layer, const Int8Tensor& t, int n) {
    if (!calibrating_) return;
    Int8ColumnSum(t, n, layer.k, layer.input_sum.get(), stream);
    layer.input_rows += n;
  };

  // The first block's input in INT8.
  Int8LayerNorm(rows, c_, x, nullptr, nullptr, nullptr, 0.0f, 0.0f,
                &layers_[0].kqv, b, stream);
  for (size_t i = 0; i < blocks_.size(); ++i) {
    const EncoderBlock<half>& block = *blocks_[i];
    Layers& l = layers_[i];
    calibrate(l.kqv, b, rows);

    // Smolgen: the attention bias [N, heads, 64, 64] -> buffer.
    const int compress = block.smol_compress_size_;
    const int hidden1 = block.smol_dense_1_size_;
    const int hidden2 = block.smol_dense_2_size_;
    DenseFp16(cublas, compress, rows, c_, block.smol_compress, x, tmp1);
    DenseFp16(cublas, hidden1, N, 64 * compress, block.smol_dense1_w, tmp1,
              tmp2);
    Int8SmolgenLayerNorm(N, hidden1, tmp1, tmp2, block.smol_dense1_b,
                         block.smol_ln1_gammas, block.smol_ln1_betas,
                         block.smolgen_activation_, nullptr, {}, stream);
    DenseFp16(cublas, hidden2, N, hidden1, block.smol_dense2_w, tmp1, tmp2);
    Int8SmolgenLayerNorm(N, hidden2, nullptr, tmp2, block.smol_dense2_b,
                         block.smol_ln2_gammas, block.smol_ln2_betas,
                         block.smolgen_activation_, &l.smolgen_gen, s, stream);
    calibrate(l.smolgen_gen, s, N * heads_);
    Int8Gemm(device_, s, l.smolgen_gen, buffer, N * heads_, stream);

    // Attention, and its output projection -> buffer.
    Int8Attention(device_, b, l.kqv, buffer, l.mha_dense, a, rows, stream);
    calibrate(l.mha_dense, a, rows);
    Int8Gemm(device_, a, l.mha_dense, buffer, rows, stream);
    Int8LayerNorm(rows, c_, buffer, x, block.ln1_gammas, block.ln1_betas,
                  block.default_eps_, block.alpha_, &l.ffn1, a, stream);
    calibrate(l.ffn1, a, rows);

    // Feed-forward network -> x, and the input of the next block.
    Int8GemmMish(device_, a, l.ffn1, l.ffn2, b, rows, stream);
    calibrate(l.ffn2, b, rows);
    Int8Gemm(device_, b, l.ffn2, x, rows, stream);
    Int8LayerNorm(rows, c_, x, buffer, block.ln2_gammas, block.ln2_betas,
                  block.default_eps_, block.alpha_,
                  i + 1 < layers_.size() ? &layers_[i + 1].kqv : nullptr, b,
                  stream);
  }
}

std::vector<InputPlanes> Int8CalibrationPositions(
    pblczero::NetworkFormat::InputFormat input_format, int count) {
  std::vector<InputPlanes> planes;
  std::mt19937 rng(20261111u);
  while (static_cast<int>(planes.size()) < count) {
    // A game of 8 to 119 random moves; kept if it has not ended.
    PositionHistory history;
    history.Reset(ChessBoard::kStartposBoard, 0, 1);
    auto moves = history.Last().GetBoard().GenerateLegalMoves();
    for (int i = 8 + rng() % 112; i > 0 && !moves.empty(); --i) {
      history.Append(moves[rng() % moves.size()]);
      moves = history.Last().GetBoard().GenerateLegalMoves();
    }
    if (moves.empty()) continue;
    int transform;
    planes.push_back(EncodePositionForNN(
        input_format, history, 8, FillEmptyHistory::FEN_ONLY, &transform));
  }
  return planes;
}

}  // namespace NS_BACKEND
}  // namespace lczero
