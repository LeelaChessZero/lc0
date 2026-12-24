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

#include "neural/backends/cuda/int8_bt6_layers.h"

#include <algorithm>

#include "neural/backends/cuda/int8_bt6_fragments.h"
#include "utils/exception.h"

namespace lczero {
namespace NS_BACKEND {
namespace {

constexpr int kModel = 1024;
constexpr int kHeads = 32;
constexpr int kEmbeddingHidden = 2048;
constexpr float kEmbeddingEps = 1e-3f;
constexpr int kEdgePiece = 32;  // Positions.

template <typename T>
DevicePtr<T> Upload(const std::vector<T>& values) {
  T* p = nullptr;
  ReportCUDAErrors(cudaMalloc(&p, values.size() * sizeof(T)));
  ReportCUDAErrors(cudaMemcpy(p, values.data(), values.size() * sizeof(T),
                              cudaMemcpyHostToDevice));
  return DevicePtr<T>(p);
}

// The rows of the layers for Q, K, V and the gate as those of one layer, in the
// order that Bt6Heads needs.
std::vector<float> Heads(std::initializer_list<const std::vector<float>*> parts,
                         int columns) {
  std::vector<float> all;
  for (const auto* p : parts) {
    for (int row = 0; row < kModel; ++row) {
      const int from = row / 32 * 32 + Bt6HeadOrder(row % 32);
      const auto first = p->begin() + static_cast<size_t>(from) * columns;
      all.insert(all.end(), first, first + columns);
    }
  }
  return all;
}

// Rows of a and g in turns of 32, as the gated GEMM wants them.
DevicePtr<half> UploadHalf(const std::vector<float>& values) {
  std::vector<half> h(values.size());
  for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half(values[i]);
  return Upload(h);
}

std::vector<float> Interleave(const std::vector<float>& a,
                              const std::vector<float>& g, int columns) {
  std::vector<float> all;
  all.reserve(a.size() + g.size());
  const size_t step = static_cast<size_t>(32) * columns;
  for (size_t i = 0; i < a.size(); i += step) {
    all.insert(all.end(), a.begin() + i, a.begin() + i + step);
    all.insert(all.end(), g.begin() + i, g.begin() + i + step);
  }
  return all;
}

}  // namespace

Int8Bt6Body::Int8Bt6Body(const MultiHeadWeights& weights,
                         const std::vector<int>& edge_update_after, float eps,
                         float embedding_alpha, bool relu_gate)
    : device_(Int8GetDevice()),
      eps_(eps),
      embedding_alpha_(embedding_alpha),
      blocks_(weights.encoder.size()) {
  for (const auto& e : weights.encoder) {
    const auto& m = e.mha;
    if (!device_.cp_async || m.q_b.size() != kModel ||
        m.dense_b.size() != kModel || m.output_gate_b.size() != kModel ||
        m.attack_w.size() != kHeads * 34 ||
        m.pair_att_w.size() != kHeads * 16 ||
        m.edge_e_w.size() != kHeads * 16 || e.ffn.dense1_b.size() != kModel ||
        e.ffn.dense_gate_w.size() != e.ffn.dense1_w.size()) {
      throw Exception(
          "int8=true needs a GPU with compute capability 8.0 or higher and "
          "blocks of 1024 channels and 32 heads for this type of network.");
    }
  }
  for (size_t i = 0; i < weights.edge_updates.size(); ++i) {
    const auto& u = weights.edge_updates[i];
    if (u.o_e.size() != kHeads * 16 || u.tri_eg_b.size() != 16 ||
        u.ffn_in_b.size() != 64 || u.ffn_rev.size() != u.ffn_in.size()) {
      throw Exception("int8=true does not support this edge stream.");
    }
    const Bt6EdgeFragments f(u.o_e, u.tri_v, u.tri_eg, u.tri_o, u.ffn_in,
                             u.ffn_rev, u.ffn_out);
    updates_.push_back({edge_update_after[i], Upload(f.o_e), Upload(f.tri_in),
                        Upload(f.tri_o), Upload(f.ffn_in), Upload(f.ffn_out),
                        Upload(u.tri_eg_b), Upload(u.ffn_in_b)});
  }
  const auto& ffn = weights.ip_emb_ffn;
  if (weights.ip_emb_b.size() != kModel ||
      ffn.dense1_b.size() != kEmbeddingHidden ||
      ffn.dense2_b.size() != kModel ||
      ffn.dense_gate_w.size() != ffn.dense1_w.size() ||
      weights.ip_mult_gate.size() != 64 * kModel ||
      weights.ip_add_gate.size() != 64 * kModel) {
    throw Exception("int8=true does not support this input embedding.");
  }
  const auto by_square = [&](const std::vector<float>& w, bool relu) {
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
      out[i % 64 * kModel + i / 64] = relu ? std::max(w[i], 0.0f) : w[i];
    }
    return UploadHalf(out);
  };
  embedding_.bias = UploadHalf(weights.ip_emb_b);
  embedding_.gammas = UploadHalf(weights.ip_emb_ln_gammas);
  embedding_.betas = UploadHalf(weights.ip_emb_ln_betas);
  embedding_.mult = by_square(weights.ip_mult_gate, relu_gate);
  embedding_.add = by_square(weights.ip_add_gate, false);
  embedding_.out_gammas = Upload(weights.ip_emb_ffn_ln_gammas);
  embedding_.out_betas = Upload(weights.ip_emb_ffn_ln_betas);
  input_sum_ = Upload(std::vector<float>(
      (blocks_.size() * kBt6Inputs + 1) * kModel + kEmbeddingHidden));
  input_rows_.assign(blocks_.size() * kBt6Inputs + 2, 0);
  ReportCUDAErrors(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
  for (int i = 0; i < kMaxParts - 1; ++i) {
    ReportCUDAErrors(
        cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking));
    ReportCUDAErrors(
        cudaEventCreateWithFlags(&joins_[i], cudaEventDisableTiming));
  }
}

Int8Bt6Body::~Int8Bt6Body() {
  ReportCUDAErrors(cudaEventDestroy(fork_));
  for (int i = 0; i < kMaxParts - 1; ++i) {
    ReportCUDAErrors(cudaEventDestroy(joins_[i]));
    ReportCUDAErrors(cudaStreamDestroy(streams_[i]));
  }
}

void Int8Bt6Body::Collect(int block, Bt6Input input, const half* x, int rows,
                          cudaStream_t stream) {
  const int i = block * kBt6Inputs + input;
  Bt6ColumnSum(x, rows, kModel,
               input_sum_.get() + static_cast<size_t>(i) * kModel, stream);
  input_rows_[i] += rows;
}

void Int8Bt6Body::CollectEmbedding(int layer, const half* x, int rows,
                                   cudaStream_t stream) {
  const size_t i = blocks_.size() * kBt6Inputs + layer;
  Bt6ColumnSum(x, rows, layer == 0 ? kModel : kEmbeddingHidden,
               input_sum_.get() + i * kModel, stream);
  input_rows_[i] += rows;
}

void Int8Bt6Body::FinishCalibration(const MultiHeadWeights& weights) {
  std::vector<float> sums((blocks_.size() * kBt6Inputs + 1) * kModel +
                          kEmbeddingHidden);
  ReportCUDAErrors(cudaMemcpy(sums.data(), input_sum_.get(),
                              sums.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
  const auto z0 = Bt6PairOffsets(weights.pair_t_off);
  {
    std::vector<half> h(z0.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half(z0[i]);
    z0_ = Upload(h);
  }
  final_gammas_ = Upload(weights.encoder_final_norm_gammas);
  final_betas_ = Upload(weights.encoder_final_norm_betas);
  // The layer reads x - mean, for which its bias makes up. i: which input.
  const auto init_layer = [&](Int8Dense& layer, size_t i, int inputs,
                              const std::vector<float>& w,
                              const std::vector<float>& bias, bool row_scale) {
    layer.Init(device_, w, bias, inputs, row_scale);
    const float* s = &sums[i * kModel];
    ReportCUDAErrors(cudaMemcpy(layer.input_sum.get(), s,
                                inputs * sizeof(float),
                                cudaMemcpyHostToDevice));
    layer.input_rows = input_rows_[i];
    layer.Calibrate(w, bias);
    std::vector<float> mean(inputs);
    for (int c = 0; c < inputs; ++c) {
      mean[c] = __half2float(__float2half(s[c] / input_rows_[i]));
    }
    return mean;
  };
  {
    const auto& ffn = weights.ip_emb_ffn;
    const size_t i = blocks_.size() * kBt6Inputs;
    init_layer(
        embedding_.ffn_in, i, kModel,
        Interleave(ffn.dense1_w, ffn.dense_gate_w, kModel),
        Interleave(ffn.dense1_b, std::vector<float>(kEmbeddingHidden), 1),
        true);
    auto w = ffn.dense2_w, bias = ffn.dense2_b;
    for (float& x : w) x *= embedding_alpha_;
    for (float& x : bias) x *= embedding_alpha_;
    init_layer(embedding_.ffn_out, i + 1, kEmbeddingHidden, w, bias, false);
  }
  for (size_t b = 0; b < blocks_.size(); ++b) {
    Block& k = blocks_[b];
    const auto& e = weights.encoder[b];
    const auto& m = e.mha;
    const auto init = [&](Int8Dense& layer, Bt6Input input,
                          const std::vector<float>& w,
                          const std::vector<float>& bias, bool row_scale) {
      return init_layer(layer, b * kBt6Inputs + input, kModel, w, bias,
                        row_scale);
    };
    const auto mu1 =
        init(k.qkvg, kBt6Qkvg,
             Heads({&m.q_w, &m.k_w, &m.v_w, &m.output_gate_w}, kModel),
             Heads({&m.q_b, &m.k_b, &m.v_b, &m.output_gate_b}, 1), true);
    init(k.mha_out, kBt6MhaOut, m.dense_w, m.dense_b, false);
    const std::vector<float> zeros(kModel);
    const auto mu2 =
        init(k.ffn_in, kBt6FfnIn,
             Interleave(e.ffn.dense1_w, e.ffn.dense_gate_w, kModel),
             Interleave(e.ffn.dense1_b, zeros, 1), true);
    init(k.ffn_out, kBt6FfnOut, e.ffn.dense2_w, e.ffn.dense2_b, false);

    const auto norm = [&](int i, const std::vector<float>& gammas,
                          std::vector<float> betas,
                          const std::vector<float>& mu) {
      for (int c = 0; c < kModel; ++c) betas[c] -= mu[c];
      k.gammas[i] = Upload(gammas);
      k.betas[i] = Upload(betas);
    };
    norm(0, e.ln1_gammas, e.ln1_betas, mu1);
    norm(1, e.ln2_gammas, e.ln2_betas, mu2);

    const Bt6AttentionFragments f(m.edge_e_w, m.edge_m_w, m.edge_g_w,
                                  m.edge_g_b, m.edge_t_node, m.edge_t_edge,
                                  m.pair_att_w, z0, m.attack_w, m.attack_gate_q,
                                  m.attack_gate_k);
    k.doors = Upload(f.doors);
    k.offset = Upload(f.offset);
    k.gate = Upload(f.gate);
    k.attack = Upload(f.attack);
    k.pair = Upload(f.pair);
  }
  input_sum_.reset();
  calibrating_ = false;
}

namespace {
// The arrays of an evaluation, for a position each.
constexpr size_t kTokenRows = 64;
constexpr size_t kPairs = 4096;
constexpr size_t kCodes = kTokenRows * kModel;
constexpr size_t kPositionBytes[] = {
    kTokenRows * 4 * kModel,                        // Q, K, V, gate
    kHeads * 4 * sizeof(float),                     // their scales
    kHeads* kPairs * sizeof(half),                  // logits
    2 * (kCodes + kTokenRows * 8 * sizeof(float)),  // INT8 tensors
    kPairs * 16 + 16 * sizeof(float),               // edge state in INT8
    kBt6MaxPairs * (sizeof(uint2) + 32) + 8 * sizeof(int),
};
}  // namespace

// A batch is evaluated in parts on streams of their own, see Int8Body::Eval().
// Small ones gain from a third part. Large ones are split into rounds, one
// after the other in the same memory: with more positions the tensors of a
// block would not fit into the L2 cache.
void Int8Bt6Body::Eval(int N, half* r, const uint64_t* bits, const half* z,
                       half* e, cudaStream_t stream) {
  if (!workspace_) {
    size_t bytes = Bt6EdgeScratchBytes(kMaxAtOnce) + 512;
    for (size_t b : kPositionBytes) bytes += b * kMaxAtOnce + 512;
    char* p = nullptr;
    ReportCUDAErrors(cudaMalloc(&p, bytes));
    workspace_.reset(p);
  }
  constexpr int kUnit = 4;  // positions of a row of the largest tiles
  const int size = DivUp(DivUp(N, DivUp(N, kMaxAtOnce)), kUnit) * kUnit;
  const int parts = size < 16 ? 1 : size < 120 ? 3 : 2;
  int ends[kMaxParts];
  for (int i = 0; i < parts; ++i) {
    ends[i] = DivUp(size * (i + 1) / parts, kUnit) * kUnit;
  }
  if (parts > 1) ReportCUDAErrors(cudaEventRecord(fork_, stream));
  for (int i = 1; i < parts; ++i) {
    ReportCUDAErrors(cudaStreamWaitEvent(streams_[i - 1], fork_, 0));
  }
  for (int begin = 0; begin < N; begin += size) {
    for (int i = 0, first = 0; i < parts; first = ends[i++]) {
      const int count = std::min(ends[i], N - begin) - first;
      if (count <= 0) break;
      EvalPart(begin + first, first, count, r, bits, z, e,
               i == 0 ? stream : streams_[i - 1]);
    }
  }
  for (int i = 1; i < parts; ++i) {
    ReportCUDAErrors(cudaEventRecord(joins_[i - 1], streams_[i - 1]));
    ReportCUDAErrors(cudaStreamWaitEvent(stream, joins_[i - 1], 0));
  }
}

void Int8Bt6Body::EvalPart(int first, int place, int N, half* r,
                           const uint64_t* bits, const half* z, half* e,
                           cudaStream_t stream) {
  const int rows = N * 64;
  char* next = workspace_.get();
  // The part's piece of an array for a round.
  const auto take = [&](size_t per_position) {
    char* p = next + per_position * place;
    next += (per_position * kMaxAtOnce / 256 + 1) * 256;
    return p;
  };
  Bt6Heads heads;
  heads.codes = reinterpret_cast<int8_t*>(take(kPositionBytes[0]));
  heads.scale = reinterpret_cast<float*>(take(kPositionBytes[1]));
  half* logits = reinterpret_cast<half*>(take(kPositionBytes[2]));
  Int8Tensor t[2];
  for (auto& x : t) {
    char* p = take(kPositionBytes[3] / 2);
    x = {reinterpret_cast<int8_t*>(p),
         reinterpret_cast<float*>(p + DivUp(N, 2) * 2 * kCodes)};
  }
  Bt6Edge edge;
  edge.codes = reinterpret_cast<uint32_t*>(take(kPairs * 16));
  edge.scale = reinterpret_cast<float*>(take(16 * sizeof(float)));
  Bt6PairList list;
  list.pairs = reinterpret_cast<uint2*>(take(kBt6MaxPairs * sizeof(uint2)));
  list.deltas = reinterpret_cast<uint4*>(take(kBt6MaxPairs * 32));
  list.end = reinterpret_cast<int*>(take(8 * sizeof(int)));
  void* edge_scratch = take(Bt6EdgeScratchBytes(1));
  r += static_cast<size_t>(first) * kCodes;
  bits += static_cast<size_t>(first) * kPairs;
  z += static_cast<size_t>(first) * kPairs * 16;
  e += static_cast<size_t>(first) * kPairs * 16;

  // Hidden layers go to where the heads are, which nobody needs then: less that
  // the L2 cache has to hold.
  const Int8Tensor hidden{
      heads.codes,
      reinterpret_cast<float*>(heads.codes + DivUp(rows, 128) * size_t{128} *
                                                 kEmbeddingHidden)};
  {
    // The rest of the input embedding.
    const Embedding& b = embedding_;
    Bt6Embedding(rows, r,
                 {b.bias.get(), b.gammas.get(), b.betas.get(), b.mult.get(),
                  b.add.get()},
                 kEmbeddingEps, b.ffn_in, t[0], stream);
    Bt6GemmGated(device_, t[0], b.ffn_in, b.ffn_out, hidden, rows, stream);
    Bt6GemmResidual(device_, hidden, b.ffn_out, r, rows, stream);
    Bt6Norm(device_, rows, r, {b.out_gammas.get(), b.out_betas.get()},
            kEmbeddingEps, r, {}, stream);
  }
  Bt6Pairs(N, bits, z, z0_.get(), list, stream);
  Bt6EdgeCodes(N, e, edge, stream);
  const auto norm = [&](const Block& b, int i) {
    return Bt6NormWeights{b.gammas[i].get(), b.betas[i].get()};
  };
  Bt6Norm(device_, rows, r, norm(blocks_[0], 0), eps_, nullptr, t[0], stream);
  auto update = updates_.begin();
  for (size_t i = 0; i < blocks_.size(); ++i) {
    const Block& b = blocks_[i];
    const bool at_site =
        update != updates_.end() && update->after_block == static_cast<int>(i);
    Bt6GemmHeads(device_, t[0], b.qkvg, heads, rows, stream);
    const Bt6AttentionWeights w{b.doors.get(), b.offset.get(), b.gate.get(),
                                b.attack.get(), b.pair.get()};
    Bt6Attention(N, heads, list, edge, w, b.mha_out, t[1],
                 at_site ? logits : nullptr, stream);
    if (at_site) {
      const Bt6EdgeWeights u{update->o_e.get(),      update->tri_in.get(),
                             update->tri_bias.get(), update->tri_o.get(),
                             update->ffn_in.get(),   update->ffn_bias.get(),
                             update->ffn_out.get()};
      // In pieces, so that what goes through the scratch memory stays in the L2
      // cache.
      for (int n = 0; n < N; n += kEdgePiece) {
        const Bt6Edge out{edge.codes + n * kPairs * 4, edge.scale + n * 16};
        Bt6EdgeUpdate(std::min(kEdgePiece, N - n), e + n * kPairs * 16,
                      logits + n * kPairs * kHeads, u, out, edge_scratch,
                      stream);
      }
      ++update;
    }
    Bt6GemmResidual(device_, t[1], b.mha_out, r, rows, stream);
    Bt6Norm(device_, rows, r, norm(b, 1), eps_, nullptr, t[0], stream);
    Bt6GemmGated(device_, t[0], b.ffn_in, b.ffn_out, hidden, rows, stream);
    Bt6GemmResidual(device_, hidden, b.ffn_out, r, rows, stream);
    if (i + 1 < blocks_.size()) {
      Bt6Norm(device_, rows, r, norm(blocks_[i + 1], 0), eps_, nullptr, t[0],
              stream);
    } else {
      Bt6Norm(device_, rows, r, {final_gammas_.get(), final_betas_.get()}, eps_,
              r, {}, stream);
    }
  }
}

}  // namespace NS_BACKEND
}  // namespace lczero
