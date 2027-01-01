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
#include <cmath>
#include <numeric>

#include "neural/backends/cuda/bt6_layers.h"
#include "neural/backends/cuda/int8_bt6_fragments.h"
#include "utils/exception.h"

namespace lczero {
namespace NS_BACKEND {
namespace {

using Vec = std::vector<float>;

constexpr int kModel = 1024;
constexpr int kHeads = 32;
constexpr int kEmbeddingHidden = 2048;
constexpr float kEmbeddingEps = 1e-3f;

void Check(bool ok) {
  if (!ok) throw Exception("nvfp4_file does not support this network.");
}

// The rows of a layer of a file on the GPU: output j is row rows[j]. half_size:
// for Bt6GemmGated(), which takes half of y.
Fp4Dense Load(const Fp4File::Layer& layer, const std::vector<int>& rows,
              bool half_size) {
  const int n = static_cast<int>(rows.size());
  const int k = static_cast<int>(layer.mean.size());
  const float size = half_size ? 0.5f : 1.0f;
  std::vector<uint8_t> codes(static_cast<size_t>(n) * (k / 2)),
      scales(static_cast<size_t>(n) * (k / 16));
  Vec factor(n), bias(n);
  for (int j = 0; j < n; ++j) {
    const size_t from = rows[j];
    for (int c = 0; c < k; c += 128) {
      std::copy_n(&layer.codes[from * (k / 2) + c / 2], 64,
                  &codes[Fp4CodePlace(n, j, c)]);
    }
    for (int b = 0; b < k / 16; ++b) {
      scales[(static_cast<size_t>(b / 8) * n + j / 64 * 64) * 8 +
             Fp4ScalePlaceB(j % 64, b % 8)] = layer.scales[from * (k / 16) + b];
    }
    factor[j] = layer.factor[from] * size;
    bias[j] = layer.bias[from] * size;
  }
  return {n,
          k,
          Upload(codes),
          Upload(scales),
          Upload(factor),
          Upload(ToHalf(layer.mean)),
          Upload(ToHalf(bias))};
}

// An INT8 layer whose inputs have these means.
void Load(const Vec& w, const Vec& bias, const Vec& mean, bool row_scale,
          Int8Dense* layer) {
  layer->Init(Int8GetDevice(), w, bias, static_cast<int>(mean.size()),
              row_scale);
  layer->input_sum = Upload(mean);
  layer->input_rows = 1;
  layer->Calibrate(w, bias);
}

}  // namespace

SideStream::SideStream() {
  ReportCUDAErrors(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  ReportCUDAErrors(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
  ReportCUDAErrors(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming));
}
SideStream::~SideStream() {
  ReportCUDAErrors(cudaEventDestroy(fork_));
  ReportCUDAErrors(cudaEventDestroy(join_));
  ReportCUDAErrors(cudaStreamDestroy(stream_));
}
void SideStream::Fork(cudaStream_t other) {
  ReportCUDAErrors(cudaEventRecord(fork_, other));
  ReportCUDAErrors(cudaStreamWaitEvent(stream_, fork_, 0));
}
void SideStream::Join(cudaStream_t other) {
  ReportCUDAErrors(cudaEventRecord(join_, stream_));
  ReportCUDAErrors(cudaStreamWaitEvent(other, join_, 0));
}

Bt6Blocks::Bt6Blocks(const MultiHeadWeights& weights,
                     const std::vector<int>& edge_update_after, float eps,
                     float embedding_alpha, const std::string& path)
    : device_(Int8GetDevice()),
      eps_(eps),
      blocks_(weights.encoder.size()),
      updates_(weights.encoder.size()) {
  Check(!blocks_.empty());
  Fp4File file(path);
  file.CheckNetwork(weights.encoder[0].mha.dense_w,
                    weights.encoder[0].ffn.dense2_w);
  Check(file.blocks.size() == blocks_.size());
  Check(edge_update_after.size() == weights.edge_updates.size() &&
        weights.encoder_final_norm_gammas.size() == kModel);
  for (size_t i = 0; i < edge_update_after.size(); ++i) {
    const auto& u = weights.edge_updates[i];
    Check(u.o_e.size() == kHeads * 16 && u.tri_eg_b.size() == 16 &&
          u.ffn_in_b.size() == 64 && u.ffn_rev.size() == u.ffn_in.size());
    const Bt6EdgeFragments f(u.o_e, u.tri_v, u.tri_eg, u.tri_o, u.ffn_in,
                             u.ffn_rev, u.ffn_out);
    updates_.at(edge_update_after[i])
        .reset(new EdgeUpdate{Upload(f.o_e), Upload(f.tri_in), Upload(f.tri_o),
                              Upload(f.ffn_in), Upload(f.ffn_out),
                              Upload(u.tri_eg_b), Upload(u.ffn_in_b)});
  }
  Check(!updates_.back());

  // Output j of a layer is row j of the file, ...
  std::vector<int> same(kModel), head_rows(4 * kModel);
  std::iota(same.begin(), same.end(), 0);
  // ... of the heads another one, and gated layers have 32 values and their 32
  // gates in turns, of which the file has first all values.
  for (int j = 0; j < 4 * kModel; ++j) {
    head_rows[j] = j / 32 * 32 + Bt6HeadOrder(j % 32);
  }
  const auto gated_rows = [](int width) {
    std::vector<int> rows(2 * width);
    for (int j = 0; j < 2 * width; ++j) {
      rows[j] = j / 64 * 32 + j % 32 + j / 32 % 2 * width;
    }
    return rows;
  };

  const auto& ffn = weights.ip_emb_ffn;
  Check(weights.ip_emb_ln_gammas.size() == kModel &&
        weights.ip_mult_gate.size() == 64 * kModel &&
        weights.ip_add_gate.size() == 64 * kModel &&
        ffn.dense1_b.size() == kEmbeddingHidden &&
        ffn.dense_gate_w.size() == ffn.dense1_w.size());
  const auto by_square = [&](const Vec& w, float least) {
    Vec out(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
      out[i % 64 * kModel + i / 64] = std::max(w[i], least);
    }
    return Upload(ToHalf(out));
  };
  embedding_.bias = Upload(ToHalf(weights.ip_emb_b));
  embedding_.gammas = Upload(ToHalf(weights.ip_emb_ln_gammas));
  embedding_.betas = Upload(ToHalf(weights.ip_emb_ln_betas));
  embedding_.mult = by_square(weights.ip_mult_gate, 0.0f);
  embedding_.add = by_square(weights.ip_add_gate, -INFINITY);
  embedding_.out_gammas = Upload(weights.ip_emb_ffn_ln_gammas);
  embedding_.out_betas = Upload(weights.ip_emb_ffn_ln_betas);
  {
    Vec w(static_cast<size_t>(2 * kEmbeddingHidden) * kModel),
        bias(2 * kEmbeddingHidden);
    const std::vector<int> rows = gated_rows(kEmbeddingHidden);
    for (int j = 0; j < 2 * kEmbeddingHidden; ++j) {
      const bool gate = rows[j] >= kEmbeddingHidden;
      const size_t from = rows[j] % kEmbeddingHidden;
      std::copy_n(&(gate ? ffn.dense_gate_w : ffn.dense1_w)[from * kModel],
                  kModel, &w[static_cast<size_t>(j) * kModel]);
      if (!gate) bias[j] = ffn.dense1_b[from];
    }
    Load(w, bias, file.embedding_mean, true, &embedding_.gated);
    w = ffn.dense2_w;
    bias = ffn.dense2_b;
    for (float& x : w) x *= embedding_alpha;
    for (float& x : bias) x *= embedding_alpha;
    Load(w, bias, file.embedding_out_mean, false, &embedding_.gated_out);
  }
  final_gammas_ = Upload(weights.encoder_final_norm_gammas);
  final_betas_ = Upload(weights.encoder_final_norm_betas);

  const Vec z0 = Bt6PairOffsets(weights.pair_t_off);
  for (size_t b = 0; b < blocks_.size(); ++b) {
    const auto& e = weights.encoder[b];
    const auto& m = e.mha;
    Fp4File::Block& from = file.blocks[b];
    Check(m.q_b.size() == kModel && m.dense_b.size() == kModel &&
          m.output_gate_b.size() == kModel &&
          m.attack_w.size() == kHeads * 34 &&
          m.pair_att_w.size() == kHeads * 16 &&
          m.edge_e_w.size() == kHeads * 16 && e.ffn.dense1_b.size() == kModel &&
          e.ffn.dense_gate_w.size() == e.ffn.dense1_w.size());
    // A layer behind a norm. parts: the network's weights for its rows.
    const auto normed = [&](Fp4File::Layer& layer, const Vec& gammas,
                            const std::vector<const Vec*>& parts,
                            const std::vector<int>& rows, bool gated,
                            const Fp4RowGuess& guess) {
      Vec shift(rows.size());
      for (size_t j = 0; j < rows.size(); ++j) {
        const float* w =
            &(*parts[rows[j] / kModel])[static_cast<size_t>(rows[j]) % kModel *
                                        kModel];
        double exact = 0.0, rounded = 0.0;  // W mean, with that in FP16
        for (int c = 0; c < kModel; ++c) {
          const double v = static_cast<double>(w[c]) * gammas[c];
          exact += v * layer.mean[c];
          rounded += v * __half2float(__float2half(layer.mean[c]));
        }
        shift[j] = static_cast<float>(gated ? rounded * 0.5 : rounded);
        float& bias = layer.bias[rows[j]];
        bias = static_cast<float>(bias + (rounded - exact));
      }
      return NormedLayer{Load(layer, rows, gated), Upload(ToHalf(shift)),
                         guess};
    };
    const Bt6AttentionFragments f(m.edge_e_w, m.edge_m_w, m.edge_g_w,
                                  m.edge_g_b, m.edge_t_node, m.edge_t_edge,
                                  m.pair_att_w, z0, m.attack_w, m.attack_gate_q,
                                  m.attack_gate_k);
    blocks_[b] = {
        normed(from.heads, e.ln1_gammas,
               {&m.q_w, &m.k_w, &m.v_w, &m.output_gate_w}, head_rows, false,
               from.guess[0]),
        normed(from.gated, e.ln2_gammas, {&e.ffn.dense1_w, &e.ffn.dense_gate_w},
               gated_rows(kModel), true, from.guess[1]),
        Load(from.attention_out, same, false),
        Load(from.gated_out, same, false),
        Upload(f.doors),
        Upload(f.offset),
        Upload(f.attack),
        Upload(f.gate),
        Upload(f.pair)};
  }
}

void Bt6Blocks::EvalEmbedding(int n, const Arrays& a,
                              cudaStream_t stream) const {
  const int rows = n * 64;
  const auto& e = embedding_;
  Bt6Embedding(
      rows, a.r,
      {e.bias.get(), e.gammas.get(), e.betas.get(), e.mult.get(), e.add.get()},
      kEmbeddingEps, e.gated, a.input, stream);
  Bt6GemmGated(device_, a.input, e.gated, e.gated_out, a.hidden8, rows, stream);
  Bt6GemmResidual(device_, a.hidden8, e.gated_out, a.r, rows, stream);
  Bt6Norm(device_, rows, a.r, {e.out_gammas.get(), e.out_betas.get()},
          kEmbeddingEps, a.r, Int8Tensor{}, stream);
}

Fp4Pack Bt6Blocks::Pack(int k, const Arrays& a) const {
  const NormedLayer& to = norm(k);
  return {a.offsets[k % 2], to.layer.mu.get(), a.parts, a.rows,
          a.norm,           to.guess.unit};
}

Fp4RowNorm Bt6Blocks::RowNorm(int k, const Arrays& a) const {
  const NormedLayer& own = norm(k);
  const NormedLayer& next = norm(std::min(k + 1, 2 * size() - 1));
  return {a.offsets[k % 2],       a.parts,        a.rows,
          own.shift.get(),        own.guess.unit, eps_,
          a.offsets[(k + 1) % 2], next.guess};
}

void Bt6Blocks::EvalBlock(int i, int n, const Arrays& a, float share,
                          SideStream& edges, cudaStream_t stream) const {
  const int rows = n * 64;
  const Block& b = blocks_[i];
  const EdgeUpdate* const update = updates_[i].get();
  // Later inputs are packed by the kernel that writes the residual stream.
  if (i == 0) Bt6Pack(device_, rows, a.r, Pack(0, a), eps_, stream);
  Bt6GemmHeads(device_, a.norm, b.heads.layer, RowNorm(2 * i, a), a.heads, rows,
               stream);
  if (i > 0 && updates_[i - 1]) edges.Join(stream);
  Bt6Attention(n, a.heads, a.list, a.edge,
               {b.doors.get(), b.offset.get(), b.gate.get(), b.attack.get(),
                b.pair.get()},
               b.attention_out, a.attention, update ? a.logits : nullptr,
               stream);
  if (update) {
    edges.Fork(stream);
    // In pieces, so that what goes through the scratch memory stays in the L2
    // cache.
    for (int first = 0; first < n; first += kEdgePiece) {
      const size_t pairs = size_t{4096} * first;
      Bt6EdgeUpdate(
          std::min(kEdgePiece, n - first), a.e + pairs * 16,
          a.logits + pairs * kHeads,
          {update->o_e.get(), update->tri_in.get(), update->tri_bias.get(),
           update->tri_o.get(), update->ffn_in.get(), update->ffn_bias.get(),
           update->ffn_out.get()},
          {a.edge.codes + pairs * 4, a.edge.scale + first * 16}, a.edge_scratch,
          edges);
    }
  }
  const Fp4Pack second = Pack(2 * i + 1, a);
  Bt6GemmResidual(device_, a.attention, b.attention_out, a.r, &second, rows,
                  share, stream);
  Bt6GemmGated(device_, a.norm, b.gated.layer, RowNorm(2 * i + 1, a),
               b.gated_out, a.hidden, rows, share, stream);
  const bool last = i + 1 == size();
  const Fp4Pack next = last ? Fp4Pack{} : Pack(2 * i + 2, a);
  Bt6GemmResidual(device_, a.hidden, b.gated_out, a.r, last ? nullptr : &next,
                  rows, share, stream);
}

void Bt6Blocks::EvalNorm(int n, const Arrays& a, cudaStream_t stream) const {
  Bt6Norm(device_, n * 64, a.r, {final_gammas_.get(), final_betas_.get()}, eps_,
          a.r, Int8Tensor{}, stream);
}

}  // namespace NS_BACKEND
}  // namespace lczero
