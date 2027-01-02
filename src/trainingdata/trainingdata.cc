/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2021 The LCZero Authors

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

#include "trainingdata/trainingdata.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace lczero {

namespace {
std::tuple<float, float> DriftCorrect(float q, float d) {
  // Training data doesn't have a high number of nodes, so there shouldn't be
  // too much drift. Highest known value not caused by backend bug was 1.5e-7.
  const float allowed_eps = 0.000001f;
  if (q > 1.0f) {
    if (q > 1.0f + allowed_eps) {
      CERR << "Unexpectedly large drift in q " << q;
    }
    q = 1.0f;
  }
  if (q < -1.0f) {
    if (q < -1.0f - allowed_eps) {
      CERR << "Unexpectedly large drift in q " << q;
    }
    q = -1.0f;
  }
  if (d > 1.0f) {
    if (d > 1.0f + allowed_eps) {
      CERR << "Unexpectedly large drift in d " << d;
    }
    d = 1.0f;
  }
  if (d < 0.0f) {
    if (d < 0.0f - allowed_eps) {
      CERR << "Unexpectedly large drift in d " << d;
    }
    d = 0.0f;
  }
  float w = (1.0f - d + q) / 2.0f;
  float l = w - q;
  // Assume q drift is rarer than d drift and apply all correction to d.
  if (w < 0.0f || l < 0.0f) {
    float drift = 2.0f * std::min(w, l);
    if (drift < -allowed_eps) {
      CERR << "Unexpectedly large drift correction for d based on q. " << drift;
    }
    d += drift;
    // Since q is in range -1 to 1 - this correction should never push d outside
    // of range, but precision could be lost in calculations so just in case.
    if (d < 0.0f) {
      d = 0.0f;
    }
  }
  return {q, d};
}
}  // namespace

void V6TrainingDataArray::Write(TrainingDataWriter* writer, GameResult result,
                                bool adjudicated) const {
  if (training_data_.empty()) return;
  // Base estimate off of best_m.  If needed external processing can use a
  // different approach.
  float m_estimate = training_data_.back().best_m + training_data_.size() - 1;
  for (auto chunk : training_data_) {
    bool black_to_move = chunk.side_to_move_or_enpassant;
    if (IsCanonicalFormat(static_cast<pblczero::NetworkFormat::InputFormat>(
            chunk.input_format))) {
      black_to_move = (chunk.invariance_info & (1u << 7)) != 0;
    }
    if (result == GameResult::WHITE_WON) {
      chunk.result_q = black_to_move ? -1 : 1;
      chunk.result_d = 0;
    } else if (result == GameResult::BLACK_WON) {
      chunk.result_q = black_to_move ? 1 : -1;
      chunk.result_d = 0;
    } else if (result == GameResult::DRAW) {
      chunk.result_q = 0;
      chunk.result_d = 1;
    } else {
      // The game is undecided, there is no result to store. The rescorer
      // assigns one.
      chunk.result_q = 0;
      chunk.result_d = 0;
    }
    if (adjudicated) {
      chunk.invariance_info |= 1u << 5;  // Game adjudicated.
    }
    if (adjudicated && result == GameResult::UNDECIDED) {
      chunk.invariance_info |= 1u << 4;  // Max game length exceeded.
    }
    chunk.plies_left = m_estimate;
    m_estimate -= 1.0f;
    writer->WriteChunk(chunk);
  }
}

void V6TrainingDataArray::Add(
    const classic::Node* node, const PositionHistory& history,
    classic::Eval best_eval, classic::Eval played_eval, bool best_is_proven,
    Move best_move, Move played_move, std::span<Move> legal_moves,
    const std::optional<EvalResult>& nneval, float policy_softmax_temp,
    const TrainingTargetParams& target_params) {
  V6TrainingData result;
  const auto& position = history.Last();

  // Set version.
  result.version = 6;
  result.input_format = input_format_;

  // Populate planes.
  int transform;
  InputPlanes planes = EncodePositionForNN(
      input_format_, history, 8, fill_empty_history_[position.IsBlackToMove()],
      &transform);
  int plane_idx = 0;
  for (auto& plane : result.planes) {
    plane = ReverseBitsInBytes(planes[plane_idx++].mask);
  }

  // Populate probabilities.
  auto total_n = node->GetChildrenVisits();
  // Prevent garbage/invalid training data from being uploaded to server.
  // It's possible to have N=0 when there is only one legal move in position
  // (due to smart pruning).
  if (total_n == 0 && node->GetNumEdges() != 1) {
    throw Exception("Search generated invalid data!");
  }
  // Set illegal moves to have -1 probability.
  std::fill(std::begin(result.probabilities), std::end(result.probabilities),
            -1);

  const float default_wl = -node->GetWL();
  const float default_d = node->GetD();
  const float default_m = node->GetM();

  const bool use_policy_deblunder =
      total_n > 0 && target_params.policy_deblunder_strength > 0.0f;
  const bool use_soft_target =
      total_n > 0 && target_params.soft_target_beta > 0.0f;

  // Shared pre-scan for post-hoc Policy Deblundering (P6) and/or SoftTarget:
  // find max visited child Q (from root side-to-move perspective).
  double q_max = -2.0;
  bool has_visited = false;
  if (use_policy_deblunder || use_soft_target) {
    for (const auto& child : node->Edges()) {
      if (child.GetN() > 0) {
        q_max = std::max(q_max, static_cast<double>(child.GetWL(default_wl)));
        has_visited = true;
      }
    }
  }

  // Optional P6 post-hoc Policy Deblundering: suppress statistically refuted
  // exploratory visits without altering search dynamics or game variety.
  std::vector<double> deblunder_weights;
  double deblunder_weight_sum = 0.0;
  if (use_policy_deblunder && has_visited) {
    deblunder_weights.reserve(node->GetNumEdges());
    const double strength =
        static_cast<double>(target_params.policy_deblunder_strength);
    const double z_thresh =
        static_cast<double>(target_params.policy_deblunder_z_thresh);
    const double floor_val = std::clamp(
        static_cast<double>(target_params.policy_deblunder_floor), 0.0, 1.0);
    const double se_floor = std::max(
        1e-4, static_cast<double>(target_params.policy_deblunder_se_floor));
    for (const auto& child : node->Edges()) {
      const uint32_t cn = child.GetN();
      if (cn == 0) {
        deblunder_weights.push_back(0.0);
        continue;
      }
      const double n_a = static_cast<double>(cn);
      const double q_a = static_cast<double>(child.GetWL(default_wl));
      const double d_a = static_cast<double>(child.GetD(default_d));
      // WDL-adaptive variance upper bound (0 for exact terminal nodes).
      const double wdl_var =
          child.IsTerminal()
              ? 0.0
              : std::max(0.015, 0.05 * std::max(0.0, 1.0 - d_a - q_a * q_a));
      const double se = std::sqrt(se_floor * se_floor + wdl_var / n_a);
      const double z = std::max(0.0, q_max - q_a) / se;
      const double excess = std::max(0.0, z - z_thresh);
      const double mult =
          floor_val + (1.0 - floor_val) * std::exp(-strength * excess * excess);
      const double w = n_a * mult;
      deblunder_weights.push_back(w);
      deblunder_weight_sum += w;
    }
  }

  // Set moves probabilities according to their relative amount of visits
  // (or P6 deblundered visit weights when enabled).
  // Compute Kullback-Leibler divergence in nats (between policy and visits).
  float kld_sum = 0;
  float total = 0.0;
  size_t edge_idx = 0;
  for (const auto& child : node->Edges()) {
    const Move move = child.GetMove();
    float fracv;
    if (deblunder_weight_sum > 0.0) {
      fracv = static_cast<float>(deblunder_weights[edge_idx] /
                                 deblunder_weight_sum);
    } else {
      fracv = total_n > 0 ? child.GetN() / static_cast<float>(total_n) : 1;
    }
    ++edge_idx;
    if (nneval) {
      size_t move_idx =
          std::find(legal_moves.begin(), legal_moves.end(), move) -
          legal_moves.begin();
      // Undo any softmax temperature in the cached data.
      float P = std::pow(nneval->p[move_idx], policy_softmax_temp);
      if (fracv > 0) {
        kld_sum += fracv * std::log(fracv / P);
      }
      total += P;
    }
    result.probabilities[MoveToNNIndex(move, transform)] = fracv;
  }
  if (nneval) {
    // Add small epsilon for backward compatibility with earlier value of 0.
    auto epsilon = std::numeric_limits<float>::min();
    kld_sum = std::max(kld_sum + std::log(total), 0.0f) + epsilon;
  }
  result.policy_kld = kld_sum;

  const auto& castlings = position.GetBoard().castlings();
  // Populate castlings.
  // For non-frc trained nets, just send 1 like we used to.
  uint8_t our_queen_side = 1;
  uint8_t our_king_side = 1;
  uint8_t their_queen_side = 1;
  uint8_t their_king_side = 1;
  // If frc trained, send the bit mask representing rook position.
  if (Is960CastlingFormat(input_format_)) {
    our_queen_side <<= castlings.our_queenside_rook.idx;
    our_king_side <<= castlings.our_kingside_rook.idx;
    their_queen_side <<= castlings.their_queenside_rook.idx;
    their_king_side <<= castlings.their_kingside_rook.idx;
  }

  result.castling_us_ooo = castlings.we_can_000() ? our_queen_side : 0;
  result.castling_us_oo = castlings.we_can_00() ? our_king_side : 0;
  result.castling_them_ooo = castlings.they_can_000() ? their_queen_side : 0;
  result.castling_them_oo = castlings.they_can_00() ? their_king_side : 0;

  // Other params.
  if (IsCanonicalFormat(input_format_)) {
    result.side_to_move_or_enpassant =
        position.GetBoard().en_passant().as_int() >> 56;
    if ((transform & FlipTransform) != 0) {
      result.side_to_move_or_enpassant =
          ReverseBitsInBytes(result.side_to_move_or_enpassant);
    }
    // Send transform in deprecated move count so rescorer can reverse it to
    // calculate the actual move list from the input data.
    result.invariance_info =
        transform | (position.IsBlackToMove() ? (1u << 7) : 0u);
  } else {
    result.side_to_move_or_enpassant = position.IsBlackToMove() ? 1 : 0;
    result.invariance_info = 0;
  }
  if (best_is_proven) {
    result.invariance_info |= 1u << 3;  // Best node is proven best;
  }
  result.dummy = 0;
  result.rule50_count = position.GetRule50Ply();

  // Game result is undecided.
  result.result_q = 0;
  result.result_d = 1;

  classic::Eval orig_eval;
  if (nneval) {
    orig_eval.wl = nneval->q;
    orig_eval.d = nneval->d;
    orig_eval.ml = nneval->m;
  } else {
    orig_eval.wl = std::numeric_limits<float>::quiet_NaN();
    orig_eval.d = std::numeric_limits<float>::quiet_NaN();
    orig_eval.ml = std::numeric_limits<float>::quiet_NaN();
  }

  // Aggregate evaluation WL.
  result.root_q = default_wl;
  result.best_q = best_eval.wl;
  result.played_q = played_eval.wl;
  result.orig_q = orig_eval.wl;

  // Draw probability of WDL head.
  result.root_d = default_d;
  result.best_d = best_eval.d;
  result.played_d = played_eval.d;
  result.orig_d = orig_eval.d;

  result.root_m = default_m;
  result.best_m = best_eval.ml;
  result.played_m = played_eval.ml;
  result.orig_m = orig_eval.ml;

  // Optional 1-ply post-hoc Boltzmann SoftTarget value extraction:
  // strips root exploration drag without crossing into winner's-curse best_q
  // optimism, keeping (W, D, L) strictly on the simplex.
  if (use_soft_target && has_visited) {
    const double beta = static_cast<double>(target_params.soft_target_beta);
    double soft_w_sum = 0.0;
    double soft_q_sum = 0.0;
    double soft_d_sum = 0.0;
    double soft_m_sum = 0.0;
    for (const auto& child : node->Edges()) {
      const uint32_t cn = child.GetN();
      if (cn == 0) continue;
      const double cq = static_cast<double>(child.GetWL(default_wl));
      const double cd = static_cast<double>(child.GetD(default_d));
      const double cm = static_cast<double>(child.GetM(default_m - 1.0f)) + 1.0;
      const double w = static_cast<double>(cn) * std::exp(beta * (cq - q_max));
      soft_w_sum += w;
      soft_q_sum += w * cq;
      soft_d_sum += w * cd;
      soft_m_sum += w * cm;
    }
    if (soft_w_sum > 0.0) {
      const float soft_q = static_cast<float>(soft_q_sum / soft_w_sum);
      const float soft_d = static_cast<float>(soft_d_sum / soft_w_sum);
      const float soft_m = static_cast<float>(soft_m_sum / soft_w_sum);
      result.root_q = soft_q;
      result.root_d = soft_d;
      result.root_m = soft_m;
      if (target_params.soft_target_best_q && !best_is_proven) {
        result.best_q = soft_q;
        result.best_d = soft_d;
        result.best_m = soft_m;
      }
    }
  }

  std::tie(result.best_q, result.best_d) =
      DriftCorrect(result.best_q, result.best_d);
  std::tie(result.root_q, result.root_d) =
      DriftCorrect(result.root_q, result.root_d);
  std::tie(result.played_q, result.played_d) =
      DriftCorrect(result.played_q, result.played_d);

  result.visits = node->GetN();
  if (position.IsBlackToMove()) {
    best_move.Flip();
    played_move.Flip();
  }
  result.best_idx = MoveToNNIndex(best_move, transform);
  result.played_idx = MoveToNNIndex(played_move, transform);
  result.q_st = 0.0f;

  // Unknown here - will be filled in once the full data has been collected.
  result.plies_left = 0;
  training_data_.push_back(result);
}

}  // namespace lczero
