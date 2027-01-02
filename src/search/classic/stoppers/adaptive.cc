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

#include "search/classic/stoppers/adaptive.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "search/classic/stoppers/legacy.h"
#include "search/classic/stoppers/stoppers.h"
#include "utils/mutex.h"

namespace lczero {
namespace classic {
namespace {

// Structural safety floors and feature normalization scales for adaptive
// time allocation. All primary weights, pacing rates, and budget caps are
// configurable via AdaptiveTimeParams.
constexpr double kMinFairMoveMs = 10.0;
constexpr int64_t kEmaNpsMinTimeMs = 40;
constexpr double kLiveNpsNodeOffset = 300.0;
constexpr int kMaxBookBonusPlies = 12;

constexpr double kBatchEmaHarmonicOrder = 3.0;
constexpr int64_t kLeaderFlipMinNodes = 64;
constexpr uint32_t kRivalMinVisits = 4;
constexpr uint32_t kOverturnMinVisits = 16;
constexpr float kOverturnQGap = -0.002f;
constexpr float kOverturnEmaMargin = 0.012f;
constexpr float kOverturnMinVisitRatio = 0.15f;
constexpr float kLeaderFlipMinVisitRatio = 0.20f;

constexpr float kVisitRatioCenter = 0.30f;
constexpr float kVisitRatioSlope = 1.4f;
constexpr float kVisitRatioMin = -0.55f;
constexpr float kVisitRatioMax = 0.75f;

constexpr float kQGapCenter = 0.035f;
constexpr float kQGapScale = 0.08f;
constexpr float kQGapMin = -0.75f;
constexpr float kQGapMax = 0.55f;

constexpr float kSharpnessDrawCenter = 0.45f;
constexpr float kSharpnessSlope = 1.15f;
constexpr float kDecisiveQThreshold = 0.45f;
constexpr float kDecisiveQSlope = 1.4f;
constexpr float kSharpnessMin = -0.75f;
constexpr float kSharpnessMax = 0.45f;

constexpr float kReuseClamp = 0.60f;

constexpr int64_t kQShiftMinNodes = 48;
constexpr float kQShiftCenter = 0.015f;
constexpr float kQShiftScale = 0.055f;
constexpr float kQShiftMin = -0.25f;
constexpr float kQShiftMax = 0.80f;

// Configuration parameters for AdaptiveTimeManager.
// Every parameter can be overridden via --time-manager=adaptive(key=value,...).
struct AdaptiveTimeParams {
  explicit AdaptiveTimeParams(const OptionsDict& params)
      : init_log_pace(params.GetOrDefault<float>("init-log-pace", 1.00f)),
        pace_rate(params.GetOrDefault<float>("pace-rate", 0.12f)),
        min_log_pace(params.GetOrDefault<float>("min-log-pace", -0.40f)),
        max_log_pace(params.GetOrDefault<float>("max-log-pace", 1.85f)),
        min_pace_ratio(params.GetOrDefault<float>("min-pace-ratio", 0.10f)),
        max_pace_ratio(params.GetOrDefault<float>("max-pace-ratio", 3.5f)),
        min_diff_mult(params.GetOrDefault<float>("min-diff-mult", 0.25f)),
        max_diff_mult(params.GetOrDefault<float>("max-diff-mult", 3.20f)),
        max_single_move_fraction(
            params.GetOrDefault<float>("max-single-move-fraction", 0.35f)),
        repeating_tc_guard_moves(
            params.GetOrDefault<int>("repeating-tc-guard-moves", 3)),
        sp_tolerance_fraction(
            params.GetOrDefault<float>("sp-tolerance-fraction", 0.08f)),
        sp_min_tolerance_ms(
            params.GetOrDefault<int>("sp-min-tolerance-ms", 10)),
        sp_max_tolerance_ms(
            params.GetOrDefault<int>("sp-max-tolerance-ms", 200)),
        sp_min_nodes(params.GetOrDefault<int>("sp-min-nodes", 256)),
        nps_ema_alpha(params.GetOrDefault<float>("nps-ema-alpha", 0.30f)),
        nps_blend_window_ms(
            params.GetOrDefault<float>("nps-blend-window-ms", 120.0f)),
        visit_ratio_weight(
            params.GetOrDefault<float>("visit-ratio-weight", 0.75f)),
        q_gap_weight(params.GetOrDefault<float>("q-gap-weight", 0.75f)),
        leader_flip_weight(
            params.GetOrDefault<float>("leader-flip-weight", 0.20f)),
        q_overturn_weight(
            params.GetOrDefault<float>("q-overturn-weight", 0.60f)),
        overturn_spf(params.GetOrDefault<float>("overturn-spf", 1.0f)),
        sharpness_weight(params.GetOrDefault<float>("sharpness-weight", 0.65f)),
        reuse_weight(params.GetOrDefault<float>("reuse-weight", 0.70f)),
        reuse_center(params.GetOrDefault<float>("reuse-center", 0.50f)),
        q_shift_weight(params.GetOrDefault<float>("q-shift-weight", 0.30f)) {}

  // Integral pacing controller parameters.
  const float init_log_pace;
  const float pace_rate;
  const float min_log_pace;
  const float max_log_pace;
  const float min_pace_ratio;
  const float max_pace_ratio;

  // Per-move difficulty multiplier and safety cap parameters.
  const float min_diff_mult;
  const float max_diff_mult;
  const float max_single_move_fraction;
  const int repeating_tc_guard_moves;

  // Smart-pruning tolerance and cross-move NPS smoothing parameters.
  const float sp_tolerance_fraction;
  const int sp_min_tolerance_ms;
  const int sp_max_tolerance_ms;
  const int sp_min_nodes;
  const float nps_ema_alpha;
  const float nps_blend_window_ms;

  // Move-complexity log-multiplier signal weights.
  const float visit_ratio_weight;
  const float q_gap_weight;
  const float leader_flip_weight;
  const float q_overturn_weight;
  const float overturn_spf;
  const float sharpness_weight;
  const float reuse_weight;
  const float reuse_center;
  const float q_shift_weight;
};

void UpdateEmaNps(const IterationStats& stats, double* ema_nps,
                  float ema_alpha, int64_t min_nodes) {
  if (!ema_nps || stats.nodes_since_movestart < min_nodes ||
      stats.time_since_movestart < kEmaNpsMinTimeMs) {
    return;
  }
  const double move_nps =
      1000.0 * stats.nodes_since_movestart / stats.time_since_movestart;
  const double alpha = std::clamp(static_cast<double>(ema_alpha), 0.0, 1.0);
  *ema_nps = (*ema_nps <= 0.0) ? move_nps
                               : ((1.0 - alpha) * (*ema_nps) + alpha * move_nps);
}

class FirstMoveStopper : public TimeLimitStopper {
 public:
  FirstMoveStopper(int64_t deadline_ms, double* ema_nps, float nps_ema_alpha,
                   int64_t nps_min_nodes)
      : TimeLimitStopper(deadline_ms),
        ema_nps_(ema_nps),
        nps_ema_alpha_(nps_ema_alpha),
        nps_min_nodes_(nps_min_nodes) {}
  void OnSearchDone(const IterationStats& stats) override {
    UpdateEmaNps(stats, ema_nps_, nps_ema_alpha_, nps_min_nodes_);
  }

 private:
  double* const ema_nps_;
  const float nps_ema_alpha_;
  const int64_t nps_min_nodes_;
};

// Adaptive time-allocation stopper for AdaptiveTimeManager.
// Combines an amortized integral pacing controller across moves with a dynamic
// per-move difficulty multiplier driven by root-edge competition, value
// instability, tree-reuse ratio, and sharpness/decisiveness.
class AdaptiveTimeStopper : public SearchStopper {
 public:
  AdaptiveTimeStopper(int64_t hard_cap_ms, double fair_move_ms,
                      double nom_target_base_ms,
                      const AdaptiveTimeParams& params, double* log_pace,
                      double* ema_nps)
      : hard_cap_ms_(hard_cap_ms),
        fair_move_ms_(fair_move_ms),
        nom_target_base_ms_(nom_target_base_ms),
        eff_tol_ms_(std::clamp<int64_t>(
            static_cast<int64_t>(params.sp_tolerance_fraction * fair_move_ms),
            params.sp_min_tolerance_ms, params.sp_max_tolerance_ms)),
        params_(params),
        log_pace_(log_pace),
        ema_nps_(ema_nps) {}

  bool ShouldStop(const IterationStats& stats, StoppersHints* hints) override {
    if (stats.time_since_movestart >= hard_cap_ms_) {
      LOGFILE << "Stopping search: Reached adaptive hard time cap ("
              << hard_cap_ms_ << "ms).";
      return true;
    }

    bool q_overturn = false;
    const double diff_mult = ComputeDifficultyMultiplier(stats, &q_overturn);
    const int64_t target_ms = static_cast<int64_t>(
        std::min<double>(hard_cap_ms_, nom_target_base_ms_ * diff_mult));
    const int64_t rem_ms = target_ms - stats.time_since_movestart;
    hints->UpdateEstimatedRemainingTimeMs(std::max<int64_t>(0, rem_ms));
    if (rem_ms <= 0) {
      LOGFILE << "Stopping search: Reached adaptive target time (" << target_ms
              << "ms).";
      return true;
    }
    hints->UpdateSmartPruningToleranceMs(eff_tol_ms_);
    hints->UpdateSmartPruningMinNodes(params_.sp_min_nodes);
    if (q_overturn) {
      hints->UpdateSmartPruningFactorOverride(params_.overturn_spf);
    }
    UpdateNpsHint(stats, hints);
    return false;
  }

  void OnSearchDone(const IterationStats& stats) override {
    if (log_pace_) {
      const double ratio = std::clamp(
          static_cast<double>(stats.time_since_movestart) /
              std::max(kMinFairMoveMs, fair_move_ms_),
          static_cast<double>(params_.min_pace_ratio),
          static_cast<double>(params_.max_pace_ratio));
      *log_pace_ = std::clamp(
          *log_pace_ + static_cast<double>(params_.pace_rate) * (1.0 - ratio),
          static_cast<double>(params_.min_log_pace),
          static_cast<double>(params_.max_log_pace));
    }
    UpdateEmaNps(stats, ema_nps_, params_.nps_ema_alpha, params_.sp_min_nodes);
  }

 private:
  struct EdgeState {
    uint32_t prev_n = 0;
    float prev_wl = 0.0f;
    float ema_h3 = 0.0f;
    float q_init = 0.0f;
    bool ema_init = false;
    bool q_init_set = false;
  };

  void UpdateBatchEma(const IterationStats& stats) REQUIRES(mutex_) {
    const size_t num_edges = stats.edge_n.size();
    if (edge_state_.size() != num_edges) {
      edge_state_.assign(num_edges, EdgeState{});
    }
    for (size_t i = 0; i < num_edges; ++i) {
      const uint32_t n_cur = stats.edge_n[i];
      const float q_cur = stats.edge_wl[i];
      if (n_cur == 0) continue;
      EdgeState& st = edge_state_[i];
      if (!st.q_init_set) {
        st.q_init = q_cur;
        st.q_init_set = true;
      }
      if (!st.ema_init) {
        st.ema_h3 = q_cur;
        st.ema_init = true;
      } else if (n_cur > st.prev_n) {
        const double dn = static_cast<double>(n_cur - st.prev_n);
        const double v_batch = std::clamp(
            (static_cast<double>(n_cur) * q_cur -
             static_cast<double>(st.prev_n) * st.prev_wl) /
                dn,
            -1.0, 1.0);
        const double alpha = std::min(
            1.0,
            kBatchEmaHarmonicOrder * dn / (static_cast<double>(n_cur) + 2.0));
        st.ema_h3 =
            static_cast<float>(st.ema_h3 + alpha * (v_batch - st.ema_h3));
      }
      st.prev_n = n_cur;
      st.prev_wl = q_cur;
    }
  }

  double ComputeDifficultyMultiplier(const IterationStats& stats,
                                     bool* q_overturn) {
    Mutex::Lock lock(mutex_);
    const size_t num_edges = stats.edge_n.size();
    if (num_edges < 2 || stats.edge_wl.size() != num_edges ||
        stats.edge_d.size() != num_edges) {
      return 1.0;
    }

    UpdateBatchEma(stats);

    // Find top-2 root edges by visit count.
    size_t idx0 = 0;
    size_t idx1 = 1;
    if (stats.edge_n[1] > stats.edge_n[0]) std::swap(idx0, idx1);
    for (size_t i = 2; i < num_edges; ++i) {
      if (stats.edge_n[i] > stats.edge_n[idx0]) {
        idx1 = idx0;
        idx0 = i;
      } else if (stats.edge_n[i] > stats.edge_n[idx1]) {
        idx1 = i;
      }
    }
    const uint32_t n1 = stats.edge_n[idx0];
    const uint32_t n2 = stats.edge_n[idx1];
    if (n1 == 0) return 1.0;

    if (init_best_idx_ < 0 &&
        stats.nodes_since_movestart >= kLeaderFlipMinNodes) {
      init_best_idx_ = static_cast<int>(idx0);
    } else if (init_best_idx_ >= 0 && static_cast<int>(idx0) != init_best_idx_) {
      leader_flipped_ = true;
    }

    const float q1 = stats.edge_wl[idx0];
    const float d1 = stats.edge_d[idx0];
    std::optional<float> best_other_q;
    for (size_t i = 0; i < num_edges; ++i) {
      if (i != idx0 && stats.edge_n[i] >= kRivalMinVisits &&
          (!best_other_q || stats.edge_wl[i] > *best_other_q)) {
        best_other_q = stats.edge_wl[i];
      }
    }

    const float n_ratio =
        static_cast<float>(n2) / std::max(1.0f, static_cast<float>(n1));
    const bool q_gap_overturn =
        best_other_q && (q1 - *best_other_q) < kOverturnQGap;
    *q_overturn =
        q_gap_overturn ||
        (edge_state_[idx0].ema_init && edge_state_[idx1].ema_init &&
         edge_state_[idx1].ema_h3 >
             edge_state_[idx0].ema_h3 + kOverturnEmaMargin &&
         n2 >= kOverturnMinVisits && n_ratio > kOverturnMinVisitRatio);

    float log_m = 0.0f;
    // 1. Root visit competition and Q-gap closeness.
    log_m += params_.visit_ratio_weight *
             std::clamp((n_ratio - kVisitRatioCenter) * kVisitRatioSlope,
                        kVisitRatioMin, kVisitRatioMax);
    const float q_gap_term =
        best_other_q
            ? std::clamp((kQGapCenter - (q1 - *best_other_q)) / kQGapScale,
                         kQGapMin, kQGapMax)
            : kQGapMin;
    log_m += params_.q_gap_weight * q_gap_term;
    if (leader_flipped_ && n_ratio > kLeaderFlipMinVisitRatio) {
      log_m += params_.leader_flip_weight;
    }
    if (*q_overturn) {
      log_m += params_.q_overturn_weight;
    }

    // 2. Position sharpness (low draw probability) minus decisiveness (|Q|).
    const float sharpness = (kSharpnessDrawCenter - d1) * kSharpnessSlope;
    const float decisiveness =
        std::max(0.0f, std::fabs(q1) - kDecisiveQThreshold) * kDecisiveQSlope;
    log_m += params_.sharpness_weight *
             std::clamp(sharpness - decisiveness, kSharpnessMin, kSharpnessMax);

    // 3. Tree-reuse modulation: spend less on heavily pre-searched lines and
    //    more on fresh/surprising positions.
    const double init_n = static_cast<double>(
        std::max<int64_t>(0, stats.total_nodes - stats.nodes_since_movestart));
    const double est_nps =
        (ema_nps_ && *ema_nps_ > 0.0)
            ? *ema_nps_
            : ((stats.time_since_movestart > 0 &&
                stats.nodes_since_movestart > 0)
                   ? 1000.0 *
                         (stats.nodes_since_movestart + kLiveNpsNodeOffset) /
                         static_cast<double>(stats.time_since_movestart)
                   : 0.0);
    if (est_nps > 0.0) {
      const double fair_nodes =
          std::max(1.0, (fair_move_ms_ / 1000.0) * est_nps);
      const float reuse_ratio =
          static_cast<float>(init_n / (init_n + fair_nodes));
      log_m += params_.reuse_weight *
               std::clamp(params_.reuse_center - reuse_ratio, -kReuseClamp,
                          kReuseClamp);
    }

    // 4. Move-session leader Q shift.
    if (edge_state_[idx0].q_init_set &&
        stats.nodes_since_movestart >= kQShiftMinNodes) {
      log_m += params_.q_shift_weight *
               std::clamp((std::fabs(q1 - edge_state_[idx0].q_init) -
                           kQShiftCenter) /
                              kQShiftScale,
                          kQShiftMin, kQShiftMax);
    }

    return std::clamp(std::exp(log_m), params_.min_diff_mult,
                      params_.max_diff_mult);
  }

  void UpdateNpsHint(const IterationStats& stats, StoppersHints* hints) const {
    if (!ema_nps_ || *ema_nps_ <= 0.0 || params_.nps_blend_window_ms <= 0.0f ||
        stats.time_since_movestart <= 0 || stats.nodes_since_movestart <= 0 ||
        stats.time_since_movestart >= params_.nps_blend_window_ms) {
      return;
    }
    const double w_live = std::clamp(
        static_cast<double>(stats.time_since_movestart) /
            static_cast<double>(params_.nps_blend_window_ms),
        0.0, 1.0);
    const double live_nps =
        1000.0 * (stats.nodes_since_movestart + kLiveNpsNodeOffset) /
        std::max<double>(1.0, stats.time_since_movestart);
    const double est_nps = w_live * live_nps + (1.0 - w_live) * (*ema_nps_);
    hints->UpdateEstimatedNps(static_cast<float>(std::max(1.0, est_nps)));
  }

  const int64_t hard_cap_ms_;
  const double fair_move_ms_;
  const double nom_target_base_ms_;
  const int64_t eff_tol_ms_;
  const AdaptiveTimeParams& params_;
  double* const log_pace_;
  double* const ema_nps_;

  Mutex mutex_;
  std::vector<EdgeState> edge_state_ GUARDED_BY(mutex_);
  int init_best_idx_ GUARDED_BY(mutex_) = -1;
  bool leader_flipped_ GUARDED_BY(mutex_) = false;
};

class AdaptiveTimeManager : public TimeManager {
 public:
  AdaptiveTimeManager(int64_t move_overhead, const OptionsDict& params)
      : move_overhead_(move_overhead),
        slowmover_(params.GetOrDefault<float>("slowmover", 1.0f)),
        time_curve_midpoint_(
            params.GetOrDefault<float>("midpoint-move", 51.5f)),
        time_curve_steepness_(params.GetOrDefault<float>("steepness", 7.0f)),
        first_move_bonus_(params.GetOrDefault<float>("first-move-bonus", 1.8f)),
        book_ply_bonus_(params.GetOrDefault<float>("book-ply-bonus", 0.25f)),
        adaptive_params_(params),
        log_pace_(adaptive_params_.init_log_pace) {}
  std::unique_ptr<SearchStopper> GetStopper(const GoParams& params,
                                            const Position& position,
                                            size_t /*total_memory*/,
                                            size_t /*avg_node_size*/,
                                            uint32_t /*nodes*/) override;

 private:
  const int64_t move_overhead_;
  const float slowmover_;
  const float time_curve_midpoint_;
  const float time_curve_steepness_;
  // When starting a game from a book, add bonus time per ply of the book.
  const float first_move_bonus_;
  const float book_ply_bonus_;
  const AdaptiveTimeParams adaptive_params_;
  bool first_move_of_game_ = true;
  // No need to be atomic as only one thread will update it.
  double log_pace_;
  double ema_nps_ = 0.0;
};

std::unique_ptr<SearchStopper> AdaptiveTimeManager::GetStopper(
    const GoParams& params, const Position& position, size_t /*total_memory*/,
    size_t /*avg_node_size*/, uint32_t /*nodes*/) {
  const bool is_black = position.IsBlackToMove();
  const std::optional<int64_t>& time = (is_black ? params.btime : params.wtime);
  // If no time limit is given, don't stop on this condition.
  if (params.infinite || params.ponder || !time) return nullptr;

  const std::optional<int64_t>& inc = is_black ? params.binc : params.winc;
  const int increment = inc ? std::max(int64_t(0), *inc) : 0;

  float movestogo = ComputeEstimatedMovesToGo(
      position.GetGamePly(), time_curve_midpoint_, time_curve_steepness_);

  // If the number of moves remaining until the time control are less than
  // the estimated number of moves left in the game, then use the number of
  // moves until the time control instead.
  if (params.movestogo &&
      *params.movestogo > 0 &&  // Ignore non-standard uci command.
      *params.movestogo < movestogo) {
    movestogo = *params.movestogo;
  }

  // Total time, including increments, until time control.
  auto total_moves_time =
      std::max(0.0f, *time + increment * (movestogo - 1) - move_overhead_);

  const double fair_move = std::max<double>(
      kMinFairMoveMs, total_moves_time / std::max(1.0f, movestogo));
  const int64_t max_safe_budget = *time - move_overhead_;
  if (first_move_of_game_) {
    first_move_of_game_ = false;
    const double first_move_time =
        fair_move * (1.0 + first_move_bonus_ +
                     book_ply_bonus_ *
                         std::min(kMaxBookBonusPlies, position.GetGamePly()));
    const int64_t deadline = std::min<int64_t>(
        static_cast<int64_t>(first_move_time), max_safe_budget);
    LOGFILE << "Adaptive Move 1 budgeted time: " << deadline
            << "ms. Remaining " << *time << "ms(-" << move_overhead_
            << "ms overhead)";
    return std::make_unique<FirstMoveStopper>(
        deadline, &ema_nps_, adaptive_params_.nps_ema_alpha,
        adaptive_params_.sp_min_nodes);
  }
  const double nom_target_base = std::exp(log_pace_) * fair_move * slowmover_;
  const bool near_tc =
      params.movestogo && *params.movestogo > 0 &&
      *params.movestogo <= adaptive_params_.repeating_tc_guard_moves;
  const double single_move_cap =
      near_tc ? static_cast<double>(max_safe_budget)
              : (adaptive_params_.max_single_move_fraction *
                     std::max<int64_t>(0, max_safe_budget) +
                 increment);
  const double hard_cap_f = std::min<double>(
      max_safe_budget,
      std::min<double>(
          single_move_cap,
          std::max(fair_move,
                   nom_target_base * adaptive_params_.max_diff_mult)));
  const int64_t hard_cap = static_cast<int64_t>(hard_cap_f);
  LOGFILE << "Adaptive time budget: fair_move=" << fair_move
          << "ms nom_target=" << nom_target_base << "ms hard_cap=" << hard_cap
          << "ms log_pace=" << log_pace_;
  return std::make_unique<AdaptiveTimeStopper>(
      hard_cap, fair_move, nom_target_base, adaptive_params_, &log_pace_,
      &ema_nps_);
}

}  // namespace

std::unique_ptr<TimeManager> MakeAdaptiveTimeManager(
    int64_t move_overhead, const OptionsDict& params) {
  return std::make_unique<AdaptiveTimeManager>(move_overhead, params);
}

}  // namespace classic
}  // namespace lczero
