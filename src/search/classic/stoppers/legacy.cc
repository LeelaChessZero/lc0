/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2020 The LCZero Authors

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

#include "search/classic/stoppers/legacy.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "search/classic/stoppers/stoppers.h"
#include "utils/mutex.h"

namespace lczero {
namespace classic {

float ComputeEstimatedMovesToGo(int ply, float midpoint, float steepness) {
  // An analysis of chess games shows that the distribution of game lengths
  // looks like a log-logistic distribution. The mean residual time function
  // calculates how many more moves are expected in the game given that we are
  // at the current ply. Given that this function can be expensive to compute,
  // we calculate the median residual time function instead. This is derived and
  // shown to be similar to the mean residual time in "Some Useful Properties of
  // Log-Logistic Random Variables for Health Care Simulations" (Clark &
  // El-Taha, 2015).
  // midpoint: The median length of games.
  // steepness: How quickly the function drops off from its maximum value,
  // around the midpoint.
  const float move = ply / 2.0f;
  return midpoint * std::pow(1 + 2 * std::pow(move / midpoint, steepness),
                             1 / steepness) -
         move;
}

namespace {

// Structural safety floors and feature normalization scales for adaptive
// time allocation. All primary weights, pacing rates, and budget caps are
// configurable via AdaptiveTimeParams.
constexpr double kMinFairMoveMs = 10.0;
constexpr int64_t kMinHardCapMs = 15;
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

constexpr float kPhaseMidOffset = 0.50f;
constexpr float kReuseClamp = 0.60f;

constexpr uint32_t kDepthDivMinLeaderNodes = 48;
constexpr uint32_t kDepthDivMinRivalNodes = 32;
constexpr float kDepthDivCenter = 0.012f;
constexpr float kDepthDivScale = 0.045f;
constexpr float kDepthDivMin = -0.25f;
constexpr float kDepthDivMax = 0.90f;

constexpr float kQShiftCenter = 0.015f;
constexpr float kQShiftScale = 0.055f;
constexpr float kQShiftMin = -0.25f;
constexpr float kQShiftMax = 0.80f;

constexpr float kFastDriftCenter = 0.010f;
constexpr float kFastDriftScale = 0.030f;
constexpr float kFastDriftMin = -0.25f;
constexpr float kFastDriftMax = 0.80f;

// Configuration parameters for adaptive pacing in LegacyTimeManager.
// Every parameter can be overridden via --time-manager=legacy(key=value,...).
struct AdaptiveTimeParams {
  explicit AdaptiveTimeParams(const OptionsDict& params)
      : init_log_pace(params.GetOrDefault<float>("init-log-pace", 0.80f)),
        pace_rate(params.GetOrDefault<float>("pace-rate", 0.09f)),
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
            params.GetOrDefault<float>("sp-tolerance-fraction", 0.25f)),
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
        phase_weight(params.GetOrDefault<float>("phase-weight", 0.30f)),
        phase_center_ply(
            params.GetOrDefault<float>("phase-center-ply", 56.0f)),
        phase_width_ply(params.GetOrDefault<float>("phase-width-ply", 22.0f)),
        reuse_weight(params.GetOrDefault<float>("reuse-weight", 0.70f)),
        reuse_center(params.GetOrDefault<float>("reuse-center", 0.50f)),
        depth_divergence_weight(
            params.GetOrDefault<float>("depth-divergence-weight", 0.40f)),
        q_shift_weight(params.GetOrDefault<float>("q-shift-weight", 0.30f)),
        fast_drift_weight(
            params.GetOrDefault<float>("fast-drift-weight", 0.30f)) {}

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

  // Move-complexity log-multiplier signal weights and curves.
  const float visit_ratio_weight;
  const float q_gap_weight;
  const float leader_flip_weight;
  const float q_overturn_weight;
  const float overturn_spf;
  const float sharpness_weight;
  const float phase_weight;
  const float phase_center_ply;
  const float phase_width_ply;
  const float reuse_weight;
  const float reuse_center;
  const float depth_divergence_weight;
  const float q_shift_weight;
  const float fast_drift_weight;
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
  *ema_nps =
      (*ema_nps <= 0.0) ? move_nps : ((1.0 - alpha) * (*ema_nps) + alpha * move_nps);
}

class LegacyStopper : public TimeLimitStopper {
 public:
  LegacyStopper(int64_t deadline_ms, int64_t* time_piggy_bank,
                double* ema_nps = nullptr, float nps_ema_alpha = 0.30f,
                int64_t nps_min_nodes = 256)
      : TimeLimitStopper(deadline_ms),
        time_piggy_bank_(time_piggy_bank),
        ema_nps_(ema_nps),
        nps_ema_alpha_(nps_ema_alpha),
        nps_min_nodes_(nps_min_nodes) {}
  void OnSearchDone(const IterationStats& stats) override {
    if (time_piggy_bank_) {
      *time_piggy_bank_ += GetTimeLimitMs() - stats.time_since_movestart;
    }
    UpdateEmaNps(stats, ema_nps_, nps_ema_alpha_, nps_min_nodes_);
  }

 private:
  int64_t* const time_piggy_bank_;
  double* const ema_nps_;
  const float nps_ema_alpha_;
  const int64_t nps_min_nodes_;
};

// Adaptive time-allocation stopper for LegacyTimeManager.
// Combines an amortized integral pacing controller across moves with a dynamic
// per-move difficulty multiplier driven by root-edge competition, value
// instability, tree-reuse ratio, sharpness/decisiveness, and game phase.
class AdaptiveTimeStopper : public SearchStopper {
 public:
  AdaptiveTimeStopper(int64_t hard_cap_ms, double fair_move_ms,
                      double nom_target_base_ms, int ply,
                      const AdaptiveTimeParams& params, double* log_pace,
                      double* ema_nps)
      : hard_cap_ms_(hard_cap_ms),
        fair_move_ms_(fair_move_ms),
        nom_target_base_ms_(nom_target_base_ms),
        eff_tol_ms_(std::clamp<int64_t>(
            static_cast<int64_t>(params.sp_tolerance_fraction * fair_move_ms),
            params.sp_min_tolerance_ms, params.sp_max_tolerance_ms)),
        ply_(ply),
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
    const double target_ms =
        std::min<double>(hard_cap_ms_, nom_target_base_ms_ * diff_mult);

    const int64_t rem_ms = std::max<int64_t>(
        0, static_cast<int64_t>(target_ms) - stats.time_since_movestart);
    hints->UpdateEstimatedRemainingTimeMs(rem_ms);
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
  void UpdateBatchEma(const IterationStats& stats) REQUIRES(mutex_) {
    const size_t num_edges = stats.edge_n.size();
    if (prev_n_.size() != num_edges) {
      prev_n_.assign(num_edges, 0);
      prev_wl_.assign(num_edges, 0.0f);
      ema_h3_.assign(num_edges, 0.0f);
      ema_init_.assign(num_edges, 0);
      q_init_.assign(num_edges, 0.0f);
      q_init_set_.assign(num_edges, 0);
    }
    for (size_t i = 0; i < num_edges; ++i) {
      const uint32_t n_cur = stats.edge_n[i];
      const float q_cur = stats.edge_wl[i];
      if (n_cur == 0) continue;
      if (!q_init_set_[i]) {
        q_init_[i] = q_cur;
        q_init_set_[i] = 1;
      }
      if (!ema_init_[i]) {
        ema_h3_[i] = q_cur;
        ema_init_[i] = 1;
      } else if (n_cur > prev_n_[i]) {
        const double dn = static_cast<double>(n_cur - prev_n_[i]);
        const double v_batch = std::clamp(
            (static_cast<double>(n_cur) * q_cur -
             static_cast<double>(prev_n_[i]) * prev_wl_[i]) /
                dn,
            -1.0, 1.0);
        const double alpha = std::min(
            1.0, kBatchEmaHarmonicOrder * dn / (static_cast<double>(n_cur) + 2.0));
        ema_h3_[i] = static_cast<float>(
            ema_h3_[i] + alpha * (v_batch - ema_h3_[i]));
      }
      prev_n_[i] = n_cur;
      prev_wl_[i] = q_cur;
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
    float best_other_q = stats.edge_wl[idx1];
    for (size_t i = 0; i < num_edges; ++i) {
      if (i != idx0 && stats.edge_n[i] >= kRivalMinVisits &&
          stats.edge_wl[i] > best_other_q) {
        best_other_q = stats.edge_wl[i];
      }
    }

    const float n_ratio =
        static_cast<float>(n2) / std::max(1.0f, static_cast<float>(n1));
    const float q_gap = q1 - best_other_q;
    const bool has_root_stats =
        stats.edge_n_new.size() == num_edges &&
        stats.edge_wl_new_mean.size() == num_edges &&
        stats.edge_wl_depth_weighted.size() == num_edges &&
        stats.edge_wl_ema.size() == num_edges;
    const bool both_new =
        has_root_stats && stats.edge_n_new[idx0] >= kOverturnMinVisits &&
        stats.edge_n_new[idx1] >= kOverturnMinVisits;
    const float em0 = both_new ? stats.edge_wl_ema[idx0] : ema_h3_[idx0];
    const float em1 = both_new ? stats.edge_wl_ema[idx1] : ema_h3_[idx1];

    *q_overturn =
        (q_gap < kOverturnQGap) ||
        (ema_init_[idx0] && ema_init_[idx1] &&
         em1 > em0 + kOverturnEmaMargin && n2 >= kOverturnMinVisits &&
         n_ratio > kOverturnMinVisitRatio);

    float log_m = 0.0f;
    // 1. Root visit competition and Q-gap closeness.
    log_m += params_.visit_ratio_weight *
             std::clamp((n_ratio - kVisitRatioCenter) * kVisitRatioSlope,
                        kVisitRatioMin, kVisitRatioMax);
    log_m += params_.q_gap_weight *
             std::clamp((kQGapCenter - q_gap) / kQGapScale, kQGapMin, kQGapMax);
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

    // 3. Game-phase curve peaking in the middlegame.
    if (params_.phase_width_ply > 0.0f) {
      const float phase_z =
          (static_cast<float>(ply_) - params_.phase_center_ply) /
          params_.phase_width_ply;
      const float phase_val = std::exp(-phase_z * phase_z);
      log_m += params_.phase_weight * (phase_val - kPhaseMidOffset);
    }

    // 4. Tree-reuse modulation: spend less on heavily pre-searched lines and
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

    // 5. Move-local search dynamics: depth-vs-shallow divergence, session Q
    //    shift, and fast leader EMA drift.
    if (has_root_stats &&
        stats.edge_n_new[idx0] >= kDepthDivMinLeaderNodes) {
      float dw_sig = std::max(
          0.0f, stats.edge_wl_new_mean[idx0] - stats.edge_wl_depth_weighted[idx0]);
      if (stats.edge_n_new[idx1] >= kDepthDivMinRivalNodes) {
        dw_sig += std::max(
            0.0f,
            stats.edge_wl_depth_weighted[idx1] - stats.edge_wl_new_mean[idx1]);
      }
      log_m += params_.depth_divergence_weight *
               std::clamp((dw_sig - kDepthDivCenter) / kDepthDivScale,
                          kDepthDivMin, kDepthDivMax);

      const float q_initial = q_init_set_[idx0] ? q_init_[idx0] : q1;
      log_m += params_.q_shift_weight *
               std::clamp(
                   (std::fabs(q1 - q_initial) - kQShiftCenter) / kQShiftScale,
                   kQShiftMin, kQShiftMax);
      log_m += params_.fast_drift_weight *
               std::clamp(
                   (std::fabs(stats.edge_wl_ema[idx0] - q1) - kFastDriftCenter) /
                       kFastDriftScale,
                   kFastDriftMin, kFastDriftMax);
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
  const int ply_;
  const AdaptiveTimeParams params_;
  double* const log_pace_;
  double* const ema_nps_;

  Mutex mutex_;
  std::vector<uint32_t> prev_n_ GUARDED_BY(mutex_);
  std::vector<float> prev_wl_ GUARDED_BY(mutex_);
  std::vector<float> ema_h3_ GUARDED_BY(mutex_);
  std::vector<uint8_t> ema_init_ GUARDED_BY(mutex_);
  std::vector<float> q_init_ GUARDED_BY(mutex_);
  std::vector<uint8_t> q_init_set_ GUARDED_BY(mutex_);
  int init_best_idx_ GUARDED_BY(mutex_) = -1;
  bool leader_flipped_ GUARDED_BY(mutex_) = false;
};

class LegacyTimeManager : public TimeManager {
 public:
  LegacyTimeManager(int64_t move_overhead, const OptionsDict& params)
      : move_overhead_(move_overhead),
        slowmover_(params.GetOrDefault<float>("slowmover", 1.0f)),
        time_curve_midpoint_(
            params.GetOrDefault<float>("midpoint-move", 51.5f)),
        time_curve_steepness_(params.GetOrDefault<float>("steepness", 7.0f)),
        spend_saved_time_(params.GetOrDefault<float>("immediate-use", 1.0f)),
        first_move_bonus_(params.GetOrDefault<float>("first-move-bonus", 1.8f)),
        book_ply_bonus_(params.GetOrDefault<float>("book-ply-bonus", 0.25f)),
        adaptive_pacing_(params.GetOrDefault<bool>("adaptive-pacing", true)),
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
  const float spend_saved_time_;
  // When starting a game from a book, add bonus time per ply of the book.
  const float first_move_bonus_;
  const float book_ply_bonus_;
  const bool adaptive_pacing_;
  const AdaptiveTimeParams adaptive_params_;
  bool first_move_of_game_ = true;
  // No need to be atomic as only one thread will update it.
  int64_t time_spared_ms_ = 0;
  double log_pace_;
  double ema_nps_ = 0.0;
};

std::unique_ptr<SearchStopper> LegacyTimeManager::GetStopper(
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

  if (adaptive_pacing_) {
    const double fair_move = std::max<double>(
        kMinFairMoveMs, total_moves_time / std::max(1.0f, movestogo));
    const int64_t max_safe_budget =
        std::max<int64_t>(kMinHardCapMs, *time - move_overhead_);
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
      return std::make_unique<LegacyStopper>(
          deadline, nullptr, &ema_nps_, adaptive_params_.nps_ema_alpha,
          adaptive_params_.sp_min_nodes);
    }
    const double nom_target_base = std::exp(log_pace_) * fair_move * slowmover_;
    const bool near_tc =
        params.movestogo && *params.movestogo > 0 &&
        *params.movestogo <= adaptive_params_.repeating_tc_guard_moves;
    const double single_move_cap =
        near_tc ? static_cast<double>(max_safe_budget)
                : (adaptive_params_.max_single_move_fraction * max_safe_budget +
                   increment);
    const double hard_cap_f = std::min<double>(
        max_safe_budget,
        std::min<double>(
            single_move_cap,
            std::max(fair_move,
                     nom_target_base * adaptive_params_.max_diff_mult)));
    const int64_t hard_cap =
        std::max<int64_t>(kMinHardCapMs, static_cast<int64_t>(hard_cap_f));
    LOGFILE << "Adaptive time budget: fair_move=" << fair_move
            << "ms nom_target=" << nom_target_base << "ms hard_cap=" << hard_cap
            << "ms log_pace=" << log_pace_;
    return std::make_unique<AdaptiveTimeStopper>(
        hard_cap, fair_move, nom_target_base, position.GetGamePly(),
        adaptive_params_, &log_pace_, &ema_nps_);
  }

  // If there is time spared from previous searches, the `time_to_squander` part
  // of it will be used immediately, remove that from planning.
  int time_to_squander = 0;
  if (time_spared_ms_ > 0) {
    total_moves_time = std::max(0.0f, total_moves_time - time_spared_ms_);
    time_to_squander = time_spared_ms_ * spend_saved_time_;
    time_spared_ms_ -= time_to_squander;
  }

  // Evenly split total time between all moves.
  float this_move_time = total_moves_time / movestogo;

  // Add bonus time per ply of the opening book to compensate starting from an
  // uncommon position without a tree to reuse.
  // Limit the bonus to max. 12 plies, which also prevents spending too much
  // time on the first move in resumed games.
  if (first_move_of_game_) {
    this_move_time *= (1.0f + first_move_bonus_ +
                       book_ply_bonus_ *
                           std::min(kMaxBookBonusPlies, position.GetGamePly()));
    first_move_of_game_ = false;
  }

  // Only extend thinking time with slowmover if smart pruning can potentially
  // reduce it.
  constexpr int kSmartPruningToleranceMs = 200;
  if (slowmover_ < 1.0 ||
      this_move_time * slowmover_ > kSmartPruningToleranceMs) {
    // If time is planned to be overused because of slowmover, remove excess
    // of that time from spared time.
    time_spared_ms_ -= this_move_time * (slowmover_ - 1);
    this_move_time *= slowmover_;
  }

  LOGFILE << "Budgeted time for the move: " << this_move_time << "ms(+"
          << time_to_squander << "ms to squander). Remaining time " << *time
          << "ms(-" << move_overhead_ << "ms overhead)";
  // Use `time_to_squander` time immediately.
  this_move_time += time_to_squander;

  // Make sure we don't exceed current time limit with what we calculated.
  auto deadline =
      std::min(static_cast<int64_t>(this_move_time), *time - move_overhead_);
  return std::make_unique<LegacyStopper>(deadline, &time_spared_ms_);
}

}  // namespace

std::unique_ptr<TimeManager> MakeLegacyTimeManager(int64_t move_overhead,
                                                   const OptionsDict& params) {
  return std::make_unique<LegacyTimeManager>(move_overhead, params);
}
}  // namespace classic
}  // namespace lczero
