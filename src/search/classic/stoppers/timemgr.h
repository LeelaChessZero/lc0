/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2019 The LCZero Authors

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

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chess/uciloop.h"
#include "utils/optionsdict.h"

namespace lczero {
namespace classic {

// Per-root-edge search dynamics accumulated during a move (0 bytes per Node).
// Tracks move-local unweighted mean, depth-weighted mean, and fast harmonic
// EMA of backed-up WL values so adaptive time management can detect
// depth-vs-shallow divergence and short-horizon value drift.
struct RootEdgeStats {
  uint32_t n_new = 0;
  float wl_new_mean = 0.0f;
  float wl_depth_weighted = 0.0f;
  float wl_ema = 0.0f;
  float depth_weight_sum = 0.0f;

  void Update(float wl, float rel_depth, uint32_t multivisit = 1) {
    constexpr float kEmaHarmonicOrder = 3.0f;
    constexpr float kEmaMinAlpha = 0.005f;
    const float mv = static_cast<float>(multivisit);
    const float w_d = 1.0f + rel_depth;
    if (n_new == 0) {
      n_new = multivisit;
      wl_new_mean = wl;
      wl_ema = wl;
      depth_weight_sum = mv * w_d;
      wl_depth_weighted = wl;
    } else {
      n_new += multivisit;
      wl_new_mean += mv * (wl - wl_new_mean) / static_cast<float>(n_new);
      const float alpha = std::min(
          1.0f, mv * std::max(kEmaMinAlpha,
                              kEmaHarmonicOrder /
                                  (static_cast<float>(n_new) + 2.0f)));
      wl_ema += alpha * (wl - wl_ema);
      depth_weight_sum += mv * w_d;
      wl_depth_weighted +=
          (mv * w_d / depth_weight_sum) * (wl - wl_depth_weighted);
    }
  }
};

// Various statistics that search sends to stoppers for their stopping decision.
// It is expected that this structure will grow.
struct IterationStats {
  int64_t time_since_movestart = 0;
  int64_t time_since_first_batch = 0;
  int64_t total_nodes = 0;
  int64_t nodes_since_movestart = 0;
  int64_t batches_since_movestart = 0;
  int average_depth = 0;
  int mate_depth = std::numeric_limits<int>::max();
  std::vector<uint32_t> edge_n;
  std::vector<float> edge_wl;
  std::vector<float> edge_d;
  std::vector<uint32_t> edge_n_new;
  std::vector<float> edge_wl_new_mean;
  std::vector<float> edge_wl_depth_weighted;
  std::vector<float> edge_wl_ema;

  // TODO: remove this in favor of time_usage_hint_=kImmediateMove when
  // smooth time manager is the default.
  bool win_found = false;
  bool may_resign = false;
  int num_losing_edges = 0;

  enum class TimeUsageHint { kNormal, kNeedMoreTime, kImmediateMove };
  TimeUsageHint time_usage_hint_ = TimeUsageHint::kNormal;
};

// Hints from stoppers back to the search engine. Currently include:
// 1. EstimatedRemainingTime -- for search watchdog thread to know when to
// expect running out of time.
// 2. EstimatedPlayouts -- for smart pruning at root (not pick root nodes that
// cannot potentially become good).
class StoppersHints {
 public:
  StoppersHints();
  void Reset();
  void UpdateEstimatedRemainingTimeMs(int64_t v);
  int64_t GetEstimatedRemainingTimeMs() const;
  void UpdateEstimatedRemainingPlayouts(int64_t v);
  int64_t GetEstimatedRemainingPlayouts() const;
  void UpdateEstimatedNps(float v);
  std::optional<float> GetEstimatedNps() const;
  void UpdateSmartPruningToleranceMs(int64_t v);
  std::optional<int64_t> GetSmartPruningToleranceMs() const;
  void UpdateSmartPruningMinNodes(int64_t v);
  std::optional<int64_t> GetSmartPruningMinNodes() const;
  void UpdateSmartPruningFactorOverride(float v);
  std::optional<float> GetSmartPruningFactorOverride() const;

 private:
  int64_t remaining_time_ms_;
  int64_t remaining_playouts_;
  std::optional<float> estimated_nps_;
  std::optional<int64_t> sp_tolerance_ms_;
  std::optional<int64_t> sp_min_nodes_;
  std::optional<float> sp_factor_override_;
};

// Interface for search stopper.
// Note that:
// 1. Stoppers are shared between all search threads, so if stopper has mutable
// varibles, it has to think about concurrency (mutex/atomics)
// (maybe in future it will be changed).
// 2. IterationStats and StoppersHints are per search thread, so access to
// them is fine without synchronization.
// 3. OnSearchDone is guaranteed to be called once (i.e. from only one thread).
class SearchStopper {
 public:
  virtual ~SearchStopper() = default;
  // Question to a stopper whether search should stop.
  // Search statistics is sent via IterationStats, the stopper can optionally
  // send hints to the search through StoppersHints.
  virtual bool ShouldStop(const IterationStats&, StoppersHints*) = 0;
  // Is called when search is done.
  virtual void OnSearchDone(const IterationStats&) {}
};

class TimeManager {
 public:
  virtual ~TimeManager() = default;
  virtual std::unique_ptr<SearchStopper> GetStopper(const GoParams& params,
                                                    const Position& position,
                                                    size_t total_memory,
                                                    size_t avg_node_size,
                                                    uint32_t nodes) = 0;
};

}  // namespace classic
}  // namespace lczero
