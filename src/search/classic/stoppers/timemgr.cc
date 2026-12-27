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

#include "search/classic/stoppers/timemgr.h"

#include "search/classic/stoppers/stoppers.h"

namespace lczero {
namespace classic {

StoppersHints::StoppersHints() { Reset(); }

void StoppersHints::UpdateEstimatedRemainingTimeMs(int64_t v) {
  if (v < remaining_time_ms_) remaining_time_ms_ = v;
}
int64_t StoppersHints::GetEstimatedRemainingTimeMs() const {
  return remaining_time_ms_;
}

void StoppersHints::UpdateEstimatedRemainingPlayouts(int64_t v) {
  if (v < remaining_playouts_) remaining_playouts_ = v;
}
int64_t StoppersHints::GetEstimatedRemainingPlayouts() const {
  // Even if we exceeded limits, don't go crazy by not allowing any playouts.
  return std::max(decltype(remaining_playouts_){1}, remaining_playouts_);
}

void StoppersHints::UpdateEstimatedNps(float v) { estimated_nps_ = v; }

std::optional<float> StoppersHints::GetEstimatedNps() const {
  return estimated_nps_;
}

void StoppersHints::UpdateSmartPruningToleranceMs(int64_t v) {
  sp_tolerance_ms_ = v;
}
std::optional<int64_t> StoppersHints::GetSmartPruningToleranceMs() const {
  return sp_tolerance_ms_;
}

void StoppersHints::UpdateSmartPruningMinNodes(int64_t v) {
  sp_min_nodes_ = v;
}
std::optional<int64_t> StoppersHints::GetSmartPruningMinNodes() const {
  return sp_min_nodes_;
}

void StoppersHints::UpdateSmartPruningFactorOverride(float v) {
  sp_factor_override_ = v;
}
std::optional<float> StoppersHints::GetSmartPruningFactorOverride() const {
  return sp_factor_override_;
}

void StoppersHints::Reset() {
  // Slightly more than 3 years.
  remaining_time_ms_ = 100000000000;
  // Type for N in nodes is currently uint32_t, so set limit in order not to
  // overflow it.
  remaining_playouts_ = 4000000000;
  // NPS is not known.
  estimated_nps_.reset();
  sp_tolerance_ms_.reset();
  sp_min_nodes_.reset();
  sp_factor_override_.reset();
}

}  // namespace classic
}  // namespace lczero
