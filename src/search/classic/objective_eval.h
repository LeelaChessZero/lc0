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

#pragma once

#include <algorithm>
#include <cstdint>

namespace lczero {
namespace classic {

// Sums over leaf visits of the value reported with WDLEvalObjectivity minus the
// value searched with contempt, in the perspective of the receiving node.
struct ObjectiveSums {
  void Add(float wl, float d, int multivisit) {
    sum_wl += static_cast<double>(wl) * multivisit;
    sum_d += static_cast<double>(d) * multivisit;
    n += multivisit;
  }

  // Inverting the rescale on an average overshoots when the leaves have
  // different evaluations. Shift the node's average by the mean difference of
  // its leaves instead: exact if all its visits were summed, and bounded if
  // most were inherited. Returns false without a sample. @sign is -1 if @wl is
  // in the opposite perspective.
  bool Apply(float sign, float* wl, float* d) const {
    if (!n) return false;
    *d = std::clamp(static_cast<float>(*d + sum_d / n), 0.0f, 1.0f);
    *wl = std::clamp(static_cast<float>(*wl + sign * sum_wl / n), *d - 1.0f,
                     1.0f - *d);
    return true;
  }

  double sum_wl = 0.0;
  double sum_d = 0.0;
  uint64_t n = 0;
};

}  // namespace classic
}  // namespace lczero
