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
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "search/classic/params.h"

namespace lczero {
namespace classic {

// Visit-weighted leaf values before backup, both as reported (obj) and as
// searched with contempt (v). Both use the receiving node's perspective.
struct ObjectiveSums {
  void Add(float obj_wl, float obj_d, float v_wl, float v_d, int multivisit) {
    sum_obj_wl += static_cast<double>(obj_wl) * multivisit;
    sum_obj_d += static_cast<double>(obj_d) * multivisit;
    sum_v_wl += static_cast<double>(v_wl) * multivisit;
    sum_v_d += static_cast<double>(v_d) * multivisit;
    n += multivisit;
  }

  // Inverting the rescale on an average overshoots when the leaves have
  // different evaluations. Scale the node's W, D and L by the ratios of
  // their leaf means instead. This estimates the same correction for visits
  // inherited from a deeper subtree and non-terminal DAG transpositions.
  // Without a sample the caller falls back to the inverse transform.
  bool Apply(float node_wl, float node_d, float* wl, float* d) const {
    if (!n) return false;
    const auto to_wdl = [](double wl, double d) {
      return std::array<double, 3>{(1.0 + wl - d) / 2.0, d,
                                   (1.0 - wl - d) / 2.0};
    };
    auto out = to_wdl(node_wl, node_d);
    const auto obj = to_wdl(sum_obj_wl / n, sum_obj_d / n);
    const auto v = to_wdl(sum_v_wl / n, sum_v_d / n);
    double total = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = std::max(out[i], 0.0);
      if (v[i] >= 1e-4) out[i] *= obj[i] / v[i];
      total += out[i];
    }
    if (total <= 0.0) return false;
    *wl = static_cast<float>((out[0] - out[2]) / total);
    *d = static_cast<float>(out[1] / total);
    return true;
  }

  double sum_obj_wl = 0.0;
  double sum_obj_d = 0.0;
  double sum_v_wl = 0.0;
  double sum_v_d = 0.0;
  uint64_t n = 0;
};

// One set of sums per root, shared by successive searches on that root.
// Index by edge, since child nodes can move in memory during the search.
struct ObjectiveEval {
  void Configure(const BaseSearchParams& params, ContemptMode mode) {
    const Settings settings{mode,
                            params.GetWDLRescaleRatio(),
                            params.GetWDLRescaleDiff(),
                            params.GetWDLObjRescaleRatio(),
                            params.GetWDLObjRescaleDiff(),
                            params.GetWDLMaxS()};
    if (settings != settings_) {
      root = {};
      edges.clear();
      settings_ = settings;
    }
  }

  ObjectiveSums& Edge(size_t index, size_t count) {
    if (edges.size() <= index) edges.resize(count);
    return edges[index];
  }

  ObjectiveSums root;
  std::vector<ObjectiveSums> edges;

 private:
  struct Settings {
    ContemptMode mode;
    float ratio, diff, obj_ratio, obj_diff, max_s;
    bool operator==(const Settings&) const = default;
  };
  Settings settings_{};
};

}  // namespace classic
}  // namespace lczero
