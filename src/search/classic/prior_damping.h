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

#include "search/classic/params.h"
#include "utils/fastmath.h"

namespace lczero {
namespace classic {

template <typename NodeT, typename VisitT, typename GetP, typename ScaleP>
inline void ApplyPriorDamping(const BaseSearchParams& params, NodeT* node,
                              VisitT parent_visits, VisitT leader_n,
                              float leader_q, float draw_score, GetP&& get_p,
                              ScaleP&& scale_p) {
  const float damp_beta = params.GetPriorDampBeta();
  const VisitT damp_min_n = static_cast<VisitT>(params.GetPriorDampMinVisits());
  if (damp_beta <= 0.0f || parent_visits < 2 * damp_min_n ||
      leader_n <= damp_min_n) {
    return;
  }
  const float damp_margin = params.GetPriorDampMargin();
  const float damp_ramp_k = params.GetPriorDampRampK();
  const float damp_floor = params.GetPriorDampFloor();
  float damped_mass = 0.0f;
  for (NodeT* child : node->VisitedNodes()) {
    const VisitT cn = child->GetN();
    if (cn <= damp_min_n) continue;
    const float dq_eff = (leader_q - child->GetQ(draw_score)) - damp_margin;
    if (dq_eff > 0.0f) {
      const float n_ex = static_cast<float>(cn - damp_min_n);
      const float ramp =
          (damp_ramp_k > 0.0f) ? (n_ex / (n_ex + damp_ramp_k)) : 1.0f;
      const float mult =
          damp_floor +
          (1.0f - damp_floor) *
              FastExp(std::max(-20.0f, -damp_beta * ramp * dq_eff));
      damped_mass += get_p(child) * (1.0f - mult);
      scale_p(child->Index(), mult);
    }
  }
  if (damped_mass > 1e-4f) {
    const float ren =
        std::min(2.5f, 1.0f / std::max(1e-6f, 1.0f - damped_mass));
    for (NodeT* child : node->VisitedNodes()) {
      if (child->GetN() >= damp_min_n) {
        scale_p(child->Index(), ren);
      }
    }
  }
}

}  // namespace classic
}  // namespace lczero
