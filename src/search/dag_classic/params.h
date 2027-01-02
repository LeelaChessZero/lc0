/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2025 The LCZero Authors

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

#include "search/classic/params.h"

namespace lczero {
namespace dag_classic {

using ContemptMode = classic::ContemptMode;

class SearchParams : public classic::BaseSearchParams {
 public:
  SearchParams(const OptionsDict& options);
  SearchParams(const SearchParams&) = delete;

  // Populates UciOptions with search parameters.
  static void Populate(OptionsParser* options);

  // Parameter getters.
  bool GetUseUncertaintyWeighting() const { return kUseUncertaintyWeighting; }
  float GetUncertaintyWeightingMidPoint() const {
    return kUncertaintyWeightingMidPoint;
  }
  float GetUncertaintyWeightingMinusExponent() const {
    return kUncertaintyWeightingMinusExponent;
  }
  float GetUncertaintyWeightingScale() const {
    return kUncertaintyWeightingScale;
  }
  float GetUncertaintyWeightingBase() const {
    return kUncertaintyWeightingBase;
  }
  float GetUncertaintyWeightingCap() const { return kUncertaintyWeightingCap; }

  // Search parameter IDs.
  static const OptionId kUseUncertaintyWeightingId;
  static const OptionId kUncertaintyWeightingMidPointId;
  static const OptionId kUncertaintyWeightingMinusExponentId;
  static const OptionId kUncertaintyWeightingScaleId;
  static const OptionId kUncertaintyWeightingBaseId;
  static const OptionId kUncertaintyWeightingCapId;

 private:
  // Search parameter values.
  const bool kUseUncertaintyWeighting;
  const float kUncertaintyWeightingMidPoint;
  const float kUncertaintyWeightingMinusExponent;
  const float kUncertaintyWeightingScale;
  const float kUncertaintyWeightingBase;
  const float kUncertaintyWeightingCap;
};

}  // namespace dag_classic
}  // namespace lczero
