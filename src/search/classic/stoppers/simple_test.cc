/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2027 The LCZero Authors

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

#include "search/classic/stoppers/simple.h"

#include "chess/position.h"
#include "gtest/gtest.h"
#include "search/classic/stoppers/timemgr.h"

namespace lczero {
namespace classic {
namespace {

TEST(SimpleTimeManagerTest, NoTimeLeftAfterOverheadStopsImmediately) {
  const auto position = Position::FromFen(ChessBoard::kStartposFen);
  auto manager = MakeSimpleTimeManager(200, OptionsDict{});
  for (const auto& go :
       {GoParams{.wtime = 0}, GoParams{.wtime = 0, .winc = 1000},
        GoParams{.wtime = 100}}) {
    SCOPED_TRACE(*go.wtime);
    SCOPED_TRACE(go.winc.value_or(0));
    auto stopper = manager->GetStopper(go, position, 0, 0, 0);
    ASSERT_NE(nullptr, stopper);
    StoppersHints hints;
    EXPECT_TRUE(stopper->ShouldStop(IterationStats{}, &hints));
    EXPECT_EQ(0, hints.GetEstimatedRemainingTimeMs());
  }
}

TEST(SimpleTimeManagerTest, ExhaustedClockClearsSavedTime) {
  const auto position = Position::FromFen(ChessBoard::kStartposFen);
  auto manager = MakeSimpleTimeManager(200, OptionsDict{});
  GoParams go;
  go.wtime = 30000;
  StoppersHints hints;
  auto stopper = manager->GetStopper(go, position, 0, 0, 0);
  ASSERT_NE(nullptr, stopper);
  EXPECT_FALSE(stopper->ShouldStop(IterationStats{}, &hints));
  const auto budget = hints.GetEstimatedRemainingTimeMs();

  go.wtime = 0;
  stopper = manager->GetStopper(go, position, 0, 0, 0);
  ASSERT_NE(nullptr, stopper);
  hints.Reset();
  EXPECT_TRUE(stopper->ShouldStop(IterationStats{}, &hints));
  EXPECT_EQ(0, hints.GetEstimatedRemainingTimeMs());

  go.wtime = 30000;
  stopper = manager->GetStopper(go, position, 0, 0, 0);
  ASSERT_NE(nullptr, stopper);
  hints.Reset();
  EXPECT_FALSE(stopper->ShouldStop(IterationStats{}, &hints));
  EXPECT_EQ(budget, hints.GetEstimatedRemainingTimeMs());
}

}  // namespace
}  // namespace classic
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
