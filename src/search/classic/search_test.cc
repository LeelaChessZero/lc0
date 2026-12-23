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

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chess/gamestate.h"
#include "chess/uciloop.h"
#include "gtest/gtest.h"
#include "neural/backend.h"
#include "neural/shared_params.h"
#include "search/register.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace {

constexpr char kIssue2514Fen[] =
    "r3kb1r/pp1n1ppp/2pp1n2/q3p3/3PPPb1/2NBBN2/PPP3PP/R2QK2R w KQkq - 4 8";

// Mixing good moves and blunders with the same spread s = 0.7 makes the
// aggregate wider than its leaves, reproducing issue #2514.
class MixedWdlComputation : public BackendComputation {
 public:
  size_t UsedBatchSize() const override { return inputs_.size(); }

  AddInputResult AddInput(const EvalPosition& pos,
                          EvalResultPtr result) override {
    inputs_.emplace_back(pos.pos.back(), result);
    return ENQUEUED_FOR_EVAL;
  }

  void ComputeBlocking() override {
    for (const auto& [pos, result] : inputs_) {
      // Only White can blunder. Return Q from the side to move's perspective.
      const float mu =
          pos.IsBlackToMove() && pos.Hash() % 5 == 0 ? -2.5f : 1.7f;
      const float w = 1.0f / (1.0f + std::exp((1.0f - mu) / 0.7f));
      const float l = 1.0f / (1.0f + std::exp((1.0f + mu) / 0.7f));
      if (result.q) *result.q = pos.IsBlackToMove() ? l - w : w - l;
      if (result.d) *result.d = 1.0f - w - l;
      if (result.m) *result.m = 20.0f;
      if (!result.p.empty()) {
        std::fill(result.p.begin(), result.p.end(), 1.0f / result.p.size());
      }
    }
  }

 private:
  std::vector<std::pair<Position, EvalResultPtr>> inputs_;
};

class MixedWdlBackend : public Backend {
 public:
  BackendAttributes GetAttributes() const override {
    return {.has_mlh = false,
            .has_wdl = true,
            .runs_on_cpu = true,
            .suggested_num_search_threads = 0,
            .recommended_batch_size = 1,
            .maximum_batch_size = 16};
  }

  std::unique_ptr<BackendComputation> CreateComputation() override {
    return std::make_unique<MixedWdlComputation>();
  }
};

// Exercise the wrappers and tree lifetime used by repeated UCI go commands.
class SearchContemptTest : public ::testing::TestWithParam<std::string_view>,
                           public UciResponder {
 protected:
  void SetUp() override {
    auto* factory = SearchManager::Get()->GetFactoryByName(GetParam());
    ASSERT_NE(factory, nullptr);
    SharedBackendParams::Populate(&options_);
    factory->PopulateParams(&options_);
    options_.SetUciOption("MinibatchSize", "1");
    options_.SetUciOption("SmartPruningFactor", "0");
    options_.SetUciOption("TwoFoldDraws", "false");
    options_.SetUciOption("WDLCalibrationElo", "3000");
    options_.SetUciOption("ContemptMode", "white_side_analysis");
    options_.SetUciOption("Contempt", "250");
    options_.SetUciOption("WDLEvalObjectivity", "1");
    search_ = factory->CreateSearch(this, &options_.GetOptionsDict());
    search_->SetBackend(&backend_);
    search_->NewGame();
  }

  void OutputBestMove(BestMoveInfo*) override {}
  void OutputThinkingInfo(std::vector<ThinkingInfo>* infos) override {
    if (infos->empty()) return;
    if (infos->front().comment.empty()) {
      last_infos_ = *infos;
    } else {
      for (const auto& info : *infos) comments_.push_back(info.comment);
    }
  }

  std::vector<ThinkingInfo> Go(int nodes = 600,
                               const std::vector<std::string>& moves = {"h2h3"},
                               int threads = 1) {
    last_infos_.clear();
    comments_.clear();
    // With zero workers only the watchdog runs. This prevents a worker from
    // adding a visit before the watchdog notices an already reached limit.
    options_.SetUciOption("Threads", std::to_string(threads));
    search_->StartClock();
    search_->SetPosition(position_);
    search_->StartSearch({.nodes = nodes, .searchmoves = moves});
    search_->WaitSearch();
    EXPECT_FALSE(last_infos_.empty());
    return last_infos_;
  }

  ThinkingInfo Fresh(const std::string& mode, const std::string& contempt,
                     const std::string& objectivity = "1") {
    options_.SetUciOption("ContemptMode", mode);
    options_.SetUciOption("Contempt", contempt);
    options_.SetUciOption("WDLEvalObjectivity", objectivity);
    search_->NewGame();
    return Go().at(0);
  }

  static void ExpectSameEval(const ThinkingInfo& a, const ThinkingInfo& b) {
    ASSERT_TRUE(a.score && b.score && a.wdl && b.wdl);
    EXPECT_EQ(a.score, b.score);
    EXPECT_EQ(a.wdl->w, b.wdl->w);
    EXPECT_EQ(a.wdl->d, b.wdl->d);
    EXPECT_EQ(a.wdl->l, b.wdl->l);
  }

  OptionsParser options_;
  GameState position_{Position::FromFen(kIssue2514Fen), {}};
  MixedWdlBackend backend_;
  std::vector<ThinkingInfo> last_infos_;
  std::vector<std::string> comments_;
  std::unique_ptr<SearchBase> search_;
};

TEST_P(SearchContemptTest, ObjectiveEvalForBothSidesAndSigns) {
  const int base = Fresh("disable", "0").score.value();
  for (const std::string mode :
       {"white_side_analysis", "black_side_analysis"}) {
    for (const std::string bias : {"250", "-250"}) {
      SCOPED_TRACE(mode + " " + bias);
      const auto obj = Fresh(mode, bias);
      const int internal = Fresh(mode, bias, "0").score.value();
      if ((mode == "white_side_analysis") == (bias == "250")) {
        EXPECT_GT(internal, base + 80);
      } else {
        EXPECT_LT(internal, base - 50);
      }
      EXPECT_NEAR(obj.score.value(), base, 50);
      ASSERT_TRUE(obj.wdl);
      EXPECT_GT(obj.wdl->w, obj.wdl->l);
    }
  }
}

TEST_P(SearchContemptTest, IntermediateObjectivityInterpolates) {
  const auto full = Fresh("white_side_analysis", "250");
  const auto half = Fresh("white_side_analysis", "250", "0.5");
  const auto internal = Fresh("white_side_analysis", "250", "0");
  EXPECT_GT(half.score.value(), full.score.value() + 20);
  EXPECT_LT(half.score.value(), internal.score.value() - 20);
}

TEST_P(SearchContemptTest, AccurateModelInPlayMode) {
  options_.SetUciOption("WDLCalibrationElo", "0");
  const int base = Fresh("disable", "0").score.value();
  EXPECT_GT(Fresh("play", "250", "0").score.value(), base + 80);
  EXPECT_NEAR(Fresh("play", "250").score.value(), base, 50);
}

TEST_P(SearchContemptTest, PreservesTerminalMateScore) {
  position_.startpos = Position::FromFen("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1");
  // Equal policies are visited in an STL-dependent order, so limit the moves.
  EXPECT_EQ(Go(50, {"f7f2", "f7g7"}).at(0).mate, 1);
}

TEST_P(SearchContemptTest, TwoFoldDraws) {
  // Only kings can move, so many lines end in a two-fold repetition draw.
  position_.startpos =
      Position::FromFen("8/8/3k4/1p1p1p2/1P1P1P2/3K4/8/8 w - - 0 1");
  options_.SetUciOption("TwoFoldDraws", "true");
  const int obj = Go(600, {}).at(0).score.value();
  options_.SetUciOption("WDLEvalObjectivity", "0");
  search_->NewGame();
  const int internal = Go(600, {}).at(0).score.value();
  options_.SetUciOption("ContemptMode", "disable");
  options_.SetUciOption("Contempt", "0");
  options_.SetUciOption("WDLEvalObjectivity", "1");
  search_->NewGame();
  const int base = Go(600, {}).at(0).score.value();
  EXPECT_GT(internal, base + 50);
  EXPECT_NEAR(obj, base, 50);
}

TEST_P(SearchContemptTest, MultiPvAndVerboseStatsMatchObjective) {
  options_.SetUciOption("MultiPV", "2");
  options_.SetUciOption("VerboseMoveStats", "true");
  const auto lines = Go(1200, {"h2h3", "e1g1"});
  ASSERT_EQ(lines.size(), 2u);
  for (const auto& info : lines) {
    ASSERT_FALSE(info.pv.empty());
    const std::string move = info.pv.front().ToString(true) + " ";
    const auto it =
        std::find_if(comments_.rbegin(), comments_.rend(),
                     [&](const auto& s) { return s.starts_with(move); });
    ASSERT_NE(it, comments_.rend()) << move;
    const auto pos = it->find("(WL: ");
    ASSERT_NE(pos, std::string::npos) << *it;
    const float wl = std::stof(it->substr(pos + 5));
    ASSERT_TRUE(info.wdl);
    EXPECT_GT(wl, 0.3f);
    EXPECT_NEAR(wl, (info.wdl->w - info.wdl->l) / 1000.0f, 0.0011f);
  }
  options_.SetUciOption("ContemptMode", "disable");
  options_.SetUciOption("Contempt", "0");
  search_->NewGame();
  const auto base = Go(1200, {"h2h3", "e1g1"});
  ASSERT_EQ(base.size(), lines.size());
  for (const auto& line : lines) {
    const auto it = std::find_if(base.begin(), base.end(), [&](const auto& b) {
      return !b.pv.empty() && line.pv.front() == b.pv.front();
    });
    ASSERT_NE(it, base.end());
    EXPECT_NEAR(line.score.value(), it->score.value(), 60);
  }
}

TEST_P(SearchContemptTest, RepeatedGoWithoutNewVisitsKeepsMultiPv) {
  options_.SetUciOption("MultiPV", "2");
  const auto first = Go(1200, {"h2h3", "e1g1"});
  ASSERT_EQ(first.size(), 2u);
  for (int limit : {1200, 1}) {
    const auto second = Go(limit, {"h2h3", "e1g1"}, /*threads=*/0);
    ASSERT_EQ(second.size(), first.size());
    for (size_t i = 0; i < first.size(); ++i) {
      EXPECT_EQ(first[i].nodes, second[i].nodes);
      EXPECT_EQ(first[i].pv, second[i].pv);
      ExpectSameEval(first[i], second[i]);
    }
  }
}

TEST_P(SearchContemptTest, ShortContinuationKeepsObjectiveEval) {
  const auto first = Go().at(0);
  const auto second = Go(620).at(0);
  EXPECT_GE(second.nodes, 620);
  EXPECT_NEAR(first.score.value(), second.score.value(), 15);
  ExpectSameEval(second, Go(1, {"h2h3"}, /*threads=*/0).at(0));
}

TEST_P(SearchContemptTest, ChangingRootDiscardsOldSums) {
  // The new root has one inherited visit. Objectivity at the previous
  // root must not affect its evaluation.
  auto after_move = [&](const char* objectivity) {
    search_->NewGame();
    position_.moves.clear();
    options_.SetUciOption("WDLEvalObjectivity", objectivity);
    Go(2);
    position_.moves.push_back(position_.startpos.GetBoard().ParseMove("h2h3"));
    options_.SetUciOption("WDLEvalObjectivity", "1");
    return Go(1, {}, /*threads=*/0).at(0);
  };
  const auto tracked = after_move("1");
  ExpectSameEval(tracked, after_move("0"));
}

TEST_P(SearchContemptTest, ChangingObjectivityDiscardsOldSums) {
  const auto first = Go().at(0);
  options_.SetUciOption("WDLEvalObjectivity", "0.5");
  const auto changed = Go(1, {"h2h3"}, /*threads=*/0).at(0);
  EXPECT_EQ(changed.nodes, first.nodes);
  EXPECT_NE(changed.score, first.score);
  const auto more = Go(1200).at(0);
  ExpectSameEval(more, Go(1, {"h2h3"}, /*threads=*/0).at(0));
}

TEST_P(SearchContemptTest, ClearTreeDiscardsOldSums) {
  // Only expand the root. The DAG may still have transpositions below it.
  const auto fresh = Go(1).at(0);
  Go(600);
  options_.SetUciOption("ClearTree", "");
  const auto cleared = Go(1).at(0);
  EXPECT_EQ(fresh.nodes, cleared.nodes);
  ExpectSameEval(fresh, cleared);
}

INSTANTIATE_TEST_SUITE_P(
    RegisteredSearches, SearchContemptTest,
    ::testing::ValuesIn(SearchManager::Get()->GetSearchNames()));

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
