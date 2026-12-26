/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2024 The LCZero Authors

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
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "chess/gamestate.h"
#include "chess/uciloop.h"
#include "neural/backend.h"
#include "neural/batchsplit.h"
#include "search/register.h"
#include "search/search.h"
#include "syzygy/syzygy.h"
#include "utils/logging.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace {

const OptionId kValueHeadDepthId{
    "valuehead-depth", "ValueHeadDepth",
    "Number of full-width minimax plies for value-head search."};
const OptionId kValueHeadMaxNodesId{
    "valuehead-max-nodes", "ValueHeadMaxNodes",
    "Maximum number of positions in a fixed-depth value-head search tree."};

constexpr int kDefaultValueHeadDepth = 1;
constexpr int kMaximumValueHeadDepth = 99;
constexpr int kDefaultValueHeadMaxNodes = 10000;
constexpr int kMaximumValueHeadMaxNodes = 100000000;

bool IsCancellationRequested(const std::atomic<bool>& cancellation_requested) {
  return cancellation_requested.load(std::memory_order_relaxed);
}

class InstamoveSearch : public SearchBase {
 public:
  using SearchBase::SearchBase;
  ~InstamoveSearch() override { Shutdown(); }

 private:
  virtual Move GetBestMove(const GameState& game_state,
                           const GoParams& go_params,
                           const std::atomic<bool>& cancellation_requested) = 0;
  // Called from StartSearch() before the worker thread is started. Options
  // must be read here, as they can change while the worker is running.
  virtual void PrepareSearch(const GoParams&) {}

  void SetPosition(const GameState& game_state) final {
    // StopSearch() doesn't wait for the worker, which may still be reading the
    // old position.
    AbortAndJoinWorker();
    game_state_ = game_state;
  }

  void StartSearch(const GoParams& go_params) final {
    AbortAndJoinWorker();
    PrepareSearch(go_params);

    const MoveList legal_moves =
        game_state_.CurrentPosition().GetBoard().GenerateLegalMoves();
    {
      std::lock_guard<std::mutex> lock(response_mutex_);
      bestmove_ = legal_moves.empty() ? Move{} : legal_moves.front();
      cancellation_requested_.store(false, std::memory_order_relaxed);
      responded_bestmove_ = false;
    }
    try {
      worker_ = std::thread([this, go_params] { RunSearch(go_params); });
    } catch (...) {
      RespondBestMove();
      throw;
    }
  }
  void WaitSearch() final {
    {
      // Without a time limit (go infinite, go ponder) the search is only over
      // once it's stopped or aborted.
      std::unique_lock<std::mutex> lock(response_mutex_);
      responded_cv_.wait(lock, [&] { return responded_bestmove_; });
    }
    if (worker_.joinable()) worker_.join();
  }
  void StopSearch() final {
    std::lock_guard<std::mutex> lock(response_mutex_);
    cancellation_requested_.store(true, std::memory_order_relaxed);
    RespondBestMoveLocked();
  }
  void AbortSearch() final {
    {
      std::lock_guard<std::mutex> lock(response_mutex_);
      cancellation_requested_.store(true, std::memory_order_relaxed);
      responded_bestmove_ = true;
    }
    responded_cv_.notify_all();
  }
  void AbortAndJoinWorker() {
    AbortSearch();
    if (worker_.joinable()) worker_.join();
  }
  void RespondBestMove() {
    std::lock_guard<std::mutex> lock(response_mutex_);
    RespondBestMoveLocked();
  }
  void RespondBestMoveLocked() {
    if (responded_bestmove_) return;
    responded_bestmove_ = true;
    responded_cv_.notify_all();
    BestMoveInfo info{bestmove_};
    // TODO Remove this when move will be encoded from white perspective.
    if (game_state_.CurrentPosition().IsBlackToMove()) {
      info.bestmove.Flip();
    } else if (!info.ponder.is_null()) {
      info.ponder.Flip();
    }
    uci_responder_->OutputBestMove(&info);
  }

  void RunSearch(const GoParams& go_params) noexcept {
    try {
      Move bestmove =
          GetBestMove(game_state_, go_params, cancellation_requested_);
      PublishBestMoveIfActive(bestmove);
    } catch (const std::exception& exception) {
      LOGFILE << "Instamove search failed: " << exception.what();
    } catch (...) {
      LOGFILE << "Instamove search failed with an unknown exception.";
    }
    if (!go_params.infinite && !go_params.ponder) {
      RespondBestMove();
    }
  }

  void PublishBestMoveIfActive(Move bestmove) {
    std::lock_guard<std::mutex> lock(response_mutex_);
    if (cancellation_requested_.load(std::memory_order_relaxed) ||
        responded_bestmove_) {
      return;
    }
    bestmove_ = bestmove;
  }

  void SetBackend(Backend* backend) override {
    batchsplit_backend_ = CreateBatchSplitingBackend(backend);
    backend_ = batchsplit_backend_.get();
  }
  void StartClock() final {}

 protected:
  void Shutdown() { AbortAndJoinWorker(); }

  void PublishBestMoveAndOutputThinkingInfoIfActive(
      Move bestmove, std::vector<ThinkingInfo>* infos) {
    std::lock_guard<std::mutex> lock(response_mutex_);
    if (cancellation_requested_.load(std::memory_order_relaxed) ||
        responded_bestmove_) {
      return;
    }
    bestmove_ = bestmove;
    uci_responder_->OutputThinkingInfo(infos);
  }

 private:
  // Guards bestmove_, responded_bestmove_, and serializes the output.
  std::mutex response_mutex_;
  std::condition_variable responded_cv_;
  Move bestmove_;
  std::thread worker_;
  std::atomic<bool> cancellation_requested_{false};
  bool responded_bestmove_ = true;
  std::unique_ptr<Backend> batchsplit_backend_;
  GameState game_state_;
};

class PolicyHeadSearch : public InstamoveSearch {
 public:
  using InstamoveSearch::InstamoveSearch;
  ~PolicyHeadSearch() override { Shutdown(); }

  Move GetBestMove(const GameState& game_state, const GoParams&,
                   const std::atomic<bool>& cancellation_requested) final {
    if (IsCancellationRequested(cancellation_requested)) return Move{};
    const std::vector<Position> positions = game_state.GetPositions();
    MoveList legal_moves = positions.back().GetBoard().GenerateLegalMoves();
    std::vector<EvalResult> res = backend_->EvaluateBatch(
        std::vector<EvalPosition>{EvalPosition{positions, legal_moves}});
    if (IsCancellationRequested(cancellation_requested)) return Move{};
    const size_t best_move_idx =
        std::max_element(res[0].p.begin(), res[0].p.end()) - res[0].p.begin();

    std::vector<ThinkingInfo> infos = {{
        .depth = 1,
        .seldepth = 1,
        .nodes = 1,
        .score = 90 * std::tan(1.5637541897 * res[0].q),
        .wdl =
            ThinkingInfo::WDL{
                static_cast<int>(std::round(500 * (1 + res[0].q - res[0].d))),
                static_cast<int>(std::round(1000 * res[0].d)),
                static_cast<int>(std::round(500 * (1 - res[0].q - res[0].d)))},
    }};
    Move best_move = legal_moves[best_move_idx];
    PublishBestMoveAndOutputThinkingInfoIfActive(best_move, &infos);
    return best_move;
  }
};

class ValueHeadSearch : public InstamoveSearch {
 public:
  ValueHeadSearch(UciResponder* responder, const OptionsDict* options)
      : InstamoveSearch(responder), options_(options) {}
  ~ValueHeadSearch() override { Shutdown(); }

  void PrepareSearch(const GoParams& go_params) final {
    requested_depth_ = std::clamp(
        go_params.depth.value_or(options_->Get<int>(kValueHeadDepthId)), 1,
        kMaximumValueHeadDepth);
    max_nodes_ = options_->Get<int>(kValueHeadMaxNodesId);
    tablebase_ = syzygy_tb_;
  }

  Move GetBestMove(const GameState& game_state, const GoParams&,
                   const std::atomic<bool>& cancellation_requested) final {
    if (IsCancellationRequested(cancellation_requested)) return Move{};
    const int requested_depth = requested_depth_;
    const int64_t max_nodes = max_nodes_;

    const PositionHistory root_history = MakeHistory(game_state);
    TablebaseContext tablebase{.tablebase = tablebase_};
    const MoveList root_moves = MakeRootMoves(root_history, &tablebase);

    std::unique_ptr<SearchTree> tree;
    // Build candidate trees without queuing NN inputs. A rejected tree must
    // not trigger evaluation through the batch-splitting backend.
    for (int depth = 1; depth <= requested_depth; ++depth) {
      if (IsCancellationRequested(cancellation_requested)) return Move{};
      auto candidate = std::make_unique<SearchTree>();
      candidate->depth = depth;
      PositionHistory history = root_history;
      tablebase.hits = tablebase.root_hits;
      const BuildResult result = BuildTree(
          &history, &candidate->root, root_moves, depth, 1, max_nodes,
          &candidate->nodes, &candidate->seldepth, &tablebase,
          cancellation_requested);
      if (result == BuildResult::kCancelled) return Move{};
      if (result == BuildResult::kNodeLimit) break;
      candidate->tb_hits = tablebase.hits;
      tree = std::move(candidate);
    }

    if (!tree) {
      if (IsCancellationRequested(cancellation_requested)) return Move{};
      std::vector<ThinkingInfo> infos = {
          {.depth = 1, .seldepth = 0, .nodes = 0}};
      if (tablebase_) infos.front().tb_hits = tablebase.root_hits;
      const Move bestmove = root_moves.empty() ? Move{} : root_moves.front();
      PublishBestMoveAndOutputThinkingInfoIfActive(bestmove, &infos);
      return bestmove;
    }

    if (tree->root.children.empty()) return Move{};

    std::unique_ptr<BackendComputation> computation =
        backend_->CreateComputation();
    PositionHistory history = root_history;
    size_t evaluations = 0;
    if (!QueueEvaluations(&history, &tree->root, computation.get(),
                          &evaluations, cancellation_requested)) {
      return Move{};
    }
    if (IsCancellationRequested(cancellation_requested)) return Move{};
    if (evaluations != 0) {
      computation->ComputeBlocking();
      if (IsCancellationRequested(cancellation_requested)) return Move{};
    }

    if (!ResolveScore(&tree->root, cancellation_requested)) return Move{};
    const SearchNode* best_child = tree->root.best_child;
    const Score& best_score = tree->root.score;

    // TODO Remove the flip when moves will be encoded from white perspective.
    std::vector<Move> pv;
    bool black_to_move = root_history.IsBlackToMove();
    for (const SearchNode* node = best_child; node; node = node->best_child) {
      pv.push_back(node->move);
      if (black_to_move) pv.back().Flip();
      black_to_move = !black_to_move;
    }

    auto to_int = [](double x) { return static_cast<int>(std::round(x)); };
    std::optional<int> mate;
    if (best_score.mate) {
      mate = best_score.mate->winning ? (best_score.mate->plies + 1) / 2
                                      : -(best_score.mate->plies / 2);
    }
    if (IsCancellationRequested(cancellation_requested)) return Move{};
    std::vector<ThinkingInfo> infos{
        {.depth = tree->depth,
         .seldepth = tree->seldepth,
         .nodes = tree->nodes,
         .mate = mate,
         .score = mate ? std::nullopt
                       : std::make_optional<int>(to_int(
                             90 * std::tan(1.5637541897 * best_score.q))),
         .wdl = mate ? std::nullopt
                     : std::make_optional<ThinkingInfo::WDL>(ThinkingInfo::WDL{
                           .w = to_int(500 * (1 + best_score.q - best_score.d)),
                           .d = to_int(1000 * best_score.d),
                           .l = to_int(500 * (1 - best_score.q - best_score.d)),
                       }),
         .pv = std::move(pv)}};
    if (tablebase_) infos.front().tb_hits = tree->tb_hits;
    PublishBestMoveAndOutputThinkingInfoIfActive(best_child->move, &infos);
    return best_child->move;
  }

 private:
  struct MateScore {
    bool winning;
    int plies;
  };

  struct Score {
    float q = 0.0f;
    float d = 0.0f;
    std::optional<MateScore> mate;
  };

  struct SearchNode {
    Score score;
    Move move;
    bool needs_evaluation = false;
    std::vector<SearchNode> children;
    // Set by ResolveScore().
    const SearchNode* best_child = nullptr;
  };

  struct SearchTree {
    SearchNode root;
    int depth = 0;
    int seldepth = 0;
    int64_t nodes = 0;
    int tb_hits = 0;
  };

  struct TablebaseContext {
    SyzygyTablebase* tablebase = nullptr;
    // The root moves were filtered with the DTZ tables. As in classic search,
    // positions below the root are not probed then.
    bool root_is_in_dtz = false;
    int root_hits = 0;
    int hits = 0;
  };

  enum class BuildResult { kComplete, kNodeLimit, kCancelled };

  // GameState::GetPositions() leaves the repetition counters at zero, so replay
  // the moves instead.
  static PositionHistory MakeHistory(const GameState& game_state) {
    PositionHistory history;
    history.Reserve(game_state.moves.size() + 1);
    history.Reset(game_state.startpos);
    for (const Move& move : game_state.moves) history.Append(move);
    return history;
  }

  static bool IsTablebasePosition(const Position& position,
                                  SyzygyTablebase* tablebase) {
    const ChessBoard& board = position.GetBoard();
    return board.castlings().no_legal_castle() &&
           (board.ours() | board.theirs()).count() <=
               tablebase->max_cardinality();
  }

  // Returns the moves to search at the root. If the root position is in the
  // tablebases, these are only the moves that keep the tablebase result.
  static MoveList MakeRootMoves(const PositionHistory& history,
                                TablebaseContext* tablebase) {
    const Position& position = history.Last();
    if (tablebase->tablebase &&
        IsTablebasePosition(position, tablebase->tablebase)) {
      MoveList safe_moves;
      if (tablebase->tablebase->root_probe(
              position, history.DidRepeatSinceLastZeroingMove(), false,
              &safe_moves)) {
        tablebase->root_is_in_dtz = true;
        tablebase->root_hits = 1;
      } else if (tablebase->tablebase->root_probe_wdl(position, &safe_moves)) {
        tablebase->root_hits = 1;
      }
      if (!safe_moves.empty()) return safe_moves;
    }
    return position.GetBoard().GenerateLegalMoves();
  }

  // Sets the score from the WDL tables. Returns false if the position is not
  // in the tablebases or should not be probed.
  static bool ProbeTablebase(const Position& position,
                             TablebaseContext* tablebase, Score* score) {
    if (!tablebase->tablebase || tablebase->root_is_in_dtz ||
        position.GetRule50Ply() != 0 ||
        !IsTablebasePosition(position, tablebase->tablebase)) {
      return false;
    }
    ProbeState state;
    const WDLScore wdl = tablebase->tablebase->probe_wdl(position, &state);
    // Only FAIL means that the result is not usable.
    if (state == FAIL) return false;
    ++tablebase->hits;
    if (wdl == WDL_WIN) {
      *score = {.q = 1.0f, .d = 0.0f};
    } else if (wdl == WDL_LOSS) {
      *score = {.q = -1.0f, .d = 0.0f};
    } else {  // Cursed wins and blessed losses count as draws.
      *score = {.q = 0.0f, .d = 1.0f};
    }
    return true;
  }

  static bool IsBetter(const Score& score, const Score& other) {
    if (score.mate && other.mate) {
      if (score.mate->winning != other.mate->winning) {
        return score.mate->winning;
      }
      return score.mate->winning ? score.mate->plies < other.mate->plies
                                 : score.mate->plies > other.mate->plies;
    }
    if (score.mate) return score.mate->winning;
    if (other.mate) return !other.mate->winning;
    return score.q > other.q;
  }

  static Score FlipScore(const Score& score) {
    Score flipped{.q = -score.q, .d = score.d};
    if (score.mate) {
      flipped.mate = MateScore{.winning = !score.mate->winning,
                               .plies = score.mate->plies + 1};
    }
    return flipped;
  }

  static bool ResolveScore(SearchNode* node,
                           const std::atomic<bool>& cancellation_requested) {
    if (IsCancellationRequested(cancellation_requested)) return false;
    if (node->children.empty()) return true;
    if (!ResolveScore(&node->children.front(), cancellation_requested)) {
      return false;
    }
    node->score = FlipScore(node->children.front().score);
    node->best_child = &node->children.front();
    for (size_t i = 1; i < node->children.size(); ++i) {
      if (IsCancellationRequested(cancellation_requested)) return false;
      if (!ResolveScore(&node->children[i], cancellation_requested)) {
        return false;
      }
      Score candidate = FlipScore(node->children[i].score);
      if (IsBetter(candidate, node->score)) {
        node->score = candidate;
        node->best_child = &node->children[i];
      }
    }
    return true;
  }

  static BuildResult BuildTree(
      PositionHistory* history, SearchNode* node, const MoveList& legal_moves,
      int remaining_depth, int ply, int64_t max_nodes, int64_t* nodes,
      int* seldepth, TablebaseContext* tablebase,
      const std::atomic<bool>& cancellation_requested) {
    if (IsCancellationRequested(cancellation_requested)) {
      return BuildResult::kCancelled;
    }
    node->children.reserve(legal_moves.size());
    for (const Move& move : legal_moves) {
      if (IsCancellationRequested(cancellation_requested)) {
        return BuildResult::kCancelled;
      }
      if (*nodes >= max_nodes) return BuildResult::kNodeLimit;
      ++*nodes;
      SearchNode& child = node->children.emplace_back();
      child.move = move;
      history->Append(move);
      *seldepth = std::max(*seldepth, ply);
      switch (history->ComputeGameResult()) {
        case GameResult::UNDECIDED:
          if (ProbeTablebase(history->Last(), tablebase, &child.score)) {
            break;
          }
          if (remaining_depth == 1) {
            child.needs_evaluation = true;
          } else {
            const BuildResult result = BuildTree(
                history, &child,
                history->Last().GetBoard().GenerateLegalMoves(),
                remaining_depth - 1, ply + 1, max_nodes, nodes, seldepth,
                tablebase, cancellation_requested);
            if (result != BuildResult::kComplete) return result;
          }
          break;
        case GameResult::DRAW:
          child.score = {.q = 0.0f, .d = 1.0f};
          break;
        default:
          child.score = {
              .q = -1.0f,
              .d = 0.0f,
              .mate = MateScore{.winning = false, .plies = 0},
          };
      }
      history->Pop();
    }
    return BuildResult::kComplete;
  }

  static bool QueueEvaluations(
      PositionHistory* history, SearchNode* node,
      BackendComputation* computation, size_t* evaluations,
      const std::atomic<bool>& cancellation_requested) {
    if (IsCancellationRequested(cancellation_requested)) return false;
    for (auto& child : node->children) {
      if (IsCancellationRequested(cancellation_requested)) return false;
      history->Append(child.move);
      if (child.needs_evaluation) {
        computation->AddInput(
            EvalPosition{history->GetPositions(), {}},
            EvalResultPtr{.q = &child.score.q, .d = &child.score.d});
        ++*evaluations;
      } else if (!child.children.empty()) {
        if (!QueueEvaluations(history, &child, computation, evaluations,
                              cancellation_requested)) {
          return false;
        }
      }
      history->Pop();
    }
    return true;
  }

  const OptionsDict* options_;
  // Set by PrepareSearch().
  int requested_depth_ = kDefaultValueHeadDepth;
  int64_t max_nodes_ = kDefaultValueHeadMaxNodes;
  SyzygyTablebase* tablebase_ = nullptr;
};

class PolicyHeadFactory : public SearchFactory {
  std::string_view GetName() const override { return "policyhead"; }
  std::unique_ptr<SearchBase> CreateSearch(UciResponder* responder,
                                           const OptionsDict*) const override {
    return std::make_unique<PolicyHeadSearch>(responder);
  }
};

class ValueHeadFactory : public SearchFactory {
  std::string_view GetName() const override { return "valuehead"; }
  void PopulateParams(OptionsParser* options) const override {
    options->Add<IntOption>(kValueHeadDepthId, 1, kMaximumValueHeadDepth) =
        kDefaultValueHeadDepth;
    options->Add<IntOption>(kValueHeadMaxNodesId, 1,
                            kMaximumValueHeadMaxNodes) =
        kDefaultValueHeadMaxNodes;
  }
  std::unique_ptr<SearchBase> CreateSearch(
      UciResponder* responder, const OptionsDict* options) const override {
    return std::make_unique<ValueHeadSearch>(responder, options);
  }
};

REGISTER_SEARCH(PolicyHeadFactory)
REGISTER_SEARCH(ValueHeadFactory)

}  // namespace
}  // namespace lczero
