//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#include "earley_parser.h"
#include "grammar_builder.h"
#include "grammar_functor.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using xgrammar::EarleyParser;
using xgrammar::Grammar;
using xgrammar::GrammarBuilder;
using xgrammar::GrammarOptimizer;
using xgrammar::ParserState;

constexpr int32_t kCollisionId = 128000;

class TestParser : public EarleyParser {
public:
  using EarleyParser::AdvanceFsm;
  using EarleyParser::Complete;
  using EarleyParser::EarleyParser;
  using EarleyParser::ExpandAndEnqueueUnexpandedState;
  using EarleyParser::ExpandNextRuleRefElementOnFSM;
  using EarleyParser::Predict;
  using EarleyParser::rule_id_to_completable_states_;
  using EarleyParser::Scan;
  using EarleyParser::scanable_state_history_;
  using EarleyParser::ScanAtomicToken;
};

Grammar makeGrammar() {
  return GrammarOptimizer::Apply(Grammar::FromEBNF("root ::= \"ab\""));
}

// Pad after optimization so optimizer rewrites cannot move the boundary id.
void padExpressions(GrammarBuilder &builder) {
  while (builder.NumGrammarExprs() < kCollisionId) {
    builder.AddEmptyStr();
  }
}

TEST(EarleyParserTest, LookaheadAtFormerSentinel) {
  GrammarBuilder builder(makeGrammar());
  const auto byte = builder.AddByteString("b");
  padExpressions(builder);
  ASSERT_EQ(builder.AddSequence({byte}), kCollisionId);
  EarleyParser parser(
      builder.Get(),
      ParserState(-1, kCollisionId, 0, ParserState::kNoPrevInputPos, 0));
  EXPECT_FALSE(parser.Advance('a'));
  EXPECT_TRUE(parser.Advance('b'));
  EXPECT_TRUE(parser.IsCompleted());
}

TEST(EarleyParserTest, RuleBodyAtFormerSentinelPreservesPosition) {
  GrammarBuilder builder(makeGrammar());
  const auto root = builder.Get()->GetRootRuleId();
  const auto body = builder.GetRule(root).body_expr_id;
  padExpressions(builder);
  const auto expr = builder.GetGrammarExpr(body);
  const std::vector<int32_t> data(expr.begin(), expr.end());
  ASSERT_EQ(builder.AddGrammarExpr({expr.type, data.data(), expr.size()}),
            kCollisionId);
  builder.UpdateRuleBody(root, kCollisionId);
  const auto grammar = builder.Get();
  EarleyParser parser(grammar, ParserState());
  ASSERT_TRUE(parser.Advance('a'));
  const auto states = parser.GetLatestScanableStates();
  ASSERT_EQ(states.size(), 1u);
  ASSERT_EQ(states.front().sequence_id, kCollisionId);

  // The compiler initializes a parser at each scanable FSM position.
  EarleyParser resumed(grammar, states.front());
  EXPECT_FALSE(resumed.Advance('a'));
  EXPECT_TRUE(resumed.Advance('b'));
  EXPECT_TRUE(resumed.IsCompleted());
  resumed.Reset();
  EXPECT_TRUE(resumed.Advance('a'));
  EXPECT_TRUE(resumed.Advance('b'));
  EXPECT_TRUE(resumed.IsCompleted());
}

TEST(EarleyParserTest, UnexpandedStateRejectsInvalidRuleIndices) {
  const auto grammar = makeGrammar();
  TestParser parser(grammar, ParserState());
  for (const auto rule : {-1, grammar->NumRules()}) {
    EXPECT_FALSE(parser.ExpandAndEnqueueUnexpandedState(
        ParserState(rule, ParserState::kUnexpandedRuleStartSequenceId, 0,
                    ParserState::kNoPrevInputPos, 0)));
  }
  GrammarBuilder builder(grammar);
  const auto missingFsmRule =
      builder.AddRule("missing_fsm", builder.AddEmptyStr());
  TestParser missingFsmParser(builder.Get(), ParserState());
  EXPECT_FALSE(missingFsmParser.ExpandAndEnqueueUnexpandedState(
      ParserState(missingFsmRule, ParserState::kUnexpandedRuleStartSequenceId,
                  0, ParserState::kNoPrevInputPos, 0)));
}

TEST(EarleyParserTest, ReadersRejectInvalidPositions) {
  const auto grammar = makeGrammar();
  const auto root = grammar->GetRootRuleId();
  const auto body = grammar->GetRule(root).body_expr_id;
  const auto pastFsm = grammar->per_rule_fsms[root]->GetFsm().NumStates();
  const std::vector<ParserState> states = {
      ParserState(-3, body, 0, ParserState::kNoPrevInputPos, 0),
      ParserState(grammar->NumRules(), body, 0, ParserState::kNoPrevInputPos,
                  0),
      ParserState(root, body, -1, ParserState::kNoPrevInputPos, 0),
      ParserState(root, body, pastFsm, ParserState::kNoPrevInputPos, 0),
      ParserState(-1, -3, 0, ParserState::kNoPrevInputPos, 0),
      ParserState(-1, grammar->NumGrammarExprs(), 0,
                  ParserState::kNoPrevInputPos, 0),
      ParserState(-1, body, -1, ParserState::kNoPrevInputPos, 0),
      ParserState(-1, body, 1000000, ParserState::kNoPrevInputPos, 0),
  };
  for (const auto &state : states) {
    TestParser parser(grammar, ParserState());
    EXPECT_EQ(parser.Predict(state, true), std::make_pair(false, false));
    parser.Complete(state, true);
    parser.Scan(state, 'a');
    parser.AdvanceFsm(state, 'a');
    parser.ScanAtomicToken(state, 0);
    parser.ExpandNextRuleRefElementOnFSM(state, true);
    EXPECT_FALSE(parser.IsCompleted());
    EXPECT_TRUE(parser.Advance('a'));
    EXPECT_TRUE(parser.Advance('b'));
    EXPECT_TRUE(parser.IsCompleted());
  }
}

// Where each nonempty row of a history is, so a later check can see a move.
template <typename History>
class RowAddresses {
public:
  explicit RowAddresses(const History &history) : history_(history) {}

  void recordLatest() { addresses_.push_back(addressOf(history_.size() - 1)); }

  // Takes the rows' current places as written, so one move counts once.
  void rerecord() {
    for (int32_t i = 0; i < static_cast<int32_t>(addresses_.size()); ++i) {
      addresses_[i] = addressOf(i);
    }
  }

  // The bytes of recorded rows that are no longer where they were written.
  size_t movedBytes(int32_t first, int32_t last) const {
    size_t moved = 0;
    for (int32_t i = first; i <= last; ++i) {
      const auto row = history_[i];
      if (addresses_[i] != nullptr && row.data != addresses_[i]) {
        moved += row.size() * sizeof(*row.data);
      }
    }
    return moved;
  }

  // Row 0 and the newest written row show any move of the whole history.
  bool endsMoved() const {
    const auto last = static_cast<int32_t>(addresses_.size()) - 1;
    return movedBytes(0, 0) > 0 || movedBytes(last, last) > 0;
  }

  size_t movedBytesAll() const {
    return movedBytes(0, static_cast<int32_t>(addresses_.size()) - 1);
  }

private:
  const void *addressOf(int32_t i) const {
    const auto row = history_[i];
    return row.size() > 0 ? row.data : nullptr;
  }

  const History &history_;
  std::vector<const void *> addresses_;
};

// A long input must not move the parse history it already wrote: a move
// copies the whole history and stalls that one decode step for the copy.
void expectHistoryStaysInPlace(const char *ebnf) {
  SCOPED_TRACE(ebnf);
  TestParser parser(GrammarOptimizer::Apply(Grammar::FromEBNF(ebnf)),
                    ParserState());
  RowAddresses scanable(parser.scanable_state_history_);
  RowAddresses completable(parser.rule_id_to_completable_states_);
  scanable.recordLatest();
  completable.recordLatest();
  // An empty row has no storage, so only a nonempty row has an address.
  const auto address = [](auto row) -> const void * {
    return row.size() > 0 ? row.data : nullptr;
  };
  const auto *scanableRow0 = address(parser.scanable_state_history_[0]);
  const auto *completableRow0 =
      address(parser.rule_id_to_completable_states_[0]);
  ASSERT_GT(parser.scanable_state_history_[0].size(), 0);

  size_t largestMove = 0;
  constexpr int32_t kBytes = 1 << 20;
  for (int32_t i = 0; i < kBytes; ++i) {
    ASSERT_TRUE(parser.Advance('a' + i % 26));
    // An append may build only its own row, so rows written before it stay.
    if (scanable.endsMoved() || completable.endsMoved()) {
      largestMove = std::max(largestMove, scanable.movedBytesAll() +
                                              completable.movedBytesAll());
      scanable.rerecord();
      completable.rerecord();
    }
    scanable.recordLatest();
    completable.recordLatest();
  }
  EXPECT_EQ(address(parser.scanable_state_history_[0]), scanableRow0);
  EXPECT_EQ(address(parser.rule_id_to_completable_states_[0]), completableRow0);
  EXPECT_EQ(largestMove, 0u) << "an append moved written history";
  EXPECT_EQ(scanable.movedBytesAll(), 0u);
  EXPECT_EQ(completable.movedBytesAll(), 0u);
}

TEST(EarleyParserTest, LongInputNeverMovesWrittenHistory) {
  expectHistoryStaysInPlace("root ::= [a-z]*");
  // [a-z]* completes no rule, so its completable rows stay empty; a rule
  // reference per byte fills that history too.
  expectHistoryStaysInPlace(
      "root ::= item*\nitem ::= [a-z] | \"(\" item \")\"");
}

} // namespace
