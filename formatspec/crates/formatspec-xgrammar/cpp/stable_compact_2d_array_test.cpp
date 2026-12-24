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

#include "support/stable_compact_2d_array.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

using Array = xgrammar::StableCompact2DArray<int32_t>;
using Rows = std::vector<std::vector<int32_t>>;

std::vector<int32_t> rowAt(const Array &array, int32_t i) {
  const auto row = array[i];
  return {row.begin(), row.end()};
}

void expectSameRows(const Array &array, const Rows &expected) {
  ASSERT_EQ(array.size(), static_cast<int32_t>(expected.size()));
  for (int32_t i = 0; i < array.size(); ++i) {
    ASSERT_EQ(rowAt(array, i), expected[i]) << "row " << i;
  }
}

// The parser's history store against a vector of vectors: rows of every size,
// rows grown while latest, rows copied from the store itself, rollbacks over
// the edges of its storage chunks and down to empty, copies and moves.
TEST(StableCompact2DArrayTest, MatchesVectorOfRows) {
  Array array;
  Rows expected;
  uint32_t seed = 1;
  const auto next = [&seed](uint32_t bound) {
    seed = seed * 1103515245 + 12345;
    return (seed >> 8) % bound;
  };
  int32_t value = 0;
  for (int step = 0; step < 20000; ++step) {
    const auto op = next(20);
    if (op < 8 || expected.empty()) {
      // Mostly short rows; now and then one longer than the chunk it starts in.
      std::vector<int32_t> row(next(8) == 0 ? next(600) : next(4));
      for (auto &v : row) {
        v = value++;
      }
      array.PushBack(row);
      expected.push_back(row);
    } else if (op < 14) {
      // Now and then a long run, so a latest row outgrows its chunk.
      for (auto n = next(16) == 0 ? next(300) + 1 : next(4) + 1; n > 0; --n) {
        array.PushBackInLatestRow(value);
        expected.back().push_back(value++);
      }
    } else if (op < 16) {
      const auto source = static_cast<int32_t>(next(expected.size()));
      array.PushBack(array[source]);
      expected.push_back(expected[source]);
    } else if (op < 19) {
      // Rollbacks reach an empty array, as Reset does.
      const auto count =
          static_cast<int32_t>(next(std::min<size_t>(expected.size(), 12)) + 1);
      array.PopBack(count);
      expected.resize(expected.size() - count);
    } else {
      Array moved(std::move(array));
      ASSERT_EQ(array.size(), 0);
      array = std::move(moved);
      Array copy;
      copy = array;
      array = std::move(copy);
    }
    // The parser reads the latest two rows far more than the others.
    const auto size = array.size();
    ASSERT_EQ(size, static_cast<int32_t>(expected.size())) << "step " << step;
    for (auto i = std::max(0, size - 2); i < size; ++i) {
      ASSERT_EQ(rowAt(array, i), expected[i])
          << "step " << step << " row " << i;
    }
  }
  expectSameRows(array, expected);
  const auto copy = array;
  expectSameRows(copy, expected);
}

// A latest row that starts at index 0 and outgrows every chunk it is copied to.
TEST(StableCompact2DArrayTest, FirstRowGrowsPastItsChunks) {
  Array array;
  array.PushBack(std::vector<int32_t>());
  std::vector<int32_t> expected;
  for (int32_t v = 0; v < 1000; ++v) {
    array.PushBackInLatestRow(v);
    expected.push_back(v);
    ASSERT_EQ(rowAt(array, 0), expected) << "after " << v + 1 << " values";
  }
  array.PushBack(std::vector<int32_t>{-1});
  EXPECT_EQ(rowAt(array, 0), expected);
}

} // namespace
