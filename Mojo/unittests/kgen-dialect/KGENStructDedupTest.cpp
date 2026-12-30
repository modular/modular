//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENDialect.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "gtest/gtest.h"

using namespace M;
using namespace KGEN;
using namespace mlir;
using namespace testing;

namespace {
int countOccurrences(StringRef haystack, StringRef needle) {
  int count = 0;
  for (size_t pos = haystack.find(needle); pos != StringRef::npos;
       pos = haystack.find(needle, pos + needle.size()))
    ++count;
  return count;
}

class StructAttrDedupTest : public Test {
protected:
  MLIRContext ctx{MLIRContext::Threading::DISABLED};

  StructAttrDedupTest() { ctx.loadDialect<KGENDialect>(); }

  /// A struct whose two fields are the same nested struct.
  ///
  ///   depth 0:  7
  ///   depth 1:  { 7, 7 }
  ///   depth 2:  { { 7, 7 }, { 7, 7 } }
  ///
  /// Without labels the number of printed leaves doubles per level, and
  /// `getParamAsString` prints depth 12 as 28,666 chars.
  TypedAttr buildNestedStruct(int depth) {
    auto indexType = IndexType::get(&ctx);
    TypedAttr leaf = IntegerAttr::get(indexType, 7);
    for (int i = 0; i < depth; ++i) {
      auto structType = StructType::get(&ctx, {leaf.getType(), leaf.getType()});
      leaf = StructAttr::get({leaf, leaf}, structType);
    }
    return leaf;
  }

  /// A struct of @p fields copies of one variant value.
  ///
  ///   fields 2:  { {7, 0}, {7, 0} }
  ///
  /// A variant prints as `{value, tag}`, and an `index` payload carries no
  /// `:type` prefix.
  TypedAttr buildRepeatedVariant(int fields) {
    auto indexType = IndexType::get(&ctx);
    auto variantType = VariantType::get({indexType, indexType});
    TypedAttr variant =
        VariantAttr::get(IntegerAttr::get(indexType, 7), 0, variantType);
    SmallVector<Type> types(fields, variantType);
    SmallVector<TypedAttr> values(fields, variant);
    return StructAttr::get(values, StructType::get(&ctx, types));
  }
};
} // namespace

// The innermost struct is a leaf of the shared tree, so it prints once when
// labels apply and 2^12 times without them.
TEST_F(StructAttrDedupTest, RepeatedNestedStructIsLabeled) {
  std::string printed = getParamAsString(buildNestedStruct(12));

  EXPECT_EQ(1, countOccurrences(printed, "7, 7")) << printed;
}

// Same hazard on the sum-type side: each field repeats the whole variant, so
// exactly one of the eight copies may print in full.
TEST_F(StructAttrDedupTest, RepeatedVariantIsLabeled) {
  std::string printed = getParamAsString(buildRepeatedVariant(8));

  EXPECT_EQ(1, countOccurrences(printed, "{7, 0}")) << printed;
}
