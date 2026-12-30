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

#include "Mojo/Interpreter/InterpreterState.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENDType.h"
#include "Mojo/KGENDialect/KGENDialect.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/APInt.h"
#include "gtest/gtest.h"

#include <cstring>

using namespace M;
using namespace KGEN;
using namespace mlir;
using namespace testing;

namespace {
class SIMDAttrTest : public Test {
protected:
  MLIRContext ctx{MLIRContext::Threading::DISABLED};

  SIMDAttrTest() { ctx.loadDialect<KGENDialect>(); }
};
} // namespace

// An `index` value has a target-dependent bit width (e.g. 64-bit host vs.
// 32-bit offload target), so the same logical value can reach attribute
// uniquing stored in APInts of different widths. `DTypeValue::operator==` uses
// `APInt::isSameValue` and treats those as equal, so the storage uniquer must
// hash them equally too. If it does not, the same value yields two distinct
// `SIMDAttr` instances, which silently breaks any pointer-identity-based dedup
// downstream (e.g. the elaborator's instantiation cache) and leads to duplicate
// symbol definitions.
TEST_F(SIMDAttrTest, IndexValueUniquesAcrossBitWidths) {
  auto indexDType = KGENDType(KGENDType::index);
  auto scalarIndexType = SIMDType::get(&ctx, /*size=*/1, indexDType);

  // The same logical value (64) stored in a 64-bit and a 32-bit APInt.
  auto wide = SIMDAttr::get(DTypeValue(llvm::APInt(64, 64), indexDType),
                            scalarIndexType);
  auto narrow = SIMDAttr::get(DTypeValue(llvm::APInt(32, 64), indexDType),
                              scalarIndexType);

  // Must unique to the exact same attribute instance.
  EXPECT_EQ(wide, narrow);
  EXPECT_EQ(wide.getAsOpaquePointer(), narrow.getAsOpaquePointer());

  // A genuinely different value must remain distinct.
  auto other = SIMDAttr::get(DTypeValue(llvm::APInt(64, 65), indexDType),
                             scalarIndexType);
  EXPECT_NE(wide, other);
}

// MOCO-5800 - caller and callee disagree on the type of a
// parametric associated alias that tabulates conditional types.
TEST_F(SIMDAttrTest, ParameterOrderIncludesLaneValues) {
  auto one = SIMDAttr::getScalarIndex(&ctx, 1);
  auto two = SIMDAttr::getScalarIndex(&ctx, 2);
  EXPECT_TRUE(ParameterAttr::compare(one, two));
  EXPECT_FALSE(ParameterAttr::compare(two, one));

  auto narrow = DTypeValue(llvm::APInt(32, 1), KGENDType::index);
  auto lhs = SIMDAttr::get(&ctx, {narrow, narrow});
  auto rhs = SIMDAttr::get(&ctx, {one.getValues()[0], two.getValues()[0]});
  EXPECT_TRUE(ParameterAttr::compare(lhs, rhs));
  EXPECT_FALSE(ParameterAttr::compare(rhs, lhs));
}

namespace {
/// An interpreter for memory accesses only.
class MemoryInterpreter : public IRInterpreter {
public:
  using IRInterpreter::IRInterpreter;
  ErrorOr<Region *> lookupFunctionBody(SymbolRefAttr symbol) override {
    return Error("no functions");
  }
};
} // namespace

// Uniquing returns the first attribute created, so a 64-bit target can get an
// index-like value that a 32-bit target stored.
TEST_F(SIMDAttrTest, StoreResizesIndexValueOfAnotherTarget) {
  auto target = dyn_cast_if_present<TargetInfoAttr>(parseAttribute(
      "#M.target<triple = \"\", arch = \"\", features = \"\", "
      "data_layout = \"\", simd_bit_width = 128, index_bit_width = 64>",
      &ctx));
  ASSERT_TRUE(target);
  MemoryInterpreter state(target);

  auto store = [&](KGENDType dtype, int32_t value) -> int64_t {
    auto narrow =
        SIMDAttr::get(DTypeValue(llvm::APInt(32, value, /*isSigned=*/true),
                                 dtype),
                      SIMDType::get(&ctx, /*size=*/1, dtype));
    ErrorOr<int64_t> addr = state.allocateHeapMemory(/*size=*/8, /*align=*/8);
    EXPECT_FALSE(addr.isError());
    EXPECT_FALSE(state.writeAttributeToMemory(*addr, narrow).isError());
    ErrorOr<void *> mem = state.getWritableMemory(*addr, /*size=*/8);
    EXPECT_FALSE(mem.isError());
    int64_t stored;
    std::memcpy(&stored, *mem, sizeof(stored));
    return stored;
  };
  EXPECT_EQ(store(KGENDType(KGENDType::uindex), 37), 37);
  EXPECT_EQ(store(KGENDType(KGENDType::index), -37), -37);
}

namespace {
class PendingConformanceContext : public SymTabEvaluationContext {
public:
  using SymTabEvaluationContext::SymTabEvaluationContext;
  bool pending = true;

protected:
  FailureOr<TypedAttr>
  evaluateContextSpecific(ContextuallyEvaluatedAttrInterface attr) override {
    if (isa<TypeConformsToTraitAttr>(Attribute(attr))) {
      if (pending)
        return TypedAttr();
      return TypedAttr(SIMDAttr::getScalarBool(attr.getContext(), true));
    }
    return SymTabEvaluationContext::evaluateContextSpecific(attr);
  }
};
} // namespace

TEST(KGENAttrsTest, ConditionalConformanceRetriesPendingConstraint) {
  MLIRContext ctx;
  ctx.loadDialect<KGENDialect>();
  ParserConfig config(&ctx);
  auto module = parseSourceString<ModuleOp>(R"mlir(
    #wrapper = #kgen.type<typevalue<#kgen.genref<@Wrapper>>, struct<() memoryOnly>> : !kgen.type
    #trait = #kgen.type<typevalue<#kgen.trait_ref<[@Conditional]>>, type> : !kgen.type
    kgen.struct.generator @Wrapper = struct_inst<"Wrapper" memoryOnly> {
      kgen.conformance @Conditional {
      } where #kgen.constraint<conforms_to(:type #wrapper, :type #trait), loc(unknown)>
    }
  )mlir",
                                            config);
  ASSERT_TRUE(module);
  auto decl = module->lookupSymbol<StructGeneratorOp>("Wrapper");
  ASSERT_TRUE(decl);
  auto conform = *decl->getRegion(0).getOps<ConformanceOp>().begin();
  auto query =
      cast<TypeConformsToTraitAttr>(conform.getConstraint().getProposition());
  SymbolTableCollection tables;
  LockedSymbolTableCollection lockedTables(tables);
  PendingConformanceContext context(module->getOperation(), lockedTables);

  // Evaluate the query directly so the context only intercepts the constraint.
  auto result = query.evaluateWithContext(context);
  ASSERT_TRUE(succeeded(result));
  EXPECT_FALSE(*result);

  context.pending = false;
  result = query.evaluateWithContext(context);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(*result, SIMDAttr::getScalarBool(&ctx, true));
}
