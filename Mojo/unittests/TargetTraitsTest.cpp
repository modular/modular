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
//
// Covers the enumerations a compiler plugin's target has to reach. The plugin
// loader registers a plugin's traits through `addPlugins`. In
// `TargetTraitsRegistry::resolvedTargets` they shadow a target of the same name
// from `add`, the way `lookup` prefers the plugin's.
//
//===----------------------------------------------------------------------===//

#include "Target/TargetTraits.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "gtest/gtest.h"

#include <memory>
#include <string>
#include <vector>

using namespace M;
using namespace M::KGEN;

namespace {

// Named so a stray match in the real tables cannot be mistaken for these.
// Neither name contains the other, because one check counts occurrences of a
// name.
constexpr llvm::StringLiteral kShadowedName = "kgenmocktraits";
constexpr llvm::StringLiteral kPluginOnlyName = "kgenmockonly";

/// A target that describes no triple, distinguishable by its object
/// extension so a test can tell which of two same-named objects was kept.
struct MockTraits final : TargetTraits {
  MockTraits(llvm::StringRef name, llvm::StringRef objectExtension,
             std::vector<AcceleratorArch> archs = {})
      : targetName(name), objectExtension(objectExtension),
        archs(std::move(archs)) {}

  llvm::StringRef name() const override { return targetName; }
  bool matches(const llvm::Triple &) const override { return false; }
  llvm::StringRef getAsmExtension() const override { return ".mock.s"; }
  llvm::StringRef getLLVMExtension() const override { return ".mock.ll"; }
  llvm::StringRef getObjectExtension() const override {
    return objectExtension;
  }
  llvm::StringRef getBitcodeExtension() const override { return ".mock.bc"; }
  llvm::ArrayRef<EmissionKind> supportedEmissionKinds() const override {
    static const EmissionKind kinds[] = {
        {"kgenmock-emission", EmitAs::OBJECT, "a mock artifact"}};
    return kinds;
  }
  llvm::StringRef acceleratorSectionTitle() const override {
    return archs.empty() ? llvm::StringRef() : llvm::StringRef("Mock:");
  }
  llvm::ArrayRef<AcceleratorArch> supportedAcceleratorArchs() const override {
    return archs;
  }
  bool isBaseTarget() const override { return true; }

  llvm::StringRef targetName;
  llvm::StringRef objectExtension;
  std::vector<AcceleratorArch> archs;
};

// Registries are process-global with no removal API, so register once for
// every test in this binary. The owned target of the shadowed name registers
// first, so a walk in registration order alone would keep it.
struct RegisterMocks {
  RegisterMocks() {
    static const MockTraits shadowing(kShadowedName, ".plugin");
    static const MockTraits pluginOnly(
        kPluginOnlyName, ".plugin-only",
        {{"kgenmockarch", "a mock accelerator"}});
    TargetTraitsRegistry &registry = TargetTraitsRegistry::get();
    registry.add(std::make_unique<MockTraits>(kShadowedName, ".registered"));
    registry.addPlugins(&shadowing);
    registry.addPlugins(&pluginOnly);
  }
};
RegisterMocks registerMocks;

/// The resolved targets named `name`.
std::vector<const TargetTraits *> resolvedNamed(llvm::StringRef name) {
  std::vector<const TargetTraits *> found;
  for (const TargetTraits *traits :
       TargetTraitsRegistry::get().resolvedTargets()) {
    if (traits->name() == name)
      found.push_back(traits);
  }
  return found;
}

TEST(TargetTraitsTest, PluginTargetShadowsTheOwnedTarget) {
  std::vector<const TargetTraits *> found = resolvedNamed(kShadowedName);
  ASSERT_EQ(found.size(), 1u);
  EXPECT_EQ(found.front()->getObjectExtension(), ".plugin");
}

TEST(TargetTraitsTest, PluginOnlyTargetIsEnumerated) {
  EXPECT_EQ(resolvedNamed(kPluginOnlyName).size(), 1u);
}

TEST(TargetTraitsTest, AcceleratorArchResolvesToAPluginTarget) {
  const TargetTraits *traits = traitsForAcceleratorArch("kgenmockarch");
  ASSERT_NE(traits, nullptr);
  EXPECT_EQ(traits->name(), kPluginOnlyName);
  EXPECT_EQ(traitsForAcceleratorArch("kgennosucharch"), nullptr);
}

TEST(TargetTraitsTest, EmissionKindIsKnown) {
  EXPECT_TRUE(isKnownEmissionKind("kgenmock-emission"));
  EXPECT_FALSE(isKnownEmissionKind("kgenmock-no-such-emission"));
}

TEST(TargetTraitsTest, EmissionKindTableNamesATargetOnce) {
  std::string table;
  llvm::raw_string_ostream os(table);
  printSupportedEmissionKinds(os);

  size_t occurrences = 0;
  for (size_t pos = table.find(kShadowedName); pos != std::string::npos;
       pos = table.find(kShadowedName, pos + 1))
    ++occurrences;
  // The owned target and the plugin target of the same name share a kind, so
  // the row lists the name once.
  EXPECT_EQ(occurrences, 1u);
}

} // namespace
