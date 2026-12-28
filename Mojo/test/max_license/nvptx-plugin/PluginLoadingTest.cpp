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
// A host such as the `max._core` Python module sets the plugin search path
// after its libraries load. This test names the NVPTX plugin from the test
// body in the same way. It checks that the traits registry finds the plugin's
// target.
//
//===----------------------------------------------------------------------===//

#include "Target/TargetTraits.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/TargetParser/Triple.h"
#include "gtest/gtest.h"

#include <cstdlib>

using namespace M;
using namespace M::KGEN;

namespace {

TEST(PluginLoadingTest, FindsAPluginNamedAfterLibrariesLoad) {
  const char *pluginPath = std::getenv("NVPTX_COMPILER_PLUGIN");
  ASSERT_NE(pluginPath, nullptr);
  ASSERT_EQ(setenv("MODULAR_COMPILER_PLUGINS", pluginPath, /*overwrite=*/1), 0);

  TargetTraitsRegistry &registry = TargetTraitsRegistry::get();
  ErrorOr<const TargetTraits *> traitsOr =
      registry.lookup(llvm::Triple("nvptx64-nvidia-cuda"));
  ASSERT_FALSE(traitsOr.isError()) << traitsOr.getError();
  EXPECT_EQ((*traitsOr)->name(), "nvptx");

  // Walks of the registry see the plugin's target too.
  EXPECT_TRUE(
      llvm::any_of(registry.resolvedTargets(), [](const TargetTraits *traits) {
        return traits->name() == "nvptx";
      }));
}

} // namespace
