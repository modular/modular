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
//
// Checks how the conformance fixture picks the plugin under test. It links
// no plugin and no shared case.
//
//===----------------------------------------------------------------------===//

#include "Fixture.h"

namespace {

std::string pathOf(const char *spec, std::string &error) {
  error.clear();
  return pluginUnderTestPath(spec, error);
}

TEST(PluginUnderTestPath, AcceptsOneNamedOrBareEntry) {
  std::string error;
  EXPECT_EQ(pathOf("/a/CUDAPlugin.so", error), "/a/CUDAPlugin.so");
  EXPECT_EQ(pathOf("CUDA@/a/CUDAPlugin.so", error), "/a/CUDAPlugin.so");
  // Empty and pathless entries name no plugin.
  EXPECT_EQ(pathOf(";;Mock@/b/Mock.so;Empty@;", error), "/b/Mock.so");
  // Whitespace around a path is dropped, as the runtime drops it.
  EXPECT_EQ(pathOf(" CUDA @ /a/cuda.so ; ; ", error), "/a/cuda.so");
  EXPECT_EQ(error, "");
}

TEST(PluginUnderTestPath, FailsWithoutAPlugin) {
  std::string error;
  EXPECT_EQ(pathOf(nullptr, error), "");
  EXPECT_NE(error.find("MODULAR_DRIVER_PLUGINS is unset"), std::string::npos)
      << error;
  EXPECT_EQ(pathOf("", error), "");
  EXPECT_NE(error, "");
  EXPECT_EQ(pathOf("Empty@;;", error), "");
  EXPECT_NE(error.find("names 0 plugins"), std::string::npos) << error;
}

TEST(PluginUnderTestPath, FailsWithSeveralPlugins) {
  std::string error;
  EXPECT_EQ(pathOf("CUDA@/a/CUDAPlugin.so;/b/CPUPlugin.so", error), "");
  EXPECT_NE(error.find("names 2 plugins"), std::string::npos) << error;
}

} // namespace
