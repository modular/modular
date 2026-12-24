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
// A HIP runtime that lacks a symbol the plugin needs must read as no devices,
// which the host loader skips, as it does when there is no runtime at all.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_api.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <dlfcn.h>

TEST(HIPMissingSymbolTest, CreateReportsNoDevices) {
  // Loaded first, the stub's `libamdhip64.so` soname satisfies the plugin's
  // own `dlopen` of that name.
  void *runtime = dlopen(std::getenv("EMPTY_HIP_RUNTIME"), RTLD_NOW);
  ASSERT_NE(runtime, nullptr) << dlerror();
  void *plugin = dlopen(std::getenv("HIP_PLUGIN"), RTLD_NOW);
  ASSERT_NE(plugin, nullptr) << dlerror();
  auto create = reinterpret_cast<M_driver_create_func_ptr_t>(
      dlsym(plugin, "M_driver_create"));
  ASSERT_NE(create, nullptr);

  M_driver_version version = {.major = M_DRIVER_INTERFACE_VERSION_MAJOR,
                              .minor = M_DRIVER_INTERFACE_VERSION_MINOR,
                              .patch = M_DRIVER_INTERFACE_VERSION_PATCH};
  M_driver_driver_t driver = nullptr;
  EXPECT_EQ(create(&version, &driver), M_DRIVER_STATUS_NO_DEVICES);
  EXPECT_EQ(driver, nullptr);
}
