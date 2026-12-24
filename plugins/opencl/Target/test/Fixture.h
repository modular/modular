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
// A gtest fixture that loads the driver plugin named by
// `MODULAR_DRIVER_PLUGINS` and resolves every symbol in
// `HAL/M_driver_hal_symbols.inc`, checking each group as the shared fixture in
// `Target/test/Fixture.h` does. It stays separate because the shared suite
// needs a device for every case, while most cases here run on any host; that
// suite runs as `OpenCLDriverConformanceTest`.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_TEST_FIXTURE_H
#define PLUGINS_OPENCL_TARGET_TEST_FIXTURE_H

#include "HAL/M_driver_api.h"
#include "Target/test/HALSymbolGroup.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

/// Calls `EXPR`, requiring success, and reports the plugin's own message for
/// the status when it fails. Aborts the test on failure.
#define ASSERT_SUCCESS(EXPR)                                                   \
  do {                                                                         \
    M_driver_status_t status = (EXPR);                                         \
    if (status != M_DRIVER_STATUS_SUCCESS)                                     \
      ASSERT_EQ(status, M_DRIVER_STATUS_SUCCESS) << getStatusMessage(status);  \
  } while (0)

/// The non-fatal counterpart of `ASSERT_SUCCESS`, for calls that still need
/// their cleanup to run after a failure.
#define EXPECT_SUCCESS(EXPR)                                                   \
  do {                                                                         \
    M_driver_status_t status = (EXPR);                                         \
    if (status != M_DRIVER_STATUS_SUCCESS)                                     \
      EXPECT_EQ(status, M_DRIVER_STATUS_SUCCESS) << getStatusMessage(status);  \
  } while (0)

/// The path part of one `MODULAR_DRIVER_PLUGINS` entry. The HAL reads
/// `name@path`; a bare path is accepted too. Whitespace around the path is
/// dropped, as the HAL's parsers do.
inline std::string pluginPathFromSpec(const std::string &spec) {
  size_t at = spec.find('@');
  std::string path = at == std::string::npos ? spec : spec.substr(at + 1);
  const char *space = " \t\n\v\f\r";
  size_t first = path.find_first_not_of(space);
  if (first == std::string::npos)
    return "";
  return path.substr(first, path.find_last_not_of(space) - first + 1);
}

struct OpenCLDriverPluginTest : ::testing::Test {
  void SetUp() override {
    // The cc_test target sets this from `$(rootpath)`, so an empty value means
    // that wiring is broken, not that there is nothing to test. Skipping here
    // would report the whole suite green while exercising nothing.
    const char *pluginSpec = std::getenv("MODULAR_DRIVER_PLUGINS");
    ASSERT_TRUE(pluginSpec != nullptr && pluginSpec[0] != '\0')
        << "MODULAR_DRIVER_PLUGINS is unset or empty; it must name the driver "
           "plugin shared object to load";
    std::string pluginPath = pluginPathFromSpec(pluginSpec);
    ASSERT_FALSE(pluginPath.empty())
        << "MODULAR_DRIVER_PLUGINS has no path after '@': " << pluginSpec;

    soHandle = dlopen(pluginPath.c_str(), RTLD_NOW);
    ASSERT_TRUE(soHandle != nullptr)
        << "dlopen(" << pluginPath << ") failed: " << dlerror();

#define M_DRIVER_HAL_SYMBOL(group, name)                                       \
  name = reinterpret_cast<M_driver_##name##_func_ptr_t>(                       \
      dlsym(soHandle, "M_driver_" #name));                                     \
  group##_group.add(name != nullptr, "M_driver_" #name);
#include "HAL/M_driver_hal_symbols.inc"
#define M_DRIVER_HAL_GROUP(group, required)                                    \
  ASSERT_NO_FATAL_FAILURE(group##_group.check());
#include "HAL/M_driver_hal_symbols.inc"

    M_driver_version version = interfaceVersion();
    ASSERT_SUCCESS(create(&version, &driver));
    ASSERT_TRUE(driver != nullptr);
  }

  void TearDown() override {
    if (soHandle == nullptr)
      return;
    if (driver != nullptr)
      EXPECT_SUCCESS(destroy(driver));
    driver = nullptr;
    dlclose(soHandle);
    soHandle = nullptr;
  }

  /// The interface version this test was built against, which is what Modular
  /// fills in before calling `M_driver_create()`.
  static M_driver_version interfaceVersion() {
    return M_driver_version{M_DRIVER_INTERFACE_VERSION_MAJOR,
                            M_DRIVER_INTERFACE_VERSION_MINOR,
                            M_DRIVER_INTERFACE_VERSION_PATCH};
  }

  std::string getStatusMessage(M_driver_status_t status) {
    char message[1024];
    if (status_message(driver, status, message, sizeof(message)) !=
        M_DRIVER_STATUS_SUCCESS)
      return "Failed to get status message";
    return std::string(message);
  }

  void *soHandle = nullptr;
  M_driver_driver_t driver = nullptr;

#define M_DRIVER_HAL_SYMBOL(group, name)                                       \
  M_driver_##name##_func_ptr_t name = nullptr;
#define M_DRIVER_HAL_GROUP(group, required)                                    \
  HALSymbolGroup group##_group{#group, (required) != 0};
#include "HAL/M_driver_hal_symbols.inc"
};

#endif // PLUGINS_OPENCL_TARGET_TEST_FIXTURE_H
