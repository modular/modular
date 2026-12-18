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

#include "HAL/M_driver_api.h"
#include "HALSymbolGroup.h"
#include "MLRT/Driver/DeviceContext/DriverPluginSpec.h"

#include "llvm/ADT/StringRef.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using std::cerr;
using std::endl;

// Macro for interim lines in a test.
// These build up to the items being tested but
// themselves should have been previously tested.
// So this construct hides their `EXPECT_*()` so that
// the test code only shows items of interest.
#define RUN(stmt)                                                              \
  do {                                                                         \
    M_driver_status_t status = (this->stmt);                                   \
    ASSERT_EQ(status, M_DRIVER_STATUS_SUCCESS);                                \
  } while (0)

#define DO_TEST(stmt)                                                          \
  do {                                                                         \
    M_driver_status_t status = (this->stmt);                                   \
    if (status != M_DRIVER_STATUS_SUCCESS)                                     \
      ASSERT_EQ(status, M_DRIVER_STATUS_SUCCESS) << getStatusMessage(status);  \
  } while (0)

// The ASSERT_SUCCESS helper macro should be used when calling driver entry
// points when the expected result is M_DRIVER_STATUS_SUCCESS and execution
// should NOT continue if the call fails. This is should be preferred over
// EXPECT_SUCCESS by default.
#define ASSERT_SUCCESS(EXPR)                                                   \
  do {                                                                         \
    M_driver_status_t status = (EXPR);                                         \
    if (status != M_DRIVER_STATUS_SUCCESS)                                     \
      ASSERT_EQ(status, M_DRIVER_STATUS_SUCCESS) << getStatusMessage(status);  \
  } while (0)

// The EXPECT_SUCCESS helper macro should be used when calling driver entry
// points when the expected result is M_DRIVER_STATUS_SUCCESS and test
// execution should continue if the call fails. Only use instead of
// ASSERT_SUCCESS if there is resource cleanup or other processing required
// after the calling the driver entrypoint.
#define EXPECT_SUCCESS(EXPR)                                                   \
  do {                                                                         \
    M_driver_status_t status = (EXPR);                                         \
    if (status != M_DRIVER_STATUS_SUCCESS)                                     \
      EXPECT_EQ(status, M_DRIVER_STATUS_SUCCESS) << getStatusMessage(status);  \
  } while (0)

// Some plugins take seconds to create a context. With
// `MODULAR_DRIVER_TEST_SHARE_CONTEXTS=1`, consecutive context-level tests
// borrow one driver, its devices and their contexts from this session instead
// of creating them per test. Any other test drops the session first, so a test
// that creates contexts itself never runs while shared ones are alive. Unset,
// every test creates and destroys its own.
struct SharedPluginSession {
  void *soHandle = nullptr;
  M_driver_destroy_func_ptr_t destroy = nullptr;
  M_driver_context_destroy_func_ptr_t context_destroy = nullptr;
  M_driver_driver_t driver = nullptr;
  bool hasDevices = false;
  std::vector<M_driver_device_t> devices;
  bool hasContexts = false;
  std::vector<M_driver_context_t> contexts;

  static bool enabled() {
    static const bool on = [] {
      const char *env = std::getenv("MODULAR_DRIVER_TEST_SHARE_CONTEXTS");
      return env != nullptr && std::string(env) == "1";
    }();
    return on;
  }

  static std::unique_ptr<SharedPluginSession> &current() {
    static std::unique_ptr<SharedPluginSession> session;
    return session;
  }

  // Destroys the shared contexts and driver, if there are any.
  static void drop() {
    std::unique_ptr<SharedPluginSession> &session = current();
    if (!session)
      return;
    for (M_driver_context_t context : session->contexts)
      if (context != nullptr)
        session->context_destroy(context);
    if (session->driver != nullptr)
      session->destroy(session->driver);
    dlclose(session->soHandle);
    session.reset();
  }
};

// Returns the path of the plugin under test, or an empty string and `error`.
//
// `spec` is a `MODULAR_DRIVER_PLUGINS` value, parsed as the runtime parses it,
// so one value serves both this suite and the runtime. The suite certifies one
// plugin per run, so a spec that names no plugin or several is a
// configuration error.
inline std::string pluginUnderTestPath(const char *spec, std::string &error) {
  if (spec == nullptr || *spec == '\0') {
    error =
        "MODULAR_DRIVER_PLUGINS is unset or empty; set it to the plugin under "
        "test";
    return {};
  }
  auto plugins = M::Driver::parseDriverPluginSpec(spec);
  if (plugins.size() != 1) {
    error = "MODULAR_DRIVER_PLUGINS=\"" + std::string(spec) + "\" names " +
            std::to_string(plugins.size()) +
            " plugins; the suite tests exactly one";
    return {};
  }
  return plugins.front().path.str();
}

// The code bundle the code-loading cases load: a small one the plugin under
// test loads, named by `MODULAR_DRIVER_TEST_KERNEL` (its path),
// `MODULAR_DRIVER_TEST_KERNEL_FILE_TYPE` (the bundle's `file_type`) and
// `MODULAR_DRIVER_TEST_KERNEL_FUNCTION` (a function in it).
struct TestKernel {
  std::string data;
  std::string fileType;
  std::string function;

  // `data` stays null-terminated, as a text format such as PTX needs.
  M_driver_static_bundle staticBundle() const {
    return M_driver_static_bundle{
        .mapped_data = {.data = data.c_str(), .size = data.size()},
        .file_type = fileType.c_str(),
        .file_type_len = fileType.size()};
  }

  // Returns the configured kernel, or null and `error`.
  static const TestKernel *get(std::string &error) {
    static TestKernel kernel;
    static const std::string loadError = [] {
      const char *path = std::getenv("MODULAR_DRIVER_TEST_KERNEL");
      const char *fileType =
          std::getenv("MODULAR_DRIVER_TEST_KERNEL_FILE_TYPE");
      const char *function = std::getenv("MODULAR_DRIVER_TEST_KERNEL_FUNCTION");
      if (path == nullptr || fileType == nullptr || function == nullptr)
        return std::string(
            "set MODULAR_DRIVER_TEST_KERNEL, "
            "MODULAR_DRIVER_TEST_KERNEL_FILE_TYPE and "
            "MODULAR_DRIVER_TEST_KERNEL_FUNCTION to a code bundle the plugin "
            "loads");
      std::ifstream file(path, std::ios::binary);
      kernel.data.assign(std::istreambuf_iterator<char>(file), {});
      if (!file.good() && !file.eof())
        return "cannot read MODULAR_DRIVER_TEST_KERNEL=" + std::string(path);
      if (kernel.data.empty())
        return "MODULAR_DRIVER_TEST_KERNEL=" + std::string(path) +
               " is missing or empty";
      kernel.fileType = fileType;
      kernel.function = function;
      return std::string();
    }();
    error = loadError;
    return loadError.empty() ? &kernel : nullptr;
  }
};

struct DriverPluginTest : ::testing::Test {
  void SetUp() override {
    std::string specError;
    std::string soPath =
        pluginUnderTestPath(std::getenv("MODULAR_DRIVER_PLUGINS"), specError);
    ASSERT_FALSE(soPath.empty()) << specError;
    soHandle = dlopen(soPath.c_str(), RTLD_NOW);
    ASSERT_TRUE(soHandle != nullptr)
        << "Failed to load " << soPath << ": " << dlerror();

#define M_DRIVER_HAL_SYMBOL(group, name)                                       \
  name = (M_driver_##name##_func_ptr_t)dlsym(soHandle, "M_driver_" #name);     \
  group##_group.add(name != nullptr, "M_driver_" #name);
#include "HAL/M_driver_hal_symbols.inc"
#define M_DRIVER_HAL_GROUP(group, required)                                    \
  ASSERT_NO_FATAL_FAILURE(group##_group.check());
#include "HAL/M_driver_hal_symbols.inc"
    M_driver_version version = {.major = M_DRIVER_INTERFACE_VERSION_MAJOR,
                                .minor = M_DRIVER_INTERFACE_VERSION_MINOR,
                                .patch = M_DRIVER_INTERFACE_VERSION_PATCH};
    if (sharesContexts && SharedPluginSession::enabled()) {
      std::unique_ptr<SharedPluginSession> &session =
          SharedPluginSession::current();
      if (!session) {
        session = std::make_unique<SharedPluginSession>();
        // Its own reference keeps the plugin loaded between tests.
        session->soHandle = dlopen(soPath.c_str(), RTLD_NOW);
        ASSERT_TRUE(session->soHandle != nullptr) << dlerror();
        session->destroy = destroy;
        session->context_destroy = context_destroy;
        DO_TEST(create(&version, &session->driver));
      }
      driver = session->driver;
      usingSharedSession = true;
    } else {
      SharedPluginSession::drop();
      DO_TEST(create(&version, &driver));
    }
    ASSERT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
    ASSERT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  }

  void TearDown() override {
    if (soHandle == nullptr)
      return;
    if (!usingSharedSession)
      DO_TEST(destroy(driver));
#define M_DRIVER_HAL_SYMBOL(group, name) name = nullptr;
#include "HAL/M_driver_hal_symbols.inc"
    dlclose(soHandle);
  }

  std::string getStatusMessage(M_driver_status_t status) {
    char errorMessage[1024];
    M_driver_status_t msgStatus = this->status_message(
        driver, status, errorMessage, sizeof(errorMessage));
    if (msgStatus != M_DRIVER_STATUS_SUCCESS)
      return std::string("Failed to get status message");
    return std::string(errorMessage);
  }

  // Some plugins take seconds to create a context per device, which adds up
  // on a host with dozens of cards. Set `MODULAR_DRIVER_TEST_MAX_DEVICES` to
  // test only the first N. A missing or malformed value tests every device,
  // so a typo never quietly turns the per-device tests off.
  static int64_t testDeviceCount(int64_t deviceCount) {
    static const int64_t cap = [] {
      const char *env = std::getenv("MODULAR_DRIVER_TEST_MAX_DEVICES");
      if (env == nullptr)
        return int64_t{0};
      char *end = nullptr;
      long long value = std::strtoll(env, &end, 10);
      return end != env && *end == '\0' ? static_cast<int64_t>(value)
                                        : int64_t{0};
    }();
    return cap > 0 ? std::min(deviceCount, cap) : deviceCount;
  }

  void *soHandle = nullptr;
#define M_DRIVER_HAL_SYMBOL(group, name)                                       \
  M_driver_##name##_func_ptr_t name = nullptr;
#define M_DRIVER_HAL_GROUP(group, required)                                    \
  HALSymbolGroup group##_group{#group, (required) != 0};
#include "HAL/M_driver_hal_symbols.inc"
  M_driver_driver_t driver = nullptr;

  // Set by the context-level fixtures, whose tests may borrow the shared
  // session.
  bool sharesContexts = false;
  bool usingSharedSession = false;
};

struct DriverPluginDeviceTest : DriverPluginTest {
  void SetUp() override {
    DriverPluginTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;

    SharedPluginSession *session =
        usingSharedSession ? SharedPluginSession::current().get() : nullptr;
    if (session != nullptr && session->hasDevices) {
      devices = session->devices;
      return;
    }
    int64_t deviceCount = 0;
    ASSERT_SUCCESS(device_count(driver, &deviceCount));
    deviceCount = testDeviceCount(deviceCount);
    for (int64_t i = 0; i < deviceCount; i++) {
      M_driver_device_t device = nullptr;
      EXPECT_SUCCESS(device_get(driver, i, &device));
      devices.push_back(device);
    }
    if (session != nullptr) {
      session->devices = devices;
      session->hasDevices = true;
    }
  }

  // The plugin's `max_queues_per_context` property, or `INT64_MAX` when it
  // sets no limit.
  int64_t maxQueuesPerContext(M_driver_device_t device) {
    int64_t maxQueues = 0;
    M_driver_status_t queryStatus = device_property(
        device, M_DRIVER_DEVICE_PROPERTY_MAX_QUEUES_PER_CONTEXT, &maxQueues);
    if (queryStatus == M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME)
      return std::numeric_limits<int64_t>::max();
    EXPECT_SUCCESS(queryStatus);
    return maxQueues;
  }

  std::vector<M_driver_device_t> devices;
};

struct DriverPluginContextTest : DriverPluginDeviceTest {
  DriverPluginContextTest() { sharesContexts = true; }

  void SetUp() override {
    DriverPluginDeviceTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;

    SharedPluginSession *session =
        usingSharedSession ? SharedPluginSession::current().get() : nullptr;
    if (session != nullptr && session->hasContexts) {
      contexts = session->contexts;
      return;
    }
    for (M_driver_device_t device : devices) {
      M_driver_context_t context = nullptr;
      ASSERT_SUCCESS(context_create(device, &context));
      contexts.push_back(context);
    }
    if (session != nullptr) {
      session->contexts = contexts;
      session->hasContexts = true;
    }
  }

  void TearDown() override {
    if (usingSharedSession) {
      // A test may have destroyed and recreated one; hand back what it holds.
      if (SharedPluginSession *session = SharedPluginSession::current().get())
        session->contexts = contexts;
    } else {
      for (M_driver_context_t context : contexts) {
        EXPECT_SUCCESS(context_destroy(context));
      }
    }
    DriverPluginTest::TearDown();
  }

  // Whether `event` is still pending after `window`. No test can show that
  // work behind a wait never runs, only that it has not run yet. So a case
  // first shows its queue reached the wait, then gives the work behind it
  // `window` to complete: a wait that does not hold lets it complete, and a
  // correct plugin passes at any window.
  bool stillPendingAfter(
      M_driver_context_t context, M_driver_event_t event,
      std::chrono::milliseconds window = std::chrono::milliseconds(50)) {
    std::this_thread::sleep_for(window);
    bool ready = true;
    EXPECT_SUCCESS(is_event_ready(context, event, &ready));
    return !ready;
  }

  // Whether `event` completes within `timeout`. A wait case polls instead of
  // calling `event_synchronize`, so a queue stuck at a wait fails the case
  // instead of hanging the suite.
  bool completesWithin(
      M_driver_context_t context, M_driver_event_t event,
      std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
    auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
      bool ready = false;
      M_driver_status_t readyStatus = is_event_ready(context, event, &ready);
      if (readyStatus != M_DRIVER_STATUS_SUCCESS) {
        EXPECT_SUCCESS(readyStatus);
        return false;
      }
      if (ready)
        return true;
      if (std::chrono::steady_clock::now() >= deadline)
        return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  // Loads the configured test kernel's bundle, and its function, into
  // `context`. On success the caller unloads both; on failure neither stays
  // loaded.
  void loadTestKernel(M_driver_context_t context,
                      M_driver_runtime_bundle_t *bundle,
                      M_driver_function_t *function) {
    std::string error;
    const TestKernel *kernel = TestKernel::get(error);
    ASSERT_NE(kernel, nullptr) << error;
    M_driver_static_bundle staticBundle = kernel->staticBundle();
    M_driver_bundle_compilation_options opts{"", 0, -1};
    ASSERT_SUCCESS(bundle_load(context, &staticBundle, &opts, bundle));
    M_driver_status_t functionStatus =
        function_load(context, *bundle, kernel->function.c_str(),
                      kernel->function.size(), function);
    if (functionStatus != M_DRIVER_STATUS_SUCCESS) {
      EXPECT_SUCCESS(bundle_unload(context, *bundle));
      *bundle = nullptr;
      ASSERT_SUCCESS(functionStatus);
    }
  }

  std::vector<M_driver_context_t> contexts;
};

struct DriverPluginQueueTest : DriverPluginContextTest {
  void SetUp() override {
    DriverPluginContextTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;

    for (M_driver_context_t context : contexts) {
      M_driver_queue_t queue;
      ASSERT_SUCCESS(queue_create(context, &queue));
      queues.push_back(queue);
    }
  }

  void TearDown() override {
    for (size_t i = 0; i < queues.size(); i++)
      EXPECT_SUCCESS(queue_destroy(contexts[i], queues[i]));
    DriverPluginContextTest::TearDown();
  }

  std::vector<M_driver_queue_t> queues;
};

// Records resources so teardown frees them after a failed ASSERT.
struct DriverPluginVmmTest : DriverPluginQueueTest {
  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    if (!vmm_group.present())
      GTEST_SKIP() << "plugin does not export virtual memory";
    // Not named `status`: ASSERT_SUCCESS declares a local of that name.
    M_driver_status_t queried =
        memory_vmm_granularity(contexts[0], &granularity);
    if (queried == M_DRIVER_STATUS_UNSUPPORTED)
      GTEST_SKIP() << "device cannot map memory";
    ASSERT_SUCCESS(queried);
  }

  void TearDown() override {
    for (auto [range, offset, size] : mappings)
      EXPECT_SUCCESS(memory_unmap(contexts[0], range, offset, size));
    for (M_driver_physical_t physical : granules)
      EXPECT_SUCCESS(memory_physical_release(contexts[0], physical));
    for (M_driver_memory_t range : ranges)
      EXPECT_SUCCESS(memory_free_sync(contexts[0], range));
    DriverPluginQueueTest::TearDown();
  }

  M_driver_memory_t reserve(uint64_t size) {
    M_driver_memory_t range = nullptr;
    EXPECT_SUCCESS(memory_reserve(contexts[0], size, &range));
    if (range != nullptr)
      ranges.push_back(range);
    return range;
  }

  M_driver_physical_t create() {
    M_driver_physical_t physical = nullptr;
    EXPECT_SUCCESS(memory_physical_create(contexts[0], granularity, &physical));
    if (physical != nullptr)
      granules.push_back(physical);
    return physical;
  }

  M_driver_status_t mapAndGrant(M_driver_memory_t range, uint64_t offset,
                                M_driver_physical_t physical) {
    M_driver_status_t status =
        memory_map(contexts[0], range, offset, granularity, physical);
    if (status != M_DRIVER_STATUS_SUCCESS)
      return status;
    mappings.push_back({range, offset, granularity});
    return memory_set_access(contexts[0], range, offset, granularity);
  }

  struct Mapping {
    M_driver_memory_t range;
    uint64_t offset;
    uint64_t size;
  };

  uint64_t granularity = 0;
  std::vector<M_driver_memory_t> ranges;
  std::vector<M_driver_physical_t> granules;
  std::vector<Mapping> mappings;
};

struct DriverPluginDmaBufTest : DriverPluginQueueTest {
  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    if (!dmabuf_export_group.present())
      GTEST_SKIP() << "plugin does not export dma-buf export";
    page = sysconf(_SC_PAGESIZE);
    // A whole allocation, which every exporting plugin accepts.
    constexpr uint64_t size = 2 << 20;
    M_driver_memory_t probe = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(contexts[0], size, &probe));
    int fd = -1;
    M_driver_status_t exported = exportSpan(probe, 0, size, &fd);
    if (fd >= 0)
      close(fd);
    ASSERT_SUCCESS(memory_free_sync(contexts[0], probe));
    if (exported == M_DRIVER_STATUS_UNSUPPORTED)
      GTEST_SKIP() << "device cannot export dma-bufs";
    ASSERT_SUCCESS(exported);
  }

  M_driver_status_t exportSpan(M_driver_memory_t memory, uint64_t offset,
                               uint64_t size, int *fd) {
    M_driver_memory_view span{memory, offset, size};
    return memory_export_dmabuf(contexts[0], &span, fd);
  }

  static void expectDmaBufAndClose(int fd, uint64_t size) {
    ASSERT_GE(fd, 0);
    char link[64];
    std::snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    char target[256] = {};
    ASSERT_GT(readlink(link, target, sizeof(target) - 1), 0);
    EXPECT_NE(std::strstr(target, "dmabuf"), nullptr) << target;
    // A dma-buf reports its size through lseek(SEEK_END).
    EXPECT_EQ(lseek(fd, 0, SEEK_END), static_cast<off_t>(size));
    EXPECT_EQ(close(fd), 0);
  }

  uint64_t page = 0;
};
