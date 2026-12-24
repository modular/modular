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

#include "Fixture.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <optional>
#include <utility>
#include <vector>

#include "llvm/ADT/ScopeExit.h"

TEST_F(DriverPluginTest, StandardStatusMessage) {
  char errorMessage[1024];
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_SUCCESS, errorMessage,
                                 sizeof(errorMessage)));
  ASSERT_GT(strlen(errorMessage), 0);

  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_INCOMPATIBLE_VERSION,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Incompatible version");

  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_UNKNOWN_ERROR,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_GT(strlen(errorMessage), 0);
}

TEST_F(DriverPluginTest, BadStatusCode) {
  char errorMessage[1024];
  M_driver_status_t kPositiveStatusCode = 10; // Arbitrarily chosen
  ASSERT_EQ(M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE,
            this->status_message(driver, kPositiveStatusCode, errorMessage,
                                 sizeof(errorMessage)));
  ASSERT_EQ(M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE,
            this->status_message(driver, -M_DRIVER_NUM_STANDARD_STATUS_CODES,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_EQ(M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE,
            this->status_message(driver, M_DRIVER_STATUS_CUSTOM_CODES_BASE + 1,
                                 errorMessage, sizeof(errorMessage)));
  // Conservative number that we expect no plugin to reach or exceed
  int64_t constexpr assumedNumCustomStatusCodes = 50000;
  ASSERT_EQ(M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE,
            this->status_message(driver,
                                 M_DRIVER_STATUS_CUSTOM_CODES_BASE -
                                     assumedNumCustomStatusCodes,
                                 errorMessage, sizeof(errorMessage)));
}

TEST_F(DriverPluginTest, DriverPropertyVersion) {
  // Good version
  M_driver_version version = {
      .major = 0xFFFFFFFFu, .minor = 0xFFFFFFFFu, .patch = 0xFFFFFFFFu};
  ASSERT_EQ(
      M_DRIVER_STATUS_SUCCESS,
      this->property(driver, M_DRIVER_PROPERTY_VERSION, (void *)&version));
  EXPECT_EQ(M_DRIVER_INTERFACE_VERSION_MAJOR, version.major);
  EXPECT_EQ(M_DRIVER_INTERFACE_VERSION_MINOR, version.minor);
  EXPECT_EQ(M_DRIVER_INTERFACE_VERSION_PATCH, version.patch);
  std::cerr << "Version: " << version.major << "." << version.minor << "."
            << version.patch << "\n";

  // Bad version
  version.major = 0xFFFFFFFFu;
  version.minor = 0xFFFFFFFFu;
  version.patch = 0xFFFFFFFFu;
  M_driver_driver_t noDriver = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_INCOMPATIBLE_VERSION,
            this->create(&version, &noDriver));
  EXPECT_EQ(noDriver, nullptr);
  // The plugin reports its own version even when it refuses the host's.
  EXPECT_EQ(M_DRIVER_INTERFACE_VERSION_MAJOR, version.major);
  EXPECT_EQ(M_DRIVER_INTERFACE_VERSION_MINOR, version.minor);
  EXPECT_EQ(M_DRIVER_INTERFACE_VERSION_PATCH, version.patch);
}

TEST_F(DriverPluginTest, DriverPropertyAPI) {
  const char *api = nullptr;
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->property(driver, M_DRIVER_PROPERTY_API, &api));
  ASSERT_NE(nullptr, api);
  std::cerr << api << "\n";
}

TEST_F(DriverPluginTest, DeviceCount) {
  int64_t deviceCount = 0;
  M_driver_status_t status = this->device_count(driver, &deviceCount);
  EXPECT_EQ(status, M_DRIVER_STATUS_SUCCESS);
  cerr << "Device count: " << deviceCount << endl;
  EXPECT_GT(deviceCount, 0);
}

TEST_F(DriverPluginTest, DeviceGet) {
  int64_t deviceCount = 0;
  RUN(device_count(driver, &deviceCount));
  for (int64_t i = 0; i < deviceCount; i++) {
    M_driver_device_t device;
    M_driver_status_t status = this->device_get(driver, i, &device);
    EXPECT_EQ(status, M_DRIVER_STATUS_SUCCESS);
    cerr << "Got device 0x" << std::hex << device << endl;
  }
}

TEST_F(DriverPluginTest, DriverCreateNullOut) {
  M_driver_version version = {.major = M_DRIVER_INTERFACE_VERSION_MAJOR,
                              .minor = M_DRIVER_INTERFACE_VERSION_MINOR,
                              .patch = M_DRIVER_INTERFACE_VERSION_PATCH};
  EXPECT_EQ(this->create(&version, nullptr), M_DRIVER_STATUS_INVALID_ARG);

  M_driver_driver_t noDriver = nullptr;
  EXPECT_EQ(this->create(nullptr, &noDriver), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(noDriver, nullptr);
}

TEST_F(DriverPluginTest, DeviceCountNullOut) {
  EXPECT_EQ(device_count(driver, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

TEST_F(DriverPluginTest, DeviceGetNullOut) {
  int64_t deviceCount = 0;
  ASSERT_SUCCESS(device_count(driver, &deviceCount));
  ASSERT_GT(deviceCount, 0);
  EXPECT_EQ(device_get(driver, 0, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

TEST_F(DriverPluginTest, ContextCreateNullOut) {
  int64_t deviceCount = 0;
  ASSERT_SUCCESS(device_count(driver, &deviceCount));
  ASSERT_GT(deviceCount, 0);
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));

  EXPECT_EQ(context_create(device, nullptr), M_DRIVER_STATUS_INVALID_ARG);

  M_driver_context_t context = nullptr;
  EXPECT_EQ(context_create(nullptr, &context), M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(context, nullptr);
}

TEST_F(DriverPluginTest, DeviceContext) {
  int64_t deviceCount = 0;
  EXPECT_SUCCESS(device_count(driver, &deviceCount));
  ASSERT_GT(deviceCount, 0);
  deviceCount = testDeviceCount(deviceCount);
  std::vector<M_driver_context_t> contexts;
  for (int64_t i = 0; i < deviceCount; i++) {
    M_driver_device_t device = nullptr;
    RUN(device_get(driver, i, &device));
    M_driver_context_t context = nullptr;
    DO_TEST(context_create(device, &context));
    cerr << "Created context for device 0x" << std::hex << device << ": 0x"
         << context << endl;
    contexts.push_back(context);
  }
  for (int64_t i = deviceCount - 1; i >= 0; i--) {
    DO_TEST(context_destroy(contexts[i]));
    cerr << "Destroyed context 0x" << contexts[i] << endl;
  }
}

TEST_F(DriverPluginDeviceTest, DeviceGetReturnsOneHandlePerId) {
  // The driver owns its device handles, so asking again must not make another.
  for (size_t i = 0; i < devices.size(); i++) {
    M_driver_device_t again = nullptr;
    ASSERT_SUCCESS(device_get(driver, static_cast<int64_t>(i), &again));
    EXPECT_EQ(again, devices[i]);
  }
}

TEST_F(DriverPluginDeviceTest, PropertyArch) {
  for (M_driver_device_t device : devices) {
    char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
    M_driver_status_t archStatus =
        device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, &arch);
    // Optional: a plugin whose compile target the host derives omits it.
    if (archStatus == M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME)
      continue;
    ASSERT_SUCCESS(archStatus);
    ASSERT_NE(0, std::strlen(arch));
    std::cout << arch << "\n";
  }
}

// A plugin that asks for runtime sub-allocation says where blocks start.
TEST_F(DriverPluginDeviceTest, SuballocationReportsAnAlignment) {
  for (M_driver_device_t device : devices) {
    int64_t suballocation = 0;
    M_driver_status_t suballocationStatus = device_property(
        device, M_DRIVER_DEVICE_PROPERTY_RUNTIME_SUBALLOCATION, &suballocation);
    if (suballocationStatus == M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME)
      continue;
    ASSERT_SUCCESS(suballocationStatus);
    if (suballocation == 0)
      continue;
    uint64_t alignment = 0;
    ASSERT_SUCCESS(device_property(
        device, M_DRIVER_DEVICE_PROPERTY_ALLOCATION_ALIGNMENT, &alignment));
    EXPECT_NE(alignment, 0u);
    EXPECT_EQ(alignment & (alignment - 1), 0u) << "got " << alignment;
  }
}

TEST_F(DriverPluginContextTest, ContextMemoryInfo) {
  for (M_driver_context_t context : contexts) {
    uint64_t freeBytes = 0;
    uint64_t totalBytes = 0;
    ASSERT_SUCCESS(context_memory_info(context, &freeBytes, &totalBytes));
    EXPECT_GT(totalBytes, 0u);
    EXPECT_LE(freeBytes, totalBytes);
  }
}

TEST_F(DriverPluginContextTest, ContextMemoryInfoBadArgs) {
  // A null context must be rejected. Plugins without an implementation may
  // report their unimplemented status instead; either way it is not SUCCESS.
  uint64_t freeBytes = 0;
  uint64_t totalBytes = 0;
  EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
            context_memory_info(nullptr, &freeBytes, &totalBytes));
  for (M_driver_context_t context : contexts) {
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              context_memory_info(context, nullptr, nullptr));
  }
}

TEST_F(DriverPluginContextTest, CurrentContextRoundTrip) {
  if (!current_context_group.present())
    GTEST_SKIP() << "plugin does not export the current_context group";
  for (M_driver_context_t context : contexts) {
    // Save whatever driver-level context is active (may be null), make this
    // context current, then restore the saved state.
    M_driver_native_handle_t saved = 0;
    ASSERT_SUCCESS(context_get_current_driver_context(context, &saved));
    ASSERT_SUCCESS(context_set_current(context));
    M_driver_native_handle_t active = 0;
    ASSERT_SUCCESS(context_get_current_driver_context(context, &active));
    ASSERT_SUCCESS(context_set_current_driver_context(context, saved));
  }
}

TEST_F(DriverPluginContextTest, CurrentContextBadArgs) {
  if (!current_context_group.present())
    GTEST_SKIP() << "plugin does not export the current_context group";
  EXPECT_NE(M_DRIVER_STATUS_SUCCESS, context_set_current(nullptr));
  M_driver_native_handle_t driverContext = 0;
  EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
            context_get_current_driver_context(nullptr, &driverContext));
  EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
            context_set_current_driver_context(nullptr, 0));
}

TEST_F(DriverPluginContextTest, MemoryAllocSync) {
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory;
    ASSERT_SUCCESS(memory_alloc_sync(context, 128, &memory));
    ASSERT_SUCCESS(memory_free_sync(context, memory));
  }
}

TEST_F(DriverPluginContextTest, MemoryAllocPinned) {
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory;
    ASSERT_SUCCESS(memory_alloc_pinned(context, 128, &memory));
    ASSERT_SUCCESS(memory_free_pinned(context, memory));
  }
}

TEST_F(DriverPluginContextTest, MemoryAllocReturnsNonNull) {
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, 128, &memory));
    EXPECT_NE(memory, nullptr);
    ASSERT_SUCCESS(memory_free_sync(context, memory));

    memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_pinned(context, 128, &memory));
    EXPECT_NE(memory, nullptr);
    ASSERT_SUCCESS(memory_free_pinned(context, memory));
  }
}

TEST_F(DriverPluginContextTest, MemoryAllocZeroSize) {
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_pinned(context, 0, &memory));
    EXPECT_EQ(memory, nullptr);

    memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, 0, &memory));
    EXPECT_EQ(memory, nullptr);
  }
}

TEST_F(DriverPluginContextTest, MemoryAllocBadContext) {
  EXPECT_EQ(memory_alloc_sync(nullptr, 128, nullptr),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(memory_alloc_pinned(nullptr, 128, nullptr),
            M_DRIVER_STATUS_BAD_CONTEXT);
}

TEST_F(DriverPluginContextTest, MemoryAllocNullOut) {
  for (M_driver_context_t context : contexts) {
    EXPECT_EQ(memory_alloc_sync(context, 128, nullptr),
              M_DRIVER_STATUS_INVALID_ARG);
    EXPECT_EQ(memory_alloc_pinned(context, 128, nullptr),
              M_DRIVER_STATUS_INVALID_ARG);
  }
}

TEST_F(DriverPluginContextTest, MemoryFreeNull) {
  for (M_driver_context_t context : contexts) {
    ASSERT_SUCCESS(memory_free_pinned(context, nullptr));
    ASSERT_SUCCESS(memory_free_sync(context, nullptr));
  }
}

TEST_F(DriverPluginContextTest, MemoryFreeBadContext) {
  EXPECT_EQ(memory_free_pinned(nullptr, nullptr), M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(memory_free_sync(nullptr, nullptr), M_DRIVER_STATUS_BAD_CONTEXT);
}

TEST_F(DriverPluginContextTest, QueueCreateDestroy) {
  for (M_driver_context_t context : contexts) {
    M_driver_queue_t queue = nullptr;
    ASSERT_SUCCESS(queue_create(context, &queue));
    ASSERT_NE(nullptr, queue);
    ASSERT_SUCCESS(queue_destroy(context, queue));
  }
}

TEST_F(DriverPluginContextTest, QueueCreateNullOut) {
  // A null `queue` out-param must be rejected before any real queue
  // allocation happens, not null-deref after doing the work.
  for (M_driver_context_t context : contexts) {
    EXPECT_EQ(queue_create(context, nullptr), M_DRIVER_STATUS_INVALID_ARG);
  }
}

TEST_F(DriverPluginContextTest, QueueCopySync) {
  constexpr size_t size = 128;
  std::array<uint8_t, size> src;
  for (size_t i = 0; i < size; i++)
    src[i] = static_cast<uint8_t>(i);

  for (M_driver_context_t context : contexts) {
    M_driver_queue_t queue = nullptr;
    ASSERT_SUCCESS(queue_create(context, &queue));

    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &memory));
    ASSERT_NE(memory, nullptr);

    M_driver_memory_view toView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &toView, src.data()));
    ASSERT_SUCCESS(queue_synchronize(queue));

    std::array<uint8_t, size> dst;
    dst.fill(0);
    M_driver_memory_view fromView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_from_device(queue, dst.data(), &fromView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    EXPECT_EQ(src, dst);

    ASSERT_SUCCESS(memory_free_sync(context, memory));
    ASSERT_SUCCESS(queue_destroy(context, queue));
  }
}

TEST_F(DriverPluginContextTest, QueueAsyncAllocSync) {
  if (!memory_async_group.present())
    GTEST_SKIP() << "plugin does not export queue-ordered allocation";

  constexpr size_t size = 128;
  std::array<uint8_t, size> src;
  for (size_t i = 0; i < size; i++)
    src[i] = static_cast<uint8_t>(i);

  for (M_driver_context_t context : contexts) {
    M_driver_queue_t queue = nullptr;
    ASSERT_SUCCESS(queue_create(context, &queue));

    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_async(queue, size, &memory));
    ASSERT_NE(memory, nullptr);
    ASSERT_SUCCESS(queue_synchronize(queue));

    M_driver_memory_view toView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &toView, src.data()));
    ASSERT_SUCCESS(queue_synchronize(queue));

    std::array<uint8_t, size> dst;
    dst.fill(0);
    M_driver_memory_view fromView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_from_device(queue, dst.data(), &fromView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    EXPECT_EQ(src, dst);

    ASSERT_SUCCESS(memory_free_async(queue, memory));
    ASSERT_SUCCESS(queue_synchronize(queue));
    ASSERT_SUCCESS(queue_destroy(context, queue));
  }
}

TEST_F(DriverPluginContextTest, EventCreateNullOut) {
  for (M_driver_context_t context : contexts) {
    EXPECT_EQ(event_create(context, M_DRIVER_EVENT_FLAG_NONE, nullptr),
              M_DRIVER_STATUS_INVALID_ARG);
  }
}

TEST_F(DriverPluginContextTest, EventCreateDestroy) {
  for (M_driver_context_t ctx : contexts) {
    M_driver_event_t event = nullptr;
    ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &event));
    ASSERT_NE(event, nullptr);
    EXPECT_SUCCESS(event_destroy(ctx, event));
  }
}

TEST_F(DriverPluginContextTest, EventRecordWait) {
  constexpr size_t numElems = 256;
  constexpr size_t byteSize = numElems * sizeof(unsigned int);
  std::array<unsigned int, numElems> src;
  for (unsigned int i = 0; i < numElems; i++)
    src[i] = i;

  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t ctx = contexts[i];
    M_driver_queue_t queueA = nullptr;
    M_driver_queue_t queueB = nullptr;
    if (maxQueuesPerContext(devices[i]) < 2) {
      // The limit the plugin reports is one `queue_create` enforces.
      ASSERT_SUCCESS(queue_create(ctx, &queueA));
      if (queue_create(ctx, &queueB) == M_DRIVER_STATUS_SUCCESS) {
        ADD_FAILURE() << "a second queue on a one-queue context succeeded";
        EXPECT_SUCCESS(queue_destroy(ctx, queueB));
      }
      EXPECT_SUCCESS(queue_destroy(ctx, queueA));
      continue;
    }
    ASSERT_SUCCESS(queue_create(ctx, &queueA));
    ASSERT_SUCCESS(queue_create(ctx, &queueB));

    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(ctx, byteSize, &memory));

    M_driver_memory_view toView{memory, /*offset=*/0, byteSize};
    ASSERT_SUCCESS(queue_copy_to_device(queueA, &toView, src.data()));
    M_driver_event_t event = nullptr;
    ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event));
    ASSERT_SUCCESS(queue_record_event(queueA, event));

    ASSERT_SUCCESS(queue_wait_for_events(queueB, &event, 1));
    std::array<unsigned int, numElems> dst;
    dst.fill(0);
    M_driver_memory_view fromView{memory, /*offset=*/0, byteSize};
    ASSERT_SUCCESS(queue_copy_from_device(queueB, dst.data(), &fromView));
    ASSERT_SUCCESS(queue_synchronize(queueB));

    EXPECT_EQ(src, dst);

    bool isReady = false;
    EXPECT_SUCCESS(is_event_ready(ctx, event, &isReady));
    EXPECT_TRUE(isReady);

    EXPECT_SUCCESS(event_destroy(ctx, event));
    EXPECT_SUCCESS(memory_free_sync(ctx, memory));
    EXPECT_SUCCESS(queue_destroy(ctx, queueB));
    EXPECT_SUCCESS(queue_destroy(ctx, queueA));
  }
}

TEST_F(DriverPluginQueueTest, CopyToDeviceThenFromDevice) {
  constexpr size_t size = 256;
  std::array<uint8_t, size> content;
  for (size_t i = 0; i < content.size(); i++)
    content[i] = i;

  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &memory));
    auto defer = llvm::scope_exit([&]() { memory_free_sync(context, memory); });

    M_driver_memory_view dstView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_to_device(queue, /*dst=*/&dstView,
                                        /*src=*/content.data()));
    ASSERT_SUCCESS(queue_synchronize(queue));

    std::array<uint8_t, size> result;
    result.fill(0);
    M_driver_memory_view srcView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_from_device(queue, /*dst=*/result.data(),
                                          /*src=*/&srcView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    ASSERT_EQ(content, result);
  }
}

TEST_F(DriverPluginQueueTest, SetMemory) {
  constexpr size_t size = 128;
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &memory));
    auto defer = llvm::scope_exit([&]() { memory_free_sync(context, memory); });

    M_driver_memory_view setView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_set_memory(queue, /*dst=*/&setView, uint8_t(42)));
    ASSERT_SUCCESS(queue_synchronize(queue));

    std::array<uint8_t, size> result;
    M_driver_memory_view srcView{memory, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_from_device(queue, /*dst=*/result.data(),
                                          /*src=*/&srcView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    std::array<uint8_t, size> expected;
    expected.fill(42);

    ASSERT_EQ(expected, result);
  }
}

TEST_F(DriverPluginQueueTest, Fill) {
  constexpr size_t size = 128;
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &memory));
    auto defer = llvm::scope_exit([&]() { memory_free_sync(context, memory); });

    // 16-bit pattern.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(
          queue_fill(queue, &fillView, uint16_t(0xABCD), sizeof(uint16_t)));
      ASSERT_SUCCESS(queue_synchronize(queue));

      std::array<uint16_t, size / sizeof(uint16_t)> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(queue_copy_from_device(queue, result.data(), &srcView));
      ASSERT_SUCCESS(queue_synchronize(queue));
      for (uint16_t v : result)
        ASSERT_EQ(v, uint16_t(0xABCD));
    }

    // 32-bit pattern.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(
          queue_fill(queue, &fillView, uint32_t(0xDEADBEEF), sizeof(uint32_t)));
      ASSERT_SUCCESS(queue_synchronize(queue));

      std::array<uint32_t, size / sizeof(uint32_t)> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(queue_copy_from_device(queue, result.data(), &srcView));
      ASSERT_SUCCESS(queue_synchronize(queue));
      for (uint32_t v : result)
        ASSERT_EQ(v, uint32_t(0xDEADBEEF));
    }

    // 64-bit pattern with distinct halves (exercises the non-broadcast path).
    {
      constexpr uint64_t pattern = 0x0123456789ABCDEFull;
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(queue_fill(queue, &fillView, pattern, sizeof(uint64_t)));
      ASSERT_SUCCESS(queue_synchronize(queue));

      std::array<uint64_t, size / sizeof(uint64_t)> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(queue_copy_from_device(queue, result.data(), &srcView));
      ASSERT_SUCCESS(queue_synchronize(queue));
      for (uint64_t v : result)
        ASSERT_EQ(v, pattern);
    }

    // value_size == 1 routes through the single-byte set_memory path.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(
          queue_fill(queue, &fillView, uint8_t(0x5A), sizeof(uint8_t)));
      ASSERT_SUCCESS(queue_synchronize(queue));

      std::array<uint8_t, size> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(queue_copy_from_device(queue, result.data(), &srcView));
      ASSERT_SUCCESS(queue_synchronize(queue));
      std::array<uint8_t, size> expected;
      expected.fill(0x5A);
      ASSERT_EQ(expected, result);
    }

    // An unsupported value_size is still rejected.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_EQ(M_DRIVER_STATUS_INVALID_ARG,
                queue_fill(queue, &fillView, uint64_t(0), /*value_size=*/3));
    }
  }
}

TEST_F(DriverPluginQueueTest, FillSubrangeKeepsNeighbors) {
  // Mid-block ends catch a fill that writes whole 16-byte blocks. The 1 MiB
  // case needs more than one threadgroup.
  struct Case {
    uint64_t bufferSize, offset, size, value, valueSize;
  };
  constexpr uint64_t kMiB = 1 << 20;
  for (const Case &c :
       {Case{96, 6, 20, 0xABCD, 2}, Case{96, 4, 40, 0x11223344, 4},
        Case{96, 8, 72, 0x0123456789ABCDEFull, 8}, Case{96, 3, 5, 0x5A, 1},
        Case{96, 12, 8, 0x77777777, 4}, Case{kMiB, 6, kMiB - 12, 0xABCD, 2}}) {
    for (size_t i = 0; i < contexts.size(); i++) {
      M_driver_context_t context = contexts[i];
      M_driver_queue_t queue = queues[i];

      M_driver_memory_t memory = nullptr;
      ASSERT_SUCCESS(memory_alloc_sync(context, c.bufferSize, &memory));
      auto defer =
          llvm::scope_exit([&]() { memory_free_sync(context, memory); });

      M_driver_memory_view whole{memory, /*offset=*/0, c.bufferSize};
      ASSERT_SUCCESS(queue_set_memory(queue, &whole, uint8_t(0xEE)));
      M_driver_memory_view fillView{memory, c.offset, c.size};
      ASSERT_SUCCESS(queue_fill(queue, &fillView, c.value, c.valueSize));
      std::vector<uint8_t> result(c.bufferSize);
      ASSERT_SUCCESS(queue_copy_from_device(queue, result.data(), &whole));
      ASSERT_SUCCESS(queue_synchronize(queue));

      std::vector<uint8_t> expected(c.bufferSize, 0xEE);
      for (uint64_t b = 0; b < c.size; ++b)
        expected[c.offset + b] =
            static_cast<uint8_t>(c.value >> (8 * (b % c.valueSize)));
      auto mismatch =
          std::mismatch(expected.begin(), expected.end(), result.begin());
      ASSERT_EQ(mismatch.first, expected.end())
          << "byte " << (mismatch.first - expected.begin()) << " of buffer "
          << c.bufferSize << ", offset " << c.offset << " size " << c.size
          << " valueSize " << c.valueSize;
    }
  }
}

TEST_F(DriverPluginQueueTest, CopyIntraDevice) {
  constexpr size_t size = 256;
  std::array<uint8_t, size> content;
  for (size_t i = 0; i < size; i++)
    content[i] = static_cast<uint8_t>(i);

  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t srcMem = nullptr;
    M_driver_memory_t dstMem = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &srcMem));
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &dstMem));
    auto defer = llvm::scope_exit([&]() {
      memory_free_sync(context, dstMem);
      memory_free_sync(context, srcMem);
    });

    // Sync between each pair so the test is correct regardless of whether
    // the plugin's raw queue is a stream.
    M_driver_memory_view toView{srcMem, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &toView, content.data()));
    ASSERT_SUCCESS(queue_synchronize(queue));

    M_driver_memory_view intraDstView{dstMem, /*offset=*/0, size};
    M_driver_memory_view intraSrcView{srcMem, /*offset=*/0, size};
    ASSERT_SUCCESS(
        queue_copy_intra_device(queue, &intraDstView, &intraSrcView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    std::array<uint8_t, size> result;
    result.fill(0);
    M_driver_memory_view fromView{dstMem, /*offset=*/0, size};
    ASSERT_SUCCESS(queue_copy_from_device(queue, result.data(), &fromView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    ASSERT_EQ(content, result);
  }
}

TEST_F(DriverPluginContextTest, ContextCopySync) {
  constexpr size_t size = 256;
  std::array<uint8_t, size> content;
  for (size_t i = 0; i < size; i++)
    content[i] = static_cast<uint8_t>(i);

  for (M_driver_context_t context : contexts) {
    M_driver_memory_t srcMem = nullptr;
    M_driver_memory_t dstMem = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &srcMem));
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &dstMem));
    auto defer = llvm::scope_exit([&]() {
      memory_free_sync(context, dstMem);
      memory_free_sync(context, srcMem);
    });

    M_driver_memory_view toView{srcMem, /*offset=*/0, size};
    ASSERT_SUCCESS(copy_to_device_sync(context, &toView, content.data()));

    M_driver_memory_view intraDstView{dstMem, /*offset=*/0, size};
    M_driver_memory_view intraSrcView{srcMem, /*offset=*/0, size};
    ASSERT_SUCCESS(
        copy_intra_device_sync(context, &intraDstView, &intraSrcView));

    std::array<uint8_t, size> result;
    result.fill(0);
    M_driver_memory_view fromView{dstMem, /*offset=*/0, size};
    ASSERT_SUCCESS(copy_from_device_sync(context, result.data(), &fromView));

    ASSERT_EQ(content, result);
  }
}

TEST_F(DriverPluginContextTest, ContextFillSync) {
  constexpr size_t size = 128;
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &memory));
    auto defer = llvm::scope_exit([&]() { memory_free_sync(context, memory); });

    // set_memory_sync: single-byte fill. Blocking, so no synchronize needed.
    {
      M_driver_memory_view setView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(set_memory_sync(context, &setView, uint8_t(42)));

      std::array<uint8_t, size> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(copy_from_device_sync(context, result.data(), &srcView));
      std::array<uint8_t, size> expected;
      expected.fill(42);
      ASSERT_EQ(expected, result);
    }

    // 16-bit pattern.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(
          fill_sync(context, &fillView, uint16_t(0xABCD), sizeof(uint16_t)));

      std::array<uint16_t, size / sizeof(uint16_t)> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(copy_from_device_sync(context, result.data(), &srcView));
      for (uint16_t v : result)
        ASSERT_EQ(v, uint16_t(0xABCD));
    }

    // 32-bit pattern.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(fill_sync(context, &fillView, uint32_t(0xDEADBEEF),
                               sizeof(uint32_t)));

      std::array<uint32_t, size / sizeof(uint32_t)> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(copy_from_device_sync(context, result.data(), &srcView));
      for (uint32_t v : result)
        ASSERT_EQ(v, uint32_t(0xDEADBEEF));
    }

    // 64-bit pattern with distinct halves (exercises the non-broadcast path).
    {
      constexpr uint64_t pattern = 0x0123456789ABCDEFull;
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(fill_sync(context, &fillView, pattern, sizeof(uint64_t)));

      std::array<uint64_t, size / sizeof(uint64_t)> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(copy_from_device_sync(context, result.data(), &srcView));
      for (uint64_t v : result)
        ASSERT_EQ(v, pattern);
    }

    // value_size == 1 routes through the single-byte set_memory_sync path.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(
          fill_sync(context, &fillView, uint8_t(0x5A), sizeof(uint8_t)));

      std::array<uint8_t, size> result;
      M_driver_memory_view srcView{memory, /*offset=*/0, size};
      ASSERT_SUCCESS(copy_from_device_sync(context, result.data(), &srcView));
      std::array<uint8_t, size> expected;
      expected.fill(0x5A);
      ASSERT_EQ(expected, result);
    }

    // An unsupported value_size is still rejected.
    {
      M_driver_memory_view fillView{memory, /*offset=*/0, size};
      ASSERT_EQ(M_DRIVER_STATUS_INVALID_ARG,
                fill_sync(context, &fillView, uint64_t(0), /*value_size=*/3));
    }
  }
}

// An op on a zero-byte view must not touch its memory or offset: the view of a
// zero-byte allocation has null memory. The size check must not hide the
// other checks: a fill still rejects a bad `value_size`, a non-empty view still
// needs memory, and a null view is still an error.
TEST_F(DriverPluginContextTest, ZeroSizeViewSyncOpsAreNoOps) {
  constexpr size_t bufSize = 64;
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, bufSize, &memory));
    auto defer = llvm::scope_exit(
        [&]() { EXPECT_SUCCESS(memory_free_sync(context, memory)); });

    uint8_t host[8] = {};
    for (M_driver_memory_view view :
         {M_driver_memory_view{nullptr, /*offset=*/0, /*size=*/0},
          M_driver_memory_view{memory, /*offset=*/bufSize / 2, /*size=*/0}}) {
      EXPECT_SUCCESS(copy_to_device_sync(context, &view, host));
      EXPECT_SUCCESS(copy_from_device_sync(context, host, &view));
      EXPECT_SUCCESS(copy_intra_device_sync(context, &view, &view));
      EXPECT_SUCCESS(set_memory_sync(context, &view, uint8_t(1)));
      EXPECT_SUCCESS(fill_sync(context, &view, uint32_t(1), sizeof(uint32_t)));
      EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
                fill_sync(context, &view, uint64_t(0), /*value_size=*/3));
    }

    M_driver_memory_view noMemory{nullptr, /*offset=*/0, sizeof(host)};
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              copy_to_device_sync(context, &noMemory, host));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              copy_from_device_sync(context, host, &noMemory));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              copy_intra_device_sync(context, &noMemory, &noMemory));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              set_memory_sync(context, &noMemory, uint8_t(1)));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              fill_sync(context, &noMemory, uint32_t(1), sizeof(uint32_t)));

    // Plugins differ on the status for a null view, but none accepts it.
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              copy_to_device_sync(context, nullptr, host));
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              copy_from_device_sync(context, host, nullptr));
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              set_memory_sync(context, nullptr, uint8_t(1)));
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              fill_sync(context, nullptr, uint32_t(1), sizeof(uint32_t)));
  }
}

// The queue counterpart of `ZeroSizeViewSyncOpsAreNoOps`.
TEST_F(DriverPluginQueueTest, ZeroSizeViewQueueOpsAreNoOps) {
  constexpr size_t bufSize = 64;
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_queue_t queue = queues[i];
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(contexts[i], bufSize, &memory));
    auto defer = llvm::scope_exit(
        [&]() { EXPECT_SUCCESS(memory_free_sync(contexts[i], memory)); });

    uint8_t host[8] = {};
    for (M_driver_memory_view view :
         {M_driver_memory_view{nullptr, /*offset=*/0, /*size=*/0},
          M_driver_memory_view{memory, /*offset=*/bufSize / 2, /*size=*/0}}) {
      EXPECT_SUCCESS(queue_copy_to_device(queue, &view, host));
      EXPECT_SUCCESS(queue_copy_from_device(queue, host, &view));
      EXPECT_SUCCESS(queue_copy_intra_device(queue, &view, &view));
      EXPECT_SUCCESS(queue_set_memory(queue, &view, uint8_t(1)));
      EXPECT_SUCCESS(queue_fill(queue, &view, uint32_t(1), sizeof(uint32_t)));
      EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
                queue_fill(queue, &view, uint64_t(0), /*value_size=*/3));
    }
    EXPECT_SUCCESS(queue_synchronize(queue));

    M_driver_memory_view noMemory{nullptr, /*offset=*/0, sizeof(host)};
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              queue_copy_to_device(queue, &noMemory, host));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              queue_copy_from_device(queue, host, &noMemory));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              queue_copy_intra_device(queue, &noMemory, &noMemory));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              queue_set_memory(queue, &noMemory, uint8_t(1)));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              queue_fill(queue, &noMemory, uint32_t(1), sizeof(uint32_t)));

    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              queue_copy_to_device(queue, nullptr, host));
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              queue_copy_from_device(queue, host, nullptr));
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              queue_set_memory(queue, nullptr, uint8_t(1)));
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              queue_fill(queue, nullptr, uint32_t(1), sizeof(uint32_t)));
  }
}

TEST_F(DriverPluginQueueTest, CopyInterDevice) {
  if (contexts.size() < 2 || queues.size() < 2)
    GTEST_SKIP() << "peer copy requires at least two devices";

  constexpr size_t length = 256;
  constexpr size_t bufSize = length * sizeof(uint8_t);

  std::vector<uint8_t> inHost(length);
  std::vector<uint8_t> outHost(length, 0);
  for (size_t i = 0; i < length; i++)
    inHost[i] = static_cast<uint8_t>(i & 0xFF);

  // src lives on device 0, dst on device 1 (the queue's device).
  M_driver_memory_t srcDev = nullptr;
  M_driver_memory_t dstDev = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], bufSize, &srcDev));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], bufSize, &dstDev));

  // Stage the payload onto device 0 and wait for it: the peer copy does not
  // order itself against the producer queue.
  M_driver_memory_view srcView{srcDev, /*offset=*/0, bufSize};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &srcView, inHost.data()));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));

  // Peer-copy device 0 -> device 1 on device 1's queue; contexts[0] is the
  // source (peer) context. EXPECT (not ASSERT) so the frees below still run.
  M_driver_memory_view dstView{dstDev, /*offset=*/0, bufSize};
  EXPECT_SUCCESS(
      queue_copy_inter_device(queues[1], &dstView, &srcView, contexts[0]));

  M_driver_memory_view emptyView{nullptr, /*offset=*/0, /*size=*/0};
  EXPECT_SUCCESS(
      queue_copy_inter_device(queues[1], &emptyView, &emptyView, contexts[0]));

  // Read device 1 back on the same queue (ordered after the peer copy) and
  // verify the payload arrived intact.
  EXPECT_SUCCESS(queue_copy_from_device(queues[1], outHost.data(), &dstView));
  EXPECT_SUCCESS(queue_synchronize(queues[1]));

  for (size_t i = 0; i < length; i++)
    EXPECT_EQ(outHost[i], static_cast<uint8_t>(i & 0xFF));

  memory_free_sync(contexts[1], dstDev);
  memory_free_sync(contexts[0], srcDev);
}

TEST_F(DriverPluginContextTest, ContextCopyInterDeviceSync) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "peer copy requires at least two devices";

  constexpr size_t length = 256;
  constexpr size_t bufSize = length * sizeof(uint8_t);

  std::vector<uint8_t> inHost(length);
  std::vector<uint8_t> outHost(length, 0);
  for (size_t i = 0; i < length; i++)
    inHost[i] = static_cast<uint8_t>((i * 7) & 0xFF);

  M_driver_memory_t srcDev = nullptr;
  M_driver_memory_t dstDev = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], bufSize, &srcDev));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], bufSize, &dstDev));

  M_driver_memory_view srcView{srcDev, /*offset=*/0, bufSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &srcView, inHost.data()));

  M_driver_memory_view dstView{dstDev, /*offset=*/0, bufSize};
  EXPECT_SUCCESS(
      copy_inter_device_sync(contexts[1], &dstView, &srcView, contexts[0]));

  M_driver_memory_view emptyView{nullptr, /*offset=*/0, /*size=*/0};
  EXPECT_SUCCESS(
      copy_inter_device_sync(contexts[1], &emptyView, &emptyView, contexts[0]));

  EXPECT_SUCCESS(copy_from_device_sync(contexts[1], outHost.data(), &dstView));

  for (size_t i = 0; i < length; i++)
    EXPECT_EQ(outHost[i], static_cast<uint8_t>((i * 7) & 0xFF));

  memory_free_sync(contexts[1], dstDev);
  memory_free_sync(contexts[0], srcDev);
}

namespace {
// Destroys the shared contexts once every test has run.
struct SharedPluginSessionEnvironment : ::testing::Environment {
  void TearDown() override { SharedPluginSession::drop(); }
};
[[maybe_unused]] ::testing::Environment *const sharedPluginSessionEnvironment =
    ::testing::AddGlobalTestEnvironment(new SharedPluginSessionEnvironment);
} // namespace

static void bumpHostFlag(void *userData) {
  *static_cast<uint64_t *>(userData) = 42;
}

TEST_F(DriverPluginQueueTest, QueueNativeHandle) {
  for (M_driver_queue_t queue : queues) {
    uint64_t handle = 0;
    M_driver_status_t handleStatus =
        queue_property(queue, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE, &handle);
    // Optional: a plugin with no native queue object omits it.
    if (handleStatus == M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME)
      continue;
    ASSERT_SUCCESS(handleStatus);
    // The backing native stream is never null.
    EXPECT_NE(handle, 0u);
  }
}

TEST_F(DriverPluginQueueTest, QueueLaunchHostFunc) {
  if (!host_func_group.present())
    GTEST_SKIP() << "plugin does not export host functions";
  for (M_driver_queue_t queue : queues) {
    uint64_t flag = 0;
    ASSERT_SUCCESS(queue_launch_host_func(queue, bumpHostFlag, &flag));
    ASSERT_SUCCESS(queue_synchronize(queue));
    EXPECT_EQ(flag, 42u);
  }
}

TEST_F(DriverPluginContextTest, QueuePriorityRangeAndCreate) {
  if (!queue_priority_group.present())
    GTEST_SKIP() << "plugin does not export queue priorities";
  for (M_driver_context_t context : contexts) {
    int32_t least = 0;
    int32_t greatest = 0;
    ASSERT_SUCCESS(context_queue_priority_range(context, &least, &greatest));
    EXPECT_GE(least, greatest);

    for (int32_t prio : {least, 0, greatest}) {
      M_driver_queue_t pq = nullptr;
      ASSERT_SUCCESS(queue_create_with_priority(context, prio, &pq));
      ASSERT_NE(pq, nullptr);
      ASSERT_SUCCESS(queue_synchronize(pq));
      ASSERT_SUCCESS(queue_destroy(context, pq));
    }
  }
}

// A plugin whose extension set offers host pointers answers "host_reachable"
// for every allocation, and pinned memory is always reachable. Which device
// allocations are reachable is the plugin's choice, so the case checks only
// that the answer agrees with "host_address".
TEST_F(DriverPluginContextTest, HostReachableAgreesWithHostAddress) {
  auto check = [&](M_driver_memory_t memory, std::optional<bool> expected) {
    bool reachable = false;
    ASSERT_SUCCESS(memory_property(
        memory, M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE, &reachable));
    if (expected)
      EXPECT_EQ(reachable, *expected);
    void *host = nullptr;
    M_driver_status_t hostStatus =
        memory_property(memory, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS, &host);
    if (!reachable) {
      EXPECT_NE(hostStatus, M_DRIVER_STATUS_SUCCESS);
      return;
    }
    ASSERT_SUCCESS(hostStatus);
    ASSERT_NE(host, nullptr);
    *static_cast<volatile uint32_t *>(host) = 0xC0FFEEu;
    EXPECT_EQ(*static_cast<volatile uint32_t *>(host), 0xC0FFEEu);
  };

  for (M_driver_context_t context : contexts) {
    M_driver_memory_t pinned = nullptr;
    ASSERT_SUCCESS(memory_alloc_pinned(context, 64, &pinned));
    auto freePinned =
        llvm::scope_exit([&] { memory_free_pinned(context, pinned); });
    bool reachable = false;
    // A plugin without host pointers need not answer.
    if (memory_property(pinned, M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE,
                        &reachable) == M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME)
      continue;
    check(pinned, /*expected=*/true);

    M_driver_memory_t device = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, 64, &device));
    auto freeDevice =
        llvm::scope_exit([&] { memory_free_sync(context, device); });
    check(device, std::nullopt);
  }
}

TEST_F(DriverPluginContextTest, BytesToAllocationEndCountsFromTheOffset) {
  if (!allocation_range_group.present())
    GTEST_SKIP() << "plugin does not export the allocation_range group";
  constexpr uint64_t size = 3 * 4096;
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &memory));
    auto cleanup = llvm::scope_exit([&] { memory_free_sync(context, memory); });

    uint64_t atStart = 0;
    ASSERT_SUCCESS(
        memory_bytes_to_allocation_end(context, memory, 0, &atStart));
    EXPECT_GE(atStart, size);
    for (uint64_t offset : {size / 2 + 7, size - 1}) {
      uint64_t bytes = 0;
      ASSERT_SUCCESS(
          memory_bytes_to_allocation_end(context, memory, offset, &bytes));
      EXPECT_EQ(bytes, atStart - offset) << "offset " << offset;
    }
  }
}

TEST_F(DriverPluginContextTest, BytesToAllocationEndBadArgs) {
  if (!allocation_range_group.present())
    GTEST_SKIP() << "plugin does not export the allocation_range group";
  M_driver_context_t context = contexts[0];
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, 64, &memory));
  auto cleanup = llvm::scope_exit([&] { memory_free_sync(context, memory); });
  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(context, 64, &pinned));
  auto freePinned =
      llvm::scope_exit([&] { memory_free_pinned(context, pinned); });

  uint64_t bytes = 0;
  EXPECT_EQ(memory_bytes_to_allocation_end(nullptr, memory, 0, &bytes),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(memory_bytes_to_allocation_end(context, nullptr, 0, &bytes),
            M_DRIVER_STATUS_BAD_MEMORY);
  EXPECT_EQ(memory_bytes_to_allocation_end(context, memory, 0, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_bytes_to_allocation_end(context, pinned, 0, &bytes),
            M_DRIVER_STATUS_INVALID_ARG);
}

// Code loading. Every plugin loads code, so its conformance run names a kernel
// the plugin loads; see `TestKernel`.
struct DriverPluginBundleTest : DriverPluginContextTest {
  void SetUp() override {
    DriverPluginContextTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    std::string error;
    kernel = TestKernel::get(error);
    ASSERT_NE(kernel, nullptr) << error;
  }

  M_driver_status_t loadBundle(M_driver_context_t context,
                               M_driver_runtime_bundle_t *bundle) {
    M_driver_static_bundle staticBundle = kernel->staticBundle();
    M_driver_bundle_compilation_options opts{"", 0, -1};
    return bundle_load(context, &staticBundle, &opts, bundle);
  }

  M_driver_status_t loadFunction(M_driver_context_t context,
                                 M_driver_runtime_bundle_t bundle,
                                 M_driver_function_t *function) {
    return function_load(context, bundle, kernel->function.c_str(),
                         kernel->function.size(), function);
  }

  const TestKernel *kernel = nullptr;
};

TEST_F(DriverPluginBundleTest, BundleLoadUnload) {
  for (M_driver_context_t context : contexts) {
    M_driver_runtime_bundle_t bundle = nullptr;
    ASSERT_SUCCESS(loadBundle(context, &bundle));
    ASSERT_NE(bundle, nullptr);
    EXPECT_SUCCESS(bundle_unload(context, bundle));
  }
}

TEST_F(DriverPluginBundleTest, FunctionLoadUnload) {
  for (M_driver_context_t context : contexts) {
    M_driver_runtime_bundle_t bundle = nullptr;
    ASSERT_SUCCESS(loadBundle(context, &bundle));
    auto unloadBundle = llvm::scope_exit(
        [&] { EXPECT_SUCCESS(bundle_unload(context, bundle)); });
    M_driver_function_t function = nullptr;
    ASSERT_SUCCESS(loadFunction(context, bundle, &function));
    ASSERT_NE(function, nullptr);
    EXPECT_SUCCESS(function_unload(context, function));
  }
}

// Two loads of one bundle are independent: either copy unloads first, and the
// other keeps loading functions.
TEST_F(DriverPluginBundleTest, BundleLoadedTwiceUnloadsInEitherOrder) {
  for (M_driver_context_t context : contexts) {
    for (bool firstLoadedGoesFirst : {true, false}) {
      M_driver_runtime_bundle_t bundles[2] = {nullptr, nullptr};
      M_driver_function_t functions[2] = {nullptr, nullptr};
      auto unloadRest = llvm::scope_exit([&] {
        for (int i = 0; i < 2; i++) {
          if (functions[i] != nullptr)
            EXPECT_SUCCESS(function_unload(context, functions[i]));
          if (bundles[i] != nullptr)
            EXPECT_SUCCESS(bundle_unload(context, bundles[i]));
        }
      });
      for (int i = 0; i < 2; i++) {
        ASSERT_SUCCESS(loadBundle(context, &bundles[i]));
        ASSERT_SUCCESS(loadFunction(context, bundles[i], &functions[i]));
      }
      EXPECT_NE(bundles[0], bundles[1]);
      EXPECT_NE(functions[0], functions[1]);

      int gone = firstLoadedGoesFirst ? 0 : 1;
      int kept = 1 - gone;
      EXPECT_SUCCESS(
          function_unload(context, std::exchange(functions[gone], nullptr)));
      EXPECT_SUCCESS(
          bundle_unload(context, std::exchange(bundles[gone], nullptr)));
      M_driver_function_t reloaded = nullptr;
      EXPECT_SUCCESS(loadFunction(context, bundles[kept], &reloaded));
      if (reloaded != nullptr)
        EXPECT_SUCCESS(function_unload(context, reloaded));
    }
  }
}

TEST_F(DriverPluginBundleTest, FunctionLoadMissingName) {
  const std::string missing = "modular_conformance_missing_function";
  for (M_driver_context_t context : contexts) {
    M_driver_runtime_bundle_t bundle = nullptr;
    ASSERT_SUCCESS(loadBundle(context, &bundle));
    M_driver_function_t function = nullptr;
    EXPECT_NE(function_load(context, bundle, missing.c_str(), missing.size(),
                            &function),
              M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(function, nullptr);
    if (function != nullptr)
      EXPECT_SUCCESS(function_unload(context, function));
    EXPECT_SUCCESS(bundle_unload(context, bundle));
  }
}

TEST_F(DriverPluginBundleTest, BundleNullArgs) {
  M_driver_bundle_compilation_options opts{"", 0, -1};
  for (M_driver_context_t context : contexts) {
    M_driver_runtime_bundle_t bundle = nullptr;
    EXPECT_EQ(bundle_load(context, nullptr, &opts, &bundle),
              M_DRIVER_STATUS_BAD_BUNDLE);
    EXPECT_EQ(bundle, nullptr);
    M_driver_static_bundle staticBundle = kernel->staticBundle();
    EXPECT_EQ(bundle_load(context, &staticBundle, &opts, nullptr),
              M_DRIVER_STATUS_INVALID_ARG);
    EXPECT_EQ(bundle_unload(context, nullptr), M_DRIVER_STATUS_BAD_BUNDLE);
  }
}

TEST_F(DriverPluginBundleTest, FunctionNullArgs) {
  for (M_driver_context_t context : contexts) {
    M_driver_function_t function = nullptr;
    EXPECT_EQ(function_load(context, nullptr, kernel->function.c_str(),
                            kernel->function.size(), &function),
              M_DRIVER_STATUS_BAD_BUNDLE);
    EXPECT_EQ(function, nullptr);
    M_driver_runtime_bundle_t bundle = nullptr;
    ASSERT_SUCCESS(loadBundle(context, &bundle));
    EXPECT_EQ(function_load(context, bundle, nullptr, kernel->function.size(),
                            &function),
              M_DRIVER_STATUS_INVALID_ARG);
    EXPECT_EQ(function, nullptr);
    EXPECT_EQ(loadFunction(context, bundle, nullptr),
              M_DRIVER_STATUS_INVALID_ARG);
    EXPECT_EQ(function_unload(context, nullptr), M_DRIVER_STATUS_BAD_FUNCTION);
    EXPECT_SUCCESS(bundle_unload(context, bundle));
  }
}

// The `queue_execute` argument checks that need a loaded function, so that
// each case passes only one invalid argument.
TEST_F(DriverPluginBundleTest, ExecuteNullArgs) {
  for (M_driver_context_t context : contexts) {
    M_driver_runtime_bundle_t bundle = nullptr;
    ASSERT_SUCCESS(loadBundle(context, &bundle));
    auto unloadBundle = llvm::scope_exit(
        [&] { EXPECT_SUCCESS(bundle_unload(context, bundle)); });
    M_driver_function_t function = nullptr;
    ASSERT_SUCCESS(loadFunction(context, bundle, &function));
    auto unloadFunction = llvm::scope_exit(
        [&] { EXPECT_SUCCESS(function_unload(context, function)); });
    M_driver_queue_t queue = nullptr;
    ASSERT_SUCCESS(queue_create(context, &queue));
    auto destroyQueue = llvm::scope_exit(
        [&] { EXPECT_SUCCESS(queue_destroy(context, queue)); });

    M_driver_queue_execute_config_t config{};
    EXPECT_EQ(queue_execute(nullptr, function, &config, nullptr, nullptr, 0),
              M_DRIVER_STATUS_BAD_QUEUE);
    EXPECT_EQ(queue_execute(queue, function, nullptr, nullptr, nullptr, 0),
              M_DRIVER_STATUS_INVALID_ARG);
  }
}

TEST_F(DriverPluginContextTest, MemoryWrapUnwrapErrors) {
  for (M_driver_context_t context : contexts) {
    // A live allocation gives us a valid address and handle for the argument
    // checks below.
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, 128, &memory));
    auto defer = llvm::scope_exit([&]() { memory_free_sync(context, memory); });

    uint64_t address = 0;
    ASSERT_SUCCESS(
        memory_property(memory, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
    ASSERT_NE(address, 0u);

    M_driver_memory_t wrapped = nullptr;
    EXPECT_EQ(memory_wrap(nullptr, address, 128, /*owning=*/false, &wrapped),
              M_DRIVER_STATUS_BAD_CONTEXT);
    EXPECT_EQ(memory_wrap(context, address, 128, /*owning=*/false, nullptr),
              M_DRIVER_STATUS_INVALID_ARG);
    // A zero address has no valid region to wrap.
    EXPECT_EQ(
        memory_wrap(context, /*address=*/0, 128, /*owning=*/false, &wrapped),
        M_DRIVER_STATUS_INVALID_ARG);

    uint64_t out = 0;
    EXPECT_EQ(memory_unwrap(nullptr, memory, &out),
              M_DRIVER_STATUS_BAD_CONTEXT);
    EXPECT_EQ(memory_unwrap(context, nullptr, &out),
              M_DRIVER_STATUS_BAD_MEMORY);
    EXPECT_EQ(memory_unwrap(context, memory, nullptr),
              M_DRIVER_STATUS_INVALID_ARG);
  }
}

TEST_F(DriverPluginContextTest, MemoryWrapNonOwningAliasesAllocation) {
  constexpr size_t size = 256;
  std::array<uint8_t, size> content;
  for (size_t i = 0; i < size; i++)
    content[i] = static_cast<uint8_t>(i);

  for (M_driver_context_t context : contexts) {
    M_driver_memory_t orig = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &orig));
    auto defer = llvm::scope_exit([&]() { memory_free_sync(context, orig); });

    uint64_t address = 0;
    ASSERT_SUCCESS(
        memory_property(orig, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));

    M_driver_memory_view origView{orig, /*offset=*/0, size};
    ASSERT_SUCCESS(copy_to_device_sync(context, &origView, content.data()));

    // A non-owning wrapper of the same address must alias the same region.
    M_driver_memory_t wrapped = nullptr;
    ASSERT_SUCCESS(
        memory_wrap(context, address, size, /*owning=*/false, &wrapped));
    ASSERT_NE(wrapped, nullptr);

    uint64_t wrappedAddress = 0;
    ASSERT_SUCCESS(memory_property(wrapped, M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                                   &wrappedAddress));
    EXPECT_EQ(wrappedAddress, address);

    std::array<uint8_t, size> viaWrapped;
    viaWrapped.fill(0);
    M_driver_memory_view wrappedView{wrapped, /*offset=*/0, size};
    ASSERT_SUCCESS(
        copy_from_device_sync(context, viaWrapped.data(), &wrappedView));
    EXPECT_EQ(content, viaWrapped);

    // Freeing the non-owning wrapper releases only the handle, not the region.
    ASSERT_SUCCESS(memory_free_sync(context, wrapped));

    // The original allocation is therefore still alive and readable.
    std::array<uint8_t, size> viaOrig;
    viaOrig.fill(0);
    ASSERT_SUCCESS(copy_from_device_sync(context, viaOrig.data(), &origView));
    EXPECT_EQ(content, viaOrig);
  }
}

TEST_F(DriverPluginContextTest, MemoryUnwrapReleasesOwnershipRoundTrip) {
  constexpr size_t size = 256;
  std::array<uint8_t, size> content;
  for (size_t i = 0; i < size; i++)
    content[i] = static_cast<uint8_t>((i * 3 + 1) & 0xFF);

  for (M_driver_context_t context : contexts) {
    M_driver_memory_t orig = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &orig));

    uint64_t address = 0;
    ASSERT_SUCCESS(
        memory_property(orig, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));

    M_driver_memory_view origView{orig, /*offset=*/0, size};
    ASSERT_SUCCESS(copy_to_device_sync(context, &origView, content.data()));

    // Release ownership: unwrap returns the region's address and leaves `orig`
    // non-owning, so freeing `orig` will no longer free the region.
    uint64_t unwrapped = 0;
    ASSERT_SUCCESS(memory_unwrap(context, orig, &unwrapped));
    EXPECT_EQ(unwrapped, address);

    // Re-adopt the released address as an owning handle. This round-trip is the
    // documented owning-wrap use: the address came from this plugin's own
    // allocator, so freeing the handle frees the region through the device
    // path.
    M_driver_memory_t rewrapped = nullptr;
    ASSERT_SUCCESS(
        memory_wrap(context, unwrapped, size, /*owning=*/true, &rewrapped));
    ASSERT_NE(rewrapped, nullptr);

    // Data survives the ownership hand-off.
    std::array<uint8_t, size> result;
    result.fill(0);
    M_driver_memory_view rewrappedView{rewrapped, /*offset=*/0, size};
    ASSERT_SUCCESS(
        copy_from_device_sync(context, result.data(), &rewrappedView));
    EXPECT_EQ(content, result);

    // Freeing the now non-owning original releases only bookkeeping; the region
    // stays alive under the re-wrapped owning handle.
    ASSERT_SUCCESS(memory_free_sync(context, orig));
    result.fill(0);
    ASSERT_SUCCESS(
        copy_from_device_sync(context, result.data(), &rewrappedView));
    EXPECT_EQ(content, result);

    // The owning handle frees the region.
    ASSERT_SUCCESS(memory_free_sync(context, rewrapped));
  }
}

TEST_F(DriverPluginContextTest, MemoryUnwrapIsIdempotent) {
  constexpr size_t size = 128;
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t orig = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &orig));

    uint64_t address = 0;
    ASSERT_SUCCESS(
        memory_property(orig, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));

    uint64_t first = 0;
    ASSERT_SUCCESS(memory_unwrap(context, orig, &first));
    EXPECT_EQ(first, address);

    // Unwrapping an already non-owning handle just returns the address again;
    // the handle stays valid.
    uint64_t second = 0;
    ASSERT_SUCCESS(memory_unwrap(context, orig, &second));
    EXPECT_EQ(second, address);

    // `orig` is non-owning after unwrap, so it can no longer free the region.
    // Reclaim ownership through a fresh owning wrap so the region is freed
    // exactly once.
    M_driver_memory_t owner = nullptr;
    ASSERT_SUCCESS(
        memory_wrap(context, address, size, /*owning=*/true, &owner));
    ASSERT_SUCCESS(memory_free_sync(context, orig));  // bookkeeping only
    ASSERT_SUCCESS(memory_free_sync(context, owner)); // frees the region
  }
}

namespace {
// Peer access is an optional extension, outside the fixture's core symbols.
struct PeerAccessSymbols {
  M_driver_device_can_access_peer_func_ptr_t device_can_access_peer;
  M_driver_context_enable_peer_access_func_ptr_t context_enable_peer_access;
};

PeerAccessSymbols lookupPeerAccess(void *soHandle) {
  return {(M_driver_device_can_access_peer_func_ptr_t)dlsym(
              soHandle, "M_driver_device_can_access_peer"),
          (M_driver_context_enable_peer_access_func_ptr_t)dlsym(
              soHandle, "M_driver_context_enable_peer_access")};
}
} // namespace

TEST_F(DriverPluginContextTest, PeerAccessCapabilityIsSymmetricAndSelfFalse) {
  auto [device_can_access_peer, context_enable_peer_access] =
      lookupPeerAccess(soHandle);
  if (device_can_access_peer == nullptr)
    GTEST_SKIP() << "plugin does not export peer access";
  if (devices.size() < 2)
    GTEST_SKIP() << "peer access requires at least two devices";

  bool selfAccess = true;
  ASSERT_SUCCESS(device_can_access_peer(devices[0], devices[0], &selfAccess));
  EXPECT_FALSE(selfAccess);

  bool zeroToOne = false, oneToZero = true;
  ASSERT_SUCCESS(device_can_access_peer(devices[0], devices[1], &zeroToOne));
  ASSERT_SUCCESS(device_can_access_peer(devices[1], devices[0], &oneToZero));
  EXPECT_EQ(zeroToOne, oneToZero);
}

TEST_F(DriverPluginContextTest, PeerAccessEnableIsIdempotent) {
  auto [device_can_access_peer, context_enable_peer_access] =
      lookupPeerAccess(soHandle);
  if (context_enable_peer_access == nullptr)
    GTEST_SKIP() << "plugin does not export peer access";
  if (contexts.size() < 2)
    GTEST_SKIP() << "peer access requires at least two devices";
  bool canAccess = false;
  ASSERT_SUCCESS(device_can_access_peer(devices[0], devices[1], &canAccess));
  if (!canAccess)
    GTEST_SKIP() << "hardware pair does not support peer access";

  EXPECT_SUCCESS(context_enable_peer_access(contexts[0], contexts[1]));
  EXPECT_SUCCESS(context_enable_peer_access(contexts[0], contexts[1]));
  EXPECT_SUCCESS(context_enable_peer_access(contexts[1], contexts[0]));
}

TEST_F(DriverPluginContextTest, PeerAccessSelfPairRejected) {
  auto [device_can_access_peer, context_enable_peer_access] =
      lookupPeerAccess(soHandle);
  if (context_enable_peer_access == nullptr)
    GTEST_SKIP() << "plugin does not export peer access";
  EXPECT_NE(context_enable_peer_access(contexts[0], contexts[0]),
            M_DRIVER_STATUS_SUCCESS);
}

TEST_F(DriverPluginContextTest, PeerAccessNullArgs) {
  auto [device_can_access_peer, context_enable_peer_access] =
      lookupPeerAccess(soHandle);
  if (device_can_access_peer == nullptr)
    GTEST_SKIP() << "plugin does not export peer access";
  bool unused = false;
  EXPECT_EQ(device_can_access_peer(nullptr, devices[0], &unused),
            M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(device_can_access_peer(devices[0], devices[0], nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(context_enable_peer_access(nullptr, contexts[0]),
            M_DRIVER_STATUS_BAD_CONTEXT);
}

TEST_F(DriverPluginDeviceTest, PeerPropertyArgumentChecks) {
  if (!peer_access_group.present())
    GTEST_SKIP() << "plugin does not export peer access";
  int64_t value = -1;
  EXPECT_EQ(device_peer_property(nullptr, devices[0],
                                 M_DRIVER_PEER_PROPERTY_ACCESS, &value),
            M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(device_peer_property(devices[0], nullptr,
                                 M_DRIVER_PEER_PROPERTY_ACCESS, &value),
            M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(device_peer_property(devices[0], devices[0], nullptr, &value),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(device_peer_property(devices[0], devices[0],
                                 M_DRIVER_PEER_PROPERTY_ACCESS, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  for (const char *name :
       {M_DRIVER_PEER_PROPERTY_ACCESS, M_DRIVER_PEER_PROPERTY_NATIVE_ATOMICS})
    EXPECT_EQ(device_peer_property(devices[0], devices[0], name, &value),
              M_DRIVER_STATUS_INVALID_ARG)
        << name;
  EXPECT_EQ(value, -1);

  if (devices.size() < 2)
    return;
  EXPECT_EQ(
      device_peer_property(devices[0], devices[1], "no_such_property", &value),
      M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
  EXPECT_EQ(value, -1);
}

TEST_F(DriverPluginDeviceTest, PeerPropertyReportsEachPair) {
  if (!peer_access_group.present())
    GTEST_SKIP() << "plugin does not export peer access";
  if (devices.size() < 2)
    GTEST_SKIP() << "peer properties require at least two devices";

  for (auto [from, to] : {std::pair{0, 1}, std::pair{1, 0}}) {
    int64_t access = -1, atomics = -1;
    ASSERT_SUCCESS(device_peer_property(
        devices[from], devices[to], M_DRIVER_PEER_PROPERTY_ACCESS, &access));
    ASSERT_SUCCESS(device_peer_property(devices[from], devices[to],
                                        M_DRIVER_PEER_PROPERTY_NATIVE_ATOMICS,
                                        &atomics));
    std::cout << "peer " << from << "->" << to << ": access=" << access
              << " native_atomics=" << atomics << "\n";
    EXPECT_TRUE(access == 0 || access == 1) << access;
    EXPECT_TRUE(atomics == 0 || atomics == 1) << atomics;

    // Every plugin's `can_access_peer` needs at least load/store access.
    bool canAccess = false;
    ASSERT_SUCCESS(
        device_can_access_peer(devices[from], devices[to], &canAccess));
    if (canAccess)
      EXPECT_EQ(access, 1);
  }
}

namespace {
struct HostRegisterSymbols {
  M_driver_memory_host_register_func_ptr_t host_register;
  M_driver_memory_host_unregister_func_ptr_t host_unregister;
};

HostRegisterSymbols lookupHostRegister(void *soHandle) {
  return {(M_driver_memory_host_register_func_ptr_t)dlsym(
              soHandle, "M_driver_memory_host_register"),
          (M_driver_memory_host_unregister_func_ptr_t)dlsym(
              soHandle, "M_driver_memory_host_unregister")};
}

constexpr size_t kHostRegisterBytes = 1 << 16;

struct AlignedHostRange {
  AlignedHostRange() {
    if (posix_memalign(&data, kHostRegisterBytes, kHostRegisterBytes) != 0)
      data = nullptr;
  }
  ~AlignedHostRange() { free(data); }
  uint8_t *bytes() const { return static_cast<uint8_t *>(data); }
  void *data = nullptr;
};
} // namespace

TEST_F(DriverPluginContextTest, BytesToAllocationEndRefusesRegisteredHost) {
  if (!allocation_range_group.present())
    GTEST_SKIP() << "plugin does not export the allocation_range group";
  auto [host_register, host_unregister] = lookupHostRegister(soHandle);
  if (host_register == nullptr)
    GTEST_SKIP() << "plugin does not export host registration";
  M_driver_context_t context = contexts[0];
  AlignedHostRange range;
  ASSERT_NE(range.data, nullptr);
  M_driver_memory_t registered = nullptr;
  ASSERT_SUCCESS(
      host_register(context, range.data, kHostRegisterBytes, 0, &registered));
  auto cleanup =
      llvm::scope_exit([&] { host_unregister(context, registered); });
  uint64_t bytes = 0;
  EXPECT_EQ(memory_bytes_to_allocation_end(context, registered, 0, &bytes),
            M_DRIVER_STATUS_INVALID_ARG);
}

TEST_F(DriverPluginContextTest, HostRegisterRefusesOverlap) {
  auto [host_register, host_unregister] = lookupHostRegister(soHandle);
  if (host_register == nullptr)
    GTEST_SKIP() << "plugin does not export host registration";
  ASSERT_NE(host_unregister, nullptr)
      << "a plugin exports every host registration symbol or none";

  constexpr size_t kHalf = kHostRegisterBytes / 2;
  for (M_driver_context_t context : contexts) {
    AlignedHostRange range;
    ASSERT_NE(range.data, nullptr);
    M_driver_memory_t registered = nullptr;
    ASSERT_SUCCESS(
        host_register(context, range.data, kHostRegisterBytes, 0, &registered));
    M_driver_memory_t refused = nullptr;
    EXPECT_NE(
        host_register(context, range.data, kHostRegisterBytes, 0, &refused),
        M_DRIVER_STATUS_SUCCESS);
    EXPECT_NE(host_register(context, range.bytes() + kHalf, kHalf, 0, &refused),
              M_DRIVER_STATUS_SUCCESS);
    ASSERT_SUCCESS(host_unregister(context, registered));
    ASSERT_SUCCESS(
        host_register(context, range.data, kHostRegisterBytes, 0, &registered));
    ASSERT_SUCCESS(host_unregister(context, registered));
  }
}

TEST_F(DriverPluginContextTest, HostRegisterCopyRoundTrip) {
  auto [host_register, host_unregister] = lookupHostRegister(soHandle);
  if (host_register == nullptr)
    GTEST_SKIP() << "plugin does not export host registration";

  for (M_driver_context_t context : contexts) {
    AlignedHostRange range;
    ASSERT_NE(range.data, nullptr);
    for (size_t i = 0; i < kHostRegisterBytes; i++)
      range.bytes()[i] = static_cast<uint8_t>(i * 7);
    std::vector<uint8_t> expected(range.bytes(),
                                  range.bytes() + kHostRegisterBytes);

    M_driver_memory_t registered = nullptr;
    ASSERT_SUCCESS(
        host_register(context, range.data, kHostRegisterBytes, 0, &registered));
    M_driver_queue_t queue = nullptr;
    ASSERT_SUCCESS(queue_create(context, &queue));
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, kHostRegisterBytes, &memory));

    M_driver_memory_view view{memory, /*offset=*/0, kHostRegisterBytes};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &view, range.data));
    ASSERT_SUCCESS(queue_synchronize(queue));
    std::memset(range.data, 0, kHostRegisterBytes);
    ASSERT_SUCCESS(queue_copy_from_device(queue, range.data, &view));
    ASSERT_SUCCESS(queue_synchronize(queue));
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), range.bytes()));

    ASSERT_SUCCESS(memory_free_sync(context, memory));
    ASSERT_SUCCESS(queue_destroy(context, queue));
    EXPECT_EQ(memory_free_sync(context, registered),
              M_DRIVER_STATUS_BAD_MEMORY);
    ASSERT_SUCCESS(host_unregister(context, registered));
  }
}

TEST_F(DriverPluginContextTest, HostRegisterRejectsBadArgs) {
  auto [host_register, host_unregister] = lookupHostRegister(soHandle);
  if (host_register == nullptr)
    GTEST_SKIP() << "plugin does not export host registration";
  AlignedHostRange range;
  ASSERT_NE(range.data, nullptr);
  M_driver_memory_t registered = nullptr;
  EXPECT_EQ(
      host_register(nullptr, range.data, kHostRegisterBytes, 0, &registered),
      M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(
      host_register(contexts[0], nullptr, kHostRegisterBytes, 0, &registered),
      M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(host_register(contexts[0], range.data, 0, 0, &registered),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(
      host_register(contexts[0], range.data, kHostRegisterBytes, 0, nullptr),
      M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(host_unregister(contexts[0], nullptr), M_DRIVER_STATUS_BAD_MEMORY);
}

TEST_F(DriverPluginContextTest, HostRegisterRejectsUnreportedFlags) {
  if (!host_register_group.present())
    GTEST_SKIP() << "plugin does not export host registration";
  uint32_t supported = ~0u;
  EXPECT_EQ(memory_host_register_flags(nullptr, &supported),
            M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(memory_host_register_flags(devices[0], nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  ASSERT_SUCCESS(memory_host_register_flags(devices[0], &supported));
  AlignedHostRange range;
  ASSERT_NE(range.data, nullptr);
  M_driver_memory_t registered = nullptr;
  EXPECT_EQ(memory_host_register(contexts[0], range.data, kHostRegisterBytes,
                                 ~supported, &registered),
            M_DRIVER_STATUS_UNSUPPORTED);
}

namespace {
// Optional, so loaded apart from the fixture's core symbols.
struct FlagApi {
  M_driver_flag_create_func_ptr_t create;
  M_driver_flag_destroy_func_ptr_t destroy;
  M_driver_flag_signal_func_ptr_t signal;
  M_driver_flag_load_func_ptr_t load;
  M_driver_flag_conditions_func_ptr_t conditions;
  M_driver_queue_wait_flag_func_ptr_t wait;
  M_driver_queue_signal_flag_func_ptr_t queueSignal;
  M_driver_flag_reset_func_ptr_t reset;
  M_driver_flag_device_address_func_ptr_t device_address;

  bool hasCore() const {
    return create && destroy && signal && load && conditions && wait &&
           queueSignal;
  }
  bool hasAnyCore() const {
    return create || destroy || signal || load || conditions || wait ||
           queueSignal;
  }
  bool hasReset() const { return reset != nullptr; }
  bool hasAddress() const { return device_address != nullptr; }
};

FlagApi loadFlagApi(void *soHandle) {
  return {
      (M_driver_flag_create_func_ptr_t)dlsym(soHandle, "M_driver_flag_create"),
      (M_driver_flag_destroy_func_ptr_t)dlsym(soHandle,
                                              "M_driver_flag_destroy"),
      (M_driver_flag_signal_func_ptr_t)dlsym(soHandle, "M_driver_flag_signal"),
      (M_driver_flag_load_func_ptr_t)dlsym(soHandle, "M_driver_flag_load"),
      (M_driver_flag_conditions_func_ptr_t)dlsym(soHandle,
                                                 "M_driver_flag_conditions"),
      (M_driver_queue_wait_flag_func_ptr_t)dlsym(soHandle,
                                                 "M_driver_queue_wait_flag"),
      (M_driver_queue_signal_flag_func_ptr_t)dlsym(
          soHandle, "M_driver_queue_signal_flag"),
      (M_driver_flag_reset_func_ptr_t)dlsym(soHandle, "M_driver_flag_reset"),
      (M_driver_flag_device_address_func_ptr_t)dlsym(
          soHandle, "M_driver_flag_device_address")};
}
} // namespace

TEST_F(DriverPluginTest, CompletionFlagExports) {
  FlagApi flags = loadFlagApi(soHandle);
  EXPECT_EQ(flags.hasCore(), flags.hasAnyCore());
  if (flags.hasReset() || flags.hasAddress())
    EXPECT_TRUE(flags.hasCore());
}

struct DriverPluginFlagTest : DriverPluginQueueTest {
  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    flags = loadFlagApi(soHandle);
    if (!flags.hasCore())
      GTEST_SKIP() << "plugin does not export completion flags";
  }

  // Queues a GEQ wait on `flag` for `value` and expects work behind it to run
  // only once `flag` is signaled to `value`. CPU-visible events stand in for
  // the work: `reached` before the wait and `gated` after it. Once `reached`
  // completes the queue has run up to the wait, so `gated` completing before
  // the signal means the wait did not hold.
  void expectWaitGatesUntilSignal(M_driver_flag_t flag, uint64_t value) {
    M_driver_event_t reached = nullptr, gated = nullptr;
    ASSERT_SUCCESS(
        event_create(contexts[0], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &reached));
    ASSERT_SUCCESS(
        event_create(contexts[0], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &gated));
    auto destroyEvents = llvm::scope_exit([&] {
      EXPECT_SUCCESS(event_destroy(contexts[0], gated));
      EXPECT_SUCCESS(event_destroy(contexts[0], reached));
    });
    ASSERT_SUCCESS(queue_record_event(queues[0], reached));
    ASSERT_SUCCESS(
        flags.wait(queues[0], flag, value, M_DRIVER_FLAG_CONDITION_GEQ));
    // Unblock the queue on an early ASSERT so the test fails instead of hangs.
    auto release = llvm::scope_exit([&] { (void)flags.signal(flag, value); });
    ASSERT_SUCCESS(queue_record_event(queues[0], gated));
    ASSERT_TRUE(completesWithin(contexts[0], reached))
        << "the queue did not reach the wait";
    EXPECT_TRUE(stillPendingAfter(contexts[0], gated));
    ASSERT_SUCCESS(flags.signal(flag, value));
    ASSERT_TRUE(completesWithin(contexts[0], gated))
        << "the signal did not release the wait";
    ASSERT_SUCCESS(queue_synchronize(queues[0]));
  }

  // Whether `flag` reaches at least `value` within `timeout`. Polls so that a
  // signal that never lands fails the case instead of hanging the suite.
  bool loadReachesWithin(
      M_driver_flag_t flag, uint64_t value,
      std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
    auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
      uint64_t current = 0;
      if (M_driver_status_t loadStatus = flags.load(flag, &current)) {
        EXPECT_SUCCESS(loadStatus);
        return false;
      }
      if (current >= value)
        return true;
      if (std::chrono::steady_clock::now() >= deadline)
        return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  // Holds `signaler`, a queue of `signalerContext`, at a host-signaled gate,
  // queues a signal of `timeline` to 1 behind it, and expects `waiter`, a
  // queue of `waiterContext`, to run work behind its wait on `timeline` only
  // once the gate opens. `contexts[0]` owns `timeline`.
  void expectQueueSignalReleasesQueueWait(M_driver_context_t signalerContext,
                                          M_driver_queue_t signaler,
                                          M_driver_context_t waiterContext,
                                          M_driver_queue_t waiter) {
    M_driver_flag_t gate = nullptr, timeline = nullptr;
    ASSERT_SUCCESS(flags.create(signalerContext, &gate));
    ASSERT_SUCCESS(flags.create(contexts[0], &timeline));
    auto destroyFlags = llvm::scope_exit([&] {
      EXPECT_SUCCESS(flags.destroy(contexts[0], timeline));
      EXPECT_SUCCESS(flags.destroy(signalerContext, gate));
    });
    M_driver_event_t reached = nullptr, gated = nullptr;
    ASSERT_SUCCESS(
        event_create(waiterContext, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &reached));
    ASSERT_SUCCESS(
        event_create(waiterContext, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &gated));
    auto destroyEvents = llvm::scope_exit([&] {
      EXPECT_SUCCESS(event_destroy(waiterContext, gated));
      EXPECT_SUCCESS(event_destroy(waiterContext, reached));
    });

    ASSERT_SUCCESS(flags.wait(signaler, gate, 1, M_DRIVER_FLAG_CONDITION_GEQ));
    // On an early ASSERT, open the gate and drain the signal before the flags
    // go, so the test fails instead of hangs.
    auto release = llvm::scope_exit([&] {
      (void)flags.signal(gate, 1);
      (void)queue_synchronize(signaler);
    });
    M_driver_status_t signalStatus = flags.queueSignal(signaler, timeline, 1);
    if (signalStatus == M_DRIVER_STATUS_UNSUPPORTED &&
        signalerContext != contexts[0])
      GTEST_SKIP() << "plugin does not support signals from another context";
    ASSERT_SUCCESS(signalStatus);

    ASSERT_SUCCESS(queue_record_event(waiter, reached));
    M_driver_status_t waitStatus =
        flags.wait(waiter, timeline, 1, M_DRIVER_FLAG_CONDITION_GEQ);
    if (waitStatus == M_DRIVER_STATUS_UNSUPPORTED &&
        waiterContext != contexts[0])
      GTEST_SKIP() << "plugin does not support waits from another context";
    ASSERT_SUCCESS(waitStatus);
    ASSERT_SUCCESS(queue_record_event(waiter, gated));

    ASSERT_TRUE(completesWithin(waiterContext, reached))
        << "the waiting queue did not reach the wait";
    EXPECT_TRUE(stillPendingAfter(waiterContext, gated));
    uint64_t value = 1;
    ASSERT_SUCCESS(flags.load(timeline, &value));
    EXPECT_EQ(value, 0u) << "the queue signaled before its earlier work";

    ASSERT_SUCCESS(flags.signal(gate, 1));
    ASSERT_TRUE(completesWithin(waiterContext, gated))
        << "the queue signal did not release the other queue's wait";
    ASSERT_SUCCESS(queue_synchronize(waiter));
    ASSERT_SUCCESS(queue_synchronize(signaler));
  }

  // A queue of another context: on the second device when there is one, and
  // otherwise on a second context of the first device. When `ownsContext` is
  // set, the caller destroys the queue and the context.
  void otherContextQueue(M_driver_context_t *other, M_driver_queue_t *queue,
                         bool *ownsContext) {
    *ownsContext = contexts.size() < 2;
    if (!*ownsContext) {
      *other = contexts[1];
      *queue = queues[1];
      return;
    }
    ASSERT_SUCCESS(context_create(devices[0], other));
    M_driver_status_t queueStatus = queue_create(*other, queue);
    if (queueStatus != M_DRIVER_STATUS_SUCCESS) {
      EXPECT_SUCCESS(context_destroy(*other));
      *other = nullptr;
      ASSERT_SUCCESS(queueStatus);
    }
  }

  FlagApi flags;
};

TEST_F(DriverPluginFlagTest, FlagSignalLoadRoundTrip) {
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  ASSERT_NE(flag, nullptr);
  uint64_t value = 1;
  ASSERT_SUCCESS(flags.load(flag, &value));
  EXPECT_EQ(value, 0u);
  ASSERT_SUCCESS(flags.signal(flag, 5));
  ASSERT_SUCCESS(flags.load(flag, &value));
  EXPECT_EQ(value, 5u);
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

TEST_F(DriverPluginFlagTest, FlagWaitPassesWhenSatisfied) {
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  ASSERT_SUCCESS(flags.signal(flag, 5));
  ASSERT_SUCCESS(flags.wait(queues[0], flag, 3, M_DRIVER_FLAG_CONDITION_GEQ));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

TEST_F(DriverPluginFlagTest, FlagWaitBlocksUntilSignal) {
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  expectWaitGatesUntilSignal(flag, 7);
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

TEST_F(DriverPluginFlagTest, FlagConditionsReportsNativeSet) {
  uint32_t mask = 0;
  ASSERT_SUCCESS(flags.conditions(devices[0], &mask));
  EXPECT_NE(mask & M_DRIVER_FLAG_CONDITION_GEQ, 0u);
}

TEST_F(DriverPluginFlagTest, FlagWaitRejectsUnsupportedCondition) {
  uint32_t mask = 0;
  ASSERT_SUCCESS(flags.conditions(devices[0], &mask));
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  for (M_driver_flag_condition_t cond :
       {M_DRIVER_FLAG_CONDITION_EQ, M_DRIVER_FLAG_CONDITION_GT,
        M_DRIVER_FLAG_CONDITION_LT, M_DRIVER_FLAG_CONDITION_LEQ}) {
    if (mask & cond)
      continue;
    EXPECT_EQ(flags.wait(queues[0], flag, 1, cond), M_DRIVER_STATUS_UNSUPPORTED)
        << "condition " << cond;
  }
  // 0 and several bits name no single condition.
  for (uint32_t notOne :
       {0u, uint32_t{M_DRIVER_FLAG_CONDITION_GEQ | M_DRIVER_FLAG_CONDITION_EQ}})
    EXPECT_EQ(flags.wait(queues[0], flag, 1,
                         static_cast<M_driver_flag_condition_t>(notOne)),
              M_DRIVER_STATUS_INVALID_ARG)
        << "condition " << notOne;
  // A rejected wait enqueues nothing, so the queue still drains.
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

TEST_F(DriverPluginFlagTest, FlagWaitEq) {
  uint32_t mask = 0;
  ASSERT_SUCCESS(flags.conditions(devices[0], &mask));
  if (!(mask & M_DRIVER_FLAG_CONDITION_EQ))
    GTEST_SKIP() << "plugin does not support EQ waits";
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  ASSERT_SUCCESS(flags.signal(flag, 4));
  ASSERT_SUCCESS(flags.wait(queues[0], flag, 4, M_DRIVER_FLAG_CONDITION_EQ));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

TEST_F(DriverPluginFlagTest, FlagResetRestartsValues) {
  if (!flags.hasReset())
    GTEST_SKIP() << "plugin does not export flag reset";
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  ASSERT_SUCCESS(flags.signal(flag, 9));
  ASSERT_SUCCESS(flags.reset(flag));
  uint64_t value = 1;
  ASSERT_SUCCESS(flags.load(flag, &value));
  EXPECT_EQ(value, 0u);

  // A wait queued after the reset gates on the new values, which may start
  // below the old ones.
  expectWaitGatesUntilSignal(flag, 5);
  ASSERT_SUCCESS(flags.load(flag, &value));
  EXPECT_EQ(value, 5u);
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

TEST_F(DriverPluginFlagTest, FlagDeviceAddress) {
  if (!flags.hasAddress())
    GTEST_SKIP() << "plugin does not export flag device addresses";
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  uint64_t first = 0, second = 0;
  ASSERT_SUCCESS(flags.device_address(flag, &first));
  EXPECT_NE(first, 0u);
  if (flags.hasReset())
    ASSERT_SUCCESS(flags.reset(flag));
  ASSERT_SUCCESS(flags.device_address(flag, &second));
  EXPECT_EQ(first, second);
  EXPECT_EQ(flags.device_address(flag, nullptr), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.device_address(nullptr, &first), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

TEST_F(DriverPluginFlagTest, FlagCreateDestroyLoop) {
  for (int i = 0; i < 100; ++i) {
    M_driver_flag_t flag = nullptr;
    ASSERT_SUCCESS(flags.create(contexts[0], &flag));
    // Wait before signaling so the wait is really queued, not skipped as
    // already satisfied.
    ASSERT_SUCCESS(flags.wait(queues[0], flag, 1, M_DRIVER_FLAG_CONDITION_GEQ));
    ASSERT_SUCCESS(flags.signal(flag, 1));
    ASSERT_SUCCESS(queue_synchronize(queues[0]));
    ASSERT_SUCCESS(flags.destroy(contexts[0], flag));
  }
}

TEST_F(DriverPluginFlagTest, SetMemoryAndFillDoNotBlockOnPendingWait) {
  constexpr size_t size = 64;
  M_driver_memory_t a = nullptr, b = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], size, &a));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], size, &b));
  auto freeMemory = llvm::scope_exit([&]() {
    memory_free_sync(contexts[0], a);
    memory_free_sync(contexts[0], b);
  });
  M_driver_memory_view aView{a, 0, size}, bView{b, 0, size};
  // Keeps a first-use kernel compile out of the timed window.
  ASSERT_SUCCESS(queue_fill(queues[0], &bView, 0x01020304, 4));

  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));
  ASSERT_SUCCESS(flags.wait(queues[0], flag, 1, M_DRIVER_FLAG_CONDITION_GEQ));

  // Off-thread so a host-blocking fill fails the test instead of hanging it.
  auto enqueued = std::async(std::launch::async, [&]() {
    return std::array<M_driver_status_t, 2>{
        queue_set_memory(queues[0], &aView, uint8_t(0xAB)),
        queue_fill(queues[0], &bView, 0x11223344, 4)};
  });
  // Below Metal's ~5 s command buffer timeout, which unblocks a host wait.
  bool returnedBeforeSignal =
      enqueued.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
  // Signal before get() so a blocked enqueue can finish.
  M_driver_status_t signalStatus = flags.signal(flag, 1);
  std::array<M_driver_status_t, 2> statuses = enqueued.get();
  ASSERT_SUCCESS(signalStatus);
  ASSERT_TRUE(returnedBeforeSignal)
      << "set_memory/fill waited on the host for the flag";
  for (M_driver_status_t enqueueStatus : statuses)
    ASSERT_SUCCESS(enqueueStatus);

  std::array<uint8_t, size> aResult;
  std::array<uint32_t, size / 4> bResult;
  ASSERT_SUCCESS(queue_copy_from_device(queues[0], aResult.data(), &aView));
  ASSERT_SUCCESS(queue_copy_from_device(queues[0], bResult.data(), &bView));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  for (uint8_t v : aResult)
    ASSERT_EQ(v, 0xAB);
  for (uint32_t v : bResult)
    ASSERT_EQ(v, 0x11223344u);
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

// A queue signal waits for the work enqueued before it: here a wait on a
// host-signaled gate.
TEST_F(DriverPluginFlagTest, QueueSignalWaitsForEarlierWork) {
  M_driver_flag_t gate = nullptr, timeline = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &gate));
  ASSERT_SUCCESS(flags.create(contexts[0], &timeline));
  M_driver_event_t reached = nullptr;
  ASSERT_SUCCESS(
      event_create(contexts[0], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &reached));
  auto cleanup = llvm::scope_exit([&] {
    EXPECT_SUCCESS(event_destroy(contexts[0], reached));
    EXPECT_SUCCESS(flags.destroy(contexts[0], timeline));
    EXPECT_SUCCESS(flags.destroy(contexts[0], gate));
  });

  ASSERT_SUCCESS(queue_record_event(queues[0], reached));
  ASSERT_SUCCESS(flags.wait(queues[0], gate, 1, M_DRIVER_FLAG_CONDITION_GEQ));
  auto release = llvm::scope_exit([&] {
    (void)flags.signal(gate, 1);
    (void)queue_synchronize(queues[0]);
  });
  ASSERT_SUCCESS(flags.queueSignal(queues[0], timeline, 1));
  ASSERT_TRUE(completesWithin(contexts[0], reached))
      << "the queue did not reach the wait";
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  uint64_t value = 1;
  ASSERT_SUCCESS(flags.load(timeline, &value));
  EXPECT_EQ(value, 0u) << "the queue signaled before its earlier work";

  ASSERT_SUCCESS(flags.signal(gate, 1));
  EXPECT_TRUE(loadReachesWithin(timeline, 1))
      << "the queue signal did not land";
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  ASSERT_SUCCESS(flags.load(timeline, &value));
  EXPECT_EQ(value, 1u);
}

// One flag per queue works as a timeline: each signal raises it.
TEST_F(DriverPluginFlagTest, QueueSignalAdvancesTimeline) {
  M_driver_flag_t timeline = nullptr;
  ASSERT_SUCCESS(flags.create(contexts[0], &timeline));
  for (uint64_t step = 1; step <= 3; ++step)
    ASSERT_SUCCESS(flags.queueSignal(queues[0], timeline, step));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  uint64_t value = 0;
  ASSERT_SUCCESS(flags.load(timeline, &value));
  EXPECT_EQ(value, 3u);
  // A satisfied wait passes on a flag that a queue signaled.
  ASSERT_SUCCESS(
      flags.wait(queues[0], timeline, 3, M_DRIVER_FLAG_CONDITION_GEQ));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_SUCCESS(flags.destroy(contexts[0], timeline));
}

TEST_F(DriverPluginFlagTest, QueueSignalReleasesWaitInSameContext) {
  if (maxQueuesPerContext(devices[0]) < 2)
    GTEST_SKIP() << "plugin allows one queue per context";
  M_driver_queue_t waiter = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[0], &waiter));
  auto destroyQueue = llvm::scope_exit(
      [&] { EXPECT_SUCCESS(queue_destroy(contexts[0], waiter)); });
  expectQueueSignalReleasesQueueWait(contexts[0], queues[0], contexts[0],
                                     waiter);
}

// The flag's own context signals and another context waits.
TEST_F(DriverPluginFlagTest, QueueSignalReleasesWaitInOtherContext) {
  M_driver_context_t other = nullptr;
  M_driver_queue_t waiter = nullptr;
  bool ownsContext = false;
  ASSERT_NO_FATAL_FAILURE(otherContextQueue(&other, &waiter, &ownsContext));
  auto cleanup = llvm::scope_exit([&] {
    if (!ownsContext)
      return;
    EXPECT_SUCCESS(queue_destroy(other, waiter));
    EXPECT_SUCCESS(context_destroy(other));
  });
  expectQueueSignalReleasesQueueWait(contexts[0], queues[0], other, waiter);
}

// Another context signals the flag and the flag's own context waits.
TEST_F(DriverPluginFlagTest, QueueSignalFromOtherContextReleasesWait) {
  M_driver_context_t other = nullptr;
  M_driver_queue_t signaler = nullptr;
  bool ownsContext = false;
  ASSERT_NO_FATAL_FAILURE(otherContextQueue(&other, &signaler, &ownsContext));
  auto cleanup = llvm::scope_exit([&] {
    if (!ownsContext)
      return;
    EXPECT_SUCCESS(queue_destroy(other, signaler));
    EXPECT_SUCCESS(context_destroy(other));
  });
  expectQueueSignalReleasesQueueWait(other, signaler, contexts[0], queues[0]);
}

TEST_F(DriverPluginFlagTest, FlagNullArgs) {
  M_driver_flag_t flag = nullptr;
  EXPECT_EQ(flags.create(contexts[0], nullptr), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.create(nullptr, &flag), M_DRIVER_STATUS_BAD_CONTEXT);
  ASSERT_SUCCESS(flags.create(contexts[0], &flag));

  uint64_t value = 0;
  uint32_t mask = 0;
  EXPECT_EQ(flags.load(flag, nullptr), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.load(nullptr, &value), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.signal(nullptr, 1), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.conditions(devices[0], nullptr), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.conditions(nullptr, &mask), M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(flags.wait(nullptr, flag, 1, M_DRIVER_FLAG_CONDITION_GEQ),
            M_DRIVER_STATUS_BAD_QUEUE);
  EXPECT_EQ(flags.wait(queues[0], nullptr, 1, M_DRIVER_FLAG_CONDITION_GEQ),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.queueSignal(nullptr, flag, 1), M_DRIVER_STATUS_BAD_QUEUE);
  EXPECT_EQ(flags.queueSignal(queues[0], nullptr, 1),
            M_DRIVER_STATUS_INVALID_ARG);
  if (flags.hasReset())
    EXPECT_EQ(flags.reset(nullptr), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(flags.destroy(nullptr, flag), M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(flags.destroy(contexts[0], nullptr), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_SUCCESS(flags.destroy(contexts[0], flag));
}

namespace {
std::string traceCapturePath() {
  const char *dir = std::getenv("TEST_TMPDIR");
  return std::string(dir ? dir : "/tmp") + "/plugin_test.gputrace";
}
} // namespace

TEST_F(DriverPluginContextTest, TraceCaptureNullArgs) {
  if (!trace_capture_group.present())
    GTEST_SKIP() << "plugin does not export trace capture";
  EXPECT_EQ(trace_capture_start(nullptr, traceCapturePath().c_str()),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(trace_capture_start(contexts[0], nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(trace_capture_stop(nullptr), M_DRIVER_STATUS_BAD_CONTEXT);
}

TEST_F(DriverPluginContextTest, TraceCaptureStopWithoutStartFails) {
  if (!trace_capture_group.present())
    GTEST_SKIP() << "plugin does not export trace capture";
  EXPECT_NE(trace_capture_stop(contexts[0]), M_DRIVER_STATUS_SUCCESS);
}

TEST_F(DriverPluginContextTest, TraceCaptureRoundTrip) {
  if (!trace_capture_group.present())
    GTEST_SKIP() << "plugin does not export trace capture";
  std::string path = traceCapturePath();
  M_driver_status_t startStatus =
      trace_capture_start(contexts[0], path.c_str());
  if (startStatus == M_DRIVER_STATUS_UNSUPPORTED)
    GTEST_SKIP() << "the plugin cannot capture in this process";
  ASSERT_SUCCESS(startStatus);
  EXPECT_SUCCESS(trace_capture_stop(contexts[0]));
}

TEST_F(DriverPluginContextTest, DevicePrintNullArgs) {
  if (!device_print_group.present())
    GTEST_SKIP() << "plugin does not export device print";
  bool enabled = false;
  EXPECT_EQ(device_print_set_enabled(nullptr, true),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(device_print_is_enabled(nullptr, &enabled),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(device_print_is_enabled(contexts[0], nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
}

TEST_F(DriverPluginContextTest, DevicePrintToggleRoundTrip) {
  if (!device_print_group.present())
    GTEST_SKIP() << "plugin does not export device print";
  bool initial = false;
  ASSERT_SUCCESS(device_print_is_enabled(contexts[0], &initial));
  auto restore = llvm::scope_exit(
      [&]() { device_print_set_enabled(contexts[0], initial); });
  for (bool want : {!initial, initial}) {
    ASSERT_SUCCESS(device_print_set_enabled(contexts[0], want));
    bool enabled = !want;
    ASSERT_SUCCESS(device_print_is_enabled(contexts[0], &enabled));
    EXPECT_EQ(enabled, want);
  }
}

TEST_F(DriverPluginVmmTest, MapRoundTrip) {
  M_driver_memory_t range = reserve(granularity);
  ASSERT_NE(range, nullptr);
  M_driver_physical_t physical = create();
  ASSERT_NE(physical, nullptr);
  ASSERT_SUCCESS(mapAndGrant(range, 0, physical));

  std::vector<uint8_t> src(granularity);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = static_cast<uint8_t>(i * 7 + 3);
  M_driver_memory_view view{range, 0, granularity};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &view, src.data()));
  std::vector<uint8_t> dst(granularity, 0);
  ASSERT_SUCCESS(queue_copy_from_device(queues[0], dst.data(), &view));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_EQ(src, dst);
}

TEST_F(DriverPluginVmmTest, ChunksShareOneContiguousRange) {
  constexpr uint64_t chunks = 4;
  M_driver_memory_t range = reserve(chunks * granularity);
  ASSERT_NE(range, nullptr);
  for (uint64_t i = 0; i < chunks; ++i) {
    M_driver_physical_t physical = create();
    ASSERT_NE(physical, nullptr);
    ASSERT_SUCCESS(
        memory_map(contexts[0], range, i * granularity, granularity, physical));
    mappings.push_back({range, i * granularity, granularity});
  }
  ASSERT_SUCCESS(
      memory_set_access(contexts[0], range, 0, chunks * granularity));

  const uint64_t size = chunks * granularity;
  std::vector<uint32_t> src(size / sizeof(uint32_t));
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = static_cast<uint32_t>(i);
  M_driver_memory_view all{range, 0, size};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &all, src.data()));
  std::vector<uint32_t> dst(src.size(), 0);
  const size_t perChunk = granularity / sizeof(uint32_t);
  for (uint64_t i = 0; i < chunks; ++i) {
    M_driver_memory_view chunk{range, i * granularity, granularity};
    ASSERT_SUCCESS(
        queue_copy_from_device(queues[0], dst.data() + i * perChunk, &chunk));
  }
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_EQ(src, dst);
}

TEST_F(DriverPluginVmmTest, OneGranuleMapsAtTwoOffsets) {
  M_driver_memory_t range = reserve(2 * granularity);
  ASSERT_NE(range, nullptr);
  M_driver_physical_t physical = create();
  ASSERT_NE(physical, nullptr);
  ASSERT_SUCCESS(mapAndGrant(range, 0, physical));
  ASSERT_SUCCESS(mapAndGrant(range, granularity, physical));

  M_driver_memory_view first{range, 0, granularity};
  ASSERT_SUCCESS(queue_set_memory(queues[0], &first, 0x5A));
  std::vector<uint8_t> dst(granularity, 0);
  M_driver_memory_view second{range, granularity, granularity};
  ASSERT_SUCCESS(queue_copy_from_device(queues[0], dst.data(), &second));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_EQ(dst, std::vector<uint8_t>(granularity, 0x5A));
}

TEST_F(DriverPluginVmmTest, OversizedReserveIsOutOfMemory) {
  // Far past any GPU's virtual address space.
  const uint64_t size = (uint64_t{1} << 62) / granularity * granularity;
  M_driver_memory_t range = nullptr;
  EXPECT_EQ(memory_reserve(contexts[0], size, &range),
            M_DRIVER_STATUS_OUT_OF_MEMORY);
  EXPECT_EQ(range, nullptr);
}

TEST_F(DriverPluginVmmTest, MisalignedOrOutOfRangeSpansAreRejected) {
  M_driver_memory_t range = reserve(2 * granularity);
  ASSERT_NE(range, nullptr);
  M_driver_physical_t physical = create();
  ASSERT_NE(physical, nullptr);
  const uint64_t g = granularity;
  M_driver_memory_t unused = nullptr;
  M_driver_physical_t unusedPhysical = nullptr;

  EXPECT_EQ(memory_reserve(contexts[0], 0, &unused),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_reserve(contexts[0], g + g / 2, &unused),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_physical_create(contexts[0], g / 2, &unusedPhysical),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_map(contexts[0], range, g / 2, g, physical),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_map(contexts[0], range, 0, g / 2, physical),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_map(contexts[0], range, 2 * g, g, physical),
            M_DRIVER_STATUS_INVALID_ARG);
  // Larger than the granule.
  EXPECT_EQ(memory_map(contexts[0], range, 0, 2 * g, physical),
            M_DRIVER_STATUS_INVALID_ARG);
  // offset + size wraps past 2^64.
  EXPECT_EQ(memory_map(contexts[0], range, UINT64_MAX / g * g, g, physical),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_set_access(contexts[0], range, g / 2, g),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_unmap(contexts[0], range, 0, g / 2),
            M_DRIVER_STATUS_INVALID_ARG);
}

// The contract allows either status for a repeated unmap.
TEST_F(DriverPluginVmmTest, RemapFailsAndRepeatedUnmapLeavesRangeUsable) {
  M_driver_memory_t range = reserve(granularity);
  ASSERT_NE(range, nullptr);
  M_driver_physical_t physical = create();
  ASSERT_NE(physical, nullptr);
  ASSERT_SUCCESS(memory_map(contexts[0], range, 0, granularity, physical));
  EXPECT_NE(memory_map(contexts[0], range, 0, granularity, physical),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_SUCCESS(memory_unmap(contexts[0], range, 0, granularity));
  M_driver_status_t again = memory_unmap(contexts[0], range, 0, granularity);
  EXPECT_TRUE(again == M_DRIVER_STATUS_SUCCESS ||
              again == M_DRIVER_STATUS_INVALID_ARG)
      << getStatusMessage(again);

  ASSERT_SUCCESS(mapAndGrant(range, 0, physical));
  M_driver_memory_view view{range, 0, granularity};
  ASSERT_SUCCESS(queue_set_memory(queues[0], &view, 0x3C));
  std::vector<uint8_t> dst(granularity, 0);
  ASSERT_SUCCESS(queue_copy_from_device(queues[0], dst.data(), &view));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_EQ(dst, std::vector<uint8_t>(granularity, 0x3C));
}

TEST_F(DriverPluginVmmTest, OrdinaryAllocationIsNotARange) {
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], granularity, &memory));
  auto cleanup = llvm::scope_exit(
      [&] { EXPECT_SUCCESS(memory_free_sync(contexts[0], memory)); });
  M_driver_physical_t physical = create();
  ASSERT_NE(physical, nullptr);
  EXPECT_EQ(memory_map(contexts[0], memory, 0, granularity, physical),
            M_DRIVER_STATUS_INVALID_ARG);
}

TEST_F(DriverPluginVmmTest, NullArgs) {
  uint64_t value = 0;
  M_driver_memory_t range = nullptr;
  M_driver_physical_t physical = create();
  ASSERT_NE(physical, nullptr);
  EXPECT_EQ(memory_vmm_granularity(nullptr, &value),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(memory_vmm_granularity(contexts[0], nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_reserve(nullptr, granularity, &range),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(memory_reserve(contexts[0], granularity, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_physical_create(contexts[0], granularity, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_physical_release(contexts[0], nullptr),
            M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(memory_map(contexts[0], nullptr, 0, granularity, physical),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(memory_unmap(nullptr, nullptr, 0, granularity),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(memory_set_access(contexts[0], nullptr, 0, granularity),
            M_DRIVER_STATUS_INVALID_ARG);
}

TEST_F(DriverPluginVmmTest, BytesToAllocationEndStopsAtTheMapping) {
  if (!allocation_range_group.present())
    GTEST_SKIP() << "plugin does not export the allocation_range group";
  M_driver_memory_t range = reserve(2 * granularity);
  ASSERT_NE(range, nullptr);
  for (uint64_t offset : {uint64_t{0}, granularity}) {
    M_driver_physical_t physical = create();
    ASSERT_NE(physical, nullptr);
    ASSERT_SUCCESS(mapAndGrant(range, offset, physical));
  }

  uint64_t bytes = 0;
  ASSERT_SUCCESS(memory_bytes_to_allocation_end(contexts[0], range, 0, &bytes));
  EXPECT_EQ(bytes, granularity);
  ASSERT_SUCCESS(memory_bytes_to_allocation_end(contexts[0], range,
                                                granularity + 64, &bytes));
  EXPECT_EQ(bytes, granularity - 64);
  EXPECT_EQ(memory_bytes_to_allocation_end(contexts[0], range, 2 * granularity,
                                           &bytes),
            M_DRIVER_STATUS_INVALID_ARG);
}

TEST_F(DriverPluginDmaBufTest, ExportsAWholeAllocation) {
  constexpr uint64_t size = 2 << 20;
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], size, &memory));
  auto cleanup = llvm::scope_exit(
      [&] { EXPECT_SUCCESS(memory_free_sync(contexts[0], memory)); });
  int fd = -1;
  ASSERT_SUCCESS(exportSpan(memory, 0, size, &fd));
  expectDmaBufAndClose(fd, size);
}

TEST_F(DriverPluginDmaBufTest, ExportsAMappedSpanAcrossGranules) {
  uint64_t granularity = 0;
  M_driver_status_t queried =
      vmm_group.present() ? memory_vmm_granularity(contexts[0], &granularity)
                          : M_DRIVER_STATUS_UNSUPPORTED;
  if (queried == M_DRIVER_STATUS_UNSUPPORTED)
    GTEST_SKIP() << "plugin cannot map memory";
  ASSERT_SUCCESS(queried);
  M_driver_memory_t range = nullptr;
  ASSERT_SUCCESS(memory_reserve(contexts[0], 2 * granularity, &range));
  M_driver_physical_t granules[2] = {};
  auto cleanup = llvm::scope_exit([&] {
    for (uint64_t i = 0; i < 2; ++i) {
      if (granules[i] == nullptr)
        continue;
      EXPECT_SUCCESS(
          memory_unmap(contexts[0], range, i * granularity, granularity));
      EXPECT_SUCCESS(memory_physical_release(contexts[0], granules[i]));
    }
    EXPECT_SUCCESS(memory_free_sync(contexts[0], range));
  });
  for (uint64_t i = 0; i < 2; ++i) {
    ASSERT_SUCCESS(
        memory_physical_create(contexts[0], granularity, &granules[i]));
    ASSERT_SUCCESS(memory_map(contexts[0], range, i * granularity, granularity,
                              granules[i]));
  }
  ASSERT_SUCCESS(memory_set_access(contexts[0], range, 0, 2 * granularity));

  int fd = -1;
  ASSERT_SUCCESS(exportSpan(range, granularity / 2, granularity, &fd));
  expectDmaBufAndClose(fd, granularity);
}

TEST_F(DriverPluginDmaBufTest, RefusesSpansItCannotExport) {
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 2 * page, &memory));
  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(contexts[0], page, &pinned));
  auto cleanup = llvm::scope_exit([&] {
    EXPECT_SUCCESS(memory_free_sync(contexts[0], memory));
    EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
  });
  int fd = 7;
  EXPECT_EQ(exportSpan(memory, 0, 0, &fd), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(fd, -1);
  EXPECT_EQ(exportSpan(memory, 256, page, &fd), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(exportSpan(memory, 0, page + 256, &fd),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(exportSpan(memory, UINT64_MAX / page * page, page, &fd),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(exportSpan(pinned, 0, page, &fd), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(fd, -1);

  auto [host_register, host_unregister] = lookupHostRegister(soHandle);
  if (host_register == nullptr)
    return;
  AlignedHostRange range;
  ASSERT_NE(range.data, nullptr);
  M_driver_memory_t registered = nullptr;
  ASSERT_SUCCESS(host_register(contexts[0], range.data, kHostRegisterBytes, 0,
                               &registered));
  EXPECT_EQ(exportSpan(registered, 0, page, &fd), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(fd, -1);
  EXPECT_SUCCESS(host_unregister(contexts[0], registered));
}

TEST_F(DriverPluginDmaBufTest, NullArgs) {
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], page, &memory));
  auto cleanup = llvm::scope_exit(
      [&] { EXPECT_SUCCESS(memory_free_sync(contexts[0], memory)); });
  M_driver_memory_view span{memory, 0, page};
  M_driver_memory_view noMemory{nullptr, 0, page};
  int fd = -1;
  EXPECT_EQ(memory_export_dmabuf(nullptr, &span, &fd),
            M_DRIVER_STATUS_BAD_CONTEXT);
  EXPECT_EQ(memory_export_dmabuf(contexts[0], nullptr, &fd),
            M_DRIVER_STATUS_BAD_MEMORY);
  EXPECT_EQ(memory_export_dmabuf(contexts[0], &noMemory, &fd),
            M_DRIVER_STATUS_BAD_MEMORY);
  EXPECT_EQ(memory_export_dmabuf(contexts[0], &span, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
}
