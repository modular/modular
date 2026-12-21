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

#include "../lib/HIP/Error.h"
#include "Fixture.h"
#include "HAL/M_driver_bundle.h"
#include "HAL/M_driver_common.h"
#include "HAL/M_driver_memory.h"

#include "llvm/ADT/ScopeExit.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <vector>

// Extend test-cases per-plugin beyond the common ones in PluginTest.cpp

// HIP has no TMA engine and no queue-ordered allocation.
TEST_F(DriverPluginTest, OptionalGroups) {
  EXPECT_FALSE(memory_async_group.present());
  EXPECT_TRUE(occupancy_group.present());
  EXPECT_FALSE(tensor_map_group.present());
  EXPECT_TRUE(current_context_group.present());
  EXPECT_TRUE(host_func_group.present());
  EXPECT_TRUE(queue_priority_group.present());
  EXPECT_TRUE(completion_flag_group.present());
  EXPECT_TRUE(completion_flag_reset_group.present());
  EXPECT_TRUE(completion_flag_address_group.present());
  EXPECT_FALSE(vmm_group.present());
  EXPECT_TRUE(allocation_range_group.present());
  EXPECT_TRUE(dmabuf_export_group.present());
  EXPECT_TRUE(host_register_group.present());
}

TEST_F(DriverPluginDeviceTest, ReportsHostRegisterFlags) {
  for (M_driver_device_t device : devices) {
    uint32_t flags = 0;
    ASSERT_SUCCESS(memory_host_register_flags(device, &flags));
    EXPECT_EQ(flags, uint32_t{M_DRIVER_HOST_REGISTER_FLAG_IO_MEMORY});
  }
}

// Real I/O memory needs a peer device's BAR. Some HIP drivers accept ordinary
// RAM registered as I/O memory and some refuse it; either way the range must
// stay available for a normal registration.
TEST_F(DriverPluginContextTest, HostRegisterIoMemoryReleasesRange) {
  constexpr size_t kBytes = 1 << 16;
  std::vector<uint8_t> storage(2 * kBytes);
  void *page = reinterpret_cast<void *>(
      (reinterpret_cast<uintptr_t>(storage.data()) + kBytes - 1) &
      ~uintptr_t{kBytes - 1});
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t registered = nullptr;
    if (memory_host_register(context, page, kBytes,
                             M_DRIVER_HOST_REGISTER_FLAG_IO_MEMORY,
                             &registered) == M_DRIVER_STATUS_SUCCESS) {
      void *address = nullptr;
      EXPECT_SUCCESS(memory_property(
          registered, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
      EXPECT_NE(address, nullptr);
      ASSERT_SUCCESS(memory_host_unregister(context, registered));
    }
    ASSERT_SUCCESS(memory_host_register(context, page, kBytes, 0, &registered));
    ASSERT_SUCCESS(memory_host_unregister(context, registered));
  }
}

TEST_F(DriverPluginTest, CustomStatusMessage) {
  char errorMessage[1024];
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_UNIMPLEMENTED,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Unimplemented");
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_BAD_BUNDLE,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Bad bundle");
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_BAD_FUNCTION,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Bad function");
}

TEST_F(DriverPluginDeviceTest, HostUnifiedPropertyIsImplemented) {
  for (M_driver_device_t device : devices) {
    int64_t unified = -1;
    ASSERT_SUCCESS(device_property(
        device, M_DRIVER_DEVICE_PROPERTY_HOST_UNIFIED, &unified));
    EXPECT_TRUE(unified == 0 || unified == 1) << "got " << unified;
  }
}

TEST_F(DriverPluginDeviceTest, UuidPropertyIsImplemented) {
  for (M_driver_device_t device : devices) {
    uint8_t uuid[16] = {};
    M_driver_status_t got =
        device_property(device, M_DRIVER_DEVICE_PROPERTY_UUID, uuid);
    if (got == M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME)
      GTEST_SKIP() << "this ROCm lacks hipDeviceGetUuid";
    ASSERT_SUCCESS(got);
    const uint8_t zero[16] = {};
    EXPECT_NE(std::memcmp(uuid, zero, sizeof(uuid)), 0);
  }
}

// HALDeviceContext builds the PCI bus id from these codes.
TEST_F(DriverPluginDeviceTest, PciLocationAttributesAreMapped) {
  constexpr int32_t kPciBusId = 33;
  constexpr int32_t kPciDeviceId = 34;
  constexpr int32_t kPciDomainId = 50;
  for (M_driver_device_t device : devices) {
    int32_t domain = -1, bus = -1, slot = -1;
    ASSERT_SUCCESS(device_attribute(device, kPciDomainId, &domain));
    ASSERT_SUCCESS(device_attribute(device, kPciBusId, &bus));
    ASSERT_SUCCESS(device_attribute(device, kPciDeviceId, &slot));
    EXPECT_GE(domain, 0);
    EXPECT_TRUE(bus >= 0 && bus <= 0xff) << "bus " << bus;
    EXPECT_TRUE(slot >= 0 && slot <= 0x1f) << "device " << slot;
  }
}

TEST_F(DriverPluginContextTest, BundleLoadIncompatibleFileType) {
  std::string fileType("ptx");
  M_driver_static_bundle badBundle{.mapped_data = {.data = "fake", .size = 4},
                                   .file_type = fileType.c_str(),
                                   .file_type_len = fileType.size()};
  M_driver_bundle_compilation_options opts{"", 0, -1};
  M_driver_runtime_bundle_t runtime = nullptr;
  M_driver_status_t status =
      bundle_load(contexts[0], &badBundle, &opts, &runtime);
  EXPECT_EQ(status, M_DRIVER_STATUS_INCOMPATIBLE);
  EXPECT_EQ(runtime, nullptr);
}

TEST_F(DriverPluginContextTest, FunctionIntrospection) {
  M_driver_runtime_bundle_t runtime = nullptr;
  M_driver_function_t func = nullptr;
  ASSERT_NO_FATAL_FAILURE(loadTestKernel(contexts[0], &runtime, &func));
  auto unload = llvm::scope_exit([&]() {
    EXPECT_SUCCESS(function_unload(contexts[0], func));
    EXPECT_SUCCESS(bundle_unload(contexts[0], runtime));
  });

  uint64_t nativeHandle = 0;
  ASSERT_SUCCESS(function_property(contexts[0], func,
                                   M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE,
                                   &nativeHandle));
  EXPECT_NE(nativeHandle, 0u);

  int32_t numBlocks = 0;
  ASSERT_SUCCESS(function_occupancy_max_active_blocks(
      contexts[0], func, /*block_size=*/128,
      /*dynamic_shared_memory_bytes=*/0, &numBlocks));
  EXPECT_GT(numBlocks, 0);
}

TEST_F(DriverPluginContextTest, EventCreateDestroyMultiple) {
  for (M_driver_context_t ctx : contexts) {
    constexpr int kNumEvents = 8;
    M_driver_event_t events[kNumEvents];
    for (int i = 0; i < kNumEvents; i++) {
      events[i] = nullptr;
      ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &events[i]));
      ASSERT_NE(events[i], nullptr);
    }
    for (int i = 0; i < kNumEvents; i++) {
      EXPECT_SUCCESS(event_destroy(ctx, events[i]));
    }
  }
}

TEST_F(DriverPluginContextTest, EventNullContext) {
  M_driver_event_t event = nullptr;
  ASSERT_EQ(M_DRIVER_STATUS_BAD_CONTEXT,
            event_create(nullptr, M_DRIVER_EVENT_FLAG_NONE, &event));

  ASSERT_EQ(M_DRIVER_STATUS_BAD_CONTEXT, event_destroy(nullptr, event));

  ASSERT_EQ(M_DRIVER_STATUS_BAD_CONTEXT, event_synchronize(nullptr, event));

  bool isReady = false;
  ASSERT_EQ(M_DRIVER_STATUS_BAD_CONTEXT,
            is_event_ready(nullptr, event, &isReady));
}

TEST_F(DriverPluginContextTest, EventDestroyNull) {
  for (M_driver_context_t ctx : contexts) {
    ASSERT_EQ(M_DRIVER_STATUS_BAD_EVENT, event_destroy(ctx, nullptr));
  }
}

TEST_F(DriverPluginContextTest, EventSynchronizeNull) {
  for (M_driver_context_t ctx : contexts) {
    ASSERT_EQ(M_DRIVER_STATUS_BAD_EVENT, event_synchronize(ctx, nullptr));
  }
}

TEST_F(DriverPluginContextTest, EventIsReadyNull) {
  for (M_driver_context_t ctx : contexts) {
    bool isReady = false;
    ASSERT_EQ(M_DRIVER_STATUS_BAD_EVENT,
              is_event_ready(ctx, nullptr, &isReady));
  }
}

// Uses synchronous (context-based) memory allocation.
TEST_F(DriverPluginQueueTest, VecAdd) {
  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t func = nullptr;
  ASSERT_NO_FATAL_FAILURE(loadTestKernel(contexts[0], &bundle, &func));
  auto unload = llvm::scope_exit([&]() {
    function_unload(contexts[0], func);
    bundle_unload(contexts[0], bundle);
  });

  constexpr size_t length = 1024;
  constexpr size_t bufSize = length * sizeof(float);

  std::vector<float> inHostA(length);
  std::vector<float> inHostB(length);
  std::vector<float> outHost(length, 0.0f);

  for (size_t i = 0; i < length; i++) {
    inHostA[i] = static_cast<float>(i);
    inHostB[i] = 2.0f;
  }

  M_driver_memory_t inDevA = nullptr;
  M_driver_memory_t inDevB = nullptr;
  M_driver_memory_t outDev = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], bufSize, &inDevA));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], bufSize, &inDevB));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], bufSize, &outDev));
  auto memCleanup = llvm::scope_exit([&]() {
    memory_free_sync(contexts[0], outDev);
    memory_free_sync(contexts[0], inDevB);
    memory_free_sync(contexts[0], inDevA);
  });

  M_driver_memory_view toViewA{inDevA, /*offset=*/0, bufSize};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &toViewA, inHostA.data()));
  M_driver_memory_view toViewB{inDevB, /*offset=*/0, bufSize};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &toViewB, inHostB.data()));

  void *outPtr = nullptr;
  void *inPtrA = nullptr;
  void *inPtrB = nullptr;
  ASSERT_SUCCESS(
      memory_property(outDev, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &outPtr));
  ASSERT_SUCCESS(
      memory_property(inDevA, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &inPtrA));
  ASSERT_SUCCESS(
      memory_property(inDevB, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &inPtrB));

  void *args[] = {&inPtrA, &inPtrB, &outPtr, (void *)&length};
  uint64_t argSizes[] = {sizeof(inPtrA), sizeof(inPtrB), sizeof(outPtr),
                         sizeof(length)};

  constexpr uint32_t blockDim = 32;
  M_driver_queue_execute_config_t config{};
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
  config.config.gpu = {.grid = {length / blockDim, 1, 1},
                       .block = {blockDim, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = nullptr,
                       .num_attributes = 0};
  ASSERT_SUCCESS(queue_execute(queues[0], func, &config, args, argSizes, 4));

  M_driver_memory_view fromView{outDev, /*offset=*/0, bufSize};
  ASSERT_SUCCESS(queue_copy_from_device(queues[0], outHost.data(), &fromView));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));

  for (size_t i = 0; i < length; i++)
    EXPECT_EQ(outHost[i], static_cast<float>(i) + 2.0f);
}

// A kernel's writes to pinned memory are visible to the host once it loads the
// value of a queue signal enqueued after the kernel, without a sync. A gate
// holds the kernel back so the case also shows the signal waits for it.
TEST_F(DriverPluginQueueTest, QueueSignalPublishesKernelWrites) {
  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t func = nullptr;
  ASSERT_NO_FATAL_FAILURE(loadTestKernel(contexts[0], &bundle, &func));
  auto unload = llvm::scope_exit([&]() {
    function_unload(contexts[0], func);
    bundle_unload(contexts[0], bundle);
  });

  constexpr size_t length = 1024;
  constexpr size_t bufSize = length * sizeof(float);
  std::vector<float> inHostA(length), inHostB(length, 2.0f);
  for (size_t i = 0; i < length; i++)
    inHostA[i] = static_cast<float>(i);

  M_driver_memory_t inDevA = nullptr, inDevB = nullptr, outPinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], bufSize, &inDevA));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], bufSize, &inDevB));
  ASSERT_SUCCESS(memory_alloc_pinned(contexts[0], bufSize, &outPinned));
  auto memCleanup = llvm::scope_exit([&]() {
    memory_free_pinned(contexts[0], outPinned);
    memory_free_sync(contexts[0], inDevB);
    memory_free_sync(contexts[0], inDevA);
  });
  void *outHostAddress = nullptr;
  ASSERT_SUCCESS(memory_property(
      outPinned, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS, &outHostAddress));
  // The device writes it while the host polls, so the host must reread it.
  auto *outHost = static_cast<volatile float *>(outHostAddress);
  for (size_t i = 0; i < length; i++)
    outHost[i] = 0.0f;

  M_driver_memory_view toViewA{inDevA, /*offset=*/0, bufSize};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &toViewA, inHostA.data()));
  M_driver_memory_view toViewB{inDevB, /*offset=*/0, bufSize};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &toViewB, inHostB.data()));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));

  M_driver_flag_t gate = nullptr, timeline = nullptr;
  ASSERT_SUCCESS(flag_create(contexts[0], &gate));
  ASSERT_SUCCESS(flag_create(contexts[0], &timeline));
  auto flagCleanup = llvm::scope_exit([&]() {
    (void)flag_signal(gate, 1);
    EXPECT_SUCCESS(queue_synchronize(queues[0]));
    EXPECT_SUCCESS(flag_destroy(contexts[0], timeline));
    EXPECT_SUCCESS(flag_destroy(contexts[0], gate));
  });
  ASSERT_SUCCESS(
      queue_wait_flag(queues[0], gate, 1, M_DRIVER_FLAG_CONDITION_GEQ));

  void *outPtr = nullptr, *inPtrA = nullptr, *inPtrB = nullptr;
  ASSERT_SUCCESS(
      memory_property(outPinned, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &outPtr));
  ASSERT_SUCCESS(
      memory_property(inDevA, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &inPtrA));
  ASSERT_SUCCESS(
      memory_property(inDevB, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &inPtrB));
  void *args[] = {&inPtrA, &inPtrB, &outPtr, (void *)&length};
  uint64_t argSizes[] = {sizeof(void *), sizeof(void *), sizeof(void *),
                         sizeof(length)};
  constexpr uint32_t blockDim = 32;
  M_driver_queue_execute_config_t config{};
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
  config.config.gpu = {.grid = {length / blockDim, 1, 1},
                       .block = {blockDim, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = nullptr,
                       .num_attributes = 0};
  ASSERT_SUCCESS(queue_execute(queues[0], func, &config, args, argSizes, 4));
  ASSERT_SUCCESS(queue_signal_flag(queues[0], timeline, 1));

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  uint64_t value = 1;
  ASSERT_SUCCESS(flag_load(timeline, &value));
  EXPECT_EQ(value, 0u) << "the signal landed before the gated kernel ran";
  EXPECT_EQ(outHost[0], 0.0f) << "the kernel ran before the gate opened";

  ASSERT_SUCCESS(flag_signal(gate, 1));
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  do {
    ASSERT_SUCCESS(flag_load(timeline, &value));
  } while (value < 1 && std::chrono::steady_clock::now() < deadline);
  ASSERT_EQ(value, 1u) << "the signal did not land";
  for (size_t i = 0; i < length; i++)
    ASSERT_EQ(outHost[i], static_cast<float>(i) + 2.0f) << "index " << i;
}

TEST_F(DriverPluginDeviceTest, ReportsFlagConditions) {
  auto conditions = reinterpret_cast<M_driver_flag_conditions_func_ptr_t>(
      dlsym(soHandle, "M_driver_flag_conditions"));
  ASSERT_NE(conditions, nullptr);
  for (M_driver_device_t device : devices) {
    uint32_t mask = 0;
    ASSERT_SUCCESS(conditions(device, &mask));
    EXPECT_EQ(mask, uint32_t{M_DRIVER_FLAG_CONDITION_GEQ |
                             M_DRIVER_FLAG_CONDITION_EQ});
  }
}

// The shared cases accept a plugin without these optional properties; this
// backend reports both.
TEST_F(DriverPluginDeviceTest, ReportsArch) {
  for (M_driver_device_t device : devices) {
    char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
    ASSERT_SUCCESS(
        device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, &arch));
    EXPECT_NE(std::strlen(arch), 0u);
  }
}

TEST_F(DriverPluginQueueTest, ReportsNativeHandle) {
  for (M_driver_queue_t queue : queues) {
    uint64_t handle = 0;
    ASSERT_SUCCESS(
        queue_property(queue, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE, &handle));
    EXPECT_NE(handle, 0u);
  }
}

// Which allocations the host can reach, which the shared case leaves to the
// plugin.
TEST_F(DriverPluginContextTest, HostReachableAllocations) {
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t pinned = nullptr, device = nullptr;
    ASSERT_SUCCESS(memory_alloc_pinned(context, 64, &pinned));
    auto freePinned =
        llvm::scope_exit([&] { memory_free_pinned(context, pinned); });
    ASSERT_SUCCESS(memory_alloc_sync(context, 64, &device));
    auto freeDevice =
        llvm::scope_exit([&] { memory_free_sync(context, device); });
    bool reachable = false;
    ASSERT_SUCCESS(memory_property(
        pinned, M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE, &reachable));
    EXPECT_TRUE(reachable);
    ASSERT_SUCCESS(memory_property(
        device, M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE, &reachable));
    EXPECT_EQ(reachable, false);
  }
}

// hipMalloc gives each buffer an allocation of its own, so the count stops at
// the buffer's end.
TEST_F(DriverPluginContextTest, BytesToAllocationEndIsTheBuffersEnd) {
  ASSERT_TRUE(allocation_range_group.present());
  constexpr uint64_t size = 3 * 4096;
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t memory = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, size, &memory));
    auto cleanup = llvm::scope_exit([&] { memory_free_sync(context, memory); });

    for (uint64_t offset : {uint64_t{0}, size / 2 + 7, size - 1}) {
      uint64_t bytes = 0;
      ASSERT_SUCCESS(
          memory_bytes_to_allocation_end(context, memory, offset, &bytes));
      EXPECT_EQ(bytes, size - offset) << "offset " << offset;
    }
  }
}

// ROCm exports the whole allocation, which shares more than the span.
TEST_F(DriverPluginDmaBufTest, RefusesASpanOfAnAllocation) {
  constexpr uint64_t size = 2 << 20;
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], size, &memory));
  auto cleanup = llvm::scope_exit(
      [&] { EXPECT_SUCCESS(memory_free_sync(contexts[0], memory)); });
  int fd = 7;
  EXPECT_EQ(exportSpan(memory, 0, size - page, &fd),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(exportSpan(memory, page, page, &fd), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(fd, -1);
}
