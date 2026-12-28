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

#include "../lib/CUDA/Error.h"
#include "Fixture.h"
#include "HAL/M_driver_bundle.h"
#include "HAL/M_driver_common.h"
#include "HAL/M_driver_memory.h"

#include "llvm/ADT/ScopeExit.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

TEST_F(DriverPluginTest, OptionalGroups) {
  EXPECT_TRUE(memory_async_group.present());
  EXPECT_TRUE(occupancy_group.present());
  EXPECT_TRUE(tensor_map_group.present());
  EXPECT_TRUE(current_context_group.present());
  EXPECT_TRUE(host_func_group.present());
  EXPECT_TRUE(queue_priority_group.present());
  EXPECT_TRUE(completion_flag_group.present());
  EXPECT_TRUE(completion_flag_reset_group.present());
  EXPECT_TRUE(completion_flag_address_group.present());
  EXPECT_TRUE(vmm_group.present());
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

// Real I/O memory needs a peer device's BAR, so this checks that the flag
// reaches the driver: CUDA refuses ordinary RAM registered as I/O memory.
TEST_F(DriverPluginContextTest, HostRegisterIoMemoryRefusesRam) {
  constexpr size_t kBytes = 1 << 16;
  std::vector<uint8_t> storage(2 * kBytes);
  void *page = reinterpret_cast<void *>(
      (reinterpret_cast<uintptr_t>(storage.data()) + kBytes - 1) &
      ~uintptr_t{kBytes - 1});
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t registered = nullptr;
    EXPECT_NE(memory_host_register(context, page, kBytes,
                                   M_DRIVER_HOST_REGISTER_FLAG_IO_MEMORY,
                                   &registered),
              M_DRIVER_STATUS_SUCCESS);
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
    ASSERT_SUCCESS(
        device_property(device, M_DRIVER_DEVICE_PROPERTY_UUID, uuid));
    const uint8_t zero[16] = {};
    EXPECT_NE(std::memcmp(uuid, zero, sizeof(uuid)), 0);
  }
}

TEST_F(DriverPluginContextTest, CurrentContextNonNullAfterSetCurrent) {
  for (M_driver_context_t context : contexts) {
    ASSERT_SUCCESS(context_set_current(context));
    M_driver_native_handle_t active = 0;
    ASSERT_SUCCESS(context_get_current_driver_context(context, &active));
    // After set_current the thread's active CUcontext is this context's
    // primary context, never null.
    EXPECT_NE(active, 0);
  }
}

TEST_F(DriverPluginContextTest, FunctionIntrospection) {
  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t func = nullptr;
  ASSERT_NO_FATAL_FAILURE(loadTestKernel(contexts[0], &bundle, &func));
  auto unload = llvm::scope_exit([&]() {
    function_unload(contexts[0], func);
    bundle_unload(contexts[0], bundle);
  });

  uint64_t nativeHandle = 0;
  ASSERT_SUCCESS(function_property(contexts[0], func,
                                   M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE,
                                   &nativeHandle));
  EXPECT_NE(nativeHandle, 0u);

  ASSERT_SUCCESS(function_set_attribute(
      contexts[0], func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
      64 * 1024));

  int32_t numBlocks = 0;
  ASSERT_SUCCESS(function_occupancy_max_active_blocks(
      contexts[0], func, /*block_size=*/128,
      /*dynamic_shared_memory_bytes=*/0, &numBlocks));
  EXPECT_GT(numBlocks, 0);
}

TEST_F(DriverPluginContextTest, TensorMapEncodeTiled) {
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  int32_t ccMajor = 0;
  ASSERT_SUCCESS(device_attribute(
      device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, &ccMajor));
  if (ccMajor < 9)
    GTEST_SKIP() << "TMA requires sm_90+";

  constexpr uint64_t kDim = 64;
  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(
      memory_alloc_sync(contexts[0], kDim * kDim * sizeof(float), &mem));
  void *addr = nullptr;
  ASSERT_SUCCESS(memory_property(mem, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &addr));

  alignas(64) char tensorMap[128] = {};
  uint64_t globalDim[2] = {kDim, kDim};
  uint64_t globalStrides[1] = {kDim * sizeof(float)};
  uint32_t boxDim[2] = {16, 16};
  uint32_t elementStrides[2] = {1, 1};
  ASSERT_SUCCESS(tensor_map_encode_tiled(
      contexts[0], tensorMap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
      reinterpret_cast<uint64_t>(addr), globalDim, globalStrides, boxDim,
      elementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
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

  void *args[] = {&outPtr, &inPtrA, &inPtrB, (void *)&length};
  uint64_t argSizes[] = {sizeof(outPtr), sizeof(inPtrA), sizeof(inPtrB),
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
  void *args[] = {&outPtr, &inPtrA, &inPtrB, (void *)&length};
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

// Uses asynchronous (queue-based) memory allocation.
TEST_F(DriverPluginQueueTest, VecAddAsync) {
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

  // All operations on a single stream — only sync at the end.
  M_driver_memory_t inDevA = nullptr;
  M_driver_memory_t inDevB = nullptr;
  M_driver_memory_t outDev = nullptr;
  ASSERT_SUCCESS(memory_alloc_async(queues[0], bufSize, &inDevA));
  ASSERT_SUCCESS(memory_alloc_async(queues[0], bufSize, &inDevB));
  ASSERT_SUCCESS(memory_alloc_async(queues[0], bufSize, &outDev));
  auto memCleanup = llvm::scope_exit([&]() {
    memory_free_async(queues[0], outDev);
    memory_free_async(queues[0], inDevB);
    memory_free_async(queues[0], inDevA);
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

  void *args[] = {&outPtr, &inPtrA, &inPtrB, (void *)&length};
  uint64_t argSizes[] = {sizeof(outPtr), sizeof(inPtrA), sizeof(inPtrB),
                         sizeof(length)};

  constexpr uint32_t blockDim = 32;
  M_driver_queue_execute_config_t config{};
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
  config.config.gpu = {.grid = {static_cast<uint32_t>(length / blockDim), 1, 1},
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

// cuMemAlloc gives each buffer an allocation of its own, so the count stops at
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

// CUDA only: HIP exports only whole allocations.
TEST_F(DriverPluginDmaBufTest, ExportsASpanOfAnAllocation) {
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 4 * page, &memory));
  auto cleanup = llvm::scope_exit(
      [&] { EXPECT_SUCCESS(memory_free_sync(contexts[0], memory)); });
  int fd = -1;
  ASSERT_SUCCESS(exportSpan(memory, page, 2 * page, &fd));
  expectDmaBufAndClose(fd, 2 * page);
}

TEST_F(DriverPluginDmaBufTest, ExportsAQueueAllocationOnlyFromItsStart) {
  constexpr uint64_t size = 2 << 20;
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_async(queues[0], size, &memory));
  auto cleanup = llvm::scope_exit([&] {
    EXPECT_SUCCESS(memory_free_async(queues[0], memory));
    EXPECT_SUCCESS(queue_synchronize(queues[0]));
  });
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  int fd = -1;
  ASSERT_SUCCESS(exportSpan(memory, 0, size / 2, &fd));
  expectDmaBufAndClose(fd, size / 2);
  fd = 7;
  EXPECT_NE(exportSpan(memory, page, page, &fd), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(fd, -1);
}
