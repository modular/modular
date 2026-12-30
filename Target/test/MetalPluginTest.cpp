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

// The plugin's metal-cpp instantiation is not linked into the test.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "../lib/Metal/MetalCpp.h"

#include "../lib/Metal/Common.h"
#include "Fixture.h"
#include "HAL/M_driver_bundle.h"
#include "HAL/M_driver_common.h"
#include "HAL/M_driver_device_print.h"
#include "HAL/M_driver_trace_capture.h"
#include "Target/lib/Support/HostMemory.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <map>
#include <string>
#include <thread>

#include "llvm/ADT/ScopeExit.h"

// Extend test-cases per-plugin beyond the common ones in PluginTest.cpp

/// NOTE: assumes `s` is null terminated
M_driver_slice M_driver_slice_from(const char *s) {
  uint64_t size = strlen(s);
  return M_driver_slice{s, size};
}

M_driver_slice M_driver_slice_from(std::string &s) {
  return M_driver_slice{s.data(), s.size()};
}

// Duration-controlled marker store. The loop-carried fma chain cannot be
// strength-reduced away, so `iters` really controls wall time; each thread
// then stores `marker`, which the host observes through the UMA pointer.
static std::string controlledStoreMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct UintBufPtr      { device uint*       ptr; };
struct ConstUintBufPtr { device const uint* ptr; };

kernel void controlled_store(
    device UintBufPtr&      out_ref   [[buffer(0)]],
    device ConstUintBufPtr& iters_ref [[buffer(1)]],
    constant uint&          marker    [[buffer(2)]],
    constant uint&          length    [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= length) return;

    float acc = 0.0f;
    uint iters = iters_ref.ptr[tid];
    for (uint i = 0; i < iters; ++i)
        acc = fma(acc, 1.0000001f, 1.0f);

    out_ref.ptr[tid] = marker + (acc > 1e30f ? 1u : 0u);
}
)MSL";

// One launch binds `big` (> 4 KB) via setBuffer and `length` via setBytes.
static std::string largeArgMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct UintBufPtr { device uint* ptr; };
struct LargeArg   { uint vals[1100]; };

kernel void large_arg_copy(
    device UintBufPtr& out_ref [[buffer(0)]],
    constant LargeArg& big     [[buffer(1)]],
    constant uint&     length  [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < length)
        out_ref.ptr[tid] = big.vals[tid];
}
)MSL";

TEST_F(DriverPluginTest, CustomStatusMessage) {
  char errorMessage[1024];
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_UNIMPLEMENTED,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Unimplemented");
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_UNINITIALIZED,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Uninitialized");
}

// Our macOS CI is Apple silicon, which is one pool shared with the CPU.
TEST_F(DriverPluginDeviceTest, HostUnifiedPropertyIsTrue) {
  for (M_driver_device_t device : devices) {
    int64_t unified = -1;
    ASSERT_SUCCESS(device_property(
        device, M_DRIVER_DEVICE_PROPERTY_HOST_UNIFIED, &unified));
    EXPECT_EQ(unified, 1);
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

// Allocating a buffer above the device's maxBufferLength must be
// rejected with a descriptive error rather than an opaque out-of-memory
// result. Before the maxBufferLength guard was ported from the device context,
// an oversized request fell through to newBuffer(), which returns null and
// yields a generic out-of-memory status with no indication that the request
// simply exceeded the per-buffer size limit.
TEST_F(DriverPluginContextTest, AllocRejectsOversizedBuffer) {
  for (M_driver_context_t context : contexts) {
    // Far larger than maxBufferLength on any Apple GPU (and beyond any
    // physical memory), so the allocation cannot possibly succeed.
    constexpr uint64_t oversized = 1ULL << 50; // 1 PiB

    M_driver_memory_t memory = nullptr;
    M_driver_status_t status = memory_alloc_sync(context, oversized, &memory);
    ASSERT_NE(M_DRIVER_STATUS_SUCCESS, status)
        << "Oversized allocation must not succeed";

    // The error must explain that the request exceeded the per-buffer limit,
    // not merely report a generic out-of-memory condition.
    std::string message = getStatusMessage(status);
    EXPECT_NE(message.find("larger than allowed"), std::string::npos)
        << "Expected a maxBufferLength guard message, got: " << message;
  }
}

// KV-cache sizing caps a buffer at this value, so it must be the guard's limit.
TEST_F(DriverPluginContextTest, MaxAllocationSizeMatchesAllocGuard) {
  ASSERT_EQ(devices.size(), contexts.size());
  for (size_t i = 0; i < contexts.size(); i++) {
    uint64_t maxAlloc = 0;
    ASSERT_SUCCESS(device_property(
        devices[i], M_DRIVER_DEVICE_PROPERTY_MAX_ALLOCATION_SIZE, &maxAlloc));
    ASSERT_GT(maxAlloc, 0u);

    M_driver_memory_t memory = nullptr;
    M_driver_status_t status =
        memory_alloc_sync(contexts[i], maxAlloc + 1, &memory);
    ASSERT_NE(M_DRIVER_STATUS_SUCCESS, status);
    std::string message = getStatusMessage(status);
    EXPECT_NE(message.find("larger than allowed"), std::string::npos)
        << "Expected the maxBufferLength guard to fire, got: " << message;
  }
}

// A wrapped sub-range's host address and synchronous transfers start at the
// sub-range, not at the base of the buffer that contains it.
TEST_F(DriverPluginContextTest, WrappedSubRangeHostAccessHonorsOffset) {
  constexpr uint64_t kSize = 256;
  constexpr uint64_t kOffset = 64;
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t base = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &base));
    auto freeBase = llvm::scope_exit([&] { memory_free_sync(context, base); });
    uint64_t address = 0;
    ASSERT_SUCCESS(
        memory_property(base, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
    uint8_t *baseHost = nullptr;
    ASSERT_SUCCESS(memory_property(base, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS,
                                   &baseHost));
    std::memset(baseHost, 0, kSize);

    M_driver_memory_t sub = nullptr;
    ASSERT_SUCCESS(memory_wrap(context, address + kOffset, kSize - kOffset,
                               /*owning=*/false, &sub));
    auto freeSub = llvm::scope_exit([&] { memory_free_sync(context, sub); });
    uint8_t *subHost = nullptr;
    ASSERT_SUCCESS(
        memory_property(sub, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS, &subHost));
    EXPECT_EQ(subHost, baseHost + kOffset);

    M_driver_memory_view view{sub, /*offset=*/0, /*size=*/4};
    uint8_t written[4] = {1, 2, 3, 4};
    ASSERT_SUCCESS(copy_to_device_sync(context, &view, written));
    EXPECT_EQ(baseHost[0], 0u);
    EXPECT_EQ(baseHost[kOffset], 1u);
    uint8_t read[4] = {};
    ASSERT_SUCCESS(copy_from_device_sync(context, read, &view));
    EXPECT_EQ(read[3], 4u);
    ASSERT_SUCCESS(set_memory_sync(context, &view, uint8_t(9)));
    EXPECT_EQ(baseHost[0], 0u);
    EXPECT_EQ(baseHost[kOffset], 9u);
  }
}

// The synchronous paths are host memcpy/memset, so a range past the end of the
// buffer would touch host memory outside the allocation rather than fault.
TEST_F(DriverPluginContextTest, SyncHostAccessRejectsOutOfRange) {
  constexpr uint64_t kSize = 256;
  constexpr uint64_t kOffset = 64;
  for (M_driver_context_t context : contexts) {
    M_driver_memory_t base = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &base));
    auto freeBase = llvm::scope_exit([&] { memory_free_sync(context, base); });
    uint64_t address = 0;
    ASSERT_SUCCESS(
        memory_property(base, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
    M_driver_memory_t sub = nullptr;
    ASSERT_SUCCESS(memory_wrap(context, address + kOffset, kSize - kOffset,
                               /*owning=*/false, &sub));
    auto freeSub = llvm::scope_exit([&] { memory_free_sync(context, sub); });

    // In range for the base buffer, past its end once the sub-range offset is
    // added.
    M_driver_memory_view past{sub, /*offset=*/kSize - kOffset - 4,
                              /*size=*/8};
    M_driver_memory_view wrapping{sub, /*offset=*/UINT64_MAX - 3, /*size=*/8};
    M_driver_memory_view inRange{base, /*offset=*/0, /*size=*/8};
    uint8_t host[8] = {};
    for (M_driver_memory_view *view : {&past, &wrapping}) {
      EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
                copy_to_device_sync(context, view, host));
      EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
                copy_from_device_sync(context, host, view));
      EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
                copy_intra_device_sync(context, view, &inRange));
      EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
                copy_intra_device_sync(context, &inRange, view));
      EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
                set_memory_sync(context, view, uint8_t(1)));
      EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
                fill_sync(context, view, uint32_t(1), sizeof(uint32_t)));
    }

    M_driver_memory_view last{sub, /*offset=*/kSize - kOffset - 8,
                              /*size=*/8};
    EXPECT_SUCCESS(copy_to_device_sync(context, &last, host));
    EXPECT_SUCCESS(fill_sync(context, &last, uint32_t(1), sizeof(uint32_t)));
  }
}

TEST_F(DriverPluginContextTest, MemoryInfoCappedAtHostAvailability) {
  // The working-set budget ignores other processes, which share the unified
  // memory, so free memory must not exceed what the host has left. Other
  // processes can move the host figure between reads.
  constexpr uint64_t drift = 1024ull * 1024 * 1024;
  for (M_driver_context_t context : contexts) {
    uint64_t freeBytes = 0;
    uint64_t totalBytes = 0;
    ASSERT_SUCCESS(context_memory_info(context, &freeBytes, &totalBytes));
    auto host = M::Target::queryHostMemory();
    ASSERT_TRUE(bool(host)) << llvm::toString(host.takeError());
    EXPECT_LE(freeBytes, host->available + drift);
  }
}

// Metal has no thread-current context, so the saved and active handles are
// both null.
TEST_F(DriverPluginContextTest, CurrentContextIsANullNoOp) {
  for (M_driver_context_t context : contexts) {
    M_driver_native_handle_t saved = 1;
    ASSERT_SUCCESS(context_get_current_driver_context(context, &saved));
    EXPECT_EQ(saved, 0u);
    ASSERT_SUCCESS(context_set_current(context));
    M_driver_native_handle_t active = 1;
    ASSERT_SUCCESS(context_get_current_driver_context(context, &active));
    EXPECT_EQ(active, 0u);
    ASSERT_SUCCESS(context_set_current_driver_context(context, saved));
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              context_get_current_driver_context(context, nullptr));
  }
}

struct DriverMetalPluginFunctionTest : DriverPluginQueueTest {
  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;

    for (size_t i = 0; i < contexts.size(); i++) {
      M_driver_runtime_bundle_t library = nullptr;
      M_driver_function_t function = nullptr;
      ASSERT_NO_FATAL_FAILURE(loadTestKernel(contexts[i], &library, &function));
      libraries.push_back(library);
      functions.push_back(function);
    }
  }

  void TearDown() override {
    // `SetUp` may have stopped before loading into every context.
    for (size_t i = 0; i < functions.size(); i++) {
      M_driver_context_t context = contexts[i];
      M_driver_function_t function = functions[i];
      M_driver_runtime_bundle_t library = libraries[i];
      EXPECT_SUCCESS(function_unload(context, function));
      EXPECT_SUCCESS(bundle_unload(context, library));
    }
    DriverPluginQueueTest::TearDown();
  }

  std::vector<M_driver_runtime_bundle_t> libraries;
  std::vector<M_driver_function_t> functions;
};

TEST_F(DriverMetalPluginFunctionTest, QueueExecute) {
  for (size_t i = 0; i < contexts.size(); i++) {
    [[maybe_unused]] M_driver_context_t context = contexts[i];
    [[maybe_unused]] M_driver_queue_t queue = queues[i];
    [[maybe_unused]] M_driver_function_t function = functions[i];

    // Test the function with some data
    constexpr size_t length = 1024;
    constexpr size_t elemSize = sizeof(float);
    constexpr size_t memorySize = length * elemSize;

    // Cleanup allocated device memory
    std::vector<M_driver_memory_t> memories;
    auto defer = llvm::scope_exit([&]() {
      for (M_driver_memory_t memory : memories)
        memory_free_sync(context, memory);
    });

    // Create device buffers
    M_driver_memory_t in0Memory;
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &in0Memory));
    memories.push_back(in0Memory);

    M_driver_memory_t in1Memory;
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &in1Memory));
    memories.push_back(in1Memory);

    M_driver_memory_t outMemory;
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &outMemory));
    memories.push_back(outMemory);

    // Initialize host buffers
    std::vector<float> in0Host(length);
    std::vector<float> in1Host(length);
    std::vector<float> outHost(length);

    for (size_t i = 0; i < length; ++i) {
      in0Host[i] = static_cast<float>(i);
      in1Host[i] = 2.0f;
      outHost[i] = 0.0f;
    }

    // Copy data to device
    M_driver_memory_view toView0{in0Memory, /*offset=*/0, memorySize};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &toView0, in0Host.data()));
    M_driver_memory_view toView1{in1Memory, /*offset=*/0, memorySize};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &toView1, in1Host.data()));
    ASSERT_SUCCESS(queue_synchronize(queue));

    constexpr uint32_t blockDim = 256;
    M_driver_queue_execute_config_t config = {
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
        .config = {.gpu = {
                       .grid = {length / blockDim, 1, 1},
                       .block = {blockDim, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = nullptr,
                       .num_attributes = 0,
                   }}};

    void *outPtr = nullptr;
    ASSERT_SUCCESS(memory_property(outMemory, "address", &outPtr));
    ASSERT_NE(nullptr, outPtr);
    void *in0Ptr = nullptr;
    ASSERT_SUCCESS(memory_property(in0Memory, "address", &in0Ptr));
    ASSERT_NE(nullptr, in0Ptr);
    void *in1Ptr = nullptr;
    ASSERT_SUCCESS(memory_property(in1Memory, "address", &in1Ptr));
    ASSERT_NE(nullptr, in1Ptr);
    uint32_t lengthValue = static_cast<uint32_t>(length);
    void *args[] = {&outPtr, &in0Ptr, &in1Ptr, &lengthValue};
    uint64_t argSizes[] = {sizeof(outPtr), sizeof(in0Ptr), sizeof(in1Ptr),
                           sizeof(lengthValue)};

    ASSERT_SUCCESS(queue_execute(queue, function, &config, args, argSizes, 4));

    // Copy results back
    M_driver_memory_view fromView{outMemory, /*offset=*/0, memorySize};
    ASSERT_SUCCESS(queue_copy_from_device(queue, outHost.data(), &fromView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    // Verify results
    for (size_t i = 0; i < length; ++i) {
      float expected = static_cast<float>(i) + 2.0f;
      EXPECT_FLOAT_EQ(outHost[i], expected)
          << "Mismatch at index " << i << ": expected " << expected << ", got "
          << outHost[i];
    }
  }
}

// Regression test: an invalid argument (null pointer or zero size) must be
// rejected with an error *before* a compute encoder is opened. The zero-size
// path previously returned mid-encode, leaving the encoder open; Metal asserts
// when a command buffer is dropped with an open encoder, aborting the process.
TEST_F(DriverMetalPluginFunctionTest, QueueExecuteRejectsInvalidArgs) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_queue_t queue = queues[i];
    M_driver_function_t function = functions[i];

    M_driver_queue_execute_config_t config = {
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
        .config = {.gpu = {
                       .grid = {1, 1, 1},
                       .block = {1, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = nullptr,
                       .num_attributes = 0,
                   }}};

    // Four non-null argument pointers matching the kernel's argument count.
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    // A zero-sized argument is rejected — this is the path that used to leak an
    // open encoder.
    void *args[] = {&a0, &a1, &a2, &a3};
    uint64_t zeroSizeArgSizes[] = {sizeof(a0), 0, sizeof(a2), sizeof(a3)};
    EXPECT_NE(
        M_DRIVER_STATUS_SUCCESS,
        queue_execute(queue, function, &config, args, zeroSizeArgSizes, 4));

    // A null argument is rejected.
    void *nullArgs[] = {&a0, nullptr, &a2, &a3};
    uint64_t argSizes[] = {sizeof(a0), sizeof(a1), sizeof(a2), sizeof(a3)};
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS,
              queue_execute(queue, function, &config, nullArgs, argSizes, 4));

    // The queue must still be usable afterwards: no encoder was leaked and no
    // command buffer was dropped with work pending.
    EXPECT_SUCCESS(queue_synchronize(queue));
  }
}

TEST_F(DriverMetalPluginFunctionTest, QueueExecuteRejectsLaunchAttributes) {
  for (size_t i = 0; i < contexts.size(); i++) {
    uint64_t attribute[8] = {};
    M_driver_queue_execute_config_t config = {
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
        .config = {.gpu = {
                       .grid = {1, 1, 1},
                       .block = {32, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = attribute,
                       .num_attributes = 1,
                   }}};
    EXPECT_EQ(
        M_DRIVER_STATUS_UNSUPPORTED,
        queue_execute(queues[i], functions[i], &config, nullptr, nullptr, 0));
    EXPECT_EQ(
        M_DRIVER_STATUS_INVALID_ARG,
        queue_execute(queues[i], functions[i], nullptr, nullptr, nullptr, 0));
  }
}

// Metal publishes no per-core residency limits, and from M3 on (Dynamic
// Caching) residency depends on run-time register and memory use, so there is
// no static occupancy answer. Metal has no TMA engine.
TEST_F(DriverPluginTest, OptionalGroups) {
  EXPECT_TRUE(memory_async_group.present());
  EXPECT_FALSE(occupancy_group.present());
  EXPECT_FALSE(tensor_map_group.present());
  EXPECT_TRUE(current_context_group.present());
  EXPECT_FALSE(host_func_group.present());
  EXPECT_FALSE(queue_priority_group.present());
  EXPECT_TRUE(completion_flag_group.present());
  EXPECT_TRUE(completion_flag_reset_group.present());
  EXPECT_FALSE(completion_flag_address_group.present());
  EXPECT_TRUE(device_print_group.present());
  EXPECT_FALSE(vmm_group.present());
  EXPECT_FALSE(allocation_range_group.present());
  EXPECT_FALSE(dmabuf_export_group.present());
  EXPECT_TRUE(host_register_group.present());
}

TEST_F(DriverPluginDeviceTest, ReportsNoHostRegisterFlags) {
  for (M_driver_device_t device : devices) {
    uint32_t flags = ~0u;
    ASSERT_SUCCESS(memory_host_register_flags(device, &flags));
    EXPECT_EQ(flags, uint32_t{M_DRIVER_HOST_REGISTER_FLAG_NONE});
  }
}

// Requesting more dynamic threadgroup (shared) memory than the device supports
// must be rejected. Prior to wiring up `shared_mem_bytes`, the field was
// silently ignored, so an absurd request would "succeed" and the kernel would
// run as if no shared memory had been asked for.
TEST_F(DriverMetalPluginFunctionTest, QueueExecuteOversizedSharedMemFails) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];
    M_driver_function_t function = functions[i];

    constexpr size_t length = 1024;
    constexpr size_t memorySize = length * sizeof(float);

    std::vector<M_driver_memory_t> memories;
    auto defer = llvm::scope_exit([&]() {
      for (M_driver_memory_t memory : memories)
        memory_free_sync(context, memory);
    });

    M_driver_memory_t in0Memory, in1Memory, outMemory;
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &in0Memory));
    memories.push_back(in0Memory);
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &in1Memory));
    memories.push_back(in1Memory);
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &outMemory));
    memories.push_back(outMemory);

    void *outPtr = nullptr, *in0Ptr = nullptr, *in1Ptr = nullptr;
    ASSERT_SUCCESS(memory_property(outMemory, "address", &outPtr));
    ASSERT_SUCCESS(memory_property(in0Memory, "address", &in0Ptr));
    ASSERT_SUCCESS(memory_property(in1Memory, "address", &in1Ptr));
    uint32_t lengthValue = static_cast<uint32_t>(length);
    void *args[] = {&outPtr, &in0Ptr, &in1Ptr, &lengthValue};
    uint64_t argSizes[] = {sizeof(outPtr), sizeof(in0Ptr), sizeof(in1Ptr),
                           sizeof(lengthValue)};

    constexpr uint32_t blockDim = 256;
    // Far larger than any Apple GPU threadgroup memory limit (32 KiB today).
    constexpr uint32_t oversizedSharedMem = 1u << 30; // 1 GiB
    M_driver_queue_execute_config_t config = {
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
        .config = {.gpu = {
                       .grid = {length / blockDim, 1, 1},
                       .block = {blockDim, 1, 1},
                       .shared_mem_bytes = oversizedSharedMem,
                       .attributes = nullptr,
                       .num_attributes = 0,
                   }}};

    M_driver_status_t status =
        queue_execute(queue, function, &config, args, argSizes, 4);
    EXPECT_NE(M_DRIVER_STATUS_SUCCESS, status)
        << "execute() must reject shared_mem_bytes that exceeds the device "
           "threadgroup memory limit";
  }
}

// A valid, in-limit, non-zero `shared_mem_bytes` request must still be accepted
// and produce correct results. This guards against the validation rejecting
// legitimate requests and exercises the setThreadgroupMemoryLength() binding
// path on a regular kernel.
TEST_F(DriverMetalPluginFunctionTest, QueueExecuteValidSharedMem) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];
    M_driver_function_t function = functions[i];

    constexpr size_t length = 1024;
    constexpr size_t memorySize = length * sizeof(float);

    std::vector<M_driver_memory_t> memories;
    auto defer = llvm::scope_exit([&]() {
      for (M_driver_memory_t memory : memories)
        memory_free_sync(context, memory);
    });

    M_driver_memory_t in0Memory, in1Memory, outMemory;
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &in0Memory));
    memories.push_back(in0Memory);
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &in1Memory));
    memories.push_back(in1Memory);
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &outMemory));
    memories.push_back(outMemory);

    std::vector<float> in0Host(length), in1Host(length), outHost(length, 0.0f);
    for (size_t j = 0; j < length; ++j) {
      in0Host[j] = static_cast<float>(j);
      in1Host[j] = 2.0f;
    }

    M_driver_memory_view toView0{in0Memory, /*offset=*/0, memorySize};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &toView0, in0Host.data()));
    M_driver_memory_view toView1{in1Memory, /*offset=*/0, memorySize};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &toView1, in1Host.data()));
    ASSERT_SUCCESS(queue_synchronize(queue));

    void *outPtr = nullptr, *in0Ptr = nullptr, *in1Ptr = nullptr;
    ASSERT_SUCCESS(memory_property(outMemory, "address", &outPtr));
    ASSERT_SUCCESS(memory_property(in0Memory, "address", &in0Ptr));
    ASSERT_SUCCESS(memory_property(in1Memory, "address", &in1Ptr));
    uint32_t lengthValue = static_cast<uint32_t>(length);
    void *args[] = {&outPtr, &in0Ptr, &in1Ptr, &lengthValue};
    uint64_t argSizes[] = {sizeof(outPtr), sizeof(in0Ptr), sizeof(in1Ptr),
                           sizeof(lengthValue)};

    constexpr uint32_t blockDim = 256;
    // Modest, comfortably within the Apple GPU threadgroup memory limit.
    constexpr uint32_t validSharedMem = blockDim * sizeof(float); // 1 KiB
    M_driver_queue_execute_config_t config = {
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
        .config = {.gpu = {
                       .grid = {length / blockDim, 1, 1},
                       .block = {blockDim, 1, 1},
                       .shared_mem_bytes = validSharedMem,
                       .attributes = nullptr,
                       .num_attributes = 0,
                   }}};

    ASSERT_SUCCESS(queue_execute(queue, function, &config, args, argSizes, 4));
    M_driver_memory_view fromView{outMemory, /*offset=*/0, memorySize};
    ASSERT_SUCCESS(queue_copy_from_device(queue, outHost.data(), &fromView));
    ASSERT_SUCCESS(queue_synchronize(queue));

    for (size_t j = 0; j < length; ++j) {
      float expected = static_cast<float>(j) + 2.0f;
      EXPECT_FLOAT_EQ(outHost[j], expected)
          << "Mismatch at index " << j << ": expected " << expected << ", got "
          << outHost[j];
    }
  }
}

TEST_F(DriverPluginQueueTest, QueueExecuteBindsArgOverSetBytesLimit) {
  constexpr uint32_t length = 1100;
  struct LargeArg {
    uint32_t vals[length];
  };
  static_assert(sizeof(LargeArg) > 4096);

  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_runtime_bundle_t library;
    std::string fileType("msl");
    M_driver_static_bundle staticBundle{.mapped_data =
                                            M_driver_slice_from(largeArgMsl),
                                        .file_type = fileType.c_str(),
                                        .file_type_len = fileType.size()};
    M_driver_bundle_compilation_options opts{"", 0, -1};
    ASSERT_SUCCESS(bundle_load(context, &staticBundle, &opts, &library));
    std::string funcName("large_arg_copy");
    M_driver_function_t function;
    ASSERT_SUCCESS(function_load(context, library, funcName.c_str(),
                                 funcName.size(), &function));

    constexpr size_t memorySize = length * sizeof(uint32_t);
    M_driver_memory_t outMemory;
    ASSERT_SUCCESS(memory_alloc_sync(context, memorySize, &outMemory));
    auto defer = llvm::scope_exit([&]() {
      memory_free_sync(context, outMemory);
      function_unload(context, function);
      bundle_unload(context, library);
    });

    void *outPtr = nullptr;
    ASSERT_SUCCESS(memory_property(outMemory, "address", &outPtr));
    LargeArg big;
    for (uint32_t j = 0; j < length; ++j)
      big.vals[j] = 7 * j + 3;
    uint32_t lengthValue = length;
    void *args[] = {&outPtr, &big, &lengthValue};
    uint64_t argSizes[] = {sizeof(outPtr), sizeof(big), sizeof(lengthValue)};

    constexpr uint32_t blockDim = 100;
    M_driver_queue_execute_config_t config = {
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
        .config = {.gpu = {
                       .grid = {length / blockDim, 1, 1},
                       .block = {blockDim, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = nullptr,
                       .num_attributes = 0,
                   }}};
    ASSERT_SUCCESS(queue_execute(queue, function, &config, args, argSizes, 3));

    std::vector<uint32_t> outHost(length, 0);
    M_driver_memory_view fromView{outMemory, /*offset=*/0, memorySize};
    ASSERT_SUCCESS(queue_copy_from_device(queue, outHost.data(), &fromView));
    ASSERT_SUCCESS(queue_synchronize(queue));
    for (uint32_t j = 0; j < length; ++j)
      EXPECT_EQ(outHost[j], 7 * j + 3) << "Mismatch at index " << j;
  }
}

// Event/ordering contract of the queue spine at the M_driver ABI boundary.
// Oracles: is_event_ready + host reads of GPU stores via the UMA pointer
// (completion handlers are commit-ordered and hide GPU completion order).
struct DriverMetalPluginEventTest : DriverPluginQueueTest {
  static constexpr uint32_t kLength = 64;
  static constexpr uint32_t kLongIters = 30000000; // ~400ms on M5
  static constexpr uint32_t kShortIters = 1000000; // ~15ms

  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;

    for (M_driver_context_t context : contexts) {
      M_driver_runtime_bundle_t library;
      std::string fileType("msl");
      M_driver_static_bundle staticBundle{
          .mapped_data = M_driver_slice_from(controlledStoreMsl),
          .file_type = fileType.c_str(),
          .file_type_len = fileType.size()};
      M_driver_bundle_compilation_options opts{"", 0, -1};
      ASSERT_SUCCESS(bundle_load(context, &staticBundle, &opts, &library));
      libraries.push_back(library);
      std::string funcName("controlled_store");
      M_driver_function_t function;
      ASSERT_SUCCESS(function_load(context, library, funcName.c_str(),
                                   funcName.size(), &function));
      functions.push_back(function);
    }
  }

  void TearDown() override {
    for (M_driver_memory_t memory : allocations)
      memory_free_sync(owner[memory], memory);
    for (M_driver_memory_t memory : pinnedAllocations)
      memory_free_pinned(owner[memory], memory);
    for (size_t i = 0; i < libraries.size(); i++) {
      EXPECT_SUCCESS(function_unload(contexts[i], functions[i]));
      EXPECT_SUCCESS(bundle_unload(contexts[i], libraries[i]));
    }
    DriverPluginQueueTest::TearDown();
  }

  // Allocates kLength uint32 words, returns the device handle and the
  // UMA-visible host pointer ("address" is the GPU address and is not
  // host-dereferenceable); freed in TearDown.
  void allocWords(M_driver_context_t context, M_driver_memory_t *outMemory,
                  volatile uint32_t **outHost) {
    ASSERT_SUCCESS(
        memory_alloc_sync(context, kLength * sizeof(uint32_t), outMemory));
    allocations.push_back(*outMemory);
    owner[*outMemory] = context;
    void *host = nullptr;
    ASSERT_SUCCESS(memory_property(*outMemory, "host_address", &host));
    ASSERT_NE(nullptr, host);
    *outHost = static_cast<volatile uint32_t *>(host);
  }

  void allocPinnedWords(M_driver_context_t context,
                        M_driver_memory_t *outMemory, uint32_t **outHost) {
    ASSERT_SUCCESS(
        memory_alloc_pinned(context, kLength * sizeof(uint32_t), outMemory));
    pinnedAllocations.push_back(*outMemory);
    owner[*outMemory] = context;
    void *host = nullptr;
    ASSERT_SUCCESS(memory_property(*outMemory, "host_address", &host));
    ASSERT_NE(nullptr, host);
    *outHost = static_cast<uint32_t *>(host);
  }

  // Launches controlled_store: every lane spins `iters` then stores `marker`
  // into `out`. `itersMemory` must already hold the per-lane counts.
  void launchStore(M_driver_queue_t queue, M_driver_function_t function,
                   M_driver_memory_t outMemory, M_driver_memory_t itersMemory,
                   uint32_t marker) {
    void *outPtr = nullptr, *itersPtr = nullptr;
    ASSERT_SUCCESS(memory_property(outMemory, "address", &outPtr));
    ASSERT_SUCCESS(memory_property(itersMemory, "address", &itersPtr));
    uint32_t length = kLength;
    void *args[] = {&outPtr, &itersPtr, &marker, &length};
    uint64_t argSizes[] = {sizeof(outPtr), sizeof(itersPtr), sizeof(marker),
                           sizeof(length)};
    M_driver_queue_execute_config_t config = {
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
        .config = {.gpu = {
                       .grid = {1, 1, 1},
                       .block = {kLength, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = nullptr,
                       .num_attributes = 0,
                   }}};
    ASSERT_SUCCESS(queue_execute(queue, function, &config, args, argSizes, 4));
  }

  void fillIters(volatile uint32_t *host, uint32_t iters) {
    for (uint32_t i = 0; i < kLength; ++i)
      host[i] = iters;
  }

  // Polls the UMA pointer until every lane shows `marker` or the deadline
  // passes; returns whether the store became fully visible.
  bool pollStore(volatile uint32_t *host, uint32_t marker, int deadlineMs) {
    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(deadlineMs);
    while (std::chrono::steady_clock::now() < deadline) {
      bool all = true;
      for (uint32_t i = 0; i < kLength && all; ++i)
        all = (host[i] == marker);
      if (all)
        return true;
      std::this_thread::yield();
    }
    return false;
  }

  bool eventReady(M_driver_context_t context, M_driver_event_t event) {
    bool ready = false;
    EXPECT_SUCCESS(is_event_ready(context, event, &ready));
    return ready;
  }

  std::vector<M_driver_runtime_bundle_t> libraries;
  std::vector<M_driver_function_t> functions;
  std::vector<M_driver_memory_t> allocations;
  std::vector<M_driver_memory_t> pinnedAllocations;
  std::map<M_driver_memory_t, M_driver_context_t> owner;
};

// A record gathers EVERY prior op (union fan-in): recorded behind a long and
// a short launch, the event is not ready while the long one runs, and
// synchronizing it makes both outputs host-visible.
TEST_F(DriverMetalPluginEventTest, RecordEventObservesAllPriorWork) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t outLong, outShort, itersLong, itersShort;
    volatile uint32_t *outLongHost, *outShortHost, *itersLongHost,
        *itersShortHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &outShort, &outShortHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocWords(context, &itersShort, &itersShortHost);
    fillIters(itersLongHost, kLongIters);
    fillIters(itersShortHost, kShortIters);

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/1);
    launchStore(queue, functions[i], outShort, itersShort, /*marker=*/1);

    M_driver_event_t event;
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event));
    auto defer = llvm::scope_exit([&] { event_destroy(context, event); });
    ASSERT_SUCCESS(queue_record_event(queue, event));

    // The long launch is still running when we get here (record is async).
    EXPECT_FALSE(eventReady(context, event));

    ASSERT_SUCCESS(event_synchronize(context, event));
    EXPECT_TRUE(eventReady(context, event));
    EXPECT_EQ(outLongHost[0], 1u);
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
    EXPECT_EQ(outShortHost[0], 1u);
    EXPECT_EQ(outShortHost[kLength - 1], 1u);
  }
}

// A record is a fan-in point, not a barrier: an op committed after it becomes
// host-visible while the record is still pending. DISABLED: execute()'s
// useResource-everything FIXME makes hazard tracking serialize the kernels.
TEST_F(DriverMetalPluginEventTest, DISABLED_RecordEventIsNotABarrier) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t outLong, outShort, itersLong, itersShort;
    volatile uint32_t *outLongHost, *outShortHost, *itersLongHost,
        *itersShortHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &outShort, &outShortHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocWords(context, &itersShort, &itersShortHost);
    fillIters(itersLongHost, kLongIters);
    fillIters(itersShortHost, kShortIters);

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/1);

    M_driver_event_t event;
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event));
    auto defer = llvm::scope_exit([&] { event_destroy(context, event); });
    ASSERT_SUCCESS(queue_record_event(queue, event));

    launchStore(queue, functions[i], outShort, itersShort, /*marker=*/1);

    // The short op overtakes the pending record.
    EXPECT_TRUE(pollStore(outShortHost, 1, /*deadlineMs=*/2000));
    EXPECT_FALSE(eventReady(context, event));

    ASSERT_SUCCESS(event_synchronize(context, event));
    EXPECT_EQ(outLongHost[0], 1u);
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
  }
}

// Re-recording rebinds the event to the newest work: ready after the first
// record drains, pending again once re-recorded behind a long launch, and the
// second synchronize observes the second marker.
TEST_F(DriverMetalPluginEventTest, EventReRecordTracksNewWork) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t out, iters;
    volatile uint32_t *outHost, *itersHost;
    allocWords(context, &out, &outHost);
    allocWords(context, &iters, &itersHost);
    fillIters(itersHost, kLongIters);

    M_driver_event_t event;
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event));
    auto defer = llvm::scope_exit([&] { event_destroy(context, event); });

    launchStore(queue, functions[i], out, iters, /*marker=*/1);
    ASSERT_SUCCESS(queue_record_event(queue, event));
    ASSERT_SUCCESS(event_synchronize(context, event));
    EXPECT_TRUE(eventReady(context, event));
    EXPECT_EQ(outHost[kLength - 1], 1u);

    launchStore(queue, functions[i], out, iters, /*marker=*/2);
    ASSERT_SUCCESS(queue_record_event(queue, event));
    // A re-record must not stay ready off the OLD signal while the new work
    // is still running.
    EXPECT_FALSE(eventReady(context, event));

    ASSERT_SUCCESS(event_synchronize(context, event));
    EXPECT_TRUE(eventReady(context, event));
    EXPECT_EQ(outHost[0], 2u);
    EXPECT_EQ(outHost[kLength - 1], 2u);
  }
}

// queue_synchronize drains everything previously submitted, including work
// that overlapped or completed out of order, and is idempotent on an empty
// queue.
TEST_F(DriverMetalPluginEventTest, SynchronizeDrainsAllWork) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    ASSERT_SUCCESS(queue_synchronize(queue));
    ASSERT_SUCCESS(queue_synchronize(queue));

    M_driver_memory_t outLong, outShort, itersLong, itersShort;
    volatile uint32_t *outLongHost, *outShortHost, *itersLongHost,
        *itersShortHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &outShort, &outShortHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocWords(context, &itersShort, &itersShortHost);
    fillIters(itersLongHost, kLongIters);
    fillIters(itersShortHost, kShortIters);

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/1);
    launchStore(queue, functions[i], outShort, itersShort, /*marker=*/1);
    ASSERT_SUCCESS(queue_synchronize(queue));

    EXPECT_EQ(outLongHost[0], 1u);
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
    EXPECT_EQ(outShortHost[0], 1u);
    EXPECT_EQ(outShortHost[kLength - 1], 1u);
  }
}

// wait_for_events gates a SECOND queue's later work on an event recorded
// behind long work on the first queue, without blocking the host.
TEST_F(DriverMetalPluginEventTest, WaitForEventsGatesSecondQueue) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queueA = queues[i];

    M_driver_queue_t queueB;
    ASSERT_SUCCESS(queue_create(context, &queueB));
    auto deferQ = llvm::scope_exit([&] { queue_destroy(context, queueB); });

    M_driver_memory_t outLong, itersLong;
    volatile uint32_t *outLongHost, *itersLongHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    fillIters(itersLongHost, kLongIters);

    launchStore(queueA, functions[i], outLong, itersLong, /*marker=*/1);
    M_driver_event_t eventA;
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &eventA));
    auto deferA = llvm::scope_exit([&] { event_destroy(context, eventA); });
    ASSERT_SUCCESS(queue_record_event(queueA, eventA));

    ASSERT_SUCCESS(queue_wait_for_events(queueB, &eventA, 1));
    M_driver_event_t probeB;
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &probeB));
    auto deferB = llvm::scope_exit([&] { event_destroy(context, probeB); });
    ASSERT_SUCCESS(queue_record_event(queueB, probeB));

    // B's probe is pending while A's long launch runs.
    EXPECT_FALSE(eventReady(context, probeB));

    ASSERT_SUCCESS(event_synchronize(context, probeB));
    EXPECT_EQ(outLongHost[0], 1u);
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
  }
}

// Plain events signpost; the CPU-visible probe is the host-side oracle.
TEST_F(DriverMetalPluginEventTest, SignpostRecordGatesSecondQueue) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queueA = queues[i];

    M_driver_queue_t queueB;
    ASSERT_SUCCESS(queue_create(context, &queueB));
    auto deferQ = llvm::scope_exit([&] { queue_destroy(context, queueB); });

    M_driver_memory_t outLong, itersLong;
    volatile uint32_t *outLongHost, *itersLongHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    fillIters(itersLongHost, kLongIters);

    launchStore(queueA, functions[i], outLong, itersLong, /*marker=*/1);
    M_driver_event_t eventA;
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &eventA));
    auto deferA = llvm::scope_exit([&] { event_destroy(context, eventA); });
    ASSERT_SUCCESS(queue_record_event(queueA, eventA));

    ASSERT_SUCCESS(queue_wait_for_events(queueB, &eventA, 1));
    M_driver_event_t probeB;
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &probeB));
    auto deferB = llvm::scope_exit([&] { event_destroy(context, probeB); });
    ASSERT_SUCCESS(queue_record_event(queueB, probeB));

    EXPECT_FALSE(eventReady(context, probeB));
    ASSERT_SUCCESS(event_synchronize(context, probeB));
    EXPECT_EQ(outLongHost[0], 1u);
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
  }
}

// C waits on B's signpost; B's op waited on A's.
TEST_F(DriverMetalPluginEventTest, SignpostChainsThroughCarriedWait) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queueA = queues[i];

    M_driver_queue_t queueB, queueC;
    ASSERT_SUCCESS(queue_create(context, &queueB));
    auto deferQB = llvm::scope_exit([&] { queue_destroy(context, queueB); });
    ASSERT_SUCCESS(queue_create(context, &queueC));
    auto deferQC = llvm::scope_exit([&] { queue_destroy(context, queueC); });

    M_driver_memory_t outLong, itersLong, outB, itersB;
    volatile uint32_t *outLongHost, *itersLongHost, *outBHost, *itersBHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocWords(context, &outB, &outBHost);
    allocWords(context, &itersB, &itersBHost);
    fillIters(itersLongHost, kLongIters);
    fillIters(itersBHost, 1);

    launchStore(queueA, functions[i], outLong, itersLong, /*marker=*/1);
    M_driver_event_t eventA, eventB, probeC;
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &eventA));
    auto deferA = llvm::scope_exit([&] { event_destroy(context, eventA); });
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &eventB));
    auto deferB = llvm::scope_exit([&] { event_destroy(context, eventB); });
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &probeC));
    auto deferC = llvm::scope_exit([&] { event_destroy(context, probeC); });

    ASSERT_SUCCESS(queue_record_event(queueA, eventA));
    ASSERT_SUCCESS(queue_wait_for_events(queueB, &eventA, 1));
    launchStore(queueB, functions[i], outB, itersB, /*marker=*/5);
    ASSERT_SUCCESS(queue_record_event(queueB, eventB));
    ASSERT_SUCCESS(queue_wait_for_events(queueC, &eventB, 1));
    ASSERT_SUCCESS(queue_record_event(queueC, probeC));

    EXPECT_FALSE(eventReady(context, probeC));
    ASSERT_SUCCESS(event_synchronize(context, probeC));
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
    EXPECT_EQ(outBHost[kLength - 1], 5u);
  }
}

// Covers the fallback: a wait no command buffer carried is not on the timeline.
TEST_F(DriverMetalPluginEventTest, RecordAfterUncarriedWaitIsNotEarly) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queueA = queues[i];

    M_driver_queue_t queueB, queueC;
    ASSERT_SUCCESS(queue_create(context, &queueB));
    auto deferQB = llvm::scope_exit([&] { queue_destroy(context, queueB); });
    ASSERT_SUCCESS(queue_create(context, &queueC));
    auto deferQC = llvm::scope_exit([&] { queue_destroy(context, queueC); });

    M_driver_memory_t outLong, itersLong;
    volatile uint32_t *outLongHost, *itersLongHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    fillIters(itersLongHost, kLongIters);

    launchStore(queueA, functions[i], outLong, itersLong, /*marker=*/1);
    M_driver_event_t eventA, eventB, probeC;
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &eventA));
    auto deferA = llvm::scope_exit([&] { event_destroy(context, eventA); });
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &eventB));
    auto deferB = llvm::scope_exit([&] { event_destroy(context, eventB); });
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &probeC));
    auto deferC = llvm::scope_exit([&] { event_destroy(context, probeC); });

    ASSERT_SUCCESS(queue_record_event(queueA, eventA));
    ASSERT_SUCCESS(queue_wait_for_events(queueB, &eventA, 1));
    ASSERT_SUCCESS(queue_record_event(queueB, eventB));
    ASSERT_SUCCESS(queue_wait_for_events(queueC, &eventB, 1));
    ASSERT_SUCCESS(queue_record_event(queueC, probeC));

    EXPECT_FALSE(eventReady(context, probeC));
    ASSERT_SUCCESS(event_synchronize(context, probeC));
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
  }
}

TEST_F(DriverMetalPluginEventTest, SignpostBeforeAnyWorkIsComplete) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queueA = queues[i];

    M_driver_queue_t queueB;
    ASSERT_SUCCESS(queue_create(context, &queueB));
    auto deferQ = llvm::scope_exit([&] { queue_destroy(context, queueB); });

    M_driver_event_t eventB, probeA;
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &eventB));
    auto deferB = llvm::scope_exit([&] { event_destroy(context, eventB); });
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &probeA));
    auto deferA = llvm::scope_exit([&] { event_destroy(context, probeA); });

    ASSERT_SUCCESS(queue_record_event(queueB, eventB));
    ASSERT_SUCCESS(queue_wait_for_events(queueA, &eventB, 1));
    ASSERT_SUCCESS(queue_record_event(queueA, probeA));
    ASSERT_SUCCESS(event_synchronize(context, probeA));
    EXPECT_TRUE(eventReady(context, probeA));
  }
}

// Covers the fallback: foreign command buffers are not on the timeline.
TEST_F(DriverMetalPluginEventTest, RecordAfterForeignWorkIsNotEarly) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queueA = queues[i];

    M_driver_queue_t queueB;
    ASSERT_SUCCESS(queue_create(context, &queueB));
    auto deferQ = llvm::scope_exit([&] { queue_destroy(context, queueB); });

    uint64_t handle = 0;
    ASSERT_SUCCESS(
        queue_property(queueB, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE, &handle));
    auto *native = reinterpret_cast<MTL::CommandQueue *>(handle);
    NS::SharedPtr<MTL::SharedEvent> gate =
        NS::TransferPtr(native->device()->newSharedEvent());
    NS::SharedPtr<MTL::SharedEvent> parked =
        NS::TransferPtr(native->device()->newSharedEvent());
    ASSERT_TRUE(gate);
    ASSERT_TRUE(parked);
    // A still-gated queue would hang queue_destroy.
    auto openGate = llvm::scope_exit([&] { gate->setSignaledValue(1); });
    MTL::CommandBuffer *foreign = native->commandBuffer();
    ASSERT_NE(foreign, nullptr);
    foreign->encodeSignalEvent(parked.get(), 1);
    foreign->encodeWait(gate.get(), 1);
    foreign->commit();
    // queueB's GPU timeline is now held at the gate.
    ASSERT_TRUE(parked->waitUntilSignaledValue(1, /*milliseconds=*/10000));

    M_driver_event_t eventB, reachedA, probeA;
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &eventB));
    auto deferB = llvm::scope_exit([&] { event_destroy(context, eventB); });
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &reachedA));
    auto deferReached =
        llvm::scope_exit([&] { event_destroy(context, reachedA); });
    ASSERT_SUCCESS(
        event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &probeA));
    auto deferA = llvm::scope_exit([&] { event_destroy(context, probeA); });

    ASSERT_SUCCESS(queue_record_event(queueB, eventB));
    ASSERT_SUCCESS(queue_record_event(queueA, reachedA));
    ASSERT_SUCCESS(queue_wait_for_events(queueA, &eventB, 1));
    ASSERT_SUCCESS(queue_record_event(queueA, probeA));

    // queueA has run up to its wait and the GPU cannot pass the gate, so
    // `probeA` completes only if the plugin marked `eventB` complete early.
    ASSERT_TRUE(completesWithin(context, reachedA))
        << "queueA did not reach its wait";
    EXPECT_TRUE(stillPendingAfter(context, probeA));
    gate->setSignaledValue(1);
    ASSERT_SUCCESS(event_synchronize(context, probeA));
    EXPECT_TRUE(eventReady(context, probeA));
  }
}

// A pinned-host copy is enqueued like cuMemcpyHtoDAsync: the call returns while
// earlier work still runs, and the data lands once the queue drains.
TEST_F(DriverMetalPluginEventTest, PinnedCopyToDeviceDoesNotBlock) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t outLong, itersLong, dst, src;
    volatile uint32_t *outLongHost, *itersLongHost, *dstHost;
    uint32_t *srcHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocWords(context, &dst, &dstHost);
    allocPinnedWords(context, &src, &srcHost);
    fillIters(itersLongHost, kLongIters);
    for (uint32_t j = 0; j < kLength; ++j)
      srcHost[j] = 100 + j;

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/1);
    M_driver_memory_view dstView{dst, /*offset=*/0, kLength * sizeof(uint32_t)};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &dstView, srcHost));
    EXPECT_NE(outLongHost[kLength - 1], 1u)
        << "copy_to_device from pinned memory waited for prior work";

    ASSERT_SUCCESS(queue_synchronize(queue));
    for (uint32_t j = 0; j < kLength; ++j)
      ASSERT_EQ(dstHost[j], 100 + j) << "index " << j;
  }
}

// A pinned-host readback is enqueued like cuMemcpyDtoHAsync, ordered after the
// kernel that produces its source.
TEST_F(DriverMetalPluginEventTest, PinnedCopyFromDeviceDoesNotBlock) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t outLong, itersLong, dst;
    volatile uint32_t *outLongHost, *itersLongHost;
    uint32_t *dstHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocPinnedWords(context, &dst, &dstHost);
    fillIters(itersLongHost, kLongIters);
    for (uint32_t j = 0; j < kLength; ++j)
      dstHost[j] = 0;

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/7);
    M_driver_memory_view srcView{outLong, /*offset=*/0,
                                 kLength * sizeof(uint32_t)};
    ASSERT_SUCCESS(queue_copy_from_device(queue, dstHost, &srcView));
    EXPECT_NE(outLongHost[kLength - 1], 7u)
        << "copy_from_device into pinned memory waited for prior work";

    ASSERT_SUCCESS(queue_synchronize(queue));
    for (uint32_t j = 0; j < kLength; ++j)
      ASSERT_EQ(dstHost[j], 7u) << "index " << j;
  }
}

// An interior pointer into a pinned allocation resolves to that allocation, not
// to the pageable fallback.
TEST_F(DriverMetalPluginEventTest, PinnedSubRangeCopyDoesNotBlock) {
  static constexpr uint32_t kSkip = 16;
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t outLong, itersLong, dst, src;
    volatile uint32_t *outLongHost, *itersLongHost, *dstHost;
    uint32_t *srcHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocWords(context, &dst, &dstHost);
    allocPinnedWords(context, &src, &srcHost);
    fillIters(itersLongHost, kLongIters);
    for (uint32_t j = 0; j < kLength; ++j) {
      srcHost[j] = 100 + j;
      dstHost[j] = 0;
    }

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/1);
    M_driver_memory_view dstView{dst, /*offset=*/kSkip * sizeof(uint32_t),
                                 (kLength - kSkip) * sizeof(uint32_t)};
    ASSERT_SUCCESS(queue_copy_to_device(queue, &dstView, srcHost + kSkip));
    EXPECT_NE(outLongHost[kLength - 1], 1u)
        << "copy_to_device from a pinned sub-range waited for prior work";

    ASSERT_SUCCESS(queue_synchronize(queue));
    for (uint32_t j = 0; j < kSkip; ++j)
      ASSERT_EQ(dstHost[j], 0u) << "index " << j;
    for (uint32_t j = kSkip; j < kLength; ++j)
      ASSERT_EQ(dstHost[j], 100 + j) << "index " << j;
  }
}

// Pageable copies stay synchronous, as cuMemcpyHtoDAsync / cuMemcpyDtoHAsync
// are for pageable memory: each waits for prior work before returning.
TEST_F(DriverMetalPluginEventTest, PageableCopiesWaitForPriorWork) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t outLong, itersLong, dst;
    volatile uint32_t *outLongHost, *itersLongHost, *dstHost;
    allocWords(context, &outLong, &outLongHost);
    allocWords(context, &itersLong, &itersLongHost);
    allocWords(context, &dst, &dstHost);
    fillIters(itersLongHost, kLongIters);
    std::vector<uint32_t> pageable(kLength, 5);
    M_driver_memory_view dstView{dst, /*offset=*/0, kLength * sizeof(uint32_t)};

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/1);
    ASSERT_SUCCESS(queue_copy_to_device(queue, &dstView, pageable.data()));
    EXPECT_EQ(outLongHost[kLength - 1], 1u);
    EXPECT_EQ(dstHost[kLength - 1], 5u);

    launchStore(queue, functions[i], outLong, itersLong, /*marker=*/2);
    M_driver_memory_view srcView{outLong, /*offset=*/0,
                                 kLength * sizeof(uint32_t)};
    ASSERT_SUCCESS(queue_copy_from_device(queue, pageable.data(), &srcView));
    EXPECT_EQ(pageable[0], 2u);
    EXPECT_EQ(pageable[kLength - 1], 2u);
  }
}

TEST_F(DriverPluginQueueTest, AsyncAllocNullArgs) {
  EXPECT_SUCCESS(memory_free_async(queues[0], nullptr));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_QUEUE, memory_free_async(nullptr, nullptr));
  M_driver_memory_t unused = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_QUEUE, memory_alloc_async(nullptr, 8, &unused));
}

// A buffer belongs to the context that allocated it. A free through another
// context fails and leaves the buffer to its owner.
TEST_F(DriverPluginQueueTest, FreeOnOtherContextFails) {
  M_driver_context_t other = nullptr;
  ASSERT_SUCCESS(context_create(devices[0], &other));
  auto destroyOther = llvm::scope_exit([&] { context_destroy(other); });
  M_driver_queue_t otherQueue = nullptr;
  ASSERT_SUCCESS(queue_create(other, &otherQueue));
  auto destroyOtherQueue =
      llvm::scope_exit([&] { queue_destroy(other, otherQueue); });

  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 256, &memory));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY, memory_free_sync(other, memory));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY, memory_free_async(otherQueue, memory));
  ASSERT_SUCCESS(memory_free_async(queues[0], memory));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
}

// free_async is queue-ordered: it returns while a launch that reads the buffer
// is still running, and that launch still completes.
TEST_F(DriverMetalPluginEventTest, FreeAsyncWaitsForPriorWork) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t out;
    volatile uint32_t *outHost;
    allocWords(context, &out, &outHost);

    M_driver_memory_t iters = nullptr;
    ASSERT_SUCCESS(
        memory_alloc_async(queue, kLength * sizeof(uint32_t), &iters));
    void *itersHost = nullptr;
    ASSERT_SUCCESS(memory_property(iters, "host_address", &itersHost));
    fillIters(static_cast<volatile uint32_t *>(itersHost), kLongIters);

    launchStore(queue, functions[i], out, iters, /*marker=*/5);
    ASSERT_SUCCESS(memory_free_async(queue, iters));
    EXPECT_NE(outHost[0], 5u) << "free_async must not drain the queue";

    ASSERT_SUCCESS(queue_synchronize(queue));
    EXPECT_EQ(outHost[0], 5u);
    EXPECT_EQ(outHost[kLength - 1], 5u);
  }
}

// A queue signal behind a long kernel lands only after the kernel's stores,
// and once the host loads the value it sees every store without a sync.
TEST_F(DriverMetalPluginEventTest, QueueSignalPublishesKernelWrites) {
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t out, iters;
    volatile uint32_t *outHost, *itersHost;
    allocWords(context, &out, &outHost);
    allocWords(context, &iters, &itersHost);
    fillIters(itersHost, kLongIters);

    M_driver_flag_t timeline = nullptr;
    ASSERT_SUCCESS(flag_create(context, &timeline));
    auto destroyFlag = llvm::scope_exit([&] {
      EXPECT_SUCCESS(queue_synchronize(queue));
      EXPECT_SUCCESS(flag_destroy(context, timeline));
    });

    launchStore(queue, functions[i], out, iters, /*marker=*/7);
    ASSERT_SUCCESS(queue_signal_flag(queue, timeline, 1));

    uint64_t value = 1;
    ASSERT_SUCCESS(flag_load(timeline, &value));
    EXPECT_EQ(value, 0u) << "the signal landed while the kernel ran";

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    do {
      ASSERT_SUCCESS(flag_load(timeline, &value));
    } while (value < 1 && std::chrono::steady_clock::now() < deadline);
    ASSERT_EQ(value, 1u) << "the signal did not land";
    for (uint32_t lane = 0; lane < kLength; ++lane)
      ASSERT_EQ(outHost[lane], 7u) << "lane " << lane;
  }
}

// There is never a second Apple GPU to copy from.
TEST_F(DriverPluginQueueTest, PeerCopyIsUnsupported) {
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 64, &memory));
  auto defer = llvm::scope_exit([&] { memory_free_sync(contexts[0], memory); });
  M_driver_memory_view view{memory, /*offset=*/0, 64};
  EXPECT_EQ(M_DRIVER_STATUS_UNSUPPORTED,
            copy_inter_device_sync(contexts[0], &view, &view, contexts[0]));
  EXPECT_EQ(M_DRIVER_STATUS_UNSUPPORTED,
            queue_copy_inter_device(queues[0], &view, &view, contexts[0]));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_QUEUE,
            queue_copy_inter_device(nullptr, &view, &view, contexts[0]));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT,
            copy_inter_device_sync(nullptr, &view, &view, contexts[0]));
}

namespace {
struct TraceCapture {
  M_driver_trace_capture_start_func_ptr_t start;
  M_driver_trace_capture_stop_func_ptr_t stop;
};

TraceCapture lookupCapture(void *soHandle) {
  return {(M_driver_trace_capture_start_func_ptr_t)dlsym(
              soHandle, "M_driver_trace_capture_start"),
          (M_driver_trace_capture_stop_func_ptr_t)dlsym(
              soHandle, "M_driver_trace_capture_stop")};
}

// Metal reads MTL_CAPTURE_ENABLED when the process launches, so a test can
// only check which mode it was started in.
bool captureEnabled() {
  const char *value = std::getenv("MTL_CAPTURE_ENABLED");
  return value != nullptr && std::string(value) == "1";
}

std::string capturePath(const char *name) {
  const char *dir = std::getenv("TEST_TMPDIR");
  return std::string(dir ? dir : "/tmp") + "/" + name + ".gputrace";
}
} // namespace

TEST_F(DriverPluginQueueTest, TraceCaptureUnsupportedWithoutEnv) {
  if (captureEnabled())
    GTEST_SKIP() << "MTL_CAPTURE_ENABLED=1 is set";
  TraceCapture capture = lookupCapture(soHandle);
  ASSERT_NE(capture.start, nullptr);
  ASSERT_NE(capture.stop, nullptr);
  EXPECT_EQ(M_DRIVER_STATUS_UNSUPPORTED,
            capture.start(contexts[0], capturePath("unsupported").c_str()));
  EXPECT_NE(M_DRIVER_STATUS_SUCCESS, capture.stop(contexts[0]));
}

// A capture around a synchronized copy writes a trace document, and only the
// context that started it can stop it.
TEST_F(DriverPluginQueueTest, TraceCaptureWritesTrace) {
  if (!captureEnabled())
    GTEST_SKIP() << "capture needs MTL_CAPTURE_ENABLED=1 at launch";
  TraceCapture capture = lookupCapture(soHandle);
  ASSERT_NE(capture.start, nullptr);

  M_driver_context_t other = nullptr;
  ASSERT_SUCCESS(context_create(devices[0], &other));
  auto destroyOther = llvm::scope_exit([&] { context_destroy(other); });

  std::string path = capturePath("round_trip");
  std::filesystem::remove_all(path);
  ASSERT_SUCCESS(capture.start(contexts[0], path.c_str()));
  EXPECT_NE(M_DRIVER_STATUS_SUCCESS, capture.start(other, path.c_str()));

  M_driver_memory_t src = nullptr, dst = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 256, &src));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 256, &dst));
  M_driver_memory_view srcView{src, /*offset=*/0, 256};
  M_driver_memory_view dstView{dst, /*offset=*/0, 256};
  ASSERT_SUCCESS(queue_copy_intra_device(queues[0], &dstView, &srcView));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));

  EXPECT_NE(M_DRIVER_STATUS_SUCCESS, capture.stop(other));
  ASSERT_SUCCESS(capture.stop(contexts[0]));
  EXPECT_NE(M_DRIVER_STATUS_SUCCESS, capture.stop(contexts[0]));
  EXPECT_TRUE(std::filesystem::exists(path)) << path;

  memory_free_sync(contexts[0], src);
  memory_free_sync(contexts[0], dst);
}

// Destroying the context that owns a capture ends it, so another context can
// start the next one.
TEST_F(DriverPluginQueueTest, TraceCaptureEndsWithOwnerContext) {
  if (!captureEnabled())
    GTEST_SKIP() << "capture needs MTL_CAPTURE_ENABLED=1 at launch";
  TraceCapture capture = lookupCapture(soHandle);
  ASSERT_NE(capture.start, nullptr);

  M_driver_context_t owner = nullptr;
  ASSERT_SUCCESS(context_create(devices[0], &owner));
  std::string ownerPath = capturePath("destroyed_owner");
  std::filesystem::remove_all(ownerPath);
  ASSERT_SUCCESS(capture.start(owner, ownerPath.c_str()));
  ASSERT_SUCCESS(context_destroy(owner));

  std::string path = capturePath("after_owner");
  std::filesystem::remove_all(path);
  ASSERT_SUCCESS(capture.start(contexts[0], path.c_str()));
  EXPECT_SUCCESS(capture.stop(contexts[0]));
}

TEST_F(DriverPluginDeviceTest, ReportsFlagConditions) {
  auto conditions = reinterpret_cast<M_driver_flag_conditions_func_ptr_t>(
      dlsym(soHandle, "M_driver_flag_conditions"));
  ASSERT_NE(conditions, nullptr);
  for (M_driver_device_t device : devices) {
    uint32_t mask = 0;
    ASSERT_SUCCESS(conditions(device, &mask));
    EXPECT_EQ(mask, uint32_t{M_DRIVER_FLAG_CONDITION_GEQ});
  }
}

// Flag behavior the HAL leaves undefined on other plugins.
struct DriverMetalPluginFlagTest : DriverPluginQueueTest {
  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure())
      return;
    create = reinterpret_cast<M_driver_flag_create_func_ptr_t>(
        dlsym(soHandle, "M_driver_flag_create"));
    destroyFlag = reinterpret_cast<M_driver_flag_destroy_func_ptr_t>(
        dlsym(soHandle, "M_driver_flag_destroy"));
    signal = reinterpret_cast<M_driver_flag_signal_func_ptr_t>(
        dlsym(soHandle, "M_driver_flag_signal"));
    load = reinterpret_cast<M_driver_flag_load_func_ptr_t>(
        dlsym(soHandle, "M_driver_flag_load"));
    wait = reinterpret_cast<M_driver_queue_wait_flag_func_ptr_t>(
        dlsym(soHandle, "M_driver_queue_wait_flag"));
    ASSERT_TRUE(create && destroyFlag && signal && load && wait);
  }

  M_driver_flag_create_func_ptr_t create = nullptr;
  M_driver_flag_destroy_func_ptr_t destroyFlag = nullptr;
  M_driver_flag_signal_func_ptr_t signal = nullptr;
  M_driver_flag_load_func_ptr_t load = nullptr;
  M_driver_queue_wait_flag_func_ptr_t wait = nullptr;
};

// An `MTLSharedEvent` cannot decrease, so a lower signal is rejected.
TEST_F(DriverMetalPluginFlagTest, FlagSignalLowerRejected) {
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(create(contexts[0], &flag));
  ASSERT_SUCCESS(signal(flag, 5));
  EXPECT_EQ(signal(flag, 4), M_DRIVER_STATUS_INVALID_ARG);
  uint64_t value = 0;
  ASSERT_SUCCESS(load(flag, &value));
  EXPECT_EQ(value, 5u);
  EXPECT_SUCCESS(signal(flag, 5));
  EXPECT_SUCCESS(destroyFlag(contexts[0], flag));
}

// An `MTLSharedEvent` cannot decrease, so a queue signal below the value the
// flag already holds is rejected when it is enqueued.
TEST_F(DriverMetalPluginFlagTest, QueueSignalLowerRejected) {
  M_driver_flag_t flag = nullptr;
  ASSERT_SUCCESS(create(contexts[0], &flag));
  ASSERT_SUCCESS(queue_signal_flag(queues[0], flag, 5));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_EQ(queue_signal_flag(queues[0], flag, 4), M_DRIVER_STATUS_INVALID_ARG);
  uint64_t value = 0;
  ASSERT_SUCCESS(load(flag, &value));
  EXPECT_EQ(value, 5u);
  EXPECT_SUCCESS(destroyFlag(contexts[0], flag));
}

// The command buffer holds its own reference to the event, so a flag can go
// before a queue signal of it runs.
TEST_F(DriverMetalPluginFlagTest, FlagDestroyWithQueuedSignal) {
  for (int i = 0; i < 100; ++i) {
    M_driver_flag_t flag = nullptr;
    ASSERT_SUCCESS(create(contexts[0], &flag));
    ASSERT_SUCCESS(queue_signal_flag(queues[0], flag, 1));
    ASSERT_SUCCESS(destroyFlag(contexts[0], flag));
  }
  ASSERT_SUCCESS(queue_synchronize(queues[0]));
}

// The queue holds its own reference to the event, so a flag can go before the
// wait on it drains.
TEST_F(DriverMetalPluginFlagTest, FlagDestroyWithQueuedWait) {
  for (int i = 0; i < 100; ++i) {
    M_driver_flag_t flag = nullptr;
    ASSERT_SUCCESS(create(contexts[0], &flag));
    ASSERT_SUCCESS(wait(queues[0], flag, 1, M_DRIVER_FLAG_CONDITION_GEQ));
    ASSERT_SUCCESS(signal(flag, 1));
    ASSERT_SUCCESS(destroyFlag(contexts[0], flag));
    ASSERT_SUCCESS(queue_synchronize(queues[0]));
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
    EXPECT_EQ(reachable, true);
  }
}

TEST_F(DriverPluginContextTest, WrapResolvesGPUAndHostAddresses) {
  constexpr uint64_t kSize = 256;
  M_driver_context_t owner = contexts[0];
  M_driver_memory_t base = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(owner, kSize, &base));
  auto freeBase = llvm::scope_exit([&] { memory_free_sync(owner, base); });
  uint64_t address = 0;
  ASSERT_SUCCESS(
      memory_property(base, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
  uint8_t *host = nullptr;
  ASSERT_SUCCESS(
      memory_property(base, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS, &host));

  M_driver_memory_t wrapped = nullptr;
  ASSERT_SUCCESS(memory_wrap(owner, address + 16, kSize - 16,
                             /*owning=*/false, &wrapped));
  EXPECT_SUCCESS(memory_free_sync(owner, wrapped));
  ASSERT_SUCCESS(memory_wrap(owner, reinterpret_cast<uint64_t>(host + 16),
                             kSize - 16, /*owning=*/false, &wrapped));
  uint64_t wrappedAddress = 0;
  ASSERT_SUCCESS(memory_property(wrapped, M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                                 &wrappedAddress));
  EXPECT_EQ(wrappedAddress, address + 16);
  EXPECT_SUCCESS(memory_free_sync(owner, wrapped));
}

TEST_F(DriverPluginContextTest, WrapRejectsFreedGPUAddress) {
  constexpr uint64_t kSize = 256;
  M_driver_context_t owner = contexts[0];
  M_driver_memory_t freed = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(owner, kSize, &freed));
  uint64_t address = 0;
  ASSERT_SUCCESS(
      memory_property(freed, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
  ASSERT_SUCCESS(memory_free_sync(owner, freed));

  M_driver_memory_t wrapped = nullptr;
  EXPECT_NE(
      memory_wrap(owner, address + 16, kSize - 16, /*owning=*/false, &wrapped),
      M_DRIVER_STATUS_SUCCESS);
}

static std::string printMsl = R"MSL(
#include <metal_logging>
#include <metal_stdlib>
using namespace metal;

kernel void print_marker(uint tid [[thread_position_in_grid]])
{
    if (tid == 0)
        os_log_default.log("device_print_marker\n");
}
)MSL";

namespace {
struct DevicePrint {
  M_driver_device_print_set_enabled_func_ptr_t setEnabled;
  M_driver_device_print_is_enabled_func_ptr_t isEnabled;
};

DevicePrint lookupDevicePrint(void *soHandle) {
  return {(M_driver_device_print_set_enabled_func_ptr_t)dlsym(
              soHandle, "M_driver_device_print_set_enabled"),
          (M_driver_device_print_is_enabled_func_ptr_t)dlsym(
              soHandle, "M_driver_device_print_is_enabled")};
}

M_driver_static_bundle printBundle() {
  static const std::string fileType("msl");
  return {.mapped_data = M_driver_slice_from(printMsl),
          .file_type = fileType.c_str(),
          .file_type_len = fileType.size()};
}

M_driver_queue_execute_config_t singleThreadConfig = {
    .mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU,
    .config = {.gpu = {
                   .grid = {1, 1, 1},
                   .block = {1, 1, 1},
                   .shared_mem_bytes = 0,
                   .attributes = nullptr,
                   .num_attributes = 0,
               }}};
} // namespace

// Kernels launched during a trace capture drop their print output, on every
// context of the device and not only the one that owns the capture: creating
// the log state that print needs would discard the capture. This test never
// creates one, so later capture tests in the process still run.
TEST_F(DriverPluginQueueTest, TraceCaptureDropsDevicePrint) {
  if (!captureEnabled())
    GTEST_SKIP() << "capture needs MTL_CAPTURE_ENABLED=1 at launch";
  TraceCapture capture = lookupCapture(soHandle);
  DevicePrint print = lookupDevicePrint(soHandle);
  ASSERT_NE(capture.start, nullptr);
  ASSERT_NE(capture.stop, nullptr);
  ASSERT_NE(print.setEnabled, nullptr);
  ASSERT_NE(print.isEnabled, nullptr);

  M_driver_context_t other = nullptr;
  ASSERT_SUCCESS(context_create(devices[0], &other));
  M_driver_queue_t otherQueue = nullptr;
  auto destroyOther = llvm::scope_exit([&]() {
    if (otherQueue)
      queue_destroy(other, otherQueue);
    context_destroy(other);
  });
  ASSERT_SUCCESS(queue_create(other, &otherQueue));

  std::vector<std::pair<M_driver_context_t, M_driver_queue_t>> targets = {
      {contexts[0], queues[0]}, {other, otherQueue}};
  std::vector<std::pair<M_driver_runtime_bundle_t, M_driver_function_t>>
      kernels(targets.size(), {nullptr, nullptr});
  std::string path = capturePath("print_dropped");
  std::filesystem::remove_all(path);
  bool wasEnabled = false;
  ASSERT_SUCCESS(print.isEnabled(contexts[0], &wasEnabled));
  auto restore = llvm::scope_exit([&]() {
    capture.stop(contexts[0]);
    for (size_t i = 0; i < targets.size(); i++) {
      if (kernels[i].second)
        function_unload(targets[i].first, kernels[i].second);
      if (kernels[i].first)
        bundle_unload(targets[i].first, kernels[i].first);
    }
    print.setEnabled(contexts[0], wasEnabled);
    std::filesystem::remove_all(path);
  });

  M_driver_static_bundle bundle = printBundle();
  M_driver_bundle_compilation_options opts{"", 0, -1};
  std::string funcName("print_marker");
  for (size_t i = 0; i < targets.size(); i++) {
    ASSERT_SUCCESS(print.setEnabled(targets[i].first, true));
    ASSERT_SUCCESS(
        bundle_load(targets[i].first, &bundle, &opts, &kernels[i].first));
    ASSERT_SUCCESS(function_load(targets[i].first, kernels[i].first,
                                 funcName.c_str(), funcName.size(),
                                 &kernels[i].second));
  }

  ASSERT_SUCCESS(capture.start(contexts[0], path.c_str()));
  testing::internal::CaptureStdout();
  for (size_t i = 0; i < targets.size(); i++) {
    EXPECT_SUCCESS(queue_execute(targets[i].second, kernels[i].second,
                                 &singleThreadConfig, nullptr, nullptr,
                                 /*num_args=*/0));
    EXPECT_SUCCESS(queue_synchronize(targets[i].second));
  }
  std::string output = testing::internal::GetCapturedStdout();
  ASSERT_SUCCESS(capture.stop(contexts[0]));
  EXPECT_EQ(output.find("device_print_marker"), std::string::npos)
      << "kernel print reached stdout during a capture";
  EXPECT_TRUE(std::filesystem::exists(path))
      << "a launch with print on discarded the capture";
}

// Kernel `print` reaches the host's stdout while device print is on and is
// dropped once the extension turns it off.
TEST_F(DriverPluginQueueTest, DevicePrintReachesHostStdout) {
  DevicePrint print = lookupDevicePrint(soHandle);
  ASSERT_NE(print.setEnabled, nullptr);
  ASSERT_NE(print.isEnabled, nullptr);

  for (size_t i = 0; i < contexts.size(); i++) {
    bool enabled = false;
    ASSERT_SUCCESS(print.isEnabled(contexts[i], &enabled));
    EXPECT_TRUE(enabled);
  }
  if (captureEnabled())
    GTEST_SKIP() << "a printing launch would refuse every later capture in "
                    "this process";

  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_runtime_bundle_t library;
    M_driver_static_bundle bundle = printBundle();
    M_driver_bundle_compilation_options opts{"", 0, -1};
    ASSERT_SUCCESS(bundle_load(context, &bundle, &opts, &library));
    std::string funcName("print_marker");
    M_driver_function_t function;
    ASSERT_SUCCESS(function_load(context, library, funcName.c_str(),
                                 funcName.size(), &function));
    auto defer = llvm::scope_exit([&]() {
      print.setEnabled(context, true);
      function_unload(context, function);
      bundle_unload(context, library);
    });

    auto launchAndCapture = [&]() {
      testing::internal::CaptureStdout();
      EXPECT_SUCCESS(queue_execute(queue, function, &singleThreadConfig,
                                   nullptr, nullptr, /*num_args=*/0));
      EXPECT_SUCCESS(queue_synchronize(queue));
      return testing::internal::GetCapturedStdout();
    };

    std::string output = launchAndCapture();
    EXPECT_NE(output.find("device_print_marker"), std::string::npos)
        << "kernel print did not reach stdout; got: " << output;

    ASSERT_SUCCESS(print.setEnabled(context, false));
    bool enabled = true;
    ASSERT_SUCCESS(print.isEnabled(context, &enabled));
    EXPECT_FALSE(enabled);
    output = launchAndCapture();
    EXPECT_EQ(output.find("device_print_marker"), std::string::npos)
        << "kernel print reached stdout while disabled; got: " << output;
  }
}

static std::string quietMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void quiet_marker(uint tid [[thread_position_in_grid]]) {}
)MSL";

// A kernel that cannot print launches without a log state even while print is
// on, so a later capture in the process still starts.
TEST_F(DriverPluginQueueTest, NonPrintingLaunchKeepsCaptureAvailable) {
  if (!captureEnabled())
    GTEST_SKIP() << "capture needs MTL_CAPTURE_ENABLED=1 at launch";
  TraceCapture capture = lookupCapture(soHandle);
  DevicePrint print = lookupDevicePrint(soHandle);
  ASSERT_NE(capture.start, nullptr);
  ASSERT_NE(capture.stop, nullptr);
  ASSERT_NE(print.setEnabled, nullptr);
  ASSERT_NE(print.isEnabled, nullptr);

  M_driver_context_t context = contexts[0];
  bool wasEnabled = false;
  ASSERT_SUCCESS(print.isEnabled(context, &wasEnabled));
  M_driver_runtime_bundle_t library = nullptr;
  M_driver_function_t function = nullptr;
  std::string path = capturePath("after_quiet_launch");
  std::filesystem::remove_all(path);
  auto restore = llvm::scope_exit([&]() {
    capture.stop(context);
    if (function)
      function_unload(context, function);
    if (library)
      bundle_unload(context, library);
    print.setEnabled(context, wasEnabled);
    std::filesystem::remove_all(path);
  });

  static const std::string fileType("msl");
  M_driver_static_bundle bundle{.mapped_data = M_driver_slice_from(quietMsl),
                                .file_type = fileType.c_str(),
                                .file_type_len = fileType.size()};
  M_driver_bundle_compilation_options opts{"", 0, -1};
  ASSERT_SUCCESS(bundle_load(context, &bundle, &opts, &library));
  std::string funcName("quiet_marker");
  ASSERT_SUCCESS(function_load(context, library, funcName.c_str(),
                               funcName.size(), &function));

  ASSERT_SUCCESS(print.setEnabled(context, true));
  EXPECT_SUCCESS(queue_execute(queues[0], function, &singleThreadConfig,
                               nullptr, nullptr, /*num_args=*/0));
  EXPECT_SUCCESS(queue_synchronize(queues[0]));

  // Fails if the launch above created a log state.
  ASSERT_SUCCESS(capture.start(context, path.c_str()));
  ASSERT_SUCCESS(capture.stop(context));
  EXPECT_TRUE(std::filesystem::exists(path));
}
