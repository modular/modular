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

#include "QAICHardware.h"
#include "Target/test/Fixture.h"
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_comm.h"
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_device.h"
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_profiling.h"
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_qshmem.h"
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_queue.h"
#include "plugins/dragonfly/Target/lib/Dragonfly/MapCount.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

// Extend test-cases per-plugin beyond the common ones in PluginTest.cpp
static constexpr M_driver_status_t kDriverStatusTimeout =
    (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 0);
static constexpr M_driver_status_t kDriverStatusDeviceHasContext =
    (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 1);
static constexpr M_driver_status_t kDriverStatusContextHasQueue =
    (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 2);
static constexpr M_driver_status_t kDriverStatusMappingBudgetExceeded =
    (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 3);
static constexpr M_driver_status_t kDriverStatusExecutableCapacity =
    (M_DRIVER_STATUS_CUSTOM_CODES_BASE - 4);

TEST_F(DriverPluginTest, OptionalGroups) {
  EXPECT_FALSE(memory_async_group.present());
  EXPECT_FALSE(occupancy_group.present());
  EXPECT_FALSE(tensor_map_group.present());
  EXPECT_FALSE(current_context_group.present());
  EXPECT_FALSE(host_func_group.present());
  EXPECT_FALSE(queue_priority_group.present());
}

// The dragonfly manifest marks its groups optional for other builds of the
// plugin, but this one exports all of them. This test and the Mojo test check
// the plugin and its Mojo bindings against the same file.
TEST_F(DriverPluginTest, DragonflyGroups) {
#define M_DRIVER_HAL_GROUP(group, required)                                    \
  HALSymbolGroup group##_group{#group, /*required=*/true};
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_symbols.inc"
#define M_DRIVER_HAL_SYMBOL(group, name)                                       \
  group##_group.add(dlsym(soHandle, "M_driver_" #name) != nullptr,             \
                    "M_driver_" #name);
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_symbols.inc"
#define M_DRIVER_HAL_GROUP(group, required)                                    \
  EXPECT_NO_FATAL_FAILURE(group##_group.check());
#include "plugins/dragonfly/Target/lib/Dragonfly/M_driver_dragonfly_symbols.inc"
}

TEST_F(DriverPluginTest, CustomStatusMessage) {
  char errorMessage[1024];
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, kDriverStatusTimeout, errorMessage,
                                 sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Timeout");
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_UNSUPPORTED,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Unsupported");
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_BAD_BUNDLE,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Bad bundle");
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, M_DRIVER_STATUS_BAD_FUNCTION,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "Bad function");
  // The last custom code, so this also covers the bound in
  // `M_driver_status_message` that a new code has to move.
  ASSERT_EQ(M_DRIVER_STATUS_SUCCESS,
            this->status_message(driver, kDriverStatusExecutableCapacity,
                                 errorMessage, sizeof(errorMessage)));
  ASSERT_STREQ(errorMessage, "No capacity for another kernel executable");
}

// The memory planner gives the KV cache a share of what is free after load,
// with no warmups, only on a device that declares this.
TEST_F(DriverPluginDeviceTest, BudgetsFromFreeMemory) {
  for (M_driver_device_t device : devices) {
    int64_t budgets = 0;
    ASSERT_SUCCESS(device_property(
        device, M_DRIVER_DEVICE_PROPERTY_BUDGETS_FROM_FREE_MEMORY, &budgets));
    EXPECT_EQ(budgets, 1);
  }
}

// KV-cache sizing caps a buffer at this value, and a buffer only maps if it
// fits a NSP's 32-bit window alongside the rest of the command buffer.
TEST_F(DriverPluginContextTest, MaxAllocationSizeFitsMappableWindow) {
  for (size_t i = 0; i < contexts.size(); i++) {
    uint64_t maxAlloc = 0;
    ASSERT_SUCCESS(device_property(
        devices[i], M_DRIVER_DEVICE_PROPERTY_MAX_ALLOCATION_SIZE, &maxAlloc));
    EXPECT_GT(maxAlloc, 0u);
    EXPECT_LT(maxAlloc, M::Driver::kMaxMappableAllocBytes);

    uint64_t freeBytes = 0;
    uint64_t totalBytes = 0;
    ASSERT_SUCCESS(context_memory_info(contexts[i], &freeBytes, &totalBytes));
    EXPECT_EQ(maxAlloc, M::Driver::qaicMaxSingleAllocationSize(totalBytes));
  }
}

// A context owns a JIT device, after which the device-level query reports no
// DDR free. The SDK charges a buffer to the JIT device at allocation.
TEST_F(DriverPluginContextTest, ContextMemoryInfoTracksAllocations) {
  // An odd size, so the allocation doesn't reuse a buffer that an earlier
  // test on the shared context released to the pool.
  constexpr uint64_t kSize = uint64_t{300} << 20;
  uint64_t freeBefore = 0;
  uint64_t total = 0;
  ASSERT_SUCCESS(context_memory_info(contexts[0], &freeBefore, &total));
  EXPECT_GT(freeBefore, kSize);
  EXPECT_LE(freeBefore, total);

  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mem));
  uint64_t freeAfter = 0;
  ASSERT_SUCCESS(context_memory_info(contexts[0], &freeAfter, &total));
  EXPECT_GE(freeBefore - freeAfter, kSize);
  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// A launch that maps a buffer the SDK has no DDR for blocks instead of
// failing, so the pool returns its largest buffers once it holds more than
// its cap, here 512 MiB.
TEST_F(DriverPluginContextTest, BufferPoolReturnsDdrPastItsCap) {
  constexpr uint64_t kPoolCap = uint64_t{512} << 20;
  uint64_t freeBefore = 0;
  uint64_t total = 0;
  ASSERT_SUCCESS(context_memory_info(contexts[0], &freeBefore, &total));
  // Each size is its own size class: they are 32 MiB apart, past the
  // classes' 16 MiB step, and odd, so none reuses a buffer an earlier test
  // pooled. Together they are several times the cap.
  for (uint64_t i = 0; i < 12; i++) {
    uint64_t size = (uint64_t{200} << 20) + i * (uint64_t{32} << 20) + 12345;
    M_driver_memory_t mem = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(contexts[0], size, &mem));
    ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
  }
  uint64_t freeAfter = 0;
  ASSERT_SUCCESS(context_memory_info(contexts[0], &freeAfter, &total));
  EXPECT_GE(freeAfter + kPoolCap, freeBefore);
}

// Taking a size class's last buffer leaves the pool without that class, so
// the eviction that follows finds a buffer in each class it looks at.
TEST_F(DriverPluginContextTest, BufferPoolEvictsAfterReuse) {
  // A new context starts with an empty pool, so no earlier test's buffers
  // are evicted before the reused class is.
  ASSERT_SUCCESS(context_destroy(contexts[0]));
  contexts[0] = nullptr;
  ASSERT_SUCCESS(context_create(devices[0], &contexts[0]));
  constexpr uint64_t kReusedSize = (uint64_t{344} << 20) + 777;
  M_driver_memory_t reused = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kReusedSize, &reused));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], reused));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kReusedSize, &reused));
  // About 1.5 GiB of smaller buffers, past the cap.
  for (uint64_t i = 0; i < 12; i++) {
    uint64_t size = (uint64_t{40} << 20) + i * (uint64_t{16} << 20) + 4321;
    M_driver_memory_t mem = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(contexts[0], size, &mem));
    ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
  }
  ASSERT_SUCCESS(memory_free_sync(contexts[0], reused));
}

// The v68 parts share a hardware version and differ only in NSP count, which
// both picks the arch and sizes launches, so the two must agree.
TEST_F(DriverPluginContextTest, CoreCountMatchesArch) {
  // `Device::Attribute::MULTIPROCESSOR_COUNT` in MLRT's HALDeviceContext.h.
  constexpr int32_t kMultiprocessorCount = 16;
  for (M_driver_device_t device : devices) {
    char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
    ASSERT_SUCCESS(
        device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, arch));
    int32_t coreCount = 0;
    ASSERT_SUCCESS(device_attribute(device, kMultiprocessorCount, &coreCount));
    EXPECT_GT(coreCount, 0);
    const std::string archName(arch);
    if (archName == "aic080")
      EXPECT_EQ(coreCount, 8);
    else if (archName == "aic100")
      EXPECT_EQ(coreCount, 16);
  }
}

// The JIT device's thread count is the one launches size their thread masks
// by.
TEST_F(DriverPluginContextTest, DeviceAttribute) {
  auto attribute =
      reinterpret_cast<decltype(&M_driver_dragonfly_device_attribute)>(
          dlsym(soHandle, "M_driver_dragonfly_device_attribute"));
  ASSERT_TRUE(attribute != nullptr);
  // `QAicJitDeviceAttribute` values.
  constexpr uint32_t kNspThreads = 6;
  constexpr uint32_t kInvalid = 9;
  for (M_driver_context_t context : contexts) {
    int64_t threads = 0;
    ASSERT_SUCCESS(attribute(context, kNspThreads, &threads));
    EXPECT_GE(threads, 1);
    EXPECT_LE(threads, 32);
    int64_t unused = 0;
    EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
              attribute(context, kInvalid, &unused));
    EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
              attribute(context, kNspThreads, nullptr));
  }
  int64_t unused = 0;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT,
            attribute(nullptr, kNspThreads, &unused));
}

TEST_F(DriverPluginContextTest, MemoryFreeWrongContext) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need at least two devices for this check";
  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 256, &mem));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY, memory_free_sync(contexts[1], mem));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
}

TEST_F(DriverPluginContextTest, QueueInvalidArgs) {
  M_driver_queue_t q = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT, queue_create(nullptr, &q));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, queue_create(contexts[0], nullptr));

  ASSERT_SUCCESS(queue_create(contexts[0], &q));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT, queue_destroy(nullptr, q));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_QUEUE, queue_destroy(contexts[0], nullptr));
  ASSERT_SUCCESS(queue_destroy(contexts[0], q));

  M_driver_memory_t mem = nullptr;
  constexpr int kSize = 64;
  std::vector<uint8_t> hostWrite(kSize, 5);
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mem));
  ASSERT_SUCCESS(queue_create(contexts[0], &q));
  M_driver_memory_view toView{mem, /*offset=*/0, kSize};
  ASSERT_SUCCESS(queue_copy_to_device(q, &toView, hostWrite.data()));
  M_driver_memory_view fromView{mem, /*offset=*/0, kSize};
  ASSERT_SUCCESS(queue_copy_from_device(q, hostWrite.data(), &fromView));
  ASSERT_SUCCESS(queue_destroy(contexts[0], q));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
}

struct DriverPluginMemoryTest : DriverPluginContextTest {
  static constexpr uint64_t kSize = 64;

  void SetUp() override {
    DriverPluginContextTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    ASSERT_SUCCESS(queue_create(contexts[0], &q));
  }

  void TearDown() override {
    if (q != nullptr)
      EXPECT_SUCCESS(queue_destroy(contexts[0], q));
    DriverPluginContextTest::TearDown();
  }

  void write(M_driver_memory_t mem, const std::vector<uint8_t> &data) {
    M_driver_memory_view view{mem, /*offset=*/0, data.size()};
    ASSERT_SUCCESS(queue_copy_to_device(q, &view, data.data()));
    ASSERT_SUCCESS(queue_synchronize(q));
  }

  std::vector<uint8_t> read(M_driver_memory_t mem, uint64_t size) {
    std::vector<uint8_t> data(size, 0);
    M_driver_memory_view view{mem, /*offset=*/0, size};
    EXPECT_SUCCESS(queue_copy_from_device(q, data.data(), &view));
    EXPECT_SUCCESS(queue_synchronize(q));
    return data;
  }

  uint64_t address(M_driver_memory_t mem) {
    uint64_t addr = 0;
    EXPECT_SUCCESS(memory_property(mem, "address", &addr));
    return addr;
  }

  // Whether copies of pinned memory run as copy commands on the stream, so
  // they land without a synchronize.
  bool inBandCopies() {
    bool inBand = false;
    EXPECT_SUCCESS(queue_property(
        q, M_DRIVER_DRAGONFLY_QUEUE_PROPERTY_IN_BAND_COPIES, &inBand));
    return inBand;
  }

  M_driver_queue_t q = nullptr;
};

TEST_F(DriverPluginMemoryTest, AddressRanges) {
  M_driver_memory_t a = nullptr;
  M_driver_memory_t b = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &a));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &b));
  uint64_t addrA = address(a);
  uint64_t addrB = address(b);
  // 0 is null and the null page holds dangling addresses.
  EXPECT_GE(addrA, 4096u);
  EXPECT_GE(addrB, 4096u);
  EXPECT_TRUE(addrB > addrA + kSize || addrA > addrB + kSize);
  ASSERT_SUCCESS(memory_free_sync(contexts[0], a));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], b));
}

// Fresh contexts, so every registry starts empty.
struct DriverPluginFreshMemoryTest : DriverPluginMemoryTest {
  DriverPluginFreshMemoryTest() { sharesContexts = false; }
};

TEST_F(DriverPluginFreshMemoryTest, ContextsShareAddressRange) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need at least two devices for this check";
  M_driver_memory_t a = nullptr;
  M_driver_memory_t b = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &a));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &b));
  uint64_t addr = address(a);
  EXPECT_EQ(addr, address(b));

  // An address resolves in the registry of the context it is used on, so the
  // same address names a different buffer on each context.
  M_driver_queue_t q1 = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[1], &q1));
  std::vector<uint8_t> contentB(kSize, 0xBB);
  M_driver_memory_view viewB{b, /*offset=*/0, kSize};
  ASSERT_SUCCESS(queue_copy_to_device(q1, &viewB, contentB.data()));
  write(a, std::vector<uint8_t>(kSize, 0xAA));

  M_driver_memory_t onB = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[1], addr, kSize, /*owning=*/false, &onB));
  std::vector<uint8_t> readB(kSize, 0);
  M_driver_memory_view viewOnB{onB, /*offset=*/0, kSize};
  ASSERT_SUCCESS(queue_copy_from_device(q1, readB.data(), &viewOnB));
  ASSERT_SUCCESS(queue_synchronize(q1));
  EXPECT_EQ(contentB, readB);
  EXPECT_EQ(std::vector<uint8_t>(kSize, 0xAA), read(a, kSize));

  ASSERT_SUCCESS(memory_free_sync(contexts[1], onB));
  ASSERT_SUCCESS(queue_destroy(contexts[1], q1));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], a));
  ASSERT_SUCCESS(memory_free_sync(contexts[1], b));
}

TEST_F(DriverPluginMemoryTest, WrapInteriorAddress) {
  constexpr uint64_t kOffset = 16;
  std::vector<uint8_t> content(kSize);
  for (uint64_t i = 0; i < kSize; ++i)
    content[i] = static_cast<uint8_t>(i);

  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mem));
  write(mem, content);
  uint64_t base = address(mem);

  // A wrap of base + offset views the allocation from that offset on.
  M_driver_memory_t view = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], base + kOffset, kSize - kOffset,
                             /*owning=*/false, &view));
  EXPECT_EQ(base + kOffset, address(view));
  // A view names its root allocation and its offset from it, and counts the
  // bytes left from its own address.
  uint64_t viewRoot = 0;
  uint64_t viewRootOffset = 0;
  uint64_t viewRemaining = 0;
  EXPECT_SUCCESS(memory_property(view, "dragonfly.root", &viewRoot));
  EXPECT_SUCCESS(
      memory_property(view, "dragonfly.root_offset", &viewRootOffset));
  EXPECT_SUCCESS(memory_property(view, "dragonfly.remaining", &viewRemaining));
  EXPECT_EQ(base, viewRoot);
  EXPECT_EQ(kOffset, viewRootOffset);
  EXPECT_EQ(kSize - kOffset, viewRemaining);
  // A view that stops short of the end gets its own address range, but still
  // names the same root, so one descriptor can map it with its neighbors.
  constexpr uint64_t kShort = 8;
  M_driver_memory_t shortView = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], base + kOffset, kShort,
                             /*owning=*/false, &shortView));
  EXPECT_NE(base + kOffset, address(shortView));
  M_driver_memory_t shortInterior = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], address(shortView) + 4, 0,
                             /*owning=*/false, &shortInterior));
  EXPECT_SUCCESS(memory_property(shortInterior, "dragonfly.root", &viewRoot));
  EXPECT_SUCCESS(
      memory_property(shortInterior, "dragonfly.root_offset", &viewRootOffset));
  EXPECT_SUCCESS(
      memory_property(shortInterior, "dragonfly.remaining", &viewRemaining));
  EXPECT_EQ(base, viewRoot);
  EXPECT_EQ(kOffset + 4, viewRootOffset);
  EXPECT_EQ(kShort - 4, viewRemaining);
  ASSERT_SUCCESS(memory_free_sync(contexts[0], shortInterior));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], shortView));
  EXPECT_EQ(std::vector<uint8_t>(content.begin() + kOffset, content.end()),
            read(view, kSize - kOffset));
  std::vector<uint8_t> patch(8, 0xAA);
  write(view, patch);
  std::copy(patch.begin(), patch.end(), content.begin() + kOffset);
  EXPECT_EQ(content, read(mem, kSize));

  M_driver_memory_t bad = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            memory_wrap(contexts[0], base + kOffset, kSize - kOffset + 1,
                        /*owning=*/false, &bad));
  // Owning an interior address would free the whole allocation.
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            memory_wrap(contexts[0], base + kOffset, kSize - kOffset,
                        /*owning=*/true, &bad));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
            memory_wrap(contexts[0], base + kSize, 1, /*owning=*/false, &bad));

  // Empty views need no backing allocation: one past the end, and a dangling
  // address.
  M_driver_memory_t tail = nullptr;
  ASSERT_SUCCESS(
      memory_wrap(contexts[0], base + kSize, 0, /*owning=*/false, &tail));
  EXPECT_EQ(base + kSize, address(tail));
  M_driver_memory_t dangling = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], 1, 0, /*owning=*/false, &dangling));
  EXPECT_EQ(1u, address(dangling));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], tail));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], dangling));

  ASSERT_SUCCESS(memory_free_sync(contexts[0], view));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
  // A freed allocation's addresses no longer resolve.
  EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
            memory_wrap(contexts[0], base, kSize, /*owning=*/false, &bad));
}

TEST_F(DriverPluginMemoryTest, WrapUnwrapOwnership) {
  std::vector<uint8_t> content(kSize, 7);
  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mem));
  write(mem, content);
  uint64_t base = address(mem);

  // Freeing a non-owning alias leaves the allocation alive.
  M_driver_memory_t alias = nullptr;
  ASSERT_SUCCESS(
      memory_wrap(contexts[0], base, kSize, /*owning=*/false, &alias));
  EXPECT_EQ(base, address(alias));
  EXPECT_EQ(content, read(alias, kSize));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], alias));
  EXPECT_EQ(content, read(mem, kSize));

  // Unwrap releases ownership and is idempotent; an owning wrap reclaims it.
  uint64_t released = 0;
  ASSERT_SUCCESS(memory_unwrap(contexts[0], mem, &released));
  EXPECT_EQ(base, released);
  ASSERT_SUCCESS(memory_unwrap(contexts[0], mem, &released));
  EXPECT_EQ(base, released);
  M_driver_memory_t owner = nullptr;
  ASSERT_SUCCESS(
      memory_wrap(contexts[0], released, kSize, /*owning=*/true, &owner));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
  EXPECT_EQ(content, read(owner, kSize));

  // An owning wrap also takes ownership from a live owner.
  M_driver_memory_t next = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], base, kSize, /*owning=*/true, &next));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], owner));
  EXPECT_EQ(content, read(next, kSize));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], next));

  M_driver_memory_t bad = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
            memory_wrap(contexts[0], base, kSize, /*owning=*/false, &bad));
}

TEST_F(DriverPluginMemoryTest, PinnedRoundTrip) {
  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(contexts[0], kSize, &pinned));
  uint64_t hostAddress = 0;
  ASSERT_SUCCESS(memory_property(pinned, "host_address", &hostAddress));
  auto *host = reinterpret_cast<uint8_t *>(hostAddress);
  auto hostBytes = [&] { return std::vector<uint8_t>(host, host + kSize); };
  // Pinned memory is host memory the device can't reach.
  uint64_t deviceAddress = 0;
  EXPECT_EQ(M_DRIVER_STATUS_UNSUPPORTED,
            memory_property(pinned, "address", &deviceAddress));

  std::vector<uint8_t> content(kSize);
  for (uint64_t i = 0; i < kSize; ++i)
    content[i] = static_cast<uint8_t>(i + 1);
  std::copy(content.begin(), content.end(), host);

  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mem));
  M_driver_memory_view pinnedView{pinned, /*offset=*/0, kSize};
  M_driver_memory_view memView{mem, /*offset=*/0, kSize};

  EXPECT_SUCCESS(queue_copy_intra_device(q, &memView, &pinnedView));
  EXPECT_EQ(content, read(mem, kSize));

  EXPECT_SUCCESS(queue_fill(q, &pinnedView, 0xA5A5A5A5, /*value_size=*/4));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_EQ(std::vector<uint8_t>(kSize, 0xA5), hostBytes());

  EXPECT_SUCCESS(queue_copy_intra_device(q, &pinnedView, &memView));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_EQ(content, hostBytes());

  EXPECT_SUCCESS(queue_fill(q, &memView, 0x5A, /*value_size=*/1));
  EXPECT_SUCCESS(queue_copy_from_device(q, host, &memView));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_EQ(std::vector<uint8_t>(kSize, 0x5A), hostBytes());

  // A wrap of a pinned interior address views that host memory.
  M_driver_memory_t tail = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], hostAddress + 8, kSize - 8,
                             /*owning=*/false, &tail));
  M_driver_memory_view tailView{tail, /*offset=*/0, kSize - 8};
  EXPECT_SUCCESS(queue_set_memory(q, &tailView, 0));
  EXPECT_SUCCESS(queue_synchronize(q));
  std::vector<uint8_t> expected(kSize, 0);
  std::fill(expected.begin(), expected.begin() + 8, 0x5A);
  EXPECT_EQ(expected, hostBytes());

  EXPECT_SUCCESS(memory_free_pinned(contexts[0], tail));
  EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
}

// Freed device buffers stay with the context while they fit the pool's cap,
// and come back by exact size with their contents.
TEST_F(DriverPluginMemoryTest, FreedBuffersAreRetained) {
  // About 45 MiB in all, well under the pool's 512 MiB cap.
  constexpr uint64_t kBase = 4ull << 20;
  constexpr uint64_t kStride = 4096;
  constexpr int kCount = 10;
  constexpr uint64_t kMarkerBytes = 4096;
  auto marker = [&](int i) {
    return std::vector<uint8_t>(kMarkerBytes, static_cast<uint8_t>(0x31 + i));
  };
  std::vector<M_driver_memory_t> mems(kCount, nullptr);
  for (int i = 0; i < kCount; ++i) {
    ASSERT_SUCCESS(
        memory_alloc_sync(contexts[0], kBase + i * kStride, &mems[i]));
    write(mems[i], marker(i));
  }
  for (M_driver_memory_t mem : mems)
    ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
  for (int i = kCount - 1; i >= 0; --i) {
    ASSERT_SUCCESS(
        memory_alloc_sync(contexts[0], kBase + i * kStride, &mems[i]));
    EXPECT_EQ(marker(i), read(mems[i], kMarkerBytes)) << "buffer " << i;
  }
  for (M_driver_memory_t mem : mems)
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// A freed buffer serves a later allocation of a nearby size, so a serving
// run's varying prefill sizes share size classes rather than each keeping a
// buffer of its own.
TEST_F(DriverPluginMemoryTest, FreedBufferServesANearbySize) {
  constexpr uint64_t kSize = (64ull << 20) + 4096;
  constexpr uint64_t kNearbySize = (64ull << 20) + (1ull << 20);
  constexpr uint64_t kMarkerBytes = 4096;
  const std::vector<uint8_t> marker(kMarkerBytes, 0x5a);
  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mem));
  write(mem, marker);
  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kNearbySize, &mem));
  EXPECT_EQ(marker, read(mem, kMarkerBytes));
  EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// A view short of its allocation's end has its own address range, which lives
// until its root is freed, as an offset into the root would.
TEST_F(DriverPluginMemoryTest, ShortViewAddressLifetime) {
  constexpr uint64_t kOffset = 16;
  constexpr uint64_t kLength = 16;
  M_driver_memory_t mem = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mem));
  uint64_t base = address(mem);

  M_driver_memory_t first = nullptr;
  M_driver_memory_t second = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], base + kOffset, kLength,
                             /*owning=*/false, &first));
  uint64_t viewAddress = address(first);
  EXPECT_NE(base + kOffset, viewAddress);
  ASSERT_SUCCESS(memory_wrap(contexts[0], base + kOffset, kLength,
                             /*owning=*/false, &second));
  EXPECT_EQ(viewAddress, address(second));

  // The view's address still resolves once all its handles are gone.
  ASSERT_SUCCESS(memory_free_sync(contexts[0], first));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], second));
  M_driver_memory_t alias = nullptr;
  ASSERT_SUCCESS(
      memory_wrap(contexts[0], viewAddress, kLength, /*owning=*/false, &alias));
  EXPECT_EQ(viewAddress, address(alias));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], alias));
  ASSERT_SUCCESS(memory_wrap(contexts[0], base + kOffset, kLength,
                             /*owning=*/false, &alias));
  EXPECT_EQ(viewAddress, address(alias));

  // Freeing the root drops the view's range while a handle is still alive.
  ASSERT_SUCCESS(memory_free_sync(contexts[0], mem));
  M_driver_memory_t bad = nullptr;
  EXPECT_EQ(
      M_DRIVER_STATUS_BAD_MEMORY,
      memory_wrap(contexts[0], viewAddress, kLength, /*owning=*/false, &bad));
  EXPECT_SUCCESS(memory_free_sync(contexts[0], alias));
}

struct DriverPluginExecuteTest : DriverPluginMemoryTest {
  static constexpr uint32_t kCoreMask = 0x3;
  static constexpr uint32_t kNumCores = 2;
  static constexpr uint64_t kNumElements = kSize / sizeof(uint32_t);

  void SetUp() override {
    DriverPluginMemoryTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;

    const char *path = std::getenv("DRAGONFLY_TEST_KERNEL");
    ASSERT_NE(path, nullptr) << "DRAGONFLY_TEST_KERNEL is not set";
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file) << "cannot open " << path;
    kernel.assign(std::istreambuf_iterator<char>(file), {});

    std::string fileType("elf");
    M_driver_static_bundle staticBundle{
        .mapped_data = {.data = kernel.data(), .size = kernel.size()},
        .file_type = fileType.c_str(),
        .file_type_len = fileType.size()};
    M_driver_bundle_compilation_options opts{"", 0, -1};
    ASSERT_SUCCESS(bundle_load(contexts[0], &staticBundle, &opts, &bundle));
    std::string funcName("increment");
    ASSERT_SUCCESS(function_load(contexts[0], bundle, funcName.c_str(),
                                 funcName.size(), &function));
    dragonflyQueueExecute =
        reinterpret_cast<decltype(&M_driver_dragonfly_queue_execute)>(
            dlsym(soHandle, "M_driver_dragonfly_queue_execute"));
    ASSERT_NE(dragonflyQueueExecute, nullptr);
  }

  void TearDown() override {
    if (function != nullptr)
      EXPECT_SUCCESS(function_unload(contexts[0], function));
    if (bundle != nullptr)
      EXPECT_SUCCESS(bundle_unload(contexts[0], bundle));
    DriverPluginMemoryTest::TearDown();
  }

  static M_driver_dragonfly_launch_t
  npuConfig(uint32_t coreMask = kCoreMask, const uint8_t *argKinds = nullptr) {
    return {.core_mask = coreMask,
            .thread_mask = 0,
            .core_thread_masks = nullptr,
            .arg_kinds = argKinds};
  }

  // Launches through the dragonfly launch extension.
  M_driver_status_t execute(M_driver_queue_t queue, M_driver_function_t func,
                            M_driver_dragonfly_launch_t launch,
                            std::vector<void *> args,
                            std::vector<uint64_t> argSizes) {
    return dragonflyQueueExecute(queue, func, &launch, args.data(),
                                 argSizes.data(),
                                 static_cast<uint32_t>(args.size()));
  }

  // Launches out[core] = in[core] + 1 on each core in `coreMask`, through the
  // core `M_driver_queue_execute`.
  M_driver_status_t increment(M_driver_queue_t queue, M_driver_memory_t out,
                              M_driver_memory_t in,
                              uint32_t coreMask = kCoreMask) {
    M_driver_queue_execute_config_t config{
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU,
        .config = {.npu = {.cuBitmask = coreMask}}};
    uint64_t outAddr = address(out), inAddr = address(in);
    void *args[] = {&outAddr, &inAddr};
    uint64_t argSizes[] = {sizeof(outAddr), sizeof(inAddr)};
    return queue_execute(queue, function, &config, args, argSizes, 2);
  }

  decltype(&M_driver_dragonfly_queue_execute) dragonflyQueueExecute = nullptr;

  std::vector<char> kernel;
  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t function = nullptr;
};

TEST_F(DriverPluginExecuteTest, HostCopiesWaitForQueuedDispatches) {
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 100 * (i + 1);

  M_driver_memory_t in = nullptr, mid = nullptr, out = nullptr, other = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &mid));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &other));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, increment(q, out, in, 0));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, increment(q, out, in, 0x2));

  // Two dependent dispatches with no synchronize after them: the context copy
  // has to wait for the queue's dispatches, though nothing has drained it.
  EXPECT_SUCCESS(increment(q, mid, in));
  EXPECT_SUCCESS(increment(q, out, mid));
  std::vector<uint32_t> result(kNumElements, 0);
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  EXPECT_SUCCESS(copy_from_device_sync(contexts[0], result.data(), &outView));

  // And the queue copy has to drain the queue.
  EXPECT_SUCCESS(increment(q, other, in));
  std::vector<uint32_t> otherResult(kNumElements, 0);
  M_driver_memory_view otherView{other, /*offset=*/0, kSize};
  EXPECT_SUCCESS(queue_copy_from_device(q, otherResult.data(), &otherView));
  for (uint32_t core = 0; core < kNumCores; ++core) {
    EXPECT_EQ(input[core] + 2, result[core]) << "core " << core;
    EXPECT_EQ(input[core] + 1, otherResult[core]) << "core " << core;
  }

  // Command buffers are recorded on the function's device, so another
  // device's queue can't run it.
  if (contexts.size() > 1) {
    M_driver_queue_t remote = nullptr;
    ASSERT_SUCCESS(queue_create(contexts[1], &remote));
    EXPECT_EQ(M_DRIVER_STATUS_BAD_FUNCTION, increment(remote, out, in));
    EXPECT_SUCCESS(queue_destroy(contexts[1], remote));
  }

  for (M_driver_memory_t mem : {in, mid, out, other})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// The HAL DeviceContext wraps a copy's device address for the call and frees
// the wrap right after. The copy into pinned memory still lands by the next
// synchronize. `DriverPluginQshmemTest.FreeingAWrapLeavesDeferredCopiesPending`
// covers a copy that is deferred rather than in band.
TEST_F(DriverPluginExecuteTest, CopyFromAFreedWrapLands) {
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 100 * (i + 1);

  M_driver_memory_t in = nullptr, out = nullptr, pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  ASSERT_SUCCESS(memory_alloc_pinned(contexts[0], kSize, &pinned));
  uint64_t hostAddress = 0;
  ASSERT_SUCCESS(memory_property(pinned, "host_address", &hostAddress));
  auto *host = reinterpret_cast<uint32_t *>(hostAddress);
  std::fill(host, host + kNumElements, 0xDEADBEEF);

  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  EXPECT_SUCCESS(increment(q, out, in));

  M_driver_memory_t wrap = nullptr;
  ASSERT_SUCCESS(
      memory_wrap(contexts[0], address(out), kSize, /*owning=*/false, &wrap));
  M_driver_memory_view wrapView{wrap, /*offset=*/0, kSize};
  EXPECT_SUCCESS(queue_copy_from_device(q, host, &wrapView));
  EXPECT_SUCCESS(memory_free_sync(contexts[0], wrap));
  EXPECT_SUCCESS(queue_synchronize(q));
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + 1, host[core]) << "core " << core;

  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// The kernel-launch tooling counts command-buffer batches through this symbol:
// one per launch, a recorded launch's replay included, and none for a launch
// rejected before it's submitted.
TEST_F(DriverPluginExecuteTest, KernelLaunchCount) {
  auto *launchCount = reinterpret_cast<uint64_t (*)()>(
      dlsym(soHandle, "M_driver_dragonfly_kernel_launch_count"));
  ASSERT_NE(launchCount, nullptr);

  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  uint64_t before = launchCount();
  EXPECT_SUCCESS(increment(q, out, in));
  EXPECT_SUCCESS(increment(q, in, out));
  // Replays the first launch's recording.
  EXPECT_SUCCESS(increment(q, out, in));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, increment(q, out, in, 0));
  EXPECT_EQ(before + 3, launchCount());
  EXPECT_SUCCESS(queue_synchronize(q));

  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// The MAX profiler finds the device trace through these symbols in the global
// scope, though the plugin itself is opened RTLD_LOCAL. Armed, the device
// dumps its trace into the directory at the stop.
TEST_F(DriverPluginExecuteTest, ProfilerSeamDumpsATrace) {
  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  // Brings up the JIT device.
  ASSERT_SUCCESS(increment(q, out, in));
  ASSERT_SUCCESS(queue_synchronize(q));

  auto *hasActive = reinterpret_cast<bool (*)()>(
      dlsym(RTLD_DEFAULT, "AsyncRT_qaic_impl_hasActiveDevice"));
  auto *start = reinterpret_cast<bool (*)(const char *)>(
      dlsym(RTLD_DEFAULT, "AsyncRT_qaic_impl_startProfilingActiveDevices"));
  auto *stop = reinterpret_cast<void (*)()>(
      dlsym(RTLD_DEFAULT, "AsyncRT_qaic_impl_stopProfilingActiveDevices"));
  ASSERT_NE(hasActive, nullptr);
  ASSERT_NE(start, nullptr);
  ASSERT_NE(stop, nullptr);
  EXPECT_TRUE(hasActive());

  const char *tmp = std::getenv("TEST_TMPDIR");
  std::filesystem::path dir =
      std::filesystem::path(tmp ? tmp : "/tmp") / "dragonfly_profiler_seam";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  ASSERT_TRUE(start(dir.c_str()));
  EXPECT_SUCCESS(increment(q, in, out));
  EXPECT_SUCCESS(queue_synchronize(q));
  stop();

  size_t dumps = 0;
  for (const auto &entry : std::filesystem::directory_iterator(dir))
    dumps += entry.path().extension() == ".json";
  EXPECT_GT(dumps, 0u);

  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// A queue's copies and frees run on the host, so each has to wait for the
// queue's earlier dispatches, which may still write the same buffer.
TEST_F(DriverPluginExecuteTest, CopyAndFreeAfterDispatchOnQueue) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need at least two devices for a cross-device copy";
  std::vector<uint32_t> input(kNumElements, 7);
  std::vector<uint32_t> remote(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    remote[i] = 1000 + i;

  M_driver_memory_t in = nullptr, out = nullptr, src = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &src));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  M_driver_memory_view srcView{src, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  ASSERT_SUCCESS(copy_to_device_sync(contexts[1], &srcView, remote.data()));

  // The copy into `out` must land after the dispatch that writes it.
  EXPECT_SUCCESS(increment(q, out, in));
  EXPECT_SUCCESS(queue_copy_inter_device(q, &outView, &srcView, contexts[1]));
  std::vector<uint32_t> result(kNumElements, 0);
  EXPECT_SUCCESS(queue_copy_from_device(q, result.data(), &outView));
  EXPECT_EQ(remote, result);

  // Freeing a buffer a dispatch still reads must not free it under the device.
  EXPECT_SUCCESS(increment(q, out, in));
  EXPECT_SUCCESS(memory_free_sync(contexts[0], in));

  EXPECT_SUCCESS(memory_free_sync(contexts[0], out));
  EXPECT_SUCCESS(memory_free_sync(contexts[1], src));
}

// A large buffer freed while a launch may still read it serves the next
// allocation of its size at once, and a host write to it waits for the launch.
TEST_F(DriverPluginExecuteTest, LargeBufferReusedBeforeItsLaunchFinishes) {
  constexpr uint64_t kLargeSize = (8ull << 20) + 3 * 256;
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 1000 + i;
  std::vector<uint8_t> inputBytes(kSize);
  std::memcpy(inputBytes.data(), input.data(), kSize);

  M_driver_memory_t large = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kLargeSize, &large));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  write(large, inputBytes);

  EXPECT_SUCCESS(increment(q, out, large));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], large));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kLargeSize, &large));
  M_driver_memory_view largeView{large, /*offset=*/0, kSize};
  std::vector<uint8_t> zeros(kSize, 0);
  EXPECT_SUCCESS(queue_copy_to_device(q, &largeView, zeros.data()));
  std::vector<uint32_t> result(kNumElements, 0);
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  EXPECT_SUCCESS(queue_copy_from_device(q, result.data(), &outView));
  EXPECT_SUCCESS(queue_synchronize(q));
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + 1, result[core]) << "core " << core;

  // The same buffer comes back, contents and all.
  write(large, inputBytes);
  EXPECT_SUCCESS(increment(q, out, large));
  ASSERT_SUCCESS(memory_free_sync(contexts[0], large));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kLargeSize, &large));
  EXPECT_EQ(inputBytes, read(large, kSize));

  for (M_driver_memory_t mem : {large, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// The first launch with only empty arguments takes a buffer from the pool,
// which can evict one that a recorded launch maps.
TEST_F(DriverPluginExecuteTest, EmptyLaunchEvictsRecordedBuffer) {
  // Two of these pass the pool's cap.
  constexpr uint64_t kLargeSize = uint64_t{300} << 20;
  M_driver_function_t ignoreArgs = nullptr;
  std::string funcName("ignore_args");
  ASSERT_SUCCESS(function_load(contexts[0], bundle, funcName.c_str(),
                               funcName.size(), &ignoreArgs));
  M_driver_memory_t first = nullptr, second = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kLargeSize, &first));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kLargeSize, &second));
  uint64_t firstAddr = address(first), secondAddr = address(second);
  EXPECT_SUCCESS(
      execute(q, ignoreArgs, npuConfig(), {&firstAddr, &secondAddr}, {8, 8}));
  EXPECT_SUCCESS(queue_synchronize(q));
  for (M_driver_memory_t mem : {first, second})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));

  uint64_t dangling = 1;
  EXPECT_SUCCESS(execute(q, ignoreArgs, npuConfig(), {&dangling}, {8}));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_SUCCESS(function_unload(contexts[0], ignoreArgs));
}

// An event recorded after a dispatch covers it, so another queue waiting on the
// event reads the dispatch's output.
TEST_F(DriverPluginExecuteTest, EventCoversQueuedDispatch) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need a second device for the waiting queue";
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 10 * (i + 1);
  M_driver_memory_t in = nullptr, out = nullptr, remoteOut = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &remoteOut));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  M_driver_memory_view remoteView{remoteOut, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));

  M_driver_queue_t remote = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[1], &remote));
  M_driver_event_t event = nullptr;
  ASSERT_SUCCESS(
      event_create(contexts[0], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event));

  // The queue copy orders only against its own queue, so it reads the
  // dispatch's output only through the event.
  EXPECT_SUCCESS(increment(q, out, in));
  EXPECT_SUCCESS(queue_record_event(q, event));
  EXPECT_SUCCESS(queue_wait_for_events(remote, &event, 1));
  EXPECT_SUCCESS(
      queue_copy_inter_device(remote, &remoteView, &outView, contexts[0]));
  std::vector<uint32_t> result(kNumElements, 0);
  EXPECT_SUCCESS(queue_copy_from_device(remote, result.data(), &remoteView));
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + 1, result[core]) << "core " << core;

  EXPECT_SUCCESS(event_destroy(contexts[0], event));
  EXPECT_SUCCESS(queue_destroy(contexts[1], remote));
  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
  EXPECT_SUCCESS(memory_free_sync(contexts[1], remoteOut));
}

// A device runs one context at a time, and a context one queue; destroying
// one lets the next be created.
TEST_F(DriverPluginContextTest, OneContextPerDeviceOneQueuePerContext) {
  int64_t maxContexts = 0;
  ASSERT_SUCCESS(device_property(
      devices[0], M_DRIVER_DEVICE_PROPERTY_MAX_CONTEXTS_PER_DEVICE,
      &maxContexts));
  EXPECT_EQ(maxContexts, 1);

  M_driver_context_t second = nullptr;
  EXPECT_EQ(kDriverStatusDeviceHasContext, context_create(devices[0], &second));
  // `device_get` hands out a new handle for the same device.
  M_driver_device_t sameDevice = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &sameDevice));
  EXPECT_EQ(kDriverStatusDeviceHasContext, context_create(sameDevice, &second));

  // The limit the property reports is the one `queue_create` enforces.
  int64_t maxQueues = 0;
  ASSERT_SUCCESS(device_property(
      devices[0], M_DRIVER_DEVICE_PROPERTY_MAX_QUEUES_PER_CONTEXT, &maxQueues));
  EXPECT_EQ(maxQueues, 1);

  M_driver_queue_t q = nullptr, q2 = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[0], &q));
  EXPECT_EQ(kDriverStatusContextHasQueue, queue_create(contexts[0], &q2));
  EXPECT_EQ(kDriverStatusContextHasQueue, context_destroy(contexts[0]));
  ASSERT_SUCCESS(queue_destroy(contexts[0], q));
  ASSERT_SUCCESS(queue_create(contexts[0], &q));
  ASSERT_SUCCESS(queue_destroy(contexts[0], q));

  ASSERT_SUCCESS(context_destroy(contexts[0]));
  contexts[0] = nullptr;
  ASSERT_SUCCESS(context_create(devices[0], &contexts[0]));
  ASSERT_SUCCESS(queue_create(contexts[0], &q));
  ASSERT_SUCCESS(queue_destroy(contexts[0], q));

  char message[1024];
  ASSERT_SUCCESS(status_message(driver, kDriverStatusDeviceHasContext, message,
                                sizeof(message)));
  EXPECT_STREQ(message, "The device already has a context");
  ASSERT_SUCCESS(status_message(driver, kDriverStatusContextHasQueue, message,
                                sizeof(message)));
  EXPECT_STREQ(message, "The context already has a queue");
}

TEST_F(DriverPluginExecuteTest, ThreadMasks) {
  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  ASSERT_SUCCESS(queue_set_memory(q, &inView, 0x07));

  // Clears `out`, then launches `increment` on cores 0 and 1.
  auto launch = [&](uint32_t threadMask, const uint32_t *coreThreadMasks) {
    EXPECT_SUCCESS(queue_set_memory(q, &outView, 0));
    M_driver_dragonfly_launch_t launch{.core_mask = kCoreMask,
                                       .thread_mask = threadMask,
                                       .core_thread_masks = coreThreadMasks,
                                       .arg_kinds = nullptr};
    uint64_t outAddr = address(out), inAddr = address(in);
    void *args[] = {&outAddr, &inAddr};
    uint64_t argSizes[] = {sizeof(outAddr), sizeof(inAddr)};
    return dragonflyQueueExecute(q, function, &launch, args, argSizes, 2);
  };
  auto expectRan = [&](const char *what) {
    std::vector<uint32_t> result(kNumElements, 0);
    EXPECT_SUCCESS(queue_copy_from_device(q, result.data(), &outView));
    for (uint32_t core = 0; core < kNumCores; ++core)
      EXPECT_EQ(0x07070708u, result[core]) << what << ", core " << core;
    EXPECT_EQ(0u, result[kNumCores]) << what;
  };

  ASSERT_SUCCESS(launch(0, nullptr));
  expectRan("every thread");
  ASSERT_SUCCESS(launch(0x1, nullptr));
  expectRan("uniform mask");
  const uint32_t perCore[] = {0x3, 0x1};
  ASSERT_SUCCESS(launch(0x1, perCore));
  expectRan("per-core masks");

  const uint32_t missingThread[] = {0x1, 1u << 31};
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, launch(1u << 31, nullptr));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, launch(0, missingThread));

  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

TEST_F(DriverPluginExecuteTest, ArgumentKinds) {
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 100 * (i + 1);
  M_driver_memory_t in = nullptr, wide = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 2 * kSize, &wide));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  M_driver_function_t incrementBy = nullptr;
  std::string funcName("increment_by");
  ASSERT_SUCCESS(function_load(contexts[0], bundle, funcName.c_str(),
                               funcName.size(), &incrementBy));

  // Zeroes `wide`, runs `launch`, and returns `wide`'s words.
  M_driver_memory_view wideView{wide, /*offset=*/0, 2 * kSize};
  auto run = [&](auto launch) {
    EXPECT_SUCCESS(queue_set_memory(q, &wideView, 0));
    EXPECT_SUCCESS(launch());
    std::vector<uint32_t> words(2 * kNumElements, 0);
    EXPECT_SUCCESS(queue_copy_from_device(q, words.data(), &wideView));
    return words;
  };
  uint64_t inAddr = address(in), wideAddr = address(wide);
  constexpr uint8_t kBuffer = M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER;
  constexpr uint8_t kInline = M_DRIVER_DRAGONFLY_ARG_KIND_INLINE;
  constexpr uint8_t kPerCore = M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_PER_CORE;

  uint64_t tailAddr = wideAddr + kSize;
  std::vector<uint32_t> words = run([&] {
    return execute(q, function, npuConfig(), {&tailAddr, &inAddr}, {8, 8});
  });
  for (uint32_t core = 0; core < kNumCores; ++core) {
    EXPECT_EQ(0u, words[core]) << "interior address, core " << core;
    EXPECT_EQ(input[core] + 1, words[kNumElements + core])
        << "interior address, core " << core;
  }

  uint32_t step = 5;
  const uint8_t inlineKinds[] = {kBuffer, kBuffer, kInline};
  words = run([&] {
    return execute(q, incrementBy, npuConfig(kCoreMask, inlineKinds),
                   {&wideAddr, &inAddr, &step}, {8, 8, sizeof(step)});
  });
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + step, words[core]) << "inline, core " << core;

  // Core 1 writes through a view that starts `kSize` into `wide`.
  M_driver_memory_view outViews[] = {{wide, 0, kSize}, {wide, kSize, kSize}};
  const uint8_t perCoreKinds[] = {kPerCore, kBuffer};
  words = run([&] {
    return execute(q, function, npuConfig(kCoreMask, perCoreKinds),
                   {outViews, &inAddr}, {sizeof(outViews), 8});
  });
  EXPECT_EQ(input[0] + 1, words[0]);
  EXPECT_EQ(0u, words[1]);
  EXPECT_EQ(0u, words[kNumElements]);
  EXPECT_EQ(input[1] + 1, words[kNumElements + 1]);

  // SDK descriptors name their buffer by device address, with offsets from
  // it. Core 1's starts `kSize` into `wide`, from an address `kSize / 2` in.
  struct Descriptor {
    uint64_t buffer;
    uint64_t offset;
    uint64_t length;
    uint32_t residency;
    uint32_t mapRule;
    uint32_t addrMode;
  };
  static_assert(sizeof(Descriptor) == 40);
  constexpr uint32_t kResidentCmdBuf = 1;
  constexpr uint8_t kDescriptors = M_DRIVER_DRAGONFLY_ARG_KIND_DESCRIPTORS;
  Descriptor outDescs[] = {
      {wideAddr, 0, kSize, kResidentCmdBuf, 0, 0},
      {wideAddr + kSize / 2, kSize / 2, kSize, kResidentCmdBuf, 0, 0}};
  const uint8_t descriptorKinds[] = {kDescriptors, kBuffer};
  words = run([&] {
    return execute(q, function, npuConfig(kCoreMask, descriptorKinds),
                   {outDescs, &inAddr}, {sizeof(outDescs), 8});
  });
  EXPECT_EQ(input[0] + 1, words[0]);
  EXPECT_EQ(0u, words[1]);
  EXPECT_EQ(0u, words[kNumElements]);
  EXPECT_EQ(input[1] + 1, words[kNumElements + 1]);
  // Naming the allocation's base with the whole offset maps the same bytes.
  Descriptor baseDescs[] = {{wideAddr, 0, kSize, kResidentCmdBuf, 0, 0},
                            {wideAddr, kSize, kSize, kResidentCmdBuf, 0, 0}};
  words = run([&] {
    return execute(q, function, npuConfig(kCoreMask, descriptorKinds),
                   {baseDescs, &inAddr}, {sizeof(baseDescs), 8});
  });
  EXPECT_EQ(input[0] + 1, words[0]);
  EXPECT_EQ(0u, words[1]);
  EXPECT_EQ(0u, words[kNumElements]);
  EXPECT_EQ(input[1] + 1, words[kNumElements + 1]);
  // A descriptor past its allocation's end, or naming no allocation, fails.
  Descriptor overrunDescs[] = {
      {wideAddr, kSize, 2 * kSize, kResidentCmdBuf, 0, 0},
      {wideAddr, 0, kSize, kResidentCmdBuf, 0, 0}};
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            execute(q, function, npuConfig(kCoreMask, descriptorKinds),
                    {overrunDescs, &inAddr}, {sizeof(overrunDescs), 8}));
  Descriptor strayDescs[] = {{1, 0, kSize, kResidentCmdBuf, 0, 0},
                             {wideAddr, 0, kSize, kResidentCmdBuf, 0, 0}};
  EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
            execute(q, function, npuConfig(kCoreMask, descriptorKinds),
                    {strayDescs, &inAddr}, {sizeof(strayDescs), 8}));

  // `increment` never reads its third argument. Device code passes 1 and host
  // code the pointee's alignment; the whole null page binds a placeholder.
  for (uint64_t danglingAddr : {uint64_t{1}, uint64_t{8}, uint64_t{4095}}) {
    words = run([&] {
      return execute(q, function, npuConfig(),
                     {&wideAddr, &inAddr, &danglingAddr}, {8, 8, 8});
    });
    for (uint32_t core = 0; core < kNumCores; ++core)
      EXPECT_EQ(input[core] + 1, words[core])
          << "dangling " << danglingAddr << ", core " << core;
  }
  uint64_t dangling = 1;
  for (uint64_t notDangling : {uint64_t{0}, uint64_t{4096}})
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              execute(q, function, npuConfig(),
                      {&wideAddr, &inAddr, &notDangling}, {8, 8, 8}))
        << "address " << notDangling;

  // An empty struct is a zero-byte inline argument, with or without a pointer.
  const uint8_t emptyInlineKinds[] = {kBuffer, kBuffer, kInline};
  for (void *empty :
       {static_cast<void *>(&step), static_cast<void *>(nullptr)}) {
    words = run([&] {
      return execute(q, function, npuConfig(kCoreMask, emptyInlineKinds),
                     {&wideAddr, &inAddr, empty}, {8, 8, 0});
    });
    for (uint32_t core = 0; core < kNumCores; ++core)
      EXPECT_EQ(input[core] + 1, words[core]) << "empty inline, core " << core;
  }

  uint32_t narrow = 0;
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            execute(q, function, npuConfig(), {&wideAddr, &narrow},
                    {8, sizeof(narrow)}));
  const uint8_t unknownKinds[] = {kBuffer, 7};
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            execute(q, function, npuConfig(kCoreMask, unknownKinds),
                    {&wideAddr, &inAddr}, {8, 8}));
  // One past the end of a range holds no bytes, so it binds a placeholder.
  // A view short of its allocation's end has a range of its own.
  M_driver_memory_t head = nullptr;
  ASSERT_SUCCESS(
      memory_wrap(contexts[0], wideAddr, kSize, /*owning=*/false, &head));
  for (uint64_t pastEnd : {inAddr + kSize, address(head) + kSize}) {
    words = run([&] {
      return execute(q, function, npuConfig(), {&wideAddr, &inAddr, &pastEnd},
                     {8, 8, 8});
    });
    for (uint32_t core = 0; core < kNumCores; ++core)
      EXPECT_EQ(input[core] + 1, words[core]) << "past end, core " << core;
    uint64_t beyond = pastEnd + 1;
    EXPECT_EQ(M_DRIVER_STATUS_BAD_MEMORY,
              execute(q, function, npuConfig(), {&wideAddr, &beyond}, {8, 8}));
  }
  EXPECT_SUCCESS(memory_free_sync(contexts[0], head));
  // A launch may map nothing: every argument dangling, or past a range's end.
  M_driver_function_t ignoreArgs = nullptr;
  std::string ignoreArgsName("ignore_args");
  ASSERT_SUCCESS(function_load(contexts[0], bundle, ignoreArgsName.c_str(),
                               ignoreArgsName.size(), &ignoreArgs));
  uint64_t inEnd = inAddr + kSize;
  for (uint64_t *empty : {&dangling, &inEnd})
    EXPECT_SUCCESS(execute(q, ignoreArgs, npuConfig(), {empty, empty}, {8, 8}));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_SUCCESS(function_unload(contexts[0], ignoreArgs));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            execute(q, function, npuConfig(kCoreMask, perCoreKinds),
                    {outViews, &inAddr}, {sizeof(outViews[0]), 8}));
  M_driver_memory_view overrun[] = {{wide, 0, kSize}, {wide, kSize, kSize + 4}};
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            execute(q, function, npuConfig(kCoreMask, perCoreKinds),
                    {overrun, &inAddr}, {sizeof(overrun), 8}));
  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(contexts[0], kSize, &pinned));
  M_driver_memory_view pinnedViews[] = {{pinned, 0, kSize},
                                        {wide, kSize, kSize}};
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            execute(q, function, npuConfig(kCoreMask, perCoreKinds),
                    {pinnedViews, &inAddr}, {sizeof(pinnedViews), 8}));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
  if (contexts.size() > 1) {
    M_driver_memory_t remote = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &remote));
    uint64_t remoteAddr = address(remote);
    EXPECT_EQ(
        M_DRIVER_STATUS_BAD_MEMORY,
        execute(q, function, npuConfig(), {&wideAddr, &remoteAddr}, {8, 8}));
    EXPECT_SUCCESS(memory_free_sync(contexts[1], remote));
  }

  EXPECT_SUCCESS(function_unload(contexts[0], incrementBy));
  for (M_driver_memory_t mem : {in, wide})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

TEST_F(DriverPluginExecuteTest, EventsCompleteOnDevice) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need a second device for the other queue";
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 100 * (i + 1);
  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  M_driver_function_t spin = nullptr;
  std::string funcName("spin_increment");
  ASSERT_SUCCESS(function_load(contexts[0], bundle, funcName.c_str(),
                               funcName.size(), &spin));
  // A context runs one queue, so the other queue is on the second device.
  M_driver_queue_t remote = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[1], &remote));
  M_driver_memory_t remoteOut = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &remoteOut));
  M_driver_memory_view remoteView{remoteOut, /*offset=*/0, kSize};

  uint64_t outAddr = address(out), inAddr = address(in);
  const uint8_t kinds[] = {M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER,
                           M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER,
                           M_DRIVER_DRAGONFLY_ARG_KIND_INLINE};
  auto launchSpin = [&](M_driver_queue_t queue, uint32_t numTrips) {
    return execute(queue, spin, npuConfig(kCoreMask, kinds),
                   {&outAddr, &inAddr, &numTrips}, {8, 8, sizeof(numTrips)});
  };
  auto isReady = [&](M_driver_event_t event) {
    bool ready = false;
    EXPECT_SUCCESS(is_event_ready(contexts[0], event, &ready));
    return ready;
  };

  M_driver_event_t event = nullptr, idle = nullptr, dropped = nullptr;
  for (M_driver_event_t *e : {&event, &idle, &dropped})
    ASSERT_SUCCESS(
        event_create(contexts[0], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, e));
  EXPECT_TRUE(isReady(event));
  EXPECT_SUCCESS(event_synchronize(contexts[0], event));

  // Recording doesn't wait for the dispatch, so a long enough one is still
  // running at the first query. `remote` has nothing outstanding.
  uint32_t trips = 1u << 16;
  bool sawPending = false;
  while (!sawPending && trips < (1u << 26)) {
    trips <<= 1;
    ASSERT_SUCCESS(launchSpin(q, trips));
    ASSERT_SUCCESS(queue_record_event(q, event));
    ASSERT_SUCCESS(queue_record_event(remote, idle));
    sawPending = !isReady(event);
    EXPECT_TRUE(isReady(idle));
    EXPECT_SUCCESS(event_synchronize(contexts[0], event));
    EXPECT_TRUE(isReady(event));
  }
  ASSERT_TRUE(sawPending) << "event was complete as soon as it was recorded";

  // `remote`'s copy orders only against `remote`, so it sees the result only
  // through the event.
  EXPECT_SUCCESS(queue_set_memory(q, &outView, 0));
  ASSERT_SUCCESS(launchSpin(q, trips));
  ASSERT_SUCCESS(queue_record_event(q, event));
  EXPECT_SUCCESS(queue_wait_for_events(remote, &event, 1));
  EXPECT_SUCCESS(
      queue_copy_inter_device(remote, &remoteView, &outView, contexts[0]));
  std::vector<uint32_t> result(kNumElements, 0);
  EXPECT_SUCCESS(queue_copy_from_device(remote, result.data(), &remoteView));
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + 1, result[core]) << "core " << core;

  // An event outlives both the queue's drain and its own dispatch's queue, and
  // destroying one mid-dispatch leaves the queue's drain intact.
  ASSERT_SUCCESS(launchSpin(q, trips));
  ASSERT_SUCCESS(queue_record_event(q, dropped));
  EXPECT_SUCCESS(event_destroy(contexts[0], dropped));
  ASSERT_SUCCESS(queue_record_event(q, event));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_TRUE(isReady(event));
  ASSERT_SUCCESS(launchSpin(q, trips));
  ASSERT_SUCCESS(queue_record_event(q, event));
  EXPECT_SUCCESS(queue_destroy(contexts[0], q));
  q = nullptr;
  EXPECT_TRUE(isReady(event));
  EXPECT_SUCCESS(event_synchronize(contexts[0], event));
  ASSERT_SUCCESS(queue_create(contexts[0], &q));

  // Re-recorded on a drained queue, the event is complete.
  ASSERT_SUCCESS(queue_record_event(q, event));
  EXPECT_TRUE(isReady(event));

  for (M_driver_event_t e : {event, idle})
    EXPECT_SUCCESS(event_destroy(contexts[0], e));
  EXPECT_SUCCESS(function_unload(contexts[0], spin));
  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
  EXPECT_SUCCESS(memory_free_sync(contexts[1], remoteOut));
  EXPECT_SUCCESS(queue_destroy(contexts[1], remote));
}

// A copy between two SoCs runs on the source SoC's stream. Work that depends
// on it on the other SoC, a copy back or a launch, must still see its data.
// Each case is repeated, since a copy that starts early only sometimes lands
// late.
TEST_F(DriverPluginExecuteTest, CrossDeviceCopiesKeepSubmissionOrder) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need two devices for copies between SoCs";
  constexpr uint32_t kSentinel = 0x5e5e5e5e;
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 10 * (i + 1);
  std::vector<uint32_t> sentinel(kNumElements, kSentinel);

  M_driver_memory_t in = nullptr, out = nullptr, back = nullptr;
  M_driver_memory_t remoteBuf = nullptr, remoteOut = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &back));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &remoteBuf));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &remoteOut));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  M_driver_memory_view backView{back, /*offset=*/0, kSize};
  M_driver_memory_view remoteView{remoteBuf, /*offset=*/0, kSize};
  M_driver_memory_view remoteOutView{remoteOut, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));

  M_driver_function_t spin = nullptr;
  std::string spinName("spin_increment");
  ASSERT_SUCCESS(function_load(contexts[0], bundle, spinName.c_str(),
                               spinName.size(), &spin));
  std::string fileType("elf");
  M_driver_static_bundle staticBundle{
      .mapped_data = {.data = kernel.data(), .size = kernel.size()},
      .file_type = fileType.c_str(),
      .file_type_len = fileType.size()};
  M_driver_bundle_compilation_options opts{"", 0, -1};
  M_driver_runtime_bundle_t remoteBundle = nullptr;
  ASSERT_SUCCESS(bundle_load(contexts[1], &staticBundle, &opts, &remoteBundle));
  M_driver_function_t remoteIncrement = nullptr;
  std::string incName("increment");
  ASSERT_SUCCESS(function_load(contexts[1], remoteBundle, incName.c_str(),
                               incName.size(), &remoteIncrement));
  M_driver_queue_t remote = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[1], &remote));

  uint64_t outAddr = address(out), inAddr = address(in);
  const uint8_t kinds[] = {M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER,
                           M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER,
                           M_DRIVER_DRAGONFLY_ARG_KIND_INLINE};
  uint32_t trips = 1u << 22;
  auto launchSpin = [&]() {
    return execute(q, spin, npuConfig(kCoreMask, kinds),
                   {&outAddr, &inAddr, &trips}, {8, 8, sizeof(trips)});
  };
  uint64_t remoteOutAddr = address(remoteOut),
           remoteInAddr = address(remoteBuf);
  auto launchRemoteIncrement = [&]() {
    M_driver_queue_execute_config_t config{
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU,
        .config = {.npu = {.cuBitmask = kCoreMask}}};
    void *args[] = {&remoteOutAddr, &remoteInAddr};
    uint64_t argSizes[] = {8, 8};
    return queue_execute(remote, remoteIncrement, &config, args, argSizes, 2);
  };
  auto reset = [&]() {
    ASSERT_SUCCESS(queue_synchronize(q));
    ASSERT_SUCCESS(queue_synchronize(remote));
    for (M_driver_memory_view *view : {&outView, &backView})
      ASSERT_SUCCESS(copy_to_device_sync(contexts[0], view, sentinel.data()));
    for (M_driver_memory_view *view : {&remoteView, &remoteOutView})
      ASSERT_SUCCESS(copy_to_device_sync(contexts[1], view, sentinel.data()));
  };

  for (int round = 0; round < 4; ++round) {
    // A to B behind a long launch on A, then B back to A: the copy back has
    // to carry the launch's output.
    reset();
    ASSERT_SUCCESS(launchSpin());
    EXPECT_SUCCESS(
        queue_copy_inter_device(remote, &remoteView, &outView, contexts[0]));
    EXPECT_SUCCESS(
        queue_copy_inter_device(q, &backView, &remoteView, contexts[1]));
    std::vector<uint32_t> result(kNumElements, 0);
    EXPECT_SUCCESS(queue_copy_from_device(q, result.data(), &backView));
    EXPECT_SUCCESS(queue_synchronize(q));
    for (uint32_t core = 0; core < kNumCores; ++core)
      EXPECT_EQ(input[core] + 1, result[core])
          << "round " << round << " core " << core << ": the copy back "
          << (result[core] == kSentinel ? "ran before the copy it follows"
                                        : "read the wrong data");

    // A to B behind a long launch on A, then a launch on B that reads the
    // copy.
    reset();
    ASSERT_SUCCESS(launchSpin());
    EXPECT_SUCCESS(
        queue_copy_inter_device(remote, &remoteView, &outView, contexts[0]));
    ASSERT_SUCCESS(launchRemoteIncrement());
    std::vector<uint32_t> remoteResult(kNumElements, 0);
    EXPECT_SUCCESS(
        queue_copy_from_device(remote, remoteResult.data(), &remoteOutView));
    EXPECT_SUCCESS(queue_synchronize(remote));
    for (uint32_t core = 0; core < kNumCores; ++core)
      EXPECT_EQ(input[core] + 2, remoteResult[core])
          << "round " << round << " core " << core << ": the launch on B "
          << (remoteResult[core] == kSentinel + 1 ? "ran before the copy"
                                                  : "read the wrong data");
  }

  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_SUCCESS(queue_destroy(contexts[1], remote));
  EXPECT_SUCCESS(function_unload(contexts[1], remoteIncrement));
  EXPECT_SUCCESS(bundle_unload(contexts[1], remoteBundle));
  EXPECT_SUCCESS(function_unload(contexts[0], spin));
  for (M_driver_memory_t mem : {in, out, back})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
  for (M_driver_memory_t mem : {remoteBuf, remoteOut})
    EXPECT_SUCCESS(memory_free_sync(contexts[1], mem));
}

// Copies between pinned host memory and device buffers run as copy commands
// on the queue's stream. These cases skip with QAIC_ASYNC_D2H=0.
struct DriverPluginInBandCopyTest : DriverPluginExecuteTest {
  void SetUp() override {
    DriverPluginExecuteTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    if (!inBandCopies())
      GTEST_SKIP() << "in-band host copies are off";
    inBandCopyCount = reinterpret_cast<uint64_t (*)()>(
        dlsym(soHandle, "M_driver_dragonfly_in_band_copy_count"));
    ASSERT_NE(inBandCopyCount, nullptr);
    std::string funcName("spin_increment");
    ASSERT_SUCCESS(function_load(contexts[0], bundle, funcName.c_str(),
                                 funcName.size(), &spin));
    ASSERT_SUCCESS(
        event_create(contexts[0], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event));
    for (M_driver_memory_t *mem : {&in, &out, &other})
      ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, mem));
    for (uint32_t i = 0; i < kNumElements; ++i) {
      input[i] = 100 * (i + 1);
      fresh[i] = 7000 + i;
    }
    M_driver_memory_view inView{in, /*offset=*/0, kSize};
    ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  }

  void TearDown() override {
    for (M_driver_memory_t mem : {in, out, other})
      if (mem != nullptr)
        EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
    if (event != nullptr)
      EXPECT_SUCCESS(event_destroy(contexts[0], event));
    if (spin != nullptr)
      EXPECT_SUCCESS(function_unload(contexts[0], spin));
    DriverPluginExecuteTest::TearDown();
  }

  // Launches out[core] = in[core] + 1, which reads `in` only after a busy
  // loop of about a second.
  M_driver_status_t launchSpin() {
    uint64_t outAddr = address(out), inAddr = address(in);
    const uint8_t kinds[] = {M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER,
                             M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER,
                             M_DRIVER_DRAGONFLY_ARG_KIND_INLINE};
    uint32_t trips = kSpinTrips;
    return execute(q, spin, npuConfig(kCoreMask, kinds),
                   {&outAddr, &inAddr, &trips}, {8, 8, sizeof(trips)});
  }

  // Whether the queue's work so far is still running.
  bool queueBusy() {
    bool ready = true;
    EXPECT_SUCCESS(queue_record_event(q, event));
    EXPECT_SUCCESS(is_event_ready(contexts[0], event, &ready));
    return !ready;
  }

  uint32_t *allocPinned(M_driver_context_t context, uint64_t size,
                        M_driver_memory_t *pinned) {
    uint64_t hostAddress = 0;
    EXPECT_SUCCESS(memory_alloc_pinned(context, size, pinned));
    EXPECT_SUCCESS(memory_property(*pinned, "host_address", &hostAddress));
    return reinterpret_cast<uint32_t *>(hostAddress);
  }

  std::vector<uint32_t> readWords(M_driver_memory_t mem) {
    std::vector<uint8_t> bytes = read(mem, kSize);
    std::vector<uint32_t> words(kNumElements);
    std::memcpy(words.data(), bytes.data(), kSize);
    return words;
  }

  static constexpr uint32_t kSpinTrips = 1u << 26;

  uint64_t (*inBandCopyCount)() = nullptr;
  M_driver_function_t spin = nullptr;
  M_driver_event_t event = nullptr;
  M_driver_memory_t in = nullptr, out = nullptr, other = nullptr;
  std::vector<uint32_t> input = std::vector<uint32_t>(kNumElements);
  std::vector<uint32_t> fresh = std::vector<uint32_t>(kNumElements);
};

// A copy of pinned memory into a buffer returns while a queued launch that
// reads the buffer still runs. That launch reads the old bytes and a later
// one the new bytes.
TEST_F(DriverPluginInBandCopyTest, CopyToDeviceFollowsQueuedLaunch) {
  M_driver_memory_t pinned = nullptr;
  uint32_t *host = allocPinned(contexts[0], kSize, &pinned);
  std::copy(fresh.begin(), fresh.end(), host);
  M_driver_memory_view inView{in, /*offset=*/0, kSize};

  uint64_t before = inBandCopyCount();
  ASSERT_SUCCESS(launchSpin());
  EXPECT_SUCCESS(queue_copy_to_device(q, &inView, host));
  EXPECT_TRUE(queueBusy()) << "the copy waited for the launch";
  EXPECT_SUCCESS(increment(q, other, in));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_EQ(before + 1, inBandCopyCount());

  std::vector<uint32_t> first = readWords(out), second = readWords(other);
  for (uint32_t core = 0; core < kNumCores; ++core) {
    EXPECT_EQ(input[core] + 1, first[core])
        << "core " << core << ": the copy ran ahead of the queued launch";
    EXPECT_EQ(fresh[core] + 1, second[core])
        << "core " << core << ": the later launch ran ahead of the copy";
  }
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
}

// A copy into pinned memory returns while the launch that writes its source
// still runs, and a launch that overwrites the source afterwards doesn't
// change what the copy reads.
TEST_F(DriverPluginInBandCopyTest, CopyToHostFollowsQueuedLaunch) {
  M_driver_memory_t pinned = nullptr;
  uint32_t *host = allocPinned(contexts[0], kSize, &pinned);
  std::fill(host, host + kNumElements, 0xDEADBEEF);
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  M_driver_memory_view otherView{other, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &otherView, fresh.data()));

  uint64_t before = inBandCopyCount();
  ASSERT_SUCCESS(launchSpin());
  EXPECT_SUCCESS(queue_copy_from_device(q, host, &outView));
  EXPECT_TRUE(queueBusy()) << "the copy waited for the launch";
  // The event above covers the copy.
  EXPECT_SUCCESS(increment(q, out, other));
  EXPECT_SUCCESS(event_synchronize(contexts[0], event));
  EXPECT_EQ(before + 1, inBandCopyCount());
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + 1, host[core]) << "core " << core;

  EXPECT_SUCCESS(queue_synchronize(q));
  std::vector<uint32_t> overwritten = readWords(out);
  for (uint32_t core = 0; core < kNumCores; ++core) {
    EXPECT_EQ(input[core] + 1, host[core]) << "core " << core;
    EXPECT_EQ(fresh[core] + 1, overwritten[core]) << "core " << core;
  }
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
}

// Pinned memory freed right after a copy stays valid until the copy is done:
// the device still reads the source of one copy and writes the destination of
// the other.
TEST_F(DriverPluginInBandCopyTest, PinnedFreedWithCopiesInFlight) {
  M_driver_memory_t source = nullptr, destination = nullptr;
  uint32_t *sourceHost = allocPinned(contexts[0], kSize, &source);
  uint32_t *destinationHost = allocPinned(contexts[0], kSize, &destination);
  std::copy(fresh.begin(), fresh.end(), sourceHost);
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  M_driver_memory_view otherView{other, /*offset=*/0, kSize};

  ASSERT_SUCCESS(launchSpin());
  EXPECT_SUCCESS(queue_copy_to_device(q, &otherView, sourceHost));
  EXPECT_SUCCESS(queue_copy_from_device(q, destinationHost, &outView));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], source));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], destination));
  EXPECT_TRUE(queueBusy()) << "a free waited for the launch";

  // A block freed too early would serve these allocations, and the fill would
  // then reach the device or be overwritten by it.
  constexpr uint32_t kFill = 0x0BADF00D;
  std::vector<M_driver_memory_t> later(8, nullptr);
  std::vector<uint32_t *> laterHost;
  for (M_driver_memory_t &mem : later) {
    laterHost.push_back(allocPinned(contexts[0], kSize, &mem));
    std::fill(laterHost.back(), laterHost.back() + kNumElements, kFill);
  }
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_EQ(fresh, readWords(other));
  for (uint32_t *host : laterHost)
    EXPECT_EQ(std::vector<uint32_t>(kNumElements, kFill),
              std::vector<uint32_t>(host, host + kNumElements));
  for (M_driver_memory_t mem : later)
    EXPECT_SUCCESS(memory_free_pinned(contexts[0], mem));
}

// One pinned block feeds a buffer on each of two SoCs and is freed at once,
// as serve stages a step's inputs. A copy that follows a copy between the
// SoCs still lands in order.
TEST_F(DriverPluginInBandCopyTest, PinnedBlockFeedsTwoSoCs) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need two devices";
  M_driver_queue_t remote = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[1], &remote));
  M_driver_memory_t remoteBuf = nullptr, pinned = nullptr, landed = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], kSize, &remoteBuf));
  uint32_t *host = allocPinned(contexts[0], kSize, &pinned);
  uint32_t *landedHost = allocPinned(contexts[1], kSize, &landed);
  std::copy(fresh.begin(), fresh.end(), host);
  M_driver_memory_view otherView{other, /*offset=*/0, kSize};
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  M_driver_memory_view remoteView{remoteBuf, /*offset=*/0, kSize};

  uint64_t before = inBandCopyCount();
  ASSERT_SUCCESS(launchSpin());
  EXPECT_SUCCESS(queue_copy_to_device(q, &otherView, host));
  EXPECT_SUCCESS(queue_copy_to_device(remote, &remoteView, host));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
  EXPECT_SUCCESS(queue_synchronize(remote));
  std::vector<uint32_t> remoteWords(kNumElements, 0);
  EXPECT_SUCCESS(
      copy_from_device_sync(contexts[1], remoteWords.data(), &remoteView));
  EXPECT_EQ(fresh, remoteWords);

  // The launch's output goes to the other SoC and from there to the host.
  EXPECT_SUCCESS(
      queue_copy_inter_device(remote, &remoteView, &outView, contexts[0]));
  EXPECT_SUCCESS(queue_copy_from_device(remote, landedHost, &remoteView));
  EXPECT_SUCCESS(queue_synchronize(remote));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_EQ(before + 3, inBandCopyCount());
  EXPECT_EQ(fresh, readWords(other));
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + 1, landedHost[core]) << "core " << core;

  EXPECT_SUCCESS(memory_free_pinned(contexts[1], landed));
  EXPECT_SUCCESS(memory_free_sync(contexts[1], remoteBuf));
  EXPECT_SUCCESS(queue_destroy(contexts[1], remote));
}

// Only pinned host memory goes in band: the host may reuse pageable memory
// as soon as the copy returns.
TEST_F(DriverPluginInBandCopyTest, PageableCopiesStayOutOfBand) {
  M_driver_memory_view otherView{other, /*offset=*/0, kSize};
  uint64_t before = inBandCopyCount();
  EXPECT_SUCCESS(queue_copy_to_device(q, &otherView, fresh.data()));
  std::vector<uint32_t> result(kNumElements, 0);
  EXPECT_SUCCESS(queue_copy_from_device(q, result.data(), &otherView));
  EXPECT_EQ(fresh, result);
  EXPECT_EQ(before, inBandCopyCount());
}

// Many copies in a row, so the command buffers and semaphores of finished
// copies have to be reclaimed as the queue goes.
TEST_F(DriverPluginInBandCopyTest, ManyCopiesBackToBack) {
  constexpr uint32_t kRounds = 2000;
  M_driver_memory_t source = nullptr, destination = nullptr;
  uint32_t *sourceHost = allocPinned(contexts[0], kSize, &source);
  uint32_t *destinationHost = allocPinned(contexts[0], kSize, &destination);
  M_driver_memory_view otherView{other, /*offset=*/0, kSize};
  uint64_t before = inBandCopyCount();
  for (uint32_t round = 1; round <= kRounds; ++round) {
    sourceHost[0] = round;
    ASSERT_SUCCESS(queue_copy_to_device(q, &otherView, sourceHost));
    ASSERT_SUCCESS(queue_copy_from_device(q, destinationHost, &otherView));
    ASSERT_SUCCESS(queue_synchronize(q));
    ASSERT_EQ(round, destinationHost[0]);
  }
  EXPECT_EQ(before + 2 * kRounds, inBandCopyCount());
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], source));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], destination));
}

// A copy much larger than a kernel's buffers, each way.
TEST_F(DriverPluginInBandCopyTest, LargeCopyRoundTrips) {
  constexpr uint64_t kLargeBytes = 256ull << 20;
  M_driver_memory_t source = nullptr, destination = nullptr, large = nullptr;
  auto *sourceHost = reinterpret_cast<uint8_t *>(
      allocPinned(contexts[0], kLargeBytes, &source));
  auto *destinationHost = reinterpret_cast<uint8_t *>(
      allocPinned(contexts[0], kLargeBytes, &destination));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kLargeBytes, &large));
  for (uint64_t i = 0; i < kLargeBytes; ++i)
    sourceHost[i] = static_cast<uint8_t>(i ^ (i >> 8) ^ (i >> 16));
  std::memset(destinationHost, 0, kLargeBytes);
  M_driver_memory_view largeView{large, /*offset=*/0, kLargeBytes};

  uint64_t before = inBandCopyCount();
  EXPECT_SUCCESS(queue_copy_to_device(q, &largeView, sourceHost));
  EXPECT_SUCCESS(queue_copy_from_device(q, destinationHost, &largeView));
  EXPECT_SUCCESS(queue_synchronize(q));
  EXPECT_EQ(before + 2, inBandCopyCount());
  EXPECT_EQ(0, std::memcmp(sourceHost, destinationHost, kLargeBytes));

  EXPECT_SUCCESS(memory_free_sync(contexts[0], large));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], source));
  EXPECT_SUCCESS(memory_free_pinned(contexts[0], destination));
}

// Collectives that follow copies between SoCs start, round after round. A
// copy signals the destination queue's submission counter from the source
// SoC's scheduler thread while the destination's own thread signals it for
// its work, and the runtime can lose one of two such signals in the count it
// judges waits by. A collective that waited on that counter never started.
// The race is rare per round, so a pass needs many rounds.
TEST_F(DriverPluginExecuteTest, CollectivesAfterCopiesBetweenSoCsStart) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "Need two devices for copies between SoCs";
  auto commGet = reinterpret_cast<decltype(&M_driver_dragonfly_comm_get)>(
      dlsym(soHandle, "M_driver_dragonfly_comm_get"));
  auto allReduce =
      reinterpret_cast<decltype(&M_driver_dragonfly_all_reduce_sum)>(
          dlsym(soHandle, "M_driver_dragonfly_all_reduce_sum"));
  ASSERT_NE(commGet, nullptr);
  ASSERT_NE(allReduce, nullptr);
  constexpr int kRounds = 8192;
  constexpr int kRoundsPerCheck = 64;
  constexpr uint32_t kFloat16 = 1;
  constexpr uint64_t kCount = 256;
  constexpr uint16_t kOne = 0x3c00, kTwo = 0x4000;

  M_driver_dragonfly_comm_t comms[2] = {nullptr, nullptr};
  M_driver_status_t commStatus[2] = {M_DRIVER_STATUS_SUCCESS,
                                     M_DRIVER_STATUS_SUCCESS};
  {
    // The first call for a group blocks until every rank makes it.
    std::thread rank1(
        [&] { commStatus[1] = commGet(contexts.data(), 2, 1, &comms[1]); });
    commStatus[0] = commGet(contexts.data(), 2, 0, &comms[0]);
    rank1.join();
  }
  ASSERT_SUCCESS(commStatus[0]);
  ASSERT_SUCCESS(commStatus[1]);

  std::string fileType("elf");
  M_driver_static_bundle staticBundle{
      .mapped_data = {.data = kernel.data(), .size = kernel.size()},
      .file_type = fileType.c_str(),
      .file_type_len = fileType.size()};
  M_driver_bundle_compilation_options opts{"", 0, -1};
  M_driver_runtime_bundle_t remoteBundle = nullptr;
  ASSERT_SUCCESS(bundle_load(contexts[1], &staticBundle, &opts, &remoteBundle));
  M_driver_function_t remoteFunction = nullptr;
  std::string incName("increment");
  ASSERT_SUCCESS(function_load(contexts[1], remoteBundle, incName.c_str(),
                               incName.size(), &remoteFunction));
  M_driver_queue_t remote = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[1], &remote));
  M_driver_queue_t queues[2] = {q, remote};

  // Per SoC: the copy source and target, and the all-reduce input and output.
  constexpr uint64_t kReduceBytes = kCount * sizeof(uint16_t);
  M_driver_memory_t a[2], b[2], src[2], dst[2];
  std::vector<uint16_t> ones(kCount, kOne);
  for (int i = 0; i < 2; ++i) {
    ASSERT_SUCCESS(memory_alloc_sync(contexts[i], kSize, &a[i]));
    ASSERT_SUCCESS(memory_alloc_sync(contexts[i], kSize, &b[i]));
    ASSERT_SUCCESS(memory_alloc_sync(contexts[i], kReduceBytes, &src[i]));
    ASSERT_SUCCESS(memory_alloc_sync(contexts[i], kReduceBytes, &dst[i]));
    M_driver_memory_view srcView{src[i], /*offset=*/0, kReduceBytes};
    ASSERT_SUCCESS(copy_to_device_sync(contexts[i], &srcView, ones.data()));
  }
  M_driver_memory_view a0View{a[0], /*offset=*/0, kSize};
  M_driver_memory_view b1View{b[1], /*offset=*/0, kSize};
  M_driver_event_t fences[2] = {nullptr, nullptr}, done[2] = {nullptr, nullptr};
  for (int i = 0; i < 2; ++i) {
    ASSERT_SUCCESS(
        event_create(contexts[i], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &fences[i]));
    ASSERT_SUCCESS(
        event_create(contexts[i], M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &done[i]));
  }
  auto incrementOn = [&](int i) {
    M_driver_queue_execute_config_t config{
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU,
        .config = {.npu = {.cuBitmask = kCoreMask}}};
    uint64_t outAddr = address(b[i]), inAddr = address(a[i]);
    void *args[] = {&outAddr, &inAddr};
    uint64_t argSizes[] = {sizeof(outAddr), sizeof(inAddr)};
    return queue_execute(queues[i], i == 0 ? function : remoteFunction, &config,
                         args, argSizes, 2);
  };

  for (int round = 0; round < kRounds; ++round) {
    // SoC 0 to SoC 1 as the framework orders a copy between SoCs: a fence
    // each way around it, so both SoCs' threads signal both counters.
    ASSERT_SUCCESS(queue_record_event(q, fences[0]));
    ASSERT_SUCCESS(queue_wait_for_events(remote, &fences[0], 1));
    ASSERT_SUCCESS(
        queue_copy_inter_device(remote, &b1View, &a0View, contexts[0]));
    ASSERT_SUCCESS(queue_record_event(remote, fences[1]));
    ASSERT_SUCCESS(queue_wait_for_events(q, &fences[1], 1));
    for (int i = 0; i < 2; ++i)
      ASSERT_SUCCESS(incrementOn(i));
    for (int i = 0; i < 2; ++i)
      ASSERT_SUCCESS(allReduce(queues[i], comms[i], address(src[i]),
                               address(dst[i]), kFloat16, kCount));
    if ((round + 1) % kRoundsPerCheck != 0)
      continue;
    // A collective that never starts never finishes, so wait with a deadline
    // instead of a sync, which would block for good.
    for (int i = 0; i < 2; ++i)
      ASSERT_SUCCESS(queue_record_event(queues[i], done[i]));
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    bool ready[2] = {false, false};
    while (!ready[0] || !ready[1]) {
      for (int i = 0; i < 2; ++i)
        ASSERT_SUCCESS(is_event_ready(contexts[i], done[i], &ready[i]));
      if ((!ready[0] || !ready[1]) &&
          std::chrono::steady_clock::now() > deadline) {
        // A rank whose collective never starts also holds up the other
        // rank's, so neither SoC finishes.
        ADD_FAILURE() << "round " << round << ": work not finished in 60 s"
                      << " (SoC 0 " << (ready[0] ? "done" : "not done")
                      << ", SoC 1 " << (ready[1] ? "done" : "not done")
                      << "); a collective after a copy between SoCs never"
                      << " started";
        // The queues can't drain, so the fixture can't tear down.
        std::fflush(stdout);
        std::_Exit(1);
      }
      if (!ready[0] || !ready[1])
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  for (int i = 0; i < 2; ++i) {
    std::vector<uint16_t> sum(kCount, 0);
    M_driver_memory_view dstView{dst[i], /*offset=*/0, kReduceBytes};
    EXPECT_SUCCESS(queue_copy_from_device(queues[i], sum.data(), &dstView));
    EXPECT_SUCCESS(queue_synchronize(queues[i]));
    EXPECT_EQ(std::count(sum.begin(), sum.end(), kTwo), int64_t(kCount))
        << "SoC " << i << ": the all-reduce output";
  }
  for (int i = 0; i < 2; ++i) {
    EXPECT_SUCCESS(event_destroy(contexts[i], fences[i]));
    EXPECT_SUCCESS(event_destroy(contexts[i], done[i]));
  }
  EXPECT_SUCCESS(queue_destroy(contexts[1], remote));
  EXPECT_SUCCESS(function_unload(contexts[1], remoteFunction));
  EXPECT_SUCCESS(bundle_unload(contexts[1], remoteBundle));
  for (int i = 0; i < 2; ++i)
    for (M_driver_memory_t mem : {a[i], b[i], src[i], dst[i]})
      EXPECT_SUCCESS(memory_free_sync(contexts[i], mem));
}

TEST_F(DriverPluginExecuteTest, MappingBudget) {
  constexpr uint64_t kBigSize = 64ULL << 20;
  constexpr uint32_t kNumSlots = 64;
  M_driver_memory_t big = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kBigSize, &big));

  // Each distinct interior address maps from its offset to the end of `big`.
  const uint64_t base = address(big);
  std::vector<uint64_t> addrs(kNumSlots);
  std::vector<void *> args(kNumSlots);
  for (uint32_t i = 0; i < kNumSlots; ++i) {
    addrs[i] = base + 256 * i;
    args[i] = &addrs[i];
  }
  EXPECT_EQ(kDriverStatusMappingBudgetExceeded,
            execute(q, function, npuConfig(), args,
                    std::vector<uint64_t>(kNumSlots, 8)));
  char message[256];
  ASSERT_SUCCESS(status_message(driver, kDriverStatusMappingBudgetExceeded,
                                message, sizeof(message)));
  EXPECT_STRNE(message, "");

  EXPECT_SUCCESS(memory_free_sync(contexts[0], big));
}

// A deferred argument's allocation is recorded as a DEFERRED_MAP descriptor:
// it takes no room in a core's mapping budget, and it counts as written, so a
// pending copy from it lands before the launch.
TEST_F(DriverPluginExecuteTest, DeferredBufferArgument) {
  // Past the 3584 MiB per-core mapping budget, so mapping it would fail.
  constexpr uint64_t kHugeSize = 4096ull << 20;
  M_driver_memory_t huge = nullptr, in = nullptr, out = nullptr,
                    copied = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kHugeSize, &huge));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &copied));
  std::vector<uint32_t> input(kNumElements);
  for (uint32_t i = 0; i < kNumElements; ++i)
    input[i] = 100 * (i + 1);
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  M_driver_memory_view copiedView{copied, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &copiedView, input.data()));

  uint64_t hugeAddr = address(huge), inAddr = address(in);
  uint64_t outAddr = address(out), copiedAddr = address(copied);
  constexpr uint8_t kBuffer = M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER;
  constexpr uint8_t kDeferred = M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_DEFERRED;
  const uint8_t deferredKinds[] = {kBuffer, kBuffer, kDeferred};

  // `increment` never reads its third argument, so the huge buffer rides
  // along as an argument the launch leaves unmapped for the kernel to map.
  EXPECT_EQ(kDriverStatusMappingBudgetExceeded,
            execute(q, function, npuConfig(), {&outAddr, &inAddr, &hugeAddr},
                    {8, 8, 8}));
  EXPECT_SUCCESS(execute(q, function, npuConfig(kCoreMask, deferredKinds),
                         {&outAddr, &inAddr, &hugeAddr}, {8, 8, 8}));
  EXPECT_SUCCESS(queue_synchronize(q));
  M_driver_memory_view outView{out, /*offset=*/0, kSize};
  std::vector<uint32_t> words(kNumElements, 0);
  EXPECT_SUCCESS(queue_copy_from_device(q, words.data(), &outView));
  EXPECT_SUCCESS(queue_synchronize(q));
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core] + 1, words[core]) << "core " << core;

  // A pending copy from the deferred argument's buffer lands before the
  // launch, because the kernel may write through a mapping of it. An in-band
  // copy runs ahead of the launch on the stream; a deferred copy into pinned
  // memory lands before the launch rather than at the next synchronize.
  const bool inBand = inBandCopies();
  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(contexts[0], kSize, &pinned));
  uint64_t hostAddress = 0;
  ASSERT_SUCCESS(memory_property(pinned, "host_address", &hostAddress));
  auto *pending = reinterpret_cast<uint32_t *>(hostAddress);
  std::fill(pending, pending + kNumElements, 0xDEADBEEF);
  EXPECT_SUCCESS(queue_copy_from_device(q, pending, &copiedView));
  if (!inBand)
    EXPECT_EQ(0xDEADBEEF, pending[0]);
  EXPECT_SUCCESS(execute(q, function, npuConfig(kCoreMask, deferredKinds),
                         {&outAddr, &inAddr, &copiedAddr}, {8, 8, 8}));
  if (!inBand) {
    for (uint32_t core = 0; core < kNumCores; ++core)
      EXPECT_EQ(input[core], pending[core]) << "core " << core;
  }
  EXPECT_SUCCESS(queue_synchronize(q));
  for (uint32_t core = 0; core < kNumCores; ++core)
    EXPECT_EQ(input[core], pending[core]) << "core " << core;

  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
  for (M_driver_memory_t mem : {huge, in, out, copied})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// Fresh contexts, since one that ever kept a map releases none.
struct DriverPluginFreshExecuteTest : DriverPluginExecuteTest {
  DriverPluginFreshExecuteTest() { sharesContexts = false; }
};

// A launch that releases its cores' maps gives the same output,
// also after its buffers are freed and allocated again.
TEST_F(DriverPluginFreshExecuteTest, LaunchReleasesMaps) {
  // Six launches that each map `big` from another offset cost 6 x 528 MiB,
  // which is past the level where a new queue starts to release maps.
  constexpr uint64_t kBigSize = 512ull << 20;
  constexpr uint32_t kNumFills = 6;
  M_driver_memory_t big = nullptr, in = nullptr, out = nullptr,
                    unread = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kBigSize, &big));
  for (M_driver_memory_t *mem : {&in, &out, &unread})
    ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, mem));
  M_driver_function_t count = nullptr;
  std::string funcName("increment_and_count");
  ASSERT_SUCCESS(function_load(contexts[0], bundle, funcName.c_str(),
                               funcName.size(), &count));
  char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  ASSERT_SUCCESS(
      device_property(devices[0], M_DRIVER_DEVICE_PROPERTY_ARCH, arch));
  // Only the AI100 releases maps this way.
  const uint32_t numWithRelease = std::string(arch) == "aic100" ? 3 : 2;

  auto fill = [&] {
    uint64_t unreadAddr = address(unread), inAddr = address(in);
    for (uint32_t i = 0; i < kNumFills; ++i) {
      uint64_t bigAddr = address(big) + 256 * i;
      EXPECT_SUCCESS(execute(q, function, npuConfig(),
                             {&unreadAddr, &inAddr, &bigAddr}, {8, 8, 8}));
    }
  };
  uint32_t base = 0;
  auto launch = [&](uint32_t numExpected) {
    base += 100;
    std::vector<uint8_t> inputBytes(kSize);
    for (uint32_t core = 0; core < kNumCores; ++core) {
      uint32_t value = base + core;
      std::memcpy(&inputBytes[core * sizeof(value)], &value, sizeof(value));
    }
    write(in, inputBytes);
    uint64_t outAddr = address(out), inAddr = address(in);
    EXPECT_SUCCESS(execute(q, count, npuConfig(), {&outAddr, &inAddr}, {8, 8}));
    std::vector<uint8_t> outputBytes = read(out, kSize);
    std::vector<uint32_t> words(kNumElements);
    std::memcpy(words.data(), outputBytes.data(), kSize);
    for (uint32_t core = 0; core < kNumCores; ++core) {
      EXPECT_EQ(base + core + 1, words[core]) << "core " << core;
      EXPECT_EQ(numExpected, words[8 + core]) << "core " << core;
    }
  };

  for (int round = 0; round < 2; ++round) {
    launch(2);
    // The second time, both ways to launch are recorded.
    for (int i = 0; i < 2; ++i) {
      fill();
      launch(numWithRelease);
      launch(2);
    }
    for (M_driver_memory_t *mem : {&big, &in, &out}) {
      ASSERT_SUCCESS(memory_free_sync(contexts[0], *mem));
      ASSERT_SUCCESS(
          memory_alloc_sync(contexts[0], mem == &big ? kBigSize : kSize, mem));
    }
  }

  // The same launch but for a map that is kept is another recording,
  // and nothing is released after it.
  for (auto residency : {M::Driver::QAIC_DEV_BUF_RESIDENT_CMD_BUF,
                         M::Driver::QAIC_DEV_BUF_RESIDENT_KEEP}) {
    const uint8_t kinds[] = {M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER,
                             M_DRIVER_DRAGONFLY_ARG_KIND_DESCRIPTORS};
    M::Driver::QAicBufferDescriptor_t desc = {};
    desc.buffer = reinterpret_cast<M::Driver::QAicBuf *>(address(in));
    desc.length = kSize;
    desc.residency = residency;
    std::vector<M::Driver::QAicBufferDescriptor_t> descs(kNumCores, desc);
    uint64_t outAddr = address(out);
    EXPECT_SUCCESS(execute(q, function, npuConfig(kCoreMask, kinds),
                           {&outAddr, descs.data()},
                           {8, descs.size() * sizeof(desc)}));
  }
  fill();
  launch(2);
  // Nor does a later queue release it, since the context still has the map.
  ASSERT_SUCCESS(queue_destroy(contexts[0], q));
  q = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[0], &q));
  fill();
  launch(2);

  EXPECT_SUCCESS(function_unload(contexts[0], count));
  for (M_driver_memory_t mem : {big, in, out, unread})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
}

// Feeds launches to a `MapCount` as a queue does.
// Sizes are in MiB, and a map of 16 or more costs 16 more than its size.
struct MapCountTest : ::testing::Test {
  using Descriptor = M::Driver::QAicBufferDescriptor_t;
  // An argument's descriptor on each core of the launch.
  using Argument = std::vector<Descriptor>;
  static constexpr uint64_t kBoth = 0x3;

  static Descriptor descriptor(uint64_t buffer, uint64_t size, bool deferred) {
    Descriptor desc = {};
    desc.buffer = reinterpret_cast<M::Driver::QAicBuf *>(buffer);
    desc.length = size << 20;
    desc.residency = M::Driver::QAIC_DEV_BUF_RESIDENT_CMD_BUF;
    desc.mapRule = deferred ? M::Driver::QAIC_DEV_BUF_DEFERRED_MAP
                            : M::Driver::QAIC_DEV_BUF_AUTO_MAP;
    return desc;
  }
  static Argument map(uint64_t buffer, uint64_t size) {
    return Argument(2, descriptor(buffer, size, /*deferred=*/false));
  }
  static Argument deferred(uint64_t buffer, uint64_t size) {
    return Argument(2, descriptor(buffer, size, /*deferred=*/true));
  }
  static Argument placeholder() { return deferred(1, 0); }

  // Launches on `cores`, and returns whether the launch releases the maps.
  bool launch(const std::vector<Argument> &args, uint64_t cores = kBoth) {
    std::vector<Descriptor> descs;
    for (uint32_t i = 0; i < (cores == kBoth ? 2u : 1u); ++i) {
      for (const Argument &arg : args)
        descs.push_back(arg[i]);
    }
    recordings.push_back(
        count.read(cores, descs, static_cast<uint32_t>(args.size())));
    const bool releases = count.wantsRelease(recordings.back());
    count.add(recordings.back(), releases);
    return releases;
  }

  // Passes the level where releases start, and empties the count again.
  void outgrow() {
    EXPECT_FALSE(launch({map(101, 3084)}));
    EXPECT_FALSE(launch({placeholder()}));
  }

  // Brings an empty count to 1800, where the next cheap launch releases.
  void fill() { EXPECT_FALSE(launch({map(100, 1784)})); }

  bool keepsMaps = false;
  M::Driver::MapCount count{keepsMaps};
  std::vector<M::Driver::LaunchMaps> recordings;
};

TEST_F(MapCountTest, MapsThatFitAreNeverReleased) {
  // 3099 in all, and small maps that add up to more than the level.
  Argument small = map(3, 0);
  for (Descriptor &desc : small)
    desc.length = 1000 << 10;
  for (int i = 0; i < 2000; ++i) {
    EXPECT_FALSE(launch({map(1, 1784)}));
    EXPECT_FALSE(launch({map(2, 1283), small}));
  }
  EXPECT_FALSE(launch({map(4, 1)})); // 3101.
  // From then on the maps are released from 1800 on.
  EXPECT_TRUE(launch({map(4, 1)}));
  fill();
  EXPECT_TRUE(launch({map(4, 1)}));
}

TEST_F(MapCountTest, CallersPlaceholderKeepsMapsBelowTheLevel) {
  for (uint64_t buffer = 1; buffer <= 5; ++buffer) {
    EXPECT_FALSE(launch({map(buffer, 1784)}));
    EXPECT_FALSE(launch({map(10, 16)}));
    EXPECT_FALSE(launch({placeholder()}));
  }
}

TEST_F(MapCountTest, RepeatedMapCountsOnce) {
  outgrow();
  for (int i = 0; i < 10; ++i)
    EXPECT_FALSE(launch({map(1, 884)})); // 900 once.
  EXPECT_FALSE(launch({map(2, 16)}));    // 932.
  EXPECT_FALSE(launch({map(3, 851)}));   // 1799.
  EXPECT_FALSE(launch({map(2, 16)}));    // Still 1799.
  EXPECT_FALSE(launch({map(1, 884)}));   // Still 1799.
  EXPECT_FALSE(launch({map(4, 85)}));    // 1900.
  EXPECT_TRUE(launch({map(2, 16)}));
}

TEST_F(MapCountTest, ReleaseStartsOverWithItsOwnMaps) {
  outgrow();
  fill();
  EXPECT_TRUE(launch({map(1, 16)})); // 32.
  EXPECT_FALSE(launch({map(1, 16)}));
  EXPECT_FALSE(launch({map(100, 1750)})); // 1798.
  EXPECT_TRUE(launch({map(2, 1)}));       // 1800, itself included.
  EXPECT_FALSE(launch({map(2, 1)}));
}

TEST_F(MapCountTest, OnlyALaunchThatAddsLittleReleases) {
  outgrow();
  fill();
  for (uint64_t buffer = 1; buffer <= 20; ++buffer)
    EXPECT_FALSE(launch({map(buffer, 49)}));
  EXPECT_TRUE(launch({map(21, 48)}));
}

TEST_F(MapCountTest, LaunchThatMapsMuchAgainDoesNotRelease) {
  outgrow();
  EXPECT_FALSE(launch({map(1, 241)}));
  EXPECT_FALSE(launch({map(2, 240)}));
  fill();
  EXPECT_FALSE(launch({map(1, 241)}));
  EXPECT_TRUE(launch({map(2, 240)}));
}

TEST_F(MapCountTest, CallersPlaceholderStartsOver) {
  outgrow();
  fill();
  EXPECT_FALSE(launch({map(1, 16), placeholder()}));
  EXPECT_FALSE(launch({map(2, 16)}));

  // A placeholder on fewer cores than hold maps,
  // or on only some cores of the launch, doesn't start the count over.
  fill();
  EXPECT_FALSE(launch({map(1, 16), placeholder()}, /*cores=*/1));
  Argument onOneCore = {placeholder()[0], map(3, 16)[1]};
  EXPECT_TRUE(launch({map(2, 16), onOneCore}));
}

TEST_F(MapCountTest, DeferredBufferIsNotCounted) {
  outgrow();
  EXPECT_FALSE(launch({map(1, 16), deferred(2, 4096)}));
  EXPECT_FALSE(launch({map(1, 16)}));
  fill();
  // Neither does it start the count over.
  EXPECT_FALSE(launch({map(3, 100), deferred(2, 4096)}));
  EXPECT_TRUE(launch({map(1, 16)}));
}

TEST_F(MapCountTest, MapNewToSomeCoresIsAddedButNotHeldTwice) {
  outgrow();
  EXPECT_FALSE(launch({map(1, 984)}, /*cores=*/1)); // 1000.
  EXPECT_FALSE(launch({map(1, 984)}));              // Still 1000.
  EXPECT_FALSE(launch({map(2, 16)}));
  EXPECT_FALSE(launch({map(3, 100)}, /*cores=*/1)); // Core 1 lacks it.
  fill();
  EXPECT_FALSE(launch({map(3, 100)}));
  EXPECT_TRUE(launch({map(3, 100)}));
}

TEST_F(MapCountTest, OnlyALaunchOnEveryCoreWithABufferReleases) {
  outgrow();
  fill();
  EXPECT_FALSE(launch({}));
  EXPECT_FALSE(launch({deferred(1, 64)}));
  EXPECT_FALSE(launch({map(1, 16)}, /*cores=*/1));
  EXPECT_TRUE(launch({map(1, 16)}));
}

TEST_F(MapCountTest, CoresWithTheirOwnMapsCountTheLargest) {
  outgrow();
  Argument perCore = {map(1, 884)[0], map(2, 800)[0]};
  for (int i = 0; i < 3; ++i)
    EXPECT_FALSE(launch({perCore}));   // 900 once.
  EXPECT_FALSE(launch({map(3, 851)})); // 1767.
  EXPECT_FALSE(launch({map(4, 16)}));  // 1799.
  EXPECT_TRUE(launch({map(5, 1)}));
}

TEST_F(MapCountTest, SmallMapCountsOnEveryLaunchPastTheLevel) {
  outgrow();
  Argument small = map(3, 0);
  for (Descriptor &desc : small)
    desc.length = 1000 << 10;           // Costs 2000 KiB.
  EXPECT_FALSE(launch({map(1, 1782)})); // 1798.
  EXPECT_FALSE(launch({small}));
  EXPECT_TRUE(launch({small}));
  EXPECT_FALSE(launch({map(1, 1782)}));
  EXPECT_FALSE(launch({map(2, 48), small})); // Adds more than 64.
}

TEST_F(MapCountTest, KeptMapIsNeverReleased) {
  outgrow();
  fill();
  // An inline argument has an empty descriptor, and keeps nothing.
  EXPECT_TRUE(launch({map(1, 16), Argument(2)}));
  Argument kept = map(2, 1);
  kept[1].residency = M::Driver::QAIC_DEV_BUF_RESIDENT_KEEP;
  EXPECT_FALSE(launch({kept}));
  fill();
  EXPECT_FALSE(launch({map(1, 16)}));
}

TEST_F(MapCountTest, FreedMapCountsAgain) {
  outgrow();
  EXPECT_FALSE(launch({map(1, 884)}));
  recordings.clear();
  count.forget(map(1, 884)[0].buffer);
  EXPECT_FALSE(launch({map(1, 884)}));
  EXPECT_TRUE(launch({map(2, 16)}));
}

TEST_F(MapCountTest, MapsThatFitCountOnceWhenRecordedAgain) {
  Argument perCore = {map(3, 84)[0], map(4, 84)[1]};
  for (int i = 0; i < 3; ++i) {
    EXPECT_FALSE(launch({map(1, 1784)}));
    EXPECT_FALSE(launch({map(2, 1084), perCore})); // 3000 in all.
    EXPECT_FALSE(launch({map(5, 16)}));            // 3032.
    recordings.clear();
    count.dropUnused();
  }
  // A freed buffer's map counts again, also when just one core has it.
  count.forget(map(4, 84)[0].buffer);
  EXPECT_FALSE(launch({perCore})); // 3132.
  EXPECT_TRUE(launch({map(5, 16)}));
}

// The other plugins reject unknown event flags and report a null event as
// `BAD_EVENT`; callers branching on the status see the same codes here.
TEST_F(DriverPluginContextTest, EventInvalidArgs) {
  M_driver_event_t event = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            event_create(
                contexts[0],
                static_cast<M_driver_event_flags_t>(~M_DRIVER_EVENT_FLAGS_ALL),
                &event));

  M_driver_queue_t q = nullptr;
  ASSERT_SUCCESS(queue_create(contexts[0], &q));
  bool ready = false;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_EVENT, event_destroy(contexts[0], nullptr));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_EVENT, event_synchronize(contexts[0], nullptr));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_EVENT,
            is_event_ready(contexts[0], nullptr, &ready));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_EVENT, queue_record_event(q, nullptr));
  M_driver_event_t nullEvent = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_EVENT, queue_wait_for_events(q, &nullEvent, 1));
  ASSERT_SUCCESS(queue_destroy(contexts[0], q));
}

TEST_F(DriverPluginContextTest, EventNullContext) {
  M_driver_event_t event = nullptr;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT,
            event_create(nullptr, M_DRIVER_EVENT_FLAG_NONE, &event));
  ASSERT_SUCCESS(event_create(contexts[0], M_DRIVER_EVENT_FLAG_NONE, &event));
  bool ready = false;
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT, event_destroy(nullptr, event));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT, event_synchronize(nullptr, event));
  EXPECT_EQ(M_DRIVER_STATUS_BAD_CONTEXT,
            is_event_ready(nullptr, event, &ready));
  ASSERT_SUCCESS(event_destroy(contexts[0], event));
}

// The HAL ABI reserves `INCOMPATIBLE` for a file type the plugin does not
// load, so a bundle meant for another plugin is told apart from a corrupt one.
TEST_F(DriverPluginContextTest, BundleLoadIncompatibleFileType) {
  std::string fileType("ptx");
  M_driver_static_bundle badBundle{.mapped_data = {.data = "fake", .size = 4},
                                   .file_type = fileType.c_str(),
                                   .file_type_len = fileType.size()};
  M_driver_bundle_compilation_options opts{};
  M_driver_runtime_bundle_t runtime = nullptr;
  M_driver_status_t status =
      bundle_load(contexts[0], &badBundle, &opts, &runtime);
  EXPECT_EQ(status, M_DRIVER_STATUS_INCOMPATIBLE);
  EXPECT_EQ(runtime, nullptr);

  // A file type the plugin loads, with data that isn't an ELF.
  std::string objectType("object");
  M_driver_static_bundle corrupt{.mapped_data = {.data = "fake", .size = 4},
                                 .file_type = objectType.c_str(),
                                 .file_type_len = objectType.size()};
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            bundle_load(contexts[0], &corrupt, &opts, &runtime));
  EXPECT_EQ(runtime, nullptr);
}

// Copies and fills between device buffers stage through host memory in
// 64 MiB chunks, so these sizes span several chunks plus a ragged tail.
static constexpr uint64_t kMultiChunkBytes = 2 * 64ull * 1024 * 1024 + 4100;

static std::vector<uint8_t> chunkTestBytes(uint64_t size) {
  std::vector<uint8_t> bytes(size);
  // Mix in the higher bits so a chunk landing at the wrong offset differs.
  for (uint64_t i = 0; i < size; ++i)
    bytes[i] = static_cast<uint8_t>(i ^ (i >> 8) ^ (i >> 16));
  return bytes;
}

TEST_F(DriverPluginQueueTest, StagedCopySpansChunks) {
  std::vector<uint8_t> content = chunkTestBytes(kMultiChunkBytes);
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t srcMem = nullptr;
    M_driver_memory_t dstMem = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, kMultiChunkBytes, &srcMem));
    ASSERT_SUCCESS(memory_alloc_sync(context, kMultiChunkBytes, &dstMem));

    M_driver_memory_view srcView{srcMem, /*offset=*/0, kMultiChunkBytes};
    M_driver_memory_view dstView{dstMem, /*offset=*/0, kMultiChunkBytes};
    EXPECT_SUCCESS(queue_copy_to_device(queue, &srcView, content.data()));
    EXPECT_SUCCESS(queue_copy_intra_device(queue, &dstView, &srcView));
    std::vector<uint8_t> result(kMultiChunkBytes, 0);
    EXPECT_SUCCESS(queue_copy_from_device(queue, result.data(), &dstView));
    EXPECT_SUCCESS(queue_synchronize(queue));
    EXPECT_TRUE(result == content);

    EXPECT_SUCCESS(memory_free_sync(context, dstMem));
    EXPECT_SUCCESS(memory_free_sync(context, srcMem));
  }
}

// An overlapping copy within one buffer must behave like memmove in either
// direction, though the chunks are staged one at a time.
TEST_F(DriverPluginQueueTest, StagedCopyOverlapsLikeMemmove) {
  constexpr uint64_t shift = 4096;
  constexpr uint64_t length = kMultiChunkBytes - shift;
  std::vector<uint8_t> content = chunkTestBytes(kMultiChunkBytes);
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t mem = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, kMultiChunkBytes, &mem));
    M_driver_memory_view whole{mem, /*offset=*/0, kMultiChunkBytes};
    M_driver_memory_view low{mem, /*offset=*/0, length};
    M_driver_memory_view high{mem, /*offset=*/shift, length};

    for (bool upward : {true, false}) {
      SCOPED_TRACE(upward ? "destination above source"
                          : "destination below source");
      std::vector<uint8_t> expected = content;
      std::memmove(expected.data() + (upward ? shift : 0),
                   expected.data() + (upward ? 0 : shift), length);

      EXPECT_SUCCESS(queue_copy_to_device(queue, &whole, content.data()));
      EXPECT_SUCCESS(upward ? queue_copy_intra_device(queue, &high, &low)
                            : queue_copy_intra_device(queue, &low, &high));
      std::vector<uint8_t> result(kMultiChunkBytes, 0);
      EXPECT_SUCCESS(queue_copy_from_device(queue, result.data(), &whole));
      EXPECT_SUCCESS(queue_synchronize(queue));
      EXPECT_TRUE(result == expected);
    }

    EXPECT_SUCCESS(memory_free_sync(context, mem));
  }
}

// The pattern restarts at the view's first byte, not the buffer's, and stays
// in phase across chunks.
TEST_F(DriverPluginQueueTest, StagedFillSpansChunks) {
  constexpr uint64_t offset = 4;
  constexpr uint64_t length = kMultiChunkBytes - offset;
  constexpr uint64_t pattern = 0xDEADBEEF;
  static_assert(length % 4 == 0);
  for (size_t i = 0; i < contexts.size(); i++) {
    M_driver_context_t context = contexts[i];
    M_driver_queue_t queue = queues[i];

    M_driver_memory_t mem = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, kMultiChunkBytes, &mem));
    M_driver_memory_view whole{mem, /*offset=*/0, kMultiChunkBytes};
    M_driver_memory_view tail{mem, offset, length};

    EXPECT_SUCCESS(queue_set_memory(queue, &whole, 0));
    EXPECT_SUCCESS(queue_fill(queue, &tail, pattern, /*value_size=*/4));
    std::vector<uint8_t> result(kMultiChunkBytes, 0xFF);
    EXPECT_SUCCESS(queue_copy_from_device(queue, result.data(), &whole));
    EXPECT_SUCCESS(queue_synchronize(queue));

    std::vector<uint8_t> expected(kMultiChunkBytes, 0);
    for (uint64_t b = 0; b < length; ++b)
      expected[offset + b] = static_cast<uint8_t>(pattern >> (8 * (b % 4)));
    EXPECT_TRUE(result == expected);

    EXPECT_SUCCESS(memory_free_sync(context, mem));
  }
}

static std::vector<char> readKernel(const char *envVar) {
  const char *path = std::getenv(envVar);
  EXPECT_NE(path, nullptr) << envVar << " is not set";
  if (path == nullptr)
    return {};
  std::ifstream file(path, std::ios::binary);
  EXPECT_TRUE(file) << "cannot open " << path;
  return std::vector<char>(std::istreambuf_iterator<char>(file), {});
}

// Both kernel builds define this, with different steps.
static const std::string kSharedName =
    "add_kernel_step_under_a_shared_long_name";

// Two graphs can compile kernels with one name and different bodies, and each
// has to run its own.
TEST_F(DriverPluginExecuteTest, SameNameFromTwoBundles) {
  std::vector<char> step2Kernel = readKernel("DRAGONFLY_TEST_KERNEL_STEP2");
  ASSERT_FALSE(step2Kernel.empty());
  std::string fileType("elf");
  M_driver_bundle_compilation_options opts{"", 0, -1};
  std::vector<char> *images[] = {&kernel, &step2Kernel};
  M_driver_runtime_bundle_t bundles[2] = {};
  M_driver_function_t functions[2] = {};
  for (int i = 0; i < 2; ++i) {
    M_driver_static_bundle staticBundle{
        .mapped_data = {.data = images[i]->data(), .size = images[i]->size()},
        .file_type = fileType.c_str(),
        .file_type_len = fileType.size()};
    ASSERT_SUCCESS(bundle_load(contexts[0], &staticBundle, &opts, &bundles[i]));
    ASSERT_SUCCESS(function_load(contexts[0], bundles[i], kSharedName.c_str(),
                                 kSharedName.size(), &functions[i]));
  }

  std::vector<uint32_t> input(kNumElements, 40);
  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, &out));
  M_driver_memory_view inView{in, /*offset=*/0, kSize};
  ASSERT_SUCCESS(copy_to_device_sync(contexts[0], &inView, input.data()));
  uint64_t outAddr = address(out), inAddr = address(in);
  for (uint32_t step = 1; step <= 2; ++step) {
    EXPECT_SUCCESS(execute(q, functions[step - 1], npuConfig(0x1),
                           {&outAddr, &inAddr}, {8, 8}));
    std::vector<uint8_t> bytes = read(out, kSize);
    uint32_t word = 0;
    std::memcpy(&word, bytes.data(), sizeof(word));
    EXPECT_EQ(input[0] + step, word) << "step " << step;
  }

  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
  for (int i = 0; i < 2; ++i) {
    EXPECT_SUCCESS(function_unload(contexts[0], functions[i]));
    EXPECT_SUCCESS(bundle_unload(contexts[0], bundles[i]));
  }
}

// A process may destroy a device's context and create another, as each case of
// a test suite does, and the new one has to load and launch its own kernels,
// including one named like a kernel of the destroyed context.
TEST_F(DriverPluginDeviceTest, ContextRecreatedAfterLaunch) {
  std::vector<char> kernels[] = {readKernel("DRAGONFLY_TEST_KERNEL"),
                                 readKernel("DRAGONFLY_TEST_KERNEL_STEP2")};
  ASSERT_FALSE(kernels[0].empty() || kernels[1].empty());
  constexpr uint64_t kSize = 64;

  for (uint32_t round = 0; round < 3; ++round) {
    SCOPED_TRACE("context " + std::to_string(round));
    const uint32_t step = round % 2 + 1;
    std::vector<char> &image = kernels[step - 1];
    M_driver_context_t context = nullptr;
    ASSERT_SUCCESS(context_create(devices[0], &context));

    std::string fileType("elf");
    M_driver_static_bundle staticBundle{
        .mapped_data = {.data = image.data(), .size = image.size()},
        .file_type = fileType.c_str(),
        .file_type_len = fileType.size()};
    M_driver_bundle_compilation_options opts{"", 0, -1};
    M_driver_runtime_bundle_t bundle = nullptr;
    ASSERT_SUCCESS(bundle_load(context, &staticBundle, &opts, &bundle));
    M_driver_function_t function = nullptr;
    ASSERT_SUCCESS(function_load(context, bundle, kSharedName.c_str(),
                                 kSharedName.size(), &function));

    M_driver_memory_t in = nullptr, out = nullptr;
    ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &in));
    ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &out));
    std::vector<uint32_t> input(kSize / sizeof(uint32_t), 40 + round);
    M_driver_memory_view inView{in, /*offset=*/0, kSize};
    M_driver_memory_view outView{out, /*offset=*/0, kSize};
    ASSERT_SUCCESS(copy_to_device_sync(context, &inView, input.data()));
    ASSERT_SUCCESS(set_memory_sync(context, &outView, 0));

    M_driver_queue_t queue = nullptr;
    ASSERT_SUCCESS(queue_create(context, &queue));
    uint64_t outAddr = 0, inAddr = 0;
    ASSERT_SUCCESS(memory_property(out, "address", &outAddr));
    ASSERT_SUCCESS(memory_property(in, "address", &inAddr));
    void *args[] = {&outAddr, &inAddr};
    uint64_t argSizes[] = {sizeof(outAddr), sizeof(inAddr)};
    M_driver_queue_execute_config_t config{
        .mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU,
        .config = {.npu = {.cuBitmask = 0x3}}};
    EXPECT_SUCCESS(queue_execute(queue, function, &config, args, argSizes, 2));
    std::vector<uint32_t> result(kSize / sizeof(uint32_t), 0);
    EXPECT_SUCCESS(queue_copy_from_device(queue, result.data(), &outView));
    EXPECT_SUCCESS(queue_synchronize(queue));
    EXPECT_EQ(input[0] + step, result[0]);
    EXPECT_EQ(input[1] + step, result[1]);
    EXPECT_EQ(0u, result[2]);

    EXPECT_SUCCESS(queue_destroy(context, queue));
    EXPECT_SUCCESS(memory_free_sync(context, in));
    EXPECT_SUCCESS(memory_free_sync(context, out));
    EXPECT_SUCCESS(function_unload(context, function));
    EXPECT_SUCCESS(bundle_unload(context, bundle));
    ASSERT_SUCCESS(context_destroy(context));
  }
}

// Loads the qshmem extension, and runs a callable once per rank, each on its
// own thread, since qshmem's collective calls block until every rank has made
// them.
struct DragonflyQshmem {
  DragonflyQshmem() = default;
  explicit DragonflyQshmem(void *soHandle) {
#define LOAD(name)                                                             \
  name = reinterpret_cast<decltype(&M_driver_dragonfly_qshmem_##name)>(        \
      dlsym(soHandle, "M_driver_dragonfly_qshmem_" #name))
    LOAD(available);
    LOAD(get_unique_id);
    LOAD(comm_init);
    alloc = reinterpret_cast<decltype(&M_driver_dragonfly_qshmem_malloc)>(
        dlsym(soHandle, "M_driver_dragonfly_qshmem_malloc"));
    LOAD(finalize);
#undef LOAD
  }

  bool loaded() const {
    return available && get_unique_id && comm_init && alloc && finalize;
  }

  template <typename F>
  static std::vector<M_driver_status_t> onEachRank(uint32_t nRanks, F f) {
    std::vector<M_driver_status_t> statuses(nRanks, M_DRIVER_STATUS_SUCCESS);
    std::vector<std::thread> threads;
    for (uint32_t rank = 0; rank < nRanks; ++rank)
      threads.emplace_back([&, rank] { statuses[rank] = f(rank); });
    for (std::thread &thread : threads)
      thread.join();
    return statuses;
  }

  // Joins every context to one communicator.
  std::vector<M_driver_dragonfly_qshmem_comm_t>
  init(const std::vector<M_driver_context_t> &contexts) {
    auto nRanks = static_cast<uint32_t>(contexts.size());
    uint8_t id[M_DRIVER_DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES] = {};
    EXPECT_EQ(M_DRIVER_STATUS_SUCCESS, get_unique_id(contexts[0], id));
    std::vector<M_driver_dragonfly_qshmem_comm_t> comms(nRanks, nullptr);
    for (M_driver_status_t status : onEachRank(nRanks, [&](uint32_t rank) {
           return comm_init(contexts[rank], id, rank, nRanks, &comms[rank]);
         }))
      EXPECT_EQ(M_DRIVER_STATUS_SUCCESS, status);
    return comms;
  }

  // Allocates one symmetric buffer across `comms`.
  std::vector<M_driver_memory_t>
  allocate(const std::vector<M_driver_dragonfly_qshmem_comm_t> &comms,
           uint64_t size, uint32_t kind) {
    std::vector<M_driver_memory_t> mems(comms.size(), nullptr);
    for (M_driver_status_t status :
         onEachRank(static_cast<uint32_t>(comms.size()), [&](uint32_t rank) {
           return alloc(comms[rank], size, kind, &mems[rank]);
         }))
      EXPECT_EQ(M_DRIVER_STATUS_SUCCESS, status);
    return mems;
  }

  decltype(&M_driver_dragonfly_qshmem_available) available = nullptr;
  decltype(&M_driver_dragonfly_qshmem_get_unique_id) get_unique_id = nullptr;
  decltype(&M_driver_dragonfly_qshmem_comm_init) comm_init = nullptr;
  decltype(&M_driver_dragonfly_qshmem_malloc) alloc = nullptr;
  decltype(&M_driver_dragonfly_qshmem_finalize) finalize = nullptr;
};

struct DriverPluginQshmemTest : DriverPluginQueueTest {
  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    if (contexts.size() < 2)
      GTEST_SKIP() << "qshmem needs two devices";
    qshmem = DragonflyQshmem(soHandle);
    ASSERT_TRUE(qshmem.loaded());
    bool available = false;
    ASSERT_SUCCESS(qshmem.available(contexts[0], &available));
    if (!available) {
      EXPECT_EQ(M_DRIVER_STATUS_UNSUPPORTED,
                qshmem.get_unique_id(contexts[0], id));
      GTEST_SKIP() << "this SDK has no qshmem";
    }
  }

  DragonflyQshmem qshmem;
  uint8_t id[M_DRIVER_DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES] = {};
};

// A symmetric buffer is plugin memory: it has a device address, core copies
// reach it, and freeing it frees it at once. Finalize frees what's left.
TEST_F(DriverPluginQshmemTest, MallocRegistersPluginMemory) {
  auto comms = qshmem.init(contexts);
  ASSERT_FALSE(HasFailure());
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG,
            qshmem.alloc(comms[0], 0, M_DRIVER_DRAGONFLY_QSHMEM_DATA, nullptr));

  auto *inBandCopyCount = reinterpret_cast<uint64_t (*)()>(
      dlsym(soHandle, "M_driver_dragonfly_in_band_copy_count"));
  ASSERT_NE(inBandCopyCount, nullptr);
  constexpr uint64_t kDataBytes = 4096;
  auto data =
      qshmem.allocate(comms, kDataBytes, M_DRIVER_DRAGONFLY_QSHMEM_DATA);
  auto signals = qshmem.allocate(comms, 4096, M_DRIVER_DRAGONFLY_QSHMEM_SIGNAL);
  ASSERT_FALSE(HasFailure());
  for (size_t rank = 0; rank < comms.size(); ++rank) {
    uint64_t address = 0;
    ASSERT_SUCCESS(memory_property(data[rank], "address", &address));
    EXPECT_NE(0u, address);
    std::vector<uint8_t> written(kDataBytes), read(kDataBytes, 0);
    for (uint64_t i = 0; i < kDataBytes; ++i)
      written[i] = static_cast<uint8_t>(i * 7 + rank);
    M_driver_memory_view view{data[rank], /*offset=*/0, kDataBytes};
    ASSERT_SUCCESS(queue_copy_to_device(queues[rank], &view, written.data()));
    ASSERT_SUCCESS(queue_copy_from_device(queues[rank], read.data(), &view));
    EXPECT_EQ(written, read) << "rank " << rank;

    // A symmetric buffer takes no copy command, so copies of pinned memory
    // reach it the way pageable ones do.
    M_driver_memory_t pinned = nullptr;
    ASSERT_SUCCESS(memory_alloc_pinned(contexts[rank], kDataBytes, &pinned));
    uint64_t hostAddress = 0;
    ASSERT_SUCCESS(memory_property(pinned, "host_address", &hostAddress));
    auto *host = reinterpret_cast<uint8_t *>(hostAddress);
    std::fill(host, host + kDataBytes, 0x3c);
    uint64_t inBandBefore = inBandCopyCount();
    ASSERT_SUCCESS(queue_copy_to_device(queues[rank], &view, host));
    std::fill(host, host + kDataBytes, 0);
    ASSERT_SUCCESS(queue_copy_from_device(queues[rank], host, &view));
    ASSERT_SUCCESS(queue_synchronize(queues[rank]));
    EXPECT_EQ(std::vector<uint8_t>(kDataBytes, 0x3c),
              std::vector<uint8_t>(host, host + kDataBytes))
        << "rank " << rank;
    EXPECT_EQ(inBandBefore, inBandCopyCount());
    EXPECT_SUCCESS(memory_free_pinned(contexts[rank], pinned));

    // An interior address resolves into the buffer too.
    M_driver_memory_t interior = nullptr;
    ASSERT_SUCCESS(memory_wrap(contexts[rank], address + 64, 64,
                               /*owning=*/false, &interior));
    EXPECT_SUCCESS(memory_free_sync(contexts[rank], interior));
  }

  // DATA goes through the core free; finalize frees SIGNAL.
  for (size_t rank = 0; rank < comms.size(); ++rank)
    EXPECT_SUCCESS(memory_free_sync(contexts[rank], data[rank]));
  for (M_driver_status_t finalized : DragonflyQshmem::onEachRank(
           static_cast<uint32_t>(comms.size()),
           [&](uint32_t rank) { return qshmem.finalize(comms[rank]); }))
    EXPECT_EQ(M_DRIVER_STATUS_SUCCESS, finalized);
  // The finalized buffer's handle frees nothing, and its address no longer
  // resolves.
  for (size_t rank = 0; rank < comms.size(); ++rank) {
    uint64_t address = 0;
    ASSERT_SUCCESS(memory_property(signals[rank], "address", &address));
    M_driver_memory_t stale = nullptr;
    EXPECT_EQ(
        M_DRIVER_STATUS_BAD_MEMORY,
        memory_wrap(contexts[rank], address, 4096, /*owning=*/false, &stale));
    EXPECT_SUCCESS(memory_free_sync(contexts[rank], signals[rank]));
  }
}

// The HAL DeviceContext wraps a copy's device address for the call and frees
// the wrap right after. A symmetric buffer takes no copy command, so its copy
// into pinned memory is deferred, and the free must leave it pending: landing
// it would make the host wait for the whole queue on every such copy.
TEST_F(DriverPluginQshmemTest, FreeingAWrapLeavesDeferredCopiesPending) {
  auto comms = qshmem.init(contexts);
  ASSERT_FALSE(HasFailure());
  constexpr uint64_t kDataBytes = 4096;
  auto data =
      qshmem.allocate(comms, kDataBytes, M_DRIVER_DRAGONFLY_QSHMEM_DATA);
  ASSERT_FALSE(HasFailure());

  std::vector<uint8_t> written(kDataBytes);
  for (uint64_t i = 0; i < kDataBytes; ++i)
    written[i] = static_cast<uint8_t>(i * 7 + 1);
  M_driver_memory_view view{data[0], /*offset=*/0, kDataBytes};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &view, written.data()));

  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(contexts[0], kDataBytes, &pinned));
  uint64_t hostAddress = 0;
  ASSERT_SUCCESS(memory_property(pinned, "host_address", &hostAddress));
  auto *host = reinterpret_cast<uint8_t *>(hostAddress);
  std::fill(host, host + kDataBytes, 0xee);

  uint64_t address = 0;
  ASSERT_SUCCESS(memory_property(data[0], "address", &address));
  M_driver_memory_t wrap = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], address, kDataBytes,
                             /*owning=*/false, &wrap));
  M_driver_memory_view wrapView{wrap, /*offset=*/0, kDataBytes};
  EXPECT_SUCCESS(queue_copy_from_device(queues[0], host, &wrapView));
  EXPECT_SUCCESS(memory_free_sync(contexts[0], wrap));
  // A deferred copy lands by the next synchronize, not before.
  EXPECT_EQ(0xee, host[0]);

  EXPECT_SUCCESS(queue_synchronize(queues[0]));
  EXPECT_EQ(written, std::vector<uint8_t>(host, host + kDataBytes));

  EXPECT_SUCCESS(memory_free_pinned(contexts[0], pinned));
  for (size_t rank = 0; rank < comms.size(); ++rank)
    EXPECT_SUCCESS(memory_free_sync(contexts[rank], data[rank]));
  for (M_driver_status_t finalized : DragonflyQshmem::onEachRank(
           static_cast<uint32_t>(comms.size()),
           [&](uint32_t rank) { return qshmem.finalize(comms[rank]); }))
    EXPECT_EQ(M_DRIVER_STATUS_SUCCESS, finalized);
}

// The device rejects a release that names an on-chip buffer.
// So a launch names another one, or doesn't release when it has no other.
TEST_F(DriverPluginFreshExecuteTest, ReleaseNamesNoOnChipBuffer) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "qshmem needs two devices";
  DragonflyQshmem qshmem(soHandle);
  ASSERT_TRUE(qshmem.loaded());
  bool available = false;
  ASSERT_SUCCESS(qshmem.available(contexts[0], &available));
  if (!available)
    GTEST_SKIP() << "this SDK has no qshmem";
  auto comms = qshmem.init(contexts);
  auto signals = qshmem.allocate(comms, 4096, M_DRIVER_DRAGONFLY_QSHMEM_SIGNAL);
  ASSERT_FALSE(HasFailure());

  M_driver_memory_t big = nullptr, in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[0], 512ull << 20, &big));
  for (M_driver_memory_t *mem : {&in, &out})
    ASSERT_SUCCESS(memory_alloc_sync(contexts[0], kSize, mem));
  M_driver_function_t count = nullptr;
  std::string funcName("increment_and_count");
  ASSERT_SUCCESS(function_load(contexts[0], bundle, funcName.c_str(),
                               funcName.size(), &count));
  char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  ASSERT_SUCCESS(
      device_property(devices[0], M_DRIVER_DEVICE_PROPERTY_ARCH, arch));
  const bool releases = std::string(arch) == "aic100";

  // A view has its own address range, and is on-chip as well.
  uint64_t signalAddr = address(signals[0]);
  M_driver_memory_t signalView = nullptr;
  ASSERT_SUCCESS(memory_wrap(contexts[0], signalAddr, 2048, /*owning=*/false,
                             &signalView));
  uint64_t viewAddr = address(signalView);
  EXPECT_NE(signalAddr, viewAddr);
  uint64_t inAddr = address(in), outAddr = address(out);
  for (bool onlyOnChip : {false, true}) {
    SCOPED_TRACE(onlyOnChip ? "only on-chip" : "on-chip first");
    // As in `LaunchReleasesMaps`, enough for the next cheap launch to release.
    for (uint32_t i = 0; i < 6; ++i) {
      uint64_t bigAddr = address(big) + 256 * i;
      EXPECT_SUCCESS(execute(q, function, npuConfig(0x1),
                             {&outAddr, &inAddr, &bigAddr}, {8, 8, 8}));
    }
    if (onlyOnChip) {
      M::Driver::QAicBufferDescriptor_t desc = {};
      desc.buffer = reinterpret_cast<M::Driver::QAicBuf *>(signalAddr);
      desc.length = 4096;
      desc.residency = M::Driver::QAIC_DEV_BUF_RESIDENT_CMD_BUF;
      const uint8_t kinds[] = {M_DRIVER_DRAGONFLY_ARG_KIND_DESCRIPTORS,
                               M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER};
      EXPECT_SUCCESS(execute(q, count, npuConfig(0x1, kinds),
                             {&desc, &viewAddr}, {sizeof(desc), 8}));
    } else {
      EXPECT_SUCCESS(
          execute(q, count, npuConfig(0x1), {&signalAddr, &inAddr}, {8, 8}));
    }
    // It releases only when the launch before it didn't.
    EXPECT_SUCCESS(
        execute(q, count, npuConfig(0x1), {&outAddr, &inAddr}, {8, 8}));
    EXPECT_SUCCESS(queue_synchronize(q));
    std::vector<uint8_t> bytes = read(out, kSize);
    uint32_t numArgs = 0;
    std::memcpy(&numArgs, &bytes[8 * sizeof(numArgs)], sizeof(numArgs));
    EXPECT_EQ(releases && onlyOnChip ? 3u : 2u, numArgs);
  }

  EXPECT_SUCCESS(function_unload(contexts[0], count));
  for (M_driver_memory_t mem : {big, in, out, signalView})
    EXPECT_SUCCESS(memory_free_sync(contexts[0], mem));
  for (M_driver_status_t finalized : DragonflyQshmem::onEachRank(
           static_cast<uint32_t>(comms.size()),
           [&](uint32_t rank) { return qshmem.finalize(comms[rank]); })) {
    EXPECT_EQ(M_DRIVER_STATUS_SUCCESS, finalized);
  }
  for (size_t rank = 0; rank < comms.size(); ++rank)
    EXPECT_SUCCESS(memory_free_sync(contexts[rank], signals[rank]));
}

// A context finalizes the communicators and frees the symmetric buffers still
// live on it, so a process that never finalizes leaves its devices clean.
TEST_F(DriverPluginDeviceTest, QshmemTornDownWithContext) {
  if (devices.size() < 2)
    GTEST_SKIP() << "qshmem needs two devices";
  DragonflyQshmem qshmem(soHandle);
  ASSERT_TRUE(qshmem.loaded());
  for (uint32_t round = 0; round < 2; ++round) {
    SCOPED_TRACE("round " + std::to_string(round));
    std::vector<M_driver_context_t> contexts;
    for (M_driver_device_t device : devices) {
      M_driver_context_t context = nullptr;
      ASSERT_SUCCESS(context_create(device, &context));
      contexts.push_back(context);
    }
    bool available = false;
    ASSERT_SUCCESS(qshmem.available(contexts[0], &available));
    if (available) {
      auto comms = qshmem.init(contexts);
      qshmem.allocate(comms, 4096, M_DRIVER_DRAGONFLY_QSHMEM_DATA);
      qshmem.allocate(comms, 4096, M_DRIVER_DRAGONFLY_QSHMEM_SIGNAL);
    }
    for (M_driver_context_t context : contexts)
      ASSERT_SUCCESS(context_destroy(context));
    if (!available)
      GTEST_SKIP() << "this SDK has no qshmem";
  }
}

// Loads the profiling extension.
struct DragonflyProfiling {
  explicit DragonflyProfiling(void *soHandle)
      : start(reinterpret_cast<decltype(start)>(
            dlsym(soHandle, "M_driver_dragonfly_profiling_start"))),
        stop(reinterpret_cast<decltype(stop)>(
            dlsym(soHandle, "M_driver_dragonfly_profiling_stop"))),
        active(reinterpret_cast<decltype(active)>(
            dlsym(soHandle, "M_driver_dragonfly_profiling_active"))) {}

  bool loaded() const { return start && stop && active; }

  // Starts a trace session, the one kind JIT profiling supports, under the
  // test's temporary directory. Each session gets its own prefix because the
  // SDK refuses to overwrite a dump.
  M_driver_status_t startTrace(M_driver_context_t context) {
    constexpr uint32_t kTraceType = 2;
    const char *dir = std::getenv("TEST_TMPDIR");
    static std::atomic<uint32_t> sessions = 0;
    prefix = "dragonfly_plugin_test_" + std::to_string(sessions++);
    return start(context, /*level=*/1, kTraceType, prefix.c_str(), dir);
  }

  std::string prefix;

  bool isActive(M_driver_context_t context) const {
    bool value = false;
    EXPECT_EQ(M_DRIVER_STATUS_SUCCESS, active(context, &value));
    return value;
  }

  decltype(&M_driver_dragonfly_profiling_start) start;
  decltype(&M_driver_dragonfly_profiling_stop) stop;
  decltype(&M_driver_dragonfly_profiling_active) active;
};

TEST_F(DriverPluginExecuteTest, ProfilingStartStop) {
  DragonflyProfiling profiling(soHandle);
  ASSERT_TRUE(profiling.loaded());
  M_driver_context_t context = contexts[0];
  EXPECT_FALSE(profiling.isActive(context));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, profiling.stop(context));

  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &out));
  // Work queued before the start finishes outside the session.
  EXPECT_SUCCESS(increment(q, out, in));
  ASSERT_SUCCESS(profiling.startTrace(context));
  EXPECT_TRUE(profiling.isActive(context));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, profiling.startTrace(context));
  EXPECT_SUCCESS(increment(q, out, in));
  EXPECT_SUCCESS(profiling.stop(context));
  EXPECT_FALSE(profiling.isActive(context));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, profiling.stop(context));

  // A second session on the same context.
  ASSERT_SUCCESS(profiling.startTrace(context));
  EXPECT_SUCCESS(profiling.stop(context));
  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(context, mem));
}

// A MAX profiler trace and the profiling extension share a context's one
// session, and each stops only a session it started.
TEST_F(DriverPluginExecuteTest, ProfilerSeamSharesTheSession) {
  DragonflyProfiling profiling(soHandle);
  ASSERT_TRUE(profiling.loaded());
  auto *start = reinterpret_cast<bool (*)(const char *)>(
      dlsym(RTLD_DEFAULT, "AsyncRT_qaic_impl_startProfilingActiveDevices"));
  auto *stop = reinterpret_cast<void (*)()>(
      dlsym(RTLD_DEFAULT, "AsyncRT_qaic_impl_stopProfilingActiveDevices"));
  ASSERT_NE(start, nullptr);
  ASSERT_NE(stop, nullptr);
  M_driver_context_t context = contexts[0];
  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &out));
  // Brings up the JIT device.
  ASSERT_SUCCESS(increment(q, out, in));
  ASSERT_SUCCESS(queue_synchronize(q));
  const char *tmp = std::getenv("TEST_TMPDIR");
  std::filesystem::path dir =
      std::filesystem::path(tmp ? tmp : "/tmp") / "dragonfly_profiler_shared";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  ASSERT_SUCCESS(profiling.startTrace(context));
  start(dir.c_str());
  stop();
  EXPECT_TRUE(profiling.isActive(context));
  EXPECT_SUCCESS(profiling.stop(context));

  ASSERT_TRUE(start(dir.c_str()));
  EXPECT_TRUE(profiling.isActive(context));
  EXPECT_EQ(M_DRIVER_STATUS_INVALID_ARG, profiling.startTrace(context));
  EXPECT_SUCCESS(increment(q, in, out));
  EXPECT_SUCCESS(queue_synchronize(q));
  stop();
  EXPECT_FALSE(profiling.isActive(context));

  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(context, mem));
}

// Races starts on one thread against stops on another. No two sessions
// overlap, because a start finds the session running until the SDK has stopped
// it.
TEST_F(DriverPluginExecuteTest, ProfilingStartRacesStop) {
  ASSERT_TRUE(DragonflyProfiling(soHandle).loaded());
  M_driver_context_t context = contexts[0];
  M_driver_memory_t in = nullptr, out = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &in));
  ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &out));
  // Each thread stops only a session it started.
  auto run = [&] {
    DragonflyProfiling profiling(soHandle);
    for (int round = 0; round < 8; ++round) {
      M_driver_status_t started = profiling.startTrace(context);
      if (started == M_DRIVER_STATUS_INVALID_ARG)
        continue;
      EXPECT_SUCCESS(started);
      if (started != M_DRIVER_STATUS_SUCCESS)
        continue;
      // Queues work for the stop to drain, in order to land the other
      // thread's start inside the drain.
      EXPECT_SUCCESS(increment(q, out, in));
      EXPECT_SUCCESS(profiling.stop(context));
    }
  };
  std::thread other(run);
  run();
  other.join();
  EXPECT_FALSE(DragonflyProfiling(soHandle).isActive(context));
  for (M_driver_memory_t mem : {in, out})
    EXPECT_SUCCESS(memory_free_sync(context, mem));
}

// A context ends a running session before it releases the JIT device. The
// next context on the device can then profile.
TEST_F(DriverPluginDeviceTest, ProfilingStoppedWithContext) {
  DragonflyProfiling profiling(soHandle);
  ASSERT_TRUE(profiling.loaded());
  for (uint32_t round = 0; round < 2; ++round) {
    SCOPED_TRACE("context " + std::to_string(round));
    M_driver_context_t context = nullptr;
    ASSERT_SUCCESS(context_create(devices[0], &context));
    ASSERT_SUCCESS(profiling.startTrace(context));
    EXPECT_TRUE(profiling.isActive(context));
    ASSERT_SUCCESS(context_destroy(context));
  }
}
