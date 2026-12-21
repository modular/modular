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
// Tests for the driver C API (MLRT/Driver/CAPI/DriverCAPI.h).
//
// The CPU device is always available, so the device, stream, buffer and copy
// tests run everywhere, including on a machine with no accelerator. Tests that
// need an accelerator skip when there is none, so this file is meaningful on a
// developer workstation and on a GPU host alike.
//
//===----------------------------------------------------------------------===//

#include "MLRT/Driver/CAPI/DriverCAPI.h"

#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "MLRT/lib/Driver/DeviceContext/DeviceContextInternal.h"
#include "MLRT/lib/Driver/MemoryManager/MemoryManager.h"

#include "CAPITestHelpers.h"

#include "gtest/gtest.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <regex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <dlfcn.h>
#include <unistd.h>

// The build defines this only under the HAL device context, and the test is
// compiled with every undefined macro in an #if treated as an error, so the
// classic build spells out the zero.
#ifndef MODULAR_HAL_DEVICE_CONTEXT
#define MODULAR_HAL_DEVICE_CONTEXT 0
#endif

#if !MODULAR_HAL_DEVICE_CONTEXT
#include "MLRT/Driver/DeviceContext/DeviceGraphBuilder.h"
#endif

using namespace capi_test;

namespace {

/// The vendor's creation flags for `stream` (`cuStreamGetFlags` /
/// `hipStreamGetFlags`); nullopt on a backend without them. The driver has
/// already loaded the vendor library, so RTLD_NOLOAD finds it.
std::optional<unsigned> vendorStreamFlags(const M_DriverDevice *device,
                                          const M_DriverStream *stream) {
  char api[32] = {};
  if (M_DriverDeviceApi(device, api, sizeof(api)) == 0)
    return std::nullopt;
  const char *library = nullptr;
  const char *symbol = nullptr;
  if (std::strcmp(api, "cuda") == 0) {
    library = "libcuda.so.1";
    symbol = "cuStreamGetFlags";
  } else if (std::strcmp(api, "hip") == 0) {
    library = "libamdhip64.so";
    symbol = "hipStreamGetFlags";
  } else {
    return std::nullopt;
  }
  void *handle = dlopen(library, RTLD_NOW | RTLD_NOLOAD);
  if (handle == nullptr) {
    ADD_FAILURE() << library << " is not loaded";
    return std::nullopt;
  }
  using GetFlags = int (*)(void *, unsigned *);
  auto getFlags = reinterpret_cast<GetFlags>(dlsym(handle, symbol));
  void *native = nullptr;
  unsigned flags = 0;
  const bool ok = getFlags != nullptr &&
                  M_DriverStreamNativeHandle(stream, &native) == M_DRIVER_OK &&
                  native != nullptr && getFlags(native, &flags) == 0;
  dlclose(handle);
  if (!ok) {
    ADD_FAILURE() << symbol << " did not answer for the stream";
    return std::nullopt;
  }
  return flags;
}

bool hasApi(const M_DriverDevice *device, const char *name) {
  char api[32] = {};
  return M_DriverDeviceApi(device, api, sizeof(api)) != 0 &&
         std::strcmp(api, name) == 0;
}

/// CI's CUDA devices, and its HIP devices in a HAL build, always export.
bool mustExportDmaBufs(const M_DriverDevice *device) {
  return hasApi(device, "cuda") ||
         (MODULAR_HAL_DEVICE_CONTEXT && hasApi(device, "hip"));
}

void expectDmaBufAndClose(int fd, uint64_t size) {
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

} // namespace

//===----------------------------------------------------------------------===//
// Version
//===----------------------------------------------------------------------===//

TEST(DriverCApi, VersionMatchesTheHeader) {
  const uint32_t version = M_DriverCApiVersion();
  EXPECT_EQ(version,
            (static_cast<uint32_t>(M_DRIVER_CAPI_VERSION_MAJOR) << 24) |
                (static_cast<uint32_t>(M_DRIVER_CAPI_VERSION_MINOR) << 16) |
                static_cast<uint32_t>(M_DRIVER_CAPI_VERSION_PATCH));
  EXPECT_EQ(version >> 24, 2u);
  EXPECT_EQ((version >> 16) & 0xffu, 4u);
  EXPECT_EQ(version & 0xffffu, 0u);

  // The query returns no status, so it leaves the message of an earlier
  // failure in place for the caller to read.
  uint64_t id = 0;
  EXPECT_EQ(M_DriverDeviceId(nullptr, &id), M_DRIVER_INVALID_ARGUMENT);
  const std::string before = lastError();
  ASSERT_FALSE(before.empty());
  EXPECT_EQ(M_DriverCApiVersion(), version);
  EXPECT_EQ(lastError(), before);
}

//===----------------------------------------------------------------------===//
// Errors
//===----------------------------------------------------------------------===//

TEST(DriverCApi, ErrorMessageIsEmptyAfterSuccessAndSizedAfterFailure) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  // Success clears the message.
  EXPECT_EQ(M_DriverLastErrorMessage(nullptr, 0), 0u);
  EXPECT_EQ(M_DriverLastErrorMessage(nullptr, 0), 0u);

  // A failure reports a message, and the required size includes the NUL.
  const M_DriverStatus status = M_DriverDeviceId(nullptr, nullptr);
  EXPECT_EQ(status, M_DRIVER_INVALID_ARGUMENT);
  const size_t needed = M_DriverLastErrorMessage(nullptr, 0);
  ASSERT_GT(needed, 1u);

  // A buffer too small is left alone, but still reports the required size.
  std::vector<char> small(1, '\x7f');
  EXPECT_EQ(M_DriverLastErrorMessage(small.data(), small.size()), needed);
  EXPECT_EQ(small[0], '\x7f');

  std::vector<char> message(needed, '\0');
  EXPECT_EQ(M_DriverLastErrorMessage(message.data(), message.size()), needed);
  EXPECT_STREQ(message.data(), lastError().c_str());
}

TEST(DriverCApi, RejectsNullAndOutOfRangeArguments) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  EXPECT_EQ(M_DriverDeviceId(device.get(), nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverDeviceSynchronize(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverStreamCreate(device.get(), nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverStreamSynchronize(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverEventCreate(nullptr, false, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverBufferAllocate(device.get(), 0, false, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverMemoryRegister(device.get(), nullptr, 0, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCopyHostToBuffer(nullptr, {}, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverMappingDestroySync(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverBufferBytesToAllocationEnd(nullptr, 0, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverStreamFromContextHandle(nullptr, nullptr),
            M_DRIVER_INVALID_ARGUMENT);

  // Every destroy refuses a null handle rather than treating it as a no op,
  // so a caller that lost track of a handle hears about it.
  EXPECT_EQ(M_DriverDeviceDestroy(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
  EXPECT_EQ(M_DriverStreamDestroy(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverEventDestroy(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverBufferDestroy(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverMappingDestroy(nullptr), M_DRIVER_INVALID_ARGUMENT);

  // An ordinal nobody has is an invalid argument, not a runtime error a
  // caller might retry, whether it is negative or one past the count.
  DeviceHandle bogus;
  EXPECT_EQ(M_DriverAcceleratorDeviceCreate(-1, bogus.receive()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
  EXPECT_EQ(M_DriverAcceleratorDeviceCreate(M_DriverAcceleratorCount(),
                                            bogus.receive()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());

  // There is one CPU device, named by 0 or by -1, and nothing else names it.
  DeviceHandle cpu;
  EXPECT_EQ(M_DriverCPUDeviceCreate(7, cpu.receive()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCPUDeviceCreate(-2, cpu.receive()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
  EXPECT_EQ(M_DriverCPUDeviceCreate(0, cpu.receive()), M_DRIVER_OK)
      << lastError();
}

//===----------------------------------------------------------------------===//
// Devices
//===----------------------------------------------------------------------===//

TEST(DriverCApi, CpuDeviceReportsIdentity) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  uint64_t id = 1234;
  ASSERT_EQ(M_DriverDeviceId(device.get(), &id), M_DRIVER_OK);
  EXPECT_EQ(id, 0u);

  const size_t expected = std::strlen("cpu") + 1;
  char api[16] = {};
  EXPECT_EQ(M_DriverDeviceApi(device.get(), api, sizeof(api)), expected);
  EXPECT_STREQ(api, "cpu");

  // The call that sized the name also cleared the error state, so a second
  // sizing call reports the same size.
  EXPECT_EQ(M_DriverDeviceApi(device.get(), nullptr, 0), expected);

  uint32_t major = 1234;
  EXPECT_EQ(
      M_DriverDeviceArchitectureVersion(device.get(), &major, nullptr, nullptr),
      M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(major, 1234u);
  EXPECT_EQ(
      M_DriverDeviceArchitectureVersion(nullptr, &major, nullptr, nullptr),
      M_DRIVER_INVALID_ARGUMENT);

  void *context_handle = nullptr;
  EXPECT_EQ(M_DriverDeviceContextHandle(device.get(), &context_handle),
            M_DRIVER_OK);
  EXPECT_NE(context_handle, nullptr);
}

TEST(DriverCApi, PciBusIdIsEitherReportedOrExplained) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  // The CPU device has no PCI identity, so this must fail loudly rather than
  // report an empty string as a name.
  char busId[64] = {};
  size_t needed = M_DriverDevicePciBusId(device.get(), busId, sizeof(busId));
  EXPECT_EQ(needed, 0u);
  EXPECT_TRUE(busId[0] == '\0');
  EXPECT_FALSE(lastError().empty());

  EXPECT_EQ(M_DriverDevicePciBusId(nullptr, nullptr, 0), 0u);

  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle accelerator;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, accelerator.receive()),
            M_DRIVER_OK);
  char api[32] = {};
  ASSERT_GT(M_DriverDeviceApi(accelerator.get(), api, sizeof(api)), 1u);
  const bool isCuda = std::strcmp(api, "cuda") == 0;
  const bool isHip = std::strcmp(api, "hip") == 0;

  needed = M_DriverDevicePciBusId(accelerator.get(), busId, sizeof(busId));
  if (!isCuda && !isHip) {
    EXPECT_EQ(needed, 0u) << api << " reported " << busId;
    EXPECT_FALSE(lastError().empty());
    return;
  }
  const std::string reason = lastError();
  if (!MODULAR_HAL_DEVICE_CONTEXT && isCuda && needed == 0 &&
      (reason.find("NVML") != std::string::npos ||
       reason.find("nvidia-ml") != std::string::npos))
    GTEST_SKIP() << "the legacy CUDA build needs NVML: " << reason;
  ASSERT_GT(needed, 1u) << api << ": " << reason;
  EXPECT_EQ(std::strlen(busId) + 1, needed);

  // Callers compare the string exactly, so each vendor keeps its legacy form.
  const std::regex spelling(isCuda ? "[0-9A-F]{8}:[0-9A-F]{2}:[0-9A-F]{2}\\.0"
                                   : "[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\\.0");
  EXPECT_TRUE(std::regex_match(busId, spelling)) << api << ": " << busId;

  // The regex cannot catch a swapped bus and device number; sysfs can.
  unsigned domain = 0, bus = 0, slot = 0;
  ASSERT_EQ(std::sscanf(busId, "%x:%x:%x.0", &domain, &bus, &slot), 3) << busId;
  if (access("/sys/bus/pci/devices", F_OK) == 0) {
    char sysfsPath[64];
    std::snprintf(sysfsPath, sizeof(sysfsPath),
                  "/sys/bus/pci/devices/%04x:%02x:%02x.0", domain, bus, slot);
    EXPECT_EQ(access(sysfsPath, F_OK), 0)
        << busId << " is not a PCI device on this host";
  }
}

TEST(DriverCApi, CpuDeviceHasNoUuid) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  // The host has no vendor identity, so the query refuses with a reason
  // rather than handing back bytes a caller could mistake for one.
  std::array<uint8_t, 16> uuid{};
  EXPECT_EQ(M_DriverDeviceUuid(device.get(), uuid.data()),
            M_DRIVER_NOT_SUPPORTED);
  EXPECT_FALSE(lastError().empty());

  EXPECT_EQ(M_DriverDeviceUuid(nullptr, uuid.data()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
  EXPECT_EQ(M_DriverDeviceUuid(device.get(), nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
}

TEST(DriverCApi, AcceleratorUuidIsStableAndDistinct) {
  const int64_t count = M_DriverAcceleratorCount();
  if (count == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle first;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, first.receive()), M_DRIVER_OK)
      << lastError();
  char api[32] = {};
  ASSERT_GT(M_DriverDeviceApi(first.get(), api, sizeof(api)), 1u);
  std::array<uint8_t, 16> uuid{};
  const M_DriverStatus status = M_DriverDeviceUuid(first.get(), uuid.data());
  if (status == M_DRIVER_NOT_SUPPORTED) {
    const std::string reason = lastError();
    EXPECT_FALSE(reason.empty()) << "refusing the query must explain why";
    // The CI vendor drivers have the query, so a HAL refusal is a plugin gap.
    if (MODULAR_HAL_DEVICE_CONTEXT &&
        (std::strcmp(api, "cuda") == 0 || std::strcmp(api, "hip") == 0))
      FAIL() << api << ": " << reason;
    GTEST_SKIP() << "this backend cannot report a device UUID: " << reason;
  }
  ASSERT_EQ(status, M_DRIVER_OK) << api << ": " << lastError();
  EXPECT_NE(uuid, (std::array<uint8_t, 16>{}))
      << "a reported UUID is never all zero";

  // The UUID names the device rather than the handle that asked, so a second
  // handle to the same ordinal reads the same bytes.
  DeviceHandle again;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, again.receive()), M_DRIVER_OK)
      << lastError();
  std::array<uint8_t, 16> reread{};
  ASSERT_EQ(M_DriverDeviceUuid(again.get(), reread.data()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(reread, uuid);

  if (count < 2)
    GTEST_SKIP() << "telling two devices apart needs two accelerators";

  DeviceHandle second;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(1, second.receive()), M_DRIVER_OK)
      << lastError();
  std::array<uint8_t, 16> other{};
  ASSERT_EQ(M_DriverDeviceUuid(second.get(), other.data()), M_DRIVER_OK)
      << lastError();
  EXPECT_NE(other, uuid) << "two devices never share a UUID";
}

TEST(DriverCApi, AcceleratorDeviceEnumeration) {
  const int64_t count = M_DriverAcceleratorCount();
  ASSERT_GE(count, 0);
  if (count == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();

  char api[32] = {};
  ASSERT_GT(M_DriverDeviceApi(device.get(), api, sizeof(api)), 1u);
  EXPECT_TRUE(std::string(api) == "cuda" || std::string(api) == "hip" ||
              std::string(api) == "metal")
      << "unexpected accelerator api: " << api;

  uint64_t id = 1234;
  ASSERT_EQ(M_DriverDeviceId(device.get(), &id), M_DRIVER_OK);
  EXPECT_EQ(id, 0u);

  char arch[64] = {};
  EXPECT_GT(M_DriverDeviceArchitectureName(device.get(), arch, sizeof(arch)),
            1u);
  EXPECT_GT(M_DriverDeviceModelName(device.get(), arch, sizeof(arch)), 1u);

  uint64_t total = 0;
  uint64_t free = 0;
  EXPECT_EQ(M_DriverDeviceMemoryInfo(device.get(), &total, &free), M_DRIVER_OK);
  EXPECT_GT(total, 0u);

  EXPECT_EQ(M_DriverDeviceSynchronize(device.get()), M_DRIVER_OK);
}

// The version comes from the architecture name, so check it against the
// compute capability the hardware reports. On Metal only the major, the Apple
// silicon generation, has a hardware counterpart.
TEST(DriverCApi, AcceleratorArchitectureVersionMatchesTheHardware) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  uint32_t major = 0;
  uint32_t minor = 0;
  uint32_t stepping = 0;
  ASSERT_EQ(M_DriverDeviceArchitectureVersion(device.get(), &major, &minor,
                                              &stepping),
            M_DRIVER_OK)
      << lastError();

  using M::Driver::Device;
  M::ErrorOr<M::Driver::DeviceContextRef> ctx =
      M::Driver::DeviceContext::getOrCreate(Device::gpuAPI, /*id=*/0);
  ASSERT_FALSE(ctx.isError()) << ctx.getError();
  const Device &hw = ctx.get()->device();
  M::ErrorOr<int> ccMajor =
      hw.getAttribute(Device::Attribute::COMPUTE_CAPABILITY_MAJOR);
  ASSERT_FALSE(ccMajor.isError()) << ccMajor.getError();
  EXPECT_EQ(major, static_cast<uint32_t>(ccMajor.get()));
  if (hw.api() != Device::metalAPI) {
    M::ErrorOr<int> ccMinor =
        hw.getAttribute(Device::Attribute::COMPUTE_CAPABILITY_MINOR);
    ASSERT_FALSE(ccMinor.isError()) << ccMinor.getError();
    EXPECT_EQ(minor, static_cast<uint32_t>(ccMinor.get()));
  }
  if (hw.api() != Device::hipAPI)
    EXPECT_EQ(stepping, 0u);

  // Every out-pointer is optional.
  EXPECT_EQ(M_DriverDeviceArchitectureVersion(device.get(), nullptr, nullptr,
                                              nullptr),
            M_DRIVER_OK)
      << lastError();
}

TEST(DriverCApi, AcceleratorPeerQueriesOnOneDevice) {
  const int64_t count = M_DriverAcceleratorCount();
  if (count == 0)
    GTEST_SKIP() << "no accelerator on this host";
  if (count > 1)
    GTEST_SKIP() << "the pairwise cases run in the two device target";

  // A single device still answers the query, and enabling is idempotent.
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  bool canAccess = true;
  const M_DriverStatus status =
      M_DriverDeviceCanAccess(device.get(), device.get(), &canAccess);
  EXPECT_EQ(status, M_DRIVER_OK) << lastError();
  EXPECT_EQ(M_DriverEnableAllPeerAccess(), M_DRIVER_OK) << lastError();

  bool enabled = false;
  EXPECT_EQ(M_DriverAllPeerAccessEnabled(&enabled), M_DRIVER_OK);
}

//===----------------------------------------------------------------------===//
// Streams, buffers and copies
//===----------------------------------------------------------------------===//

/// Copies a pattern out to a buffer and back, over the device, and checks it
/// arrives unchanged. This is the round trip a host side cache performs: host
/// slab in, device memory, host slab out.
///
/// The transfer target is device memory, and the host side is a buffer the
/// driver allocated for DMA, because that is what the C ABI documents for the
/// directional copies. A pinned host allocation is the *host* endpoint and
/// never the destination of a host-to-device copy: the directional APIs want a
/// device-resident target, and only a backend whose host and device memory are
/// one pool would accept the other.
///
/// The copies run on `queue` when the caller passes one, and otherwise on a
/// stream this interface creates.
void expectRoundTrip(M_DriverDevice *device, M_DriverStream *queue = nullptr) {
  constexpr size_t kBytes = 4096;
  std::vector<uint8_t> expected(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    expected[i] = static_cast<uint8_t>(i * 31 + 7);

  // The host endpoint of both copies, written through its host address.
  BufferHandle host;
  ASSERT_EQ(M_DriverBufferAllocate(device, kBytes, /*pinned_host=*/true,
                                   host.receive()),
            M_DRIVER_OK)
      << lastError();
  void *hostAddress = nullptr;
  ASSERT_EQ(M_DriverBufferPointer(host.get(), &hostAddress), M_DRIVER_OK);
  ASSERT_NE(hostAddress, nullptr);
  uint64_t hostSize = 0;
  ASSERT_EQ(M_DriverBufferByteSize(host.get(), &hostSize), M_DRIVER_OK);
  EXPECT_EQ(hostSize, kBytes);
  bool hostIsHost = false;
  ASSERT_EQ(M_DriverBufferIsHost(host.get(), &hostIsHost), M_DRIVER_OK);
  EXPECT_TRUE(hostIsHost);
  auto *hostBytes = static_cast<uint8_t *>(hostAddress);
  std::memcpy(hostBytes, expected.data(), kBytes);

  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device, kBytes, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();

  void *address = nullptr;
  uint64_t size = 0;
  ASSERT_EQ(M_DriverBufferPointer(buffer.get(), &address), M_DRIVER_OK);
  ASSERT_EQ(M_DriverBufferByteSize(buffer.get(), &size), M_DRIVER_OK);
  EXPECT_EQ(size, kBytes);
  ASSERT_NE(address, nullptr);
  bool isHost = true;
  ASSERT_EQ(M_DriverBufferIsHost(buffer.get(), &isHost), M_DRIVER_OK);
  EXPECT_FALSE(isHost);

  StreamHandle created;
  if (queue == nullptr) {
    ASSERT_EQ(M_DriverStreamCreate(device, created.receive()), M_DRIVER_OK)
        << lastError();
    queue = created.get();
  }

  ASSERT_EQ(M_DriverCopyHostToBuffer(queue, view(buffer, 0, kBytes), hostBytes),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(queue), M_DRIVER_OK) << lastError();

  // Overwrite the host buffer so the return leg has to do the work.
  std::memset(hostBytes, 0, kBytes);

  ASSERT_EQ(M_DriverCopyBufferToHost(queue, hostBytes, view(buffer, 0, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(queue), M_DRIVER_OK) << lastError();

  EXPECT_EQ(std::memcmp(hostBytes, expected.data(), kBytes), 0);
}

/// A pinned host allocation is host memory the device can DMA to and from: the
/// properties a caller branches on when choosing it as a staging endpoint.
void expectPinnedHostAllocation(M_DriverDevice *device) {
  constexpr uint64_t kBytes = 8192;
  BufferHandle pinned;
  ASSERT_EQ(M_DriverBufferAllocate(device, kBytes, /*pinned_host=*/true,
                                   pinned.receive()),
            M_DRIVER_OK)
      << lastError();

  bool isHost = false;
  ASSERT_EQ(M_DriverBufferIsHost(pinned.get(), &isHost), M_DRIVER_OK);
  EXPECT_TRUE(isHost);

  uint64_t size = 0;
  ASSERT_EQ(M_DriverBufferByteSize(pinned.get(), &size), M_DRIVER_OK);
  EXPECT_EQ(size, kBytes);

  void *address = nullptr;
  ASSERT_EQ(M_DriverBufferPointer(pinned.get(), &address), M_DRIVER_OK);
  EXPECT_NE(address, nullptr);
}

TEST(DriverCApi, CpuRoundTripsAPatternThroughDeviceMemory) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  expectRoundTrip(device.get());
}

TEST(DriverCApi, CpuPinnedHostAllocationIsHostMemory) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  expectPinnedHostAllocation(device.get());
}

TEST(DriverCApi, AcceleratorRoundTripsAPatternThroughDeviceMemory) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  expectRoundTrip(device.get());
}

TEST(DriverCApi, AcceleratorPinnedHostAllocationIsHostMemory) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  expectPinnedHostAllocation(device.get());
}

// TODO(DRIV-211): drop this name list with the legacy driver. It mirrors the
// legacy branch and the CUDA and HIP plugins, which export `allocation_range`.
// `CpuDeviceHasNoAllocationEnd` checks NOT_SUPPORTED without it.
static bool answersAllocationEnd(const M_DriverDevice *device) {
  char api[32] = {};
  if (M_DriverDeviceApi(device, api, sizeof(api)) == 0)
    return false;
  return std::strcmp(api, "cuda") == 0 || std::strcmp(api, "hip") == 0;
}

static M_DriverStatus bytesToAllocationEnd(const M_DriverBuffer *buffer,
                                           uint64_t offset, uint64_t &bytes) {
  bytes = 0;
  return M_DriverBufferBytesToAllocationEnd(buffer, offset, &bytes);
}

TEST(DriverCApi, AcceleratorBytesToAllocationEnd) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  constexpr uint64_t kBytes = 2 << 20;
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();
  uint64_t bytes = 0;
  BufferHandle host;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), 4096, /*pinned_host=*/true,
                                   host.receive()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(bytesToAllocationEnd(host.get(), 0, bytes),
            M_DRIVER_INVALID_ARGUMENT)
      << lastError();

  if (!answersAllocationEnd(device.get())) {
    EXPECT_EQ(bytesToAllocationEnd(buffer.get(), 0, bytes),
              M_DRIVER_NOT_SUPPORTED)
        << lastError();
    EXPECT_FALSE(lastError().empty());
    return;
  }

  for (uint64_t offset : {uint64_t{0}, kBytes / 2, kBytes - 1}) {
    ASSERT_EQ(bytesToAllocationEnd(buffer.get(), offset, bytes), M_DRIVER_OK)
        << "offset " << offset << ": " << lastError();
    EXPECT_GE(bytes, 1u) << "offset " << offset;
#if MODULAR_HAL_DEVICE_CONTEXT
    // Only the HAL gives each buffer its own allocation; legacy sub-allocates.
    EXPECT_EQ(bytes, kBytes - offset) << "offset " << offset;
#endif
  }
  EXPECT_EQ(bytesToAllocationEnd(buffer.get(), kBytes, bytes),
            M_DRIVER_INVALID_ARGUMENT);
}

// The view's own handle ends long before its allocation, so an answer that
// stopped at the view's end would be 4 KiB.
TEST(DriverCApi, AcceleratorViewCountsToTheEndOfItsAllocation) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  if (!answersAllocationEnd(device.get()))
    GTEST_SKIP() << "this accelerator reports no allocation ends";
  constexpr uint64_t kBytes = 2 << 20;
  constexpr uint64_t kOffset = 64 << 10;
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();
  void *address = nullptr;
  ASSERT_EQ(M_DriverBufferPointer(buffer.get(), &address), M_DRIVER_OK);
  BufferHandle view;
  ASSERT_EQ(M_DriverBufferFromPointer(device.get(),
                                      static_cast<char *>(address) + kOffset,
                                      4096, /*is_host=*/false, view.receive()),
            M_DRIVER_OK)
      << lastError();

  uint64_t fromParent = 0;
  ASSERT_EQ(bytesToAllocationEnd(buffer.get(), kOffset, fromParent),
            M_DRIVER_OK)
      << lastError();
  uint64_t fromView = 0;
  ASSERT_EQ(bytesToAllocationEnd(view.get(), 0, fromView), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(fromView, fromParent);
#if MODULAR_HAL_DEVICE_CONTEXT
  EXPECT_EQ(fromView, kBytes - kOffset);
#endif
}

TEST(DriverCApi, CpuDeviceHasNoAllocationEnd) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), 64, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();
  uint64_t bytes = 0;
  EXPECT_EQ(bytesToAllocationEnd(buffer.get(), 0, bytes),
            M_DRIVER_NOT_SUPPORTED);
  EXPECT_FALSE(lastError().empty());
}

TEST(DriverCApi, BorrowedBufferWrapsCallerMemoryWithoutOwningIt) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  std::vector<uint8_t> scratch(1024);
  for (size_t i = 0; i < scratch.size(); ++i)
    scratch[i] = static_cast<uint8_t>(i);

  // The CPU device's memory space is host memory, so caller memory wraps as
  // device memory there, which a copy can then name through a view; against
  // an accelerator it would have to be device memory already.
  BufferHandle borrowed;
  ASSERT_EQ(M_DriverBufferFromPointer(device.get(), scratch.data(),
                                      scratch.size(), /*is_host=*/false,
                                      borrowed.receive()),
            M_DRIVER_OK)
      << lastError();

  void *address = nullptr;
  uint64_t size = 0;
  ASSERT_EQ(M_DriverBufferPointer(borrowed.get(), &address), M_DRIVER_OK);
  ASSERT_EQ(M_DriverBufferByteSize(borrowed.get(), &size), M_DRIVER_OK);
  EXPECT_EQ(size, scratch.size());
  // Host memory the caller owns is wrapped, not copied.
  EXPECT_EQ(address, scratch.data());

  // A copy into the wrapped range lands in the caller's memory.
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK);
  std::vector<uint8_t> source(scratch.size(), 0xAB);
  ASSERT_EQ(M_DriverCopyHostToBuffer(
                stream.get(), view(borrowed, 0, scratch.size()), source.data()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);
  EXPECT_EQ(scratch, source);
}

TEST(DriverCApi, BufferExportsAPageAlignedRangeAsADmaBuf) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  const uintptr_t page = sysconf(_SC_PAGESIZE);
  BufferHandle allocation;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), 3 * page,
                                   /*pinned_host=*/false, allocation.receive()),
            M_DRIVER_OK)
      << lastError();
  void *address = nullptr;
  ASSERT_EQ(M_DriverBufferPointer(allocation.get(), &address), M_DRIVER_OK);
  const uintptr_t aligned =
      (reinterpret_cast<uintptr_t>(address) + page - 1) & ~(page - 1);

  BufferHandle range;
  ASSERT_EQ(M_DriverBufferFromPointer(device.get(),
                                      reinterpret_cast<void *>(aligned), page,
                                      /*is_host=*/false, range.receive()),
            M_DRIVER_OK)
      << lastError();
  int fd = -1;
  const M_DriverStatus status = M_DriverBufferExportDmaBuf(range.get(), &fd);
  if (MODULAR_HAL_DEVICE_CONTEXT && hasApi(device.get(), "hip")) {
    // HIP exports only whole allocations.
    EXPECT_EQ(status, M_DRIVER_RUNTIME_ERROR) << lastError();
    EXPECT_EQ(fd, -1);
  } else if (status != M_DRIVER_NOT_SUPPORTED ||
             mustExportDmaBufs(device.get())) {
    ASSERT_EQ(status, M_DRIVER_OK) << lastError();
    ASSERT_NO_FATAL_FAILURE(expectDmaBufAndClose(fd, page));
  }

  fd = -1;
  BufferHandle misaligned;
  ASSERT_EQ(M_DriverBufferFromPointer(
                device.get(), reinterpret_cast<void *>(aligned + 256), page,
                /*is_host=*/false, misaligned.receive()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverBufferExportDmaBuf(misaligned.get(), &fd),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(fd, -1);
}

TEST(DriverCApi, BufferExportRefusesWhatItCannotExport) {
  EXPECT_EQ(M_DriverBufferExportDmaBuf(nullptr, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  const uint64_t page = sysconf(_SC_PAGESIZE);
  int fd = -1;

  DeviceHandle cpu;
  ASSERT_TRUE(makeCpuDevice(cpu));
  BufferHandle cpuBuffer;
  ASSERT_EQ(M_DriverBufferAllocate(cpu.get(), page, /*pinned_host=*/false,
                                   cpuBuffer.receive()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverBufferExportDmaBuf(cpuBuffer.get(), &fd),
            M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(fd, -1);

  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  BufferHandle pinned;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), page, /*pinned_host=*/true,
                                   pinned.receive()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverBufferExportDmaBuf(pinned.get(), &fd),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(fd, -1);
}

TEST(DriverCApi, BufferExportsAWholeAllocationAsADmaBuf) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  constexpr uint64_t size = 2 << 20;
  BufferHandle allocation;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), size, /*pinned_host=*/false,
                                   allocation.receive()),
            M_DRIVER_OK)
      << lastError();
  void *address = nullptr;
  ASSERT_EQ(M_DriverBufferPointer(allocation.get(), &address), M_DRIVER_OK);
  if (reinterpret_cast<uintptr_t>(address) % sysconf(_SC_PAGESIZE))
    GTEST_SKIP() << "the allocator placed the buffer off a page boundary";

  int fd = -1;
  const M_DriverStatus status =
      M_DriverBufferExportDmaBuf(allocation.get(), &fd);
  if (status == M_DRIVER_NOT_SUPPORTED && !mustExportDmaBufs(device.get()))
    GTEST_SKIP() << lastError();
  ASSERT_EQ(status, M_DRIVER_OK) << lastError();
  ASSERT_NO_FATAL_FAILURE(expectDmaBufAndClose(fd, size));
}

TEST(DriverCApi, BorrowedBufferNeverFreesTheCallersMemory) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  std::vector<uint8_t> scratch(256, 0x5A);
  {
    BufferHandle borrowed;
    ASSERT_EQ(M_DriverBufferFromPointer(device.get(), scratch.data(),
                                        scratch.size(), /*is_host=*/true,
                                        borrowed.receive()),
              M_DRIVER_OK);
  }
  // Destroying the handle must leave the caller's memory untouched; a debug
  // allocator would report a bad free here.
  for (uint8_t byte : scratch)
    EXPECT_EQ(byte, 0x5A);
}

TEST(DriverCApi, StreamsReportTheirDeviceAndContext) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();

  DeviceHandle fromStream;
  ASSERT_EQ(M_DriverStreamDevice(stream.get(), fromStream.receive()),
            M_DRIVER_OK);

  char api[16] = {};
  ASSERT_GT(M_DriverDeviceApi(fromStream.get(), api, sizeof(api)), 1u);
  EXPECT_STREQ(api, "cpu");

  // The device a stream reports names the process-wide context, the one the
  // device handle holds, and not the stream's own, so synchronizing it drains
  // the device rather than the stream.
  void *deviceContext = nullptr;
  void *fromStreamContext = nullptr;
  ASSERT_EQ(M_DriverDeviceContextHandle(device.get(), &deviceContext),
            M_DRIVER_OK);
  ASSERT_EQ(M_DriverDeviceContextHandle(fromStream.get(), &fromStreamContext),
            M_DRIVER_OK);
  EXPECT_EQ(fromStreamContext, deviceContext);

  // A fresh stream is ordered behind the device's own work, and a device
  // handle can be waited on directly.
  EXPECT_EQ(M_DriverStreamWaitForDevice(stream.get(), device.get()),
            M_DRIVER_OK)
      << lastError();

  // Waiting for the stream's own context is a no-op, through the same handle
  // or through a second handle that adopted it. (A regression test as much as
  // a contract: the CPU backend's `enqueueWaitFor(ctx)` deadlocks on a
  // self-wait, so the C API has to be the one that no-ops.)
  EXPECT_EQ(M_DriverStreamWaitFor(stream.get(), stream.get()), M_DRIVER_OK)
      << lastError();

#if !MODULAR_HAL_DEVICE_CONTEXT
  void *context_handle = nullptr;
  ASSERT_EQ(M_DriverStreamDeviceContextHandle(stream.get(), &context_handle),
            M_DRIVER_OK);
  ASSERT_NE(context_handle, nullptr);
  EXPECT_NE(context_handle, deviceContext)
      << "a created stream has a context of its own";

  StreamHandle adopted;
  ASSERT_EQ(M_DriverStreamFromContextHandle(context_handle, adopted.receive()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverStreamWaitFor(adopted.get(), stream.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverStreamWaitForDevice(adopted.get(), device.get()),
            M_DRIVER_OK)
      << lastError();
#endif

  // The CPU backend has no native queue handle, so null is the answer, not an
  // error: a caller must be able to ask on every backend.
  void *native = nullptr;
  EXPECT_EQ(M_DriverStreamNativeHandle(stream.get(), &native), M_DRIVER_OK);
  EXPECT_EQ(native, nullptr);
}

TEST(DriverCApi, MixedBackendHandlesAreRefused) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle cpu;
  ASSERT_TRUE(makeCpuDevice(cpu));
  DeviceHandle accelerator;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, accelerator.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle cpuStream;
  ASSERT_EQ(M_DriverStreamCreate(cpu.get(), cpuStream.receive()), M_DRIVER_OK)
      << lastError();
  StreamHandle acceleratorStream;
  ASSERT_EQ(
      M_DriverStreamCreate(accelerator.get(), acceleratorStream.receive()),
      M_DRIVER_OK)
      << lastError();

  // Every backend casts the objects it is handed to its own types, so a mix
  // has to come back as a status here rather than be misread there.
  EXPECT_EQ(M_DriverStreamWaitFor(cpuStream.get(), acceleratorStream.get()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
  EXPECT_EQ(M_DriverStreamWaitFor(acceleratorStream.get(), cpuStream.get()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverStreamWaitForDevice(acceleratorStream.get(), cpu.get()),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverStreamWaitForDevice(cpuStream.get(), accelerator.get()),
            M_DRIVER_INVALID_ARGUMENT);

  bool canAccess = true;
  EXPECT_EQ(M_DriverDeviceCanAccess(accelerator.get(), cpu.get(), &canAccess),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverDeviceEnablePeerAccess(cpu.get(), accelerator.get()),
            M_DRIVER_INVALID_ARGUMENT);

  M_DriverEvent *acceleratorEvent = nullptr;
  ASSERT_EQ(M_DriverEventCreate(accelerator.get(), /*enable_timing=*/false,
                                &acceleratorEvent),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverStreamRecordEvent(cpuStream.get(), acceleratorEvent),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverStreamWaitForEvent(cpuStream.get(), acceleratorEvent),
            M_DRIVER_INVALID_ARGUMENT);
  M_DriverEvent *cpuEvent = nullptr;
  if (M_DriverEventCreate(cpu.get(), /*enable_timing=*/false, &cpuEvent) ==
      M_DRIVER_OK) {
    EXPECT_EQ(M_DriverStreamRecordEvent(acceleratorStream.get(), cpuEvent),
              M_DRIVER_INVALID_ARGUMENT);
    EXPECT_EQ(M_DriverStreamWaitForEvent(acceleratorStream.get(), cpuEvent),
              M_DRIVER_INVALID_ARGUMENT);
    double elapsed = -1.0;
    EXPECT_EQ(M_DriverEventElapsedTimeMs(cpuEvent, acceleratorEvent, &elapsed),
              M_DRIVER_INVALID_ARGUMENT);
    EXPECT_EQ(elapsed, -1.0);
    M_DriverEventDestroy(cpuEvent);
  }
  M_DriverEventDestroy(acceleratorEvent);

  // A peer copy whose source is CPU memory is a mix too.
  constexpr uint64_t kBytes = 64;
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(accelerator.get(), kBytes,
                                   /*pinned_host=*/false, buffer.receive()),
            M_DRIVER_OK)
      << lastError();
  BufferHandle cpuBuffer;
  ASSERT_EQ(M_DriverBufferAllocate(cpu.get(), kBytes, /*pinned_host=*/false,
                                   cpuBuffer.receive()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverCopyBufferPeer(acceleratorStream.get(),
                                   view(buffer, 0, kBytes),
                                   view(cpuBuffer, 0, kBytes)),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
}

TEST(DriverCApi, StreamCreateValidatesItsArguments) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  // CPU has no legacy default stream to isolate from, so it hands out its
  // usual queue, and that queue works.
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();
  EXPECT_NE(stream.get(), nullptr);
  EXPECT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();

  // A null device is refused, and the out handle is cleared so a caller never
  // mistakes a stale value for a stream.
  M_DriverStream *noDevice = reinterpret_cast<M_DriverStream *>(0x1);
  EXPECT_EQ(M_DriverStreamCreate(nullptr, &noDevice),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(noDevice, nullptr);
  EXPECT_FALSE(lastError().empty());
}

TEST(DriverCApi, StreamCreateWithPriorityValidatesItsArguments) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  // CPU has no stream priorities, so every known hint yields its usual queue.
  for (M_DriverStreamPriority priority :
       {M_DRIVER_STREAM_PRIORITY_DEFAULT, M_DRIVER_STREAM_PRIORITY_HIGH,
        M_DRIVER_STREAM_PRIORITY_LOW}) {
    StreamHandle stream;
    ASSERT_EQ(M_DriverStreamCreateWithPriority(device.get(), priority,
                                               stream.receive()),
              M_DRIVER_OK)
        << "priority " << priority << ": " << lastError();
    EXPECT_NE(stream.get(), nullptr);
    EXPECT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
        << lastError();
  }

  EXPECT_EQ(M_DriverStreamCreateWithPriority(
                device.get(), M_DRIVER_STREAM_PRIORITY_HIGH, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  M_DriverStream *noDevice = reinterpret_cast<M_DriverStream *>(0x1);
  EXPECT_EQ(M_DriverStreamCreateWithPriority(
                nullptr, M_DRIVER_STREAM_PRIORITY_HIGH, &noDevice),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(noDevice, nullptr);
  EXPECT_FALSE(lastError().empty());

  // A caller built against a newer header can pass a priority this library
  // does not know, which the header treats as unsupported. The enum's fixed
  // `int` type is what makes such a value valid in C++.
  static_assert(
      std::is_same_v<std::underlying_type_t<M_DriverStreamPriority>, int>);
  M_DriverStream *unknown = reinterpret_cast<M_DriverStream *>(0x1);
  EXPECT_EQ(
      M_DriverStreamCreateWithPriority(
          device.get(), static_cast<M_DriverStreamPriority>(99), &unknown),
      M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(unknown, nullptr);
  const std::string message = lastError();
  EXPECT_NE(message.find("M_DriverStreamCreateWithPriority"), std::string::npos)
      << message;
  EXPECT_NE(message.find("99"), std::string::npos) << message;
}

TEST(DriverCApi, AcceleratorStreamsCreateAtEveryPriority) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  StreamHandle high;
  ASSERT_EQ(M_DriverStreamCreateWithPriority(
                device.get(), M_DRIVER_STREAM_PRIORITY_HIGH, high.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle low;
  ASSERT_EQ(M_DriverStreamCreateWithPriority(
                device.get(), M_DRIVER_STREAM_PRIORITY_LOW, low.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle normal;
  ASSERT_EQ(M_DriverStreamCreateWithPriority(device.get(),
                                             M_DRIVER_STREAM_PRIORITY_DEFAULT,
                                             normal.receive()),
            M_DRIVER_OK)
      << lastError();
  // Each call makes its own native stream whatever priority it applies, so
  // this covers creation and use at every priority, not that the priority took
  // effect. PluginTest checks the backends' priority range and creation.
  void *highNative = nullptr;
  void *lowNative = nullptr;
  void *normalNative = nullptr;
  ASSERT_EQ(M_DriverStreamNativeHandle(high.get(), &highNative), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamNativeHandle(low.get(), &lowNative), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamNativeHandle(normal.get(), &normalNative),
            M_DRIVER_OK)
      << lastError();
  EXPECT_NE(highNative, nullptr);
  EXPECT_NE(lowNative, nullptr);
  EXPECT_NE(highNative, lowNative);
  EXPECT_NE(highNative, normalNative);
  EXPECT_NE(lowNative, normalNative);
  expectRoundTrip(device.get(), high.get());
  expectRoundTrip(device.get(), low.get());
  expectRoundTrip(device.get(), normal.get());
}

TEST(DriverCApi, FreshStreamsAreNotCapturing) {
  bool capturing = true;
  EXPECT_EQ(M_DriverStreamIsCapturing(nullptr, &capturing),
            M_DRIVER_INVALID_ARGUMENT);

  DeviceHandle cpu;
  ASSERT_TRUE(makeCpuDevice(cpu));
  StreamHandle cpuStream;
  ASSERT_EQ(M_DriverStreamCreate(cpu.get(), cpuStream.receive()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverStreamIsCapturing(cpuStream.get(), nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  ASSERT_EQ(M_DriverStreamIsCapturing(cpuStream.get(), &capturing), M_DRIVER_OK)
      << lastError();
  EXPECT_FALSE(capturing);

  if (M_DriverAcceleratorCount() == 0)
    return;
  DeviceHandle accelerator;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, accelerator.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(accelerator.get(), stream.receive()),
            M_DRIVER_OK)
      << lastError();
  capturing = true;
  ASSERT_EQ(M_DriverStreamIsCapturing(stream.get(), &capturing), M_DRIVER_OK)
      << lastError();
  EXPECT_FALSE(capturing);

  // No context of ours runs an adopted native queue, so nothing can answer.
  void *native = nullptr;
  ASSERT_EQ(M_DriverStreamNativeHandle(stream.get(), &native), M_DRIVER_OK);
  StreamHandle adopted;
  if (native == nullptr ||
      M_DriverStreamFromNativeHandle(accelerator.get(), native,
                                     adopted.receive()) != M_DRIVER_OK)
    return;
  EXPECT_EQ(M_DriverStreamIsCapturing(adopted.get(), &capturing),
            M_DRIVER_NOT_SUPPORTED);
  EXPECT_FALSE(capturing);
  EXPECT_FALSE(lastError().empty());
}

TEST(DriverCApi, AcceleratorStreamsAreNonBlocking) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);

  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();
  expectRoundTrip(device.get(), stream.get());

  // CU_STREAM_NON_BLOCKING and hipStreamNonBlocking are both 0x1.
  constexpr unsigned kVendorNonBlocking = 0x1;
  char api[32] = {};
  ASSERT_GT(M_DriverDeviceApi(device.get(), api, sizeof(api)), 1u);
  if (std::strcmp(api, "cuda") != 0 && std::strcmp(api, "hip") != 0)
    return; // No vendor flags to query (Metal).
#if MODULAR_HAL_DEVICE_CONTEXT
  GTEST_SKIP() << "the HAL shim keeps its base queue";
#else
  // Every stream this interface creates is a pooled non blocking queue, so a
  // second one reads the same way and the two are different queues.
  StreamHandle another;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), another.receive()), M_DRIVER_OK)
      << lastError();
  for (M_DriverStream *created : {stream.get(), another.get()}) {
    const std::optional<unsigned> flags =
        vendorStreamFlags(device.get(), created);
    ASSERT_TRUE(flags.has_value())
        << "could not query the vendor queue's flags";
    EXPECT_EQ(*flags & kVendorNonBlocking, kVendorNonBlocking)
        << "the vendor queue must be created non blocking";
  }
  void *first = nullptr;
  void *second = nullptr;
  ASSERT_EQ(M_DriverStreamNativeHandle(stream.get(), &first), M_DRIVER_OK);
  ASSERT_EQ(M_DriverStreamNativeHandle(another.get(), &second), M_DRIVER_OK);
  EXPECT_NE(first, second);
#endif
}

TEST(DriverCApi, ThreadBindingIsExplicitAndReversible) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  ASSERT_EQ(M_DriverDeviceBindToCurrentThread(device.get()), M_DRIVER_OK)
      << lastError();
  // Binding the device that is already bound changes nothing.
  ASSERT_EQ(M_DriverDeviceBindToCurrentThread(device.get()), M_DRIVER_OK)
      << lastError();
  expectRoundTrip(device.get());

  M_DriverUnbindFromCurrentThread();
  // Nothing is bound now, so clearing the binding again is harmless and copies
  // keep working without one.
  M_DriverUnbindFromCurrentThread();
  expectRoundTrip(device.get());

  EXPECT_EQ(M_DriverDeviceBindToCurrentThread(nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
}

TEST(DriverCApi, AcceleratorThreadBindingKeepsCopiesWorking) {
  const int64_t count = M_DriverAcceleratorCount();
  if (count == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle first;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, first.receive()), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverDeviceBindToCurrentThread(first.get()), M_DRIVER_OK)
      << lastError();
  expectRoundTrip(first.get());

  // Declared here so the handle outlives the binding it may carry.
  DeviceHandle second;
  if (count >= 2) {
    // Binding another device replaces the binding, and copies on the first
    // device still work because every entry point makes its own context
    // current around the operation.
    ASSERT_EQ(M_DriverAcceleratorDeviceCreate(1, second.receive()), M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverDeviceBindToCurrentThread(second.get()), M_DRIVER_OK)
        << lastError();
    expectRoundTrip(first.get());
  }

  M_DriverUnbindFromCurrentThread();
}

//===----------------------------------------------------------------------===//
// Events
//===----------------------------------------------------------------------===//

TEST(DriverCApi, AdoptedNativeStreamAcceptsOrderingOperations) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);

  StreamHandle driverStream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), driverStream.receive()),
            M_DRIVER_OK);

  void *native = nullptr;
  ASSERT_EQ(M_DriverStreamNativeHandle(driverStream.get(), &native),
            M_DRIVER_OK);
  if (native == nullptr)
    GTEST_SKIP() << "this backend exposes no native queue handle";

  StreamHandle adopted;
  const M_DriverStatus adoptedStatus =
      M_DriverStreamFromNativeHandle(device.get(), native, adopted.receive());
  if (adoptedStatus != M_DRIVER_OK) {
    // Not every backend can adopt a queue it does not own (Metal cannot); that
    // must come with a reason rather than a handle that orders nothing.
    EXPECT_EQ(adopted.get(), nullptr);
    EXPECT_FALSE(lastError().empty());
    GTEST_SKIP() << "this backend does not adopt foreign queues: "
                 << lastError();
  }

  // A native handle stream names its device like any other stream, but it
  // has no context of its own to hand out, because the one created beside the
  // queue is not ordered against it.
  DeviceHandle adoptedDevice;
  ASSERT_EQ(M_DriverStreamDevice(adopted.get(), adoptedDevice.receive()),
            M_DRIVER_OK)
      << lastError();
  void *deviceContext = nullptr;
  void *adoptedDeviceContext = nullptr;
  ASSERT_EQ(M_DriverDeviceContextHandle(device.get(), &deviceContext),
            M_DRIVER_OK);
  ASSERT_EQ(
      M_DriverDeviceContextHandle(adoptedDevice.get(), &adoptedDeviceContext),
      M_DRIVER_OK);
  EXPECT_EQ(adoptedDeviceContext, deviceContext);
  void *adoptedContext = nullptr;
  EXPECT_EQ(M_DriverStreamDeviceContextHandle(adopted.get(), &adoptedContext),
            M_DRIVER_NOT_SUPPORTED);
  EXPECT_FALSE(lastError().empty());

  // What this checks is that every ordering entry point accepts a stream that
  // wraps a borrowed queue, in both directions, and that the copies such a
  // stream cannot serve are refused. It cannot check *where* the wait landed: a
  // wait silently enqueued on the context this interface created beside the
  // native queue would also return success, which is why the routing (an event
  // recorded on the source queue, waited on at the destination) is worth
  // re-observing on a CUDA or HIP host, where the queue can be inspected after
  // the fact.
  EXPECT_EQ(M_DriverStreamWaitFor(adopted.get(), driverStream.get()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverStreamWaitFor(driverStream.get(), adopted.get()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverStreamWaitFor(adopted.get(), adopted.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverStreamWaitForDevice(adopted.get(), device.get()),
            M_DRIVER_OK)
      << lastError();

  // Event waits and records work on the borrowed queue too.
  M_DriverEvent *event = nullptr;
  if (M_DriverEventCreate(device.get(), /*enable_timing=*/false, &event) ==
      M_DRIVER_OK) {
    EXPECT_EQ(M_DriverStreamRecordEvent(adopted.get(), event), M_DRIVER_OK)
        << lastError();
    EXPECT_EQ(M_DriverStreamWaitForEvent(adopted.get(), event), M_DRIVER_OK)
        << lastError();
    M_DriverEventDestroy(event);
  }
  // So does recording a new event, which lands on the borrowed queue like an
  // existing one.
  M_DriverEvent *recorded = nullptr;
  EXPECT_EQ(M_DriverStreamRecordNewEvent(adopted.get(), &recorded), M_DRIVER_OK)
      << lastError();
  if (recorded != nullptr) {
    EXPECT_EQ(M_DriverEventSynchronize(recorded), M_DRIVER_OK) << lastError();
    M_DriverEventDestroy(recorded);
  }

  // Copies do not: they must be enqueued on the context that owns the
  // destination's memory, which is why a native handle is the wrong tool for
  // them.
  constexpr uint64_t kBytes = 4096;
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK);
  EXPECT_EQ(M_DriverCopyBufferToBuffer(adopted.get(), view(buffer, 0, kBytes),
                                       view(buffer, 0, kBytes)),
            M_DRIVER_NOT_SUPPORTED);
}

TEST(DriverCApi, CpuEventsRecordAndMeasure) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));

  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK);
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);

  M_DriverEvent *raw = nullptr;
  const M_DriverStatus status =
      M_DriverEventCreate(device.get(), /*enable_timing=*/true, &raw);
  if (status != M_DRIVER_OK) {
    // The CPU backend is allowed to have no event model; what it must not do
    // is lie about a handle it did not create.
    EXPECT_EQ(raw, nullptr);
    EXPECT_FALSE(lastError().empty());
    GTEST_SKIP() << "this backend has no events: " << lastError();
  }
  EXPECT_EQ(M_DriverStreamRecordEvent(stream.get(), raw), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverEventSynchronize(raw), M_DRIVER_OK) << lastError();

  bool ready = false;
  EXPECT_EQ(M_DriverEventIsReady(raw, &ready), M_DRIVER_OK) << lastError();
  EXPECT_TRUE(ready);

  // Timed events measure a duration between two fired events. The backends
  // without timestamping (the CPU device among them) must fail loudly instead
  // of reporting a bogus duration.
  M_DriverEvent *end = nullptr;
  if (M_DriverEventCreate(device.get(), /*enable_timing=*/true, &end) ==
          M_DRIVER_OK &&
      M_DriverStreamRecordEvent(stream.get(), end) == M_DRIVER_OK &&
      M_DriverEventSynchronize(end) == M_DRIVER_OK) {
    double elapsed = -1.0;
    const M_DriverStatus elapsedStatus =
        M_DriverEventElapsedTimeMs(raw, end, &elapsed);
    if (elapsedStatus == M_DRIVER_OK) {
      EXPECT_GE(elapsed, 0.0);
    } else {
      EXPECT_EQ(elapsed, -1.0) << "a failed measurement must not write a "
                                  "duration";
      EXPECT_FALSE(lastError().empty());
    }
    M_DriverEventDestroy(end);
  }

  M_DriverEventDestroy(raw);
}

TEST(DriverCApi, AcceleratorTimedEventsMeasureADuration) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);

  char api[32] = {};
  ASSERT_GT(M_DriverDeviceApi(device.get(), api, sizeof(api)), 1u);

  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK);

  bool ready = false;
  M_DriverEvent *start = nullptr;
  const M_DriverStatus timingStatus =
      M_DriverEventCreate(device.get(), /*enable_timing=*/true, &start);
  if (timingStatus != M_DRIVER_OK) {
    // A backend that cannot timestamp (Metal today) must refuse at creation,
    // with a reason, rather than hand back an event that silently never
    // measures.
    EXPECT_EQ(start, nullptr);
    const std::string reason = lastError();
    EXPECT_FALSE(reason.empty()) << "refusing timing must explain why";

    // Ordering-only events still have to work on that backend: they are what
    // a copy stream orders against.
    ASSERT_EQ(
        M_DriverEventCreate(device.get(), /*enable_timing=*/false, &start),
        M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverStreamRecordEvent(stream.get(), start), M_DRIVER_OK)
        << lastError();
    EXPECT_EQ(M_DriverEventSynchronize(start), M_DRIVER_OK) << lastError();
    EXPECT_EQ(M_DriverEventIsReady(start, &ready), M_DRIVER_OK) << lastError();
    EXPECT_TRUE(ready) << "a synchronized event must report itself ready";
    M_DriverEventDestroy(start);
    GTEST_SKIP() << "this backend cannot timestamp events: " << reason;
  }

  M_DriverEvent *end = nullptr;
  ASSERT_EQ(M_DriverEventCreate(device.get(), /*enable_timing=*/true, &end),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamRecordEvent(stream.get(), start), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamRecordEvent(stream.get(), end), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverEventSynchronize(start), M_DRIVER_OK) << lastError();
  ASSERT_EQ(M_DriverEventSynchronize(end), M_DRIVER_OK) << lastError();

  EXPECT_EQ(M_DriverEventIsReady(end, &ready), M_DRIVER_OK) << lastError();
  EXPECT_TRUE(ready);

  double elapsed = -1.0;
#if MODULAR_HAL_DEVICE_CONTEXT
  // The HAL build accepts timing at creation and fails the measurement, which
  // the header allows.
  EXPECT_NE(M_DriverEventElapsedTimeMs(start, end, &elapsed), M_DRIVER_OK);
  EXPECT_FALSE(lastError().empty());
  M_DriverEventDestroy(start);
  M_DriverEventDestroy(end);
  GTEST_SKIP() << "the HAL device context cannot time events";
#else
  EXPECT_EQ(M_DriverEventElapsedTimeMs(start, end, &elapsed), M_DRIVER_OK)
      << lastError();
  EXPECT_GE(elapsed, 0.0);

  M_DriverEventDestroy(start);
  M_DriverEventDestroy(end);
#endif
}

//===----------------------------------------------------------------------===//
// Completion flags
//===----------------------------------------------------------------------===//

TEST(DriverCApi, CpuRefusesCompletionFlags) {
  DeviceHandle device;
  ASSERT_EQ(M_DriverCPUDeviceCreate(0, device.receive()), M_DRIVER_OK);
  M_DriverCompletionFlag *flag = nullptr;
  EXPECT_NE(M_DriverCompletionFlagCreate(device.get(), &flag), M_DRIVER_OK);
  EXPECT_EQ(flag, nullptr);
}

TEST(DriverCApi, AcceleratorStreamWaitsForFlag) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK);
  M_DriverCompletionFlag *flag = nullptr;
  const M_DriverStatus created =
      M_DriverCompletionFlagCreate(device.get(), &flag);
  if (MODULAR_HAL_DEVICE_CONTEXT && created == M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "no HAL completion flags on this backend: " << lastError();
  ASSERT_EQ(created, M_DRIVER_OK) << lastError();

  // A flag waited on from another backend's stream is refused.
  DeviceHandle cpu;
  ASSERT_EQ(M_DriverCPUDeviceCreate(0, cpu.receive()), M_DRIVER_OK);
  StreamHandle cpuStream;
  ASSERT_EQ(M_DriverStreamCreate(cpu.get(), cpuStream.receive()), M_DRIVER_OK);
  EXPECT_EQ(M_DriverStreamWaitFlag(cpuStream.get(), flag, 1),
            M_DRIVER_INVALID_ARGUMENT);

  // Already past the target.
  ASSERT_EQ(M_DriverCompletionFlagSignal(flag, 5), M_DRIVER_OK);
  ASSERT_EQ(M_DriverStreamWaitFlag(stream.get(), flag, 3), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();

  // Gated until the host signals.
  ASSERT_EQ(M_DriverStreamWaitFlag(stream.get(), flag, 9), M_DRIVER_OK)
      << lastError();
  M_DriverEvent *done = nullptr;
  ASSERT_EQ(M_DriverStreamRecordNewEvent(stream.get(), &done), M_DRIVER_OK)
      << lastError();
  bool ready = true;
  ASSERT_EQ(M_DriverEventIsReady(done, &ready), M_DRIVER_OK) << lastError();
  EXPECT_FALSE(ready) << "the stream ran past an unsatisfied wait";
  ASSERT_EQ(M_DriverCompletionFlagSignal(flag, 9), M_DRIVER_OK);
  EXPECT_EQ(M_DriverEventSynchronize(done), M_DRIVER_OK) << lastError();

  M_DriverEventDestroy(done);
  EXPECT_EQ(M_DriverCompletionFlagDestroy(flag), M_DRIVER_OK);
}

TEST(DriverCApi, CompletionFlagSignalRejectsLowerValue) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  M_DriverCompletionFlag *flag = nullptr;
  const M_DriverStatus created =
      M_DriverCompletionFlagCreate(device.get(), &flag);
  if (MODULAR_HAL_DEVICE_CONTEXT && created == M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "no HAL completion flags on this backend: " << lastError();
  ASSERT_EQ(created, M_DRIVER_OK) << lastError();

  ASSERT_EQ(M_DriverCompletionFlagSignal(flag, 5), M_DRIVER_OK);
  EXPECT_EQ(M_DriverCompletionFlagSignal(flag, 5), M_DRIVER_OK);
  EXPECT_EQ(M_DriverCompletionFlagSignal(flag, 4), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCompletionFlagSignal(flag, 6), M_DRIVER_OK) << lastError();
  EXPECT_EQ(M_DriverCompletionFlagDestroy(flag), M_DRIVER_OK);
}

TEST(DriverCApi, CompletionFlagResetLetsSignalsStartLowAgain) {
  EXPECT_EQ(M_DriverCompletionFlagReset(nullptr), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_FALSE(lastError().empty());
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  M_DriverCompletionFlag *flag = nullptr;
  const M_DriverStatus created =
      M_DriverCompletionFlagCreate(device.get(), &flag);
  if (MODULAR_HAL_DEVICE_CONTEXT && created == M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "no HAL completion flags on this backend: " << lastError();
  ASSERT_EQ(created, M_DRIVER_OK) << lastError();

  ASSERT_EQ(M_DriverCompletionFlagSignal(flag, 5), M_DRIVER_OK);
  EXPECT_EQ(M_DriverCompletionFlagSignal(flag, 1), M_DRIVER_INVALID_ARGUMENT);
  ASSERT_EQ(M_DriverCompletionFlagReset(flag), M_DRIVER_OK) << lastError();
  EXPECT_TRUE(lastError().empty());
  EXPECT_EQ(M_DriverCompletionFlagSignal(flag, 1), M_DRIVER_OK) << lastError();
  EXPECT_EQ(M_DriverCompletionFlagDestroy(flag), M_DRIVER_OK);
}

namespace {

/// Bounds every wait in the gate tests, so a callback that deadlocks fails
/// the test rather than hanging it.
constexpr auto kGateTimeout = std::chrono::seconds(30);

/// How long a closed gate must stay closed, and how soon an open one must
/// pass in the control.
constexpr auto kHoldWindow = std::chrono::milliseconds(500);

/// Polls `event` until it fires or `timeout` passes; returns whether it fired.
bool firesWithin(const M_DriverEvent *event,
                 std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (true) {
    bool ready = false;
    if (M_DriverEventIsReady(event, &ready) != M_DRIVER_OK) {
      ADD_FAILURE() << "M_DriverEventIsReady failed: " << lastError();
      return false;
    }
    if (ready)
      return true;
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

/// The stream cannot be torn down while it is stuck, so a deadlock ends the
/// process instead of letting the test hang in a destructor.
void exitIfStuck(bool fired, const char *what) {
  if (fired)
    return;
  ADD_FAILURE() << what << " did not happen within the timeout";
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(EXIT_FAILURE);
}

struct GateStep {
  M_DriverCompletionFlag *flag = nullptr;
  bool reset = false;
  std::atomic<int> calls{0};
  std::atomic<M_DriverStatus> status{M_DRIVER_OK};
};

/// Runs on the driver's host-function thread.
void gateStep(void *userData) {
  auto *step = static_cast<GateStep *>(userData);
  if (step->reset)
    step->status.store(M_DriverCompletionFlagReset(step->flag));
  step->calls.fetch_add(1);
}

bool ranWithin(const GateStep &step, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (step.calls.load() == 0) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

/// A flag gating a stream, with an event recorded after each of two waits.
struct Gate {
  DeviceHandle device;
  StreamHandle stream;
  M_DriverCompletionFlag *flag = nullptr;
  M_DriverEvent *first = nullptr;
  M_DriverEvent *second = nullptr;

  ~Gate() {
    // A failed assertion can leave a wait pending, and destroying the flag
    // then hangs the device sync. Open the gate for any wait first.
    if (flag != nullptr) {
      M_DriverCompletionFlagSignal(flag, UINT64_MAX / 2);
      if (stream.get() != nullptr)
        M_DriverStreamSynchronize(stream.get());
    }
    if (first != nullptr)
      M_DriverEventDestroy(first);
    if (second != nullptr)
      M_DriverEventDestroy(second);
    if (flag != nullptr)
      M_DriverCompletionFlagDestroy(flag);
  }
};

/// Opens the gate on accelerator 0 once, enqueues `step` behind the opening,
/// then a second wait for the same value. Sets `skip` instead when the
/// backend has no host functions or no flags.
void openGateOnceThen(Gate &gate, GateStep &step, std::string &skip) {
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, gate.device.receive()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamCreate(gate.device.get(), gate.stream.receive()),
            M_DRIVER_OK)
      << lastError();
  const M_DriverStatus created =
      M_DriverCompletionFlagCreate(gate.device.get(), &gate.flag);
  if (MODULAR_HAL_DEVICE_CONTEXT && created == M_DRIVER_NOT_SUPPORTED) {
    skip = "no HAL completion flags on this backend: " + lastError();
    return;
  }
  ASSERT_EQ(created, M_DRIVER_OK) << lastError();
  step.flag = gate.flag;

  char api[32] = {};
  ASSERT_GT(M_DriverDeviceApi(gate.device.get(), api, sizeof(api)), 1u);
  if (std::strcmp(api, "cuda") != 0 && std::strcmp(api, "hip") != 0) {
    EXPECT_EQ(
        M_DriverStreamEnqueueHostFunction(gate.stream.get(), gateStep, &step),
        M_DRIVER_NOT_SUPPORTED);
    // The reset still works from the host where host functions do not.
    ASSERT_EQ(M_DriverCompletionFlagSignal(gate.flag, 5), M_DRIVER_OK);
    EXPECT_EQ(M_DriverCompletionFlagReset(gate.flag), M_DRIVER_OK)
        << lastError();
    EXPECT_EQ(M_DriverCompletionFlagSignal(gate.flag, 1), M_DRIVER_OK)
        << lastError();
    skip = "host functions run on CUDA and HIP only";
    return;
  }

  ASSERT_EQ(M_DriverStreamWaitFlag(gate.stream.get(), gate.flag, 1),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamRecordNewEvent(gate.stream.get(), &gate.first),
            M_DRIVER_OK)
      << lastError();
  EXPECT_FALSE(firesWithin(gate.first, std::chrono::milliseconds(0)))
      << "the stream ran past an unsatisfied wait";
  ASSERT_EQ(M_DriverCompletionFlagSignal(gate.flag, 1), M_DRIVER_OK);
  exitIfStuck(firesWithin(gate.first, kGateTimeout), "the first opening");

  ASSERT_EQ(
      M_DriverStreamEnqueueHostFunction(gate.stream.get(), gateStep, &step),
      M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamWaitFlag(gate.stream.get(), gate.flag, 1),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamRecordNewEvent(gate.stream.get(), &gate.second),
            M_DRIVER_OK)
      << lastError();
}

} // namespace

// The property a stream-ordered gate depends on: a host function behind the
// first opening resets the flag, so the next wait for the same value holds
// until the host signals again.
TEST(DriverCApi, CompletionFlagResetInHostFunctionClosesTheGate) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  Gate gate;
  GateStep step;
  step.reset = true;
  std::string skip;
  openGateOnceThen(gate, step, skip);
  if (HasFatalFailure())
    return;
  if (!skip.empty())
    GTEST_SKIP() << skip;

  exitIfStuck(ranWithin(step, kGateTimeout), "the resetting host function");
  EXPECT_EQ(step.status.load(), M_DRIVER_OK);

  EXPECT_FALSE(firesWithin(gate.second, kHoldWindow))
      << "the second wait passed without a signal after the reset";
  ASSERT_EQ(M_DriverCompletionFlagSignal(gate.flag, 1), M_DRIVER_OK)
      << lastError();
  exitIfStuck(firesWithin(gate.second, kGateTimeout), "the second opening");
  EXPECT_EQ(M_DriverStreamSynchronize(gate.stream.get()), M_DRIVER_OK)
      << lastError();
}

// The control for the test above: the same sequence with a host function that
// does not reset, so the second wait passes on the first signal alone.
TEST(DriverCApi, CompletionFlagGateStaysOpenWithoutReset) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  Gate gate;
  GateStep step;
  std::string skip;
  openGateOnceThen(gate, step, skip);
  if (HasFatalFailure())
    return;
  if (!skip.empty())
    GTEST_SKIP() << skip;

  exitIfStuck(ranWithin(step, kGateTimeout), "the host function");
  const bool prompt = firesWithin(gate.second, kHoldWindow);
  exitIfStuck(prompt || firesWithin(gate.second, kGateTimeout),
              "the second opening without a reset");
  EXPECT_TRUE(prompt) << "the second wait held although nothing reset the flag";
  EXPECT_EQ(step.calls.load(), 1);
  EXPECT_EQ(M_DriverStreamSynchronize(gate.stream.get()), M_DRIVER_OK)
      << lastError();
}

//===----------------------------------------------------------------------===//
// Host memory registration
//===----------------------------------------------------------------------===//

TEST(DriverCApi, RegisteringCallerMemoryMakesItDeviceAddressable) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "memory registration needs an accelerator";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);

  // Page-aligned, page-granular: the range a MAP_SHARED slab would have.
  constexpr size_t kBytes = 1 << 16;
  void *slab = nullptr;
  ASSERT_EQ(posix_memalign(&slab, 1 << 16, kBytes), 0);
  std::memset(slab, 0x11, kBytes);

  MappingHandle mapping;
  ASSERT_EQ(
      M_DriverMemoryRegister(device.get(), slab, kBytes, mapping.receive()),
      M_DRIVER_OK)
      << lastError();

  void *address = nullptr;
  uint64_t size = 0;
  EXPECT_EQ(M_DriverMappingPointer(mapping.get(), &address), M_DRIVER_OK);
  EXPECT_EQ(M_DriverMappingByteSize(mapping.get(), &size), M_DRIVER_OK);
  EXPECT_EQ(size, kBytes);
  EXPECT_NE(address, nullptr);

  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK);

  // The registered range must be usable as a copy source and destination on
  // the device, through the device visible address, and the bytes must land
  // in the caller's pages. The slab goes up with its pattern, is cleared, and
  // comes back, so a copy that silently did nothing would be caught.
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();

  ASSERT_EQ(
      M_DriverCopyHostToBuffer(stream.get(), view(buffer, 0, kBytes), address),
      M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  std::memset(slab, 0, kBytes);

  ASSERT_EQ(
      M_DriverCopyBufferToHost(stream.get(), address, view(buffer, 0, kBytes)),
      M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  std::vector<uint8_t> expected(kBytes, 0x11);
  EXPECT_EQ(std::memcmp(slab, expected.data(), kBytes), 0)
      << "the device to host copy into the registered range must reach the "
         "caller's pages";

  // Unregistering must leave the caller's pages alone and free them to be
  // reused; the region stays writable from the host.
  mapping.receive();
  std::memset(slab, 0x22, kBytes);

  // The unregister is queued; the device synchronize runs it. A caller that
  // reuses an address relies on this sequence.
  ASSERT_EQ(M_DriverDeviceSynchronize(device.get()), M_DRIVER_OK)
      << lastError();
  M_DriverMapping *again = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &again),
            M_DRIVER_OK)
      << "the same range must register again after the device synchronized: "
      << lastError();

  // The synchronous unregister needs no device synchronize.
  ASSERT_EQ(M_DriverMappingDestroySync(again), M_DRIVER_OK) << lastError();
  M_DriverMapping *onceMore = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &onceMore),
            M_DRIVER_OK)
      << "the same range must register again right after a synchronous "
         "unregister: "
      << lastError();
  ASSERT_EQ(M_DriverMappingDestroySync(onceMore), M_DRIVER_OK) << lastError();

  // A queued unregister runs inside the next synchronous one on the device.
  M_DriverMapping *queued = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &queued),
            M_DRIVER_OK)
      << lastError();
  M_DriverMappingDestroy(queued);
  void *other = nullptr;
  ASSERT_EQ(posix_memalign(&other, 1 << 16, kBytes), 0);
  M_DriverMapping *otherMapping = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), other, kBytes, &otherMapping),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverMappingDestroySync(otherMapping), M_DRIVER_OK)
      << lastError();
  M_DriverMapping *afterQueued = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &afterQueued),
            M_DRIVER_OK)
      << "the queued unregister must have run inside the synchronous one: "
      << lastError();
  ASSERT_EQ(M_DriverMappingDestroySync(afterQueued), M_DRIVER_OK)
      << lastError();
  free(other);
  free(slab);
}

// Real I/O memory needs a peer device's BAR, so this checks the flag reaches
// the backend and that a refused I/O registration leaves the range free.
TEST(DriverCApi, RegisteringWithFlags) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "memory registration needs an accelerator";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  char api[32] = {};
  M_DriverDeviceApi(device.get(), api, sizeof(api));

  constexpr size_t kBytes = 1 << 16;
  void *slab = nullptr;
  ASSERT_EQ(posix_memalign(&slab, 1 << 16, kBytes), 0);

  M_DriverMapping *mapping = nullptr;
  EXPECT_EQ(M_DriverMemoryRegisterWithFlags(device.get(), slab, kBytes,
                                            1u << 31, &mapping),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(mapping, nullptr);

  M_DriverStatus io = M_DriverMemoryRegisterWithFlags(
      device.get(), slab, kBytes, M_DRIVER_MEMORY_REGISTER_IO_MEMORY, &mapping);
  if (io == M_DRIVER_OK) {
    // CUDA and Metal refuse ordinary RAM as I/O memory; some HIP drivers
    // accept it.
    EXPECT_STREQ(api, "hip");
    void *address = nullptr;
    EXPECT_EQ(M_DriverMappingPointer(mapping, &address), M_DRIVER_OK);
    EXPECT_NE(address, nullptr);
    ASSERT_EQ(M_DriverMappingDestroySync(mapping), M_DRIVER_OK) << lastError();
  } else {
    EXPECT_EQ(io, M_DRIVER_RUNTIME_ERROR) << lastError();
  }

  mapping = nullptr;
  ASSERT_EQ(M_DriverMemoryRegisterWithFlags(device.get(), slab, kBytes,
                                            M_DRIVER_MEMORY_REGISTER_NONE,
                                            &mapping),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverMappingDestroySync(mapping), M_DRIVER_OK) << lastError();
  free(slab);
}

namespace M::Driver {

// In the driver's namespace for its types.
TEST(DriverCApi, SyncUnregisterLeavesAPendingErrorInPlace) {
#if MODULAR_HAL_DEVICE_CONTEXT
  GTEST_SKIP() << "the HAL shim registers no host memory";
#else
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "memory registration needs an accelerator";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  // The same process-wide context the handle holds, reached the way the
  // driver's own callers reach it and not through the opaque handle, which
  // the header says never to dereference.
  ErrorOr<DeviceContextRef> shared =
      DeviceContext::getOrCreate(Device::gpuAPI, 0);
  ASSERT_FALSE(shared.isError()) << shared.getError();
  DeviceContextRef context = shared.takeValue();

  constexpr size_t kBytes = 1 << 16;
  void *slab = nullptr;
  ASSERT_EQ(posix_memalign(&slab, 1 << 16, kBytes), 0);

  // The unregister must neither trip on the shared context's error nor
  // consume it.
  M_DriverMapping *underError = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &underError),
            M_DRIVER_OK)
      << lastError();
  ErrorOrSuccess planted = plantPendingError(*context);
  ASSERT_FALSE(planted.isError()) << planted.getError();
  ASSERT_EQ(M_DriverMappingDestroySync(underError), M_DRIVER_OK) << lastError();
  // The error is still pending, so the next call that checks for one, here
  // the synchronize, reports it, and only then does the context run clean.
  EXPECT_EQ(M_DriverDeviceSynchronize(device.get()), M_DRIVER_RUNTIME_ERROR)
      << "the pending error must still be there for the next synchronous "
         "call to report";
  EXPECT_FALSE(lastError().empty());
  // Registering goes after the report; its success shows the unregister ran
  // under the error.
  M_DriverMapping *afterError = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &afterError),
            M_DRIVER_OK)
      << "the range must register again, so it was unregistered while the "
         "error was pending: "
      << lastError();
  ASSERT_EQ(M_DriverMappingDestroySync(afterError), M_DRIVER_OK) << lastError();
  free(slab);
#endif
}

TEST(DriverCApi, EventCreateLeavesAPendingErrorInPlace) {
#if MODULAR_HAL_DEVICE_CONTEXT
  GTEST_SKIP() << "the HAL shim has no shared context to record into";
#else
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "event creation under a pending error needs an accelerator";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  ErrorOr<DeviceContextRef> shared =
      DeviceContext::getOrCreate(Device::gpuAPI, 0);
  ASSERT_FALSE(shared.isError()) << shared.getError();
  DeviceContextRef context = shared.takeValue();

  // An error another user of the shared context recorded must neither fail
  // event creation nor be consumed by it, and the event must still record
  // and complete on a stream of the device.
  ErrorOrSuccess planted = plantPendingError(*context);
  ASSERT_FALSE(planted.isError()) << planted.getError();
  M_DriverEvent *event = nullptr;
  // Untimed: Metal events cannot time.
  ASSERT_EQ(M_DriverEventCreate(device.get(), /*enable_timing=*/false, &event),
            M_DRIVER_OK)
      << "event creation must not take the shared context's pending error: "
      << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamRecordEvent(stream.get(), event), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverEventSynchronize(event), M_DRIVER_OK) << lastError();
  M_DriverEventDestroy(event);

  // The error is still pending, so the next call that checks the shared
  // context reports it, and only then does the context run clean.
  EXPECT_EQ(M_DriverDeviceSynchronize(device.get()), M_DRIVER_RUNTIME_ERROR)
      << "the pending error must still be there for the next synchronous "
         "call to report";
  EXPECT_FALSE(lastError().empty());
  ASSERT_EQ(M_DriverDeviceSynchronize(device.get()), M_DRIVER_OK)
      << lastError();
#endif
}

// Capture is not in the C interface, so the test begins it through the
// driver on a context it then adopts as a stream.
TEST(DriverCApi, AdoptedStreamReportsCapture) {
#if MODULAR_HAL_DEVICE_CONTEXT
  GTEST_SKIP() << "the HAL device context has no stream capture";
#else
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "stream capture needs an accelerator";

  ErrorOr<DeviceContextRef> created = DeviceContext::create(Device::gpuAPI, 0);
  ASSERT_FALSE(created.isError()) << created.getError();
  DeviceContextRef context = created.takeValue();
  if (context->device().api() != Device::cudaAPI &&
      context->device().api() != Device::hipAPI)
    GTEST_SKIP() << "stream capture is implemented for CUDA and HIP only";
  ErrorOr<DeviceStreamRef> base = context->stream();
  ASSERT_FALSE(base.isError()) << base.getError();
  DeviceStreamRef driverStream = base.takeValue();

  StreamHandle adopted;
  ASSERT_EQ(
      M_DriverStreamFromContextHandle(context.getPointer(), adopted.receive()),
      M_DRIVER_OK)
      << lastError();

  bool capturing = true;
  ASSERT_EQ(M_DriverStreamIsCapturing(adopted.get(), &capturing), M_DRIVER_OK)
      << lastError();
  EXPECT_FALSE(capturing);

  ErrorOrSuccess begun = driverStream->beginCapture();
  ASSERT_FALSE(begun.isError()) << begun.getError();
  ASSERT_EQ(M_DriverStreamIsCapturing(adopted.get(), &capturing), M_DRIVER_OK)
      << lastError();
  EXPECT_TRUE(capturing);

  ErrorOr<DeviceGraphRef> graph = driverStream->endCapture();
  ASSERT_FALSE(graph.isError()) << graph.getError();
  ASSERT_EQ(M_DriverStreamIsCapturing(adopted.get(), &capturing), M_DRIVER_OK)
      << lastError();
  EXPECT_FALSE(capturing);
#endif
}

TEST(DriverCApi, AdoptedRecordingContextReportsCapture) {
#if MODULAR_HAL_DEVICE_CONTEXT
  GTEST_SKIP() << "the HAL device context has no graph builder";
#else
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "graph building needs an accelerator";

  ErrorOr<DeviceContextRef> created = DeviceContext::create(Device::gpuAPI, 0);
  ASSERT_FALSE(created.isError()) << created.getError();
  DeviceContextRef context = created.takeValue();
  if (context->device().api() != Device::cudaAPI &&
      context->device().api() != Device::hipAPI)
    GTEST_SKIP() << "graph building is implemented for CUDA and HIP only";
  ErrorOr<DeviceGraphBuilderRef> builder = context->createGraphBuilder();
  ASSERT_FALSE(builder.isError()) << builder.getError();
  ErrorOr<DeviceGraphNode> root = (*builder)->addEmpty(/*dependencies=*/{});
  ASSERT_FALSE(root.isError()) << root.getError();
  ErrorOr<DeviceContextRef> recording = (*builder)->recordingContext(*root);
  ASSERT_FALSE(recording.isError()) << recording.getError();

  StreamHandle adopted;
  ASSERT_EQ(M_DriverStreamFromContextHandle((*recording).getPointer(),
                                            adopted.receive()),
            M_DRIVER_OK)
      << lastError();
  bool capturing = false;
  ASSERT_EQ(M_DriverStreamIsCapturing(adopted.get(), &capturing), M_DRIVER_OK)
      << lastError();
  EXPECT_TRUE(capturing);
#endif
}

// `mo.wait_host_value` rebuilds the driver's flag object from the handle, so
// the test reads it back as one rather than through the C interface.
TEST(DriverCApi, FlagGraphHandleIsTheDriverFlag) {
  uint64_t handle = 1;
  EXPECT_EQ(M_DriverCompletionFlagGraphHandle(nullptr, &handle),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(handle, 0u);

  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  M_DriverCompletionFlag *flag = nullptr;
  const M_DriverStatus created =
      M_DriverCompletionFlagCreate(device.get(), &flag);
  if (MODULAR_HAL_DEVICE_CONTEXT && created == M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "no HAL completion flags on this backend: " << lastError();
  ASSERT_EQ(created, M_DRIVER_OK) << lastError();

  EXPECT_EQ(M_DriverCompletionFlagGraphHandle(flag, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  ASSERT_EQ(M_DriverCompletionFlagGraphHandle(flag, &handle), M_DRIVER_OK)
      << lastError();
  ASSERT_NE(handle, 0u);
  auto *driverFlag = reinterpret_cast<CompletionFlag *>(handle);

  ASSERT_EQ(M_DriverCompletionFlagSignal(flag, 7), M_DRIVER_OK);
  EXPECT_EQ(driverFlag->load(), 7u);

  ErrorOr<DeviceContextRef> shared =
      DeviceContext::getOrCreate(Device::gpuAPI, 0);
  ASSERT_FALSE(shared.isError()) << shared.getError();
  ErrorOr<DeviceStreamRef> stream = (*shared)->stream();
  ASSERT_FALSE(stream.isError()) << stream.getError();
  ErrorOrSuccess waited = (*stream)->enqueueWaitOnFlag(*driverFlag, 7);
  ASSERT_FALSE(waited.isError()) << waited.getError();
  ErrorOrSuccess synced = (*stream)->synchronize();
  ASSERT_FALSE(synced.isError()) << synced.getError();

  EXPECT_EQ(M_DriverCompletionFlagDestroy(flag), M_DRIVER_OK);
}

} // namespace M::Driver

TEST(DriverCApi, BatchCopyThroughRegisteredMemoryLeavesTheRegistrationAlone) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "memory registration needs an accelerator";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);

  constexpr size_t kBytes = 1 << 16;
  void *slab = nullptr;
  ASSERT_EQ(posix_memalign(&slab, 1 << 16, kBytes), 0);
  auto *slabBytes = static_cast<uint8_t *>(slab);
  std::vector<uint8_t> expected(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    expected[i] = static_cast<uint8_t>(i * 13 + 5);
  std::memcpy(slab, expected.data(), kBytes);

  M_DriverMapping *mapping = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &mapping),
            M_DRIVER_OK)
      << lastError();

  // A separate stream: the batch runs on a context other than the one that
  // registered the range.
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();

  // Repeated, so a wrapper that freed or unregistered the range would break a
  // later round.
  constexpr std::array<uint64_t, 3> kSizes = {4096, 8192, kBytes - 12288};
  std::array<void *, 3> hostDsts{};
  std::array<const void *, 3> hostSrcs{};
  std::array<M_DriverBufferView, 3> deviceViews{};
  uint64_t offset = 0;
  for (size_t i = 0; i < kSizes.size(); ++i) {
    hostDsts[i] = slabBytes + offset;
    hostSrcs[i] = slabBytes + offset;
    deviceViews[i] = view(buffer, offset, kSizes[i]);
    offset += kSizes[i];
  }
  for (int round = 0; round < 3; ++round) {
    ASSERT_EQ(M_DriverCopyHostToBufferBatch(stream.get(), deviceViews.data(),
                                            hostSrcs.data(), kSizes.size()),
              M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
        << lastError();
    std::memset(slab, 0, kBytes);
    ASSERT_EQ(M_DriverCopyBufferToHostBatch(stream.get(), hostDsts.data(),
                                            deviceViews.data(), kSizes.size()),
              M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(std::memcmp(slab, expected.data(), kBytes), 0) << round;
  }

  // The mapping still owns the one registration: unregister, then re-register,
  // must both succeed.
  M_DriverMappingDestroy(mapping);
  ASSERT_EQ(M_DriverDeviceSynchronize(device.get()), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  M_DriverMapping *again = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &again),
            M_DRIVER_OK)
      << lastError();
  M_DriverMappingDestroy(again);
  ASSERT_EQ(M_DriverDeviceSynchronize(device.get()), M_DRIVER_OK)
      << lastError();
  free(slab);
}

// On Metal the host pointer is not the mapping's device address.
TEST(DriverCApi, UnregisterWaitsForACopyThroughTheHostPointer) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "memory registration needs an accelerator";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  M_DriverCompletionFlag *gate = nullptr;
  const M_DriverStatus created =
      M_DriverCompletionFlagCreate(device.get(), &gate);
  if (MODULAR_HAL_DEVICE_CONTEXT && created == M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "no HAL completion flags on this backend: " << lastError();
  ASSERT_EQ(created, M_DRIVER_OK) << lastError();

  constexpr size_t kBytes = 1 << 16;
  void *slab = nullptr;
  ASSERT_EQ(posix_memalign(&slab, 1 << 16, kBytes), 0);
  M_DriverMapping *mapping = nullptr;
  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &mapping),
            M_DRIVER_OK)
      << lastError();

  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();
  BufferHandle buffer;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamWaitFlag(stream.get(), gate, 1), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(
      M_DriverCopyHostToBuffer(stream.get(), view(buffer, 0, kBytes), slab),
      M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverMappingDestroy(mapping), M_DRIVER_OK);

  // This thread opens the gate, so the blocking synchronize runs on another.
  std::atomic<bool> synced = false;
  M_DriverStatus syncStatus = M_DRIVER_OK;
  std::thread syncer([&] {
    syncStatus = M_DriverDeviceSynchronize(device.get());
    synced = true;
  });
  std::this_thread::sleep_for(kHoldWindow);
  EXPECT_FALSE(synced) << "the unregister ran ahead of the copy";
  ASSERT_EQ(M_DriverCompletionFlagSignal(gate, 1), M_DRIVER_OK);
  syncer.join();
  EXPECT_EQ(syncStatus, M_DRIVER_OK);

  ASSERT_EQ(M_DriverMemoryRegister(device.get(), slab, kBytes, &mapping),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverMappingDestroySync(mapping), M_DRIVER_OK) << lastError();
  EXPECT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);
  M_DriverCompletionFlagDestroy(gate);
  free(slab);
}

//===----------------------------------------------------------------------===//
// The device's own stream
//===----------------------------------------------------------------------===//

using M::ErrorOr;
using M::Driver::DeviceContext;
using M::Driver::DeviceContextInternal;
using M::Driver::DeviceContextRef;

namespace {

/// Writes the native queue handle of `stream`, failing the test when the call
/// fails.
void *nativeHandleOf(const M_DriverStream *stream) {
  void *native = nullptr;
  EXPECT_EQ(M_DriverStreamNativeHandle(stream, &native), M_DRIVER_OK)
      << lastError();
  return native;
}

} // namespace

TEST(DriverCApi, DeviceStreamValidatesItsArguments) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  EXPECT_EQ(M_DriverDeviceStream(device.get(), nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  M_DriverStream *stale = reinterpret_cast<M_DriverStream *>(0x1);
  EXPECT_EQ(M_DriverDeviceStream(nullptr, &stale), M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(stale, nullptr);
  EXPECT_FALSE(lastError().empty());
  stale = reinterpret_cast<M_DriverStream *>(0x1);
  EXPECT_EQ(M_DriverDeviceStream(device.get(), &stale), M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(stale, nullptr);
}

TEST(DriverCApi, DeviceStreamIsMaxsSharedQueue) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  StreamHandle shared;
  ASSERT_EQ(M_DriverDeviceStream(device.get(), shared.receive()), M_DRIVER_OK)
      << lastError();

  // The stream reports the device it was retained from.
  DeviceHandle fromStream;
  ASSERT_EQ(M_DriverStreamDevice(shared.get(), fromStream.receive()),
            M_DRIVER_OK);
  uint64_t id = 99;
  ASSERT_EQ(M_DriverDeviceId(fromStream.get(), &id), M_DRIVER_OK);
  EXPECT_EQ(id, 0u);

#if MODULAR_HAL_DEVICE_CONTEXT
  // The HAL build cannot adopt a context handle, so the classic adoption this
  // compares against does not exist there; the ordering test covers it.
  GTEST_SKIP() << "the HAL build cannot adopt a context by address";
#else
  // It is the queue a caller would get by adopting the device's context,
  // which is MAX's: the same context and the same native queue.
  void *deviceContext = nullptr;
  ASSERT_EQ(M_DriverDeviceContextHandle(device.get(), &deviceContext),
            M_DRIVER_OK);
  void *streamContext = nullptr;
  ASSERT_EQ(M_DriverStreamDeviceContextHandle(shared.get(), &streamContext),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(streamContext, deviceContext);

  StreamHandle adopted;
  ASSERT_EQ(M_DriverStreamFromContextHandle(deviceContext, adopted.receive()),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(nativeHandleOf(shared.get()), nativeHandleOf(adopted.get()));

  // A second retain is a second handle on the same queue.
  StreamHandle again;
  ASSERT_EQ(M_DriverDeviceStream(device.get(), again.receive()), M_DRIVER_OK)
      << lastError();
  EXPECT_NE(again.get(), shared.get());
  EXPECT_EQ(nativeHandleOf(again.get()), nativeHandleOf(shared.get()));
#endif
}

TEST(DriverCApi, DeviceStreamOrdersAfterSharedQueueWork) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  constexpr uint64_t kBytes = 64ull << 20;
  constexpr uint8_t kFill = 0xAB;

  // MAX's own context for the device: the fill is enqueued the way a model's
  // write is, through the C++ driver, with no C API call involved.
  ErrorOr<DeviceContextRef> max =
      DeviceContext::getOrCreate(M::Driver::Device::gpuAPI, 0);
  ASSERT_FALSE(max.isError()) << max.getError();
  ErrorOr<M::Driver::DeviceBufferRef> target =
      (*max)->enqueueCreateBuffer(kBytes);
  ASSERT_FALSE(target.isError()) << target.getError();

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  StreamHandle shared;
  ASSERT_EQ(M_DriverDeviceStream(device.get(), shared.receive()), M_DRIVER_OK)
      << lastError();
  BufferHandle landing;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/true,
                                   landing.receive()),
            M_DRIVER_OK)
      << lastError();
  void *landingAddress = nullptr;
  ASSERT_EQ(M_DriverBufferPointer(landing.get(), &landingAddress), M_DRIVER_OK);
  std::memset(landingAddress, 0, kBytes);

  // Enough fills queued ahead of the copy that a copy on any other queue
  // would start while they run and read a stale value.
  for (int i = 0; i < 64; ++i)
    ASSERT_FALSE((*max)->enqueueSetMemory(**target, 0x11, 1).isError());
  ASSERT_FALSE((*max)->enqueueSetMemory(**target, kFill, 1).isError());
  // No host synchronization between the fill and the copy: only the queue
  // orders them.
  BufferHandle wrapped;
  ASSERT_EQ(M_DriverBufferFromPointer(device.get(), (*target)->ptr(), kBytes,
                                      /*is_host=*/false, wrapped.receive()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverCopyBufferToHost(shared.get(), landingAddress,
                                     view(wrapped, 0, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(shared.get()), M_DRIVER_OK)
      << lastError();

  const auto *bytes = static_cast<const uint8_t *>(landingAddress);
  size_t wrong = 0;
  for (uint64_t i = 0; i < kBytes; ++i)
    wrong += bytes[i] != kFill;
  EXPECT_EQ(wrong, 0u) << "the copy ran ahead of MAX's fill";
}

TEST(DriverCApi, StreamCreateIsNotDeviceStream) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";

  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  StreamHandle shared;
  ASSERT_EQ(M_DriverDeviceStream(device.get(), shared.receive()), M_DRIVER_OK)
      << lastError();
  StreamHandle created;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), created.receive()), M_DRIVER_OK)
      << lastError();

  void *sharedNative = nativeHandleOf(shared.get());
  void *createdNative = nativeHandleOf(created.get());
  if (sharedNative == nullptr && createdNative == nullptr)
    GTEST_SKIP() << "this backend exposes no native queue handle";
#if MODULAR_HAL_DEVICE_CONTEXT
  // A plugin that allows one context per device makes createContext share
  // the device's, and with it MAX's queue.
  if (sharedNative == createdNative)
    GTEST_SKIP() << "this HAL plugin shares one context per device, so a "
                    "created stream is MAX's queue";
#endif
  EXPECT_NE(sharedNative, createdNative);
}

//===----------------------------------------------------------------------===//
// Copies through buffer views
//===----------------------------------------------------------------------===//

namespace {

/// A pinned host buffer of `bytes` and its host address.
uint8_t *allocatePinned(M_DriverDevice *device, uint64_t bytes,
                        BufferHandle &buffer) {
  EXPECT_EQ(M_DriverBufferAllocate(device, bytes, /*pinned_host=*/true,
                                   buffer.receive()),
            M_DRIVER_OK)
      << lastError();
  void *address = nullptr;
  EXPECT_EQ(M_DriverBufferPointer(buffer.get(), &address), M_DRIVER_OK);
  return static_cast<uint8_t *>(address);
}

/// Copies a pattern into the middle of one device buffer, from there into the
/// middle of another at a different offset, and back out, every leg through
/// views at non-zero offsets, then checks the bytes and that the second
/// buffer's bytes outside the copied range are untouched.
void expectViewRoundTrip(M_DriverDevice *device) {
  constexpr uint64_t kBuffer = 8192;
  constexpr uint64_t kBytes = 3000;
  constexpr uint64_t kFirstOffset = 1024;
  constexpr uint64_t kSecondOffset = 4100;
  std::vector<uint8_t> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    pattern[i] = static_cast<uint8_t>(i * 31 + 7);

  BufferHandle host;
  uint8_t *hostBytes = allocatePinned(device, kBuffer, host);
  ASSERT_NE(hostBytes, nullptr);
  BufferHandle first;
  BufferHandle second;
  for (BufferHandle *buffer : {&first, &second})
    ASSERT_EQ(M_DriverBufferAllocate(device, kBuffer, /*pinned_host=*/false,
                                     buffer->receive()),
              M_DRIVER_OK)
        << lastError();

  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device, stream.receive()), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamWaitForDevice(stream.get(), device), M_DRIVER_OK)
      << lastError();

  // The second buffer starts as a known background, so a copy that strayed
  // outside its view shows up in the readback.
  std::memset(hostBytes, 0x5c, kBuffer);
  ASSERT_EQ(M_DriverCopyHostToBuffer(stream.get(), view(second, 0, kBuffer),
                                     hostBytes),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();

  std::memcpy(hostBytes, pattern.data(), kBytes);
  ASSERT_EQ(M_DriverCopyHostToBuffer(
                stream.get(), view(first, kFirstOffset, kBytes), hostBytes),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverCopyBufferToBuffer(stream.get(),
                                       view(second, kSecondOffset, kBytes),
                                       view(first, kFirstOffset, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();

  std::memset(hostBytes, 0, kBuffer);
  ASSERT_EQ(M_DriverCopyBufferToHost(stream.get(), hostBytes,
                                     view(second, 0, kBuffer)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  for (uint64_t i = 0; i < kBuffer; ++i) {
    const bool inside = i >= kSecondOffset && i < kSecondOffset + kBytes;
    const uint8_t expected = inside ? pattern[i - kSecondOffset] : 0x5c;
    ASSERT_EQ(hostBytes[i], expected) << "at byte " << i;
  }

  // The source view reads back the same pattern from its own offset.
  std::memset(hostBytes, 0, kBuffer);
  ASSERT_EQ(M_DriverCopyBufferToHost(stream.get(), hostBytes,
                                     view(first, kFirstOffset, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(std::memcmp(hostBytes, pattern.data(), kBytes), 0);
}

/// Fills a pattern into a device buffer, fills the middle half with 0 through
/// a view, and checks only that half changed.
void expectFillBufferTouchesOnlyItsRange(M_DriverDevice *device) {
  constexpr uint64_t kBytes = 4096;
  constexpr uint64_t kBegin = 1000;
  constexpr uint64_t kEnd = 3100;

  BufferHandle host;
  uint8_t *hostBytes = allocatePinned(device, kBytes, host);
  ASSERT_NE(hostBytes, nullptr);
  BufferHandle target;
  ASSERT_EQ(M_DriverBufferAllocate(device, kBytes, /*pinned_host=*/false,
                                   target.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device, stream.receive()), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamWaitForDevice(stream.get(), device), M_DRIVER_OK)
      << lastError();

  ASSERT_EQ(M_DriverFillBuffer(stream.get(), view(target, 0, kBytes), 0xAB),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(
      M_DriverFillBuffer(stream.get(), view(target, kBegin, kEnd - kBegin), 0),
      M_DRIVER_OK)
      << lastError();
  std::memset(hostBytes, 0x11, kBytes);
  ASSERT_EQ(M_DriverCopyBufferToHost(stream.get(), hostBytes,
                                     view(target, 0, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  for (uint64_t i = 0; i < kBytes; ++i) {
    const uint8_t expected = (i >= kBegin && i < kEnd) ? 0 : 0xAB;
    ASSERT_EQ(hostBytes[i], expected) << "at byte " << i;
  }
}

/// Copies three disjoint pieces of one device buffer into another, at other
/// offsets than they came from, with one view batch.
void expectViewBatch(M_DriverDevice *device) {
  constexpr uint64_t kBytes = 4096;
  std::vector<uint8_t> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    pattern[i] = static_cast<uint8_t>(i * 13 + 5);

  BufferHandle host;
  uint8_t *hostBytes = allocatePinned(device, kBytes, host);
  ASSERT_NE(hostBytes, nullptr);
  BufferHandle source;
  BufferHandle destination;
  for (BufferHandle *buffer : {&source, &destination})
    ASSERT_EQ(M_DriverBufferAllocate(device, kBytes, /*pinned_host=*/false,
                                     buffer->receive()),
              M_DRIVER_OK)
        << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device, stream.receive()), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamWaitForDevice(stream.get(), device), M_DRIVER_OK)
      << lastError();

  std::memcpy(hostBytes, pattern.data(), kBytes);
  ASSERT_EQ(M_DriverCopyHostToBuffer(stream.get(), view(source, 0, kBytes),
                                     hostBytes),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverFillBuffer(stream.get(), view(destination, 0, kBytes), 0),
            M_DRIVER_OK)
      << lastError();

  struct Piece {
    uint64_t from, to, size;
  };
  const std::array<Piece, 3> pieces = {
      {{0, 2048, 512}, {1024, 0, 1000}, {3000, 3500, 96}}};
  std::array<M_DriverBufferView, 3> dsts{};
  std::array<M_DriverBufferView, 3> srcs{};
  std::vector<uint8_t> expected(kBytes, 0);
  for (size_t i = 0; i < pieces.size(); ++i) {
    dsts[i] = view(destination, pieces[i].to, pieces[i].size);
    srcs[i] = view(source, pieces[i].from, pieces[i].size);
    std::memcpy(expected.data() + pieces[i].to, pattern.data() + pieces[i].from,
                pieces[i].size);
  }
  ASSERT_EQ(M_DriverCopyBufferBatch(stream.get(), dsts.data(), srcs.data(),
                                    pieces.size()),
            M_DRIVER_OK)
      << lastError();
  // The host buffer was the source of the first copy, so it is reused only
  // after the stream has drained.
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  std::memset(hostBytes, 0x11, kBytes);
  ASSERT_EQ(M_DriverCopyBufferToHost(stream.get(), hostBytes,
                                     view(destination, 0, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(std::memcmp(hostBytes, expected.data(), kBytes), 0);

  // An empty batch enqueues nothing, so it needs no arrays.
  EXPECT_EQ(M_DriverCopyBufferBatch(stream.get(), nullptr, nullptr, 0),
            M_DRIVER_OK)
      << lastError();
}

/// Copies three pieces from host memory into a device buffer at other offsets
/// with one host-to-device view batch, then reads three pieces back into
/// other host offsets with one device-to-host view batch, and checks the
/// bytes on both sides and that the device bytes outside the pieces are
/// untouched.
void expectHostViewBatches(M_DriverDevice *device) {
  constexpr uint64_t kBytes = 4096;
  std::vector<uint8_t> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    pattern[i] = static_cast<uint8_t>(i * 17 + 3);

  BufferHandle source;
  uint8_t *sourceBytes = allocatePinned(device, kBytes, source);
  ASSERT_NE(sourceBytes, nullptr);
  BufferHandle readback;
  uint8_t *readbackBytes = allocatePinned(device, kBytes, readback);
  ASSERT_NE(readbackBytes, nullptr);
  BufferHandle target;
  ASSERT_EQ(M_DriverBufferAllocate(device, kBytes, /*pinned_host=*/false,
                                   target.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device, stream.receive()), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamWaitForDevice(stream.get(), device), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverFillBuffer(stream.get(), view(target, 0, kBytes), 0x5c),
            M_DRIVER_OK)
      << lastError();

  std::memcpy(sourceBytes, pattern.data(), kBytes);
  struct Piece {
    uint64_t host, device, size;
  };
  const std::array<Piece, 3> loads = {
      {{0, 2048, 512}, {1024, 0, 1000}, {3000, 3500, 96}}};
  std::array<M_DriverBufferView, 3> dsts{};
  std::array<const void *, 3> srcs{};
  std::vector<uint8_t> expected(kBytes, 0x5c);
  for (size_t i = 0; i < loads.size(); ++i) {
    dsts[i] = view(target, loads[i].device, loads[i].size);
    srcs[i] = sourceBytes + loads[i].host;
    std::memcpy(expected.data() + loads[i].device,
                pattern.data() + loads[i].host, loads[i].size);
  }
  ASSERT_EQ(M_DriverCopyHostToBufferBatch(stream.get(), dsts.data(),
                                          srcs.data(), loads.size()),
            M_DRIVER_OK)
      << lastError();

  const std::array<Piece, 3> offloads = {
      {{100, 2048, 512}, {700, 0, 1000}, {4000, 3500, 96}}};
  std::array<void *, 3> hostDsts{};
  std::array<M_DriverBufferView, 3> deviceSrcs{};
  std::memset(readbackBytes, 0x11, kBytes);
  std::vector<uint8_t> expectedReadback(kBytes, 0x11);
  for (size_t i = 0; i < offloads.size(); ++i) {
    hostDsts[i] = readbackBytes + offloads[i].host;
    deviceSrcs[i] = view(target, offloads[i].device, offloads[i].size);
    std::memcpy(expectedReadback.data() + offloads[i].host,
                expected.data() + offloads[i].device, offloads[i].size);
  }
  ASSERT_EQ(M_DriverCopyBufferToHostBatch(stream.get(), hostDsts.data(),
                                          deviceSrcs.data(), offloads.size()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(std::memcmp(readbackBytes, expectedReadback.data(), kBytes), 0);

  // The whole buffer reads back as the pieces over the fill.
  std::memset(readbackBytes, 0, kBytes);
  ASSERT_EQ(M_DriverCopyBufferToHost(stream.get(), readbackBytes,
                                     view(target, 0, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(std::memcmp(readbackBytes, expected.data(), kBytes), 0);

  // An empty batch enqueues nothing, so it needs no arrays.
  EXPECT_EQ(M_DriverCopyHostToBufferBatch(stream.get(), nullptr, nullptr, 0),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverCopyBufferToHostBatch(stream.get(), nullptr, nullptr, 0),
            M_DRIVER_OK)
      << lastError();
}

/// Expects every view entry point to refuse `bad` in each device-side role
/// with `M_DRIVER_INVALID_ARGUMENT` and a message, pairing it with `good`
/// where an entry point takes two views.
void expectEveryEntryPointRefuses(M_DriverStream *stream,
                                  const M_DriverBufferView &bad,
                                  const M_DriverBufferView &good,
                                  uint8_t *hostBytes, const char *label) {
  auto expectRefused = [&](M_DriverStatus status, const char *call) {
    EXPECT_EQ(status, M_DRIVER_INVALID_ARGUMENT) << label << ": " << call;
    EXPECT_FALSE(lastError().empty()) << label << ": " << call;
  };
  expectRefused(M_DriverCopyHostToBuffer(stream, bad, hostBytes),
                "M_DriverCopyHostToBuffer");
  expectRefused(M_DriverCopyBufferToHost(stream, hostBytes, bad),
                "M_DriverCopyBufferToHost");
  expectRefused(M_DriverCopyBufferToBuffer(stream, bad, good),
                "M_DriverCopyBufferToBuffer dst");
  expectRefused(M_DriverCopyBufferToBuffer(stream, good, bad),
                "M_DriverCopyBufferToBuffer src");
  expectRefused(M_DriverCopyBufferPeer(stream, bad, good),
                "M_DriverCopyBufferPeer dst");
  expectRefused(M_DriverCopyBufferPeer(stream, good, bad),
                "M_DriverCopyBufferPeer src");
  expectRefused(M_DriverCopyBufferPeerUnordered(stream, bad, good),
                "M_DriverCopyBufferPeerUnordered dst");
  expectRefused(M_DriverCopyBufferPeerUnordered(stream, good, bad),
                "M_DriverCopyBufferPeerUnordered src");
  // The bad piece comes second, so the good one before it is refused too.
  const std::array<M_DriverBufferView, 2> goods = {good, good};
  const std::array<M_DriverBufferView, 2> badDst = {good, bad};
  const std::array<M_DriverBufferView, 2> badSrc = {good, bad};
  expectRefused(M_DriverCopyBufferBatch(stream, badDst.data(), goods.data(), 2),
                "M_DriverCopyBufferBatch dst");
  EXPECT_NE(lastError().find("piece 1"), std::string::npos) << lastError();
  expectRefused(M_DriverCopyBufferBatch(stream, goods.data(), badSrc.data(), 2),
                "M_DriverCopyBufferBatch src");
  EXPECT_NE(lastError().find("piece 1"), std::string::npos) << lastError();
  const std::array<const void *, 2> srcsHost = {hostBytes, hostBytes};
  expectRefused(
      M_DriverCopyHostToBufferBatch(stream, badDst.data(), srcsHost.data(), 2),
      "M_DriverCopyHostToBufferBatch dst");
  EXPECT_NE(lastError().find("piece 1"), std::string::npos) << lastError();
  const std::array<void *, 2> dstsHost = {hostBytes, hostBytes};
  expectRefused(
      M_DriverCopyBufferToHostBatch(stream, dstsHost.data(), badSrc.data(), 2),
      "M_DriverCopyBufferToHostBatch src");
  EXPECT_NE(lastError().find("piece 1"), std::string::npos) << lastError();
  expectRefused(M_DriverFillBuffer(stream, bad, 0xff), "M_DriverFillBuffer");
}

} // namespace

TEST(DriverCApi, CpuViewsRoundTripAtAnOffset) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  expectViewRoundTrip(device.get());
}

TEST(DriverCApi, AcceleratorViewsRoundTripAtAnOffset) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  expectViewRoundTrip(device.get());
}

TEST(DriverCApi, CpuFillBufferTouchesOnlyItsRange) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  expectFillBufferTouchesOnlyItsRange(device.get());
}

TEST(DriverCApi, AcceleratorFillBufferTouchesOnlyItsRange) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  expectFillBufferTouchesOnlyItsRange(device.get());
}

TEST(DriverCApi, CpuViewBatchCopiesPieces) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  expectViewBatch(device.get());
}

TEST(DriverCApi, CpuHostViewBatchesCopyPieces) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  expectHostViewBatches(device.get());
}

TEST(DriverCApi, AcceleratorHostViewBatchesCopyPieces) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  expectHostViewBatches(device.get());
}

TEST(DriverCApi, AcceleratorViewBatchCopiesPieces) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  expectViewBatch(device.get());
}

/// Each range check is a status before anything is enqueued, so the
/// destination keeps its bytes.
TEST(DriverCApi, ViewsOutsideTheirBufferAreRefused) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  constexpr uint64_t kBytes = 256;
  BufferHandle host;
  uint8_t *hostBytes = allocatePinned(device.get(), kBytes, host);
  ASSERT_NE(hostBytes, nullptr);
  BufferHandle target;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   target.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();
  std::memset(hostBytes, 0x5c, kBytes);
  ASSERT_EQ(M_DriverCopyHostToBuffer(stream.get(), view(target, 0, kBytes),
                                     hostBytes),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  std::memset(hostBytes, 0xa3, kBytes);

  const M_DriverBufferView good = view(target, 0, 16);
  expectEveryEntryPointRefuses(stream.get(), view(target, kBytes - 15, 16),
                               good, hostBytes, "one byte past the end");
  EXPECT_NE(lastError().find("past the end"), std::string::npos) << lastError();
  expectEveryEntryPointRefuses(stream.get(), view(target, kBytes + 1, 1), good,
                               hostBytes, "offset past the end");
  expectEveryEntryPointRefuses(stream.get(), view(target, UINT64_MAX, 2), good,
                               hostBytes, "offset + size overflows");
  expectEveryEntryPointRefuses(stream.get(), view(target, 0, UINT64_MAX), good,
                               hostBytes, "size past the end");
  expectEveryEntryPointRefuses(stream.get(), view(target, 0, 0), good,
                               hostBytes, "size 0");
  expectEveryEntryPointRefuses(stream.get(), M_DriverBufferView{nullptr, 0, 16},
                               good, hostBytes, "null buffer");

  // The two sides of a copy must have one size.
  EXPECT_EQ(M_DriverCopyBufferToBuffer(stream.get(), view(target, 0, 16),
                                       view(target, 64, 17)),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_NE(lastError().find("differs"), std::string::npos) << lastError();
  EXPECT_EQ(M_DriverCopyBufferPeer(stream.get(), view(target, 0, 16),
                                   view(target, 64, 17)),
            M_DRIVER_INVALID_ARGUMENT);
  const M_DriverBufferView shortSrc = view(target, 64, 15);
  EXPECT_EQ(M_DriverCopyBufferBatch(stream.get(), &good, &shortSrc, 1),
            M_DRIVER_INVALID_ARGUMENT);

  // The views are right; the other arguments are not.
  EXPECT_EQ(M_DriverCopyHostToBuffer(nullptr, good, hostBytes),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCopyHostToBuffer(stream.get(), good, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCopyBufferToHost(stream.get(), nullptr, good),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCopyBufferBatch(stream.get(), nullptr, nullptr, 1),
            M_DRIVER_INVALID_ARGUMENT);
  const void *srcHost = hostBytes;
  void *dstHost = hostBytes;
  EXPECT_EQ(M_DriverCopyHostToBufferBatch(stream.get(), nullptr, &srcHost, 1),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCopyBufferToHostBatch(stream.get(), &dstHost, nullptr, 1),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverCopyHostToBufferBatch(nullptr, &good, &srcHost, 1),
            M_DRIVER_INVALID_ARGUMENT);
  const std::array<const void *, 2> nullSrcHost = {hostBytes, nullptr};
  const std::array<M_DriverBufferView, 2> twoGood = {good, good};
  EXPECT_EQ(M_DriverCopyHostToBufferBatch(stream.get(), twoGood.data(),
                                          nullSrcHost.data(), 2),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_NE(lastError().find("piece 1 src_host"), std::string::npos)
      << lastError();
  const std::array<void *, 2> nullDstHost = {hostBytes, nullptr};
  EXPECT_EQ(M_DriverCopyBufferToHostBatch(stream.get(), nullDstHost.data(),
                                          twoGood.data(), 2),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_NE(lastError().find("piece 1 dst_host"), std::string::npos)
      << lastError();
  EXPECT_EQ(M_DriverFillBuffer(nullptr, good, 0), M_DRIVER_INVALID_ARGUMENT);

  // Nothing above reached the device.
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  std::memset(hostBytes, 0, kBytes);
  ASSERT_EQ(M_DriverCopyBufferToHost(stream.get(), hostBytes,
                                     view(target, 0, kBytes)),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  for (uint64_t i = 0; i < kBytes; ++i)
    ASSERT_EQ(hostBytes[i], 0x5c) << "at byte " << i;

  // A view at the very end of the buffer is in range.
  EXPECT_EQ(M_DriverFillBuffer(stream.get(), view(target, kBytes - 1, 1), 7),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
}

/// A view's device side must be device memory: a pinned allocation and
/// wrapped host memory are both refused in every role.
TEST(DriverCApi, ViewsOfHostMemoryAreRefused) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  constexpr uint64_t kBytes = 256;
  BufferHandle host;
  uint8_t *hostBytes = allocatePinned(device.get(), kBytes, host);
  ASSERT_NE(hostBytes, nullptr);
  std::vector<uint8_t> callerBytes(kBytes, 0);
  BufferHandle wrapped;
  ASSERT_EQ(M_DriverBufferFromPointer(device.get(), callerBytes.data(), kBytes,
                                      /*is_host=*/true, wrapped.receive()),
            M_DRIVER_OK)
      << lastError();
  BufferHandle target;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   target.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();

  const M_DriverBufferView good = view(target, 0, 16);
  expectEveryEntryPointRefuses(stream.get(), view(host, 0, 16), good, hostBytes,
                               "pinned host buffer");
  EXPECT_NE(lastError().find("host memory"), std::string::npos) << lastError();
  expectEveryEntryPointRefuses(stream.get(), view(wrapped, 0, 16), good,
                               hostBytes, "wrapped host memory");
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);
  EXPECT_EQ(callerBytes, std::vector<uint8_t>(kBytes, 0));

  // The CPU backend adopts any non null handle as a queue of its own, which
  // reaches the adopted stream path on a host with no vendor queue to hand
  // over. A backend that adopts nothing, such as the HAL shim, has no adopted
  // stream to refuse. The stream is refused before the views are checked, so
  // a bad view still reads as the adopted stream.
  const M_DriverBufferView bad = view(host, 0, 16);
  StreamHandle adopted;
  if (M_DriverStreamFromNativeHandle(device.get(),
                                     reinterpret_cast<void *>(0x1234),
                                     adopted.receive()) == M_DRIVER_OK) {
    EXPECT_EQ(M_DriverCopyHostToBuffer(adopted.get(), bad, hostBytes),
              M_DRIVER_NOT_SUPPORTED);
    EXPECT_EQ(M_DriverCopyBufferToHost(adopted.get(), hostBytes, bad),
              M_DRIVER_NOT_SUPPORTED);
    EXPECT_EQ(M_DriverCopyBufferToBuffer(adopted.get(), bad, bad),
              M_DRIVER_NOT_SUPPORTED);
    EXPECT_EQ(M_DriverCopyBufferBatch(adopted.get(), &bad, &bad, 1),
              M_DRIVER_NOT_SUPPORTED);
    const void *srcHost = hostBytes;
    void *dstHost = hostBytes;
    EXPECT_EQ(M_DriverCopyHostToBufferBatch(adopted.get(), &bad, &srcHost, 1),
              M_DRIVER_NOT_SUPPORTED);
    EXPECT_EQ(M_DriverCopyBufferToHostBatch(adopted.get(), &dstHost, &bad, 1),
              M_DRIVER_NOT_SUPPORTED);
    EXPECT_EQ(M_DriverFillBuffer(adopted.get(), bad, 0),
              M_DRIVER_NOT_SUPPORTED);
    EXPECT_EQ(M_DriverCopyBufferPeer(adopted.get(), bad, bad),
              M_DRIVER_NOT_SUPPORTED);
    EXPECT_EQ(M_DriverCopyBufferPeerUnordered(adopted.get(), bad, bad),
              M_DRIVER_NOT_SUPPORTED);
  }
}

/// A view names its device, so a stream on another device, or another
/// backend, is refused rather than handed memory it cannot address.
TEST(DriverCApi, ViewsOnAnotherDeviceThanTheStreamAreRefused) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "a second backend needs an accelerator";
  DeviceHandle cpu;
  ASSERT_TRUE(makeCpuDevice(cpu));
  DeviceHandle accelerator;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, accelerator.receive()),
            M_DRIVER_OK)
      << lastError();
  constexpr uint64_t kBytes = 256;
  BufferHandle host;
  uint8_t *hostBytes = allocatePinned(cpu.get(), kBytes, host);
  ASSERT_NE(hostBytes, nullptr);
  BufferHandle onAccelerator;
  ASSERT_EQ(M_DriverBufferAllocate(accelerator.get(), kBytes,
                                   /*pinned_host=*/false,
                                   onAccelerator.receive()),
            M_DRIVER_OK)
      << lastError();
  BufferHandle onCpu;
  ASSERT_EQ(M_DriverBufferAllocate(cpu.get(), kBytes, /*pinned_host=*/false,
                                   onCpu.receive()),
            M_DRIVER_OK)
      << lastError();
  StreamHandle cpuStream;
  ASSERT_EQ(M_DriverStreamCreate(cpu.get(), cpuStream.receive()), M_DRIVER_OK)
      << lastError();
  expectEveryEntryPointRefuses(cpuStream.get(), view(onAccelerator, 0, 16),
                               view(onCpu, 0, 16), hostBytes,
                               "accelerator buffer on a CPU stream");
  ASSERT_EQ(M_DriverStreamSynchronize(cpuStream.get()), M_DRIVER_OK);
}

//===----------------------------------------------------------------------===//
// Device attributes and allocator memory
//===----------------------------------------------------------------------===//

TEST(DriverCApi, MultiprocessorCountMatchesDeviceContext) {
  DeviceHandle cpu;
  ASSERT_TRUE(makeCpuDevice(cpu));
  int64_t value = -1;
  EXPECT_EQ(
      M_DriverDeviceGetAttribute(
          cpu.get(), M_DRIVER_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, &value),
      M_DRIVER_NOT_SUPPORTED);
  EXPECT_FALSE(lastError().empty());
  EXPECT_EQ(
      M_DriverDeviceGetAttribute(
          nullptr, M_DRIVER_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, &value),
      M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(
      M_DriverDeviceGetAttribute(
          cpu.get(), M_DRIVER_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, nullptr),
      M_DRIVER_INVALID_ARGUMENT);

  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  // An attribute a newer header names is unsupported, not a crash.
  EXPECT_EQ(
      M_DriverDeviceGetAttribute(
          device.get(), static_cast<M_DriverDeviceAttribute>(1000), &value),
      M_DRIVER_NOT_SUPPORTED);

  ErrorOr<DeviceContextRef> max =
      DeviceContext::getOrCreate(M::Driver::Device::gpuAPI, 0);
  ASSERT_FALSE(max.isError()) << max.getError();
  ErrorOr<int> expected = (*max)->device().getAttribute(
      M::Driver::Device::Attribute::MULTIPROCESSOR_COUNT);
  const M_DriverStatus status = M_DriverDeviceGetAttribute(
      device.get(), M_DRIVER_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, &value);
  if (expected.isError()) {
    EXPECT_EQ(status, M_DRIVER_RUNTIME_ERROR);
    GTEST_SKIP() << "this backend does not report the multiprocessor count: "
                 << expected.getError();
  }
  ASSERT_EQ(status, M_DRIVER_OK) << lastError();
  EXPECT_EQ(value, static_cast<int64_t>(*expected));
  EXPECT_GT(value, 0);
}

namespace {

/// The allocator's figures equal the context's own query, which answers from
/// the memory manager when the device has one and from the driver otherwise.
void expectAllocatorMemoryInfoMatchesContext(M_DriverDevice *device,
                                             DeviceContext &context) {
  ErrorOr<M::Driver::Device::MemInfo> before = context.getMemoryInfo();
  ASSERT_FALSE(before.isError()) << before.getError();
  uint64_t budget = 0;
  uint64_t allocatable = 0;
  ASSERT_EQ(M_DriverDeviceAllocatorMemoryInfo(device, &budget, &allocatable),
            M_DRIVER_OK)
      << lastError();
  ErrorOr<M::Driver::Device::MemInfo> after = context.getMemoryInfo();
  ASSERT_FALSE(after.isError()) << after.getError();

  EXPECT_EQ(budget, static_cast<uint64_t>(before->total));
  if (!before->free.has_value()) {
    EXPECT_EQ(allocatable, M_DRIVER_MEMORY_UNKNOWN);
    return;
  }
  // The driver's free figure moves with every other process on the device,
  // so it is compared exactly only when it held still around the call. The
  // memory manager's figure only moves with this process's allocations.
  if (before->free == after->free)
    EXPECT_EQ(allocatable, static_cast<uint64_t>(*before->free));
  EXPECT_LE(allocatable, budget);

  // Either out-pointer may be null.
  EXPECT_EQ(M_DriverDeviceAllocatorMemoryInfo(device, nullptr, nullptr),
            M_DRIVER_OK)
      << lastError();
}

} // namespace

TEST(DriverCApi, CpuAllocatorMemoryInfoMatchesContext) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  ErrorOr<DeviceContextRef> context =
      DeviceContext::getOrCreate(M::Driver::Device::cpuAPI, 0);
  ASSERT_FALSE(context.isError()) << context.getError();
  expectAllocatorMemoryInfoMatchesContext(device.get(), **context);
  EXPECT_EQ(M_DriverDeviceAllocatorMemoryInfo(nullptr, nullptr, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
}

TEST(DriverCApi, AcceleratorAllocatorMemoryInfoMatchesContext) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  ErrorOr<DeviceContextRef> context =
      DeviceContext::getOrCreate(M::Driver::Device::gpuAPI, 0);
  ASSERT_FALSE(context.isError()) << context.getError();
  expectAllocatorMemoryInfoMatchesContext(device.get(), **context);

  // Allocating through the interface draws on the same pool the figures
  // describe, so with a memory manager the allocatable bytes drop.
  uint64_t before = 0;
  ASSERT_EQ(M_DriverDeviceAllocatorMemoryInfo(device.get(), nullptr, &before),
            M_DRIVER_OK);
  BufferHandle held;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), 16ull << 20,
                                   /*pinned_host=*/false, held.receive()),
            M_DRIVER_OK)
      << lastError();
  uint64_t after = 0;
  ASSERT_EQ(M_DriverDeviceAllocatorMemoryInfo(device.get(), nullptr, &after),
            M_DRIVER_OK);
  if (before != M_DRIVER_MEMORY_UNKNOWN && after != M_DRIVER_MEMORY_UNKNOWN)
    EXPECT_LE(after, before);
}

namespace {

/// The query's answer equals the device's own. The legacy and HAL fallbacks
/// report the device's total memory, so a backend without a lower limit
/// answers that rather than failing.
void expectMaxSingleAllocationSizeMatchesDevice(M_DriverDevice *device,
                                                DeviceContext &context) {
  ErrorOr<size_t> expected = context.device().maxSingleAllocationSize();
  uint64_t max = 0;
  if (expected.isError()) {
    EXPECT_EQ(M_DriverDeviceMaxSingleAllocationSize(device, &max),
              M_DRIVER_RUNTIME_ERROR);
    return;
  }
  ASSERT_EQ(M_DriverDeviceMaxSingleAllocationSize(device, &max), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(max, static_cast<uint64_t>(*expected));
  EXPECT_EQ(M_DriverDeviceMaxSingleAllocationSize(device, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
}

} // namespace

TEST(DriverCApi, CpuMaxSingleAllocationSizeMatchesDevice) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  ErrorOr<DeviceContextRef> context =
      DeviceContext::getOrCreate(M::Driver::Device::cpuAPI, 0);
  ASSERT_FALSE(context.isError()) << context.getError();
  expectMaxSingleAllocationSizeMatchesDevice(device.get(), **context);
  EXPECT_EQ(M_DriverDeviceMaxSingleAllocationSize(nullptr, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
}

TEST(DriverCApi, AcceleratorMaxSingleAllocationSizeMatchesDevice) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  ErrorOr<DeviceContextRef> context =
      DeviceContext::getOrCreate(M::Driver::Device::gpuAPI, 0);
  ASSERT_FALSE(context.isError()) << context.getError();
  expectMaxSingleAllocationSizeMatchesDevice(device.get(), **context);
}

#if MODULAR_HAL_DEVICE_CONTEXT
TEST(DriverCApi, ReservedBuffersAreNotSupportedInAHalBuild) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  BufferHandle reserved;
  uint64_t value = 0;
  EXPECT_EQ(
      M_DriverBufferCreateReserved(device.get(), 1 << 20, reserved.receive()),
      M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(M_DriverDeviceCommitGranularity(device.get(), &value),
            M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(M_DriverDeviceAllocatorHeadroom(device.get(), &value),
            M_DRIVER_NOT_SUPPORTED);
}
#else
TEST(DriverCApi, CpuCannotReserve) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  BufferHandle reserved;
  uint64_t value = 0;
  EXPECT_EQ(
      M_DriverBufferCreateReserved(device.get(), 1 << 20, reserved.receive()),
      M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(M_DriverDeviceAllocatorHeadroom(device.get(), &value),
            M_DRIVER_NOT_SUPPORTED);

  // A buffer that is not reserved is committed in full.
  BufferHandle plain;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), 4096, /*pinned_host=*/false,
                                   plain.receive()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverBufferCommittedSize(plain.get(), &value), M_DRIVER_OK);
  EXPECT_EQ(value, 4096u);
  EXPECT_EQ(M_DriverBufferCommit(plain.get(), 0, 4096),
            M_DRIVER_INVALID_ARGUMENT);
}

TEST(DriverCApi, ReservedBufferCommitsAndDecommitsInPlace) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  uint64_t gran = 0, headroom = 0;
  if (M_DriverDeviceAllocatorHeadroom(device.get(), &headroom) ==
      M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "the memory manager cannot hand memory back: "
                 << lastError();
  ASSERT_EQ(M_DriverDeviceCommitGranularity(device.get(), &gran), M_DRIVER_OK);
  ASSERT_GT(gran, 0u);

  BufferHandle tooBig;
  EXPECT_EQ(
      M_DriverBufferCreateReserved(device.get(), UINT64_MAX, tooBig.receive()),
      M_DRIVER_INVALID_ARGUMENT);

  BufferHandle reserved;
  ASSERT_EQ(M_DriverBufferCreateReserved(device.get(), 3 * gran + 1,
                                         reserved.receive()),
            M_DRIVER_OK)
      << lastError();
  uint64_t value = 0;
  ASSERT_EQ(M_DriverBufferByteSize(reserved.get(), &value), M_DRIVER_OK);
  EXPECT_EQ(value, 4 * gran);
  ASSERT_EQ(M_DriverBufferCommittedSize(reserved.get(), &value), M_DRIVER_OK);
  EXPECT_EQ(value, 0u);

  EXPECT_EQ(M_DriverBufferCommit(reserved.get(), 1, gran),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverBufferCommit(reserved.get(), 4 * gran, gran),
            M_DRIVER_INVALID_ARGUMENT);
  ASSERT_EQ(M_DriverBufferCommit(reserved.get(), 0, 2 * gran), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverBufferCommit(reserved.get(), 0, 2 * gran), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverBufferCommittedSize(reserved.get(), &value), M_DRIVER_OK);
  EXPECT_EQ(value, 2 * gran);

  // The committed bytes hold data.
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK);
  std::vector<uint8_t> source(gran, 0x5A), back(gran, 0);
  ASSERT_EQ(M_DriverCopyHostToBuffer(
                stream.get(), M_DriverBufferView{reserved.get(), gran, gran},
                source.data()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(
      M_DriverCopyBufferToHost(stream.get(), back.data(),
                               M_DriverBufferView{reserved.get(), gran, gran}),
      M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);
  EXPECT_EQ(back, source);

  ASSERT_EQ(M_DriverBufferDecommit(reserved.get(), gran, gran), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverBufferCommittedSize(reserved.get(), &value), M_DRIVER_OK);
  EXPECT_EQ(value, gran);
}

// Reserved buffers commit in the memory manager's arena page, not the
// device's minimum mapping granularity, so a large pool stays within the
// process's mapping limit.
TEST(DriverCApi, ReservedBuffersCommitInArenaPages) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  uint64_t gran = 0, headroom = 0;
  if (M_DriverDeviceAllocatorHeadroom(device.get(), &headroom) ==
      M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "the memory manager cannot hand memory back: "
                 << lastError();
  ASSERT_EQ(M_DriverDeviceCommitGranularity(device.get(), &gran), M_DRIVER_OK);

  ErrorOr<DeviceContextRef> ctx =
      DeviceContext::getOrCreate(M::Driver::Device::gpuAPI, 0);
  ASSERT_FALSE(ctx.isError()) << ctx.getError();
  ErrorOr<size_t> minGran = (*ctx)->device().vmmGranularity();
  ASSERT_FALSE(minGran.isError()) << minGran.getError();
  const size_t page =
      DeviceContextInternal::memoryManager((*ctx)->device()).vmmPageSize();
  if (page <= *minGran)
    GTEST_SKIP() << "the arena page is no larger than the mapping granularity";
  EXPECT_EQ(gran, (page + *minGran - 1) / *minGran * *minGran);

  // A reservation rounds up to a whole arena page, and a commit smaller than
  // one is refused.
  BufferHandle reserved;
  ASSERT_EQ(
      M_DriverBufferCreateReserved(device.get(), *minGran, reserved.receive()),
      M_DRIVER_OK)
      << lastError();
  uint64_t value = 0;
  ASSERT_EQ(M_DriverBufferByteSize(reserved.get(), &value), M_DRIVER_OK);
  EXPECT_EQ(value, gran);
  EXPECT_EQ(M_DriverBufferCommit(reserved.get(), 0, *minGran),
            M_DRIVER_INVALID_ARGUMENT);
  ASSERT_EQ(M_DriverBufferCommit(reserved.get(), 0, gran), M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverBufferCommittedSize(reserved.get(), &value), M_DRIVER_OK);
  EXPECT_EQ(value, gran);
}

TEST(DriverCApi, CommitTakesBudgetUntilDecommitOrRelease) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK);
  uint64_t before = 0;
  if (M_DriverDeviceAllocatorHeadroom(device.get(), &before) ==
      M_DRIVER_NOT_SUPPORTED)
    GTEST_SKIP() << "the memory manager cannot hand memory back: "
                 << lastError();
  uint64_t gran = 0;
  ASSERT_EQ(M_DriverDeviceCommitGranularity(device.get(), &gran), M_DRIVER_OK);

  // More than the whole budget never fits, and the refusal changes nothing.
  // Other tests share the device's memory manager, so this must not leak
  // budget.
  uint64_t budget = 0;
  ASSERT_EQ(M_DriverDeviceAllocatorMemoryInfo(device.get(), &budget, nullptr),
            M_DRIVER_OK);
  {
    BufferHandle huge;
    ASSERT_EQ(M_DriverBufferCreateReserved(device.get(), budget + gran,
                                           huge.receive()),
              M_DRIVER_OK)
        << lastError();
    uint64_t size = 0;
    ASSERT_EQ(M_DriverBufferByteSize(huge.get(), &size), M_DRIVER_OK);
    EXPECT_EQ(M_DriverBufferCommit(huge.get(), 0, size),
              M_DRIVER_OUT_OF_MEMORY);
    uint64_t committed = 1;
    ASSERT_EQ(M_DriverBufferCommittedSize(huge.get(), &committed), M_DRIVER_OK);
    EXPECT_EQ(committed, 0u);
  }

  uint64_t during = 0;
  {
    BufferHandle reserved;
    ASSERT_EQ(M_DriverBufferCreateReserved(device.get(), 3 * gran,
                                           reserved.receive()),
              M_DRIVER_OK)
        << lastError();
    // Headroom is a lower bound: memory the context caches counts as held
    // until a commit returns it. The first commit returns it, so headroom
    // read after it moves only by what later calls take or give back.
    ASSERT_EQ(M_DriverBufferCommit(reserved.get(), 0, gran), M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverDeviceAllocatorHeadroom(device.get(), &before),
              M_DRIVER_OK);
    ASSERT_GT(before, 2 * gran);
    ASSERT_EQ(M_DriverBufferCommit(reserved.get(), gran, 2 * gran), M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverDeviceAllocatorHeadroom(device.get(), &during),
              M_DRIVER_OK);
    EXPECT_EQ(during + 2 * gran, before);

    // Decommitting gives its bytes back.
    ASSERT_EQ(M_DriverBufferDecommit(reserved.get(), gran, gran), M_DRIVER_OK)
        << lastError();
    uint64_t afterDecommit = 0;
    ASSERT_EQ(M_DriverDeviceAllocatorHeadroom(device.get(), &afterDecommit),
              M_DRIVER_OK);
    EXPECT_EQ(afterDecommit, during + gran);
  }
  // The buffer gave back the two pages it still held when it went.
  uint64_t after = 0;
  ASSERT_EQ(M_DriverDeviceAllocatorHeadroom(device.get(), &after), M_DRIVER_OK);
  EXPECT_EQ(after, during + 3 * gran);
}
#endif

#if MODULAR_HAL_DEVICE_CONTEXT
TEST(DriverCApi, AllocatorStatsAreNotSupportedInAHalBuild) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  uint64_t live = 0;
  size_t count = 0;
  EXPECT_EQ(M_DriverDeviceAllocatorStats(device.get(), &live, nullptr, nullptr,
                                         nullptr, nullptr),
            M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(
      M_DriverDeviceAllocatorRequestSizes(device.get(), nullptr, 0, &count),
      M_DRIVER_NOT_SUPPORTED);
  EXPECT_EQ(M_DriverDeviceResetAllocatorPeaks(device.get()),
            M_DRIVER_NOT_SUPPORTED);
}
#else
TEST(DriverCApi, CpuAllocatorStatsAreZero) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  // Every figure is written, even where there is no memory manager.
  uint64_t live = 1, peak = 1, maxRequest = 1, fallbacks = 1, fallbackBytes = 1;
  ASSERT_EQ(M_DriverDeviceAllocatorStats(device.get(), &live, &peak,
                                         &maxRequest, &fallbacks,
                                         &fallbackBytes),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(live, 0u);
  EXPECT_EQ(peak, 0u);
  EXPECT_EQ(maxRequest, 0u);
  EXPECT_EQ(fallbacks, 0u);
  EXPECT_EQ(fallbackBytes, 0u);
  size_t count = 1;
  ASSERT_EQ(
      M_DriverDeviceAllocatorRequestSizes(device.get(), nullptr, 0, &count),
      M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(count, 0u);
  EXPECT_EQ(M_DriverDeviceResetAllocatorPeaks(device.get()), M_DRIVER_OK)
      << lastError();
  // Every out-pointer may be null.
  EXPECT_EQ(M_DriverDeviceAllocatorStats(device.get(), nullptr, nullptr,
                                         nullptr, nullptr, nullptr),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(M_DriverDeviceAllocatorStats(nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverDeviceAllocatorRequestSizes(nullptr, nullptr, 0, nullptr),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverDeviceResetAllocatorPeaks(nullptr),
            M_DRIVER_INVALID_ARGUMENT);
}

TEST(DriverCApi, AcceleratorAllocatorStatsTrackAnAllocation) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  ErrorOr<DeviceContextRef> context =
      DeviceContext::getOrCreate(M::Driver::Device::gpuAPI, 0);
  ASSERT_FALSE(context.isError()) << context.getError();

  // The same numbers as the context's own statistics.
  ASSERT_EQ(M_DriverDeviceResetAllocatorPeaks(device.get()), M_DRIVER_OK)
      << lastError();
  // Small enough for any CI pool; some cap the memory manager near 200 MiB.
  constexpr uint64_t kBytes = 16ull << 20;
  uint64_t liveBefore = 0;
  ASSERT_EQ(M_DriverDeviceAllocatorStats(device.get(), &liveBefore, nullptr,
                                         nullptr, nullptr, nullptr),
            M_DRIVER_OK)
      << lastError();
  uint64_t live = 0, peak = 0, maxRequest = 0;
  {
    BufferHandle held;
    ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes,
                                     /*pinned_host=*/false, held.receive()),
              M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(M_DriverDeviceAllocatorStats(device.get(), &live, &peak,
                                           &maxRequest, nullptr, nullptr),
              M_DRIVER_OK)
        << lastError();
    // A disabled memory manager reports zeros even with a buffer held.
    if (live == 0)
      GTEST_SKIP() << "the memory manager is disabled";
    EXPECT_GE(live, liveBefore + kBytes);
    EXPECT_GE(peak, live);
    EXPECT_GE(maxRequest, kBytes);
    const DeviceContext::MemoryManagerStats stats =
        (*context)->getMemoryManagerStats();
    EXPECT_EQ(live, stats.liveBytes);
    EXPECT_EQ(peak, stats.peakLiveBytes);

    // The request sizes match the context's own list.
    size_t count = 0;
    ASSERT_EQ(
        M_DriverDeviceAllocatorRequestSizes(device.get(), nullptr, 0, &count),
        M_DRIVER_OK)
        << lastError();
    ASSERT_EQ(count, stats.requestSizes.size());
    std::vector<uint64_t> sizes(count);
    size_t written = 0;
    ASSERT_EQ(M_DriverDeviceAllocatorRequestSizes(device.get(), sizes.data(),
                                                  sizes.size(), &written),
              M_DRIVER_OK)
        << lastError();
    EXPECT_EQ(written, count);
    EXPECT_EQ(sizes, stats.requestSizes);
  }

  // A free keeps the peak; a reset restarts it from the live bytes.
  uint64_t peakAfterFree = 0;
  ASSERT_EQ(M_DriverDeviceAllocatorStats(device.get(), nullptr, &peakAfterFree,
                                         nullptr, nullptr, nullptr),
            M_DRIVER_OK)
      << lastError();
  EXPECT_GE(peakAfterFree, peak);
  ASSERT_EQ(M_DriverDeviceResetAllocatorPeaks(device.get()), M_DRIVER_OK)
      << lastError();
  uint64_t liveAfter = 0, peakAfter = 0, maxAfter = 1;
  ASSERT_EQ(M_DriverDeviceAllocatorStats(device.get(), &liveAfter, &peakAfter,
                                         &maxAfter, nullptr, nullptr),
            M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(peakAfter, liveAfter);
  EXPECT_EQ(maxAfter, 0u);
}
#endif // MODULAR_HAL_DEVICE_CONTEXT

//===----------------------------------------------------------------------===//
// Host functions
//===----------------------------------------------------------------------===//

namespace {

struct HostCopy {
  const void *from = nullptr;
  std::vector<uint8_t> into;
  std::atomic<int> calls{0};
};

void copyHostBytes(void *userData) {
  auto *copy = static_cast<HostCopy *>(userData);
  std::memcpy(copy->into.data(), copy->from, copy->into.size());
  copy->calls.fetch_add(1);
}

} // namespace

TEST(DriverCApi, HostFunctionValidatesItsArguments) {
  DeviceHandle device;
  ASSERT_TRUE(makeCpuDevice(device));
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();
  HostCopy copy;
  EXPECT_EQ(M_DriverStreamEnqueueHostFunction(nullptr, copyHostBytes, &copy),
            M_DRIVER_INVALID_ARGUMENT);
  EXPECT_EQ(M_DriverStreamEnqueueHostFunction(stream.get(), nullptr, &copy),
            M_DRIVER_INVALID_ARGUMENT);
  // The CPU device has no host functions, and a refused call never runs fn.
  EXPECT_EQ(
      M_DriverStreamEnqueueHostFunction(stream.get(), copyHostBytes, &copy),
      M_DRIVER_NOT_SUPPORTED);
  EXPECT_FALSE(lastError().empty());
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);
  EXPECT_EQ(copy.calls.load(), 0);
}

TEST(DriverCApi, HostFunctionRunsAfterPriorWork) {
  if (M_DriverAcceleratorCount() == 0)
    GTEST_SKIP() << "no accelerator on this host";
  DeviceHandle device;
  ASSERT_EQ(M_DriverAcceleratorDeviceCreate(0, device.receive()), M_DRIVER_OK)
      << lastError();
  StreamHandle stream;
  ASSERT_EQ(M_DriverStreamCreate(device.get(), stream.receive()), M_DRIVER_OK)
      << lastError();

  // Large, so a function that ran ahead of the copy would see it unfinished.
  constexpr uint64_t kBytes = 32ull << 20;
  std::vector<uint8_t> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    pattern[i] = static_cast<uint8_t>(i * 7 + 3);

  BufferHandle host;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/true,
                                   host.receive()),
            M_DRIVER_OK)
      << lastError();
  void *hostAddress = nullptr;
  ASSERT_EQ(M_DriverBufferPointer(host.get(), &hostAddress), M_DRIVER_OK);
  std::memcpy(hostAddress, pattern.data(), kBytes);
  BufferHandle filled;
  ASSERT_EQ(M_DriverBufferAllocate(device.get(), kBytes, /*pinned_host=*/false,
                                   filled.receive()),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamWaitForDevice(stream.get(), device.get()),
            M_DRIVER_OK);
  ASSERT_EQ(M_DriverCopyHostToBuffer(stream.get(), view(filled, 0, kBytes),
                                     hostAddress),
            M_DRIVER_OK)
      << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);
  std::memset(hostAddress, 0, kBytes);

  HostCopy copy;
  copy.from = hostAddress;
  copy.into.assign(kBytes, 0);
  ASSERT_EQ(M_DriverCopyBufferToHost(stream.get(), hostAddress,
                                     view(filled, 0, kBytes)),
            M_DRIVER_OK)
      << lastError();
  const M_DriverStatus status =
      M_DriverStreamEnqueueHostFunction(stream.get(), copyHostBytes, &copy);
  char api[32] = {};
  ASSERT_GT(M_DriverDeviceApi(device.get(), api, sizeof(api)), 1u);
  if (std::strcmp(api, "cuda") != 0 && std::strcmp(api, "hip") != 0) {
    EXPECT_EQ(status, M_DRIVER_NOT_SUPPORTED);
    ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK);
    EXPECT_EQ(copy.calls.load(), 0);
    GTEST_SKIP() << "host functions run on CUDA and HIP only";
  }
  ASSERT_EQ(status, M_DRIVER_OK) << lastError();
  ASSERT_EQ(M_DriverStreamSynchronize(stream.get()), M_DRIVER_OK)
      << lastError();
  EXPECT_EQ(copy.calls.load(), 1);
  EXPECT_EQ(copy.into, pattern) << "the function ran ahead of the copy";
}
