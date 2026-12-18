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
// Implementation of the driver C interface declared in
// MLRT/Driver/CAPI/DriverCAPI.h.
//
// This file is a translation layer and nothing else: it validates its
// arguments, forwards to `M::Driver::*`, and maps `ErrorOr` back to a status.
// All state lives in the driver, so a handle here is just a counted reference
// to a driver object -- which is what makes a caller's copies and events
// ordered against MAX's own work on the same device.
//
// Nothing here throws: the library is built without exceptions, so every
// failure is a status, and every argument is checked before it is used.
//
//===----------------------------------------------------------------------===//

#include "MLRT/Driver/CAPI/DriverCAPI.h"

#include "AsyncRT/Runtime/Globals/VirtualDeviceGlobals.h"
#include "MLRT/Driver/CAPI/ArchitectureVersion.h"
#include "MLRT/Driver/CAPI/DriverCAPIHandles.h"
#include "MLRT/Driver/DeviceContext/ChunkedStagingRegion.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "MLRT/lib/Driver/DeviceContext/DeviceContextInternal.h"
#include "MLRT/lib/Driver/MemoryManager/MemoryManager.h"
#include "Support/ErrorOr.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using llvm::StringRef;
using llvm::Twine;
using M::ErrorOr;
using M::Driver::Device;
using M::Driver::DeviceBuffer;
using M::Driver::DeviceBufferRef;
using M::Driver::DeviceContext;
using M::Driver::DeviceContextInternal;
using M::Driver::DeviceContextRef;
using M::Driver::DeviceEvent;
using M::Driver::DeviceEventRef;
using M::Driver::DeviceStreamRef;
using M::Driver::HostRegisterFlags;

/// The message of the most recent failure on this thread. Thread-local, so
/// concurrent callers cannot read each other's errors; cleared by the next
/// successful call.
///
/// The string is leaked on purpose: a namespace-scope `std::string` would
/// need a global destructor, which this library is built without
/// (-Wglobal-constructors), and thread teardown can outlive the driver.
std::string &lastErrorMessage() {
  static thread_local std::string *message = new std::string();
  return *message;
}

M_DriverStatus succeed() {
  lastErrorMessage().clear();
  return M_DRIVER_OK;
}

M_DriverStatus fail(M_DriverStatus status, const Twine &message) {
  lastErrorMessage() = message.str();
  return status;
}

/// Reports `what` plus the driver's own message for a failure.
M_DriverStatus fail(const char *what, const std::string &detail,
                    M_DriverStatus status = M_DRIVER_RUNTIME_ERROR) {
  std::string message(what);
  message += " failed: ";
  message += detail;
  return fail(status, message);
}

/// Reports `what` plus the message carried by a failed `ErrorOr`.
template <class T>
M_DriverStatus fail(const ErrorOr<T> &err, const char *what,
                    M_DriverStatus status = M_DRIVER_RUNTIME_ERROR) {
  return fail(what, err.getError(), status);
}

/// Copies `value` into the caller's buffer, NUL-terminated, and returns the
/// bytes needed including the NUL terminator. See `M_DriverLastErrorMessage`.
size_t copyOut(const std::string &value, char *buffer, size_t capacity) {
  const size_t needed = value.size() + 1;
  if (buffer != nullptr && capacity >= needed) {
    std::memcpy(buffer, value.data(), value.size());
    buffer[value.size()] = '\0';
  }
  return needed;
}

/// Copies a device string out, reporting a failure through the error message
/// and a 0 return (the convention for the `size_t`-returning queries).
size_t copyOutDeviceString(const char *what, const std::string &value,
                           char *buffer, size_t capacity) {
  if (value.empty()) {
    fail(what, "the device has no name", M_DRIVER_RUNTIME_ERROR);
    return 0;
  }
  lastErrorMessage().clear();
  return copyOut(value, buffer, capacity);
}

M_DriverStatus notSupportedForExternalStream(const char *what) {
  std::string message(what);
  message +=
      ": the stream was created from a native handle, so it can only order "
      "work; enqueue copies on a stream created by M_DriverStreamCreate or "
      "adopted with M_DriverStreamFromContextHandle";
  return fail(M_DRIVER_NOT_SUPPORTED, message);
}

/// Reports `what` when the driver rejected an operation.
M_DriverStatus reportIfError(const M::ErrorOrSuccess &err, const char *what) {
  if (err.isError())
    return fail(what, err.getError());
  return succeed();
}

} // namespace

//===----------------------------------------------------------------------===//
// Version
//===----------------------------------------------------------------------===//

uint32_t M_DriverCApiVersion(void) {
  return (static_cast<uint32_t>(M_DRIVER_CAPI_VERSION_MAJOR) << 24) |
         (static_cast<uint32_t>(M_DRIVER_CAPI_VERSION_MINOR) << 16) |
         static_cast<uint32_t>(M_DRIVER_CAPI_VERSION_PATCH);
}

//===----------------------------------------------------------------------===//
// Handles
//===----------------------------------------------------------------------===//
//
// The driver owns every object; these structs hold a counted reference so the
// object outlives the handle even if MAX tears its own state down first.

struct M_DriverDevice {
  /// The process-wide context for this (api, id) pair. Shared with MAX and
  /// with every other handle for the same device, so memory allocated through
  /// either is addressable through both.
  M::Driver::DeviceContextRef ctx;
};

struct M_DriverStream {
  /// The context that executes this stream's work. Its active queue is the
  /// stream.
  M::Driver::DeviceContextRef ctx;
  /// Set when the stream adopts a vendor-native handle; empty otherwise.
  M::Driver::DeviceStreamRef external;
  /// The process-wide context of the device the stream runs on, which is
  /// what a device handle made from this stream names.
  M::Driver::DeviceContextRef device;
};

struct M_DriverEvent {
  M::Driver::DeviceEventRef event;
};

struct M_DriverCompletionFlag {
  M::Driver::CompletionFlagRef flag;
  /// The context the flag was created on, so a wait from another backend's
  /// stream is refused rather than misread.
  M::Driver::DeviceContextRef ctx;
};

namespace {

/// A context of this interface's own, for calls that order nothing against
/// MAX, so their pending errors and queued unregisters never touch MAX's.
struct Service {
  DeviceContextRef ctx;
  /// Serializes every poll of `ctx`, so a drop on one thread cannot run the
  /// unregister another thread's synchronize is waiting on.
  std::mutex pollMutex;
  /// Keyed by both device and host address, since a copy may name either.
  /// TODO(DRIV-732): copies that take a mapping handle remove this lookup.
  std::mutex mappingsMutex;
  std::map<uintptr_t, M_DriverMapping *> mappings;
};

} // namespace

struct M_DriverMapping {
  M::Driver::DeviceBufferRef buffer;
  Service *service;
  void *hostAddress;
  /// Guarded by `Service::mappingsMutex` while the mapping is listed.
  std::vector<DeviceContextRef> streamsThatCopied;
};

struct M_DriverHostRegion {
  std::unique_ptr<M::Driver::ChunkedStagingRegion> region;
  std::vector<uintptr_t> chunks;
};

namespace {

/// The context a device handle names.
DeviceContext &contextOf(const M_DriverDevice &device) { return *device.ctx; }

/// Never freed, so a mapping that outlives its device handle keeps its lock.
ErrorOr<Service *> serviceFor(DeviceContext &shared, bool create = true) {
  static std::mutex mutex;
  static std::map<DeviceContext *, Service *> services;
  std::lock_guard<std::mutex> lock(mutex);
  auto found = services.find(&shared);
  if (found != services.end())
    return found->second;
  if (!create)
    return static_cast<Service *>(nullptr);
  ErrorOr<DeviceContextRef> created = shared.device().createContext();
  if (created.isError())
    return M::Error(created.getError());
  auto *service = new Service{created.takeValue(), {}, {}, {}};
  services.emplace(&shared, service);
  return service;
}

/// True when a stream adopts a vendor-native handle rather than a driver
/// context; such a stream supports ordering operations only.
bool isExternal(const M_DriverStream &stream) {
  return stream.external.getPointer() != nullptr;
}

/// True when both name the same device (same api and ordinal).
bool sameDevice(const Device &a, const Device &b) {
  return a.api() == b.api() && a.id() == b.id();
}

/// True when both objects belong to the same backend. Every backend casts the
/// objects it is handed to its own types without checking, so a mix is
/// refused here, where it can be a status, rather than misread there.
bool sameApi(const DeviceContext &a, const DeviceContext &b) {
  return a.device().api() == b.device().api();
}

bool sameApi(const DeviceContext &context, const DeviceEvent &event) {
  return context.device().api() == event.device().api();
}

bool sameApi(const DeviceEvent &a, const DeviceEvent &b) {
  return a.device().api() == b.device().api();
}

M_DriverStatus mixedBackends(const char *what) {
  std::string message(what);
  message += ": the handles belong to different backends";
  return fail(M_DRIVER_INVALID_ARGUMENT, message);
}

} // namespace

//===----------------------------------------------------------------------===//
// Status
//===----------------------------------------------------------------------===//

size_t M_DriverLastErrorMessage(char *buffer, size_t capacity) {
  if (lastErrorMessage().empty())
    return 0;
  return copyOut(lastErrorMessage(), buffer, capacity);
}

//===----------------------------------------------------------------------===//
// Devices
//===----------------------------------------------------------------------===//

int64_t M_DriverAcceleratorCount(void) {
  // A machine without a driver reports zero rather than failing: `Device::
  // numberOfDevices` resolves through the backend table and returns 0 when
  // nothing can serve the query.
  return Device::numberOfDevices(Device::gpuAPI);
}

M_DriverStatus M_DriverAcceleratorDeviceCreate(int64_t ordinal,
                                               M_DriverDevice **out) {
  if (out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "out is null");
  *out = nullptr;
  // Checked against the count first, because the driver reports an ordinal
  // it cannot create as a runtime error, which reads as transient to a caller
  // that retries those.
  const int64_t count = M_DriverAcceleratorCount();
  if (ordinal < 0 || ordinal >= count)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "ordinal is out of range: expected 0 <= ordinal < " +
                    std::to_string(count));
  ErrorOr<DeviceContextRef> ctx =
      DeviceContext::getOrCreate(Device::gpuAPI, static_cast<int>(ordinal));
  if (ctx.isError())
    return fail(ctx, "M_DriverAcceleratorDeviceCreate");
  *out = new M_DriverDevice{ctx.takeValue()};
  return succeed();
}

M_DriverStatus M_DriverCPUDeviceCreate(int64_t id, M_DriverDevice **out) {
  if (out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "out is null");
  *out = nullptr;
  // There is exactly one CPU device, which `CpuDevice::get` serves for id 0,
  // and -1 names it as the default; nothing else is a CPU device.
  if (id < -1 || id > 0)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "id is out of range: the CPU device accepts 0 or -1");
  ErrorOr<DeviceContextRef> ctx =
      DeviceContext::getOrCreate(Device::cpuAPI, /*id=*/0);
  if (ctx.isError())
    return fail(ctx, "M_DriverCPUDeviceCreate");
  *out = new M_DriverDevice{ctx.takeValue()};
  return succeed();
}

M_DriverStatus M_DriverDeviceDestroy(M_DriverDevice *device) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  delete device;
  return succeed();
}

M_DriverStatus M_DriverDeviceId(const M_DriverDevice *device, uint64_t *out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = static_cast<uint64_t>(contextOf(*device).device().id());
  return succeed();
}

size_t M_DriverDeviceApi(const M_DriverDevice *device, char *buffer,
                         size_t capacity) {
  if (device == nullptr) {
    fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
    return 0;
  }
  const std::string api = contextOf(*device).device().api().str();
  lastErrorMessage().clear();
  return copyOut(api, buffer, capacity);
}

size_t M_DriverDeviceArchitectureName(const M_DriverDevice *device,
                                      char *buffer, size_t capacity) {
  if (device == nullptr) {
    fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
    return 0;
  }
  ErrorOr<const char *> name = contextOf(*device).device().getArchName();
  if (name.isError()) {
    fail(name, "M_DriverDeviceArchitectureName");
    return 0;
  }
  return copyOutDeviceString("M_DriverDeviceArchitectureName", name.get(),
                             buffer, capacity);
}

M_DriverStatus M_DriverDeviceArchitectureVersion(const M_DriverDevice *device,
                                                 uint32_t *out_major,
                                                 uint32_t *out_minor,
                                                 uint32_t *out_stepping) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  const Device &d = contextOf(*device).device();
  if (d.api() == Device::cpuAPI)
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceArchitectureVersion: the CPU device has no "
                "architecture version");
  // Failing to read the name is a driver error. A name that does not parse is
  // a gap in this library, so it is NOT_SUPPORTED.
  ErrorOr<const char *> name = d.getArchName();
  if (name.isError())
    return fail(name, "M_DriverDeviceArchitectureVersion");
  ErrorOr<M::Driver::ArchitectureVersion> version =
      M::Driver::parseArchitectureVersion(d.api(), name.get());
  if (version.isError())
    return fail(version, "M_DriverDeviceArchitectureVersion",
                M_DRIVER_NOT_SUPPORTED);
  const M::Driver::ArchitectureVersion &v = version.get();
  if (out_major != nullptr)
    *out_major = v.major;
  if (out_minor != nullptr)
    *out_minor = v.minor;
  if (out_stepping != nullptr)
    *out_stepping = v.stepping;
  return succeed();
}

size_t M_DriverDeviceModelName(const M_DriverDevice *device, char *buffer,
                               size_t capacity) {
  if (device == nullptr) {
    fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
    return 0;
  }
  return copyOutDeviceString("M_DriverDeviceModelName",
                             contextOf(*device).device().name(), buffer,
                             capacity);
}

size_t M_DriverDevicePciBusId(const M_DriverDevice *device, char *buffer,
                              size_t capacity) {
  if (device == nullptr) {
    fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
    return 0;
  }
  ErrorOr<std::string> busId = contextOf(*device).device().getPciBusId();
  if (busId.isError()) {
    fail(busId, "M_DriverDevicePciBusId");
    return 0;
  }
  return copyOutDeviceString("M_DriverDevicePciBusId", busId.get(), buffer,
                             capacity);
}

M_DriverStatus M_DriverDeviceUuid(const M_DriverDevice *device,
                                  uint8_t out_uuid[16]) {
  if (device == nullptr || out_uuid == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out_uuid is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  return fail(M_DRIVER_NOT_SUPPORTED,
              "M_DriverDeviceUuid is not available in a HAL device context "
              "build");
#else
  ErrorOr<std::optional<std::array<uint8_t, 16>>> uuid =
      contextOf(*device).device().getUuid();
  if (uuid.isError())
    return fail(uuid, "M_DriverDeviceUuid");
  // An empty answer is the backend lacking a UUID rather than a driver fault,
  // so the caller learns to key the device another way.
  if (!uuid.get().has_value())
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceUuid: this device has no UUID to report");
  std::memcpy(out_uuid, uuid.get()->data(), uuid.get()->size());
  return succeed();
#endif
}

M_DriverStatus M_DriverDeviceEnablePeerAccess(const M_DriverDevice *device,
                                              const M_DriverDevice *peer) {
  if (device == nullptr || peer == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or peer is null");
  if (!sameApi(contextOf(*device), contextOf(*peer)))
    return mixedBackends("M_DriverDeviceEnablePeerAccess");
  return reportIfError(
      contextOf(*device).device().enablePeerAccess(contextOf(*peer).device()),
      "M_DriverDeviceEnablePeerAccess");
}

M_DriverStatus M_DriverDeviceCanAccess(const M_DriverDevice *device,
                                       const M_DriverDevice *peer, bool *out) {
  if (device == nullptr || peer == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device, peer or out is null");
  if (!sameApi(contextOf(*device), contextOf(*peer)))
    return mixedBackends("M_DriverDeviceCanAccess");
  ErrorOr<bool> canAccess =
      contextOf(*device).device().canAccess(contextOf(*peer).device());
  if (canAccess.isError())
    return fail(canAccess, "M_DriverDeviceCanAccess");
  *out = canAccess.get();
  return succeed();
}

M_DriverStatus M_DriverDeviceSynchronize(const M_DriverDevice *device) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  M_DriverStatus status = reportIfError(contextOf(*device).synchronize(),
                                        "M_DriverDeviceSynchronize");
  if (status != M_DRIVER_OK)
    return status;
  // Flushes the unregisters `M_DriverMappingDestroy` queued, as the header
  // promises.
  ErrorOr<Service *> service = serviceFor(contextOf(*device), /*create=*/false);
  if (service.isError() || *service == nullptr)
    return status;
  std::lock_guard<std::mutex> lock((*service)->pollMutex);
  return reportIfError((*service)->ctx->synchronize(),
                       "M_DriverDeviceSynchronize");
}

M_DriverStatus M_DriverDeviceMemoryInfo(const M_DriverDevice *device,
                                        uint64_t *out_total,
                                        uint64_t *out_free) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  ErrorOr<Device::MemInfo> info = contextOf(*device).device().getMemoryInfo();
  if (info.isError())
    return fail(info, "M_DriverDeviceMemoryInfo");
  if (out_total != nullptr)
    *out_total = static_cast<uint64_t>(info.get().total);
  if (out_free != nullptr) {
    // A driver that cannot measure free memory leaves it unset.
    const std::optional<size_t> free = info.get().free;
    *out_free = free.has_value() ? static_cast<uint64_t>(*free)
                                 : M_DRIVER_MEMORY_UNKNOWN;
  }
  return succeed();
}

M_DriverStatus M_DriverDeviceAllocatorMemoryInfo(const M_DriverDevice *device,
                                                 uint64_t *out_budget,
                                                 uint64_t *out_allocatable) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  // The context's query, not the device's, because it is the one that answers
  // from the memory manager when the device has one.
  ErrorOr<Device::MemInfo> info = contextOf(*device).getMemoryInfo();
  if (info.isError())
    return fail(info, "M_DriverDeviceAllocatorMemoryInfo");
  if (out_budget != nullptr)
    *out_budget = static_cast<uint64_t>(info.get().total);
  if (out_allocatable != nullptr) {
    const std::optional<size_t> free = info.get().free;
    *out_allocatable = free.has_value() ? static_cast<uint64_t>(*free)
                                        : M_DRIVER_MEMORY_UNKNOWN;
  }
  return succeed();
}

M_DriverStatus
M_DriverDeviceAllocatorStats(const M_DriverDevice *device, uint64_t *out_live,
                             uint64_t *out_peak, uint64_t *out_max_request,
                             uint64_t *out_driver_fallbacks,
                             uint64_t *out_driver_fallback_bytes) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  // The HAL shim has no memory manager statistics.
  (void)out_live;
  (void)out_peak;
  (void)out_max_request;
  (void)out_driver_fallbacks;
  (void)out_driver_fallback_bytes;
  return fail(M_DRIVER_NOT_SUPPORTED,
              "M_DriverDeviceAllocatorStats is not available in a HAL device "
              "context build");
#else
  const DeviceContext::MemoryManagerStats stats =
      contextOf(*device).getMemoryManagerStats();
  if (out_live != nullptr)
    *out_live = stats.liveBytes;
  if (out_peak != nullptr)
    *out_peak = stats.peakLiveBytes;
  if (out_max_request != nullptr)
    *out_max_request = stats.maxRequestBytes;
  if (out_driver_fallbacks != nullptr)
    *out_driver_fallbacks = stats.driverFallbacks;
  if (out_driver_fallback_bytes != nullptr)
    *out_driver_fallback_bytes = stats.driverFallbackBytes;
  return succeed();
#endif
}

M_DriverStatus M_DriverDeviceAllocatorRequestSizes(const M_DriverDevice *device,
                                                   uint64_t *sizes,
                                                   size_t capacity,
                                                   size_t *out_count) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  // The HAL shim has no memory manager statistics.
  (void)sizes;
  (void)capacity;
  (void)out_count;
  return fail(M_DRIVER_NOT_SUPPORTED,
              "M_DriverDeviceAllocatorRequestSizes is not available in a HAL "
              "device context build");
#else
  const DeviceContext::MemoryManagerStats stats =
      contextOf(*device).getMemoryManagerStats();
  if (sizes != nullptr) {
    const size_t n = std::min(capacity, stats.requestSizes.size());
    std::copy_n(stats.requestSizes.begin(), n, sizes);
  }
  if (out_count != nullptr)
    *out_count = stats.requestSizes.size();
  return succeed();
#endif
}

M_DriverStatus M_DriverDeviceResetAllocatorPeaks(const M_DriverDevice *device) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  // The HAL shim has no memory manager statistics.
  return fail(M_DRIVER_NOT_SUPPORTED,
              "M_DriverDeviceResetAllocatorPeaks is not available in a HAL "
              "device context build");
#else
  contextOf(*device).resetMemoryManagerPeaks();
  return succeed();
#endif
}

M_DriverStatus
M_DriverDeviceMaxSingleAllocationSize(const M_DriverDevice *device,
                                      uint64_t *out_max) {
  if (device == nullptr || out_max == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out_max is null");
  ErrorOr<size_t> max = contextOf(*device).device().maxSingleAllocationSize();
  if (max.isError())
    return fail(max, "M_DriverDeviceMaxSingleAllocationSize");
  *out_max = static_cast<uint64_t>(*max);
  return succeed();
}

M_DriverStatus M_DriverDeviceGetAttribute(const M_DriverDevice *device,
                                          M_DriverDeviceAttribute attribute,
                                          int64_t *out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  // The CPU device answers every attribute with 0 rather than refusing it.
  if (contextOf(*device).device().api() == Device::cpuAPI)
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceGetAttribute: the CPU device reports no "
                "device attributes");
  // A caller built against a newer header can pass a value this library does
  // not know, so the mapping refuses anything it does not name.
  if (attribute != M_DRIVER_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceGetAttribute: unknown attribute " +
                    std::to_string(static_cast<int>(attribute)));
  ErrorOr<int> value = contextOf(*device).device().getAttribute(
      Device::Attribute::MULTIPROCESSOR_COUNT);
  if (value.isError())
    return fail(value, "M_DriverDeviceGetAttribute");
  *out = static_cast<int64_t>(value.get());
  return succeed();
}

M_DriverStatus M_DriverEnableAllPeerAccess(void) {
  return reportIfError(Device::enableAllPeerAccess(),
                       "M_DriverEnableAllPeerAccess");
}

M_DriverStatus M_DriverAllPeerAccessEnabled(bool *out) {
  if (out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "out is null");
  ErrorOr<bool> enabled = Device::allPeerAccessEnabled();
  if (enabled.isError())
    return fail(enabled, "M_DriverAllPeerAccessEnabled");
  *out = enabled.get();
  return succeed();
}

M_DriverStatus M_DriverDeviceContextHandle(const M_DriverDevice *device,
                                           void **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  // The boxed Mojo context, the handle graph ops and Python's
  // `_device_context_ptr` pass to Mojo. A virtual device has none.
  DeviceContext &ctx = contextOf(*device);
  if (ctx.device().isVirtual())
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceContextHandle: a virtual device has no context "
                "to hand out");
  *out = ctx.mojoHandle();
#else
  *out = device->ctx.getPointer();
#endif
  return succeed();
}

M_DriverStatus M_DriverDeviceBindToCurrentThread(const M_DriverDevice *device) {
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  return reportIfError(contextOf(*device).bindToCurrentThread(),
                       "M_DriverDeviceBindToCurrentThread");
}

void M_DriverUnbindFromCurrentThread(void) {
  DeviceContext::unbindFromCurrentThread();
}

//===----------------------------------------------------------------------===//
// Streams
//===----------------------------------------------------------------------===//

static M_DriverStatus createStreamImpl(const char *call,
                                       const M_DriverDevice *device,
                                       M_DriverStreamPriority priority,
                                       M_DriverStream **out) {
  if (out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "out is null");
  // Cleared before any other check, so a refused call never leaves a stale
  // value a caller could mistake for a stream.
  *out = nullptr;
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  // A caller built against a newer header can pass a value this library does
  // not know, so the mapping refuses anything the enum does not name.
  if (priority != M_DRIVER_STREAM_PRIORITY_DEFAULT &&
      priority != M_DRIVER_STREAM_PRIORITY_HIGH &&
      priority != M_DRIVER_STREAM_PRIORITY_LOW)
    return fail(M_DRIVER_NOT_SUPPORTED,
                std::string(call) + ": unknown stream priority " +
                    std::to_string(static_cast<int>(priority)));
  // A fresh context, on the device's shared memory: copies through it are
  // its own queue's, but they land in the same allocator MAX uses.
  ErrorOr<DeviceContextRef> ctx = contextOf(*device).device().createContext();
  if (ctx.isError())
    return fail(ctx, call);
  DeviceContextRef streamCtx = ctx.takeValue();
  const Device::API api = streamCtx->device().api();
  if (api == Device::cudaAPI || api == Device::hipAPI) {
    int rawPriority = 0;
    if (priority != M_DRIVER_STREAM_PRIORITY_DEFAULT) {
      int least = 0;
      int greatest = 0;
      M::ErrorOrSuccess range =
          streamCtx->streamPriorityRange(&least, &greatest);
      if (range.isError())
        return fail(range, call);
      rawPriority =
          priority == M_DRIVER_STREAM_PRIORITY_HIGH ? greatest : least;
    }
    // A legacy CUDA/HIP context's base stream is blocking, so every stream
    // comes from the pool. The HAL base queue is already non-blocking at
    // priority 0, and a device without priorities (a virtual device, or a
    // plugin without the queue_priority group) reports the range (0, 0), so
    // only a nonzero priority needs a pooled stream. The context is private
    // to this call, so the pool index cannot race.
    if (!MODULAR_HAL_DEVICE_CONTEXT || rawPriority != 0) {
      ErrorOr<DeviceStreamRef> pooled = streamCtx->createStream(rawPriority);
      if (pooled.isError())
        return fail(pooled, call);
      ErrorOr<DeviceContextRef> view =
          streamCtx->selectStream(streamCtx->numStreams() - 1);
      if (view.isError())
        return fail(view, call);
      streamCtx = view.takeValue();
    }
  }
  *out = new M_DriverStream{std::move(streamCtx), DeviceStreamRef(),
                            DeviceContextRef::copy(device->ctx.getPointer())};
  return succeed();
}

M_DriverStatus M_DriverStreamCreate(const M_DriverDevice *device,
                                    M_DriverStream **out) {
  return createStreamImpl("M_DriverStreamCreate", device,
                          M_DRIVER_STREAM_PRIORITY_DEFAULT, out);
}

M_DriverStatus M_DriverStreamCreateWithPriority(const M_DriverDevice *device,
                                                M_DriverStreamPriority priority,
                                                M_DriverStream **out) {
  return createStreamImpl("M_DriverStreamCreateWithPriority", device, priority,
                          out);
}

M_DriverStatus M_DriverDeviceStream(const M_DriverDevice *device,
                                    M_DriverStream **out) {
  if (out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "out is null");
  *out = nullptr;
  if (device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device is null");
  // MAX builds its CPU contexts with DeviceContext::create, never the shared
  // map this handle came from, so a CPU stream here would not be MAX's queue.
  if (contextOf(*device).device().api() == Device::cpuAPI)
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceStream: MAX does not run CPU work on the "
                "device's shared context");
  // The device's process-wide context is the one MAX enqueues on, so a stream
  // over it is MAX's queue. Unlike adopting the context by its handle, which
  // the HAL build cannot do, this works on both builds.
  *out = new M_DriverStream{DeviceContextRef::copy(device->ctx.getPointer()),
                            DeviceStreamRef(),
                            DeviceContextRef::copy(device->ctx.getPointer())};
  return succeed();
}

M_DriverStatus M_DriverStreamFromContextHandle(void *context_handle,
                                               M_DriverStream **out) {
  if (out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "out is null");
  *out = nullptr;
  if (context_handle == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "context_handle is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  return fail(M_DRIVER_NOT_SUPPORTED,
              "M_DriverStreamFromContextHandle is not available in a "
              "HAL device context build");
#else
  auto *ctx = static_cast<DeviceContext *>(context_handle);
  // The adopted context may be a stream's private one, so the device handle a
  // caller later asks this stream for comes from the process-wide context of
  // its device, the one every other device handle names.
  ErrorOr<DeviceContextRef> shared =
      DeviceContext::getOrCreate(ctx->device().api(), ctx->device().id());
  if (shared.isError())
    return fail(shared, "M_DriverStreamFromContextHandle");
  *out = new M_DriverStream{DeviceContextRef::copy(ctx), DeviceStreamRef(),
                            shared.takeValue()};
  return succeed();
#endif
}

M_DriverStatus M_DriverStreamFromNativeHandle(const M_DriverDevice *device,
                                              void *native_handle,
                                              M_DriverStream **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
  if (native_handle == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "native_handle is null");
  ErrorOr<DeviceContextRef> ctx = contextOf(*device).device().createContext();
  if (ctx.isError())
    return fail(ctx, "M_DriverStreamFromNativeHandle");
  DeviceContextRef context = ctx.takeValue();
  ErrorOr<DeviceStreamRef> stream =
      context->createExternalStream(native_handle);
  if (stream.isError())
    return fail(stream, "M_DriverStreamFromNativeHandle");
  *out = new M_DriverStream{std::move(context), stream.takeValue(),
                            DeviceContextRef::copy(device->ctx.getPointer())};
  return succeed();
}

M_DriverStatus M_DriverStreamDestroy(M_DriverStream *stream) {
  if (stream == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream is null");
  delete stream;
  return succeed();
}

M_DriverStatus M_DriverStreamNativeHandle(const M_DriverStream *stream,
                                          void **out) {
  if (stream == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or out is null");
  *out = nullptr;
  if (isExternal(*stream)) {
    *out = stream->external->ptr();
    return succeed();
  }
  ErrorOr<DeviceStreamRef> active = stream->ctx->stream();
  if (active.isError())
    return fail(active, "M_DriverStreamNativeHandle");
  *out = active.get()->ptr();
  return succeed();
}

M_DriverStatus M_DriverStreamDeviceContextHandle(const M_DriverStream *stream,
                                                 void **out) {
  if (stream == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or out is null");
  // The context created beside a native queue is not ordered against that
  // queue, so adopting it would give a stream whose copies run out of order.
  if (isExternal(*stream))
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverStreamDeviceContextHandle: the stream was created "
                "from a native handle, and the context beside that queue is "
                "not ordered against it");
  M_DriverDevice device{DeviceContextRef::copy(stream->ctx.getPointer())};
  return M_DriverDeviceContextHandle(&device, out);
}

M_DriverStatus M_DriverStreamDevice(const M_DriverStream *stream,
                                    M_DriverDevice **out) {
  if (stream == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or out is null");
  *out =
      new M_DriverDevice{DeviceContextRef::copy(stream->device.getPointer())};
  return succeed();
}

M_DriverStatus M_DriverStreamSynchronize(const M_DriverStream *stream) {
  if (stream == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream is null");
  if (isExternal(*stream))
    return reportIfError(stream->external->synchronize(),
                         "M_DriverStreamSynchronize");
  return reportIfError(stream->ctx->synchronize(), "M_DriverStreamSynchronize");
}

M_DriverStatus M_DriverStreamIsCapturing(const M_DriverStream *stream,
                                         bool *out) {
  if (stream == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or out is null");
  *out = false;
  // The context beside a native queue runs its own stream, not the adopted
  // one, so it cannot say whether that queue is capturing.
  if (isExternal(*stream))
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverStreamIsCapturing: the stream was created from a "
                "native handle, and no context of ours runs that queue");
  *out = stream->ctx->isGraphCapturing();
  return succeed();
}

/// Waits on `event` at `stream`, whichever kind of queue `stream` is.
M_DriverStatus waitOnEvent(const M_DriverStream &stream,
                           const DeviceEventRef &event, const char *what) {
  if (isExternal(stream))
    return reportIfError(stream.external->enqueueWaitForEvent(*event), what);
  // `enqueueWaitFor` predates const correctness and takes a mutable event; the
  // wait itself does not modify it.
  return reportIfError(
      stream.ctx->enqueueWaitFor(const_cast<DeviceEvent &>(*event)), what);
}

/// Orders `stream` after everything enqueued on `context`'s queue.
///
/// A vendor-native queue is not one of our contexts, so there is no context of
/// ours to wait *for*: the source has to record an event on itself and the
/// destination wait on that. This is the same shape the driver uses internally
/// for `enqueueWaitFor(DeviceContext&)`.
M_DriverStatus orderAfterContext(M_DriverStream &stream, DeviceContext &context,
                                 const char *what) {
  ErrorOr<DeviceEventRef> recorded = context.enqueueEvent();
  if (recorded.isError())
    return fail(recorded, what);
  DeviceEventRef event = recorded.takeValue();
  return waitOnEvent(stream, event, what);
}

/// Orders `stream` after everything enqueued on `other`, or after `other`'s own
/// queue when it has one that is not a context of ours.
///
/// A self-wait reaches the driver's own no-op
/// (`CpuDeviceContext::enqueueWaitFor` and its Metal counterpart return
/// immediately for their own context), so nothing here has to special-case it.
M_DriverStatus orderAfterStream(M_DriverStream &stream, M_DriverStream &other,
                                const char *what) {
  if (!isExternal(stream) && !isExternal(other))
    return reportIfError(stream.ctx->enqueueWaitFor(*other.ctx), what);
  if (isExternal(other)) {
    // The source is the vendor-native queue: record there, not on the context
    // this interface created alongside it.
    ErrorOr<DeviceEventRef> recorded = other.external->enqueueEvent();
    if (recorded.isError())
      return fail(recorded, what);
    DeviceEventRef event = recorded.takeValue();
    return waitOnEvent(stream, event, what);
  }
  return orderAfterContext(stream, *other.ctx, what);
}

M_DriverStatus M_DriverStreamWaitFor(const M_DriverStream *stream,
                                     const M_DriverStream *other) {
  if (stream == nullptr || other == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or other is null");
  if (!sameApi(*stream->ctx, *other->ctx))
    return mixedBackends("M_DriverStreamWaitFor");
  return orderAfterStream(*const_cast<M_DriverStream *>(stream),
                          *const_cast<M_DriverStream *>(other),
                          "M_DriverStreamWaitFor");
}

M_DriverStatus M_DriverStreamWaitForDevice(const M_DriverStream *stream,
                                           const M_DriverDevice *device) {
  if (stream == nullptr || device == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or device is null");
  if (!sameApi(*stream->ctx, contextOf(*device)))
    return mixedBackends("M_DriverStreamWaitForDevice");
  return orderAfterContext(*const_cast<M_DriverStream *>(stream),
                           contextOf(*device), "M_DriverStreamWaitForDevice");
}

M_DriverStatus M_DriverStreamWaitForEvent(const M_DriverStream *stream,
                                          const M_DriverEvent *event) {
  if (stream == nullptr || event == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or event is null");
  if (!event->event.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "event is empty");
  if (!sameApi(*stream->ctx, *event->event))
    return mixedBackends("M_DriverStreamWaitForEvent");
  // `enqueueWaitFor` predates const correctness and takes a mutable event;
  // the wait itself does not modify it.
  DeviceEvent &target = const_cast<DeviceEvent &>(*event->event);
  if (isExternal(*stream))
    return reportIfError(stream->external->enqueueWaitForEvent(target),
                         "M_DriverStreamWaitForEvent");
  return reportIfError(stream->ctx->enqueueWaitFor(target),
                       "M_DriverStreamWaitForEvent");
}

M_DriverStatus M_DriverStreamRecordEvent(const M_DriverStream *stream,
                                         const M_DriverEvent *event) {
  if (stream == nullptr || event == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or event is null");
  if (!event->event.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "event is empty");
  if (!sameApi(*stream->ctx, *event->event))
    return mixedBackends("M_DriverStreamRecordEvent");
  const DeviceEvent &target = *event->event;
  if (isExternal(*stream)) {
#if MODULAR_HAL_DEVICE_CONTEXT
    // A HAL stream adopted from a native handle cannot record an event of its
    // own, so ordering against it goes through the context instead.
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverStreamRecordEvent on a native handle stream is not "
                "available in a HAL device context build");
#else
    return reportIfError(stream->external->eventRecord(target),
                         "M_DriverStreamRecordEvent");
#endif
  }
  return reportIfError(stream->ctx->enqueueEvent(target),
                       "M_DriverStreamRecordEvent");
}

M_DriverStatus M_DriverStreamRecordNewEvent(const M_DriverStream *stream,
                                            M_DriverEvent **out) {
  if (stream == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or out is null");
  *out = nullptr;
  // A native queue records on itself, as `M_DriverStreamRecordEvent` and the
  // waits do, rather than on the context created beside it.
  ErrorOr<DeviceEventRef> event = isExternal(*stream)
                                      ? stream->external->enqueueEvent()
                                      : stream->ctx->enqueueEvent();
  if (event.isError())
    return fail(event, "M_DriverStreamRecordNewEvent");
  *out = new M_DriverEvent{event.takeValue()};
  return succeed();
}

M_DriverStatus M_DriverStreamEnqueueHostFunction(const M_DriverStream *stream,
                                                 void (*fn)(void *),
                                                 void *user_data) {
  if (stream == nullptr || fn == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or fn is null");
  // Checked here rather than left to the backend, because the CPU and Metal
  // backends refuse with a runtime error the caller could not tell from a
  // driver fault.
  const Device::API api = stream->ctx->device().api();
  if (api != Device::cudaAPI && api != Device::hipAPI)
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverStreamEnqueueHostFunction: host functions run on "
                "CUDA and HIP streams only");
  if (isExternal(*stream))
    return reportIfError(stream->external->enqueueHostFunc(fn, user_data),
                         "M_DriverStreamEnqueueHostFunction");
  ErrorOr<DeviceStreamRef> active = stream->ctx->stream();
  if (active.isError())
    return fail(active, "M_DriverStreamEnqueueHostFunction");
  return reportIfError(active.get()->enqueueHostFunc(fn, user_data),
                       "M_DriverStreamEnqueueHostFunction");
}

//===----------------------------------------------------------------------===//
// Events
//===----------------------------------------------------------------------===//

M_DriverStatus M_DriverEventCreate(const M_DriverDevice *device,
                                   bool enable_timing, M_DriverEvent **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
  // Created on the context this interface owns, so that the pending error
  // check creation runs cannot take an error MAX recorded on the shared one.
  // The event records and waits on any stream of the device all the same.
  ErrorOr<Service *> service = serviceFor(contextOf(*device));
  if (service.isError())
    return fail(service, "M_DriverEventCreate");
  std::lock_guard<std::mutex> lock((*service)->pollMutex);
  ErrorOr<DeviceEventRef> event = (*service)->ctx->eventCreate(enable_timing);
  if (event.isError())
    return fail(event, "M_DriverEventCreate");
  *out = new M_DriverEvent{event.takeValue()};
  return succeed();
}

M_DriverStatus M_DriverEventDestroy(M_DriverEvent *event) {
  if (event == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "event is null");
  delete event;
  return succeed();
}

M_DriverStatus M_DriverEventSynchronize(const M_DriverEvent *event) {
  if (event == nullptr || !event->event.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "event is null or empty");
  return reportIfError(event->event->synchronize(), "M_DriverEventSynchronize");
}

M_DriverStatus M_DriverEventIsReady(const M_DriverEvent *event, bool *out) {
  if (event == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "event or out is null");
  ErrorOr<bool> ready = event->event->isReady();
  if (ready.isError())
    return fail(ready, "M_DriverEventIsReady");
  *out = ready.get();
  return succeed();
}

M_DriverStatus M_DriverEventElapsedTimeMs(const M_DriverEvent *start,
                                          const M_DriverEvent *end,
                                          double *out_ms) {
  if (start == nullptr || end == nullptr || out_ms == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "start, end or out_ms is null");
  if (!start->event.getPointer() || !end->event.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "start or end is empty");
  if (!sameApi(*start->event, *end->event))
    return mixedBackends("M_DriverEventElapsedTimeMs");
  ErrorOr<float> elapsed = start->event->elapsedTime(*end->event);
  if (elapsed.isError())
    return fail(elapsed, "M_DriverEventElapsedTimeMs");
  *out_ms = static_cast<double>(elapsed.get());
  return succeed();
}

//===----------------------------------------------------------------------===//
// Completion flags
//===----------------------------------------------------------------------===//

M_DriverStatus M_DriverCompletionFlagCreate(const M_DriverDevice *device,
                                            M_DriverCompletionFlag **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
#if MODULAR_HAL_DEVICE_CONTEXT
  if (!contextOf(*device).supportsCompletionFlags())
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverCompletionFlagCreate: this device's HAL plugin has "
                "no completion flags");
#endif
  ErrorOr<M::Driver::CompletionFlagRef> flag =
      contextOf(*device).allocateCompletionFlag();
  if (flag.isError())
    return fail(flag, "M_DriverCompletionFlagCreate");
  *out = new M_DriverCompletionFlag{flag.takeValue(), device->ctx};
  return succeed();
}

M_DriverStatus M_DriverCompletionFlagDestroy(M_DriverCompletionFlag *flag) {
  if (flag == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "flag is null");
  delete flag;
  return succeed();
}

M_DriverStatus M_DriverCompletionFlagSignal(M_DriverCompletionFlag *flag,
                                            uint64_t value) {
  if (flag == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "flag is null");
  // HAL Metal aborts on a lower value, and this entry point can report it.
  if (value < flag->flag->load())
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverCompletionFlagSignal: value is lower than the flag's "
                "current value");
  flag->flag->signal(value);
  return succeed();
}

// Callers reset from host-function callbacks, so nothing is added around the
// driver's reset: no context binding, no lock, no pending-error check.
M_DriverStatus M_DriverCompletionFlagReset(M_DriverCompletionFlag *flag) {
  if (flag == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "flag is null");
  flag->flag->reset();
  // Legacy Metal returns from a failed reset with the old value in place and
  // only records a pending context error. A plain load is cheap on every
  // backend and safe in a callback.
  if (flag->flag->load() != 0)
    return fail(M_DRIVER_RUNTIME_ERROR,
                "M_DriverCompletionFlagReset: the flag was not reset");
  return succeed();
}

M_DriverStatus M_DriverStreamWaitFlag(const M_DriverStream *stream,
                                      const M_DriverCompletionFlag *flag,
                                      uint64_t value) {
  if (stream == nullptr || flag == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream or flag is null");
  if (!sameApi(*stream->ctx, *flag->ctx))
    return mixedBackends("M_DriverStreamWaitFlag");
#if MODULAR_HAL_DEVICE_CONTEXT
  if (!stream->ctx->supportsCompletionFlags())
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverStreamWaitFlag: this stream's HAL plugin has no "
                "completion flags");
#endif
  if (isExternal(*stream))
    return reportIfError(
        stream->external->enqueueWaitOnFlag(*flag->flag, value),
        "M_DriverStreamWaitFlag");
  ErrorOr<DeviceStreamRef> queue = stream->ctx->stream();
  if (queue.isError())
    return fail(queue, "M_DriverStreamWaitFlag");
  return reportIfError((*queue)->enqueueWaitOnFlag(*flag->flag, value),
                       "M_DriverStreamWaitFlag");
}

M_DriverStatus
M_DriverCompletionFlagGraphHandle(const M_DriverCompletionFlag *flag,
                                  uint64_t *out) {
  if (out != nullptr)
    *out = 0;
  if (flag == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "flag or out is null");
  *out = reinterpret_cast<uint64_t>(flag->flag.getPointer());
  return succeed();
}

//===----------------------------------------------------------------------===//
// Buffers, host memory registration, and copies
//===----------------------------------------------------------------------===//

M_DriverStatus M_DriverBufferAllocate(const M_DriverDevice *device,
                                      uint64_t byte_size, bool pinned_host,
                                      M_DriverBuffer **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
  if (byte_size == 0)
    return fail(M_DRIVER_INVALID_ARGUMENT, "byte_size is 0");
  ErrorOr<DeviceBufferRef> buffer =
      pinned_host ? contextOf(*device).createHostBuffer(byte_size)
                  : contextOf(*device).enqueueCreateBuffer(byte_size);
  if (buffer.isError())
    return fail(buffer, "M_DriverBufferAllocate", M_DRIVER_OUT_OF_MEMORY);
  *out = new M_DriverBuffer{buffer.takeValue()};
  return succeed();
}

M_DriverStatus M_DriverBufferFromPointer(const M_DriverDevice *device,
                                         void *pointer, uint64_t byte_size,
                                         bool is_host, M_DriverBuffer **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
  if (pointer == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "pointer is null");
  if (byte_size == 0)
    return fail(M_DRIVER_INVALID_ARGUMENT, "byte_size is 0");
  // `owning = false`: the memory belongs to the caller, and this handle must
  // never free it. It only orders the caller's own release against in-flight
  // copies.
  DeviceBufferRef buffer =
      is_host ? contextOf(*device).createHostBufferOwning(pointer, byte_size,
                                                          /*owning=*/false)
              : contextOf(*device).createBufferOwning(pointer, byte_size,
                                                      /*owning=*/false);
  *out = new M_DriverBuffer{std::move(buffer)};
  return succeed();
}

M_DriverStatus M_DriverBufferDestroy(M_DriverBuffer *buffer) {
  if (buffer == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer is null");
  delete buffer;
  return succeed();
}

M_DriverStatus M_DriverBufferPointer(const M_DriverBuffer *buffer, void **out) {
  if (buffer == nullptr || out == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer or out is null");
  *out = buffer->buffer->ptr();
  return succeed();
}

M_DriverStatus M_DriverBufferByteSize(const M_DriverBuffer *buffer,
                                      uint64_t *out) {
  if (buffer == nullptr || out == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer or out is null");
  *out = static_cast<uint64_t>(buffer->buffer->byteSize());
  return succeed();
}

M_DriverStatus M_DriverBufferIsHost(const M_DriverBuffer *buffer, bool *out) {
  if (buffer == nullptr || out == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer or out is null");
  *out = buffer->buffer->isHost();
  return succeed();
}

M_DriverStatus M_DriverBufferBytesToAllocationEnd(const M_DriverBuffer *buffer,
                                                  uint64_t offset,
                                                  uint64_t *out_bytes) {
  if (buffer == nullptr || out_bytes == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer or out_bytes is null");
  DeviceBuffer &memory = *buffer->buffer;
  if (offset >= memory.byteSize())
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverBufferBytesToAllocationEnd: offset is not inside the "
                "buffer");
  // Both builds refuse host memory before asking, so neither reaches the
  // vendor.
  if (memory.isHost())
    return fail(
        M_DRIVER_INVALID_ARGUMENT,
        "M_DriverBufferBytesToAllocationEnd: the buffer is host memory");
#if MODULAR_HAL_DEVICE_CONTEXT
  ErrorOr<std::optional<size_t>> bytes =
      memory.context().bytesToAllocationEnd(memory, offset);
  if (bytes.isError())
    return fail(bytes, "M_DriverBufferBytesToAllocationEnd");
  if (!bytes.get().has_value())
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverBufferBytesToAllocationEnd: this device cannot report "
                "the allocation that holds a buffer");
  *out_bytes = static_cast<uint64_t>(*bytes.get());
#else
  const Device &device = memory.context().device();
  // TODO(DRIV-211): this name list must track the legacy devices that override
  // `allocationRange`; it goes away with the legacy driver. Virtual mode makes
  // every accelerator a virtual device that reports the API it emulates.
  if (M::AsyncRT::isVirtualDeviceMode() ||
      (device.api() != Device::cudaAPI && device.api() != Device::hipAPI))
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverBufferBytesToAllocationEnd: this device cannot report "
                "the allocation that holds a buffer");
  const uintptr_t at = reinterpret_cast<uintptr_t>(memory.ptr()) + offset;
  ErrorOr<Device::AllocationRange> range =
      device.allocationRange(reinterpret_cast<void *>(at));
  if (range.isError())
    return fail(range, "M_DriverBufferBytesToAllocationEnd");
  const uintptr_t end =
      reinterpret_cast<uintptr_t>(range.get().base) + range.get().size;
  if (end <= at)
    return fail(M_DRIVER_RUNTIME_ERROR,
                "M_DriverBufferBytesToAllocationEnd: the driver reported an "
                "allocation that does not hold the offset");
  *out_bytes = end - at;
#endif
  return succeed();
}

M_DriverStatus M_DriverBufferExportDmaBuf(const M_DriverBuffer *buffer,
                                          int *fd) {
  if (buffer == nullptr || fd == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer or fd is null");
  *fd = -1;
  DeviceBuffer &memory = *buffer->buffer;
  const uintptr_t page = llvm::sys::Process::getPageSizeEstimate();
  if (memory.isHost() || reinterpret_cast<uintptr_t>(memory.ptr()) % page ||
      memory.byteSize() % page)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverBufferExportDmaBuf: the buffer must be device memory "
                "that starts and ends on page boundaries");
  ErrorOr<std::optional<int>> exported = memory.context().exportDmaBuf(memory);
  if (exported.isError())
    return fail(exported, "M_DriverBufferExportDmaBuf");
  if (!exported.get().has_value())
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverBufferExportDmaBuf: this device cannot export "
                "dma-bufs");
  *fd = *exported.get();
  return succeed();
}

//===----------------------------------------------------------------------===//
// Reserved buffers and the allocator budget
//===----------------------------------------------------------------------===//

namespace {

#if !MODULAR_HAL_DEVICE_CONTEXT
/// A reserved buffer's address range and the pages committed to it. Every
/// committed byte was taken from the device memory manager's budget, and goes
/// back to it with the page. The buffer's destructor function releases all of
/// this.
struct Reservation {
  DeviceContextRef ctx;
  void *base = nullptr;
  size_t capacity = 0;
  size_t granularity = 0;
  std::mutex mu;
  /// One physical handle per granule, 0 where nothing is committed.
  std::vector<uint64_t> handles;
  size_t committed = 0;
};

/// Reserved buffers by their driver buffer, so every handle to the buffer,
/// such as one a tensor hands out, finds the same record.
/// TODO(DRIV-816): key on a handle-based buffer once `createBufferOwning`
/// goes, rather than on the legacy buffer object.
struct ReservationTable {
  std::mutex mu;
  std::map<const DeviceBuffer *, std::shared_ptr<Reservation>> byBuffer;
};

ReservationTable &reservations() {
  // Leaked: buffers can be released during static destruction.
  static ReservationTable *table = new ReservationTable();
  return *table;
}

std::shared_ptr<Reservation> reservationOf(const M_DriverBuffer &buffer) {
  ReservationTable &table = reservations();
  std::lock_guard<std::mutex> lock(table.mu);
  auto it = table.byBuffer.find(buffer.buffer.getPointer());
  return it == table.byBuffer.end() ? nullptr : it->second;
}

/// Releases a reservation's pages and range, then gives their budget back, so
/// it comes back only once the memory is gone. Frees are stream ordered, so it
/// first waits for the work queued on the context's streams; releasing a
/// reserved buffer is rare enough that a full sync is fine.
void releaseReservation(Reservation &res) {
  (void)res.ctx->synchronize();
  Device &device = res.ctx->device();
  std::lock_guard<std::mutex> lock(res.mu);
  char *base = static_cast<char *>(res.base);
  for (size_t i = 0; i < res.handles.size(); ++i) {
    if (res.handles[i] == 0)
      continue;
    (void)device.vmmUnmap(base + i * res.granularity, res.granularity);
    (void)device.vmmRelease(res.handles[i]);
    res.handles[i] = 0;
  }
  (void)device.vmmAddressFree(res.base, res.capacity);
  DeviceContextInternal::memoryManager(device).returnCarveOut(res.committed);
  res.committed = 0;
}

/// Checks a commit or decommit range, writing its first and end granules.
M_DriverStatus granuleRange(const Reservation &res, uint64_t offset,
                            uint64_t byteSize, const char *what, size_t &first,
                            size_t &end) {
  if (offset % res.granularity != 0 || byteSize % res.granularity != 0)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                Twine(what) + ": offset and size must be multiples of " +
                    Twine(res.granularity) + " bytes");
  if (offset > res.capacity || byteSize > res.capacity - offset)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                Twine(what) + ": the range runs past the buffer");
  first = offset / res.granularity;
  end = first + byteSize / res.granularity;
  return M_DRIVER_OK;
}

/// The page a reserved buffer commits in: the device's mapping granularity,
/// raised to the memory manager's arena page. Every committed page is its own
/// mapping, and Linux caps the mappings a process holds (`vm.max_map_count`),
/// so pages must be large enough that every GPU's pool fits under that cap.
ErrorOr<size_t> commitPageSize(Device &dev) {
  ErrorOr<size_t> granularity = dev.vmmGranularity();
  if (granularity.isError())
    return granularity;
  const size_t gran = granularity.get();
  const size_t page = DeviceContextInternal::memoryManager(dev).vmmPageSize();
  return page <= gran ? gran : (page + gran - 1) / gran * gran;
}

/// Whether the device's memory manager can hand physical memory back.
///
/// Not on HIP, even with its VMM arena on: there `hipMemRelease` of an unmapped
/// page keeps the physical memory until the address range it was mapped in is
/// freed (ROCm 7.2.4), and the manager keeps its arena reserved. A carve-out
/// would lower the budget and free nothing, so the commit it was for runs out
/// of memory.
bool canCarveOut(DeviceContext &ctx) {
  return ctx.device().vmmSupported() && ctx.device().api() != Device::hipAPI &&
         DeviceContextInternal::memoryManager(ctx.device()).isVmmEnabled();
}

/// Takes `bytes` from the budget of `ctx`'s device memory manager and releases
/// that much physical memory to the driver, for a reserved buffer to commit.
M_DriverStatus takeBudget(DeviceContext &ctx, size_t bytes, const char *what) {
  // TODO(DRIV-815): refuse while any context of the device captures, not
  // just this one. Pre-backing maps free pages a capture on another context
  // may need, and taking budget can release them.
  if (ctx.isGraphCapturing())
    return fail(M_DRIVER_INVALID_ARGUMENT,
                Twine(what) + ": not while the device's context captures");
  // Memory this context and its idle stream views cache belongs to their
  // free lists, not the manager's root, so the manager could not hand it
  // back. Return it and wait for the work that last used it.
  const bool flushed = ctx.flushIdleStreamViews();
  if (DeviceContextInternal::releaseCachedFrees(ctx) || flushed)
    if (M::ErrorOrSuccess synced = ctx.synchronize(); synced.isError())
      return fail(what, synced.getError());
  if (M::ErrorOrSuccess carved =
          DeviceContextInternal::memoryManager(ctx.device()).carveOut(bytes);
      carved.isError())
    return fail(what, carved.getError(), M_DRIVER_OUT_OF_MEMORY);
  return M_DRIVER_OK;
}
#endif

#if MODULAR_HAL_DEVICE_CONTEXT
M_DriverStatus notSupportedInHal(const char *what) {
  return fail(M_DRIVER_NOT_SUPPORTED,
              Twine(what) + " is not available in a HAL device context build");
}
#endif

} // namespace

M_DriverStatus M_DriverBufferCreateReserved(const M_DriverDevice *device,
                                            uint64_t capacity,
                                            M_DriverBuffer **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
  if (capacity == 0)
    return fail(M_DRIVER_INVALID_ARGUMENT, "capacity is 0");
#if MODULAR_HAL_DEVICE_CONTEXT
  return notSupportedInHal("M_DriverBufferCreateReserved");
#else
  DeviceContext &ctx = contextOf(*device);
  Device &dev = ctx.device();
  if (!canCarveOut(ctx))
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverBufferCreateReserved: the device has no virtual "
                "memory management, or its memory manager has no VMM arena "
                "that hands committed memory back (HIP's does not)");
  ErrorOr<size_t> granularity = commitPageSize(dev);
  if (granularity.isError())
    return fail(granularity, "M_DriverBufferCreateReserved");
  const size_t gran = granularity.get();
  if (capacity > SIZE_MAX - (gran - 1))
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverBufferCreateReserved: capacity is too large");
  const size_t rounded = (capacity + gran - 1) / gran * gran;
  ErrorOr<void *> va = dev.vmmAddressReserve(rounded);
  if (va.isError())
    return fail(va, "M_DriverBufferCreateReserved", M_DRIVER_OUT_OF_MEMORY);

  auto res = std::make_shared<Reservation>();
  res->ctx = DeviceContextRef::copy(&ctx);
  res->base = va.get();
  res->capacity = rounded;
  res->granularity = gran;
  res->handles.assign(rounded / gran, 0);
  // TODO(DRIV-816): the V1 compatibility constructor, until buffers have a
  // handle-based way to wrap memory they do not own. Owning, so the
  // destructor runs the function below; a non-owning buffer skips it, and
  // with a destructor function set the buffer never frees the range itself.
  DeviceBufferRef buffer =
      ctx.createBufferOwning(res->base, rounded, /*owning=*/true);
  const DeviceBuffer *key = buffer.getPointer();
  buffer->setDestructorFn([res, key] {
    releaseReservation(*res);
    ReservationTable &table = reservations();
    std::lock_guard<std::mutex> lock(table.mu);
    table.byBuffer.erase(key);
  });
  {
    ReservationTable &table = reservations();
    std::lock_guard<std::mutex> lock(table.mu);
    table.byBuffer[key] = res;
  }
  *out = new M_DriverBuffer{std::move(buffer)};
  return succeed();
#endif
}

M_DriverStatus M_DriverDeviceCommitGranularity(const M_DriverDevice *device,
                                               uint64_t *out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  return notSupportedInHal("M_DriverDeviceCommitGranularity");
#else
  Device &dev = contextOf(*device).device();
  if (!dev.vmmSupported())
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceCommitGranularity: the device has no virtual "
                "memory management");
  ErrorOr<size_t> granularity = commitPageSize(dev);
  if (granularity.isError())
    return fail(granularity, "M_DriverDeviceCommitGranularity");
  *out = granularity.get();
  return succeed();
#endif
}

M_DriverStatus M_DriverBufferCommit(const M_DriverBuffer *buffer,
                                    uint64_t offset, uint64_t byte_size) {
  if (buffer == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  (void)offset;
  (void)byte_size;
  return notSupportedInHal("M_DriverBufferCommit");
#else
  std::shared_ptr<Reservation> res = reservationOf(*buffer);
  if (!res)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverBufferCommit: the buffer is not reserved");
  size_t first = 0, end = 0;
  if (M_DriverStatus bad = granuleRange(*res, offset, byte_size,
                                        "M_DriverBufferCommit", first, end);
      bad != M_DRIVER_OK)
    return bad;
  Device &dev = res->ctx->device();
  std::lock_guard<std::mutex> lock(res->mu);
  char *base = static_cast<char *>(res->base);
  const size_t gran = res->granularity;
  size_t newBytes = 0;
  for (size_t i = first; i < end; ++i)
    if (res->handles[i] == 0)
      newBytes += gran;
  if (newBytes == 0)
    return succeed();
  if (M_DriverStatus taken =
          takeBudget(*res->ctx, newBytes, "M_DriverBufferCommit");
      taken != M_DRIVER_OK)
    return taken;
  std::vector<size_t> mappedNow;
  auto rollback = [&] {
    for (size_t i : mappedNow) {
      (void)dev.vmmUnmap(base + i * gran, gran);
      (void)dev.vmmRelease(res->handles[i]);
      res->handles[i] = 0;
      res->committed -= gran;
    }
    DeviceContextInternal::memoryManager(dev).returnCarveOut(newBytes);
  };
  for (size_t i = first; i < end; ++i) {
    if (res->handles[i] != 0)
      continue;
    ErrorOr<uint64_t> handle = dev.vmmCreate(gran);
    if (handle.isError()) {
      rollback();
      return fail(handle, "M_DriverBufferCommit", M_DRIVER_OUT_OF_MEMORY);
    }
    if (M::ErrorOrSuccess mapped =
            dev.vmmMapAndSetAccess(base + i * gran, gran, handle.get());
        mapped.isError()) {
      (void)dev.vmmRelease(handle.get());
      rollback();
      return fail("M_DriverBufferCommit", mapped.getError());
    }
    res->handles[i] = handle.get();
    res->committed += gran;
    mappedNow.push_back(i);
  }
  return succeed();
#endif
}

M_DriverStatus M_DriverBufferDecommit(const M_DriverBuffer *buffer,
                                      uint64_t offset, uint64_t byte_size) {
  if (buffer == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  (void)offset;
  (void)byte_size;
  return notSupportedInHal("M_DriverBufferDecommit");
#else
  std::shared_ptr<Reservation> res = reservationOf(*buffer);
  if (!res)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverBufferDecommit: the buffer is not reserved");
  size_t first = 0, end = 0;
  if (M_DriverStatus bad = granuleRange(*res, offset, byte_size,
                                        "M_DriverBufferDecommit", first, end);
      bad != M_DRIVER_OK)
    return bad;
  if (res->ctx->isGraphCapturing())
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverBufferDecommit: not while the device's context "
                "captures");
  // Work queued on the context's streams may still use the pages.
  if (M::ErrorOrSuccess synced = res->ctx->synchronize(); synced.isError())
    return fail("M_DriverBufferDecommit", synced.getError());
  Device &dev = res->ctx->device();
  std::lock_guard<std::mutex> lock(res->mu);
  char *base = static_cast<char *>(res->base);
  const size_t gran = res->granularity;
  size_t released = 0;
  M_DriverStatus status = M_DRIVER_OK;
  for (size_t i = first; i < end; ++i) {
    if (res->handles[i] == 0)
      continue;
    if (M::ErrorOrSuccess unmapped = dev.vmmUnmap(base + i * gran, gran);
        unmapped.isError()) {
      status = fail("M_DriverBufferDecommit", unmapped.getError());
      break;
    }
    (void)dev.vmmRelease(res->handles[i]);
    res->handles[i] = 0;
    res->committed -= gran;
    released += gran;
  }
  DeviceContextInternal::memoryManager(dev).returnCarveOut(released);
  return status == M_DRIVER_OK ? succeed() : status;
#endif
}

M_DriverStatus M_DriverBufferCommittedSize(const M_DriverBuffer *buffer,
                                           uint64_t *out) {
  if (buffer == nullptr || out == nullptr || !buffer->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "buffer or out is null");
#if !MODULAR_HAL_DEVICE_CONTEXT
  if (std::shared_ptr<Reservation> res = reservationOf(*buffer)) {
    std::lock_guard<std::mutex> lock(res->mu);
    *out = res->committed;
    return succeed();
  }
#endif
  *out = static_cast<uint64_t>(buffer->buffer->byteSize());
  return succeed();
}

M_DriverStatus M_DriverDeviceAllocatorHeadroom(const M_DriverDevice *device,
                                               uint64_t *out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
#if MODULAR_HAL_DEVICE_CONTEXT
  return notSupportedInHal("M_DriverDeviceAllocatorHeadroom");
#else
  DeviceContext &ctx = contextOf(*device);
  if (!canCarveOut(ctx))
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverDeviceAllocatorHeadroom: the device's memory manager "
                "has no VMM arena that hands memory back (HIP's does not)");
  *out = DeviceContextInternal::memoryManager(ctx.device()).carvableBytes();
  return succeed();
#endif
}

M_DriverStatus M_DriverMemoryRegister(const M_DriverDevice *device,
                                      void *pointer, uint64_t byte_size,
                                      M_DriverMapping **out) {
  return M_DriverMemoryRegisterWithFlags(device, pointer, byte_size,
                                         M_DRIVER_MEMORY_REGISTER_NONE, out);
}

M_DriverStatus M_DriverMemoryRegisterWithFlags(const M_DriverDevice *device,
                                               void *pointer,
                                               uint64_t byte_size,
                                               uint32_t flags,
                                               M_DriverMapping **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
  if (pointer == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "pointer is null");
  if (byte_size == 0)
    return fail(M_DRIVER_INVALID_ARGUMENT, "byte_size is 0");
  if (flags & ~uint32_t{M_DRIVER_MEMORY_REGISTER_IO_MEMORY})
    return fail(M_DRIVER_INVALID_ARGUMENT, "unknown registration flags");
  uint32_t registerBits = 0;
  if (flags & M_DRIVER_MEMORY_REGISTER_IO_MEMORY)
    registerBits |= static_cast<uint32_t>(HostRegisterFlags::IoMemory);
  auto registerFlags = static_cast<HostRegisterFlags>(registerBits);
  ErrorOr<Service *> service = serviceFor(contextOf(*device));
  if (service.isError())
    return fail(service, "M_DriverMemoryRegisterWithFlags");
  // Registering reads the pending error a concurrent
  // `M_DriverMappingDestroySync` is about to report as its own.
  std::lock_guard<std::mutex> lock((*service)->pollMutex);
  ErrorOr<DeviceBufferRef> mapping =
      (*service)->ctx->wrapHostMemory(pointer, byte_size, registerFlags);
  if (mapping.isError())
    return fail(mapping, "M_DriverMemoryRegisterWithFlags");
  auto *registered =
      new M_DriverMapping{mapping.takeValue(), *service, pointer, {}};
  {
    std::lock_guard<std::mutex> mappingsLock((*service)->mappingsMutex);
    auto &mappings = (*service)->mappings;
    mappings[reinterpret_cast<uintptr_t>(registered->buffer->ptr())] =
        registered;
    mappings[reinterpret_cast<uintptr_t>(pointer)] = registered;
  }
  *out = registered;
  return succeed();
}

namespace {

/// Requires `service.pollMutex`. Waits first so the unregister follows copies.
void releaseMapping(M_DriverMapping *mapping) {
  Service &service = *mapping->service;
  {
    std::lock_guard<std::mutex> lock(service.mappingsMutex);
    service.mappings.erase(reinterpret_cast<uintptr_t>(mapping->buffer->ptr()));
    service.mappings.erase(reinterpret_cast<uintptr_t>(mapping->hostAddress));
  }
  for (const DeviceContextRef &used : mapping->streamsThatCopied)
    if (service.ctx->enqueueWaitFor(*used).isError())
      if (M::ErrorOrSuccess synced = used->synchronize(); synced.isError())
        llvm::errs() << "warning: " << synced.getError() << "\n";
  delete mapping;
}

} // namespace

M_DriverStatus M_DriverMappingDestroy(M_DriverMapping *mapping) {
  if (mapping == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "mapping is null");
  std::lock_guard<std::mutex> lock(mapping->service->pollMutex);
  releaseMapping(mapping);
  return succeed();
}

M_DriverStatus M_DriverMappingDestroySync(M_DriverMapping *mapping) {
  if (mapping == nullptr || !mapping->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "mapping is null");
  Service &service = *mapping->service;
  std::lock_guard<std::mutex> lock(service.pollMutex);
  // The handle goes first, so the caller holds nothing that could reach the
  // buffer again whatever the unregister reports.
  releaseMapping(mapping);
  // The first synchronize runs the queued unregister on this thread; a
  // refusal is recorded, not returned, so the second reports it.
  M_DriverStatus status =
      reportIfError(service.ctx->synchronize(), "M_DriverMappingDestroySync");
  if (status != M_DRIVER_OK)
    return status;
  return reportIfError(service.ctx->synchronize(),
                       "M_DriverMappingDestroySync");
}

M_DriverStatus M_DriverMappingPointer(const M_DriverMapping *mapping,
                                      void **out) {
  if (mapping == nullptr || out == nullptr || !mapping->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "mapping or out is null");
  *out = mapping->buffer->ptr();
  return succeed();
}

M_DriverStatus M_DriverMappingByteSize(const M_DriverMapping *mapping,
                                       uint64_t *out) {
  if (mapping == nullptr || out == nullptr || !mapping->buffer.getPointer())
    return fail(M_DRIVER_INVALID_ARGUMENT, "mapping or out is null");
  *out = static_cast<uint64_t>(mapping->buffer->byteSize());
  return succeed();
}

M_DriverStatus M_DriverHostRegionCreate(const M_DriverDevice *device,
                                        uint64_t byte_size, uint64_t row_bytes,
                                        uint64_t chunk_bytes, bool driver_alloc,
                                        bool mlock_pages,
                                        uint32_t touch_threads,
                                        M_DriverHostRegion **out) {
  if (device == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "device or out is null");
  *out = nullptr;
  if (contextOf(*device).device().api() == Device::cpuAPI)
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "M_DriverHostRegionCreate: the CPU device has no pinned host "
                "memory; pass an accelerator");
#if MODULAR_HAL_DEVICE_CONTEXT
  if (driver_alloc)
    return fail(M_DRIVER_NOT_SUPPORTED,
                "M_DriverHostRegionCreate: driver_alloc is not available under "
                "the HAL device context");
#endif
  // A context of the region's own, rather than the shared service context:
  // creation can run for minutes, and the region's drains must neither wait
  // on nor clear anything MAX or another registration left there.
  ErrorOr<DeviceContextRef> ctx = contextOf(*device).device().createContext();
  if (ctx.isError())
    return fail(ctx, "M_DriverHostRegionCreate");
  M::Driver::ChunkedStagingRegionError error;
  std::unique_ptr<M::Driver::ChunkedStagingRegion> region =
      M::Driver::ChunkedStagingRegion::create(
          *ctx, byte_size, row_bytes,
          touch_threads == 0 ? M::Driver::kDefaultTouchThreads : touch_threads,
          chunk_bytes == 0 ? M::Driver::kDefaultChunkBytes : chunk_bytes,
          driver_alloc, mlock_pages, error);
  if (!region) {
    M_DriverStatus status = error.invalidArgument ? M_DRIVER_INVALID_ARGUMENT
                                                  : M_DRIVER_OUT_OF_MEMORY;
#if MODULAR_HAL_DEVICE_CONTEXT
    // The HAL context cannot wrap host memory, so every registered chunk
    // fails and the cause is the build, not memory pressure.
    if (!error.invalidArgument)
      status = M_DRIVER_NOT_SUPPORTED;
#endif
    return fail(status, "M_DriverHostRegionCreate failed: " + error.message);
  }
  std::vector<uintptr_t> chunks = region->chunkAddresses();
  *out = new M_DriverHostRegion{std::move(region), std::move(chunks)};
  return succeed();
}

M_DriverStatus M_DriverHostRegionDestroy(M_DriverHostRegion *region) {
  if (region == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "region is null");
  delete region;
  return succeed();
}

M_DriverStatus M_DriverHostRegionChunkCount(const M_DriverHostRegion *region,
                                            uint64_t *out) {
  if (region == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "region or out is null");
  *out = static_cast<uint64_t>(region->chunks.size());
  return succeed();
}

M_DriverStatus M_DriverHostRegionChunkAddress(const M_DriverHostRegion *region,
                                              uint64_t index, void **out) {
  if (region == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "region or out is null");
  if (index >= region->chunks.size())
    return fail(M_DRIVER_INVALID_ARGUMENT,
                "index is out of range: expected index < " +
                    std::to_string(region->chunks.size()));
  *out = reinterpret_cast<void *>(region->chunks[index]);
  return succeed();
}

M_DriverStatus M_DriverHostRegionChunkBytes(const M_DriverHostRegion *region,
                                            uint64_t *out) {
  if (region == nullptr || out == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "region or out is null");
  *out = static_cast<uint64_t>(region->region->chunkBytes());
  return succeed();
}

namespace {

M_DriverStatus enqueueDeviceToDevice(const char *what,
                                     const M_DriverStream &stream, void *dst,
                                     const void *src, uint64_t byte_size) {
  DeviceContext &ctx = *stream.ctx;
  // The copy is issued on the context that owns the destination, which is what
  // the driver checks; these handles only describe the two ranges.
  DeviceBufferRef dstBuffer =
      ctx.createBufferOwning(dst, byte_size, /*owning=*/false);
  DeviceBufferRef srcBuffer = ctx.createBufferOwning(
      const_cast<void *>(src), byte_size, /*owning=*/false);
  if (!dstBuffer || !srcBuffer)
    return fail(M_DRIVER_RUNTIME_ERROR,
                Twine(what) + ": the copy could not be wrapped");
  return reportIfError(
      ctx.enqueueCopyDeviceToDevice(*dstBuffer, *srcBuffer, /*srcByteOffset=*/0,
                                    byte_size, /*crossStreamSync=*/true),
      what);
}

enum class CopyDirection { HostToDevice, DeviceToHost, DeviceToDevice };

/// A Metal device address is not a CPU address; return the caller's pages.
const void *resolveAndTrackHostSide(const M_DriverStream &stream,
                                    const void *address, uint64_t size) {
  ErrorOr<Service *> service = serviceFor(*stream.device, /*create=*/false);
  if (service.isError() || *service == nullptr)
    return address;
  std::lock_guard<std::mutex> lock((*service)->mappingsMutex);
  auto &mappings = (*service)->mappings;
  const uintptr_t at = reinterpret_cast<uintptr_t>(address);
  auto it = mappings.upper_bound(at);
  if (it == mappings.begin())
    return address;
  --it;
  M_DriverMapping &mapping = *it->second;
  const uintptr_t offset = at - it->first;
  const size_t length = mapping.buffer->byteSize();
  if (offset >= length || size > length - offset)
    return address;
  if (std::none_of(mapping.streamsThatCopied.begin(),
                   mapping.streamsThatCopied.end(),
                   [&](const DeviceContextRef &used) {
                     return used.getPointer() == stream.ctx.getPointer();
                   }))
    mapping.streamsThatCopied.push_back(stream.ctx.copy());
  return static_cast<const char *>(mapping.hostAddress) + offset;
}

/// `pieces` holds the caller's index of each piece, for the messages.
M_DriverStatus enqueueBatch(const char *what, const M_DriverStream &stream,
                            CopyDirection direction,
                            llvm::ArrayRef<void *> dsts,
                            llvm::ArrayRef<const void *> srcs,
                            llvm::ArrayRef<uint64_t> sizes,
                            llvm::ArrayRef<size_t> pieces) {
  // Borrowed wrappers, so dropping them neither frees nor unregisters the
  // caller's memory; on the stream's context, so the batch orders only there.
  // A device-to-device source on a peer, which reaches this batch only when
  // the stream's device can access it, is stamped with the stream's context
  // too: a source on another context would make the driver bracket the batch
  // against that context's stream, and the address reaches the vendor's copy
  // unchanged, where peer access resolves it.
  const bool dstHost = direction == CopyDirection::DeviceToHost;
  const bool srcHost = direction == CopyDirection::HostToDevice;
  DeviceContext &ctx = *stream.ctx;
  auto borrow = [&](const void *address, uint64_t size, bool host) {
    void *ptr = const_cast<void *>(
        host ? resolveAndTrackHostSide(stream, address, size) : address);
    return host ? ctx.createHostBufferOwning(ptr, size, /*owning=*/false)
                : ctx.createBufferOwning(ptr, size, /*owning=*/false);
  };
  const size_t count = sizes.size();
  llvm::SmallVector<DeviceBufferRef, 16> keepAlive;
  llvm::SmallVector<DeviceBuffer *, 16> dstBuffers;
  llvm::SmallVector<DeviceBuffer *, 16> srcBuffers;
  keepAlive.reserve(2 * count);
  dstBuffers.reserve(count);
  srcBuffers.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    DeviceBufferRef dst = borrow(dsts[i], sizes[i], dstHost);
    DeviceBufferRef src = borrow(srcs[i], sizes[i], srcHost);
    if (!dst || !src)
      return fail(M_DRIVER_RUNTIME_ERROR,
                  "piece " + Twine(pieces[i]) + " could not be wrapped");
    dstBuffers.push_back(dst.getPointer());
    srcBuffers.push_back(src.getPointer());
    keepAlive.push_back(std::move(dst));
    keepAlive.push_back(std::move(src));
  }
  return reportIfError(ctx.enqueueBatchCopy(dstBuffers, srcBuffers), what);
}

/// The context a peer copy stamps its source with, given the context the
/// source's buffer was allocated on. The ordered copy stamps the source with
/// that context, which is the context it waits on. The unordered copy orders
/// nothing there, so it stamps the source with the context this interface
/// owns on that device and the backend's pending error check on the source
/// reads that slot instead of MAX's.
ErrorOr<DeviceContext *> peerSourceContext(DeviceContext &srcContext,
                                           bool crossStreamSync) {
  if (crossStreamSync)
    return &srcContext;
  ErrorOr<Service *> service = serviceFor(srcContext);
  if (service.isError())
    return M::Error(service.getError());
  return (*service)->ctx.getPointer();
}

/// The two ends of a peer copy as borrowed wrappers: the destination on
/// `stream`'s context, which the copy runs on, and the source on a stamp from
/// `peerSourceContext`. The two contexts sit on different devices, which is
/// what makes the driver emit a direct peer copy rather than staging through
/// host memory. An end is empty when the backend refuses to wrap it.
struct PeerCopyEnds {
  DeviceBufferRef dst;
  DeviceBufferRef src;

  bool wrapped() const { return dst && src; }
};

PeerCopyEnds wrapPeerCopy(const M_DriverStream &stream, void *dst,
                          DeviceContext &srcCtx, const void *src,
                          uint64_t byte_size) {
  return {stream.ctx->createBufferOwning(dst, byte_size, /*owning=*/false),
          srcCtx.createBufferOwning(const_cast<void *>(src), byte_size,
                                    /*owning=*/false)};
}

M::ErrorOrSuccess enqueueWrappedPeerCopy(const M_DriverStream &stream,
                                         const PeerCopyEnds &ends,
                                         bool crossStreamSync) {
  return stream.ctx->enqueueCopyDeviceToDevice(
      *ends.dst, *ends.src, /*srcByteOffset=*/0, ends.src->byteSize(),
      crossStreamSync);
}

/// The peer copy behind `M_DriverCopyBufferPeer` and its unordered variant,
/// which differ only in whether the driver brackets the copy with waits on the
/// source context's stream.
M_DriverStatus enqueuePeerCopy(const char *what, const M_DriverStream &stream,
                               void *dst, DeviceContext &srcContext,
                               const void *src, uint64_t byte_size,
                               bool crossStreamSync) {
  ErrorOr<DeviceContext *> srcCtx =
      peerSourceContext(srcContext, crossStreamSync);
  if (srcCtx.isError())
    return fail(srcCtx, what);
  // The ordered copy waits for the source and records its completion on the
  // destination buffer's context, so stamping the destination with the
  // device's shared context would bracket MAX's compute stream instead of
  // this stream.
  PeerCopyEnds ends = wrapPeerCopy(stream, dst, **srcCtx, src, byte_size);
  if (!ends.wrapped())
    return fail(M_DRIVER_RUNTIME_ERROR,
                Twine(what) + ": the copy could not be wrapped");
  return reportIfError(enqueueWrappedPeerCopy(stream, ends, crossStreamSync),
                       what);
}

/// A device-to-device batch of checked pieces, `srcContexts[i]` holding the
/// context of piece i's source buffer. The batch stamps every source with the
/// stream's context, which serves a source on another device only when the
/// stream's device can access it; any other piece takes the unordered peer
/// copy, after the batch. Every piece is wrapped before anything is enqueued.
M_DriverStatus enqueueDeviceBatch(const char *what,
                                  const M_DriverStream &stream,
                                  llvm::ArrayRef<void *> dsts,
                                  llvm::ArrayRef<const void *> srcs,
                                  llvm::ArrayRef<uint64_t> sizes,
                                  llvm::ArrayRef<DeviceContext *> srcContexts) {
  const Device &streamDevice = stream.ctx->device();
  llvm::SmallVector<std::pair<const Device *, DeviceContext *>, 4> peerStamps;
  auto peerStampFor =
      [&](DeviceContext &srcContext) -> ErrorOr<DeviceContext *> {
    const Device &srcDevice = srcContext.device();
    for (const auto &[peer, stamp] : peerStamps)
      if (sameDevice(*peer, srcDevice))
        return stamp;
    ErrorOr<bool> canAccess = streamDevice.canAccess(srcDevice);
    if (canAccess.isError())
      return M::Error(canAccess.getError());
    DeviceContext *stamp = nullptr;
    if (!*canAccess) {
      ErrorOr<DeviceContext *> unordered =
          peerSourceContext(srcContext, /*crossStreamSync=*/false);
      if (unordered.isError())
        return M::Error(unordered.getError());
      stamp = *unordered;
    }
    peerStamps.emplace_back(&srcDevice, stamp);
    return stamp;
  };
  struct PeerPiece {
    size_t index;
    PeerCopyEnds ends;
  };
  llvm::SmallVector<PeerPiece, 4> peerPieces;
  llvm::SmallVector<void *, 16> batchDsts;
  llvm::SmallVector<const void *, 16> batchSrcs;
  llvm::SmallVector<uint64_t, 16> batchSizes;
  llvm::SmallVector<size_t, 16> batchPieces;
  for (size_t i = 0, count = sizes.size(); i < count; ++i) {
    DeviceContext &srcContext = *srcContexts[i];
    if (!sameDevice(srcContext.device(), streamDevice)) {
      ErrorOr<DeviceContext *> stamp = peerStampFor(srcContext);
      if (stamp.isError())
        return fail(stamp, what);
      if (*stamp != nullptr) {
        PeerCopyEnds ends =
            wrapPeerCopy(stream, dsts[i], **stamp, srcs[i], sizes[i]);
        if (!ends.wrapped())
          return fail(M_DRIVER_RUNTIME_ERROR,
                      "piece " + Twine(i) + " could not be wrapped");
        peerPieces.push_back({i, std::move(ends)});
        continue;
      }
    }
    batchDsts.push_back(dsts[i]);
    batchSrcs.push_back(srcs[i]);
    batchSizes.push_back(sizes[i]);
    batchPieces.push_back(i);
  }
  if (!batchPieces.empty())
    if (M_DriverStatus status =
            enqueueBatch(what, stream, CopyDirection::DeviceToDevice, batchDsts,
                         batchSrcs, batchSizes, batchPieces);
        status != M_DRIVER_OK)
      return status;
  for (const PeerPiece &piece : peerPieces) {
    M::ErrorOrSuccess copied =
        enqueueWrappedPeerCopy(stream, piece.ends, /*crossStreamSync=*/false);
    if (copied.isError())
      return fail(what, "piece " + std::to_string(piece.index) + ": " +
                            copied.getError());
  }
  return succeed();
}

} // namespace

//===----------------------------------------------------------------------===//
// Copies through buffer views
//===----------------------------------------------------------------------===//

namespace {

DeviceContext &contextOf(const M_DriverBufferView &view) {
  return view.buffer->buffer->context();
}

/// The address a view resolves to, which stays inside this library.
void *addressOf(const M_DriverBufferView &view) {
  return static_cast<uint8_t *>(view.buffer->buffer->ptr()) + view.offset;
}

/// Which argument a view is, spelled out only when a check refuses it, so a
/// batch formats no message for the pieces that pass.
struct ViewName {
  static constexpr size_t kNoPiece = SIZE_MAX;
  const char *role;
  size_t piece = kNoPiece;

  std::string str() const {
    if (piece == kNoPiece)
      return role;
    return "piece " + std::to_string(piece) + " " + role;
  }
};

/// Where a view's buffer must sit relative to the stream.
enum class Placement {
  StreamDevice,
  /// Any device of the stream's backend, as for the source of a peer copy.
  StreamBackend,
};

/// Refuses an adopted stream before any view is checked, so every view entry
/// point reports the same refusal for the same arguments.
M_DriverStatus checkStream(const char *what, const M_DriverStream *stream) {
  if (stream == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "stream is null");
  if (isExternal(*stream))
    return notSupportedForExternalStream(what);
  return M_DRIVER_OK;
}

/// Refuses a view that does not name a range of device memory placed as
/// `placement` asks, before anything is enqueued. Leaves the error message
/// alone on success; the entry point's own success clears it. Inlined
/// because a batch runs it on every piece of both sides.
LLVM_ATTRIBUTE_ALWAYS_INLINE M_DriverStatus
checkView(StringRef what, const ViewName &name, const M_DriverStream &stream,
          Placement placement, const M_DriverBufferView &view) {
  auto refuse = [&](const Twine &why) {
    return fail(M_DRIVER_INVALID_ARGUMENT,
                what + ": " + name.str() + " " + why);
  };
  if (view.buffer == nullptr || !view.buffer->buffer.getPointer())
    return refuse("has a null buffer");
  if (view.size == 0)
    return refuse("has a size of 0");
  // Written as a subtraction so that an offset near UINT64_MAX cannot wrap
  // the sum back into range.
  const DeviceBuffer &buffer = *view.buffer->buffer;
  const uint64_t byteSize = buffer.byteSize();
  if (view.offset > byteSize || view.size > byteSize - view.offset)
    return refuse("runs past the end of its buffer: offset " +
                  Twine(view.offset) + " + size " + Twine(view.size) + " > " +
                  Twine(byteSize));
  if (buffer.isHost())
    return refuse("is host memory, where device memory is wanted");
  // Most buffers sit on the shared context of the stream's device, which
  // settles both placements without comparing devices.
  const DeviceContext &context = buffer.context();
  if (&context == stream.device.getPointer())
    return M_DRIVER_OK;
  const Device &device = context.device();
  if (placement == Placement::StreamDevice &&
      !sameDevice(device, stream.ctx->device()))
    return refuse("is not on the device the stream runs on");
  if (device.api() != stream.ctx->device().api())
    return refuse("belongs to a different backend than the stream");
  return M_DRIVER_OK;
}

/// `name` is the destination's.
M_DriverStatus checkSameSize(StringRef what, const ViewName &name,
                             const M_DriverBufferView &dst,
                             const M_DriverBufferView &src) {
  if (dst.size == src.size)
    return M_DRIVER_OK;
  return fail(M_DRIVER_INVALID_ARGUMENT,
              what + ": " + name.str() + ".size " + Twine(dst.size) +
                  " differs from src.size " + Twine(src.size));
}

/// One side of a view batch: device memory as views, or host memory as
/// pointers. Exactly one of `views` and `hosts` is set by the entry point, and
/// it is null only when the caller passed a null array.
struct BatchSide {
  const char *role;
  const char *array;
  const M_DriverBufferView *views = nullptr;
  const void *const *hosts = nullptr;
  Placement placement = Placement::StreamDevice;
};

/// The batch behind the three view batch entry points: every piece is checked
/// before anything is enqueued.
M_DriverStatus copyViewBatch(const char *what, const M_DriverStream *stream,
                             CopyDirection direction, const BatchSide &dst,
                             const BatchSide &src, size_t count) {
  if (M_DriverStatus status = checkStream(what, stream); status != M_DRIVER_OK)
    return status;
  if (count == 0)
    return succeed();
  if ((dst.views == nullptr && dst.hosts == nullptr) ||
      (src.views == nullptr && src.hosts == nullptr))
    return fail(M_DRIVER_INVALID_ARGUMENT,
                Twine(what) + ": " + dst.array + " or " + src.array +
                    " is null with a non zero count");

  auto resolve = [&](const BatchSide &side, size_t i, const void *&address) {
    const ViewName name{side.role, i};
    if (side.views == nullptr) {
      address = side.hosts[i];
      if (address == nullptr)
        return fail(M_DRIVER_INVALID_ARGUMENT,
                    Twine(what) + ": " + name.str() + "_host is null");
      return M_DRIVER_OK;
    }
    if (M_DriverStatus status =
            checkView(what, name, *stream, side.placement, side.views[i]);
        status != M_DRIVER_OK)
      return status;
    address = addressOf(side.views[i]);
    return M_DRIVER_OK;
  };
  const bool deviceToDevice = direction == CopyDirection::DeviceToDevice;
  llvm::SmallVector<void *, 16> dstAddresses;
  llvm::SmallVector<const void *, 16> srcAddresses;
  llvm::SmallVector<uint64_t, 16> sizes;
  llvm::SmallVector<size_t, 16> pieces;
  llvm::SmallVector<DeviceContext *, 16> srcContexts;
  dstAddresses.reserve(count);
  srcAddresses.reserve(count);
  sizes.reserve(count);
  pieces.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const void *dstAddress = nullptr;
    const void *srcAddress = nullptr;
    if (M_DriverStatus status = resolve(dst, i, dstAddress);
        status != M_DRIVER_OK)
      return status;
    if (M_DriverStatus status = resolve(src, i, srcAddress);
        status != M_DRIVER_OK)
      return status;
    if (dst.views != nullptr && src.views != nullptr)
      if (M_DriverStatus status =
              checkSameSize(what, {dst.role, i}, dst.views[i], src.views[i]);
          status != M_DRIVER_OK)
        return status;
    dstAddresses.push_back(const_cast<void *>(dstAddress));
    srcAddresses.push_back(srcAddress);
    sizes.push_back(dst.views != nullptr ? dst.views[i].size
                                         : src.views[i].size);
    pieces.push_back(i);
    if (deviceToDevice)
      srcContexts.push_back(&contextOf(src.views[i]));
  }
  if (deviceToDevice)
    return enqueueDeviceBatch(what, *stream, dstAddresses, srcAddresses, sizes,
                              srcContexts);
  return enqueueBatch(what, *stream, direction, dstAddresses, srcAddresses,
                      sizes, pieces);
}

M_DriverStatus copyBufferPeer(const char *what, const M_DriverStream *stream,
                              const M_DriverBufferView &dst,
                              const M_DriverBufferView &src,
                              bool crossStreamSync) {
  if (M_DriverStatus status = checkStream(what, stream); status != M_DRIVER_OK)
    return status;
  if (M_DriverStatus status =
          checkView(what, {"dst"}, *stream, Placement::StreamDevice, dst);
      status != M_DRIVER_OK)
    return status;
  if (M_DriverStatus status =
          checkView(what, {"src"}, *stream, Placement::StreamBackend, src);
      status != M_DRIVER_OK)
    return status;
  if (M_DriverStatus status = checkSameSize(what, {"dst"}, dst, src);
      status != M_DRIVER_OK)
    return status;
  // The source is stamped with the context its buffer was allocated on, which
  // is its device's shared context for memory from this interface's device
  // handles and from MAX's accelerators, without a lookup per copy.
  return enqueuePeerCopy(what, *stream, addressOf(dst), contextOf(src),
                         addressOf(src), dst.size, crossStreamSync);
}

} // namespace

M_DriverStatus M_DriverCopyHostToBuffer(const M_DriverStream *stream,
                                        M_DriverBufferView dst,
                                        const void *src_host) {
  constexpr const char *what = "M_DriverCopyHostToBuffer";
  if (M_DriverStatus status = checkStream(what, stream); status != M_DRIVER_OK)
    return status;
  if (src_host == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "src_host is null");
  if (M_DriverStatus status =
          checkView(what, {"dst"}, *stream, Placement::StreamDevice, dst);
      status != M_DRIVER_OK)
    return status;
  return reportIfError(stream->ctx->enqueueCopyToDevice(
                           addressOf(dst),
                           resolveAndTrackHostSide(*stream, src_host, dst.size),
                           dst.size),
                       what);
}

M_DriverStatus M_DriverCopyBufferToHost(const M_DriverStream *stream,
                                        void *dst_host,
                                        M_DriverBufferView src) {
  constexpr const char *what = "M_DriverCopyBufferToHost";
  if (M_DriverStatus status = checkStream(what, stream); status != M_DRIVER_OK)
    return status;
  if (dst_host == nullptr)
    return fail(M_DRIVER_INVALID_ARGUMENT, "dst_host is null");
  if (M_DriverStatus status =
          checkView(what, {"src"}, *stream, Placement::StreamDevice, src);
      status != M_DRIVER_OK)
    return status;
  return reportIfError(stream->ctx->enqueueCopyFromDevice(
                           const_cast<void *>(resolveAndTrackHostSide(
                               *stream, dst_host, src.size)),
                           addressOf(src), src.size),
                       what);
}

M_DriverStatus M_DriverCopyBufferToBuffer(const M_DriverStream *stream,
                                          M_DriverBufferView dst,
                                          M_DriverBufferView src) {
  constexpr const char *what = "M_DriverCopyBufferToBuffer";
  if (M_DriverStatus status = checkStream(what, stream); status != M_DRIVER_OK)
    return status;
  if (M_DriverStatus status =
          checkView(what, {"dst"}, *stream, Placement::StreamDevice, dst);
      status != M_DRIVER_OK)
    return status;
  if (M_DriverStatus status =
          checkView(what, {"src"}, *stream, Placement::StreamDevice, src);
      status != M_DRIVER_OK)
    return status;
  if (M_DriverStatus status = checkSameSize(what, {"dst"}, dst, src);
      status != M_DRIVER_OK)
    return status;
  return enqueueDeviceToDevice(what, *stream, addressOf(dst), addressOf(src),
                               dst.size);
}

M_DriverStatus M_DriverCopyBufferPeer(const M_DriverStream *stream,
                                      M_DriverBufferView dst,
                                      M_DriverBufferView src) {
  return copyBufferPeer("M_DriverCopyBufferPeer", stream, dst, src,
                        /*crossStreamSync=*/true);
}

M_DriverStatus M_DriverCopyBufferPeerUnordered(const M_DriverStream *stream,
                                               M_DriverBufferView dst,
                                               M_DriverBufferView src) {
  return copyBufferPeer("M_DriverCopyBufferPeerUnordered", stream, dst, src,
                        /*crossStreamSync=*/false);
}

M_DriverStatus M_DriverCopyBufferBatch(const M_DriverStream *stream,
                                       const M_DriverBufferView *dsts,
                                       const M_DriverBufferView *srcs,
                                       size_t count) {
  return copyViewBatch("M_DriverCopyBufferBatch", stream,
                       CopyDirection::DeviceToDevice, {"dst", "dsts", dsts},
                       {"src", "srcs", srcs, nullptr, Placement::StreamBackend},
                       count);
}

M_DriverStatus M_DriverCopyHostToBufferBatch(const M_DriverStream *stream,
                                             const M_DriverBufferView *dsts,
                                             const void *const *srcs_host,
                                             size_t count) {
  return copyViewBatch("M_DriverCopyHostToBufferBatch", stream,
                       CopyDirection::HostToDevice, {"dst", "dsts", dsts},
                       {"src", "srcs_host", nullptr, srcs_host}, count);
}

M_DriverStatus M_DriverCopyBufferToHostBatch(const M_DriverStream *stream,
                                             void *const *dsts_host,
                                             const M_DriverBufferView *srcs,
                                             size_t count) {
  return copyViewBatch(
      "M_DriverCopyBufferToHostBatch", stream, CopyDirection::DeviceToHost,
      {"dst", "dsts_host", nullptr, dsts_host}, {"src", "srcs", srcs}, count);
}

M_DriverStatus M_DriverFillBuffer(const M_DriverStream *stream,
                                  M_DriverBufferView dst, uint8_t value) {
  constexpr const char *what = "M_DriverFillBuffer";
  if (M_DriverStatus status = checkStream(what, stream); status != M_DRIVER_OK)
    return status;
  if (M_DriverStatus status =
          checkView(what, {"dst"}, *stream, Placement::StreamDevice, dst);
      status != M_DRIVER_OK)
    return status;
  return reportIfError(stream->ctx->enqueueSetMemory(addressOf(dst), dst.size,
                                                     value, /*valSize=*/1),
                       what);
}
