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
// This file implements the QAIC device context.
//
//===----------------------------------------------------------------------===//

#include "QAICDeviceContext.h"
#include "MLRT/Driver/DeviceContext/CompilationDevice.h"
#include "QAICDeviceGraphBuilder.h"
#include "QAICDriver.h"
#include "QAICHardware.h"
#include "Support/Profiling/Ranges.h"
#include "Support/max_license/Profiling/ProfileRange.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>
#include <fstream>
#include <iterator>
#include <mutex>
#include <pthread.h>
#include <sstream>
#include <sys/syscall.h>
#include <unistd.h>

using Attribute = M::Driver::Device::Attribute;

using namespace M;
using namespace M::Driver;

// syscall(2) is deprecated on macOS, which builds this target under -Werror.
static int64_t currentThreadId() {
#ifdef __APPLE__
  uint64_t tid = 0;
  pthread_threadid_np(nullptr, &tid);
  return static_cast<int64_t>(tid);
#else
  return static_cast<int64_t>(::syscall(SYS_gettid));
#endif
}

// Set by the runtime_impl BUILD target: 1 only with pack_load_allocs.
static constexpr bool kPackLoadAllocs = DRAGONFLY_PACK_LOAD_ALLOCS != 0;

// JIT device configuration defaults
static constexpr uint32_t kJitDefaultDdrMemMB = 0;  // All memory available
static constexpr uint32_t kJitDefaultTimeoutMs = 0; // Use QAIC default

// Reads QAIC_DEVICE_TIMEOUT_IN_SECS. If not set fallback to default.
static uint32_t qaicTimeoutMsFromEnv() {
  auto value = llvm::sys::Process::GetEnv("QAIC_DEVICE_TIMEOUT_IN_SECS");
  uint32_t timeoutSeconds;
  if (!value || llvm::StringRef(*value).getAsInteger(10, timeoutSeconds))
    return kJitDefaultTimeoutMs;

  return timeoutSeconds * 1000;
}

// Helper function to convert QStatus to Error
static Error qaicStatusToError(QStatus status, const char *context) {
  return Error(llvm::formatv("{0} failed with {1} ({2})", context,
                             QStatusToString(status),
                             static_cast<int>(status)));
}

// Reads QAIC_LOG_LEVEL (a QLogLevel name: QL_DEBUG/QL_INFO/QL_WARN/QL_ERROR,
// case-insensitive) and returns the matching level, or nullopt if
// unset/unrecognized.
static std::optional<QLogLevel> qaicLogLevelFromEnv() {
  auto v = llvm::sys::Process::GetEnv("QAIC_LOG_LEVEL");
  if (!v || v->empty())
    return std::nullopt;
  for (QLogLevel lvl : {QL_DEBUG, QL_INFO, QL_WARN, QL_ERROR})
    if (llvm::StringRef(*v).equals_insensitive(QLogLevelToString(lvl)))
      return lvl;
  return std::nullopt;
}

// QAIC_LAUNCH_BLOCKING=1, force synchronous execution.
static bool dragonflySyncAll() {
  static const bool enabled = [] {
    auto v = llvm::sys::Process::GetEnv("QAIC_LAUNCH_BLOCKING");
    return v && !v->empty() && *v != "0";
  }();
  return enabled;
}

bool QAICDeviceContext::asyncHostCopies() {
  static const bool enabled = [] {
    auto v = llvm::sys::Process::GetEnv("QAIC_ASYNC_D2H");
    return !v || *v != "0";
  }();
  return enabled;
}

// ===== AddressRangeAllocator ===== //

AddressRangeAllocator::AddressRangeAllocator()
    : AddressRangeAllocator(kNullPageEnd) {}

AddressRangeAllocator::AddressRangeAllocator(uint64_t start) {
  // The null page holds null and the dangling addresses.
  assert(start >= kNullPageEnd &&
         "AddressRangeAllocator: start must be past the null page");
  freeRanges_[start] = UINT64_MAX - start;
}

AddressRangeAllocator::AddressRangeAllocator(uint64_t start, uint64_t size) {
  assert(start >= kNullPageEnd &&
         "AddressRangeAllocator: start must be past the null page");
  assert(size <= UINT64_MAX - start && "AddressRangeAllocator: range wraps");
  freeRanges_[start] = size;
}

std::optional<uint64_t> AddressRangeAllocator::alloc(void *handle,
                                                     uint64_t size) {
  return allocRange(handle, /*handleOffset=*/0, size, /*isView=*/false);
}

std::optional<uint64_t> AddressRangeAllocator::allocView(void *handle,
                                                         uint64_t handleOffset,
                                                         uint64_t size) {
  return allocRange(handle, handleOffset, size, /*isView=*/true);
}

std::optional<uint64_t> AddressRangeAllocator::allocRange(void *handle,
                                                          uint64_t handleOffset,
                                                          uint64_t size,
                                                          bool isView) {
  if (size == 0)
    return std::nullopt;

  for (auto it = freeRanges_.begin(); it != freeRanges_.end(); ++it) {
    // Skip free ranges that are too small
    if (it->second < size)
      continue;

    // Snapshot the range's bounds before mutating the map. The structured-
    // binding form `for (auto &[addr, len] : freeRanges_)` made `addr`/`len`
    // references into the map node, which `freeRanges_.erase(...)` then
    // destroyed; subsequent uses were undefined behavior and could read
    // scribbled values once `allocated_[addr] = ...` reused the freed node.
    uint64_t addr = it->first;
    uint64_t len = it->second;

    // The free range is big enough, claim it.
    freeRanges_.erase(it);

    // Create allocated range from free range.
    allocated_[addr] = {handle, size, handleOffset, isView};
    if (!isView)
      handleIndex_[handle] = addr;

    // Create new free range for any remaining size.
    if (len > size)
      freeRanges_[addr + size] = len - size;

    // Return base address for the range
    return addr;
  }

  return std::nullopt;
}

void AddressRangeAllocator::free(uint64_t baseAddr) {
  auto it = allocated_.find(baseAddr);
  if (it == allocated_.end())
    return;

  // Remove allocated range
  Range range = it->second;
  allocated_.erase(it);
  // Views share their handle's handle-index entry with the owning range;
  // only an owning range's free may release it.
  if (!range.isView)
    handleIndex_.erase(range.handle);

  uint64_t size = range.size;

  // Find the first free range that starts at or after our range.
  auto next = freeRanges_.lower_bound(baseAddr);

  // If our range is contiguous with the next free range, absorb it.
  // erase() returns the iterator to the following element, keeping next valid
  // for the previous-range check below.
  if (next != freeRanges_.end() && next->first == (baseAddr + size)) {
    size += next->second;
    next = freeRanges_.erase(next);
  }

  // If our range is contiguous with the previous free range, extend it.
  // size may already include an absorbed next range (three-way merge).
  if (next != freeRanges_.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == baseAddr) {
      prev->second += size;
      return;
    }
  }

  // Create new free range.
  freeRanges_[baseAddr] = size;
}

void AddressRangeAllocator::free(void *handle) {
  auto it = handleIndex_.find(handle);
  if (it == handleIndex_.end())
    return;

  // Defer actual freeing to free(baseAddr) overload.
  free(it->second);
}

std::optional<AddressRangeLookupResult>
AddressRangeAllocator::lookup(uint64_t addr) const {
  // Find the first range whose base address is bigger than addr.
  auto it = allocated_.upper_bound(addr);
  if (it == allocated_.begin())
    return std::nullopt;

  // The address may fall in the range right before
  --it;

  // Check if the address falls in the range
  uint64_t start = it->first;
  const Range &range = it->second;
  if (addr >= start + range.size)
    return std::nullopt;

  // Return handle and adjusted offset and sizes. For a view range the
  // offset is composed with the view's own offset into the handle's
  // allocation, so callers never see view-relative offsets.
  return AddressRangeLookupResult{range.handle,
                                  range.handleOffset + (addr - start),
                                  start + range.size - addr, range.isView};
}

// ===== QAICDevice ===== //

static ErrorOr<std::string> devInfoToArch(const QDevInfo &devInfo) {
  uint32_t hwVersion = devInfo.devData.hwVersion;
  uint8_t nspTotal = devInfo.devData.resourceInfo.nspTotal;
  if (const char *arch = qaicArchName(hwVersion, nspTotal))
    return std::string(arch);
  return Error(llvm::formatv(
      "Unrecognized QAIC device: hardware version {0}.{1} with {2} NSPs "
      "(expected 0.{3} with 8 or 16 NSPs, or 0.{4})",
      static_cast<unsigned>(qaicHwVersionMajor(hwVersion)),
      static_cast<unsigned>(qaicHwVersionMinor(hwVersion)),
      static_cast<unsigned>(nspTotal),
      static_cast<unsigned>(kQAICHwVersionMinorV68),
      static_cast<unsigned>(kQAICHwVersionMinorV81)));
}

// Runs without a MemoryManager: its multi-GiB arena chunk exceeds the per-core
// 32-bit VA window a JIT buffer descriptor can map (see
// kMaxMappableAllocBytes). Enabling it is tracked in HWB-534.
QAICDevice::QAICDevice(const QAICDriver &driver, int id, QID qid,
                       std::string name, Device::MemInfo memInfo,
                       size_t allocAlignment, int nspCount,
                       const QDevInfo &devInfo, std::string targetArch)
    : Device(api, name, id, memInfo, allocAlignment,
             /*useMemoryManager=*/false),
      qid_(qid), driver_(driver), nspCount(nspCount), devInfo_(devInfo),
      targetArch_(targetArch) {}

QAICDevice::~QAICDevice() {
  // Clean up JIT resources if they were initialized.
  // Order: stream → device → context (reverse of creation order).
  if (jitStream_) {
    driver_.qaicJitStreamFree(jitStream_);
    jitStream_ = nullptr;
  }
  if (jitDevice_) {
    driver_.qaicJitDeviceFree(jitDevice_);
    jitDevice_ = nullptr;
  }
  if (qaicContext_) {
    driver_.qaicReleaseContext(qaicContext_);
    qaicContext_ = nullptr;
  }
  logHandle_.reset();
}

const QAICDriver &QAICDevice::driver() const { return driver_; }

const QAICDevice &QAICDevice::cast(const Device &device) {
  assert(device.api() == QAICDevice::api);
  return static_cast<const QAICDevice &>(device);
}

QAICDevice &QAICDevice::cast(Device &device) {
  assert(device.api() == QAICDevice::api);
  return static_cast<QAICDevice &>(device);
}

ErrorOr<const char *> QAICDevice::getArchName() const {
  return targetArch_.c_str();
}

ErrorOr<int> QAICDevice::getApiVersion() const {
  uint16_t major = 0, minor = 0;
  const char *patch = nullptr, *variant = nullptr;
  QStatus status = driver_.qaicGetAicVersion(&major, &minor, &patch, &variant);
  if (status != QS_SUCCESS)
    return qaicStatusToError(status, "qaicGetAicVersion");

  // Return API version as major * 10 + minor (e.g., 21 for version 2.1)
  return static_cast<int>(major * 10 + minor);
}

ErrorOr<DriverVersion &> QAICDevice::getDriverVersion() const {
  std::lock_guard<std::mutex> lock(driverVersionMutex_);

  if (!driverVersion_) {
    // Get device info to extract firmware version
    QDevInfo devInfo;
    QStatus status = driver_.qaicGetDeviceInfo(qid_, &devInfo);
    if (status != QS_SUCCESS)
      return qaicStatusToError(status, "qaicGetDeviceInfo");

    // Format: major.minor.patch
    std::string versionStr = llvm::formatv(
        "{0}.{1}.{2}", devInfo.devData.fwVersionMajor,
        devInfo.devData.fwVersionMinor, devInfo.devData.fwVersionPatch);

    driverVersion_ = std::make_unique<DriverVersion>(versionStr);
  }

  return *driverVersion_;
}

// TODO(HAR-21): Figure out minimum version for SDK support
ErrorOrSuccess QAICDevice::isCompatible() const {
  // Check if device is in ready state
  QDevInfo devInfo;
  QStatus status = driver_.qaicGetDeviceInfo(qid_, &devInfo);
  if (status != QS_SUCCESS)
    return qaicStatusToError(status, "qaicGetDeviceInfo");

  if (devInfo.devStatus != QDS_READY) {
    return Error(llvm::formatv("QAIC device {0} is not ready (status: {1})",
                               qid_, QDevStatusToString(devInfo.devStatus)));
  }

  return success();
}

ErrorOrSuccess QAICDevice::runHealthcheck() const {
  // QAIC has no equivalent of NVML health monitoring; skip gracefully.
  return success();
}

ErrorOr<int> QAICDevice::computeCapability() const {
  // Get device info to extract hardware version
  QDevInfo devInfo;
  QStatus status = driver_.qaicGetDeviceInfo(qid_, &devInfo);
  if (status != QS_SUCCESS)
    return qaicStatusToError(status, "qaicGetDeviceInfo");

  // Map hardware version to compute capability
  // For now, use hwVersion directly as major version
  return static_cast<int>(devInfo.devData.hwVersion);
}

ErrorOr<bool> QAICDevice::canAccess(const Device &peer) const {
  // QAIC devices currently don't support peer access
  // This would require checking if devices are on the same host and
  // have appropriate interconnect
  return false;
}

ErrorOr<int> QAICDevice::getAttribute(Attribute attr) const {
  // Device info is queried once at construction and cached in devInfo_; the
  // fields below are static for the device's lifetime, so we serve them from
  // the cache instead of calling qaicGetDeviceInfo on every attribute query.
  switch (attr) {
  case Attribute::MULTIPROCESSOR_COUNT:
    return nspCount;
  case Attribute::CLOCK_RATE:
    // Return NSP frequency in kHz
    return static_cast<int>(devInfo_.devData.performanceInfo.nspFrequencyHz /
                            1000);
  case Attribute::COMPUTE_CAPABILITY_MAJOR:
    return static_cast<int>(devInfo_.devData.hwVersion);
  case Attribute::COMPUTE_CAPABILITY_MINOR:
    return 0; // QAIC doesn't have minor version
  default:
    return Error(llvm::formatv("QAIC does not support attribute {0}",
                               static_cast<int>(attr)));
  }
}

int QAICDevice::deviceCount() const {
  auto countOr = numberOfGPUs();
  return countOr.isError() ? 0 : countOr.takeValue();
}

ErrorOrSuccess QAICDevice::ensureContext() const {
  std::lock_guard<std::mutex> lock(jitMutex_);
  if (qaicContext_)
    return success();

  auto logLevel = qaicLogLevelFromEnv();
  // Logging is opt-in; without a configured level, do not register a callback
  // or create the default dump directory.
  if (logLevel)
    logHandle_ = std::make_unique<QAICLogHandle>(qid_, logLevel);
  QStatus status = driver_.qaicCreateContext(
      &qaicContext_, nullptr, 1, &qid_, &QAICLogHandle::callback,
      logHandle_.get(), nullptr, nullptr);
  if (status != QS_SUCCESS) {
    logHandle_.reset();
    return Error("QAICDevice::ensureContext: failed to create context: " +
                 std::string(QStatusToString(status)));
  }

  if (logLevel) {
    driver_.qaicSetLogLevel(qaicContext_, *logLevel);
  }
  return success();
}

ErrorOrSuccess QAICDevice::ensureJitDevice() const {
  if (auto err = ensureContext(); err.isError())
    return err;

  std::lock_guard<std::mutex> lock(jitMutex_);
  if (jitDevice_)
    return success();

  // Query number of compute units from the device
  M::ErrorOr<int> numNsp = getAttribute(Attribute::MULTIPROCESSOR_COUNT);
  if (numNsp.isError()) {
    return Error("QAICDevice::ensureJitDevice: "
                 "failed to get MULTIPROCESSOR_COUNT: " +
                 std::string(numNsp.getError()));
  }

  // Create JIT device with default configuration. The device name has to be
  // unique within the process
  std::string deviceName = "q" + std::to_string(static_cast<int>(qid_));
  QAicDeviceSpec_t spec = {
      .numComputeUnits = static_cast<uint32_t>(numNsp.get()),
      .ddrMemInMB = kJitDefaultDdrMemMB,
      .qid = qid_,
      .sysTimeoutMilliSec = qaicTimeoutMsFromEnv(),
      .deviceName = deviceName.c_str(),
  };

  QStatus status =
      driver_.qaicJitDeviceCreate(qaicContext_, &spec, &jitDevice_);
  if (status != QS_SUCCESS) {
    return Error("QAICDevice::ensureJitDevice: failed to create JIT device: " +
                 std::string(QStatusToString(status)));
  }

  // Create the one shared JIT stream for this device. Only the first stream
  // to receive a Submit call is functional on QAIC hardware; all others
  // accept submissions but never execute. We create it here (device-level)
  // so every InferenceSession borrows the same stream and never creates a
  // second one.
  QAicJitStreamProperties_t streamProps = {.reserved = 0};
  status = driver_.qaicJitStreamCreate(jitDevice_, &jitStream_, &streamProps);
  if (status != QS_SUCCESS) {
    driver_.qaicJitDeviceFree(jitDevice_);
    jitDevice_ = nullptr;
    return Error("QAICDevice::ensureJitDevice: failed to create JIT stream: " +
                 std::string(QStatusToString(status)));
  }
  return success();
}

std::optional<JitBufferLookup> QAICDevice::lookupJitBuffer(void *ptr) const {
  std::optional<AddressRangeLookupResult> result;
  {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    result = deviceAllocator_.lookup(reinterpret_cast<uintptr_t>(ptr));
  }
  if (!result)
    return std::nullopt;

  // `remaining` runs to the end of the whole chunk. MAX's MemoryManager grows
  // one chunk to (nearly) the whole DDR budget and sub-allocates every tensor
  // inside it, handing the kernel an interior pointer. Reporting the chunk tail
  // makes a dispatch map [offset, chunkEnd) — far past the
  // tensor — and the per-CB sum of those maps overflows the per-NSP VA window.
  // If `ptr` is an allocation base the MemoryManager knows, clamp the reported
  // size to that tensor's exact extent; otherwise fall back to the chunk end.
  // Queried without `allocatorMutex_` held: allocatedSize takes the manager
  // lock, and chunk allocation takes the two locks in the opposite order.
  uint64_t size = result->offset + result->remaining;
  if (size_t subSize = allocatedSize(ptr))
    size = std::min<uint64_t>(size, result->offset + subSize);

  return JitBufferLookup{reinterpret_cast<QAicBuf *>(result->handle),
                         result->offset, size};
}

ErrorOr<QAicBuf *> QAICDevice::acquireDdrBuffer(size_t size) const {
  {
    std::lock_guard<std::mutex> lock(retiredBuffersMutex_);
    auto it = retiredBuffers_.find(size);
    if (it != retiredBuffers_.end() && !it->second.empty()) {
      QAicBuf *buf = it->second.back();
      it->second.pop_back();
      return buf;
    }
  }

  QAicBufSpec_t spec = {
      .type = QAIC_BUFFER_TYPE_DEV_DDR,
      .ioType = QAIC_DEV_BUF_IO_RW,
      .size = size,
      .align = 128, // HVX alignment
      .computeUnitBitMap = ~0ULL,
  };
  QAicBuf *buf = nullptr;
  QStatus status = driver_.qaicJitDeviceBufferAlloc(jitDevice_, &spec, &buf);
  if (status != QS_SUCCESS)
    return Error("QAICDevice::acquireDdrBuffer: failed to allocate DDR "
                 "buffer: " +
                 std::string(QStatusToString(status)));
  return buf;
}

void QAICDevice::releaseDdrBuffer(QAicBuf *buf, size_t size) const {
  // DRAGONFLY_RETAIN_BUFFERS=0 restores real frees.
  static const bool retain = [] {
    const char *v = std::getenv("DRAGONFLY_RETAIN_BUFFERS");
    return !v || std::strcmp(v, "0") != 0;
  }();
  if (!retain) {
    (void)driver_.qaicJitBufferFree(buf);
    return;
  }
  // A size-0 buffer is deliberately leaked; see retiredBuffers_.
  if (size == 0)
    return;
  std::lock_guard<std::mutex> lock(retiredBuffersMutex_);
  retiredBuffers_[size].push_back(buf);
}

ErrorOrSuccess QAICDevice::chunkAlloc(void **ptr, size_t byteSize,
                                      bool isHost) {
  // Host allocations use standard malloc
  if (isHost) {
    *ptr = std::malloc(byteSize);
    if (!*ptr)
      return Error("Failed to allocate host memory");
    std::lock_guard<std::mutex> lock(hostRangesMutex_);
    hostRanges_[reinterpret_cast<uintptr_t>(*ptr)] = byteSize;
    return success();
  }

  // Device allocations use JIT DDR buffers.
  // This enables CUDA-style DeviceBuffer: the returned pointer is actually
  // a QAicBuf* which can be looked up later for kernel execution.
  if (auto err = ensureJitDevice(); err.isError())
    return err;

  ErrorOr<QAicBuf *> ddrBufOr = acquireDdrBuffer(byteSize);
  if (ddrBufOr.isError())
    return ddrBufOr.takeError();
  QAicBuf *ddrBuf = ddrBufOr.get();

  // Assign a virtual address range for this buffer. The returned address
  // becomes the device pointer; sub-allocations are offsets from it.
  std::optional<uint64_t> addr;
  {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    addr = deviceAllocator_.alloc(ddrBuf, byteSize);
  }
  if (!addr)
    return Error("QAICDevice::chunkAlloc: address space exhausted");

  *ptr = reinterpret_cast<void *>(*addr);
  return success();
}

ErrorOrSuccess QAICDevice::chunkFree(void *ptr, bool isHost) {
  if (!ptr)
    return Error("QAICDevice::chunkFree: device pointer is null");

  // Host allocations use standard free
  if (isHost) {
    {
      std::lock_guard<std::mutex> lock(hostRangesMutex_);
      hostRanges_.erase(reinterpret_cast<uintptr_t>(ptr));
    }
    std::free(ptr);
    return success();
  }

  std::optional<AddressRangeLookupResult> result;
  {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    result = deviceAllocator_.lookup(reinterpret_cast<uintptr_t>(ptr));
    if (!result)
      return Error("QAICDevice::chunkFree: device pointer not found "
                   "(cannot free unknown pointer)");
    deviceAllocator_.free(reinterpret_cast<uintptr_t>(ptr));
  }

  // chunkAlloc hands out only base pointers, so `remaining` is the full size.
  releaseDdrBuffer(reinterpret_cast<QAicBuf *>(result->handle),
                   result->remaining);
  return success();
}

bool QAICDevice::isPinnedHostRange(const void *ptr, size_t byteSize) const {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard<std::mutex> lock(hostRangesMutex_);
  auto it = hostRanges_.upper_bound(addr);
  if (it == hostRanges_.begin())
    return false;
  --it;
  return addr + byteSize <= it->first + it->second;
}

ErrorOr<Device::MemInfo> QAICDevice::getMemoryInfo() const {
  // Once the JIT device exists the runtime owns the DDR, and the device-level
  // query reports none of it free.
  {
    std::lock_guard<std::mutex> lock(jitMutex_);
    if (jitDevice_) {
      int64_t freeKB = 0;
      int64_t totalKB = 0;
      QStatus status = driver_.qaicJitDeviceGetAttribute(
          jitDevice_, DEV_ATTR_FREE_DDR_KB, &freeKB);
      if (status == QS_SUCCESS)
        status = driver_.qaicJitDeviceGetAttribute(
            jitDevice_, DEV_ATTR_TOTAL_DDR_KB, &totalKB);
      if (status != QS_SUCCESS)
        return qaicStatusToError(status, "qaicJitDeviceGetAttribute");
      Device::MemInfo memInfo;
      memInfo.free = static_cast<size_t>(freeKB) * 1024;
      memInfo.total = static_cast<size_t>(totalKB) * 1024;
      return memInfo;
    }
  }

  QResourceInfo resourceInfo;
  QStatus status = driver_.qaicGetResourceInfo(qid_, &resourceInfo);
  if (status != QS_SUCCESS)
    return qaicStatusToError(status, "qaicGetResourceInfo");

  Device::MemInfo memInfo;
  // QAIC reports memory in KB, convert to bytes
  memInfo.total = resourceInfo.dramTotal * 1024;
  memInfo.free = resourceInfo.dramFree * 1024;

  return memInfo;
}

ErrorOr<size_t> QAICDevice::maxSingleAllocationSize() const {
  ErrorOr<Device::MemInfo> infoOr = getMemoryInfo();
  if (infoOr.isError())
    return infoOr.takeError();
  return qaicMaxSingleAllocationSize(infoOr.get().total);
}

ErrorOr<void *> QAICDevice::getCurrentDriverContext() const {
  // QAIC doesn't have a thread-local context like CUDA
  // Return nullptr to indicate no context
  return static_cast<void *>(nullptr);
}

ErrorOrSuccess QAICDevice::setCurrentDriverContext(void *ctx) {
  // QAIC doesn't have thread-local context
  return success();
}

ErrorOr<std::string> QAICDevice::getArchNamePrimary() {
  ErrorOr<const QAICDriver &> driverOr = QAICDriver::get();
  if (driverOr.isError())
    return driverOr.takeError();

  std::array<QID, 8> devices;
  uint32_t numDevices = 0;
  QStatus status =
      driverOr->qaicGetDeviceIds(QAicDeviceType::QAIC_DEVICE_TYPE_DEFAULT,
                                 devices.size(), devices.data(), &numDevices);
  if (status != QS_SUCCESS)
    return qaicStatusToError(status, "qaicGetDeviceIds");

  if (numDevices == 0)
    return Error("No QAIC devices found");

  QDevInfo devInfo;
  status = driverOr->qaicGetDeviceInfo(devices[0], &devInfo);
  if (status != QS_SUCCESS)
    return qaicStatusToError(status, "qaicGetDeviceInfo");

  // The Mojo stdlib consumes these as "qaic:aic080", "qaic:aic100", or
  // "qaic:aic200".
  return devInfoToArch(devInfo);
}

/*static*/ ErrorOr<int> QAICDevice::numberOfGPUs() {
  auto idsOr = getVisibleDeviceIds();
  if (idsOr.isError())
    return idsOr.takeError();
  return static_cast<int>(idsOr->size());
}

/*static*/ ErrorOr<llvm::SmallVector<QID, 16>>
QAICDevice::getVisibleDeviceIds() {
  ErrorOr<const QAICDriver &> driverOr = QAICDriver::get();
  if (driverOr.isError())
    return driverOr.takeError();

  std::array<QID, 256> ids;
  uint32_t numDevices = 0;
  QStatus status =
      driverOr->qaicGetDeviceIds(QAicDeviceType::QAIC_DEVICE_TYPE_DEFAULT,
                                 ids.size(), ids.data(), &numDevices);
  if (status != QS_SUCCESS)
    return qaicStatusToError(status, "qaicGetDeviceIds");

  return llvm::SmallVector<QID, 16>(ids.begin(), ids.begin() + numDevices);
}

/*static*/ ErrorOr<QAICDevice &> QAICDevice::get(int id) {
  // Device list type for static storage
  using DeviceList = std::vector<QAICDevice *>;

  // On first call initialize devices and err. devices is only set if there was
  // no error during setup.
  static std::mutex mu;
  static std::unique_ptr<DeviceList> devices;
  static const ErrorOrSuccess err = [&]() -> ErrorOrSuccess {
    auto idsOr = getVisibleDeviceIds();
    if (idsOr.isError())
      return idsOr.takeError();
    devices = std::make_unique<DeviceList>(idsOr->size(), nullptr);
    return success();
  }();

  // If we did get an error during setup, skip accessing the device and forward
  // the error.
  if (err.isError())
    return Error(err.getError());

  assert(devices != nullptr);

  // Validate device ID is in valid range
  if (id < 0 || static_cast<size_t>(id) >= devices->size()) {
    return Error(
        llvm::formatv("Invalid QAIC device ID: {0} (valid range: 0-{1})", id,
                      devices->size() - 1));
  }

  // Get or initialize the Device object.
  std::lock_guard<std::mutex> lock(mu);
  QAICDevice *device = (*devices)[id];
  if (device == nullptr) {
    ErrorOr<const QAICDriver &> driverOr = QAICDriver::get();
    if (driverOr.isError())
      return driverOr.takeError();

    // Map logical index to physical QID via the visible device list.
    auto idsOr = getVisibleDeviceIds();
    if (idsOr.isError())
      return idsOr.takeError();

    QID qid = (*idsOr)[id];

    // Get device info to populate memory info
    QDevInfo devInfo;
    QStatus status = driverOr->qaicGetDeviceInfo(qid, &devInfo);
    if (status != QS_SUCCESS)
      return qaicStatusToError(status, "qaicGetDeviceInfo");

    // Use 256-byte alignment for QAIC (can be tuned later)
    size_t allocAlignment = 256;

    int nspCount = static_cast<int>(devInfo.devData.resourceInfo.nspTotal);

    auto arch = devInfoToArch(devInfo);
    if (arch.isError())
      return arch.takeError();

    std::string deviceName = llvm::formatv("qaic:{0}", qid);
    device = new QAICDevice(*driverOr, id, qid, deviceName, Device::MemInfo(),
                            allocAlignment, nspCount, devInfo, *arch);

    // Once the Device has been created, remember it in the devices list.
    (*devices)[id] = device;
  }
  return *device;
}

ErrorOr<DeviceContextRef> QAICDevice::createContext() {
  return QAICDeviceContextRef::create(*this);
}

// ===== QAICDeviceContext ===== //

// Leaked deliberately: a context destroyed during static destruction would
// otherwise reach an already-destroyed container.
static std::mutex &liveContextsMutex() {
  static std::mutex *m = new std::mutex();
  return *m;
}

using ContextSet = llvm::SmallPtrSet<const QAICDeviceContext *, 8>;

static ContextSet &liveContexts() {
  static ContextSet *s = new ContextSet();
  return *s;
}

// Address-window slots held by constructed contexts. Guarded by
// liveContextsMutex().
static llvm::SmallDenseSet<uint32_t, 8> &usedVaSlots() {
  static auto *s = new llvm::SmallDenseSet<uint32_t, 8>();
  return *s;
}

uint32_t QAICDeviceContext::acquireVaSlot() {
  constexpr uint64_t numSlots =
      (UINT64_MAX - kContextAllocBase) / kContextWindowBytes;
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  for (uint32_t slot = 0; slot < numSlots; ++slot)
    if (usedVaSlots().insert(slot).second)
      return slot;
  llvm::report_fatal_error("QAICDeviceContext: out of address windows");
}

void QAICDeviceContext::releaseVaSlot(uint32_t slot) {
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  usedVaSlots().erase(slot);
}

// The subset the profiler seam armed, so the disarm never touches a session
// started through qaic_start_profiling(). Both sets guarded by
// liveContextsMutex().
static ContextSet &seamArmedContexts() {
  static ContextSet *s = new ContextSet();
  return *s;
}

// Process-wide, not per context: see QAICDeviceContext::kernelLaunchCount.
// Relaxed because nothing is ordered against it — a reader differences two
// reads taken while its own submissions are the only ones in flight.
static std::atomic<uint64_t> kernelLaunches{0};

uint64_t QAICDeviceContext::kernelLaunchCount() {
  return kernelLaunches.load(std::memory_order_relaxed);
}

void QAICDeviceContext::registerLive(const QAICDeviceContext *ctx) {
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  liveContexts().insert(ctx);
}

void QAICDeviceContext::unregisterLive(const QAICDeviceContext *ctx) {
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  liveContexts().erase(ctx);
  // The destructor stops its own handle; this only keeps the stop pass off a
  // freed pointer.
  seamArmedContexts().erase(ctx);
}

bool QAICDeviceContext::hasLiveContext() {
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  return !liveContexts().empty();
}

int QAICDeviceContext::startProfilingOnLiveContexts(const char *profilingDir) {
  // Held across the iteration so a concurrent destructor blocks in
  // unregisterLive() rather than freeing a context we are dereferencing.
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  int armed = 0;
  for (const QAICDeviceContext *ctx : liveContexts()) {
    // Counted so a mid-trace re-arm still reports success.
    if (seamArmedContexts().contains(ctx)) {
      ++armed;
      continue;
    }
    // A user session from qaic_start_profiling(); not ours to claim.
    if (ctx->isProfilingActive())
      continue;
    // TRACE is the per-dispatch Chrome-trace dump the transcoder consumes.
    if (auto err = ctx->startJitProfiling(
            /*profilingLevel=*/1, QAIC_PROFILING_INFERENCE_TRACE_TYPE,
            /*fileNamePrefix=*/nullptr, profilingDir);
        err.isError()) {
      llvm::errs()
          << "warning: dragonfly profiler failed to arm a device context: "
          << std::string(err.getError()) << "\n";
    } else {
      seamArmedContexts().insert(ctx);
      ++armed;
    }
  }
  return armed;
}

void QAICDeviceContext::stopProfilingOnLiveContexts() {
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  for (const QAICDeviceContext *ctx : seamArmedContexts()) {
    if (!ctx->isProfilingActive())
      continue;
    if (auto err = ctx->stopJitProfiling(); err.isError())
      llvm::errs()
          << "warning: dragonfly profiler failed to stop a device context: "
          << std::string(err.getError()) << "\n";
  }
  seamArmedContexts().clear();
}

QAICDeviceContext::QAICDeviceContext(QAICDevice &device)
    : DeviceContext(device, TypeID::get<QAICDeviceContext>()),
      driver_(device.driver()), vaSlot_(acquireVaSlot()),
      contextAllocator_(windowBase(vaSlot_), kContextWindowBytes) {
  // Deliberately empty. Both the JIT context
  // and the JIT device are created lazily (ensureContext() /
  // ensureJitDevice()), on the first operation that actually needs them.
  //
  // MAX serve runs in a multi-process manner. There's a main coordinator
  // process, which uses QAICDeviceContext to get information about the devices,
  // but otherwise doesn't use the device. Model execution is done on a separate
  // process, which launches the kernels. This allocates QAICDevice and reserves
  // all the memory on the device. Also important is that calling
  // qaicCreateContext reinitializes device state, which can corrupt the
  // behavior of any in-progress kernels.

  registerLive(this);

  // Raised here rather than at lazy JIT bring-up (ensureJitInitialized):
  // arming re-enters this context through startJitProfiling(), which wedges the
  // device queue under an in-flight operation, and construction is quiescent.
  // The cost is eager JIT bring-up, only under a profiling opt-in.
  M::Profiling::activatePendingTrace();
}

QAICDeviceContext::~QAICDeviceContext() {
  // First, so the profiler seam never arms a context being torn down.
  unregisterLive(this);

  // Stop profiling if active (must be done before releasing JIT device)
  if (EndedProfilingSession session = endProfilingSession(); session.handle) {
    driver_.qaicJitProfilingStop(session.handle);
    releaseSessionPrintNames(session.printNameGeneration);
    // Best-effort at teardown, like the stop itself.
    (void)writeLaunchLog(session);
  }

  // Wait for any submissions that haven't completed yet, before we tear
  // down the stream and semaphore they refer to. Best-effort at teardown
  // — ignore wait errors so we don't leak resources on an error path.
  (void)drainPendingJit();

  // Per-collective and per-submission semaphore pools: free every semaphore
  // that survived the final drain — the deferred-free staging (retiredSems_)
  // plus any current window semaphores the last recycle did not rotate. Unlike
  // monoSem_ (bound to the shared functional stream and deliberately leaked),
  // these are per-operation semaphores, so freeing them at teardown is the
  // memory cleanup this design relies on. The context is fully drained here
  // (drainPendingJit above waited out all submitted work and no new work can
  // arrive), so this final free is safe.
  // Record-once teardown: retained command buffers, anything staged on
  // retiredCbs_, and the buffer reuse pool. Safe for the same reason as the
  // semaphore frees below -- the context is fully drained and nothing else
  // can be running against it here.
  for (auto &entry : retainedJitCbs_)
    freeRecordedCommandBuffers(entry.second);
  retainedJitCbs_.clear();
  freeRecordedCommandBuffers(retiredCbs_);
  retiredCbs_.clear();
  for (RetiringCbs &r : retiringCbs_)
    freeRecordedCommandBuffers(r.cbs);
  retiringCbs_.clear();
  for (auto &[size, bufs] : bufferPool_)
    for (auto *buf : bufs)
      QAICDevice::cast(device()).releaseDdrBuffer(buf, size);
  bufferPool_.clear();
  bufferPoolBytes_ = 0;

  for (auto *s : retiredSems_)
    driver_.qaicJitSemaphoreFree(s);
  retiredSems_.clear();
  for (auto *s : incRetiredSems_)
    driver_.qaicJitSemaphoreFree(s);
  incRetiredSems_.clear();
  for (const CollSem &c : collSemWindow_)
    driver_.qaicJitSemaphoreFree(c.sem);
  collSemWindow_.clear();
  if (fenceScratch_ != nullptr) {
    driver_.qaicJitBufferFree(fenceScratch_);
    fenceScratch_ = nullptr;
  }
  for (const ProducerSem &p : producerWindow_)
    driver_.qaicJitSemaphoreFree(p.sem);
  producerWindow_.clear();
  latestProducerSem_ = nullptr;

  // monoSem_ is intentionally not freed here. qaicJitSemaphoreFree interacts
  // with the shared jitStream_ in a way that corrupts subsequent
  // InferenceSession submissions on that stream, causing all-zeros output.
  // The per-session leak is one small opaque handle per destroyed session.
  monoSem_ = nullptr;

  // Borrows
  jitDevice_ = nullptr;
  jitStream_ = nullptr;
  qaicContext_ = nullptr;

  releaseVaSlot(vaSlot_);
}

const QAICDriver &QAICDeviceContext::qaicDriver() const { return driver_; }

uint32_t QAICDeviceContext::nspCount() const {
  return static_cast<uint32_t>(QAICDevice::cast(device()).nspCount);
}

// DeviceBuffer copies implementations
ErrorOrSuccess QAICDeviceContext::enqueueCopyToDevice(void *dst,
                                                      const void *src,
                                                      size_t byteSize) {
  if (!src) {
    return Error("QAICDeviceContext::enqueueCopyToDevice: src is null");
  }

  // Note: without asyncHostCopies() this path does NOT wait for running
  // kernels. If the caller overwrites a buffer that a running kernel is still
  // reading, they must call synchronize() first themselves. Always waiting
  // here would serialize the small staging copies that _call_with_pack_npu
  // issues for every kernel call, which would kill async overlap.

  // Look up the QAicBuf* from device pointer via lookupJitBuffer
  // This handles both exact chunk pointers and sub-region offsets
  auto lookup = lookupJitBuffer(dst);
  if (!lookup) {
    return Error("QAICDeviceContext::enqueueCopyToDevice: "
                 "device pointer not found in JIT buffer map");
  }

  // The write lands immediately, so it waits only for what still uses dst:
  // submissions that referenced it, and deferred copies that read dst or write
  // the host source. Fresh staging buffers pass straight through.
  if (asyncHostCopies()) {
    if (auto err = flushPendingD2HTouching({lookup->ddrBuffer}, src, byteSize))
      return err;
    if (auto err = waitForBufferIdle(lookup->ddrBuffer))
      return err;
  }

  QData srcData = {
      .size = byteSize,
      .data = const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(src)),
  };
  QStatus status = driver_.qaicJitDeviceBufferCopy(
      lookup->ddrBuffer, &srcData, Q_DIR_TO_DEV, lookup->offset);
  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::enqueueCopyToDevice: "
                 "failed to copy to device: " +
                 std::string(QStatusToString(status)));
  }
  return success();
}

ErrorOrSuccess QAICDeviceContext::enqueueCopyFromDevice(void *dst,
                                                        const void *src,
                                                        size_t byteSize) {
  if (!dst) {
    return Error("QAICDeviceContext::enqueueCopyFromDevice: dst is null");
  }

  // Look up the QAicBuf* from device pointer via lookupJitBuffer
  // This handles both exact chunk pointers and sub-region offsets
  auto lookup = lookupJitBuffer(const_cast<void *>(src));
  if (!lookup) {
    return Error("QAICDeviceContext::enqueueCopyFromDevice: "
                 "device pointer not found in JIT buffer map");
  }

  // A pinned destination may only be read after an event or synchronize(),
  // as on other devices, so the copy can wait until then and follow only the
  // work submitted before it. Pageable destinations are read on return.
  if (asyncHostCopies() &&
      QAICDevice::cast(device()).isPinnedHostRange(dst, byteSize)) {
    std::lock_guard<std::mutex> d2hLock(d2hMutex_);
    PendingD2H p{lookup->ddrBuffer, lookup->offset, byteSize, dst, 0, 0, 0};
    {
      std::lock_guard<std::mutex> lock(submitMutex_);
      p.submitNumber = nextSubmitNumber_;
      p.collId = pendingCollWaitId_;
    }
    p.seq = ++lastD2HSeq_;
    pendingD2H_.push_back(p);
    return success();
  }

  // The host reads device memory directly here, so we must first wait
  // for any running kernels to finish — otherwise we might read a buffer
  // that a kernel is still in the middle of writing to.
  if (auto err = drainPendingJit(); err.isError())
    return err;

  // Copy from device DDR to host using JIT API with offset
  QData dstData = {
      .size = byteSize,
      .data = reinterpret_cast<uint8_t *>(dst),
  };
  QStatus status = driver_.qaicJitDeviceBufferCopy(
      lookup->ddrBuffer, &dstData, Q_DIR_FROM_DEV, lookup->offset);
  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::enqueueCopyFromDevice: "
                 "failed to copy from device: " +
                 std::string(QStatusToString(status)));
  }

  return success();
}

ErrorOrSuccess QAICDeviceContext::enqueueSetMemory(void *dst, size_t byteSize,
                                                   uint64_t val,
                                                   size_t valSize) {

  if (valSize == 0 || valSize > 8) {
    return Error("QAICDeviceContext::enqueueSetMemory: invalid valSize");
  }

  // Note: see enqueueCopyToDevice — without asyncHostCopies() this path does
  // not wait for running kernels. Callers overwriting a buffer that a running
  // kernel is reading must call synchronize() first.

  // Look up the JIT buffer - QAIC device pointers are opaque handles
  // (QAicBuf*), not CPU-accessible addresses, so we must use the JIT API for
  // data transfer.
  auto lookup = lookupJitBuffer(dst);
  if (!lookup) {
    return Error("QAICDeviceContext::enqueueSetMemory: device pointer "
                 "not found in JIT buffer map");
  }

  if (asyncHostCopies()) {
    if (auto err = flushPendingD2HTouching({lookup->ddrBuffer}))
      return err;
    if (auto err = waitForBufferIdle(lookup->ddrBuffer))
      return err;
  }

  // Allocate temporary host buffer and fill with the pattern
  uint8_t init = valSize == 1 ? static_cast<uint8_t>(val) : 0;
  std::vector<uint8_t> hostBuffer(byteSize, init);
  if (valSize != 1) {
    size_t numElements = byteSize / valSize;
    for (size_t i = 0; i < numElements; ++i) {
      std::memcpy(hostBuffer.data() + i * valSize, &val, valSize);
    }
  }

  // Copy from host to device DDR using JIT API with offset
  QData srcData = {
      .size = byteSize,
      .data = hostBuffer.data(),
  };
  QStatus status = driver_.qaicJitDeviceBufferCopy(
      lookup->ddrBuffer, &srcData, Q_DIR_TO_DEV, lookup->offset);
  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::enqueueSetMemory: "
                 "failed to copy pattern to device: " +
                 std::string(QStatusToString(status)));
  }

  return success();
}

// Helper function to check if data is an ELF binary
static bool isElfBinary(StringRef data) {
  // ELF magic bytes: 0x7F 'E' 'L' 'F'
  return data.size() >= 4 && data[0] == 0x7F && data[1] == 'E' &&
         data[2] == 'L' && data[3] == 'F';
}

// DeviceFunction loading
ErrorOr<DeviceFunctionRef>
QAICDeviceContext::loadFunction(StringRef moduleName, StringRef functionName,
                                StringRef code, StringRef debugLevel,
                                int32_t optimizationLevel) {

  // QAIC only supports ELF binaries (compiled Hexagon kernels from Mojo).
  // This enables CUDA/HIP-style workflow: compile_function -> enqueue_function.
  if (!isElfBinary(code)) {
    return Error("QAIC loadFunction requires ELF binary data. "
                 "Use compile_function to compile Mojo kernels.");
  }

  return loadJitFunction(functionName, code.data(), code.size());
}

ErrorOr<DeviceFunctionRef> QAICDeviceContext::loadFunctionWithDebugName(
    StringRef moduleName, StringRef functionName, StringRef code,
    StringRef debugLevel, int32_t optimizationLevel, StringRef debugName) {

  // QAIC only supports ELF binaries (compiled Hexagon kernels from Mojo).
  if (!isElfBinary(code)) {
    return Error("QAIC loadFunction requires ELF binary data. "
                 "Use compile_function to compile Mojo kernels.");
  }

  return loadJitFunction(functionName, code.data(), code.size(), debugName);
}

// Synchronization - stub implementations
ErrorOr<DeviceStreamRef> QAICDeviceContext::stream() const {
  return Error("QAICDeviceContext::stream not yet implemented");
}

ErrorOrSuccess QAICDeviceContext::streamPriorityRange(int *leastPriority,
                                                      int *greatestPriority) {
  return Error("QAICDeviceContext::streamPriorityRange not yet implemented");
}

ErrorOrSuccess QAICDeviceContext::synchronize() {
  // Wait for every async kernel we've submitted to finish, and release
  // the resources they were holding.
  if (auto err = drainPendingJit(); err.isError())
    return err;

  return success();
}

ErrorOr<DeviceEventRef> QAICDeviceContext::enqueueEvent() {
  if (!asyncHostCopies())
    return eventCreate(false);
  // A stream-position event needs no SDK event object.
  auto event = QAICDeviceEventRef::create(QAICDevice::cast(device()), driver_,
                                          /*event=*/nullptr);
  event->record(*this, currentPosition());
  return event;
}

ErrorOrSuccess QAICDeviceContext::enqueueEvent(const DeviceEvent &event) {
  if (!asyncHostCopies())
    RETURN_ERROR("Unimplemented for QAIC devices");
  QAICDeviceEvent::cast(event).record(*this, currentPosition());
  return success();
}

ErrorOr<DeviceEventRef> QAICDeviceContext::eventCreate(bool enableTiming) {
  if (auto err = ensureContext(); err.isError()) {
    return err.takeError();
  }

  QAicEvent *event = nullptr;
  QStatus status = driver_.qaicCreateEvent(
      qaicContext_, &event,
      QAIC_EVENT_DEVICE_COMPLETE, // Event completion type
      nullptr,                    // callback
      nullptr                     // userData
  );

  if (status != QS_SUCCESS) {
    return qaicStatusToError(status, "qaicCreateEvent");
  }

  QAICDevice &qaicDevice = QAICDevice::cast(device());
  return QAICDeviceEventRef::create(qaicDevice, driver_, event);
}

ErrorOrSuccess QAICDeviceContext::enqueueWaitFor(DeviceEvent &event) {
  if (asyncHostCopies()) {
    // A stream-position event: this stream already follows its own events,
    // and waiting for everything the recording device has queued covers the
    // event's position.
    QAICDeviceContext *recorder = QAICDeviceEvent::cast(event).recorder();
    if (recorder == nullptr || recorder == this)
      return success();
    return enqueueWaitFor(*recorder);
  }
  // QAIC exposes no device-side event wait: events are placeholders
  // (enqueueEvent and QAICDeviceEvent::synchronize are no-ops) and a context's
  // work is FIFO-ordered, drained host-side. Mirror
  // enqueueWaitFor(DeviceContext&) with a host-side barrier — draining this
  // context completes any work submitted before this wait (including whatever
  // recorded `event` on the single per-device stream) before this context
  // enqueues anything that consumes it. Conservative (serializes), but correct
  // for the single-stream model; a true event wait is a future optimization.
  (void)event;
  return synchronize();
}

ErrorOrSuccess QAICDeviceContext::enqueueWaitFor(DeviceContext &ctx) {
  // Cross-device ordering for multi-device graphs (e.g. replicating dev0's
  // activation to the other ranks, gathering the result back). QAIC has no
  // exposed device-side cross-context wait and P2P between SoCs is
  // unavailable, so fall back to a host-side barrier: drain the other
  // context's submitted work before this context enqueues anything that
  // consumes it. The QCCL collective fences itself (qccl_comms), so this
  // never sits inside a collective rendezvous and cannot deadlock it.
  if (&ctx == this)
    return success();
  const QAICDeviceContext &other = QAICDeviceContext::cast(ctx);
  if (!asyncHostCopies() || QAICDevice::cast(other.device()).qid() ==
                                QAICDevice::cast(device()).qid())
    return ctx.synchronize();

  // With stream-ordered host copies, a small copy between the two devices'
  // scratch buffers orders this stream after everything the other has queued
  // on its main stream, without a host wait; a collective still running on the
  // other device is not covered. The copy is ordered on both streams, so it
  // also orders the other stream after this one's queued work, which callers
  // never rely on.
  {
    std::scoped_lock<std::mutex, std::mutex> lock(submitMutex_,
                                                  other.submitMutex_);
    auto it = fencedFrom_.find(&other);
    if (it != fencedFrom_.end() && it->second == other.nextSubmitNumber_)
      return success();
  }
  // Either direction orders both streams; copying from the lower device id
  // keeps every pair's copies going the same way.
  const bool fromThis =
      QAICDevice::cast(device()).qid() < QAICDevice::cast(other.device()).qid();
  const QAICDeviceContext &src = fromThis ? *this : other;
  const QAICDeviceContext &dst = fromThis ? other : *this;
  auto srcOr = src.fenceScratch();
  if (srcOr.isError())
    return srcOr.takeError();
  auto dstOr = dst.fenceScratch();
  if (dstOr.isError())
    return dstOr.takeError();
  auto copyOr = submitOrderedD2D(src, *srcOr, 0, dst, *dstOr, 0,
                                 /*byteSize=*/4, /*srcFromCollective=*/false);
  if (copyOr.isError())
    return copyOr.takeError();
  std::lock_guard<std::mutex> lock(submitMutex_);
  fencedFrom_[&other] = fromThis ? copyOr->second : copyOr->first;
  return success();
}

ErrorOr<DeviceTimerRef> QAICDeviceContext::startTimer() {
  // Create a timer with the current time
  auto startTime = std::chrono::high_resolution_clock::now();
  return QAICDeviceTimerRef::create(*this, startTime);
}

ErrorOr<std::chrono::nanoseconds>
QAICDeviceContext::stopTimer(const DeviceTimer &timer) {
  // QAIC kernel dispatch is async (enqueued to the device command queue), so
  // the end timestamp must be taken after the timed region's work actually
  // completes on-device, not after the host finishes enqueuing it -- mirrors
  // CUDADeviceContext::stopTimer's cuEventSynchronize on a stream-ordered stop
  // event. Without this, elapsed time collapses to host-side enqueue
  // overhead, independent of the enqueued work's actual size.
  if (auto err = drainPendingJit(); err.isError())
    return err.takeError();

  // Get the elapsed time since the timer started
  const QAICDeviceTimer &qaicTimer = QAICDeviceTimer::cast(timer);
  auto endTime = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
      endTime - qaicTimer.startTime());
  return duration;
}

// Memory management implementations
ErrorOr<Device::MemInfo> QAICDeviceContext::getDeviceMemoryInfo() const {
  // Delegate to device's getMemoryInfo
  return device().getMemoryInfo();
}

ErrorOrSuccess QAICDeviceContext::memAlloc(void **ptr, size_t byteSize,
                                           Device::AllocMode mode) {
  if (!ptr) {
    return Error("QAICDeviceContext::memAlloc: ptr is null");
  }

  // Host allocations use standard malloc
  if (mode == Device::AllocMode::HOST) {
    return device().chunkAlloc(ptr, byteSize, true);
  }

  // SYNC and ASYNC modes both allocate DDR buffers via JIT API
  // This enables CUDA-style memory model: device memory with explicit copies
  if (auto err = ensureJitInitialized(); err.isError()) {
    return err;
  }

  // Load phase (no dispatch recorded yet): pack small allocations (weights)
  // into shared slabs; see packedSubs_.
  if (kPackLoadAllocs && !packSealed_.load(std::memory_order_acquire)) {
    ErrorOr<void *> packed = packedAlloc(byteSize);
    if (packed.isError())
      return packed.takeError();
    if (packed.get()) {
      *ptr = packed.get();
      return success();
    }
  }

  // Serve an exact-size match from the pool of retired freed buffers, so the
  // tensor keeps a stable QAicBuf identity across executes.
  auto serveFrom = [&](QAicBuf *buf) -> ErrorOrSuccess {
    std::optional<uint64_t> addr;
    {
      std::lock_guard<std::mutex> lock(allocatorMutex_);
      addr = contextAllocator_.alloc(buf, byteSize);
    }
    if (!addr)
      return Error("QAICDeviceContext::memAlloc: address space exhausted");
    *ptr = reinterpret_cast<void *>(*addr);
    return success();
  };
  {
    QAicBuf *pooled = nullptr;
    {
      std::lock_guard<std::mutex> lock(allocatorMutex_);
      auto it = bufferPool_.find(byteSize);
      if (it != bufferPool_.end() && !it->second.empty()) {
        pooled = it->second.back();
        it->second.pop_back();
        bufferPoolBytes_ -= byteSize;
      }
    }
    if (pooled)
      return serveFrom(pooled);
  }

  // The host runs ahead of the device, so a large buffer freed moments ago
  // (a prefill intermediate in an `ops.cond` branch, which the graph's static
  // plan does not reuse across layers) is not retired yet, and taking fresh
  // DDR for each layer exhausts the device. Reuse it now, as a stream-ordered
  // allocator does. Small buffers (decode) wait for retirement as before.
  if (byteSize >= kReuseParkedMinBytes)
    if (QAicBuf *parked = takeParkedBufferOfSize(byteSize))
      return serveFrom(parked);

  ErrorOr<QAicBuf *> ddrBufOr =
      QAICDevice::cast(device()).acquireDdrBuffer(byteSize);
  if (ddrBufOr.isError())
    return ddrBufOr.takeError();
  QAicBuf *ddrBuf = ddrBufOr.get();

  // Assign a virtual address range for this buffer. The returned address
  // becomes the device pointer; sub-allocations are offsets from it.
  std::optional<uint64_t> addr;
  {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    addr = contextAllocator_.alloc(ddrBuf, byteSize);
  }
  if (!addr)
    return Error("QAICDeviceContext::memAlloc: address space exhausted");

  *ptr = reinterpret_cast<void *>(*addr);
  return success();
}

ErrorOrSuccess QAICDeviceContext::memFree(void *ptr, Device::FreeKind kind) {
  if (!ptr) {
    return success(); // Freeing null is a no-op
  }

  // QAIC has no wrap primitive, so nothing can produce a wrapped pointer.
  if (kind == Device::FreeKind::WRAPPED) {
    return Error("QAICDeviceContext::memFree: WRAPPED memory is not supported");
  }

  // Host allocations use standard free
  if (kind == Device::FreeKind::HOST) {
    return device().chunkFree(ptr, true);
  }

  // Only a context that packed something can own a packed pointer.
  if (packCount_.load(std::memory_order_acquire) != 0 &&
      packedFree(reinterpret_cast<uintptr_t>(ptr)))
    return success();

  std::optional<AddressRangeLookupResult> result;
  {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    result = contextAllocator_.lookup(reinterpret_cast<uintptr_t>(ptr));
    if (!result)
      return Error("QAICDeviceContext::memFree: device pointer not found "
                   "(cannot free unknown pointer)");
    if (result->isView)
      return Error("QAICDeviceContext::memFree: cannot free a sub-buffer "
                   "view; free its parent allocation");
    // A root's views hold ranges in the same allocator. No DeviceBuffer view
    // can still be alive (views hold a parent reference, so they die before
    // the root's free reaches here), and in-flight command buffers keep the
    // QAicBuf alive via freedBuffers_ below, so the view ranges can be
    // released now.
    releaseSliceViewsLocked(result->handle);
    contextAllocator_.free(reinterpret_cast<uintptr_t>(ptr));
  }

  QAicBuf *ddrBuf = reinterpret_cast<QAicBuf *>(result->handle);
  // Pool-eligible only when this is the allocation's base pointer, where
  // `remaining` is the full allocation size.
  size_t size =
      result->offset == 0 ? static_cast<size_t>(result->remaining) : 0;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    freedBuffers_.push_back(
        {ddrBuf, nextSubmitNumber_, pendingCollWaitId_, size});
  }
  return success();
}

ErrorOr<void *> QAICDeviceContext::packedAlloc(size_t byteSize) {
  if (byteSize == 0 || byteSize > kPackMaxBytes)
    return static_cast<void *>(nullptr);
  std::lock_guard<std::mutex> plock(packMutex_);
  if (packSealed_.load(std::memory_order_acquire))
    return static_cast<void *>(nullptr);
  uint64_t off = (packSlabUsed_ + kPackAlign - 1) & ~(kPackAlign - 1);
  if (!packSlab_ || off + byteSize > kPackSlabBytes) {
    // The full slab stays alive while it has views; an empty one retires.
    if (packSlab_ && slabRefs_[packSlab_] == 0) {
      slabRefs_.erase(packSlab_);
      retireSlabLocked(packSlab_);
    }
    packSlab_ = nullptr;
    ErrorOr<QAicBuf *> slabOr =
        QAICDevice::cast(device()).acquireDdrBuffer(kPackSlabBytes);
    if (slabOr.isError())
      return slabOr.takeError();
    packSlab_ = slabOr.get();
    slabRefs_[packSlab_] = 0;
    packSlabUsed_ = 0;
    off = 0;
  }
  std::optional<uint64_t> addr;
  {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    addr = contextAllocator_.allocView(packSlab_, off, byteSize);
  }
  if (!addr)
    return Error("QAICDeviceContext::memAlloc: address space exhausted");
  packSlabUsed_ = off + byteSize;
  packedSubs_[*addr] = {packSlab_, off, byteSize};
  ++slabRefs_[packSlab_];
  ++packCount_;
  return reinterpret_cast<void *>(*addr);
}

bool QAICDeviceContext::packedFree(uint64_t addr) {
  std::lock_guard<std::mutex> plock(packMutex_);
  auto it = packedSubs_.find(addr);
  if (it == packedSubs_.end())
    return false;
  PackedSub sub = it->second;
  packedSubs_.erase(it);
  {
    // Drop this sub's slice views (registered against the slab handle) and
    // its own range. In-flight work keeps the slab alive: the slab itself
    // only retires through freedBuffers_ below, and its space is never
    // handed out again.
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    if (auto vit = sliceViews_.find(sub.slab); vit != sliceViews_.end()) {
      auto &views = vit->second;
      for (auto v = views.begin(); v != views.end();) {
        if (v->first.first >= sub.offset &&
            v->first.first < sub.offset + sub.size) {
          contextAllocator_.free(v->second);
          v = views.erase(v);
        } else {
          ++v;
        }
      }
      if (views.empty())
        sliceViews_.erase(vit);
    }
    contextAllocator_.free(addr);
  }
  if (--slabRefs_[sub.slab] == 0 &&
      (sub.slab != packSlab_ || packSealed_.load(std::memory_order_acquire))) {
    slabRefs_.erase(sub.slab);
    if (sub.slab == packSlab_)
      packSlab_ = nullptr;
    retireSlabLocked(sub.slab);
  }
  return true;
}

void QAICDeviceContext::retireSlabLocked(QAicBuf *slab) const {
  std::lock_guard<std::mutex> lock(submitMutex_);
  freedBuffers_.push_back(
      {slab, nextSubmitNumber_, pendingCollWaitId_, kPackSlabBytes});
}

void QAICDeviceContext::sealPacking() const {
  // Lock-free on purpose: the dispatch path may hold submitMutex_, which
  // packMutex_ precedes. A racing load-phase alloc may still pack; harmless.
  packSealed_.store(true, std::memory_order_release);
}

ErrorOr<void *> QAICDeviceContext::registerBufferSlice(void *parentPtr,
                                                       size_t byteOffset,
                                                       size_t byteSize) {
  // A view only carries meaning for a context allocation, which is the only
  // kind with a per-context VA range to carve one from. Host pointers and
  // chunk allocations keep today's plain-pointer behavior, as does a
  // zero-size view, which has no extent to preserve.
  std::lock_guard<std::mutex> lock(allocatorMutex_);
  auto parent =
      contextAllocator_.lookup(reinterpret_cast<uintptr_t>(parentPtr));
  if (!parent || byteSize == 0)
    return static_cast<char *>(parentPtr) + byteOffset;

  // The parent may itself be a view; its lookup already reports offsets
  // relative to the root allocation, so the absolute offsets compose here.
  if (byteOffset + byteSize > parent->remaining)
    return Error(llvm::formatv(
        "QAICDeviceContext::registerBufferSlice: sub-buffer [{0}, {1}) "
        "exceeds the {2} bytes remaining in its parent allocation",
        byteOffset, byteOffset + byteSize, parent->remaining));

  const uint64_t absOffset = parent->offset + byteOffset;
  auto key = std::make_pair(absOffset, static_cast<uint64_t>(byteSize));
  auto &views = sliceViews_[parent->handle];
  if (auto it = views.find(key); it != views.end())
    return reinterpret_cast<void *>(it->second);

  auto addr = contextAllocator_.allocView(parent->handle, absOffset, byteSize);
  if (!addr)
    return Error("QAICDeviceContext::registerBufferSlice: address space "
                 "exhausted");
  views[key] = *addr;
  return reinterpret_cast<void *>(*addr);
}

bool QAICDeviceContext::inAddressWindow(const void *ptr) const {
  auto addr = reinterpret_cast<uintptr_t>(ptr);
  uint64_t base = windowBase(vaSlot_);
  return addr >= base && addr - base < kContextWindowBytes;
}

ErrorOr<void *> QAICDevice::registerBufferSlice(void *parentPtr,
                                                size_t byteOffset,
                                                size_t byteSize) {
  // Held across the call so the owning context cannot be destroyed under it.
  std::lock_guard<std::mutex> lock(liveContextsMutex());
  for (const QAICDeviceContext *ctx : liveContexts()) {
    if (&ctx->device() != this || !ctx->inAddressWindow(parentPtr))
      continue;
    // Registered as const for the profiler seam; no context is const.
    return const_cast<QAICDeviceContext *>(ctx)->registerBufferSlice(
        parentPtr, byteOffset, byteSize);
  }
  return Device::registerBufferSlice(parentPtr, byteOffset, byteSize);
}

void QAICDeviceContext::releaseSliceViewsLocked(void *rootHandle) {
  auto it = sliceViews_.find(rootHandle);
  if (it == sliceViews_.end())
    return;
  for (const auto &[key, viewAddr] : it->second)
    contextAllocator_.free(viewAddr);
  sliceViews_.erase(it);
}

ErrorOrSuccess QAICDeviceContext::memCopyDtoD(DeviceBuffer &dst,
                                              DeviceBuffer &src,
                                              size_t srcByteOffset,
                                              size_t srcByteSize,
                                              bool /*crossStreamSync*/) {
  // Validate parameters
  size_t dstByteSize = dst.byteSize();
  assert(srcByteOffset + srcByteSize <= src.byteSize());
  assert(srcByteSize == dstByteSize);

  // The source and destination may live on different devices, so look each
  // buffer up in *its own* context. (For an intra-device copy srcCtx == *this.)
  QAICDeviceContext &dstCtx = *this;
  const QAICDeviceContext &srcCtx = QAICDeviceContext::cast(src.context());

  // Look up QAicBuf* for both buffers via lookupJitBuffer (handles sub-regions)
  auto dstLookup = dstCtx.lookupJitBuffer(dst.ptr());
  auto srcLookup = srcCtx.lookupJitBuffer(src.ptr());

  // Both buffers must be JIT DDR buffers - QAIC device pointers are opaque
  // handles (QAicBuf*), not CPU-accessible addresses, so memcpy would crash.
  if (!dstLookup) {
    return Error("QAICDeviceContext::memCopyDtoD: destination device pointer "
                 "not found in JIT buffer map");
  }
  if (!srcLookup) {
    return Error("QAICDeviceContext::memCopyDtoD: source device pointer "
                 "not found in JIT buffer map");
  }

  // QAIC_FORCE_HOST_BOUNCE_D2D routes cross-device copies through the host
  // staging path below instead of qaicJitD2DBufferCopy. Opt-in: on vendor
  // drops before 2026-08-26 a copy issued between two collectives stranded
  // the next one outright, so anyone on such a drop needs this set. Current
  // drops do not require it.
  static const bool forceHostBounceD2D = [] {
    const char *env = std::getenv("QAIC_FORCE_HOST_BOUNCE_D2D");
    return env != nullptr && env[0] != '\0' &&
           !(env[0] == '0' && env[1] == '\0');
  }();
  const bool crossDevice = QAICDevice::cast(srcCtx.device()).qid() !=
                           QAICDevice::cast(dstCtx.device()).qid();

  if (asyncHostCopies() && crossDevice && !forceHostBounceD2D) {
    auto copyOr = submitOrderedD2D(
        srcCtx, srcLookup->ddrBuffer, srcLookup->offset + srcByteOffset, dstCtx,
        dstLookup->ddrBuffer, dstLookup->offset, srcByteSize);
    if (copyOr.isError())
      return copyOr.takeError();
    return success();
  }

  // Both branches below read src (and write dst) outside the JIT stream's
  // FIFO order, so wait for in-flight async kernels on both contexts first
  // — same reasoning as enqueueCopyFromDevice.
  if (auto err = srcCtx.drainPendingJit(); err.isError())
    return err;
  if (auto err = dstCtx.drainPendingJit(); err.isError())
    return err;

  // For two distinct devices we can use the D2D API.
  if (!forceHostBounceD2D && crossDevice) {
    if (auto err = srcCtx.ensureJitInitialized(); err.isError())
      return err;
    if (auto err = dstCtx.ensureJitInitialized(); err.isError())
      return err;

    // qaicJitD2DBufferCopy is async — it enqueues onto the JIT streams and
    // returns before the transfer lands. So attach a completion semaphore and
    // block on it here, the same way executeJitFunction waits on its
    // command-buffer submit.
    QAicSemaphore *completionSem = nullptr;
    QStatus status = driver_.qaicJitSemaphoreCreate(0, &completionSem);
    if (status != QS_SUCCESS) {
      return Error("QAICDeviceContext::memCopyDtoD: "
                   "failed to create completion semaphore: " +
                   std::string(QStatusToString(status)));
    }
    QAicSemaphoreSignal_t signal = {
        .sem = completionSem, .op = QAIC_SEM_OP_INC, .operand = 1};
    QAicSemaphoreSignalList_t signalList = {.count = 1,
                                            .semSignalList = &signal};

    status = driver_.qaicJitD2DBufferCopy(
        srcCtx.jitStream_, dstCtx.jitStream_, srcLookup->ddrBuffer,
        srcLookup->offset + srcByteOffset, dstLookup->ddrBuffer,
        dstLookup->offset, QAIC_UINT8_TYPE, srcByteSize, nullptr, &signalList);
    if (status != QS_SUCCESS) {
      driver_.qaicJitSemaphoreFree(completionSem);
      return Error("QAICDeviceContext::memCopyDtoD: failed to copy D2D: " +
                   std::string(QStatusToString(status)));
    }

    QAicSemaphoreWait_t wait = {
        .sem = completionSem, .check = QAIC_SEM_CHK_GE, .value = 1};
    status = driver_.qaicJitSemaphoreWaitTimeout(&wait, nullptr);
    driver_.qaicJitSemaphoreFree(completionSem);
    if (status != QS_SUCCESS) {
      return Error("QAICDeviceContext::memCopyDtoD: "
                   "D2D copy did not complete: " +
                   std::string(QStatusToString(status)));
    }
    return success();
  }

  // The D2D API rejects D2D copies on the same device, so fall back to copying
  // through the host.
  std::vector<uint8_t> staging(srcByteSize);
  QData stagingData = {
      .size = srcByteSize,
      .data = staging.data(),
  };

  // D2H: read the source sub-region into the host staging buffer.
  QStatus status = srcCtx.driver_.qaicJitDeviceBufferCopy(
      srcLookup->ddrBuffer, &stagingData, Q_DIR_FROM_DEV,
      srcLookup->offset + srcByteOffset);
  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::memCopyDtoD: "
                 "failed to copy D2H (staging): " +
                 std::string(QStatusToString(status)));
  }

  // H2D: write the host staging buffer into the destination.
  status = dstCtx.driver_.qaicJitDeviceBufferCopy(
      dstLookup->ddrBuffer, &stagingData, Q_DIR_TO_DEV, dstLookup->offset);
  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::memCopyDtoD: "
                 "failed to copy H2D (staging): " +
                 std::string(QStatusToString(status)));
  }

  return success();
}

ErrorOr<std::pair<uint64_t, uint64_t>> QAICDeviceContext::submitOrderedD2D(
    const QAICDeviceContext &src, QAicBuf *srcBuf, uint64_t srcOffset,
    const QAICDeviceContext &dst, QAicBuf *dstBuf, uint64_t dstOffset,
    size_t byteSize, bool srcFromCollective) {
  assert(&src != &dst && "submitOrderedD2D copies between two contexts");
  if (auto err = src.ensureJitInitialized(); err.isError())
    return err.takeError();
  if (auto err = dst.ensureJitInitialized(); err.isError())
    return err.takeError();
  // A deferred copy of dst's old contents has to land before this one.
  if (auto err = dst.flushPendingD2HTouching({dstBuf}))
    return err.takeError();
  // The copy only waits for earlier work on both streams, so a collective that
  // may still be writing the source is waited for here.
  if (srcFromCollective) {
    uint64_t collId = 0;
    {
      std::lock_guard<std::mutex> lock(src.submitMutex_);
      collId = src.pendingCollWaitId_;
    }
    if (auto err = src.waitForCollective(collId))
      return err.takeError();
  }

  const QAICDriver &driver = dst.driver_;
  std::scoped_lock<std::mutex, std::mutex> lock(src.submitMutex_,
                                                dst.submitMutex_);

  QAicSemaphore *srcPs = nullptr;
  QAicSemaphore *dstPs = nullptr;
  if (QStatus s = driver.qaicJitSemaphoreCreate(0, &srcPs); s != QS_SUCCESS)
    return Error("QAICDeviceContext::submitOrderedD2D: "
                 "failed to create producer sem: " +
                 std::string(QStatusToString(s)));
  if (QStatus s = driver.qaicJitSemaphoreCreate(0, &dstPs); s != QS_SUCCESS) {
    driver.qaicJitSemaphoreFree(srcPs);
    return Error("QAICDeviceContext::submitOrderedD2D: "
                 "failed to create producer sem: " +
                 std::string(QStatusToString(s)));
  }

  // As in submitRecorded: producer semaphores first, the monotonic counters
  // last.
  QAicSemaphoreSignal_t signals[4] = {
      {.sem = srcPs, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = dstPs, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = src.monoSem_, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = dst.monoSem_, .op = QAIC_SEM_OP_INC, .operand = 1},
  };
  QAicSemaphoreSignalList_t signalList = {.count = 4, .semSignalList = signals};

  QStatus status = driver.qaicJitD2DBufferCopy(
      src.jitStream_, dst.jitStream_, srcBuf, srcOffset, dstBuf, dstOffset,
      QAIC_UINT8_TYPE, byteSize, nullptr, &signalList);
  if (status != QS_SUCCESS) {
    driver.qaicJitSemaphoreFree(srcPs);
    driver.qaicJitSemaphoreFree(dstPs);
    return Error("QAICDeviceContext::submitOrderedD2D: failed to copy D2D: " +
                 std::string(QStatusToString(status)));
  }

  auto commit = [](const QAICDeviceContext &c, QAicSemaphore *ps,
                   QAicBuf *buf) {
    const uint64_t n = ++c.nextSubmitNumber_;
    c.producerWindow_.push_back(
        {ps, n, /*handedOut=*/false, /*linkedColl=*/0, /*crossDevice=*/true});
    c.latestProducerSem_ = ps;
    c.lastUse_[buf] = n;
    return n;
  };
  const uint64_t srcSubmit = commit(src, srcPs, srcBuf);
  const uint64_t dstSubmit = commit(dst, dstPs, dstBuf);
  return std::make_pair(srcSubmit, dstSubmit);
}

ErrorOr<QAicBuf *> QAICDeviceContext::fenceScratch() const {
  if (auto err = ensureJitInitialized(); err.isError())
    return err.takeError();
  std::lock_guard<std::mutex> lock(jitMutex_);
  if (fenceScratch_ != nullptr)
    return fenceScratch_;
  QAicBufSpec_t spec = {
      .type = QAIC_BUFFER_TYPE_DEV_DDR,
      .ioType = QAIC_DEV_BUF_IO_RW,
      .size = 128,
      .align = 128,
      .computeUnitBitMap = ~0ULL,
  };
  QStatus status =
      driver_.qaicJitDeviceBufferAlloc(jitDevice_, &spec, &fenceScratch_);
  if (status != QS_SUCCESS) {
    fenceScratch_ = nullptr;
    return Error("QAICDeviceContext::fenceScratch: " +
                 std::string(QStatusToString(status)));
  }
  return fenceScratch_;
}

DeviceContext::MMapFileImplResult
QAICDeviceContext::memmapFileImpl(const std::filesystem::path &filename) const {
  return Error("QAICDeviceContext::memmapFileImpl not yet implemented");
}

void *QAICDeviceContext::driverContext() const {
  // Lazily borrow the device-level context on first use (kernel dispatch path).
  (void)ensureContext();
  return qaicContext_;
}

const QAICDeviceContext &QAICDeviceContext::cast(const DeviceContext &ctx) {
  assert(ctx.device().api() == QAICDevice::api);
  return static_cast<const QAICDeviceContext &>(ctx);
}

QAICDeviceContext &QAICDeviceContext::cast(DeviceContext &ctx) {
  assert(ctx.device().api() == QAICDevice::api);
  return static_cast<QAICDeviceContext &>(ctx);
}

// Checked on the dynamic type, as CUDA does, not on the api string: a
// compile-only run gives a `VirtualDeviceContext` the api of the backend it
// compiles for, so "qaic" no longer implies a `QAICDeviceContext`.
const QAICDeviceContext *
QAICDeviceContext::verified_cast(const DeviceContext *ctx) {
  return DeviceContext::cast<QAICDeviceContext>(ctx);
}

QAICDeviceContext *QAICDeviceContext::verified_cast(DeviceContext *ctx) {
  return DeviceContext::cast<QAICDeviceContext>(ctx);
}

std::optional<JitBufferLookup>
QAICDeviceContext::lookupJitBuffer(void *ptr) const {
  // No profile span: this sub-microsecond lookup runs once per kernel buffer
  // argument, and its spans would fill most of a trace's span budget.

  // Check the device allocator first (chunkAlloc'd buffers).
  if (auto lookup = QAICDevice::cast(device()).lookupJitBuffer(ptr))
    return lookup;

  // Then check the context allocator (memAlloc'd buffers).
  std::lock_guard<std::mutex> lock(allocatorMutex_);
  auto result = contextAllocator_.lookup(reinterpret_cast<uintptr_t>(ptr));
  if (!result)
    return std::nullopt;
  return JitBufferLookup{reinterpret_cast<QAicBuf *>(result->handle),
                         result->offset, result->offset + result->remaining};
}

// ===== QAICDeviceEvent ===== //

QAICDeviceEvent::QAICDeviceEvent(QAICDevice &device, const QAICDriver &driver,
                                 QAicEvent *event)
    : DeviceEvent(device), driver_(driver), event_(event) {}

QAICDeviceEvent::~QAICDeviceEvent() {
  if (event_) {
    driver_.qaicReleaseEvent(event_);
  }
}

ErrorOrSuccess QAICDeviceEvent::synchronize() {
  // Without stream-ordered host copies every host copy is synchronous, so an
  // event has nothing to wait for.
  if (!ctx_)
    return success();
  return ctx_->waitForPosition(pos_);
}

ErrorOr<bool> QAICDeviceEvent::isReady() const {
  if (!ctx_)
    return true;
  return ctx_->isPositionReached(pos_);
}

QAICDeviceContext *QAICDeviceEvent::recorder() const {
  return ctx_.getPointer();
}

void QAICDeviceEvent::record(
    const QAICDeviceContext &ctx,
    const QAICDeviceContext::StreamPosition &pos) const {
  ctx_ = QAICDeviceContextRef::copy(const_cast<QAICDeviceContext *>(&ctx));
  pos_ = pos;
}

const QAICDeviceEvent &QAICDeviceEvent::cast(const DeviceEvent &event) {
  assert(event.device().api() == QAICDevice::api);
  return static_cast<const QAICDeviceEvent &>(event);
}

// ===== QAICDeviceTimer ===== //

QAICDeviceTimer::QAICDeviceTimer(
    QAICDeviceContext &context,
    std::chrono::high_resolution_clock::time_point startTime)
    : DeviceTimer(context), startTime_(startTime) {}

std::chrono::high_resolution_clock::time_point
QAICDeviceTimer::startTime() const {
  return startTime_;
}

const QAICDeviceTimer &QAICDeviceTimer::cast(const DeviceTimer &timer) {
  assert(timer.context().device().api() == QAICDevice::api);
  return static_cast<const QAICDeviceTimer &>(timer);
}

// ===== JIT API - Buffer Management ===== //

ErrorOr<QAicBuf *>
QAICDeviceContext::allocateJitBuffer(QAicDevice *device,
                                     const QAicBufSpec_t &spec) const {
  if (device == nullptr) {
    return Error("QAICDeviceContext::allocateJitBuffer: device is null");
  }

  QAicBuf *buffer = nullptr;
  QStatus status = driver_.qaicJitDeviceBufferAlloc(device, &spec, &buffer);

  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::allocateJitBuffer failed: " +
                 std::string(QStatusToString(status)));
  }

  // Track buffer size for use in executeJitFunction
  {
    std::lock_guard<std::mutex> lock(bufferSizeMutex_);
    bufferSizeMap_[buffer] = {spec.size, spec.type == QAIC_BUFFER_TYPE_DEV_DDR};
  }

  return buffer;
}

ErrorOr<QAicBuf *>
QAICDeviceContext::qshmemMalloc(QAicQshmemComm *comm, QAicDevice *device,
                                uint32_t pe, uint64_t size,
                                QAicQshmemMallocKind_t kind) const {
  if (device == nullptr) {
    return Error("QAICDeviceContext::qshmemMalloc: device is null");
  }

  QAicBuf *buffer = nullptr;
  QStatus status =
      driver_.qaicJitQshmemMalloc(comm, device, pe, size, kind, &buffer);

  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::qshmemMalloc failed: " +
                 std::string(QStatusToString(status)));
  }

  // Track buffer size for use in executeJitFunction, same as
  // allocateJitBuffer.
  {
    std::lock_guard<std::mutex> lock(bufferSizeMutex_);
    bufferSizeMap_[buffer] = {size, /*retireOnRelease=*/false};
  }

  return buffer;
}

ErrorOrSuccess QAICDeviceContext::releaseJitBuffer(QAicBuf *buffer) const {
  if (buffer == nullptr) {
    return success();
  }

  bool retire = false;
  {
    std::lock_guard<std::mutex> lock(bufferSizeMutex_);
    auto it = bufferSizeMap_.find(buffer);
    if (it != bufferSizeMap_.end()) {
      retire = it->second.retireOnRelease;
      bufferSizeMap_.erase(it);
    }
  }

  if (retire) {
    // These carry caller-chosen specs (restricted compute-unit bitmaps,
    // read-only I/O, custom alignment), so they are not interchangeable with
    // the plain RW DDR buffers chunkAlloc/memAlloc recycle.
    QAICDevice::cast(device()).releaseDdrBuffer(buffer, /*size=*/0);
    return success();
  }

  QStatus status = driver_.qaicJitBufferFree(buffer);

  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::releaseJitBuffer failed: " +
                 std::string(QStatusToString(status)));
  }

  return success();
}

// ===== JIT Initialization and Execution ===== //

ErrorOrSuccess QAICDeviceContext::ensureContext() const {
  if (qaicContext_)
    return success();

  const auto &qaicDevice = QAICDevice::cast(device());
  if (auto err = qaicDevice.ensureContext(); err.isError())
    return err;
  qaicContext_ = qaicDevice.qaicContext_;
  return success();
}

ErrorOrSuccess QAICDeviceContext::ensureJitInitialized() const {
  std::lock_guard<std::mutex> lock(jitMutex_);

  if (jitDevice_ != nullptr) {
    return success(); // Already initialized
  }

  // Borrow the JIT device and stream from the Device level (shared across all
  // contexts). Both are device-level singletons: jitDevice_ to avoid
  // exhausting resources, jitStream_ because only the first-submitted stream
  // is functional on QAIC hardware.
  const auto &qaicDevice = QAICDevice::cast(device());
  if (auto err = qaicDevice.ensureJitDevice(); err.isError()) {
    return err;
  }
  qaicContext_ = qaicDevice.qaicContext_;
  jitDevice_ = qaicDevice.jitDevice_;
  jitStream_ = qaicDevice.jitStream_;

  // One shared completion semaphore; each submission increments it by 1 so
  // its assigned submitNumber maps to the value the sem will reach.
  QStatus semStatus = driver_.qaicJitSemaphoreCreate(0, &monoSem_);
  if (semStatus != QS_SUCCESS) {
    // jitDevice_ and jitStream_ are borrowed — don't free them here.
    jitStream_ = nullptr;
    jitDevice_ = nullptr;
    return Error("QAICDeviceContext::ensureJitInitialized: "
                 "failed to create completion semaphore: " +
                 std::string(QStatusToString(semStatus)));
  }

  // The collective stream (collStream_) is NOT created here: it is created
  // lazily at first collective use in collectiveStream(), after the main
  // stream has been submitted so the main stream stays the device's functional
  // stream. The operation-exit edge is bounded by the per-collective semaphore
  // pool.

  return success();
}

ErrorOr<QAicDevice *> QAICDeviceContext::getJitDevice() const {
  if (auto err = ensureJitInitialized(); err.isError()) {
    return err.takeError();
  }
  return jitDevice_;
}

ErrorOrSuccess
QAICDeviceContext::mainStreamCompletion(QAicSemaphore **outSem,
                                        uint64_t *outTarget) const {
  if (auto err = ensureJitInitialized(); err.isError())
    return err;
  std::lock_guard<std::mutex> lock(submitMutex_);
  if (latestProducerSem_ != nullptr) {
    // Bounded producer fence: point at the latest per-submission producer
    // semaphore at the pinned value 1. jitStream_'s first-in-first-out ordering
    // makes a wait on the latest submission's semaphore subsume all prior
    // main-stream work, so this one edge fences the whole producer chain
    // without riding monoSem_'s growing counter.
    *outSem = latestProducerSem_;
    *outTarget = 1;
    if (!producerWindow_.empty() &&
        producerWindow_.back().sem == latestProducerSem_)
      producerWindow_.back().handedOut = true;
  } else {
    // Nothing submitted since the last full drain: signal "no device
    // fence" so the caller host-drains (which then does nothing).
    *outSem = nullptr;
    *outTarget = 0;
  }
  return success();
}

ErrorOr<QAicStream *> QAICDeviceContext::collectiveStream() const {
  if (auto err = ensureJitInitialized(); err.isError())
    return err.takeError();
  std::lock_guard<std::mutex> lock(submitMutex_);
  if (collStream_ == nullptr) {
    // Lazily create the persistent collective stream at first collective use,
    // after the main stream has already been submitted so the main stream
    // stays the device's functional stream. Created once and cached.
    QAicJitStreamProperties_t collStreamProps = {.reserved = 0};
    QStatus s =
        driver_.qaicJitStreamCreate(jitDevice_, &collStream_, &collStreamProps);
    if (s != QS_SUCCESS) {
      collStream_ = nullptr;
      return Error("QAICDeviceContext::collectiveStream: "
                   "failed to create collective stream: " +
                   std::string(QStatusToString(s)));
    }
  }
  return collStream_;
}

ErrorOrSuccess
QAICDeviceContext::registerCollectiveWait(QAicSemaphore **outSem,
                                          uint64_t *outTarget) const {
  if (auto err = ensureJitInitialized(); err.isError())
    return err;
  std::lock_guard<std::mutex> lock(submitMutex_);

  // Per-collective bounded semaphore: mint a fresh zero-initialized semaphore
  // for THIS collective, which signals it from 0 to 1 on exit (allreduce.mojo
  // passes it as an increment-by-1 signal list and discards the returned
  // target). The next main-stream submission waits {s, GE, 1} — a value pinned
  // at 1, never a growing counter. First-in-first-out ordering on collStream_
  // makes that wait subsume all prior collectives, so one wait still covers
  // everything armed since the last submission. The window is recycled at the
  // full drain, or by retireCompleted() once the consumer has completed.
  QAicSemaphore *s = nullptr;
  QStatus status = driver_.qaicJitSemaphoreCreate(0, &s);
  if (status != QS_SUCCESS)
    return Error("QAICDeviceContext::registerCollectiveWait: "
                 "failed to create collective sem: " +
                 std::string(QStatusToString(status)));
  const uint64_t id = ++lastCollId_;
  collSemWindow_.push_back({s, id, /*consumer=*/0, /*observed=*/false});
  pendingCollWaitSem_ = s;
  pendingCollWaitId_ = id;
  // The collective being issued waits on the producer semaphores handed out
  // for it; they are free once it has completed.
  for (ProducerSem &p : producerWindow_)
    if (p.handedOut && p.linkedColl == 0)
      p.linkedColl = id;
  *outSem = s;
  *outTarget = 1;
  return success();
}

// ===== JIT Profiling Implementation ===== //

ErrorOrSuccess
QAICDeviceContext::startJitProfiling(uint32_t profilingLevel, uint32_t type,
                                     const char *fileNamePrefix,
                                     const char *profilingDir) const {
  // Check if profiling is already active
  if (profilingHandle_.load(std::memory_order_acquire) != nullptr) {
    return Error("QAICDeviceContext::startJitProfiling: profiling already "
                 "active");
  }

  // Ensure JIT device is initialized
  if (auto err = ensureJitInitialized(); err.isError()) {
    return err;
  }

  QAicJitProfilingProperties_t props = {};
  props.type = static_cast<QAicProfilingTypeEnum>(type);
  props.fileNamePrefix = fileNamePrefix;
  props.profilingDir = profilingDir;
  std::memset(props.reserved, 0, sizeof(props.reserved));

  // Armed under the submission lock, so each submission is either in both the
  // device dump and the launch log or in neither, and a losing concurrent
  // start leaves the winner's log alone.
  std::lock_guard<std::mutex> lock(submitMutex_);
  if (profilingHandle_.load(std::memory_order_acquire) != nullptr) {
    return Error("QAICDeviceContext::startJitProfiling: profiling already "
                 "active (concurrent start)");
  }
  // Work queued before the arm has no log row. Were it to execute after the
  // arm, its spans would lead their lanes and shift the transcoder's join by
  // one, so it finishes first. The held lock keeps new submissions out.
  if (nextSubmitNumber_ > 0 && monoSem_ != nullptr)
    if (auto err = waitForSubmitNumber(nextSubmitNumber_); err.isError())
      return err;
  launchLog_.clear();
  profilingDir_ = profilingDir ? profilingDir : "";
  uint64_t printNameGeneration;
  {
    std::lock_guard<std::mutex> recLock(recordingMutex_);
    keepSessionPrintNames_ = true;
    printNameGeneration = ++printNameGeneration_;
  }

  QAicProfilingHandle *newHandle = nullptr;
  QStatus status = driver_.qaicJitProfilingStart(&newHandle, jitDevice_,
                                                 profilingLevel, props);

  if (status != QS_SUCCESS) {
    releaseSessionPrintNames(printNameGeneration);
    return Error("QAICDeviceContext::startJitProfiling: failed to start "
                 "profiling: " +
                 std::string(QStatusToString(status)));
  }
  profilingHandle_.store(newHandle, std::memory_order_release);

  return success();
}

QAICDeviceContext::EndedProfilingSession
QAICDeviceContext::endProfilingSession() const {
  std::lock_guard<std::mutex> lock(submitMutex_);
  EndedProfilingSession session;
  session.handle =
      profilingHandle_.exchange(nullptr, std::memory_order_acq_rel);
  session.launches.swap(launchLog_);
  session.dir = profilingDir_;
  std::lock_guard<std::mutex> recLock(recordingMutex_);
  session.printNameGeneration = printNameGeneration_;
  return session;
}

ErrorOrSuccess QAICDeviceContext::stopJitProfiling() const {
  EndedProfilingSession session = endProfilingSession();

  if (session.handle == nullptr) {
    return Error("QAICDeviceContext::stopJitProfiling: profiling not active");
  }

  QStatus status = driver_.qaicJitProfilingStop(session.handle);
  releaseSessionPrintNames(session.printNameGeneration);

  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::stopJitProfiling: failed to stop "
                 "profiling: " +
                 std::string(QStatusToString(status)));
  }

  return writeLaunchLog(session);
}

ErrorOrSuccess
QAICDeviceContext::writeLaunchLog(const EndedProfilingSession &session) const {
  if (session.dir.empty() || session.launches.empty())
    return success();

  // Not .json: the transcoder reads every .json here as a device dump.
  // Appended: a later context can reuse this address.
  const std::string path =
      session.dir + "/launches_q" +
      std::to_string(QAICDevice::cast(device()).qid()) + "_" +
      std::to_string(reinterpret_cast<uintptr_t>(this)) + ".tsv";
  std::ofstream out(path, std::ios::app);
  if (!out)
    return Error("QAICDeviceContext::writeLaunchLog: cannot open " + path);
  out << "# recording_id\thost_epoch_ns\tthread_id\n";
  for (const LaunchRecord &r : session.launches)
    out << r.recordingId << '\t' << r.hostEpochNs << '\t' << r.threadId << '\n';
  if (!out)
    return Error("QAICDeviceContext::writeLaunchLog: failed writing " + path);
  return success();
}

bool QAICDeviceContext::isProfilingActive() const {
  return profilingHandle_.load(std::memory_order_acquire) != nullptr;
}

void QAICDeviceContext::releaseSessionPrintNames(uint64_t generation) const {
  std::lock_guard<std::mutex> lock(recordingMutex_);
  // A session armed since this one ended owns the kept labels now; they are
  // released when it ends.
  if (generation != printNameGeneration_)
    return;
  keepSessionPrintNames_ = false;
  sessionPrintNames_.clear();
}

void QAICDeviceContext::freeRecordedCommandBuffers(
    const std::vector<QAicCommandBuffer *> &cmdBufList) const {
  // Buffers first, so each label outlives the buffers that name it. Both under
  // the lock: a freed address that a concurrent recording gets back must not
  // be registered before its old entry is erased.
  std::lock_guard<std::mutex> lock(recordingMutex_);
  for (auto *cb : cmdBufList)
    if (cb)
      driver_.qaicJitCommandBufferFree(cb);
  for (auto *cb : cmdBufList) {
    auto it = recordings_.find(cb);
    if (it == recordings_.end())
      continue;
    if (keepSessionPrintNames_)
      sessionPrintNames_.push_back(std::move(it->second.printName));
    recordings_.erase(it);
  }
}

/// Compute a short stable identifier from a function name.
///
/// QAIC embeds the function symbol name into the FlatBuffer CommandSet.  Mojo
/// mangles generic functions into very long strings (3000+ chars), which can
/// push the per-dispatch CommandSet over the QAIC 8192-byte limit.
///
/// We solve this by hashing the full name down to a 16-character hex string
/// and renaming the ELF symbol before loading.  The short name is what the
/// QAIC runtime sees; the full name is only used as the host-side cache key.
///
/// The hash covers the ELF bytes as well as the name. A kernel compiled
/// through a closure wrapper (elementwise, matmul, MoE FFN) is named by its
/// closure type, which does not record everything the body bakes in, such as
/// a static shape, so two different kernels can share a name. The short name
/// is also the device-side executable name, so it must differ wherever the
/// kernels do.
static std::string shortFunctionName(StringRef name, const void *elfData,
                                     size_t elfSize) {
  // FNV-1a 64-bit hash over the name, then the ELF image.
  uint64_t hash = 14695981039346656037ULL;
  auto mix = [&hash](const unsigned char *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      hash ^= static_cast<uint64_t>(data[i]);
      hash *= 1099511628211ULL;
    }
  };
  mix(reinterpret_cast<const unsigned char *>(name.data()), name.size());
  mix(static_cast<const unsigned char *>(elfData), elfSize);
  std::ostringstream oss;
  oss << "_mojo_fn_" << std::hex << std::setw(16) << std::setfill('0') << hash;
  return oss.str();
}

/// A display name for a kernel loaded without one: the qualified function
/// name without its parameter list, or, for a closure wrapper, the wrapped
/// function (`closure$_ffn_mega_launch`). The mangled name of a wrapper
/// runs to tens of kilobytes, and the profiler records the display name per
/// dispatch and core.
static std::string readableName(StringRef name) {
  size_t closure = name.find("closure$");
  StringRef s = closure == StringRef::npos ? name : name.substr(closure);
  return s.substr(0, s.find_first_of("[(<,>")).str();
}

/// Rename a null-terminated symbol `oldName` to `newName` in `elfBytes`.
///
/// The ELF string table stores all symbol names as null-terminated strings.
/// We search for `oldName\0` in the byte array and overwrite it with
/// `newName\0` followed by zero-padding to preserve the original length.
///
/// Precondition: each call is for a unique symbol (no aliasing issues).
///
/// Returns true if the name was found and patched. A `newName` longer than
/// `oldName` doesn't fit in its slot, so `elfBytes` is left as it is.
static bool patchElfSymbolName(std::vector<uint8_t> &elfBytes,
                               StringRef oldName, StringRef newName) {
  // Build the search pattern: the null-terminated old name.
  std::string pattern = oldName.str();
  pattern += '\0';
  const auto *pat = reinterpret_cast<const uint8_t *>(pattern.data());
  size_t patLen = pattern.size();

  if (newName.size() >= patLen || patLen > elfBytes.size())
    return false;

  for (size_t i = 0; i <= elfBytes.size() - patLen; ++i) {
    if (std::memcmp(&elfBytes[i], pat, patLen) == 0) {
      // Overwrite with newName + null terminator + zero padding.
      size_t ni = 0;
      for (; ni < newName.size(); ++ni)
        elfBytes[i + ni] = static_cast<uint8_t>(newName[ni]);
      // Null-terminate and zero-fill the rest of the old slot.
      for (; ni < patLen; ++ni)
        elfBytes[i + ni] = 0;
      return true;
    }
  }
  return false;
}

ErrorOr<DeviceFunctionRef>
QAICDeviceContext::loadJitFunction(StringRef functionName, const void *elfData,
                                   size_t elfSize, StringRef debugName) {
  M_PROFILE_SPAN("QAICDeviceContext::loadJitFunction", M_PROFILE_COLOR_GRAY);

  // Key on the mangled name plus a hash of the ELF, as the CUDA, HIP and
  // Metal contexts do through `FunctionCacheKey::moduleCacheName`. The name
  // alone is not unique: two graphs can compile closure-wrapped kernels
  // (elementwise, matmul, MoE FFN) with the same name and different bodies,
  // and a name-only key hands the second graph the first one's kernel. The key
  // is built once so that the lookup and the insert below cannot diverge.
  const Device::FunctionCacheKey cacheKey{
      /*name=*/Device::FunctionCacheKey::moduleCacheName(
          /*moduleName=*/"",
          StringRef(static_cast<const char *>(elfData), elfSize)),
      /*functionName=*/functionName.str()};
  DeviceFunctionCacheEntryRef cachedEntry =
      device().findInFunctionCache(cacheKey);

  // Not in cache - create
  if (!cachedEntry.getPointer()) {
    M_PROFILE_SPAN("QAICDeviceContext::loadJitFunction > Not In Cache",
                   M_PROFILE_COLOR_GRAY);
    // Ensure JIT device is initialized
    if (auto err = ensureJitInitialized(); err.isError()) {
      return err.takeError();
    }

    // Copy ELF data so we can patch it.
    std::vector<uint8_t> elfCopy(static_cast<const uint8_t *>(elfData),
                                 static_cast<const uint8_t *>(elfData) +
                                     elfSize);

    // Shorten the ELF symbol name to keep the QAIC FlatBuffer CommandSet within
    // the 8192-byte limit.  Mojo-mangled names can be 3000+ characters; each
    // extra character in the symbol name directly inflates the CommandSet.
    //
    std::string shortName = shortFunctionName(functionName, elfData, elfSize);
    if (!patchElfSymbolName(elfCopy, functionName, shortName)) {
      // Symbol not found in ELF, or too short to hold the short name — fall
      // back to the original name unchanged. This can happen for pre-built
      // ELFs already using short names. Such a name does not depend on the
      // ELF, so two of these ELFs with one name are not kept apart on the
      // device or in the retained command buffers.
      shortName = functionName.str();
    }

    // Create executable attributes using the (possibly shortened) symbol name.
    QAicDeviceExecutableAttributes_t attrs = {
        .name = shortName.c_str(),
        .type = QAIC_DEV_EXE_TYPE_SHARED_LIB,
        .binary =
            {
                .size = elfCopy.size(),
                .data = elfCopy.data(),
            },
    };

    // Create JIT executable from the patched ELF binary.
    QAicDeviceExecutable *executable = nullptr;
    QStatus status =
        driver_.qaicJitDeviceExecutableCreate(jitDevice_, &attrs, &executable);

    if (status != QS_SUCCESS) {
      return Error("QAICDeviceContext::loadJitFunction: "
                   "failed to create JIT executable: " +
                   std::string(QStatusToString(status)));
    }

    // Store the SHORT (hash) name as the symbol used in
    // QAicDispatchParams_t.funcName, plus a readable name for printName: the
    // caller's debugName, or one made from the linkage name when it gave
    // none, so a profile never shows the hash.
    auto jitFunc = QAICJitFunctionRef::create(
        shortName, driver_, jitDevice_, executable, std::move(elfCopy),
        debugName.empty() ? readableName(functionName) : debugName);
    // Insert into device cache (handles concurrent inserts)
    cachedEntry = device().insertInFunctionCache(cacheKey, *jitFunc);
  }

  // Create and return the device function
  return QAICJitDeviceFunctionRef::create(
      *this,
      QAICJitFunctionRef::take(QAICJitFunction::cast(cachedEntry.release())));
}

// Execute JIT function with a list of QAicBuf
ErrorOrSuccess QAICDeviceContext::executeJitFunction(
    const DeviceFunction &func, QAicBuf *const *buffers, uint32_t numBuffers,
    uint32_t numCores, QAicThreadBitmap_t threadMask) const {
  // Zero cores or threads launches nothing.
  if (numCores == 0 || threadMask == 0)
    return success();

  // No core specific configuration so use the same descriptors for each core.

  // Ensure JIT is initialized
  if (auto err = ensureJitInitialized(); err.isError())
    return err.takeError();

  // QAicBuf* here were allocated via qaic_allocate_jit_buffer and not through
  // the MemoryManager so their offset is 0.
  uint32_t actualNumCores = std::min(
      numCores, static_cast<uint32_t>(QAICDevice::cast(device()).nspCount));
  std::vector<QAicBufferDescriptor_t> descs(numBuffers * actualNumCores);
  {
    std::lock_guard<std::mutex> lock(bufferSizeMutex_);
    for (uint32_t coreIdx = 0; coreIdx < actualNumCores; ++coreIdx) {
      for (uint32_t i = 0; i < numBuffers; ++i) {
        uint64_t size = 0;
        auto it = bufferSizeMap_.find(buffers[i]);
        if (it != bufferSizeMap_.end())
          size = it->second.size;
        // RESIDENT_CMD_BUF: reclaim the per-NSP VA mapping when the CB
        // completes. The sync path re-records each call, so no CB reuse is
        // lost.
        descs[coreIdx * numBuffers + i] = {
            .buffer = buffers[i],
            .offset = 0,
            .length = size,
            .residency = QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            .mapRule = QAIC_DEV_BUF_AUTO_MAP,
            .addrMode = QAIC_DEV_BUF_ADDR_MODE_HSV32,
        };
      }
    }
  }

  // Execute the function with descriptors
  return executeJitFunction(func, descs.data(), numBuffers, numCores,
                            threadMask);
}

// ----- Steps shared by the sync and async paths -----

ErrorOr<std::vector<QAicCommandBuffer *>>
QAICDeviceContext::recordCommandBuffers(
    const DeviceFunction &func, const QAicBufferDescriptor_t *perCoreDescs,
    uint32_t numDescsPerCore, uint32_t actualNumCores,
    QAicThreadBitmap_t threadMask, const JitScalarArg *scalarArgs) const {

  // Helper: true iff argument `i` is an inline scalar pushed as local
  // storage rather than a buffer descriptor.
  auto isScalarArg = [&](uint32_t i) {
    return scalarArgs != nullptr && scalarArgs[i].data != nullptr;
  };

  const QAICJitDeviceFunction *jitFunc =
      QAICJitDeviceFunction::verified_cast(&func);
  if (!jitFunc)
    return Error("QAICDeviceContext::recordCommandBuffers: not a JIT function");

  M_PROFILE_SPAN("QAICDeviceContext::recordCommandBuffers",
                 M_PROFILE_COLOR_GRAY);

  // Validate descriptors (scalar args carry no buffer, so skip them).
  for (uint32_t i = 0; i < actualNumCores; ++i)
    for (uint32_t j = 0; j < numDescsPerCore; ++j)
      if (!isScalarArg(j) &&
          perCoreDescs[i * numDescsPerCore + j].buffer == nullptr)
        return Error("QAICDeviceContext::recordCommandBuffers: buffer is null");

  // printName is display-only (profiling), so use the readable debug name
  // when present.
  const std::string &displayName =
      jitFunc->debugName().empty() ? jitFunc->name() : jitFunc->debugName();
  static std::atomic<uint64_t> nextRecordingId{1};
  const uint64_t recordingId =
      nextRecordingId.fetch_add(1, std::memory_order_relaxed);
  auto printName = std::make_unique<std::string>(displayName + "#r" +
                                                 std::to_string(recordingId));

  std::vector<QAicCommandBuffer *> cmdBufList;
  auto cleanup = [&]() {
    for (auto *cb : cmdBufList)
      driver_.qaicJitCommandBufferFree(cb);
    cmdBufList.clear();
  };

  // The QAIC JIT API requires exactly ONE bit set per command buffer; to
  // use multiple cores we create N CBs and submit them as a batch.
  for (uint32_t coreIdx = 0; coreIdx < actualNumCores; ++coreIdx) {
    QAicComputeUnitBitMap cuBitmap = 1ULL << coreIdx;

    QAicCommandBuffer *cmdBuf = nullptr;
    QStatus status =
        driver_.qaicJitCommandBufferCreate(jitDevice_, &cuBitmap, &cmdBuf);
    if (status != QS_SUCCESS) {
      cleanup();
      return Error("QAICDeviceContext::recordCommandBuffers: "
                   "failed to create command buffer for core " +
                   std::to_string(coreIdx) + ": " +
                   std::string(QStatusToString(status)));
    }
    cmdBufList.push_back(cmdBuf);

    status = driver_.qaicJitCommandBufferBegin(cmdBuf);
    if (status != QS_SUCCESS) {
      cleanup();
      return Error("QAICDeviceContext::recordCommandBuffers: "
                   "failed to begin command buffer: " +
                   std::string(QStatusToString(status)));
    }

    if (auto err = pushDispatchIntoCommandBuffer(
            cmdBuf, func, &perCoreDescs[coreIdx * numDescsPerCore],
            numDescsPerCore, scalarArgs, threadMask, /*waitList=*/nullptr,
            /*signalList=*/nullptr, *printName);
        err.isError()) {
      cleanup();
      return err.takeError();
    }

    status = driver_.qaicJitCommandBufferEnd(cmdBuf);
    if (status != QS_SUCCESS) {
      cleanup();
      return Error("QAICDeviceContext::recordCommandBuffers: "
                   "failed to end command buffer: " +
                   std::string(QStatusToString(status)));
    }

    if (const auto &logHandle = QAICDevice::cast(device()).logHandle_;
        logHandle && logHandle->enabled(QL_DEBUG)) {
      const StringRef rawDisplayName = jitFunc->debugName().empty()
                                           ? StringRef(jitFunc->name())
                                           : StringRef(jitFunc->debugName());
      const StringRef displayName = rawDisplayName.trim("\r\n");
      llvm::SmallString<1024> log;
      llvm::raw_svector_ostream logStream(log);
      logStream << "\n"
                << "command_buffer=" << cmdBuf << "\n"
                << "qid=" << QAICDevice::cast(device()).qid() << "\n"
                << "core=" << coreIdx << "\n"
                << "thread_bitmap=" << threadMask << "\n"
                << "function=" << displayName << "\n"
                << "function_id=" << jitFunc->name() << "\n"
                << "argument_count=" << numDescsPerCore << "\n";
      for (uint32_t argIdx = 0; argIdx < numDescsPerCore; ++argIdx) {
        if (isScalarArg(argIdx)) {
          logStream << "arg[" << argIdx
                    << "] scalar_size=" << scalarArgs[argIdx].size << "\n";
          continue;
        }
        const auto &desc = perCoreDescs[coreIdx * numDescsPerCore + argIdx];
        logStream << "arg[" << argIdx << "] buffer=" << desc.buffer
                  << " offset=" << desc.offset << " length=" << desc.length
                  << " residency=" << desc.residency
                  << " map_rule=" << desc.mapRule
                  << " address_mode=" << desc.addrMode << "\n";
      }
      logHandle->write(QL_DEBUG, log);
    }
  }

  {
    std::lock_guard<std::mutex> lock(recordingMutex_);
    recordings_[cmdBufList.front()] = {recordingId, std::move(printName)};
  }
  return cmdBufList;
}

ErrorOrSuccess QAICDeviceContext::pushDispatchIntoCommandBuffer(
    QAicCommandBuffer *cmdBuf, const DeviceFunction &func,
    const QAicBufferDescriptor_t *descsForCore, uint32_t numDescs,
    const JitScalarArg *scalarArgs, QAicThreadBitmap_t threadMask,
    const QAicSemaphoreWaitList_t *waitList,
    const QAicSemaphoreSignalList_t *signalList,
    const std::string &printName) const {
  M_PROFILE_SPAN("QAICDeviceContext::pushDispatchIntoCommandBuffer",
                 M_PROFILE_COLOR_GRAY);

  const QAICJitDeviceFunction *jitFunc =
      QAICJitDeviceFunction::verified_cast(&func);
  if (!jitFunc)
    return Error("QAICDeviceContext::pushDispatchIntoCommandBuffer: "
                 "not a JIT function");
  // The first dispatch ends the load phase; later allocations are per-step
  // and must recycle through the pools, never into a slab.
  if (kPackLoadAllocs && !packSealed_.load(std::memory_order_relaxed))
    sealPacking();

  auto isScalarArg = [&](uint32_t i) {
    return scalarArgs != nullptr && scalarArgs[i].data != nullptr;
  };

  std::vector<QAicDescriptorIndex_t> bufferIndices;
  bufferIndices.reserve(numDescs);
  for (uint32_t i = 0; i < numDescs; ++i) {
    QAicDescriptorIndex_t index = 0;
    if (isScalarArg(i)) {
      // Inline scalar: bake the host bytes into the command buffer as
      // immutable local storage. The bytes are copied at record time.
      QStatus status = driver_.qaicJitCommandBufferPushLocalStorage(
          cmdBuf, scalarArgs[i].data, scalarArgs[i].size, &index);
      if (status != QS_SUCCESS)
        return Error("QAICDeviceContext::pushDispatchIntoCommandBuffer: "
                     "failed to push local storage: " +
                     std::string(QStatusToString(status)));
    } else {
      const QAicBufferDescriptor_t &desc = descsForCore[i];
      QStatus status = driver_.qaicJitCommandBufferPushBufferDescriptor(
          cmdBuf, &desc, &index);
      if (status != QS_SUCCESS)
        return Error("QAICDeviceContext::pushDispatchIntoCommandBuffer: "
                     "failed to push buffer descriptor: " +
                     std::string(QStatusToString(status)));
    }
    bufferIndices.push_back(index);
  }

  // funcName must be the actual device symbol.
  QAicDispatchParams_t dispatchParams = {
      .funcName = jitFunc->name().c_str(),
      .threadBitmap = threadMask,
      .argCount = numDescs,
      .argList = bufferIndices.data(),
      .semWaitList = waitList,
      .semSignalList = signalList,
      .printName = printName.c_str(),
  };
  QStatus status = driver_.qaicJitCommandBufferDispatch(
      cmdBuf, jitFunc->executable(), &dispatchParams);
  if (status != QS_SUCCESS)
    return Error("QAICDeviceContext::pushDispatchIntoCommandBuffer: "
                 "failed to dispatch kernel: " +
                 std::string(QStatusToString(status)));
  return success();
}

ErrorOr<uint64_t> QAICDeviceContext::submitRecorded(
    const std::vector<QAicCommandBuffer *> &cmdBufList, bool freeAfterSubmit,
    const std::vector<QAicBuf *> *usedBufs) const {
  M_PROFILE_SPAN("QAICDeviceContext::submitRecorded", M_PROFILE_COLOR_GRAY);

  // Pick a submitNumber and submit, both under the same lock. If two
  // threads were allowed to interleave here, one might pick a higher
  // number but submit first — making the assigned numbers no longer
  // match the order the QAIC driver actually completes them in.
  std::lock_guard<std::mutex> lock(submitMutex_);
  uint64_t submitNumber = nextSubmitNumber_ + 1;

  // Completion signals. A fresh zero-initialized producer semaphore is
  // incremented by 1 so the collective can fence on it at the pinned value 1
  // rather than on monoSem_'s ever-growing counter; monoSem_ is also
  // incremented by 1 to drive the host drains. monoSem_ is deliberately LAST:
  // the signal list is processed in order, so a waiter observing
  // monoSem_ >= target sees the producer semaphore earlier in the list already
  // signaled to its value. The array must outlive the submission below.
  QAicSemaphore *ps = nullptr;
  QStatus psStatus = driver_.qaicJitSemaphoreCreate(0, &ps);
  if (psStatus != QS_SUCCESS)
    return Error("QAICDeviceContext::submitRecorded: "
                 "failed to create producer sem: " +
                 std::string(QStatusToString(psStatus)));
  // Track it in the window (recycled at the full drain / destructor) and
  // arm it as the latest producer semaphore. Set latestProducerSem_ before the
  // submission: if the submission fails the semaphore is unsignaled, but it is
  // already in producerWindow_ so the next full drain recycles it and
  // clears latestProducerSem_ — no leak, no crash.
  producerWindow_.push_back({ps, submitNumber, /*handedOut=*/false});
  latestProducerSem_ = ps;
  QAicSemaphoreSignal_t signals[2] = {
      {.sem = ps, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = monoSem_, .op = QAIC_SEM_OP_INC, .operand = 1},
  };
  QAicSemaphoreSignalList_t signalList = {
      .count = 2,
      .semSignalList = signals,
  };

  // If a collective armed a downstream dependency, gate this whole batch on its
  // semaphore device-side at the pinned value 1: one wait covers all prior
  // collectives (first-in-first-out ordering subsumes them and transitively
  // orders every later batch too). Consume the target so a batch waits at most
  // once.
  QAicSemaphoreWait_t collWait;
  QAicSemaphoreWaitList_t collWaitList;
  const QAicSemaphoreWaitList_t *waitListPtr = nullptr;
  if (pendingCollWaitSem_ != nullptr) {
    collWait = {
        .sem = pendingCollWaitSem_,
        .check = QAIC_SEM_CHK_GE,
        .value = 1,
    };
    collWaitList = {.count = 1, .semWaitList = &collWait};
    waitListPtr = &collWaitList;
    consumeCollEdgeLocked(submitNumber);
  }

  QStatus status = driver_.qaicJitCommandBuffersSubmit(
      jitStream_, static_cast<uint32_t>(cmdBufList.size()), cmdBufList.data(),
      waitListPtr, &signalList);
  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::submitRecorded: "
                 "failed to submit command buffers: " +
                 std::string(QStatusToString(status)));
  }
  // Counted here rather than at the enqueue entry points so every path that
  // reaches the device is covered once, and a batch the driver refused is
  // never counted.
  kernelLaunches.fetch_add(1, std::memory_order_relaxed);

  if (isProfilingActive()) {
    const int64_t hostEpochNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count();
    const int64_t threadId = currentThreadId();
    std::lock_guard<std::mutex> lock(recordingMutex_);
    for (auto *cb : cmdBufList)
      if (auto it = recordings_.find(cb); it != recordings_.end())
        launchLog_.push_back({it->second.id, hostEpochNs, threadId});
  }

  // Free the command buffers immediately after the submit returns. The driver
  // has recorded everything it needs from them, so they are not tracked for
  // deferred release. The device-graph path passes freeAfterSubmit=false: it
  // retains ownership and resubmits the same batch on each replay.
  if (freeAfterSubmit)
    freeRecordedCommandBuffers(cmdBufList);

  if (usedBufs)
    for (QAicBuf *buf : *usedBufs)
      lastUse_[buf] = submitNumber;

  nextSubmitNumber_ = submitNumber;
  return submitNumber;
}

ErrorOrSuccess
QAICDeviceContext::waitForSubmitNumber(uint64_t targetValue) const {
  // The QAIC driver only supports a null timeout pointer (any other value
  // returns an error). The device's own sysTimeout is the only way
  // to bound how long this call can block.
  QAicSemaphoreWait_t wait = {
      .sem = monoSem_,
      .check = QAIC_SEM_CHK_GE,
      .value = static_cast<QAicSemaphoreValue_t>(targetValue),
  };
  QStatus status = driver_.qaicJitSemaphoreWaitTimeout(&wait, nullptr);
  if (status != QS_SUCCESS) {
    return Error("QAICDeviceContext::waitForSubmitNumber: "
                 "kernel execution timed out or failed at submitNumber " +
                 std::to_string(targetValue) + ": " +
                 std::string(QStatusToString(status)));
  }
  return success();
}

ErrorOrSuccess QAICDeviceContext::drainPendingJit() const {
  M_PROFILE_SPAN("QAICDeviceContext::drainPendingJit", M_PROFILE_COLOR_GRAY);
  uint64_t target = 0;
  QAicSemaphore *collSem = nullptr;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    target = nextSubmitNumber_;
    collSem = pendingCollWaitSem_;
  }

  if (target > 0 && monoSem_ != nullptr) {
    if (auto err = waitForSubmitNumber(target); err.isError())
      return err;
  }

  // An armed-but-unconsumed collective edge means no main-stream submission
  // followed the collective, so it may still be running on collStream_ — which
  // the main-stream wait above says nothing about. Host-wait it here so a graph
  // whose terminal operation is a collective orders its device writes before
  // any host read. collStream_ is first-in-first-out, so waiting the latest
  // armed semaphore subsumes every prior collective.
  if (collSem != nullptr) {
    QAicSemaphoreWait_t collDrainWait = {
        .sem = collSem,
        .check = QAIC_SEM_CHK_GE,
        .value = 1,
    };
    QStatus status =
        driver_.qaicJitSemaphoreWaitTimeout(&collDrainWait, nullptr);
    if (status != QS_SUCCESS) {
      return Error("QAICDeviceContext::drainPendingJit: "
                   "collective timed out or failed: " +
                   std::string(QStatusToString(status)));
    }
    // Consume the edge: the host has observed completion, so the device-side
    // wait a later submission would insert is redundant. Clear only if no newer
    // collective armed while this wait was in flight — that one is unwaited.
    std::lock_guard<std::mutex> lock(submitMutex_);
    for (CollSem &c : collSemWindow_) {
      if (c.sem == collSem) {
        for (CollSem &earlier : collSemWindow_) {
          if (earlier.id > c.id)
            break;
          earlier.observed = true;
        }
        break;
      }
    }
    if (pendingCollWaitSem_ == collSem) {
      pendingCollWaitSem_ = nullptr;
      pendingCollWaitId_ = 0;
    }
  }
  noteCompleted(target);

  // Deferred copies read parked buffers and wait on window semaphores, so they
  // land before either is released below.
  if (auto err = flushPendingD2H(UINT64_MAX))
    return err;

  // Free the buffers memFree parked whose submission has retired, dropping them
  // from the list so the next drain doesn't free them again. Under record-once
  // a retired buffer goes to the reuse pool instead (it is past its last
  // referencing submission, so handing it to a new allocation is safe); a
  // really-freed buffer first retires every retained command buffer naming it,
  // so no recorded descriptor dangles. memFree appends under submitMutex_, so
  // claim the ready entries under it too: two unlocked drains could retire one
  // buffer twice, which retirement turns into two live allocations sharing one
  // QAicBuf. Once claimed, an entry is this drain's alone.
  std::vector<FreedBuffer> ready;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    auto split = std::stable_partition(
        freedBuffers_.begin(), freedBuffers_.end(),
        [&](const FreedBuffer &buf) { return buf.submitNumber > target; });
    ready.assign(split, freedBuffers_.end());
    freedBuffers_.erase(split, freedBuffers_.end());
    for (const FreedBuffer &buf : ready)
      lastUse_.erase(buf.buf);
  }
  std::vector<FreedBuffer> unpooled;
  {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    for (const FreedBuffer &buf : ready) {
      if (buf.size > 0 && bufferPoolBytes_ + buf.size <= kBufferPoolMaxBytes) {
        bufferPool_[buf.size].push_back(buf.buf);
        bufferPoolBytes_ += buf.size;
      } else {
        unpooled.push_back(buf);
      }
    }
  }
  for (const FreedBuffer &buf : unpooled) {
    invalidateRetainedCbsFor(buf.buf);
    QAICDevice::cast(device()).releaseDdrBuffer(buf.buf, buf.size);
  }

  // Recycle both semaphore pools at the fully-drained point. With the main
  // stream drained to `target` (nextSubmitNumber_ unchanged) and no
  // armed-but-unconsumed collective edge (pendingCollWaitSem_ == nullptr),
  // every window semaphore has been signaled by a completed operation and
  // consumed by a now-completed main-stream submission. Freeing is still
  // deferred one full drain cycle so a semaphore is never released while a
  // submission that referenced it could still be in flight: free the
  // semaphores retired at the PREVIOUS full drain, then retire the current
  // windows. This bounds pool memory to about two drain cycles' worth of
  // operations. Guard re-checked under the lock so a submission racing in
  // defers the recycle to the next drain; do NOT retire while an edge is
  // unconsumed.
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    if (pendingCollWaitSem_ == nullptr && nextSubmitNumber_ == target) {
      // Command buffers retired from the record-once cache since the last
      // drain. Everything that referenced them has completed at this point,
      // so this is the first moment they can be released safely.
      {
        std::lock_guard<std::mutex> cbLock(retainedCbMutex_);
        freeRecordedCommandBuffers(retiredCbs_);
        retiredCbs_.clear();
        for (RetiringCbs &r : retiringCbs_)
          freeRecordedCommandBuffers(r.cbs);
        retiringCbs_.clear();
      }
      for (auto *s : retiredSems_)
        driver_.qaicJitSemaphoreFree(s);
      retiredSems_.clear();
      for (const CollSem &c : collSemWindow_)
        retiredSems_.push_back(c.sem);
      for (const ProducerSem &p : producerWindow_)
        retiredSems_.push_back(p.sem);
      collSemWindow_.clear();
      producerWindow_.clear();
      latestProducerSem_ = nullptr;
      collRetiredId_.store(lastCollId_, std::memory_order_release);
    }
  }
  return success();
}

// ----- Stream-ordered host copies -----

void QAICDeviceContext::noteCompleted(uint64_t submitNumber) const {
  uint64_t seen = completedSubmit_.load(std::memory_order_relaxed);
  while (seen < submitNumber &&
         !completedSubmit_.compare_exchange_weak(seen, submitNumber,
                                                 std::memory_order_acq_rel))
    ;
}

ErrorOr<uint64_t> QAICDeviceContext::queryCompletedSubmit() const {
  if (monoSem_ == nullptr)
    return uint64_t{0};
  QAicJitSemaphoreStatus_t status{};
  QStatus s = driver_.qaicJitSemaphoreQuery(monoSem_, &status);
  if (s != QS_SUCCESS)
    return Error("QAICDeviceContext::queryCompletedSubmit: " +
                 std::string(QStatusToString(s)));
  noteCompleted(status.semValue);
  return completedSubmit_.load(std::memory_order_acquire);
}

QAICDeviceContext::StreamPosition QAICDeviceContext::currentPosition() const {
  StreamPosition pos;
  std::lock_guard<std::mutex> d2hLock(d2hMutex_);
  std::lock_guard<std::mutex> lock(submitMutex_);
  pos.submitNumber = nextSubmitNumber_;
  pos.collId = pendingCollWaitId_;
  pos.d2hSeq = lastD2HSeq_;
  return pos;
}

ErrorOrSuccess QAICDeviceContext::waitForCollective(uint64_t collId) const {
  if (collId == 0 || collId <= collRetiredId_.load(std::memory_order_acquire))
    return success();
  QAicSemaphore *sem = nullptr;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    for (const CollSem &c : collSemWindow_) {
      if (c.id == collId) {
        sem = c.sem;
        break;
      }
    }
  }
  // Not in the window: recycled, so it completed.
  if (sem == nullptr)
    return success();
  QAicSemaphoreWait_t wait = {.sem = sem, .check = QAIC_SEM_CHK_GE, .value = 1};
  QStatus status = driver_.qaicJitSemaphoreWaitTimeout(&wait, nullptr);
  if (status != QS_SUCCESS)
    return Error("QAICDeviceContext::waitForCollective: "
                 "collective timed out or failed: " +
                 std::string(QStatusToString(status)));
  return success();
}

ErrorOr<bool> QAICDeviceContext::isCollectiveDone(uint64_t collId) const {
  if (collId == 0 || collId <= collRetiredId_.load(std::memory_order_acquire))
    return true;
  QAicSemaphore *sem = nullptr;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    for (const CollSem &c : collSemWindow_) {
      if (c.id == collId) {
        sem = c.sem;
        break;
      }
    }
  }
  if (sem == nullptr)
    return true;
  QAicJitSemaphoreStatus_t status{};
  QStatus s = driver_.qaicJitSemaphoreQuery(sem, &status);
  if (s != QS_SUCCESS)
    return Error("QAICDeviceContext::isCollectiveDone: " +
                 std::string(QStatusToString(s)));
  return status.semValue >= 1;
}

void QAICDeviceContext::consumeCollEdgeLocked(uint64_t consumer) const {
  for (CollSem &c : collSemWindow_) {
    if (c.id > pendingCollWaitId_)
      break;
    if (c.consumer == 0)
      c.consumer = consumer;
  }
  pendingCollWaitSem_ = nullptr;
  pendingCollWaitId_ = 0;
}

ErrorOrSuccess
QAICDeviceContext::waitForPosition(const StreamPosition &pos) const {
  if (pos.submitNumber > completedSubmit_.load(std::memory_order_acquire)) {
    if (auto err = waitForSubmitNumber(pos.submitNumber))
      return err;
    noteCompleted(pos.submitNumber);
  }
  if (auto err = waitForCollective(pos.collId))
    return err;
  if (auto err = flushPendingD2H(pos.d2hSeq))
    return err;
  retireCompleted();
  return success();
}

ErrorOr<bool>
QAICDeviceContext::isPositionReached(const StreamPosition &pos) const {
  if (pos.submitNumber > completedSubmit_.load(std::memory_order_acquire)) {
    auto doneOr = queryCompletedSubmit();
    if (doneOr.isError())
      return doneOr.takeError();
    if (*doneOr < pos.submitNumber)
      return false;
  }
  auto collDoneOr = isCollectiveDone(pos.collId);
  if (collDoneOr.isError())
    return collDoneOr.takeError();
  if (!*collDoneOr)
    return false;
  // Every copy up to pos follows work that has now completed, so this flush
  // does not wait on the device.
  if (auto err = flushPendingD2H(pos.d2hSeq))
    return err.takeError();
  return true;
}

ErrorOrSuccess QAICDeviceContext::flushPendingD2H(uint64_t uptoSeq) const {
  std::lock_guard<std::mutex> d2hLock(d2hMutex_);
  return flushPendingD2HLocked(uptoSeq);
}

ErrorOrSuccess
QAICDeviceContext::flushPendingD2HLocked(uint64_t uptoSeq) const {
  while (!pendingD2H_.empty() && pendingD2H_.front().seq <= uptoSeq) {
    const PendingD2H &p = pendingD2H_.front();
    if (p.submitNumber > completedSubmit_.load(std::memory_order_acquire)) {
      if (auto err = waitForSubmitNumber(p.submitNumber))
        return err;
      noteCompleted(p.submitNumber);
    }
    // A collective armed before the copy may still be writing its source.
    if (auto err = waitForCollective(p.collId))
      return err;
    QData dstData = {
        .size = p.byteSize,
        .data = reinterpret_cast<uint8_t *>(p.dst),
    };
    QStatus status = driver_.qaicJitDeviceBufferCopy(p.buf, &dstData,
                                                     Q_DIR_FROM_DEV, p.offset);
    if (status != QS_SUCCESS)
      return Error("QAICDeviceContext::flushPendingD2H: "
                   "failed to copy from device: " +
                   std::string(QStatusToString(status)));
    pendingD2H_.pop_front();
  }
  return success();
}

ErrorOrSuccess
QAICDeviceContext::flushPendingD2HTouching(const std::vector<QAicBuf *> &bufs,
                                           const void *hostPtr,
                                           size_t hostSize) const {
  std::lock_guard<std::mutex> d2hLock(d2hMutex_);
  if (pendingD2H_.empty())
    return success();
  const auto hostBegin = reinterpret_cast<uintptr_t>(hostPtr);
  const uintptr_t hostEnd = hostBegin + hostSize;
  uint64_t upto = 0;
  for (const PendingD2H &p : pendingD2H_) {
    const auto dstBegin = reinterpret_cast<uintptr_t>(p.dst);
    const bool writesHost = hostSize != 0 && dstBegin < hostEnd &&
                            hostBegin < dstBegin + p.byteSize;
    if (writesHost || std::find(bufs.begin(), bufs.end(), p.buf) != bufs.end())
      upto = p.seq;
  }
  if (upto == 0)
    return success();
  return flushPendingD2HLocked(upto);
}

ErrorOrSuccess QAICDeviceContext::waitForBufferIdle(QAicBuf *buf) const {
  uint64_t last = 0;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    auto it = lastUse_.find(buf);
    if (it == lastUse_.end())
      return success();
    last = it->second;
  }
  if (last <= completedSubmit_.load(std::memory_order_acquire))
    return success();
  if (auto err = waitForSubmitNumber(last))
    return err;
  noteCompleted(last);
  return success();
}

QAicBuf *QAICDeviceContext::takeParkedBufferOfSize(size_t size) const {
  // Same exclusions as retireCompleted: a buffer a deferred device-to-host
  // copy has yet to read, or that a collective may still write, stays parked.
  std::vector<QAicBuf *> referenced;
  {
    std::lock_guard<std::mutex> d2hLock(d2hMutex_);
    for (const PendingD2H &p : pendingD2H_)
      referenced.push_back(p.buf);
  }
  const uint64_t collRetired = collRetiredId_.load(std::memory_order_acquire);
  std::lock_guard<std::mutex> lock(submitMutex_);
  for (auto it = freedBuffers_.rbegin(); it != freedBuffers_.rend(); ++it) {
    if (it->size != size || it->collId > collRetired ||
        std::find(referenced.begin(), referenced.end(), it->buf) !=
            referenced.end())
      continue;
    QAicBuf *buf = it->buf;
    freedBuffers_.erase(std::next(it).base());
    return buf;
  }
  return nullptr;
}

void QAICDeviceContext::retireCompleted() const {
  auto doneOr = queryCompletedSubmit();
  if (doneOr.isError())
    return;
  const uint64_t done = *doneOr;

  std::vector<QAicBuf *> referenced;
  // Pending copies wait on their collective, so it stays in the window.
  uint64_t firstPendingColl = UINT64_MAX;
  {
    std::lock_guard<std::mutex> d2hLock(d2hMutex_);
    for (const PendingD2H &p : pendingD2H_) {
      referenced.push_back(p.buf);
      if (p.collId != 0)
        firstPendingColl = std::min(firstPendingColl, p.collId);
    }
  }

  std::lock_guard<std::mutex> lock(submitMutex_);
  submitsSinceRetire_ = 0;
  // Command-buffer sets evicted from the record-once cache since the last
  // pass. Nothing submits an evicted set again, so the current submission
  // number bounds every use of it; a batch is freed once the device has
  // completed that submission. The full drain frees them outright instead.
  {
    std::lock_guard<std::mutex> cbLock(retainedCbMutex_);
    if (!retiredCbs_.empty()) {
      retiringCbs_.push_back({nextSubmitNumber_, std::move(retiredCbs_)});
      retiredCbs_.clear();
    }
    std::erase_if(retiringCbs_, [&](RetiringCbs &r) {
      if (r.submitNumber > done)
        return false;
      freeRecordedCommandBuffers(r.cbs);
      return true;
    });
  }
  // One pass of slack between a semaphore's last signal and its free, as the
  // full drain keeps.
  for (auto *s : incRetiredSems_)
    driver_.qaicJitSemaphoreFree(s);
  incRetiredSems_.clear();
  // A collective's semaphore is done once a completed submission waited on it
  // or on a later collective (the collective stream completes in order).
  while (!collSemWindow_.empty()) {
    const CollSem &c = collSemWindow_.front();
    const bool complete = c.observed || (c.consumer != 0 && c.consumer <= done);
    if (!complete || c.id >= firstPendingColl)
      break;
    incRetiredSems_.push_back(c.sem);
    collRetiredId_.store(c.id, std::memory_order_release);
    collSemWindow_.pop_front();
  }
  const uint64_t collRetired = collRetiredId_.load(std::memory_order_acquire);
  std::erase_if(producerWindow_, [&](const ProducerSem &p) {
    if (p.sem == latestProducerSem_ || p.submitNumber > done)
      return false;
    if (p.handedOut && (p.linkedColl == 0 || p.linkedColl > collRetired))
      return false;
    if (p.crossDevice) {
      QAicJitSemaphoreStatus_t status{};
      if (driver_.qaicJitSemaphoreQuery(p.sem, &status) != QS_SUCCESS ||
          status.semValue < 1)
        return false;
    }
    incRetiredSems_.push_back(p.sem);
    return true;
  });
  std::erase_if(freedBuffers_, [&](const FreedBuffer &f) {
    if (f.submitNumber > done || f.collId > collRetired ||
        std::find(referenced.begin(), referenced.end(), f.buf) !=
            referenced.end())
      return false;
    recycleFreedBufferLocked(f);
    return true;
  });
}

// ----- Sync entry: record, submit, wait, all in one call. -----

// Execute JIT function with specific buffer descriptors (synchronous).
ErrorOrSuccess QAICDeviceContext::executeJitFunction(
    const DeviceFunction &func, const QAicBufferDescriptor_t *perCoreDescs,
    uint32_t numDescsPerCore, uint32_t numCores, QAicThreadBitmap_t threadMask,
    const JitScalarArg *scalarArgs) const {
  // Zero cores or threads launches nothing.
  if (numCores == 0 || threadMask == 0)
    return success();

  if (auto err = ensureJitInitialized(); err.isError())
    return err.takeError();

  uint32_t actualNumCores = std::min(
      numCores, static_cast<uint32_t>(QAICDevice::cast(device()).nspCount));

  auto recOr = recordCommandBuffers(func, perCoreDescs, numDescsPerCore,
                                    actualNumCores, threadMask, scalarArgs);
  if (recOr.isError())
    return recOr.takeError();
  std::vector<QAicCommandBuffer *> cmdBufList = std::move(recOr.get());

  if (auto err = flushPendingD2H(UINT64_MAX)) {
    for (auto *cb : cmdBufList)
      driver_.qaicJitCommandBufferFree(cb);
    return err;
  }

  auto snOr = submitRecorded(cmdBufList);
  if (snOr.isError()) {
    // submitRecorded only frees the command buffers on success; free them
    // here on the submit-failure path.
    freeRecordedCommandBuffers(cmdBufList);
    return snOr.takeError();
  }

  // Command buffers were freed by submitRecorded; just wait for completion.
  auto waitErr = waitForSubmitNumber(snOr.get());

  return waitErr;
}

void QAICDeviceContext::invalidateRetainedCbsFor(QAicBuf *buf) const {
  uint64_t needle = reinterpret_cast<uint64_t>(buf);
  std::lock_guard<std::mutex> lock(retainedCbMutex_);
  for (auto it = retainedJitCbs_.begin(); it != retainedJitCbs_.end();) {
    // Descriptor buffer pointers sit at key[2 + 3*i]; scalar bytes follow
    // after a length marker, so a value collision there is possible but only
    // costs a spurious re-record, never a stale descriptor.
    if (std::find(it->first.begin(), it->first.end(), needle) !=
        it->first.end()) {
      retiredCbs_.insert(retiredCbs_.end(), it->second.begin(),
                         it->second.end());
      it = retainedJitCbs_.erase(it);
    } else {
      ++it;
    }
  }
}

void QAICDeviceContext::recycleFreedBufferLocked(const FreedBuffer &f) const {
  lastUse_.erase(f.buf);
  // Past its last referencing submission, so a new allocation may take it.
  if (f.size > 0) {
    std::lock_guard<std::mutex> lock(allocatorMutex_);
    if (bufferPoolBytes_ + f.size <= kBufferPoolMaxBytes) {
      bufferPool_[f.size].push_back(f.buf);
      bufferPoolBytes_ += f.size;
      return;
    }
  }
  invalidateRetainedCbsFor(f.buf);
  QAICDevice::cast(device()).releaseDdrBuffer(f.buf, f.size);
}

ErrorOrSuccess QAICDeviceContext::enqueueAsyncJitFunctionRetained(
    const DeviceFunction &func, const QAicBufferDescriptor_t *perCoreDescs,
    uint32_t numDescsPerCore, uint32_t numCores, QAicThreadBitmap_t threadMask,
    const JitScalarArg *scalarArgs) {
  // Zero cores or threads launches nothing.
  if (numCores == 0 || threadMask == 0)
    return success();
  uint32_t actualNumCores = std::min(
      numCores, static_cast<uint32_t>(QAICDevice::cast(device()).nspCount));

  std::vector<QAicBuf *> usedBufs;
  if (asyncHostCopies()) {
    for (uint32_t i = 0, e = numDescsPerCore * actualNumCores; i < e; ++i) {
      if (scalarArgs && scalarArgs[i % numDescsPerCore].data)
        continue;
      const QAicBufferDescriptor_t &desc = perCoreDescs[i];
      // Zero-length placeholders (dangling-sentinel args) are never accessed.
      if (desc.length == 0 || std::find(usedBufs.begin(), usedBufs.end(),
                                        desc.buffer) != usedBufs.end())
        continue;
      usedBufs.push_back(desc.buffer);
    }
    // The kernel may overwrite a deferred copy's source, so the copy runs
    // first.
    if (auto err = flushPendingD2HTouching(usedBufs))
      return err;
  }

  // The full recording identity: function, launch shape, every descriptor's
  // (buffer, offset, length), and every scalar's VALUE bytes -- scalars are
  // baked into the command buffer at record time, so a changed scalar with
  // unchanged buffers must miss. Buffer identity (QAicBuf*) is stable under
  // the record-once pool: pooled buffers are never driver-freed, and a real
  // free retires every entry naming it (invalidateRetainedCbsFor), so a key
  // hit can never resubmit a recording whose descriptors dangle -- the two
  // faults that sank the HWB-529-era cache.
  std::vector<uint64_t> key;
  key.reserve(4 + 3 * numDescsPerCore * actualNumCores + numDescsPerCore);
  // The function's NAME, not the wrapper address: qaic_load_jit_function
  // mints a fresh DeviceFunction object per call, so an address key can
  // never repeat for those callers, while the mangled kernel name is unique per
  // instantiation and stable across calls.
  key.push_back(std::hash<std::string>{}(func.name()));
  key.push_back(func.name().size());
  key.push_back((static_cast<uint64_t>(actualNumCores) << 32) | threadMask);
  for (uint32_t i = 0; i < numDescsPerCore * actualNumCores; ++i) {
    key.push_back(reinterpret_cast<uint64_t>(perCoreDescs[i].buffer));
    key.push_back(perCoreDescs[i].offset);
    key.push_back(perCoreDescs[i].length);
  }
  key.push_back(scalarArgs ? numDescsPerCore : 0);
  if (scalarArgs) {
    for (uint32_t i = 0; i < numDescsPerCore; ++i) {
      const uint8_t *bytes = scalarArgs[i].data;
      if (!bytes) {
        key.push_back(0);
        continue;
      }
      key.push_back(scalarArgs[i].size);
      for (uint32_t b = 0; b < scalarArgs[i].size; b += 8) {
        uint64_t word = 0;
        memcpy(&word, bytes + b, std::min<uint32_t>(8, scalarArgs[i].size - b));
        key.push_back(word);
      }
    }
  }

  // Copied out under the lock, not aliased: a concurrent eviction clears the
  // map, and dereferencing a map entry after unlock would read freed handles.
  std::vector<QAicCommandBuffer *> cbs;
  bool hit = false;
  {
    std::lock_guard<std::mutex> lock(retainedCbMutex_);
    auto it = retainedJitCbs_.find(key);
    if (it != retainedJitCbs_.end()) {
      cbs = it->second;
      hit = true;
      ++retainedCbHits_;
    }
    // Contexts are deliberately leaked at process exit, so the destructor
    // stats never print; report periodically instead when asked.
    static bool stats = [] {
      const char *v = getenv("QAIC_RECORD_ONCE_STATS");
      return v && *v && strcmp(v, "0") != 0;
    }();
    if (stats && (retainedCbHits_ + retainedCbMisses_ + 1) % 500 == 0)
      fprintf(stderr, "[record-once] cb hits=%llu misses=%llu pooledMB=%zu\n",
              static_cast<unsigned long long>(retainedCbHits_),
              static_cast<unsigned long long>(retainedCbMisses_ + !hit),
              bufferPoolBytes_ >> 20);
  }

  if (!hit) {
    static bool dbg = [] {
      const char *v = getenv("QAIC_RECORD_ONCE_DEBUG");
      return v && *v && strcmp(v, "0") != 0;
    }();
    if (dbg) {
      fprintf(stderr,
              "[ro-miss] fn=%p nd=%u d0=%p+%llu/%llu d1=%p+%llu d2=%p"
              " dlast=%p sc0=%llu\n",
              (const void *)&func, numDescsPerCore,
              (void *)perCoreDescs[0].buffer,
              (unsigned long long)perCoreDescs[0].offset,
              (unsigned long long)perCoreDescs[0].length,
              (void *)perCoreDescs[1].buffer,
              (unsigned long long)perCoreDescs[1].offset,
              numDescsPerCore > 2 ? (void *)perCoreDescs[2].buffer : nullptr,
              (void *)perCoreDescs[numDescsPerCore - 1].buffer,
              (scalarArgs && scalarArgs[0].data)
                  ? (unsigned long long)*reinterpret_cast<const uint64_t *>(
                        scalarArgs[0].data)
                  : 0ull);
    }
    // Bound the map; staged for release at the fully-drained point rather
    // than freed here, since an evicted batch may belong to an in-flight
    // submission.
    auto recOr = recordCommandBuffers(func, perCoreDescs, numDescsPerCore,
                                      actualNumCores, threadMask, scalarArgs);
    if (recOr.isError())
      return recOr.takeError();
    cbs = std::move(recOr.get());
    std::lock_guard<std::mutex> lock(retainedCbMutex_);
    ++retainedCbMisses_;
    if (retainedJitCbs_.size() >= kMaxRetainedJitCbSets) {
      for (auto &entry : retainedJitCbs_)
        retiredCbs_.insert(retiredCbs_.end(), entry.second.begin(),
                           entry.second.end());
      retainedJitCbs_.clear();
    }
    retainedJitCbs_[key] = cbs;
  }

  // The map owns the recording; submit without freeing.
  auto snOr = submitRecorded(cbs, /*freeAfterSubmit=*/false,
                             asyncHostCopies() ? &usedBufs : nullptr);
  if (snOr.isError())
    return snOr.takeError();
  if (dragonflySyncAll())
    return waitForSubmitNumber(snOr.get());

  // Nothing drains the stream in steady state, so retire what has completed.
  if (asyncHostCopies()) {
    bool retire = false;
    {
      std::lock_guard<std::mutex> lock(submitMutex_);
      retire = ++submitsSinceRetire_ >= 32;
    }
    if (retire)
      retireCompleted();
  }
  return success();
}

ErrorOrSuccess QAICDeviceContext::enqueueAsyncJitFunction(
    const DeviceFunction &func, const QAicBufferDescriptor_t *perCoreDescs,
    uint32_t numDescsPerCore, uint32_t numCores, QAicThreadBitmap_t threadMask,
    const JitScalarArg *scalarArgs) {
  if (auto err = ensureJitInitialized(); err.isError())
    return err.takeError();

  return enqueueAsyncJitFunctionRetained(func, perCoreDescs, numDescsPerCore,
                                         numCores, threadMask, scalarArgs);
}

ErrorOrSuccess QAICDeviceContext::submitRetainedBatch(
    const std::vector<QAicCommandBuffer *> &cmdBufList) const {
  if (auto err = ensureJitInitialized(); err.isError())
    return err.takeError();

  // The batch's buffers aren't tracked, so any deferred copy may have its
  // source overwritten by it.
  if (auto err = flushPendingD2H(UINT64_MAX))
    return err;

  // Resubmit the pre-recorded batch WITHOUT freeing (the graph owns and reuses
  // the command buffers across replays). Mirrors enqueueAsyncJitFunction's
  // completion semantics: async by default, forced-sync under
  // dragonflySyncAll().
  auto snOr = submitRecorded(cmdBufList, /*freeAfterSubmit=*/false);
  if (snOr.isError())
    return snOr.takeError();

  if (dragonflySyncAll())
    return waitForSubmitNumber(snOr.get());

  return success();
}

ErrorOr<DeviceGraphBuilderRef>
QAICDeviceContext::createGraphBuilder(DeviceGraphMemoryPoolRef pool) {
  return QAICDeviceGraphBuilder::create(*this, std::move(pool));
}

// ===== QAICJitFunction ===== //

QAICJitFunction::QAICJitFunction(const std::string &name,
                                 const QAICDriver &driver,
                                 QAicDevice *jitDevice,
                                 QAicDeviceExecutable *executable,
                                 std::vector<uint8_t> elfData,
                                 StringRef debugName)
    : DeviceFunctionCacheEntry(name), driver_(driver), jitDevice_(jitDevice),
      executable_(executable), elfData_(std::move(elfData)),
      debugName_(debugName.str()) {}

QAICJitFunction::~QAICJitFunction() {
  if (executable_) {
    driver_.qaicJitDeviceExecutableFree(executable_);
    executable_ = nullptr;
  }
  // Note: jitDevice_ is borrowed, not owned - don't free it here
}

const QAICDriver &QAICJitFunction::qaicDriver() const { return driver_; }

QAicDevice *QAICJitFunction::jitDevice() const { return jitDevice_; }

QAicDeviceExecutable *QAICJitFunction::executable() const {
  return executable_;
}

const QAICJitFunction *
QAICJitFunction::cast(const DeviceFunctionCacheEntry *entry) {
  return static_cast<const QAICJitFunction *>(entry);
}

// ===== QAICJitDeviceFunction ===== //

QAICJitDeviceFunction::QAICJitDeviceFunction(QAICDeviceContext &context,
                                             QAICJitFunctionRef jitFunc)
    : DeviceFunction(context), jitFunc_(std::move(jitFunc)) {}

QAICJitDeviceFunction::~QAICJitDeviceFunction() = default;

const std::string &QAICJitDeviceFunction::name() const {
  return jitFunc_->name();
}

const std::string &QAICJitDeviceFunction::debugName() const {
  return jitFunc_->debugName();
}

ErrorOrSuccess QAICJitDeviceFunction::copyToNamedConstant(const char *name,
                                                          const void *data,
                                                          size_t byteSize) {
  return Error("QAICJitDeviceFunction::copyToNamedConstant not supported");
}

ErrorOr<int32_t> QAICJitDeviceFunction::getAttribute(int32_t code) {
  return Error("QAICJitDeviceFunction::getAttribute not supported");
}

QAicDeviceExecutable *QAICJitDeviceFunction::executable() const {
  return jitFunc_->executable();
}

QAicDevice *QAICJitDeviceFunction::jitDevice() const {
  return jitFunc_->jitDevice();
}

const QAICJitDeviceFunction &
QAICJitDeviceFunction::cast(const DeviceFunction &func) {
  assert(func.context().device().api() == QAICDevice::api);
  return static_cast<const QAICJitDeviceFunction &>(func);
}

const QAICJitDeviceFunction *
QAICJitDeviceFunction::verified_cast(const DeviceFunction *func) {
  // Through the context's own checked cast, for the reason above.
  if (!func || !QAICDeviceContext::verified_cast(&func->context()))
    return nullptr;
  return static_cast<const QAICJitDeviceFunction *>(func);
}
