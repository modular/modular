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
// This file implements the allocator interfaces and the `MemoryManagerTarget`
// over the legacy driver.
//
//===----------------------------------------------------------------------===//

#include "DeviceAllocator.h"
#include "MLRT/lib/Driver/MemoryManager/MemoryManager.h"
#include "MLRT/lib/Driver/MemoryManager/MemoryManagerFactory.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace M::Driver {

// The allocator enums share their values with the legacy driver's, so that
// conversion is a cast. See `AllocatorContext`.
static_assert(static_cast<uint8_t>(AllocatorContext::AllocMode::HOST) ==
              static_cast<uint8_t>(Device::AllocMode::HOST));
static_assert(static_cast<uint8_t>(AllocatorContext::AllocMode::SYNC) ==
              static_cast<uint8_t>(Device::AllocMode::SYNC));
static_assert(static_cast<uint8_t>(AllocatorContext::AllocMode::ASYNC) ==
              static_cast<uint8_t>(Device::AllocMode::ASYNC));
static_assert(static_cast<uint8_t>(AllocatorContext::FreeKind::HOST) ==
              static_cast<uint8_t>(Device::FreeKind::HOST));
static_assert(static_cast<uint8_t>(AllocatorContext::FreeKind::DEVICE) ==
              static_cast<uint8_t>(Device::FreeKind::DEVICE));

AllocatorContext::AllocMode toAllocatorAllocMode(Device::AllocMode mode) {
  return static_cast<AllocatorContext::AllocMode>(mode);
}

Device::MemInfo toDeviceMemInfo(const AllocatorMemInfo &info) {
  Device::MemInfo out;
  out.total = info.total;
  out.free = info.free;
  return out;
}

static AllocatorMemInfo toAllocatorMemInfo(const Device::MemInfo &info) {
  AllocatorMemInfo out;
  out.total = info.total;
  out.free = info.free;
  return out;
}

ErrorOrSuccess DeviceAllocatorChunks::chunkAlloc(void **ptr, size_t byteSize,
                                                 bool isHost) {
  return device_.chunkAlloc(ptr, byteSize, isHost);
}

ErrorOrSuccess DeviceAllocatorChunks::chunkFree(void *ptr, bool isHost) {
  return device_.chunkFree(ptr, isHost);
}

ErrorOr<AllocatorMemInfo> DeviceAllocatorChunks::getMemoryInfo() const {
  ErrorOr<Device::MemInfo> info = device_.getMemoryInfo();
  if (info.isError())
    return info.takeError();
  return toAllocatorMemInfo(*info);
}

ErrorOr<void *> DeviceAllocatorVmm::vmmAddressReserve(size_t byteSize) {
  return device_.vmmAddressReserve(byteSize);
}

ErrorOrSuccess DeviceAllocatorVmm::vmmAddressFree(void *va, size_t byteSize) {
  return device_.vmmAddressFree(va, byteSize);
}

ErrorOr<uint64_t> DeviceAllocatorVmm::vmmCreate(size_t byteSize) {
  return device_.vmmCreate(byteSize);
}

ErrorOrSuccess DeviceAllocatorVmm::vmmRelease(uint64_t handle) {
  return device_.vmmRelease(handle);
}

ErrorOrSuccess DeviceAllocatorVmm::vmmMapAndSetAccess(void *va, size_t byteSize,
                                                      uint64_t handle) {
  return device_.vmmMapAndSetAccess(va, byteSize, handle);
}

ErrorOrSuccess DeviceAllocatorVmm::vmmUnmap(void *va, size_t byteSize) {
  return device_.vmmUnmap(va, byteSize);
}

ErrorOrSuccess DeviceAllocatorVmm::vmmMap(void *va, size_t byteSize,
                                          uint64_t handle) {
  return device_.vmmMap(va, byteSize, handle);
}

ErrorOrSuccess DeviceAllocatorVmm::vmmSetAccess(void *va, size_t byteSize) {
  return device_.vmmSetAccess(va, byteSize);
}

namespace {

// A `DeviceEvent` as the memory manager sees it.
class DeviceAllocatorEvent final : public AllocatorEvent {
public:
  // Returns a null ref for a null `event`, never a wrapper around one: the
  // free list reads a null base-stream event as a stream that is its own base.
  static ErrorOr<AllocatorEventRef> wrap(ErrorOr<DeviceEventRef> event) {
    if (event.isError())
      return event.takeError();
    DeviceEventRef ref = event.takeValue();
    if (!ref)
      return AllocatorEventRef();
    return AllocatorEventRef::take(new DeviceAllocatorEvent(std::move(ref)));
  }

  // REQUIRES: `event` came from `wrap`.
  static DeviceEvent &unwrap(AllocatorEvent &event) {
    return *static_cast<DeviceAllocatorEvent &>(event).event_;
  }

  ErrorOr<bool> isReady() const override { return event_->isReady(); }
  ErrorOrSuccess synchronize() override { return event_->synchronize(); }

private:
  explicit DeviceAllocatorEvent(DeviceEventRef event)
      : event_(std::move(event)) {}

  DeviceEventRef event_;
};

} // namespace

// Forwards each call to the `DeviceContext`, which befriends it for the
// protected `memAlloc` and `memFree`.
class DeviceAllocatorContext final : public AllocatorContext {
public:
  explicit DeviceAllocatorContext(DeviceContext &context) : context_(context) {}

  ErrorOr<AllocatorEventRef> enqueueEvent() override {
    return DeviceAllocatorEvent::wrap(context_.enqueueEvent());
  }
  ErrorOr<AllocatorEventRef> enqueueBaseStreamEvent() override {
    return DeviceAllocatorEvent::wrap(context_.enqueueBaseStreamEvent());
  }
  ErrorOrSuccess enqueueWaitFor(AllocatorEvent &event) override {
    return context_.enqueueWaitFor(DeviceAllocatorEvent::unwrap(event));
  }

  bool isGraphCapturing() const override { return context_.isGraphCapturing(); }
  bool isBaseStreamCapturing() const override {
    return context_.isBaseStreamCapturing();
  }

  ErrorOrSuccess pollPendingEvents() override {
    return context_.pollPendingEvents();
  }
  bool flushIdleStreamViews() override {
    return context_.flushIdleStreamViews();
  }

  ErrorOrSuccess memAlloc(void **ptr, size_t byteSize,
                          AllocMode mode) override {
    return context_.memAlloc(ptr, byteSize,
                             static_cast<Device::AllocMode>(mode));
  }
  ErrorOrSuccess memFree(void *ptr, FreeKind kind) override {
    return context_.memFree(ptr, static_cast<Device::FreeKind>(kind));
  }

  ErrorOrSuccess enqueueSetMemory(void *dst, size_t byteSize, uint64_t val,
                                  size_t valSize) override {
    return context_.enqueueSetMemory(dst, byteSize, val, valSize);
  }
  ErrorOrSuccess enqueueCopyFromDevice(void *dst, const void *src,
                                       size_t byteSize) override {
    return context_.enqueueCopyFromDevice(dst, src, byteSize);
  }
  ErrorOrSuccess synchronize() override { return context_.synchronize(); }

private:
  DeviceContext &context_;
};

std::unique_ptr<MemoryManagerFreeList>
createFreeListForContext(DeviceContext &context, MemoryManager &memoryManager,
                         MemoryManagerFreeList *parent, bool disableFlush,
                         std::string label) {
  bool redzones = context.isDebugAllocatorEnabled("out-of-bounds");
  // `poison-all` is the allocator-layer counterpart to the graph-driver's
  // type-aware `uninitialized-poison` (see Device::createDeviceMemory): it has
  // no dtype information, so it fills *every* allocation body with a raw byte
  // pattern rather than a type-specific sentinel. See the MemoryManagerOverview
  // doc (`MODULAR_DEBUG_DEVICE_ALLOCATOR`) for how the two tiers relate.
  bool poison = context.isDebugAllocatorEnabled("poison-all");
  return std::make_unique<MemoryManagerFreeList>(
      std::make_unique<DeviceAllocatorContext>(context), memoryManager, parent,
      disableFlush, std::move(label), redzones, poison);
}

namespace {

// A `Device` as the memory manager factories see it. The legacy backends'
// memory manager rules live here rather than in the factories.
class DeviceMemoryManagerTarget final : public MemoryManagerTarget {
public:
  explicit DeviceMemoryManagerTarget(Device &device) : device_(device) {}

  StringRef api() const override { return device_.api(); }
  int id() const override { return device_.id(); }

  bool vmmSupported() const override { return device_.vmmSupported(); }
  bool vmmEnabledByDefault() const override {
    return device_.vmmEnabledByDefault();
  }
  ErrorOr<size_t> vmmGranularity() const override {
    return device_.vmmGranularity();
  }

  bool honorsMemoryManagerOnly() const override {
    return device_.api() != Device::cpuAPI;
  }
  size_t defaultLargeAllocAlignment() const override {
    return device_.api() == Device::hipAPI ? 2 * 1024 * 1024 : 0;
  }
  // Metal tracks buffers by exact pointer match, but the memory manager
  // sub-allocates offset pointers that aren't in the tracking map.
  // TODO: GEX-2688 - Enable host memory manager for Metal.
  bool hostMemoryManagerSupported() const override {
    return device_.api() != Device::metalAPI;
  }
  size_t maxChunkSize() const override {
    ErrorOr<size_t> max = device_.maxSingleAllocationSize();
    return max.isError() ? 0 : *max;
  }

  int64_t configAsInt(StringRef key, int64_t defaultValue,
                      bool *isDefault) const override {
    return DeviceContext::configAsInt(key, defaultValue, isDefault);
  }
  bool configAsBool(StringRef key, bool defaultValue) const override {
    return DeviceContext::configAsBool(key, defaultValue);
  }

  std::unique_ptr<AllocatorChunks> makeChunks() const override {
    return std::make_unique<DeviceAllocatorChunks>(device_);
  }
  std::unique_ptr<AllocatorVmm> makeVmm() const override {
    // On AMD (HIP) VMM is opt-in: vmmEnabledByDefault() is false, so it takes
    // an explicit `memory_manager_vmm=1`. HIP caps how much memory a process
    // may have VMM-mapped at once -- past roughly 1.7 TiB summed across devices
    // (8x MI355X, ROCm 7.2.4) hipMemSetAccess starts returning
    // hipErrorInvalidValue, and the ceiling falls further as more access
    // descriptors are granted per mapping, since every P2P peer gets access to
    // every granule. Four GPUs at the default budget stay under it; eight do
    // not, and need `memory_manager_size` clamped to roughly 192 GiB per
    // device. GEX-4056 has the measurements and a standalone reproducer for
    // re-measuring the ceiling on a given node.
    //
    // Enabling it was previously refused outright, on the belief that VMM
    // leaked VRAM until the node was rebooted. That does not reproduce: on ROCm
    // 7.2.4 / amdgpu 6.16.13, SIGKILLing both a standalone VMM workload (1.6
    // TiB across 8 GPUs) and a VMM-enabled MAX serve returns every byte within
    // seconds.
    if (device_.api() == Device::hipAPI)
      llvm::errs() << "DeviceContext.MemoryManager: VMM is enabled on an AMD "
                      "GPU via memory_manager_vmm. HIP limits total VMM-mapped "
                      "memory per process; if mapping fails with "
                      "hipErrorInvalidValue, clamp memory_manager_size so the "
                      "budget summed across devices stays under ~1.6 TiB "
                      "(GEX-4056).\n";
    return std::make_unique<DeviceAllocatorVmm>(device_);
  }

private:
  Device &device_;
};

} // namespace

std::unique_ptr<MemoryManager> createDisabledMemoryManager(Device &device,
                                                           size_t alignment) {
  return createDisabledMemoryManager(DeviceMemoryManagerTarget(device),
                                     alignment);
}

std::unique_ptr<MemoryManager>
createDeviceMemoryManager(Device &device, Device::MemInfo memInfo,
                          size_t alignment, int64_t memoryLimit,
                          int64_t largeAllocAlignmentOverride) {
  return createDeviceMemoryManager(DeviceMemoryManagerTarget(device),
                                   toAllocatorMemInfo(memInfo), alignment,
                                   memoryLimit, largeAllocAlignmentOverride);
}

std::unique_ptr<MemoryManager> createHostMemoryManager(Device &device,
                                                       size_t alignment) {
  return createHostMemoryManager(DeviceMemoryManagerTarget(device), alignment);
}

} // namespace M::Driver
