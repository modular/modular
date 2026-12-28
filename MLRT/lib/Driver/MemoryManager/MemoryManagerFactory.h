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
// This file declares the factories that configure a `MemoryManager` from
// defaults and the driver config, so that every driver sizes its managers by
// the same rules.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_LIB_DRIVER_MEMORYMANAGER_MEMORYMANAGERFACTORY_H
#define MLRT_LIB_DRIVER_MEMORYMANAGER_MEMORYMANAGERFACTORY_H

#include "MLRT/lib/Driver/MemoryManager/AllocatorBacking.h"
#include "MLRT/lib/Driver/MemoryManager/MemoryManager.h"
#include "Support/ErrorOr.h"

#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace M::Driver {

// The device a driver builds managers for: what the factories need to know
// about it, and the backing its managers allocate from.
class MemoryManagerTarget {
public:
  virtual ~MemoryManagerTarget() = default;

  // Name the managers in log lines: "cuda[0]", or "cuda[0 - host]".
  virtual llvm::StringRef api() const = 0;
  virtual int id() const = 0;

  virtual bool vmmSupported() const = 0;
  // Whether VMM is on when `memory_manager_vmm` is unset.
  virtual bool vmmEnabledByDefault() const = 0;
  // REQUIRES: vmmSupported(), which implies this succeeds.
  virtual ErrorOr<size_t> vmmGranularity() const = 0;

  // Whether `memory_manager_only` applies to the device's manager.
  virtual bool honorsMemoryManagerOnly() const { return true; }
  // The start alignment large blocks get when
  // `memory_manager_large_alloc_alignment` is unset, or 0 for none.
  virtual size_t defaultLargeAllocAlignment() const { return 0; }
  // Whether the device gets a host manager with a budget.
  virtual bool hostMemoryManagerSupported() const { return true; }
  // The largest chunk `makeChunks()` can allocate at once; 0 means no limit.
  virtual size_t maxChunkSize() const = 0;

  // Read `key` from the driver's "device-context" config. `isDefault`, when
  // not null, is set when the key is unset or does not parse.
  virtual int64_t configAsInt(llvm::StringRef key, int64_t defaultValue,
                              bool *isDefault = nullptr) const = 0;
  virtual bool configAsBool(llvm::StringRef key, bool defaultValue) const = 0;

  virtual std::unique_ptr<AllocatorChunks> makeChunks() const = 0;
  virtual std::unique_ptr<AllocatorVmm> makeVmm() const = 0;
};

// `memInfo` holds the device's total and free memory; an unset `memInfo.free`
// sizes the manager against `memInfo.total`. `memoryLimit` (bytes) caps the
// manager; -1 uses the default limit. `largeAllocAlignmentOverride` (bytes) is
// the start alignment given to large blocks, rounded up to a power of 2; 0
// disables it and -1 takes the value from the config.
std::unique_ptr<MemoryManager>
createDeviceMemoryManager(const MemoryManagerTarget &target,
                          const AllocatorMemInfo &memInfo, size_t alignment,
                          int64_t memoryLimit = -1,
                          int64_t largeAllocAlignmentOverride = -1);
std::unique_ptr<MemoryManager>
createHostMemoryManager(const MemoryManagerTarget &target, size_t alignment);
// A device memory manager with no budget, for devices that run without one.
std::unique_ptr<MemoryManager>
createDisabledMemoryManager(const MemoryManagerTarget &target,
                            size_t alignment);

// The options the factories above build their managers with.
// `deviceMemoryManagerOptions` returns none when `memoryLimit` or the config
// disables the manager, and the factory then builds a disabled one.
std::optional<MemoryManagerOptions>
deviceMemoryManagerOptions(const MemoryManagerTarget &target,
                           const AllocatorMemInfo &memInfo, size_t alignment,
                           int64_t memoryLimit = -1,
                           int64_t largeAllocAlignmentOverride = -1);
MemoryManagerOptions hostMemoryManagerOptions(const MemoryManagerTarget &target,
                                              size_t alignment);
MemoryManagerOptions
disabledMemoryManagerOptions(const MemoryManagerTarget &target,
                             size_t alignment);

} // namespace M::Driver

#endif // MLRT_LIB_DRIVER_MEMORYMANAGER_MEMORYMANAGERFACTORY_H
