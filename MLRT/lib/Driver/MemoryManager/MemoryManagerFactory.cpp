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

#include "MemoryManagerFactory.h"
#include "Support/StringExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

static constexpr int KB = 1024;                  // NOLINT
static constexpr size_t GB = 1024 * 1024 * 1024; // NOLINT

// Ceiling on memory_manager_vmm_drain_budget_ms; see where it is read.
static constexpr int64_t kMaxDrainBudgetMs = 60 * 1000;

namespace M::Driver {

static bool memoryManagerOnlyMode(const MemoryManagerTarget &target) {
  return target.honorsMemoryManagerOnly() &&
         target.configAsBool("memory_manager_only", false);
}

static std::string label(const MemoryManagerTarget &target, bool isHost) {
  return (target.api() + "[" + llvm::Twine(target.id()) +
          (isHost ? " - host]" : "]"))
      .str();
}

// The options every factory takes from the config. The factory fills in the
// geometry and the label.
static MemoryManagerOptions
readOptionsFromConfig(const MemoryManagerTarget &target, size_t alignment) {
  MemoryManagerOptions options;
  options.alignment = alignment;

  // Zero disables the drain retry; anything else is a pass count.
  options.drainRetries = std::max<int64_t>(
      0, target.configAsInt("memory_manager_vmm_drain_retries",
                            options.drainRetries));
  // Converting to the clock's nanoseconds overflows a signed 64-bit count
  // somewhere past 9.2e12 ms, and a wrapped deadline lands in the past, so an
  // operator setting a huge budget to mean "no time limit" would silently get
  // a single pass. A minute is already far past anything useful here.
  options.drainBudgetMs = std::clamp<int64_t>(
      target.configAsInt("memory_manager_vmm_drain_budget_ms",
                         options.drainBudgetMs),
      1, kMaxDrainBudgetMs);

  options.log = target.configAsBool("memory_manager_log", options.log);
  options.selfCheck =
      target.configAsBool("memory_manager_self_check", options.selfCheck);

  options.redzoneSize = static_cast<size_t>(
      target.configAsInt("memory_manager_redzone_size", options.redzoneSize));
  options.redzonePattern = static_cast<uint8_t>(target.configAsInt(
      "memory_manager_redzone_pattern", options.redzonePattern));
  options.poisonPattern = static_cast<uint8_t>(target.configAsInt(
      "memory_manager_poison_pattern", options.poisonPattern));

  options.vmmVaFactor = static_cast<size_t>(std::max<int64_t>(
      1, target.configAsInt("memory_manager_vmm_va_factor",
                            static_cast<int64_t>(options.vmmVaFactor))));
  return options;
}

MemoryManagerOptions
disabledMemoryManagerOptions(const MemoryManagerTarget &target,
                             size_t alignment) {
  MemoryManagerOptions options = readOptionsFromConfig(target, alignment);
  // TODO (GEX-3475): useOnlyMemoryManagerMode should not be required.
  options.useOnlyMemoryManagerMode = memoryManagerOnlyMode(target);
  options.label = label(target, /*isHost=*/false);
  return options;
}

std::optional<MemoryManagerOptions>
deviceMemoryManagerOptions(const MemoryManagerTarget &target,
                           const AllocatorMemInfo &memInfo, size_t alignment,
                           int64_t memoryLimit,
                           int64_t largeAllocAlignmentOverride) {
  if (memoryLimit == 0)
    return std::nullopt;

  if (!memInfo.free)
    llvm::errs() << "DeviceContext.MemoryManager: free device memory is "
                    "unknown, sizing against total memory ("
                 << humanMemorySize(memInfo.total) << ").\n";
  size_t freeMemory = memInfo.free.value_or(memInfo.total);

  // Determine cache size
  bool isDefaultCacheSize = false;
  size_t maxCacheSize;
  if (memoryLimit > 0) // Try to use parameter value first
    maxCacheSize = static_cast<size_t>(memoryLimit);
  else // memoryLimit is < 0: look in the config
    maxCacheSize = static_cast<size_t>(
        target.configAsInt("memory_manager_size", 0, &isDefaultCacheSize));

  // Disable the memory manager if the requested cache size is 0
  if (maxCacheSize == 0 && !isDefaultCacheSize) // User has explicitly set to 0
    return std::nullopt;

  // If there's no provided size or if the provided size is larger than
  // the free memory, use a percentage of the available memory
  if (isDefaultCacheSize || maxCacheSize > freeMemory) {
    // By default use 95% of the available memory. The serving memory ledgers
    // measure what forwards allocate, so they need less unmanaged headroom.
    int64_t percentMemoryLimit =
        target.configAsInt("memory_manager_size_percent", 95);
    if (percentMemoryLimit == 0) // User has explicitly set to 0 => disable
      return std::nullopt;

    if (maxCacheSize > freeMemory)
      llvm::errs() << "DeviceContext.MemoryManager: Requested maximum memory "
                      "manager size ("
                   << humanMemorySize(maxCacheSize)
                   << ") does not fit into available free memory ("
                   << humanMemorySize(freeMemory) << "), using "
                   << percentMemoryLimit << "% of all free memory instead.\n";

    maxCacheSize = (freeMemory * percentMemoryLimit) / 100;
  }

  // Ensure the cache size is aligned
  // TODO: Check that freeMemory is not violated by this alignment.
  maxCacheSize = llvm::alignToPowerOf2(maxCacheSize, 256 * KB);

  // Get chunk size as percentage of max cache size. Limit to between 1 and 100.
  // GEX-3330
  size_t defaultChunkSizePercent = 100;
  size_t chunkSizePercent = std::max(
      static_cast<size_t>(1),
      std::min(static_cast<size_t>(100),
               static_cast<size_t>(target.configAsInt(
                   "memory_manager_chunk_percent", defaultChunkSizePercent))));

  size_t chunkSize = std::min(
      maxCacheSize,
      llvm::alignToPowerOf2((maxCacheSize * chunkSizePercent) / 100, 256 * KB));

  // Metal's largest buffer can be far below its free memory. The cap also
  // bounds every chunk the manager grows to later.
  size_t maxChunkSize = llvm::alignDown(target.maxChunkSize(), 256 * KB);
  if (maxChunkSize != 0)
    chunkSize = std::min(chunkSize, maxChunkSize);

  // VMM (CUDA Virtual Memory Management) defragmenting allocator. The default
  // is per-backend (vmmEnabledByDefault()); set `memory_manager_vmm=0`/`1` to
  // override, and it auto-disables where vmmSupported() is false. When enabled
  // we serve from a single oversized VA arena backed by remappable physical
  // granules, so a large contiguous allocation can be assembled from
  // physically-scattered free memory (ensureRegionBacked /
  // reclaimMappedGranules). Granule (page) size is
  // `memory_manager_vmm_page_mb` when that is set, else derived from the arena
  // so it spans a few thousand granules, and rounded up to the device VMM
  // granularity; all VMM sizes are rounded to it.
  // Check vmmSupported() first so we skip the config lookup on backends that
  // cannot use VMM at all.
  bool vmmEnabled =
      target.vmmSupported() &&
      target.configAsBool("memory_manager_vmm", target.vmmEnabledByDefault());
  size_t vmmPageSize = 0;
  if (vmmEnabled) {
    // vmmSupported() has already verified the granularity query succeeds, so
    // this does not error.
    ErrorOr<size_t> granularity = target.vmmGranularity();
    assert(!granularity.isError() &&
           "vmmSupported() implies vmmGranularity() succeeds");
    int64_t configuredPageMb =
        target.configAsInt("memory_manager_vmm_page_mb", 0);
    vmmPageSize =
        configuredPageMb > 0
            ? llvm::alignTo(static_cast<size_t>(configuredPageMb) * 1024 * KB,
                            *granularity)
            : deriveVmmPageSize(maxCacheSize, *granularity);
    // Round the budget to whole granules.
    maxCacheSize = llvm::alignTo(maxCacheSize, vmmPageSize);
    // Single-arena VMM: the whole budget is one lazily-backed VA arena, so
    // `memory_manager_chunk_percent` is ignored (no incremental chunking).
    chunkSize = maxCacheSize;
    maxChunkSize = 0;
  }

  // Start address large blocks get so a NIC can pin them; see
  // `largeAllocAlignment_`. The default is per-backend
  // (defaultLargeAllocAlignment()); set to 0 to disable.
  size_t largeAllocAlignment =
      largeAllocAlignmentOverride >= 0
          ? static_cast<size_t>(largeAllocAlignmentOverride)
          : static_cast<size_t>(std::max<int64_t>(
                0,
                target.configAsInt("memory_manager_large_alloc_alignment",
                                   static_cast<int64_t>(
                                       target.defaultLargeAllocAlignment()))));
  // The free-list arithmetic needs a power of 2. Round up rather than assert,
  // so a mistyped config costs a little more padding instead of placing blocks
  // at addresses nothing checks in a release build.
  if (largeAllocAlignment != 0 && !llvm::isPowerOf2_64(largeAllocAlignment)) {
    size_t rounded = llvm::PowerOf2Ceil(largeAllocAlignment);
    llvm::errs() << "DeviceContext.MemoryManager: "
                    "memory_manager_large_alloc_alignment ("
                 << largeAllocAlignment << ") is not a power of 2, using "
                 << rounded << " instead.\n";
    largeAllocAlignment = rounded;
  }

  MemoryManagerOptions options = readOptionsFromConfig(target, alignment);
  options.maxSize = maxCacheSize;
  options.chunkSize = chunkSize;
  options.maxChunkSize = maxChunkSize;
  options.useOnlyMemoryManagerMode = memoryManagerOnlyMode(target);
  options.vmmEnabled = vmmEnabled;
  options.vmmPageSize = vmmPageSize;
  options.largeAllocAlignment = largeAllocAlignment;
  options.label = label(target, /*isHost=*/false);
  return options;
}

MemoryManagerOptions hostMemoryManagerOptions(const MemoryManagerTarget &target,
                                              size_t alignment) {
  size_t maxCacheSize = llvm::alignToPowerOf2(
      target.configAsInt("host_memory_manager_size", 16 * GB), 256 * KB);

  if (!target.hostMemoryManagerSupported()) {
    maxCacheSize = 0;
  }

  // Bump up the default chunk percent so that when the host memory manager is
  // primed by the Python layer (see `_prime_pinned_memory_cache`), then the
  // first allocation does not cause the entire cache to be allocated at once.
  // 8% of the default 16 GiB pool = 1.28 GiB, which is large enough to fit the
  // 1 GiB priming allocation without tripping the `useMaxSize` heuristic in
  // MemoryManagerFreeList::allocate. On 8x B200 this drops `max serve` startup
  // priming from ~55s to ~4s.
  size_t defaultChunkPercent = 8;

  size_t chunkSize = std::min(
      maxCacheSize, static_cast<size_t>(llvm::alignToPowerOf2(
                        (maxCacheSize *
                         target.configAsInt("host_memory_manager_chunk_percent",
                                            defaultChunkPercent)) /
                            100,
                        256 * KB)));

  MemoryManagerOptions options = readOptionsFromConfig(target, alignment);
  options.maxSize = maxCacheSize;
  options.chunkSize = chunkSize;
  options.isHost = true;
  // We disable useOnlyMemoryManagerMode for host memory manager since it is
  // not useful by bazel to better binpack tests on a runner.
  options.useOnlyMemoryManagerMode = false;
  options.label = label(target, /*isHost=*/true);
  return options;
}

std::unique_ptr<MemoryManager>
createDisabledMemoryManager(const MemoryManagerTarget &target,
                            size_t alignment) {
  return MemoryManager::create(disabledMemoryManagerOptions(target, alignment),
                               target.makeChunks());
}

std::unique_ptr<MemoryManager>
createDeviceMemoryManager(const MemoryManagerTarget &target,
                          const AllocatorMemInfo &memInfo, size_t alignment,
                          int64_t memoryLimit,
                          int64_t largeAllocAlignmentOverride) {
  std::optional<MemoryManagerOptions> options = deviceMemoryManagerOptions(
      target, memInfo, alignment, memoryLimit, largeAllocAlignmentOverride);
  if (!options)
    return createDisabledMemoryManager(target, alignment);

  const bool vmmEnabled = options->vmmEnabled;
  const size_t vmmPageSize = options->vmmPageSize;
  const size_t maxSize = options->maxSize;
  auto result = MemoryManager::create(
      std::move(*options), vmmEnabled ? AllocatorBacking(target.makeVmm())
                                      : AllocatorBacking(target.makeChunks()));

  if (vmmEnabled)
    result->logIfEnabled("vmm: granule " + humanMemorySize(vmmPageSize) +
                         " over arena " + humanMemorySize(maxSize));
  result->logIfEnabled("initial memInfo(free: " +
                       humanMemorySize(memInfo.free.value_or(memInfo.total)) +
                       ", total: " + humanMemorySize(memInfo.total) + ")");
  return result;
}

std::unique_ptr<MemoryManager>
createHostMemoryManager(const MemoryManagerTarget &target, size_t alignment) {
  return MemoryManager::create(hostMemoryManagerOptions(target, alignment),
                               target.makeChunks());
}

} // namespace M::Driver
