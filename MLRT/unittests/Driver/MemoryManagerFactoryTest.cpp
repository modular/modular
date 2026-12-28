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
// The rules MemoryManagerFactory.h applies to the config, over a fake device
// and a fake config, so no driver and no GPU.
//
//===----------------------------------------------------------------------===//

#include "MemoryManagerFakes.h"

#include "MLRT/lib/Driver/MemoryManager/MemoryManager.h"
#include "MLRT/lib/Driver/MemoryManager/MemoryManagerFactory.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace M::Driver;

namespace {

constexpr size_t kMiB = size_t(1024) * 1024;
constexpr size_t kGiB = size_t(1024) * kMiB;

class FakeTarget final : public MemoryManagerTarget {
public:
  bool honorsOnlyMode = true;
  size_t largeAlignment = 0;
  bool hostSupported = true;
  size_t maxChunk = 0;
  bool vmmSupportedValue = false;
  bool vmmByDefault = false;
  size_t granularity = 2 * kMiB;
  std::map<std::string, int64_t, std::less<>> ints;
  std::map<std::string, bool, std::less<>> bools;

  mutable std::vector<std::string> keysRead;
  mutable int chunksMade = 0;
  mutable int vmmsMade = 0;

  bool wasRead(const std::string &key) const {
    return std::find(keysRead.begin(), keysRead.end(), key) != keysRead.end();
  }

  llvm::StringRef api() const override { return "cuda"; }
  int id() const override { return 3; }

  bool vmmSupported() const override { return vmmSupportedValue; }
  bool vmmEnabledByDefault() const override { return vmmByDefault; }
  M::ErrorOr<size_t> vmmGranularity() const override { return granularity; }

  bool honorsMemoryManagerOnly() const override { return honorsOnlyMode; }
  size_t defaultLargeAllocAlignment() const override { return largeAlignment; }
  bool hostMemoryManagerSupported() const override { return hostSupported; }
  size_t maxChunkSize() const override { return maxChunk; }

  int64_t configAsInt(llvm::StringRef key, int64_t defaultValue,
                      bool *isDefault) const override {
    keysRead.push_back(key.str());
    auto it = ints.find(key);
    if (isDefault != nullptr)
      *isDefault = it == ints.end();
    return it == ints.end() ? defaultValue : it->second;
  }
  bool configAsBool(llvm::StringRef key, bool defaultValue) const override {
    keysRead.push_back(key.str());
    auto it = bools.find(key);
    return it == bools.end() ? defaultValue : it->second;
  }

  std::unique_ptr<AllocatorChunks> makeChunks() const override {
    ++chunksMade;
    return std::make_unique<FakeAllocatorChunks>();
  }
  std::unique_ptr<AllocatorVmm> makeVmm() const override {
    ++vmmsMade;
    return std::make_unique<FakeAllocatorVmm>(granularity);
  }
};

AllocatorMemInfo memInfo(size_t total, std::optional<size_t> free) {
  AllocatorMemInfo info;
  info.total = total;
  info.free = free;
  return info;
}

const AllocatorMemInfo kMemInfo = memInfo(100 * kGiB, 80 * kGiB);

MemoryManagerOptions deviceOptions(const FakeTarget &target,
                                   int64_t memoryLimit = -1,
                                   int64_t largeAllocAlignmentOverride = -1) {
  std::optional<MemoryManagerOptions> options =
      deviceMemoryManagerOptions(target, kMemInfo, /*alignment=*/64,
                                 memoryLimit, largeAllocAlignmentOverride);
  EXPECT_TRUE(options.has_value());
  return options.value_or(MemoryManagerOptions());
}

TEST(MemoryManagerFactoryTest, DefaultBudgetIs95PercentOfFreeMemory) {
  FakeTarget target;
  MemoryManagerOptions options = deviceOptions(target);
  EXPECT_EQ(options.maxSize, 76 * kGiB);
  EXPECT_EQ(options.chunkSize, 76 * kGiB);
  EXPECT_EQ(options.alignment, 64u);
  EXPECT_FALSE(options.isHost);
  EXPECT_FALSE(options.vmmEnabled);
  EXPECT_EQ(options.vmmPageSize, 0u);
  EXPECT_EQ(options.largeAllocAlignment, 0u);
  EXPECT_FALSE(options.useOnlyMemoryManagerMode);
  EXPECT_EQ(options.label, "cuda[3]");
}

TEST(MemoryManagerFactoryTest, UnknownFreeMemorySizesAgainstTotal) {
  FakeTarget target;
  std::optional<MemoryManagerOptions> options = deviceMemoryManagerOptions(
      target, memInfo(100 * kGiB, std::nullopt), /*alignment=*/64);
  ASSERT_TRUE(options.has_value());
  EXPECT_EQ(options->maxSize, 95 * kGiB);
}

TEST(MemoryManagerFactoryTest, ConfiguredSizeThatFitsIsUsed) {
  FakeTarget target;
  target.ints["memory_manager_size"] = 10 * kGiB;
  EXPECT_EQ(deviceOptions(target).maxSize, 10 * kGiB);
}

TEST(MemoryManagerFactoryTest, ConfiguredSizeAboveFreeMemoryUsesPercent) {
  FakeTarget target;
  target.ints["memory_manager_size"] = 200 * kGiB;
  target.ints["memory_manager_size_percent"] = 50;
  EXPECT_EQ(deviceOptions(target).maxSize, 40 * kGiB);
}

TEST(MemoryManagerFactoryTest, MemoryLimitTakesPrecedenceOverConfig) {
  FakeTarget target;
  target.ints["memory_manager_size"] = 10 * kGiB;
  EXPECT_EQ(deviceOptions(target, /*memoryLimit=*/kGiB).maxSize, kGiB);
  EXPECT_FALSE(target.wasRead("memory_manager_size"));
}

TEST(MemoryManagerFactoryTest, ZeroLimitSizeOrPercentDisablesTheManager) {
  FakeTarget target;
  EXPECT_FALSE(deviceMemoryManagerOptions(target, kMemInfo, 64,
                                          /*memoryLimit=*/0));

  FakeTarget zeroSize;
  zeroSize.ints["memory_manager_size"] = 0;
  EXPECT_FALSE(deviceMemoryManagerOptions(zeroSize, kMemInfo, 64));

  FakeTarget zeroPercent;
  zeroPercent.ints["memory_manager_size_percent"] = 0;
  EXPECT_FALSE(deviceMemoryManagerOptions(zeroPercent, kMemInfo, 64));
}

TEST(MemoryManagerFactoryTest, ChunkPercentIsClampedTo1Through100) {
  FakeTarget target;
  target.ints["memory_manager_size"] = 25 * kGiB;

  target.ints["memory_manager_chunk_percent"] = 0;
  EXPECT_EQ(deviceOptions(target).chunkSize, 256 * kMiB);
  target.ints["memory_manager_chunk_percent"] = 8;
  EXPECT_EQ(deviceOptions(target).chunkSize, 2 * kGiB);
  target.ints["memory_manager_chunk_percent"] = 500;
  EXPECT_EQ(deviceOptions(target).chunkSize, 25 * kGiB);
}

TEST(MemoryManagerFactoryTest, ChunksStayWithinTheTargetsLargestAllocation) {
  struct Case {
    size_t maxChunk;
    size_t chunkSize;
    size_t maxChunkSize;
  };
  // The default budget, 76 GiB, is one chunk unless the target caps it.
  const Case cases[] = {
      {0, 76 * kGiB, 0},
      {100 * kGiB, 76 * kGiB, 100 * kGiB},
      // An M5 Pro's maxBufferLength, rounded down to 256 KiB.
      {14302248960, 14302052352, 14302052352},
      {256 * 1024 - 1, 76 * kGiB, 0},
  };
  for (const Case &c : cases) {
    FakeTarget target;
    target.maxChunk = c.maxChunk;
    MemoryManagerOptions options = deviceOptions(target);
    EXPECT_EQ(options.chunkSize, c.chunkSize) << c.maxChunk;
    EXPECT_EQ(options.maxChunkSize, c.maxChunkSize) << c.maxChunk;
  }
}

TEST(MemoryManagerFactoryTest, VmmIgnoresTheChunkCap) {
  FakeTarget target;
  target.vmmSupportedValue = true;
  target.vmmByDefault = true;
  target.maxChunk = kGiB;
  MemoryManagerOptions options = deviceOptions(target);
  ASSERT_TRUE(options.vmmEnabled);
  EXPECT_EQ(options.chunkSize, options.maxSize);
  EXPECT_EQ(options.maxChunkSize, 0u);
}

TEST(MemoryManagerFactoryTest, VmmIsOffWithoutDeviceSupport) {
  FakeTarget target;
  target.bools["memory_manager_vmm"] = true;
  EXPECT_FALSE(deviceOptions(target).vmmEnabled);
  EXPECT_FALSE(target.wasRead("memory_manager_vmm"));
}

TEST(MemoryManagerFactoryTest, VmmConfigOverridesTheDeviceDefault) {
  FakeTarget target;
  target.vmmSupportedValue = true;
  EXPECT_FALSE(deviceOptions(target).vmmEnabled);
  target.bools["memory_manager_vmm"] = true;
  EXPECT_TRUE(deviceOptions(target).vmmEnabled);

  target.vmmByDefault = true;
  target.bools["memory_manager_vmm"] = false;
  EXPECT_FALSE(deviceOptions(target).vmmEnabled);
}

TEST(MemoryManagerFactoryTest, VmmBudgetIsOneArenaOfWholePages) {
  FakeTarget target;
  target.vmmSupportedValue = true;
  target.vmmByDefault = true;
  const size_t requested = 10 * kGiB + 256 * 1024;
  target.ints["memory_manager_size"] = static_cast<int64_t>(requested);
  target.ints["memory_manager_chunk_percent"] = 10;

  MemoryManagerOptions options = deviceOptions(target);
  ASSERT_TRUE(options.vmmEnabled);
  EXPECT_EQ(options.vmmPageSize,
            deriveVmmPageSize(requested, target.granularity));
  EXPECT_EQ(options.maxSize % options.vmmPageSize, 0u);
  EXPECT_GE(options.maxSize, requested);
  EXPECT_LT(options.maxSize - requested, options.vmmPageSize);
  EXPECT_EQ(options.chunkSize, options.maxSize);
}

TEST(MemoryManagerFactoryTest, ConfiguredVmmPageRoundsUpToGranularity) {
  FakeTarget target;
  target.vmmSupportedValue = true;
  target.vmmByDefault = true;
  target.ints["memory_manager_vmm_page_mb"] = 3;
  EXPECT_EQ(deviceOptions(target).vmmPageSize, 4 * kMiB);
}

TEST(MemoryManagerFactoryTest, LargeAllocAlignmentDefaultsToTheTargets) {
  FakeTarget none;
  EXPECT_EQ(deviceOptions(none).largeAllocAlignment, 0u);

  FakeTarget aligned;
  aligned.largeAlignment = 2 * kMiB;
  EXPECT_EQ(deviceOptions(aligned).largeAllocAlignment, 2 * kMiB);
  EXPECT_EQ(deviceOptions(aligned, -1, /*largeAllocAlignmentOverride=*/0)
                .largeAllocAlignment,
            0u);

  aligned.ints["memory_manager_large_alloc_alignment"] = 3 * kMiB;
  EXPECT_EQ(deviceOptions(aligned).largeAllocAlignment, 4 * kMiB);
}

TEST(MemoryManagerFactoryTest, MemoryManagerOnlyModeSkipsHostAndOptOuts) {
  FakeTarget target;
  target.bools["memory_manager_only"] = true;
  EXPECT_TRUE(deviceOptions(target).useOnlyMemoryManagerMode);
  EXPECT_TRUE(
      disabledMemoryManagerOptions(target, 64).useOnlyMemoryManagerMode);
  EXPECT_FALSE(hostMemoryManagerOptions(target, 64).useOnlyMemoryManagerMode);

  FakeTarget optOut;
  optOut.honorsOnlyMode = false;
  optOut.bools["memory_manager_only"] = true;
  EXPECT_FALSE(deviceOptions(optOut).useOnlyMemoryManagerMode);
}

TEST(MemoryManagerFactoryTest, HostManagerDefaultsAndChunkPercent) {
  FakeTarget target;
  MemoryManagerOptions defaults = hostMemoryManagerOptions(target, 64);
  EXPECT_EQ(defaults.maxSize, 16 * kGiB);
  EXPECT_TRUE(defaults.isHost);
  EXPECT_EQ(defaults.label, "cuda[3 - host]");

  target.ints["host_memory_manager_size"] = 25 * kGiB;
  EXPECT_EQ(hostMemoryManagerOptions(target, 64).chunkSize, 2 * kGiB);
}

TEST(MemoryManagerFactoryTest, ATargetWithoutHostSupportHasNoHostBudget) {
  FakeTarget target;
  target.hostSupported = false;
  MemoryManagerOptions options = hostMemoryManagerOptions(target, 64);
  EXPECT_EQ(options.maxSize, 0u);
  EXPECT_EQ(options.chunkSize, 0u);
}

TEST(MemoryManagerFactoryTest, SharedConfigValuesAreClamped) {
  FakeTarget target;
  target.ints["memory_manager_vmm_drain_retries"] = -5;
  target.ints["memory_manager_vmm_drain_budget_ms"] = 0;
  target.ints["memory_manager_vmm_va_factor"] = 0;
  MemoryManagerOptions low = hostMemoryManagerOptions(target, 64);
  EXPECT_EQ(low.drainRetries, 0);
  EXPECT_EQ(low.drainBudgetMs, 1);
  EXPECT_EQ(low.vmmVaFactor, 1u);

  target.ints["memory_manager_vmm_drain_budget_ms"] = int64_t(1) << 50;
  EXPECT_EQ(hostMemoryManagerOptions(target, 64).drainBudgetMs, 60 * 1000);
}

TEST(MemoryManagerFactoryTest, FactoriesBuildOnTheBackingTheOptionsAsk) {
  FakeTarget vmm;
  vmm.vmmSupportedValue = true;
  vmm.vmmByDefault = true;
  std::unique_ptr<MemoryManager> arena =
      createDeviceMemoryManager(vmm, kMemInfo, 64);
  EXPECT_TRUE(arena->isVmmEnabled());
  EXPECT_EQ(vmm.vmmsMade, 1);
  EXPECT_EQ(vmm.chunksMade, 0);

  FakeTarget plain;
  std::unique_ptr<MemoryManager> chunked =
      createDeviceMemoryManager(plain, kMemInfo, 64);
  EXPECT_TRUE(chunked->isEnabled());
  EXPECT_FALSE(chunked->isVmmEnabled());
  EXPECT_EQ(plain.chunksMade, 1);

  std::unique_ptr<MemoryManager> disabled =
      createDeviceMemoryManager(plain, kMemInfo, 64, /*memoryLimit=*/0);
  EXPECT_FALSE(disabled->isEnabled());

  EXPECT_TRUE(createHostMemoryManager(plain, 64)->isHost());
}

} // namespace
