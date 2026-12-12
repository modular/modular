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

#include "Target/lib/Support/HostMemory.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

using namespace M::Target;

namespace {
constexpr size_t gib = 1024ull * 1024 * 1024;

HostMemory parse(llvm::StringRef meminfo) {
  auto memory = parseLinuxMemInfo(meminfo);
  if (!memory) {
    ADD_FAILURE() << llvm::toString(memory.takeError());
    return {};
  }
  return *memory;
}

bool rejects(llvm::StringRef meminfo) {
  auto memory = parseLinuxMemInfo(meminfo);
  if (memory)
    return false;
  llvm::consumeError(memory.takeError());
  return true;
}

std::vector<std::string> limitPaths(llvm::StringRef procSelfCgroup) {
  std::vector<std::string> paths;
  for (const auto &cgroup : parseCgroupsBoundingProcess(procSelfCgroup))
    paths.push_back(cgroup.limitPath);
  return paths;
}

size_t physicalMemory() {
#ifdef __APPLE__
  uint64_t total = 0;
  size_t length = sizeof(total);
  sysctlbyname("hw.memsize", &total, &length, nullptr, 0);
  return total;
#else
  return size_t(sysconf(_SC_PHYS_PAGES)) * size_t(sysconf(_SC_PAGE_SIZE));
#endif
}
} // namespace

TEST(HostMemoryTest, IncludesReclaimableMemory) {
  HostMemory info = parse("MemTotal: 131072 kB\n"
                          "MemFree: 4096 kB\n"
                          "Cached: 98304 kB\n"
                          "MemAvailable: 110592 kB\n");
  EXPECT_EQ(info.total, 131072u * 1024);
  EXPECT_EQ(info.available, 110592u * 1024);
}

TEST(HostMemoryTest, FallsBackToFreeMemoryWithoutAvailable) {
  HostMemory info = parse("MemTotal: 131072 kB\n"
                          "MemFree: 4096 kB\n"
                          "Cached: 98304 kB\n");
  EXPECT_EQ(info.available, 4096u * 1024);
}

TEST(HostMemoryTest, ZeroAvailabilityDoesNotFallBackToFree) {
  HostMemory info = parse("MemTotal: 131072 kB\n"
                          "MemFree: 4096 kB\n"
                          "MemAvailable: 0 kB\n");
  EXPECT_EQ(info.available, 0u);
}

TEST(HostMemoryTest, CapsAvailabilityAtPhysicalMemory) {
  HostMemory info = parse("MemTotal: 4096 kB\n"
                          "MemAvailable: 8192 kB\n");
  EXPECT_EQ(info.available, info.total);
}

TEST(HostMemoryTest, RejectsMissingCounters) {
  EXPECT_TRUE(rejects(""));
  EXPECT_TRUE(rejects("MemAvailable: 4096 kB\n"));
  EXPECT_TRUE(rejects("MemTotal: 4096 kB\n"));
  EXPECT_TRUE(rejects("MemTotal: 0 kB\nMemAvailable: 0 kB\n"));
}

TEST(HostMemoryTest, RejectsMalformedCounters) {
  EXPECT_TRUE(rejects("MemTotal: -1 kB\nMemAvailable: 4096 kB\n"));
  EXPECT_TRUE(rejects("MemTotal: 8192 kB\nMemAvailable: nope kB\n"));
  EXPECT_TRUE(rejects("MemTotal: 8192 MB\nMemAvailable: 4096 kB\n"));
  EXPECT_TRUE(rejects("MemTotal: 8192 kB\nMemAvailable: 4096\n"));
}

TEST(HostMemoryTest, RejectsByteSizeOverflow) {
  std::string kb =
      std::to_string(std::numeric_limits<size_t>::max() / 1024 + 1);
  EXPECT_TRUE(rejects("MemTotal: " + kb + " kB\nMemAvailable: 4096 kB\n"));
}

TEST(HostMemoryTest, CgroupLimitClampsHeadroom) {
  // A 32 GiB limit with 4 GiB charged, of which 2 GiB is reclaimable cache
  // (3 GiB file minus 1 GiB shmem): 30 GiB may still be charged.
  auto headroom = parseCgroupHeadroom("34359738368", "4294967296",
                                      "file 3221225472\nshmem 1073741824\n",
                                      "file", "shmem", true);
  ASSERT_TRUE(headroom.has_value());
  EXPECT_EQ(*headroom, size_t(30) * gib);
}

TEST(HostMemoryTest, CgroupV1ClampsWithLegacyStatKeys) {
  auto headroom =
      parseCgroupHeadroom("34359738368", "4294967296",
                          "total_cache 3221225472\ntotal_shmem 1073741824\n",
                          "total_cache", "total_shmem", false);
  ASSERT_TRUE(headroom.has_value());
  EXPECT_EQ(*headroom, size_t(30) * gib);
}

TEST(HostMemoryTest, CgroupV2MaxIsUnlimited) {
  EXPECT_FALSE(parseCgroupHeadroom("max", "1024", "", "file", "shmem", true)
                   .has_value());
}

TEST(HostMemoryTest, CgroupV1SentinelIsUnlimited) {
  EXPECT_FALSE(parseCgroupHeadroom("9223372036854771712", "1024", "",
                                   "total_cache", "total_shmem", false)
                   .has_value());
}

TEST(HostMemoryTest, CgroupUsageOverLimitReportsZero) {
  // Usage can briefly exceed the limit during reclaim.
  auto headroom = parseCgroupHeadroom("1024", "4096", "file 0\nshmem 0\n",
                                      "file", "shmem", true);
  ASSERT_TRUE(headroom.has_value());
  EXPECT_EQ(*headroom, 0u);
}

TEST(HostMemoryTest, CgroupsWalkEveryUnifiedParent) {
  // Slurm limits the job cgroup while the task runs three levels below it.
  EXPECT_EQ(limitPaths("0::/slurm/uid_1000/job_42/step_0\n"),
            (std::vector<std::string>{
                "/sys/fs/cgroup/memory.max",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                "/sys/fs/cgroup/slurm/memory.max",
                "/sys/fs/cgroup/slurm/uid_1000/memory.max",
                "/sys/fs/cgroup/slurm/uid_1000/job_42/memory.max",
                "/sys/fs/cgroup/slurm/uid_1000/job_42/step_0/memory.max"}));
}

TEST(HostMemoryTest, CgroupsWalkEveryLegacyParent) {
  EXPECT_EQ(
      limitPaths("8:cpu,cpuacct:/user.slice\n"
                 "4:memory:/user.slice/user-1000.slice/session-3.scope\n"),
      (std::vector<std::string>{
          "/sys/fs/cgroup/memory.max",
          "/sys/fs/cgroup/memory/memory.limit_in_bytes",
          "/sys/fs/cgroup/memory/user.slice/memory.limit_in_bytes",
          "/sys/fs/cgroup/memory/user.slice/user-1000.slice/"
          "memory.limit_in_bytes",
          "/sys/fs/cgroup/memory/user.slice/user-1000.slice/session-3.scope/"
          "memory.limit_in_bytes"}));
}

TEST(HostMemoryTest, CgroupsCheckUseHierarchyOnLegacyAncestors) {
  // A v1 ancestor with use_hierarchy=0 does not bind the process, so each one
  // names its use_hierarchy file. The process's own cgroup, the mount root,
  // and v2 cgroups always bind.
  std::vector<std::string> paths;
  for (const auto &cgroup : parseCgroupsBoundingProcess(
           "0::/system.slice\n4:memory:/user.slice/session-3.scope\n"))
    paths.push_back(cgroup.hierarchyPath);
  EXPECT_EQ(paths,
            (std::vector<std::string>{
                "", "", "",
                "/sys/fs/cgroup/memory/user.slice/memory.use_hierarchy", ""}));
}

TEST(HostMemoryTest, CgroupsAtTheRootAddNothing) {
  std::vector<std::string> roots{"/sys/fs/cgroup/memory.max",
                                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
  EXPECT_EQ(limitPaths(""), roots);
  EXPECT_EQ(limitPaths("0::/\n"), roots);
  // A controller list without memory names no memory cgroup.
  EXPECT_EQ(limitPaths("3:cpu,cpuacct:/docker/abc123\n"), roots);
}

TEST(HostMemoryTest, CgroupsNameBothHierarchyFileSets) {
  auto cgroups = parseCgroupsBoundingProcess("0::/system.slice/max.service\n");
  const CgroupMemory &unified = cgroups.back();
  EXPECT_TRUE(unified.unifiedHierarchy);
  EXPECT_EQ(unified.usagePath,
            "/sys/fs/cgroup/system.slice/max.service/memory.current");
  EXPECT_EQ(unified.statPath,
            "/sys/fs/cgroup/system.slice/max.service/memory.stat");
  EXPECT_EQ(unified.cacheKey, "file");
  EXPECT_EQ(unified.shmemKey, "shmem");

  const CgroupMemory &legacy = cgroups[1];
  EXPECT_FALSE(legacy.unifiedHierarchy);
  EXPECT_EQ(legacy.usagePath, "/sys/fs/cgroup/memory/memory.usage_in_bytes");
  EXPECT_EQ(legacy.cacheKey, "total_cache");
  EXPECT_EQ(legacy.shmemKey, "total_shmem");
}

TEST(HostMemoryTest, DarwinCountsFreeAndInactivePages) {
  HostMemory memory =
      darwinHostMemory(/*total=*/48 * gib, /*pageSize=*/16384,
                       /*freePages=*/32768, /*inactivePages=*/65536);
  EXPECT_EQ(memory.total, 48 * gib);
  EXPECT_EQ(memory.available, (32768u + 65536u) * 16384u);
}

TEST(HostMemoryTest, DarwinCapsAvailabilityAtPhysicalMemory) {
  HostMemory memory = darwinHostMemory(/*total=*/gib, /*pageSize=*/16384,
                                       /*freePages=*/65536,
                                       /*inactivePages=*/65536);
  EXPECT_EQ(memory.available, gib);
}

// Container runtimes such as LXCFS rewrite MemTotal to the container limit,
// and a cgroup at its limit has no headroom, so only bounds are checked.
TEST(HostMemoryTest, QueryReportsSystemWideAvailability) {
  auto memory = queryHostMemory();
  ASSERT_TRUE(bool(memory)) << llvm::toString(memory.takeError());
  EXPECT_GT(memory->total, 0u);
  EXPECT_LE(memory->total, physicalMemory());
  EXPECT_LE(memory->available, memory->total);
}

TEST(HostMemoryTest, ReadsKernelFilesThatReportZeroSize) {
#ifndef __linux__
  GTEST_SKIP() << "procfs is Linux-only";
#else
  auto cgroup = readKernelFile("/proc/self/cgroup");
  ASSERT_TRUE(cgroup.has_value());
  EXPECT_FALSE(cgroup->empty());
  auto meminfo = readKernelFile("/proc/meminfo");
  ASSERT_TRUE(meminfo.has_value());
  EXPECT_GT(parse(*meminfo).total, 0u);
#endif
}
