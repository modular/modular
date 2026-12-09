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

#include "HostMemory.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

using namespace M::Target;

namespace {

llvm::Error makeError(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}

// cgroup v1 reports "unlimited" as a near-2**63 sentinel rather than "max".
constexpr size_t noCgroupLimit = size_t(1) << 62;

std::optional<size_t> parseInt(llvm::StringRef contents) {
  contents = contents.trim();
  size_t value;
  if (contents.getAsInteger(10, value))
    return std::nullopt;
  return value;
}

std::optional<size_t> parseStatKey(llvm::StringRef stat, llvm::StringRef key) {
  while (!stat.empty()) {
    auto [line, remaining] = stat.split('\n');
    stat = remaining;
    auto [name, value] = line.split(' ');
    if (name.trim() == key)
      return parseInt(value);
  }
  return std::nullopt;
}

CgroupMemory unifiedCgroup(const std::string &directory) {
  return CgroupMemory{true,
                      directory + "/memory.max",
                      directory + "/memory.current",
                      directory + "/memory.stat",
                      "file",
                      "shmem",
                      ""};
}

CgroupMemory legacyCgroup(const std::string &directory, bool ancestor) {
  return CgroupMemory{false,
                      directory + "/memory.limit_in_bytes",
                      directory + "/memory.usage_in_bytes",
                      directory + "/memory.stat",
                      "total_cache",
                      "total_shmem",
                      ancestor ? directory + "/memory.use_hierarchy" : ""};
}

// A limit on an ancestor binds the process just as its own cgroup's does:
// Slurm caps the job cgroup while the task runs several levels below it, and
// systemd's MemoryMax= sits on a slice above the unit's scope. Returns one
// directory per level below `mountRoot`, which the caller has already added.
std::vector<std::string> levelsBelow(const std::string &mountRoot,
                                     llvm::StringRef relative) {
  std::vector<std::string> levels;
  std::string directory = mountRoot;
  while (!relative.empty()) {
    auto [segment, remaining] = relative.split('/');
    relative = remaining;
    if (segment.empty())
      continue;
    directory += "/" + segment.str();
    levels.push_back(directory);
  }
  return levels;
}

#ifdef __linux__
std::optional<size_t> headroomInCgroup(const CgroupMemory &cgroup) {
  // A v1 cgroup with use_hierarchy=0 does not charge its children, so its
  // limit does not bind a process below it.
  if (!cgroup.hierarchyPath.empty())
    if (auto hierarchy = readKernelFile(cgroup.hierarchyPath))
      if (parseInt(*hierarchy) == size_t(0))
        return std::nullopt;
  auto limit = readKernelFile(cgroup.limitPath);
  auto usage = readKernelFile(cgroup.usagePath);
  auto stat = readKernelFile(cgroup.statPath);
  if (!limit || !usage || !stat)
    return std::nullopt;
  return parseCgroupHeadroom(*limit, *usage, *stat, cgroup.cacheKey,
                             cgroup.shmemKey, cgroup.unifiedHierarchy);
}

std::optional<size_t> minCgroupHeadroom() {
  auto self = readKernelFile("/proc/self/cgroup");
  std::optional<size_t> headroom;
  for (const auto &cgroup : parseCgroupsBoundingProcess(self.value_or("")))
    if (auto value = headroomInCgroup(cgroup))
      headroom = std::min(headroom.value_or(*value), *value);
  return headroom;
}
#endif // __linux__

} // namespace

// The mount roots miss unit-level limits such as systemd's MemoryMax=, since
// outside a container the cgroup mount is not namespaced; /proc/self/cgroup
// supplies the process's own path within each hierarchy.
std::vector<M::Target::CgroupMemory>
M::Target::parseCgroupsBoundingProcess(llvm::StringRef procSelfCgroup) {
  std::vector<CgroupMemory> cgroups{
      unifiedCgroup("/sys/fs/cgroup"),
      legacyCgroup("/sys/fs/cgroup/memory", /*ancestor=*/false)};
  while (!procSelfCgroup.empty()) {
    auto [line, remaining] = procSelfCgroup.split('\n');
    procSelfCgroup = remaining;
    auto [hierarchy, rest] = line.split(':');
    auto [controllers, path] = rest.split(':');
    auto relative = path.trim();
    if (hierarchy.trim() == "0") {
      for (const auto &directory : levelsBelow("/sys/fs/cgroup", relative))
        cgroups.push_back(unifiedCgroup(directory));
      continue;
    }
    while (!controllers.empty()) {
      auto [controller, tail] = controllers.split(',');
      if (controller.trim() == "memory") {
        auto levels = levelsBelow("/sys/fs/cgroup/memory", relative);
        for (size_t i = 0; i < levels.size(); ++i)
          cgroups.push_back(
              legacyCgroup(levels[i], /*ancestor=*/i + 1 < levels.size()));
        break;
      }
      controllers = tail;
    }
  }
  return cgroups;
}

std::optional<std::string> M::Target::readKernelFile(const llvm::Twine &path) {
  // procfs and cgroupfs report a size of 0, so reading by size returns
  // nothing; read until end of file instead.
  auto buffer = llvm::MemoryBuffer::getFileAsStream(path);
  if (!buffer)
    return std::nullopt;
  return std::string(buffer->get()->getBuffer());
}

llvm::Expected<HostMemory>
M::Target::parseLinuxMemInfo(llvm::StringRef meminfo) {
  std::optional<size_t> total, available, free;
  while (!meminfo.empty()) {
    auto [line, remaining] = meminfo.split('\n');
    meminfo = remaining;
    auto [key, value] = line.split(':');
    key = key.trim();
    if (key != "MemTotal" && key != "MemAvailable" && key != "MemFree")
      continue;

    value = value.trim();
    size_t kb;
    if (!value.consume_back("kB") || value.trim().getAsInteger(10, kb) ||
        kb > std::numeric_limits<size_t>::max() / 1024)
      return makeError("Invalid " + key + " field in /proc/meminfo");

    if (key == "MemTotal")
      total = kb * 1024;
    else if (key == "MemAvailable")
      available = kb * 1024;
    else
      free = kb * 1024;
  }

  if (!total || *total == 0)
    return makeError("Missing or zero MemTotal field in /proc/meminfo");
  // Older kernels may not expose MemAvailable. Do not count all cached pages:
  // the kernel's estimate excludes cache that cannot actually be reclaimed.
  if (!available)
    available = free;
  if (!available)
    return makeError(
        "Missing MemAvailable and MemFree fields in /proc/meminfo");

  return HostMemory{*total, std::min(*available, *total)};
}

std::optional<size_t> M::Target::parseCgroupHeadroom(
    llvm::StringRef limit, llvm::StringRef usage, llvm::StringRef stat,
    llvm::StringRef cacheKey, llvm::StringRef shmemKey, bool unifiedHierarchy) {
  auto limitValue = parseInt(limit);
  // cgroup v2 writes "max" for no limit; v1 writes a near-2**63 sentinel.
  if (!limitValue || *limitValue == 0)
    return std::nullopt;
  if (!unifiedHierarchy && *limitValue >= noCgroupLimit)
    return std::nullopt;
  auto usageValue = parseInt(usage);
  if (!usageValue)
    return std::nullopt;

  // Reclaimable page cache is not counted as used, so a server that just
  // read a large checkpoint is not treated as full.
  auto cache = parseStatKey(stat, cacheKey);
  auto shmem = parseStatKey(stat, shmemKey);
  if (cache && shmem && *cache > *shmem)
    *usageValue -= std::min(*cache - *shmem, *usageValue);

  // Usage can briefly exceed the limit during reclaim.
  return *usageValue >= *limitValue ? 0 : *limitValue - *usageValue;
}

HostMemory M::Target::darwinHostMemory(uint64_t total, uint64_t pageSize,
                                       uint64_t freePages,
                                       uint64_t inactivePages) {
  // Inactive pages are the kernel's first reclaim candidates: file cache and
  // anonymous memory not touched recently. Active, wired and compressed
  // memory are not counted; claiming them is what drives macOS into swap.
  uint64_t available = (freePages + inactivePages) * pageSize;
  return HostMemory{total, std::min(available, total)};
}

llvm::Expected<HostMemory> M::Target::queryHostMemory() {
#if defined(__linux__)
  auto buffer = llvm::MemoryBuffer::getFileAsStream("/proc/meminfo");
  if (!buffer)
    return makeError("Unable to read /proc/meminfo: " +
                     llvm::Twine(buffer.getError().message()));
  auto memory = parseLinuxMemInfo((*buffer)->getBuffer());
  if (!memory)
    return memory.takeError();

  // A cgroup can cap this process well below host availability (a container
  // limited to 32 GiB on a 128 GiB host). Mirrors
  // max/python/max/support/host_memory.py.
  if (auto headroom = minCgroupHeadroom())
    memory->available = std::min(memory->available, *headroom);
  return memory;
#elif defined(__APPLE__)
  uint64_t total = 0;
  size_t length = sizeof(total);
  if (sysctlbyname("hw.memsize", &total, &length, nullptr, 0) != 0 ||
      total == 0)
    return makeError("Unable to read hw.memsize");

  mach_port_t host = mach_host_self();
  vm_size_t pageSize = 0;
  vm_statistics64_data_t stats;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  kern_return_t pageResult = host_page_size(host, &pageSize);
  kern_return_t statsResult = host_statistics64(
      host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count);
  mach_port_deallocate(mach_task_self(), host);
  if (pageResult != KERN_SUCCESS || statsResult != KERN_SUCCESS)
    return makeError("Unable to read host VM statistics");

  return darwinHostMemory(total, pageSize, stats.free_count,
                          stats.inactive_count);
#else
  return makeError("Host memory query is not supported on this platform");
#endif
}
