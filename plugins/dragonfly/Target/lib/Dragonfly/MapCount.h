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
// Decides which launches release their cores' buffer mappings.
//
// A completed launch no longer counts against `kMaxMappedBytesPerCore`,
// but timings suggest that the core keeps its mappings until it is out of room,
// and preparing the launch that needs the room then stalls.
// A zero-length deferred-map descriptor on an earlier launch releases them.
//
// TODO(DRIV-915): Delete this file and the extra descriptor in `Queue.cpp`
// when an SDK release prepares launches without the stall.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_LIB_DRAGONFLY_MAPCOUNT_H
#define TARGET_LIB_DRAGONFLY_MAPCOUNT_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace M::Driver {

#include "qaic_sdk/QAicSdkTypes.h"

// What a map of `length` bytes takes up of a core's limit,
// fitted to the stalls of launches with maps of many sizes.
inline constexpr uint64_t mapCost(uint64_t length) {
  return length + std::min<uint64_t>(length, 16ULL << 20);
}

// A map that launches share.
struct SharedMap {
  uint64_t cost;
  // The last count that included it, and the cores that mapped it since then.
  uint64_t period = 0;
  uint64_t cores = 0;
};

// What a launch maps.
// The masks have one bit per core.
struct LaunchMaps {
  uint64_t cores = 0;
  // The cost of all its maps, and of those too small to share.
  uint64_t cost = 0;
  uint64_t smallCost = 0;
  // The other maps, each with the cores that need it.
  std::vector<std::pair<std::shared_ptr<SharedMap>, uint64_t>> shared;
  // Whether the caller put a zero-length deferred descriptor on every core.
  bool releases = false;
};

// Counts what the launches of a queue map between releases,
// as one number for all cores.
class MapCount {
public:
  // `keepsMaps` belongs to the context, whose later queues share its maps.
  explicit MapCount(bool &keepsMaps) : keepsMaps(keepsMaps) {}

  // Reads `descs`, which has `numArgs` descriptors for each core in `cores`.
  LaunchMaps read(uint64_t cores,
                  const std::vector<QAicBufferDescriptor_t> &descs,
                  uint32_t numArgs) {
    LaunchMaps maps;
    maps.cores = cores;
    uint64_t releasedCores = 0;
    // The cores and the cost of each distinct map.
    std::map<Identity, std::pair<uint64_t, uint64_t>> distinct;
    for (uint32_t arg = 0; arg < numArgs; ++arg) {
      Identity identity;
      uint64_t mapCores = 0, cost = 0;
      size_t d = arg;
      for (uint64_t rest = cores; rest != 0; rest &= rest - 1, d += numArgs) {
        const QAicBufferDescriptor_t &desc = descs[d];
        const uint64_t core = rest & -rest;
        // An inline argument has no buffer.
        keepsMaps |= desc.buffer != nullptr &&
                     desc.residency != QAIC_DEV_BUF_RESIDENT_CMD_BUF;
        // The launch doesn't map a deferred argument.
        if (desc.mapRule == QAIC_DEV_BUF_DEFERRED_MAP) {
          releasedCores |= desc.length == 0 ? core : 0;
          continue;
        }
        if (desc.length == 0)
          continue;
        mapCores |= core;
        cost = std::max(cost, mapCost(desc.length));
        identity.insert(identity.end(),
                        {reinterpret_cast<uint64_t>(desc.buffer), desc.offset,
                         desc.length});
      }
      if (mapCores == 0)
        continue;
      // Cores with maps of their own count as one map of the largest cost.
      if (std::equal(identity.begin() + 3, identity.end(), identity.begin()))
        identity.resize(3);
      else
        identity.push_back(mapCores);
      auto &entry = distinct[identity];
      entry.first |= mapCores;
      entry.second = cost;
    }
    maps.releases = releasedCores == cores;
    for (const auto &[identity, entry] : distinct) {
      const auto &[mapCores, cost] = entry;
      maps.cost += cost;
      if (cost < kSharedCost) {
        maps.smallCost += cost;
        continue;
      }
      std::shared_ptr<SharedMap> &map = sharedMaps[identity];
      if (map == nullptr)
        map = std::make_shared<SharedMap>(SharedMap{cost});
      maps.shared.emplace_back(map, mapCores);
    }
    return maps;
  }

  // Whether the launch should get a descriptor that releases the maps so far.
  // The launch maps its own buffers again after it, so only a cheap one does.
  // It also has to run on every core that holds maps,
  // so after a launch on 16 cores, those on 8 don't get it until one on 16 has.
  bool wantsRelease(const LaunchMaps &maps) const {
    if (!outgrown || keepsMaps || maps.releases || maps.cost == 0 ||
        maps.cost > kMaxCost || (cores & ~maps.cores) != 0 ||
        held + maps.cost < kReleaseFrom) {
      return false;
    }
    uint64_t added = maps.smallCost;
    uint64_t total = held + maps.smallCost;
    for (const auto &[map, mapCores] : maps.shared) {
      const bool counted = map->period == period;
      if (!counted)
        total += map->cost;
      if (!counted || (mapCores & ~map->cores) != 0)
        added += map->cost;
    }
    return total >= kReleaseFrom && added <= kMaxAddedCost;
  }

  // Counts a submitted launch.
  // `released` tells whether it got the descriptor.
  void add(const LaunchMaps &maps, bool released) {
    if ((released || maps.releases) && (cores & ~maps.cores) == 0) {
      ++period;
      held = 0;
      cores = 0;
    }
    // Small maps count on every launch,
    // so even maps that fit would reach the level over time.
    if (outgrown)
      held += maps.smallCost;
    for (const auto &[map, mapCores] : maps.shared) {
      if (map->period != period) {
        map->period = period;
        map->cores = 0;
        held += map->cost;
      }
      map->cores |= mapCores;
    }
    if (maps.cost != 0)
      cores |= maps.cores;
    outgrown |= held >= kOutgrownFrom;
  }

  // Forgets the maps of a freed buffer, since a new one may get its address.
  void forget(const QAicBuf *buf) {
    std::erase_if(sharedMaps, [&](const auto &entry) {
      const Identity &identity = entry.first;
      for (size_t i = 0; i + 2 < identity.size(); i += 3) {
        if (identity[i] == reinterpret_cast<uint64_t>(buf))
          return true;
      }
      return false;
    });
  }

  // Forgets the maps that no `LaunchMaps` has anymore.
  // Until `outgrown`, those in `held` stay, so a launch that is recorded again
  // doesn't count them twice, and `kOutgrownFrom` limits their number.
  void dropUnused() {
    std::erase_if(sharedMaps, [&](const auto &entry) {
      const std::shared_ptr<SharedMap> &map = entry.second;
      return map.use_count() == 1 && (outgrown || map->period != period);
    });
  }

private:
  // Maps that all fit never stall, and releasing them only costs time.
  // So nothing is released until the maps once cost this much.
  // The limit fitted to the stalls is 3325 MiB, less 27 for each kernel,
  // so maps of this cost don't fit next to 9 kernels or more.
  static constexpr uint64_t kOutgrownFrom = 3100ULL << 20;
  // After that they are released whenever they cost this much,
  // which leaves room for the launches until the next cheap one,
  // and for the kernels, which take up part of the same limit.
  static constexpr uint64_t kReleaseFrom = 1800ULL << 20;
  static constexpr uint64_t kMaxAddedCost = 64ULL << 20;
  static constexpr uint64_t kMaxCost = 256ULL << 20;
  // A smaller map isn't looked up, and counts on every launch once `outgrown`.
  static constexpr uint64_t kSharedCost = mapCost(1ULL << 20);

  // The buffer, offset, and length,
  // or if they differ, those of each core and then the core mask.
  using Identity = std::vector<uint64_t>;
  std::map<Identity, std::shared_ptr<SharedMap>> sharedMaps;
  uint64_t held = 0;
  // The cores that hold maps.
  uint64_t cores = 0;
  uint64_t period = 1;
  // Whether `held` ever reached `kOutgrownFrom`.
  bool outgrown = false;
  // Whether a descriptor had another residency than its command buffer.
  // A release also drops maps that are meant to stay,
  // so nothing is released from then on.
  bool &keepsMaps;
};

} // namespace M::Driver

#endif // TARGET_LIB_DRAGONFLY_MAPCOUNT_H
