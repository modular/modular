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

#ifndef TARGET_LIB_DRAGONFLY_ADDRESSREGISTRY_H
#define TARGET_LIB_DRAGONFLY_ADDRESSREGISTRY_H

#include "Driver.h"

#include <cstdint>
#include <map>
#include <shared_mutex>
#include <tuple>

// Device addresses start above any user-space host pointer (up to 56 bits
// with 5-level paging), so one never equals a host pointer such as a pinned
// buffer's. 0, the null page (`unsafe_dangling()`) and addresses truncated to
// 32 bits never resolve.
constexpr uint64_t kAddressBase = 1ULL << 56;

struct M_driver_memory;
struct M_driver_dragonfly_qshmem_comm;

struct Allocation {
  QAicBuf *buf;
  uint64_t byteSize;
  // Handle that frees `buf` on destroy; null once released by unwrap.
  M_driver_memory *owner;
  // Where this range starts in `buf`; non-zero only for a view.
  uint64_t bufOffset;
  // A view's root allocation, or 0 for a root.
  uint64_t rootBase;
  // The qshmem communicator that allocated `buf`, or null. Such a buffer is
  // freed outright rather than pooled, since its communicator can't finalize
  // while it's allocated.
  // A view has that of its root.
  M_driver_dragonfly_qshmem_comm *qshmem = nullptr;
};

// A view of part of an allocation: its buffer, offset in it, and size.
using ViewKey = std::tuple<QAicBuf *, uint64_t, uint64_t>;

// One context's synthetic device addresses (see Memory.h), keyed on each
// allocation's base address. Addresses are bumped and never reused, so a stale
// address fails to resolve instead of aliasing a newer allocation, and a
// one-past-the-end address never lands in the next one. Every context's
// addresses start at kAddressBase, so the same address can name a buffer on
// each context.
struct DeviceAddressRegistry {
  // The device's threads resolve launch arguments through here, so lookups
  // share the lock and only changes take it exclusively.
  std::shared_mutex mu;
  std::map<uint64_t, Allocation> allocations;
  // The address of each view of a live root, so wrapping the same view again
  // reuses it. Like an offset into the root, a view's address stays valid
  // until the root is freed: callers hold it as a raw pointer past the view
  // handle, e.g. a pool view a later launch reads.
  std::map<ViewKey, uint64_t> views;
  uint64_t nextAddress = kAddressBase;
};

#endif // TARGET_LIB_DRAGONFLY_ADDRESSREGISTRY_H
