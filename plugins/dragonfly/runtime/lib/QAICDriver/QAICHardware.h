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
// QAIC hardware facts and launch conventions shared by the driver runtime and
// the Dragonfly HAL plugin, which cannot link each other.
//
//===----------------------------------------------------------------------===//

#ifndef QAICDRIVER_QAICHARDWARE_H
#define QAICDRIVER_QAICHARDWARE_H

#include <cstdint>

namespace M::Driver {

// Mirrors QAIC_HW_MAJOR_VERSION / QAIC_V68_HW_MINOR_VERSION /
// QAIC_V81_HW_MINOR_VERSION in the SDK's QAicMLTypes.h.
#include "qaic_sdk/QAicSdkHardware.h"

// `QDevInfo::devData.hwVersion` is laid out as
// [major:8][minor:8][patch:8][build:8].
inline constexpr uint8_t qaicHwVersionMajor(uint32_t hwVersion) {
  return static_cast<uint8_t>((hwVersion >> 24) & 0xFF);
}

inline constexpr uint8_t qaicHwVersionMinor(uint32_t hwVersion) {
  return static_cast<uint8_t>((hwVersion >> 16) & 0xFF);
}

// Whether the part's DDR buffers can be mapped in the 39-bit HSV39 mode. Only
// the v81 NSP arch is known to support it; a later arch is added here once
// checked, and until then maps as HSV32.
inline constexpr bool qaicSupportsHsv39(uint32_t hwVersion) {
  return qaicHwVersionMajor(hwVersion) == kQAICHwVersionMajor &&
         qaicHwVersionMinor(hwVersion) == kQAICHwVersionMinorV81;
}

// There's no direct query to get the NSP arch without initializing a JIT
// device, so decode the hardware version, whose minor selects the NSP arch.
// Returns "aic080", "aic100" or "aic200", which the Mojo stdlib consumes as
// "qaic:<arch>", or nullptr for an unrecognized part.
inline const char *qaicArchName(uint32_t hwVersion, uint8_t nspTotal) {
  if (qaicHwVersionMajor(hwVersion) != kQAICHwVersionMajor)
    return nullptr;
  uint8_t minor = qaicHwVersionMinor(hwVersion);
  if (minor == kQAICHwVersionMinorV68) {
    // aic080 is the same v68 part as aic100 with half the NSPs, so the two
    // share a hardware version and only the NSP count splits them.
    if (nspTotal == 8)
      return "aic080";
    if (nspTotal == 16)
      return "aic100";
    return nullptr;
  }
  if (minor == kQAICHwVersionMinorV81)
    return "aic200";
  return nullptr;
}

// Total VA a single command buffer can map into a NSP's 32-bit window. Every
// AUTO_MAP descriptor in a CB is mapped simultaneously and the mappings are
// only reclaimed when the CB completes (RESIDENT_CMD_BUF), so this bounds the
// *sum* of a CB's descriptor extents, not any one buffer. Exceeding it fails
// the map in processCommandSetAicBufferDescriptor, before any on-device offset
// math, and poisons the device.
inline constexpr uint64_t kMaxMappableAllocBytes =
    3584ull * 1024 * 1024; // 3.5 GiB = 3758096384

// Headroom left below the window when reporting the max *single* allocation
// (the KV-cache pool). The per-NSP window must simultaneously hold, on the
// shared DeviceContext, the pool, the attention layer's activation working set,
// the co-mapped weights (the tied embedding alone is ~74 MiB), and the resident
// executables of every kernel across all graphs sharing the context (model +
// top_k_sampler + realize_future_token) — executables stay VA-mapped after
// first dispatch and accumulate. A reserve sized for only one layer's
// activations is too small: the accumulating resident set reaches the ceiling
// and a later graph's first executable cannot be mmap'd. Reserve enough for the
// whole cross-graph resident set.
//
// The KV cache is one slab per device. A pointer-mode launch maps the whole
// slab, so the slab has to leave the rest of that launch this much room; a
// deferred-KV cache maps only the pages a launch touches, so its slab takes
// none of it. The reserve itself stays either way: every launch maps its
// activation working set, co-mapped weights and resident executables against
// it.
// TODO(dpanickal): size the reserve for the working set alone once every
// served cache maps its pages on demand.
inline constexpr uint64_t kPerCommandBufferWorkingSetReserveBytes =
    2560ull * 1024 * 1024; // 2.5 GiB

// The max single allocation to report for a device with `totalBytes` of DDR.
inline constexpr uint64_t qaicMaxSingleAllocationSize(uint64_t totalBytes) {
  uint64_t cap =
      totalBytes < kMaxMappableAllocBytes ? totalBytes : kMaxMappableAllocBytes;
  return cap > kPerCommandBufferWorkingSetReserveBytes
             ? cap - kPerCommandBufferWorkingSetReserveBytes
             : cap;
}

// The address Mojo's `unsafe_dangling()` produces in dragonfly device code, for
// a pointer with no backing memory.
inline constexpr uint64_t kDanglingAddress = 1;

// A buffer argument below this address has no backing memory. Host code
// compiles for the host target, where `unsafe_dangling()` returns the pointee's
// alignment rather than `kDanglingAddress`, and no allocation lives in the null
// page. A pointee aligned to 4096 or more gets a dangling address past this
// bound, which a launch rejects.
inline constexpr uint64_t kNullPageEnd = 4096;
static_assert(kDanglingAddress != 0 && kDanglingAddress < kNullPageEnd);

// Returns whether `address` is a dangling buffer argument. Address 0 is not:
// it stays an error, so a null pointer reaches the caller as one.
inline constexpr bool isDanglingAddress(uint64_t address) {
  return address != 0 && address < kNullPageEnd;
}

} // namespace M::Driver

#endif // QAICDRIVER_QAICHARDWARE_H
