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

#ifndef TARGET_LIB_DRAGONFLY_MEMORY_H
#define TARGET_LIB_DRAGONFLY_MEMORY_H

#include "Context.h"
#include "Error.h"
#include "HAL/M_driver_memory.h"

#include "QAICDriver.h"

#include <vector>

using namespace M::Driver;

struct M_driver_dragonfly_qshmem_comm;

// The alignment of every device buffer the plugin allocates, so a pooled buffer
// suits any allocation of its size.
constexpr uint32_t kDeviceBufferAlign = 256;

// Dragonfly has no host-visible device VA, so every device allocation is
// assigned a synthetic address range from its context's registry. Callers do
// pointer arithmetic on these addresses, so any address inside a live
// allocation resolves back to its buffer and offset (see
// `M_driver_memory_wrap`).
// TODO(DRIV-495): synthetic addresses stand in for the device VAs the core HAL
// ABI assumes; drop the registry once that assumption moves out of the core
// ABI (DRIV-494).
struct M_driver_memory {
  M_driver_context *ctx;
  QAicBuf *buf;
  uint64_t byteSize;
  // Synthetic device address of this handle's first byte.
  uint64_t address = 0;
  // Offset of this handle's region within `buf`. Non-zero only for handles
  // wrapping an interior address.
  uint64_t bufOffset = 0;
  // Host memory backing a pinned allocation, or null. The device never reads
  // it; it only stages host copies.
  void *hostPtr = nullptr;
  // Whether `destroy` frees `hostPtr`. A wrap of pinned memory only views it.
  bool ownsHost = false;
  // Whether `buf` is qshmem memory, which takes no in-band host copy.
  bool qshmem = false;

  [[nodiscard]] static DriverResult<M_driver_memory_t>
  allocSync(M_driver_context_t ctx, uint64_t size);

  // TODO(DRIV-251): the SDK has no pinned memory, so this returns pageable
  // host memory for callers that stage through pinned buffers, such as
  // serve's pinned cache. Drop it once the HAL falls back to host memory.
  [[nodiscard]] static DriverResult<M_driver_memory_t>
  allocPinned(M_driver_context_t ctx, uint64_t size);

  // Registers `buf`, which `comm` allocated on `ctx`'s device, under a new
  // owning handle.
  [[nodiscard]] static DriverResult<M_driver_memory_t>
  adoptQshmem(M_driver_dragonfly_qshmem_comm *comm, M_driver_context_t ctx,
              QAicBuf *buf, uint64_t size);

  // Unregisters the live buffers `comm` allocated and returns them, for the
  // caller to free. Their handles still free safely, but free nothing.
  static std::vector<QAicBuf *>
  dropQshmem(M_driver_context_t ctx, M_driver_dragonfly_qshmem_comm *comm);

  static M_driver_status_t destroy(M_driver_context_t ctx,
                                   M_driver_memory_t mem);

  // Only the handle recorded as the owner of an allocation frees it on
  // `destroy`; wrapping or unwrapping moves that ownership.
  [[nodiscard]] static DriverResult<M_driver_memory_t>
  wrap(M_driver_context_t ctx, uint64_t address, uint64_t size, bool owning);

  static M_driver_status_t unwrap(M_driver_context_t ctx,
                                  M_driver_memory_t mem);

  // The buffer holding `address`, the address's offset into it, the bytes
  // from there to the end of the allocation, and the address of the root
  // allocation that owns the buffer. The root starts at offset 0 of the
  // buffer, so it names every view of the buffer with `offset`. An address
  // one past the end resolves with no bytes.
  struct Resolved {
    QAicBuf *buf;
    uint64_t offset;
    uint64_t length;
    uint64_t root;
    // Whether qshmem allocated the buffer, which may then be on-chip.
    bool qshmem;
  };
  [[nodiscard]] static DriverResult<Resolved> resolve(M_driver_context_t ctx,
                                                      uint64_t address);

  // Whether [ptr, ptr + size) lies inside one pinned allocation.
  static bool isPinnedHostRange(const void *ptr, uint64_t size);

  // Frees the pinned blocks that were destroyed with in-band host copies in
  // flight, once those copies have finished. `destroyed` is a queue about to
  // be deleted and `drained` whether it finished its submissions; a block it
  // didn't finish copying is never freed.
  static void freeFinishedPinned(M_driver_queue *destroyed = nullptr,
                                 bool drained = false);

  static M_driver_status_t copyFromHost(M_driver_memory_t mem, uint64_t offset,
                                        const void *hostData, uint64_t size);

  static M_driver_status_t copyToHost(M_driver_memory_t mem, uint64_t offset,
                                      void *hostData, uint64_t size);

  static M_driver_status_t stagedFill(M_driver_memory_view_t dst,
                                      uint64_t pattern, uint64_t patternSize);

  static M_driver_status_t stagedCopy(M_driver_memory_view_t dst,
                                      M_driver_memory_view_t src);

  explicit M_driver_memory(M_driver_context *ctx, QAicBuf *buffer,
                           uint64_t nbytes)
      : ctx(ctx), buf(buffer), byteSize(nbytes) {}
};

#endif // TARGET_LIB_DRAGONFLY_MEMORY_H
