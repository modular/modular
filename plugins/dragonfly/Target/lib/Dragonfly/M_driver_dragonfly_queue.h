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
// Dragonfly HAL extension: kernel launches that select hardware threads and
// pass arguments other than device addresses. The core `M_driver_queue_execute`
// runs every thread of the cores in its mask, with every argument a device
// address.

#ifndef TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_QUEUE_H
#define TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_QUEUE_H

#include "HAL/M_driver_api.h"

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/// How a launch interprets argument `i`.
typedef enum M_driver_dragonfly_arg_kind_t {
  /// `args[i]` points at a 64-bit device address inside a live allocation:
  /// the allocation's `address` property plus a byte offset. `arg_sizes[i]`
  /// must be 8. An address from 1 to 4095 is a dangling placeholder that needs
  /// no allocation; the kernel must not dereference it. Address 0 is an error.
  M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER = 0,
  /// `args[i]` points at `arg_sizes[i]` bytes, copied at launch and passed to
  /// the kernel by reference. `arg_sizes[i]` may be 0, for an empty struct;
  /// `args[i]` may then be null, and the kernel must not read the argument.
  M_DRIVER_DRAGONFLY_ARG_KIND_INLINE = 1,
  /// `args[i]` points at one `struct M_driver_memory_view` per enabled core,
  /// in ascending core order. `arg_sizes[i]` must be that count times
  /// `sizeof(struct M_driver_memory_view)`.
  M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_PER_CORE = 2,
  /// `args[i]` points at one SDK buffer descriptor per enabled core, in
  /// ascending core order. `arg_sizes[i]` must be that count times the
  /// descriptor's size. Each descriptor's `buffer` holds a device address
  /// inside a live allocation, as for M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER. Its
  /// `offset` and `length` count from that address.
  M_DRIVER_DRAGONFLY_ARG_KIND_DESCRIPTORS = 3,
  /// Like M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER, for an argument the kernel only
  /// reads,
  /// so a deferred copy from it to the host needn't land before the launch.
  M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_READ_ONLY = 4,
  /// Like M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER, for an argument the kernel takes
  /// as a 64-bit DMA address. The buffer is mapped as HSV39 on parts that
  /// support it, and as HSV32 on the others.
  M_DRIVER_DRAGONFLY_ARG_KIND_DMA_BUFFER = 5,
  /// Like M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER: `args[i]` points at a 64-bit
  /// device address inside a live allocation, and `arg_sizes[i]` must be 8.
  /// The launch does not map the allocation; the kernel maps regions of it
  /// itself, so it takes no room in a core's mapping budget. The argument
  /// still counts as written, so a deferred copy from it to the host lands
  /// before the launch.
  M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_DEFERRED = 6,
} M_driver_dragonfly_arg_kind_t;

/// The cores, threads and argument kinds of a launch. Bits for cores or
/// threads the device doesn't have make the launch fail with
/// M_DRIVER_STATUS_INVALID_ARG.
typedef struct M_driver_dragonfly_launch_t {
  /// One bit per core; bit i enables core i. Must be non-zero.
  uint64_t core_mask;
  /// One bit per hardware thread, applied to every enabled core. 0 selects
  /// every thread the device has. Ignored when `core_thread_masks` is set.
  uint32_t thread_mask;
  /// Optional per-core thread masks, one entry per set bit of `core_mask` in
  /// ascending core order. Each entry is interpreted like `thread_mask`.
  const uint32_t *core_thread_masks;
  /// Optional M_driver_dragonfly_arg_kind_t of each argument, `num_args`
  /// entries. NULL makes every argument M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER.
  const uint8_t *arg_kinds;
} M_driver_dragonfly_launch_t;

/// Enqueues `function` on `queue` as `launch` describes, ordered like
/// M_driver_queue_execute().
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_dragonfly_queue_execute(
    M_driver_queue_t queue, M_driver_function_t function,
    const M_driver_dragonfly_launch_t *launch, void **args,
    const uint64_t *arg_sizes, uint32_t num_args);

/// Returns the command-buffer batches this plugin has submitted to any device
/// in the process so far, one per launch. Cumulative: callers difference two
/// reads around the work they measure.
M_DRIVER_API_EXPORT
uint64_t M_driver_dragonfly_kernel_launch_count(void);

/// A queue property, read into a `bool`: whether the queue runs copies
/// between pinned host memory and device buffers as copy commands on its
/// stream. False with QAIC_ASYNC_D2H=0.
#define M_DRIVER_DRAGONFLY_QUEUE_PROPERTY_IN_BAND_COPIES                       \
  "dragonfly_in_band_host_copies"

/// Returns the copies between pinned host memory and device buffers that this
/// plugin has submitted as copy commands on a queue's stream, on any device
/// in the process so far. They aren't in the kernel launch count.
M_DRIVER_API_EXPORT
uint64_t M_driver_dragonfly_in_band_copy_count(void);

#ifdef __cplusplus
}
#endif

#endif // TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_QUEUE_H
