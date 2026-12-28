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
// Dragonfly collectives, an extension of the dragonfly HAL plugin.
//
// A communicator has one device per rank. Each rank calls these from its own
// thread and queue, and the first `M_driver_dragonfly_comm_get` for a group
// blocks until every rank joins. Buffers are device addresses from
// `M_driver_memory_property("address")`, and `dtype` is the SDK's
// `QAicIoDataTypeEnum`. Each collective is enqueued like a dispatch on
// `queue`: it runs after the work already submitted there and before the work
// submitted after it, and the queue's syncs and events cover it.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_COMM_H
#define TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_COMM_H

#include "HAL/M_driver_api.h"

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct M_driver_dragonfly_comm *M_driver_dragonfly_comm_t;

/// Returns rank `rank`'s communicator over `contexts`, one per rank in rank
/// order. `contexts[rank]` owns it and destroys it with itself. The first call
/// for a group of contexts blocks until every rank has made it.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_comm_get(const M_driver_context_t *contexts,
                            uint32_t n_ranks, uint32_t rank,
                            M_driver_dragonfly_comm_t *comm);

/// Sums `count` elements of every rank's `src` into every rank's `dst`.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_all_reduce_sum(M_driver_queue_t queue,
                                  M_driver_dragonfly_comm_t comm, uint64_t src,
                                  uint64_t dst, uint32_t dtype, uint64_t count);

/// Copies `count` elements of `root`'s `src` into every rank's `dst`.
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_dragonfly_broadcast(M_driver_queue_t queue,
                                               M_driver_dragonfly_comm_t comm,
                                               uint64_t src, uint64_t dst,
                                               uint32_t dtype, uint64_t count,
                                               uint32_t root);

/// Gathers every rank's `count` elements: `dsts[r]` receives rank `r`'s, and
/// the slot for `comm`'s own rank must already hold this rank's. `n_ranks`
/// must match `comm`'s rank count.
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_dragonfly_all_gather(M_driver_queue_t queue,
                                                M_driver_dragonfly_comm_t comm,
                                                const uint64_t *dsts,
                                                uint32_t n_ranks,
                                                uint32_t dtype, uint64_t count);

#ifdef __cplusplus
}
#endif

#endif // TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_COMM_H
