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
// Dragonfly qshmem, an extension of the dragonfly HAL plugin.
//
// qshmem gives kernels one-sided access to their peers' symmetric buffers. A
// communicator has one context per rank, and each rank calls these from its
// own thread. Initialization and allocation are collective: every rank makes
// the same calls in the same order, and each blocks until all have. A
// symmetric buffer is plugin memory like any other: kernels take it by device
// address, and `M_driver_memory_free_sync` frees it.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_QSHMEM_H
#define TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_QSHMEM_H

#include "HAL/M_driver_api.h"

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct M_driver_dragonfly_qshmem_comm *M_driver_dragonfly_qshmem_comm_t;

#define M_DRIVER_DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES 128

/// What backs a symmetric buffer. The values are ABI.
typedef enum M_driver_dragonfly_qshmem_kind_t {
  /// Bulk data in device DDR.
  M_DRIVER_DRAGONFLY_QSHMEM_DATA = 0,
  /// Flags that ranks set and wait on to order their transfers.
  M_DRIVER_DRAGONFLY_QSHMEM_SIGNAL = 1,
  /// The device's VTCM, shared with the rank's peers.
  M_DRIVER_DRAGONFLY_QSHMEM_TCM = 2,
} M_driver_dragonfly_qshmem_kind_t;

/// Sets `*available` to whether `context`'s SDK carries qshmem. The other
/// entry points fail with M_DRIVER_STATUS_UNSUPPORTED when it doesn't.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_qshmem_available(M_driver_context_t context,
                                    bool *available);

/// Fills `unique_id`, M_DRIVER_DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES bytes, with a
/// new group ID. One rank makes it and hands it to every rank of the group.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_qshmem_get_unique_id(M_driver_context_t context,
                                        uint8_t *unique_id);

/// Joins rank `rank` of the `n_ranks`-rank group `unique_id` names, on
/// `context`'s device. Blocks until every rank has joined. `context` owns the
/// communicator and finalizes it with itself.
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_dragonfly_qshmem_comm_init(
    M_driver_context_t context, const uint8_t *unique_id, uint32_t rank,
    uint32_t n_ranks, M_driver_dragonfly_qshmem_comm_t *comm);

/// Allocates this rank's part of a symmetric buffer of `size` bytes, backed as
/// `kind` (an M_driver_dragonfly_qshmem_kind_t) says, as memory of `comm`'s
/// context. Collective.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_qshmem_malloc(M_driver_dragonfly_qshmem_comm_t comm,
                                 uint64_t size, uint32_t kind,
                                 M_driver_memory_t *memory);

/// Frees the buffers `comm` allocated that are still live, then finalizes and
/// destroys `comm`. Their memory handles may still be freed afterwards.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_qshmem_finalize(M_driver_dragonfly_qshmem_comm_t comm);

#ifdef __cplusplus
}
#endif

#endif // TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_QSHMEM_H
