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

#ifndef M_DRIVER_VMM_H
#define M_DRIVER_VMM_H

#include "M_driver_common.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Optional extension: a plugin exports all of these symbols or none. On a
 * device that cannot map memory, each returns M_DRIVER_STATUS_UNSUPPORTED.
 *
 * A range is an M_driver_memory_t whose mapped bytes work in queue operations.
 * Free it only with M_driver_memory_free_sync, after unmapping it.
 *
 * Sizes and offsets are multiples of the granularity. A size or offset that is
 * not, a span outside the range, or memory that is not a range returns
 * M_DRIVER_STATUS_INVALID_ARG. Resource limits return
 * M_DRIVER_STATUS_OUT_OF_MEMORY.
 *
 * Nothing here is queue-ordered: wait for queued work that uses a span before
 * unmapping it, releasing its granule or freeing its range. Calls on different
 * ranges and granules may run concurrently.
 */
typedef struct M_driver_physical *M_driver_physical_t;

/**
 * Report the granularity in bytes. Callers probe for support with this call.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_vmm_granularity(M_driver_context_t context,
                                                  uint64_t *granularity);
typedef M_driver_status_t (*M_driver_memory_vmm_granularity_func_ptr_t)(
    M_driver_context_t context, uint64_t *granularity);

/**
 * Reserve an address range with no memory behind it.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_reserve(M_driver_context_t context,
                                          uint64_t size,
                                          M_driver_memory_t *range);
typedef M_driver_status_t (*M_driver_memory_reserve_func_ptr_t)(
    M_driver_context_t context, uint64_t size, M_driver_memory_t *range);

/**
 * Create a granule: a block of physical device memory.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_memory_physical_create(M_driver_context_t context, uint64_t size,
                                M_driver_physical_t *physical);
typedef M_driver_status_t (*M_driver_memory_physical_create_func_ptr_t)(
    M_driver_context_t context, uint64_t size, M_driver_physical_t *physical);

/**
 * Release a granule after unmapping it everywhere. Null is a no-op.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_memory_physical_release(M_driver_context_t context,
                                 M_driver_physical_t physical);
typedef M_driver_status_t (*M_driver_memory_physical_release_func_ptr_t)(
    M_driver_context_t context, M_driver_physical_t physical);

/**
 * Map the first `size` bytes of `physical` at `offset` in `range`. A granule
 * may map at several offsets. Mapping over a mapping fails, and a failed map
 * leaves nothing mapped.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_map(M_driver_context_t context,
                                      M_driver_memory_t range, uint64_t offset,
                                      uint64_t size,
                                      M_driver_physical_t physical);
typedef M_driver_status_t (*M_driver_memory_map_func_ptr_t)(
    M_driver_context_t context, M_driver_memory_t range, uint64_t offset,
    uint64_t size, M_driver_physical_t physical);

/**
 * Unmap whole mappings in [offset, offset + size). Unmapping unmapped bytes
 * returns M_DRIVER_STATUS_INVALID_ARG or succeeds.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_unmap(M_driver_context_t context,
                                        M_driver_memory_t range,
                                        uint64_t offset, uint64_t size);
typedef M_driver_status_t (*M_driver_memory_unmap_func_ptr_t)(
    M_driver_context_t context, M_driver_memory_t range, uint64_t offset,
    uint64_t size);

/**
 * Grant read-write access to a mapped span for the context's device and every
 * device that M_driver_device_can_access_peer accepts, even without
 * M_driver_context_enable_peer_access. A plugin may grant in map instead, so
 * call both. A failed grant leaves the mapping.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_set_access(M_driver_context_t context,
                                             M_driver_memory_t range,
                                             uint64_t offset, uint64_t size);
typedef M_driver_status_t (*M_driver_memory_set_access_func_ptr_t)(
    M_driver_context_t context, M_driver_memory_t range, uint64_t offset,
    uint64_t size);

#ifdef __cplusplus
}
#endif

#endif // M_DRIVER_VMM_H
