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

#ifndef M_DRIVER_ALLOCATION_RANGE_H
#define M_DRIVER_ALLOCATION_RANGE_H

#include "M_driver_common.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Optional extension (the `allocation_range` group of
 * M_driver_hal_symbols.inc): a plugin exports the whole group or none of it.
 * The CUDA and HIP plugins export it.
 */

/**
 * Report the bytes from `offset` in `memory` to the end of the vendor
 * allocation that holds that byte, which a transport such as UCX registers as
 * one unit. In a `vmm` range the allocation is the one mapping that holds the
 * byte. The count can pass the end of `memory`: if `memory` starts 0x4000
 * bytes into a 0x10000-byte allocation, `offset` 0x1000 returns 0xB000.
 *
 * @param[in] memory Device memory. Pinned or registered host memory returns
 *            M_DRIVER_STATUS_INVALID_ARG.
 * @param[in] offset For ordinary memory, less than the size of `memory`; a
 *            larger value is undefined. In a `vmm` range, an offset at or past
 *            the reserved size returns M_DRIVER_STATUS_INVALID_ARG, and one in
 *            an unmapped part returns the plugin's error status for the failed
 *            vendor query.
 * @param[out] bytes At least 1.
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_memory_bytes_to_allocation_end(M_driver_context_t context,
                                        M_driver_memory_t memory,
                                        uint64_t offset, uint64_t *bytes);

typedef M_driver_status_t (*M_driver_memory_bytes_to_allocation_end_func_ptr_t)(
    M_driver_context_t context, M_driver_memory_t memory, uint64_t offset,
    uint64_t *bytes);

#ifdef __cplusplus
}
#endif

#endif // M_DRIVER_ALLOCATION_RANGE_H
