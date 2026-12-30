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

#ifndef M_DRIVER_DMABUF_H
#define M_DRIVER_DMABUF_H

#include "M_driver_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Export a span of device memory as a Linux dma-buf, for a NIC or another
 * kernel driver to import. Optional extension. A device that cannot export
 * returns M_DRIVER_STATUS_UNSUPPORTED.
 *
 * The dma-buf covers exactly `span`. A span that is not device memory, or
 * whose address or size is not a multiple of the host page size, returns
 * M_DRIVER_STATUS_INVALID_ARG. So does part of an allocation on a plugin that
 * exports only whole allocations. A plugin may also fail a span that does not
 * start at an M_driver_memory_alloc_async allocation.
 *
 * The caller owns `*out_fd` and may close it once the imports return. Keep
 * `span->memory` allocated until every importer releases it. Not queue-ordered.
 *
 * @param[in] context The context that owns `span->memory`.
 * @param[in] span The memory to export.
 * @param[out] out_fd Set to the dma-buf's file descriptor, or -1 on failure.
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_export_dmabuf(M_driver_context_t context,
                                                M_driver_memory_view_t span,
                                                int *out_fd);

typedef M_driver_status_t (*M_driver_memory_export_dmabuf_func_ptr_t)(
    M_driver_context_t context, M_driver_memory_view_t span, int *out_fd);

#ifdef __cplusplus
}
#endif

#endif // M_DRIVER_DMABUF_H
