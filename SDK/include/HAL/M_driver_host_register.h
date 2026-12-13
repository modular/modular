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

#ifndef M_DRIVER_HOST_REGISTER_H
#define M_DRIVER_HOST_REGISTER_H

#include "M_driver_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Optional extension: a plugin exports both symbols or neither. */

/**
 * Register caller-owned host memory for queue copies. The pages must stay
 * mapped until unregister. Overlap with a registered range fails; on Metal, so
 * does overlap with an allocation. Metal needs page-aligned pointer and size.
 *
 * @param[in] context On CUDA and HIP, every context sees the registration.
 * @param[out] memory Release only with M_driver_memory_host_unregister. Its
 *             M_DRIVER_MEMORY_PROPERTY_ADDRESS can differ from `host_pointer`.
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_host_register(M_driver_context_t context,
                                                void *host_pointer,
                                                uint64_t size,
                                                M_driver_memory_t *memory);

typedef M_driver_status_t (*M_driver_memory_host_register_func_ptr_t)(
    M_driver_context_t context, void *host_pointer, uint64_t size,
    M_driver_memory_t *memory);

/**
 * Unregister a range and free its handle; the pages stay mapped. Call it only
 * after queue operations on the range complete. `memory` survives a failure.
 *
 * @return Standard Status Protocol.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_memory_host_unregister(M_driver_context_t context,
                                                  M_driver_memory_t memory);

typedef M_driver_status_t (*M_driver_memory_host_unregister_func_ptr_t)(
    M_driver_context_t context, M_driver_memory_t memory);

#ifdef __cplusplus
}
#endif

#endif // M_DRIVER_HOST_REGISTER_H
