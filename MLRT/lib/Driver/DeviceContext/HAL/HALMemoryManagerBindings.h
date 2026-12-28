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
// Internal to the driver: only the Mojo HAL DeviceContext calls these, and
// they are not part of the C interface in `DriverCAPI.h`. Addresses are device
// addresses, which the Mojo HAL layer holds as integers. Errors come back as
// strings the caller releases with `free`.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_LIB_DRIVER_DEVICECONTEXT_HAL_HALMEMORYMANAGERBINDINGS_H
#define MLRT_LIB_DRIVER_DEVICECONTEXT_HAL_HALMEMORYMANAGERBINDINGS_H

#include "HAL/M_driver_api.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AsyncRT_HALMemDevice AsyncRT_HALMemDevice;
typedef struct AsyncRT_HALMemStream AsyncRT_HALMemStream;

// `so_handle` must stay loaded, and `context` alive, while the result lives.
// Callers keep one per device for the process, as the legacy driver does.
const char *AsyncRT_HALMemDevice_create(AsyncRT_HALMemDevice **out,
                                        void *so_handle,
                                        M_driver_driver_t driver,
                                        M_driver_context_t context,
                                        const char *api, int64_t device_id,
                                        uint64_t alignment);
// The Mojo registry keeps each device for the process; only tests release one.
void AsyncRT_HALMemDevice_release(AsyncRT_HALMemDevice *device);
// The budget, not the device's memory, as the legacy DeviceContext reports.
const char *AsyncRT_HALMemDevice_memoryInfo(AsyncRT_HALMemDevice *device,
                                            uint64_t *out_free,
                                            uint64_t *out_total);

// `base_queue` may be null; see `StreamMemory::create`. Both queues must
// outlive every reference to the result.
const char *AsyncRT_HALMemStream_create(AsyncRT_HALMemStream **out,
                                        AsyncRT_HALMemDevice *device,
                                        M_driver_queue_t queue,
                                        M_driver_queue_t base_queue);
void AsyncRT_HALMemStream_release(AsyncRT_HALMemStream *stream);
// A zero size is an error: an empty buffer takes no block. `out_view` names
// the block as an offset into memory the plugin allocated, which its queue
// calls take.
const char *AsyncRT_HALMemStream_allocDevice(AsyncRT_HALMemStream *stream,
                                             uint64_t size,
                                             uint64_t *out_address,
                                             M_driver_memory_view_t out_view);
// The free can run later; see `AsyncRT_HALMemStream_poll`.
const char *AsyncRT_HALMemStream_freeDevice(AsyncRT_HALMemStream *stream,
                                            uint64_t address);
// Runs the frees the stream's queues have passed, and returns the first error
// from a deferred free since the last call. No other binding reports those
// errors.
const char *AsyncRT_HALMemStream_poll(AsyncRT_HALMemStream *stream);

#ifdef __cplusplus
}
#endif

#endif // MLRT_LIB_DRIVER_DEVICECONTEXT_HAL_HALMEMORYMANAGERBINDINGS_H
