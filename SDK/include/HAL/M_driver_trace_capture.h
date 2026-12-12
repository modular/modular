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

#ifndef M_DRIVER_TRACE_CAPTURE_H
#define M_DRIVER_TRACE_CAPTURE_H

#include "M_driver_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Vendor GPU trace capture.
 *
 * Optional extension: a plugin exports both capture symbols or neither, and
 * callers treat absence as "capture unsupported".
 *
 * A capture records the GPU work that `context`'s device runs between start
 * and stop with the vendor's own trace tool. The trace format is the vendor's:
 * a Metal plugin writes a `.gputrace` document for replay in the Metal
 * debugger, and a CUDA plugin could map the pair to cuProfilerStart and
 * cuProfilerStop. At most one capture is active per process, since vendor
 * capture tools are process-wide. Work committed before start may or may not
 * be captured, and work still running at stop may be truncated, so callers
 * synchronize the queues they use before each call.
 */

/**
 * Start a GPU trace capture of `context`'s device, written to `path`.
 *
 * @param[in] context The context whose device is captured.
 * @param[in] path Null-terminated UTF-8 output path in the vendor's trace
 *            format, such as a `.gputrace` document on Metal. A plugin whose
 *            trace tool chooses its own output may ignore it.
 * @return Standard Status Protocol, M_DRIVER_STATUS_BAD_CONTEXT if `context`
 *         is not valid, M_DRIVER_STATUS_INVALID_ARG if `path` is NULL, or
 *         M_DRIVER_STATUS_UNSUPPORTED if the process cannot capture (Metal,
 *         for one, requires `MTL_CAPTURE_ENABLED=1` in the environment at
 *         launch). A plugin error, whose message M_driver_status_message
 *         reports, if a capture is already active or the vendor tool refuses
 *         to start one.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_trace_capture_start(M_driver_context_t context,
                                               const char *path);

typedef M_driver_status_t (*M_driver_trace_capture_start_func_ptr_t)(
    M_driver_context_t context, const char *path);

/**
 * Stop the active GPU trace capture and finalize its output.
 *
 * @param[in] context The context that started the capture.
 * @return Standard Status Protocol, M_DRIVER_STATUS_BAD_CONTEXT if `context`
 *         is not valid, or a plugin error if no capture is active.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_trace_capture_stop(M_driver_context_t context);

typedef M_driver_status_t (*M_driver_trace_capture_stop_func_ptr_t)(
    M_driver_context_t context);

#ifdef __cplusplus
}
#endif

#endif // M_DRIVER_TRACE_CAPTURE_H
