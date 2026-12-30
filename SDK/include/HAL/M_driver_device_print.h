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

#ifndef M_DRIVER_DEVICE_PRINT_H
#define M_DRIVER_DEVICE_PRINT_H

#include "M_driver_common.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Turn forwarding of kernel `print` output to the host's standard output on
 * or off for kernels that `context` launches after this call. Kernels already
 * enqueued keep the setting they were launched with.
 *
 * Optional extension: a plugin exports both device-print symbols or neither.
 * A plugin that exports them chooses the initial state; callers treat absence
 * as "print cannot be toggled".
 *
 * Print can conflict with trace capture (`M_driver_trace_capture.h`). A
 * plugin may drop the print output of kernels launched during a capture, and
 * may refuse a capture once a kernel that can print has run with print on. The
 * Metal plugin, for one, does both, because Metal refuses captures in a process
 * that has used shader logging. Turning print off before such launches keeps
 * captures available.
 *
 * @param[in] context The context whose launches are affected.
 * @param[in] enabled True to forward kernel print output, false to drop it.
 * @return Standard Status Protocol or M_DRIVER_STATUS_BAD_CONTEXT if
 *         `context` is not valid.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_device_print_set_enabled(M_driver_context_t context,
                                                    bool enabled);

typedef M_driver_status_t (*M_driver_device_print_set_enabled_func_ptr_t)(
    M_driver_context_t context, bool enabled);

/**
 * Report whether print is on for kernels that `context` launches next. A
 * trace capture, or an OS without shader logging, still drops their output.
 *
 * @param[in] context The context to query.
 * @param[out] out_enabled Set to true if kernel print output is forwarded.
 * @return Standard Status Protocol, M_DRIVER_STATUS_BAD_CONTEXT if `context`
 *         is not valid, or M_DRIVER_STATUS_INVALID_ARG if `out_enabled` is
 *         null.
 */
M_DRIVER_API_EXPORT
M_driver_status_t M_driver_device_print_is_enabled(M_driver_context_t context,
                                                   bool *out_enabled);

typedef M_driver_status_t (*M_driver_device_print_is_enabled_func_ptr_t)(
    M_driver_context_t context, bool *out_enabled);

#ifdef __cplusplus
}
#endif

#endif // M_DRIVER_DEVICE_PRINT_H
