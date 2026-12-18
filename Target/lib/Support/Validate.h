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
// The argument checks that `M_driver_common.h` defines, as one call per entry
// point. Depends only on the SDK headers, so a plugin outside this repository
// can copy it as is.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_LIB_SUPPORT_VALIDATE_H
#define TARGET_LIB_SUPPORT_VALIDATE_H

#include "HAL/M_driver_api.h"

namespace M::Target {

namespace Detail {

inline M_driver_status_t checkArg(M_driver_driver_t driver) {
  return driver ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_DRIVER;
}
inline M_driver_status_t checkArg(M_driver_device_t device) {
  return device ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_DEVICE;
}
inline M_driver_status_t checkArg(M_driver_context_t context) {
  return context ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_CONTEXT;
}
inline M_driver_status_t checkArg(M_driver_memory_t memory) {
  return memory ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_MEMORY;
}
// A zero-size view may have the null `memory` of a zero-byte allocation, so
// an entry point that passes one must return before it reads `memory`.
inline M_driver_status_t checkArg(M_driver_memory_view_t view) {
  return view && (view->memory || view->size == 0) ? M_DRIVER_STATUS_SUCCESS
                                                   : M_DRIVER_STATUS_BAD_MEMORY;
}
inline M_driver_status_t checkArg(M_driver_queue_t queue) {
  return queue ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_QUEUE;
}
inline M_driver_status_t checkArg(M_driver_event_t event) {
  return event ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_EVENT;
}
inline M_driver_status_t checkArg(M_driver_function_t function) {
  return function ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_FUNCTION;
}
inline M_driver_status_t checkArg(M_driver_static_bundle_t bundle) {
  return bundle ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_BUNDLE;
}
inline M_driver_status_t checkArg(M_driver_runtime_bundle_t bundle) {
  return bundle ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_BAD_BUNDLE;
}
// Every other pointer: out-params, host buffers, property names and values.
template <typename T>
M_driver_status_t checkArg(T *pointer) {
  return pointer ? M_DRIVER_STATUS_SUCCESS : M_DRIVER_STATUS_INVALID_ARG;
}

} // namespace Detail

/// Checks each required argument in order and returns the status for the
/// first null one, or `M_DRIVER_STATUS_SUCCESS`. Pass only the arguments that
/// must not be null.
template <typename... Args>
M_driver_status_t checkArgs(Args... args) {
  M_driver_status_t status = M_DRIVER_STATUS_SUCCESS;
  (void)(((status = Detail::checkArg(args)) == M_DRIVER_STATUS_SUCCESS) && ...);
  return status;
}

/// The fill contract from `M_driver_fill_sync` and `M_driver_queue_fill`:
/// `valueSize` is 1, 2, 4 or 8 and divides `dst->size`.
inline M_driver_status_t checkFill(M_driver_memory_view_t dst,
                                   uint64_t valueSize) {
  if (valueSize != 1 && valueSize != 2 && valueSize != 4 && valueSize != 8)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t status = checkArgs(dst))
    return status;
  if (dst->size % valueSize != 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_SUCCESS;
}

} // namespace M::Target

#endif // TARGET_LIB_SUPPORT_VALIDATE_H
