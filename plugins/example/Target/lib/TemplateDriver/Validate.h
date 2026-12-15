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
// Argument checks shared by entry points that take a memory view. A view is
// caller-owned storage, so reading its fields is safe even when the stub
// behind it does nothing else.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_VALIDATE_H
#define PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_VALIDATE_H

#include "HAL/M_driver_common.h"

static inline M_driver_status_t checkMemoryView(M_driver_memory_view_t view) {
  if (view == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  // An empty view may have the null handle of a zero-byte allocation.
  if (view->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (view->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  return M_DRIVER_STATUS_SUCCESS;
}

/// The fill contract from `M_driver_fill_sync` and `M_driver_queue_fill`:
/// `value_size` is 1, 2, 4 or 8, and divides `dst->size`.
static inline M_driver_status_t checkFill(M_driver_memory_view_t dst,
                                          uint64_t valueSize) {
  if (valueSize != 1 && valueSize != 2 && valueSize != 4 && valueSize != 8)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t status = checkMemoryView(dst))
    return status;
  if (dst->size % valueSize != 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_SUCCESS;
}

#endif // PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_VALIDATE_H
