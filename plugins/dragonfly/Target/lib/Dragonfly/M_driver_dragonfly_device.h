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
// Dragonfly HAL extension: attributes of the SDK's JIT device that a context
// runs on, which the core `M_driver_device_attribute` codes don't cover.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_DEVICE_H
#define TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_DEVICE_H

#include "HAL/M_driver_api.h"

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/// Sets `*value` to `attribute` (the SDK's `QAicJitDeviceAttribute`) of
/// `context`'s JIT device. Fails with M_DRIVER_STATUS_INVALID_ARG for an
/// attribute the SDK doesn't define.
M_DRIVER_API_EXPORT
M_driver_status_t
M_driver_dragonfly_device_attribute(M_driver_context_t context,
                                    uint32_t attribute, int64_t *value);

#ifdef __cplusplus
}
#endif

#endif // TARGET_LIB_DRAGONFLY_M_DRIVER_DRAGONFLY_DEVICE_H
