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

#include "Device.h"

#include <cstdio>
#include <cstring>

M_driver_status_t M_driver_device::property(const char *propertyName,
                                            void *value) const {
  if (propertyName == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // The HAL documents the "name" buffer as a `char *` of at most
  // `M_DRIVER_DEVICE_PROPERTY_MAX_LEN` bytes including the terminator. "arch"
  // has a property name but no documented buffer contract; every in-tree
  // driver treats it the same way, so this one does too.
  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_NAME) == 0) {
    std::snprintf(static_cast<char *>(value), M_DRIVER_DEVICE_PROPERTY_MAX_LEN,
                  "template-accel-%lld", static_cast<long long>(deviceId));
    return M_DRIVER_STATUS_SUCCESS;
  }

  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_ARCH) == 0) {
    std::snprintf(static_cast<char *>(value), M_DRIVER_DEVICE_PROPERTY_MAX_LEN,
                  "templateisa");
    return M_DRIVER_STATUS_SUCCESS;
  }

  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t
M_driver_device::attribute([[maybe_unused]] int32_t attributeId,
                           int32_t *value) const {
  if (value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // Attribute ids come from a backend-defined enumeration. A real backend
  // switches on the id and answers the ones it maps.
  //
  // This template answers no device attributes and reports every id out of
  // range. A value of 0 would instead claim "supported, the answer is zero".
  return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
}
