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

#include "HAL/M_driver_device.h"
#include "Device.h"
#include "Driver.h"

#include <limits>

M_driver_status_t M_driver_device_count(M_driver_driver_t handle,
                                        int64_t *count) {
  if (handle == nullptr)
    return M_DRIVER_STATUS_BAD_DRIVER;
  if (count == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<int64_t> result = handle->deviceCount();
  if (!result)
    return result.error();
  *count = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_device_get(M_driver_driver_t driver,
                                      int64_t device_id,
                                      M_driver_device_t *device) {
  if (driver == nullptr)
    return M_DRIVER_STATUS_BAD_DRIVER;
  if (device == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<M_driver_device_t> result =
      M_driver_device::create(*driver, device_id);
  if (!result)
    return result.error();
  *device = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_device_property(M_driver_device_t device,
                                           const char *property_name,
                                           void *value) {
  if (device == nullptr)
    return M_DRIVER_STATUS_BAD_DEVICE;
  return device->property(property_name, value);
}

M_driver_status_t M_driver_device_attribute(M_driver_device_t device,
                                            int32_t attribute, int32_t *value) {
  if (device == nullptr)
    return M_DRIVER_STATUS_BAD_DEVICE;
  if (value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  // Attribute codes are correspond to those in `Device::Attribute` in MLRT's
  // HALDeviceContext.h.
  enum : int32_t {
    MULTIPROCESSOR_COUNT = 16,
  };

  switch (attribute) {
  case MULTIPROCESSOR_COUNT:
    *value = device->coreCount;
    return M_DRIVER_STATUS_SUCCESS;

  default:
    return M_DRIVER_STATUS_UNSUPPORTED;
  }
}
