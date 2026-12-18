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
#include "Driver.h"
#include "Error.h"
#include "HAL/M_driver_api.h"
#include "HAL/M_driver_common.h"
#include "Target/lib/Support/Validate.h"

using M::Target::checkArgs;

M_driver_status_t M_driver_device_count(M_driver_driver_t handle,
                                        int64_t *count) {
  if (M_driver_status_t status = checkArgs(handle, count))
    return status;
  DriverResult<int64_t> result = handle->deviceCount();
  if (!result)
    return result.error();
  *count = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_device_get(M_driver_driver_t driver,
                                      int64_t device_id,
                                      M_driver_device_t *device) {
  if (M_driver_status_t status = checkArgs(driver, device))
    return status;
  DriverResult<M_driver_device_t> result = driver->device(device_id);
  if (!result)
    return result.error();
  *device = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_device_property(M_driver_device_t device,
                                           const char *property_name,
                                           void *value) {
  if (M_driver_status_t status = checkArgs(device, property_name, value))
    return status;
  return device->property(property_name, value);
}

M_driver_status_t M_driver_device_attribute(M_driver_device_t device,
                                            int32_t attribute, int32_t *value) {
  if (M_driver_status_t status = checkArgs(device, value))
    return status;
  return device->attribute(attribute, value);
}

M_driver_status_t M_driver_device_can_access_peer(M_driver_device_t device,
                                                  M_driver_device_t peer,
                                                  bool *out_can_access) {
  if (M_driver_status_t status = checkArgs(device, peer, out_can_access))
    return status;
  return device->canAccessPeer(*peer, out_can_access);
}

M_driver_status_t M_driver_device_peer_property(M_driver_device_t device,
                                                M_driver_device_t peer,
                                                const char *property_name,
                                                int64_t *value) {
  if (M_driver_status_t status = checkArgs(device, peer, property_name, value))
    return status;
  return device->peerProperty(*peer, property_name, value);
}
