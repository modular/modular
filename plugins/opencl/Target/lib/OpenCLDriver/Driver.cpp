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

#include "Driver.h"

#include <new>

M_driver_driver::M_driver_driver() {
  const std::vector<SupportedDevice> &supported = supportedDevices();
  devices.reserve(supported.size());
  for (size_t i = 0; i < supported.size(); i++)
    devices.emplace_back(static_cast<int64_t>(i), supported[i]);
}

M_driver_status_t M_driver_driver::create(M_driver_driver_t *driver) {
  auto *created = new (std::nothrow) M_driver_driver();
  if (created == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *driver = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_driver::destroy(M_driver_driver_t driver) {
  delete driver;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_driver::deviceAt(int64_t deviceId,
                                            M_driver_device_t *device) {
  if (deviceId < 0 || deviceId >= static_cast<int64_t>(devices.size()))
    return M_DRIVER_STATUS_BAD_DEVICE;
  *device = &devices[static_cast<size_t>(deviceId)];
  return M_DRIVER_STATUS_SUCCESS;
}
