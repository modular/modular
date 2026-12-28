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
// The driver object behind `M_driver_driver_t`: the plugin's persistent state,
// created once by `M_driver_create()`. A real backend opens its vendor runtime
// here and enumerates whatever that runtime reports; this template owns a fixed
// list of one synthetic device so every device entry point stays reachable.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_DRIVER_H
#define PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_DRIVER_H

#include "Device.h"
#include "HAL/M_driver_driver.h"

#include <vector>

struct M_driver_driver {
  [[nodiscard]] static M_driver_status_t create(M_driver_driver_t *driver);
  static M_driver_status_t destroy(M_driver_driver_t driver);

  int64_t deviceCount() const { return static_cast<int64_t>(devices.size()); }

  /// Hands out a borrowed pointer to the device at `deviceId`, or
  /// `M_DRIVER_STATUS_BAD_DEVICE` if the id is out of range. The HAL has no
  /// device-destroy entry point, so devices are owned by the driver for its
  /// whole lifetime; `devices` must therefore never be resized after
  /// construction, or previously handed-out pointers would dangle.
  M_driver_status_t deviceAt(int64_t deviceId, M_driver_device_t *device);

private:
  M_driver_driver();

  std::vector<M_driver_device> devices;
};

#endif // PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_DRIVER_H
