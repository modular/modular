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

#include "M_driver_dragonfly_device.h"

#include "Context.h"
#include "Device.h"
#include "Driver.h"

M_driver_status_t
M_driver_dragonfly_device_attribute(M_driver_context_t context,
                                    uint32_t attribute, int64_t *value) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (value == nullptr || attribute >= DEV_ATTR_ATTRIBUTE_INVALID)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<QAicDevice *> dev = context->ensureJitDevice();
  if (!dev)
    return dev.error();
  QStatus status = context->device.driver.qaic().qaicJitDeviceGetAttribute(
      *dev, static_cast<QAicJitDeviceAttribute>(attribute), value);
  return qStatusToMDriverStatus(status);
}
