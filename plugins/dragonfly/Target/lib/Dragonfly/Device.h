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

#ifndef TARGET_LIB_DRAGONFLY_DEVICE_H
#define TARGET_LIB_DRAGONFLY_DEVICE_H

#include "Driver.h"
#include "Error.h"
#include "HAL/M_driver_device.h"

struct M_driver_device {
  M_driver_driver &driver;
  int deviceId;
  QID qid;
  // NSP count, which the JIT device is also created with.
  int32_t coreCount;
  // From `qaicArchName`; null for an unrecognized part.
  const char *arch;
  // Whether a DDR buffer can be mapped as HSV39.
  bool supportsHsv39;

  [[nodiscard]] static DriverResult<M_driver_device_t>
  create(M_driver_driver &drv, int64_t deviceId);

  static M_driver_status_t destroy(M_driver_device_t device);

  explicit M_driver_device(M_driver_driver &driver, int deviceId, QID qid,
                           int32_t coreCount, const char *arch,
                           bool supportsHsv39)
      : driver(driver), deviceId(deviceId), qid(qid), coreCount(coreCount),
        arch(arch), supportsHsv39(supportsHsv39) {}

  int id() const { return deviceId; }
  QID qaicId() const { return qid; }
  M_driver_driver &getDriver() { return driver; }

  M_driver_status_t property(const char *propertyName, void *value);

  // Live DDR usage, in bytes.
  M_driver_status_t memoryInfo(uint64_t *free, uint64_t *total) const;
};

#endif // TARGET_LIB_DRAGONFLY_DEVICE_H
