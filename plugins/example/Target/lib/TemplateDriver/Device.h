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
// The per-device object behind `M_driver_device_t`. A real backend stores the
// vendor handle it needs to talk to one accelerator here; this template stores
// only the index it was enumerated at.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_DEVICE_H
#define PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_DEVICE_H

#include "HAL/M_driver_device.h"

#include <cstdint>

struct M_driver_device {
  explicit M_driver_device(int64_t deviceId) : deviceId(deviceId) {}

  int64_t id() const { return deviceId; }

  M_driver_status_t property(const char *propertyName, void *value) const;
  M_driver_status_t attribute(int32_t attributeId, int32_t *value) const;

private:
  int64_t deviceId;
};

#endif // PLUGINS_EXAMPLE_TARGET_LIB_TEMPLATEDRIVER_DEVICE_H
