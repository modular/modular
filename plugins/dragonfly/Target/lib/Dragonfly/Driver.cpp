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

DriverResult<M_driver_driver_t> M_driver_driver::create() {
  M::ErrorOr<const QAICDriver &> qaicDriverOr = QAICDriver::get();
  if (qaicDriverOr.isError())
    return tl::unexpected(M_DRIVER_STATUS_UNKNOWN_ERROR);
  QID ids[256] = {};
  uint32_t numDevices = 0;
  // A host with no QAIC driver still gets a driver with no devices. The
  // graph compiler asks it for properties such as `mojo_target` to compile
  // ahead of time, which needs no hardware.
  if (qaicDriverOr->qaicGetDeviceIds(QAIC_DEVICE_TYPE_DEFAULT, 256, ids,
                                     &numDevices) != QS_SUCCESS)
    numDevices = 0;
  auto *driver = new (std::nothrow) M_driver_driver(*qaicDriverOr);
  if (!driver)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);

  driver->qids.clear();
  driver->qids.resize(numDevices);
  for (size_t i = 0; i < numDevices; i++) {
    driver->qids[i] = ids[i];
  }
  return driver;
}

DriverResult<int64_t> M_driver_driver::deviceCount() const {
  return static_cast<int64_t>(qids.size());
}

DriverResult<QID> M_driver_driver::qidAt(int64_t deviceId) const {
  if (deviceId < 0 || deviceId >= static_cast<int64_t>(qids.size()))
    return tl::unexpected(M_DRIVER_STATUS_BAD_DEVICE);
  return qids[static_cast<size_t>(deviceId)];
}

bool M_driver_driver::claimContext(QID qid) {
  std::lock_guard<std::mutex> lock(contextsMutex);
  return qidsWithContext.insert(qid).second;
}

void M_driver_driver::releaseContext(QID qid) {
  std::lock_guard<std::mutex> lock(contextsMutex);
  qidsWithContext.erase(qid);
}
