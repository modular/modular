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

#ifndef TARGET_LIB_DRAGONFLY_DRIVER_H
#define TARGET_LIB_DRAGONFLY_DRIVER_H

#include "Error.h"
#include "HAL/M_driver_driver.h"
// #include "QAICApi.h"
#include "QAICDriver.h"

#include <mutex>
#include <set>
#include <vector>

using namespace M::Driver;

inline M_driver_status_t qStatusToMDriverStatus(QStatus s) {
  switch (s) {
  case QS_SUCCESS:
    return M_DRIVER_STATUS_SUCCESS;
  case QS_NOMEM:
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  case QS_INVAL:
    return M_DRIVER_STATUS_INVALID_ARG;
  case QS_TIMEDOUT:
    return M_DRIVER_STATUS_TIMEOUT;
  default:
    return M_DRIVER_STATUS_UNKNOWN_ERROR;
  }
}

struct M_driver_driver {
private:
  // The shared library and its resolved entry points are process-wide, so
  // this is a reference into `QAICDriver::get()`'s singleton, not an owned
  // copy.
  const QAICDriver &qaicDriver;
  std::vector<QID> qids;

  std::mutex contextsMutex;
  // Guarded by `contextsMutex`.
  std::set<QID> qidsWithContext;

public:
  [[nodiscard]] static DriverResult<M_driver_driver_t> create();

  static M_driver_status_t destroy(M_driver_driver_t driver) {
    delete driver;
    return M_DRIVER_STATUS_SUCCESS;
  }

  explicit M_driver_driver(const QAICDriver &qaicDriver)
      : qaicDriver(qaicDriver) {}

  ~M_driver_driver() = default;

  const QAICDriver &qaic() const { return qaicDriver; }

  DriverResult<int64_t> deviceCount() const;
  DriverResult<QID> qidAt(int64_t deviceId) const;

  // A SoC runs one hardware context at a time. `device_get` hands out a new
  // device handle per call, so the claim is per QID, not per handle. Returns
  // false if a live context already holds `qid`.
  bool claimContext(QID qid);
  void releaseContext(QID qid);
};

#endif // TARGET_LIB_DRAGONFLY_DRIVER_H
