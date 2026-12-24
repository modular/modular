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

#ifndef TARGET_LIB_CUDA_DRIVER_H
#define TARGET_LIB_CUDA_DRIVER_H

#include "Error.h"
#include "Loader/CUDALoader.h"
#include "Loader/NVML.h"
#include "Target/lib/Support/Utils.h"

#include <memory>
#include <mutex>
#include <vector>

using M::Target::CustomStatus;
using M::Target::CUDA::CUDALoader;
using M::Target::CUDA::NVML;

struct M_driver_driver {
  CUDALoader rawCuda;
  NVML rawNvml;
  CustomStatus status;

  M_driver_status_t initStatus = M_DRIVER_STATUS_SUCCESS;

  [[nodiscard]] static DriverResult<M_driver_driver_t> create();
  static M_driver_status_t destroy(M_driver_driver_t driver);

  // Out of line, where `M_driver_device` is complete.
  M_driver_driver(CUDALoader &&cuda, NVML &&nvml);
  ~M_driver_driver();
  M_driver_driver(const M_driver_driver &) = delete;
  M_driver_driver &operator=(const M_driver_driver &) = delete;

  DriverResult<int64_t> deviceCount();

  // Returns the handle for `deviceId`, creating it on first use. The driver
  // owns every handle it hands out, since the HAL has no device destroy.
  DriverResult<M_driver_device_t> device(int64_t deviceId);

private:
  std::mutex devicesMutex;
  std::vector<std::unique_ptr<M_driver_device>> devices;
};

#endif // TARGET_LIB_CUDA_DRIVER_H
