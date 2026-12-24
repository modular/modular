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
#include "Driver.h"
#include "Device.h"

#include <memory>

using M::Target::CUDA::cudaErrorStatus;
using M::Target::CUDA::nvmlErrorStatus;

M_driver_driver::M_driver_driver(CUDALoader &&cuda, NVML &&nvml)
    : rawCuda(std::move(cuda)), rawNvml(std::move(nvml)),
      status(M_DRIVER_NUM_CUSTOM_STATUS_CODES) {}

M_driver_driver::~M_driver_driver() {
  // Free the devices first, while the libraries they may call are loaded.
  devices.clear();
  rawCuda.unload();
  rawNvml.unload();
}

M_driver_status_t M_driver_driver::destroy(M_driver_driver_t driver) {
  delete driver;
  return M_DRIVER_STATUS_SUCCESS;
}

DriverResult<M_driver_driver_t> M_driver_driver::create() {
  auto nvml = NVML::load();
  if (!nvml)
    return tl::unexpected(nvml.error());

  auto cuda = CUDALoader::load();
  if (!cuda) {
    nvml->unload();
    return tl::unexpected(cuda.error());
  }

  auto driver =
      std::make_unique<M_driver_driver>(std::move(*cuda), std::move(*nvml));

  if (nvmlReturn_t r = driver->rawNvml.nvmlInit_v2(); r != NVML_SUCCESS)
    driver->initStatus = nvmlErrorStatus(driver.get(), r, "nvmlInit_v2");
  else if (CUresult r = driver->rawCuda.cuInit(0); r != CUDA_SUCCESS)
    driver->initStatus = cudaErrorStatus(driver.get(), r, "cuInit");

  return driver.release();
}

// Counts CUDA ordinals rather than NVML devices: `cuDeviceGet` honors
// `CUDA_VISIBLE_DEVICES` and NVML does not, so an NVML count can name devices
// that cannot be opened.
DriverResult<int64_t> M_driver_driver::deviceCount() {
  int count = 0;
  if (CUresult r = rawCuda.cuDeviceGetCount(&count); r != CUDA_SUCCESS)
    return tl::unexpected(cudaErrorStatus(this, r, "cuDeviceGetCount"));
  return static_cast<int64_t>(count);
}

DriverResult<M_driver_device_t> M_driver_driver::device(int64_t deviceId) {
  std::lock_guard<std::mutex> lock(devicesMutex);
  if (deviceId >= 0 && static_cast<size_t>(deviceId) < devices.size() &&
      devices[deviceId])
    return devices[deviceId].get();
  DriverResult<M_driver_device_t> created =
      M_driver_device::create(*this, deviceId);
  if (!created)
    return created;
  if (static_cast<size_t>(deviceId) >= devices.size())
    devices.resize(deviceId + 1);
  devices[deviceId].reset(*created);
  return *created;
}
