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

#include "Context.h"
#include "Device.h"
#include "Driver.h"
#include "Error.h"
#include "HAL/M_driver_api.h"
#include "Memory.h"
#include "Target/lib/Support/Validate.h"

#include <cstdint>
#include <unistd.h>

using M::Target::checkArgs;
using M::Target::HIP::hipErrorStatus;

M_driver_status_t M_driver_memory_export_dmabuf(M_driver_context_t context,
                                                M_driver_memory_view_t span,
                                                int *out_fd) {
  if (M_driver_status_t status = checkArgs(context, span, out_fd))
    return status;
  *out_fd = -1;
  if (span->size == 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  M_driver_memory_t memory = span->memory;
  const uint64_t page = sysconf(_SC_PAGESIZE);
  const auto base = reinterpret_cast<uintptr_t>(memory->ptr);
  if (memory->hostAccessible || memory->registeredHost || span->size % page ||
      span->offset > UINTPTR_MAX - base || (base + span->offset) % page)
    return M_DRIVER_STATUS_INVALID_ARG;

  M_driver_device &device = context->getDevice();
  HIPApi &hip = device.getDriver().hip();
  if (hip.memGetHandleForAddressRange == nullptr)
    return M_DRIVER_STATUS_UNSUPPORTED;
  if (auto preamble = device.deviceMethodPreamble(); !preamble)
    return preamble.error();
  int fd = -1;
  // ROCm rejects every flag, including the PCIe mapping one.
  if (hipError_t result = hip.memGetHandleForAddressRange(
          &fd, reinterpret_cast<hipDeviceptr_t>(base + span->offset),
          span->size, hipMemRangeHandleTypeDmaBufFd, 0);
      result != hipSuccess)
    return hipErrorStatus(&device.getDriver(), result,
                          "hipMemGetHandleForAddressRange");
  // ROCm exports the whole allocation holding the span and ignores its offset.
  if (lseek(fd, 0, SEEK_END) != static_cast<off_t>(span->size)) {
    close(fd);
    return M_DRIVER_STATUS_INVALID_ARG;
  }
  *out_fd = fd;
  return M_DRIVER_STATUS_SUCCESS;
}
