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
using M::Target::CUDA::cudaErrorStatus;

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
  // Subtracts because offset + size can overflow.
  if (memory->reservedSize != 0 &&
      (span->size > memory->reservedSize ||
       span->offset > memory->reservedSize - span->size))
    return M_DRIVER_STATUS_INVALID_ARG;

  ScopedContext scope(context->primaryCtx, context->device.driver.rawCuda);
  QUICK_RETURN_IF_ERROR(scope.status);
  if (!context->device.canExportDmaBuf())
    return M_DRIVER_STATUS_UNSUPPORTED;
  auto &cuda = context->device.driver.rawCuda;
  const CUdeviceptr address = base + span->offset;
  int fd = -1;
  // NICs need the PCIe mapping on C2C systems; other platforms reject the flag.
  CUresult result = cuda.cuMemGetHandleForAddressRange(
      &fd, address, span->size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
      CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
  if (result != CUDA_SUCCESS)
    result = cuda.cuMemGetHandleForAddressRange(
        &fd, address, span->size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  if (result != CUDA_SUCCESS)
    return cudaErrorStatus(&context->device.driver, result,
                           "cuMemGetHandleForAddressRange");
  *out_fd = fd;
  return M_DRIVER_STATUS_SUCCESS;
}
