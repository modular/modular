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
// Granule properties and the peer list match the legacy driver's AllocatorVmm.
//
//===----------------------------------------------------------------------===//

#include "Context.h"
#include "Device.h"
#include "Driver.h"
#include "Error.h"
#include "HAL/M_driver_api.h"
#include "Memory.h"

#include <new>

using M::Target::CUDA::cudaErrorStatus;

struct M_driver_physical {
  CUmemGenericAllocationHandle handle;
  uint64_t size;
};

const M_driver_device::Vmm &M_driver_device::vmm() {
  std::call_once(vmmOnce_, [this] {
    auto &cuda = driver.rawCuda;
    CUmemAllocationProp &prop = vmm_.prop;
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = deviceId;
    // GPUDirect RDMA NICs need this flag.
    int rdmaWithVmm = 0;
    if (cuda.cuDeviceGetAttribute(
            &rdmaWithVmm,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
            deviceId) == CUDA_SUCCESS &&
        rdmaWithVmm)
      prop.allocFlags.gpuDirectRDMACapable = 1;
    // Lets same-node transports such as UCX cuda_ipc import granules.
    int posixFd = 0;
    if (cuda.cuDeviceGetAttribute(
            &posixFd,
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
            deviceId) == CUDA_SUCCESS &&
        posixFd)
      prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

    // Failure means no VMM support, as in the legacy driver.
    size_t granularity = 0;
    if (cuda.cuMemGetAllocationGranularity(&granularity, &prop,
                                           CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
        CUDA_SUCCESS)
      return;
    vmm_.granularity = granularity;

    auto grant = [&](CUdevice dev) {
      CUmemAccessDesc desc = {};
      desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      desc.location.id = dev;
      desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      vmm_.access.push_back(desc);
    };
    grant(deviceId);
    // A failed peer query drops that peer, not the device.
    int count = 0;
    if (cuda.cuDeviceGetCount(&count) == CUDA_SUCCESS) {
      for (int ordinal = 0; ordinal < count; ++ordinal) {
        CUdevice peerId{};
        if (cuda.cuDeviceGet(&peerId, ordinal) != CUDA_SUCCESS ||
            peerId == deviceId)
          continue;
        bool canAccess = false;
        const char *failedCall = nullptr;
        if (peerAccess(cuda, peerId, deviceId, &canAccess, &failedCall) ==
                CUDA_SUCCESS &&
            canAccess)
          grant(peerId);
      }
    }
  });
  return vmm_;
}

namespace {

struct VmmCall {
  ScopedContext scope;
  const M_driver_device::Vmm *vmm = nullptr;
  M_driver_status_t status;

  explicit VmmCall(M_driver_context_t context)
      : scope(context->primaryCtx, context->device.driver.rawCuda) {
    status = scope.status;
    if (status != M_DRIVER_STATUS_SUCCESS)
      return;
    vmm = &context->device.vmm();
    status = vmm->granularity != 0 ? M_DRIVER_STATUS_SUCCESS
                                   : M_DRIVER_STATUS_UNSUPPORTED;
  }

  bool aligned(uint64_t value) const { return value % vmm->granularity == 0; }

  // Subtracts because offset + size can overflow.
  bool validSpan(M_driver_memory_t range, uint64_t offset,
                 uint64_t size) const {
    return range != nullptr && range->reservedSize != 0 && size != 0 &&
           aligned(offset) && aligned(size) && size <= range->reservedSize &&
           offset <= range->reservedSize - size;
  }
};

CUdeviceptr spanAddress(M_driver_memory_t range, uint64_t offset) {
  return reinterpret_cast<CUdeviceptr>(range->ptr) + offset;
}

// INVALID_ARG is for rules this plugin checks; CUDA's errors keep its message.
M_driver_status_t vmmStatus(M_driver_context_t context, CUresult result,
                            const char *call) {
  if (result == CUDA_SUCCESS)
    return M_DRIVER_STATUS_SUCCESS;
  if (result == CUDA_ERROR_OUT_OF_MEMORY)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  return cudaErrorStatus(&context->device.driver, result, call);
}

} // namespace

M_driver_status_t M_driver_memory_vmm_granularity(M_driver_context_t context,
                                                  uint64_t *granularity) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (granularity == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  VmmCall call(context);
  if (call.status != M_DRIVER_STATUS_SUCCESS)
    return call.status;
  *granularity = call.vmm->granularity;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_reserve(M_driver_context_t context,
                                          uint64_t size,
                                          M_driver_memory_t *range) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (range == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  VmmCall call(context);
  if (call.status != M_DRIVER_STATUS_SUCCESS)
    return call.status;
  if (size == 0 || !call.aligned(size))
    return M_DRIVER_STATUS_INVALID_ARG;
  auto &cuda = context->device.driver.rawCuda;
  CUdeviceptr va = 0;
  if (CUresult r = cuda.cuMemAddressReserve(&va, size, 0, 0, 0);
      r != CUDA_SUCCESS)
    return vmmStatus(context, r, "cuMemAddressReserve");
  M_driver_memory_t memory =
      new (std::nothrow) M_driver_memory{reinterpret_cast<void *>(va)};
  if (memory == nullptr) {
    cuda.cuMemAddressFree(va, size);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  memory->reservedSize = size;
  *range = memory;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_memory_physical_create(M_driver_context_t context, uint64_t size,
                                M_driver_physical_t *physical) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (physical == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  VmmCall call(context);
  if (call.status != M_DRIVER_STATUS_SUCCESS)
    return call.status;
  if (size == 0 || !call.aligned(size))
    return M_DRIVER_STATUS_INVALID_ARG;
  auto &cuda = context->device.driver.rawCuda;
  CUmemGenericAllocationHandle handle = 0;
  if (CUresult r = cuda.cuMemCreate(&handle, size, &call.vmm->prop, 0);
      r != CUDA_SUCCESS)
    return vmmStatus(context, r, "cuMemCreate");
  M_driver_physical_t result =
      new (std::nothrow) M_driver_physical{handle, size};
  if (result == nullptr) {
    cuda.cuMemRelease(handle);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  *physical = result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_memory_physical_release(M_driver_context_t context,
                                 M_driver_physical_t physical) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (physical == nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  VmmCall call(context);
  if (call.status != M_DRIVER_STATUS_SUCCESS)
    return call.status;
  CUmemGenericAllocationHandle handle = physical->handle;
  delete physical;
  return vmmStatus(context, context->device.driver.rawCuda.cuMemRelease(handle),
                   "cuMemRelease");
}

M_driver_status_t M_driver_memory_map(M_driver_context_t context,
                                      M_driver_memory_t range, uint64_t offset,
                                      uint64_t size,
                                      M_driver_physical_t physical) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  VmmCall call(context);
  if (call.status != M_DRIVER_STATUS_SUCCESS)
    return call.status;
  if (physical == nullptr || !call.validSpan(range, offset, size) ||
      size > physical->size)
    return M_DRIVER_STATUS_INVALID_ARG;
  return vmmStatus(
      context,
      context->device.driver.rawCuda.cuMemMap(spanAddress(range, offset), size,
                                              0, physical->handle, 0),
      "cuMemMap");
}

M_driver_status_t M_driver_memory_unmap(M_driver_context_t context,
                                        M_driver_memory_t range,
                                        uint64_t offset, uint64_t size) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  VmmCall call(context);
  if (call.status != M_DRIVER_STATUS_SUCCESS)
    return call.status;
  if (!call.validSpan(range, offset, size))
    return M_DRIVER_STATUS_INVALID_ARG;
  return vmmStatus(context,
                   context->device.driver.rawCuda.cuMemUnmap(
                       spanAddress(range, offset), size),
                   "cuMemUnmap");
}

M_driver_status_t M_driver_memory_set_access(M_driver_context_t context,
                                             M_driver_memory_t range,
                                             uint64_t offset, uint64_t size) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  VmmCall call(context);
  if (call.status != M_DRIVER_STATUS_SUCCESS)
    return call.status;
  if (!call.validSpan(range, offset, size))
    return M_DRIVER_STATUS_INVALID_ARG;
  const std::vector<CUmemAccessDesc> &access = call.vmm->access;
  return vmmStatus(
      context,
      context->device.driver.rawCuda.cuMemSetAccess(
          spanAddress(range, offset), size, access.data(), access.size()),
      "cuMemSetAccess");
}
