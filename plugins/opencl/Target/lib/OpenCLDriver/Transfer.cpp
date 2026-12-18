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

#include "Transfer.h"

#include "Status.h"

#include <cstring>
#include <memory>
#include <new>

static const UsmApi *usmApi(const TransferQueue &queue) {
  const std::optional<UsmApi> &usm = queue.context->device->supported().usm;
  return usm ? &*usm : nullptr;
}

/// The USM address of `view`'s first byte, after checking that `bytes` bytes
/// from it stay inside the allocation. Writing past a USM allocation corrupts
/// memory silently, so this is checked rather than left to the runtime.
static M_driver_status_t viewAddress(M_driver_memory_view_t view,
                                     uint64_t bytes, void **address) {
  // An empty view may have the null handle of a zero-byte allocation.
  if (bytes == 0) {
    *address = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  const M_driver_memory &memory = *view->memory;
  if (view->offset > memory.size || bytes > memory.size - view->offset)
    return M_DRIVER_STATUS_INVALID_ARG;
  *address = static_cast<char *>(memory.ptr) + view->offset;
  return M_DRIVER_STATUS_SUCCESS;
}

/// On a non-blocking queue the copy reads or writes host memory after this
/// returns, so a host buffer must stay alive until the next synchronize.
static M_driver_status_t memcpyUsm(const TransferQueue &queue, void *dst,
                                   const void *src, uint64_t size) {
  // The runtime rejects a zero-byte copy, which the HAL allows.
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  const UsmApi *usm = usmApi(queue);
  if (usm == nullptr)
    return M_DRIVER_STATUS_UNSUPPORTED;
  return toDriverStatus(usm->clEnqueueMemcpyINTEL(
      queue.queue, queue.blocking ? CL_TRUE : CL_FALSE, dst, src, size, 0,
      nullptr, nullptr));
}

M_driver_status_t copyToDevice(const TransferQueue &queue,
                               M_driver_memory_view_t dst, const void *src) {
  void *dstAddress = nullptr;
  if (M_driver_status_t status = viewAddress(dst, dst->size, &dstAddress))
    return status;
  return memcpyUsm(queue, dstAddress, src, dst->size);
}

M_driver_status_t copyFromDevice(const TransferQueue &queue, void *dst,
                                 M_driver_memory_view_t src) {
  void *srcAddress = nullptr;
  if (M_driver_status_t status = viewAddress(src, src->size, &srcAddress))
    return status;
  return memcpyUsm(queue, dst, srcAddress, src->size);
}

M_driver_status_t copyIntraDevice(const TransferQueue &queue,
                                  M_driver_memory_view_t dst,
                                  M_driver_memory_view_t src) {
  if (src->size < dst->size)
    return M_DRIVER_STATUS_INVALID_ARG;
  void *dstAddress = nullptr;
  void *srcAddress = nullptr;
  if (M_driver_status_t status = viewAddress(dst, dst->size, &dstAddress))
    return status;
  if (M_driver_status_t status = viewAddress(src, dst->size, &srcAddress))
    return status;
  return memcpyUsm(queue, dstAddress, srcAddress, dst->size);
}

M_driver_status_t fill(const TransferQueue &queue, M_driver_memory_view_t dst,
                       uint64_t value, uint64_t valueSize) {
  void *dstAddress = nullptr;
  if (M_driver_status_t status = viewAddress(dst, dst->size, &dstAddress))
    return status;
  uint64_t size = dst->size;
  // The runtime rejects a zero-byte fill, which the HAL allows.
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  const UsmApi *usm = usmApi(queue);
  if (usm == nullptr)
    return M_DRIVER_STATUS_UNSUPPORTED;

  // The low `valueSize` bytes of `value` are its first bytes on the
  // little-endian hosts this plugin supports.
  bool aligned = reinterpret_cast<uintptr_t>(dstAddress) % valueSize == 0 &&
                 size % valueSize == 0;
  if (aligned) {
    if (cl_int err =
            usm->clEnqueueMemFillINTEL(queue.queue, dstAddress, &value,
                                       valueSize, size, 0, nullptr, nullptr))
      return toDriverStatus(err);
    return queue.blocking
               ? toDriverStatus(queue.context->api->clFinish(queue.queue))
               : M_DRIVER_STATUS_SUCCESS;
  }

  // clEnqueueMemFillINTEL needs a destination aligned to the pattern size,
  // but the HAL allows any view offset. The pattern is built in host memory
  // and copied instead. The copy blocks even for a queue fill, so the staging
  // buffer outlives it; the queue is in order, so later commands still see
  // the filled bytes.
  // TODO(opencl): the staging buffer is as large as the fill, so an
  // unaligned fill briefly needs twice its size in memory. Stage in fixed
  // chunks once a fill of a large unaligned view runs out of host memory.
  std::unique_ptr<uint8_t[]> staging(new (std::nothrow) uint8_t[size]);
  if (staging == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  for (uint64_t i = 0; i < size; i += valueSize)
    std::memcpy(&staging[i], &value, valueSize);
  return toDriverStatus(usm->clEnqueueMemcpyINTEL(queue.queue, CL_TRUE,
                                                  dstAddress, staging.get(),
                                                  size, 0, nullptr, nullptr));
}
