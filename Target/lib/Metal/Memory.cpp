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

#include "Memory.h"
#include "Context.h"
#include "HAL/M_driver_host_register.h"
#include "HAL/M_driver_memory.h"
#include "Queue.h"
#include "Target/lib/Support/Validate.h"

using M::Target::checkArgs;

M_driver_status_t M_driver_memory::getProperty(llvm::StringRef name,
                                               void *value) {
  if (name == M_DRIVER_MEMORY_PROPERTY_ADDRESS) {
    // Add `offset` so a sub-range handle reports its own address, not the base
    // of the containing buffer.
    *static_cast<uint64_t *>(value) = mBuffer->gpuAddress() + offset;
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (name == M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS) {
    if (mBuffer->storageMode() == MTL::StorageModePrivate)
      return M_DRIVER_STATUS_INVALID_ARG;
    *static_cast<void **>(value) = hostAddress();
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (name == M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE) {
    *static_cast<bool *>(value) =
        mBuffer->storageMode() != MTL::StorageModePrivate;
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t M_driver_memory_alloc_pinned(M_driver_context_t context,
                                               uint64_t size,
                                               M_driver_memory_t *memory) {
  if (M_driver_status_t status = checkArgs(context, memory))
    return status;
  if (size == 0) {
    *memory = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  auto result = context->alloc(size);
  if (!result)
    return result.error();
  *memory = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_alloc_sync(M_driver_context_t context,
                                             uint64_t size,
                                             M_driver_memory_t *memory) {
  if (M_driver_status_t status = checkArgs(context, memory))
    return status;
  if (size == 0) {
    *memory = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  auto result = context->alloc(size);
  if (!result)
    return result.error();
  *memory = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_free_pinned(M_driver_context_t context,
                                              M_driver_memory_t memory) {
  if (M_driver_status_t status = checkArgs(context))
    return status;
  if (!memory)
    return M_DRIVER_STATUS_SUCCESS;
  return context->free(memory);
}

M_driver_status_t M_driver_memory_free_sync(M_driver_context_t context,
                                            M_driver_memory_t memory) {
  if (M_driver_status_t status = checkArgs(context))
    return status;
  if (!memory)
    return M_DRIVER_STATUS_SUCCESS;
  return context->free(memory);
}

M_driver_status_t M_driver_memory_wrap(M_driver_context_t context,
                                       uint64_t address, uint64_t size,
                                       bool owning, M_driver_memory_t *memory) {
  if (M_driver_status_t status = checkArgs(context, memory))
    return status;
  if (!address)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto result = context->memoryWrap(address, size, owning);
  if (!result)
    return result.error();
  *memory = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_unwrap(M_driver_context_t context,
                                         M_driver_memory_t memory,
                                         uint64_t *address) {
  if (M_driver_status_t status = checkArgs(context, memory, address))
    return status;
  *address = memory->mBuffer->gpuAddress() + memory->offset;
  return context->memoryUnwrap(memory);
}

M_driver_status_t M_driver_memory_host_register_flags(M_driver_device_t device,
                                                      uint32_t *out_mask) {
  if (M_driver_status_t status = checkArgs(device, out_mask))
    return status;
  // Metal can only alias host pages, not map a peer device's I/O memory.
  *out_mask = M_DRIVER_HOST_REGISTER_FLAG_NONE;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_host_register(M_driver_context_t context,
                                                void *host_pointer,
                                                uint64_t size, uint32_t flags,
                                                M_driver_memory_t *memory) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!memory)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (flags != M_DRIVER_HOST_REGISTER_FLAG_NONE)
    return M_DRIVER_STATUS_UNSUPPORTED;
  auto result = context->hostRegister(host_pointer, size);
  if (!result)
    return result.error();
  *memory = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_host_unregister(M_driver_context_t context,
                                                  M_driver_memory_t memory) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return context->hostUnregister(memory);
}

// A shared-storage buffer is usable as soon as newBuffer returns, so the
// allocation needs no queue ordering; only the free waits for prior work.
M_driver_status_t M_driver_memory_alloc_async(M_driver_queue_t queue,
                                              uint64_t size,
                                              M_driver_memory_t *memory) {
  if (M_driver_status_t status = checkArgs(queue, memory))
    return status;
  return M_driver_memory_alloc_sync(queue->context, size, memory);
}

M_driver_status_t M_driver_memory_free_async(M_driver_queue_t queue,
                                             M_driver_memory_t memory) {
  if (M_driver_status_t status = checkArgs(queue))
    return status;
  if (!memory)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->freeAsync(memory);
}

M_driver_status_t M_driver_memory_property(M_driver_memory_t memory,
                                           const char *property_name,
                                           void *value) {
  if (M_driver_status_t status = checkArgs(memory, property_name, value))
    return status;
  return memory->getProperty(property_name, value);
}
