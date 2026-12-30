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

#include "HAL/M_driver_memory.h"
#include "Error.h"
#include "Memory.h"
#include "Queue.h"

#include <cstring>

namespace {

// Waits for the context's queue before a host copy or free touches device
// memory. Pinned memory needs no wait.
M_driver_status_t waitForDispatches(M_driver_memory_t memory) {
  if (memory == nullptr || memory->hostPtr != nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  M_driver_queue *queue = memory->ctx->liveQueue();
  return queue == nullptr ? M_DRIVER_STATUS_SUCCESS : queue->waitIdle();
}

} // namespace

M_driver_status_t M_driver_memory_alloc_pinned(M_driver_context_t context,
                                               uint64_t size,
                                               M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size == 0) {
    *memory = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  DriverResult<M_driver_memory_t> result =
      M_driver_memory::allocPinned(context, size);
  if (!result)
    return result.error();
  *memory = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_alloc_sync(M_driver_context_t context,
                                             uint64_t size,
                                             M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size == 0) {
    *memory = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  DriverResult<M_driver_memory_t> result =
      M_driver_memory::allocSync(context, size);
  if (!result)
    return result.error();
  *memory = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_free_pinned(M_driver_context_t context,
                                              M_driver_memory_t memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  return M_driver_memory::destroy(context, memory);
}

M_driver_status_t M_driver_memory_free_sync(M_driver_context_t context,
                                            M_driver_memory_t memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  // `destroy` defers the free until the queue's current submissions finish.
  return M_driver_memory::destroy(context, memory);
}

M_driver_status_t M_driver_memory_wrap(M_driver_context_t context,
                                       uint64_t address, uint64_t size,
                                       bool owning, M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<M_driver_memory_t> result =
      M_driver_memory::wrap(context, address, size, owning);
  if (!result)
    return result.error();
  *memory = *result;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_unwrap(M_driver_context_t context,
                                         M_driver_memory_t memory,
                                         uint64_t *address) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (address == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  M_driver_status_t status = M_driver_memory::unwrap(context, memory);
  if (status != M_DRIVER_STATUS_SUCCESS)
    return status;
  *address = memory->address;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_property(M_driver_memory_t memory,
                                           const char *property_name,
                                           void *value) {
  if (memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  if (std::strcmp(property_name, "address") == 0) {
    // Pinned memory is host memory the device cannot reach.
    if (memory->hostPtr != nullptr)
      return M_DRIVER_STATUS_UNSUPPORTED;
    *static_cast<uint64_t *>(value) = memory->address;
    return M_DRIVER_STATUS_SUCCESS;
  }

  if (std::strcmp(property_name, "host_address") == 0) {
    if (memory->hostPtr == nullptr)
      return M_DRIVER_STATUS_INVALID_ARG;
    *static_cast<uint64_t *>(value) =
        reinterpret_cast<uint64_t>(memory->hostPtr);
    return M_DRIVER_STATUS_SUCCESS;
  }

  // The bytes from a wrapped address to the end of its allocation, which a
  // launch descriptor naming that address may map; the address of the root
  // allocation holding it; and its offset from that root. Every view of one
  // root has the same root, so a launch can map several of them with one
  // descriptor that names the root.
  bool isRemaining = std::strcmp(property_name, "dragonfly.remaining") == 0;
  bool isRoot = std::strcmp(property_name, "dragonfly.root") == 0;
  if (isRemaining || isRoot ||
      std::strcmp(property_name, "dragonfly.root_offset") == 0) {
    if (memory->buf == nullptr)
      return M_DRIVER_STATUS_BAD_MEMORY;
    DriverResult<M_driver_memory::Resolved> resolved =
        M_driver_memory::resolve(memory->ctx, memory->address);
    if (!resolved)
      return resolved.error();
    *static_cast<uint64_t *>(value) = isRemaining ? resolved->length
                                      : isRoot    ? resolved->root
                                                  : resolved->offset;
    return M_DRIVER_STATUS_SUCCESS;
  }

  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t M_driver_memory_copy_from_host(M_driver_memory_t memory,
                                                 uint64_t offset,
                                                 const void *host_data,
                                                 uint64_t size) {
  if (M_driver_status_t status = waitForDispatches(memory);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::copyFromHost(memory, offset, host_data, size);
}

M_driver_status_t M_driver_memory_copy_to_host(M_driver_memory_t memory,
                                               uint64_t offset, void *host_data,
                                               uint64_t size) {
  if (M_driver_status_t status = waitForDispatches(memory);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  return M_driver_memory::copyToHost(memory, offset, host_data, size);
}
