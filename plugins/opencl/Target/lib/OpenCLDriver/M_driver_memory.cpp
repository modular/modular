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
// Memory entry points, mirroring `HAL/M_driver_memory.h`. Every handle is an
// Intel USM pointer; see `Usm.h` for why it is never a `cl_mem`.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_memory.h"

#include "Context.h"
#include "Status.h"

#include <cstring>
#include <new>

static std::atomic<uint64_t> &liveBytes(M_driver_context_t context) {
  return *context->device->supported().liveBytes;
}

static M_driver_status_t allocate(M_driver_context_t context, uint64_t size,
                                  MemoryKind kind, M_driver_memory_t *memory) {
  const SupportedDevice &supported = context->device->supported();
  if (!supported.usm)
    return M_DRIVER_STATUS_UNSUPPORTED;
  // Zero bytes has nothing to allocate, and every free accepts the null
  // handle.
  if (size == 0) {
    *memory = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }

  auto *created = new (std::nothrow)
      M_driver_memory{context, nullptr, size, kind, /*owning=*/true};
  if (created == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;

  const UsmApi &usm = *supported.usm;
  cl_int err = CL_SUCCESS;
  // CL_DEVICE_HOST_MEM_CAPABILITIES_INTEL is not checked: on a device without
  // host USM, clHostMemAllocINTEL fails and that error is reported as is.
  created->ptr =
      kind == MemoryKind::Host
          ? usm.clHostMemAllocINTEL(context->context, nullptr, size, 0, &err)
          : usm.clDeviceMemAllocINTEL(context->context, supported.device,
                                      nullptr, size, 0, &err);
  if (err != CL_SUCCESS || created->ptr == nullptr) {
    delete created;
    // A size above CL_DEVICE_MAX_MEM_ALLOC_SIZE is an allocation the device
    // cannot satisfy, which the HAL reports as out of memory.
    if (err == CL_SUCCESS || err == CL_INVALID_BUFFER_SIZE)
      return M_DRIVER_STATUS_OUT_OF_MEMORY;
    return toDriverStatus(err);
  }

  if (created->countsDeviceBytes())
    liveBytes(context).fetch_add(size, std::memory_order_relaxed);
  *memory = created;
  return M_DRIVER_STATUS_SUCCESS;
}

/// Frees through the handle's own context, so a handle freed from another
/// HAL context or a queue still reaches the `cl_context` that owns the
/// pointer. A failed free leaves the handle and its byte count in place so
/// the caller can retry. The HAL destroys contexts after their memory; a free
/// after its context is destroyed is a use-after-free.
static M_driver_status_t release(M_driver_memory_t memory) {
  if (memory == nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  if (memory->owning) {
    M_driver_context_t context = memory->context;
    const std::optional<UsmApi> &usm = context->device->supported().usm;
    if (!usm)
      return M_DRIVER_STATUS_UNSUPPORTED;
    // The blocking free waits for every enqueued command that may still use
    // the pointer, which makes M_driver_memory_free_async safe as well.
    if (cl_int err = usm->clMemBlockingFreeINTEL(context->context, memory->ptr))
      return toDriverStatus(err);
    if (memory->countsDeviceBytes())
      liveBytes(context).fetch_sub(memory->size, std::memory_order_relaxed);
  }
  delete memory;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_alloc_pinned(M_driver_context_t context,
                                               uint64_t size,
                                               M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return allocate(context, size, MemoryKind::Host, memory);
}

M_driver_status_t M_driver_memory_free_pinned(M_driver_context_t context,
                                              M_driver_memory_t memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return release(memory);
}

M_driver_status_t M_driver_memory_alloc_sync(M_driver_context_t context,
                                             uint64_t size,
                                             M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return allocate(context, size, MemoryKind::Device, memory);
}

M_driver_status_t M_driver_memory_free_sync(M_driver_context_t context,
                                            M_driver_memory_t memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return release(memory);
}

M_driver_status_t M_driver_memory_wrap(M_driver_context_t context,
                                       uint64_t address, uint64_t size,
                                       bool owning, M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr || address == 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  // Without USM there is no address space for `address` to belong to.
  if (!context->device->supported().usm)
    return M_DRIVER_STATUS_UNSUPPORTED;

  // The address stays the base even when it is interior to an allocation, so
  // a view of a sub-buffer starts where the caller said.
  auto *created = new (std::nothrow)
      M_driver_memory{context, reinterpret_cast<void *>(address), size,
                      MemoryKind::Wrapped, owning};
  if (created == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  if (created->countsDeviceBytes())
    liveBytes(context).fetch_add(size, std::memory_order_relaxed);
  *memory = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory_unwrap(M_driver_context_t context,
                                         M_driver_memory_t memory,
                                         uint64_t *address) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (address == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  // The bytes leave this plugin's count with the ownership; an owning wrap
  // that adopts the address again counts them again.
  if (memory->countsDeviceBytes())
    liveBytes(memory->context)
        .fetch_sub(memory->size, std::memory_order_relaxed);
  memory->owning = false;
  *address = reinterpret_cast<uint64_t>(memory->ptr);
  return M_DRIVER_STATUS_SUCCESS;
}

// USM has no stream-ordered allocator, so the allocation happens now. That is
// still a valid async allocation: the memory is ready before any command the
// queue runs later.
M_driver_status_t M_driver_memory_alloc_async(M_driver_queue_t queue,
                                              uint64_t size,
                                              M_driver_memory_t *memory) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return allocate(queue->context, size, MemoryKind::Device, memory);
}

M_driver_status_t M_driver_memory_free_async(M_driver_queue_t queue,
                                             M_driver_memory_t memory) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return release(memory);
}

M_driver_status_t M_driver_memory_property(M_driver_memory_t memory,
                                           const char *property_name,
                                           void *value) {
  if (memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  if (std::strcmp(property_name, M_DRIVER_MEMORY_PROPERTY_ADDRESS) == 0) {
    *static_cast<void **>(value) = memory->ptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  // Device USM may not be host-dereferenceable, so only host USM has one.
  // The header documents UNKNOWN_PROPERTY_NAME as the only property error.
  if (std::strcmp(property_name, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS) == 0 &&
      memory->kind == MemoryKind::Host) {
    *static_cast<void **>(value) = memory->ptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}
