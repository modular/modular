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
// Memory entry points, mirroring `HAL/M_driver_memory.h`. All are stubs; see
// `M_driver_context.cpp`.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_memory.h"

M_driver_status_t M_driver_memory_alloc_pinned(M_driver_context_t context,
                                               [[maybe_unused]] uint64_t size,
                                               M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

// Freeing a null handle is a successful no-op once this is implemented; the
// shared conformance suite checks it.
M_driver_status_t
M_driver_memory_free_pinned(M_driver_context_t context,
                            [[maybe_unused]] M_driver_memory_t memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_driver_status_t M_driver_memory_alloc_sync(M_driver_context_t context,
                                             [[maybe_unused]] uint64_t size,
                                             M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_driver_status_t
M_driver_memory_free_sync(M_driver_context_t context,
                          [[maybe_unused]] M_driver_memory_t memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_driver_status_t M_driver_memory_wrap(M_driver_context_t context,
                                       uint64_t address,
                                       [[maybe_unused]] uint64_t size,
                                       [[maybe_unused]] bool owning,
                                       M_driver_memory_t *memory) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (memory == nullptr || address == 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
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
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

// The optional `memory_async` group of `HAL/M_driver_hal_symbols.inc`. A
// backend with no queue-ordered allocator deletes both, and the HAL reports
// the group as absent.
M_driver_status_t M_driver_memory_alloc_async(M_driver_queue_t queue,
                                              [[maybe_unused]] uint64_t size,
                                              M_driver_memory_t *memory) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (memory == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_driver_status_t
M_driver_memory_free_async(M_driver_queue_t queue,
                           [[maybe_unused]] M_driver_memory_t memory) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_driver_status_t M_driver_memory_property(M_driver_memory_t memory,
                                           const char *property_name,
                                           void *value) {
  if (memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (property_name == nullptr || value == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}
