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
#include "Common.h"
#include "Device.h"
#include "Driver.h"
#include "HAL/M_driver_context.h"
#include "Memory.h"
#include "Queue.h"
#include "Target/lib/Support/HostMemory.h"
#include "llvm/ADT/STLExtras.h"

#include "Target/lib/Support/Validate.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

// Returns +1. A raw pointer, since destroying a null `NS::SharedPtr` sends
// `release` to a null `this`, which clang compiled to a trap here.
static DriverResult<MTL::ResidencySet *>
newResidencySet(M_driver_device_t device) {
  if (__builtin_available(macOS 15.0, *)) {
    auto autoreleasePool =
        NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
    NS::Error *error = nullptr;
    if (MTL::ResidencySet *residencySet =
            device->mDevice->newResidencySet(desc.get(), &error))
      return residencySet;
    // `error` is autoreleased, so read it before the pool drains.
    std::string reason =
        error && error->localizedDescription()
            ? error->localizedDescription()->cString(NS::UTF8StringEncoding)
            : "unknown error";
    return tl::unexpected(device->driver->status.create(
        "Failed to create a Metal residency set: " + reason));
  }
  return tl::unexpected(device->driver->status.create(
      "The Metal plugin needs macOS 15 or later"));
}

M_driver_context::M_driver_context(M_driver_device_t device,
                                   MTL::ResidencySet *residencySet)
    : device(device), residencySet(NS::TransferPtr(residencySet)),
      printEnabled(devicePrintEnabledByDefault()) {}

using M::Target::checkArgs;
using M::Target::checkFill;

// Blocks until the work completes, even work that waits on a flag nothing
// will signal: kernels reach buffers by GPU address, so the buffers must
// outlive the work.
M_driver_context::~M_driver_context() {
  for (PendingWork &pending : inFlightWork())
    pending.work->waitUntilCompleted();
  for (auto &[_, waits] : retireLists)
    for (RetireWait &wait : waits)
      wait.work->waitUntilCompleted();
}

DriverResult<M_driver_context_t>
M_driver_context::create(M_driver_device_t device) {
  DriverResult<MTL::ResidencySet *> created = newResidencySet(device);
  if (!created)
    return tl::unexpected(created.error());
  MTL::ResidencySet *residencySet = *created;
  M_driver_context_t context =
      new (std::nothrow) M_driver_context(device, residencySet);
  if (!context) {
    residencySet->release();
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  }
  return context;
}

void M_driver_context::destroy(M_driver_context_t context) { delete context; }

void M_driver_context::commitResidencyLocked() {
  if (!residencyDirty)
    return;
  residencySet->commit();
  residencyDirty = false;
  uncommittedRemovedBytes = 0;
}

void M_driver_context::indexLocked(MTL::Buffer *buffer) {
  gpuAllocations[buffer->gpuAddress()] = buffer;
  residencySet->addAllocation(buffer);
  residencyDirty = true;
}

void M_driver_context::unindexLocked(MTL::Buffer *buffer) {
  gpuAllocations.erase(buffer->gpuAddress());
}

void M_driver_context::makeNonResidentLocked(MTL::Buffer *buffer) {
  residencySet->removeAllocation(buffer);
  residencyDirty = true;
  uncommittedRemovedBytes += buffer->length();
  if (uncommittedRemovedBytes >= kMaxUncommittedRemovedBytes)
    commitResidencyLocked();
}

static bool completed(MTL::CommandBuffer *commandBuffer) {
  return commandBuffer->status() >= MTL::CommandBufferStatusCompleted;
}

void M_driver_context::reapRetiredLocked() {
  for (auto list = retireLists.begin(); list != retireLists.end();) {
    std::deque<RetireWait> &waits = list->second;
    while (!waits.empty() && completed(waits.front().work.get())) {
      std::list<RetiredBuffer>::iterator entry = waits.front().entry;
      waits.pop_front();
      if (--entry->waitingOn != 0)
        continue;
      makeNonResidentLocked(entry->buffer.get());
      retired.erase(entry);
    }
    list = waits.empty() ? retireLists.erase(list) : std::next(list);
  }
}

void M_driver_context::trackBuffer(void *ptr,
                                   NS::SharedPtr<MTL::Buffer> buffer) {
  std::lock_guard<std::mutex> lock(mutex);
  auto [it, inserted] =
      allocations.try_emplace(reinterpret_cast<uint64_t>(ptr), buffer);
  if (!inserted) {
    unindexLocked(it->second.get());
    makeNonResidentLocked(it->second.get());
    it->second = buffer;
  }
  indexLocked(buffer.get());
}

bool M_driver_context::untrackBuffer(void *ptr) {
  std::lock_guard<std::mutex> lock(mutex);
  auto it = allocations.find(reinterpret_cast<uint64_t>(ptr));
  if (it == allocations.end())
    return false;
  unindexLocked(it->second.get());
  makeNonResidentLocked(it->second.get());
  // A registered range goes back to its owner on return, so the set must
  // drop it now.
  commitResidencyLocked();
  allocations.erase(it);
  return true;
}

bool M_driver_context::retireBuffer(void *ptr,
                                    std::vector<PendingWork> pending) {
  std::lock_guard<std::mutex> lock(mutex);
  auto it = allocations.find(reinterpret_cast<uint64_t>(ptr));
  if (it == allocations.end())
    return false;
  unindexLocked(it->second.get());
  if (pending.empty()) {
    makeNonResidentLocked(it->second.get());
  } else {
    auto entry = retired.insert(
        retired.end(),
        RetiredBuffer{it->second, static_cast<unsigned>(pending.size())});
    for (PendingWork &work : pending)
      retireLists[work.list].push_back({work.work, entry});
  }
  allocations.erase(it);
  reapRetiredLocked();
  return true;
}

std::vector<M_driver_context::PendingWork> M_driver_context::inFlightWork() {
  std::vector<PendingWork> pending;
  std::lock_guard<std::mutex> lock(queuesMutex);
  for (M_driver_queue_t queue : queues) {
    std::lock_guard<std::mutex> queueLock(queue->mMutex);
    if (queue->mLastCommitted && !completed(queue->mLastCommitted.get()))
      pending.push_back({queue->mRetireList, queue->mLastCommitted});
  }
  llvm::erase_if(destroyedQueueWork,
                 [](auto &work) { return completed(work.work.get()); });
  pending.insert(pending.end(), destroyedQueueWork.begin(),
                 destroyedQueueWork.end());
  return pending;
}

void M_driver_context::reapRetired() {
  std::lock_guard<std::mutex> lock(mutex);
  reapRetiredLocked();
  commitResidencyLocked();
}

void M_driver_context::reapRetiredUncommitted() {
  std::lock_guard<std::mutex> lock(mutex);
  reapRetiredLocked();
}

void M_driver_context::returnFreedMemory() {
  std::lock_guard<std::mutex> lock(mutex);
  reapRetiredLocked();
  if (uncommittedRemovedBytes > 0)
    commitResidencyLocked();
}

void M_driver_context::registerQueue(M_driver_queue_t queue) {
  std::lock_guard<std::mutex> lock(queuesMutex);
  queue->mRetireList = nextRetireList++;
  queues.push_back(queue);
}

void M_driver_context::unregisterQueue(M_driver_queue_t queue) {
  std::lock_guard<std::mutex> lock(queuesMutex);
  queues.erase(std::remove(queues.begin(), queues.end(), queue), queues.end());
  std::lock_guard<std::mutex> queueLock(queue->mMutex);
  if (queue->mLastCommitted && !completed(queue->mLastCommitted.get()))
    destroyedQueueWork.push_back({queue->mRetireList, queue->mLastCommitted});
}

// GPU and host ranges are disjoint, so at most one map holds the address.
M_driver_context::BufferWithOffset
M_driver_context::findByAddress(uint64_t address) {
  if (auto found = getBufferWithOffset(reinterpret_cast<const void *>(address));
      found.isValid())
    return found;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = gpuAllocations.upper_bound(address);
  if (it == gpuAllocations.begin())
    return {nullptr, 0};
  --it;
  if (address - it->first < it->second->length())
    return {it->second, static_cast<size_t>(address - it->first)};
  return {nullptr, 0};
}

bool M_driver_context::trackRegisteredBuffer(
    void *ptr, NS::SharedPtr<MTL::Buffer> buffer) {
  std::lock_guard<std::mutex> lock(mutex);
  const uint64_t begin = reinterpret_cast<uint64_t>(ptr);
  const uint64_t end = begin + buffer->length();
  auto next = allocations.lower_bound(begin);
  if (next != allocations.end() && next->first < end)
    return false;
  if (next != allocations.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second->length() > begin)
      return false;
  }
  allocations[begin] = buffer;
  indexLocked(buffer.get());
  return true;
}

void M_driver_context::attachResidency(MTL::CommandQueue *queue) {
  std::lock_guard<std::mutex> lock(mutex);
  queue->addResidencySet(residencySet.get());
}

DriverResult<M_driver_memory_t> M_driver_context::alloc(uint64_t size) {
  auto autoreleasePool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  // Reject allocations above the device's per-buffer size limit with a
  // descriptive error. Otherwise newBuffer() returns null and the caller sees
  // only an opaque out-of-memory result with no hint that the request simply
  // exceeded maxBufferLength.
  size_t maxBufferLength = device->mDevice->maxBufferLength();
  if (size > maxBufferLength)
    return tl::unexpected(device->driver->status.create(
        "Failed to allocate MTL Buffer of a size " + std::to_string(size) +
        " bytes which is larger than allowed " +
        std::to_string(maxBufferLength) + " bytes"));

  // Freed buffers whose work has completed go first. Their removals commit at
  // `kMaxUncommittedRemovedBytes`, which bounds how far a free followed by an
  // alloc peaks above the larger of the two.
  reapRetiredUncommitted();
  MTL::ResourceOptions options =
      MTL::ResourceStorageModeShared | MTL::ResourceCPUCacheModeWriteCombined;
  NS::SharedPtr<MTL::Buffer> buffer =
      NS::TransferPtr(device->mDevice->newBuffer(size, options));
  if (!buffer)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);

  void *contents = buffer->contents();
  if (!contents)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  M_driver_memory_t memory = new (std::nothrow) M_driver_memory{buffer.get()};
  if (!memory)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);

  trackBuffer(contents, buffer);
  return memory;
}

M_driver_status_t M_driver_context::free(M_driver_memory_t memory) {
  // Its tracked no-copy buffer would outlive the handle and alias reused pages.
  if (memory->registeredHost != nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  auto autoreleasePool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  // Misses for a buffer allocated on another context.
  if (memory->owning &&
      !retireBuffer(memory->mBuffer->contents(), inFlightWork()))
    return M_DRIVER_STATUS_BAD_MEMORY;
  delete memory;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context::copyToDeviceSync(M_driver_memory_t dst,
                                                     uint64_t dstOffset,
                                                     const void *src,
                                                     uint64_t size) {
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!dst->containsRange(dstOffset, size))
    return device->driver->status.create(
        "Copy size exceeds Metal destination buffer length");
  memcpy(dst->hostAddress() + dstOffset, src, size);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context::copyFromDeviceSync(void *dst,
                                                       M_driver_memory_t src,
                                                       uint64_t srcOffset,
                                                       uint64_t size) {
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!src->containsRange(srcOffset, size))
    return device->driver->status.create(
        "Copy size exceeds Metal source buffer length");
  memcpy(dst, src->hostAddress() + srcOffset, size);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context::copyIntraDeviceSync(M_driver_memory_t dst,
                                                        uint64_t dstOffset,
                                                        M_driver_memory_t src,
                                                        uint64_t srcOffset,
                                                        uint64_t size) {
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!dst->containsRange(dstOffset, size))
    return device->driver->status.create(
        "Copy size exceeds Metal destination buffer length");
  if (!src->containsRange(srcOffset, size))
    return device->driver->status.create(
        "Copy size exceeds Metal source buffer length");
  memcpy(dst->hostAddress() + dstOffset, src->hostAddress() + srcOffset, size);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context::setMemorySync(M_driver_memory_t dst,
                                                  uint64_t dstOffset,
                                                  uint64_t size,
                                                  uint8_t value) {
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!dst->containsRange(dstOffset, size))
    return device->driver->status.create(
        "Set size exceeds Metal buffer length");
  memset(dst->hostAddress() + dstOffset, value, size);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_context::fillSync(M_driver_memory_t dst,
                                             uint64_t dstOffset, uint64_t size,
                                             uint64_t value,
                                             uint64_t valueSize) {
  if (valueSize != 1 && valueSize != 2 && valueSize != 4 && valueSize != 8)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size % valueSize != 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (valueSize == 1)
    return setMemorySync(dst, dstOffset, size, static_cast<uint8_t>(value));
  if (!dst->containsRange(dstOffset, size))
    return device->driver->status.create(
        "Fill size exceeds Metal buffer length");

  // `dst->hostAddress() + dstOffset` is not guaranteed to be aligned to
  // `valueSize` -- the fill contract only constrains `size`, not `offset`.
  // Store via memcpy rather than casting to uintN_t* and dereferencing, which
  // would be undefined behavior on a misaligned pointer (and trips
  // -fsanitize=alignment).
  char *bytes = dst->hostAddress() + dstOffset;
  switch (valueSize) {
  case 2: {
    uint16_t v16 = static_cast<uint16_t>(value);
    for (size_t i = 0; i < size; i += sizeof(v16))
      memcpy(bytes + i, &v16, sizeof(v16));
    break;
  }
  case 4: {
    uint32_t v32 = static_cast<uint32_t>(value);
    for (size_t i = 0; i < size; i += sizeof(v32))
      memcpy(bytes + i, &v32, sizeof(v32));
    break;
  }
  case 8: {
    for (size_t i = 0; i < size; i += sizeof(value))
      memcpy(bytes + i, &value, sizeof(value));
    break;
  }
  }
  return M_DRIVER_STATUS_SUCCESS;
}

DriverResult<M_driver_memory_t>
M_driver_context::memoryWrap(uint64_t address, uint64_t size, bool owning) {
  auto autoreleasePool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  // The HAL also wraps pinned host pointers as copy endpoints.
  auto found = findByAddress(address);
  if (!found.isValid())
    return tl::unexpected(device->driver->status.create(
        "MTL::Buffer for address 0x" + Twine::utohexstr(address) +
        " not found"));

  M_driver_memory_t memory =
      new (std::nothrow) M_driver_memory{found.buffer, owning, found.offset};
  if (!memory)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  return memory;
}

M_driver_status_t M_driver_context::memoryUnwrap(M_driver_memory_t memory) {
  memory->owning = false;
  return M_DRIVER_STATUS_SUCCESS;
}

DriverResult<M_driver_memory_t> M_driver_context::hostRegister(void *hostPtr,
                                                               uint64_t size) {
  if (hostPtr == nullptr || size == 0)
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);
  // Rounding out to whole pages would alias memory outside the caller's range.
  const uint64_t pageSize = static_cast<uint64_t>(getpagesize());
  if (reinterpret_cast<uintptr_t>(hostPtr) % pageSize != 0)
    return tl::unexpected(device->driver->status.create(
        "host pointer is not page-aligned (page size " +
        std::to_string(pageSize) + ")"));
  if (size % pageSize != 0)
    return tl::unexpected(device->driver->status.create(
        "size " + std::to_string(size) +
        " is not a multiple of the page size " + std::to_string(pageSize)));
  size_t maxBufferLength = device->mDevice->maxBufferLength();
  if (size > maxBufferLength)
    return tl::unexpected(device->driver->status.create(
        "host range of " + std::to_string(size) +
        " bytes exceeds the maximum buffer length of " +
        std::to_string(maxBufferLength) + " bytes"));

  auto autoreleasePool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  // Default-cached, not write-combined: the CPU reads these pages.
  MTL::ResourceOptions options =
      MTL::ResourceStorageModeShared | MTL::ResourceCPUCacheModeDefaultCache;
  NS::SharedPtr<MTL::Buffer> buffer =
      NS::TransferPtr(device->mDevice->newBuffer(hostPtr, size, options,
                                                 /*deallocator=*/nullptr));
  if (!buffer)
    return tl::unexpected(device->driver->status.create(
        "Failed to wrap host memory in a Metal buffer"));

  M_driver_memory_t memory =
      new (std::nothrow) M_driver_memory{buffer.get(), /*owning=*/false};
  if (!memory)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  memory->registeredHost = hostPtr;
  // Overwriting an entry would release a buffer that handles still use.
  if (!trackRegisteredBuffer(hostPtr, buffer)) {
    delete memory;
    return tl::unexpected(device->driver->status.create(
        "host range overlaps memory that is already registered or allocated"));
  }
  return memory;
}

M_driver_status_t M_driver_context::hostUnregister(M_driver_memory_t memory) {
  if (memory == nullptr || memory->registeredHost == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  auto autoreleasePool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  // Misses for a handle registered on another context.
  if (!untrackBuffer(memory->registeredHost))
    return M_DRIVER_STATUS_BAD_MEMORY;
  delete memory;
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_driver_status_t
M_driver_context_create(M_driver_device_t device, M_driver_context_t *context) {
  if (M_driver_status_t status = checkArgs(device, context))
    return status;
  auto created = M_driver_context::create(device);
  if (!created)
    return created.error();
  *context = *created;
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_driver_status_t
M_driver_context_destroy(M_driver_context_t context) {
  if (M_driver_status_t status = checkArgs(context))
    return status;
  stopCaptureOwnedBy(context);
  M_driver_context::destroy(context);
  return M_DRIVER_STATUS_SUCCESS;
}

// Synchronous copy C ABI: thin wrappers over the M_driver_context methods
// above. Apple silicon exposes a single GPU, so there is never a peer device
// to copy from.
extern "C" M_driver_status_t
M_driver_copy_to_device_sync(M_driver_context_t context,
                             M_driver_memory_view_t dst, const void *src) {
  if (M_driver_status_t status = checkArgs(context, dst, src))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return context->copyToDeviceSync(dst->memory, dst->offset, src, dst->size);
}

extern "C" M_driver_status_t
M_driver_copy_from_device_sync(M_driver_context_t context, void *dst,
                               M_driver_memory_view_t src) {
  if (M_driver_status_t status = checkArgs(context, src, dst))
    return status;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return context->copyFromDeviceSync(dst, src->memory, src->offset, src->size);
}

extern "C" M_driver_status_t
M_driver_copy_intra_device_sync(M_driver_context_t context,
                                M_driver_memory_view_t dst,
                                M_driver_memory_view_t src) {
  if (M_driver_status_t status = checkArgs(context, dst, src))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return context->copyIntraDeviceSync(dst->memory, dst->offset, src->memory,
                                      src->offset, dst->size);
}

extern "C" M_driver_status_t M_driver_copy_inter_device_sync(
    M_driver_context_t context, M_driver_memory_view_t dst,
    M_driver_memory_view_t src, M_driver_context_t src_context) {
  if (M_driver_status_t status = checkArgs(context, dst, src, src_context))
    return status;
  return M_DRIVER_STATUS_UNSUPPORTED;
}

// Metal binds command encoding to explicit queue/context objects, never to
// the calling thread, so there is no current-context state to install or save.
// These mirror the legacy MetalDevice and the CPU plugin: a null handle and a
// no-op restore, so callers that scope a context work unchanged.

extern "C" M_driver_status_t
M_driver_context_set_current(M_driver_context_t context) {
  if (M_driver_status_t status = checkArgs(context))
    return status;
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_driver_status_t M_driver_context_get_current_driver_context(
    M_driver_context_t context, M_driver_native_handle_t *driver_context) {
  if (M_driver_status_t status = checkArgs(context, driver_context))
    return status;
  *driver_context = 0;
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_driver_status_t M_driver_context_set_current_driver_context(
    M_driver_context_t context,
    [[maybe_unused]] M_driver_native_handle_t driver_context) {
  if (M_driver_status_t status = checkArgs(context))
    return status;
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_driver_status_t
M_driver_context_memory_info(M_driver_context_t context, uint64_t *free,
                             uint64_t *total) {
  if (M_driver_status_t status = checkArgs(context, free, total))
    return status;
  context->returnFreedMemory();
  MTL::Device *dev = context->device->mDevice;
  uint64_t budget = dev->recommendedMaxWorkingSetSize();
  uint64_t used = dev->currentAllocatedSize();
  // The working-set budget ignores other processes, which draw on the same
  // unified memory.
  auto host = M::Target::queryHostMemory();
  if (!host)
    return context->device->driver->status.create(
        llvm::toString(host.takeError()));
  *total = budget;
  *free =
      std::min<uint64_t>(budget > used ? budget - used : 0, host->available);
  return M_DRIVER_STATUS_SUCCESS;
}

// Synchronous fill C ABI: thin wrappers over the M_driver_context methods
// above.
extern "C" M_driver_status_t
M_driver_set_memory_sync(M_driver_context_t context, M_driver_memory_view_t dst,
                         uint8_t value) {
  if (M_driver_status_t status = checkArgs(context, dst))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return context->setMemorySync(dst->memory, dst->offset, dst->size, value);
}

extern "C" M_driver_status_t M_driver_fill_sync(M_driver_context_t context,
                                                M_driver_memory_view_t dst,
                                                uint64_t value,
                                                uint64_t value_size) {
  if (M_driver_status_t status = checkArgs(context))
    return status;
  if (M_driver_status_t status = checkFill(dst, value_size))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return context->fillSync(dst->memory, dst->offset, dst->size, value,
                           value_size);
}
