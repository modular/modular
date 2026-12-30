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
// MemoryManagers over a HAL plugin: a device manager per device, and a free
// list per queue.
//
// AllocatorContext.h and AllocatorBacking.h say which hooks the manager calls
// while it holds its `mu_`. Those hooks do not call back into it. The others
// may: `memAlloc` and `pollPendingEvents` drain completed frees, which takes
// `mu_`. Each mutex here guards its own class's members. None is held while
// taking another, or across a plugin call, except that `StreamMemory` checks
// events under `pendingMu_`, as legacy does.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_LIB_DRIVER_DEVICECONTEXT_HAL_HALMEMORYMANAGER_H
#define MLRT_LIB_DRIVER_DEVICECONTEXT_HAL_HALMEMORYMANAGER_H

#include "MLRT/lib/Driver/MemoryManager/AllocatorBacking.h"
#include "MLRT/lib/Driver/MemoryManager/AllocatorContext.h"
#include "MLRT/lib/Driver/MemoryManager/MemoryManager.h"
#include "Support/ErrorOr.h"

#include "HAL/M_driver_api.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace M::Driver::HAL {

// The `M_driver_*` entry points of the HAL driver plugin the manager takes
// memory from. The Mojo HAL loader's table is a Mojo struct, so this looks the
// symbols up again from the same library handle.
class Plugin {
public:
  // Binds to the library handle the callers' driver objects came from. The
  // handle must stay loaded while the result lives.
  static ErrorOr<std::shared_ptr<Plugin>> fromHandle(void *soHandle,
                                                     M_driver_driver_t driver);

  ErrorOrSuccess check(M_driver_status_t status, llvm::StringRef call) const;

  // Null for a symbol of an optional group the plugin does not export.
#define M_DRIVER_HAL_SYMBOL(group, name)                                       \
  M_driver_##name##_func_ptr_t name = nullptr;
#include "HAL/M_driver_hal_symbols.inc"

  M_driver_driver_t driver = nullptr;

private:
  Plugin() = default;
};

// Recycles the events that order frees. Each event it hands out keeps it
// alive, so an event the manager still holds can outlive its DeviceMemory.
class EventPool {
public:
  EventPool(std::shared_ptr<Plugin> plugin, M_driver_context_t context)
      : plugin_(std::move(plugin)), context_(context) {}
  ~EventPool();

  Plugin &plugin() const { return *plugin_; }
  M_driver_context_t context() const { return context_; }

  ErrorOr<M_driver_event_t> pop();
  void push(M_driver_event_t event);

  size_t createdForTesting() const { return created_.load(); }

private:
  std::shared_ptr<Plugin> plugin_;
  M_driver_context_t context_;
  std::mutex mu_;
  std::vector<M_driver_event_t> free_;
  std::atomic<size_t> created_ = 0;
};

// Returns its event to the pool when the last reference drops.
class AllocatorEvent final : public M::Driver::AllocatorEvent {
public:
  AllocatorEvent(std::shared_ptr<EventPool> pool, M_driver_event_t event)
      : pool_(std::move(pool)), event_(event) {}
  ~AllocatorEvent() override;

  ErrorOr<bool> isReady() const override;
  ErrorOrSuccess synchronize() override;
  M_driver_event_t handle() const { return event_; }

private:
  std::shared_ptr<EventPool> pool_;
  M_driver_event_t event_;
};

// The manager works in addresses and the plugin in handles, so `view` maps an
// address back to its chunk.
class AllocatorChunks final : public M::Driver::AllocatorChunks {
public:
  AllocatorChunks(std::shared_ptr<Plugin> plugin, M_driver_context_t context)
      : plugin_(std::move(plugin)), context_(context) {}

  ErrorOrSuccess chunkAlloc(void **ptr, size_t byteSize, bool isHost) override;
  ErrorOrSuccess chunkFree(void *ptr, bool isHost) override;
  ErrorOr<AllocatorMemInfo> getMemoryInfo() const override;

  std::optional<M_driver_memory_view> view(const void *ptr,
                                           size_t byteSize) const;

private:
  struct Chunk {
    M_driver_memory_t memory;
    size_t byteSize;
    bool isHost;
  };

  std::shared_ptr<Plugin> plugin_;
  M_driver_context_t context_;
  mutable std::mutex mu_;
  std::map<uintptr_t, Chunk> chunks_;
};

// One per device, as the legacy driver has.
class DeviceMemory {
public:
  // `api` names the managers in log lines, as the legacy backend name does
  // ("cuda", "hip").
  static ErrorOr<std::shared_ptr<DeviceMemory>>
  create(std::shared_ptr<Plugin> plugin, M_driver_context_t context,
         llvm::StringRef api, int deviceId, size_t alignment);
  ~DeviceMemory();

  Plugin &plugin() const { return *plugin_; }
  M_driver_context_t context() const { return context_; }
  MemoryManager &deviceManager() const { return *deviceManager_; }
  const std::shared_ptr<EventPool> &events() const { return events_; }

  struct Fallthrough {
    M_driver_memory_t memory;
    size_t byteSize;
  };
  ErrorOr<void *> fallthroughAlloc(size_t byteSize);
  std::optional<Fallthrough> takeFallthrough(void *ptr);
  // Undoes `takeFallthrough` for a free that could not be queued.
  void restoreFallthrough(void *ptr, const Fallthrough &fallthrough);

  ErrorOr<M_driver_memory_view> view(const void *ptr, size_t byteSize) const;

  AllocatorMemInfo getMemoryInfo() const;

private:
  DeviceMemory(std::shared_ptr<Plugin> plugin, M_driver_context_t context);

  std::shared_ptr<Plugin> plugin_;
  M_driver_context_t context_;
  std::shared_ptr<EventPool> events_;

  // Owned by the manager, which outlives every use through this pointer.
  AllocatorChunks *deviceChunks_ = nullptr;
  std::unique_ptr<MemoryManager> deviceManager_;

  mutable std::mutex fallthroughMu_;
  std::map<uintptr_t, Fallthrough> fallthrough_;
};

// A queue's allocator state, as a legacy DeviceContext holds it.
class StreamMemory {
public:
  // `baseQueue`, when not null, is the queue a side stream joins. Its work
  // reads the side stream's results, so a freed block goes to other queues, or
  // back to the plugin, only after both queues pass the free.
  // REQUIRES: `queue` and `baseQueue` outlive the result.
  static ErrorOr<std::shared_ptr<StreamMemory>>
  create(std::shared_ptr<DeviceMemory> device, M_driver_queue_t queue,
         M_driver_queue_t baseQueue = nullptr);
  ~StreamMemory();

  DeviceMemory &device() const { return *device_; }
  M_driver_queue_t queue() const { return queue_; }

  // A zero size is an error: an empty buffer takes no block.
  ErrorOr<void *> allocateDevice(size_t byteSize);
  ErrorOrSuccess freeDevice(void *ptr);

  ErrorOr<AllocatorEventRef> enqueueEvent();
  // A null event when the stream has no base queue.
  ErrorOr<AllocatorEventRef> enqueueBaseEvent();
  ErrorOrSuccess enqueueWaitFor(M::Driver::AllocatorEvent &event);
  // Runs `handler` once this queue and every event in `others` pass.
  ErrorOrSuccess
  enqueueEventHandler(std::function<void()> handler,
                      llvm::SmallVector<AllocatorEventRef, 1> others);
  ErrorOrSuccess pollPendingEvents();
  ErrorOrSuccess synchronize();

  // Deferred handlers cannot return errors; `checkPendingError` reports the
  // first. `pollPendingEvents` leaves it, because the memory manager drops
  // that result on an allocation miss.
  void recordPendingError(ErrorOrSuccess error);
  ErrorOrSuccess checkPendingError();

  size_t pendingForTesting();

private:
  StreamMemory(std::shared_ptr<DeviceMemory> device, M_driver_queue_t queue,
               M_driver_queue_t baseQueue)
      : device_(std::move(device)), queue_(queue), baseQueue_(baseQueue) {}

  ErrorOr<AllocatorEventRef> record(M_driver_queue_t queue);

  struct PendingHandler {
    llvm::SmallVector<AllocatorEventRef, 1> events;
    std::function<void()> handler;
  };

  std::shared_ptr<DeviceMemory> device_;
  M_driver_queue_t queue_;
  M_driver_queue_t baseQueue_;
  std::unique_ptr<MemoryManagerFreeList> freeList_;

  std::mutex pendingMu_;
  std::deque<PendingHandler> pending_;
  std::atomic<bool> hasPending_ = false;

  std::mutex errorMu_;
  ErrorOrSuccess pendingError_ = success();
};

} // namespace M::Driver::HAL

#endif // MLRT_LIB_DRIVER_DEVICECONTEXT_HAL_HALMEMORYMANAGER_H
