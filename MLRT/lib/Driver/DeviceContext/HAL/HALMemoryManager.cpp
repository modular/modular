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

#include "HALMemoryManager.h"

#include "MLRT/lib/Driver/MemoryManager/MemoryManagerFactory.h"
#include "Support/Configuration.h"

#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <dlfcn.h>

#include <utility>

// ErrorMacros.h formats through the legacy DeviceContext.
#define RETURN_IF_ERROR(expr)                                                  \
  do {                                                                         \
    auto _err_result_ = (expr);                                                \
    if (_err_result_.isError())                                                \
      return _err_result_.takeError();                                         \
  } while (0)

#define DEFINE_OR_RETURN_ERROR(type, var, expr)                                \
  ErrorOr<type> _err_or_##var = (expr);                                        \
  if (_err_or_##var.isError())                                                 \
    return _err_or_##var.takeError();                                          \
  type var = _err_or_##var.takeValue()

namespace M::Driver::HAL {

//===----------------------------------------------------------------------===//
// Plugin
//===----------------------------------------------------------------------===//

ErrorOr<std::shared_ptr<Plugin>> Plugin::fromHandle(void *soHandle,
                                                    M_driver_driver_t driver) {
  if (soHandle == nullptr || driver == nullptr)
    return Error("HAL memory manager: null plugin handle or driver");
  auto plugin = std::shared_ptr<Plugin>(new Plugin());
  plugin->driver = driver;
#define M_DRIVER_HAL_GROUP(group, required)                                    \
  [[maybe_unused]] constexpr bool group##Required = (required);
#define M_DRIVER_HAL_SYMBOL(group, name)                                       \
  plugin->name = reinterpret_cast<M_driver_##name##_func_ptr_t>(               \
      dlsym(soHandle, "M_driver_" #name));                                     \
  if (group##Required && plugin->name == nullptr)                              \
    return Error("HAL memory manager: plugin has no M_driver_" #name);
#include "HAL/M_driver_hal_symbols.inc"
  return plugin;
}

ErrorOrSuccess Plugin::check(M_driver_status_t status,
                             llvm::StringRef call) const {
  if (status == M_DRIVER_STATUS_SUCCESS)
    return success();
  char message[512] = "unknown status";
  status_message(driver, status, message, sizeof(message));
  return Error(call + " failed: " + message);
}

//===----------------------------------------------------------------------===//
// EventPool
//===----------------------------------------------------------------------===//

EventPool::~EventPool() {
  for (M_driver_event_t event : free_)
    plugin_->event_destroy(context_, event);
}

ErrorOr<M_driver_event_t> EventPool::pop() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!free_.empty()) {
      M_driver_event_t event = free_.back();
      free_.pop_back();
      return event;
    }
  }
  M_driver_event_t event = nullptr;
  RETURN_IF_ERROR(plugin_->check(
      plugin_->event_create(context_, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event),
      "M_driver_event_create"));
  created_.fetch_add(1, std::memory_order_relaxed);
  return event;
}

void EventPool::push(M_driver_event_t event) {
  std::lock_guard<std::mutex> lock(mu_);
  free_.push_back(event);
}

//===----------------------------------------------------------------------===//
// AllocatorEvent
//===----------------------------------------------------------------------===//

AllocatorEvent::~AllocatorEvent() { pool_->push(event_); }

ErrorOr<bool> AllocatorEvent::isReady() const {
  bool ready = false;
  RETURN_IF_ERROR(pool_->plugin().check(
      pool_->plugin().is_event_ready(pool_->context(), event_, &ready),
      "M_driver_is_event_ready"));
  return ready;
}

ErrorOrSuccess AllocatorEvent::synchronize() {
  return pool_->plugin().check(
      pool_->plugin().event_synchronize(pool_->context(), event_),
      "M_driver_event_synchronize");
}

//===----------------------------------------------------------------------===//
// AllocatorChunks
//===----------------------------------------------------------------------===//

ErrorOrSuccess AllocatorChunks::chunkAlloc(void **ptr, size_t byteSize,
                                           bool isHost) {
  M_driver_memory_t memory = nullptr;
  RETURN_IF_ERROR(plugin_->check(
      isHost ? plugin_->memory_alloc_pinned(context_, byteSize, &memory)
             : plugin_->memory_alloc_sync(context_, byteSize, &memory),
      isHost ? "M_driver_memory_alloc_pinned" : "M_driver_memory_alloc_sync"));
  void *address = nullptr;
  if (ErrorOrSuccess got =
          plugin_->check(plugin_->memory_property(
                             memory,
                             isHost ? M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS
                                    : M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                             &address),
                         "M_driver_memory_property");
      got.isError()) {
    if (isHost)
      plugin_->memory_free_pinned(context_, memory);
    else
      plugin_->memory_free_sync(context_, memory);
    return got;
  }
  std::lock_guard<std::mutex> lock(mu_);
  chunks_[reinterpret_cast<uintptr_t>(address)] = {memory, byteSize, isHost};
  *ptr = address;
  return success();
}

ErrorOrSuccess AllocatorChunks::chunkFree(void *ptr, bool isHost) {
  M_driver_memory_t memory = nullptr;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = chunks_.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == chunks_.end())
      return Error("HAL memory manager: chunkFree of an unknown chunk");
    memory = it->second.memory;
    chunks_.erase(it);
  }
  return plugin_->check(isHost ? plugin_->memory_free_pinned(context_, memory)
                               : plugin_->memory_free_sync(context_, memory),
                        isHost ? "M_driver_memory_free_pinned"
                               : "M_driver_memory_free_sync");
}

static ErrorOr<AllocatorMemInfo> memoryInfo(Plugin &plugin,
                                            M_driver_context_t context) {
  uint64_t free = 0;
  uint64_t total = 0;
  RETURN_IF_ERROR(
      plugin.check(plugin.context_memory_info(context, &free, &total),
                   "M_driver_context_memory_info"));
  AllocatorMemInfo info;
  info.total = total;
  if (free != M_DRIVER_MEMORY_UNKNOWN)
    info.free = free;
  return info;
}

ErrorOr<AllocatorMemInfo> AllocatorChunks::getMemoryInfo() const {
  return memoryInfo(*plugin_, context_);
}

std::optional<M_driver_memory_view>
AllocatorChunks::view(const void *ptr, size_t byteSize) const {
  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard<std::mutex> lock(mu_);
  auto it = chunks_.upper_bound(address);
  if (it == chunks_.begin())
    return std::nullopt;
  --it;
  const uintptr_t offset = address - it->first;
  if (byteSize > it->second.byteSize || offset > it->second.byteSize - byteSize)
    return std::nullopt;
  return M_driver_memory_view{it->second.memory, offset, byteSize};
}

//===----------------------------------------------------------------------===//
// Configuration
//===----------------------------------------------------------------------===//

// The legacy DeviceContext's lookup. Neither DeviceContext is linked where
// Mojo calls this library.
static std::mutex &configMutex() {
  static std::mutex mu;
  return mu;
}

static ErrorOr<Config> &config() {
  static ErrorOr<Config> configuration = Config::open();
  return configuration;
}

static std::string configKey(llvm::StringRef key) {
  return (llvm::Twine("device-context.") + key).str();
}

static int64_t configAsInt(llvm::StringRef key, int64_t defaultValue,
                           bool *isDefault) {
  std::lock_guard<std::mutex> lock(configMutex());
  ErrorOr<Config> &cfg = config();
  if (isDefault != nullptr)
    *isDefault = true;
  if (cfg.isError())
    return defaultValue;
  llvm::StringRef s = cfg->getValue(configKey(key));
  long long result = defaultValue;
  if (s.empty() || s.getAsInteger(10, result))
    return defaultValue;
  if (isDefault != nullptr)
    *isDefault = false;
  return result;
}

static bool configAsBool(llvm::StringRef key, bool defaultValue) {
  std::lock_guard<std::mutex> lock(configMutex());
  ErrorOr<Config> &cfg = config();
  if (cfg.isError())
    return defaultValue;
  return cfg->getValueAsBool(configKey(key), defaultValue);
}

//===----------------------------------------------------------------------===//
// DeviceMemory
//===----------------------------------------------------------------------===//

namespace {

class Target final : public MemoryManagerTarget {
public:
  Target(std::shared_ptr<Plugin> plugin, M_driver_context_t context,
         llvm::StringRef api, int id)
      : plugin_(std::move(plugin)), context_(context), api_(api), id_(id) {}

  llvm::StringRef api() const override { return api_; }
  int id() const override { return id_; }

  // TODO(GEX-4716): plain chunks only, until the manager grows its arenas
  // with the plugin's vmm group.
  bool vmmSupported() const override { return false; }
  bool vmmEnabledByDefault() const override { return false; }
  ErrorOr<size_t> vmmGranularity() const override {
    return Error("HAL memory manager: no virtual memory support");
  }
  // TODO(GEX-4716): cap chunks at the plugin's "max_allocation_size" once a
  // plugin that asks for runtime sub-allocation reports one. None does yet.
  size_t maxChunkSize() const override { return 0; }

  int64_t configAsInt(llvm::StringRef key, int64_t defaultValue,
                      bool *isDefault) const override {
    return HAL::configAsInt(key, defaultValue, isDefault);
  }
  bool configAsBool(llvm::StringRef key, bool defaultValue) const override {
    return HAL::configAsBool(key, defaultValue);
  }

  std::unique_ptr<M::Driver::AllocatorChunks> makeChunks() const override {
    auto chunks = std::make_unique<AllocatorChunks>(plugin_, context_);
    made_ = chunks.get();
    return chunks;
  }
  std::unique_ptr<M::Driver::AllocatorVmm> makeVmm() const override {
    return nullptr;
  }

  // The chunks the last `makeChunks` returned.
  AllocatorChunks *made() const { return made_; }

private:
  std::shared_ptr<Plugin> plugin_;
  M_driver_context_t context_;
  llvm::StringRef api_;
  int id_;
  mutable AllocatorChunks *made_ = nullptr;
};

} // namespace

DeviceMemory::DeviceMemory(std::shared_ptr<Plugin> plugin,
                           M_driver_context_t context)
    : plugin_(plugin), context_(context),
      events_(std::make_shared<EventPool>(std::move(plugin), context)) {}

ErrorOr<std::shared_ptr<DeviceMemory>>
DeviceMemory::create(std::shared_ptr<Plugin> plugin, M_driver_context_t context,
                     llvm::StringRef api, int deviceId, size_t alignment) {
  // Legacy sizes against free memory at device creation.
  DEFINE_OR_RETURN_ERROR(AllocatorMemInfo, memInfo,
                         memoryInfo(*plugin, context));
  auto self = std::shared_ptr<DeviceMemory>(new DeviceMemory(plugin, context));
  Target target(std::move(plugin), context, api, deviceId);
  self->deviceManager_ = createDeviceMemoryManager(target, memInfo, alignment);
  self->deviceChunks_ = target.made();
  return self;
}

DeviceMemory::~DeviceMemory() {
  // The chunks must go back while their plugin context exists.
  deviceManager_->clear();
}

ErrorOr<void *> DeviceMemory::fallthroughAlloc(size_t byteSize) {
  M_driver_memory_t memory = nullptr;
  RETURN_IF_ERROR(
      plugin_->check(plugin_->memory_alloc_sync(context_, byteSize, &memory),
                     "M_driver_memory_alloc_sync"));
  void *address = nullptr;
  if (ErrorOrSuccess got = plugin_->check(
          plugin_->memory_property(memory, M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                                   &address),
          "M_driver_memory_property");
      got.isError()) {
    plugin_->memory_free_sync(context_, memory);
    return got.takeError();
  }
  std::lock_guard<std::mutex> lock(fallthroughMu_);
  fallthrough_[reinterpret_cast<uintptr_t>(address)] =
      Fallthrough{memory, byteSize};
  return address;
}

std::optional<DeviceMemory::Fallthrough>
DeviceMemory::takeFallthrough(void *ptr) {
  std::lock_guard<std::mutex> lock(fallthroughMu_);
  auto it = fallthrough_.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == fallthrough_.end())
    return std::nullopt;
  Fallthrough fallthrough = it->second;
  fallthrough_.erase(it);
  return fallthrough;
}

void DeviceMemory::restoreFallthrough(void *ptr,
                                      const Fallthrough &fallthrough) {
  std::lock_guard<std::mutex> lock(fallthroughMu_);
  fallthrough_[reinterpret_cast<uintptr_t>(ptr)] = fallthrough;
}

ErrorOr<M_driver_memory_view> DeviceMemory::view(const void *ptr,
                                                 size_t byteSize) const {
  if (deviceChunks_ != nullptr)
    if (std::optional<M_driver_memory_view> v =
            deviceChunks_->view(ptr, byteSize))
      return *v;
  std::lock_guard<std::mutex> lock(fallthroughMu_);
  auto it = fallthrough_.find(reinterpret_cast<uintptr_t>(ptr));
  if (it != fallthrough_.end() && byteSize <= it->second.byteSize)
    return M_driver_memory_view{it->second.memory, 0, byteSize};
  return Error("HAL memory manager: address is in no allocation");
}

AllocatorMemInfo DeviceMemory::getMemoryInfo() const {
  return deviceManager_->getMemoryInfo();
}

//===----------------------------------------------------------------------===//
// AllocatorContext
//===----------------------------------------------------------------------===//

namespace {

class AllocatorContext final : public M::Driver::AllocatorContext {
public:
  explicit AllocatorContext(StreamMemory &stream) : stream_(stream) {}

  ErrorOr<AllocatorEventRef> enqueueEvent() override {
    return stream_.enqueueEvent();
  }
  ErrorOr<AllocatorEventRef> enqueueBaseStreamEvent() override {
    return stream_.enqueueBaseEvent();
  }
  ErrorOrSuccess enqueueWaitFor(M::Driver::AllocatorEvent &event) override {
    return stream_.enqueueWaitFor(event);
  }

  // TODO(GEX-4716): the plugin ABI cannot report capture (DRIV-687). Once it
  // can, a capturing stream skips polling and frees fallthrough memory at
  // once, as legacy does.
  bool isGraphCapturing() const override { return false; }
  bool isBaseStreamCapturing() const override { return false; }

  ErrorOrSuccess pollPendingEvents() override {
    return stream_.pollPendingEvents();
  }
  // TODO(GEX-4716): legacy CUDA flushes idle side-stream lists here, so a
  // virtual-memory miss can reclaim blocks they hold. Add it if HAL side
  // streams strand enough memory to fail an allocation.
  bool flushIdleStreamViews() override { return false; }

  ErrorOrSuccess memAlloc(void **ptr, size_t byteSize,
                          AllocMode mode) override {
    if (mode == AllocMode::HOST)
      return Error("HAL memory manager: no host memory manager");
    // Give the driver back the fallthrough frees the queue has passed before
    // asking it for more.
    RETURN_IF_ERROR(stream_.pollPendingEvents());
    DEFINE_OR_RETURN_ERROR(void *, address,
                           stream_.device().fallthroughAlloc(byteSize));
    *ptr = address;
    return success();
  }

  ErrorOrSuccess memFree(void *ptr, FreeKind kind) override {
    if (kind == FreeKind::HOST)
      return Error("HAL memory manager: no host memory manager");
    std::optional<DeviceMemory::Fallthrough> fallthrough =
        stream_.device().takeFallthrough(ptr);
    if (!fallthrough)
      return Error("HAL memory manager: free of an unknown address");
    // Legacy timing: after the queue passes this point. On a side stream the
    // free also waits for the base queue, which reads the side stream's
    // results. The stream runs its handlers itself, so `owner` is alive when
    // this one runs.
    ErrorOrSuccess queued = [&]() -> ErrorOrSuccess {
      DEFINE_OR_RETURN_ERROR(AllocatorEventRef, base,
                             stream_.enqueueBaseEvent());
      llvm::SmallVector<AllocatorEventRef, 1> others;
      if (base)
        others.push_back(std::move(base));
      return stream_.enqueueEventHandler(
          [owner = &stream_, fallthrough = *fallthrough]() {
            Plugin &plugin = owner->device().plugin();
            owner->recordPendingError(
                plugin.check(plugin.memory_free_sync(owner->device().context(),
                                                     fallthrough.memory),
                             "M_driver_memory_free_sync"));
          },
          std::move(others));
    }();
    // Keep the allocation known, so a retry can free it.
    if (queued.isError())
      stream_.device().restoreFallthrough(ptr, *fallthrough);
    return queued;
  }

  // Only redzones and poison call these, and the HAL turns both off.
  ErrorOrSuccess enqueueSetMemory(void *, size_t, uint64_t, size_t) override {
    return Error("HAL memory manager: redzones and poison unsupported "
                 "(GEX-4716)");
  }
  ErrorOrSuccess enqueueCopyFromDevice(void *, const void *, size_t) override {
    return Error("HAL memory manager: redzones and poison unsupported "
                 "(GEX-4716)");
  }

  ErrorOrSuccess synchronize() override { return stream_.synchronize(); }

private:
  StreamMemory &stream_;
};

} // namespace

//===----------------------------------------------------------------------===//
// StreamMemory
//===----------------------------------------------------------------------===//

ErrorOr<std::shared_ptr<StreamMemory>>
StreamMemory::create(std::shared_ptr<DeviceMemory> device,
                     M_driver_queue_t queue, M_driver_queue_t baseQueue) {
  if (baseQueue == queue)
    baseQueue = nullptr;
  auto self = std::shared_ptr<StreamMemory>(
      new StreamMemory(std::move(device), queue, baseQueue));
  MemoryManager &manager = self->device_->deviceManager();
  // TODO(GEX-4716): read MODULAR_DEBUG_DEVICE_ALLOCATOR as legacy does. Until
  // then out-of-bounds and poison-all have no effect under the HAL.
  self->freeList_ = std::make_unique<MemoryManagerFreeList>(
      std::make_unique<AllocatorContext>(*self), manager, manager.freeList(),
      /*disableFlush=*/false, /*label=*/"freeList",
      /*redzones=*/false, /*poison=*/false);
  return self;
}

StreamMemory::~StreamMemory() {
  freeList_.reset();
  // Run the fallthrough frees still waiting on queues. One whose wait fails
  // leaks rather than frees memory a queue may still use.
  for (PendingHandler &pending : pending_) {
    ErrorOrSuccess waited = success();
    for (const AllocatorEventRef &event : pending.events) {
      waited = event->synchronize();
      if (waited.isError())
        break;
    }
    if (waited.isError())
      llvm::errs() << "warning: HAL memory manager: leaking an allocation: "
                   << waited.getError() << "\n";
    else
      pending.handler();
  }
  // No caller is left to report an error to.
  if (ErrorOrSuccess error = checkPendingError(); error.isError())
    llvm::errs() << "warning: HAL memory manager: " << error.getError() << "\n";
}

ErrorOr<void *> StreamMemory::allocateDevice(size_t byteSize) {
  if (byteSize == 0)
    return Error("HAL memory manager: zero-size allocation");
  return freeList_->allocate(byteSize,
                             M::Driver::AllocatorContext::AllocMode::SYNC);
}

ErrorOrSuccess StreamMemory::freeDevice(void *ptr) {
  recordPendingError(pollPendingEvents());
  return freeList_->free(ptr);
}

ErrorOr<AllocatorEventRef> StreamMemory::enqueueEvent() {
  return record(queue_);
}

ErrorOr<AllocatorEventRef> StreamMemory::enqueueBaseEvent() {
  if (baseQueue_ == nullptr)
    return AllocatorEventRef();
  return record(baseQueue_);
}

ErrorOr<AllocatorEventRef> StreamMemory::record(M_driver_queue_t queue) {
  EventPool &pool = *device_->events();
  DEFINE_OR_RETURN_ERROR(M_driver_event_t, event, pool.pop());
  if (ErrorOrSuccess recorded =
          pool.plugin().check(pool.plugin().queue_record_event(queue, event),
                              "M_driver_queue_record_event");
      recorded.isError()) {
    pool.push(event);
    return recorded.takeError();
  }
  return AllocatorEventRef::take(new AllocatorEvent(device_->events(), event));
}

ErrorOrSuccess StreamMemory::enqueueWaitFor(M::Driver::AllocatorEvent &event) {
  M_driver_event_t handle = static_cast<AllocatorEvent &>(event).handle();
  return device_->plugin().check(
      device_->plugin().queue_wait_for_events(queue_, &handle, 1),
      "M_driver_queue_wait_for_events");
}

ErrorOrSuccess StreamMemory::enqueueEventHandler(
    std::function<void()> handler,
    llvm::SmallVector<AllocatorEventRef, 1> others) {
  DEFINE_OR_RETURN_ERROR(AllocatorEventRef, event, enqueueEvent());
  others.push_back(std::move(event));
  std::lock_guard<std::mutex> lock(pendingMu_);
  pending_.push_back({std::move(others), std::move(handler)});
  hasPending_.store(true, std::memory_order_release);
  return success();
}

static ErrorOr<bool> allReady(llvm::ArrayRef<AllocatorEventRef> events) {
  for (const AllocatorEventRef &event : events) {
    DEFINE_OR_RETURN_ERROR(bool, ready, event->isReady());
    if (!ready)
      return false;
  }
  return true;
}

// Mirrors legacy `DeviceContext::pollPendingEvents`.
ErrorOrSuccess StreamMemory::pollPendingEvents() {
  RETURN_IF_ERROR(
      device_->deviceManager().drainCompletedFrees(freeList_.get()));

  if (hasPending_.load(std::memory_order_acquire)) {
    hasPending_.store(false, std::memory_order_release);
    std::unique_lock<std::mutex> lock(pendingMu_);
    while (!pending_.empty()) {
      ErrorOr<bool> ready = allReady(pending_.front().events);
      if (ready.isError() || !*ready) {
        hasPending_.store(true, std::memory_order_release);
        if (ready.isError())
          return ready.takeError();
        break;
      }
      PendingHandler head = std::move(pending_.front());
      pending_.pop_front();
      // Unlocked: a handler can free memory, which enqueues again.
      lock.unlock();
      head.handler();
      head.events.clear();
      lock.lock();
    }
  }
  return success();
}

size_t StreamMemory::pendingForTesting() {
  std::lock_guard<std::mutex> lock(pendingMu_);
  return pending_.size();
}

ErrorOrSuccess StreamMemory::synchronize() {
  RETURN_IF_ERROR(
      device_->plugin().check(device_->plugin().queue_synchronize(queue_),
                              "M_driver_queue_synchronize"));
  RETURN_IF_ERROR(pollPendingEvents());
  return checkPendingError();
}

void StreamMemory::recordPendingError(ErrorOrSuccess error) {
  if (!error.isError())
    return;
  std::lock_guard<std::mutex> lock(errorMu_);
  if (!pendingError_.isError())
    pendingError_ = std::move(error);
}

ErrorOrSuccess StreamMemory::checkPendingError() {
  std::lock_guard<std::mutex> lock(errorMu_);
  ErrorOrSuccess result = std::move(pendingError_);
  pendingError_ = success();
  return result;
}

} // namespace M::Driver::HAL
