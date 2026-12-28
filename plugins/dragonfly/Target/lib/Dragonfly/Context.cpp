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
#include "Queue.h"

#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <iterator>

#include <new>
#include <string>

DriverResult<M_driver_context_t>
M_driver_context::create(M_driver_device &dev) {
  if (!dev.getDriver().claimContext(dev.qaicId()))
    return tl::unexpected(M_DRIVER_STATUS_DEVICE_HAS_CONTEXT);
  auto *ctx = new (std::nothrow) M_driver_context(dev);
  if (!ctx) {
    dev.getDriver().releaseContext(dev.qaicId());
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  }
  ctx->numCores = static_cast<uint32_t>(dev.coreCount);
  static std::atomic<uint64_t> nextSerial{1};
  ctx->serial = nextSerial.fetch_add(1, std::memory_order_relaxed);
  return ctx;
}

namespace {

// QAIC_DEVICE_TIMEOUT_IN_SECS in milliseconds. 0, the SDK's default, when
// unset.
uint32_t deviceTimeoutMsFromEnv() {
  const char *env = std::getenv("QAIC_DEVICE_TIMEOUT_IN_SECS");
  uint32_t seconds = 0;
  if (env == nullptr || llvm::StringRef(env).getAsInteger(10, seconds))
    return 0;
  return seconds * 1000;
}

std::optional<QLogLevel> qaicLogLevelFromEnv() {
  const char *env = std::getenv("QAIC_LOG_LEVEL");
  if (env == nullptr || env[0] == '\0')
    return std::nullopt;
  for (QLogLevel level : {QL_DEBUG, QL_INFO, QL_WARN, QL_ERROR})
    if (llvm::StringRef(env).equals_insensitive(QLogLevelToString(level)))
      return level;
  return std::nullopt;
}

} // namespace

// A JIT device's program activation belongs to the hardware context it was
// created in, so the two are created together here and released together in
// the destructor. Only the first stream a JIT device submits on executes, so
// each JIT device gets one.
M_driver_status_t M_driver_context::initializeQaic() {
  const QAICDriver &qaic = device.driver.qaic();
  QID qid = device.qaicId();
  auto logLevel = qaicLogLevelFromEnv();
  if (logLevel)
    logHandle = std::make_unique<QAICLogHandle>(qid, logLevel);
  if (qaic.qaicCreateContext(&qaicContext, nullptr, 1, &qid,
                             logHandle ? &QAICLogHandle::callback : nullptr,
                             logHandle.get(), nullptr, nullptr) != QS_SUCCESS) {
    qaicContext = nullptr;
    logHandle.reset();
    return M_DRIVER_STATUS_BAD_CONTEXT;
  }
  if (logLevel)
    qaic.qaicSetLogLevel(qaicContext, *logLevel);

  std::string deviceName = std::string("dragonfly") + std::to_string(int(qid));
  QAicDeviceSpec_t spec = {
      .numComputeUnits = numCores,
      .ddrMemInMB = 0,
      .qid = qid,
      .sysTimeoutMilliSec = deviceTimeoutMsFromEnv(),
      .deviceName = deviceName.c_str(),
  };
  if (qaic.qaicJitDeviceCreate(qaicContext, &spec, &jitDevice) != QS_SUCCESS) {
    jitDevice = nullptr;
    return M_DRIVER_STATUS_BAD_CONTEXT;
  }

  // Threads per core are architecture-dependent. The destructor frees
  // `jitDevice` on failure.
  int64_t numThreads = 0;
  if (qaic.qaicJitDeviceGetAttribute(jitDevice, DEV_ATTR_NSP_THREADS,
                                     &numThreads) != QS_SUCCESS ||
      numThreads < 1 || numThreads > 32) {
    return M_DRIVER_STATUS_BAD_CONTEXT;
  }
  allThreadsMask = static_cast<uint32_t>((uint64_t{1} << numThreads) - 1);

  QAicJitStreamProperties_t streamProps = {};
  if (qaic.qaicJitStreamCreate(jitDevice, &stream, &streamProps) !=
          QS_SUCCESS ||
      stream == nullptr) {
    stream = nullptr;
    return M_DRIVER_STATUS_BAD_CONTEXT;
  }
  return M_DRIVER_STATUS_SUCCESS;
}

DriverResult<QAicDevice *> M_driver_context::ensureJitDevice() {
  std::lock_guard<std::mutex> lock(jitMutex);
  if (jitDevice != nullptr)
    return jitDevice;
  if (M_driver_status_t status = initializeQaic();
      status != M_DRIVER_STATUS_SUCCESS) {
    releaseQaic();
    return tl::unexpected(status);
  }
  dragonflyProfilingRegister(this);
  return jitDevice;
}

void M_driver_context::releaseQaic() {
  const QAICDriver &qaic = device.driver.qaic();
  for (auto &[key, executable] : executables)
    qaic.qaicJitDeviceExecutableFree(executable);
  executables.clear();
  if (stream != nullptr)
    qaic.qaicJitStreamFree(stream);
  if (jitDevice != nullptr)
    qaic.qaicJitDeviceFree(jitDevice);
  if (qaicContext != nullptr)
    qaic.qaicReleaseContext(qaicContext);
  stream = nullptr;
  jitDevice = nullptr;
  qaicContext = nullptr;
  logHandle.reset();
}

M_driver_context::~M_driver_context() {
  // First, so a trace never arms a context being torn down.
  dragonflyProfilingUnregister(this);
  const QAICDriver &qaic = device.driver.qaic();
  // Ends the session before the JIT device it belongs to.
  (void)stopProfiling();
  destroyQshmemComms();
  destroyComms();
  // The queue is gone, so nothing on the device still uses these.
  for (const ReleasedBuffer &released : releasedBuffers)
    qaic.qaicJitBufferFree(released.buf);
  for (auto &[size, bufs] : bufferPool)
    for (QAicBuf *buf : bufs)
      qaic.qaicJitBufferFree(buf);
  releaseQaic();
  device.getDriver().releaseContext(device.qaicId());
}

M_driver_status_t M_driver_context::destroy(M_driver_context_t ctx) {
  if (ctx->liveQueue() != nullptr)
    return M_DRIVER_STATUS_CONTEXT_HAS_QUEUE;
  delete ctx;
  return M_DRIVER_STATUS_SUCCESS;
}

bool M_driver_context::claimQueue(M_driver_queue *q) {
  std::lock_guard<std::mutex> lock(queueMutex);
  if (queue != nullptr)
    return false;
  queue = q;
  return true;
}

void M_driver_context::releaseQueue(M_driver_queue *q) {
  std::lock_guard<std::mutex> lock(queueMutex);
  if (queue == q)
    queue = nullptr;
}

M_driver_queue *M_driver_context::liveQueue() {
  std::lock_guard<std::mutex> lock(queueMutex);
  return queue;
}

uint64_t M_driver_context::sizeClass(uint64_t size) {
  constexpr uint64_t kExactUpTo = 64ULL << 10;
  constexpr uint64_t kMaxStep = 16ULL << 20;
  if (size <= kExactUpTo)
    return size;
  uint64_t step = std::min(std::bit_floor(size) / 8, kMaxStep);
  return (size + step - 1) / step * step;
}

void M_driver_context::releaseBuffer(QAicBuf *buf, uint64_t size) {
  size = sizeClass(size);
  M_driver_queue *q = liveQueue();
  uint64_t submissions = q ? q->submissionCount() : 0;
  std::lock_guard<std::mutex> lock(bufferMutex);
  if (submissions == 0)
    poolLocked(buf, size);
  else
    releasedBuffers.push_back({buf, size, submissions});
}

void M_driver_context::freeBufferNow(QAicBuf *buf) {
  if (M_driver_queue *q = liveQueue()) {
    (void)q->waitIdle();
    q->retireRecordingsUsing(buf);
  }
  device.driver.qaic().qaicJitBufferFree(buf);
}

QAicBuf *M_driver_context::takePooledBuffer(uint64_t size) {
  size = sizeClass(size);
  M_driver_queue *q = liveQueue();
  if (q) {
    bool anyReleased = false;
    {
      std::lock_guard<std::mutex> lock(bufferMutex);
      anyReleased = !releasedBuffers.empty();
    }
    if (anyReleased)
      reclaimBuffers(q->completedCount());
  }
  std::lock_guard<std::mutex> lock(bufferMutex);
  if (auto it = bufferPool.find(size); it != bufferPool.end()) {
    QAicBuf *buf = it->second.back();
    it->second.pop_back();
    if (it->second.empty())
      bufferPool.erase(it);
    bufferPoolBytes -= size;
    return buf;
  }
  if (size < kReuseReleasedMinBytes)
    return nullptr;
  auto released =
      std::find_if(releasedBuffers.rbegin(), releasedBuffers.rend(),
                   [&](const ReleasedBuffer &r) { return r.size == size; });
  if (released == releasedBuffers.rend())
    return nullptr;
  QAicBuf *buf = released->buf;
  releasedBuffers.erase(std::next(released).base());
  return buf;
}

void M_driver_context::reclaimBuffers(uint64_t completed) {
  std::lock_guard<std::mutex> lock(bufferMutex);
  // Released in submission order, so the finished ones lead.
  auto finished = std::find_if(
      releasedBuffers.begin(), releasedBuffers.end(),
      [&](const ReleasedBuffer &r) { return r.submissions > completed; });
  for (auto it = releasedBuffers.begin(); it != finished; ++it)
    poolLocked(it->buf, it->size);
  releasedBuffers.erase(releasedBuffers.begin(), finished);
}

void M_driver_context::poolLocked(QAicBuf *buf, uint64_t size) {
  bufferPool[size].push_back(buf);
  bufferPoolBytes += size;
  M_driver_queue *q = liveQueue();
  while (bufferPoolBytes > kBufferPoolMaxBytes) {
    auto largest = std::prev(bufferPool.end());
    std::vector<QAicBuf *> &bufs = largest->second;
    QAicBuf *evicted = bufs.front();
    bufs.erase(bufs.begin());
    bufferPoolBytes -= largest->first;
    if (bufs.empty())
      bufferPool.erase(largest);
    if (q)
      q->retireRecordingsUsing(evicted);
    device.driver.qaic().qaicJitBufferFree(evicted);
  }
}

DriverResult<QAicDeviceExecutable *>
M_driver_context::acquireExecutable(const std::string &name,
                                    std::vector<uint8_t> elf) {
  uint64_t hash = 14695981039346656037ULL; // FNV-1a
  for (uint8_t byte : elf) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  std::string key = name;
  key += '\0';
  key += std::to_string(hash);

  DriverResult<QAicDevice *> dev = ensureJitDevice();
  if (!dev)
    return tl::unexpected(dev.error());
  std::lock_guard<std::mutex> lock(jitMutex);
  if (auto it = executables.find(key); it != executables.end())
    return it->second;
  QAicDeviceExecutableAttributes_t attrs = {
      .name = name.c_str(),
      .type = QAIC_DEV_EXE_TYPE_SHARED_LIB,
      .binary = {.size = elf.size(), .data = elf.data()},
  };
  QAicDeviceExecutable *executable = nullptr;
  // Report what the SDK refused on. Collapsing every status into
  // `BAD_FUNCTION` read as a malformed kernel, and the executable-capacity
  // ceiling is the one that actually fires here: it blames whichever kernel
  // happened to load last, so the name in the message is not the problem.
  if (QStatus status = device.driver.qaic().qaicJitDeviceExecutableCreate(
          *dev, &attrs, &executable);
      status != QS_SUCCESS)
    return tl::unexpected(status == QS_NOMEM
                              ? M_DRIVER_STATUS_EXECUTABLE_CAPACITY
                              : qStatusToMDriverStatus(status));
  executables.emplace(std::move(key), executable);
  return executable;
}

DragonflySemaphoreGraveyard::~DragonflySemaphoreGraveyard() {
  // The last owner goes once the queue is destroyed and its events are gone,
  // and destroy drains the queue first, so the device has passed every
  // semaphore here unless that drain failed on a wedged device.
  for (QAicSemaphore *sem : buried)
    qaic.qaicJitSemaphoreFree(sem);
  for (QAicSemaphore *sem : safe)
    qaic.qaicJitSemaphoreFree(sem);
}

void DragonflySemaphoreGraveyard::bury(QAicSemaphore *sem) {
  std::lock_guard<std::mutex> lock(mutex);
  buried.push_back(sem);
}

void DragonflySemaphoreGraveyard::markDrained() {
  std::lock_guard<std::mutex> lock(mutex);
  safe.insert(safe.end(), buried.begin(), buried.end());
  buried.clear();
}

void DragonflySemaphoreGraveyard::freeSome(size_t n) {
  std::lock_guard<std::mutex> lock(mutex);
  for (; n > 0 && !safe.empty(); --n) {
    qaic.qaicJitSemaphoreFree(safe.back());
    safe.pop_back();
  }
}

size_t DragonflySemaphoreGraveyard::numBuried() {
  std::lock_guard<std::mutex> lock(mutex);
  return buried.size();
}

DragonflyCompletion::~DragonflyCompletion() {
  if (graveyard != nullptr && submission.load() != 0)
    graveyard->bury(sem);
  else
    qaic.qaicJitSemaphoreFree(sem);
}

M_driver_status_t DragonflyCompletion::wait() const {
  QAicSemaphoreWait_t wait = {
      .sem = sem,
      .check = QAIC_SEM_CHK_GE,
      .value = 1,
  };
  // Timeout must be nullptr; the API rejects any other value.
  return qStatusToMDriverStatus(
      qaic.qaicJitSemaphoreWaitTimeout(&wait, nullptr));
}

DriverResult<bool> DragonflyCompletion::isDone() const {
  QAicJitSemaphoreStatus_t semStatus = {};
  QStatus status = qaic.qaicJitSemaphoreQuery(sem, &semStatus);
  if (status != QS_SUCCESS)
    return tl::unexpected(qStatusToMDriverStatus(status));
  return semStatus.semValue >= 1;
}
