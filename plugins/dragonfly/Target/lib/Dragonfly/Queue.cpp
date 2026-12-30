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

#include "Queue.h"

#include "Function.h"
#include "Memory.h"
#include "QAICHardware.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/bit.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace {

// A fence between SoCs copies this many bytes between their scratch buffers.
// A launch with only empty arguments reads none, so any nonzero size works.
constexpr uint64_t kScratchBytes = 128;

// Process-wide, as in the legacy runtime: a TP forward spans several queues.
// Relaxed, because a reader differences two reads taken around its own
// submissions.
std::atomic<uint64_t> kernelLaunches{0};
std::atomic<uint64_t> inBandCopies{0};

// Every auto-mapped extent of a command buffer stays mapped into its core's
// address window until the command buffer completes.
constexpr uint64_t kMaxMappedBytesPerCore = 3584ULL * 1024 * 1024;

// An empty struct is a zero-byte inline argument, which may come with no
// pointer. It still takes a slot in the kernel's argument list. A zero-byte
// local storage entry can fail the command buffer on the device, so the slot
// gets one zeroed word, which the kernel never reads.
constexpr uint64_t kEmptyInlineWord = 0;

const uint8_t *inlineBytes(const void *arg, uint64_t size) {
  return size == 0 ? reinterpret_cast<const uint8_t *>(&kEmptyInlineWord)
                   : static_cast<const uint8_t *>(arg);
}

uint32_t inlineSize(uint64_t size) {
  return size == 0 ? sizeof(kEmptyInlineWord) : static_cast<uint32_t>(size);
}

QAicBufferDescriptor_t mappedDescriptor(
    QAicBuf *buf, uint64_t offset, uint64_t length,
    QAicDevBufferAddrMode addrMode = QAIC_DEV_BUF_ADDR_MODE_HSV32) {
  return {
      .buffer = buf,
      .offset = offset,
      .length = length,
      .residency = QAIC_DEV_BUF_RESIDENT_CMD_BUF,
      .mapRule = QAIC_DEV_BUF_AUTO_MAP,
      .addrMode = addrMode,
  };
}

// A zero-length view of `buf` that maps only on access, which never happens.
QAicBufferDescriptor_t placeholderDescriptor(QAicBuf *buf) {
  QAicBufferDescriptor_t desc = mappedDescriptor(buf, 0, 0);
  desc.mapRule = QAIC_DEV_BUF_DEFERRED_MAP;
  return desc;
}

// Sums one core's distinct auto-mapped extents; inline and placeholder slots
// have zero length. An HSV39 mapping is outside the 32-bit window, so it
// doesn't count.
bool fitsMappingBudget(const QAicBufferDescriptor_t *descs, uint32_t count) {
  uint64_t mapped = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const QAicBufferDescriptor_t &desc = descs[i];
    if (desc.mapRule != QAIC_DEV_BUF_AUTO_MAP || desc.length == 0 ||
        desc.addrMode == QAIC_DEV_BUF_ADDR_MODE_HSV39)
      continue;
    bool seen = std::any_of(descs, descs + i, [&](const auto &prev) {
      return prev.mapRule == QAIC_DEV_BUF_AUTO_MAP &&
             prev.buffer == desc.buffer && prev.offset == desc.offset &&
             prev.length == desc.length;
    });
    if (!seen)
      mapped += desc.length;
  }
  return mapped <= kMaxMappedBytesPerCore;
}

// An argument's kind; without `arg_kinds`, every argument is a buffer.
uint8_t argKind(const M_driver_dragonfly_launch_t &launch, uint32_t arg) {
  return launch.arg_kinds ? launch.arg_kinds[arg]
                          : M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER;
}

// Fills `descs` with every argument's descriptor on each enabled core, at
// `descs[i * numArgs + arg]`. Placeholders get a zero-length view of any buffer
// an argument resolves to, since a descriptor needs a non-null buffer.
// When no argument resolves to one, they view the one `scratchBuffer` returns.
// `dramBuf` becomes the first buffer with a length that qshmem didn't allocate,
// so it is in DRAM, or null when there is none.
M_driver_status_t buildArgDescriptors(
    M_driver_context_t ctx, const M_driver_dragonfly_launch_t &launch,
    void **args, const uint64_t *argSizes, uint32_t numArgs,
    uint32_t numEnabledCores,
    llvm::function_ref<DriverResult<QAicBuf *>()> scratchBuffer,
    std::vector<QAicBufferDescriptor_t> &descs, QAicBuf *&dramBuf) {

  dramBuf = nullptr;
  auto noteBuf = [&](QAicBuf *buf, uint64_t length, bool qshmem) {
    if (dramBuf == nullptr && length != 0 && !qshmem)
      dramBuf = buf;
  };
  descs.assign(size_t{numEnabledCores} * numArgs, {});
  std::vector<bool> isPlaceholder(descs.size(), false);
  QAicBuf *placeholderBuf = nullptr;
  for (uint32_t arg = 0; arg < numArgs; ++arg) {
    bool isEmptyInline =
        argKind(launch, arg) == M_DRIVER_DRAGONFLY_ARG_KIND_INLINE &&
        argSizes[arg] == 0;
    if (args[arg] == nullptr && !isEmptyInline)
      return M_DRIVER_STATUS_INVALID_ARG;
    switch (argKind(launch, arg)) {
    case M_DRIVER_DRAGONFLY_ARG_KIND_INLINE:
      if (argSizes[arg] > UINT32_MAX)
        return M_DRIVER_STATUS_INVALID_ARG;
      break;
    case M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER:
    case M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_READ_ONLY:
    case M_DRIVER_DRAGONFLY_ARG_KIND_DMA_BUFFER:
    case M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_DEFERRED: {
      if (argSizes[arg] != sizeof(uint64_t))
        return M_DRIVER_STATUS_INVALID_ARG;
      uint64_t address = 0;
      std::memcpy(&address, args[arg], sizeof(address));
      if (isDanglingAddress(address)) {
        for (uint32_t i = 0; i < numEnabledCores; ++i)
          isPlaceholder[i * numArgs + arg] = true;
        break;
      }
      DriverResult<M_driver_memory::Resolved> resolved =
          M_driver_memory::resolve(ctx, address);
      if (!resolved)
        return resolved.error();
      placeholderBuf = placeholderBuf ? placeholderBuf : resolved->buf;
      noteBuf(resolved->buf, resolved->length, resolved->qshmem);
      QAicDevBufferAddrMode addrMode =
          argKind(launch, arg) == M_DRIVER_DRAGONFLY_ARG_KIND_DMA_BUFFER &&
                  ctx->device.supportsHsv39
              ? QAIC_DEV_BUF_ADDR_MODE_HSV39
              : QAIC_DEV_BUF_ADDR_MODE_HSV32;
      for (uint32_t i = 0; i < numEnabledCores; ++i) {
        if (resolved->length == 0)
          isPlaceholder[i * numArgs + arg] = true;
        else {
          descs[i * numArgs + arg] = mappedDescriptor(
              resolved->buf, resolved->offset, resolved->length, addrMode);
          // A deferred arg takes no window at record time; the kernel maps
          // regions of the allocation on demand.
          if (argKind(launch, arg) ==
              M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_DEFERRED)
            descs[i * numArgs + arg].mapRule = QAIC_DEV_BUF_DEFERRED_MAP;
        }
      }
      break;
    }
    case M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_PER_CORE: {
      if (argSizes[arg] != numEnabledCores * sizeof(M_driver_memory_view))
        return M_DRIVER_STATUS_INVALID_ARG;
      const auto *views = static_cast<const M_driver_memory_view *>(args[arg]);
      for (uint32_t i = 0; i < numEnabledCores; ++i) {
        const M_driver_memory_view &view = views[i];
        const M_driver_memory *mem = view.memory;
        if (mem == nullptr || mem->ctx != ctx)
          return M_DRIVER_STATUS_BAD_MEMORY;
        if (view.offset > mem->byteSize ||
            view.size > mem->byteSize - view.offset)
          return M_DRIVER_STATUS_INVALID_ARG;
        // Pinned memory is host memory the device can't reach.
        if (mem->hostPtr != nullptr)
          return M_DRIVER_STATUS_INVALID_ARG;
        if (mem->buf == nullptr || view.size == 0) {
          isPlaceholder[i * numArgs + arg] = true;
          continue;
        }
        placeholderBuf = placeholderBuf ? placeholderBuf : mem->buf;
        noteBuf(mem->buf, view.size, mem->qshmem);
        descs[i * numArgs + arg] =
            mappedDescriptor(mem->buf, mem->bufOffset + view.offset, view.size);
      }
      break;
    }
    case M_DRIVER_DRAGONFLY_ARG_KIND_DESCRIPTORS: {
      if (argSizes[arg] != numEnabledCores * sizeof(QAicBufferDescriptor_t))
        return M_DRIVER_STATUS_INVALID_ARG;
      const auto *list = static_cast<const QAicBufferDescriptor_t *>(args[arg]);
      // Cores usually share an argument's buffer, so resolve each address
      // once.
      uint64_t lastAddress = 0;
      DriverResult<M_driver_memory::Resolved> resolved =
          tl::unexpected(M_DRIVER_STATUS_BAD_MEMORY);
      for (uint32_t i = 0; i < numEnabledCores; ++i) {
        QAicBufferDescriptor_t desc = list[i];
        uint64_t address = reinterpret_cast<uint64_t>(desc.buffer);
        if (i == 0 || address != lastAddress) {
          resolved = M_driver_memory::resolve(ctx, address);
          lastAddress = address;
        }
        if (!resolved)
          return resolved.error();
        if (desc.offset > resolved->length ||
            desc.length > resolved->length - desc.offset)
          return M_DRIVER_STATUS_INVALID_ARG;
        desc.buffer = resolved->buf;
        desc.offset += resolved->offset;
        placeholderBuf = placeholderBuf ? placeholderBuf : desc.buffer;
        noteBuf(desc.buffer, desc.length, resolved->qshmem);
        descs[i * numArgs + arg] = desc;
      }
      break;
    }
    default:
      return M_DRIVER_STATUS_INVALID_ARG;
    }
  }
  for (size_t d = 0; d < descs.size(); ++d) {
    if (!isPlaceholder[d])
      continue;
    if (placeholderBuf == nullptr) {
      DriverResult<QAicBuf *> scratch = scratchBuffer();
      if (!scratch)
        return scratch.error();
      placeholderBuf = *scratch;
    }
    descs[d] = placeholderDescriptor(placeholderBuf);
  }
  return M_DRIVER_STATUS_SUCCESS;
}

// Every queue between create and destroy.
struct LiveQueues {
  std::mutex mutex;
  // Guarded by `mutex`.
  std::vector<M_driver_queue *> queues;
};

LiveQueues &liveQueues() {
  static LiveQueues live;
  return live;
}

} // namespace

DriverResult<M_driver_queue_t> M_driver_queue::create(M_driver_context_t ctx) {
  if (ctx == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_BAD_CONTEXT);

  auto *q = new (std::nothrow) M_driver_queue(ctx);
  if (!q)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  if (!ctx->claimQueue(q)) {
    delete q;
    return tl::unexpected(M_DRIVER_STATUS_CONTEXT_HAS_QUEUE);
  }

  // The stream is borrowed by the first submit, so a queue that's never used
  // leaves the SoC's program image unloaded (see `ensureJitDevice`).
  const QAICDriver &qaic = ctx->device.driver.qaic();
  if (qaic.qaicJitSemaphoreCreate(0, &q->submitCounter) != QS_SUCCESS ||
      q->submitCounter == nullptr) {
    ctx->releaseQueue(q);
    delete q;
    return tl::unexpected(M_DRIVER_STATUS_BAD_QUEUE);
  }
  q->link = std::make_shared<DragonflyQueueLink>();
  q->graveyard = std::make_shared<DragonflySemaphoreGraveyard>(qaic);
  q->link->queue = q;
  LiveQueues &live = liveQueues();
  std::lock_guard<std::mutex> lock(live.mutex);
  live.queues.push_back(q);
  return q;
}

M_driver_status_t M_driver_queue::destroy(M_driver_context_t ctx,
                                          M_driver_queue_t queue) {
  if (ctx == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (queue->ctx != ctx)
    return M_DRIVER_STATUS_BAD_QUEUE;

  {
    std::lock_guard<std::mutex> lock(queue->link->mutex);
    queue->link->queue = nullptr;
  }
  // Drain so the semaphores the queue still holds can be freed. The queue
  // stays live until its deferred host copies land, so a free of pinned memory
  // they write still finds them.
  M_driver_status_t status = queue->synchronize();
  {
    LiveQueues &live = liveQueues();
    std::lock_guard<std::mutex> lock(live.mutex);
    std::erase(live.queues, queue);
  }
  M_driver_memory::freeFinishedPinned(queue, status == M_DRIVER_STATUS_SUCCESS);
  // Every submission has finished, and a later queue counts from zero.
  ctx->reclaimBuffers(UINT64_MAX);
  const QAICDriver &qaic = ctx->device.driver.qaic();
  {
    std::lock_guard<std::mutex> lock(queue->recordingMutex);
    for (auto &[unused, recording] : queue->recordings)
      queue->retireLocked(recording);
    queue->recordings.clear();
    queue->freeRetiredLocked(UINT64_MAX);
  }
  qaic.qaicJitSemaphoreFree(queue->submitCounter);
  if (queue->collStream != nullptr)
    qaic.qaicJitStreamFree(queue->collStream);
  ctx->releaseQueue(queue);
  // `releaseBuffer` pools it. With no live queue that happens at once.
  if (queue->scratch != nullptr)
    ctx->releaseBuffer(queue->scratch, kScratchBytes);
  delete queue;
  return status;
}

M_driver_status_t M_driver_queue::ensureStreamLocked() {
  if (stream != nullptr)
    return M_DRIVER_STATUS_SUCCESS;
  if (DriverResult<QAicDevice *> dev = ctx->ensureJitDevice(); !dev)
    return dev.error();
  stream = ctx->stream;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::submit(
    uint32_t numCommandBuffers, QAicCommandBuffer *const *commandBuffers,
    QAicSemaphore *done, std::shared_ptr<const DragonflyCompletion> completion,
    const std::vector<QAicBuf *> &used, bool hostCopy) {
  QAicSemaphoreSignal_t signals[] = {
      {.sem = done, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = submitCounter, .op = QAIC_SEM_OP_INC, .operand = 1},
  };
  QAicSemaphoreSignalList_t signalList = {.count = 2, .semSignalList = signals};
  const QAICDriver &qaic = ctx->device.driver.qaic();
  std::lock_guard<std::mutex> lock(submitMutex);
  if (M_driver_status_t status = ensureStreamLocked();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  markDrainedLocked();
  QAicSemaphoreWait_t wait = {};
  QAicSemaphoreWaitList_t waitList = {.count = 1, .semWaitList = &wait};
  if (copyWait != nullptr)
    wait = {.sem = copyWait->sem, .check = QAIC_SEM_CHK_GE, .value = 1};
  QStatus status = qaic.qaicJitCommandBuffersSubmit(
      stream, numCommandBuffers, commandBuffers,
      copyWait != nullptr ? &waitList : nullptr, &signalList);
  if (status != QS_SUCCESS)
    return qStatusToMDriverStatus(status);
  ++numSubmitted;
  if (hostCopy) {
    inBandCopies.fetch_add(1, std::memory_order_relaxed);
    lastInBandCopy.store(numSubmitted, std::memory_order_release);
  } else {
    kernelLaunches.fetch_add(1, std::memory_order_relaxed);
  }
  completion->setSubmission(numSubmitted);
  graveyard->freeSome(kFreesPerSubmission);
  for (QAicBuf *buf : used)
    lastUse[buf] = numSubmitted;
  releaseHeldWaitsLocked();
  if (copyWait != nullptr)
    heldWaits.emplace_back(completion, std::move(copyWait));
  copyWait = nullptr;
  // Each entry holds a JIT semaphore, a finite device resource, and only a
  // queue copy, fill, sync or destroy empties the list. The queue's stream
  // finishes submissions in order, so the finished ones are at the front.
  std::lock_guard<std::mutex> pendingLock(pendingMutex);
  while (!pending.empty() && pending.front()->isDone().value_or(false))
    pending.pop_front();
  pending.push_back(std::move(completion));
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::waitIdle() {
  uint64_t target = 0;
  {
    std::lock_guard<std::mutex> lock(submitMutex);
    target = numSubmitted;
  }
  if (target == 0)
    return flushHostCopies(UINT64_MAX);

  M_driver_status_t status = waitForSubmission(target);
  if (status == M_DRIVER_STATUS_SUCCESS) {
    std::lock_guard<std::mutex> lock(recordingMutex);
    freeRetiredLocked(target);
  }
  if (status == M_DRIVER_STATUS_SUCCESS)
    status = flushHostCopies(UINT64_MAX);
  return status;
}

M_driver_status_t M_driver_queue::whileDrained(
    llvm::function_ref<M_driver_status_t(M_driver_status_t)> fn) {
  std::lock_guard<std::mutex> lock(submitMutex);
  M_driver_status_t status = waitForSubmission(numSubmitted);
  if (status == M_DRIVER_STATUS_SUCCESS)
    status = flushHostCopies(UINT64_MAX);
  return fn(status);
}

DriverResult<QAicStream *> M_driver_queue::collectiveStream() {
  if (collStream != nullptr)
    return collStream;
  if (DriverResult<QAicDevice *> dev = ctx->ensureJitDevice(); !dev)
    return tl::unexpected(dev.error());
  QAicJitStreamProperties_t streamProps = {};
  if (ctx->device.driver.qaic().qaicJitStreamCreate(
          ctx->jitDevice, &collStream, &streamProps) != QS_SUCCESS ||
      collStream == nullptr) {
    collStream = nullptr;
    return tl::unexpected(M_DRIVER_STATUS_BAD_QUEUE);
  }
  return collStream;
}

uint64_t M_driver_queue::kernelLaunchCount() {
  return kernelLaunches.load(std::memory_order_relaxed);
}

uint64_t M_driver_queue::inBandCopyCount() {
  return inBandCopies.load(std::memory_order_relaxed);
}

uint64_t M_driver_queue::submissionCount() {
  std::lock_guard<std::mutex> lock(submitMutex);
  return numSubmitted;
}

uint64_t M_driver_queue::completedCount() {
  QAicJitSemaphoreStatus_t semStatus = {};
  if (ctx->device.driver.qaic().qaicJitSemaphoreQuery(submitCounter,
                                                      &semStatus) != QS_SUCCESS)
    return 0;
  return semStatus.semValue;
}

void M_driver_queue::releaseHeldWaitsLocked() {
  while (!heldWaits.empty() &&
         heldWaits.front().first->isDone().value_or(false))
    heldWaits.pop_front();
}

void M_driver_queue::markDrainedLocked() {
  if (graveyard->numBuried() >= kMaxBuriedSemaphores)
    (void)waitForSubmission(numSubmitted);
  if (completedCount() >= numSubmitted)
    graveyard->markDrained();
}

M_driver_status_t
M_driver_queue::execute(M_driver_function_t function,
                        const M_driver_dragonfly_launch_t &launch, void **args,
                        const uint64_t *argSizes, uint32_t numArgs) {
  if (function == nullptr || function->runtimeBundle == nullptr ||
      function->runtimeBundle->context != ctx)
    return M_DRIVER_STATUS_BAD_FUNCTION;

  const uint32_t numCores = ctx->numCores;
  const uint64_t coreMask = launch.core_mask;
  // Every command-buffer batch has to include the master NSP (core 0).
  if ((coreMask & 1) == 0 || (numCores < 64 && coreMask >> numCores != 0))
    return M_DRIVER_STATUS_INVALID_ARG;

  // Thread mask of the i-th enabled core.
  auto threadMask = [&](uint32_t i) -> QAicThreadBitmap_t {
    uint32_t mask = launch.core_thread_masks ? launch.core_thread_masks[i]
                                             : launch.thread_mask;
    return mask == 0 ? ctx->allThreadsMask : mask;
  };
  const uint32_t numEnabledCores = llvm::popcount(coreMask);
  for (uint32_t i = 0; i < numEnabledCores; ++i) {
    if ((threadMask(i) & ~ctx->allThreadsMask) != 0)
      return M_DRIVER_STATUS_INVALID_ARG;
  }

  if (numArgs > 0 && (args == nullptr || argSizes == nullptr))
    return M_DRIVER_STATUS_INVALID_ARG;
  std::vector<QAicBufferDescriptor_t> descs;
  QAicBuf *dramBuf = nullptr;
  if (M_driver_status_t status = buildArgDescriptors(
          ctx, launch, args, argSizes, numArgs, numEnabledCores,
          [&] { return scratchBuffer(); }, descs, dramBuf);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  for (uint32_t i = 0; i < numEnabledCores; ++i) {
    if (!fitsMappingBudget(descs.data() + size_t{i} * numArgs, numArgs))
      return M_DRIVER_STATUS_MAPPING_BUDGET_EXCEEDED;
  }

  // Everything a recording bakes in. Inline bytes are copied into the command
  // buffer, so they're part of it too.
  std::vector<uint64_t> key;
  std::vector<QAicBuf *> keyBuffers;
  // The buffers the kernel may write.
  std::vector<QAicBuf *> written;
  key.reserve(3 + numEnabledCores + numArgs * (2 + 4 * numEnabledCores));
  key.push_back(reinterpret_cast<uint64_t>(function));
  key.push_back(coreMask);
  key.push_back(numArgs);
  for (uint32_t i = 0; i < numEnabledCores; ++i)
    key.push_back(threadMask(i));
  for (uint32_t arg = 0; arg < numArgs; ++arg) {
    key.push_back(argKind(launch, arg));
    if (argKind(launch, arg) == M_DRIVER_DRAGONFLY_ARG_KIND_INLINE) {
      key.push_back(argSizes[arg]);
      const auto *bytes = static_cast<const uint8_t *>(args[arg]);
      for (uint64_t off = 0; off < argSizes[arg]; off += sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, bytes + off,
                    std::min<uint64_t>(sizeof(word), argSizes[arg] - off));
        key.push_back(word);
      }
      continue;
    }
    for (uint32_t i = 0; i < numEnabledCores; ++i) {
      const QAicBufferDescriptor_t &desc = descs[size_t{i} * numArgs + arg];
      key.push_back(reinterpret_cast<uint64_t>(desc.buffer));
      key.push_back(desc.offset);
      key.push_back(desc.length);
      key.push_back(uint64_t{desc.residency} << 1 | desc.mapRule);
      keyBuffers.push_back(desc.buffer);
      if (argKind(launch, arg) != M_DRIVER_DRAGONFLY_ARG_KIND_BUFFER_READ_ONLY)
        written.push_back(desc.buffer);
    }
  }

  if (M_driver_status_t flushStatus = flushBeforeLaunch(written);
      flushStatus != M_DRIVER_STATUS_SUCCESS)
    return flushStatus;

  const QAICDriver &qaic = ctx->device.driver.qaic();
  QStatus status = QS_SUCCESS;

  std::lock_guard<std::mutex> recordingLock(recordingMutex);
  auto recorded = recordings.find(key);
  const bool isNew = recorded == recordings.end();
  // The stalls that `MapCount` prevents were measured on AI100 only,
  // so other parts count nothing.
  LaunchMaps newMaps;
  if (isNew && llvm::StringRef(ctx->device.arch) == "aic100")
    newMaps = mapCount.read(coreMask, descs, numArgs);
  const LaunchMaps &maps = isNew ? newMaps : recorded->second.maps;
  // The device rejects a deferred map of an on-chip buffer.
  const bool releasesMaps = dramBuf != nullptr && mapCount.wantsRelease(maps);
  const bool wasRecorded =
      !isNew && !recorded->second.commandBuffers[releasesMaps].empty();

  // One command buffer per core in `coreMask`.
  std::vector<QAicCommandBuffer *> commandBuffers(numCores, nullptr);
  auto releaseCommandBuffers = [&]() {
    for (QAicCommandBuffer *&commandBuffer : commandBuffers) {
      if (commandBuffer != nullptr) {
        qaic.qaicJitCommandBufferFree(commandBuffer);
        commandBuffer = nullptr;
      }
    }
  };
  uint32_t numActiveCUs = 0;
  for (uint32_t cuIdx = 0; !wasRecorded && cuIdx < numCores; ++cuIdx) {
    QAicComputeUnitBitMap cuBitmap = QAicComputeUnitBitMap{1} << cuIdx;
    if ((coreMask & cuBitmap) == 0) {
      continue;
    }
    QAicCommandBuffer *&commandBuffer = commandBuffers[numActiveCUs];
    status = qaic.qaicJitCommandBufferCreate(ctx->jitDevice, &cuBitmap,
                                             &commandBuffer);
    if (status != QS_SUCCESS) {
      releaseCommandBuffers();
      // todo - more descriptive error
      return qStatusToMDriverStatus(status);
    }

    status = qaic.qaicJitCommandBufferBegin(commandBuffer);
    if (status != QS_SUCCESS) {
      releaseCommandBuffers();
      // todo - more descriptive error
      return qStatusToMDriverStatus(status);
    }

    std::vector<QAicDescriptorIndex_t> argsDescIndexArray(numArgs, -1);
    for (uint32_t argId = 0; argId < numArgs; argId++) {
      if (argKind(launch, argId) == M_DRIVER_DRAGONFLY_ARG_KIND_INLINE)
        status = qaic.qaicJitCommandBufferPushLocalStorage(
            commandBuffer, inlineBytes(args[argId], argSizes[argId]),
            inlineSize(argSizes[argId]), &argsDescIndexArray[argId]);
      else
        status = qaic.qaicJitCommandBufferPushBufferDescriptor(
            commandBuffer, &descs[numActiveCUs * numArgs + argId],
            &argsDescIndexArray[argId]);
      if (status != QS_SUCCESS) {
        releaseCommandBuffers();
        // todo - more descriptive error
        return qStatusToMDriverStatus(status);
      }
    }
    if (releasesMaps) {
      // It comes last, so the kernel's own arguments keep their places.
      QAicBufferDescriptor_t release = placeholderDescriptor(dramBuf);
      status = qaic.qaicJitCommandBufferPushBufferDescriptor(
          commandBuffer, &release, &argsDescIndexArray.emplace_back(-1));
      if (status != QS_SUCCESS) {
        releaseCommandBuffers();
        return qStatusToMDriverStatus(status);
      }
    }

    // Describe function to be executed
    QAicDeviceExecutable *executable = function->executable;
    QAicDispatchParams_t dispatchParams = {
        .funcName = function->name.c_str(),
        .threadBitmap = threadMask(numActiveCUs),
        .argCount = static_cast<uint32_t>(argsDescIndexArray.size()),
        .argList = argsDescIndexArray.data(),
        .semWaitList = nullptr,
        .semSignalList = nullptr,
        .printName = function->name.c_str(),
    };
    status = qaic.qaicJitCommandBufferDispatch(commandBuffer, executable,
                                               &dispatchParams);
    if (status != QS_SUCCESS) {
      releaseCommandBuffers();
      // todo - more descriptive error
      return qStatusToMDriverStatus(status);
    }

    status = qaic.qaicJitCommandBufferEnd(commandBuffer);
    if (status != QS_SUCCESS) {
      releaseCommandBuffers();
      // todo - more descriptive error
      return qStatusToMDriverStatus(status);
    }

    if (ctx->logHandle && ctx->logHandle->enabled(QL_DEBUG)) {
      llvm::SmallString<1024> log;
      llvm::raw_svector_ostream logStream(log);
      logStream << "\n"
                << "command_buffer=" << commandBuffer << "\n"
                << "qid=" << ctx->device.qaicId() << "\n"
                << "core=" << cuIdx << "\n"
                << "thread_bitmap=" << threadMask(numActiveCUs) << "\n"
                << "function=" << function->name << "\n"
                << "function_id=" << function->name << "\n"
                << "argument_count=" << argsDescIndexArray.size() << "\n";
      for (uint32_t argId = 0; argId < numArgs; ++argId) {
        if (argKind(launch, argId) == M_DRIVER_DRAGONFLY_ARG_KIND_INLINE) {
          logStream << "arg[" << argId << "] scalar_size=" << argSizes[argId]
                    << "\n";
          continue;
        }
        const auto &desc = descs[numActiveCUs * numArgs + argId];
        logStream << "arg[" << argId << "] buffer=" << desc.buffer
                  << " offset=" << desc.offset << " length=" << desc.length
                  << " residency=" << desc.residency
                  << " map_rule=" << desc.mapRule
                  << " address_mode=" << desc.addrMode << "\n";
      }
      ctx->logHandle->write(QL_DEBUG, log);
    }
    ++numActiveCUs;
  } // for commandBuffers
  if (!wasRecorded)
    commandBuffers.resize(numActiveCUs);
  const std::vector<QAicCommandBuffer *> &toSubmit =
      wasRecorded ? recorded->second.commandBuffers[releasesMaps]
                  : commandBuffers;

  QAicSemaphore *sem = nullptr;
  status = qaic.qaicJitSemaphoreCreate(0, &sem);
  if (status != QS_SUCCESS) {
    releaseCommandBuffers();
    // todo - more descriptive error
    return qStatusToMDriverStatus(status);
  }
  M_driver_status_t submitStatus =
      submit(static_cast<uint32_t>(toSubmit.size()), toSubmit.data(), sem,
             std::make_shared<const DragonflyCompletion>(qaic, sem, graveyard),
             keyBuffers);
  // On failure nothing will signal `sem`, so it never reaches `pending`.
  if (submitStatus != M_DRIVER_STATUS_SUCCESS) {
    releaseCommandBuffers();
    return submitStatus;
  }
  mapCount.add(maps, releasesMaps);
  bool freeRetired = false;
  if (isNew) {
    if (recordings.size() >= kMaxRecordings) {
      for (auto &[unused, recording] : recordings)
        retireLocked(recording);
      recordings.clear();
      freeRetired = true;
    }
    recorded = recordings
                   .emplace(std::move(key), Recording{{},
                                                      std::move(keyBuffers),
                                                      function,
                                                      std::move(newMaps)})
                   .first;
  }
  if (!wasRecorded)
    recorded->second.commandBuffers[releasesMaps] = std::move(commandBuffers);
  // A queue driven only through events never synchronizes, so the retired
  // command buffers are also freed as it goes.
  if (!retired.empty() && ++submitsSinceFreeRetired >= kFreeRetiredInterval)
    freeRetired = true;
  if (freeRetired) {
    submitsSinceFreeRetired = 0;
    freeRetiredLocked(completedCount());
  }
  return M_DRIVER_STATUS_SUCCESS;
}

void M_driver_queue::retireLocked(Recording &recording) {
  for (std::vector<QAicCommandBuffer *> &set : recording.commandBuffers) {
    if (!set.empty())
      retired.push_back({std::move(set), submissionCount()});
  }
}

void M_driver_queue::freeRetiredLocked(uint64_t completed) {
  const QAICDriver &qaic = ctx->device.driver.qaic();
  size_t numFreed = std::erase_if(retired, [&](RetiredCommandBuffers &batch) {
    if (batch.submissions > completed)
      return false;
    for (QAicCommandBuffer *commandBuffer : batch.commandBuffers)
      qaic.qaicJitCommandBufferFree(commandBuffer);
    return true;
  });
  if (numFreed != 0)
    mapCount.dropUnused();
}

void M_driver_queue::retireRecordingsUsing(QAicBuf *buf) {
  std::lock_guard<std::mutex> lock(recordingMutex);
  std::erase_if(recordings, [&](auto &entry) {
    const std::vector<QAicBuf *> &buffers = entry.second.buffers;
    if (std::find(buffers.begin(), buffers.end(), buf) == buffers.end())
      return false;
    retireLocked(entry.second);
    return true;
  });
  mapCount.forget(buf);
  freeRetiredLocked(completedCount());
}

void M_driver_queue::retireRecordingsFor(M_driver_function_t function) {
  std::lock_guard<std::mutex> lock(recordingMutex);
  std::erase_if(recordings, [&](auto &entry) {
    if (entry.second.function != function)
      return false;
    retireLocked(entry.second);
    return true;
  });
  freeRetiredLocked(completedCount());
}

std::shared_ptr<const DragonflyCompletion> M_driver_queue::latestPending() {
  std::lock_guard<std::mutex> lock(pendingMutex);
  while (!pending.empty() && pending.front()->isDone().value_or(false))
    pending.pop_front();
  return pending.empty() ? nullptr : pending.back();
}

M_driver_status_t M_driver_queue::synchronize() {
  M_driver_status_t status = M_DRIVER_STATUS_SUCCESS;
  // Waits outside the lock, on a snapshot, so other threads still see this
  // work as pending until it's done. Dispatches added meanwhile are later work.
  std::deque<std::shared_ptr<const DragonflyCompletion>> toWait;
  uint64_t target = 0;
  {
    std::lock_guard<std::mutex> lock(submitMutex);
    target = numSubmitted;
  }
  {
    std::lock_guard<std::mutex> lock(pendingMutex);
    toWait = pending;
  }
  // After a kernel fault, a wait on the faulted dispatch's own semaphore never
  // returns, but a wait on the submission counter fails.
  status = waitForSubmission(target);
  // Drop everything waited on, finished or not, so a dispatch that never
  // signals can't wedge later syncs. The snapshot is in `pending`'s order, so
  // whatever another sync hasn't already dropped is still at the front.
  {
    std::lock_guard<std::mutex> lock(pendingMutex);
    for (const std::shared_ptr<const DragonflyCompletion> &completion : toWait)
      if (!pending.empty() && pending.front() == completion)
        pending.pop_front();
  }
  {
    std::lock_guard<std::mutex> lock(recordingMutex);
    freeRetiredLocked(completedCount());
  }
  {
    std::lock_guard<std::mutex> lock(submitMutex);
    markDrainedLocked();
  }
  graveyard->freeSome(kFreesPerSubmission);
  // Every dispatch is done, so the deferred copies land without waiting.
  M_driver_status_t flushStatus = flushHostCopies(UINT64_MAX);
  return status != M_DRIVER_STATUS_SUCCESS ? status : flushStatus;
}

bool M_driver_queue::asyncHostCopies() {
  static const bool enabled = [] {
    const char *env = std::getenv("QAIC_ASYNC_D2H");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

bool M_driver_queue::inBandHostCopies() { return asyncHostCopies(); }

M_driver_status_t M_driver_queue::submitHostCopy(QAicBuf *buf, uint64_t offset,
                                                 void *host, uint64_t size,
                                                 QDirection dir) {
  DriverResult<QAicDevice *> dev = ctx->ensureJitDevice();
  if (!dev)
    return dev.error();
  const QAICDriver &qaic = ctx->device.driver.qaic();
  // A copy command runs on the master NSP, alone in its command buffer.
  QAicComputeUnitBitMap masterCore = 1;
  QAicCommandBuffer *commandBuffer = nullptr;
  if (QStatus status =
          qaic.qaicJitCommandBufferCreate(*dev, &masterCore, &commandBuffer);
      status != QS_SUCCESS)
    return qStatusToMDriverStatus(status);
  QAicCopyBufferParams_t params = {
      .deviceBuffer = buf,
      .hostBuffer = {.size = static_cast<size_t>(size),
                     .data = static_cast<uint8_t *>(host)},
      .dir = dir,
      .devBufOffset = offset,
  };
  QAicSemaphore *sem = nullptr;
  QStatus status = qaic.qaicJitCommandBufferBegin(commandBuffer);
  if (status == QS_SUCCESS)
    status = qaic.qaicJitCommandBufferCopyBuffer(commandBuffer, &params);
  if (status == QS_SUCCESS)
    status = qaic.qaicJitCommandBufferEnd(commandBuffer);
  if (status == QS_SUCCESS)
    status = qaic.qaicJitSemaphoreCreate(0, &sem);
  if (status != QS_SUCCESS) {
    qaic.qaicJitCommandBufferFree(commandBuffer);
    return qStatusToMDriverStatus(status);
  }

  std::lock_guard<std::mutex> recordingLock(recordingMutex);
  // On failure nothing will signal `sem`, so it never reaches `pending`.
  if (M_driver_status_t submitStatus = submit(
          1, &commandBuffer, sem,
          std::make_shared<const DragonflyCompletion>(qaic, sem, graveyard),
          {buf}, /*hostCopy=*/true);
      submitStatus != M_DRIVER_STATUS_SUCCESS) {
    qaic.qaicJitCommandBufferFree(commandBuffer);
    return submitStatus;
  }
  // The command buffer is freed once the copy has finished, like a replaced
  // recording's.
  retired.push_back({{commandBuffer}, submissionCount()});
  if (++submitsSinceFreeRetired >= kFreeRetiredInterval) {
    submitsSinceFreeRetired = 0;
    freeRetiredLocked(completedCount());
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::waitForInBandCopies() {
  return waitForSubmission(lastInBandCopy.load(std::memory_order_acquire));
}

std::vector<std::pair<M_driver_queue *, uint64_t>>
M_driver_queue::unfinishedInBandCopies() {
  std::vector<std::pair<M_driver_queue *, uint64_t>> unfinished;
  LiveQueues &live = liveQueues();
  std::lock_guard<std::mutex> lock(live.mutex);
  for (M_driver_queue *queue : live.queues) {
    uint64_t last = queue->lastInBandCopy.load(std::memory_order_acquire);
    if (last != 0 && queue->completedCount() < last)
      unfinished.emplace_back(queue, last);
  }
  return unfinished;
}

M_driver_status_t M_driver_queue::waitForSubmission(uint64_t n) {
  if (n == 0 || completedCount() >= n)
    return M_DRIVER_STATUS_SUCCESS;
  QAicSemaphoreWait_t wait = {
      .sem = submitCounter,
      .check = QAIC_SEM_CHK_GE,
      .value = n,
  };
  // Timeout must be nullptr; the API rejects any other value.
  return qStatusToMDriverStatus(
      ctx->device.driver.qaic().qaicJitSemaphoreWaitTimeout(&wait, nullptr));
}

M_driver_status_t M_driver_queue::waitForBufferIdle(QAicBuf *buf) {
  uint64_t last = 0;
  {
    std::lock_guard<std::mutex> lock(submitMutex);
    auto it = lastUse.find(buf);
    if (it == lastUse.end())
      return M_DRIVER_STATUS_SUCCESS;
    last = it->second;
  }
  return waitForSubmission(last);
}

M_driver_status_t M_driver_queue::deferCopyToHost(QAicBuf *buf, uint64_t offset,
                                                  void *dst, uint64_t size) {
  uint64_t submission = 0;
  {
    std::lock_guard<std::mutex> lock(submitMutex);
    submission = numSubmitted;
  }
  std::lock_guard<std::mutex> lock(hostCopyMutex);
  hostCopies.push_back({buf, offset, size, dst, submission, ++lastHostCopySeq});
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::flushHostCopies(uint64_t upto) {
  std::lock_guard<std::mutex> lock(hostCopyMutex);
  return flushHostCopiesLocked(upto);
}

M_driver_status_t M_driver_queue::flushHostCopiesLocked(uint64_t upto) {
  const QAICDriver &qaic = ctx->device.driver.qaic();
  while (!hostCopies.empty() && hostCopies.front().seq <= upto) {
    const DeferredHostCopy copy = hostCopies.front();
    hostCopies.pop_front();
    if (M_driver_status_t status = waitForSubmission(copy.submission);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
    QData host = {};
    host.size = static_cast<size_t>(copy.size);
    host.data = static_cast<uint8_t *>(copy.dst);
    if (QStatus status = qaic.qaicJitDeviceBufferCopy(
            copy.buf, &host, Q_DIR_FROM_DEV, copy.offset);
        status != QS_SUCCESS)
      return qStatusToMDriverStatus(status);
  }
  return M_DRIVER_STATUS_SUCCESS;
}

bool M_driver_queue::touches(const DeferredHostCopy &copy,
                             const std::vector<QAicBuf *> &bufs,
                             const void *hostPtr, uint64_t hostSize) {
  const auto hostBegin = reinterpret_cast<uintptr_t>(hostPtr);
  const auto dstBegin = reinterpret_cast<uintptr_t>(copy.dst);
  const bool writesHost = hostSize != 0 && dstBegin < hostBegin + hostSize &&
                          hostBegin < dstBegin + copy.size;
  return writesHost ||
         std::find(bufs.begin(), bufs.end(), copy.buf) != bufs.end();
}

M_driver_status_t
M_driver_queue::flushHostCopiesTouching(const std::vector<QAicBuf *> &bufs,
                                        const void *hostPtr,
                                        uint64_t hostSize) {
  std::lock_guard<std::mutex> lock(hostCopyMutex);
  uint64_t upto = 0;
  for (const DeferredHostCopy &copy : hostCopies)
    if (touches(copy, bufs, hostPtr, hostSize))
      upto = copy.seq;
  return upto == 0 ? M_DRIVER_STATUS_SUCCESS : flushHostCopiesLocked(upto);
}

M_driver_status_t M_driver_queue::flushOrDropHostCopiesTouching(
    const std::vector<QAicBuf *> &bufs, const void *hostPtr,
    uint64_t hostSize) {
  M_driver_status_t status = flushHostCopiesTouching(bufs, hostPtr, hostSize);
  if (status != M_DRIVER_STATUS_SUCCESS) {
    std::lock_guard<std::mutex> lock(hostCopyMutex);
    std::erase_if(hostCopies, [&](const DeferredHostCopy &copy) {
      return touches(copy, bufs, hostPtr, hostSize);
    });
  }
  return status;
}

M_driver_status_t M_driver_queue::flushOrDropHostCopiesInto(const void *hostPtr,
                                                            uint64_t hostSize) {
  LiveQueues &live = liveQueues();
  std::lock_guard<std::mutex> lock(live.mutex);
  M_driver_status_t status = M_DRIVER_STATUS_SUCCESS;
  for (M_driver_queue *queue : live.queues) {
    M_driver_status_t queueStatus =
        queue->flushOrDropHostCopiesTouching({}, hostPtr, hostSize);
    if (status == M_DRIVER_STATUS_SUCCESS)
      status = queueStatus;
  }
  return status;
}

uint64_t M_driver_queue::hostCopyPosition() {
  std::lock_guard<std::mutex> lock(hostCopyMutex);
  return lastHostCopySeq;
}

M_driver_status_t
M_driver_queue::flushBeforeLaunch(const std::vector<QAicBuf *> &written) {
  if (!asyncHostCopies())
    return M_DRIVER_STATUS_SUCCESS;
  return flushHostCopiesTouching(written);
}

M_driver_status_t M_driver_queue::copyFromQueue(
    M_driver_queue *src, QAicBuf *srcBuf, uint64_t srcOffset, QAicBuf *dstBuf,
    uint64_t dstOffset, uint64_t size, uint64_t *srcSubmissions) {
  if (src == nullptr || src == this)
    return M_DRIVER_STATUS_INVALID_ARG;
  // A deferred copy of the destination's old contents lands first.
  if (M_driver_status_t status = flushHostCopiesTouching({dstBuf});
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  const QAICDriver &qaic = ctx->device.driver.qaic();
  QAicSemaphore *srcDone = nullptr;
  QAicSemaphore *dstDone = nullptr;
  if (qaic.qaicJitSemaphoreCreate(0, &srcDone) != QS_SUCCESS)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (qaic.qaicJitSemaphoreCreate(0, &dstDone) != QS_SUCCESS) {
    qaic.qaicJitSemaphoreFree(srcDone);
    return M_DRIVER_STATUS_BAD_QUEUE;
  }
  // Both go to this queue's graveyard: its counter is the last entry of the
  // copy's signal list.
  auto srcCompletion =
      std::make_shared<const DragonflyCompletion>(qaic, srcDone, graveyard);
  auto dstCompletion =
      std::make_shared<const DragonflyCompletion>(qaic, dstDone, graveyard);

  std::scoped_lock<std::mutex, std::mutex> lock(src->submitMutex, submitMutex);
  if (M_driver_status_t status = src->ensureStreamLocked();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  if (M_driver_status_t status = ensureStreamLocked();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  // The completion semaphores first and the submission counters last, the
  // same order a dispatch signals them in.
  QAicSemaphoreSignal_t signals[] = {
      {.sem = srcDone, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = dstDone, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = src->submitCounter, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = submitCounter, .op = QAIC_SEM_OP_INC, .operand = 1},
  };
  QAicSemaphoreSignalList_t signalList = {.count = 4, .semSignalList = signals};
  // Each queue's latest outstanding submission covers its earlier ones, so
  // waiting for both keeps each counter's bumps in submission order.
  std::shared_ptr<const DragonflyCompletion> srcLatest = src->latestPending();
  std::shared_ptr<const DragonflyCompletion> dstLatest = latestPending();
  QAicSemaphoreWait_t waits[2] = {};
  uint32_t numWaits = 0;
  for (const std::shared_ptr<const DragonflyCompletion> &latest :
       {srcLatest, dstLatest})
    if (latest != nullptr)
      waits[numWaits++] = {
          .sem = latest->sem, .check = QAIC_SEM_CHK_GE, .value = 1};
  QAicSemaphoreWaitList_t waitList = {.count = numWaits, .semWaitList = waits};
  if (QStatus status = qaic.qaicJitD2DBufferCopy(
          src->stream, stream, srcBuf, srcOffset, dstBuf, dstOffset,
          QAIC_UINT8_TYPE, size, numWaits > 0 ? &waitList : nullptr,
          &signalList);
      status != QS_SUCCESS)
    return qStatusToMDriverStatus(status);

  auto commit = [](M_driver_queue &q, QAicBuf *buf,
                   std::shared_ptr<const DragonflyCompletion> completion,
                   std::shared_ptr<const DragonflyCompletion> waited) {
    q.lastUse[buf] = ++q.numSubmitted;
    completion->setSubmission(q.numSubmitted);
    q.releaseHeldWaitsLocked();
    // The copy waited for `waited`, which covers any earlier `copyWait`.
    if (waited != nullptr)
      q.heldWaits.emplace_back(completion, std::move(waited));
    q.copyWait = completion;
    std::lock_guard<std::mutex> pendingLock(q.pendingMutex);
    while (!q.pending.empty() && q.pending.front()->isDone().value_or(false))
      q.pending.pop_front();
    q.pending.push_back(std::move(completion));
  };
  commit(*src, srcBuf, std::move(srcCompletion), std::move(srcLatest));
  commit(*this, dstBuf, std::move(dstCompletion), std::move(dstLatest));
  if (srcSubmissions != nullptr)
    *srcSubmissions = src->numSubmitted;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_queue::submitCollective(const std::vector<QAicBuf *> &read,
                                 const std::vector<QAicBuf *> &written,
                                 const CollectiveLaunch &launch) {
  // A deferred copy of a buffer's old contents lands before the collective
  // overwrites it.
  if (M_driver_status_t status = flushBeforeLaunch(written);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  const QAICDriver &qaic = ctx->device.driver.qaic();
  QAicSemaphore *done = nullptr;
  if (qaic.qaicJitSemaphoreCreate(0, &done) != QS_SUCCESS)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  auto completion =
      std::make_shared<const DragonflyCompletion>(qaic, done, graveyard);

  std::lock_guard<std::mutex> lock(submitMutex);
  if (M_driver_status_t status = ensureStreamLocked();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  DriverResult<QAicStream *> coll = collectiveStream();
  if (!coll)
    return coll.error();
  markDrainedLocked();
  // The collective stream doesn't follow the queue's stream, so the
  // collective waits for the latest outstanding submission, which finishes
  // after every earlier one. Not for `submitCounter`: a copy between SoCs
  // raises that counter from the other SoC's scheduler thread, and the
  // runtime decides that a wait is met from its own count of the raises it
  // has dispatched, which it updates without a lock. One lost update leaves
  // a counter wait unmet for good. A completion semaphore has one signaler.
  std::shared_ptr<const DragonflyCompletion> latest = latestPending();
  QAicSemaphoreWait_t wait = {};
  QAicSemaphoreWaitList_t waitList = {.count = 1, .semWaitList = &wait};
  if (latest != nullptr)
    wait = {.sem = latest->sem, .check = QAIC_SEM_CHK_GE, .value = 1};
  // The completion semaphore first and the submission counter last, the same
  // order a dispatch signals them in.
  QAicSemaphoreSignal_t signals[] = {
      {.sem = done, .op = QAIC_SEM_OP_INC, .operand = 1},
      {.sem = submitCounter, .op = QAIC_SEM_OP_INC, .operand = 1},
  };
  QAicSemaphoreSignalList_t signalList = {.count = 2, .semSignalList = signals};
  if (QStatus status = launch(
          qaic, *coll, latest != nullptr ? &waitList : nullptr, &signalList);
      status != QS_SUCCESS)
    return qStatusToMDriverStatus(status);

  ++numSubmitted;
  completion->setSubmission(numSubmitted);
  graveyard->freeSome(kFreesPerSubmission);
  for (QAicBuf *buf : read)
    lastUse[buf] = numSubmitted;
  for (QAicBuf *buf : written)
    lastUse[buf] = numSubmitted;
  releaseHeldWaitsLocked();
  if (latest != nullptr)
    heldWaits.emplace_back(completion, std::move(latest));
  // The collective's wait covers any copy the next submission was waiting
  // for, so the next submission waits for the collective instead.
  if (copyWait != nullptr)
    heldWaits.emplace_back(completion, std::move(copyWait));
  copyWait = completion;
  std::lock_guard<std::mutex> pendingLock(pendingMutex);
  while (!pending.empty() && pending.front()->isDone().value_or(false))
    pending.pop_front();
  pending.push_back(std::move(completion));
  return M_DRIVER_STATUS_SUCCESS;
}

DriverResult<QAicBuf *> M_driver_queue::scratchBuffer() {
  std::lock_guard<std::mutex> lock(scratchMutex);
  if (scratch != nullptr)
    return scratch;
  // Its buffer goes back to the context's pool when the queue is destroyed.
  if ((scratch = ctx->takePooledBuffer(kScratchBytes)) != nullptr)
    return scratch;
  DriverResult<QAicDevice *> dev = ctx->ensureJitDevice();
  if (!dev)
    return tl::unexpected(dev.error());
  QAicBufSpec_t spec = {};
  spec.type = QAIC_BUFFER_TYPE_DEV_DDR;
  spec.ioType = QAIC_DEV_BUF_IO_RW;
  spec.size = M_driver_context::sizeClass(kScratchBytes);
  spec.align = kDeviceBufferAlign;
  spec.computeUnitBitMap = ~0ULL;
  if (ctx->device.driver.qaic().qaicJitDeviceBufferAlloc(
          *dev, &spec, &scratch) != QS_SUCCESS) {
    scratch = nullptr;
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  }
  return scratch;
}

M_driver_status_t M_driver_queue::fenceAfter(M_driver_queue *other) {
  // Queues on one SoC share its stream, which already orders them.
  if (other == this || other->ctx->device.qaicId() == ctx->device.qaicId())
    return M_DRIVER_STATUS_SUCCESS;
  {
    std::scoped_lock<std::mutex, std::mutex> lock(other->submitMutex,
                                                  submitMutex);
    // Nothing queued on `other` since the last fence after it.
    auto it = fencedFrom.find(other->link);
    if (other->numSubmitted == 0 ||
        (it != fencedFrom.end() && it->second == other->numSubmitted))
      return M_DRIVER_STATUS_SUCCESS;
  }
  // A small copy between the two SoCs' scratch buffers
  // is ordered on both streams.
  DriverResult<QAicBuf *> srcScratch = other->scratchBuffer();
  if (!srcScratch)
    return srcScratch.error();
  DriverResult<QAicBuf *> dstScratch = scratchBuffer();
  if (!dstScratch)
    return dstScratch.error();
  // The count at the fence, since `other` may submit more before the lock
  // below.
  uint64_t fenced = 0;
  if (M_driver_status_t status = copyFromQueue(
          other, *srcScratch, 0, *dstScratch, 0, kScratchBytes, &fenced);
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  std::lock_guard<std::mutex> lock(submitMutex);
  std::erase_if(fencedFrom,
                [](const auto &entry) { return entry.first.expired(); });
  uint64_t &last = fencedFrom[other->link];
  last = std::max(last, fenced);
  return M_DRIVER_STATUS_SUCCESS;
}
