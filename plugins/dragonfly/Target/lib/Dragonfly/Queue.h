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

#ifndef TARGET_LIB_DRAGONFLY_QUEUE_H
#define TARGET_LIB_DRAGONFLY_QUEUE_H

#include "Context.h"
#include "Error.h"
#include "HAL/M_driver_queue.h"
#include "M_driver_dragonfly_queue.h"
#include "MapCount.h"
#include "Memory.h"
#include "QAICDriver.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace M::Driver;

// A queue submits on its SoC's one functional stream, borrowed from the
// context (see `M_driver_context::claimQueue`).
struct M_driver_queue {
  M_driver_context *ctx = nullptr;
  QAicStream *stream = nullptr;
  // Incremented by every submission on `stream`, in submission order.
  QAicSemaphore *submitCounter = nullptr;
  // Handed to the events recorded on this queue.
  std::shared_ptr<DragonflyQueueLink> link;
  // Frees the semaphores of this queue's completions once the device is done
  // with them. Completions share it, so it outlives the queue if they do.
  std::shared_ptr<DragonflySemaphoreGraveyard> graveyard;

  [[nodiscard]] static DriverResult<M_driver_queue_t>
  create(M_driver_context_t context);

  static M_driver_status_t destroy(M_driver_context_t context,
                                   M_driver_queue_t queue);

  explicit M_driver_queue(M_driver_context *context) : ctx(context) {}

  M_driver_status_t execute(M_driver_function_t function,
                            const M_driver_dragonfly_launch_t &launch,
                            void **args, const uint64_t *argSizes,
                            uint32_t numArgs);

  // Blocks until every dispatch submitted on this queue has completed.
  M_driver_status_t synchronize();

  // Blocks until every submission so far has completed, without touching the
  // pending list, so the context-level copies and fills can call it from any
  // thread.
  //
  // A dispatch that faults without firing its signal list leaves
  // `submitCounter` short of `numSubmitted` for good, so from then on every
  // call fails at the JIT device's system timeout until the queue is
  // destroyed. `synchronize` recovers because it drops its pending list. It
  // isn't resynced to the counter's value here because a dispatch that only
  // timed out may still signal later, and the resynced target would then let a
  // later wait return before its own work finished.
  M_driver_status_t waitIdle();

  // Waits for every submission so far to finish and lands the deferred host
  // copies, then calls `fn` with the wait's status and returns its result.
  // Submits on this queue block until `fn` returns.
  M_driver_status_t
  whileDrained(llvm::function_ref<M_driver_status_t(M_driver_status_t)> fn);

  // Submissions made on this queue so far.
  uint64_t submissionCount();

  // Command-buffer batches submitted by every queue in the process.
  static uint64_t kernelLaunchCount();
  // In-band host copies submitted by every queue in the process.
  static uint64_t inBandCopyCount();
  // Submissions the device has finished, as `submitCounter` reads now.
  uint64_t completedCount();

  // Drop the recorded launches that map `buf` or run `function`. Their
  // command buffers are freed once every submission so far has finished, at
  // once if it already has.
  void retireRecordingsUsing(QAicBuf *buf);
  void retireRecordingsFor(M_driver_function_t function);

  // The stream this queue's collectives run on, created on first use. QCCL
  // needs a stream of its own, and created after the queue's first submit the
  // queue's stream stays the device's functional one.
  DriverResult<QAicStream *> collectiveStream();

  // The latest dispatch still outstanding, or null when all have finished.
  std::shared_ptr<const DragonflyCompletion> latestPending();

  // Whether host copies are stream-ordered. On unless QAIC_ASYNC_D2H is 0.
  static bool asyncHostCopies();

  // Whether a copy between pinned host memory and a device buffer is a copy
  // command on the queue's stream. Follows `asyncHostCopies`.
  static bool inBandHostCopies();
  // Enqueues a copy of `size` bytes between the pinned memory at `host` and
  // `offset` in `buf`, in direction `dir`, after the work submitted so far.
  // The queue's later submissions start after it, and it counts as a
  // submission that uses `buf`, so syncs and events cover it. Nothing waits
  // on the host. The device reads or writes `host` until the copy finishes.
  M_driver_status_t submitHostCopy(QAicBuf *buf, uint64_t offset, void *host,
                                   uint64_t size, QDirection dir);
  // Blocks until the in-band host copies submitted so far have finished.
  M_driver_status_t waitForInBandCopies();
  // The in-band host copies each live queue hasn't finished, as the queue and
  // the submission count that covers them.
  static std::vector<std::pair<M_driver_queue *, uint64_t>>
  unfinishedInBandCopies();

  // Copies `size` bytes at `offset` in `buf` into the pinned memory at `dst`
  // after the work submitted so far. The copy lands by the next `synchronize`,
  // an event recorded after it, or a host write that touches either side.
  M_driver_status_t deferCopyToHost(QAicBuf *buf, uint64_t offset, void *dst,
                                    uint64_t size);
  // Lands the deferred copies up to and including sequence number `upto`. A
  // copy that fails is dropped, so it fails only one flush.
  M_driver_status_t flushHostCopies(uint64_t upto);
  // Lands the deferred copies that read one of `bufs` or write into
  // [hostPtr, hostPtr + hostSize), and every one before them.
  M_driver_status_t flushHostCopiesTouching(const std::vector<QAicBuf *> &bufs,
                                            const void *hostPtr = nullptr,
                                            uint64_t hostSize = 0);
  // Like `flushHostCopiesTouching`, but on a failure drops the copies that
  // touch the memory, for memory about to be freed.
  M_driver_status_t
  flushOrDropHostCopiesTouching(const std::vector<QAicBuf *> &bufs,
                                const void *hostPtr = nullptr,
                                uint64_t hostSize = 0);
  // `flushOrDropHostCopiesTouching` on every live queue, since any SoC's queue
  // may defer a copy into pinned memory.
  static M_driver_status_t flushOrDropHostCopiesInto(const void *hostPtr,
                                                     uint64_t hostSize);
  // The sequence number of the latest deferred copy.
  uint64_t hostCopyPosition();

  // Blocks until the submissions that map `buf` so far have finished.
  M_driver_status_t waitForBufferIdle(QAicBuf *buf);

  // Copies `size` bytes from `srcBuf` on `src`'s SoC to `dstBuf` on this
  // queue's SoC. The copy starts after the work queued on both queues so far,
  // and their later submissions start after it. On success, `srcSubmissions`
  // gets `src`'s submission count with the copy included.
  M_driver_status_t copyFromQueue(M_driver_queue *src, QAicBuf *srcBuf,
                                  uint64_t srcOffset, QAicBuf *dstBuf,
                                  uint64_t dstOffset, uint64_t size,
                                  uint64_t *srcSubmissions = nullptr);
  // Orders this queue's later work after the work queued on `other` so far.
  M_driver_status_t fenceAfter(M_driver_queue *other);

  // Enqueues a collective that `launch` issues on the collective stream with
  // the wait and signal lists it's given. The collective starts after the
  // work submitted so far, the queue's later submissions start after it, and
  // it counts as a submission that uses `read` and `written`, so syncs,
  // events and host copies cover it. Nothing waits on the host.
  using CollectiveLaunch = std::function<QStatus(
      const QAICDriver &, QAicStream *, const QAicSemaphoreWaitList_t *,
      const QAicSemaphoreSignalList_t *)>;
  M_driver_status_t submitCollective(const std::vector<QAicBuf *> &read,
                                     const std::vector<QAicBuf *> &written,
                                     const CollectiveLaunch &launch);

  // Serve drives one queue from several threads at once (launches, host
  // copies, collectives, events), so `pending` needs its own lock.
  std::mutex pendingMutex;
  // This queue's dispatches since the last `synchronize()`, oldest first.
  // Finished ones at the front are dropped as new dispatches are added.
  // Guarded by `pendingMutex`.
  std::deque<std::shared_ptr<const DragonflyCompletion>> pending;

private:
  // Submits on `stream`; on completion the device increments `done`, then
  // `submitCounter`. On success `completion`, which waits on `done`, joins
  // `pending` under the same lock as the submit, so `pending` stays in
  // submission order across threads. `hostCopy` marks an in-band host copy.
  M_driver_status_t
  submit(uint32_t numCommandBuffers, QAicCommandBuffer *const *commandBuffers,
         QAicSemaphore *done,
         std::shared_ptr<const DragonflyCompletion> completion,
         const std::vector<QAicBuf *> &used, bool hostCopy = false);

  // Blocks until the first `n` submissions have finished.
  M_driver_status_t waitForSubmission(uint64_t n);
  // Lands the deferred copies that read a buffer the launch may write.
  M_driver_status_t flushBeforeLaunch(const std::vector<QAicBuf *> &written);
  // Borrows the SoC's stream for the first submit. Caller holds `submitMutex`.
  M_driver_status_t ensureStreamLocked();

  // Taken before `pendingMutex` when both are held.
  std::mutex submitMutex;
  // Guarded by `submitMutex`.
  uint64_t numSubmitted = 0;
  // The last submission that maps each buffer. Guarded by `submitMutex`.
  std::unordered_map<QAicBuf *, uint64_t> lastUse;
  // The submission count at the latest in-band host copy. Written under
  // `submitMutex`.
  std::atomic<uint64_t> lastInBandCopy{0};
  // The copy between SoCs the next submission waits for, so that it can't
  // finish, and bump `submitCounter`, ahead of the copy. Guarded by
  // `submitMutex`.
  std::shared_ptr<const DragonflyCompletion> copyWait;
  // The completions submissions wait for on the device, each paired with the
  // completion of the submission that waits and kept until that one reads
  // done. The submission counter can't tell: it can pass a submission that
  // hasn't started. Guarded by `submitMutex`, in submission order.
  std::deque<std::pair<std::shared_ptr<const DragonflyCompletion>,
                       std::shared_ptr<const DragonflyCompletion>>>
      heldWaits;
  // Caller holds `submitMutex`.
  void releaseHeldWaitsLocked();
  // Marks the graveyard's semaphores safe to free if every submission so far
  // has finished. A queue that never drains would keep them all, so past
  // `kMaxBuriedSemaphores` it waits for a drain first. Caller holds
  // `submitMutex`, so no submission is made in between.
  void markDrainedLocked();
  static constexpr size_t kMaxBuriedSemaphores = 4096;
  // About two per submission are buried, so this keeps up.
  static constexpr size_t kFreesPerSubmission = 4;
  // The submission count, fence included, of each queue this one last fenced
  // after. Keyed on the queue's link, which a later queue never shares.
  // Guarded by `submitMutex`.
  std::map<std::weak_ptr<DragonflyQueueLink>, uint64_t, std::owner_less<>>
      fencedFrom;
  // Taken before `recordingMutex` and `submitMutex`,
  // since taking a pooled buffer can retire this queue's recordings.
  std::mutex scratchMutex;
  // A small buffer the fences between SoCs copy, created on first use.
  // A launch with no buffer to borrow names it in its descriptors.
  // Guarded by `scratchMutex`.
  QAicBuf *scratch = nullptr;
  DriverResult<QAicBuf *> scratchBuffer();

  struct DeferredHostCopy {
    QAicBuf *buf;
    uint64_t offset;
    uint64_t size;
    void *dst;
    // Lands once the first `submission` submissions have finished.
    uint64_t submission;
    uint64_t seq;
  };
  // Caller holds `hostCopyMutex`.
  M_driver_status_t flushHostCopiesLocked(uint64_t upto);
  static bool touches(const DeferredHostCopy &copy,
                      const std::vector<QAicBuf *> &bufs, const void *hostPtr,
                      uint64_t hostSize);
  std::mutex hostCopyMutex;
  // Guarded by `hostCopyMutex`, oldest first.
  std::deque<DeferredHostCopy> hostCopies;
  uint64_t lastHostCopySeq = 0;

  // Guarded by `submitMutex`.
  QAicStream *collStream = nullptr;

  // A launch's command buffers, resubmitted whenever a later launch has the
  // same function, cores, thread masks, descriptors and inline bytes.
  struct Recording {
    // Without and with a descriptor that releases the maps so far.
    // Either is empty until a launch needs it.
    std::array<std::vector<QAicCommandBuffer *>, 2> commandBuffers;
    // The buffers its descriptors map.
    std::vector<QAicBuf *> buffers;
    M_driver_function_t function;
    LaunchMaps maps;
  };
  struct RetiredCommandBuffers {
    std::vector<QAicCommandBuffer *> commandBuffers;
    // Every submission that used them is among the first `submissions`.
    uint64_t submissions;
  };
  // Caller holds `recordingMutex`.
  void retireLocked(Recording &recording);
  void freeRetiredLocked(uint64_t completed);

  static constexpr size_t kMaxRecordings = 4096;
  // Launches between frees of the retired command buffers the queue has
  // passed.
  static constexpr uint32_t kFreeRetiredInterval = 32;
  // Held from lookup through submit, so a retired recording's last
  // submission is counted before it's retired. Taken before `submitMutex`.
  std::mutex recordingMutex;
  // Guarded by `recordingMutex`.
  std::map<std::vector<uint64_t>, Recording> recordings;
  MapCount mapCount{ctx->keepsMaps};
  std::vector<RetiredCommandBuffers> retired;
  uint32_t submitsSinceFreeRetired = 0;
};

#endif // TARGET_LIB_DRAGONFLY_QUEUE_H
