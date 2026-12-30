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

#ifndef TARGET_LIB_DRAGONFLY_CONTEXT_H
#define TARGET_LIB_DRAGONFLY_CONTEXT_H

#include "AddressRegistry.h"
#include "Device.h"
#include "Error.h"
#include "HAL/M_driver_context.h"

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Holds a queue's completion semaphores after their last owner lets go, until
// the device is done with them. A submission signals its completion semaphore
// first and a submission counter last, so a semaphore the host sees signaled
// may still be in the device's signal list; freeing it then lets the SDK
// reuse it under that list, and a SoC stops making progress (DRIV-693).
//
// A graveyard holds only semaphores whose signal list ends with its queue's
// counter, and frees them only once that counter has reached the queue's
// submission count. The counter alone can't vouch for one submission: work
// that waits on a completion semaphore can finish, and bump the counter,
// before the submission it waited on does. Once every submission has bumped
// it, though, every one of those lists is done.
struct DragonflySemaphoreGraveyard {
  explicit DragonflySemaphoreGraveyard(const QAICDriver &qaic) : qaic(qaic) {}
  ~DragonflySemaphoreGraveyard();
  DragonflySemaphoreGraveyard(const DragonflySemaphoreGraveyard &) = delete;
  DragonflySemaphoreGraveyard &
  operator=(const DragonflySemaphoreGraveyard &) = delete;

  void bury(QAicSemaphore *sem);
  // Marks every buried semaphore safe to free. The caller has seen the
  // queue's counter reach its submission count, with no submission made in
  // between.
  void markDrained();
  // Frees up to `n` of the semaphores marked safe, so that a step's frees
  // spread over the next step's submissions instead of all landing at its
  // start.
  void freeSome(size_t n);
  // Semaphores buried since the last drain.
  size_t numBuried();

private:
  const QAICDriver &qaic;
  std::mutex mutex;
  // Guarded by `mutex`.
  std::vector<QAicSemaphore *> buried;
  std::vector<QAicSemaphore *> safe;
};

// The semaphore one submission increments on completion. Shared by the queue
// that submitted it and the events recorded after it. When the last owner lets
// go, a submitted semaphore goes to the queue's graveyard, and one that was
// never submitted is freed at once.
struct DragonflyCompletion {
  const QAICDriver &qaic;
  QAicSemaphore *const sem;

  DragonflyCompletion(
      const QAICDriver &qaic, QAicSemaphore *sem,
      std::shared_ptr<DragonflySemaphoreGraveyard> graveyard = nullptr)
      : qaic(qaic), sem(sem), graveyard(std::move(graveyard)) {}
  ~DragonflyCompletion();
  DragonflyCompletion(const DragonflyCompletion &) = delete;
  DragonflyCompletion &operator=(const DragonflyCompletion &) = delete;

  // Records the queue submission that signals `sem`. Until it's set, the
  // semaphore was never submitted and is freed outright.
  void setSubmission(uint64_t n) const { submission = n; }

  M_driver_status_t wait() const;
  [[nodiscard]] DriverResult<bool> isDone() const;

private:
  std::shared_ptr<DragonflySemaphoreGraveyard> graveyard;
  mutable std::atomic<uint64_t> submission{0};
};

struct M_driver_queue;
struct M_driver_function;
struct M_driver_dragonfly_comm;
struct M_driver_dragonfly_qshmem_comm;

// Names a communicator by the serials of its contexts, in rank order.
using DragonflyCommKey = std::vector<uint64_t>;

// Shared by a queue and the events recorded on it, which may outlive it. The
// queue clears `queue` when it's destroyed.
struct DragonflyQueueLink {
  std::mutex mutex;
  // Guarded by `mutex`.
  M_driver_queue *queue = nullptr;
};

// A context owns its SoC's hardware context, JIT device and stream, created on
// first use and released with it. A SoC runs one context at a time, and a
// context one queue (see `M_driver_driver::claimContext`).
struct M_driver_context {
  M_driver_device &device;
  // Created by `ensureJitDevice`; null until then.
  QAicContext *qaicContext = nullptr;
  std::unique_ptr<QAICLogHandle> logHandle;
  QAicDevice *jitDevice = nullptr;
  QAicStream *stream = nullptr;
  uint32_t numCores = 0;
  // Selects every hardware thread of a core. Set by `ensureJitDevice`.
  uint32_t allThreadsMask = 0;
  // Unique in the process, unlike the context's address, which a later context
  // may reuse. Set by `create`.
  uint64_t serial = 0;
  DeviceAddressRegistry addresses;
  // Whether a launch kept maps on the JIT device (see `MapCount`).
  // Guarded by the `recordingMutex` of the live queue.
  bool keepsMaps = false;

  // Orders profiling starts against stops.
  std::mutex profilingMutex;
  // The running profiling session on `jitDevice`, whether the profiling
  // extension or a MAX profiler trace started it, or null. Written under
  // `profilingMutex`.
  std::atomic<QAicProfilingHandle *> profiling = nullptr;

  std::mutex commMutex;
  // The communicators on this context's JIT device. Guarded by `commMutex`.
  std::map<DragonflyCommKey, M_driver_dragonfly_comm *> comms;
  // The qshmem communicators on it not yet finalized. Guarded by `commMutex`.
  std::vector<M_driver_dragonfly_qshmem_comm *> qshmemComms;

  [[nodiscard]] static DriverResult<M_driver_context_t>
  create(M_driver_device &dev);

  // Fails with `CONTEXT_HAS_QUEUE` while the context's queue is alive.
  static M_driver_status_t destroy(M_driver_context_t ctx);

  explicit M_driver_context(M_driver_device &device) : device(device) {}
  ~M_driver_context();
  M_driver_context(const M_driver_context &) = delete;
  M_driver_context &operator=(const M_driver_context &) = delete;

  M_driver_device &getDevice() { return device; }
  QAicContext *contextHandle() const { return qaicContext; }

  // Starts a profiling session once the work already submitted has finished.
  // Returns INVALID_ARG while one is running. Defined in
  // M_driver_dragonfly_profiling.cpp.
  [[nodiscard]] DriverResult<QAicProfilingHandle *>
  startProfiling(uint32_t level, const QAicJitProfilingProperties_t &props);
  // Ends the profiling session, or only `session` when given, and writes its
  // dump. Returns INVALID_ARG without that session. Defined in
  // M_driver_dragonfly_profiling.cpp.
  M_driver_status_t stopProfiling(QAicProfilingHandle *session = nullptr);

  // Records `q` as the context's one queue; false if it already has one.
  bool claimQueue(M_driver_queue *q);
  void releaseQueue(M_driver_queue *q);
  // The live queue, or null.
  M_driver_queue *liveQueue();

  // Creates the SoC's hardware context, JIT device and stream on first use.
  // Creating them loads a program image onto the SoC, which a SoC holds for one
  // process at a time, so a process that only queries the device never does.
  DriverResult<QAicDevice *> ensureJitDevice();

  // Takes back a device buffer whose handles are gone. It stays allocated
  // until the queue finishes every submission made before this call, then
  // joins a pool `takePooledBuffer` serves from. Buffers are pooled by
  // `sizeClass`, and the pool holds at most `kBufferPoolMaxBytes`: past that,
  // its largest buffers go back to the SDK.
  void releaseBuffer(QAicBuf *buf, uint64_t size);
  // Frees a device buffer whose handles are gone, once the queue is idle,
  // along with the recorded launches that map it.
  void freeBufferNow(QAicBuf *buf);
  // A pooled buffer of `size`'s size class, or null. From
  // `kReuseReleasedMinBytes` up, it may also be a released buffer the queue
  // hasn't finished with. Later launches and collectives run after the earlier
  // submissions on the queue, and host writes wait for the buffer's last use,
  // so it's safe to reuse at once.
  QAicBuf *takePooledBuffer(uint64_t size);
  // The size a device buffer for `size` bytes is allocated and pooled at.
  // A freed buffer has to serve later requests of nearby sizes: prefill takes
  // new activation sizes for every prompt length, and an exact-size pool kept
  // each one until the SoC's DDR was full. `qaicJitDeviceBufferAlloc` returns
  // before the SDK allocates the DDR, so the next launch that maps the new
  // buffer then blocked in the SDK for good instead of the allocation
  // failing. Above 64 KiB there are eight classes per power of two, at most
  // 16 MiB apart, so a buffer is at most 1/8 larger than requested.
  static uint64_t sizeClass(uint64_t size);
  // Moves released buffers whose submissions are among the queue's first
  // `completed` into the pool.
  void reclaimBuffers(uint64_t completed);

  // The executable exporting `name` from `elf`, created on first load and kept
  // for the context. QAIC refuses a second executable with a name already on
  // the device. A kernel created after the device's last executable was freed
  // fails its first launch.
  DriverResult<QAicDeviceExecutable *>
  acquireExecutable(const std::string &name, std::vector<uint8_t> elf);

private:
  // Destroys `comms`. Defined with the collectives.
  void destroyComms();
  // Finalizes `qshmemComms`. Defined with qshmem.
  void destroyQshmemComms();
  // Caller holds `jitMutex`.
  M_driver_status_t initializeQaic();
  // Frees what `initializeQaic` and `acquireExecutable` created.
  void releaseQaic();
  std::mutex jitMutex;
  // Keyed by exported name and ELF hash. Guarded by `jitMutex`.
  std::unordered_map<std::string, QAicDeviceExecutable *> executables;
  // Pools `buf`, then frees the largest pooled buffers until the pool fits
  // `kBufferPoolMaxBytes`. Caller holds `bufferMutex`.
  void poolLocked(QAicBuf *buf, uint64_t size);

  struct ReleasedBuffer {
    QAicBuf *buf;
    uint64_t size;
    // The queue's submission count when the buffer was released.
    uint64_t submissions;
  };
  // A graph frees and reallocates its tensors in the same order every run.
  // Serving each size last-in first-out gives each allocation the same buffer
  // every run, so recorded launches stay valid. A launch that maps a buffer
  // the SDK has no DDR for blocks for good, so the pool is capped. Past the
  // cap the largest buffers go (prefill activations), not the small ones
  // decode steps record launches with.
  static constexpr uint64_t kBufferPoolMaxBytes = 512ULL << 20;
  // The host runs ahead of the device, so waiting for each large buffer to be
  // reclaimed takes fresh DDR for every layer that frees and reallocates one,
  // and peak DDR grows with the host's lead.
  static constexpr uint64_t kReuseReleasedMinBytes = 8ULL << 20;
  std::mutex bufferMutex;
  // Guarded by `bufferMutex`.
  std::vector<ReleasedBuffer> releasedBuffers;
  // Each size class's pooled buffers, in the order they joined the pool.
  std::map<uint64_t, std::vector<QAicBuf *>> bufferPool;
  uint64_t bufferPoolBytes = 0;

  std::mutex queueMutex;
  // Guarded by `queueMutex`.
  M_driver_queue *queue = nullptr;
};

// Lets the MAX profiler arm `ctx`'s JIT device; called once it exists.
// Defined in Profiling.cpp.
void dragonflyProfilingRegister(M_driver_context *ctx);
// Withdraws `ctx` and stops its profiling session, before its JIT device goes.
void dragonflyProfilingUnregister(M_driver_context *ctx);

#endif // TARGET_LIB_DRAGONFLY_CONTEXT_H
