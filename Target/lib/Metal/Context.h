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

#ifndef TARGET_LIB_METAL_CONTEXT_H
#define TARGET_LIB_METAL_CONTEXT_H

#include "Device.h"
#include "Driver.h"
#include "MetalCpp.h"
#include "Target/lib/Metal/Common.h"

#include <atomic>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <vector>

// Lock order: `queuesMutex`, then a queue's `mMutex`, then `mutex`.
struct M_driver_context {
  // Takes ownership of `residencySet`.
  M_driver_context(M_driver_device_t device, MTL::ResidencySet *residencySet);
  ~M_driver_context();

  // Fails before macOS 15, or if the device cannot create a residency set.
  [[nodiscard]] static DriverResult<M_driver_context_t>
  create(M_driver_device_t device);
  static void destroy(M_driver_context_t context);

  DriverResult<M_driver_memory_t> alloc(uint64_t size);
  M_driver_status_t free(M_driver_memory_t memory);

  M_driver_status_t copyToDeviceSync(M_driver_memory_t dst, uint64_t dstOffset,
                                     const void *src, uint64_t size);
  M_driver_status_t copyFromDeviceSync(void *dst, M_driver_memory_t src,
                                       uint64_t srcOffset, uint64_t size);
  M_driver_status_t copyIntraDeviceSync(M_driver_memory_t dst,
                                        uint64_t dstOffset,
                                        M_driver_memory_t src,
                                        uint64_t srcOffset, uint64_t size);
  M_driver_status_t setMemorySync(M_driver_memory_t dst, uint64_t dstOffset,
                                  uint64_t size, uint8_t value);
  M_driver_status_t fillSync(M_driver_memory_t dst, uint64_t dstOffset,
                             uint64_t size, uint64_t value, uint64_t valueSize);

  DriverResult<M_driver_memory_t> memoryWrap(uint64_t address, uint64_t size,
                                             bool owning);
  M_driver_status_t memoryUnwrap(M_driver_memory_t memory);
  DriverResult<M_driver_memory_t> hostRegister(void *hostPtr, uint64_t size);
  M_driver_status_t hostUnregister(M_driver_memory_t memory);

  void trackBuffer(void *ptr, NS::SharedPtr<MTL::Buffer> buffer);

  // Returns false if the range overlaps a tracked buffer.
  bool trackRegisteredBuffer(void *ptr, NS::SharedPtr<MTL::Buffer> buffer);

  // For buffers whose work the caller has already synchronized.
  bool untrackBuffer(void *ptr);

  // A command buffer that may still use a buffer being freed, and the retire
  // list of the queue that committed it.
  struct PendingWork {
    uint64_t list;
    NS::SharedPtr<MTL::CommandBuffer> work;
  };

  // Stops tracking the buffer at host address `ptr`, so lookups miss it at
  // once, but keeps it alive and resident until `pending` has completed.
  // Kernels reach buffers through raw GPU addresses, so no command buffer
  // holds a reference to them. Returns false if this context does not track
  // `ptr`.
  bool retireBuffer(void *ptr, std::vector<PendingWork> pending);

  // The last committed command buffer of each of this context's queues,
  // including destroyed ones, that has not completed. Every queue operation
  // waits on the queue's ordering fence, so once that command buffer
  // completes, all earlier work on the queue has too. Foreign command buffers
  // on an exported queue don't wait on the fence, so they get neither this
  // lifetime nor the queue's ordering.
  std::vector<PendingWork> inFlightWork();

  // Releases retired buffers whose work has completed, and commits the
  // residency set. Called at each launch and synchronize.
  void reapRetired();

  // Releases retired buffers whose work has completed. Their removals commit
  // with the next launch, or at once past `kMaxUncommittedRemovedBytes`.
  void reapRetiredUncommitted();

  // Releases retired buffers whose work has completed, and commits only if
  // that leaves removals uncommitted, so their memory returns now.
  void returnFreedMemory();

  void registerQueue(M_driver_queue_t queue);
  // Keeps the queue's uncompleted work in `inFlightWork`, since destroying a
  // queue does not wait for it.
  void unregisterQueue(M_driver_queue_t queue);

  struct BufferWithOffset {
    MTL::Buffer *buffer;
    size_t offset;

    bool isValid() { return buffer != nullptr; }
  };

  BufferWithOffset getBufferWithOffset(const void *ptr) {
    std::lock_guard<std::mutex> lock(mutex);
    uintptr_t ptrAddress = reinterpret_cast<uintptr_t>(ptr);
    // Find first allocation with base address > addr
    auto it = allocations.upper_bound(ptrAddress);
    if (it != allocations.begin()) {
      --it; // Step back to candidate allocation
      auto buffer = it->second;
      auto bufferAddress = uintptr_t(buffer->contents());
      if (ptrAddress >= bufferAddress &&
          ptrAddress < bufferAddress + buffer->length()) {
        return {buffer.get(), static_cast<size_t>(ptrAddress - bufferAddress)};
      }
    }
    return {nullptr, 0};
  }

  BufferWithOffset findByAddress(uint64_t address);

  // Attaches the residency set to a queue this context creates.
  void attachResidency(MTL::CommandQueue *queue);

  // Device print (`M_driver_device_print.h`): kernel `os_log` output reaches
  // stdout through a log state on the command buffer of each kernel that can
  // print. On by default unless MODULAR_DISABLE_METAL_GPU_PRINT is set, as on
  // the legacy MetalDeviceContext.
  static bool devicePrintEnabledByDefault();
  // The log state to attach to a kernel's command buffer, or null when print
  // is off, a trace capture is active, or the OS cannot create one.
  MTL::LogState *printLogState();

  std::mutex mutex;
  M_driver_device_t device;
  // Keyed by host address. The `SharedPtr` here, or in `retired` once the
  // buffer is freed, is each buffer's sole owner; handles and the other
  // indexes hold non-owning raw pointers.
  std::map<uint64_t, NS::SharedPtr<MTL::Buffer>> allocations;
  // The same buffers keyed by GPU address. On Metal the host and GPU address
  // ranges never overlap, so one address resolves in at most one of the two.
  std::map<uint64_t, MTL::Buffer *> gpuAllocations;
  // Holds every tracked and retired buffer. Guarded by `mutex`.
  // TODO(DRIV-734): Kernels take raw pointers, so a launch can't say which
  // buffers it uses: every buffer stays resident and every op waits on the
  // queue's ordering fence. With per-kernel read and write sets, encoders
  // could declare them through `useResource` and let hazard tracking overlap
  // kernels. The `useAllBuffers` of #115152 has the per-buffer `useResource`
  // ordering that the set and the fence waits replaced.
  NS::SharedPtr<MTL::ResidencySet> residencySet;
  // Changes are committed in bulk at the next launch or synchronize, so
  // alloc and free do not each pay for a commit. Guarded by `mutex`.
  bool residencyDirty = false;
  // Bytes removed from the set but not committed. The set keeps them until
  // the commit. Guarded by `mutex`.
  uint64_t uncommittedRemovedBytes = 0;
  // Bounds the memory that freed buffers hold between launches.
  static constexpr uint64_t kMaxUncommittedRemovedBytes = 64ull << 20;

  struct RetiredBuffer {
    NS::SharedPtr<MTL::Buffer> buffer;
    // Retire lists that still hold this entry.
    unsigned waitingOn;
  };
  // Freed buffers that queued work may still use. Guarded by `mutex`.
  std::list<RetiredBuffer> retired;

  struct RetireWait {
    NS::SharedPtr<MTL::CommandBuffer> work;
    std::list<RetiredBuffer>::iterator entry;
  };
  // One list per queue, in retire order. A queue's command buffers complete in
  // order behind its ordering fence, so a reap checks only each front; an
  // entry queued behind unfinished work is released late, never early.
  // Guarded by `mutex`.
  std::map<uint64_t, std::deque<RetireWait>> retireLists;

  std::mutex queuesMutex;
  std::vector<M_driver_queue_t> queues; // guarded by queuesMutex
  // The last uncompleted command buffer of each destroyed queue. Guarded by
  // `queuesMutex`.
  std::vector<PendingWork> destroyedQueueWork;
  uint64_t nextRetireList = 0; // guarded by queuesMutex

  // Call under `mutex`.
  void commitResidencyLocked();
  void indexLocked(MTL::Buffer *buffer);
  void unindexLocked(MTL::Buffer *buffer);
  void makeNonResidentLocked(MTL::Buffer *buffer);
  void reapRetiredLocked();

  // Compiled on the first fill whose pattern bytes differ.
  std::mutex patternFillMutex;
  NS::SharedPtr<MTL::ComputePipelineState> patternFill;

  std::atomic<bool> printEnabled;
  // The process's log state for this device, once it exists.
  std::atomic<MTL::LogState *> printLogStateCache{nullptr};
};

// Stops the Metal capture `context` started, if any, so the process-wide
// capture never outlives its owner. Defined in Capture.cpp.
void stopCaptureOwnedBy(M_driver_context_t context);

// Metal refuses a trace capture once the process has created a log state, and
// creating one during a capture discards that capture. So log states are
// created once per device for the life of the process, never during a
// capture. Returns null during a capture, or when the OS has no log states.
// Defined in Capture.cpp, which orders creation against capture start.
MTL::LogState *printLogStateUnlessCapturing(MTL::Device *device);

// Returns a new +1 log state that forwards to stdout, or null. Defined in
// DevicePrint.cpp.
MTL::LogState *createPrintLogState(MTL::Device *device);

#endif // TARGET_LIB_METAL_CONTEXT_H
