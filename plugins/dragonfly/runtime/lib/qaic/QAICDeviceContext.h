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
// This file declares the QAIC device context.
//
//===----------------------------------------------------------------------===//

#ifndef ASYNCRT_LIB_DEVICECONTEXT_QAIC_QAICDEVICECONTEXT_H
#define ASYNCRT_LIB_DEVICECONTEXT_QAIC_QAICDEVICECONTEXT_H

#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "QAICDriver.h"
#include "Support/ErrorOr.h"
#include "Support/RCRef.h"
#include "Support/ReferenceCounted.h"
#include "llvm/ADT/SmallVector.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace M::Driver {

class QAICDevice;
class QAICDeviceContext;
class QAICDeviceEvent;
class QAICDeviceTimer;
class QAICJitFunction;
class QAICJitDeviceFunction;

/// Result of looking up a JIT buffer, includes offset for sub-region access.
struct JitBufferLookup {
  QAicBuf *ddrBuffer; // Device DDR buffer handle
  uint64_t offset;    // Offset within the buffer (0 for base pointer)
  uint64_t size;      // Total buffer size in bytes
};

/// Per-argument scalar payload for JIT dispatch. When `data` is non-null for
/// argument `i`, that argument is recorded as immutable local storage
/// (`qaicJitCommandBufferPushLocalStorage`) rather than a buffer descriptor.
/// The bytes are copied into the command buffer at record time, so the
/// pointer only needs to stay valid through dispatch recording.
struct JitScalarArg {
  const uint8_t *data; // null => not a scalar; use the buffer descriptor
  uint32_t size;
};

/// Result of an AddressRangeAllocator lookup.
struct AddressRangeLookupResult {
  void *handle;       // Handle assigned at alloc time
  uint64_t offset;    // offset of `addr` within `handle`'s allocation
  uint64_t remaining; // range_start + size - addr
  bool isView;        // true for a view range, false for an owning range
};

/// Assigns virtual address ranges to opaque handles without performing any
/// real memory allocation.
///
/// Thread-safety: not thread-safe; callers must synchronize externally.
class AddressRangeAllocator {
public:
  AddressRangeAllocator();
  explicit AddressRangeAllocator(uint64_t start);
  /// Hands out addresses only within [start, start + size).
  AddressRangeAllocator(uint64_t start, uint64_t size);

  /// Assign a contiguous address range of `size` bytes to `handle`.
  /// Returns the base address of the range, or nullopt if out of space.
  std::optional<uint64_t> alloc(void *handle, uint64_t size);

  /// Assign a contiguous address range of `size` bytes to a *view* of the
  /// allocation owned by `handle`, whose first byte sits `handleOffset`
  /// bytes into that allocation. A view is not registered in the handle
  /// index, so `free(handle)` releases only the owning range, and a lookup
  /// inside the view reports the offset relative to `handle`'s allocation
  /// and the bytes remaining within the view.
  std::optional<uint64_t> allocView(void *handle, uint64_t handleOffset,
                                    uint64_t size);

  /// Release the range whose base address is `baseAddr`.
  void free(uint64_t baseAddr);

  /// Release the range assigned to `handle`.
  void free(void *handle);

  /// Look up which handle owns the address `addr`.
  /// Returns the handle, the offset of `addr` within its range, and the
  /// number of bytes remaining from `addr` to the end of the range.
  std::optional<AddressRangeLookupResult> lookup(uint64_t addr) const;

private:
  /// One assigned range. Owning ranges have `handleOffset == 0` and sit in
  /// the handle index; view ranges carry the view start's offset within the
  /// owning allocation and are freed only by base address.
  struct Range {
    void *handle;
    uint64_t size;
    uint64_t handleOffset;
    bool isView;
  };

  std::optional<uint64_t> allocRange(void *handle, uint64_t handleOffset,
                                     uint64_t size, bool isView);

  std::map<uint64_t, uint64_t> freeRanges_; // <start, size>
  std::map<uint64_t, Range> allocated_;     // <start, range>
  std::map<void *, uint64_t> handleIndex_;  // <handle, base_addr>
};

using QAICDeviceContextRef = RCRef<QAICDeviceContext>;
using QAICDeviceEventRef = RCRef<QAICDeviceEvent>;
using QAICDeviceTimerRef = RCRef<QAICDeviceTimer>;
using QAICJitFunctionRef = RCRef<const QAICJitFunction>;
using QAICJitDeviceFunctionRef = RCRef<QAICJitDeviceFunction>;

class QAICDevice : public Device {
public:
  static constexpr API api = "qaic";

  using DeviceList = std::vector<QAICDevice *>;

  QAICDevice(const QAICDriver &driver, int id, QID qid, std::string name,
             Device::MemInfo memInfo, size_t allocAlignment, int nspCount,
             const QDevInfo &devInfo, std::string targetArch);
  ~QAICDevice() override;

  const QAICDriver &driver() const;

  static const QAICDevice &cast(const Device &device);
  static QAICDevice &cast(Device &device);

  static ErrorOr<std::string> getArchNamePrimary();
  ErrorOr<const char *> getArchName() const override;

  // Device interface methods
  ErrorOr<int> getApiVersion() const override;
  ErrorOr<DriverVersion &> getDriverVersion() const override;
  ErrorOrSuccess isCompatible() const override;
  ErrorOrSuccess runHealthcheck() const override;
  ErrorOr<int> computeCapability() const override;

  ErrorOr<bool> canAccess(const Device &peer) const override;

  ErrorOr<int> getAttribute(Attribute attr) const override;

  ErrorOr<std::string> getPciBusId() const override {
    RETURN_ERROR("PCI bus address not available for QAIC devices");
  }

  int deviceCount() const override;

  DLDevice getDLDevice(bool pinned) const override {
    // QAIC uses the Hexagon DLPack device type. Pinned buffers are
    // host-resident and have no dedicated DLPack host variant.
    return pinned ? DLDevice{kDLCPU, 0} : DLDevice{kDLHexagon, id()};
  }

  ErrorOrSuccess chunkAlloc(void **ptr, size_t byteSize, bool isHost) override;
  ErrorOrSuccess chunkFree(void *ptr, bool isHost) override;

  ErrorOr<Device::MemInfo> getMemoryInfo() const override;

  // Caps below total DDR: the per-NSP 32-bit HSV32 VA window cannot map a
  // single device buffer larger than ~2 GB.
  ErrorOr<size_t> maxSingleAllocationSize() const override;

  ErrorOr<void *> getCurrentDriverContext() const override;
  ErrorOrSuccess setCurrentDriverContext(void *ctx) override;

  ErrorOr<DeviceContextRef> createContext() override;

  // Routes a sub-buffer of a context allocation to the live context whose
  // address window holds `parentPtr`, which gives the view its own address
  // range (see QAICDeviceContext::registerBufferSlice). Any other pointer
  // keeps the base class's plain pointer arithmetic.
  ErrorOr<void *> registerBufferSlice(void *parentPtr, size_t byteOffset,
                                      size_t byteSize) override;

  static ErrorOr<int> numberOfGPUs();
  static ErrorOr<QAICDevice &> get(int id);

  /// Returns the visible device QIDs reported by the SDK, which already
  /// applies QAIC_VISIBLE_DEVICES filtering when set.
  static ErrorOr<llvm::SmallVector<QID, 16>> getVisibleDeviceIds();

  /// Look up JIT buffer info for a device pointer allocated via chunkAlloc.
  /// Supports both exact matches (base pointers) and sub-region pointers
  /// (offsets within a chunk). Returns the buffer handle and calculated offset.
  /// Returns std::nullopt if the pointer is not found in any buffer.
  std::optional<JitBufferLookup> lookupJitBuffer(void *ptr) const;

  /// Returns a plain full-access RW JIT DDR buffer of exactly `size` bytes,
  /// recycling a retired one when available. Requires ensureJitDevice().
  ErrorOr<QAicBuf *> acquireDdrBuffer(size_t size) const;

  /// Releases a JIT DDR buffer. It is retired rather than returned to the
  /// SDK's allocator; see retiredBuffers_. `size` is the buffer's size if it
  /// came from acquireDdrBuffer, else 0, which keeps it from being reused.
  void releaseDdrBuffer(QAicBuf *buf, size_t size) const;

  /// True iff [ptr, ptr + byteSize) lies inside one host allocation made by
  /// chunkAlloc, i.e. memory this device handed out as pinned.
  bool isPinnedHostRange(const void *ptr, size_t byteSize) const;

private:
  friend class QAICDeviceContext; // Allow context to access JIT device

  /// Physical device QID (may differ from logical id() under
  /// QAIC_VISIBLE_DEVICES filtering).
  QID qid() const { return qid_; }

  QID qid_;
  const QAICDriver &driver_;
  mutable QAicContext *qaicContext_ = nullptr;
  mutable std::unique_ptr<QAICLogHandle> logHandle_;
  mutable std::mutex driverVersionMutex_;
  mutable std::unique_ptr<DriverVersion> driverVersion_;

  mutable QAicDevice *jitDevice_ = nullptr;
  mutable QAicStream *jitStream_ = nullptr;
  mutable std::mutex jitMutex_;

  // Maps virtual device addresses to QAicBuf* handles for range-based lookup.
  mutable AddressRangeAllocator deviceAllocator_;
  mutable std::mutex allocatorMutex_;

  // JIT DDR buffers the runtime released, kept instead of returned to the SDK
  // unless DRAGONFLY_RETAIN_BUFFERS is 0. Recycling exact-size buffers keeps
  // steady-state DDR use unchanged.
  //
  // DDR buffers from releaseJitBuffer carry caller-chosen specs, and interior
  // pointer frees lose the allocation size, so those are leaked outright.
  // TODO(chriselrod): return released buffers to the SDK.
  // Until then retained DDR grows with the number of distinct allocation
  // sizes a process churns through, bounded by the device's DDR pool.
  mutable std::mutex retiredBuffersMutex_;
  mutable std::unordered_map<size_t, std::vector<QAicBuf *>> retiredBuffers_;

  // Host chunks from chunkAlloc(isHost=true): <base, size>.
  mutable std::map<uintptr_t, size_t> hostRanges_;
  mutable std::mutex hostRangesMutex_;

  // Lazily initialize the native context, JIT device, and stream.
  ErrorOrSuccess ensureContext() const;
  ErrorOrSuccess ensureJitDevice() const;

  // Number of cores
  int nspCount;

  // Device info
  QDevInfo devInfo_;

  // Arch
  std::string targetArch_;
};

/// QAIC Device Context for executing operations on Qualcomm AI devices.
///
/// This class provides the interface for interacting with QAIC devices,
/// including memory operations, function execution, synchronization, and
/// events.
class QAICDeviceContext : public DeviceContext {
public:
  QAICDeviceContext(QAICDevice &device);
  ~QAICDeviceContext() override;

  // DeviceBuffer copies.
  ErrorOrSuccess enqueueCopyToDevice(void *dst, const void *src,
                                     size_t byteSize) override;

  ErrorOrSuccess enqueueCopyFromDevice(void *dst, const void *src,
                                       size_t byteSize) override;

  ErrorOrSuccess enqueueSetMemory(void *dst, size_t byteSize, uint64_t val,
                                  size_t valSize) override;

  // DeviceFunction loading.
  ErrorOr<DeviceFunctionRef> loadFunction(StringRef moduleName,
                                          StringRef functionName,
                                          StringRef code, StringRef debugLevel,
                                          int32_t optimizationLevel) override;

  // Same as loadFunction, but records `debugName` (the user kernel's linkage
  // name) as the dispatch printName so the kernel is recognizable in
  // device-level profiling. See loadJitFunction.
  ErrorOr<DeviceFunctionRef>
  loadFunctionWithDebugName(StringRef moduleName, StringRef functionName,
                            StringRef code, StringRef debugLevel,
                            int32_t optimizationLevel,
                            StringRef debugName) override;

  // Explicit device-graph construction (Dragonfly/QAIC). Returns a builder that
  // records kernel dispatches into a persistent per-NSP command-buffer set and
  // instantiates a replayable graph. See QAICDeviceGraphBuilder.
  ErrorOr<DeviceGraphBuilderRef>
  createGraphBuilder(DeviceGraphMemoryPoolRef pool) override;

  // Synchronize asynchronous operations.
  ErrorOr<DeviceStreamRef> stream() const override;
  ErrorOrSuccess streamPriorityRange(int *leastPriority,
                                     int *greatestPriority) override;

  ErrorOrSuccess synchronize() override;

  ErrorOr<DeviceEventRef> enqueueEvent() override;
  ErrorOrSuccess enqueueEvent(const DeviceEvent &event) override;

  ErrorOr<DeviceEventRef> eventCreate(bool enableTiming) override;
  ErrorOrSuccess enqueueWaitFor(DeviceEvent &event) override;
  ErrorOrSuccess enqueueWaitFor(DeviceContext &ctx) override;

  ErrorOr<DeviceTimerRef> startTimer() override;
  ErrorOr<std::chrono::nanoseconds>
  stopTimer(const DeviceTimer &timer) override;

  // Memory management
  ErrorOr<Device::MemInfo> getDeviceMemoryInfo() const override;
  ErrorOrSuccess memAlloc(void **ptr, size_t byteSize,
                          Device::AllocMode mode) override;
  ErrorOrSuccess memFree(void *ptr, Device::FreeKind kind) override;

  // Returns the device pointer for a sub-buffer viewing [byteOffset,
  // byteOffset + byteSize) of the allocation at `parentPtr`. When the parent
  // is a context allocation, the view gets its own virtual-address range so
  // a lookup of the returned pointer yields exactly the view's extent instead
  // of the parent's tail; otherwise this falls back to plain pointer
  // arithmetic. Repeat registration of the same (parent, byteOffset, byteSize)
  // returns the same address, and a view dies with its parent allocation.
  // QAICDevice::registerBufferSlice routes DeviceBuffer::createSubBuffer here.
  ErrorOr<void *> registerBufferSlice(void *parentPtr, size_t byteOffset,
                                      size_t byteSize);

  // True iff `ptr` lies in this context's address window, whether or not an
  // allocation currently covers it.
  bool inAddressWindow(const void *ptr) const;
  ErrorOrSuccess memCopyDtoD(DeviceBuffer &dst, DeviceBuffer &src,
                             size_t srcByteOffset, size_t srcByteSize,
                             bool crossStreamSync) override;

  // Memory mapping
  DeviceContext::MMapFileImplResult
  memmapFileImpl(const std::filesystem::path &filename) const override;

  // Driver context access
  void *driverContext() const override;

  // QAIC-specific accessors
  const QAICDriver &qaicDriver() const;

  /// Number of NSP cores on the backing device.
  uint32_t nspCount() const;

  static const QAICDeviceContext &cast(const DeviceContext &ctx);
  static QAICDeviceContext &cast(DeviceContext &ctx);
  static const QAICDeviceContext *verified_cast(const DeviceContext *ctx);
  static QAICDeviceContext *verified_cast(DeviceContext *ctx);

  // JIT API methods - Buffer Management
  ErrorOr<QAicBuf *> allocateJitBuffer(QAicDevice *device,
                                       const QAicBufSpec_t &spec) const;
  ErrorOrSuccess releaseJitBuffer(QAicBuf *buffer) const;

  /// Allocate a qshmem collective buffer (DATA/SIGNAL/TCM). Tracks the
  /// buffer's size the same way allocateJitBuffer does, so executeJitFunction
  /// builds a correct descriptor for it. Freed via releaseJitBuffer, same as
  /// a buffer from allocateJitBuffer.
  ErrorOr<QAicBuf *> qshmemMalloc(QAicQshmemComm *comm, QAicDevice *device,
                                  uint32_t pe, uint64_t size,
                                  QAicQshmemMallocKind_t kind) const;

  // JIT Kernel Loading - for Mojo-compiled ELF kernels
  /// Load a JIT function from an ELF binary (compiled from Mojo).
  /// \param functionName The name of the function in the ELF
  /// \param elfData The ELF binary data
  /// \param elfSize The size of the ELF binary in bytes
  /// \param debugName Optional readable name (the user kernel's
  ///        get_linkage_name) recorded on the function and surfaced as the
  ///        dispatch printName for device-level profiling. The device-side ELF
  ///        symbol is typically shortened to a hash-only "_mojo_fn_<hash>" when
  ///        possible to stay within the QAIC CommandSet size limit.
  /// \returns A DeviceFunctionRef that can be used for execution
  ErrorOr<DeviceFunctionRef> loadJitFunction(StringRef functionName,
                                             const void *elfData,
                                             size_t elfSize,
                                             StringRef debugName = "");

  // JIT Execution - execute a JIT function with buffer arguments
  /// Execute a JIT function with raw QAicBuf* buffers (no offset).
  /// Use this for buffers allocated via qaic_allocate_jit_buffer.
  /// Synchronous: blocks until the kernel completes.
  /// \param func The JIT device function to execute
  /// \param buffers Array of raw QAicBuf* buffer handles
  /// \param numBuffers Number of buffers
  /// \param numCores Number of NSP cores to use (0 launches nothing)
  /// \param threadMask Thread mask for HVX threads (0 launches nothing)
  ErrorOrSuccess executeJitFunction(const DeviceFunction &func,
                                    QAicBuf *const *buffers,
                                    uint32_t numBuffers, uint32_t numCores,
                                    QAicThreadBitmap_t threadMask) const;

  /// Execute a JIT function with explicit per-core buffer descriptors.
  /// perCoreDescs is a flat array of numDescsPerCore * numCores entries.
  /// The offset and length in each descriptor determine what slice of the
  /// underlying buffer each core sees.
  /// Synchronous: blocks until the kernel completes.
  /// \param func The JIT device function to execute
  /// \param perCoreDescs Flat QAicBufferDescriptor_t array
  /// \param numDescsPerCore Number of buffer arguments the kernel takes
  /// \param numCores Number of NSP cores to dispatch (0 launches nothing)
  /// \param threadMask Thread mask for HVX threads (0 launches nothing)
  /// \param scalarArgs Optional numDescsPerCore-sized array of inline scalar
  ///   payloads. Argument `i` with `scalarArgs[i].data != nullptr` is pushed
  ///   as local storage instead of a buffer descriptor, and its
  ///   `perCoreDescs` entries are ignored.
  ErrorOrSuccess
  executeJitFunction(const DeviceFunction &func,
                     const QAicBufferDescriptor_t *perCoreDescs,
                     uint32_t numDescsPerCore, uint32_t numCores,
                     QAicThreadBitmap_t threadMask,
                     const JitScalarArg *scalarArgs = nullptr) const;

  /// Asynchronously enqueue a JIT function: records command buffers, submits
  /// them, registers a pending submission, and returns without waiting.
  /// Completion is observed later — either when the caller calls
  /// synchronize(), or as a quick non-blocking check at the start of each
  /// new enqueue. Used by the Mojo bindings; the explicitly-sync
  /// executeJitFunction overloads above remain blocking.
  /// \param func The JIT device function to execute
  /// \param perCoreDescs Flat QAicBufferDescriptor_t array
  /// \param numDescsPerCore Number of buffer arguments the kernel takes
  /// \param numCores Number of NSP cores to dispatch (0 launches nothing)
  /// \param threadMask Thread mask for HVX threads (0 launches nothing)
  /// \param scalarArgs Optional inline scalar payloads, as in
  ///   executeJitFunction. Scalar bytes are baked into the command buffers
  ///   at record time, so they need not outlive this call.
  ErrorOrSuccess enqueueAsyncJitFunction(
      const DeviceFunction &func, const QAicBufferDescriptor_t *perCoreDescs,
      uint32_t numDescsPerCore, uint32_t numCores,
      QAicThreadBitmap_t threadMask, const JitScalarArg *scalarArgs = nullptr);

  // ----- Shared JIT dispatch building blocks -----

  /// Record one kernel dispatch into an already-begun command buffer: pushes
  /// each argument (inline scalar via local storage, otherwise a buffer
  /// descriptor) then issues the dispatch. \p descsForCore points at this
  /// core's `numDescs` descriptors; \p scalarArgs is the arg-indexed inline
  /// scalar array. \p waitList / \p signalList attach optional per-dispatch
  /// semaphore edges (used to insert barriers between graph operations); pass
  /// null for none. Does not create/begin/end the command buffer.
  /// \p printName is the dispatch's display name in device profiling dumps;
  /// it must outlive the command buffer.
  ErrorOrSuccess pushDispatchIntoCommandBuffer(
      QAicCommandBuffer *cmdBuf, const DeviceFunction &func,
      const QAicBufferDescriptor_t *descsForCore, uint32_t numDescs,
      const JitScalarArg *scalarArgs, QAicThreadBitmap_t threadMask,
      const QAicSemaphoreWaitList_t *waitList,
      const QAicSemaphoreSignalList_t *signalList,
      const std::string &printName) const;

  /// Submit a pre-recorded, caller-retained command-buffer batch onto the
  /// functional stream WITHOUT freeing the command buffers (they are reused on
  /// the next replay), arming `monoSem_` for completion tracking. Blocks only
  /// when `dragonflySyncAll()` forces synchronous execution; otherwise returns
  /// after submit and `synchronize()` observes completion. Used by
  /// `DragonflyDeviceGraph::replay()`.
  ErrorOrSuccess
  submitRetainedBatch(const std::vector<QAicCommandBuffer *> &cmdBufList) const;

  /// Create one command buffer per core, record a single kernel dispatch into
  /// each, and `End` them. Returns the recorded batch on success; the caller
  /// takes ownership and must free it with `freeRecordedCommandBuffers` (on
  /// error the buffers are freed here). Used both by the one-shot enqueue path
  /// and by the device graph builder (which retains and resubmits the batch on
  /// each replay).
  ErrorOr<std::vector<QAicCommandBuffer *>>
  recordCommandBuffers(const DeviceFunction &func,
                       const QAicBufferDescriptor_t *perCoreDescs,
                       uint32_t numDescsPerCore, uint32_t actualNumCores,
                       QAicThreadBitmap_t threadMask,
                       const JitScalarArg *scalarArgs = nullptr) const;

  /// Free command buffers made by `recordCommandBuffers`, with their profiling
  /// label. Null entries are skipped.
  void freeRecordedCommandBuffers(
      const std::vector<QAicCommandBuffer *> &cmdBufList) const;

  /// Get the internal JIT device handle.
  /// This initializes the JIT device if not already created.
  /// \returns The JIT device handle, or an error if initialization fails.
  ErrorOr<QAicDevice *> getJitDevice() const;

  /// Latest per-submission producer semaphore and its pinned value (1), for
  /// device-side producer fencing. Lets a separate stream (e.g. a QCCL
  /// collective) wait on prior main-stream work device-side instead of the
  /// host draining via synchronize(). *outSem is null and *outTarget 0 when
  /// nothing has been submitted since the last full drain (no wait
  /// needed).
  ErrorOrSuccess mainStreamCompletion(QAicSemaphore **outSem,
                                      uint64_t *outTarget) const;

  /// Persistent QCCL stream for this context, created lazily on first use
  /// (after the main stream has been submitted, so the main stream stays the
  /// device's functional stream) and cached. A collective submitted here runs
  /// concurrently with the main stream; it is never released per call, so an
  /// asynchronous collective's device wait can outlive the operation that
  /// issued it.
  ErrorOr<QAicStream *> collectiveStream() const;

  /// Mint a fresh per-collective completion semaphore, arm the next
  /// main-stream submission to wait {semaphore, GE, 1} on it, and return
  /// (semaphore, 1). The caller passes the semaphore as an increment-by-1
  /// signal list so the collective's completion advances it from 0 to 1,
  /// releasing the armed downstream consumer wait device-side. collStream_'s
  /// first-in-first-out ordering makes one wait subsume all prior collectives;
  /// the semaphore is recycled at the full drain or once its consumer has
  /// completed.
  ErrorOrSuccess registerCollectiveWait(QAicSemaphore **outSem,
                                        uint64_t *outTarget) const;

  /// A point in this context's stream, as recorded by enqueueEvent(): the
  /// latest main-stream submission, the collective edge still armed at that
  /// point (0 == none), and the latest deferred device-to-host copy.
  struct StreamPosition {
    uint64_t submitNumber = 0;
    uint64_t collId = 0;
    uint64_t d2hSeq = 0;
  };

  /// True when host copies are stream-ordered, the default (QAIC_ASYNC_D2H=0
  /// turns it off): pinned device-to-host copies are deferred, events track
  /// stream positions, and host writes wait for the submissions still using
  /// their buffer.
  static bool asyncHostCopies();

  StreamPosition currentPosition() const;

  /// Block until everything up to \p pos has completed and its deferred
  /// device-to-host copies have landed.
  ErrorOrSuccess waitForPosition(const StreamPosition &pos) const;

  /// Non-blocking form of waitForPosition(). Runs the deferred copies up to
  /// \p pos once their device work is complete.
  ErrorOr<bool> isPositionReached(const StreamPosition &pos) const;

  /// Copy between two devices in stream order on both contexts' streams. The
  /// copy counts as a submission on both contexts, so drains, events and
  /// buffer-reuse tracking cover it. It doesn't wait for collectives; with
  /// \p srcFromCollective the host first waits for one still running on the
  /// source device.
  /// Returns the copy's submission numbers on (src, dst).
  static ErrorOr<std::pair<uint64_t, uint64_t>>
  submitOrderedD2D(const QAICDeviceContext &src, QAicBuf *srcBuf,
                   uint64_t srcOffset, const QAICDeviceContext &dst,
                   QAicBuf *dstBuf, uint64_t dstOffset, size_t byteSize,
                   bool srcFromCollective = true);

  // JIT Profiling methods
  /// Start JIT profiling with specified level and properties.
  /// \param profilingLevel Profiling verbosity level (higher = more detail)
  /// \param type Profiling type (QAIC_PROFILING_INFERENCE_TRACE_TYPE for JSON)
  /// \param fileNamePrefix Optional prefix for output files
  /// \param profilingDir Optional output directory (default:
  /// /tmp/qti-aic-profiling) \returns ErrorOrSuccess
  ErrorOrSuccess startJitProfiling(uint32_t profilingLevel = 1,
                                   uint32_t type = 2, // TRACE_TYPE
                                   const char *fileNamePrefix = nullptr,
                                   const char *profilingDir = nullptr) const;

  /// Stop JIT profiling and dump collected data.
  /// \returns ErrorOrSuccess
  ErrorOrSuccess stopJitProfiling() const;

  /// Check if profiling is currently active.
  bool isProfilingActive() const;

  // Process-global registry of live contexts. The MAX profiler's device
  // backend has no DeviceContext handle, so it arms JIT profiling on every
  // live context.
  static void registerLive(const QAICDeviceContext *ctx);
  static void unregisterLive(const QAICDeviceContext *ctx);
  static bool hasLiveContext();
  // Arms JIT profiling on every live context, dumping into `profilingDir`, and
  // returns how many are armed. The profiling type is chosen here because the
  // profiler plugin cannot include the vendor headers. Contexts armed by an
  // earlier call are counted but keep their original directory, so re-arm with
  // the same one. Only contexts armed here are disarmed, leaving sessions
  // started through qaic_start_profiling() alone.
  static int startProfilingOnLiveContexts(const char *profilingDir);
  static void stopProfilingOnLiveContexts();

  /// Command-buffer batches this process has handed to a QAIC device, summed
  /// over every context it has created.
  ///
  /// One increment per `qaicJitCommandBuffersSubmit`, which is the single
  /// point every kernel reaches the device through — the eager enqueue, a
  /// retained recording's resubmit, and a device graph's replay all funnel
  /// into `submitRecorded`. Device-to-device copies do not: they are not
  /// kernels, and they submit through `submitOrderedD2D`.
  ///
  /// Cumulative and never reset, so a caller measures a phase by differencing
  /// two reads around it. Summed across contexts rather than per device
  /// because a TP run's forward pass is one unit of work spread over several:
  /// a caller wanting per-device numbers would have to add a dimension this
  /// counter deliberately does not carry.
  static uint64_t kernelLaunchCount();

  // Look up JIT buffer info for a device pointer (checks both device and
  // context maps). Supports sub-region pointers via range-based lookup.
  std::optional<JitBufferLookup> lookupJitBuffer(void *ptr) const;

private:
  // Frees every sub-buffer view of the root `rootHandle` and forgets the
  // memoized registrations. Caller holds allocatorMutex_.
  void releaseSliceViewsLocked(void *rootHandle);

  const QAICDriver &driver_;
  // Borrowed from QAICDevice — do NOT release in the device context destructor.
  mutable QAicContext *qaicContext_ = nullptr;

  // Lazily-initialized JIT device and stream for kernel execution.
  // OWNERSHIP: both jitDevice_ and jitStream_ are BORROWED from QAICDevice -
  // the device owns their lifecycle. This context must not outlive its parent
  // device. See ensureJitInitialized() for initialization and
  // ~QAICDeviceContext() for the explicit non-freeing cleanup.
  mutable QAicDevice *jitDevice_ = nullptr;
  mutable QAicStream *jitStream_ = nullptr;
  mutable std::mutex jitMutex_;

  // Track buffer sizes for executeJitFunction.
  // The QAIC JIT API requires explicit buffer lengths in buffer descriptors.
  // qaicJitBufferGetHostInfo only works for HOST/MAPPED buffers, not DDR,
  // so we track sizes manually when buffers are allocated.
  struct JitBufferInfo {
    uint64_t size;
    // DDR buffers from allocateJitBuffer are retired on release (see
    // QAICDevice::retiredBuffers_); qshmem and TCM buffers are really freed,
    // since qshmem_finalize and the single-slot SIGNAL/TCM allocations need
    // them returned to the SDK.
    bool retireOnRelease;
  };
  mutable std::unordered_map<QAicBuf *, JitBufferInfo> bufferSizeMap_;
  mutable std::mutex bufferSizeMutex_;

  // Maps virtual device addresses to QAicBuf* handles for range-based lookup.
  // Windows start at 4 TiB (0x40000000000) so they never overlap with
  // deviceAllocator_ (QAICDevice) which starts at 4096.  lookupJitBuffer checks
  // deviceAllocator_ first; if both allocators used the same virtual-address
  // range a later chunkAlloc could shadow an earlier memAlloc entry for the
  // same address, causing enqueueCopyToDevice to write to one QAicBuf while
  // the kernel reads from a different one.
  //
  // Each live context owns a disjoint window, picked by `vaSlot_`, so the
  // device-level registerBufferSlice hook, which has no context, can tell
  // from an address alone which context allocated it.
  static constexpr uint64_t kContextAllocBase = 0x40000000000ULL; // 4 TiB
  static constexpr uint64_t kContextWindowBytes = 1ULL << 48;     // 256 TiB
  static uint32_t acquireVaSlot();
  static void releaseVaSlot(uint32_t slot);
  static uint64_t windowBase(uint32_t slot) {
    return kContextAllocBase + slot * kContextWindowBytes;
  }
  const uint32_t vaSlot_;
  mutable AddressRangeAllocator contextAllocator_;
  mutable std::mutex allocatorMutex_;

  // Sub-buffer views created by `registerBufferSlice`, per root handle:
  // ((absolute offset in the root, view size) -> view VA). Doubles as the
  // repeat-registration memo the hook's contract requires and as the
  // registry to drop when the root is freed. Guarded by allocatorMutex_.
  // TODO(HWB-760): views live until their root is freed, so a long-lived
  // root sliced at many distinct (offset, size) pairs grows this map and the
  // window's used ranges without bound. Fine for per-execute pools; revisit
  // if a persistent buffer is resliced per step with varying sizes.
  std::unordered_map<void *, std::map<std::pair<uint64_t, uint64_t>, uint64_t>>
      sliceViews_;

  // Store freed buffers to avoid releasing while commands are in flight: the
  // last submission at free time, and the collective still armed then (0 ==
  // none), which may still be writing the buffer.
  struct FreedBuffer {
    QAicBuf *buf;
    uint64_t submitNumber;
    uint64_t collId;
    size_t size; // 0 when unknown (sub-pointer free); never pooled then.
  };
  mutable std::vector<FreedBuffer> freedBuffers_;

  // Load-phase packing (pack_load_allocs builds only, see the
  // runtime_impl BUILD target). Until the context records its first dispatch,
  // device allocations of at most kPackMaxBytes are carved as views out of
  // kPackSlabBytes slabs, so the many small per-layer weights share a few
  // QAicBufs and a layer launch
  // maps a few contiguous regions instead of one region per tensor. Slab space
  // is never reused: a slab is retired through freedBuffers_ once its last view
  // is freed. Guarded by packMutex_ (taken before allocatorMutex_; packSealed_
  // is also read lock-free as a fast path).
  struct PackedSub {
    QAicBuf *slab;
    uint64_t offset;
    uint64_t size;
  };
  mutable std::mutex packMutex_;
  mutable std::unordered_map<uint64_t, PackedSub> packedSubs_;
  mutable std::unordered_map<QAicBuf *, size_t> slabRefs_;
  mutable QAicBuf *packSlab_ = nullptr;
  mutable uint64_t packSlabUsed_ = 0;
  mutable std::atomic<size_t> packCount_{0};
  mutable std::atomic<bool> packSealed_{false};
  static constexpr uint64_t kPackSlabBytes = 128ull << 20;
  static constexpr uint64_t kPackMaxBytes = 16ull << 20;
  static constexpr uint64_t kPackAlign = 64ull << 10;
  // Returns nullptr when the request is not packable (caller falls back).
  ErrorOr<void *> packedAlloc(size_t byteSize);
  // Returns true when `addr` was a packed sub-allocation and is now freed.
  bool packedFree(uint64_t addr);
  void sealPacking() const;
  // Hands a slab with no live views to deferred retirement. packMutex_ held.
  void retireSlabLocked(QAicBuf *slab) const;

  // ----- Record-once dispatch (HWB-639) -----
  //
  // Two halves that are only sound together. (1) Freed DDR buffers whose
  // submission has retired are kept in a size-keyed pool and handed back to
  // memAlloc on an exact size match, so a graph tensor keeps the same QAicBuf
  // identity across executes instead of a fresh driver allocation each time
  // (HWB-533: the moving payload identity is what made retained command
  // buffers unsound and their cache keys never repeat). (2) Recorded JIT
  // command buffers are retained keyed on (function, cores, threadMask, every
  // descriptor's buffer/offset/length, every scalar's bytes) and resubmitted
  // on an exact match. When a buffer is really freed (pool cap overflow or
  // teardown), every retained entry naming it is retired first, so no
  // descriptor dangles -- the fault class behind HWB-529.
  // LIFO per size class, deliberately deterministic: the executor allocates
  // and frees a fixed graph's tensors in a fixed order, so a deterministic
  // pool hands each allocation site the SAME buffer every execute, which is
  // what keeps the retained-CB keys below stable. An unordered pool shuffles
  // same-size buffers across tensors and every dispatch misses.
  mutable std::unordered_map<size_t, std::vector<QAicBuf *>> bufferPool_;
  mutable size_t bufferPoolBytes_ = 0;
  static constexpr size_t kBufferPoolMaxBytes = 512ull << 20;
  // Allocations at least this large reuse a parked buffer of their size at
  // once instead of waiting for the device to retire it; see
  // takeParkedBufferOfSize.
  static constexpr size_t kReuseParkedMinBytes = 8ull << 20;
  mutable std::map<std::vector<uint64_t>, std::vector<QAicCommandBuffer *>>
      retainedJitCbs_;
  mutable std::vector<QAicCommandBuffer *> retiredCbs_;
  /// Retired sets tagged with the last submission that could still run them;
  /// retireCompleted() frees a batch once that submission has completed, so
  /// steady-state decode, which never fully drains, does not accumulate them.
  struct RetiringCbs {
    uint64_t submitNumber;
    std::vector<QAicCommandBuffer *> cbs;
  };
  mutable std::vector<RetiringCbs> retiringCbs_;
  static constexpr size_t kMaxRetainedJitCbSets = 4096;
  mutable std::mutex retainedCbMutex_;
  mutable uint64_t retainedCbHits_ = 0;
  mutable uint64_t retainedCbMisses_ = 0;

  /// Retire every retained command-buffer set whose key names `buf`, staging
  /// the sets on retiredCbs_ for the next fully-drained free. Called before a
  /// buffer is really freed.
  void invalidateRetainedCbsFor(QAicBuf *buf) const;

  /// Releases a parked buffer nothing references any more: to the reuse pool
  /// on an exact-size slot, otherwise retiring the command buffers naming it
  /// and freeing it. Requires submitMutex_.
  void recycleFreedBufferLocked(const FreedBuffer &f) const;

  /// The body of enqueueAsyncJitFunction: resubmits a retained recording
  /// when the full key matches, records (and retains) otherwise.
  ErrorOrSuccess enqueueAsyncJitFunctionRetained(
      const DeviceFunction &func, const QAicBufferDescriptor_t *perCoreDescs,
      uint32_t numDescsPerCore, uint32_t numCores,
      QAicThreadBitmap_t threadMask, const JitScalarArg *scalarArgs);

  // JIT profiling state (atomic for lock-free access)
  mutable std::atomic<QAicProfilingHandle *> profilingHandle_{nullptr};
  // Directory the active profiling session dumps into; empty when none.
  // Guarded by submitMutex_.
  mutable std::string profilingDir_;

  // ----- Profiler launch attribution -----
  //
  // Each recording is labeled "<kernel>#r<id>" in its dispatch printName,
  // whether or not profiling is on, so a recording made before a session arms
  // is still attributed when replayed. While profiling, each submission is
  // logged with host clock and thread. A recording is replayed on cache hits
  // and graph replays, so only the log identifies a launch; dragonfly_profiler
  // joins the two.
  // One row per recording in a submission. Every submission carries at least
  // one recording, so every submission is logged; its rows share one
  // timestamp, so the transcoder can dedup them and pair each submission with
  // the dump's submit event to anchor the device clock.
  struct LaunchRecord {
    uint64_t recordingId;
    int64_t hostEpochNs;
    int64_t threadId;
  };
  struct Recording {
    uint64_t id;
    // Heap-held so its address survives moves; the SDK does not say whether
    // it copies printName.
    std::unique_ptr<std::string> printName;
  };
  // Keyed by each recording's core-0 command buffer, so a submission logs one
  // launch however many cores it spans. Guarded by recordingMutex_.
  mutable std::unordered_map<const QAicCommandBuffer *, Recording> recordings_;
  // Labels of recordings freed during a profiling session, kept until the
  // session's dump is written. Guarded by recordingMutex_.
  // TODO(bmilanich): this grows by one label per fresh recording freed in a
  // session (every launch on the synchronous path). Drop it once the SDK is
  // confirmed to copy printName at dispatch.
  mutable std::vector<std::unique_ptr<std::string>> sessionPrintNames_;
  // Guarded by recordingMutex_.
  mutable bool keepSessionPrintNames_ = false;
  // Bumped at each arm, so a stop releases only its own session's labels.
  // Guarded by recordingMutex_.
  mutable uint64_t printNameGeneration_ = 0;
  mutable std::mutex recordingMutex_;
  // Guarded by submitMutex_.
  mutable std::vector<LaunchRecord> launchLog_;

  // What a profiling session leaves behind once disarmed.
  struct EndedProfilingSession {
    QAicProfilingHandle *handle = nullptr;
    std::vector<LaunchRecord> launches;
    std::string dir;
    uint64_t printNameGeneration = 0;
  };
  /// Disarm profiling and take its launch log under submitMutex_, atomically
  /// with respect to submissions and a concurrent start.
  EndedProfilingSession endProfilingSession() const;
  /// Write a session's launch log beside its device dump.
  ErrorOrSuccess writeLaunchLog(const EndedProfilingSession &session) const;
  /// Release the labels kept for the session armed as \p generation, now that
  /// its dump is written.
  void releaseSessionPrintNames(uint64_t generation) const;

  // ----- Async submission tracking -----
  //
  // monoSem_ is a shared counter that the QAIC driver bumps by 1 each time a
  // submission completes on the device. nextSubmitNumber_ is the value the
  // most recent submission will reach when it finishes, so a wait for
  // nextSubmitNumber_ blocks until all submitted work is done.
  //
  // Command buffers are NOT tracked for deferred release: submitRecorded frees
  // each batch immediately after the submit returns, so there is no pending_
  // list to walk. submitMutex_ serializes submitRecorded so the assigned
  // submit numbers match the order the driver submits (and completes) in.
  mutable QAicSemaphore *monoSem_ = nullptr;
  mutable uint64_t nextSubmitNumber_ = 0;
  mutable std::mutex submitMutex_;

  // ----- Collective (QCCL) completion tracking -----
  //
  // collStream_ is the persistent JIT stream every collective runs on (created
  // lazily in collectiveStream()). The operation-exit edge is bounded entirely
  // by the per-collective semaphore pool below
  // (collSemWindow_/pendingCollWaitSem_); there is no monotonic collective
  // counter. Guarded by submitMutex_.
  mutable QAicStream *collStream_ = nullptr;

  // ----- Per-collective bounded semaphore pool (operation-exit edge) -----
  //
  // Each collective gets its OWN fresh semaphore advanced from 0 to 1; the
  // consumer waits {semaphore, GE, 1}. collStream_'s first-in-first-out
  // ordering makes a wait on the latest semaphore subsume all prior
  // collectives, so "one wait covers all prior" holds — but the waited value
  // is pinned at 1, so the device-side wait never rides a growing counter.
  // collSemWindow_ holds the semaphores created since the last recycle;
  // pendingCollWaitSem_ is the latest armed semaphore the next main-stream
  // submission must wait on (nullptr == none). Both under submitMutex_.
  //
  // Each entry carries an increasing id and the submission that waited on it
  // or on a later collective (0 == not yet). Entries retire in id order, so
  // every id <= collRetiredId_ has completed.
  struct CollSem {
    QAicSemaphore *sem;
    uint64_t id;
    uint64_t consumer;
    // A host drain waited on this edge or a later one.
    bool observed;
  };
  mutable std::deque<CollSem> collSemWindow_;
  mutable QAicSemaphore *pendingCollWaitSem_ = nullptr;
  mutable uint64_t pendingCollWaitId_ = 0;
  mutable uint64_t lastCollId_ = 0;
  mutable std::atomic<uint64_t> collRetiredId_{0};

  // ----- Per-submission bounded producer-fence semaphore pool -----
  //
  // The collective's producer fence is device-side but bounded. Each
  // main-stream submission signals a fresh producer semaphore (advanced from 0
  // to 1) on completion (in addition to monoSem_); mainStreamCompletion returns
  // the LATEST such semaphore at value 1, and the collective's producer wait
  // targets {semaphore, GE, 1}. jitStream_'s first-in-first-out ordering makes
  // a wait on the latest submission's semaphore subsume all prior main-stream
  // work, so the wait rides a value pinned at 1 rather than the monotonic
  // monoSem_. producerWindow_ holds the semaphores minted since the last
  // recycle; latestProducerSem_ is the newest one (nullptr == none). Recycled
  // at the full drain. Independent of collSemWindow_ (the operation-exit
  // edge). Both under submitMutex_.
  struct ProducerSem {
    QAicSemaphore *sem;
    uint64_t submitNumber;
    // Returned by mainStreamCompletion(), so a collective may wait on it after
    // its submission completes.
    bool handedOut;
    // Id of the collective registered after the hand-out; once that one has
    // completed nothing waits on this semaphore. 0 == unknown, so only a full
    // drain recycles it.
    uint64_t linkedColl = 0;
    // Signalled by a copy between devices, whose completion this context's
    // submission counter does not order; checked before it is freed.
    bool crossDevice = false;
  };
  mutable std::vector<ProducerSem> producerWindow_;
  mutable QAicSemaphore *latestProducerSem_ = nullptr;

  // Deferred-free staging for both semaphore pools. A semaphore is not freed in
  // the same drain that observes its submission complete; freeing is deferred
  // one full drain cycle so a semaphore is never released while a submission
  // that referenced it could still be in flight. retiredSems_ holds the
  // semaphores retired at the PREVIOUS full drain; drainPendingJit
  // frees those (a full drain cycle has since elapsed) and only then retires
  // the current windows into it. Guarded by submitMutex_; drained one last time
  // in the destructor.
  mutable std::vector<QAicSemaphore *> retiredSems_;

  // Initialize JIT device and stream on first use. Also creates monoSem_.
  ErrorOrSuccess ensureJitInitialized() const;

  ErrorOrSuccess ensureContext() const;

  // Step 2: submit the recorded batch, ask the QAIC driver to bump monoSem_
  // by 1 when it completes, then free the command buffers immediately (unless
  // \p freeAfterSubmit is false, in which case the caller retains ownership —
  // used by the device graph, which resubmits the same batch on each replay).
  // Returns the submitNumber, which is the semaphore value we'll see once this
  // batch is done.
  // \p usedBufs, when given, are recorded as in use until this submission
  // completes (see lastUse_).
  ErrorOr<uint64_t>
  submitRecorded(const std::vector<QAicCommandBuffer *> &cmdBufList,
                 bool freeAfterSubmit = true,
                 const std::vector<QAicBuf *> *usedBufs = nullptr) const;

  // Step 3: block until monoSem_ has reached at least targetValue.
  ErrorOrSuccess waitForSubmitNumber(uint64_t targetValue) const;

  // Block until every submission we've sent so far has finished. Used by
  // synchronize(), the destructor, and host-driven copies (so the host reads
  // back what the kernel wrote, and doesn't overwrite something a kernel is
  // still reading). Command buffers are already freed at submit time.
  ErrorOrSuccess drainPendingJit() const;

  // ----- Stream-ordered host copies (asyncHostCopies()) -----
  //
  // The SDK's host copies run outside stream order and block the caller, so a
  // device-to-host copy into pinned memory is recorded with the submission
  // number it must follow and run later, from an event, a drain, or a host
  // write or launch that touches its source.
  struct PendingD2H {
    QAicBuf *buf;
    uint64_t offset;
    size_t byteSize;
    void *dst;
    uint64_t submitNumber;
    uint64_t collId;
    uint64_t seq;
  };
  // Guarded by d2hMutex_, which is taken before submitMutex_ when both are
  // needed. Held while a flush runs, so copies land in seq order.
  mutable std::deque<PendingD2H> pendingD2H_;
  mutable uint64_t lastD2HSeq_ = 0;
  mutable std::mutex d2hMutex_;

  // Highest submission number observed complete.
  mutable std::atomic<uint64_t> completedSubmit_{0};

  // Last submission that referenced each buffer, for host writes that must not
  // overtake it. Guarded by submitMutex_.
  mutable std::unordered_map<QAicBuf *, uint64_t> lastUse_;

  // Producer semaphores whose submission completed at the previous
  // retireCompleted() pass; freed at the next one. Guarded by submitMutex_.
  mutable std::vector<QAicSemaphore *> incRetiredSems_;
  mutable uint64_t submitsSinceRetire_ = 0;

  // Runs pending copies with seq <= uptoSeq, in order. Requires d2hMutex_.
  ErrorOrSuccess flushPendingD2HLocked(uint64_t uptoSeq) const;
  ErrorOrSuccess flushPendingD2H(uint64_t uptoSeq) const;
  // Runs the pending copies up to the last one that reads from one of \p bufs
  // or writes into [hostPtr, hostPtr + hostSize).
  ErrorOrSuccess flushPendingD2HTouching(const std::vector<QAicBuf *> &bufs,
                                         const void *hostPtr = nullptr,
                                         size_t hostSize = 0) const;
  // Waits for the last submission that referenced \p buf.
  ErrorOrSuccess waitForBufferIdle(QAicBuf *buf) const;
  // Takes the most recently parked buffer of exactly \p size that nothing
  // outside the main stream can still touch, or nullptr. The caller's next
  // submission orders after the buffer's last user on the same in-order
  // stream, and host access to it still waits on lastUse_.
  QAicBuf *takeParkedBufferOfSize(size_t size) const;
  ErrorOr<uint64_t> queryCompletedSubmit() const;
  void noteCompleted(uint64_t submitNumber) const;
  // Frees parked buffers, and producer and collective semaphores nothing can
  // still wait on, without waiting.
  void retireCompleted() const;
  // Waits for, or polls, collective \p collId (0 == none).
  ErrorOrSuccess waitForCollective(uint64_t collId) const;
  ErrorOr<bool> isCollectiveDone(uint64_t collId) const;
  // Marks the armed collective edge (and every earlier unconsumed one) as
  // waited on by \p consumer and disarms it. Requires submitMutex_.
  void consumeCollEdgeLocked(uint64_t consumer) const;

  // enqueueWaitFor(DeviceContext&) orders this stream after another device's
  // with a small copy between two scratch buffers. fencedFrom_ holds the last
  // such copy's submission number on the other context; while that is still
  // the other's latest submission, a repeat wait is a no-op. fenceScratch_ is
  // created under jitMutex_, fencedFrom_ is guarded by submitMutex_.
  ErrorOr<QAicBuf *> fenceScratch() const;
  mutable QAicBuf *fenceScratch_ = nullptr;
  mutable std::unordered_map<const QAICDeviceContext *, uint64_t> fencedFrom_;
};

/// QAIC Device Event for synchronization
class QAICDeviceEvent : public DeviceEvent {
public:
  QAICDeviceEvent(QAICDevice &device, const QAICDriver &driver,
                  QAicEvent *event);
  ~QAICDeviceEvent() override;

  ErrorOrSuccess synchronize() override;
  ErrorOr<bool> isReady() const override;

  /// The context whose stream position this event tracks, or null.
  QAICDeviceContext *recorder() const;

  /// Records \p pos in \p ctx's stream; synchronize() and isReady() then track
  /// it. An event never recorded is complete.
  void record(const QAICDeviceContext &ctx,
              const QAICDeviceContext::StreamPosition &pos) const;

  static const QAICDeviceEvent &cast(const DeviceEvent &event);

private:
  const QAICDriver &driver_;
  QAicEvent *event_;
  mutable QAICDeviceContextRef ctx_;
  mutable QAICDeviceContext::StreamPosition pos_;
};

/// QAIC Device Timer for measuring execution time
class QAICDeviceTimer : public DeviceTimer {
public:
  QAICDeviceTimer(QAICDeviceContext &context,
                  std::chrono::high_resolution_clock::time_point startTime);
  ~QAICDeviceTimer() override = default;

  std::chrono::high_resolution_clock::time_point startTime() const;

  static const QAICDeviceTimer &cast(const DeviceTimer &timer);

private:
  std::chrono::high_resolution_clock::time_point startTime_;
};

/// QAIC JIT Function - holds JIT executable for Mojo-compiled kernels
/// This is the cache entry that holds the JIT executable handles.
class QAICJitFunction : public DeviceFunctionCacheEntry {
public:
  QAICJitFunction(const std::string &name, const QAICDriver &driver,
                  QAicDevice *jitDevice, QAicDeviceExecutable *executable,
                  std::vector<uint8_t> elfData, StringRef debugName = "");
  ~QAICJitFunction();

  const QAICDriver &qaicDriver() const;
  QAicDevice *jitDevice() const;
  QAicDeviceExecutable *executable() const;

  // Readable kernel name (the user kernel's linkage name) surfaced as the
  // dispatch printName for device-level profiling. Empty => fall back to
  // name().
  const std::string &debugName() const { return debugName_; }

  static const QAICJitFunction *cast(const DeviceFunctionCacheEntry *entry);

private:
  const QAICDriver &driver_;
  QAicDevice *jitDevice_; // Borrowed reference, not owned
  QAicDeviceExecutable *executable_;
  std::vector<uint8_t> elfData_; // Keep ELF data alive
  std::string debugName_;
};

/// QAIC JIT Device Function - wraps JIT executable for execution
class QAICJitDeviceFunction : public DeviceFunction {
public:
  QAICJitDeviceFunction(QAICDeviceContext &context, QAICJitFunctionRef jitFunc);
  ~QAICJitDeviceFunction() override;

  const std::string &name() const override;

  // Readable kernel name for the dispatch printName (profiling); empty if none.
  const std::string &debugName() const;

  ErrorOrSuccess copyToNamedConstant(const char *name, const void *data,
                                     size_t byteSize) override;

  ErrorOr<int32_t> getAttribute(int32_t code) override;

  QAicDeviceExecutable *executable() const;
  QAicDevice *jitDevice() const;

  static const QAICJitDeviceFunction &cast(const DeviceFunction &func);
  static const QAICJitDeviceFunction *verified_cast(const DeviceFunction *func);

  // Mark this as a JIT function for execution path selection
  bool isJitFunction() const { return true; }

private:
  QAICJitFunctionRef jitFunc_;
};

} // namespace M::Driver

#endif // ASYNCRT_LIB_DEVICECONTEXT_QAIC_QAICDEVICECONTEXT_H
