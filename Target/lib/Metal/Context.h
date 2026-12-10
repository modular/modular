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
#include <map>
#include <mutex>

struct M_driver_context {
  explicit M_driver_context(M_driver_device_t device)
      : device(device), printEnabled(devicePrintEnabledByDefault()) {}

  [[nodiscard]] static M_driver_context_t create(M_driver_device_t device);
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

  void trackBuffer(void *ptr, NS::SharedPtr<MTL::Buffer> buffer) {
    std::lock_guard<std::mutex> lock(mutex);
    allocations[reinterpret_cast<uint64_t>(ptr)] = buffer;
  }

  // Returns false if the range overlaps a tracked buffer.
  bool trackRegisteredBuffer(void *ptr, NS::SharedPtr<MTL::Buffer> buffer);

  bool untrackBuffer(void *ptr) {
    std::lock_guard<std::mutex> lock(mutex);
    // The map's `SharedPtr` is the buffer's sole owner, so erasing the entry
    // releases it exactly once; handles hold a non-owning raw pointer and must
    // not release it themselves.
    return allocations.erase(reinterpret_cast<uint64_t>(ptr)) != 0;
  }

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

  // TODO(DRIV-832): O(N) launch and wrap; use MTLResidencySet + address map.
  void useAllBuffers(MTL::ComputeCommandEncoder *encoder);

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
  std::map<uint64_t, NS::SharedPtr<MTL::Buffer>> allocations;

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
