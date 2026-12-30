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

// GPU trace capture through Metal's process-wide MTLCaptureManager. The
// header leaves synchronization to the caller, so neither call drains a queue.

#include "Context.h"
#include "Device.h"
#include "Driver.h"
#include "HAL/M_driver_trace_capture.h"

#include "llvm/ADT/DenseMap.h"

#include <mutex>
#include <string>

namespace {
// The context that started the active capture; null when none is active.
// Metal allows one capture per process, so this is process-wide too.
std::mutex captureMutex;
M_driver_context_t captureOwner = nullptr;
// Print log states by device, for the life of the process; null when the OS
// has none. Shares captureMutex so a capture never starts or runs while a log
// state is created.
llvm::SmallDenseMap<MTL::Device *, MTL::LogState *, 1> printLogStates;

// Call under captureMutex.
void stopCaptureLocked() {
  // Not inside a local autorelease pool: on some macOS versions the capture
  // manager autoreleases objects it still references after stopCapture.
  MTL::CaptureManager::sharedCaptureManager()->stopCapture();
  captureOwner = nullptr;
}
} // namespace

MTL::LogState *printLogStateUnlessCapturing(MTL::Device *device) {
  std::lock_guard<std::mutex> lock(captureMutex);
  auto it = printLogStates.find(device);
  if (it != printLogStates.end())
    return it->second;
  // isCapturing() also sees a capture started outside this plugin.
  if (captureOwner != nullptr ||
      MTL::CaptureManager::sharedCaptureManager()->isCapturing())
    return nullptr;
  MTL::LogState *logState = createPrintLogState(device);
  printLogStates[device] = logState;
  return logState;
}

void stopCaptureOwnedBy(M_driver_context_t context) {
  std::lock_guard<std::mutex> lock(captureMutex);
  if (context != nullptr && captureOwner == context)
    stopCaptureLocked();
}

extern "C" M_driver_status_t
M_driver_trace_capture_start(M_driver_context_t context, const char *path) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (path == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  MTL::CaptureManager *manager = MTL::CaptureManager::sharedCaptureManager();
  // Metal offers the trace-document destination only when the process was
  // launched with MTL_CAPTURE_ENABLED=1.
  if (!manager->supportsDestination(MTL::CaptureDestinationGPUTraceDocument))
    return M_DRIVER_STATUS_UNSUPPORTED;

  std::lock_guard<std::mutex> lock(captureMutex);
  // isCapturing() also sees a capture started outside this plugin.
  if (captureOwner != nullptr || manager->isCapturing())
    return context->device->driver->status.create(
        "a Metal capture is already in progress");
  // Metal itself refuses with "Capturing Shader logging is not supported".
  for (const auto &entry : printLogStates)
    if (entry.second != nullptr)
      return context->device->driver->status.create(
          "cannot start a Metal capture after a kernel that can print has "
          "run in this process with GPU print on; turn device print off "
          "before such launches, or set MODULAR_DISABLE_METAL_GPU_PRINT=1");

  NS::SharedPtr<MTL::CaptureDescriptor> descriptor =
      NS::TransferPtr(MTL::CaptureDescriptor::alloc()->init());
  descriptor->setCaptureObject(context->device->mDevice);
  descriptor->setDestination(MTL::CaptureDestinationGPUTraceDocument);
  // Autoreleased convenience constructors, owned by the pool above.
  NS::String *nsPath = NS::String::string(path, NS::UTF8StringEncoding);
  descriptor->setOutputURL(NS::URL::fileURLWithPath(nsPath));

  NS::Error *error = nullptr;
  if (!manager->startCapture(descriptor.get(), &error)) {
    std::string message = "failed to start Metal capture";
    if (error && error->localizedDescription())
      if (const char *reason =
              error->localizedDescription()->cString(NS::UTF8StringEncoding))
        message += std::string(": ") + reason;
    return context->device->driver->status.create(message);
  }
  captureOwner = context;
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_driver_status_t
M_driver_trace_capture_stop(M_driver_context_t context) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  std::lock_guard<std::mutex> lock(captureMutex);
  if (captureOwner != context)
    return context->device->driver->status.create(
        captureOwner == nullptr
            ? "no Metal capture is in progress"
            : "the Metal capture was started by another context");
  stopCaptureLocked();
  return M_DRIVER_STATUS_SUCCESS;
}
