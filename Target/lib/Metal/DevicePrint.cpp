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
#include "Device.h"
#include "HAL/M_driver_device_print.h"

#include <cstdio>
#include <cstdlib>

static bool envSet(const char *name) {
  const char *env = std::getenv(name);
  return env && env[0] != '\0' && env[0] != '0';
}

// MODULAR_DISABLE_METAL_GPU_PRINT is for processes that cannot reach the
// toggle, e.g. subprocesses, and is the legacy MetalDeviceContext's variable.
bool M_driver_context::devicePrintEnabledByDefault() {
  return !envSet("MODULAR_DISABLE_METAL_GPU_PRINT");
}

// Log states need macOS 15. Older macOS throws on `newLogState` rather than
// returning null; kernels still run there, and print is dropped.
static bool osHasLogStates() {
  if (__builtin_available(macOS 15.0, *))
    return true;
  return false;
}

// Raw pointers throughout: a null `NS::SharedPtr` messages null on
// destruction, which the optimizer may treat as unreachable.
MTL::LogState *createPrintLogState(MTL::Device *device) {
  if (__builtin_available(macOS 15.0, *)) {
    NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
        NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    MTL::LogStateDescriptor *desc = MTL::LogStateDescriptor::alloc()->init();
    desc->setLevel(MTL::LogLevelDebug);
    NS::Error *error = nullptr;
    MTL::LogState *logState = device->newLogState(desc, &error);
    desc->release();
    if (logState == nullptr)
      return nullptr;
    if (error != nullptr) {
      logState->release();
      return nullptr;
    }

    // stdout, not stderr: FileCheck tests read kernel print from stdout.
    logState->addLogHandler(
        ^(NS::String *, NS::String *, MTL::LogLevel, NS::String *message) {
          if (message == nullptr)
            return;
          if (const char *text = message->cString(NS::UTF8StringEncoding)) {
            std::fputs(text, stdout);
            std::fflush(stdout);
          }
        });
    return logState;
  }
  return nullptr;
}

MTL::LogState *M_driver_context::printLogState() {
  // Without log states the result is always null, so skip the capture lock
  // that `printLogStateUnlessCapturing` takes on every uncached call.
  if (!printEnabled.load(std::memory_order_relaxed) || !osHasLogStates())
    return nullptr;
  if (MTL::LogState *cached =
          printLogStateCache.load(std::memory_order_acquire))
    return cached;
  MTL::LogState *logState = printLogStateUnlessCapturing(device->mDevice);
  if (logState != nullptr)
    printLogStateCache.store(logState, std::memory_order_release);
  return logState;
}

extern "C" M_driver_status_t
M_driver_device_print_set_enabled(M_driver_context_t context, bool enabled) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  context->printEnabled.store(enabled, std::memory_order_relaxed);
  return M_DRIVER_STATUS_SUCCESS;
}

extern "C" M_driver_status_t
M_driver_device_print_is_enabled(M_driver_context_t context,
                                 bool *out_enabled) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (out_enabled == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  *out_enabled = context->printEnabled.load(std::memory_order_relaxed);
  return M_DRIVER_STATUS_SUCCESS;
}
