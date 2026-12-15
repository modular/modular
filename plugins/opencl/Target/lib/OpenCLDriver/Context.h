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
// The objects behind `M_driver_context_t`, `M_driver_queue_t`,
// `M_driver_event_t`, `M_driver_memory_t`, `M_driver_runtime_bundle_t` and
// `M_driver_function_t`.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_CONTEXT_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_CONTEXT_H

#include "Device.h"
#include "HAL/M_driver_common.h"
#include "OpenCLApi.h"
#include "SpirvReflect.h"

#include <CL/cl.h>

#include <cstdint>
#include <mutex>
#include <vector>

/// A single-device `cl_context`.
struct M_driver_context {
  M_driver_device_t device;
  const OpenCLApi *api;
  cl_context context;
  /// In-order, owned by the context, for the `*_sync` entry points, which
  /// take no queue of their own.
  cl_command_queue syncQueue;
};

/// An in-order `cl_command_queue`, so the HAL can treat it as a stream and
/// skip chaining events between operations.
struct M_driver_queue {
  /// Dereferenced without a check: the HAL destroys queues before their
  /// context.
  M_driver_context_t context;
  cl_command_queue queue;
};

/// OpenCL events are single-shot, but a HAL event is recorded again and
/// again. Each record replaces `marker` with a new marker command. The event
/// owns exactly one reference to `marker`; null until the first record, and
/// an unrecorded event counts as complete. The HAL promises no per-event
/// thread safety, so an event must not be re-recorded or destroyed while
/// another thread waits on it.
struct M_driver_event {
  const OpenCLApi *api;
  cl_event marker = nullptr;
};

enum class MemoryKind {
  /// clDeviceMemAllocINTEL.
  Device,
  /// clHostMemAllocINTEL, the only kind with a "host_address".
  Host,
  /// M_driver_memory_wrap. The HAL documents a wrapped handle as device
  /// memory, so an owning one frees like a device allocation.
  Wrapped,
};

/// A USM allocation, or a view of one. `ptr` is the base the HAL's view
/// offsets apply to and the value of the "address" property; for a wrapped
/// handle it is the address given to the wrap, which may be interior to an
/// allocation.
struct M_driver_memory {
  M_driver_context_t context;
  void *ptr;
  uint64_t size;
  MemoryKind kind;
  /// False after M_driver_memory_unwrap and for a non-owning wrap: freeing
  /// the handle then releases only this object.
  bool owning;

  /// Whether `size` is in the device's live-byte count. Host USM is not
  /// device memory, so it never counts.
  bool countsDeviceBytes() const { return owning && kind != MemoryKind::Host; }
};

/// A built `cl_program` and the kernel signatures parsed from its SPIR-V.
struct M_driver_runtime_bundle {
  M_driver_context_t context;
  cl_program program;
  SpirvModule module;
};

/// A `cl_kernel`. Its parameter list is copied out of the bundle so a launch
/// never reads the bundle; the kernel holds its own reference to the program.
struct M_driver_function {
  M_driver_context_t context;
  cl_program program;
  cl_kernel kernel;
  std::vector<SpirvParam> params;
  /// Argument values live in the `cl_kernel`, which every queue launching
  /// this function shares, so binding and enqueueing must not interleave.
  std::mutex launchMutex;
};

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_CONTEXT_H
