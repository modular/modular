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
// Requests from the HAL driver (`VulkanDriver.cpp`) to the Vulkan executor
// (`VulkanExecutor.c`). INFO, READ, SYNC, MARK, WAIT and QUERY are answered
// with {status, payload}; the rest are fire-and-forget and report their first
// error with the next answered request.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_VULKANPROTOCOL_H
#define PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_VULKANPROTOCOL_H

#include <stdint.h>

#define VK_DRIVER_MAX_BINDINGS 64

enum {
  // -> "device name|vulkan major.minor|minStorageBufferOffsetAlignment|
  //     maxComputeSharedMemorySize|maxComputeWorkGroupInvocations|x|y|z|
  //     subgroup size|vendorID|deviceType|largest heap bytes|arch"
  OP_INFO = 1,
  OP_ALLOC,   // u64 buffer, u64 size
  OP_FREE,    // u64 buffer
  OP_WRITE,   // u64 buffer, u64 offset, bytes
  OP_READ,    // u64 buffer, u64 offset, u64 size -> bytes
  OP_FILL,    // u64 buffer, u64 offset, u64 size, u64 value, u64 value size
  OP_COPY,    // u64 dst buffer, u64 dst offset, u64 src buffer, u64 src offset,
              // u64 size
  OP_LOAD,    // u64 module, SPIR-V bytes
  OP_LAUNCH,  // launch_t, nbind binding_t, params bytes
  OP_SYNC,    // wait for all submitted work
  OP_MARK,    // flush pending commands, return the submission timeline value
  OP_WAIT,    // u64 timeline value: wait until the GPU reaches it
  OP_QUERY,   // u64 timeline value -> u32 ready (0 or 1)
  OP_LAST = OP_QUERY,
};

// A kernel launch: storage buffers at bindings 0..nbind-1, then the params
// buffer at binding nbind when params_len is non-zero. `block` is also the
// workgroup size supplied through specialization constants 0-2.
typedef struct {
  uint64_t module;
  char entry[128]; // SPIR-V entry point name, NUL terminated
  uint32_t groups[3];
  uint32_t block[3];
  uint32_t nbind;
  uint32_t params_len;
} vkx_launch_t;

typedef struct {
  uint64_t buffer;
  uint64_t offset;
} vkx_binding_t;

#endif // PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_VULKANPROTOCOL_H
