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
// The Vulkan side of the driver plugin: owns the Vulkan instance, device,
// buffers, modules and pipelines, and runs the small request protocol the HAL
// driver calls into. It loads the Vulkan loader at run time, so the plugin
// links no Vulkan library.
//
// The execution model is deliberately small: every allocation is a
// host-visible, coherent VkBuffer (so host transfers are memcpy after a
// queue drain), and kernel launches use the descriptor-set ABI emitted by the
// compiler plugin's kernel ABI pass (one storage buffer per pointer argument,
// one params buffer for scalars). Launches, copies and fills are recorded into
// command buffers and submitted in batches; nothing waits for the GPU until the
// host reads/writes memory or a HAL barrier asks for it.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_VULKANEXECUTOR_H
#define PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_VULKANEXECUTOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Answers INFO, READ, SYNC, MARK, WAIT and QUERY: status 0 and the data, or 1
// and the first error since the last answer.
typedef void (*vkx_answer_fn)(void *ctx, int status, const void *data,
                              uint32_t n);

// Initializes the Vulkan device. `loader` is the path from
// MODULAR_VULKAN_LIBRARY, or null to search the platform's default loader
// names. Returns 0, or -1 with the reason in vkx_take_error().
int vkx_init(const char *loader);

// Runs one request. Its payload is `p` (n bytes) followed by `tail` (ntail
// bytes): WRITE's data and LOAD's SPIR-V can arrive separately from the
// request header.
void vkx_handle(uint32_t op, const char *p, uint32_t n, const char *tail,
                uint64_t ntail, vkx_answer_fn answer, void *ctx);

// The first error since the last answer, which it clears; NULL if none.
const char *vkx_take_error(void);

// Waits for the GPU and releases every Vulkan object and buffer. Called when
// the driver plugin is destroyed so repeated load/unload cycles of the plugin
// start from a clean device.
void vkx_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif // PLUGINS_VULKAN_TARGET_LIB_VULKANDRIVER_VULKANEXECUTOR_H
