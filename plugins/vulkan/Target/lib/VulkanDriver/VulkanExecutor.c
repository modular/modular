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
// Vulkan executor of the hardware plugin: owns the instance, device, buffers,
// pipelines and the in-order compute queue, and runs the requests of
// VulkanProtocol.h. It loads the Vulkan loader at run time (no link
// dependency) and adapts the descriptor-set launch ABI emitted by the
// compiler plugin (`mojo.vulkan.abi`), which is ported from
// adityaGoCT/mojo-adreno's driver/executor.c with graph/file/NPU extensions
// removed and timeline-semaphore events added.
//
// Design points:
//  - All buffers are host-visible and coherent; host writes/reads drain the
//    queue first, so no staging buffers or explicit invalidations are needed.
//  - Launches, copies and pipeline barriers are recorded in batches
//    (`submit_every` commands per submission, large launches alone) and
//    submitted without waiting. The host waits only for synchronous HAL
//    operations (READ, WRITE, FREE, SYNC, WAIT, event queries).
//  - A single timeline semaphore numbers submissions, giving recordable HAL
//    events a non-blocking is-ready query and a wait.
//
//===----------------------------------------------------------------------===//

#define VK_NO_PROTOTYPES
#include "VulkanExecutor.h"

#include <ctype.h>
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan.h>

#include "VulkanProtocol.h"

#define VK_FUNCS(X)                                                            \
  X(vkEnumeratePhysicalDevices)                                                \
  X(vkGetPhysicalDeviceProperties2)                                            \
  X(vkGetPhysicalDeviceQueueFamilyProperties)                                  \
  X(vkGetPhysicalDeviceMemoryProperties)                                       \
  X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice)                    \
  X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkGetBufferMemoryRequirements)       \
  X(vkBindBufferMemory) X(vkAllocateMemory) X(vkMapMemory)                     \
  X(vkCreateShaderModule) X(vkCreateDescriptorSetLayout)                       \
  X(vkCreatePipelineLayout) X(vkCreateComputePipelines)                        \
  X(vkCreateDescriptorPool) X(vkAllocateDescriptorSets)                        \
  X(vkUpdateDescriptorSets) X(vkResetDescriptorPool)                           \
  X(vkCreateCommandPool) X(vkAllocateCommandBuffers)                           \
  X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkResetCommandBuffer)        \
  X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdDispatch)             \
  X(vkQueueSubmit) X(vkQueueWaitIdle) X(vkGetPhysicalDeviceFeatures2)          \
  X(vkDestroyBuffer) X(vkFreeMemory) X(vkCmdPipelineBarrier)                   \
  X(vkCmdCopyBuffer) X(vkDestroyShaderModule) X(vkDestroyPipeline)             \
  X(vkDestroyPipelineLayout) X(vkDestroyDescriptorSetLayout)                   \
  X(vkCreatePipelineCache) X(vkGetPipelineCacheData)                           \
  X(vkDestroyPipelineCache) X(vkDestroyCommandPool)                            \
  X(vkDestroyDescriptorPool) X(vkDestroyDevice) X(vkDestroyInstance)           \
  X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores)               \
  X(vkGetSemaphoreCounterValue)

static PFN_vkCreateInstance vkCreateInstance;
#define DECL(f) static PFN_##f f;
VK_FUNCS(DECL)
#undef DECL

// A 64-lane Vulkan plugin target. Kept as a cap on one argument buffer to
// match the ABI's MAX_BINDINGS and keep descriptor sets reasonable.
#define MAX_PENDING 1024
#define MAX_SUBMITS 64
#define PARAMS_ARENA (1u << 20)
#define BIG_LAUNCH (1u << 18)

static VkInstance instance;
static VkDevice dev;
static VkQueue queue;
static uint32_t queue_family;
static VkPhysicalDeviceMemoryProperties memprops;
static VkPhysicalDeviceProperties props;
static uint32_t subgroup_size;     // the effective subgroup size
static uint32_t required_subgroup; // required at pipeline creation, or 0
static int full_subgroups;
static char arch_name[64];
static uint64_t heap_bytes;
static VkDescriptorPool pool;
static VkCommandPool cpool;
static VkCommandBuffer cmds[MAX_SUBMITS];
static VkCommandBuffer cmd;
static int submit_every;
static int in_cmd;
static int pending;
static int nsubmitted;
static VkPipelineCache pipeline_cache;
static VkSemaphore timeline;
static uint64_t timeline_value;
static char error_text[512];
static char taken_text[512];
static int initialized;

typedef struct {
  VkBuffer buf;
  VkDeviceMemory mem;
  char *map;
  uint64_t size;
} buffer_t;

typedef struct {
  VkShaderModule module;
  struct {
    uint32_t block[3];
    uint32_t nbind;
    char entry[128];
    VkPipeline pipe;
    VkPipelineLayout layout;
    VkDescriptorSetLayout dsl;
  } *cache;
  int ncache;
} module_t;

static buffer_t *buffers;
static uint64_t nbuffers;
static module_t *modules;
static uint64_t nmodules;
static buffer_t params;
static uint64_t params_used;

static void fail(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  char msg[sizeof error_text];
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  fprintf(stderr, "VulkanDriverPlugin: error: %s\n", msg);
  if (!error_text[0])
    memcpy(error_text, msg, sizeof error_text);
}

const char *vkx_take_error(void) {
  if (!error_text[0])
    return NULL;
  memcpy(taken_text, error_text, sizeof taken_text);
  error_text[0] = 0;
  return taken_text;
}

static void reply(vkx_answer_fn answer, void *ctx, const void *data,
                  uint32_t n) {
  if (error_text[0]) {
    answer(ctx, 1, error_text, (uint32_t)strlen(error_text));
    error_text[0] = 0;
  } else {
    answer(ctx, 0, data, n);
  }
}

static int has_extension(VkPhysicalDevice pd, const char *name) {
  uint32_t n = 0;
  if (vkEnumerateDeviceExtensionProperties(pd, NULL, &n, NULL) != VK_SUCCESS)
    return 0;
  VkExtensionProperties *xp =
      (VkExtensionProperties *)calloc(n ? n : 1, sizeof *xp);
  if (!xp)
    return 0;
  vkEnumerateDeviceExtensionProperties(pd, NULL, &n, xp);
  int found = 0;
  for (uint32_t i = 0; i < n; ++i)
    if (!strcmp(xp[i].extensionName, name))
      found = 1;
  free(xp);
  return found;
}

static int contains_ci(const char *haystack, const char *needle) {
  size_t nlen = strlen(needle);
  if (!nlen)
    return 1;
  for (const char *p = haystack; *p; ++p) {
    size_t i = 0;
    while (i < nlen && p[i] &&
           tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i]))
      ++i;
    if (i == nlen)
      return 1;
  }
  return 0;
}

/// Chooses the plugin's target arch from the physical device. Supported:
/// Mesa Lavapipe (software Vulkan, 8-lane subgroups) and Mesa RADV AMD
/// devices (64-lane subgroups, including Steam Deck VanGogh). Returns the
/// warp size through `warp`, or 0 when the device is not claimed.
static int classify_device(const char *name, uint32_t vendor_id,
                           VkPhysicalDeviceType type, const char *override_arch,
                           uint32_t *warp, const char **arch) {
  (void)vendor_id;
  (void)type;
  if (override_arch && override_arch[0]) {
    if (!strcmp(override_arch, "rdna")) {
      *arch = "rdna";
      *warp = 64;
      return 1;
    }
    if (!strcmp(override_arch, "lavapipe")) {
      *arch = "lavapipe";
      *warp = 8;
      return 1;
    }
    return 0;
  }
  if (contains_ci(name, "llvmpipe") || contains_ci(name, "lavapipe")) {
    *arch = "lavapipe";
    *warp = 8;
    return 1;
  }
  // RADV device names include "RADV"; RDNA-family parts and older GCN parts
  // both support 64-lane wave64 subgroups, which the target pins.
  if (contains_ci(name, "RADV")) {
    *arch = "rdna";
    *warp = 64;
    return 1;
  }
  return 0;
}

static buffer_t *buffer_at(uint64_t id) {
  return id && id <= nbuffers && buffers[id - 1].buf ? &buffers[id - 1] : NULL;
}

static int in_range(const buffer_t *b, uint64_t offset, uint64_t size) {
  return b && offset <= b->size && size <= b->size - offset;
}

static int make_buffer(buffer_t *b, uint64_t size) {
  VkBufferCreateInfo bi;
  memset(&bi, 0, sizeof bi);
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size = size ? size : 4;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
             VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  memset(b, 0, sizeof *b);
  b->size = bi.size;
  VkResult r = vkCreateBuffer(dev, &bi, NULL, &b->buf);
  if (r != VK_SUCCESS)
    return fail("vkCreateBuffer failed: VkResult %d", (int)r), -1;
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, b->buf, &mr);
  uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  uint32_t ti = UINT32_MAX;
  for (uint32_t i = 0; i < memprops.memoryTypeCount; ++i)
    if ((mr.memoryTypeBits & (1u << i)) &&
        (memprops.memoryTypes[i].propertyFlags & want) == want) {
      ti = i;
      break;
    }
  if (ti == UINT32_MAX) {
    vkDestroyBuffer(dev, b->buf, NULL);
    b->buf = VK_NULL_HANDLE;
    return fail("no host-visible coherent memory type for a %llu-byte buffer",
                (unsigned long long)b->size),
           -1;
  }
  VkMemoryAllocateInfo ai;
  memset(&ai, 0, sizeof ai);
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = ti;
  r = vkAllocateMemory(dev, &ai, NULL, &b->mem);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(dev, b->buf, NULL);
    b->buf = VK_NULL_HANDLE;
    return fail("vkAllocateMemory failed for %llu bytes: VkResult %d",
                (unsigned long long)b->size, (int)r),
           -1;
  }
  r = vkBindBufferMemory(dev, b->buf, b->mem, 0);
  if (r != VK_SUCCESS) {
    vkFreeMemory(dev, b->mem, NULL);
    vkDestroyBuffer(dev, b->buf, NULL);
    b->buf = VK_NULL_HANDLE;
    b->mem = VK_NULL_HANDLE;
    return fail("vkBindBufferMemory failed: VkResult %d", (int)r), -1;
  }
  r = vkMapMemory(dev, b->mem, 0, b->size, 0, (void **)&b->map);
  if (r != VK_SUCCESS || !b->map) {
    vkFreeMemory(dev, b->mem, NULL);
    vkDestroyBuffer(dev, b->buf, NULL);
    b->buf = VK_NULL_HANDLE;
    b->mem = VK_NULL_HANDLE;
    b->map = NULL;
    return fail("vkMapMemory failed: VkResult %d", (int)r), -1;
  }
  return 0;
}

static void destroy_buffer(buffer_t *b) {
  if (b->buf)
    vkDestroyBuffer(dev, b->buf, NULL);
  if (b->mem)
    vkFreeMemory(dev, b->mem, NULL);
  memset(b, 0, sizeof *b);
}

// --- command batches and timeline semaphore ---------------------------------

static void record_barrier(void) {
  VkMemoryBarrier mb;
  memset(&mb, 0, sizeof mb);
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT;
  VkPipelineStageFlags stages =
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void flush(void);

static void submit(void) {
  if (!cmd)
    return;
  VkResult r = vkEndCommandBuffer(cmd);
  if (r != VK_SUCCESS) {
    fail("vkEndCommandBuffer failed: VkResult %d", (int)r);
    cmd = VK_NULL_HANDLE;
    in_cmd = 0;
    return;
  }
  uint64_t value = timeline_value + 1;
  VkTimelineSemaphoreSubmitInfo tsi;
  memset(&tsi, 0, sizeof tsi);
  tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  tsi.signalSemaphoreValueCount = 1;
  tsi.pSignalSemaphoreValues = &value;
  VkSubmitInfo si;
  memset(&si, 0, sizeof si);
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.pNext = &tsi;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &timeline;
  r = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
  if (r != VK_SUCCESS) {
    fail("vkQueueSubmit failed: VkResult %d", (int)r);
  } else {
    timeline_value = value;
  }
  ++nsubmitted;
  cmd = VK_NULL_HANDLE;
  in_cmd = 0;
}

static int begin_command(void) {
  if (pending == MAX_PENDING)
    flush();
  if (!cmd) {
    if (nsubmitted == MAX_SUBMITS)
      flush();
    cmd = cmds[nsubmitted];
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cmd, 0);
    VkResult r = vkBeginCommandBuffer(cmd, &bi);
    if (r != VK_SUCCESS) {
      fail("vkBeginCommandBuffer failed: VkResult %d", (int)r);
      cmd = VK_NULL_HANDLE;
      return -1;
    }
  }
  record_barrier();
  return 0;
}

static void end_command(void) {
  ++pending;
  if (++in_cmd >= submit_every)
    submit();
}

static void flush(void) {
  submit();
  if (!nsubmitted)
    return;
  VkResult r = vkQueueWaitIdle(queue);
  if (r != VK_SUCCESS)
    fail("vkQueueWaitIdle failed: VkResult %d", (int)r);
  nsubmitted = 0;
  pending = 0;
  params_used = 0;
  vkResetDescriptorPool(dev, pool, 0);
}

static int wait_timeline(uint64_t value) {
  if (!value)
    return 0;
  VkSemaphoreWaitInfo wi;
  memset(&wi, 0, sizeof wi);
  wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  wi.semaphoreCount = 1;
  wi.pSemaphores = &timeline;
  wi.pValues = &value;
  VkResult r = vkWaitSemaphores(dev, &wi, UINT64_MAX);
  if (r != VK_SUCCESS)
    return fail("vkWaitSemaphores failed: VkResult %d", (int)r), -1;
  return 0;
}

// --- modules and pipelines ---------------------------------------------------

static void drop_module(module_t *m) {
  for (int i = 0; i < m->ncache; ++i) {
    vkDestroyPipeline(dev, m->cache[i].pipe, NULL);
    vkDestroyPipelineLayout(dev, m->cache[i].layout, NULL);
    vkDestroyDescriptorSetLayout(dev, m->cache[i].dsl, NULL);
  }
  free(m->cache);
  if (m->module)
    vkDestroyShaderModule(dev, m->module, NULL);
  memset(m, 0, sizeof *m);
}

static void open_pipeline_cache(void) {
  const char *path = getenv("VK_PIPELINE_CACHE");
  void *data = NULL;
  long n = 0;
  if (path && path[0]) {
    FILE *f = fopen(path, "rb");
    if (f) {
      fseek(f, 0, SEEK_END);
      n = ftell(f);
      fseek(f, 0, SEEK_SET);
      data = n > 0 ? malloc((size_t)n) : NULL;
      if (!data || fread(data, 1, (size_t)n, f) != (size_t)n)
        n = 0;
      fclose(f);
    }
  }
  VkPipelineCacheCreateInfo ci;
  memset(&ci, 0, sizeof ci);
  ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  ci.initialDataSize = (size_t)n;
  ci.pInitialData = data;
  if (vkCreatePipelineCache(dev, &ci, NULL, &pipeline_cache) != VK_SUCCESS)
    pipeline_cache = VK_NULL_HANDLE;
  free(data);
}

static void save_pipeline_cache(void) {
  const char *path = getenv("VK_PIPELINE_CACHE");
  if (!path || !*path || !pipeline_cache)
    return;
  size_t n = 0;
  if (vkGetPipelineCacheData(dev, pipeline_cache, &n, NULL) != VK_SUCCESS ||
      !n)
    return;
  void *data = malloc(n);
  if (data &&
      vkGetPipelineCacheData(dev, pipeline_cache, &n, data) == VK_SUCCESS) {
    FILE *f = fopen(path, "wb");
    if (f && fwrite(data, 1, n, f) == n)
      fclose(f);
    else if (f)
      fclose(f);
  }
  free(data);
}

static int pipeline(module_t *m, const char *entry, const uint32_t block[3],
                    uint32_t nbind, VkPipeline *pipe,
                    VkPipelineLayout *layout, VkDescriptorSetLayout *dsl) {
  for (int i = 0; i < m->ncache; ++i)
    if (!memcmp(m->cache[i].block, block, 12) &&
        m->cache[i].nbind == nbind &&
        !strncmp(m->cache[i].entry, entry, sizeof m->cache[i].entry)) {
      *pipe = m->cache[i].pipe;
      *layout = m->cache[i].layout;
      *dsl = m->cache[i].dsl;
      return 0;
    }
  VkDescriptorSetLayoutBinding binds[VK_DRIVER_MAX_BINDINGS + 1];
  memset(binds, 0, sizeof binds);
  for (uint32_t i = 0; i < nbind; ++i) {
    binds[i].binding = i;
    binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[i].descriptorCount = 1;
    binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dli;
  memset(&dli, 0, sizeof dli);
  dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dli.bindingCount = nbind;
  dli.pBindings = binds;
  VkDescriptorSetLayout created_dsl = VK_NULL_HANDLE;
  VkPipelineLayout created_layout = VK_NULL_HANDLE;
  VkPipeline created_pipe = VK_NULL_HANDLE;
  if (vkCreateDescriptorSetLayout(dev, &dli, NULL, &created_dsl) !=
      VK_SUCCESS)
    return fail("vkCreateDescriptorSetLayout failed"), -1;
  VkPipelineLayoutCreateInfo pli;
  memset(&pli, 0, sizeof pli);
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &created_dsl;
  if (vkCreatePipelineLayout(dev, &pli, NULL, &created_layout) != VK_SUCCESS) {
    vkDestroyDescriptorSetLayout(dev, created_dsl, NULL);
    return fail("vkCreatePipelineLayout failed"), -1;
  }
  VkSpecializationMapEntry entries[3];
  for (uint32_t i = 0; i < 3; ++i) {
    entries[i].constantID = i;
    entries[i].offset = i * 4;
    entries[i].size = 4;
  }
  VkSpecializationInfo spec;
  memset(&spec, 0, sizeof spec);
  spec.mapEntryCount = 3;
  spec.pMapEntries = entries;
  spec.dataSize = 12;
  spec.pData = block;
  VkComputePipelineCreateInfo cpi;
  memset(&cpi, 0, sizeof cpi);
  cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpi.stage.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = m->module;
  cpi.stage.pName = entry;
  cpi.stage.pSpecializationInfo = &spec;
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss;
  memset(&rss, 0, sizeof rss);
  rss.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
  rss.requiredSubgroupSize = required_subgroup;
  if (required_subgroup) {
    cpi.stage.pNext = &rss;
    if (full_subgroups && subgroup_size && block[0] % subgroup_size == 0)
      cpi.stage.flags =
          VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  }
  cpi.layout = created_layout;
  VkResult r = vkCreateComputePipelines(dev, pipeline_cache, 1, &cpi, NULL,
                                        &created_pipe);
  if (r != VK_SUCCESS) {
    vkDestroyPipelineLayout(dev, created_layout, NULL);
    vkDestroyDescriptorSetLayout(dev, created_dsl, NULL);
    return fail("vkCreateComputePipelines failed for module %ld, block %u %u "
                "%u, %u bindings: VkResult %d",
                (long)(m - modules), block[0], block[1], block[2], nbind,
                (int)r),
           -1;
  }
  m->cache = realloc(m->cache, (m->ncache + 1) * sizeof *m->cache);
  if (!m->cache)
    return fail("out of host memory"), -1;
  memcpy(m->cache[m->ncache].block, block, 12);
  m->cache[m->ncache].nbind = nbind;
  snprintf(m->cache[m->ncache].entry, sizeof m->cache[m->ncache].entry, "%s",
           entry);
  m->cache[m->ncache].pipe = created_pipe;
  m->cache[m->ncache].layout = created_layout;
  m->cache[m->ncache].dsl = created_dsl;
  m->ncache++;
  save_pipeline_cache();
  *pipe = created_pipe;
  *layout = created_layout;
  *dsl = created_dsl;
  return 0;
}

static void launch(const char *p, uint32_t n) {
  const vkx_launch_t *l = (const vkx_launch_t *)p;
  if (n < sizeof *l || l->nbind > VK_DRIVER_MAX_BINDINGS ||
      n < sizeof *l + l->nbind * sizeof(vkx_binding_t) + l->params_len)
    return fail("malformed launch request");
  if (!l->module || l->module > nmodules || !modules[l->module - 1].module)
    return fail("bad module id %llu", (unsigned long long)l->module);
  if (l->block[0] == 0 || l->block[1] == 0 || l->block[2] == 0)
    return fail("zero workgroup dimension");
  if (!l->entry[0] || l->entry[sizeof l->entry - 1] != '\0')
    return fail("malformed launch entry point");
  const vkx_binding_t *binds = (const vkx_binding_t *)(p + sizeof *l);
  const char *args = (const char *)(binds + l->nbind);
  uint32_t nbind = l->nbind + (l->params_len ? 1 : 0);
  VkPipeline pipe;
  VkPipelineLayout layout;
  VkDescriptorSetLayout dsl;
  if (pipeline(&modules[l->module - 1], l->entry, l->block, nbind, &pipe,
               &layout, &dsl))
    return;
  uint64_t align = props.limits.minStorageBufferOffsetAlignment;
  if (align == 0)
    align = 1;
  uint64_t params_at = (params_used + align - 1) / align * align;
  if (pending == MAX_PENDING || params_at + l->params_len > PARAMS_ARENA)
    flush(), params_at = 0;
  VkDescriptorSet ds = VK_NULL_HANDLE;
  VkDescriptorSetAllocateInfo dai;
  memset(&dai, 0, sizeof dai);
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = pool;
  dai.descriptorSetCount = 1;
  dai.pSetLayouts = &dsl;
  if (vkAllocateDescriptorSets(dev, &dai, &ds) != VK_SUCCESS) {
    flush();
    params_at = 0;
    if (l->params_len) {
      /* params arena was reset; recompute offset */
    }
    if (vkAllocateDescriptorSets(dev, &dai, &ds) != VK_SUCCESS)
      return fail("cannot allocate a descriptor set");
  }
  VkDescriptorBufferInfo infos[VK_DRIVER_MAX_BINDINGS + 1];
  VkWriteDescriptorSet writes[VK_DRIVER_MAX_BINDINGS + 1];
  memset(infos, 0, sizeof infos);
  memset(writes, 0, sizeof writes);
  for (uint32_t i = 0; i < nbind; ++i) {
    if (i < l->nbind) {
      buffer_t *b = buffer_at(binds[i].buffer);
      if (!b || binds[i].offset >= b->size)
        return fail("binding %u: bad buffer %llu", i,
                    (unsigned long long)binds[i].buffer);
      if (binds[i].offset % align)
        return fail("binding %u: offset %llu is not a multiple of %llu", i,
                    (unsigned long long)binds[i].offset,
                    (unsigned long long)align);
      infos[i].buffer = b->buf;
      infos[i].offset = binds[i].offset;
      infos[i].range = VK_WHOLE_SIZE;
    } else {
      if (params_at + l->params_len > PARAMS_ARENA)
        return fail("params arena exhausted");
      memcpy(params.map + params_at, args, l->params_len);
      infos[i].buffer = params.buf;
      infos[i].offset = params_at;
      infos[i].range = l->params_len;
      params_used = params_at + l->params_len;
    }
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = ds;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(dev, nbind, writes, 0, NULL);
  if (begin_command())
    return;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                          &ds, 0, NULL);
  vkCmdDispatch(cmd, l->groups[0], l->groups[1], l->groups[2]);
  end_command();
  uint64_t threads = (uint64_t)l->groups[0] * l->groups[1] * l->groups[2] *
                     l->block[0] * l->block[1] * l->block[2];
  if (threads >= BIG_LAUNCH)
    submit();
}

// --- requests ----------------------------------------------------------------

void vkx_handle(uint32_t op, const char *p, uint32_t n, const char *tail,
                uint64_t ntail, vkx_answer_fn answer, void *ctx) {
  if (!initialized) {
    fail("Vulkan executor was not initialized");
    return reply(answer, ctx, NULL, 0);
  }
  const uint64_t *w = (const uint64_t *)p;
  switch (op) {
  case OP_INFO: {
    char info[512];
    const VkPhysicalDeviceLimits *lim = &props.limits;
    int k = snprintf(
        info, sizeof info, "%s|%u.%u|%llu|%u|%u|%u|%u|%u|%u|%u|%u|%llu|%s",
        props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
        VK_API_VERSION_MINOR(props.apiVersion),
        (unsigned long long)lim->minStorageBufferOffsetAlignment,
        lim->maxComputeSharedMemorySize, lim->maxComputeWorkGroupInvocations,
        lim->maxComputeWorkGroupSize[0], lim->maxComputeWorkGroupSize[1],
        lim->maxComputeWorkGroupSize[2], subgroup_size, props.vendorID,
        (unsigned)props.deviceType, (unsigned long long)heap_bytes, arch_name);
    return reply(answer, ctx, info, (uint32_t)k);
  }
  case OP_ALLOC: {
    if (n != 16 || !w[0] || !w[1])
      return fail("malformed alloc request");
    if (w[0] > nbuffers) {
      buffer_t *grown =
          (buffer_t *)realloc(buffers, w[0] * sizeof *buffers);
      if (!grown)
        return fail("out of host memory");
      buffers = grown;
      memset(buffers + nbuffers, 0, (w[0] - nbuffers) * sizeof *buffers);
      nbuffers = w[0];
    }
    if (buffers[w[0] - 1].buf)
      return fail("buffer %llu already exists", (unsigned long long)w[0]);
    return (void)make_buffer(&buffers[w[0] - 1], w[1]);
  }
  case OP_FREE: {
    buffer_t *b = n == 8 ? buffer_at(w[0]) : NULL;
    if (!b)
      return fail("bad buffer to free");
    flush();
    destroy_buffer(b);
    return;
  }
  case OP_WRITE: {
    if (n < 16)
      return fail("malformed write request");
    const char *data = ntail ? tail : p + 16;
    uint64_t size = ntail ? ntail : n - 16;
    buffer_t *b = buffer_at(w[0]);
    if (!in_range(b, w[1], size))
      return fail("write out of range");
    flush();
    if (size)
      memcpy(b->map + w[1], data, (size_t)size);
    return;
  }
  case OP_READ: {
    buffer_t *b = n == 24 ? buffer_at(w[0]) : NULL;
    flush();
    if (!in_range(b, w[1], w[2]) || w[2] > 0xffffffffu) {
      fail("read out of range");
      return reply(answer, ctx, NULL, 0);
    }
    return reply(answer, ctx, b->map + w[1], (uint32_t)w[2]);
  }
  case OP_FILL: {
    buffer_t *b = n == 40 ? buffer_at(w[0]) : NULL;
    if (!in_range(b, w[1], w[2]) || !w[4] || w[4] > 8)
      return fail("bad fill request");
    flush();
    for (uint64_t i = 0; i < w[2]; i += w[4])
      memcpy(b->map + w[1] + i, &w[3],
             w[2] - i < w[4] ? (size_t)(w[2] - i) : (size_t)w[4]);
    return;
  }
  case OP_COPY: {
    buffer_t *d = n == 40 ? buffer_at(w[0]) : NULL;
    buffer_t *s = n == 40 ? buffer_at(w[2]) : NULL;
    if (!in_range(d, w[1], w[4]) || !in_range(s, w[3], w[4]))
      return fail("copy out of range");
    if (!w[4])
      return;
    if (begin_command())
      return;
    VkBufferCopy region;
    region.srcOffset = w[3];
    region.dstOffset = w[1];
    region.size = w[4];
    vkCmdCopyBuffer(cmd, s->buf, d->buf, 1, &region);
    end_command();
    return;
  }
  case OP_LOAD: {
    const char *code = ntail ? tail : p + 8;
    uint64_t size = ntail ? ntail : n - 8;
    if (n < 8 || !w[0] || !size || size % 4)
      return fail("malformed load request");
    if (w[0] > nmodules) {
      module_t *grown =
          (module_t *)realloc(modules, w[0] * sizeof *modules);
      if (!grown)
        return fail("out of host memory");
      modules = grown;
      memset(modules + nmodules, 0, (w[0] - nmodules) * sizeof *modules);
      nmodules = w[0];
    }
    flush();
    drop_module(&modules[w[0] - 1]);
    VkShaderModuleCreateInfo smi;
    memset(&smi, 0, sizeof smi);
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = (size_t)size;
    smi.pCode = (const uint32_t *)code;
    VkResult r = vkCreateShaderModule(dev, &smi, NULL,
                                      &modules[w[0] - 1].module);
    if (r != VK_SUCCESS)
      return fail("vkCreateShaderModule failed for module %llu: VkResult %d",
                  (unsigned long long)w[0], (int)r);
    return;
  }
  case OP_LAUNCH:
    return launch(p, n);
  case OP_SYNC:
    flush();
    return reply(answer, ctx, NULL, 0);
  case OP_MARK: {
    if (cmd)
      submit();
    uint64_t value = timeline_value;
    return reply(answer, ctx, &value, sizeof value);
  }
  case OP_WAIT: {
    if (n != 8)
      return fail("malformed wait request");
    if (wait_timeline(w[0]))
      return;
    return reply(answer, ctx, NULL, 0);
  }
  case OP_QUERY: {
    uint64_t value = 0;
    VkResult r = vkGetSemaphoreCounterValue(dev, timeline, &value);
    if (r != VK_SUCCESS) {
      fail("vkGetSemaphoreCounterValue failed: VkResult %d", (int)r);
      return reply(answer, ctx, NULL, 0);
    }
    return reply(answer, ctx, &value, sizeof value);
  }
  default:
    return fail("unknown request %u", op);
  }
}

void vkx_shutdown(void) {
  if (!initialized && !dev && !instance)
    return;
  if (!initialized)
    goto destroy_objects;
  if (dev && queue)
    vkQueueWaitIdle(queue);
  for (uint64_t i = 0; i < nbuffers; ++i)
    destroy_buffer(&buffers[i]);
  for (uint64_t i = 0; i < nmodules; ++i)
    drop_module(&modules[i]);
  free(buffers);
  buffers = NULL;
  nbuffers = 0;
  free(modules);
  modules = NULL;
  nmodules = 0;
  if (params.buf)
    destroy_buffer(&params);
  memset(&params, 0, sizeof params);
destroy_objects:
  if (dev) {
    if (timeline && vkDestroySemaphore)
      vkDestroySemaphore(dev, timeline, NULL);
    if (pipeline_cache && vkDestroyPipelineCache)
      vkDestroyPipelineCache(dev, pipeline_cache, NULL);
    if (pool && vkDestroyDescriptorPool)
      vkDestroyDescriptorPool(dev, pool, NULL);
    if (cpool && vkDestroyCommandPool)
      vkDestroyCommandPool(dev, cpool, NULL);
    if (vkDestroyDevice)
      vkDestroyDevice(dev, NULL);
  }
  if (instance && vkDestroyInstance)
    vkDestroyInstance(instance, NULL);
  instance = VK_NULL_HANDLE;
  dev = VK_NULL_HANDLE;
  queue = VK_NULL_HANDLE;
  pool = VK_NULL_HANDLE;
  pipeline_cache = VK_NULL_HANDLE;
  cpool = VK_NULL_HANDLE;
  timeline = VK_NULL_HANDLE;
  timeline_value = 0;
  cmd = VK_NULL_HANDLE;
  pending = nsubmitted = in_cmd = 0;
  params_used = 0;
  initialized = 0;
  error_text[0] = 0;
  taken_text[0] = 0;
}

int vkx_init(const char *loader) {
  if (initialized)
    return 0;
  static void *lib;
  if (!lib) {
    if (loader && loader[0]) {
      lib = dlopen(loader, RTLD_NOW | RTLD_LOCAL);
      if (!lib) {
        fail("cannot open MODULAR_VULKAN_LIBRARY=%s: %s", loader, dlerror());
        return -1;
      }
    } else {
#ifdef __APPLE__
      const char *names[] = {"libvulkan.1.dylib", "libvulkan.dylib"};
#else
      const char *names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
      for (size_t i = 0; i < sizeof names / sizeof names[0] && !lib; ++i)
        lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
      if (!lib) {
        fail("no Vulkan loader found (tried libvulkan.so.1, libvulkan.so); "
             "set MODULAR_VULKAN_LIBRARY");
        return -1;
      }
    }
  }
  PFN_vkGetInstanceProcAddr gipa =
      (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
  if (!gipa) {
    fail("Vulkan loader has no vkGetInstanceProcAddr");
    return -1;
  }
  vkCreateInstance = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
  if (!vkCreateInstance) {
    fail("Vulkan loader has no vkCreateInstance");
    return -1;
  }
  VkApplicationInfo app;
  memset(&app, 0, sizeof app);
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "Mojo Vulkan hardware plugin";
  app.applicationVersion = 1;
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici;
  memset(&ici, 0, sizeof ici);
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
#ifdef __APPLE__
  const char *portability = "VK_KHR_portability_enumeration";
  ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  ici.enabledExtensionCount = 1;
  ici.ppEnabledExtensionNames = &portability;
#endif
  VkResult vr = vkCreateInstance(&ici, NULL, &instance);
  if (vr != VK_SUCCESS) {
    fail("vkCreateInstance failed: VkResult %d", (int)vr);
    goto fail_init;
  }
#define LOAD(f)                                                                \
  f = (PFN_##f)gipa(instance, #f);                                             \
  if (!f) {                                                                    \
    fail("Vulkan loader has no %s", #f);                                       \
    goto fail_init;                                                            \
  }
  VK_FUNCS(LOAD)
#undef LOAD
  uint32_t npd = 0;
  vr = vkEnumeratePhysicalDevices(instance, &npd, NULL);
  if (vr != VK_SUCCESS || npd == 0) {
    fail("no Vulkan physical devices found (VkResult %d)", (int)vr);
    goto fail_init;
  }
  VkPhysicalDevice *pds =
      (VkPhysicalDevice *)calloc(npd, sizeof *pds);
  if (!pds) {
    fail("out of host memory");
    goto fail_init;
  }
  vr = vkEnumeratePhysicalDevices(instance, &npd, pds);
  if (vr != VK_SUCCESS || npd == 0) {
    free(pds);
    fail("vkEnumeratePhysicalDevices failed: VkResult %d", (int)vr);
    goto fail_init;
  }
  const char *override_arch = getenv("MODULAR_VULKAN_ARCH");
  VkPhysicalDevice chosen = VK_NULL_HANDLE;
  uint32_t chosen_warp = 0;
  const char *chosen_arch = NULL;
  VkPhysicalDeviceProperties chosen_props;
  VkPhysicalDeviceVulkan13Properties chosen_p13;
  VkPhysicalDeviceSubgroupProperties chosen_sg;
  VkPhysicalDeviceMemoryProperties chosen_mem;
  uint32_t chosen_qf = UINT32_MAX;
  for (uint32_t di = 0; di < npd && !chosen; ++di) {
    VkPhysicalDeviceProperties dp;
    memset(&dp, 0, sizeof dp);
    VkPhysicalDeviceVulkan13Properties p13;
    memset(&p13, 0, sizeof p13);
    p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sg;
    memset(&sg, 0, sizeof sg);
    sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    p13.pNext = &sg;
    VkPhysicalDeviceProperties2 p2;
    memset(&p2, 0, sizeof p2);
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &p13;
    vkGetPhysicalDeviceProperties2(pds[di], &p2);
    dp = p2.properties;
    if (VK_API_VERSION_MAJOR(dp.apiVersion) < 1 ||
        (VK_API_VERSION_MAJOR(dp.apiVersion) == 1 &&
         VK_API_VERSION_MINOR(dp.apiVersion) < 3))
      continue;
    uint32_t warp = 0;
    const char *arch = NULL;
    if (!classify_device(dp.deviceName, dp.vendorID, dp.deviceType,
                         override_arch, &warp, &arch))
      continue;
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pds[di], &nq, NULL);
    if (!nq)
      continue;
    VkQueueFamilyProperties *qf =
        (VkQueueFamilyProperties *)calloc(nq, sizeof *qf);
    if (!qf)
      continue;
    vkGetPhysicalDeviceQueueFamilyProperties(pds[di], &nq, qf);
    uint32_t qf_index = UINT32_MAX;
    for (uint32_t qi = 0; qi < nq; ++qi)
      if (qf[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        qf_index = qi;
        break;
      }
    free(qf);
    if (qf_index == UINT32_MAX)
      continue;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pds[di], &mp);
    chosen = pds[di];
    chosen_warp = warp;
    chosen_arch = arch;
    chosen_props = dp;
    chosen_p13 = p13;
    chosen_sg = sg;
    chosen_mem = mp;
    chosen_qf = qf_index;
  }
  free(pds);
  if (!chosen) {
    fail("no supported Vulkan 1.3 compute device found (supported: Mesa "
         "Lavapipe or Mesa RADV; set MODULAR_VULKAN_ARCH=rdna|lavapipe to "
         "override classification)");
    goto fail_init;
  }
  props = chosen_props;
  memprops = chosen_mem;
  queue_family = chosen_qf;
  snprintf(arch_name, sizeof arch_name, "%s", chosen_arch);

  // Enable what the device offers of the features LLVM-generated SPIR-V may
  // declare.
  VkPhysicalDeviceVulkan13Features v13;
  memset(&v13, 0, sizeof v13);
  v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  VkPhysicalDeviceVulkan12Features v12;
  memset(&v12, 0, sizeof v12);
  v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  v12.pNext = &v13;
  VkPhysicalDeviceVulkan11Features v11;
  memset(&v11, 0, sizeof v11);
  v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  v11.pNext = &v12;
  VkPhysicalDeviceFeatures2 f2;
  memset(&f2, 0, sizeof f2);
  f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  f2.pNext = &v11;
  vkGetPhysicalDeviceFeatures2(chosen, &f2);

  VkPhysicalDeviceVulkan13Features en13;
  memset(&en13, 0, sizeof en13);
  en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  en13.subgroupSizeControl = v13.subgroupSizeControl;
  en13.computeFullSubgroups = v13.computeFullSubgroups;
  VkPhysicalDeviceVulkan12Features en12;
  memset(&en12, 0, sizeof en12);
  en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  en12.pNext = &en13;
  en12.timelineSemaphore = v12.timelineSemaphore;
  en12.shaderInt8 = v12.shaderInt8;
  en12.shaderFloat16 = v12.shaderFloat16;
  en12.storageBuffer8BitAccess = v12.storageBuffer8BitAccess;
  en12.shaderBufferInt64Atomics = v12.shaderBufferInt64Atomics;
  en12.shaderSubgroupExtendedTypes = v12.shaderSubgroupExtendedTypes;
  en12.vulkanMemoryModel = v12.vulkanMemoryModel;
  en12.vulkanMemoryModelDeviceScope = v12.vulkanMemoryModelDeviceScope;
  VkPhysicalDeviceVulkan11Features en11;
  memset(&en11, 0, sizeof en11);
  en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  en11.pNext = &en12;
  en11.storageBuffer16BitAccess = v11.storageBuffer16BitAccess;
  VkPhysicalDeviceFeatures2 en;
  memset(&en, 0, sizeof en);
  en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  en.pNext = &en11;
  en.features.shaderInt64 = f2.features.shaderInt64;
  en.features.shaderInt16 = f2.features.shaderInt16;

  // Resolve the effective subgroup size. The compiler plugin assumes one Mojo
  // warp == one hardware subgroup (64 for rdna, 8 for lavapipe).
  int can_require =
      en13.subgroupSizeControl &&
      (chosen_p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
      chosen_p13.minSubgroupSize <= chosen_warp &&
      chosen_warp <= chosen_p13.maxSubgroupSize;
  if (can_require) {
    required_subgroup = chosen_warp;
    subgroup_size = chosen_warp;
  } else if (chosen_sg.subgroupSize == chosen_warp) {
    required_subgroup = 0;
    subgroup_size = chosen_warp;
  } else {
    fail("device %s reports %u-lane subgroups and cannot be pinned to the "
         "%u-lane warp the %s target requires",
         props.deviceName, chosen_sg.subgroupSize, chosen_warp, arch_name);
    goto fail_init;
  }
  full_subgroups = en13.computeFullSubgroups != 0;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci;
  memset(&qci, 0, sizeof qci);
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = queue_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  const char *exts[2];
  uint32_t nexts = 0;
  if (has_extension(chosen, "VK_KHR_portability_subset"))
    exts[nexts++] = "VK_KHR_portability_subset";
  VkDeviceCreateInfo dci;
  memset(&dci, 0, sizeof dci);
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = &en;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = nexts;
  dci.ppEnabledExtensionNames = exts;
  vr = vkCreateDevice(chosen, &dci, NULL, &dev);
  if (vr != VK_SUCCESS) {
    fail("vkCreateDevice failed: VkResult %d", (int)vr);
    goto fail_init;
  }
  vkGetDeviceQueue(dev, queue_family, 0, &queue);

  // Timeline semaphore for submission completion and HAL events.
  VkSemaphoreTypeCreateInfo stci;
  memset(&stci, 0, sizeof stci);
  stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  stci.initialValue = 0;
  VkSemaphoreCreateInfo sci;
  memset(&sci, 0, sizeof sci);
  sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  sci.pNext = &stci;
  if (!en12.timelineSemaphore ||
      vkCreateSemaphore(dev, &sci, NULL, &timeline) != VK_SUCCESS) {
    fail("device cannot create a timeline semaphore");
    goto fail_init;
  }

  // Descriptor pool and command pool.
  VkDescriptorPoolSize ps;
  ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  ps.descriptorCount = MAX_PENDING * (VK_DRIVER_MAX_BINDINGS + 1);
  VkDescriptorPoolCreateInfo dpi;
  memset(&dpi, 0, sizeof dpi);
  dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpi.maxSets = MAX_PENDING;
  dpi.poolSizeCount = 1;
  dpi.pPoolSizes = &ps;
  vr = vkCreateDescriptorPool(dev, &dpi, NULL, &pool);
  if (vr != VK_SUCCESS) {
    fail("vkCreateDescriptorPool failed: VkResult %d", (int)vr);
    goto fail_init;
  }
  VkCommandPoolCreateInfo cpo;
  memset(&cpo, 0, sizeof cpo);
  cpo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpo.queueFamilyIndex = queue_family;
  vr = vkCreateCommandPool(dev, &cpo, NULL, &cpool);
  if (vr != VK_SUCCESS) {
    fail("vkCreateCommandPool failed: VkResult %d", (int)vr);
    goto fail_init;
  }
  VkCommandBufferAllocateInfo cai;
  memset(&cai, 0, sizeof cai);
  cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cai.commandPool = cpool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = MAX_SUBMITS;
  vr = vkAllocateCommandBuffers(dev, &cai, cmds);
  if (vr != VK_SUCCESS) {
    fail("vkAllocateCommandBuffers failed: VkResult %d", (int)vr);
    goto fail_init;
  }
  if (make_buffer(&params, PARAMS_ARENA)) {
    goto fail_init;
  }
  heap_bytes = 0;
  for (uint32_t i = 0; i < memprops.memoryHeapCount; ++i)
    if (memprops.memoryHeaps[i].size > heap_bytes)
      heap_bytes = memprops.memoryHeaps[i].size;
  const char *e = getenv("MODULAR_VULKAN_SUBMIT_EVERY");
  submit_every = e && atoi(e) > 0 ? atoi(e) : 64;
  open_pipeline_cache();
  initialized = 1;
  return 0;

fail_init: {
  char saved[sizeof error_text];
  memcpy(saved, error_text, sizeof saved);
  initialized = 1; // let shutdown release partial objects
  vkx_shutdown();
  memcpy(error_text, saved, sizeof error_text);
  return -1;
}
}
