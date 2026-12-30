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
// The MAX hardware plugin's driver side: the `M_driver_*` C interface
// (SDK/include/HAL/) over a Vulkan compute executor. A kernel is a SPIR-V
// compute shader module carrying a `mojo.vulkan.abi` launch description
// (LaunchDescription.h); the driver turns each launch's CUDA-style argument
// bytes into storage-buffer bindings and a params buffer, exactly as
// adityaGoCT/mojo-adreno's driver/plugin.cpp does for Adreno, with the
// transport, graph and NPU extensions removed and HAL ownership/event rules
// tightened.
//
//===----------------------------------------------------------------------===//

#include "HAL/M_driver_api.h"

#include "LaunchDescription.h"
#include "Target/lib/Support/StandardStatus.h"
#include "VulkanExecutor.h"
#include "VulkanProtocol.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

namespace {

std::mutex callMutex;
std::string lastError;

struct Answer {
  int status = 0;
  std::string data;
};

void answerFn(void *ctx, int status, const void *data, uint32_t n) {
  auto *a = static_cast<Answer *>(ctx);
  a->status = status;
  if (data && n)
    a->data.assign(static_cast<const char *>(data), n);
}

bool call(uint32_t op, const void *header, uint32_t headerSize,
          const void *payload = nullptr, uint64_t payloadSize = 0,
          std::string *out = nullptr) {
  std::lock_guard<std::mutex> lock(callMutex);
  Answer answer;
  vkx_handle(op, static_cast<const char *>(header), headerSize,
             static_cast<const char *>(payload), payloadSize, answerFn,
             &answer);
  if (answer.status) {
    lastError = answer.data.empty() ? "Vulkan request failed" : answer.data;
    return false;
  }
  if (const char *err = vkx_take_error()) {
    lastError = err;
    return false;
  }
  if (out)
    *out = std::move(answer.data);
  return true;
}

struct DeviceInfo {
  bool available = false;
  std::string name;
  std::string arch;
  std::string error;
  uint64_t alignment = 64;
  uint64_t sharedMemory = 0;
  uint64_t heapBytes = 0;
  uint32_t invocations = 0;
  uint32_t maxSize[3] = {0, 0, 0};
  uint32_t subgroup = 0;
  uint32_t vendor = 0;
  uint32_t deviceType = 0;
};

DeviceInfo deviceInfo;
bool probed = false;
std::mutex probeMutex;

bool splitFields(const std::string &text, std::vector<std::string> &out) {
  size_t at = 0;
  while (true) {
    size_t bar = text.find('|', at);
    out.push_back(text.substr(at, bar == std::string::npos ? std::string::npos
                                                           : bar - at));
    if (bar == std::string::npos)
      break;
    at = bar + 1;
  }
  return out.size() >= 13;
}

bool archMatchesTarget(const std::string &arch) {
#if MODULAR_VULKAN_DEVICE_FILTER == 2
#error "a Vulkan device has no arm in Target/BUILD.bazel local_defines"
#elif MODULAR_VULKAN_DEVICE_FILTER == 1
  return arch == MODULAR_VULKAN_DEVICE_ARCH;
#else
  (void)arch;
  return true;
#endif
}

void ensureProbe() {
  std::lock_guard<std::mutex> lock(probeMutex);
  if (probed)
    return;
  probed = true;
  const char *lib = std::getenv("MODULAR_VULKAN_LIBRARY");
  if (vkx_init(lib ? lib : "") != 0) {
    const char *err = vkx_take_error();
    deviceInfo.error = err ? err : "Vulkan initialization failed";
    std::fprintf(stderr, "VulkanDriverPlugin: %s\n", deviceInfo.error.c_str());
    return;
  }
  std::string info;
  if (!call(OP_INFO, nullptr, 0, nullptr, 0, &info)) {
    deviceInfo.error = lastError;
    std::fprintf(stderr, "VulkanDriverPlugin: %s\n", deviceInfo.error.c_str());
    return;
  }
  std::vector<std::string> fields;
  if (!splitFields(info, fields)) {
    deviceInfo.error = "malformed device info from the Vulkan executor";
    return;
  }
  deviceInfo.name = fields[0];
  deviceInfo.alignment =
      fields[2].empty() ? 64 : std::strtoull(fields[2].c_str(), nullptr, 10);
  deviceInfo.sharedMemory = std::strtoull(fields[3].c_str(), nullptr, 10);
  deviceInfo.invocations =
      static_cast<uint32_t>(std::strtoul(fields[4].c_str(), nullptr, 10));
  for (int i = 0; i < 3; ++i)
    deviceInfo.maxSize[i] =
        static_cast<uint32_t>(std::strtoul(fields[5 + i].c_str(), nullptr, 10));
  deviceInfo.subgroup =
      static_cast<uint32_t>(std::strtoul(fields[8].c_str(), nullptr, 10));
  deviceInfo.vendor =
      static_cast<uint32_t>(std::strtoul(fields[9].c_str(), nullptr, 16));
  deviceInfo.deviceType =
      static_cast<uint32_t>(std::strtoul(fields[10].c_str(), nullptr, 10));
  deviceInfo.heapBytes = std::strtoull(fields[11].c_str(), nullptr, 10);
  deviceInfo.arch = fields[12];
  if (deviceInfo.alignment == 0)
    deviceInfo.alignment = 1;
  if (!archMatchesTarget(deviceInfo.arch)) {
#if MODULAR_VULKAN_DEVICE_FILTER == 1
    std::string target = MODULAR_VULKAN_DEVICE_ARCH;
#else
    std::string target = "(all arches)";
#endif
    deviceInfo.error = "Vulkan device \"" + deviceInfo.name + "\" is arch " +
                       deviceInfo.arch + ", but this build targets " + target;
    std::fprintf(stderr, "VulkanDriverPlugin: %s\n", deviceInfo.error.c_str());
    return;
  }
  deviceInfo.available = true;
}

struct Allocation {
  uint64_t buffer = 0;
  uint64_t baseAddress = 0;
  uint64_t size = 0;
};

std::map<uint64_t, Allocation *> allocations;
std::atomic<uint64_t> liveBytes{0};
uint64_t nextAddress = 1ull << 40;
uint64_t nextBuffer = 1;
uint64_t nextModule = 1;
uint64_t placeholderBuffer = 0;

Allocation *allocationAt(uint64_t address, uint64_t &offset) {
  auto it = allocations.upper_bound(address);
  if (it == allocations.begin())
    return nullptr;
  --it;
  Allocation *a = it->second;
  if (address < a->baseAddress || address >= a->baseAddress + a->size)
    return nullptr;
  offset = address - a->baseAddress;
  return a;
}

} // namespace

struct M_driver_device {
  int unused = 0;
};

struct M_driver_driver {
  M_driver_device device;
};

struct M_driver_context {
  M_driver_device_t device = nullptr;
};

struct M_driver_queue {
  M_driver_context_t context = nullptr;
};

struct M_driver_event {
  M_driver_context_t context = nullptr;
  uint64_t mark = 0;
  bool recorded = false;
};

struct M_driver_memory {
  M_driver_context_t context = nullptr;
  bool host = false;
  void *hostPtr = nullptr;
  bool ownsHost = false;
  Allocation *alloc = nullptr;
  uint64_t base = 0; // byte offset of this view in the allocation
  uint64_t size = 0;
  bool ownsAlloc = false;
};

struct M_driver_runtime_bundle {
  M_driver_context_t context = nullptr;
  std::string spirv;
  vulkan_driver::LaunchDescription description;
  uint64_t module = 0;
};

struct M_driver_function {
  M_driver_context_t context = nullptr;
  uint64_t module = 0;
  vulkan_driver::LaunchDescription description;
};

namespace {

M_driver_status_t failed() { return M_DRIVER_STATUS_UNKNOWN_ERROR; }

M_driver_status_t allocateDevice(M_driver_context_t context, uint64_t size,
                                 M_driver_memory_t *memory) {
  if (!memory)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size == 0) {
    *memory = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  uint64_t id = nextBuffer++;
  uint64_t request[2] = {id, size};
  if (!call(OP_ALLOC, request, sizeof request))
    return failed();
  Allocation *a = new (std::nothrow) Allocation{id, nextAddress, size};
  M_driver_memory *m = new (std::nothrow) M_driver_memory{
      context, false, nullptr, false, a, 0, size, true};
  if (!a || !m) {
    uint64_t freeId = id;
    call(OP_FREE, &freeId, sizeof freeId);
    delete a;
    delete m;
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  allocations[nextAddress] = a;
  // Space allocations 64 KiB apart so no pointer arithmetic can run from one
  // synthetic allocation into the next.
  nextAddress += ((size + 0xffffull) & ~0xffffull) + 0x10000ull;
  liveBytes.fetch_add(size, std::memory_order_relaxed);
  *memory = m;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t releaseDevice(M_driver_memory *m) {
  if (!m)
    return M_DRIVER_STATUS_SUCCESS;
  if (m->host) {
    if (m->ownsHost)
      std::free(m->hostPtr);
    delete m;
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (m->ownsAlloc && m->alloc) {
    Allocation *a = m->alloc;
    uint64_t id = a->buffer;
    if (!call(OP_FREE, &id, sizeof id))
      return failed();
    auto it = allocations.find(a->baseAddress);
    if (it != allocations.end() && it->second == a)
      allocations.erase(it);
    liveBytes.fetch_sub(a->size, std::memory_order_relaxed);
    delete a;
  }
  delete m;
  return M_DRIVER_STATUS_SUCCESS;
}

void ensurePlaceholder() {
  if (placeholderBuffer)
    return;
  uint64_t id = nextBuffer++;
  uint64_t request[2] = {id, 256};
  if (call(OP_ALLOC, request, sizeof request))
    placeholderBuffer = id;
}

void releaseAllState() {
  for (auto &entry : allocations)
    delete entry.second;
  allocations.clear();
  liveBytes.store(0, std::memory_order_relaxed);
  nextAddress = 1ull << 40;
  nextBuffer = 1;
  nextModule = 1;
  placeholderBuffer = 0;
  lastError.clear();
  {
    std::lock_guard<std::mutex> lock(probeMutex);
    deviceInfo = DeviceInfo{};
    probed = false;
  }
}

M_driver_status_t checkMemoryView(M_driver_memory_view_t view) {
  if (!view)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (view->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!view->memory)
    return M_DRIVER_STATUS_BAD_MEMORY;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t checkFill(M_driver_memory_view_t dst, uint64_t valueSize) {
  if (valueSize != 1 && valueSize != 2 && valueSize != 4 && valueSize != 8)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  if (dst->size % valueSize != 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  return M_DRIVER_STATUS_SUCCESS;
}

struct ViewRef {
  bool host = false;
  void *hostPtr = nullptr;
  Allocation *alloc = nullptr;
  uint64_t offset = 0;
};

// Resolves a view for `size` bytes. Returns true when there is data to move;
// false with `status == SUCCESS` for a zero-byte request.
bool resolveView(M_driver_memory_view_t view, uint64_t size, ViewRef &out,
                 M_driver_status_t &status) {
  if (!view) {
    status = M_DRIVER_STATUS_BAD_MEMORY;
    return false;
  }
  if (size == 0) {
    status = M_DRIVER_STATUS_SUCCESS;
    return false;
  }
  if (!view->memory) {
    status = M_DRIVER_STATUS_BAD_MEMORY;
    return false;
  }
  auto *m = reinterpret_cast<M_driver_memory *>(view->memory);
  if (view->offset > m->size || size > m->size - view->offset) {
    status = M_DRIVER_STATUS_INVALID_ARG;
    return false;
  }
  if (m->host) {
    out = ViewRef{true, static_cast<char *>(m->hostPtr) + view->offset, nullptr,
                  0};
    status = M_DRIVER_STATUS_SUCCESS;
    return true;
  }
  if (!m->alloc) {
    status = M_DRIVER_STATUS_BAD_MEMORY;
    return false;
  }
  uint64_t offset = m->base + view->offset;
  if (offset > m->alloc->size || size > m->alloc->size - offset) {
    status = M_DRIVER_STATUS_INVALID_ARG;
    return false;
  }
  out = ViewRef{false, nullptr, m->alloc, offset};
  status = M_DRIVER_STATUS_SUCCESS;
  return true;
}

M_driver_status_t writeBytes(ViewRef dst, const void *src, uint64_t size) {
  if (dst.host) {
    std::memcpy(dst.hostPtr, src, size);
    return M_DRIVER_STATUS_SUCCESS;
  }
  uint64_t header[3] = {dst.alloc->buffer, dst.offset, size};
  return call(OP_WRITE, header, sizeof header, src, size) ? M_DRIVER_STATUS_SUCCESS
                                                          : failed();
}

M_driver_status_t readBytes(ViewRef src, void *dst, uint64_t size) {
  if (src.host) {
    std::memcpy(dst, src.hostPtr, size);
    return M_DRIVER_STATUS_SUCCESS;
  }
  uint64_t header[3] = {src.alloc->buffer, src.offset, size};
  std::string out;
  if (!call(OP_READ, header, sizeof header, nullptr, 0, &out) ||
      out.size() != size)
    return failed();
  std::memcpy(dst, out.data(), size);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t writeView(M_driver_memory_view_t dst, const void *src) {
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!src)
    return M_DRIVER_STATUS_INVALID_ARG;
  ViewRef ref;
  M_driver_status_t s;
  if (!resolveView(dst, dst->size, ref, s))
    return s;
  return writeBytes(ref, src, dst->size);
}

M_driver_status_t readView(void *dst, M_driver_memory_view_t src) {
  if (M_driver_status_t s = checkMemoryView(src))
    return s;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!dst)
    return M_DRIVER_STATUS_INVALID_ARG;
  ViewRef ref;
  M_driver_status_t s;
  if (!resolveView(src, src->size, ref, s))
    return s;
  return readBytes(ref, dst, src->size);
}

M_driver_status_t copyViews(M_driver_memory_view_t dst,
                            M_driver_memory_view_t src) {
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  if (M_driver_status_t s = checkMemoryView(src))
    return s;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (src->size < dst->size)
    return M_DRIVER_STATUS_INVALID_ARG;
  ViewRef d, s;
  M_driver_status_t status;
  if (!resolveView(dst, dst->size, d, status))
    return status;
  if (!resolveView(src, dst->size, s, status))
    return status;
  if (d.host && s.host) {
    std::memmove(d.hostPtr, s.hostPtr, dst->size);
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (s.host)
    return writeBytes(d, s.hostPtr, dst->size);
  if (d.host)
    return readBytes(s, d.hostPtr, dst->size);
  if (d.alloc == s.alloc && d.offset < s.offset + dst->size &&
      s.offset < d.offset + dst->size) {
    // Overlapping ranges in one buffer cannot be one vkCmdCopyBuffer region;
    // stage through host memory.
    std::vector<char> tmp(dst->size);
    if (M_driver_status_t st = readBytes(s, tmp.data(), dst->size))
      return st;
    return writeBytes(d, tmp.data(), dst->size);
  }
  uint64_t header[5] = {d.alloc->buffer, d.offset, s.alloc->buffer, s.offset,
                        dst->size};
  return call(OP_COPY, header, sizeof header) ? M_DRIVER_STATUS_SUCCESS
                                              : failed();
}

M_driver_status_t fillView(M_driver_memory_view_t dst, uint64_t value,
                           uint64_t valueSize) {
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  ViewRef ref;
  M_driver_status_t s;
  if (!resolveView(dst, dst->size, ref, s))
    return s;
  if (ref.host) {
    char *p = static_cast<char *>(ref.hostPtr);
    for (uint64_t i = 0; i < dst->size; i += valueSize)
      std::memcpy(p + i, &value, valueSize);
    return M_DRIVER_STATUS_SUCCESS;
  }
  uint64_t header[5] = {ref.alloc->buffer, ref.offset, dst->size, value,
                        valueSize};
  return call(OP_FILL, header, sizeof header) ? M_DRIVER_STATUS_SUCCESS
                                              : failed();
}

M_driver_status_t executeFunction(M_driver_function_t function,
                                  const M_driver_dim_t &grid,
                                  const M_driver_dim_t &block, void **args,
                                  uint64_t *argSizes, uint32_t numArgs) {
  auto *f = reinterpret_cast<M_driver_function *>(function);
  const vulkan_driver::LaunchDescription &d = f->description;
  if (numArgs != d.argBytes.size())
    return M_DRIVER_STATUS_INVALID_ARG;
  if (numArgs > 0 && (!args || !argSizes))
    return M_DRIVER_STATUS_INVALID_ARG;
  for (uint32_t i = 0; i < numArgs; ++i)
    if (!args[i] || argSizes[i] != d.argBytes[i])
      return M_DRIVER_STATUS_INVALID_ARG;
  if (block.x == 0 || block.y == 0 || block.z == 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (d.buffers.size() + (d.hasParams ? 1 : 0) > VK_DRIVER_MAX_BINDINGS + 1)
    return M_DRIVER_STATUS_INVALID_ARG;

  auto valueAt = [&](const vulkan_driver::LaunchLeaf &leaf, void *out) {
    if (leaf.arg < 0 || static_cast<uint32_t>(leaf.arg) >= numArgs ||
        !args[leaf.arg] ||
        static_cast<uint64_t>(leaf.offset + leaf.bytes) >
            argSizes[leaf.arg])
      return false;
    std::memcpy(out, static_cast<const char *>(args[leaf.arg]) + leaf.offset,
                leaf.bytes);
    return true;
  };

  vkx_launch_t launch{};
  launch.module = f->module;
  std::snprintf(launch.entry, sizeof launch.entry, "%s",
                d.entry.c_str());
  launch.groups[0] = grid.x;
  launch.groups[1] = grid.y;
  launch.groups[2] = grid.z;
  launch.block[0] = block.x;
  launch.block[1] = block.y;
  launch.block[2] = block.z;
  launch.nbind = static_cast<uint32_t>(d.buffers.size());
  std::vector<vkx_binding_t> bindings;
  bindings.reserve(d.buffers.size());

  struct Misaligned {
    M_driver_memory_t scratch;
    Allocation *source;
    uint64_t at;
    uint64_t bytes;
    bool written;
  };
  std::vector<Misaligned> misaligned;

  for (const auto &leaf : d.buffers) {
    uint64_t address = 0, offset = 0;
    if (!valueAt(leaf, &address))
      return M_DRIVER_STATUS_INVALID_ARG;
    if (!address || !leaf.used) {
      ensurePlaceholder();
      if (!placeholderBuffer)
        return failed();
      bindings.push_back(vkx_binding_t{placeholderBuffer, 0});
      continue;
    }
    Allocation *a = allocationAt(address, offset);
    if (!a)
      return M_DRIVER_STATUS_INVALID_ARG;
    if (offset % deviceInfo.alignment) {
      uint64_t tail = a->size - offset;
      M_driver_memory_t scratch = nullptr;
      if (M_driver_status_t st = allocateDevice(f->context, tail, &scratch))
        return st;
      auto *sm = reinterpret_cast<M_driver_memory *>(scratch);
      uint64_t copyHeader[5] = {sm->alloc->buffer, 0, a->buffer, offset, tail};
      if (!call(OP_COPY, copyHeader, sizeof copyHeader)) {
        releaseDevice(sm);
        return failed();
      }
      misaligned.push_back(Misaligned{scratch, a, offset, tail, leaf.written});
      bindings.push_back(vkx_binding_t{sm->alloc->buffer, 0});
      continue;
    }
    bindings.push_back(vkx_binding_t{a->buffer, offset});
  }

  std::string params;
  for (const auto &leaf : d.slots) {
    uint64_t value = 0;
    if (leaf.blockDim >= 0)
      value = leaf.blockDim == 0 ? block.x
              : leaf.blockDim == 1 ? block.y
                                   : block.z;
    else if (!valueAt(leaf, &value))
      return M_DRIVER_STATUS_INVALID_ARG;
    params.append(reinterpret_cast<const char *>(&value), sizeof value);
  }
  if (d.hasParams && params.empty())
    params.assign(8, '\0');
  launch.params_len = static_cast<uint32_t>(params.size());

  std::string body(reinterpret_cast<const char *>(&launch), sizeof launch);
  body.append(reinterpret_cast<const char *>(bindings.data()),
              bindings.size() * sizeof(vkx_binding_t));
  body += params;
  M_driver_status_t result =
      call(OP_LAUNCH, body.data(), static_cast<uint32_t>(body.size()))
          ? M_DRIVER_STATUS_SUCCESS
          : failed();
  for (const Misaligned &x : misaligned) {
    if (x.written) {
      uint64_t copyBack[5] = {x.source->buffer, x.at, 
                              reinterpret_cast<M_driver_memory *>(x.scratch)
                                  ->alloc->buffer,
                              0, x.bytes};
      if (result == M_DRIVER_STATUS_SUCCESS &&
          !call(OP_COPY, copyBack, sizeof copyBack))
        result = failed();
    }
    if (M_driver_status_t st = releaseDevice(
            reinterpret_cast<M_driver_memory *>(x.scratch));
        st != M_DRIVER_STATUS_SUCCESS && result == M_DRIVER_STATUS_SUCCESS)
      result = st;
  }
  return result;
}

thread_local M_driver_native_handle_t currentDriverContext = 0;

} // namespace

extern "C" {

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_status_message([[maybe_unused]] M_driver_driver_t driver,
                        M_driver_status_t status, char *messageBuffer,
                        int64_t messageBufferSize) {
  if (!messageBuffer || messageBufferSize <= 0)
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
  if (status > 0)
    return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
  if (status > -M_DRIVER_NUM_STANDARD_STATUS_CODES) {
    const char *message = standardStatusMessages[-status];
    std::snprintf(messageBuffer, static_cast<size_t>(messageBufferSize), "%s",
                  message);
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_create(M_driver_version *version, M_driver_driver_t *driver) {
  if (!version || !driver)
    return M_DRIVER_STATUS_INVALID_ARG;
  const uint32_t requestedMajor = version->major;
  version->major = M_DRIVER_INTERFACE_VERSION_MAJOR;
  version->minor = M_DRIVER_INTERFACE_VERSION_MINOR;
  version->patch = M_DRIVER_INTERFACE_VERSION_PATCH;
  if (requestedMajor != M_DRIVER_INTERFACE_VERSION_MAJOR)
    return M_DRIVER_STATUS_INCOMPATIBLE_VERSION;
  auto *created = new (std::nothrow) M_driver_driver();
  if (!created)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *driver = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_destroy(M_driver_driver_t driver) {
  if (!driver)
    return M_DRIVER_STATUS_BAD_DRIVER;
  delete driver;
  vkx_shutdown();
  releaseAllState();
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_property([[maybe_unused]] M_driver_driver_t driver,
                  const char *propertyName, void *value) {
  if (!propertyName || !value)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (std::strcmp(propertyName, M_DRIVER_PROPERTY_API) == 0) {
    *static_cast<const char **>(value) = "vulkan";
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (std::strcmp(propertyName, M_DRIVER_PROPERTY_VERSION) == 0) {
    auto *v = static_cast<M_driver_version *>(value);
    v->major = M_DRIVER_INTERFACE_VERSION_MAJOR;
    v->minor = M_DRIVER_INTERFACE_VERSION_MINOR;
    v->patch = M_DRIVER_INTERFACE_VERSION_PATCH;
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_device_count(M_driver_driver_t driver, int64_t *count) {
  if (!driver)
    return M_DRIVER_STATUS_BAD_DRIVER;
  if (!count)
    return M_DRIVER_STATUS_INVALID_ARG;
  ensureProbe();
  *count = deviceInfo.available ? 1 : 0;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_device_get(M_driver_driver_t driver, int64_t deviceId,
                    M_driver_device_t *device) {
  if (!driver)
    return M_DRIVER_STATUS_BAD_DRIVER;
  if (!device)
    return M_DRIVER_STATUS_INVALID_ARG;
  ensureProbe();
  if (deviceId != 0 || !deviceInfo.available)
    return M_DRIVER_STATUS_BAD_DEVICE;
  *device = &driver->device;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_device_property(M_driver_device_t device, const char *propertyName,
                         void *value) {
  if (!device)
    return M_DRIVER_STATUS_BAD_DEVICE;
  if (!propertyName || !value)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_NAME) == 0) {
    std::snprintf(static_cast<char *>(value), M_DRIVER_DEVICE_PROPERTY_MAX_LEN,
                  "%s", deviceInfo.name.c_str());
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (std::strcmp(propertyName, M_DRIVER_DEVICE_PROPERTY_ARCH) == 0) {
    std::snprintf(static_cast<char *>(value), M_DRIVER_DEVICE_PROPERTY_MAX_LEN,
                  "%s", deviceInfo.arch.c_str());
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_device_attribute(M_driver_device_t device,
                          [[maybe_unused]] int32_t attribute,
                          int32_t *value) {
  if (!device)
    return M_DRIVER_STATUS_BAD_DEVICE;
  if (!value)
    return M_DRIVER_STATUS_INVALID_ARG;
  // CUDA-style attribute ids are not part of the Vulkan contract; ids 75 and
  // 76 in particular must not be answered or a loader turns them into a CUDA
  // arch. Target facts live in the build's GPUInfo.
  return M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_context_create(M_driver_device_t device,
                        M_driver_context_t *context) {
  if (!device)
    return M_DRIVER_STATUS_BAD_DEVICE;
  if (!context)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto *created = new (std::nothrow) M_driver_context{device};
  if (!created)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *context = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_context_destroy(M_driver_context_t context) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  delete context;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_context_set_current(M_driver_context_t context) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  currentDriverContext =
      reinterpret_cast<M_driver_native_handle_t>(context);
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_context_get_current_driver_context(
    M_driver_context_t context, M_driver_native_handle_t *driverContext) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!driverContext)
    return M_DRIVER_STATUS_INVALID_ARG;
  *driverContext = currentDriverContext;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_context_set_current_driver_context(
    M_driver_context_t context, M_driver_native_handle_t driverContext) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  currentDriverContext = driverContext;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_context_memory_info(M_driver_context_t context, uint64_t *free,
                             uint64_t *total) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!free || !total)
    return M_DRIVER_STATUS_INVALID_ARG;
  uint64_t capacity = deviceInfo.heapBytes;
  uint64_t live = liveBytes.load(std::memory_order_relaxed);
  *total = capacity;
  *free = live >= capacity ? 0 : capacity - live;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_alloc_pinned(M_driver_context_t context, uint64_t size,
                             M_driver_memory_t *memory) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!memory)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size == 0) {
    *memory = nullptr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  void *ptr = std::malloc(static_cast<size_t>(size));
  if (!ptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  auto *created = new (std::nothrow)
      M_driver_memory{context, true, ptr, true, nullptr, 0, size, false};
  if (!created) {
    std::free(ptr);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  *memory = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_free_pinned(M_driver_context_t context,
                            M_driver_memory_t memory) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return releaseDevice(reinterpret_cast<M_driver_memory *>(memory));
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_alloc_sync(M_driver_context_t context, uint64_t size,
                           M_driver_memory_t *memory) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!memory)
    return M_DRIVER_STATUS_INVALID_ARG;
  return allocateDevice(context, size, memory);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_free_sync(M_driver_context_t context,
                          M_driver_memory_t memory) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return releaseDevice(reinterpret_cast<M_driver_memory *>(memory));
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_alloc_async(M_driver_queue_t queue, uint64_t size,
                            M_driver_memory_t *memory) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (!memory)
    return M_DRIVER_STATUS_INVALID_ARG;
  return allocateDevice(queue->context, size, memory);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_free_async(M_driver_queue_t queue,
                           M_driver_memory_t memory) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return releaseDevice(reinterpret_cast<M_driver_memory *>(memory));
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_wrap(M_driver_context_t context, uint64_t address,
                     uint64_t size, bool owning,
                     M_driver_memory_t *memory) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!memory || address == 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  uint64_t offset = 0;
  Allocation *a = allocationAt(address, offset);
  if (!a)
    return M_DRIVER_STATUS_UNIMPLEMENTED;
  if (offset > a->size || size > a->size - offset)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto *created = new (std::nothrow)
      M_driver_memory{context, false, nullptr, false, a, offset, size, owning};
  if (!created)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *memory = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_unwrap(M_driver_context_t context, M_driver_memory_t memory,
                       uint64_t *address) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!memory)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (!address)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto *m = reinterpret_cast<M_driver_memory *>(memory);
  if (m->host) {
    m->ownsHost = false;
    *address = reinterpret_cast<uint64_t>(m->hostPtr);
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (!m->alloc)
    return M_DRIVER_STATUS_UNIMPLEMENTED;
  m->ownsAlloc = false;
  *address = m->alloc->baseAddress + m->base;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_memory_property(M_driver_memory_t memory, const char *propertyName,
                         void *value) {
  if (!memory)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (!propertyName || !value)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto *m = reinterpret_cast<M_driver_memory *>(memory);
  if (std::strcmp(propertyName, M_DRIVER_MEMORY_PROPERTY_ADDRESS) == 0) {
    if (m->host)
      *static_cast<void **>(value) = m->hostPtr;
    else if (m->alloc)
      *static_cast<void **>(value) =
          reinterpret_cast<void *>(m->alloc->baseAddress + m->base);
    else
      return M_DRIVER_STATUS_BAD_MEMORY;
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (std::strcmp(propertyName,
                  M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS) == 0) {
    if (!m->host)
      return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
    *static_cast<void **>(value) = m->hostPtr;
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (std::strcmp(propertyName, M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE) ==
      0) {
    *static_cast<bool *>(value) = m->host;
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_create(M_driver_context_t context, M_driver_queue_t *queue) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!queue)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto *created = new (std::nothrow) M_driver_queue{context};
  if (!created)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *queue = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_destroy(M_driver_context_t context, M_driver_queue_t queue) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  delete queue;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_property(M_driver_queue_t queue, const char *propertyName,
                        void *value) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (!propertyName || !value)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (std::strcmp(propertyName, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE) == 0) {
    *static_cast<uint64_t *>(value) = reinterpret_cast<uint64_t>(queue);
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_copy_to_device(M_driver_queue_t queue,
                              M_driver_memory_view_t dst, const void *src) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!src)
    return M_DRIVER_STATUS_INVALID_ARG;
  return writeView(dst, src);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_copy_from_device(M_driver_queue_t queue, void *dst,
                                M_driver_memory_view_t src) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t s = checkMemoryView(src))
    return s;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!dst)
    return M_DRIVER_STATUS_INVALID_ARG;
  return readView(dst, src);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_copy_intra_device(M_driver_queue_t queue,
                                 M_driver_memory_view_t dst,
                                 M_driver_memory_view_t src) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return copyViews(dst, src);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_copy_inter_device(M_driver_queue_t queue,
                                 M_driver_memory_view_t dst,
                                 M_driver_memory_view_t src,
                                 M_driver_context_t srcContext) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (!srcContext)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  if (M_driver_status_t s = checkMemoryView(src))
    return s;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_set_memory(M_driver_queue_t queue,
                          M_driver_memory_view_t dst, uint8_t value) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  return fillView(dst, value, 1);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_fill(M_driver_queue_t queue, M_driver_memory_view_t dst,
                    uint64_t value, uint64_t valueSize) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (M_driver_status_t s = checkFill(dst, valueSize))
    return s;
  return fillView(dst, value, valueSize);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_execute(M_driver_queue_t queue, M_driver_function_t function,
                       M_driver_queue_execute_config_t *config, void **args,
                       uint64_t *argSizes, uint32_t numArgs) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (!function)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  if (!config)
    return M_DRIVER_STATUS_INVALID_ARG;
  std::underlying_type_t<M_driver_queue_execute_mode_t> mode;
  std::memcpy(&mode, &config->mode, sizeof mode);
  if (mode == M_DRIVER_QUEUE_EXECUTE_MODE_NPU)
    return M_DRIVER_STATUS_EXECUTE_MODE_NOT_SUPPORTED;
  if (mode != M_DRIVER_QUEUE_EXECUTE_MODE_GPU)
    return M_DRIVER_STATUS_INVALID_ARG;
  const M_driver_queue_execute_config_gpu_t &gpu = config->config.gpu;
  if (gpu.num_attributes > 0 || gpu.shared_mem_bytes > 0)
    return M_DRIVER_STATUS_UNSUPPORTED;
  return executeFunction(function, gpu.grid, gpu.block, args, argSizes,
                         numArgs);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_record_event(M_driver_queue_t queue, M_driver_event_t event) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (!event)
    return M_DRIVER_STATUS_BAD_EVENT;
  std::string out;
  if (!call(OP_MARK, nullptr, 0, nullptr, 0, &out) || out.size() != 8)
    return failed();
  std::memcpy(&event->mark, out.data(), sizeof event->mark);
  event->recorded = true;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_wait_for_events(M_driver_queue_t queue, M_driver_event_t *events,
                               uint32_t numEvents) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (numEvents > 0 && !events)
    return M_DRIVER_STATUS_INVALID_ARG;
  for (uint32_t i = 0; i < numEvents; ++i)
    if (!events[i])
      return M_DRIVER_STATUS_BAD_EVENT;
  for (uint32_t i = 0; i < numEvents; ++i) {
    if (!events[i]->recorded)
      continue;
    uint64_t mark = events[i]->mark;
    if (!call(OP_WAIT, &mark, sizeof mark))
      return failed();
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_synchronize(M_driver_queue_t queue) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  return call(OP_SYNC, nullptr, 0) ? M_DRIVER_STATUS_SUCCESS : failed();
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_queue_is_stream(M_driver_queue_t queue, bool *isStream) {
  if (!queue)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (!isStream)
    return M_DRIVER_STATUS_INVALID_ARG;
  *isStream = true;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_event_create(M_driver_context_t context,
                      M_driver_event_flags_t flags,
                      M_driver_event_t *event) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (flags & ~M_DRIVER_EVENT_FLAGS_ALL)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (!event)
    return M_DRIVER_STATUS_INVALID_ARG;
  auto *created = new (std::nothrow) M_driver_event{context, 0, false};
  if (!created)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *event = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_event_destroy(M_driver_context_t context, M_driver_event_t event) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!event)
    return M_DRIVER_STATUS_BAD_EVENT;
  delete event;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_event_synchronize(M_driver_context_t context,
                           M_driver_event_t event) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!event)
    return M_DRIVER_STATUS_BAD_EVENT;
  if (!event->recorded)
    return M_DRIVER_STATUS_SUCCESS;
  uint64_t mark = event->mark;
  return call(OP_WAIT, &mark, sizeof mark) ? M_DRIVER_STATUS_SUCCESS
                                           : failed();
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_is_event_ready(M_driver_context_t context, M_driver_event_t event,
                        bool *isReady) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!event)
    return M_DRIVER_STATUS_BAD_EVENT;
  if (!isReady)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (!event->recorded) {
    *isReady = true;
    return M_DRIVER_STATUS_SUCCESS;
  }
  std::string out;
  if (!call(OP_QUERY, nullptr, 0, nullptr, 0, &out) || out.size() != 8)
    return failed();
  uint64_t current = 0;
  std::memcpy(&current, out.data(), sizeof current);
  *isReady = current >= event->mark;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_copy_to_device_sync(M_driver_context_t context,
                             M_driver_memory_view_t dst, const void *src) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!src)
    return M_DRIVER_STATUS_INVALID_ARG;
  return writeView(dst, src);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_copy_from_device_sync(M_driver_context_t context, void *dst,
                               M_driver_memory_view_t src) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t s = checkMemoryView(src))
    return s;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (!dst)
    return M_DRIVER_STATUS_INVALID_ARG;
  return readView(dst, src);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_copy_intra_device_sync(M_driver_context_t context,
                                M_driver_memory_view_t dst,
                                M_driver_memory_view_t src) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  return copyViews(dst, src);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_copy_inter_device_sync(M_driver_context_t context,
                                M_driver_memory_view_t dst,
                                M_driver_memory_view_t src,
                                M_driver_context_t srcContext) {
  if (!context || !srcContext)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  if (M_driver_status_t s = checkMemoryView(src))
    return s;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_set_memory_sync(M_driver_context_t context,
                         M_driver_memory_view_t dst, uint8_t value) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t s = checkMemoryView(dst))
    return s;
  return fillView(dst, value, 1);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_fill_sync(M_driver_context_t context, M_driver_memory_view_t dst,
                   uint64_t value, uint64_t valueSize) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (M_driver_status_t s = checkFill(dst, valueSize))
    return s;
  return fillView(dst, value, valueSize);
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_bundle_load(M_driver_context_t context,
                     M_driver_static_bundle_t bundle,
                     [[maybe_unused]] M_driver_bundle_compilation_options_t
                         options,
                     M_driver_runtime_bundle_t *runtimeBundle) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!bundle)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  if (!runtimeBundle)
    return M_DRIVER_STATUS_INVALID_ARG;
  const M_driver_slice &bytes = bundle->mapped_data;
  if (bytes.data == nullptr && bytes.size != 0)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  if (bytes.size < sizeof(uint32_t)) {
    return M_DRIVER_STATUS_INCOMPATIBLE;
  }
  uint32_t magic = 0;
  std::memcpy(&magic, bytes.data, sizeof magic);
  if (magic != 0x07230203)
    return M_DRIVER_STATUS_INCOMPATIBLE;
  if (bytes.size % 4 != 0 || bytes.size < 20)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  auto *created = new (std::nothrow) M_driver_runtime_bundle();
  if (!created)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  created->context = context;
  created->spirv.assign(static_cast<const char *>(bytes.data), bytes.size);
  std::string why;
  if (!vulkan_driver::parseLaunchDescription(created->spirv,
                                             created->description, why)) {
    delete created;
    std::fprintf(stderr, "VulkanDriverPlugin: bundle error: %s\n",
                 why.c_str());
    return M_DRIVER_STATUS_BAD_BUNDLE;
  }
  *runtimeBundle = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_bundle_unload(M_driver_context_t context,
                       M_driver_runtime_bundle_t bundle) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!bundle)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  delete bundle;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_function_load(M_driver_context_t context,
                       M_driver_runtime_bundle_t bundle,
                       const char *functionName, uint64_t functionNameLen,
                       M_driver_function_t *function) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!bundle)
    return M_DRIVER_STATUS_BAD_BUNDLE;
  if (!functionName || !function)
    return M_DRIVER_STATUS_INVALID_ARG;
  std::string name(functionName, functionNameLen);
  const auto &desc = bundle->description;
  bool matches = !desc.kernel.empty() && name == desc.kernel;
  matches = matches || name == desc.entry;
  if (!matches)
    return M_DRIVER_STATUS_UNKNOWN_SYMBOL;
  if (!bundle->module) {
    uint64_t id = nextModule++;
    if (!call(OP_LOAD, &id, sizeof id, bundle->spirv.data(),
              bundle->spirv.size()))
      return failed();
    bundle->module = id;
  }
  auto *created = new (std::nothrow)
      M_driver_function{context, bundle->module, desc};
  if (!created)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  *function = created;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_function_unload(M_driver_context_t context,
                         M_driver_function_t function) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!function)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  delete function;
  return M_DRIVER_STATUS_SUCCESS;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_function_property(M_driver_context_t context,
                           M_driver_function_t function,
                           const char *propertyName, void *value) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!function)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  if (!propertyName || !value)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (std::strcmp(propertyName, M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE) ==
      0) {
    *static_cast<uint64_t *>(value) = function->module;
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_DRIVER_API_EXPORT M_driver_status_t
M_driver_function_set_attribute(M_driver_context_t context,
                                M_driver_function_t function,
                                [[maybe_unused]] int32_t attribute,
                                [[maybe_unused]] int32_t value) {
  if (!context)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (!function)
    return M_DRIVER_STATUS_BAD_FUNCTION;
  return M_DRIVER_STATUS_UNIMPLEMENTED;
}

} // extern "C"
