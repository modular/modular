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

#include "Memory.h"
#include "Queue.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// Bounds the host buffer a staged copy or fill goes through, so a multi-GiB
// transfer doesn't need a host allocation its own size. A multiple of every
// fill pattern size, so each chunk starts the pattern in phase.
constexpr uint64_t kStagingChunkBytes = 64ull * 1024 * 1024;

bool viewInBounds(M_driver_memory_view_t view) {
  return view->offset <= view->memory->byteSize &&
         view->size <= view->memory->byteSize - view->offset;
}

uint8_t *hostBytes(M_driver_memory_view_t view) {
  return static_cast<uint8_t *>(view->memory->hostPtr) + view->offset;
}

void writePattern(uint8_t *out, uint64_t size, uint64_t pattern,
                  uint64_t patternSize) {
  if (patternSize == 1 || pattern == 0) {
    std::memset(out, static_cast<uint8_t>(pattern), static_cast<size_t>(size));
    return;
  }
  for (uint64_t i = 0; i < size; ++i)
    out[i] = static_cast<uint8_t>((pattern >> (8 * (i % patternSize))) & 0xFF);
}

// Pinned allocations' sizes, keyed on their host address. Any context may wrap
// pinned memory, so these are process-wide.
struct PinnedRegistry {
  std::shared_mutex mu;
  std::map<uint64_t, uint64_t> pinned;

  // A destroyed pinned block that in-band host copies may still read or
  // write, with the submission count each such queue has to reach first.
  struct DeferredFree {
    void *ptr;
    std::vector<std::pair<M_driver_queue *, uint64_t>> waits;
  };
  // Guarded by `mu`.
  std::vector<DeferredFree> deferredFrees;
};

PinnedRegistry &pinnedRegistry() {
  static PinnedRegistry r;
  return r;
}

// Caller holds `pins.mu` exclusively.
void freeFinishedLocked(PinnedRegistry &pins,
                        M_driver_queue *destroyed = nullptr,
                        bool drained = false) {
  // One read of a queue's counter serves every block that waits for it.
  std::unordered_map<M_driver_queue *, uint64_t> completed;
  std::erase_if(pins.deferredFrees, [&](PinnedRegistry::DeferredFree &block) {
    bool unfinished = false;
    std::erase_if(block.waits, [&](const auto &wait) {
      if (wait.first == destroyed) {
        unfinished |= !drained;
        return true;
      }
      auto [it, inserted] = completed.try_emplace(wait.first, 0);
      if (inserted)
        it->second = wait.first->completedCount();
      return it->second >= wait.second;
    });
    if (unfinished)
      return true;
    if (!block.waits.empty())
      return false;
    std::free(block.ptr);
    return true;
  });
}

DeviceAddressRegistry &registry(M_driver_context_t ctx) {
  return ctx->addresses;
}

// Caller holds `reg.mu`, shared or exclusive.
std::map<uint64_t, Allocation>::iterator findLocked(DeviceAddressRegistry &reg,
                                                    uint64_t address) {
  auto &allocations = reg.allocations;
  auto it = allocations.upper_bound(address);
  if (it == allocations.begin())
    return allocations.end();
  --it;
  if (address - it->first >= it->second.byteSize)
    return allocations.end();
  return it;
}

// Drops the views of `buf`. Caller holds `reg.mu`.
void eraseViewsLocked(DeviceAddressRegistry &reg, QAicBuf *buf) {
  auto &views = reg.views;
  auto view = views.lower_bound(ViewKey{buf, 0, 0});
  while (view != views.end() && std::get<0>(view->first) == buf) {
    reg.allocations.erase(view->second);
    view = views.erase(view);
  }
}

// Caller holds `reg.mu`.
DriverResult<uint64_t> registerLocked(DeviceAddressRegistry &reg,
                                      const Allocation &allocation) {
  uint64_t base = reg.nextAddress;
  uint64_t end = 0;
  if (__builtin_add_overflow(base, allocation.byteSize, &end) ||
      end > UINT64_MAX - kDeviceBufferAlign)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  reg.nextAddress = (end + kDeviceBufferAlign) &
                    ~static_cast<uint64_t>(kDeviceBufferAlign - 1);
  reg.allocations.emplace(base, allocation);
  return base;
}

M_driver_status_t qStatusForAlloc(QStatus s) {
  switch (s) {
  case QS_SUCCESS:
    return M_DRIVER_STATUS_SUCCESS;
  case QS_NOMEM:
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  case QS_INVAL:
    return M_DRIVER_STATUS_INVALID_ARG;
  default:
    return M_DRIVER_STATUS_BAD_MEMORY;
  }
}

M_driver_status_t qStatusForOp(QStatus s) {
  switch (s) {
  case QS_SUCCESS:
    return M_DRIVER_STATUS_SUCCESS;
  case QS_INVAL:
    return M_DRIVER_STATUS_INVALID_ARG;
  default:
    return M_DRIVER_STATUS_BAD_MEMORY;
  }
}

} // namespace

DriverResult<M_driver_memory_t>
M_driver_memory::allocSync(M_driver_context_t ctx, uint64_t size) {
  if (ctx == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_BAD_CONTEXT);
  if (size == 0)
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);

  const QAICDriver &qaic = ctx->device.driver.qaic();
  DriverResult<QAicDevice *> devOr = ctx->ensureJitDevice();
  if (!devOr)
    return tl::unexpected(devOr.error());
  QAicDevice *dev = *devOr;

  QAicBufSpec_t spec = {
      .type = QAIC_BUFFER_TYPE_DEV_DDR,
      .ioType = QAIC_DEV_BUF_IO_RW,
      .size = M_driver_context::sizeClass(size),
      .align = kDeviceBufferAlign,
      // Expose the buffer to all NSPs; leaving this unset leaves cross-NSP DMA
      // access unconfigured. Mirrors legacy DeviceContext impl.
      .computeUnitBitMap = ~0ULL,
  };

  QAicBuf *buf = nullptr;
  auto allocate = [&]() -> M_driver_status_t {
    if ((buf = ctx->takePooledBuffer(size)) != nullptr)
      return M_DRIVER_STATUS_SUCCESS;
    QStatus st = qaic.qaicJitDeviceBufferAlloc(dev, &spec, &buf);
    if (st != QS_SUCCESS || buf == nullptr) {
      buf = nullptr;
      return st == QS_SUCCESS ? M_DRIVER_STATUS_OUT_OF_MEMORY
                              : qStatusForAlloc(st);
    }
    return M_DRIVER_STATUS_SUCCESS;
  };
  M_driver_status_t status = allocate();
  // Buffers released since the queue's last finished submission join the pool
  // once it drains.
  if (status == M_DRIVER_STATUS_OUT_OF_MEMORY) {
    if (M_driver_queue *queue = ctx->liveQueue()) {
      (void)queue->waitIdle();
      status = allocate();
    }
  }
  if (status != M_DRIVER_STATUS_SUCCESS)
    return tl::unexpected(status);

  // A pooled buffer may still be mapped by recorded launches, so a failure
  // hands `buf` back to the pool rather than to the SDK.
  auto *mem = new (std::nothrow) M_driver_memory(ctx, buf, size);
  if (!mem) {
    ctx->releaseBuffer(buf, size);
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  }

  DriverResult<uint64_t> address;
  {
    DeviceAddressRegistry &reg = registry(ctx);
    std::lock_guard<std::shared_mutex> lock(reg.mu);
    address = registerLocked(reg, {buf, size, mem, /*bufOffset=*/0,
                                   /*rootBase=*/0});
  }
  if (!address) {
    delete mem;
    ctx->releaseBuffer(buf, size);
    return tl::unexpected(address.error());
  }
  mem->address = *address;
  return mem;
}

DriverResult<M_driver_memory_t>
M_driver_memory::adoptQshmem(M_driver_dragonfly_qshmem_comm *comm,
                             M_driver_context_t ctx, QAicBuf *buf,
                             uint64_t size) {
  auto *mem = new (std::nothrow) M_driver_memory(ctx, buf, size);
  if (!mem)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  mem->qshmem = true;
  Allocation allocation{buf, size, mem, /*bufOffset=*/0, /*rootBase=*/0};
  allocation.qshmem = comm;
  DriverResult<uint64_t> address;
  {
    DeviceAddressRegistry &reg = registry(ctx);
    std::lock_guard<std::shared_mutex> lock(reg.mu);
    address = registerLocked(reg, allocation);
  }
  if (!address) {
    delete mem;
    return tl::unexpected(address.error());
  }
  mem->address = *address;
  return mem;
}

std::vector<QAicBuf *>
M_driver_memory::dropQshmem(M_driver_context_t ctx,
                            M_driver_dragonfly_qshmem_comm *comm) {
  std::vector<QAicBuf *> bufs;
  DeviceAddressRegistry &reg = registry(ctx);
  std::lock_guard<std::shared_mutex> lock(reg.mu);
  auto &allocations = reg.allocations;
  for (auto it = allocations.begin(); it != allocations.end();) {
    // `eraseViewsLocked` drops the views.
    if (it->second.qshmem != comm || it->second.rootBase != 0) {
      ++it;
      continue;
    }
    bufs.push_back(it->second.buf);
    it = allocations.erase(it);
  }
  for (QAicBuf *buf : bufs)
    eraseViewsLocked(reg, buf);
  return bufs;
}

DriverResult<M_driver_memory_t>
M_driver_memory::allocPinned(M_driver_context_t ctx, uint64_t size) {
  if (ctx == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_BAD_CONTEXT);
  if (size == 0)
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);

  void *ptr = std::malloc(size);
  if (ptr == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  auto *mem = new (std::nothrow) M_driver_memory(ctx, /*buffer=*/nullptr, size);
  if (!mem) {
    std::free(ptr);
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  }
  mem->hostPtr = ptr;
  mem->ownsHost = true;
  PinnedRegistry &pins = pinnedRegistry();
  std::lock_guard<std::shared_mutex> lock(pins.mu);
  pins.pinned[reinterpret_cast<uint64_t>(ptr)] = size;
  freeFinishedLocked(pins);
  return mem;
}

M_driver_status_t M_driver_memory::destroy(M_driver_context_t ctx,
                                           M_driver_memory_t mem) {
  if (ctx == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (mem == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (mem->ctx != ctx)
    return M_DRIVER_STATUS_BAD_MEMORY;

  // Land any deferred copy into or out of this memory before freeing it, and
  // free it even if that fails, so a device fault doesn't leak it. A view or a
  // non-owning wrap frees nothing, so it doesn't wait: its buffer outlives it,
  // a launch that writes the buffer lands the copies first, and the owner's
  // free lands the rest. Waiting here would make every host copy that wraps
  // its device address for the call wait for the whole queue.
  DeviceAddressRegistry &reg = registry(ctx);
  bool ownsBuffer = false;
  if (mem->buf != nullptr) {
    std::shared_lock<std::shared_mutex> lock(reg.mu);
    auto it = reg.allocations.find(mem->address);
    ownsBuffer = it != reg.allocations.end() && it->second.owner == mem;
  }
  if (mem->byteSize != 0 && ownsBuffer) {
    if (M_driver_queue *queue = ctx->liveQueue())
      queue->flushOrDropHostCopiesTouching({mem->buf});
  }
  if (mem->byteSize != 0 && mem->ownsHost)
    M_driver_queue::flushOrDropHostCopiesInto(mem->hostPtr, mem->byteSize);

  if (mem->ownsHost) {
    PinnedRegistry &pins = pinnedRegistry();
    std::lock_guard<std::shared_mutex> lock(pins.mu);
    pins.pinned.erase(reinterpret_cast<uint64_t>(mem->hostPtr));
    // An in-band host copy still in flight reads or writes the block, so it's
    // freed once every queue with such copies has finished them.
    auto waits = M_driver_queue::unfinishedInBandCopies();
    if (waits.empty())
      std::free(mem->hostPtr);
    else
      pins.deferredFrees.push_back({mem->hostPtr, std::move(waits)});
    freeFinishedLocked(pins);
  }

  QAicBuf *owned = nullptr;
  uint64_t ownedSize = 0;
  M_driver_dragonfly_qshmem_comm *ownedQshmem = nullptr;
  // Only the owner changes the registry; a view or a non-owning wrap, which
  // launches create and free per argument, never takes the lock exclusively.
  if (mem->buf != nullptr && ownsBuffer) {
    std::lock_guard<std::shared_mutex> lock(reg.mu);
    auto &allocations = reg.allocations;
    auto it = allocations.find(mem->address);
    if (it != allocations.end() && it->second.owner == mem) {
      owned = it->second.buf;
      ownedSize = it->second.byteSize;
      ownedQshmem = it->second.qshmem;
      allocations.erase(it);
      // Drop the root's views too, so a pooled buffer that's reused never
      // resolves through a stale view.
      eraseViewsLocked(reg, owned);
    }
  }
  if (owned != nullptr && ownedQshmem != nullptr)
    ctx->freeBufferNow(owned);
  else if (owned != nullptr)
    ctx->releaseBuffer(owned, ownedSize);
  delete mem;
  return M_DRIVER_STATUS_SUCCESS;
}

DriverResult<M_driver_memory_t> M_driver_memory::wrap(M_driver_context_t ctx,
                                                      uint64_t address,
                                                      uint64_t size,
                                                      bool owning) {
  if (ctx == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_BAD_CONTEXT);
  if (address == 0)
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);

  // Any context may wrap pinned memory to stage host copies through it.
  // Pinned memory keeps its host address, which is below every device
  // address.
  if (address < kAddressBase) {
    PinnedRegistry &pins = pinnedRegistry();
    std::shared_lock<std::shared_mutex> lock(pins.mu);
    auto pin = pins.pinned.upper_bound(address);
    if (pin != pins.pinned.begin() &&
        address - std::prev(pin)->first < std::prev(pin)->second) {
      --pin;
      if (owning || size > pin->second - (address - pin->first))
        return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);
      auto *mem =
          new (std::nothrow) M_driver_memory(ctx, /*buffer=*/nullptr, size);
      if (!mem)
        return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
      mem->hostPtr = reinterpret_cast<void *>(address);
      mem->address = address;
      return mem;
    }
  }

  // An empty non-owning wrap, which only queries an address, registers no
  // view and takes no ownership, so it only reads the registry.
  bool readsOnly = !owning && size == 0;
  DeviceAddressRegistry &reg = registry(ctx);
  std::shared_lock<std::shared_mutex> sharedLock(reg.mu, std::defer_lock);
  std::unique_lock<std::shared_mutex> exclusiveLock(reg.mu, std::defer_lock);
  if (readsOnly)
    sharedLock.lock();
  else
    exclusiveLock.lock();

  auto it = findLocked(reg, address);
  if (it == reg.allocations.end()) {
    // An empty non-owning view needs no backing buffer, e.g. over the
    // `unsafe_dangling()` address or one past the end of an allocation.
    if (owning || size != 0)
      return tl::unexpected(M_DRIVER_STATUS_BAD_MEMORY);
    auto *mem = new (std::nothrow) M_driver_memory(ctx, /*buffer=*/nullptr, 0);
    if (!mem)
      return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
    mem->address = address;
    return mem;
  }

  Allocation &allocation = it->second;
  uint64_t offset = address - it->first;
  if (size > allocation.byteSize - offset)
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);
  // The owner frees the whole buffer, so only a wrap of its base may own it.
  if (owning && (offset != 0 || allocation.rootBase != 0))
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);

  QAicBuf *buf = allocation.buf;
  uint64_t bufOffset = allocation.bufOffset + offset;
  auto *mem = new (std::nothrow) M_driver_memory(ctx, buf, size);
  if (!mem)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  mem->address = address;
  mem->bufOffset = bufOffset;
  mem->qshmem = allocation.qshmem != nullptr;
  // A launch maps an argument from its address to the end of the range that
  // holds it. A view that stops short of that end gets its own address range,
  // so a launch maps only the view's bytes.
  if (!owning && size != 0 && size < allocation.byteSize - offset) {
    uint64_t rootBase =
        allocation.rootBase != 0 ? allocation.rootBase : it->first;
    ViewKey key{buf, bufOffset, size};
    auto &views = reg.views;
    if (auto view = views.find(key); view != views.end()) {
      mem->address = view->second;
    } else {
      DriverResult<uint64_t> viewAddress =
          registerLocked(reg, {buf, size, /*owner=*/nullptr, bufOffset,
                               rootBase, allocation.qshmem});
      if (!viewAddress) {
        delete mem;
        return tl::unexpected(viewAddress.error());
      }
      mem->address = *viewAddress;
      views.emplace(key, mem->address);
    }
  }

  if (owning)
    allocation.owner = mem;
  return mem;
}

M_driver_status_t M_driver_memory::unwrap(M_driver_context_t ctx,
                                          M_driver_memory_t mem) {
  if (ctx == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (mem == nullptr || mem->ctx != ctx)
    return M_DRIVER_STATUS_BAD_MEMORY;
  // A pinned allocation has no device address to hand back; a view of one
  // owns nothing to release.
  if (mem->hostPtr != nullptr)
    return mem->ownsHost ? M_DRIVER_STATUS_INVALID_ARG
                         : M_DRIVER_STATUS_SUCCESS;
  DeviceAddressRegistry &reg = registry(mem->ctx);
  std::lock_guard<std::shared_mutex> lock(reg.mu);
  auto &allocations = reg.allocations;
  auto it = allocations.find(mem->address);
  if (it != allocations.end() && it->second.owner == mem)
    it->second.owner = nullptr;
  return M_DRIVER_STATUS_SUCCESS;
}

DriverResult<M_driver_memory::Resolved>
M_driver_memory::resolve(M_driver_context_t ctx, uint64_t address) {
  DeviceAddressRegistry &reg = registry(ctx);
  std::shared_lock<std::shared_mutex> lock(reg.mu);
  auto &allocations = reg.allocations;
  auto it = allocations.upper_bound(address);
  if (it == allocations.begin())
    return tl::unexpected(M_DRIVER_STATUS_BAD_MEMORY);
  --it;
  const Allocation &allocation = it->second;
  uint64_t offset = address - it->first;
  if (offset > allocation.byteSize)
    return tl::unexpected(M_DRIVER_STATUS_BAD_MEMORY);
  return Resolved{allocation.buf, allocation.bufOffset + offset,
                  allocation.byteSize - offset,
                  allocation.rootBase != 0 ? allocation.rootBase : it->first,
                  allocation.qshmem != nullptr};
}

void M_driver_memory::freeFinishedPinned(M_driver_queue *destroyed,
                                         bool drained) {
  PinnedRegistry &pins = pinnedRegistry();
  std::lock_guard<std::shared_mutex> lock(pins.mu);
  freeFinishedLocked(pins, destroyed, drained);
}

bool M_driver_memory::isPinnedHostRange(const void *ptr, uint64_t size) {
  const auto address = reinterpret_cast<uint64_t>(ptr);
  PinnedRegistry &pins = pinnedRegistry();
  std::shared_lock<std::shared_mutex> lock(pins.mu);
  auto &pinned = pins.pinned;
  auto pin = pinned.upper_bound(address);
  if (pin == pinned.begin())
    return false;
  --pin;
  uint64_t offset = address - pin->first;
  return offset < pin->second && size <= pin->second - offset;
}

M_driver_status_t M_driver_memory::copyFromHost(M_driver_memory_t mem,
                                                uint64_t offset,
                                                const void *hostData,
                                                uint64_t size) {
  if (mem == nullptr || mem->ctx == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (hostData == nullptr && size > 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  if ((offset + size) > mem->byteSize)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;

  if (mem->hostPtr != nullptr) {
    std::memcpy(static_cast<uint8_t *>(mem->hostPtr) + offset, hostData,
                static_cast<size_t>(size));
    return M_DRIVER_STATUS_SUCCESS;
  }

  const QAICDriver &qaic = mem->ctx->device.driver.qaic();
  QData host = {};
  host.size = static_cast<size_t>(size);
  host.data = const_cast<uint8_t *>(static_cast<const uint8_t *>(hostData));

  QStatus st = qaic.qaicJitDeviceBufferCopy(mem->buf, &host, Q_DIR_TO_DEV,
                                            mem->bufOffset + offset);
  return qStatusForOp(st);
}

M_driver_status_t M_driver_memory::stagedFill(M_driver_memory_view_t dst,
                                              uint64_t pattern,
                                              uint64_t patternSize) {
  if (dst == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (dst->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (!viewInBounds(dst))
    return M_DRIVER_STATUS_INVALID_ARG;
  if (dst->memory->hostPtr != nullptr) {
    writePattern(hostBytes(dst), dst->size, pattern, patternSize);
    return M_DRIVER_STATUS_SUCCESS;
  }

  uint64_t chunk = std::min(dst->size, kStagingChunkBytes);
  std::unique_ptr<uint8_t[]> staging(new (std::nothrow)
                                         uint8_t[static_cast<size_t>(chunk)]);
  if (staging == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  writePattern(staging.get(), chunk, pattern, patternSize);
  for (uint64_t begin = 0; begin < dst->size; begin += chunk) {
    uint64_t n = std::min(chunk, dst->size - begin);
    if (M_driver_status_t status = dst->memory->copyFromHost(
            dst->memory, dst->offset + begin, staging.get(), n);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory::stagedCopy(M_driver_memory_view_t dst,
                                              M_driver_memory_view_t src) {
  if (dst == nullptr || src == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (dst->memory == nullptr || src->memory == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (dst->size != src->size)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (!viewInBounds(dst) || !viewInBounds(src))
    return M_DRIVER_STATUS_INVALID_ARG;
  uint64_t size = dst->size;

  M_driver_memory_t dstMem = dst->memory;
  M_driver_memory_t srcMem = src->memory;
  // A pinned side is host memory, so it needs no staging.
  if (dstMem->hostPtr != nullptr && srcMem->hostPtr != nullptr) {
    std::memmove(hostBytes(dst), hostBytes(src), static_cast<size_t>(size));
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (srcMem->hostPtr != nullptr)
    return dstMem->copyFromHost(dstMem, dst->offset, hostBytes(src), size);
  if (dstMem->hostPtr != nullptr)
    return srcMem->copyToHost(srcMem, src->offset, hostBytes(dst), size);

  uint64_t chunk = std::min(size, kStagingChunkBytes);
  std::unique_ptr<uint8_t[]> staging(new (std::nothrow)
                                         uint8_t[static_cast<size_t>(chunk)]);
  if (staging == nullptr)
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  // Like memmove: walk backward when the destination overlaps the source from
  // above, so no chunk reads bytes an earlier chunk already overwrote.
  bool backward = dstMem == srcMem && dst->offset > src->offset;
  uint64_t numChunks = (size + chunk - 1) / chunk;
  for (uint64_t i = 0; i < numChunks; ++i) {
    uint64_t begin = (backward ? numChunks - 1 - i : i) * chunk;
    uint64_t n = std::min(chunk, size - begin);
    if (M_driver_status_t status =
            srcMem->copyToHost(srcMem, src->offset + begin, staging.get(), n);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
    if (M_driver_status_t status =
            dstMem->copyFromHost(dstMem, dst->offset + begin, staging.get(), n);
        status != M_DRIVER_STATUS_SUCCESS)
      return status;
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_memory::copyToHost(M_driver_memory_t mem,
                                              uint64_t offset, void *hostData,
                                              uint64_t size) {
  if (mem == nullptr || mem->ctx == nullptr)
    return M_DRIVER_STATUS_BAD_MEMORY;
  if (hostData == nullptr && size > 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  if ((offset + size) > mem->byteSize)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;

  if (mem->hostPtr != nullptr) {
    std::memcpy(hostData, static_cast<const uint8_t *>(mem->hostPtr) + offset,
                static_cast<size_t>(size));
    return M_DRIVER_STATUS_SUCCESS;
  }

  const QAICDriver &qaic = mem->ctx->device.driver.qaic();
  QData host = {};
  host.size = static_cast<size_t>(size);
  host.data = static_cast<uint8_t *>(hostData);

  QStatus st = qaic.qaicJitDeviceBufferCopy(mem->buf, &host, Q_DIR_FROM_DEV,
                                            mem->bufOffset + offset);
  return qStatusForOp(st);
}
