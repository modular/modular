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

#include "M_driver_dragonfly_qshmem.h"

#include "Context.h"
#include "Error.h"
#include "Memory.h"
#include "Queue.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <new>

struct M_driver_dragonfly_qshmem_comm {
  M_driver_context *ctx;
  QAicQshmemComm *comm;
  uint32_t rank;
};

static_assert(sizeof(QAicQshmemUniqueId) ==
              M_DRIVER_DRAGONFLY_QSHMEM_UNIQUE_ID_BYTES);

namespace {

DriverResult<const QAICDriver *> qshmemDriver(M_driver_context_t context) {
  if (context == nullptr)
    return tl::unexpected(M_DRIVER_STATUS_BAD_CONTEXT);
  const QAICDriver &qaic = context->device.driver.qaic();
  // The stock SDK exports none of the qshmem entry points.
  if (!qaic.hasQshmem())
    return tl::unexpected(M_DRIVER_STATUS_UNSUPPORTED);
  return &qaic;
}

// The SDK refuses to finalize while the communicator's buffers are allocated
// or command buffers still map them.
M_driver_status_t finalize(M_driver_dragonfly_qshmem_comm *comm) {
  M_driver_context *ctx = comm->ctx;
  for (QAicBuf *buf : M_driver_memory::dropQshmem(ctx, comm))
    ctx->freeBufferNow(buf);
  QStatus status = ctx->device.driver.qaic().qaicJitQshmemFinalize(comm->comm);
  delete comm;
  return qStatusToMDriverStatus(status);
}

} // namespace

void M_driver_context::destroyQshmemComms() {
  for (M_driver_dragonfly_qshmem_comm *comm : qshmemComms)
    (void)finalize(comm);
  qshmemComms.clear();
}

M_driver_status_t
M_driver_dragonfly_qshmem_available(M_driver_context_t context,
                                    bool *available) {
  if (context == nullptr)
    return M_DRIVER_STATUS_BAD_CONTEXT;
  if (available == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  *available = context->device.driver.qaic().hasQshmem();
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_dragonfly_qshmem_get_unique_id(M_driver_context_t context,
                                        uint8_t *unique_id) {
  DriverResult<const QAICDriver *> qaic = qshmemDriver(context);
  if (!qaic)
    return qaic.error();
  if (unique_id == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  QAicQshmemUniqueId id = {};
  if (QStatus status = (*qaic)->qaicJitQshmemGetUniqueId(&id);
      status != QS_SUCCESS)
    return qStatusToMDriverStatus(status);
  std::memcpy(unique_id, id.data, sizeof(id.data));
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_dragonfly_qshmem_comm_init(
    M_driver_context_t context, const uint8_t *unique_id, uint32_t rank,
    uint32_t n_ranks, M_driver_dragonfly_qshmem_comm_t *comm) {
  DriverResult<const QAICDriver *> qaic = qshmemDriver(context);
  if (!qaic)
    return qaic.error();
  if (unique_id == nullptr || comm == nullptr || rank >= n_ranks)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<QAicDevice *> dev = context->ensureJitDevice();
  if (!dev)
    return dev.error();
  QAicQshmemUniqueId id = {};
  std::memcpy(id.data, unique_id, sizeof(id.data));
  QAicQshmemComm *qshmemComm = nullptr;
  if (QStatus status = (*qaic)->qaicJitQshmemCommInitRank(
          id, *dev, rank, n_ranks, /*flags=*/0, &qshmemComm);
      status != QS_SUCCESS)
    return qStatusToMDriverStatus(status);
  auto *handle = new (std::nothrow)
      M_driver_dragonfly_qshmem_comm{context, qshmemComm, rank};
  if (handle == nullptr) {
    (*qaic)->qaicJitQshmemFinalize(qshmemComm);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  std::lock_guard<std::mutex> lock(context->commMutex);
  context->qshmemComms.push_back(handle);
  *comm = handle;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_dragonfly_qshmem_malloc(M_driver_dragonfly_qshmem_comm_t comm,
                                 uint64_t size, uint32_t kind,
                                 M_driver_memory_t *memory) {
  if (comm == nullptr || memory == nullptr || size == 0 ||
      kind > M_DRIVER_DRAGONFLY_QSHMEM_TCM)
    return M_DRIVER_STATUS_INVALID_ARG;
  M_driver_context *ctx = comm->ctx;
  const QAICDriver &qaic = ctx->device.driver.qaic();
  QAicBuf *buf = nullptr;
  // Collective, so it runs without the plugin's locks: a peer's call blocks
  // until this one is made.
  if (QStatus status = qaic.qaicJitQshmemMalloc(
          comm->comm, ctx->jitDevice, comm->rank, size,
          static_cast<QAicQshmemMallocKind_t>(kind), &buf);
      status != QS_SUCCESS || buf == nullptr)
    return status == QS_SUCCESS ? M_DRIVER_STATUS_OUT_OF_MEMORY
                                : qStatusToMDriverStatus(status);
  DriverResult<M_driver_memory_t> mem =
      M_driver_memory::adoptQshmem(comm, ctx, buf, size);
  if (!mem) {
    qaic.qaicJitBufferFree(buf);
    return mem.error();
  }
  *memory = *mem;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_dragonfly_qshmem_finalize(M_driver_dragonfly_qshmem_comm_t comm) {
  if (comm == nullptr)
    return M_DRIVER_STATUS_INVALID_ARG;
  M_driver_context *ctx = comm->ctx;
  {
    std::lock_guard<std::mutex> lock(ctx->commMutex);
    auto it = std::find(ctx->qshmemComms.begin(), ctx->qshmemComms.end(), comm);
    if (it == ctx->qshmemComms.end())
      return M_DRIVER_STATUS_INVALID_ARG;
    ctx->qshmemComms.erase(it);
  }
  return finalize(comm);
}
