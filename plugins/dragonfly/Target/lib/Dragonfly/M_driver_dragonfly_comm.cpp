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

#include "M_driver_dragonfly_comm.h"

#include "Context.h"
#include "Error.h"
#include "Memory.h"
#include "Queue.h"

#include <map>
#include <mutex>
#include <new>
#include <vector>

struct M_driver_dragonfly_comm {
  M_driver_context *ctx;
  QAicQcclComm *comm;
  uint32_t rank;
  uint32_t nRanks;
};

namespace {

// Hands every rank of a new communicator the same unique ID. The first rank to
// arrive mints it, and the entry goes once every rank has taken it.
// Ranks forming the same comm rendezvous here for its QCCL unique id. An
// entry lives until every rank has taken the id, or until any rank's init
// fails, so a retry starts a fresh group instead of joining a half-finished
// one.
struct PendingGroups {
  struct Pending {
    QAicQcclUniqueId id = {};
    size_t joined = 0;
  };
  std::mutex mutex;
  std::map<DragonflyCommKey, Pending> pending;
};

PendingGroups &pendingGroups() {
  static PendingGroups &groups = *new PendingGroups;
  return groups;
}

DriverResult<QAicQcclUniqueId> joinGroup(const QAICDriver &qaic,
                                         const DragonflyCommKey &key) {
  PendingGroups &groups = pendingGroups();
  std::lock_guard<std::mutex> lock(groups.mutex);
  auto [it, inserted] = groups.pending.try_emplace(key);
  if (inserted) {
    if (QStatus status = qaic.qaicQcclGetUniqueId(&it->second.id);
        status != QS_SUCCESS) {
      groups.pending.erase(it);
      return tl::unexpected(qStatusToMDriverStatus(status));
    }
  }
  QAicQcclUniqueId id = it->second.id;
  if (++it->second.joined == key.size())
    groups.pending.erase(it);
  return id;
}

void abandonGroup(const DragonflyCommKey &key) {
  PendingGroups &groups = pendingGroups();
  std::lock_guard<std::mutex> lock(groups.mutex);
  groups.pending.erase(key);
}

DriverResult<uint64_t> elementBytes(uint32_t dtype) {
  switch (static_cast<QAicIoDataTypeEnum>(dtype)) {
  case QAIC_FLOAT16_TYPE:
  case QAIC_BFLOAT16_TYPE:
    return 2;
  case QAIC_INT32_I_TYPE:
    return 4;
  case QAIC_INT64_I_TYPE:
    return 8;
  default:
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);
  }
}

// QCCL addresses a buffer by element offset.
struct Operand {
  QAicBuf *buf;
  uint64_t elementOffset;
};

DriverResult<Operand> operand(M_driver_context_t ctx, uint64_t address,
                              uint64_t elemBytes, uint64_t count) {
  DriverResult<M_driver_memory::Resolved> resolved =
      M_driver_memory::resolve(ctx, address);
  if (!resolved)
    return tl::unexpected(resolved.error());
  if (resolved->offset % elemBytes != 0 || resolved->length / elemBytes < count)
    return tl::unexpected(M_DRIVER_STATUS_INVALID_ARG);
  return Operand{resolved->buf, resolved->offset / elemBytes};
}

// Enqueues `launch` on the queue's collective stream, ordered on the device
// after the queue's earlier work and before its later work.
template <typename Launch>
M_driver_status_t
runCollective(M_driver_queue_t queue, const std::vector<QAicBuf *> &read,
              const std::vector<QAicBuf *> &written, Launch launch) {
  return queue->submitCollective(read, written, launch);
}

} // namespace

void M_driver_context::destroyComms() {
  const QAICDriver &qaic = device.driver.qaic();
  for (auto &[key, comm] : comms) {
    qaic.qaicQcclCommDestroy(comm->comm);
    delete comm;
  }
  comms.clear();
}

M_driver_status_t
M_driver_dragonfly_comm_get(const M_driver_context_t *contexts,
                            uint32_t n_ranks, uint32_t rank,
                            M_driver_dragonfly_comm_t *comm) {
  if (contexts == nullptr || comm == nullptr || rank >= n_ranks)
    return M_DRIVER_STATUS_INVALID_ARG;
  DragonflyCommKey key(n_ranks);
  for (uint32_t r = 0; r < n_ranks; ++r) {
    if (contexts[r] == nullptr)
      return M_DRIVER_STATUS_BAD_CONTEXT;
    key[r] = contexts[r]->serial;
  }
  M_driver_context *context = contexts[rank];
  {
    std::lock_guard<std::mutex> lock(context->commMutex);
    if (auto it = context->comms.find(key); it != context->comms.end()) {
      *comm = it->second;
      return M_DRIVER_STATUS_SUCCESS;
    }
  }

  DriverResult<QAicDevice *> dev = context->ensureJitDevice();
  if (!dev) {
    abandonGroup(key);
    return dev.error();
  }
  const QAICDriver &qaic = context->device.driver.qaic();
  DriverResult<QAicQcclUniqueId> uniqueId = joinGroup(qaic, key);
  if (!uniqueId)
    return uniqueId.error();
  QAicQcclComm *qcclComm = nullptr;
  QStatus status =
      qaic.qaicQcclCommInitRank(*uniqueId, *dev, rank, n_ranks, &qcclComm);
  if (status != QS_SUCCESS) {
    abandonGroup(key);
    return qStatusToMDriverStatus(status);
  }
  auto *handle = new (std::nothrow)
      M_driver_dragonfly_comm{context, qcclComm, rank, n_ranks};
  if (handle == nullptr) {
    qaic.qaicQcclCommDestroy(qcclComm);
    return M_DRIVER_STATUS_OUT_OF_MEMORY;
  }
  std::lock_guard<std::mutex> lock(context->commMutex);
  context->comms.emplace(std::move(key), handle);
  *comm = handle;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_dragonfly_all_reduce_sum(
    M_driver_queue_t queue, M_driver_dragonfly_comm_t comm, uint64_t src,
    uint64_t dst, uint32_t dtype, uint64_t count) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (comm == nullptr || comm->ctx != queue->ctx)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<uint64_t> elemBytesOr = elementBytes(dtype);
  if (!elemBytesOr)
    return elemBytesOr.error();
  uint64_t elemBytes = *elemBytesOr;
  DriverResult<Operand> in = operand(queue->ctx, src, elemBytes, count);
  if (!in)
    return in.error();
  DriverResult<Operand> out = operand(queue->ctx, dst, elemBytes, count);
  if (!out)
    return out.error();
  return runCollective(queue, {in->buf}, {out->buf},
                       [&](const QAICDriver &qaic, QAicStream *stream,
                           const QAicSemaphoreWaitList_t *waits,
                           const QAicSemaphoreSignalList_t *signals) {
                         return qaic.qaicQcclAllReduce(
                             stream, in->buf, in->elementOffset, out->buf,
                             out->elementOffset,
                             static_cast<QAicIoDataTypeEnum>(dtype), count,
                             comm->comm, QCCL_REDUCE_OP_SUM, waits, signals);
                       });
}

M_driver_status_t M_driver_dragonfly_broadcast(M_driver_queue_t queue,
                                               M_driver_dragonfly_comm_t comm,
                                               uint64_t src, uint64_t dst,
                                               uint32_t dtype, uint64_t count,
                                               uint32_t root) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (comm == nullptr || comm->ctx != queue->ctx || root >= comm->nRanks)
    return M_DRIVER_STATUS_INVALID_ARG;
  DriverResult<uint64_t> elemBytesOr = elementBytes(dtype);
  if (!elemBytesOr)
    return elemBytesOr.error();
  uint64_t elemBytes = *elemBytesOr;
  DriverResult<Operand> in = operand(queue->ctx, src, elemBytes, count);
  if (!in)
    return in.error();
  DriverResult<Operand> out = operand(queue->ctx, dst, elemBytes, count);
  if (!out)
    return out.error();
  return runCollective(queue, {in->buf}, {out->buf},
                       [&](const QAICDriver &qaic, QAicStream *stream,
                           const QAicSemaphoreWaitList_t *waits,
                           const QAicSemaphoreSignalList_t *signals) {
                         return qaic.qaicQcclBroadcast(
                             stream, in->buf, in->elementOffset, out->buf,
                             out->elementOffset,
                             static_cast<QAicIoDataTypeEnum>(dtype), count,
                             comm->comm, root, waits, signals);
                       });
}

M_driver_status_t M_driver_dragonfly_all_gather(
    M_driver_queue_t queue, M_driver_dragonfly_comm_t comm,
    const uint64_t *dsts, uint32_t n_ranks, uint32_t dtype, uint64_t count) {
  if (queue == nullptr)
    return M_DRIVER_STATUS_BAD_QUEUE;
  if (comm == nullptr || comm->ctx != queue->ctx || dsts == nullptr ||
      n_ranks != comm->nRanks)
    return M_DRIVER_STATUS_INVALID_ARG;
  uint32_t rank = comm->rank;
  DriverResult<uint64_t> elemBytesOr = elementBytes(dtype);
  if (!elemBytesOr)
    return elemBytesOr.error();
  uint64_t elemBytes = *elemBytesOr;
  std::vector<QAicBuf *> bufs(n_ranks);
  std::vector<uint64_t> offsets(n_ranks);
  for (uint32_t r = 0; r < n_ranks; ++r) {
    DriverResult<Operand> slot = operand(queue->ctx, dsts[r], elemBytes, count);
    if (!slot)
      return slot.error();
    bufs[r] = slot->buf;
    offsets[r] = slot->elementOffset;
  }
  // The discrete gather is in place: this rank's slot is also its input.
  return runCollective(queue, {}, bufs,
                       [&](const QAICDriver &qaic, QAicStream *stream,
                           const QAicSemaphoreWaitList_t *waits,
                           const QAicSemaphoreSignalList_t *signals) {
                         return qaic.qaicQcclAllGatherDiscrete(
                             stream, bufs[rank], offsets[rank], bufs.data(),
                             offsets.data(),
                             static_cast<QAicIoDataTypeEnum>(dtype), count,
                             comm->comm, waits, signals);
                       });
}
