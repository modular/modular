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

#include "shim.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <limits>

namespace {
// Stable public NCCL/CUDA driver ABI; no link-time CUDA dependency on CPU
// hosts.
struct UniqueId {
  char bytes[128];
};
thread_local char error[512] = {};
int fail(const char *message) {
  std::snprintf(error, sizeof(error), "%s", message);
  return -1;
}
struct Symbols {
  void *nccl = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
  void *cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  int (*getId)(UniqueId *) = nullptr;
  int (*init)(void **, int, UniqueId, int) = nullptr;
  int (*send)(const void *, size_t, int, int, void *, void *) = nullptr;
  int (*recv)(void *, size_t, int, int, void *, void *) = nullptr;
  int (*asyncError)(void *, int *) = nullptr;
  int (*abort)(void *) = nullptr;
  int (*destroy)(void *) = nullptr;
  const char *(*ncclError)(int) = nullptr;
  int (*ctxGet)(void **) = nullptr;
  int (*ctxDevice)(int *) = nullptr;
  int (*ctxPush)(void *) = nullptr;
  int (*ctxPop)(void **) = nullptr;
  int (*streamCreate)(void **, unsigned) = nullptr;
  int (*streamDestroy)(void *) = nullptr;
  int (*eventCreate)(void **, unsigned) = nullptr;
  int (*eventRecord)(void *, void *) = nullptr;
  int (*eventQuery)(void *) = nullptr;
  int (*eventDestroy)(void *) = nullptr;
  bool available = false;
  Symbols() {
    if (!nccl || !cuda)
      return;
#define LOAD(lib, member, name)                                                \
  member = reinterpret_cast<decltype(member)>(dlsym(lib, name));               \
  if (!member)                                                                 \
  return
    LOAD(nccl, getId, "ncclGetUniqueId");
    LOAD(nccl, init, "ncclCommInitRank");
    LOAD(nccl, send, "ncclSend");
    LOAD(nccl, recv, "ncclRecv");
    LOAD(nccl, asyncError, "ncclCommGetAsyncError");
    LOAD(nccl, abort, "ncclCommAbort");
    LOAD(nccl, destroy, "ncclCommDestroy");
    LOAD(nccl, ncclError, "ncclGetErrorString");
    LOAD(cuda, ctxGet, "cuCtxGetCurrent");
    LOAD(cuda, ctxDevice, "cuCtxGetDevice");
    LOAD(cuda, ctxPush, "cuCtxPushCurrent_v2");
    LOAD(cuda, ctxPop, "cuCtxPopCurrent_v2");
    LOAD(cuda, streamCreate, "cuStreamCreate");
    LOAD(cuda, streamDestroy, "cuStreamDestroy_v2");
    LOAD(cuda, eventCreate, "cuEventCreate");
    LOAD(cuda, eventRecord, "cuEventRecord");
    LOAD(cuda, eventQuery, "cuEventQuery");
    LOAD(cuda, eventDestroy, "cuEventDestroy_v2");
#undef LOAD
    available = true;
  }
};
Symbols &symbols() {
  static Symbols s;
  return s;
}
struct ContextScope {
  bool entered;
  explicit ContextScope(void *ctx) : entered(symbols().ctxPush(ctx) == 0) {}
  ~ContextScope() {
    if (entered) {
      void *ignored = nullptr;
      symbols().ctxPop(&ignored);
    }
  }
};
int ncclResult(int code) {
  return code == 0 ? 0 : fail(symbols().ncclError(code));
}
} // namespace

int ppTransportError(const char *message) { return fail(message); }

struct MExtPPChannel {
  void *comm = nullptr;
  void *context = nullptr;
  void *stream = nullptr;
  int rank = 0;
  int ranks = 0;
  size_t outstanding = 0;
  bool poisoned = false;
};
struct MExtPPCompletion {
  MExtPPChannel *owner;
  void *event;
  bool complete = false;
};

const char *m_ext_pp_nccl_last_error() { return error; }
int m_ext_pp_nccl_unique_id(unsigned char *id, size_t size) {
  if (!id || size != sizeof(UniqueId))
    return fail("invalid NCCL ID extent");
  if (!symbols().available)
    return fail("NCCL or CUDA driver unavailable");
  UniqueId native{};
  int result = ncclResult(symbols().getId(&native));
  if (result == 0)
    std::memcpy(id, &native, sizeof(native));
  return result;
}
int ppNcclCreate(const unsigned char *id, size_t size, int rank, int ranks,
                 int device_ordinal, MExtPPChannel **out) {
  if (out)
    *out = nullptr;
  if (!out || !id || size != sizeof(UniqueId) || ranks < 2 || rank < 0 ||
      rank >= ranks || device_ordinal < 0)
    return fail("invalid PP bootstrap");
  auto &s = symbols();
  if (!s.available)
    return fail("NCCL or CUDA driver unavailable");
  void *ctx = nullptr;
  int device = -1;
  if (s.ctxGet(&ctx) || !ctx || s.ctxDevice(&device) ||
      device != device_ordinal)
    return fail("PP creation requires the owning MAX CUDA context current");
  auto *channel = new MExtPPChannel;
  channel->context = ctx;
  channel->rank = rank;
  channel->ranks = ranks;
  if (s.streamCreate(&channel->stream, 1)) {
    delete channel;
    return fail("CUDA communication stream creation failed");
  }
  UniqueId native{};
  std::memcpy(&native, id, sizeof(native));
  int result = ncclResult(s.init(&channel->comm, ranks, native, rank));
  if (result != 0) {
    if (channel->comm)
      s.abort(channel->comm);
    s.streamDestroy(channel->stream);
    delete channel;
    return result;
  }
  *out = channel;
  return 0;
}

namespace {
int transfer(MExtPPChannel *channel, void *data, size_t elements, int peer,
             MExtPPCompletion **out, bool sending) {
  if (out)
    *out = nullptr;
  if (!channel || !out || !data || !elements ||
      elements > std::numeric_limits<size_t>::max() / 2 || peer < 0 ||
      peer >= channel->ranks || peer == channel->rank)
    return fail("invalid PP activation transfer");
  if (channel->poisoned)
    return fail("PP communicator poisoned");
  auto &s = symbols();
  ContextScope scope(channel->context);
  if (!scope.entered)
    return fail("CUDA context activation failed");
  void *event = nullptr;
  if (s.eventCreate(&event, 2))
    return fail("CUDA completion event creation failed");
  // BF16 is ncclBfloat16 (9). Single-peer TP1 operations require no local
  // group; the control protocol posts the matching peer operation
  // independently.
  int code =
      sending ? s.send(data, elements, 9, peer, channel->comm, channel->stream)
              : s.recv(data, elements, 9, peer, channel->comm, channel->stream);
  if (code != 0 || s.eventRecord(event, channel->stream)) {
    channel->poisoned = true;
    s.eventDestroy(event);
    return code ? ncclResult(code) : fail("CUDA transport event record failed");
  }
  *out = new MExtPPCompletion{channel, event};
  ++channel->outstanding;
  return 0;
}
} // namespace
int m_ext_pp_nccl_send_bf16(MExtPPChannel *channel, const void *data,
                            size_t elements, int peer, MExtPPCompletion **out) {
  return transfer(channel, const_cast<void *>(data), elements, peer, out, true);
}
int m_ext_pp_nccl_recv_bf16(MExtPPChannel *channel, void *data, size_t elements,
                            int peer, MExtPPCompletion **out) {
  return transfer(channel, data, elements, peer, out, false);
}
int m_ext_pp_nccl_poll(MExtPPChannel *channel, MExtPPCompletion *completion) {
  if (!channel || !completion || completion->owner != channel)
    return fail("invalid PP completion owner");
  if (channel->poisoned)
    return fail("PP communicator poisoned");
  ContextScope scope(channel->context);
  if (!scope.entered)
    return fail("CUDA context activation failed");
  int async = 0;
  int code = symbols().asyncError(channel->comm, &async);
  if (code || async) {
    channel->poisoned = true;
    return ncclResult(code ? code : async);
  }
  if (completion->complete)
    return 1;
  code = symbols().eventQuery(completion->event);
  if (code == 600)
    return 0; // CUDA_ERROR_NOT_READY
  if (code) {
    channel->poisoned = true;
    return fail("CUDA transport completion query failed");
  }
  completion->complete = true;
  return 1;
}
int m_ext_pp_nccl_completion_free(MExtPPChannel *channel,
                                  MExtPPCompletion *completion) {
  if (!channel || !completion || completion->owner != channel)
    return fail("invalid PP completion owner");
  if (!completion->complete && channel->comm)
    return fail("PP completion still leased");
  ContextScope scope(channel->context);
  if (!scope.entered)
    return fail("CUDA context activation failed");
  if (symbols().eventDestroy(completion->event))
    return fail("CUDA event destruction failed");
  --channel->outstanding;
  delete completion;
  return 0;
}
int m_ext_pp_nccl_abort(MExtPPChannel *channel) {
  if (!channel)
    return fail("null PP channel");
  channel->poisoned = true;
  if (!channel->comm)
    return 0;
  ContextScope scope(channel->context);
  if (!scope.entered)
    return fail("CUDA context activation failed");
  int result = ncclResult(symbols().abort(channel->comm));
  if (!result)
    channel->comm = nullptr;
  return result;
}
int m_ext_pp_nccl_destroy(MExtPPChannel *channel) {
  if (!channel)
    return fail("null PP channel");
  if (channel->outstanding)
    return fail("PP channel has outstanding completions");
  if (channel->poisoned && channel->comm)
    return fail("abort poisoned PP channel first");
  ContextScope scope(channel->context);
  if (!scope.entered)
    return fail("CUDA context activation failed");
  if (channel->comm) {
    int result = ncclResult(symbols().destroy(channel->comm));
    if (result)
      return result;
    channel->comm = nullptr;
  }
  if (symbols().streamDestroy(channel->stream))
    return fail("CUDA stream destruction failed");
  delete channel;
  return 0;
}

