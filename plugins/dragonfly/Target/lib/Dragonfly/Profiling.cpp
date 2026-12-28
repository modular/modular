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
// The device side of the MAX profiler on this plugin: a trace arms the SDK's
// JIT profiler on every context with a JIT device, as the legacy runtime does
// (runtime/lib/qaic, `QAICDeviceContext::startProfilingOnLiveContexts`).
// Nothing is armed unless a trace starts.
//
// The profiler finds the seam with dlsym(RTLD_DEFAULT), but the HAL loaders
// open this plugin RTLD_LOCAL, and promoting it to RTLD_GLOBAL would put its
// M_driver_* entry points, which every driver plugin exports, in the global
// scope. So the seam lives in DragonflyProfilerSeam.so, next to the plugin,
// which exports nothing else; the plugin opens it RTLD_GLOBAL when its first
// JIT device comes up and registers the operations below. Without that library
// a trace has host spans only, as before.
//
//===----------------------------------------------------------------------===//

#include "Context.h"
#include "ProfilerSeam.h"

#include <cstdio>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <set>
#include <string>

namespace {

// Leaked deliberately: a context destroyed during static destruction must
// still find them.
std::mutex &armMutex() {
  static auto *m = new std::mutex();
  return *m;
}

// The contexts with a JIT device. Guarded by `armMutex`.
std::set<M_driver_context *> &jitContexts() {
  static auto *s = new std::set<M_driver_context *>();
  return *s;
}

// The sessions a trace started, which only the trace's stop ends. Guarded by
// `armMutex`.
std::map<M_driver_context *, QAicProfilingHandle *> &traceSessions() {
  static auto *m = new std::map<M_driver_context *, QAicProfilingHandle *>();
  return *m;
}

bool hasActiveDevice() {
  std::lock_guard<std::mutex> lock(armMutex());
  return !jitContexts().empty();
}

int startProfiling(const char *dir) {
  // Held across the loop, so a context being destroyed waits in
  // `dragonflyProfilingUnregister` instead of being freed under it.
  std::lock_guard<std::mutex> lock(armMutex());
  int armed = 0;
  for (M_driver_context *ctx : jitContexts()) {
    if (traceSessions().count(ctx) != 0) {
      ++armed;
      continue;
    }
    QAicJitProfilingProperties_t props = {};
    // TRACE is the per-dispatch dump the profiler's transcoder reads.
    props.type = QAIC_PROFILING_INFERENCE_TRACE_TYPE;
    props.profilingDir = dir;
    // Starts once the queue has drained, as a session started under in-flight
    // work can wedge it. Fails while the profiling extension holds a session.
    DriverResult<QAicProfilingHandle *> session =
        ctx->startProfiling(/*level=*/1, props);
    if (!session) {
      std::fprintf(stderr,
                   "warning: dragonfly profiler: a device could not start "
                   "profiling; it is not traced\n");
      continue;
    }
    traceSessions()[ctx] = *session;
    ++armed;
  }
  return armed;
}

// Caller holds `armMutex`.
void stopLocked(M_driver_context *ctx) {
  auto it = traceSessions().find(ctx);
  if (it == traceSessions().end())
    return;
  QAicProfilingHandle *session = it->second;
  traceSessions().erase(it);
  // INVALID_ARG means the profiling extension already stopped it.
  M_driver_status_t status = ctx->stopProfiling(session);
  if (status != M_DRIVER_STATUS_SUCCESS &&
      status != M_DRIVER_STATUS_INVALID_ARG)
    std::fprintf(stderr,
                 "warning: dragonfly profiler: stopping a session failed\n");
}

void stopProfiling() {
  std::lock_guard<std::mutex> lock(armMutex());
  for (M_driver_context *ctx : jitContexts())
    stopLocked(ctx);
}

constexpr DragonflyProfilerSeamOps kOps = {
    .hasActiveDevice = hasActiveDevice,
    .startProfiling = startProfiling,
    .stopProfiling = stopProfiling,
};

void loadSeam() {
  Dl_info info;
  if (dladdr(reinterpret_cast<void *>(&loadSeam), &info) == 0 ||
      info.dli_fname == nullptr)
    return;
  std::string path = info.dli_fname;
  path = path.substr(0, path.rfind('/') + 1) + "DragonflyProfilerSeam.so";
  // Never closed: the profiler caches the resolved symbols.
  void *seam = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (seam == nullptr)
    return;
  auto reg = reinterpret_cast<DragonflyProfilerSeamRegisterFn>(
      dlsym(seam, DRAGONFLY_PROFILER_SEAM_REGISTER));
  if (reg == nullptr)
    return;
  // The seam keeps pointers into this plugin, so the plugin stays mapped
  // until the process exits, whoever closes it.
  if (dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE) == nullptr)
    return;
  reg(&kOps);
}

} // namespace

void dragonflyProfilingRegister(M_driver_context *ctx) {
  static std::once_flag seamLoaded;
  std::call_once(seamLoaded, loadSeam);
  std::lock_guard<std::mutex> lock(armMutex());
  jitContexts().insert(ctx);
}

void dragonflyProfilingUnregister(M_driver_context *ctx) {
  std::lock_guard<std::mutex> lock(armMutex());
  jitContexts().erase(ctx);
  stopLocked(ctx);
}
