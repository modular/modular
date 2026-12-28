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
// DragonflyProfilerSeam.so: the four symbols the MAX profiler's Dragonfly
// backend resolves with dlsym(RTLD_DEFAULT), and nothing else, so that the
// plugin can open it RTLD_GLOBAL. Each forwards to the operations the plugin
// registers; before that, no device is active and nothing is armed.
//
//===----------------------------------------------------------------------===//

#include "plugins/dragonfly/Target/lib/Dragonfly/ProfilerSeam.h"

#include <atomic>
#include <cstdint>

namespace {
std::atomic<const DragonflyProfilerSeamOps *> registeredOps{nullptr};
} // namespace

extern "C" {

__attribute__((visibility("default"))) void
DragonflyProfilerSeam_register(const DragonflyProfilerSeamOps *ops) {
  registeredOps.store(ops, std::memory_order_release);
}

__attribute__((visibility("default"))) bool
AsyncRT_qaic_impl_hasActiveDevice() {
  const DragonflyProfilerSeamOps *ops =
      registeredOps.load(std::memory_order_acquire);
  return ops != nullptr && ops->hasActiveDevice();
}

__attribute__((visibility("default"))) bool
AsyncRT_qaic_impl_startProfilingActiveDevices(const char *dir) {
  const DragonflyProfilerSeamOps *ops =
      registeredOps.load(std::memory_order_acquire);
  return ops != nullptr && ops->startProfiling(dir) > 0;
}

__attribute__((visibility("default"))) void
AsyncRT_qaic_impl_stopProfilingActiveDevices() {
  if (const DragonflyProfilerSeamOps *ops =
          registeredOps.load(std::memory_order_acquire))
    ops->stopProfiling();
}

// TODO(MXTOOLS-588): read the device timestamp counter, as the legacy runtime
// also does not yet. Until then the transcoder aligns start to start.
__attribute__((visibility("default"))) bool
AsyncRT_qaic_impl_captureClockAnchor(int64_t * /*hostNs*/,
                                     int64_t * /*deviceUs*/) {
  return false;
}

} // extern "C"
