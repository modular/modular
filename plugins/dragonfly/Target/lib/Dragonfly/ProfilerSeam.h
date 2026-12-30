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
// The interface between the plugin and DragonflyProfilerSeam.so, which exports
// the MAX profiler's Dragonfly seam (`AsyncRT_qaic_impl_*`, resolved with
// dlsym(RTLD_DEFAULT) by max/internal/profiler/lib/RangeKinetoQaic.cpp) and
// forwards each call to the operations the plugin registers. See Profiling.cpp
// for why the seam is a library of its own.
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_LIB_DRAGONFLY_PROFILERSEAM_H
#define TARGET_LIB_DRAGONFLY_PROFILERSEAM_H

extern "C" {

struct DragonflyProfilerSeamOps {
  // Whether any context of the plugin has a JIT device.
  bool (*hasActiveDevice)();
  // Arms the JIT profiler on every such context to dump into `dir`; returns
  // how many are armed afterwards.
  int (*startProfiling)(const char *dir);
  // Stops every session `startProfiling` armed.
  void (*stopProfiling)();
};

// Exported by DragonflyProfilerSeam.so. `ops` must stay valid for the process.
using DragonflyProfilerSeamRegisterFn =
    void (*)(const DragonflyProfilerSeamOps *ops);
#define DRAGONFLY_PROFILER_SEAM_REGISTER "DragonflyProfilerSeam_register"

} // extern "C"

#endif // TARGET_LIB_DRAGONFLY_PROFILERSEAM_H
