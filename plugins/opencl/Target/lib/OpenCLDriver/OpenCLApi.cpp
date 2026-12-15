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

#include "OpenCLApi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

/// The variable holds a file path. `DYLD_LIBRARY_PATH` cannot do this job,
/// because macOS strips `DYLD_*` from the environment of Bazel's test wrapper.
static constexpr const char *kLibraryEnvVar = "MODULAR_OPENCL_LIBRARY";

static void *openLibrary() {
  // RTLD_LOCAL keeps the runtime's symbols (and the LLVM some runtimes carry)
  // out of the global namespace the rest of the process resolves against.
  constexpr int kFlags = RTLD_NOW | RTLD_LOCAL;

  const char *path = std::getenv(kLibraryEnvVar);
  if (path != nullptr && path[0] != '\0') {
    void *handle = dlopen(path, kFlags);
    // Falling back to a default name here would hide a wrong path behind a
    // system runtime, so a named path that fails is final.
    if (handle == nullptr)
      std::fprintf(stderr,
                   "OpenCLDriverPlugin: warning: cannot open %s=%s: %s; "
                   "reporting no devices\n",
                   kLibraryEnvVar, path, dlerror());
    return handle;
  }

  // Never Apple's OpenCL.framework: it enumerates devices this plugin cannot
  // name.
#ifdef __APPLE__
  const char *const defaultNames[] = {"libOpenCL.dylib"};
#else
  const char *const defaultNames[] = {"libOpenCL.so.1", "libOpenCL.so"};
#endif
  for (const char *name : defaultNames)
    if (void *handle = dlopen(name, kFlags))
      return handle;
  // No runtime is the normal case on most hosts, so it is silent.
  return nullptr;
}

template <typename FuncPtr>
static bool resolve(void *handle, const char *name, FuncPtr &slot) {
  slot = reinterpret_cast<FuncPtr>(dlsym(handle, name));
  if (slot != nullptr)
    return true;
  std::fprintf(stderr,
               "OpenCLDriverPlugin: warning: the OpenCL runtime has no %s: "
               "%s; reporting no devices\n",
               name, dlerror());
  return false;
}

static const OpenCLApi *loadOpenCLApi() {
  // Never closed: the gtest reloads the plugin for each case, and a compute
  // runtime registers TLS destructors and atexit handlers that must not
  // outlive its code.
  void *handle = openLibrary();
  if (handle == nullptr)
    return nullptr;

  static OpenCLApi api;
#define RESOLVE(name) resolve(handle, #name, api.name)
  bool resolved = RESOLVE(clGetPlatformIDs) && RESOLVE(clGetPlatformInfo) &&
                  RESOLVE(clGetDeviceIDs) && RESOLVE(clGetDeviceInfo) &&
                  RESOLVE(clCreateContext) && RESOLVE(clReleaseContext) &&
                  // OpenCL 2.0 and later only, so a 1.2-only runtime reports
                  // 0 devices.
                  RESOLVE(clCreateCommandQueueWithProperties) &&
                  RESOLVE(clReleaseCommandQueue) && RESOLVE(clFinish) &&
                  RESOLVE(clFlush) && RESOLVE(clEnqueueMarkerWithWaitList) &&
                  RESOLVE(clEnqueueBarrierWithWaitList) &&
                  RESOLVE(clWaitForEvents) && RESOLVE(clGetEventInfo) &&
                  RESOLVE(clReleaseEvent) &&
                  RESOLVE(clGetExtensionFunctionAddressForPlatform) &&
                  // OpenCL 2.1 and later only: kernels arrive as SPIR-V.
                  RESOLVE(clCreateProgramWithIL) && RESOLVE(clBuildProgram) &&
                  RESOLVE(clGetProgramBuildInfo) && RESOLVE(clReleaseProgram) &&
                  RESOLVE(clCreateKernel) && RESOLVE(clReleaseKernel) &&
                  RESOLVE(clSetKernelArg) && RESOLVE(clEnqueueNDRangeKernel);
#undef RESOLVE
  if (!resolved)
    return nullptr;
  api.clSetKernelExecInfo = reinterpret_cast<decltype(api.clSetKernelExecInfo)>(
      dlsym(handle, "clSetKernelExecInfo"));

#ifdef __APPLE__
  // A symlink or an explicit path can still lead to the framework.
  Dl_info info;
  if (dladdr(reinterpret_cast<void *>(api.clGetPlatformIDs), &info) != 0 &&
      info.dli_fname != nullptr &&
      std::strstr(info.dli_fname, "OpenCL.framework") != nullptr) {
    std::fprintf(stderr,
                 "OpenCLDriverPlugin: warning: refusing Apple's OpenCL "
                 "framework (%s); set %s to another runtime\n",
                 info.dli_fname, kLibraryEnvVar);
    return nullptr;
  }
#endif

  return &api;
}

const OpenCLApi *openCLApi() {
  static const OpenCLApi *api = loadOpenCLApi();
  return api;
}
