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
// SPIR-V is an optional LLVM target: it is not in libLLVM, so the plugin links
// the backend and registers it with the host's TargetRegistry, which lives in
// libLLVM. The registered Target objects and command-line options point into
// this image, so the image must never be unmapped. Linux links every image
// with -z nodelete; macOS has no such flag, so the plugin pins itself with
// RTLD_NODELETE. Success or failure is decided once, during dlopen, by the
// static constructor in OpenCLTraits.cpp.
//
//===----------------------------------------------------------------------===//

#include "SPIRVInit.h"

#include "InitGate.h"

#include "SPIRVTargets.h"

#include <cstdio>

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace M::KGEN {
namespace {

bool pinThisImage() {
#if defined(__APPLE__)
  Dl_info info;
  if (!dladdr(reinterpret_cast<const void *>(&pinThisImage), &info) ||
      !info.dli_fname) {
    std::fputs("OpenCL compiler plugin: error: cannot find its own path; "
               "SPIR-V is disabled\n",
               stderr);
    return false;
  }
  // The handle is kept for the process lifetime on purpose.
  if (!dlopen(info.dli_fname,
              RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD | RTLD_NODELETE)) {
    std::fprintf(stderr,
                 "OpenCL compiler plugin: error: cannot pin %s (%s); SPIR-V "
                 "is disabled\n",
                 info.dli_fname, dlerror());
    return false;
  }
#endif
  return true;
}

} // namespace

bool ensureSPIRVInitialized() {
  static InitGate gate;
  return gate.initializeOnce(pinThisImage, registerSPIRVTargets);
}

} // namespace M::KGEN
