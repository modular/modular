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
// Declarations for the Hexagon shared-object link step, shared between its
// implementation and the `HexagonBackend` `TargetBackend` that drives it, and
// the getter for that `TargetBackend`.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_COMPILER_OBJECTCOMPILER_TARGET_HEXAGON_HEXAGONBACKEND_H
#define KGEN_COMPILER_OBJECTCOMPILER_TARGET_HEXAGON_HEXAGONBACKEND_H

#include "Mojo/ToolCommon/CompilationOptions.h"
#include "Support/Buffer.h"
#include "Support/ErrorOr.h"

#include "llvm/ADT/StringRef.h"

#include <string>

namespace M::KGEN {

class TargetBackend;

/// Returns the Hexagon backend, for the plugin to hand to the host.
const TargetBackend &getHexagonBackend();

/// Links a Dragonfly object buffer into a shared object with the configured
/// LLD.
ErrorOr<BufferRef> createHexagonSharedObject(BufferRef buf,
                                             CompilationOptions options,
                                             llvm::StringRef moduleName,
                                             const std::string &linker);

} // namespace M::KGEN

#endif // KGEN_COMPILER_OBJECTCOMPILER_TARGET_HEXAGON_HEXAGONBACKEND_H
