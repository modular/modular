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

#include <dlfcn.h>

#include "Mojo/Compiler/Target/TargetBackend.h"
#include "Support/SymbolExport.h"

namespace M::KGEN {
class TargetLowering;
class TargetLowering;
class TargetTraits;
} // namespace M::KGEN

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type-c-linkage"
// Note: The functions in this file are declared with C linkage to allow them to
// be easily loaded from the monorepo without needing to worry about C++ name
// mangling. However, this means we cannot return C++ types like llvm::Error or
// llvm::Expected directly, so we use M::ErrorOr and M::BufferRef which are
// C-compatible wrappers.

/// Returns the plugin's `TargetBackend` for its Hexagon target (LLVM codegen
/// and the shared-object link), consumed by the host's PluginBackend
/// dispatcher. The returned object is owned by the plugin and stays valid while
/// it is loaded.
MODULAR_EXPORT const M::KGEN::TargetBackend *M_KGEN_getTargetBackend();

/// Returns the plugin's `TargetTraits` for its Hexagon target (target matching,
/// output-file extensions, default CPU), consumed by the host's PluginTraits
/// dispatcher. The returned object is owned by the plugin and stays valid for
/// as long as the plugin is loaded.
MODULAR_EXPORT const M::KGEN::TargetTraits *M_KGEN_getTargetTraits();

/// Returns the plugin's `TargetLowering` for its Hexagon target (POP->LLVM
/// patterns and post-lowering passes), consumed by the host's PluginLowering
/// dispatcher. The returned object is owned by the plugin and stays valid for
/// as long as the plugin is loaded.
MODULAR_EXPORT const M::KGEN::TargetLowering *M_KGEN_getTargetLowering();

#pragma GCC diagnostic pop
