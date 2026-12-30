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
// The compiler plugin's entry points. The host's Plugin{Traits,Lowering,
// Backend} dispatchers look each one up by name with `dlsym` and pick the
// returned object when its `matches` accepts the target triple.
//
//===----------------------------------------------------------------------===//

#ifndef VULKAN_MOJO_COMPILER_COMPILER_H
#define VULKAN_MOJO_COMPILER_COMPILER_H

#include "Support/SymbolExport.h"

namespace M::KGEN {
class TargetBackend;
class TargetLowering;
class TargetTraits;
} // namespace M::KGEN

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type-c-linkage"
// `MODULAR_EXPORT` gives C linkage, so `dlsym` finds the names unmangled. The
// returned objects are C++, owned by the plugin, and valid while it is loaded.

/// Returns the `TargetBackend` for Vulkan SPIR-V triples: kernel ABI rewrite, then LLVM
/// codegen to a Vulkan compute-shader binary with no link step.
MODULAR_EXPORT const M::KGEN::TargetBackend *M_KGEN_getTargetBackend();

/// Returns the `TargetTraits` for Vulkan SPIR-V triples.
MODULAR_EXPORT const M::KGEN::TargetTraits *M_KGEN_getTargetTraits();

/// Returns the `TargetLowering` for Vulkan SPIR-V triples.
MODULAR_EXPORT const M::KGEN::TargetLowering *M_KGEN_getTargetLowering();

#pragma GCC diagnostic pop

#endif // VULKAN_MOJO_COMPILER_COMPILER_H
