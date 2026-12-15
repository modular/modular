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
// Hexagon target predicates, used by the plugin's compiler and lowering code.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_TOOLCOMMON_HEXAGONTARGET_H
#define KGEN_TOOLCOMMON_HEXAGONTARGET_H

#include "Mojo/ToolCommon/CompilationOptions.h"
#include "llvm/TargetParser/Triple.h"

namespace M::KGEN {

inline bool isHexagonTriple(const llvm::Triple &triple) {
  return triple.getArch() == llvm::Triple::hexagon;
}

inline bool isHexagonBackend(const CompilationOptions &options) {
  return isHexagonTriple(llvm::Triple(options.targetTriple));
}

} // namespace M::KGEN

#endif // KGEN_TOOLCOMMON_HEXAGONTARGET_H
