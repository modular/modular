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

#ifndef KGEN_TOOLCOMMON_DRAGONFLYPASSES_H
#define KGEN_TOOLCOMMON_DRAGONFLYPASSES_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/Pass.h"

namespace M::KGEN {

#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "Mojo/DragonflyPasses.h.inc"

} // namespace M::KGEN

#endif // KGEN_TOOLCOMMON_DRAGONFLYPASSES_H
