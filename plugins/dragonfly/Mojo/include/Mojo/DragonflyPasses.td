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

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// HexagonAttachStackAttrs
//===----------------------------------------------------------------------===//

def HexagonAttachStackAttrs : Pass<"hexagon-attach-stack-attrs",
                                   "mlir::LLVM::LLVMFuncOp"> {
  let summary = "Attach Hexagon stack-related attributes to llvm.func ops.";
  let description = [{
    Sets `no_inline` on every non-declaration `llvm.func` (clearing
    `always_inline` first when present) and sets the function alignment to
    128 bytes. Self-gates on the Hexagon target triple via the enclosing
    module's `M.target_info` attribute; on non-Hexagon targets the pass is
    a no-op.

    The pass is the MLIR-level counterpart of the LLVM-IR
    `HexagonStackOptimizations` pass and runs as a post-hook at the end of
    the `lower-to-llvm` pipeline, before the IR is translated to LLVM IR.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
