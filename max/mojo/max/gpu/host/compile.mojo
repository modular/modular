# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Implements GPU compilation operations."""

from std.sys.info import CompilationTarget

from std.compile import CompiledFunctionInfo, EmissionKind, compile_info

from .info import default_accelerator, get_gpu_target

# ===-----------------------------------------------------------------------===#
# Compilation
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def _cross_compilation() -> Bool:
    return __mlir_attr.`#kgen.param.expr<cross_compilation> : i1`


@inline(.always)
def _compile_code[
    func_type: TrivialRegisterPassable,
    //,
    func: func_type,
    /,
    *,
    emission_kind: EmissionKind = .asm,
    target: CompilationTarget = default_accelerator(),
    compile_options: StaticString = target.default_compile_options(),
    link_options: StaticString = "",
]() -> CompiledFunctionInfo[func_type, func, target]:
    return compile_info[
        func,
        emission_kind=emission_kind,
        compile_options=compile_options,
        link_options=link_options,
        target=target,
    ]()
