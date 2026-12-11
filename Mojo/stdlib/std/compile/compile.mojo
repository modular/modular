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
"""Provides utilities for compiling and inspecting Mojo code.

This module contains functionality for compiling Mojo functions and examining
their assembly, LLVM IR, or object code output. It is particularly useful for
kernel engineers who want to inspect the low-level implementation details of
specific functions without dealing with entire files or manual invocation of
compilation tools.

Key features:
- Compile individual functions to assembly, LLVM IR, or object code
- Get linkage names and module information
- Inspect function metadata
- Write compilation output to files
- Control compilation options and targets

Example:
```mojo
from std.compile import compile_info

def my_func(x: Int) -> Int:
    return x

# Get assembly for the function
info = compile_info[my_func]()
print(info)
```
"""

from std.collections.string.string_span import _get_kgen_string
from std.os import PathLike
from std.pathlib import Path
from std.sys.info import CompilationTarget

from std.reflection import get_linkage_name

# ===-----------------------------------------------------------------------===#
# compile_info
# ===-----------------------------------------------------------------------===#


struct _OffloadResult(TrivialRegisterPassable):
    """The `kgen.compile_offload` result ABI for static byte buffers."""

    comptime _Pointer = ImmPointer[Byte, ImmStaticOrigin]

    var _asm: Self._Pointer._mlir_kgen_pointer_type
    var _asm_size: Int._mlir_type
    var _module_name: Self._Pointer._mlir_kgen_pointer_type
    var _module_name_size: Int._mlir_type

    @inline(.always)
    def asm(self) -> StaticString:
        return StaticString(
            _static_bytes=Self._Pointer(kgen_pointer=self._asm),
            length=Int(mlir_value=self._asm_size),
        )

    @inline(.always)
    def module_name(self) -> StaticString:
        return StaticString(
            _static_bytes=Self._Pointer(kgen_pointer=self._module_name),
            length=Int(mlir_value=self._module_name_size),
        )


@fieldwise_init
struct CompiledFunctionInfo[
    FuncType: TrivialRegisterPassable,
    func: FuncType,
    target: CompilationTarget,
](TrivialRegisterPassable, Writable):
    """Contains compilation information and results for a function.

    Stores assembly/IR code, function metadata, and error information from
    compiling a function.

    Parameters:
        FuncType: Type of the function being compiled.
        func: The function being compiled.
        target: The target architecture to compile for.
    """

    var asm: StaticString
    """Generated assembly/IR code from the compilation process."""

    var function_name: StaticString
    """Mangled name of the compiled function, used for symbol resolution."""

    var module_name: StaticString
    """Name of the module containing the compiled function."""

    var emission_kind: StaticString
    """The emission kind the object was emitted to."""

    @inline(.never)
    def write_to(self, mut writer: Some[Writer]):
        """Writes the assembly/IR to a writer.

        Args:
            writer: Writer object to write the assembly to.
        """
        return writer.write(self.asm)

    @inline(.never)
    def write_text(self, path: Some[PathLike]) raises:
        """Writes the assembly/IR to a file.

        Args:
            path: Path to write the file to.

        Raises:
            If file writing operations fail.
        """
        Path(path.__fspath__()).write_text(String(self))

    @inline(.never)
    def __contains__(self, content: String) -> Bool:
        """Checks if content exists in the assembly/IR.

        Args:
            content: String to search for.

        Returns:
            True if content is found, False otherwise.
        """
        return content in String(self)


comptime _emission_kind_asm = 0
comptime _emission_kind_llvm = 1
comptime _emission_kind_llvm_opt = 2
comptime _emission_kind_object = 3
comptime _emission_kind_llvm_bitcode = 4
comptime _emission_kind_llvm_opt_bitcode = 5


def _get_emission_kind_id[emission_kind: StaticString]() -> Int:
    comptime assert emission_kind in [
        "asm",
        "llvm",
        "llvm-bitcode",
        "llvm-opt",
        "llvm-opt-bitcode",
        "object",
    ], (
        "invalid emission kind '"
        + emission_kind
        + "', must be one of 'asm', 'llvm', 'llvm-opt', or 'object'"
    )

    comptime match emission_kind:
        case "llvm":
            return _emission_kind_llvm
        case "llvm-bitcode":
            return _emission_kind_llvm_bitcode
        case "llvm-opt":
            return _emission_kind_llvm_opt
        case "llvm-opt-bitcode":
            return _emission_kind_llvm_opt_bitcode
        case "object":
            return _emission_kind_object
        case _:
            return _emission_kind_asm


@inline(.always)
def compile_info[
    FuncType: TrivialRegisterPassable,
    //,
    func: FuncType,
    /,
    *,
    emission_kind: StaticString = "asm",
    target: CompilationTarget = CompilationTarget.current(),
    compile_options: StaticString = target.default_compile_options(),
    link_options: StaticString = "",
]() -> CompiledFunctionInfo[FuncType, func, target]:
    """Compiles a function and returns detailed compilation information.

    This function takes a Mojo function and compiles it, providing access to the
    generated assembly code, linkage information, and other compilation
    artifacts. It can be used for inspection, debugging, and low-level
    optimization.

    Parameters:
        FuncType: Type of the function to compile. Must be a trivially-copyable
            register type.
        func: The function to compile. Must match the specified `FuncType`.
        emission_kind: The desired output format. Valid options are:
            - "asm": Assembly code (default).
            - "llvm": Unoptimized LLVM IR.
            - "llvm-opt": Optimized LLVM IR.
            - "object": Object code.
        target: The target architecture to compile for. Defaults to current
            architecture.
        compile_options: Additional compiler flags and options as a string.
        link_options: Additional linking flags and options as a string.

    Returns:
        A `CompiledFunctionInfo` struct containing:
        - asm: The generated code in the requested format
        - linkage_name: The mangled function name for linking
        - module_hash: A unique hash of the compiled module
        - error: Any error message (empty if successful)
        - failed: Boolean indicating if compilation failed

    Example:

        ```mojo
        from std.compile import compile_info

        def my_func(x: Int) -> Int:
            return x

        info = compile_info[my_func]()
        print(info)  # Print assembly
        ```

    Note:
        The compilation is always performed, even if the function is not used.
        For performance-critical code, consider caching the compilation results.
    """

    var offload = __mlir_op.`kgen.compile_offload`[
        target_type=target._mlir_value,
        emission_kind=_get_emission_kind_id[emission_kind]().__mlir_index__(),
        emission_option=_get_kgen_string[compile_options](),
        emission_link_option=_get_kgen_string[link_options](),
        func=func,
        _type=_OffloadResult,
    ]()

    return CompiledFunctionInfo[FuncType, func, target](
        asm=offload.asm(),
        function_name=get_linkage_name[func, target=target](),
        module_name=offload.module_name(),
        emission_kind=emission_kind,
    )
