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

from std.builtin.variadics import ParameterList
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

    var emission_kind: EmissionKind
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


enum EmissionKind(Equatable, TrivialRegisterPassable, Writable):
    """Selects the output format that `compile_info()` produces.

    A string literal with the spelling that `write_to()` prints, such as
    `"llvm-opt"`, converts implicitly to the matching case. For a spelling
    that is a compile-time `StaticString` rather than a literal, such as one
    read from a `-D` define, use `from_string()`.

    Examples:

    ```mojo
    from std.compile import EmissionKind, compile_info

    def my_func(x: Int) -> Int:
        return x

    var ir = compile_info[my_func, emission_kind=.llvm_opt]()
    print(ir.emission_kind)  # llvm-opt
    ```
    """

    # Each case's discriminant is the integer that `kgen.compile_offload` takes
    # as its `emission_kind`, so the cases must stay in this order. Add a new
    # case only at the end, with the next `kgen` ID.
    case asm
    """Assembly code."""
    case llvm
    """Unoptimized LLVM IR."""
    case llvm_opt
    """Optimized LLVM IR."""
    case object
    """Object code."""
    case llvm_bitcode
    """Unoptimized LLVM bitcode."""
    case llvm_opt_bitcode
    """Optimized LLVM bitcode."""

    @implicit
    def __init__(out self, name: StringLiteral):
        """Converts a string literal to the emission kind it names.

        Args:
            name: One of `"asm"`, `"llvm"`, `"llvm-opt"`, `"object"`,
                `"llvm-bitcode"` or `"llvm-opt-bitcode"`.

        Constraints:
            The literal must name an emission kind.
        """
        self = Self.from_string[StaticString(type_of(name)())]()

    @staticmethod
    def from_string[spelling: StaticString]() -> Self:
        """Returns the emission kind that a compile-time string names.

        Use this when the spelling is not a string literal, such as a value
        read from a `-D` define.

        Parameters:
            spelling: One of `"asm"`, `"llvm"`, `"llvm-opt"`, `"object"`,
                `"llvm-bitcode"` or `"llvm-opt-bitcode"`.

        Returns:
            The emission kind that `spelling` names.

        Constraints:
            The string must name an emission kind.

        Examples:

        ```mojo
        from std.compile import EmissionKind
        from std.sys import get_defined_string

        comptime kind = EmissionKind.from_string[
            get_defined_string["EMIT", "asm"]()
        ]()
        ```
        """
        comptime index = Self._find(spelling)
        comptime assert index >= 0, String(
            t"invalid emission kind '{spelling}', must be one of"
            t" {Self._spelling_list()}"
        )
        return Self.__enum_init[index]()

    @staticmethod
    def _find(spelling: StaticString) -> Int:
        comptime for i in range(Self._case_count):
            comptime candidate = Self._spellings[i]
            if candidate == spelling:
                return i
        return -1

    @staticmethod
    def _spelling_list() -> String:
        var result = String()
        comptime for i in range(Self._case_count):
            if i > 0:
                result += " or " if i == Self._case_count - 1 else ", "
            comptime case_spelling = Self._spellings[i]
            result += "'" + case_spelling + "'"
        return result^

    def write_to(self, mut writer: Some[Writer]):
        """Writes the string spelling of the emission kind, such as
        `llvm-opt`.

        Args:
            writer: The writer to write to.
        """
        writer.write(
            materialize[Self._spellings]()[self._get_enum_discriminant()]
        )

    def _kgen_id(self) -> Int:
        """Returns the integer that `kgen.compile_offload` takes as its
        `emission_kind`.

        Returns:
            The `kgen` ID of the emission kind, which is its discriminant.
        """
        return self._get_enum_discriminant()

    comptime _case_count = ParameterList[Self._enum_case_names]().length

    # The string spelling of each case, indexed by discriminant, so its rows
    # follow the order in which the cases are declared. A spelling is its case
    # name with `-` in place of `_`, as `kgen` spells it, so this table is not
    # a copy of `_enum_case_names`.
    comptime _spellings: Array[StaticString, Self._case_count] = [
        "asm",
        "llvm",
        "llvm-opt",
        "object",
        "llvm-bitcode",
        "llvm-opt-bitcode",
    ]


@inline(.always)
def compile_info[
    FuncType: TrivialRegisterPassable,
    //,
    func: FuncType,
    /,
    *,
    emission_kind: EmissionKind = .asm,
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
        emission_kind: The desired output format. Defaults to assembly
            code.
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
        emission_kind=emission_kind._kgen_id().__mlir_index__(),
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
