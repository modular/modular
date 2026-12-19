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
"""Dumps the compiled forms of a kernel for `dump_kernel` and for the legacy
and the HAL `DeviceContext`, so all three honor the same `DUMP_GPU_*` defines.

A kernel has three forms to dump:

- `"asm"`, the assembly: the lowest-level readable form of its instructions,
  SASS on NVIDIA GPUs and AMDGCN on AMD GPUs. Apple GPUs have none.
- `"vendor_ir"`, the vendor IR: every form from LLVM's output up to the
  assembly, PTX on NVIDIA GPUs and AIR on Apple GPUs.
- `"llvm"`, the optimized LLVM IR.

Each dump option of `dump_kernel` and its `DUMP_GPU_*` define selects one form,
as `_option_for_form` maps them.
"""

from std.pathlib import Path
from std.sys import get_defined_bool, get_defined_string, is_defined
from std.sys.defines import _is_bool_like
from std.sys.info import CompilationTarget

from max._plugin.cuda._toolkit import _ptxas_compile, _to_sass

from ._driver_common import _DumpPath
from .compile import _compile_code
from .info import default_accelerator


def _is_path_like(ss: StringSpan) -> Bool:
    return ss.startswith("/") or ss.startswith("~") or ss.startswith("./")


def _dump_requested[val: _DumpPath]() -> Bool:
    """Returns whether `val` asks for a dump: `True`, a non-empty path, or a
    function returning a path."""
    comptime if val.isa[Bool]():
        return val.unsafe_get[Bool]()
    elif val.isa[Path]():
        return val.unsafe_get[Path]() != Path("")
    elif val.isa[StaticString]():
        return val.unsafe_get[StaticString]() != ""
    else:
        return val.isa[def() thin -> Path]()


struct _KernelDumps(ImplicitlyCopyable):
    """Where a launch dumps each form of its kernel, and whether it prints the
    kernel's `ptxas -v` resource usage.

    Each form takes `True` to print it, or a path or a function returning one.
    A `%` in a path is replaced with the module name.
    """

    var asm: _DumpPath
    """Where to dump the assembly. NVIDIA assembly, SASS, needs the CUDA
    toolkit."""
    var vendor_ir: _DumpPath
    """Where to dump the vendor IR."""
    var llvm: _DumpPath
    """Where to dump the optimized LLVM IR."""
    var ptxas_info_verbose: Bool
    """Whether to print the `ptxas -v` output for the PTX. Only NVIDIA targets
    have it, and it needs the CUDA toolkit."""

    def __init__(
        out self,
        *,
        asm: _DumpPath = False,
        vendor_ir: _DumpPath = False,
        llvm: _DumpPath = False,
        ptxas_info_verbose: Bool = False,
    ):
        """Creates the dumps; by default, none.

        Args:
            asm: Where to dump the assembly.
            vendor_ir: Where to dump the vendor IR.
            llvm: Where to dump the optimized LLVM IR.
            ptxas_info_verbose: Whether to print the `ptxas -v` output.
        """
        self.asm = asm
        self.vendor_ir = vendor_ir
        self.llvm = llvm
        self.ptxas_info_verbose = ptxas_info_verbose

    @staticmethod
    def from_options[
        target: CompilationTarget,
        *,
        dump_asm: _DumpPath,
        dump_llvm: _DumpPath,
        dump_sass: _DumpPath,
        ptxas_info_verbose: Bool,
    ]() -> Self:
        """Returns the dumps that the dump options of `dump_kernel` ask for on
        `target`.

        Parameters:
            target: The target the kernel is compiled for.
            dump_asm: Where to dump what the compiler emits as assembly.
            dump_llvm: Where to dump the optimized LLVM IR.
            dump_sass: Where to dump the SASS. Only NVIDIA targets have it.
            ptxas_info_verbose: Whether to print the `ptxas -v` output.

        Returns:
            The dumps, by form.
        """
        comptime assert (
            not _dump_requested[dump_sass]() or target.is_nvidia_gpu()
        ), "only NVIDIA targets have SASS to dump"
        return Self(
            asm=_option_value[
                _option_for_form["asm", target](),
                dump_asm,
                dump_llvm,
                dump_sass,
            ](),
            vendor_ir=_option_value[
                _option_for_form["vendor_ir", target](),
                dump_asm,
                dump_llvm,
                dump_sass,
            ](),
            llvm=_option_value[
                _option_for_form["llvm", target](),
                dump_asm,
                dump_llvm,
                dump_sass,
            ](),
            ptxas_info_verbose=ptxas_info_verbose,
        )


def _option_for_form[
    form: StaticString, target: CompilationTarget
]() -> StaticString:
    """Returns the name of the dump option that selects `form` on `target`, or
    an empty name when no option does.

    The `asm` option dumps what the compiler emits as assembly. That is the
    vendor IR on NVIDIA and Apple GPUs, so NVIDIA's assembly, SASS, has its own
    `_sass` option.
    """
    comptime if form == "llvm":
        return "llvm"
    elif target.is_nvidia_gpu():
        return "sass" if form == "asm" else "asm"
    elif target.is_apple_gpu():
        return "" if form == "asm" else "asm"
    else:
        return "asm" if form == "asm" else ""


def _option_value[
    name: StaticString,
    dump_asm: _DumpPath,
    dump_llvm: _DumpPath,
    dump_sass: _DumpPath,
]() -> _DumpPath:
    comptime if name == "asm":
        return dump_asm
    elif name == "llvm":
        return dump_llvm
    elif name == "sass":
        return dump_sass
    else:
        return False


def _with_define[name: StaticString, val: _DumpPath]() -> _DumpPath:
    """Returns `val`, or what the `DUMP_GPU_<NAME>` define sets instead: a
    boolean turns the dump on or off, and a path names the file to write."""
    comptime env_var = "DUMP_GPU_" + String(name).upper()

    comptime if name == "" or not is_defined[env_var]():
        return val
    else:
        comptime env_val = get_defined_string[env_var]()

        comptime if _is_bool_like[env_val]():
            return _DumpPath(get_defined_bool[env_var]())
        elif _is_path_like(env_val):
            return _DumpPath(Path(env_val))
        else:
            comptime assert False, String(
                "the environment variable '",
                env_var,
                (
                    "' is not a valid value. The value should either be"
                    " a boolean value or a path like value, but got '"
                ),
                env_val,
                "'",
            )


def _cleanup_asm(s: StringSpan) -> String:
    return (
        String(s)
        .replace("\t// begin inline asm\n", "")
        .replace("\t// end inline asm\n", "")
        .replace("\t;;#ASMSTART\n", "")
        .replace("\t;;#ASMEND\n", "")
    )


def _expand_path(path: String, module_name: StringSpan) -> Path:
    """Replaces each `%` in `path` with `module_name`, so that dumps of several
    kernels to one path pattern land in separate files."""
    return path.replace("%", module_name)


def _write_dump[
    dest: _DumpPath
](text: String, *, module_name: StringSpan) raises:
    """Writes `text` to the file `dest` names, or prints it when `dest` is a
    boolean."""
    comptime if dest.isa[def() thin -> Path]():
        comptime dest_fn = dest.unsafe_get[def() thin -> Path]()
        _expand_path(String(dest_fn()), module_name).write_text(text)
    elif dest.isa[Path]():
        _expand_path(String(dest.unsafe_get[Path]()), module_name).write_text(
            text
        )
    elif dest.isa[StaticString]():
        _expand_path(
            String(dest.unsafe_get[StaticString]()), module_name
        ).write_text(text)
    else:
        print(text)


def _apply_defines[
    target: CompilationTarget, dumps: _KernelDumps
]() -> _KernelDumps:
    """Returns `dumps` with the `DUMP_GPU_*` define of each form's option on
    `target` applied."""
    # Every way to dump a kernel calls this, so a define that can't apply to
    # `target` fails every compile rather than being ignored.
    comptime assert (
        not _dump_requested[_with_define["sass", False]()]()
        or target.is_nvidia_gpu()
    ), "only NVIDIA targets have SASS to dump; unset DUMP_GPU_SASS"
    return _KernelDumps(
        asm=_with_define[_option_for_form["asm", target](), dumps.asm](),
        vendor_ir=_with_define[
            _option_for_form["vendor_ir", target](), dumps.vendor_ir
        ](),
        llvm=_with_define[_option_for_form["llvm", target](), dumps.llvm](),
        ptxas_info_verbose=dumps.ptxas_info_verbose,
    )


def _requests_any[dumps: _KernelDumps]() -> Bool:
    """Returns whether `dumps` asks for any output."""
    return (
        _dump_requested[dumps.asm]()
        or _dump_requested[dumps.vendor_ir]()
        or _dump_requested[dumps.llvm]()
        or dumps.ptxas_info_verbose
    )


def _any_dump_requested[
    target: CompilationTarget, dumps: _KernelDumps
]() -> Bool:
    """Returns whether `dumps` or the `DUMP_GPU_*` defines ask `_dump_forms` for
    any output on `target`."""
    return _requests_any[_apply_defines[target, dumps]()]()


@inline(.always)
def _dump_forms[
    func_type: TrivialRegisterPassable,
    //,
    func: func_type,
    *,
    target: CompilationTarget,
    compile_options: StaticString,
    link_options: StaticString,
    dumps: _KernelDumps,
]() raises:
    """Dumps the forms of `func` that `dumps` and the `DUMP_GPU_*` defines
    request. Every way to dump a kernel calls this.

    The define of the option that selects a form on `target` overrides the
    form's path. Each form is compiled only when it is dumped, and the function
    is always inlined, so a launch that dumps nothing gains no code.

    Parameters:
        func_type: The type of `func` (inferred).
        func: The kernel to dump.
        target: The target `func` is compiled for.
        compile_options: The compile options `func` is compiled with.
        link_options: The link options `func` is compiled with.
        dumps: Where to dump each form, and whether to print the `ptxas -v`
            output.

    Raises:
        If a dump file can't be written, or a CUDA toolkit tool fails.
    """
    comptime applied = _apply_defines[target, dumps]()
    comptime asm_dest = applied.asm
    comptime vendor_ir_dest = applied.vendor_ir
    comptime llvm_dest = applied.llvm
    comptime do_asm = _dump_requested[asm_dest]()
    comptime do_vendor_ir = _dump_requested[vendor_ir_dest]()
    comptime do_llvm = _dump_requested[llvm_dest]()
    comptime ptxas_info_verbose = dumps.ptxas_info_verbose

    comptime assert (
        not do_asm or not target.is_apple_gpu()
    ), "Apple GPUs have no assembly to dump; dump the vendor IR (AIR)"
    comptime assert (
        not do_vendor_ir or target.is_nvidia_gpu() or target.is_apple_gpu()
    ), "only NVIDIA and Apple GPUs have vendor IR to dump"
    comptime assert (
        not ptxas_info_verbose or target.is_nvidia_gpu()
    ), "only NVIDIA targets have `ptxas -v` output"

    comptime if _requests_any[applied]():
        # A `%` in a path takes the module name of this compile, so each way
        # to dump a kernel names its files the same.
        var compiled = _compile_code[
            func,
            emission_kind=.asm,
            target=target,
            compile_options=compile_options,
            link_options=link_options,
        ]()
        var module_name = compiled.module_name

        comptime if do_asm or do_vendor_ir or ptxas_info_verbose:
            # The compiler's assembly emission is the vendor IR on NVIDIA and
            # Apple GPUs, and the assembly everywhere else.
            var emitted = _cleanup_asm(compiled.asm)

            comptime if ptxas_info_verbose:
                print(_ptxas_compile[target](emitted, options="-v"))

            comptime if do_vendor_ir:
                _write_dump[vendor_ir_dest](emitted, module_name=module_name)

            comptime if do_asm:
                comptime if target.is_nvidia_gpu():
                    _write_dump[asm_dest](
                        _to_sass[target](emitted), module_name=module_name
                    )
                else:
                    _write_dump[asm_dest](emitted, module_name=module_name)

        comptime if do_llvm:
            var llvm_text = _compile_code[
                func,
                emission_kind=.llvm_opt,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ]().asm
            _write_dump[llvm_dest](String(llvm_text), module_name=module_name)


def dump_kernel[
    func_type: TrivialRegisterPassable,
    //,
    func: func_type,
    *,
    target: CompilationTarget = default_accelerator(),
    compile_options: StaticString = target.default_compile_options(),
    link_options: StaticString = "",
    asm: _DumpPath = False,
    llvm: _DumpPath = False,
    _sass: _DumpPath = False,
    _ptxas_info_verbose: Bool = False,
]() raises:
    """Dumps the compiled forms of a kernel without launching it.

    Each form takes `True` to print it, or a path or a function returning one
    to write it to. A `%` in the path, given or returned, is replaced with the
    compiled module's name. The `DUMP_GPU_*` defines override these
    parameters, as they do for every kernel a `DeviceContext` compiles.

    ```mojo
    from max.gpu.host import dump_kernel

    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = 1

    dump_kernel[kernel, asm=True]()
    ```

    To dump the code a launch runs, pass the `target`, `compile_options` and
    `link_options` that the launch compiles `func` with. A
    `DeviceContext[target]` compiles for its own `target`, and a launch that
    names no options uses the defaults, as `dump_kernel` does.

    The parameters are compile-time values, so a call can stay in place
    behind a define of your own, and it costs nothing while the define is
    unset:

    ```mojo
    from std.sys import get_defined_bool

    dump_kernel[kernel, asm=get_defined_bool["DUMP_MY_KERNELS"]()]()
    ```

    Parameters:
        func_type: The type of `func` (inferred).
        func: The kernel to dump.
        target: The target to compile `func` for.
        compile_options: The compile options to compile `func` with.
        link_options: The link options to compile `func` with.
        asm: Where to dump what the compiler emits as assembly: PTX on NVIDIA
            GPUs, AMDGCN on AMD GPUs and AIR on Apple GPUs.
        llvm: Where to dump the optimized LLVM IR.
        _sass: Where to dump the SASS. Only NVIDIA targets have it, and it
            needs the CUDA toolkit.
        _ptxas_info_verbose: Whether to print the `ptxas -v` output. Only
            NVIDIA targets have it, and it needs the CUDA toolkit.

    Raises:
        If a dump file can't be written, or a CUDA toolkit tool fails.
    """
    comptime dumps = _KernelDumps.from_options[
        target,
        dump_asm=asm,
        dump_llvm=llvm,
        dump_sass=_sass,
        ptxas_info_verbose=_ptxas_info_verbose,
    ]()
    _dump_forms[
        func,
        target=target,
        compile_options=compile_options,
        link_options=link_options,
        dumps=dumps,
    ]()
