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
"""Dumps the compiled forms of a kernel, at each `dump_kernel` call and for
each kernel a `DeviceContext` launches.

Three `-D` defines control the dumps:

- `DUMP_ACCEL`: `FALSE`, the default, dumps nothing. `TRUE` dumps at each
  `dump_kernel` call. `ALL` also dumps each kernel a `DeviceContext`
  launches, once per process.
- `DUMP_ACCEL_FORMS`: the forms to dump, as a comma-separated list. The
  shared forms are `asm`, `vendor_ir` and `llvm`; an item with a plugin's
  name as its prefix, such as `cuda.ptxas_info`, is that plugin's own. Each
  target dumps the forms its MAX plugin lists in `dump_form_names` and skips
  the rest.
- `DUMP_ACCEL_PATH`: where a dump goes when its `dump_kernel` call names no
  path, and where `ALL` writes each launched kernel. It needs a `%`, so each
  kernel gets its own files. Without a path, a dump prints after a line that
  names the kernel.

This module checks the defines and names only the shared forms; the MAX
plugin of the target writes each form and appends its file extension. In a
path, each `%` is replaced with the kernel's name and a short hash of its
compiled module, and a leading `~` with the home directory. A kernel compiled
with options other than its target's defaults also gets a hash of the options.

A `dump_kernel` call dumps every form it can, then raises if any form failed.
A launch under `ALL` that can't dump prints why on stderr and goes on.
"""

from std.collections import Set
from std.ffi import _Global
from std.pathlib import Path
from std.reflection import get_function_name, get_linkage_name
from std.sys import get_defined_bool, get_defined_string, is_defined, stderr
from std.sys.defines import _is_bool_like
from std.sys.info import CompilationTarget
from std.utils.lock import BlockingScopedLock, BlockingSpinLock

from max._driver.max_license.device_context_dispatch.device_function import (
    DeviceFunction,
)
from max._plugin import MaxPluginForTarget
from max._plugin._impl import _max_plugin
from max._plugin.cuda._toolkit import _ptxas_compile, _to_sass

from ._driver_common import _DumpPath
from ._launch_args import DeviceFunctionWrapper
from .compile import _compile_code
from .info import default_accelerator

comptime _MODE = String(get_defined_string["DUMP_ACCEL", "FALSE"]()).upper()
comptime _FORMS = get_defined_string["DUMP_ACCEL_FORMS", ""]()
comptime _PATH = get_defined_string["DUMP_ACCEL_PATH", ""]()
comptime _SHARED_FORMS: StaticString = "asm,vendor_ir,llvm"


def _form_count(forms: StaticString) -> Int:
    """Returns the number of items in the comma-separated `forms`."""
    var count = 0
    for part in forms.split(","):
        if part.strip().byte_length() > 0:
            count += 1
    return count


def _form_at(forms: StaticString, index: Int) -> StaticString:
    """Returns item `index` of the comma-separated `forms`."""
    var i = 0
    for part in forms.split(","):
        var item = part.strip()
        if item.byte_length() == 0:
            continue
        if i == index:
            return item
        i += 1
    return ""


def _form_index(forms: StaticString, form: StringSpan) -> Int:
    """Returns the index of the first item of `forms` that is `form`, or -1."""
    for i in range(_form_count(forms)):
        if _form_at(forms, i) == form:
            return i
    return -1


def _form_selected(forms: StaticString, form: StringSpan) -> Bool:
    """Returns whether the comma-separated `forms` lists `form`."""
    return _form_index(forms, form) >= 0


def _plugin_name[target: CompilationTarget]() -> StaticString:
    """Returns the name of the MAX plugin of `target`, the prefix of the
    plugin's own forms."""
    return StringLiteral[_max_plugin[target].name]()


def _first_bad_form(forms: StaticString) -> String:
    """Returns why an item of `forms` names no form, or an empty string.

    An item names a shared form, or a plugin's own as `<plugin>.<name>`, in
    lowercase. Whether a plugin has the form is the plugin's to say.
    """
    for i in range(_form_count(forms)):
        var item = _form_at(forms, i)
        if String(item).lower() != String(item):
            return String(
                "dump forms are lowercase, but DUMP_ACCEL_FORMS has '",
                item,
                "'",
            )
        if case .some(dot) = item.find("."):
            if dot == 0 or dot == item.byte_length() - 1:
                return String(
                    "'",
                    item,
                    (
                        "' in DUMP_ACCEL_FORMS needs a plugin and a form name,"
                        " such"
                    ),
                    " as cuda.ptxas_info",
                )
        elif not _form_selected(_SHARED_FORMS, item):
            return String(
                "unknown dump form '",
                item,
                "' in DUMP_ACCEL_FORMS; the shared forms are asm, vendor_ir",
                " and llvm, and a plugin's own are named <plugin>.<name>, such",
                " as cuda.ptxas_info",
            )
    return String()


def _first_unknown_plugin_form(
    forms: StaticString, plugin: StaticString, known: StaticString
) -> String:
    """Returns the first item of `forms` with the prefix `plugin` that `known`
    doesn't list, or an empty string."""
    for i in range(_form_count(forms)):
        var item = _form_at(forms, i)
        if case .some(dot) = item.find("."):
            if item[byte=0:dot] == plugin and not _form_selected(known, item):
                return String(item)
    return String()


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


def _expand_launch_path(path: String, module_name: StringSpan) -> Path:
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
        _expand_launch_path(String(dest_fn()), module_name).write_text(text)
    elif dest.isa[Path]():
        _expand_launch_path(
            String(dest.unsafe_get[Path]()), module_name
        ).write_text(text)
    elif dest.isa[StaticString]():
        _expand_launch_path(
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


def _check_defines():
    """Fails the build when a dump define has a value no dump can use."""
    comptime assert (
        _MODE == "FALSE" or _MODE == "TRUE" or _MODE == "ALL"
    ), String("DUMP_ACCEL must be FALSE, TRUE or ALL, but is '", _MODE, "'")
    comptime assert _MODE == "FALSE" or _form_count(_FORMS) > 0, String(
        "DUMP_ACCEL=",
        _MODE,
        " needs the forms to dump in DUMP_ACCEL_FORMS, such as asm,llvm",
    )
    comptime bad = _first_bad_form(_FORMS)
    comptime assert bad == "", bad
    comptime assert _MODE == "FALSE" or _PATH == "" or "%" in _PATH, String(
        "DUMP_ACCEL=",
        _MODE,
        " writes every kernel it dumps to DUMP_ACCEL_PATH, so the path needs a",
        " `%` for each kernel's name, such as ./dumps/%",
    )


def _check_plugin_forms[target: CompilationTarget]():
    """Fails the build when `DUMP_ACCEL_FORMS` names a form with the prefix of
    the MAX plugin of `target` that the plugin doesn't have."""
    comptime plugin = _plugin_name[target]()
    comptime known = MaxPluginForTarget[target].dump_form_names
    comptime bad = _first_unknown_plugin_form(_FORMS, plugin, known)
    comptime assert bad == "", String(
        "unknown dump form '",
        bad,
        "' in DUMP_ACCEL_FORMS; the ",
        plugin,
        " plugin has: ",
        known,
    )


comptime _MAX_NAME_BYTES = 200
"""The most bytes of a kernel's name in its dump path. Most file systems allow
255 bytes in a file name, and the tag and the extension add to the name."""


def _symbol_name(name: StringSpan) -> String:
    """Returns `name` with each run of characters other than ASCII letters,
    digits and `_` made one `_`, as the kernel's symbol spells it. A name over
    `_MAX_NAME_BYTES` keeps its last 8 bytes, the hash an `@__name` ends
    with."""
    var out = String()
    var in_run = False
    for cp in name.codepoints():
        if (
            cp.is_ascii_lower()
            or cp.is_ascii_upper()
            or cp.is_ascii_digit()
            or cp == Codepoint("_")
        ):
            out.append(cp)
            in_run = False
        elif not in_run:
            out += "_"
            in_run = True
    var size = out.byte_length()
    if size <= _MAX_NAME_BYTES:
        return out
    return String(
        out[byte = 0 : _MAX_NAME_BYTES - 9], "_", out[byte = size - 8 : size]
    )


def _kernel_name(name: StringSpan, linkage_name: StringSpan) -> String:
    """Returns the kernel's name for its dump path.

    A kernel with an `@__name` has that name as its linkage name, which has no
    `::`, and takes it spelled as its symbol: the name a profiler shows. A
    callable struct's kernel is `__call__`, so it takes the struct's name."""
    if "::" not in linkage_name:
        return _symbol_name(linkage_name)
    if name != "__call__":
        return String(name)
    var end = linkage_name.find("(").or_else(linkage_name.byte_length())
    var parts = linkage_name[byte=0:end].split("::")
    return String(parts[len(parts) - 2] if len(parts) > 1 else parts[0])


def _dump_tag[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *declared_arg_types) thin -> ret_type,
    *,
    target: CompilationTarget = default_accelerator(),
    Wrapper: DeviceFunctionWrapper = MaxPluginForTarget[target].FunctionWrapper,
    compile_options: StaticString = target.default_compile_options(),
    link_options: StaticString = "",
]() -> String:
    """Returns what each `%` in a dump path becomes for the function a launch
    of `func` compiles: the kernel's name and the start of its module's name,
    which tells apart the instantiations of a kernel.

    The module's name is the same for every set of options, so options other
    than the defaults of `target` add a hash of their own."""
    var module_name = _compile_code[
        Wrapper.wrap[func],
        target=target,
        compile_options=compile_options,
        link_options=link_options,
    ]().module_name
    var end = min(8, module_name.byte_length())
    var tag = String(
        _kernel_name(get_function_name[func](), get_linkage_name[func]()),
        ".",
        module_name[byte=0:end],
    )
    comptime if (
        compile_options != target.default_compile_options()
        or link_options != ""
    ):
        var options = hex(
            hash(String(compile_options, "\n", link_options)), prefix=""
        )
        tag += String(".", options[byte = 0 : min(8, options.byte_length())])
    return tag


def _expand_path(path: StringSpan, tag: StringSpan) raises -> Path:
    """Returns `path` with each `%` replaced with the kernel's tag, and a
    leading `~` with the home directory."""
    return Path(String(path).replace("%", tag)).expanduser()


def _has_dump_form[target: CompilationTarget]() -> Bool:
    """Returns whether `DUMP_ACCEL_FORMS` selects a form that the MAX plugin
    of `target` lists in `dump_form_names`."""
    comptime known = MaxPluginForTarget[target].dump_form_names
    for i in range(_form_count(_FORMS)):
        if _form_selected(known, _form_at(_FORMS, i)):
            return True
    return False


def _note_no_form[target: CompilationTarget]():
    """Prints on stderr that `DUMP_ACCEL_FORMS` selects no form `target`
    has, which is not an error, so that one build can set the forms of every
    target."""
    print(
        "DUMP_ACCEL: the ",
        _plugin_name[target](),
        " plugin has none of the forms in DUMP_ACCEL_FORMS (",
        _FORMS,
        "), so nothing is dumped; it has: ",
        MaxPluginForTarget[target].dump_form_names,
        sep="",
        file=stderr,
    )


@inline(.always)
def _dump_to[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *declared_arg_types) thin -> ret_type,
    Wrapper: DeviceFunctionWrapper,
    *,
    target: CompilationTarget,
    compile_options: StaticString,
    link_options: StaticString,
    raise_errors: Bool,
](path: StringSpan) raises:
    """Hands the function a launch of `func` compiles to the MAX plugin of
    `target`, which writes each form `DUMP_ACCEL_FORMS` selects to `path`, or
    prints it after a line that names the kernel when `path` is empty.

    A form that can't be dumped doesn't stop the others. With `raise_errors`,
    the failures raise together after the last form; without it, each is
    reported on stderr.
    """
    comptime entry = Wrapper.wrap[func]
    comptime Hooks = MaxPluginForTarget[target]
    var tag = _dump_tag[
        func,
        target=target,
        Wrapper=Wrapper,
        compile_options=compile_options,
        link_options=link_options,
    ]()
    var stem = Optional[Path](None)
    if path.byte_length() > 0:
        stem = _expand_path(path, tag)
    else:
        print("DUMP_ACCEL:", tag)
    var failures = String()
    comptime for i in range(_form_count(_FORMS)):
        comptime form = _form_at(_FORMS, i)
        # A form listed twice dumps once.
        comptime if _form_index(_FORMS, form) == i and _form_selected(
            Hooks.dump_form_names, form
        ):
            comptime dump = Hooks.dump_form[
                entry,
                form=form,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ]
            try:
                dump(stem)
            except e:
                comptime if raise_errors:
                    failures += String("\n  ", form, ": ", e)
                else:
                    print(
                        "DUMP_ACCEL: can't dump ",
                        form,
                        " of ",
                        tag,
                        ": ",
                        e,
                        sep="",
                        file=stderr,
                    )
    if failures:
        raise Error("can't dump these forms of ", tag, ":", failures)


struct _LaunchDumps(Movable):
    """The launched kernels that have dumped in this process."""

    var lock: BlockingSpinLock
    var keys: Set[String]

    def __init__(out self):
        self.lock = BlockingSpinLock()
        self.keys = Set[String]()


def _new_launch_dumps() -> _LaunchDumps:
    return _LaunchDumps()


# One record for the process, so each kernel dumps once on either backend and
# across contexts.
comptime _LAUNCH_DUMPS = _Global["MAX_ACCEL_LAUNCH_DUMPS", _new_launch_dumps]


def _first_time(key: StringSpan) -> Bool:
    """Returns whether this process sees `key` for the first time, and
    records it."""
    try:
        var dumps = _LAUNCH_DUMPS.get_or_create_ptr()
        with BlockingScopedLock(dumps[].lock):
            if String(key) in dumps[].keys:
                return False
            dumps[].keys.add(String(key))
            return True
    except e:
        print("DUMP_ACCEL: can't record the dumped kernels:", e, file=stderr)
        return False


@inline(.always)
def _dump_launch[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *declared_arg_types) thin -> ret_type,
    Wrapper: DeviceFunctionWrapper,
    *,
    target: CompilationTarget,
    compile_options: StaticString,
    link_options: StaticString,
]():
    """Dumps a launched kernel to `DUMP_ACCEL_PATH`, or prints it without a
    path, under `DUMP_ACCEL=ALL`, the first time a launch in this process
    asks to.

    Every launch that compiles a kernel calls this. It is always inlined, so a
    launch gains no code unless `ALL` is set. A dump that fails is reported on
    stderr and the launch goes on; the kernel doesn't dump again.

    Parameters:
        ret_type: The return type of `func` (inferred).
        declared_arg_types: The argument types of `func` (inferred).
        func: The launched kernel.
        Wrapper: Selects the function the launch compiles for `func`.
        target: The target `func` is compiled for.
        compile_options: The compile options `func` is compiled with.
        link_options: The link options `func` is compiled with.
    """
    _check_defines()
    _check_plugin_forms[target]()
    comptime if _MODE == "ALL":
        comptime if _has_dump_form[target]():
            comptime dump = _dump_to[
                func,
                Wrapper,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
                raise_errors=False,
            ]
            # The symbol of `dump` names the kernel and its compile options.
            # The defines are not in it, and a process can load programs
            # built with different defines.
            if _first_time(
                String(get_linkage_name[dump](), " ", _FORMS, " ", _PATH)
            ):
                try:
                    dump(_PATH)
                except e:
                    print(
                        "DUMP_ACCEL: can't dump ",
                        _kernel_name(
                            get_function_name[func](), get_linkage_name[func]()
                        ),
                        ": ",
                        e,
                        sep="",
                        file=stderr,
                    )
        else:
            if _first_time(
                String("no dump form for ", _plugin_name[target](), " ", _FORMS)
            ):
                _note_no_form[target]()


@inline(.always)
def _dump_call[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *declared_arg_types) thin -> ret_type,
    Wrapper: DeviceFunctionWrapper,
    *,
    target: CompilationTarget,
    compile_options: StaticString,
    link_options: StaticString,
](path: Path) raises:
    """Dumps `func` for a `dump_kernel` call under `DUMP_ACCEL=TRUE` or
    `ALL`, to `path`, or to `DUMP_ACCEL_PATH` when `path` is empty."""
    _check_defines()
    _check_plugin_forms[target]()
    comptime if _MODE != "FALSE":
        comptime if _has_dump_form[target]():
            var dest = String(path)
            if dest.byte_length() == 0:
                dest = _PATH
            _dump_to[
                func,
                Wrapper,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
                raise_errors=True,
            ](dest)
        else:
            _note_no_form[target]()


def dump_kernel[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *declared_arg_types) thin -> ret_type,
    *,
    target: CompilationTarget = default_accelerator(),
    compile_options: StaticString = target.default_compile_options(),
    link_options: StaticString = "",
](path: Path = "") raises:
    """Dumps the compiled forms of a kernel without launching it.

    The `-D` defines choose what to dump, so the call can stay in code that
    runs on several targets, and costs nothing until a build turns it on.
    `-D DUMP_ACCEL=TRUE` turns on each `dump_kernel` call, and
    `-D DUMP_ACCEL_FORMS` lists the forms: `asm` for the assembly, such as
    SASS on NVIDIA GPUs and AMDGCN on AMD GPUs, `vendor_ir` for the vendor IR,
    such as PTX on NVIDIA GPUs and AIR on Apple GPUs, and `llvm` for the
    optimized LLVM IR. A plugin can have forms of its own, such as
    `cuda.ptxas_info` for the `ptxas -v` report. A form the target lacks is
    skipped.

    ```mojo
    from max.gpu.host import dump_kernel

    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = 1

    # Built with `-D DUMP_ACCEL=TRUE -D DUMP_ACCEL_FORMS=asm,vendor_ir`, this
    # writes `./kernel.sass` and `./kernel.ptx` on an NVIDIA GPU.
    dump_kernel[kernel]("./kernel")
    ```

    The dump shows the function a launch on `target` compiles for `func`. To
    dump the code a particular launch runs, pass its `DeviceFunction` to the
    other overload.

    Parameters:
        ret_type: The return type of `func` (inferred).
        declared_arg_types: The argument types of `func` (inferred).
        func: The kernel to dump.
        target: The target to compile `func` for.
        compile_options: The compile options to compile `func` with.
        link_options: The link options to compile `func` with.

    Args:
        path: Where to write the dumps, without a file extension: the target's
            plugin appends one for each form. Each `%` is replaced with the
            kernel's name and a short hash of its compiled module, and of
            `compile_options` and `link_options` when they are not the
            defaults. When empty, the dumps go to `DUMP_ACCEL_PATH`, or print
            without it.

    Raises:
        If a dump file can't be written, or a vendor tool fails.
    """
    _dump_call[
        func,
        MaxPluginForTarget[target].FunctionWrapper,
        target=target,
        compile_options=compile_options,
        link_options=link_options,
    ](path)


def dump_kernel[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    func: def(*args: *declared_arg_types) thin -> ret_type,
    Wrapper: DeviceFunctionWrapper,
    target: CompilationTarget,
    compile_options: StaticString,
    link_options: StaticString,
    //,
](
    function: DeviceFunction[
        func,
        Wrapper,
        target=target,
        compile_options=compile_options,
        link_options=link_options,
    ],
    path: Path = "",
) raises:
    """Dumps the compiled forms of a `DeviceFunction`'s kernel.

    The dump shows the function that launches of `function` run, compiled with
    its target and options. The `-D` defines choose what to dump, as for the
    other overload.

    ```mojo
    from max.gpu.host import DeviceContext, dump_kernel

    def kernel(x: Pointer[Int, MutUntrackedOrigin]):
        x.unsafe_offset(0)[] = 1

    with DeviceContext() as ctx:
        dump_kernel(ctx.compile_function[kernel](), "./kernel")
    ```

    Parameters:
        ret_type: The return type of the kernel (inferred).
        declared_arg_types: The argument types of the kernel (inferred).
        func: The kernel (inferred).
        Wrapper: Selects the function `function` compiles (inferred).
        target: The target `function` is compiled for (inferred).
        compile_options: The compile options of `function` (inferred).
        link_options: The link options of `function` (inferred).

    Args:
        function: The compiled function whose kernel to dump.
        path: Where to write the dumps, as for the other overload.

    Raises:
        If a dump file can't be written, or a vendor tool fails.
    """
    _dump_call[
        func,
        Wrapper,
        target=target,
        compile_options=compile_options,
        link_options=link_options,
    ](path)
