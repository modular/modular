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
from std.path import Path
from std.reflection import get_function_name, get_linkage_name
from std.sys import get_defined_string, stderr
from std.sys.info import CompilationTarget
from std.utils.lock import BlockingScopedLock, BlockingSpinLock

from max._driver.max_license.device_context_dispatch.device_function import (
    DeviceFunction,
)
from max._plugin import MaxPluginForTarget
from max._plugin._impl import _max_plugin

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
    var path = linkage_name[byte=0:end]
    # Drop the trailing `::__call__`, then whatever qualifies the struct.
    if case .some(call_start) = path.rfind("::"):
        path = path[byte=:call_start]
    if case .some(qualifier_end) = path.rfind("::"):
        path = path[byte = qualifier_end + 2 :]
    return String(path)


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

    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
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
