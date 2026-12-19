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
# Built with `-D DUMP_ACCEL_FORMS=asm,llvm -D DUMP_ACCEL_PATH=./off_%` and no
# `DUMP_ACCEL`.
"""Tests the forms each plugin lists and writes, how the forms list is read,
and that nothing dumps until `DUMP_ACCEL` turns dumps on. The hook tests pass
their forms directly and the targets are named, so no GPU is needed."""

from std.os import getenv, listdir, makedirs
from std.pathlib import Path
from std.sys import get_defined_string, is_defined
from std.sys._assembly import inlined_assembly
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from max._plugin import MaxPluginForTarget
from max._plugin._trait import DefaultMaxPluginHooks
from max._plugin.cuda._toolkit import _run_tool
from max.gpu import thread_idx
from max.gpu.host import dump_kernel
from max.gpu.host._dump import (
    _dump_launch,
    _expand_path,
    _first_bad_form,
    _first_unknown_plugin_form,
    _form_at,
    _form_count,
    _form_index,
    _plugin_name,
)
from max.gpu.host._launch_args import _IdentityWrapper
from max.gpu.host.info import get_gpu_target

comptime _NVIDIA = get_gpu_target["sm_90a"]()
comptime _AMD = get_gpu_target["gfx942"]()
comptime _APPLE = get_gpu_target["apple-m4"]()
comptime _Default = DefaultMaxPluginHooks
comptime _Cuda = MaxPluginForTarget[_NVIDIA]
comptime _Hip = MaxPluginForTarget[_AMD]
comptime _Metal = MaxPluginForTarget[_APPLE]


def _out_dir(name: StringSpan) raises -> Path:
    """Returns the directory for one test's dumps."""
    var dir = Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")) / name
    makedirs(dir, exist_ok=True)
    return dir


def _assert_files(dir: Path, expected: List[String]) raises:
    var names = listdir(dir)
    sort(names)
    assert_equal(names, expected)


def _assert_contains(path: Path, marker: StaticString) raises:
    var text = path.read_text()
    assert_true(marker in text, String(t"no `{marker}` in {path}:\n{text}"))


# Kernels are nested, since test discovery compiles module-level functions for
# the host.


def test_each_plugin_lists_its_forms() raises:
    assert_equal(_Default.dump_form_names, "asm,llvm")
    assert_equal(_Cuda.dump_form_names, "asm,vendor_ir,llvm,cuda.ptxas_info")
    assert_equal(_Hip.dump_form_names, "asm,llvm")
    assert_equal(_Metal.dump_form_names, "vendor_ir,llvm")


def test_a_plugins_own_forms_carry_its_name() raises:
    assert_equal(_plugin_name[_NVIDIA](), "cuda")
    assert_equal(_plugin_name[_AMD](), "hip")
    assert_equal(_plugin_name[_APPLE](), "metal")


def test_the_forms_list_is_read_item_by_item() raises:
    comptime forms: StaticString = " llvm , ,asm,llvm"
    assert_equal(_form_count(forms), 3)
    assert_equal(_form_at(forms, 0), "llvm")
    assert_equal(_form_at(forms, 1), "asm")
    assert_equal(_form_index(forms, "llvm"), 0)
    assert_equal(_form_index(forms, "vendor_ir"), -1)


def test_a_form_that_names_nothing_is_reported() raises:
    assert_equal(_first_bad_form("asm, vendor_ir ,llvm,cuda.ptxas_info"), "")
    assert_equal(_first_bad_form(""), "")
    assert_true("'vendr_ir'" in _first_bad_form("asm,vendr_ir"))
    assert_true("lowercase" in _first_bad_form("ASM"))
    assert_true("lowercase" in _first_bad_form("CUDA.ptxas_info"))
    assert_true("'.asm'" in _first_bad_form(".asm"))
    assert_true("'cuda.'" in _first_bad_form("cuda."))


def test_a_plugin_checks_only_its_own_forms() raises:
    comptime known: StaticString = "asm,llvm,cuda.ptxas_info"
    assert_equal(
        _first_unknown_plugin_form("asm,cuda.ptxas_info", "cuda", known), ""
    )
    assert_equal(
        _first_unknown_plugin_form("asm,cuda.ptxas_inf", "cuda", known),
        "cuda.ptxas_inf",
    )
    # Another plugin's forms are that plugin's to check.
    assert_equal(
        _first_unknown_plugin_form("metal.foo,other.elf", "cuda", known), ""
    )
    assert_equal(
        _first_unknown_plugin_form("metal.foo", "metal", "vendor_ir,llvm"),
        "metal.foo",
    )


def test_a_path_names_the_kernel() raises:
    assert_equal(
        String(_expand_path("./dumps/%", "kernel.01234567")),
        "./dumps/kernel.01234567",
    )
    assert_equal(String(_expand_path("./plain", "kernel.0")), "./plain")
    assert_false(String(_expand_path("~/x", "k.0")).startswith("~"))


def test_a_tool_run_returns_its_output_or_raises_its_status() raises:
    assert_equal(
        _run_tool("sh -c 'echo out; echo err >&2'", "tool"), "out\nerr"
    )
    assert_equal(_run_tool("true", "tool"), "")
    # Output with no final newline must not run into the status.
    assert_equal(_run_tool("printf abc", "tool"), "abc")
    with assert_raises(contains="tool failed with exit status 3"):
        _ = _run_tool("sh -c 'echo oops >&2; exit 3'", "tool")


def test_the_default_dump_writes_what_the_compiler_emits() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    var dir = _out_dir("default")
    comptime for form in ["asm", "llvm"]:
        _Default.dump_form[
            kernel,
            form=form,
            target=_AMD,
            compile_options=_AMD.default_compile_options(),
            link_options="",
        ](dir / "amd")
    _assert_files(dir, ["amd.ll", "amd.s"])
    _assert_contains(dir / "amd.s", ".amdgcn_target")
    _assert_contains(dir / "amd.ll", "define ")


def test_hip_dump_writes_assembly_without_inline_asm_markers() raises:
    def kernel():
        inlined_assembly["s_nop 0", NoneType, constraints=""]()

    var dir = _out_dir("hip")
    comptime for form in ["asm", "llvm"]:
        _Hip.dump_form[
            kernel,
            form=form,
            target=_AMD,
            compile_options=_AMD.default_compile_options(),
            link_options="",
        ](dir / "hip")
    _assert_files(dir, ["hip.ll", "hip.s"])
    var asm = (dir / "hip.s").read_text()
    assert_true("s_nop 0" in asm, String(t"no inline asm in:\n{asm}"))
    assert_false(";;#ASMSTART" in asm, String(t"markers left in:\n{asm}"))


def test_cuda_dump_writes_ptx_and_llvm() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        inlined_assembly["membar.gl;", NoneType, constraints=""]()
        x.unsafe_offset(0)[] = thread_idx.x

    # The SASS and the `ptxas -v` report need the CUDA toolkit, which the
    # host may lack.
    var dir = _out_dir("cuda")
    comptime for form in ["vendor_ir", "llvm"]:
        _Cuda.dump_form[
            kernel,
            form=form,
            target=_NVIDIA,
            compile_options=_NVIDIA.default_compile_options(),
            link_options="",
        ](dir / "nvidia")
    _assert_files(dir, ["nvidia.ll", "nvidia.ptx"])
    var ptx = (dir / "nvidia.ptx").read_text()
    assert_true(".visible .entry" in ptx, String(t"no entry in:\n{ptx}"))
    assert_true("membar.gl" in ptx, String(t"no inline asm in:\n{ptx}"))
    assert_false("inline asm" in ptx, String(t"markers left in:\n{ptx}"))


def test_metal_dump_writes_air_and_llvm() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    var dir = _out_dir("metal")
    comptime for form in ["vendor_ir", "llvm"]:
        _Metal.dump_form[
            kernel,
            form=form,
            target=_APPLE,
            compile_options=_APPLE.default_compile_options(),
            link_options="",
        ](dir / "apple")
    _assert_files(dir, ["apple.air", "apple.ll"])
    _assert_contains(dir / "apple.ll", "define ")


def _assert_nothing_dumped(stem: StringSpan) raises:
    comptime assert not is_defined["DUMP_ACCEL"]()
    comptime assert (
        get_defined_string["DUMP_ACCEL_PATH", ""]() == "./off_%"
    ), "build this test with the defines in its BUILD rule"
    for name in listdir("."):
        assert_false(name.startswith("off_"), String(t"dumped {name}"))
    assert_false(Path(String(stem, ".s")).exists(), "dumped to the call path")


def test_dump_kernel_dumps_nothing_without_dump_accel() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    dump_kernel[kernel, target=_AMD]()
    dump_kernel[kernel, target=_AMD]("./explicit")
    _assert_nothing_dumped("./explicit")


def test_a_launch_dumps_nothing_without_dump_accel() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    _dump_launch[
        kernel,
        _IdentityWrapper,
        target=_AMD,
        compile_options=_AMD.default_compile_options(),
        link_options="",
    ]()
    _assert_nothing_dumped("./explicit")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
