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
"""Tests which form of a kernel each dump writes, and which form each dump
option selects, on each GPU vendor. The targets are named, so no GPU is
needed."""

from std.os import getenv
from std.pathlib import Path
from std.sys.info import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from max.gpu import thread_idx
from max.gpu.host import _DumpPath
from max.gpu.host._dump import _dump_forms, _KernelDumps
from max.gpu.host.compile import _compile_code
from max.gpu.host.info import get_gpu_target

comptime _NVIDIA = get_gpu_target["sm_90a"]()
comptime _AMD = get_gpu_target["gfx942"]()
comptime _APPLE = get_gpu_target["apple-m4"]()


def _dump_dir() -> Path:
    return Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", "."))


def _nvidia_ptx() -> Path:
    return _dump_dir() / "nvidia.ptx"


def _nvidia_ll() -> Path:
    return _dump_dir() / "nvidia.ll"


def _amd_asm() -> Path:
    return _dump_dir() / "amd.s"


def _apple_air() -> Path:
    return _dump_dir() / "apple.air"


def _dump[target: CompilationTarget, dumps: _KernelDumps]() raises:
    # Nested, since test discovery compiles module-level functions for the
    # host.
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    _dump_forms[
        kernel,
        target=target,
        compile_options=target.default_compile_options(),
        link_options="",
        dumps=dumps,
    ]()


def _describe[path: _DumpPath]() -> String:
    """Returns the path `path` names, or `off` when it asks for no dump."""
    comptime if path.isa[StaticString]():
        return String(path.unsafe_get[StaticString]())
    elif path.isa[Bool]():
        return "on" if path.unsafe_get[Bool]() else "off"
    else:
        return "other"


def _assert_contains(path: Path, marker: StaticString) raises:
    var text = path.read_text()
    assert_true(marker in text, String(t"no `{marker}` in {path}:\n{text}"))


def test_nvidia_vendor_ir_is_ptx() raises:
    _dump[_NVIDIA, _KernelDumps(vendor_ir=_nvidia_ptx, llvm=_nvidia_ll)]()
    _assert_contains(_nvidia_ptx(), ".visible .entry")
    _assert_contains(_nvidia_ll(), "define ")


def test_amd_assembly_is_amdgcn() raises:
    _dump[_AMD, _KernelDumps(asm=_amd_asm)]()
    _assert_contains(_amd_asm(), ".amdgcn_target")


def test_apple_vendor_ir_is_air() raises:
    # Only macOS hosts are known to emit AIR as text.
    comptime if CompilationTarget.is_macos():
        _dump[_APPLE, _KernelDumps(vendor_ir=_apple_air)]()
        _assert_contains(_apple_air(), 'target triple = "air64-apple')


def test_percent_is_the_module_name_of_the_asm_compile() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    _dump_forms[
        kernel,
        target=_AMD,
        compile_options=_AMD.default_compile_options(),
        link_options="",
        dumps=_KernelDumps(llvm=StaticString("./%.percent.ll")),
    ]()
    var module_name = _compile_code[
        kernel,
        emission_kind=.asm,
        target=_AMD,
        compile_options=_AMD.default_compile_options(),
    ]().module_name
    _assert_contains(Path(String(t"./{module_name}.percent.ll")), "define ")


def test_options_select_forms() raises:
    comptime nvidia = _KernelDumps.from_options[
        _NVIDIA,
        dump_asm=StaticString("a"),
        dump_llvm=StaticString("l"),
        dump_sass=StaticString("s"),
        ptxas_info_verbose=False,
    ]()
    assert_equal(_describe[nvidia.asm](), "s")
    assert_equal(_describe[nvidia.vendor_ir](), "a")
    assert_equal(_describe[nvidia.llvm](), "l")

    comptime amd = _KernelDumps.from_options[
        _AMD,
        dump_asm=StaticString("a"),
        dump_llvm=False,
        dump_sass=False,
        ptxas_info_verbose=False,
    ]()
    assert_equal(_describe[amd.asm](), "a")
    assert_equal(_describe[amd.vendor_ir](), "off")

    comptime apple = _KernelDumps.from_options[
        _APPLE,
        dump_asm=StaticString("a"),
        dump_llvm=False,
        dump_sass=False,
        ptxas_info_verbose=False,
    ]()
    assert_equal(_describe[apple.asm](), "off")
    assert_equal(_describe[apple.vendor_ir](), "a")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
