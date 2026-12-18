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
"""Tests that `dump_kernel` writes the forms it is asked for. The targets are
named, so no GPU is needed."""

from std.compile import compile_info
from std.os import getenv
from std.pathlib import Path
from std.sys import get_defined_bool
from std.testing import TestSuite, assert_true

from max.gpu import thread_idx
from max.gpu.host import dump_kernel
from max.gpu.host.info import get_gpu_target

comptime _NVIDIA = get_gpu_target["sm_90a"]()
comptime _AMD = get_gpu_target["gfx942"]()


def _dump_dir() -> Path:
    return Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", "."))


def _nvidia_asm() -> Path:
    return _dump_dir() / "nvidia.ptx"


def _amd_asm() -> Path:
    return _dump_dir() / "amd.s"


def _amd_llvm() -> Path:
    return _dump_dir() / "amd.ll"


def _module_named_llvm() -> Path:
    return _dump_dir() / "%.ll"


def _assert_contains(path: Path, marker: StaticString) raises:
    var text = path.read_text()
    assert_true(marker in text, String(t"no `{marker}` in {path}:\n{text}"))


# Kernels are nested, since test discovery compiles module-level functions for
# the host.


def test_dumps_each_requested_form() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    dump_kernel[kernel, target=_AMD, asm=_amd_asm, llvm=_amd_llvm]()
    _assert_contains(_amd_asm(), ".amdgcn_target")
    _assert_contains(_amd_llvm(), "define ")


def test_nvidia_asm_is_ptx() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    dump_kernel[kernel, target=_NVIDIA, asm=_nvidia_asm]()
    _assert_contains(_nvidia_asm(), ".visible .entry")


def test_path_names_the_module() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    dump_kernel[kernel, target=_AMD, llvm=_module_named_llvm]()
    var module_name = compile_info[kernel, target=_AMD]().module_name
    _assert_contains(_dump_dir() / String(t"{module_name}.ll"), "define ")


def test_a_dump_behind_an_unset_define_compiles() raises:
    def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = thread_idx.x

    dump_kernel[
        kernel,
        target=_AMD,
        llvm=get_defined_bool["DUMP_TEST_DUMP_KERNEL_UNSET"](),
    ]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
