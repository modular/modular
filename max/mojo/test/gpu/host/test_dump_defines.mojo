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
# Built with `-D DUMP_GPU_LLVM=False -D DUMP_GPU_ASM=./define.s`: the first
# overrides a requested dump, the second turns on one nothing requested.
"""Tests that the `DUMP_GPU_*` defines override the requested dumps. The
target is named, so no GPU is needed."""

from std.os import getenv, remove
from std.pathlib import Path
from std.sys import get_defined_bool, get_defined_string
from std.testing import TestSuite, assert_false, assert_true

from max.gpu import thread_idx
from max.gpu.host._dump import _dump_forms, _KernelDumps
from max.gpu.host.info import get_gpu_target

comptime _AMD = get_gpu_target["gfx942"]()


def _llvm_path() -> Path:
    return Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")) / "overridden.ll"


def _dump[dumps: _KernelDumps]() raises:
    # Nested, since test discovery compiles module-level functions for the
    # host.
    def kernel(x: Pointer[Int, MutUntrackedOrigin]):
        x[unsafe_offset=0] = thread_idx.x

    _dump_forms[
        kernel,
        target=_AMD,
        compile_options=_AMD.default_compile_options(),
        link_options="",
        dumps=dumps,
    ]("module")


def test_define_overrides_a_requested_dump() raises:
    comptime assert not get_defined_bool[
        "DUMP_GPU_LLVM", True
    ](), "build this test with `-D DUMP_GPU_LLVM=False`"
    _dump[_KernelDumps(llvm=_llvm_path)]()
    assert_false(_llvm_path().exists(), "DUMP_GPU_LLVM=False did not apply")


def test_define_turns_on_a_dump() raises:
    comptime asm_path = get_defined_string["DUMP_GPU_ASM", ""]()
    comptime assert (
        asm_path == "./define.s"
    ), "build this test with `-D DUMP_GPU_ASM=./define.s`"
    if Path(asm_path).exists():
        remove(asm_path)
    _dump[_KernelDumps()]()
    assert_true(
        ".amdgcn_target" in Path(asm_path).read_text(),
        "DUMP_GPU_ASM did not apply",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
