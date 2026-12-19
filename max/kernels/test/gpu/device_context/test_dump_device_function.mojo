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
# Built with `-D DUMP_ACCEL=TRUE -D DUMP_ACCEL_FORMS=llvm`.
"""Tests that `dump_kernel` dumps the kernel of a compiled `DeviceFunction`,
including one compiled with options of its own."""

from std.os import getenv
from std.pathlib import Path
from std.sys.info import CompilationTarget
from std.testing import TestSuite, assert_true

from max.gpu.host import DeviceContext, dump_kernel
from max.gpu.host._dump import _dump_tag


def _stem(name: StringSpan) -> Path:
    return Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")) / name


def _other_options[target: CompilationTarget]() -> StaticString:
    """Returns compile options other than `target`'s defaults, or the defaults
    when no other option is known to be valid for `target`.

    NVIDIA targets need their default `target-abi=shortptr`: without it the
    module's data layout no longer matches the target's.
    """
    comptime if target.is_amd_gpu():
        return "amdgpu-igrouplp-exact-solver=true"
    else:
        return target.default_compile_options()


# Kernels are nested, since test discovery compiles module-level functions for
# the host.


def test_dumps_the_compiled_kernel() raises:
    def kernel(x: Pointer[Int, MutUntrackedOrigin]):
        x.unsafe_offset(0)[] = 861

    var stem = String(_stem("device_function"))
    with DeviceContext() as ctx:
        dump_kernel(ctx.compile_function[kernel](), stem)

    var text = Path(stem + ".ll").read_text()
    assert_true("define " in text, String(t"no function in:\n{text}"))
    assert_true("861" in text, String(t"not the kernel's IR:\n{text}"))


def test_dumps_a_function_compiled_with_its_own_options() raises:
    def kernel(x: Pointer[Int, MutUntrackedOrigin]):
        x.unsafe_offset(0)[] = 862

    with DeviceContext() as ctx:
        comptime target = type_of(ctx).target
        comptime options = _other_options[target]()
        dump_kernel(
            ctx.compile_function[kernel, compile_options=options](),
            _stem("options_%"),
        )
        var tag = _dump_tag[kernel, target=target, compile_options=options]()
        var dump = String(_stem(String("options_", tag, ".ll")))
        assert_true(Path(dump).exists(), String(t"no dump at {dump}"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
