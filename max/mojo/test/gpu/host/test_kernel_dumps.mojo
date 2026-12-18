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
# Built with `-D DUMP_GPU_LLVM=./launch.ll`.
"""Tests that `compile_function`, `enqueue_function` and `enqueue_closure`
write the dumps the `DUMP_GPU_*` defines ask for, on the legacy and the HAL
`DeviceContext`. `test_dump_defines.mojo` covers how a define overrides a
dump."""

from std.os import remove
from std.pathlib import Path
from std.sys import get_defined_string
from std.testing import TestSuite, assert_true

from max.gpu import thread_idx
from max.gpu.host import DeviceContext

comptime _LLVM = get_defined_string["DUMP_GPU_LLVM", ""]()


def _clear_dump() raises:
    comptime assert (
        _LLVM == "./launch.ll"
    ), "build this test with `-D DUMP_GPU_LLVM=./launch.ll`"
    if Path(_LLVM).exists():
        remove(_LLVM)


def _assert_dumped() raises:
    var text = Path(_LLVM).read_text()
    assert_true("define " in text, String(t"no function in {_LLVM}:\n{text}"))


def test_compile_function_dumps() raises:
    def kernel[x_origin: MutOrigin](x: Pointer[Int, x_origin]):
        x.unsafe_offset(0)[] = thread_idx.x

    with DeviceContext() as ctx:
        _clear_dump()
        _ = ctx.compile_function[kernel[MutUnsafeUntrackedOrigin]]()
    _assert_dumped()


def test_enqueue_function_dumps() raises:
    def kernel[x_origin: MutOrigin](x: MutPointer[Int32, x_origin]):
        x.unsafe_offset(0)[] = Int32(thread_idx.x)

    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[.int32](1)
        _clear_dump()
        ctx.enqueue_function[kernel[origin_of(buf)]](
            buf, grid_dim=1, block_dim=1
        )
        ctx.synchronize()
    _assert_dumped()


def test_enqueue_closure_dumps() raises:
    var scale = Int32(3)

    def kernel() {var scale}:
        _ = scale * Int32(thread_idx.x)

    with DeviceContext() as ctx:
        _clear_dump()
        ctx.enqueue_closure(kernel, grid_dim=1, block_dim=1)
        ctx.synchronize()
    _assert_dumped()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
