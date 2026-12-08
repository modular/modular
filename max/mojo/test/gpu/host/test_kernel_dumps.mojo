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
"""Tests that `compile_function`, `enqueue_function` and `enqueue_closure`
write the dumps they are asked for, on the legacy and the HAL
`DeviceContext`. `test_dump_forms.mojo` covers which form each dump writes."""

from std.os import getenv
from std.pathlib import Path
from std.testing import TestSuite, assert_true

from max.gpu import thread_idx
from max.gpu.host import DeviceContext


def _dump_dir() -> Path:
    return Path(getenv("TEST_UNDECLARED_OUTPUTS_DIR", "."))


def _function_llvm() -> Path:
    return _dump_dir() / "compile_function.ll"


def _launch_llvm() -> Path:
    return _dump_dir() / "enqueue_function.ll"


def _closure_llvm() -> Path:
    return _dump_dir() / "enqueue_closure.ll"


def _assert_is_llvm(path: Path) raises:
    var text = path.read_text()
    assert_true("define " in text, String(t"no function in {path}:\n{text}"))


def test_compile_function_dumps() raises:
    def kernel[x_origin: MutOrigin](x: Pointer[Int, x_origin]):
        x[unsafe_offset=0] = thread_idx.x

    with DeviceContext() as ctx:
        _ = ctx.compile_function[
            kernel[MutUntrackedOrigin], dump_llvm=_function_llvm
        ]()
    _assert_is_llvm(_function_llvm())


def test_enqueue_function_dumps() raises:
    def kernel[x_origin: MutOrigin](x: MutPointer[Int32, x_origin]):
        x[unsafe_offset=0] = Int32(thread_idx.x)

    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[.int32](1)
        ctx.enqueue_function[kernel[origin_of(buf)], dump_llvm=_launch_llvm](
            buf, grid_dim=1, block_dim=1
        )
        ctx.synchronize()
    _assert_is_llvm(_launch_llvm())


def test_enqueue_closure_dumps() raises:
    var scale = Int32(3)

    def kernel() {var scale}:
        _ = scale * Int32(thread_idx.x)

    with DeviceContext() as ctx:
        ctx.enqueue_closure[dump_llvm=_closure_llvm](
            kernel, grid_dim=1, block_dim=1
        )
        ctx.synchronize()
    _assert_is_llvm(_closure_llvm())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
