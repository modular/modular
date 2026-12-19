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
# Built with `-D DUMP_ACCEL=ALL -D DUMP_ACCEL_FORMS=llvm
# -D DUMP_ACCEL_PATH=./launch_dumps/%`.
"""Tests that each way to launch a kernel dumps it under `DUMP_ACCEL=ALL`, on
the legacy and the HAL `DeviceContext`, and that `dump_kernel` dumps the
kernel of a compiled `DeviceFunction`."""

from std.os import listdir, makedirs
from std.pathlib import Path
from std.reflection import get_function_name
from std.sys import get_defined_string
from std.testing import TestSuite, assert_equal, assert_true

from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max.gpu import thread_idx
from max.gpu.host import DeviceContext, GridBlockLaunchConfig, dump_kernel
from max.gpu.host._dump import _dump_tag

comptime _DIR = "./launch_dumps"


def _dump_dir() raises -> Path:
    comptime assert (
        get_defined_string["DUMP_ACCEL_PATH", ""]() == "./launch_dumps/%"
    ), "build this test with the defines in its BUILD rule"
    if not Path(_DIR).exists():
        makedirs(_DIR)
    return Path(_DIR)


def _dump_of[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *declared_arg_types) thin -> ret_type,
](name: StringSpan) raises -> Path:
    """Returns the file a launch of `func` dumps to, which `name` starts."""
    var tag = _dump_tag[func]()
    assert_true(tag.startswith(String(name, ".")), tag)
    return Path(_DIR) / String(tag, ".ll")


def _assert_is_llvm(path: Path) raises:
    var text = path.read_text()
    assert_true("define " in text, String(t"no function in {path}:\n{text}"))


def _dumps() raises -> List[String]:
    return listdir(_dump_dir())


# Kernels are nested, since test discovery compiles module-level functions for
# the host. Each has its own name, so each dumps to its own file.


def test_compile_function_dumps() raises:
    def compiled():
        _ = thread_idx.x

    _ = _dump_dir()
    with DeviceContext() as ctx:
        _ = ctx.compile_function[compiled]()
    _assert_is_llvm(_dump_of[compiled]("compiled"))


def test_enqueue_function_dumps() raises:
    def enqueued():
        _ = thread_idx.x + 1

    _ = _dump_dir()
    with DeviceContext() as ctx:
        ctx.enqueue_function[enqueued](grid_dim=1, block_dim=1)
        ctx.synchronize()
    _assert_is_llvm(_dump_of[enqueued]("enqueued"))


def test_stream_enqueue_function_dumps() raises:
    def streamed():
        _ = thread_idx.x + 2

    # Only the HAL `DeviceStream` launches with an execution config.
    comptime if not use_legacy_backend():
        _ = _dump_dir()
        with DeviceContext() as ctx:
            ctx.stream().enqueue_function[streamed](
                GridBlockLaunchConfig(grid_dim=1, block_dim=1)
            )
            ctx.synchronize()
        _assert_is_llvm(_dump_of[streamed]("streamed"))


def test_queue_compile_and_execute_dumps() raises:
    def executed():
        _ = thread_idx.x + 3

    comptime if not use_legacy_backend():
        _ = _dump_dir()
        with DeviceContext() as ctx:
            ctx._impl._stream[]._queue.compile_and_execute[executed](
                execution_config=GridBlockLaunchConfig(grid_dim=1, block_dim=1)
            )
            ctx.synchronize()
        _assert_is_llvm(_dump_of[executed]("executed"))


def test_enqueue_closure_dumps() raises:
    var scale = Int32(3)

    def closure() {var scale}:
        _ = scale * Int32(thread_idx.x)

    var before = len(_dumps())
    with DeviceContext() as ctx:
        ctx.enqueue_closure(closure, grid_dim=1, block_dim=1)
        ctx.synchronize()
    assert_equal(len(_dumps()), before + 1, "the closure did not dump")


def test_dump_kernel_dumps_a_device_function() raises:
    def compiled_function(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
        x.unsafe_offset(0)[] = 861

    var dump = Path(String(_dump_dir() / "device_function", ".ll"))
    with DeviceContext() as ctx:
        dump_kernel(
            ctx.compile_function[compiled_function](),
            _dump_dir() / "device_function",
        )
    _assert_is_llvm(dump)
    assert_true("861" in dump.read_text(), "not the kernel's IR")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
