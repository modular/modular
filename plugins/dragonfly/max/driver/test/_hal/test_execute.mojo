# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Launches kernels through the dragonfly launch extension
(`M_driver_dragonfly_queue_execute`) on the neo dragonfly plugin."""

from std.sys.info import CompilationTarget
from std.os import getenv
from std.testing import assert_equal, assert_true

from max._driver.max_license.hal import Driver
from max._driver.max_license.hal.buffer import Buffer
from max._driver.max_license.hal.kernel_args import UntypedKernelArgsSpan
from max._driver.max_license.hal.plugin import FunctionHandle
from max._driver.max_license.hal.queue import Queue

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.hal.launch import (
    Slot,
    dragonfly_execute,
    slot_to,
)
from qaic_max.hal.extensions import DragonflyArgKind, DragonflyLaunch

comptime NUM_WORDS = 64
# `increment` of a word whose bytes are all 0x07.
comptime RAN: UInt32 = 0x07070708
comptime Slots = List[Slot]


def _read[
    target: CompilationTarget
](queue: Queue[target], buf: Buffer[target]) raises -> List[UInt32]:
    var words = List[UInt32](length=NUM_WORDS, fill=0)
    queue.copy_from_device(
        words.unsafe_ptr().unsafe_bitcast[UInt8](), buf.view()
    )
    queue.synchronize()
    return words^


def _increment[
    target: CompilationTarget
](
    queue: Queue[target],
    func: FunctionHandle,
    dst: Buffer[target],
    mut args: Slots,
    launch: DragonflyLaunch,
) raises -> List[UInt32]:
    """Returns `dst` after launching `increment` on `args` as `launch`."""
    queue.set_memory(dst.view(), UInt8(0))
    var arg_sizes = [UInt64(8), UInt64(8)]
    dragonfly_execute(
        queue,
        func,
        launch,
        UntypedKernelArgsSpan(args.unsafe_ptr(), arg_sizes.ptr(), 2),
    )
    return _read(queue, dst)


def main() raises:
    var plugin_spec = getenv("DRAGONFLY_HAL_DRIVER_PLUGIN")
    var kernel_path = getenv("DRAGONFLY_TEST_KERNEL")
    assert_true(Bool(plugin_spec), "DRAGONFLY_HAL_DRIVER_PLUGIN is not set")
    assert_true(Bool(kernel_path), "DRAGONFLY_TEST_KERNEL is not set")

    var driver = Driver.create(plugin_spec)
    var device = driver[].get_device[0, default_qaic_accelerator()]()
    var ctx = device[].get_context()
    var kernel = open(kernel_path, "r").read_bytes()
    var bundle = ctx[].load_bundle(StringSpan(unsafe_from_utf8=Span(kernel)))
    var func = ctx[].load_function(bundle, "increment")
    var src = ctx[].alloc_sync(UInt64(NUM_WORDS * 4))
    var dst = ctx[].alloc_sync(UInt64(NUM_WORDS * 4))
    var queue = ctx[].create_queue()
    queue.set_memory(src.view(), UInt8(0x07))
    var dst_address = ctx[].memory_get_address(dst)
    var src_address = ctx[].memory_get_address(src)
    var args: Slots = [slot_to(dst_address), slot_to(src_address)]

    # Every thread of cores 0 and 1.
    var words = _increment(
        queue, func, dst, args, DragonflyLaunch(core_mask=0b11)
    )
    assert_equal(words[0], RAN)
    assert_equal(words[1], RAN)
    assert_equal(words[2], 0)

    words = _increment(
        queue, func, dst, args, DragonflyLaunch(core_mask=0b11, thread_mask=0b1)
    )
    assert_equal(words[0], RAN)
    assert_equal(words[1], RAN)
    assert_equal(words[2], 0)

    # Threads 0 and 1 of core 0 and thread 0 of core 2.
    var core_thread_masks = [UInt32(0b11), UInt32(0b1)]
    var per_core = DragonflyLaunch(core_mask=0b101).with_core_thread_masks(
        core_thread_masks.ptr()
    )
    words = _increment(queue, func, dst, args, per_core)
    assert_equal(words[0], RAN)
    assert_equal(words[1], 0)
    assert_equal(words[2], RAN)

    # Word 1 of `dst` through an interior address.
    var interior_address = dst_address + 4
    var interior_args: Slots = [slot_to(interior_address), slot_to(src_address)]
    words = _increment(
        queue,
        func,
        dst,
        interior_args,
        DragonflyLaunch(core_mask=0b1, thread_mask=0b1),
    )
    assert_equal(words[0], 0)
    assert_equal(words[1], RAN)

    var increment_by = ctx[].load_function(bundle, "increment_by")
    var step = UInt32(3)
    var step_args: Slots = [
        slot_to(dst_address),
        slot_to(src_address),
        slot_to(step),
    ]
    var step_sizes = [UInt64(8), UInt64(8), UInt64(4)]
    var step_kinds = [
        DragonflyArgKind.BUFFER,
        DragonflyArgKind.BUFFER,
        DragonflyArgKind.INLINE,
    ]
    var step_launch = DragonflyLaunch(
        core_mask=0b1, thread_mask=0b1
    ).with_arg_kinds(step_kinds.ptr())
    var stream = ctx[].create_stream()
    stream.set_memory(dst.view(), UInt8(0))
    dragonfly_execute(
        stream,
        increment_by,
        step_launch,
        UntypedKernelArgsSpan(step_args.unsafe_ptr(), step_sizes.ptr(), 3),
    )
    stream.copy_from_device(
        words.unsafe_ptr().unsafe_bitcast[UInt8](), dst.view()
    )
    stream.synchronize()
    assert_equal(words[0], 0x0707070A)
    assert_equal(words[1], 0)
    # The slots and launch configs don't track what they point at.
    _ = dst_address
    _ = src_address
    _ = interior_address
    _ = step

    # Unloading the bundle needs the context, which the bundle doesn't keep
    # alive, and it must outlive every launch of `func`.
    ctx[].unload_function(increment_by)
    ctx[].unload_function(func)
    _ = bundle^
    ctx[].free_sync(src^)
    ctx[].free_sync(dst^)
