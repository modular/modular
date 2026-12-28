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

"""Loads two kernels that share a name but not a body on one context of the
neo dragonfly plugin, as two graphs in one process can, and runs each."""

from std.os import getenv
from std.testing import assert_equal, assert_true

from max._driver.max_license.hal import Driver
from max._driver.max_license.hal.kernel_args import UntypedKernelArgsSpan

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.hal.launch import (
    dragonfly_execute,
    slot_to,
)
from qaic_max.hal.extensions import DragonflyLaunch

comptime NUM_WORDS = 64
# Both kernel builds define it, adding different steps.
comptime SHARED_NAME = "add_kernel_step_under_a_shared_long_name"


def _read_kernel(env_var: String) raises -> List[UInt8]:
    var path = getenv(env_var)
    assert_true(Bool(path), env_var + " is not set")
    return open(path, "r").read_bytes()


def main() raises:
    var plugin_spec = getenv("DRAGONFLY_HAL_DRIVER_PLUGIN")
    assert_true(Bool(plugin_spec), "DRAGONFLY_HAL_DRIVER_PLUGIN is not set")
    var step1 = _read_kernel("DRAGONFLY_TEST_KERNEL")
    var step2 = _read_kernel("DRAGONFLY_TEST_KERNEL_STEP2")

    var driver = Driver.create(plugin_spec)
    var device = driver[].get_device[0, default_qaic_accelerator()]()
    var ctx = device[].get_context()
    var bundle1 = ctx[].load_bundle(StringSpan(unsafe_from_utf8=Span(step1)))
    var bundle2 = ctx[].load_bundle(StringSpan(unsafe_from_utf8=Span(step2)))
    var add1 = ctx[].load_function(bundle1, SHARED_NAME)
    var add2 = ctx[].load_function(bundle2, SHARED_NAME)

    var src = ctx[].alloc_sync(UInt64(NUM_WORDS * 4))
    var dst = ctx[].alloc_sync(UInt64(NUM_WORDS * 4))
    var queue = ctx[].create_queue()
    queue.set_memory(src.view(), UInt8(0x07))
    var dst_address = ctx[].memory_get_address(dst)
    var src_address = ctx[].memory_get_address(src)
    var args = [slot_to(dst_address), slot_to(src_address)]
    var arg_sizes = [UInt64(8), UInt64(8)]
    var launch = DragonflyLaunch(core_mask=0b1, thread_mask=0b1)
    var words = List[UInt32](length=NUM_WORDS, fill=0)
    for step in range(1, 3):
        queue.set_memory(dst.view(), UInt8(0))
        dragonfly_execute(
            queue,
            add1 if step == 1 else add2,
            launch,
            UntypedKernelArgsSpan(args.ptr(), arg_sizes.ptr(), 2),
        )
        queue.copy_from_device(
            words.unsafe_ptr().unsafe_bitcast[UInt8](), dst.view()
        )
        queue.synchronize()
        assert_equal(words[0], UInt32(0x07070707 + step))
    # The slots don't track what they point at.
    _ = dst_address
    _ = src_address

    # Unloading a bundle needs the context, which the bundle doesn't keep
    # alive.
    ctx[].unload_function(add1)
    ctx[].unload_function(add2)
    _ = bundle1^
    _ = bundle2^
    ctx[].free_sync(src^)
    ctx[].free_sync(dst^)
