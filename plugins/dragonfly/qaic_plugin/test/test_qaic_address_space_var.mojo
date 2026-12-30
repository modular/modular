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
"""Test a `var` declared in VTCM with `@__address_space(.shared)`.

To run (requires QAIC hardware):
    mojo test_qaic_address_space_var.mojo
"""

from std.testing import TestSuite, assert_equal
from common import print_test_header

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import npu_barrier, npu_thread_idx
from qaic_max.qshim import qshim_create_thread_sync_point

comptime NUM_CORES: Int = 1
comptime NUM_THREADS: Int = 4
comptime THREAD_MASK: Int = (1 << NUM_THREADS) - 1


def shared_var_broadcast(output: Pointer[Int32, MutUnsafeUntrackedOrigin]):
    """Thread 0 writes the shared variable; every thread reads it back."""
    @__address_space(.shared)
    var value = Array[Int32, 1](uninitialized=True)
    var sync = qshim_create_thread_sync_point[Int32(THREAD_MASK)]()
    if npu_thread_idx() == 0:
        value[0] = 42
    _ = npu_barrier(sync)
    output.unsafe_store(Int(npu_thread_idx()), value[0])


def test_shared_var_is_visible_to_all_threads() raises:
    print_test_header("QAIC shared var")

    var ctx = DeviceContext.qaic(device_id=0)
    var out_buf = ctx.enqueue_create_buffer[.int32](NUM_THREADS)

    var k = ctx.compile_function[shared_var_broadcast]()
    ctx.enqueue_function(
        k,
        out_buf,
        grid_dim=Dim(NUM_CORES),
        block_dim=Dim(THREAD_MASK),
    )

    var out_host = List(length=NUM_THREADS, fill=Int32(0))
    ctx.enqueue_copy(out_host, out_buf)
    ctx.synchronize()

    for i in range(NUM_THREADS):
        assert_equal(out_host[i], 42, msg=String("thread ", i))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
