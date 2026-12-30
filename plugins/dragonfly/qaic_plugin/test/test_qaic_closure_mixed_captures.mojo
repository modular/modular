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
"""Test: closure capturing a heterogeneous mix of types.

Captures: `{Pointer, Float32, static-TileTensor, Int32}` —
interleaves the three FAM-slot kinds (pointer / scalar / static-tile)
plus a second scalar to validate per-field FAM-slot ordering and that
the host-vs-device offset maps stay in sync across capture types.

Launches single-threaded; in-place writes are non-idempotent under
multiple threads.
"""

from common import print_separator, print_test_header

from std.testing import TestSuite, assert_equal

from layout import TileTensor
from layout.layout import row_major

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extend DeviceContext


comptime N: Int = 8


def test_qaic_closure_mixed_captures() raises:
    print_test_header("QAIC closure with mixed-type captures")
    print()

    var ctx = DeviceContext.qaic()
    var ptr_dev = ctx.enqueue_create_buffer[.float32](N)
    var tile_dev = ctx.enqueue_create_buffer[.float32](N)

    var host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    ctx.enqueue_copy(ptr_dev, host)
    ctx.enqueue_copy(tile_dev, host)
    ctx.synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = host^

    var ptr = ptr_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var add_offset: Float32 = 100.0
    var tile = TileTensor(tile_dev, row_major[1, N]()).as_unsafe_any_origin()
    var multiplier: Int32 = 7

    @__allow_legacy_any_origin_fields
    def kernel() {var ptr, var add_offset, var tile, var multiplier}:
        for i in range(N):
            ptr.unsafe_offset(i)[] = ptr.unsafe_offset(i)[] + add_offset
            tile[0, i] = tile[0, i] * Float32(multiplier)

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func,
        kernel,
        grid_dim=Dim(1),
        block_dim=Dim(1),
        num_cores=1,
        thread_mask=1,
    )
    ctx.synchronize()

    var out_ptr = List(length=N, fill=Float32(0))
    var out_tile = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_ptr, ptr_dev)
    ctx.enqueue_copy(out_tile, tile_dev)
    ctx.synchronize()

    var errors = 0
    for i in range(N):
        var expected_ptr = Float32(i + 1) + add_offset
        var expected_tile = Float32(i + 1) * Float32(multiplier)
        if abs(out_ptr[i] - expected_ptr) > 0.001:
            errors += 1
            if errors <= 5:
                print(
                    "FAIL ptr[",
                    i,
                    "]: expected",
                    expected_ptr,
                    "got",
                    out_ptr[i],
                )
        if abs(out_tile[i] - expected_tile) > 0.001:
            errors += 1
            if errors <= 5:
                print(
                    "FAIL tile[",
                    i,
                    "]: expected",
                    expected_tile,
                    "got",
                    out_tile[i],
                )

    print_separator()
    if errors == 0:
        print("TEST PASSED")
    else:
        print("TEST FAILED:", errors, "errors")
    print_separator()

    assert_equal(errors, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
