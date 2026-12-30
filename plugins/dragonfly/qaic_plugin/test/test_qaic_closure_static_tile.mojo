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
"""Test: closure capturing a static TileTensor.

Static TileTensors have all compile-time layout dimensions, so the struct
is exactly one pointer in size on each target (8 B host, 4 B Hexagon).
The host serializer detects this via `looks_like_static_tile_tensor` and
emits a single FAM slot for the pointer; the device wrapper patches the
field with the device address.

Launches single-threaded (`num_cores=1, thread_mask=1`) so the
non-idempotent in-place scaling produces a deterministic result without
races.
"""

from common import print_separator, print_test_header

from std.testing import TestSuite, assert_equal

from layout import TileTensor
from layout.layout import row_major

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extend DeviceContext


comptime N: Int = 16


def test_qaic_closure_static_tile() raises:
    print_test_header("QAIC closure capturing a static TileTensor")
    print()

    var ctx = DeviceContext.qaic()
    var dev = ctx.enqueue_create_buffer[.float32](N)

    var host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = host^

    var tile = TileTensor(dev, row_major[1, N]()).as_unsafe_any_origin()
    var scale: Float32 = 3.0

    @__allow_legacy_any_origin_fields
    def kernel() {var tile, var scale}:
        for i in range(N):
            tile[0, i] = tile[0, i] * scale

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

    var out = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out, dev)
    ctx.synchronize()

    var errors = 0
    for i in range(N):
        var expected = Float32(i + 1) * scale
        if abs(out[i] - expected) > 0.001:
            errors += 1
            if errors <= 5:
                print(
                    "FAIL at",
                    i,
                    ": expected",
                    expected,
                    "got",
                    out[i],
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
