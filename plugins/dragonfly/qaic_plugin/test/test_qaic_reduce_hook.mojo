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
"""Tests the `reduce_generator_fn` plugin hook with runtime and static shapes.

Each kernel calls the hook directly from one NPU worker, so the hook's
signature and its shape `Coord` are checked against the plugin's
implementation even though no shipped kernel reaches the hook yet.
"""

from std._plugin import CurrentPlugin
from std.testing import TestSuite, assert_almost_equal
from std.utils.coord import Coord, Idx
from std.utils.index import StaticTuple

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_std.target import npu_global_idx

from qaic_test_utils import alloc_sequential, compile_and_run_reduction


def hook_sum_kernel[
    size: Int, static_shape: Bool
](
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Sums input[0..size] into output[0] through the plugin reduce hook."""
    if Int(npu_global_idx()) != 0:
        return

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def input_fn[
        dtype: DType, width: Int
    ](indices: Coord) {var input} -> SIMD[dtype, width]:
        return input.unsafe_load[width=width](Int(indices[0]))._refine[dtype]()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def output_fn[
        dtype: DType, width: SIMDLength
    ](indices: Coord, val: StaticTuple[SIMD[dtype, width], 1]) {var output}:
        output.unsafe_offset(0)[] = val[0][0].cast[DType.float32]()

    @inline(.always)
    def reduce_fn[
        ty: DType, width: SIMDLength, reduction_idx: Int
    ](lhs: SIMD[ty, width], rhs: SIMD[ty, width]) -> SIMD[ty, width]:
        return lhs + rhs

    var init = StaticTuple[Float32, 1](Float32(0))

    comptime if case .some(reduce_hook) = CurrentPlugin.reduce_generator_fn:
        comptime if static_shape:
            reduce_hook[1, DType.float32](
                Coord(Idx[size]), init, 0, input_fn, output_fn, reduce_fn
            )
        else:
            reduce_hook[1, DType.float32](
                Coord(size), init, 0, input_fn, output_fn, reduce_fn
            )
    else:
        comptime assert False, "the plugin must set `reduce_generator_fn`"


def _run_hook_sum[static_shape: Bool]() raises:
    # 100 leaves a tail after the SIMD loop.
    comptime n = 100
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = alloc_sequential[.float32](n, start=1)
    var output = compile_and_run_reduction[hook_sum_kernel[n, static_shape]](
        ctx, input_host.unsafe_ptr(), n
    )

    # sum(1..100) = 100 * 101 / 2 = 5050.0
    assert_almost_equal(output[0], Float32(5050.0))


def test_reduce_hook_runtime_shape() raises:
    _run_hook_sum[static_shape=False]()


def test_reduce_hook_static_shape() raises:
    _run_hook_sum[static_shape=True]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
