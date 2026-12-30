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
"""QAIC reduction tests: hand-written reductions fanned out over NPU workers.

Each kernel reduces its own `npu_work_range` chunk into a partial written to
`output[npu_global_idx()]`, and the host combines the partials. So what these
cases cover is the work-range split and the per-worker partial write, once per
operator and once per alignment, not any stdlib reduction — nothing here calls
`std.algorithm.reduce`.

Sizes are chosen so 128 divides evenly across the workers and 100 does not,
which is what exercises the ragged tail and the empty-chunk guard the min and
max kernels carry.

To run (requires QAIC hardware):
    mojo test_qaic_reductions.mojo
"""

from std.math import min, max
from std.testing import TestSuite, assert_almost_equal

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import npu_work_range, npu_global_idx

from qaic_test_utils import (
    alloc_sequential,
    compile_and_run_parallel_reduction,
    MAX_NPU_WORKERS,
)

# Fill values for the partial slots no worker wrote, passed to both the
# reduction runner and the matching host combine so the two cannot drift.
comptime POS_SENTINEL = Float32(1e38)
comptime NEG_SENTINEL = Float32(-1e38)


# ===-----------------------------------------------------------------------===#
# Kernels
# ===-----------------------------------------------------------------------===#


def sum_kernel[
    size: Int
](
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Parallel sum: each worker sums its chunk of input[0..size]."""
    var (start, end) = npu_work_range(size)
    var partial = Float32(0.0)
    for i in range(start, end):
        partial += input.unsafe_offset(i)[]
    output.unsafe_offset(Int(npu_global_idx()))[] = partial


def product_kernel[
    size: Int
](
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Parallel product: each worker multiplies its chunk of input[0..size]."""
    var (start, end) = npu_work_range(size)
    var partial = Float32(1.0)
    for i in range(start, end):
        partial *= input.unsafe_offset(i)[]
    output.unsafe_offset(Int(npu_global_idx()))[] = partial


def any_kernel[
    size: Int
](
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Parallel boolean any: each worker checks its chunk for input[i] > 50."""
    var (start, end) = npu_work_range(size)
    var found = Float32(0.0)
    for i in range(start, end):
        if input.unsafe_offset(i)[] > 50.0:
            found = 1.0
    output.unsafe_offset(Int(npu_global_idx()))[] = found


def all_kernel[
    size: Int
](
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Parallel boolean all: each worker checks its chunk for input[i] >= 0."""
    var (start, end) = npu_work_range(size)
    var all_ok = Float32(1.0)
    for i in range(start, end):
        if input.unsafe_offset(i)[] < 0.0:
            all_ok = 0.0
    output.unsafe_offset(Int(npu_global_idx()))[] = all_ok


def min_kernel[
    size: Int
](
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Parallel min: each worker finds the min of its chunk of input[0..size].
    """
    var (start, end) = npu_work_range(size)
    if start < end:
        var partial = input.unsafe_offset(start)[]
        for i in range(start + 1, end):
            if input.unsafe_offset(i)[] < partial:
                partial = input.unsafe_offset(i)[]
        output.unsafe_offset(Int(npu_global_idx()))[] = partial


def max_kernel[
    size: Int
](
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Parallel max: each worker finds the max of its chunk of input[0..size].
    """
    var (start, end) = npu_work_range(size)
    if start < end:
        var partial = input.unsafe_offset(start)[]
        for i in range(start + 1, end):
            if input.unsafe_offset(i)[] > partial:
                partial = input.unsafe_offset(i)[]
        output.unsafe_offset(Int(npu_global_idx()))[] = partial


# ===-----------------------------------------------------------------------===#
# Host-side combines
# ===-----------------------------------------------------------------------===#


def _combine_sum(partials: ImmPointer[Float32, _]) -> Float32:
    var result = Float32(0.0)
    for i in range(MAX_NPU_WORKERS):
        result += partials.unsafe_offset(i)[]
    return result


def _combine_product(
    partials: ImmPointer[Float32, _],
) -> Float32:
    var result = Float32(1.0)
    for i in range(MAX_NPU_WORKERS):
        result *= partials.unsafe_offset(i)[]
    return result


def _combine_min(
    partials: ImmPointer[Float32, _], identity: Float32
) -> Float32:
    var result = identity
    for i in range(MAX_NPU_WORKERS):
        result = min(result, partials.unsafe_offset(i)[])
    return result


def _combine_max(
    partials: ImmPointer[Float32, _], identity: Float32
) -> Float32:
    var result = identity
    for i in range(MAX_NPU_WORKERS):
        result = max(result, partials.unsafe_offset(i)[])
    return result


def _alloc_descending(n: Int) -> List[Float32]:
    """Allocates input[i] = 50.0 - i, so the tail of the buffer is negative."""
    return List(
        length=n,
        fill_with=lambda (i: Int) -> Float32: Float32(50.0 - Float64(i)),
    )


# ===-----------------------------------------------------------------------===#
# Tests
# ===-----------------------------------------------------------------------===#


def test_sum_aligned() raises:
    """Sums 128 sequential elements, a size that divides evenly."""
    var n = 128
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = alloc_sequential[.float32](n, start=1)
    var partials = compile_and_run_parallel_reduction[sum_kernel[128]](
        ctx, input_host.unsafe_ptr(), n, identity=Float32(0.0)
    )

    # sum(1..128) = 128 * 129 / 2 = 8256.0
    assert_almost_equal(_combine_sum(partials.unsafe_ptr()), Float32(8256.0))


def test_mean_unaligned() raises:
    """Means 100 sequential elements, a size that leaves a ragged tail."""
    var n = 100
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = alloc_sequential[.float32](n, start=1)
    var partials = compile_and_run_parallel_reduction[sum_kernel[100]](
        ctx, input_host.unsafe_ptr(), n, identity=Float32(0.0)
    )

    # mean(1..100) = 5050 / 100 = 50.5
    assert_almost_equal(
        _combine_sum(partials.unsafe_ptr()) / 100.0, Float32(50.5)
    )


def test_product() raises:
    """Multiplies 8 sequential elements, small enough not to overflow."""
    var n = 8
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = alloc_sequential[.float32](n, start=1)
    var partials = compile_and_run_parallel_reduction[product_kernel[8]](
        ctx, input_host.unsafe_ptr(), n, identity=Float32(1.0)
    )

    # 8! = 40320.0
    assert_almost_equal(
        _combine_product(partials.unsafe_ptr()), Float32(40320.0), atol=0.01
    )


def test_any() raises:
    """Checks that some element of input[0..100] exceeds 50."""
    var n = 100
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = alloc_sequential[.float32](n, start=0)
    var partials = compile_and_run_parallel_reduction[any_kernel[100]](
        ctx, input_host.unsafe_ptr(), n, identity=Float32(0.0)
    )

    assert_almost_equal(
        _combine_max(partials.unsafe_ptr(), Float32(0.0)), Float32(1.0)
    )


def test_all() raises:
    """Checks that every element of input[0..100] is non-negative."""
    var n = 100
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = alloc_sequential[.float32](n, start=0)
    var partials = compile_and_run_parallel_reduction[all_kernel[100]](
        ctx, input_host.unsafe_ptr(), n, identity=Float32(1.0)
    )

    assert_almost_equal(
        _combine_min(partials.unsafe_ptr(), Float32(1.0)), Float32(1.0)
    )


def test_min_aligned() raises:
    """Finds the min of 128 positive elements, a size that divides evenly."""
    var n = 128
    var ctx = DeviceContext.qaic(device_id=0)

    # input[i] = i + 10 (10.0, 11.0, ..., 137.0)
    var input_host = alloc_sequential[.float32](n, start=10)
    var partials = compile_and_run_parallel_reduction[min_kernel[128]](
        ctx, input_host.unsafe_ptr(), n, identity=POS_SENTINEL
    )

    assert_almost_equal(
        _combine_min(partials.unsafe_ptr(), POS_SENTINEL), Float32(10.0)
    )


def test_min_unaligned_negatives() raises:
    """Finds the min of 100 elements spanning zero, with a ragged tail."""
    var n = 100
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = _alloc_descending(n)
    var partials = compile_and_run_parallel_reduction[min_kernel[100]](
        ctx, input_host.unsafe_ptr(), n, identity=POS_SENTINEL
    )

    # min(50.0, 49.0, ..., -49.0) = -49.0
    assert_almost_equal(
        _combine_min(partials.unsafe_ptr(), POS_SENTINEL), Float32(-49.0)
    )


def test_max_aligned() raises:
    """Finds the max of 128 positive elements, a size that divides evenly."""
    var n = 128
    var ctx = DeviceContext.qaic(device_id=0)

    # input[i] = i + 10 (10.0, 11.0, ..., 137.0)
    var input_host = alloc_sequential[.float32](n, start=10)
    var partials = compile_and_run_parallel_reduction[max_kernel[128]](
        ctx, input_host.unsafe_ptr(), n, identity=NEG_SENTINEL
    )

    assert_almost_equal(
        _combine_max(partials.unsafe_ptr(), NEG_SENTINEL), Float32(137.0)
    )


def test_max_unaligned_negatives() raises:
    """Finds the max of 100 elements spanning zero, with a ragged tail."""
    var n = 100
    var ctx = DeviceContext.qaic(device_id=0)
    var input_host = _alloc_descending(n)
    var partials = compile_and_run_parallel_reduction[max_kernel[100]](
        ctx, input_host.unsafe_ptr(), n, identity=NEG_SENTINEL
    )

    # max(50.0, 49.0, ..., -49.0) = 50.0
    assert_almost_equal(
        _combine_max(partials.unsafe_ptr(), NEG_SENTINEL), Float32(50.0)
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
