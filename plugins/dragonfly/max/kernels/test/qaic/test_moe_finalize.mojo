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
#
# Device tests of `finalize_kernel`, the device body of dragonfly's `moe.finalize`,
# and host tests of the shapes the op refuses.
#
# Each device case fills `down [seq * top_k, hidden]` and
# `router_weight [seq, top_k]`, shuffles the rows through a random
# `restore_order`, and compares the device output with the builtin's sum:
#
#   out[t, h] = sum_k router_weight[t, k] * down[restore_order[t * K + k], h]
#
# in float32, in ascending k, cast to the output dtype on store. The host
# computes that sum itself, because the builtin kernel runs on a GPU only.
#
# The shapes cover the per-token loop's three paths (scalar only, vector and
# tail, unrolled), a token count the cores don't divide, the gemma4 dims at
# decode and prefill, and a token count that needs more than one VTCM tile on
# a core. The dtype cases keep one of the three dtypes at float32.
#
# The `zero_*` cases zero some router weights and fill those rows with NaN.
# Under expert parallelism the rows of experts a device does not own are never
# written and carry a zero weight, so the kernel must skip a zero-weight term
# rather than add `0 * row`.
#
# Run (remote HW):
#   ./bazelw test --config=remote-ai100 --local_test_jobs=1 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_finalize.mojo.test
from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_equal, assert_raises
from std.utils.numerics import inf, isfinite, nan

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.moe_finalize import (
    finalize_check_dense,
    finalize_check_shapes,
    finalize_kernel,
)
from qaic_max.target import NPU_NUM_CORES

# Elements past the output that the kernel must leave alone.
comptime _guard = 256


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def check[
    dtype: DType = .float16,
    weight_dtype: DType = .float16,
    out_dtype: DType = .float16,
](seq: Int, top_k: Int, hidden: Int, zero_every: Int = 0) raises:
    """Runs one case on the device, and checks every element of the output
    against the reference, and the guard band after it.

    The kernel launches on as many cores as `moe.finalize` asks for.

    Parameters:
        dtype: DType of the expert outputs.
        weight_dtype: DType of the router weights.
        out_dtype: DType of the combined output.

    Args:
        seq: The number of tokens.
        top_k: The number of experts per token.
        hidden: The width of a row.
        zero_every: When positive, zeroes the router weight of slot `i` for
            `i % zero_every == 0` and fills that slot's row with NaN.
    """
    var n_rows = seq * top_k
    var n_down = n_rows * hidden
    var n_out = seq * hidden

    var down = List[Scalar[dtype]](length=n_down, fill=0)
    var restore = List[UInt32](length=n_rows, fill=0)
    var weight = List[Scalar[weight_dtype]](length=n_rows, fill=0)
    # Infinity marks what the kernel did not write: the reference is finite.
    var output = List[Scalar[out_dtype]](
        length=n_out + _guard, fill=inf[out_dtype]()
    )
    var expected = List[Scalar[out_dtype]](length=n_out, fill=0)

    var rng = Rng(s=UInt32(0xDEADBEEF) ^ UInt32(seq))
    # down in [-1, 1); router_weight in [0, 1).
    for i in range(n_down):
        down[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    for i in range(n_rows):
        weight[i] = Scalar[weight_dtype](rng.next_unit())
        restore[i] = UInt32(i)
    for i in range(n_rows - 1, 0, -1):
        var j = Int(rng.next_u32() % UInt32(i + 1))
        var tmp = restore[i]
        restore[i] = restore[j]
        restore[j] = tmp
    if zero_every > 0:
        for i in range(0, n_rows, zero_every):
            weight[i] = 0
            var row = Int(restore[i])
            for h in range(hidden):
                down[row * hidden + h] = nan[dtype]()

    for t in range(seq):
        for h in range(hidden):
            var acc = Float32(0)
            for k in range(top_k):
                var w = weight[t * top_k + k]
                if w == 0:
                    continue
                var row = Int(restore[t * top_k + k])
                acc += (
                    w.cast[.float32]() * down[row * hidden + h].cast[.float32]()
                )
            expected[t * hidden + h] = acc.cast[out_dtype]()

    # One core per token, up to every core, as `MoeFinalizeOp` launches.
    var num_cores = min(NPU_NUM_CORES, seq)
    with DeviceContext.qaic() as ctx:
        var down_dev = ctx.enqueue_create_buffer[dtype](n_down)
        var restore_dev = ctx.enqueue_create_buffer[.uint32](n_rows)
        var weight_dev = ctx.enqueue_create_buffer[weight_dtype](n_rows)
        var out_dev = ctx.enqueue_create_buffer[out_dtype](n_out + _guard)
        ctx.enqueue_copy(down_dev, down.unsafe_ptr())
        ctx.enqueue_copy(restore_dev, restore.unsafe_ptr())
        ctx.enqueue_copy(weight_dev, weight.unsafe_ptr())
        ctx.enqueue_copy(out_dev, output.unsafe_ptr())
        ctx.synchronize()

        comptime func = finalize_kernel[
            dtype=dtype,
            weight_dtype=weight_dtype,
            out_dtype=out_dtype,
            acc_dtype=DType.float32,
            num_cores=NPU_NUM_CORES,
        ]
        var compiled = ctx.compile_function[func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            down_dev,
            restore_dev,
            weight_dev,
            out_dev,
            seq,
            top_k,
            hidden,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output.unsafe_ptr(), out_dev)
        ctx.synchronize()

    # Both sides accumulate in float32 in the same k order, so the tolerance
    # only absorbs the final cast and any FMA contraction on the device.
    var mismatches = 0
    for i in range(n_out):
        var got = output[i].cast[.float32]()
        var want = expected[i].cast[.float32]()
        # A non-finite value fails every comparison, so the tolerance alone
        # would pass it.
        if not isfinite(got) or abs(got - want) > Float32(1e-2) + Float32(
            1e-2
        ) * abs(want):
            mismatches += 1
    var overruns = 0
    for i in range(n_out, n_out + _guard):
        if output[i] != inf[out_dtype]():
            overruns += 1

    assert_equal(mismatches, 0)
    assert_equal(overruns, 0)


def test_scalar_only() raises:
    """A row shorter than a vector, which only the scalar tail sums."""
    check(seq=4, top_k=2, hidden=8)


def test_width_tail() raises:
    """A row of one vector and a 6-element tail."""
    check(seq=3, top_k=3, hidden=70)


def test_unroll_paths() raises:
    """A row of one unrolled step, one vector and a tail."""
    check(seq=6, top_k=4, hidden=200)


def test_core_remainder() raises:
    """A token count that leaves a remainder over the cores."""
    check(seq=17, top_k=6, hidden=64)


def test_single_token() raises:
    """The gemma4 dims at decode: one token, so one core."""
    check(seq=1, top_k=8, hidden=2816)


def test_real_prefill() raises:
    """The gemma4 dims at a 128-token prefill."""
    check(seq=128, top_k=8, hidden=2816)


def test_multi_tile() raises:
    """More tokens a core than two VTCM buffers hold, so every core runs the
    double-buffered loop over several tiles."""
    check(seq=1600, top_k=8, hidden=2816)


def test_zero_scalar() raises:
    """Zero-weight NaN rows on the scalar tail."""
    check(seq=4, top_k=2, hidden=8, zero_every=3)


def test_zero_unroll() raises:
    """Zero-weight NaN rows on the unrolled and vector steps."""
    check(seq=6, top_k=4, hidden=200, zero_every=3)


def test_zero_prefill() raises:
    """Zero-weight NaN rows at the gemma4 prefill dims."""
    check(seq=128, top_k=8, hidden=2816, zero_every=3)


def test_out_f32() raises:
    """A float32 output of float16 rows and weights."""
    check[out_dtype=DType.float32](seq=17, top_k=4, hidden=200)


def test_weight_f32() raises:
    """Float32 router weights on float16 rows."""
    check[weight_dtype=DType.float32](seq=17, top_k=4, hidden=200)


def test_down_f32() raises:
    """Float32 rows and weights narrowed to a float16 output."""
    check[
        dtype=DType.float32,
        weight_dtype=DType.float32,
        out_dtype=DType.float16,
    ](seq=17, top_k=4, hidden=200)


def test_rejects_router_weight_rows() raises:
    """A `router_weight` with another token count than the output's."""
    with assert_raises(contains="router_weight must be [tokens, top_k]"):
        finalize_check_shapes(
            num_tokens=4,
            hidden=8,
            down_rows=8,
            down_hidden=8,
            restore_rows=8,
            weight_tokens=3,
            top_k=2,
        )


def test_rejects_down_shape() raises:
    """A `down` that does not hold `top_k` rows of the output's width for
    each token."""
    with assert_raises(contains="down must be [tokens * top_k, hidden]"):
        finalize_check_shapes(
            num_tokens=4,
            hidden=8,
            down_rows=7,
            down_hidden=8,
            restore_rows=8,
            weight_tokens=4,
            top_k=2,
        )
    with assert_raises(contains="down must be [tokens * top_k, hidden]"):
        finalize_check_shapes(
            num_tokens=4,
            hidden=8,
            down_rows=8,
            down_hidden=16,
            restore_rows=8,
            weight_tokens=4,
            top_k=2,
        )


def test_rejects_restore_order_length() raises:
    """A `restore_token_order` that does not hold one row per slot."""
    with assert_raises(contains="restore_token_order must be"):
        finalize_check_shapes(
            num_tokens=4,
            hidden=8,
            down_rows=8,
            down_hidden=8,
            restore_rows=4,
            weight_tokens=4,
            top_k=2,
        )


def _check_dense(
    *,
    output_row_stride: Int = 8,
    down_row_stride: Int = 8,
    down_stride: Int = 1,
    restore_stride: Int = 1,
    weight_row_stride: Int = 2,
) raises:
    finalize_check_dense(
        hidden=8,
        top_k=2,
        output_row_stride=output_row_stride,
        output_stride=1,
        down_row_stride=down_row_stride,
        down_stride=down_stride,
        restore_stride=restore_stride,
        weight_row_stride=weight_row_stride,
        weight_stride=1,
    )


def test_accepts_dense_operands() raises:
    _check_dense()


def test_rejects_sliced_down() raises:
    """A `down` that is a column slice of a wider tensor, so its row stride
    exceeds its width, or a slice with a step."""
    with assert_raises(contains="down must be dense"):
        _check_dense(down_row_stride=16)
    with assert_raises(contains="down must be dense"):
        _check_dense(down_stride=2)


def test_rejects_sliced_restore_order() raises:
    with assert_raises(contains="restore_token_order must be dense"):
        _check_dense(restore_stride=2)


def test_rejects_sliced_router_weight() raises:
    with assert_raises(contains="router_weight must be dense"):
        _check_dense(weight_row_stride=4)


def test_rejects_sliced_output() raises:
    with assert_raises(contains="output must be dense"):
        _check_dense(output_row_stride=16)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
