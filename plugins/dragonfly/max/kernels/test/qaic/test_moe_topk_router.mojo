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
# Device tests of `topk_router_kernel`, the device body of Dragonfly's
# `moe.topk.router`, and host tests of the shapes the op refuses.
#
# Each device case compares the kernel with an f32 host reference that scores
# the logits as stored, so both sides see the same input rounding. A wrong
# index routes a token to the wrong expert, so indices compare exactly and only
# the weights carry a tolerance.
#
# Run (remote HW):
#   ./bazelw test --config=remote-ai100 --local_test_jobs=1 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_topk_router.mojo.test
from std.math import exp
from std.testing import TestSuite, assert_equal, assert_raises
from std.utils.numerics import (
    inf,
    isfinite,
    isnan,
    min_finite,
    min_or_neg_inf,
    nan,
)

from builtin_kernels.qaic.moe_topk_router import (
    topk_router_check_shapes,
    topk_router_kernel,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from max.gpu.host import DeviceContext
from qaic_max import NPUExecutionConfiguration

# Elements past each output that the kernel must leave alone.
comptime _guard = 64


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
    E: Int,
    K: Int,
    scoring: StaticString,
    norm_weights: Bool,
    dtype: DType = .float16,
    bias_type: DType = .float32,
    scale_type: DType = dtype,
](
    num_tokens: Int,
    routed_scaling_factor: Float32 = 1.0,
    bias_range: Float32 = 0.0,
    logit_range: Float32 = 4.0,
    bias_values: Optional[List[Float32]] = None,
    logit_values: Optional[List[Float32]] = None,
) raises:
    """Runs one case on the device and checks every pick and weight against
    the reference, and the guard band after each output.

    The kernel launches on as many cores as `moe.topk.router` asks for.

    Parameters:
        E: The number of experts.
        K: The experts each token selects.
        scoring: `"softmax"` or `"sigmoid"`.
        norm_weights: Whether the weights are divided by their sum.
        dtype: DType of the logits and the weights.
        bias_type: DType of the selection bias.
        scale_type: DType of the expert scale.

    Args:
        num_tokens: The number of tokens.
        routed_scaling_factor: The scale of every weight.
        bias_range: When positive, the selection bias is uniform in
            `[-bias_range, bias_range)`; otherwise it is 0.
        logit_range: The logits are uniform in `[-logit_range, logit_range)`.
        bias_values: The selection bias, in place of `bias_range`'s.
        logit_values: Every token's logits, in place of `logit_range`'s.
    """
    var n_logits = num_tokens * E
    var n_out = num_tokens * K

    var logits = List[Scalar[dtype]](length=n_logits, fill=0)
    var bias = List[Scalar[bias_type]](length=E, fill=0)
    var scale = List[Scalar[scale_type]](length=E, fill=0)
    # The guard reads -1 and infinity: a pick is in [0, E) and a weight finite.
    var indices = List[Int32](length=n_out + _guard, fill=-1)
    var weights = List[Scalar[dtype]](length=n_out + _guard, fill=inf[dtype]())

    var rng = Rng(s=UInt32(0xC0FFEE) ^ UInt32(num_tokens * E + K))
    for i in range(n_logits):
        logits[i] = Scalar[dtype]((rng.next_unit() * 2 - 1) * logit_range)
    for e in range(E):
        if bias_range > 0:
            bias[e] = ((rng.next_unit() * 2 - 1) * bias_range).cast[bias_type]()
        scale[e] = (rng.next_unit() * 1.5 + 0.5).cast[scale_type]()
    if case .some(values) = bias_values:
        for e in range(E):
            bias[e] = values[e].cast[bias_type]()
    if case .some(values) = logit_values:
        for i in range(n_logits):
            logits[i] = values[i % E].cast[dtype]()

    var expected_indices = List[Int32](length=n_out, fill=0)
    var expected_weights = List[Float32](length=n_out, fill=0)
    for t in range(num_tokens):
        # A NaN or -inf logit scores 0.
        var live = List[Bool](length=E, fill=False)
        for e in range(E):
            var x = logits[t * E + e].cast[.float32]()
            live[e] = not isnan(x) and x != min_or_neg_inf[.float32]()
        var scores = List[Float32](length=E, fill=0)
        comptime if scoring == "softmax":
            var row_max = min_or_neg_inf[.float32]()
            for e in range(E):
                if live[e]:
                    row_max = max(row_max, logits[t * E + e].cast[.float32]())
            var total = Float32(0)
            for e in range(E):
                if live[e]:
                    scores[e] = exp(
                        logits[t * E + e].cast[.float32]() - row_max
                    )
                    total += scores[e]
            if total > 0:
                for e in range(E):
                    scores[e] /= total
        else:
            # An f32 `exp(-x)` that overflows scores 0, as on the GPU.
            for e in range(E):
                if live[e]:
                    scores[e] = 1 / (
                        1 + exp(-logits[t * E + e].cast[.float32]())
                    )

        # Highest biased score first, a tie to the lower expert; a NaN ranks
        # as -inf.
        var keys = List[Float32](length=E, fill=0)
        for e in range(E):
            keys[e] = scores[e] + bias[e].cast[.float32]()
            if isnan(keys[e]):
                keys[e] = min_or_neg_inf[.float32]()
        var taken = List[Bool](length=E, fill=False)
        var picks = List[Int](length=K, fill=0)
        for k in range(K):
            var best = -1
            for e in range(E):
                if taken[e]:
                    continue
                if best == -1 or keys[e] > keys[best]:
                    best = e
            taken[best] = True
            picks[k] = best

        var total = Float32(0)
        for k in range(K):
            total += scores[picks[k]]
        for k in range(K):
            var w = scores[picks[k]]
            comptime if norm_weights:
                w = w / total if total > 0 else Float32(0)
            w *= scale[picks[k]].cast[.float32]() * routed_scaling_factor
            expected_indices[t * K + k] = Int32(picks[k])
            expected_weights[t * K + k] = w.cast[dtype]().cast[.float32]()

    # One core per token, up to every core, as `MoeTopkRouterOp` launches.
    var num_cores = min(DRAGONFLY_NUM_CORES, num_tokens)
    with DeviceContext.qaic() as ctx:
        var logits_dev = ctx.enqueue_create_buffer[dtype](n_logits)
        var bias_dev = ctx.enqueue_create_buffer[bias_type](E)
        var scale_dev = ctx.enqueue_create_buffer[scale_type](E)
        var indices_dev = ctx.enqueue_create_buffer[.int32](n_out + _guard)
        var weights_dev = ctx.enqueue_create_buffer[dtype](n_out + _guard)
        ctx.enqueue_copy(logits_dev, logits.unsafe_ptr())
        ctx.enqueue_copy(bias_dev, bias.unsafe_ptr())
        ctx.enqueue_copy(scale_dev, scale.unsafe_ptr())
        ctx.enqueue_copy(indices_dev, indices.unsafe_ptr())
        ctx.enqueue_copy(weights_dev, weights.unsafe_ptr())
        ctx.synchronize()

        comptime func = topk_router_kernel[
            dtype=dtype,
            bias_type=bias_type,
            scale_type=scale_type,
            n_routed_experts=E,
            n_experts_per_tok=K,
            scoring=scoring,
            norm_weights=norm_weights,
            num_cores=DRAGONFLY_NUM_CORES,
        ]
        var compiled = ctx.compile_function[func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            indices_dev,
            weights_dev,
            logits_dev,
            bias_dev,
            scale_dev,
            routed_scaling_factor,
            num_tokens,
        )
        ctx.synchronize()
        ctx.enqueue_copy(indices.unsafe_ptr(), indices_dev)
        ctx.enqueue_copy(weights.unsafe_ptr(), weights_dev)
        ctx.synchronize()

    # The kernel scores in f32 for both dtypes, so a float16 weight differs
    # from the reference by its store rounding, about two ulp at most.
    comptime rtol = Float32(1e-5) if dtype == .float32 else Float32(2e-3)
    comptime atol = Float32(1e-6) if dtype == .float32 else Float32(1e-4)
    var wrong_picks = 0
    var wrong_weights = 0
    for i in range(n_out):
        if indices[i] != expected_indices[i]:
            wrong_picks += 1
        var got = weights[i].cast[.float32]()
        var want = expected_weights[i]
        # A non-finite value fails every comparison, so the tolerance alone
        # would pass it.
        if (
            not isfinite(got)
            or not isfinite(want)
            or abs(got - want) > atol + rtol * abs(want)
        ):
            wrong_weights += 1
    var overruns = 0
    for i in range(n_out, n_out + _guard):
        if indices[i] != -1 or weights[i] != inf[dtype]():
            overruns += 1

    assert_equal(wrong_picks, 0)
    assert_equal(wrong_weights, 0)
    assert_equal(overruns, 0)


def test_gemma4_decode() raises:
    """Gemma 4 26B-A4B at decode: softmax over 128 experts, the top 8
    renormalized and scaled per expert."""
    check[128, 8, "softmax", True](num_tokens=1)


def test_gemma4_rows_over_threads() raises:
    """More tokens than cores, so the cores' threads split their rows, and a
    token count the cores don't divide."""
    check[128, 8, "softmax", True](num_tokens=77)


def test_gemma4_float32() raises:
    check[128, 8, "softmax", True, .float32](num_tokens=19)


def test_gpt_oss() raises:
    """The gpt-oss-20b router: softmax over 32 experts, the top 4
    renormalized."""
    check[32, 4, "softmax", True](num_tokens=9)


def test_sigmoid_bias_scaling() raises:
    """Sigmoid with a selection bias and a routed scaling factor."""
    check[64, 6, "sigmoid", True](
        num_tokens=13, routed_scaling_factor=2.5, bias_range=0.1
    )


def test_sigmoid_float32() raises:
    check[64, 6, "sigmoid", True, .float32](
        num_tokens=21, routed_scaling_factor=2.5, bias_range=0.1
    )


def test_unnormalized() raises:
    check[64, 4, "sigmoid", False](num_tokens=7, bias_range=0.1)
    check[64, 4, "softmax", False](num_tokens=7)


def test_neg_inf_bias() raises:
    """Equal logits and a -inf bias from expert 3 on: the top 4 is experts 0
    to 3, the last of them from a -inf tie, and no expert twice."""
    var bias = List[Float32](length=64, fill=0)
    for e in range(3, 64):
        bias[e] = min_or_neg_inf[.float32]()
    check[64, 4, "softmax", True](
        num_tokens=2, logit_range=0.0, bias_values=bias^
    )


def test_neg_inf_below_lowest_finite() raises:
    """A -inf expert ranks below the lowest finite one, so expert 1 wins over
    expert 0 rather than tying with it."""
    var bias = List[Float32](length=64, fill=min_or_neg_inf[.float32]())
    bias[1] = min_finite[.float32]()
    check[64, 1, "softmax", True](
        num_tokens=2, logit_range=0.0, bias_values=bias^
    )


def test_nan_bias() raises:
    """A NaN bias on every expert but 5 ranks as -inf, in f32 and in f16: the
    top 2 is expert 5, then expert 0 from the -inf tie."""
    var bias = List[Float32](length=64, fill=nan[.float32]())
    bias[5] = 0
    check[64, 2, "softmax", True](num_tokens=2, bias_values=bias.copy())
    check[64, 2, "softmax", True, .float16, .float16](
        num_tokens=2, bias_values=bias^
    )


def test_mixed_operand_dtypes() raises:
    """The graph op's defaults, a float32 bias and scale under float16 logits,
    and float16 operands under either logits dtype."""
    check[128, 8, "softmax", True, .float16, .float32, .float32](
        num_tokens=5, bias_range=0.1
    )
    check[64, 6, "sigmoid", True, .float16, .float16, .float32](
        num_tokens=5, bias_range=0.1
    )
    check[64, 6, "sigmoid", True, .float32, .float16, .float16](
        num_tokens=5, bias_range=0.1
    )


def _deep_logits() -> List[Float32]:
    """Expert 0 at 0, experts 1 and 2 at -82 and -81, and the rest at -200,
    past f32 underflow."""
    var logits = List[Float32](length=32, fill=-200)
    logits[0] = 0
    logits[1] = -82
    logits[2] = -81
    return logits^


def test_scores_below_exp_floor() raises:
    """Scores more than 80 below the row's maximum keep their order and
    ratio: with expert 0 barred, the top 2 is expert 2 then 1, weighted
    about 0.73 and 0.27."""
    var bias = List[Float32](length=32, fill=0)
    bias[0] = min_or_neg_inf[.float32]()
    check[32, 2, "softmax", True](
        num_tokens=2, bias_values=bias.copy(), logit_values=_deep_logits()
    )
    check[32, 2, "sigmoid", True](
        num_tokens=2, bias_values=bias^, logit_values=_deep_logits()
    )


def test_sigmoid_exp_overflow() raises:
    """Logits past the point where the GPU's f32 `exp(-x)` overflows score 0
    as there: the top 1 of [-91, -90, -200, ...] is expert 0, weighted 0."""
    var logits = List[Float32](length=32, fill=-200)
    logits[0] = -91
    logits[1] = -90
    check[32, 1, "sigmoid", True, .float32](num_tokens=2, logit_values=logits^)


def test_dead_logits() raises:
    """A NaN and a -inf logit score 0, and the live experts route as
    usual."""
    var logits = List[Float32](length=64, fill=0)
    for e in range(64):
        logits[e] = Float32(e % 13) * 0.25 - 1.5
    logits[3] = nan[.float32]()
    logits[12] = min_or_neg_inf[.float32]()
    check[64, 4, "softmax", True](num_tokens=3, logit_values=logits.copy())
    check[64, 4, "sigmoid", True](num_tokens=3, logit_values=logits^)


def test_zero_sum_row() raises:
    """A row with no live logit scores 0 everywhere, so it takes experts 0
    and 1 from the tie, weighted 0 rather than 0 / 0."""
    var logits = List[Float32](length=32, fill=min_or_neg_inf[.float32]())
    logits[5] = nan[.float32]()
    check[32, 2, "softmax", True](num_tokens=2, logit_values=logits.copy())
    check[32, 2, "sigmoid", True](num_tokens=2, logit_values=logits^)


def _check_shapes(
    *,
    logits_experts: Int = 128,
    bias_experts: Int = 128,
    scale_experts: Int = 128,
    indices_tokens: Int = 5,
    indices_k: Int = 8,
    weights_tokens: Int = 5,
    weights_k: Int = 8,
) raises:
    topk_router_check_shapes(
        n_routed_experts=128,
        n_experts_per_tok=8,
        num_tokens=5,
        logits_experts=logits_experts,
        bias_experts=bias_experts,
        scale_experts=scale_experts,
        indices_tokens=indices_tokens,
        indices_k=indices_k,
        weights_tokens=weights_tokens,
        weights_k=weights_k,
    )


def test_check_shapes() raises:
    _check_shapes()
    with assert_raises(contains="[T, E]"):
        _check_shapes(logits_experts=64)
    with assert_raises(contains="[E]"):
        _check_shapes(bias_experts=64)
    with assert_raises(contains="[E]"):
        _check_shapes(scale_experts=64)
    with assert_raises(contains="[T, K]"):
        _check_shapes(indices_tokens=4)
    with assert_raises(contains="[T, K]"):
        _check_shapes(weights_k=4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
