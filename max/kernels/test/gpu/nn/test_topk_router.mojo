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
#
# `topk_router` against an independent host reference. A wrong index routes a
# token to the wrong expert, which is a large discrete error rather than a
# rounding one, so indices are compared exactly and only the weights carry a
# tolerance.

from std.math import exp, max
from std.random import seed
from std.utils.numerics import isnan, min_finite, min_or_neg_inf, nan

from internal_utils import assert_almost_equal, assert_equal
from layout import Idx, TileTensor, row_major
from layout._fillers import random
from max.gpu.host import DeviceContext
from nn.moe import topk_router


def test_topk_router[
    n_experts: Int,
    topk: Int,
    scoring: StaticString,
    norm_weights: Bool,
    dtype: DType = .float32,
](
    num_tokens: Int,
    routed_scaling_factor: Float32,
    bias_range: Float32,
    ctx: DeviceContext,
    logit_min: Float32 = -4.0,
    logit_max: Float32 = 4.0,
    bias: Optional[List[Float32]] = None,
) raises:
    var logits_host = ctx.enqueue_create_host_buffer[dtype](
        num_tokens * n_experts
    )
    var bias_host = ctx.enqueue_create_host_buffer[.float32](n_experts)
    var scale_host = ctx.enqueue_create_host_buffer[dtype](n_experts)

    random(
        TileTensor(logits_host, row_major(num_tokens, Idx[n_experts])),
        min=logit_min.cast[dtype](),
        max=logit_max.cast[dtype](),
    )
    if case .some(values) = bias:
        for e in range(n_experts):
            bias_host[e] = values[e]
    else:
        for e in range(n_experts):
            bias_host[e] = 0
        if bias_range > 0:
            random(
                TileTensor(bias_host, row_major(Idx[n_experts])),
                min=-bias_range,
                max=bias_range,
            )
    random(TileTensor(scale_host, row_major(Idx[n_experts])), min=0.5, max=2.0)

    var logits_dev = ctx.enqueue_create_buffer[dtype](num_tokens * n_experts)
    var bias_dev = ctx.enqueue_create_buffer[.float32](n_experts)
    var scale_dev = ctx.enqueue_create_buffer[dtype](n_experts)
    var idx_dev = ctx.enqueue_create_buffer[.int32](num_tokens * topk)
    var w_dev = ctx.enqueue_create_buffer[dtype](num_tokens * topk)
    ctx.enqueue_copy(logits_dev, logits_host)
    ctx.enqueue_copy(bias_dev, bias_host)
    ctx.enqueue_copy(scale_dev, scale_host)

    topk_router[n_experts, topk, scoring, norm_weights](
        TileTensor(idx_dev, row_major(num_tokens, Idx[topk])),
        TileTensor(w_dev, row_major(num_tokens, Idx[topk])),
        TileTensor(logits_dev, row_major(num_tokens, Idx[n_experts])).as_imm(),
        TileTensor(bias_dev, row_major(Idx[n_experts])).as_imm(),
        TileTensor(scale_dev, row_major(Idx[n_experts])).as_imm(),
        routed_scaling_factor,
        ctx,
    )

    var idx_out = ctx.enqueue_create_host_buffer[.int32](num_tokens * topk)
    var w_out = ctx.enqueue_create_host_buffer[dtype](num_tokens * topk)
    ctx.enqueue_copy(idx_out, idx_dev)
    ctx.enqueue_copy(w_out, w_dev)
    ctx.synchronize()

    var idx_ref = ctx.enqueue_create_host_buffer[.int32](num_tokens * topk)
    var w_ref = ctx.enqueue_create_host_buffer[dtype](num_tokens * topk)

    for t in range(num_tokens):
        # Score the logits as stored, so the oracle sees the same rounding
        # the kernel does.
        var logits = List[Float32]()
        for e in range(n_experts):
            logits.append(Float32(logits_host[t * n_experts + e]))

        var scores = List[Float32]()
        comptime if scoring == "softmax":
            var row_max = min_or_neg_inf[.float32]()
            for e in range(n_experts):
                row_max = max(row_max, logits[e])
            var total = Float32(0)
            for e in range(n_experts):
                total += exp(logits[e] - row_max)
            for e in range(n_experts):
                scores.append(exp(logits[e] - row_max) / total)
        else:
            for e in range(n_experts):
                scores.append(1.0 / (1.0 + exp(-logits[e])))

        # Highest selection score first, ties to the lower expert.
        var winners = List[Int]()
        for _ in range(topk):
            var best = -1
            var best_score = Float32(0)
            for e in range(n_experts):
                if e in winners:
                    continue
                # The kernel ranks a NaN selection score as -inf.
                var s = scores[e] + bias_host[e]
                if isnan(s):
                    s = min_or_neg_inf[.float32]()
                if best == -1 or s > best_score:
                    best = e
                    best_score = s
            winners.append(best)

        var total = Float32(0)
        for j in range(topk):
            total += scores[winners[j]]
        for j in range(topk):
            var e = winners[j]
            var w = scores[e]
            comptime if norm_weights:
                if total != 0:
                    w /= total
            w *= Float32(scale_host[e]) * routed_scaling_factor
            idx_ref[t * topk + j] = Int32(e)
            w_ref[t * topk + j] = w.cast[dtype]()

    assert_equal(
        idx_out.as_span(),
        idx_ref.as_span(),
        "expert index mismatch",
        shape=[num_tokens, topk],
    )
    # A half-precision store rounds the f32 result, so allow it about two ulp.
    comptime rtol = 1e-5 if dtype == .float32 else 1e-2
    comptime atol = 1e-6 if dtype == .float32 else 1e-4
    assert_almost_equal(
        w_out.as_span(),
        w_ref.as_span(),
        "expert weight mismatch",
        shape=[num_tokens, topk],
        rtol=rtol,
        atol=atol,
    )


def test_every_shape[dtype: DType](ctx: DeviceContext) raises:
    # Gemma 4 26B-A4B: softmax over 128 experts, the top 8 renormalized and
    # scaled per expert.
    test_topk_router[128, 8, "softmax", True, dtype](1, 1.0, 0, ctx)
    test_topk_router[128, 8, "softmax", True, dtype](17, 1.0, 0, ctx)
    test_topk_router[128, 8, "softmax", True, dtype](64, 1.0, 0, ctx)
    # gpt-oss-20b: softmax over 32 experts, the top 4 renormalized.
    test_topk_router[32, 4, "softmax", True, dtype](9, 1.0, 0, ctx)
    # Sigmoid with a selection bias and a routed scaling factor.
    test_topk_router[64, 6, "sigmoid", True, dtype](13, 2.5, 0.1, ctx)
    # An expert count that is not a whole number of warps, without
    # normalization.
    test_topk_router[60, 4, "sigmoid", False, dtype](7, 1.0, 0.1, ctx)
    test_topk_router[60, 4, "softmax", False, dtype](7, 1.0, 0, ctx)
    # The most experts a 32-lane warp's top 8 allows.
    test_topk_router[512, 8, "softmax", True, dtype](5, 1.0, 0, ctx)
    # Logits so low that every sigmoid score is exactly 0 in float32: the
    # bias alone picks the experts, and the normalized weights stay 0 rather
    # than 0 / 0.
    test_topk_router[64, 6, "sigmoid", True, dtype](
        3, 1.0, 0.1, ctx, logit_min=-210.0, logit_max=-200.0
    )
    # Equal logits and a -inf bias from expert 3 on: the top 4 is experts 0
    # to 3, the last of them from a -inf tie, and not a second expert 0.
    var dead_from_3 = List[Float32](length=64, fill=0)
    for e in range(3, 64):
        dead_from_3[e] = min_or_neg_inf[.float32]()
    test_topk_router[64, 4, "softmax", True, dtype](
        2, 1.0, 0, ctx, logit_min=0.0, logit_max=0.0, bias=dead_from_3^
    )
    # A -inf expert ranks below the lowest finite one, so expert 1 wins over
    # expert 0 rather than tying with it.
    var only_1_finite = List[Float32](
        length=64, fill=min_or_neg_inf[.float32]()
    )
    only_1_finite[1] = min_finite[.float32]()
    test_topk_router[64, 1, "softmax", True, dtype](
        2, 1.0, 0, ctx, logit_min=0.0, logit_max=0.0, bias=only_1_finite^
    )
    # A NaN bias on every expert but 5: the top 2 is expert 5, then expert 0
    # from the -inf tie, and never the padding past the experts.
    var nan_but_5 = List[Float32](length=60, fill=nan[.float32]())
    nan_but_5[5] = 0
    test_topk_router[60, 2, "softmax", True, dtype](
        2, 1.0, 0, ctx, bias=nan_but_5^
    )


def main() raises:
    seed(0)
    with DeviceContext() as ctx:
        test_every_shape[.float32](ctx)
        # The kernel scores in f32 for every dtype, so half precision meets
        # the same oracle up to the store rounding.
        test_every_shape[.bfloat16](ctx)
        test_every_shape[.float16](ctx)
