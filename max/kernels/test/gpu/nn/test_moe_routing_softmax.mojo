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
"""The router that softmaxes its own logits picks what the router picks on
the softmaxed scores."""

from std.math import exp
from std.random import random_float64, seed
from std.testing import assert_almost_equal, assert_equal, assert_true
from std.utils.coord import Coord

from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.moe import single_group_router


def test_softmax_router[
    n_experts: Int, top_k: Int
](tokens: Int, spread: Float64, ctx: DeviceContext) raises:
    """Ids match exactly and weights to the host softmax's rounding.

    The graph-level test, `test_moe_router_softmax_gpu.py`, holds the fused
    router to the unfused chain's own softmax bit for bit; the host here has
    only its own `exp`, so the weights are held to a few ulp.
    """
    var logits = ctx.enqueue_create_buffer[.float32](tokens * n_experts)
    var scores = ctx.enqueue_create_buffer[.float32](tokens * n_experts)
    var bias = ctx.enqueue_create_buffer[.float32](n_experts)
    var ids = ctx.enqueue_create_buffer[.int32](tokens * top_k)
    var weights = ctx.enqueue_create_buffer[.float32](tokens * top_k)
    var want_ids = ctx.enqueue_create_buffer[.int32](tokens * top_k)
    var want_weights = ctx.enqueue_create_buffer[.float32](tokens * top_k)
    bias.enqueue_fill(Float32(0))

    with logits.map_to_host() as l, scores.map_to_host() as s:
        for t in range(tokens):
            var peak = Float64(-1e30)
            for e in range(n_experts):
                var x = Float32(random_float64(-spread, spread))
                l[t * n_experts + e] = x
                peak = max(peak, Float64(x))
            var total = Float64(0)
            for e in range(n_experts):
                total += exp(Float64(l[t * n_experts + e]) - peak)
            for e in range(n_experts):
                s[t * n_experts + e] = Float32(
                    exp(Float64(l[t * n_experts + e]) - peak) / total
                )

    var logits_t = TileTensor(logits, row_major((tokens, Idx[n_experts])))
    var scores_t = TileTensor(scores, row_major((tokens, Idx[n_experts])))
    var bias_t = TileTensor(bias, row_major[n_experts]())

    def load_logits[
        width: Int
    ](coords: Coord) {var logits_t} -> SIMD[DType.float32, width]:
        return logits_t.load[width=width](coords)

    def load_scores[
        width: Int
    ](coords: Coord) {var scores_t} -> SIMD[DType.float32, width]:
        return scores_t.load[width=width](coords)

    single_group_router[n_experts, top_k, True, softmax_scores=True](
        TileTensor(ids, row_major((tokens, Idx[top_k]))),
        TileTensor(weights, row_major((tokens, Idx[top_k]))),
        logits_t.layout,
        load_logits,
        bias_t.as_imm(),
        1.0,
        ctx,
    )
    single_group_router[n_experts, top_k, True](
        TileTensor(want_ids, row_major((tokens, Idx[top_k]))),
        TileTensor(want_weights, row_major((tokens, Idx[top_k]))),
        scores_t.layout,
        load_scores,
        bias_t.as_imm(),
        1.0,
        ctx,
    )
    ctx.synchronize()

    with ids.map_to_host() as i_h, weights.map_to_host() as w_h, want_ids.map_to_host() as wi_h, want_weights.map_to_host() as ww_h:
        for t in range(tokens):
            var sum_w = Float32(0)
            for j in range(top_k):
                assert_equal(i_h[t * top_k + j], wi_h[t * top_k + j], "id")
                assert_almost_equal(
                    w_h[t * top_k + j],
                    ww_h[t * top_k + j],
                    rtol=1e-5,
                    msg="weight",
                )
                sum_w += w_h[t * top_k + j]
            assert_almost_equal(sum_w, Float32(1), rtol=1e-5, msg="sum")


def main() raises:
    seed(7)
    with DeviceContext() as ctx:
        for tokens in [1, 4, 8, 33, 64, 257]:
            test_softmax_router[128, 4](tokens, 3.0, ctx)
            test_softmax_router[128, 4](tokens, 0.1, ctx)
            test_softmax_router[128, 8](tokens, 20.0, ctx)
