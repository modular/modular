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

"""SM100 ragged flash attention with `SlidingWindowBandMask` (NVIDIA B200).

A query at position `q` sees the keys `k` of its own sequence with
`|q - k| < window`. The mask unit tests in `test_mask_iteration.mojo` check
the tile iteration and the mask bits on the CPU. This test checks that the
SM100 kernel uses them correctly: it skips the tiles outside the band on both
sides, runs every remaining tile through the single `BITMASK` set, and clips
the last tile of each sequence at its key count.

The output is compared with an fp32 host reference that computes softmax over
only the visible keys of each query. The sequence lengths put sequence ends
just inside, on and just past the band and across the 128-key tile boundary,
and each batch holds a lone token. One batch has a longest sequence over 128,
so it takes the BM = 256 (2Q) route. The other stays at or under 128, so it
takes the BM = 128 (1Q) route.
"""

from std.math import exp, rsqrt
from std.random import randn, seed
from std.utils.numerics import min_finite

from max.gpu.host import DeviceContext
from layout import Idx, TileTensor, row_major
from nn.attention.gpu.mha import flash_attention_ragged
from nn.attention.mha_mask import SlidingWindowBandMask
from std.testing import assert_equal


def test_band[
    window: Int, depth: Int
](lengths: List[Int], ctx: DeviceContext[]) raises:
    comptime num_heads = 32
    comptime kv_heads = 8
    comptime group = num_heads // kv_heads
    comptime dtype = DType.bfloat16
    comptime scale = rsqrt(Float32(depth))

    var batch = len(lengths)
    var offsets = List[Int](length=batch + 1, fill=0)
    var max_len = 0
    for i in range(batch):
        offsets[i + 1] = offsets[i] + lengths[i]
        max_len = max(max_len, lengths[i])
    var total = offsets[batch]
    print(
        "test_mha_sm100_band_mask window:",
        window,
        "depth:",
        depth,
        "total:",
        total,
        "max_len:",
        max_len,
    )

    var q_size = total * num_heads * depth
    var kv_size = total * kv_heads * depth
    var q_host = ctx.enqueue_create_host_buffer[dtype](q_size)
    var k_host = ctx.enqueue_create_host_buffer[dtype](kv_size)
    var v_host = ctx.enqueue_create_host_buffer[dtype](kv_size)
    var out_host = ctx.enqueue_create_host_buffer[dtype](q_size)
    var offsets_host = ctx.enqueue_create_host_buffer[DType.uint32](batch + 1)
    var max_len_host = ctx.enqueue_create_host_buffer[DType.uint32](1)
    ctx.synchronize()
    seed(1234)
    randn[dtype](q_host.as_span())
    randn[dtype](k_host.as_span())
    randn[dtype](v_host.as_span())
    for i in range(batch + 1):
        offsets_host[i] = UInt32(offsets[i])
    max_len_host[0] = UInt32(max_len)
    # An element the kernel never writes keeps this value and fails the check.
    for i in range(q_size):
        out_host[i] = Scalar[dtype](-17)

    var q_dev = ctx.enqueue_create_buffer[dtype](q_size)
    var k_dev = ctx.enqueue_create_buffer[dtype](kv_size)
    var v_dev = ctx.enqueue_create_buffer[dtype](kv_size)
    var out_dev = ctx.enqueue_create_buffer[dtype](q_size)
    var offsets_dev = ctx.enqueue_create_buffer[DType.uint32](batch + 1)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(out_dev, out_host)
    ctx.enqueue_copy(offsets_dev, offsets_host)

    var q_shape = row_major(total, Idx[num_heads], Idx[depth])
    var kv_shape = row_major(total, Idx[kv_heads], Idx[depth])
    flash_attention_ragged(
        TileTensor(out_dev, q_shape),
        TileTensor(q_dev, q_shape).as_imm(),
        TileTensor(k_dev, kv_shape).as_imm(),
        TileTensor(v_dev, kv_shape).as_imm(),
        TileTensor(offsets_dev, row_major(batch + 1)).as_imm(),
        TileTensor(max_len_host, row_major(1)).as_imm(),
        SlidingWindowBandMask[window](),
        scale,
        ctx,
    )
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    var bad = 0
    var first_bad = String("")
    var scores = List[Float32](length=2 * window, fill=0)
    for s in range(batch):
        var start = offsets[s]
        for i in range(lengths[s]):
            var lo = max(i - window + 1, 0)
            var hi = min(i + window, lengths[s])
            for h in range(num_heads):
                var kh = h // group
                var q_base = ((start + i) * num_heads + h) * depth
                var row_max = min_finite[DType.float32]()
                for j in range(lo, hi):
                    var k_base = ((start + j) * kv_heads + kh) * depth
                    var dot = Float32(0)
                    for d in range(depth):
                        dot += (
                            q_host[q_base + d].cast[DType.float32]()
                            * k_host[k_base + d].cast[DType.float32]()
                        )
                    scores[j - lo] = dot * scale
                    row_max = max(row_max, scores[j - lo])
                var denom = Float32(0)
                for j in range(lo, hi):
                    scores[j - lo] = exp(scores[j - lo] - row_max)
                    denom += scores[j - lo]
                for d in range(depth):
                    var want = Float32(0)
                    for j in range(lo, hi):
                        var v_idx = ((start + j) * kv_heads + kh) * depth + d
                        want += (
                            scores[j - lo] * v_host[v_idx].cast[DType.float32]()
                        )
                    want /= denom
                    var got = out_host[q_base + d].cast[DType.float32]()
                    if not (abs(got - want) <= 2e-2 + 1e-2 * abs(want)):
                        if bad == 0:
                            first_bad = String(
                                t"seq {s} token {i} head {h} dim {d}: got"
                                t" {got}, want {want}"
                            )
                        bad += 1
    assert_equal(bad, 0, msg=first_bad)

    _ = q_dev^
    _ = k_dev^
    _ = v_dev^
    _ = out_dev^
    _ = offsets_dev^


def main() raises:
    with DeviceContext() as ctx:
        # Longest sequence 257 > 128: the BM = 256 (2Q) route.
        var long_lengths: List[Int] = [130, 1, 257, 66, 65, 200]
        # Longest sequence 128: the BM = 128 (1Q) route.
        var short_lengths: List[Int] = [128, 1, 70, 65]
        test_band[65, 64](long_lengths, ctx)
        test_band[65, 64](short_lengths, ctx)
        test_band[65, 128](long_lengths, ctx)
        test_band[65, 128](short_lengths, ctx)
        # Window 300 on the BM = 256, BN = 128 route: 2 * window >= BM + BN,
        # so tiles such as (q0, k0) = (256, 256) or (256, 384) lie wholly
        # inside the band (`status()` says NO_MASK) yet run in the single
        # BITMASK set with all-ones mask bits. The 700-token sequence puts
        # both band edges several tiles apart.
        var wide_lengths: List[Int] = [700, 1, 300, 129]
        test_band[300, 128](wide_lengths, ctx)
