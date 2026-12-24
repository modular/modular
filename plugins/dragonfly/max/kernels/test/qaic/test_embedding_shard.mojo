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
"""Bit gate for `dragonfly.scaled_embedding_shard` against the masked, scaled
lookup it replaces, computed on the host: a token inside the shard gets its
row times the scale as one fp16 product, any other token zeros. Covers the
few-token path (a mapping per row) and the many-token one (the shard mapped
once), tokens at the shard's first and last rows, below and past it, a
repeated token, a token past the 32-bit range, a shard that starts partway
into its buffer, and the production width. A shard start past the 32-bit range
must not launch.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_embedding_shard.mojo.test
"""

from std.memory import bitcast
from std.sys import size_of
from std.testing import assert_raises, assert_true

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.target import HVX_VECTOR_SIZE

from builtin_kernels.qaic.embedding_shard import scaled_embedding_shard_launch

comptime LEAD_ROWS: Int = 37
"""Rows ahead of the shard in its buffer, so the shard starts at an offset no
mapping boundary lines up with."""

comptime wraps_into_shard: Int = (1 << 32) + 300
"""A token outside every shard whose low 32 bits are the first token of the
shard that starts at 300. A device `Int` is 32-bit."""


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _check(
    rows: Int,
    hidden: Int,
    vocab_start: Int,
    tokens: List[Int],
    scale: Float16,
    label: String,
) raises:
    var rng = UInt32(0x5EED) ^ UInt32(rows * 31 + hidden)
    var n = len(tokens)
    var buf_h = List(length=(LEAD_ROWS + rows) * hidden, fill=Float16(9))
    var table_h = buf_h.unsafe_ptr().unsafe_offset(LEAD_ROWS * hidden)
    for i in range(rows * hidden):
        table_h.unsafe_offset(i)[] = Float16(
            (Float64(Int(_next_rand(rng) & 0xFFFF)) / 65536.0 - 0.5) * 8.0
        )
    var tok_h = List(
        length=n,
        fill_with=lambda (i: Int) {imm tokens} -> Int64: Int64(tokens[i]),
    )
    var want = List(length=n * hidden, fill=Float16(0))
    for i in range(n):
        var local = tokens[i] - vocab_start
        for k in range(hidden):
            var v = Float16(0)
            if local >= 0 and local < rows:
                v = table_h.unsafe_offset(local * hidden + k)[] * scale
            want[i * hidden + k] = v
    var got = List(length=n * hidden, fill=Float16(0))

    with DeviceContext.qaic() as ctx:
        var buf_d = ctx.enqueue_create_buffer[.float16](
            (LEAD_ROWS + rows) * hidden
        )
        var tok_d = ctx.enqueue_create_buffer[.int64](n)
        var out_d = ctx.enqueue_create_buffer[.float16](n * hidden)
        ctx.enqueue_copy(buf_d, buf_h)
        ctx.enqueue_copy(tok_d, tok_h)
        # Stale values, so a row nobody writes shows up.
        var poison = List(length=n * hidden, fill=Float16(7))
        ctx.enqueue_copy(out_d, poison)
        scaled_embedding_shard_launch(
            ctx,
            out_d.unsafe_ptr(),
            tok_d.unsafe_ptr(),
            buf_d.unsafe_ptr().unsafe_offset(LEAD_ROWS * hidden),
            n,
            vocab_start,
            rows,
            hidden,
            scale.cast[DType.float32](),
        )
        ctx.enqueue_copy(got, out_d)
        ctx.synchronize()
        # This list's last use is an async copy; keep it alive past the sync.
        _ = poison^

    var bad = 0
    for i in range(n * hidden):
        if bitcast[DType.uint16, 1](got[i]) != bitcast[DType.uint16, 1](
            want[i]
        ):
            bad += 1
    print(label, "rows=", rows, "hidden=", hidden, "-> bits_differ:", bad)
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = buf_h^
    _ = tok_h^
    assert_true(bad == 0, String(label, ": ", bad, " elements differ"))


def _check_rejects_start(vocab_start: Int) raises:
    """Checks that the launch raises for a start a device `Int` cannot hold.
    Narrowed to 32 bits, the start would name another shard."""
    # One HVX vector of float16 is the narrowest row the launch takes, so the
    # start is the only argument it can reject.
    comptime hidden = HVX_VECTOR_SIZE // size_of[Float16]()
    with DeviceContext.qaic() as ctx:
        var table_d = ctx.enqueue_create_buffer[.float16](2 * hidden)
        var tok_d = ctx.enqueue_create_buffer[.int64](1)
        var out_d = ctx.enqueue_create_buffer[.float16](hidden)
        with assert_raises(contains="vocab_start"):
            # SAFETY: The buffers outlive the call, and the launch raises
            # before it looks up or launches with any of the pointers.
            scaled_embedding_shard_launch(
                ctx,
                out_d.unsafe_ptr(),
                tok_d.unsafe_ptr(),
                table_d.unsafe_ptr(),
                1,
                vocab_start,
                2,
                hidden,
                1.0,
            )


def main() raises:
    var scale = Float16(53.0625)
    _check(
        1000,
        256,
        300,
        [300, 301, 1299, 299, 1300, 0, 777, 777, 1000, wraps_into_shard],
        scale,
        "few tokens",
    )
    var many = List[Int]()
    for i in range(40):
        many.append(250 + i * 29)
    many.append(wraps_into_shard)
    _check(1000, 256, 300, many, scale, "many tokens")
    # The production width, one decode token, inside and outside a shard.
    _check(4096, 2816, 0, [4095], scale, "gemma4 width, inside")
    _check(4096, 2816, 4096, [17], scale, "gemma4 width, outside")
    _check_rejects_start((1 << 32) + 300)
    print("All embedding shard tests passed.")
