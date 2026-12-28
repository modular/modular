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

"""Direct dragonfly tests for explicit-ID, cache-free RoPE."""

from std.math import isnan
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic import rope_with_position_ids_npu


comptime DTYPE = DType.float16
comptime HEAD_DIM = 128


def run_case(name: String, tokens: Int, heads: Int, ids_mode: Int) raises:
    var input_h = List(
        length=tokens * heads * HEAD_DIM,
        fill_with=lambda (i: Int) -> Scalar[DTYPE]: Scalar[DTYPE](
            Float32((i % 29) - 14) / 17.0
        ),
    )
    var output_h = List(length=tokens * heads * HEAD_DIM, fill=Scalar[DTYPE](0))
    var reference_h = List(
        length=tokens * heads * HEAD_DIM, fill=Scalar[DTYPE](0)
    )
    var freqs_h = List(length=tokens * HEAD_DIM, fill=Scalar[DTYPE](0))
    var ids_h = List(length=tokens, fill=UInt32(0))

    for p in range(tokens):
        if ids_mode == 0:
            ids_h[p] = UInt32(p)
        elif ids_mode == 1:
            ids_h[p] = UInt32(tokens - 1 - p)
        else:
            ids_h[p] = 0
    # Deliberately distinct, finite rows; row zero is identity.
    for p in range(tokens):
        for pair in range(HEAD_DIM // 2):
            var base = p * HEAD_DIM + 2 * pair
            if p == 0:
                freqs_h[base] = 1
                freqs_h[base + 1] = 0
            else:
                var angle = Float32((p + pair) % 7) / 8.0
                freqs_h[base] = Scalar[DTYPE](1.0 - angle * angle / 2.0)
                freqs_h[base + 1] = Scalar[DTYPE](angle)

    # Independent host FP32 reference.
    for token in range(tokens):
        var row = Int(ids_h[token]) * HEAD_DIM
        for head in range(heads):
            var offset = token * heads * HEAD_DIM + head * HEAD_DIM
            for pair in range(HEAD_DIM // 2):
                var a = Float32(input_h[offset + 2 * pair])
                var b = Float32(input_h[offset + 2 * pair + 1])
                var c = Float32(freqs_h[row + 2 * pair])
                var s = Float32(freqs_h[row + 2 * pair + 1])
                reference_h[offset + 2 * pair] = Scalar[DTYPE](a * c - b * s)
                reference_h[offset + 2 * pair + 1] = Scalar[DTYPE](
                    a * s + b * c
                )

    with DeviceContext.qaic() as ctx:
        var input_d = ctx.enqueue_create_buffer[DTYPE](
            tokens * heads * HEAD_DIM
        )
        var output_d = ctx.enqueue_create_buffer[DTYPE](
            tokens * heads * HEAD_DIM
        )
        var freqs_d = ctx.enqueue_create_buffer[DTYPE](tokens * HEAD_DIM)
        var ids_d = ctx.enqueue_create_buffer[.uint32](tokens)
        ctx.enqueue_copy(input_d, input_h)
        ctx.enqueue_copy(freqs_d, freqs_h)
        ctx.enqueue_copy(ids_d, ids_h)
        rope_with_position_ids_npu[interleaved=True](
            input_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            ids_d.unsafe_ptr().as_unsafe_any_origin(),
            output_d.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            heads,
            HEAD_DIM,
            HEAD_DIM,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output_h, output_d)
        ctx.synchronize()

    var maximum_error: Float32 = 0
    for i in range(tokens * heads * HEAD_DIM):
        var got = Float32(output_h[i])
        var error = abs(got - Float32(reference_h[i]))
        # NaN fails the comparison because `NaN > atol` is false.
        if isnan(got):
            print(name, ": NaN at ", i)
            exit(1)
        if error > maximum_error:
            maximum_error = error
    print(name, " maximum_error=", maximum_error)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = input_h^
    _ = freqs_h^
    _ = ids_h^
    if maximum_error > 2e-3:
        exit(1)


def run_partial_case[
    interleaved: Bool, head_dim: Int, rotary_dim: Int
](name: String, tokens: Int, heads: Int) raises:
    """Checks `rotary_dim < head_dim`: the leading channels rotate under
    `interleaved`'s pairing, and the trailing channels pass through
    bit-identical."""
    comptime half = rotary_dim // 2
    var n = tokens * heads * head_dim
    var input_h = List(
        length=n,
        fill_with=lambda (i: Int) -> Scalar[DTYPE]: Scalar[DTYPE](
            Float32((i % 23) - 11) / 13.0
        ),
    )
    var output_h = List(length=n, fill=Scalar[DTYPE](0))
    var reference_h = List(length=n, fill=Scalar[DTYPE](0))
    var freqs_h = List(length=tokens * rotary_dim, fill=Scalar[DTYPE](0))
    var ids_h = List(
        length=tokens,
        fill_with=lambda (p: Int) {tokens} -> UInt32: UInt32(tokens - 1 - p),
    )

    for p in range(tokens):
        for pair in range(half):
            var base = p * rotary_dim + 2 * pair
            var angle = Float32((p + pair) % 5) / 6.0
            freqs_h[base] = Scalar[DTYPE](1.0 - angle * angle / 2.0)
            freqs_h[base + 1] = Scalar[DTYPE](angle)

    for token in range(tokens):
        var row = Int(ids_h[token]) * rotary_dim
        for head in range(heads):
            var offset = token * heads * head_dim + head * head_dim
            for pair in range(half):
                # Interleaved pairs neighbours; rotate-half pairs channel
                # `pair` with `pair + half`.
                var re = offset + 2 * pair if interleaved else offset + pair
                var im = re + 1 if interleaved else re + half
                var a = Float32(input_h[re])
                var b = Float32(input_h[im])
                var c = Float32(freqs_h[row + 2 * pair])
                var s = Float32(freqs_h[row + 2 * pair + 1])
                reference_h[re] = Scalar[DTYPE](a * c - b * s)
                reference_h[im] = Scalar[DTYPE](a * s + b * c)
            for d in range(rotary_dim, head_dim):
                reference_h[offset + d] = input_h[offset + d]

    with DeviceContext.qaic() as ctx:
        var input_d = ctx.enqueue_create_buffer[DTYPE](n)
        var output_d = ctx.enqueue_create_buffer[DTYPE](n)
        var freqs_d = ctx.enqueue_create_buffer[DTYPE](tokens * rotary_dim)
        var ids_d = ctx.enqueue_create_buffer[.uint32](tokens)
        ctx.enqueue_copy(input_d, input_h)
        ctx.enqueue_copy(freqs_d, freqs_h)
        ctx.enqueue_copy(ids_d, ids_h)
        rope_with_position_ids_npu[interleaved=interleaved](
            input_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            ids_d.unsafe_ptr().as_unsafe_any_origin(),
            output_d.unsafe_ptr().as_unsafe_any_origin(),
            tokens,
            heads,
            head_dim,
            rotary_dim,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output_h, output_d)
        ctx.synchronize()

    var maximum_error: Float32 = 0
    var pass_through_mismatches = 0
    for i in range(n):
        var got = Float32(output_h[i])
        var want = Float32(reference_h[i])
        if isnan(got):
            print(name, ": NaN at ", i)
            exit(1)
        if i % head_dim >= rotary_dim and output_h[i] != input_h[i]:
            pass_through_mismatches += 1
        var error = abs(got - want)
        if error > maximum_error:
            maximum_error = error
    print(
        name,
        " maximum_error=",
        maximum_error,
        " pass_through_mismatches=",
        pass_through_mismatches,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = freqs_h^
    _ = ids_h^
    if maximum_error > 2e-3 or pass_through_mismatches > 0:
        exit(1)


def main() raises:
    run_case("identity", 512, 24, 0)
    run_case("small_identity", 4, 2, 0)
    run_case("reversed_ids", 8, 3, 1)
    run_case("all_zero_ids", 8, 3, 2)
    run_partial_case[True, 128, 64]("partial_interleaved_128_64", 9, 4)
    run_partial_case[False, 128, 64]("partial_rotate_half_128_64", 9, 4)
    run_partial_case[False, 128, 32]("partial_rotate_half_128_32", 5, 3)
    # Rotation and pass-through widths that leave a scalar tail.
    run_partial_case[True, 128, 96]("partial_interleaved_128_96", 7, 2)
    run_partial_case[False, 256, 192]("partial_rotate_half_256_192", 6, 2)
