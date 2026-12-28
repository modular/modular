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

from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.rope_split_store import (
    rope_split_store_paged_ragged_npu,
)


comptime DTYPE = DType.float16


def rope_split_store_test[interleaved: Bool](head_size: Int) raises:
    """Ragged batch + paged cache; runs the kernel and checks the roped Q
    output and the scattered K/V cache against a host fp32 reference.

    `head_size` is a runtime arg so the same body covers the tiny shape (32,
    exercising only the scalar tail of the vectorized kernel) and a Gemma4-like
    size (256, exercising the full HVX width-64 vector path)."""
    comptime dtype = DTYPE

    # Gemma4-tiny-like shapes.
    var num_q_heads = 4
    var num_kv_heads = 2
    var q_dim = num_q_heads * head_size  # 128
    var kv_dim = num_kv_heads * head_size  # 64
    var combined_dim = q_dim + 2 * kv_dim  # 256 (Q | K | V)
    var half = head_size // 2
    var v_col0 = q_dim + kv_dim  # first V column in a qkv row

    # Two ragged sequences of lengths 3 and 5 (fresh: cache_length = 0).
    var batch_size = 2
    var total_seq_len = 8
    var max_pos = 16  # rows in the freqs table

    # Paged KV cache: small pages so seq1 (len 5) spans two blocks.
    var page_size = 4
    var num_layers = 2
    var layer_idx = 1  # non-zero layer to exercise the layer offset
    var num_blocks = 8
    var max_blocks = 2  # lookup_table columns per sequence
    var lut_stride = max_blocks
    var kv_row = num_kv_heads * head_size  # 64
    var blocks_count = (
        num_blocks * 2 * num_layers * page_size * num_kv_heads * head_size
    )
    var blk_stride0 = 2 * num_layers * page_size * kv_row
    var k_kv_off = layer_idx * page_size * kv_row  # kv_idx 0 (K) + layer
    var v_kv_off = num_layers * page_size * kv_row + k_kv_off  # kv_idx 1 (V)

    print(
        "=== rope_split_store  interleaved=",
        interleaved,
        " q_heads=",
        num_q_heads,
        " kv_heads=",
        num_kv_heads,
        " head_size=",
        head_size,
        " page_size=",
        page_size,
        " layer=",
        layer_idx,
        " ===",
    )

    var qkv_h = List(length=total_seq_len * combined_dim, fill=Scalar[dtype](0))
    var qout_h = List(length=total_seq_len * q_dim, fill=Scalar[dtype](0))
    var qref_h = List(length=total_seq_len * q_dim, fill=Scalar[dtype](0))
    var freqs_h = List(length=max_pos * head_size, fill=Scalar[dtype](0))
    var blocks_h = List(length=blocks_count, fill=Scalar[dtype](0))
    var blocks_ref = List(length=blocks_count, fill=Scalar[dtype](0))

    # Ragged offsets: seq0 = [0,3), seq1 = [3,8). Fresh => no prior cache.
    var roff_h: List[UInt32] = [0, 3, 8]
    var clen_h = List(length=batch_size, fill=UInt32(0))

    # Non-identity page table (exercises the gather):
    #   seq0 logical block 0 -> physical 3
    #   seq1 logical block 0 -> physical 1, logical block 1 -> physical 4
    var lut_h: List[UInt32] = [
        3,
        0,  # unused (seq0 len 3 < page_size)
        1,
        4,
    ]

    # Deterministic fill. `freqs` need not be true cos/sin: kernel and
    # reference read the same array, so any values validate the math.
    var rng_state = UInt32(0xC0FFEE)

    def next_rand_signed() {mut rng_state} -> Float64:
        rng_state ^= rng_state << 13
        rng_state ^= rng_state >> 17
        rng_state ^= rng_state << 5
        return Float64(rng_state & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(total_seq_len * combined_dim):
        qkv_h[i] = Scalar[dtype](next_rand_signed() * 0.5)
    for i in range(max_pos * head_size):
        freqs_h[i] = Scalar[dtype](next_rand_signed())

    # --- Host reference, mirroring the kernel exactly (fp32 math). ---
    for token in range(total_seq_len):
        var bi = 0
        for b in range(batch_size):
            if token < Int(roff_h[b + 1]):
                bi = b
                break
        var ti = token - Int(roff_h[bi])
        var pos = Int(clen_h[bi]) + ti

        # Q region: RoPE.
        var freq_row = pos * head_size
        for head in range(num_q_heads):
            var qkv_head = token * combined_dim + head * head_size
            var q_head = token * q_dim + head * head_size
            for p in range(half):
                var cos = Float32(freqs_h[freq_row + 2 * p])
                var sin = Float32(freqs_h[freq_row + 2 * p + 1])
                comptime if interleaved:
                    var x_re = Float32(qkv_h[qkv_head + 2 * p])
                    var x_im = Float32(qkv_h[qkv_head + 2 * p + 1])
                    qref_h[q_head + 2 * p] = Scalar[dtype](
                        x_re * cos - x_im * sin
                    )
                    qref_h[q_head + 2 * p + 1] = Scalar[dtype](
                        x_re * sin + x_im * cos
                    )
                else:
                    var x_re = Float32(qkv_h[qkv_head + p])
                    var x_im = Float32(qkv_h[qkv_head + p + half])
                    qref_h[q_head + p] = Scalar[dtype](x_re * cos - x_im * sin)
                    qref_h[q_head + p + half] = Scalar[dtype](
                        x_re * sin + x_im * cos
                    )

        # K + V regions: scatter into the paged cache.
        var lut_block, tok_in_block = divmod(pos, page_size)
        var block_idx = Int(lut_h[bi * lut_stride + lut_block])
        var row_off = block_idx * blk_stride0 + tok_in_block * kv_row
        for kv_head in range(num_kv_heads):
            var head_off = row_off + kv_head * head_size
            # K: rope -> kv_idx 0.
            var k_src = token * combined_dim + q_dim + kv_head * head_size
            var k_dst = k_kv_off + head_off
            for p in range(half):
                var cos = Float32(freqs_h[freq_row + 2 * p])
                var sin = Float32(freqs_h[freq_row + 2 * p + 1])
                comptime if interleaved:
                    var x_re = Float32(qkv_h[k_src + 2 * p])
                    var x_im = Float32(qkv_h[k_src + 2 * p + 1])
                    blocks_ref[k_dst + 2 * p] = Scalar[dtype](
                        x_re * cos - x_im * sin
                    )
                    blocks_ref[k_dst + 2 * p + 1] = Scalar[dtype](
                        x_re * sin + x_im * cos
                    )
                else:
                    var x_re = Float32(qkv_h[k_src + p])
                    var x_im = Float32(qkv_h[k_src + p + half])
                    blocks_ref[k_dst + p] = Scalar[dtype](
                        x_re * cos - x_im * sin
                    )
                    blocks_ref[k_dst + p + half] = Scalar[dtype](
                        x_re * sin + x_im * cos
                    )
            # V: copy -> kv_idx 1.
            var v_src = token * combined_dim + v_col0 + kv_head * head_size
            var v_dst = v_kv_off + head_off
            for d in range(head_size):
                blocks_ref[v_dst + d] = qkv_h[v_src + d]

    # --- Device run. ---
    with DeviceContext.qaic() as ctx:
        var qkv_d = ctx.enqueue_create_buffer[dtype](
            total_seq_len * combined_dim
        )
        var qout_d = ctx.enqueue_create_buffer[dtype](total_seq_len * q_dim)
        var freqs_d = ctx.enqueue_create_buffer[dtype](max_pos * head_size)
        var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
        var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
        var lut_d = ctx.enqueue_create_buffer[.uint32](batch_size * max_blocks)
        var blocks_d = ctx.enqueue_create_buffer[dtype](blocks_count)

        ctx.enqueue_copy(qkv_d, qkv_h)
        ctx.enqueue_copy(qout_d, qout_h)
        ctx.enqueue_copy(freqs_d, freqs_h)
        ctx.enqueue_copy(roff_d, roff_h)
        ctx.enqueue_copy(clen_d, clen_h)
        ctx.enqueue_copy(lut_d, lut_h)
        ctx.enqueue_copy(blocks_d, blocks_h)  # zero-init the pool
        ctx.synchronize()

        rope_split_store_paged_ragged_npu[interleaved=interleaved](
            qkv_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            qout_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            blocks_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            total_seq_len,
            batch_size,
            q_dim,
            combined_dim,
            head_size,
            num_kv_heads,
            num_layers,
            page_size,
            lut_stride,
            layer_idx,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(qout_h, qout_d)
        ctx.enqueue_copy(blocks_h, blocks_d)
        ctx.synchronize()

    # --- Compare. ---
    var q_err: Float32 = 0.0
    for i in range(total_seq_len * q_dim):
        var d = abs(Float32(qout_h[i]) - Float32(qref_h[i]))
        if d > q_err:
            q_err = d

    var cache_err: Float32 = 0.0
    for i in range(blocks_count):
        var d = abs(Float32(blocks_h[i]) - Float32(blocks_ref[i]))
        if d > cache_err:
            cache_err = d

    var atol: Float32 = 2e-2
    print("  q_err:", q_err, " kv_cache_err:", cache_err, " atol:", atol)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = qkv_h^
    _ = freqs_h^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^

    if q_err > atol or cache_err > atol:
        print("  FAIL")
        exit(1)
    print("  PASS")


def main() raises:
    # Gemma4 uses non-interleaved (HF rotate_half); also cover interleaved.
    # head_size=32: half=16 < W, scalar-tail only.
    # head_size=256: half=128 = 2 full HVX width-64 vector iterations.
    rope_split_store_test[interleaved=False](32)
    rope_split_store_test[interleaved=True](32)
    rope_split_store_test[interleaved=False](256)
    rope_split_store_test[interleaved=True](256)
