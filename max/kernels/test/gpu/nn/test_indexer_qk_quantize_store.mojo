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
"""The one-launch indexer query and key epilogue matches the two launches.

`indexer_qk_ssmax_rope_quantize_store` must write the query, its scales, the
cached keys and their scales bit for bit as `indexer_q_ssmax_rope_quantize`
and `indexer_k_quantize_store` write them. The rows span two requests with
nonzero cache lengths, one of them across a page boundary, so a row that
took the wrong request, rope position or cache slot moves bytes; and the
launch holds rows past the last offset, which both arms must leave alone.
"""

from std.math import ceildiv
from std.memory import bitcast
from std.sys.defines import get_defined_int
from std.testing import assert_equal
from kv_cache.types import KVCacheStaticParams
from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.indexer_qk_quantize import (
    indexer_k_quantize_store,
    indexer_q_ssmax_rope_quantize,
    indexer_qk_ssmax_rope_quantize_store,
)
from nn.kv_cache import generic_get_paged_cache_with_scales

comptime _HEAD_DIM = 128
comptime _HEADS = 32
comptime _ROPE_DIM = 64
comptime _KEY_OFFSET = 576
"""Columns before the key in the merged projection: latent plus rope slice."""
comptime _PAGE_SIZE = 128
comptime _CACHED_0 = 5
comptime _CACHED_1 = 130
"""The two requests' cached tokens; the second's rows start past a page."""
comptime _EMPTY = UInt8(0xAB)

comptime STEPS = get_defined_int["STEPS", 1]()
"""Launches per arm; `-D STEPS=100` repeats each for a profiler to time.
The arms are idempotent, so the bytes compared do not change."""


def _value(seed: Int) -> BFloat16:
    return (Float32(seed % 97 - 48) / 16).cast[.bfloat16]()


def _append_bytes(mut out: List[UInt8], v: Float32):
    for byte in range(4):
        out.append(
            UInt8((bitcast[.uint32](v) >> UInt32(byte * 8)) & UInt32(0xFF))
        )


def _run[
    rows: Int, live: Int, fused: Bool
](ctx: DeviceContext) raises -> List[UInt8]:
    """Runs one arm and returns its query, query scales, key cache and key
    scales, as bytes. `live` rows of `rows` belong to the two requests."""
    comptime split = live // 2
    comptime key_width = _KEY_OFFSET + _HEAD_DIM
    comptime pages_per_req = ceildiv(_CACHED_1 + rows, _PAGE_SIZE)
    comptime num_pages = 2 * pages_per_req
    comptime page_elements = _PAGE_SIZE * _HEAD_DIM
    comptime positions_max = _CACHED_1 + rows
    comptime q_size = rows * _HEADS * _HEAD_DIM

    var q = ctx.enqueue_create_host_buffer[.bfloat16](q_size)
    var positions = ctx.enqueue_create_host_buffer[.uint32](rows)
    var ssmax_s = ctx.enqueue_create_host_buffer[.bfloat16](_HEADS)
    var ssmax_b = ctx.enqueue_create_host_buffer[.bfloat16](_HEADS)
    var keys = ctx.enqueue_create_host_buffer[.bfloat16](rows * key_width)
    var gamma = ctx.enqueue_create_host_buffer[.bfloat16](_HEAD_DIM)
    var beta = ctx.enqueue_create_host_buffer[.bfloat16](_HEAD_DIM)
    var freqs = ctx.enqueue_create_host_buffer[.bfloat16](
        positions_max * _ROPE_DIM
    )
    var offsets = ctx.enqueue_create_host_buffer[.uint32](3)
    var cache_lengths = ctx.enqueue_create_host_buffer[.uint32](2)
    var max_prompt = ctx.enqueue_create_host_buffer[.uint32](1)
    var max_cache = ctx.enqueue_create_host_buffer[.uint32](1)
    var lut = ctx.enqueue_create_host_buffer[.uint32](num_pages)
    var page_stride = ctx.enqueue_create_host_buffer[.int64](1)
    var scales_page_stride = ctx.enqueue_create_host_buffer[.int64](1)

    for i in range(q_size):
        q[i] = _value(i * 7 + 3)
    for h in range(_HEADS):
        ssmax_s[h] = (Float32(1) + Float32(h % 5) / 8).cast[.bfloat16]()
        ssmax_b[h] = (Float32(h % 3) / 16).cast[.bfloat16]()
    for row in range(rows):
        var cached = _CACHED_0 if row < split else _CACHED_1
        var start = 0 if row < split else split
        positions[row] = UInt32(cached + row - start)
        for col in range(key_width):
            keys[row * key_width + col] = BFloat16(3.0)
        for col in range(_HEAD_DIM):
            keys[row * key_width + _KEY_OFFSET + col] = _value(
                row * 17 + col * 13
            )
    for col in range(_HEAD_DIM):
        gamma[col] = (Float32(1) + Float32((col * 5) % 11 - 5) / 64).cast[
            .bfloat16
        ]()
        beta[col] = (Float32((col * 7) % 13 - 6) / 32).cast[.bfloat16]()
    for pos in range(positions_max):
        for col in range(_ROPE_DIM):
            var phase = (pos + col // 2) % 4
            var quarter = 1.0 if phase == 0 else (-1.0 if phase == 2 else 0.0)
            freqs[pos * _ROPE_DIM + col] = quarter.cast[.bfloat16]()
    offsets[0] = 0
    offsets[1] = UInt32(split)
    offsets[2] = UInt32(live)
    cache_lengths[0] = UInt32(_CACHED_0)
    cache_lengths[1] = UInt32(_CACHED_1)
    max_prompt[0] = UInt32(live - split)
    max_cache[0] = UInt32(_CACHED_1)
    for page in range(num_pages):
        lut[page] = UInt32(page)
    page_stride[0] = -1
    scales_page_stride[0] = -1

    var d_q = ctx.enqueue_create_buffer[.bfloat16](q_size)
    var d_positions = ctx.enqueue_create_buffer[.uint32](rows)
    var d_ssmax_s = ctx.enqueue_create_buffer[.bfloat16](_HEADS)
    var d_ssmax_b = ctx.enqueue_create_buffer[.bfloat16](_HEADS)
    var d_keys = ctx.enqueue_create_buffer[.bfloat16](rows * key_width)
    var d_gamma = ctx.enqueue_create_buffer[.bfloat16](_HEAD_DIM)
    var d_beta = ctx.enqueue_create_buffer[.bfloat16](_HEAD_DIM)
    var d_freqs = ctx.enqueue_create_buffer[.bfloat16](
        positions_max * _ROPE_DIM
    )
    var d_offsets = ctx.enqueue_create_buffer[.uint32](3)
    var d_cache_lengths = ctx.enqueue_create_buffer[.uint32](2)
    var d_lut = ctx.enqueue_create_buffer[.uint32](num_pages)
    var d_q_out = ctx.enqueue_create_buffer[.uint8](q_size)
    var d_scale_out = ctx.enqueue_create_buffer[.uint8](rows * _HEADS)
    var d_blocks = ctx.enqueue_create_buffer[.uint8](num_pages * page_elements)
    var d_scales = ctx.enqueue_create_buffer[.float32](num_pages * _PAGE_SIZE)
    var host_scales = ctx.enqueue_create_host_buffer[.float32](
        num_pages * _PAGE_SIZE
    )

    ctx.enqueue_copy(dst_buf=d_q, src_buf=q)
    ctx.enqueue_copy(dst_buf=d_positions, src_buf=positions)
    ctx.enqueue_copy(dst_buf=d_ssmax_s, src_buf=ssmax_s)
    ctx.enqueue_copy(dst_buf=d_ssmax_b, src_buf=ssmax_b)
    ctx.enqueue_copy(dst_buf=d_keys, src_buf=keys)
    ctx.enqueue_copy(dst_buf=d_gamma, src_buf=gamma)
    ctx.enqueue_copy(dst_buf=d_beta, src_buf=beta)
    ctx.enqueue_copy(dst_buf=d_freqs, src_buf=freqs)
    ctx.enqueue_copy(dst_buf=d_offsets, src_buf=offsets)
    ctx.enqueue_copy(dst_buf=d_cache_lengths, src_buf=cache_lengths)
    ctx.enqueue_copy(dst_buf=d_lut, src_buf=lut)
    d_q_out.enqueue_fill(_EMPTY)
    d_scale_out.enqueue_fill(_EMPTY)
    d_blocks.enqueue_fill(_EMPTY)
    for i in range(num_pages * _PAGE_SIZE):
        host_scales[i] = -1.0
    ctx.enqueue_copy(dst_buf=d_scales, src_buf=host_scales)

    var fp8_blocks = rebind[MutPointer[Scalar[.float8_e4m3fn], MutAnyOrigin]](
        d_blocks.unsafe_ptr()
    )
    var collection = generic_get_paged_cache_with_scales[
        .float8_e4m3fn,
        .float32,
        KVCacheStaticParams(num_heads=1, head_size=_HEAD_DIM, is_mla=True),
        _PAGE_SIZE,
        _HEAD_DIM,
    ](
        TileTensor(
            fp8_blocks,
            row_major(
                Idx[num_pages],
                Idx[1],
                Idx[1],
                Idx[_PAGE_SIZE],
                Idx[1],
                Idx[_HEAD_DIM],
            ),
        ),
        # The collection resolves these on the host when it is built, so they
        # stay host-visible; the kernel reads the lengths and the LUT from the
        # device.
        TileTensor(page_stride, row_major(Idx[1])).as_imm(),
        TileTensor(d_cache_lengths, row_major(Idx[2])).as_imm(),
        TileTensor(d_lut, row_major(Idx[2], Idx[pages_per_req])).as_imm(),
        TileTensor(max_prompt, row_major(Idx[1])).as_imm(),
        TileTensor(max_cache, row_major(Idx[1])).as_imm(),
        TileTensor(
            d_scales,
            row_major(
                Idx[num_pages],
                Idx[1],
                Idx[1],
                Idx[_PAGE_SIZE],
                Idx[1],
                Idx[1],
            ),
        ),
        TileTensor(scales_page_stride, row_major(Idx[1])).as_imm(),
        TileTensor(d_lut, row_major(Idx[2], Idx[pages_per_req])).as_imm(),
    )
    var key_cache = collection.get_key_cache(Int(0))

    var q_out = TileTensor(
        rebind[MutPointer[Scalar[.float8_e4m3fn], MutAnyOrigin]](
            d_q_out.unsafe_ptr()
        ),
        row_major(Idx[rows], Idx[_HEADS], Idx[_HEAD_DIM]),
    )
    var scale_out = TileTensor(
        rebind[MutPointer[Scalar[.float8_e8m0fnu], MutAnyOrigin]](
            d_scale_out.unsafe_ptr()
        ),
        row_major(Idx[rows], Idx[_HEADS]),
    )
    var q_in = TileTensor(
        d_q, row_major(Idx[rows], Idx[_HEADS], Idx[_HEAD_DIM])
    ).as_imm()
    var positions_in = TileTensor(d_positions, row_major(Idx[rows])).as_imm()
    var s_in = TileTensor(d_ssmax_s, row_major(Idx[_HEADS])).as_imm()
    var b_in = TileTensor(d_ssmax_b, row_major(Idx[_HEADS])).as_imm()
    var keys_in = TileTensor(
        d_keys, row_major(Idx[rows], Idx[key_width])
    ).as_imm()
    var gamma_in = TileTensor(d_gamma, row_major(Idx[_HEAD_DIM])).as_imm()
    var beta_in = TileTensor(d_beta, row_major(Idx[_HEAD_DIM])).as_imm()
    var freqs_in = TileTensor(
        d_freqs, row_major(Idx[positions_max], Idx[_ROPE_DIM])
    ).as_imm()
    var offsets_in = TileTensor(d_offsets, row_major(Idx[3])).as_imm()
    var start_in = TileTensor(d_cache_lengths, row_major(Idx[2])).as_imm()

    for _ in range(STEPS):
        comptime if fused:
            indexer_qk_ssmax_rope_quantize_store[
                type_of(key_cache), .bfloat16, .bfloat16, _ROPE_DIM, _KEY_OFFSET
            ](
                q_out,
                scale_out,
                q_in,
                positions_in,
                s_in,
                b_in,
                key_cache,
                keys_in,
                gamma_in,
                beta_in,
                Float32(1e-6),
                freqs_in,
                offsets_in,
                start_in,
                ctx,
            )
        else:
            indexer_q_ssmax_rope_quantize[_ROPE_DIM](
                q_out,
                scale_out,
                q_in,
                positions_in,
                s_in,
                b_in,
                freqs_in,
                offsets_in,
                start_in,
                ctx,
            )
            indexer_k_quantize_store[
                type_of(key_cache), .bfloat16, .bfloat16, _ROPE_DIM, _KEY_OFFSET
            ](
                key_cache,
                keys_in,
                gamma_in,
                beta_in,
                Float32(1e-6),
                freqs_in,
                offsets_in,
                start_in,
                ctx,
            )

    var host_q = ctx.enqueue_create_host_buffer[.uint8](q_size)
    var host_scale = ctx.enqueue_create_host_buffer[.uint8](rows * _HEADS)
    var host_blocks = ctx.enqueue_create_host_buffer[.uint8](
        num_pages * page_elements
    )
    ctx.enqueue_copy(dst_buf=host_q, src_buf=d_q_out)
    ctx.enqueue_copy(dst_buf=host_scale, src_buf=d_scale_out)
    ctx.enqueue_copy(dst_buf=host_blocks, src_buf=d_blocks)
    ctx.enqueue_copy(dst_buf=host_scales, src_buf=d_scales)
    ctx.synchronize()

    var result = List[UInt8]()
    for i in range(q_size):
        result.append(host_q[i])
    for i in range(rows * _HEADS):
        result.append(host_scale[i])
    for i in range(num_pages * page_elements):
        result.append(host_blocks[i])
    for i in range(num_pages * _PAGE_SIZE):
        _append_bytes(result, host_scales[i])

    # The buffers outlive the collection's and the tiles' untracked views.
    _ = d_keys^
    _ = d_blocks^
    _ = d_scales^
    _ = d_q_out^
    _ = d_scale_out^
    return result^


def _case[rows: Int, live: Int](ctx: DeviceContext) raises:
    var separate = _run[rows, live, False](ctx)
    var fused = _run[rows, live, True](ctx)
    assert_equal(len(separate), len(fused))
    # Both halves wrote something, so an arm that skipped one cannot agree by
    # luck with one that also skipped it.
    comptime q_size = rows * _HEADS * _HEAD_DIM
    var q_written = 0
    var cache_written = 0
    for i in range(len(separate)):
        if separate[i] != _EMPTY:
            if i < q_size:
                q_written += 1
            elif i >= q_size + rows * _HEADS:
                cache_written += 1
    assert_equal(q_written > 0, True)
    assert_equal(cache_written > 0, True)
    var moved = 0
    for i in range(len(separate)):
        if fused[i] != separate[i]:
            moved += 1
    assert_equal(moved, 0)


def main() raises:
    with DeviceContext() as ctx:
        _case[2, 2](ctx)
        _case[32, 32](ctx)
        _case[37, 31](ctx)
        _case[1031, 1024](ctx)
    print("PASS the one-launch indexer epilogue matches the two launches")
