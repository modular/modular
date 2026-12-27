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
# `rope_split_store_paged_ragged_device` must give the same bits in `q_out`
# and in the whole KV pool on the launches a graph blob can make as on
# `rope_split_store_paged_ragged_npu`, the production launch of
# `kv_cache.rope_split_store.ragged.paged` on every core's HVX threads: the split
# of the work-items changes, not the work, so any difference is a bug.
# The fused MXINT8 store (`mx_block > 0` of the rows kernel) must hold the
# rows an independent host quantizer makes of the fp16 store's K and V.

from max.gpu.host import DeviceContext
from std.math import abs, ceildiv, floor, max, min
from std.sys import exit

from qaic_max import NPUExecutionConfiguration
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.rope_split_store import (
    mxint8_block,
    mxint8_row_stride,
    rope_split_store_paged_ragged_device,
    rope_split_store_paged_ragged_npu,
    rope_split_store_paged_ragged_rows_device,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import (
    hvx_mask,
    NPU_ALL_THREADS,
)


comptime DTYPE = DType.float16
comptime DataPtr = Pointer[Scalar[DTYPE], MutUnsafeUntrackedOrigin]
comptime IdxPtr = Pointer[UInt32, MutUnsafeUntrackedOrigin]


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_signed(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / 32768.0 - 1.0


@fieldwise_init
struct Args(Copyable, Movable):
    """The operands of one rope store step, on the device."""

    var qkv: DataPtr
    var freqs: DataPtr
    var q_out: DataPtr
    var row_offsets: IdxPtr
    var cache_lengths: IdxPtr
    var kv_blocks: DataPtr
    var lookup_table: IdxPtr
    var total_seq_len: Int
    var batch_size: Int
    var q_dim: Int
    var combined_dim: Int
    var head_size: Int
    var num_kv_heads: Int
    var num_layers: Int
    var page_size: Int
    var lut_stride: Int
    var layer_idx: Int


def _launch_production[interleaved: Bool](ctx: DeviceContext, a: Args) raises:
    rope_split_store_paged_ragged_npu[interleaved=interleaved](
        a.qkv.as_unsafe_any_origin(),
        a.freqs.as_unsafe_any_origin(),
        a.q_out.as_unsafe_any_origin(),
        a.row_offsets.as_unsafe_any_origin(),
        a.cache_lengths.as_unsafe_any_origin(),
        a.kv_blocks.as_unsafe_any_origin(),
        a.lookup_table.as_unsafe_any_origin(),
        a.total_seq_len,
        a.batch_size,
        a.q_dim,
        a.combined_dim,
        a.head_size,
        a.num_kv_heads,
        a.num_layers,
        a.page_size,
        a.lut_stride,
        a.layer_idx,
        ctx,
    )


def _launch_deferred[interleaved: Bool](ctx: DeviceContext, a: Args) raises:
    """The production launch over a cache the launch maps none of."""
    var num_blocks = a.batch_size * a.lut_stride
    var kv_row = a.num_kv_heads * a.head_size
    var kv_elems = num_blocks * 2 * a.num_layers * a.page_size * kv_row
    rope_split_store_paged_ragged_npu[
        interleaved=interleaved, deferred_kv=True
    ](
        a.qkv.as_unsafe_any_origin(),
        a.freqs.as_unsafe_any_origin(),
        a.q_out.as_unsafe_any_origin(),
        a.row_offsets.as_unsafe_any_origin(),
        a.cache_lengths.as_unsafe_any_origin(),
        DeferredBuffer[DTYPE](
            unsafe_device_ptr=a.kv_blocks.as_unsafe_any_origin(),
            count=kv_elems,
        ),
        a.lookup_table.as_unsafe_any_origin(),
        a.total_seq_len,
        a.batch_size,
        a.q_dim,
        a.combined_dim,
        a.head_size,
        a.num_kv_heads,
        a.num_layers,
        a.page_size,
        a.lut_stride,
        a.layer_idx,
        ctx,
    )


def _launch_device[
    num_cores: Int, interleaved: Bool
](ctx: DeviceContext, a: Args, block_dim: Int) raises:
    comptime kernel = rope_split_store_paged_ragged_device[
        dtype=DTYPE,
        freq_dtype=DTYPE,
        num_cores=num_cores,
        interleaved=interleaved,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(block_dim)
        ),
        compiled,
        a.qkv.as_unsafe_any_origin(),
        a.freqs.as_unsafe_any_origin(),
        a.q_out.as_unsafe_any_origin(),
        a.row_offsets.as_unsafe_any_origin(),
        a.cache_lengths.as_unsafe_any_origin(),
        a.kv_blocks.as_unsafe_any_origin(),
        a.lookup_table.as_unsafe_any_origin(),
        a.total_seq_len,
        a.batch_size,
        a.q_dim,
        a.combined_dim,
        a.head_size,
        a.num_kv_heads,
        a.num_layers,
        a.page_size,
        a.lut_stride,
        a.layer_idx,
    )


def _count_diff_elems(
    a: ImmPointer[Scalar[DTYPE], _], b: ImmPointer[Scalar[DTYPE], _], n: Int
) -> Int:
    """How many fp16 elements differ in their bits, for the production sanity
    checks: a written element can share a byte with the fill pattern, so the
    byte count would undercount there."""
    var a_bits = a.unsafe_bitcast[UInt16]()
    var b_bits = b.unsafe_bitcast[UInt16]()
    var diff = 0
    for i in range(n):
        if a_bits.unsafe_offset(i)[] != b_bits.unsafe_offset(i)[]:
            diff += 1
    return diff


def run_case[
    interleaved: Bool
](
    ctx: DeviceContext,
    label: String,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_size: Int,
    page_size: Int,
    batch_size: Int,
    q_len: Int,
    prior_len: Int,
    seed: UInt32,
) raises -> Bool:
    """Stores one step of `batch_size` sequences, each with `q_len` new tokens
    after `prior_len` cached ones, with the production launch, with the device
    function on three other launch shapes, and with the deferred-KV rows
    device, and compares the bits."""
    var total_seq_len = batch_size * q_len
    var q_dim = num_q_heads * head_size
    var kv_row = num_kv_heads * head_size
    var combined_dim = q_dim + 2 * kv_row
    # Two layers, storing the second, so a wrong layer offset shows.
    var num_layers = 2
    var layer_idx = 1
    var max_pos = prior_len + q_len
    var pages_per_seq = ceildiv(max_pos, page_size)
    var num_blocks = batch_size * pages_per_seq
    var qkv_elems = total_seq_len * combined_dim
    var q_elems = total_seq_len * q_dim
    var freq_elems = max_pos * head_size
    var kv_elems = num_blocks * 2 * num_layers * page_size * kv_row
    var lut_elems = batch_size * pages_per_seq

    var unwritten = Scalar[DTYPE](-7.0)
    var qkv_h = List(length=qkv_elems, fill=Scalar[DTYPE](0))
    var freqs_h = List(length=freq_elems, fill=Scalar[DTYPE](0))
    var q_init = List(length=q_elems, fill=unwritten)
    var kv_init = List(length=kv_elems, fill=unwritten)
    var roff_h = List(
        length=batch_size + 1,
        fill_with=lambda (b: Int) {q_len} -> UInt32: UInt32(b * q_len),
    )
    var clen_h = List(length=batch_size, fill=UInt32(prior_len))
    # Physical blocks in reverse, so the lookup matters.
    var lut_h = List(
        length=lut_elems,
        fill_with=lambda (i: Int) {num_blocks} -> UInt32: UInt32(
            num_blocks - 1 - i
        ),
    )

    var rng = Rng(seed)
    for i in range(qkv_elems):
        qkv_h[i] = Scalar[DTYPE](rng.next_signed() * 0.5)
    for i in range(freq_elems):
        freqs_h[i] = Scalar[DTYPE](rng.next_signed())

    var qkv_d = ctx.enqueue_create_buffer[DTYPE](qkv_elems)
    var freqs_d = ctx.enqueue_create_buffer[DTYPE](freq_elems)
    var q_d = ctx.enqueue_create_buffer[DTYPE](q_elems)
    var kv_d = ctx.enqueue_create_buffer[DTYPE](kv_elems)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](lut_elems)
    ctx.enqueue_copy(qkv_d, qkv_h)
    ctx.enqueue_copy(freqs_d, freqs_h)
    ctx.enqueue_copy(roff_d, roff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)

    var args = Args(
        qkv_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        freqs_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        q_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        roff_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        clen_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        kv_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        lut_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        total_seq_len,
        batch_size,
        q_dim,
        combined_dim,
        head_size,
        num_kv_heads,
        num_layers,
        page_size,
        pages_per_seq,
        layer_idx,
    )

    var q_ref = List(length=q_elems, fill=Scalar[DTYPE](0))
    var kv_ref = List(length=kv_elems, fill=Scalar[DTYPE](0))
    var q_h = List(length=q_elems, fill=Scalar[DTYPE](0))
    var kv_h = List(length=kv_elems, fill=Scalar[DTYPE](0))

    ctx.enqueue_copy(q_d, q_init)
    ctx.enqueue_copy(kv_d, kv_init)
    _launch_production[interleaved](ctx, args)
    ctx.enqueue_copy(q_ref, q_d)
    ctx.enqueue_copy(kv_ref, kv_d)
    ctx.synchronize()

    # The production launch must write all of `q_out` and the K and V rows of
    # every token, or the comparisons below prove little.
    var q_unwritten = q_elems - _count_diff_elems(
        q_ref.unsafe_ptr(), q_init.unsafe_ptr(), q_elems
    )
    var kv_written = _count_diff_elems(
        kv_ref.unsafe_ptr(), kv_init.unsafe_ptr(), kv_elems
    )
    var kv_expected = 2 * total_seq_len * kv_row
    var passed = q_unwritten == 0 and kv_written == kv_expected
    print(
        "  ",
        label,
        ": production q_out unwritten=",
        q_unwritten,
        " kv written=",
        kv_written,
        "/",
        kv_expected,
    )

    for launch in range(4):
        ctx.enqueue_copy(q_d, q_init)
        ctx.enqueue_copy(kv_d, kv_init)
        var name: String
        match launch:
            case 0:
                name = "all cores, all threads"
                _launch_device[DRAGONFLY_NUM_CORES, interleaved](
                    ctx, args, NPU_ALL_THREADS
                )
            case 1:
                name = "3 cores, all threads"
                _launch_device[3, interleaved](ctx, args, NPU_ALL_THREADS)
            case 2:
                name = "1 core, HVX threads"
                _launch_device[1, interleaved](ctx, args, hvx_mask())
            case _:
                name = "deferred-KV production"
                _launch_deferred[interleaved](ctx, args)
        ctx.enqueue_copy(q_h, q_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.synchronize()
        var q_diff = _count_diff_elems(
            q_h.unsafe_ptr(), q_ref.unsafe_ptr(), q_elems
        )
        var kv_diff = _count_diff_elems(
            kv_h.unsafe_ptr(), kv_ref.unsafe_ptr(), kv_elems
        )
        var ok = q_diff == 0 and kv_diff == 0
        passed = passed and ok
        print(
            "    ",
            name,
            ": q_out mismatches=",
            q_diff,
            " kv mismatches=",
            kv_diff,
            " ->",
            "PASS" if ok else "FAIL",
        )

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = qkv_h^
    _ = freqs_h^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^
    _ = qkv_d^
    _ = freqs_d^
    _ = q_d^
    _ = kv_d^
    _ = roff_d^
    _ = clen_d^
    _ = lut_d^
    return passed


def _round_even(x: Float32) -> Float32:
    var f = floor(x)
    var d = x - f
    if d < 0.5:
        return f
    if d > 0.5:
        return f + 1
    return f if Int(f) % 2 == 0 else f + 1


def run_fused_case[
    head_size: Int
](
    ctx: DeviceContext,
    label: String,
    num_q_heads: Int,
    num_kv_heads: Int,
    page_size: Int,
    batch_size: Int,
    q_len: Int,
    prior_len: Int,
    seed: UInt32,
) raises -> Bool:
    """Stores one step with the fused MXINT8 store and compares each K and V
    row with the host MXINT8 quantization of the host-roped K (fp16) and raw V:
    codes within one, scales within one fp16 ulp (HVX rounds the RoPE once)."""
    comptime BLOCK = mxint8_block[head_size]()
    comptime RB = mxint8_row_stride[head_size]()
    var total_seq_len = batch_size * q_len
    var q_dim = num_q_heads * head_size
    var kv_row = num_kv_heads * head_size
    var combined_dim = q_dim + 2 * kv_row
    var num_layers = 2
    var layer_idx = 1
    var max_pos = prior_len + q_len
    var pages_per_seq = ceildiv(max_pos, page_size)
    var num_blocks = batch_size * pages_per_seq
    var qkv_elems = total_seq_len * combined_dim
    var q_elems = total_seq_len * q_dim
    var freq_elems = max_pos * head_size
    var fused_row = num_kv_heads * RB
    # Two bytes per fp16 element of the buffer that carries the fused rows.
    var fused_elems = num_blocks * 2 * num_layers * page_size * fused_row // 2
    var lut_elems = batch_size * pages_per_seq

    var qkv_h = List(length=qkv_elems, fill=Scalar[DTYPE](0))
    var freqs_h = List(length=freq_elems, fill=Scalar[DTYPE](0))
    var q_init = List(length=q_elems, fill=Scalar[DTYPE](-7.0))
    var fused_init = List(length=fused_elems, fill=Scalar[DTYPE](-7.0))
    var roff_h = List(
        length=batch_size + 1,
        fill_with=lambda (b: Int) {q_len} -> UInt32: UInt32(b * q_len),
    )
    var clen_h = List(length=batch_size, fill=UInt32(prior_len))
    var lut_h = List(
        length=lut_elems,
        fill_with=lambda (i: Int) {num_blocks} -> UInt32: UInt32(
            num_blocks - 1 - i
        ),
    )
    var rng = Rng(seed)
    for i in range(qkv_elems):
        qkv_h[i] = Scalar[DTYPE](rng.next_signed() * 0.5)
    for i in range(freq_elems):
        freqs_h[i] = Scalar[DTYPE](rng.next_signed())

    var qkv_d = ctx.enqueue_create_buffer[DTYPE](qkv_elems)
    var freqs_d = ctx.enqueue_create_buffer[DTYPE](freq_elems)
    var q_d = ctx.enqueue_create_buffer[DTYPE](q_elems)
    var fused_d = ctx.enqueue_create_buffer[DTYPE](fused_elems)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](lut_elems)
    # Every sequence starts at `freqs` row 0.
    var base_d = ctx.enqueue_create_buffer[.int32](batch_size)
    base_d.enqueue_fill(Int32(0))
    ctx.enqueue_copy(qkv_d, qkv_h)
    ctx.enqueue_copy(freqs_d, freqs_h)
    ctx.enqueue_copy(q_d, q_init)
    ctx.enqueue_copy(fused_d, fused_init)
    ctx.enqueue_copy(roff_d, roff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)

    var args = Args(
        qkv_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        freqs_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        q_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        roff_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        clen_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        fused_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        lut_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        total_seq_len,
        batch_size,
        q_dim,
        combined_dim,
        head_size,
        num_kv_heads,
        num_layers,
        page_size,
        pages_per_seq,
        layer_idx,
    )

    comptime kernel = rope_split_store_paged_ragged_rows_device[
        dtype=DTYPE,
        freq_dtype=DTYPE,
        num_cores=DRAGONFLY_NUM_CORES,
        interleaved=False,
        mx_block=BLOCK,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=DRAGONFLY_NUM_CORES,
            core_thread_mask=UInt32(NPU_ALL_THREADS),
        ),
        compiled,
        args.qkv.as_unsafe_any_origin(),
        args.freqs.as_unsafe_any_origin(),
        args.q_out.as_unsafe_any_origin(),
        args.row_offsets.as_unsafe_any_origin(),
        args.cache_lengths.as_unsafe_any_origin(),
        args.kv_blocks.as_unsafe_any_origin(),
        args.lookup_table.as_unsafe_any_origin(),
        args.total_seq_len,
        args.batch_size,
        args.q_dim,
        args.combined_dim,
        args.head_size,
        args.num_kv_heads,
        args.num_layers,
        args.page_size,
        args.lut_stride,
        args.layer_idx,
        base_d.unsafe_ptr()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .as_unsafe_any_origin(),
    )
    var fused_h = List(length=fused_elems, fill=Scalar[DTYPE](0))
    ctx.enqueue_copy(fused_h, fused_d)
    ctx.synchronize()

    var codes = fused_h.unsafe_ptr().unsafe_bitcast[Int8]()
    var scales = fused_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var bad = 0
    var worst_code = 0
    for b in range(batch_size):
        for t in range(q_len):
            var pos = prior_len + t
            var block = Int(lut_h[b * pages_per_seq + pos // page_size])
            var tok = pos % page_size
            var token = b * q_len + t
            var half = head_size // 2
            for h in range(num_kv_heads):
                for kind in range(2):
                    # Expected row: K rotated on the host (HF rotate_half,
                    # fp16 result), V straight from `qkv_h`.
                    var qoff = (
                        token * combined_dim
                        + q_dim
                        + kind * kv_row
                        + h * head_size
                    )
                    var vals = List(length=head_size, fill=Float32(0))
                    for i in range(head_size):
                        vals[i] = Float32(qkv_h[qoff + i])
                    if kind == 0:
                        for i in range(half):
                            var c = Float32(freqs_h[pos * head_size + 2 * i])
                            var sn = Float32(
                                freqs_h[pos * head_size + 2 * i + 1]
                            )
                            var a = Float32(qkv_h[qoff + i])
                            var bb = Float32(qkv_h[qoff + i + half])
                            vals[i] = Float32(Scalar[DTYPE](a * c - bb * sn))
                            vals[i + half] = Float32(
                                Scalar[DTYPE](a * sn + bb * c)
                            )
                    var dst = (
                        block * 2 * num_layers * page_size
                        + kind * num_layers * page_size
                        + layer_idx * page_size
                        + tok
                    ) * fused_row + h * RB
                    for blk in range(head_size // BLOCK):
                        var absmax = Float32(0)
                        for i in range(BLOCK):
                            absmax = max(
                                absmax,
                                abs(vals[blk * BLOCK + i]),
                            )
                        var scale = Float16(absmax * Float32(1.0 / 127.0))
                        var scale32 = Float32(scale)
                        var inv = Float32(0)
                        if scale32 > 0:
                            inv = Float32(1.0) / scale32
                        for i in range(BLOCK):
                            var x = vals[blk * BLOCK + i]
                            var q = min(
                                Float32(127),
                                max(Float32(-127), _round_even(x * inv)),
                            )
                            var dq = abs(
                                Int(
                                    codes.unsafe_offset(dst + blk * BLOCK + i)[]
                                )
                                - Int(q)
                            )
                            worst_code = max(worst_code, dq)
                            if dq > 1:
                                bad += 1
                        var got = scales.unsafe_offset(
                            (dst + head_size) // 2 + blk
                        )[]
                        var want = Int(scale.to_bits())
                        if abs(Int(got) - want) > 1:
                            bad += 1
    var ok = bad == 0
    print(
        "  ",
        label,
        ": fused row mismatches=",
        bad,
        " worst code diff=",
        worst_code,
        "->",
        "PASS" if ok else "FAIL",
    )
    _ = qkv_h^
    _ = freqs_h^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^
    _ = qkv_d^
    _ = freqs_d^
    _ = q_d^
    _ = fused_d^
    _ = roff_d^
    _ = clen_d^
    _ = lut_d^
    _ = base_d^
    return ok


def main() raises:
    print("== test_rope_split_store_device ==")
    var all_passed = True
    with DeviceContext.qaic() as ctx:
        # GPT-2 small: 12 heads of 64, one KV head per Q head. Its half-head
        # is narrower than an HVX vector, so RoPE takes the scalar path.
        all_passed &= run_case[interleaved=False](
            ctx,
            "gpt2 decode B=4 prior=200",
            12,
            12,
            64,
            128,
            4,
            1,
            200,
            0x1F2E3D4C,
        )
        all_passed &= run_case[interleaved=False](
            ctx,
            "gpt2 prefill B=2 q=37 prior=100",
            12,
            12,
            64,
            128,
            2,
            37,
            100,
            0x5B6A7988,
        )
        all_passed &= run_case[interleaved=False](
            ctx,
            "gpt2 prefill B=1 q=130 prior=0",
            12,
            12,
            64,
            128,
            1,
            130,
            0,
            0x9C8D7E6F,
        )
        # GQA with heads of 256, which take the HVX path, over small pages.
        all_passed &= run_case[interleaved=False](
            ctx,
            "gqa d=256 B=3 q=5 prior=29",
            8,
            2,
            256,
            16,
            3,
            5,
            29,
            0x13579BDF,
        )
        all_passed &= run_case[interleaved=True](
            ctx,
            "interleaved d=128 B=2 q=7 prior=10",
            4,
            2,
            128,
            16,
            2,
            7,
            10,
            0x2468ACE0,
        )
        # Fused MXINT8 rows: a ragged tail over 16-token pages and two KV heads.
        all_passed &= run_fused_case[256](
            ctx,
            "fused d=256 KV=2 B=2 q=37 prior=100",
            8,
            2,
            16,
            2,
            37,
            100,
            0x0F1E2D3C,
        )
        all_passed &= run_fused_case[128](
            ctx,
            "fused d=128 KV=4 B=3 q=5 prior=29",
            8,
            4,
            16,
            3,
            5,
            29,
            0x4B5A6978,
        )
        # The widest head the fused store takes (`_MAX_HEAD_DIM`): block 128,
        # row stride 544 B, scratch at its exact size.
        all_passed &= run_fused_case[512](
            ctx,
            "fused d=512 KV=1 B=1 q=3 prior=13",
            4,
            1,
            16,
            1,
            3,
            13,
            0x7A6B5C4D,
        )
    if not all_passed:
        print("FAIL")
        exit(1)
    print("PASS")
