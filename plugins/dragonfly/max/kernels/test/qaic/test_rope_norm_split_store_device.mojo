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

# `rope_norm_split_store_decode_kernel` must give the same bits in `q_out`, in
# the whole KV pool and, for an int8 cache, in its MXINT8 scales, on the
# launches a graph blob can make as `rope_norm_split_store_paged_ragged_npu`,
# the production launch of the `with_qk_norm` RoPE stores. The split of the
# work-items changes, not the work, so any difference is a bug.
#
# The fp16 cases also run the deferred-KV mode, where the cache reaches the
# kernel as a `DeferredBuffer` it maps block by block: it must give the same
# bits as the pointer mode, byte for byte over the whole pool.

from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.fused_attn_mxfp6 import (
    rope_norm_split_store_decode_kernel,
)
from builtin_kernels.qaic.rope_split_store import (
    mxint8_block,
    rope_norm_split_store_paged_ragged_npu,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.mapping import DeferredBuffer
from qaic_max.target import (
    hvx_mask,
    NPU_ALL_THREADS,
)


comptime DTYPE = DType.float16
comptime DataPtr = Pointer[Scalar[DTYPE], MutUnsafeUntrackedOrigin]
comptime IdxPtr = Pointer[UInt32, MutUnsafeUntrackedOrigin]
comptime ScalePtr = Pointer[Float16, MutUnsafeUntrackedOrigin]
comptime EPS = Float32(1e-6)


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
    """The operands of one RoPE store step, on the device. An int8 cache goes
    through the fp16-typed `kv_blocks`, as the ops pass it."""

    var qkv: DataPtr
    var freqs: DataPtr
    var q_out: DataPtr
    var row_offsets: IdxPtr
    var cache_lengths: IdxPtr
    var kv_blocks: DataPtr
    var lookup_table: IdxPtr
    var q_gamma: DataPtr
    var k_gamma: DataPtr
    var kv_scales: ScalePtr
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


def _launch_production[
    k_eq_v: Bool, cache_is_int8: Bool, mx_block: Int, interleaved: Bool = False
](ctx: DeviceContext, a: Args) raises:
    rope_norm_split_store_paged_ragged_npu[
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
    ](
        a.qkv.as_unsafe_any_origin(),
        a.freqs.as_unsafe_any_origin(),
        a.q_out.as_unsafe_any_origin(),
        a.row_offsets.as_unsafe_any_origin(),
        a.cache_lengths.as_unsafe_any_origin(),
        a.kv_blocks.as_unsafe_any_origin(),
        a.lookup_table.as_unsafe_any_origin(),
        a.q_gamma.as_unsafe_any_origin(),
        a.k_gamma.as_unsafe_any_origin(),
        a.kv_scales.as_unsafe_any_origin(),
        # The decode kernel pages the scales like the values.
        a.lookup_table.as_unsafe_any_origin(),
        # The per-head table, read only by the frozen per-head store.
        a.kv_scales.as_unsafe_any_origin(),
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
        EPS,
        ctx,
    )


def _launch_device[
    num_cores: Int,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int,
    interleaved: Bool = False,
](ctx: DeviceContext, a: Args, block_dim: Int) raises:
    comptime kernel = rope_norm_split_store_decode_kernel[
        dtype=DTYPE,
        freq_dtype=DTYPE,
        num_cores=num_cores,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        mx_block=mx_block,
        cache_is_int8=cache_is_int8,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(block_dim)
        ),
        compiled,
        a.q_out.as_unsafe_any_origin(),
        a.qkv.as_unsafe_any_origin(),
        a.freqs.as_unsafe_any_origin(),
        a.row_offsets.as_unsafe_any_origin(),
        a.cache_lengths.as_unsafe_any_origin(),
        a.kv_blocks.as_unsafe_any_origin(),
        a.lookup_table.as_unsafe_any_origin(),
        a.q_gamma.as_unsafe_any_origin(),
        a.k_gamma.as_unsafe_any_origin(),
        a.kv_scales.as_unsafe_any_origin(),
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
        EPS,
    )


def _launch_deferred_npu[
    k_eq_v: Bool, interleaved: Bool = False
](ctx: DeviceContext, a: Args, kv_elems: Int) raises:
    """The deferred-KV launch the `...with_qk_norm` op makes."""
    rope_norm_split_store_paged_ragged_npu[
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        deferred_kv=True,
    ](
        a.qkv.as_unsafe_any_origin(),
        a.freqs.as_unsafe_any_origin(),
        a.q_out.as_unsafe_any_origin(),
        a.row_offsets.as_unsafe_any_origin(),
        a.cache_lengths.as_unsafe_any_origin(),
        # The cache goes to the kernel unmapped; the kernel maps each block it
        # writes.
        DeferredBuffer[DTYPE](unsafe_device_ptr=a.kv_blocks, count=kv_elems),
        a.lookup_table.as_unsafe_any_origin(),
        a.q_gamma.as_unsafe_any_origin(),
        a.k_gamma.as_unsafe_any_origin(),
        # fp16: the scale pointers are never read; the small lookup table
        # stands in, as the op registration passes it.
        a.lookup_table.unsafe_bitcast[Float16]().as_unsafe_any_origin(),
        a.lookup_table.as_unsafe_any_origin(),
        a.lookup_table.unsafe_bitcast[Float16]().as_unsafe_any_origin(),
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
        EPS,
        ctx,
    )


def _launch_device_deferred[
    num_cores: Int, k_eq_v: Bool, interleaved: Bool = False
](ctx: DeviceContext, a: Args, kv_elems: Int, block_dim: Int) raises:
    """`rope_norm_split_store_decode_kernel` over a deferred-mapped cache."""
    comptime kernel = rope_norm_split_store_decode_kernel[
        dtype=DTYPE,
        freq_dtype=DTYPE,
        num_cores=num_cores,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        mx_block=32,
        cache_is_int8=False,
        deferred_kv=True,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(block_dim)
        ),
        compiled,
        a.q_out.as_unsafe_any_origin(),
        a.qkv.as_unsafe_any_origin(),
        a.freqs.as_unsafe_any_origin(),
        a.row_offsets.as_unsafe_any_origin(),
        a.cache_lengths.as_unsafe_any_origin(),
        DeferredBuffer[DTYPE](unsafe_device_ptr=a.kv_blocks, count=kv_elems),
        a.lookup_table.as_unsafe_any_origin(),
        a.q_gamma.as_unsafe_any_origin(),
        a.k_gamma.as_unsafe_any_origin(),
        a.kv_scales.as_unsafe_any_origin(),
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
        EPS,
    )


def _count_diff(
    a: ImmPointer[UInt8, _], b: ImmPointer[UInt8, _], n: Int
) -> Int:
    var diff = 0
    for i in range(n):
        if a.unsafe_offset(i)[] != b.unsafe_offset(i)[]:
            diff += 1
    return diff


def run_case[
    head_size: Int, k_eq_v: Bool, cache_is_int8: Bool, interleaved: Bool = False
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
    """Stores one step of `batch_size` sequences, each with `q_len` new tokens
    after `prior_len` cached ones, with the production launch and with the
    device function on three other launch shapes, and (fp16) with the two
    deferred-KV launches, and compares the bits."""
    comptime mx_block = mxint8_block[head_size]() if cache_is_int8 else 32
    var total_seq_len = batch_size * q_len
    var q_dim = num_q_heads * head_size
    var kv_row = num_kv_heads * head_size
    # Without a V projection, `qkv` holds Q and K only.
    var combined_dim = q_dim + (kv_row if k_eq_v else 2 * kv_row)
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
    var kv_bytes = kv_elems * (1 if cache_is_int8 else 2)
    var scale_elems = kv_elems // mx_block if cache_is_int8 else 1
    var lut_elems = batch_size * pages_per_seq

    var qkv_h = List(length=qkv_elems, fill=Scalar[DTYPE](0))
    var freqs_h = List(length=freq_elems, fill=Scalar[DTYPE](0))
    var q_gamma_h = List(length=head_size, fill=Scalar[DTYPE](0))
    var k_gamma_h = List(length=head_size, fill=Scalar[DTYPE](0))
    var q_init = List(length=q_elems, fill=Scalar[DTYPE](-7.0))
    # A byte pattern no store writes in both of a value's bytes.
    var kv_init = List(length=kv_bytes, fill=UInt8(0xA5))
    var scale_init = List(length=scale_elems, fill=Float16(-7.0))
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
        qkv_h[i] = Scalar[DTYPE](rng.next_signed() * 2.0)
    for i in range(freq_elems):
        freqs_h[i] = Scalar[DTYPE](rng.next_signed())
    for i in range(head_size):
        q_gamma_h[i] = Scalar[DTYPE](rng.next_signed())
        k_gamma_h[i] = Scalar[DTYPE](rng.next_signed())

    var qkv_d = ctx.enqueue_create_buffer[DTYPE](qkv_elems)
    var freqs_d = ctx.enqueue_create_buffer[DTYPE](freq_elems)
    var q_gamma_d = ctx.enqueue_create_buffer[DTYPE](head_size)
    var k_gamma_d = ctx.enqueue_create_buffer[DTYPE](head_size)
    var q_d = ctx.enqueue_create_buffer[DTYPE](q_elems)
    var kv_d = ctx.enqueue_create_buffer[.uint8](kv_bytes)
    var scale_d = ctx.enqueue_create_buffer[.float16](scale_elems)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](lut_elems)
    ctx.enqueue_copy(qkv_d, qkv_h)
    ctx.enqueue_copy(freqs_d, freqs_h)
    ctx.enqueue_copy(q_gamma_d, q_gamma_h)
    ctx.enqueue_copy(k_gamma_d, k_gamma_h)
    ctx.enqueue_copy(roff_d, roff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)

    var args = Args(
        qkv_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        freqs_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        q_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        roff_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        clen_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        kv_d.unsafe_ptr()
        .unsafe_bitcast[Scalar[DTYPE]]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        lut_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        q_gamma_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        k_gamma_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        scale_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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

    var q_bytes = q_elems * 2
    var scale_bytes = scale_elems * 2
    var q_ref = List(length=q_elems, fill=Scalar[DTYPE](0))
    var kv_ref = List(length=kv_bytes, fill=UInt8(0))
    var scale_ref = List(length=scale_elems, fill=Float16(0))
    var q_h = List(length=q_elems, fill=Scalar[DTYPE](0))
    var kv_h = List(length=kv_bytes, fill=UInt8(0))
    var scale_h = List(length=scale_elems, fill=Float16(0))

    ctx.enqueue_copy(q_d, q_init)
    ctx.enqueue_copy(kv_d, kv_init)
    ctx.enqueue_copy(scale_d, scale_init)
    _launch_production[k_eq_v, cache_is_int8, mx_block, interleaved](ctx, args)
    ctx.enqueue_copy(q_ref, q_d)
    ctx.enqueue_copy(kv_ref, kv_d)
    ctx.enqueue_copy(scale_ref, scale_d)
    ctx.synchronize()

    # The production launch must write all of `q_out` and some of the cache,
    # or the comparisons below prove little.
    var q_written = _count_diff(
        q_ref.unsafe_ptr().unsafe_bitcast[UInt8](),
        q_init.unsafe_ptr().unsafe_bitcast[UInt8](),
        q_bytes,
    )
    var kv_written = _count_diff(
        kv_ref.unsafe_ptr(), kv_init.unsafe_ptr(), kv_bytes
    )
    var passed = q_written > q_bytes // 2 and kv_written > 0
    print(
        "  ",
        label,
        ": production q_out bytes written=",
        q_written,
        "/",
        q_bytes,
        " kv bytes written=",
        kv_written,
    )

    # The deferred-KV launches are fp16-only (the int8 stores stay on the
    # pointer path), so they run on the fp16 cases alone.
    comptime num_launches = 3 + (3 if not cache_is_int8 else 0)
    for launch in range(num_launches):
        ctx.enqueue_copy(q_d, q_init)
        ctx.enqueue_copy(kv_d, kv_init)
        ctx.enqueue_copy(scale_d, scale_init)
        var name: String
        if launch == 0:
            name = "all cores, all threads"
            _launch_device[
                DRAGONFLY_NUM_CORES,
                k_eq_v,
                cache_is_int8,
                mx_block,
                interleaved,
            ](ctx, args, NPU_ALL_THREADS)
        elif launch == 1:
            name = "3 cores, all threads"
            _launch_device[3, k_eq_v, cache_is_int8, mx_block, interleaved](
                ctx, args, NPU_ALL_THREADS
            )
        elif launch == 2:
            name = "1 core, HVX threads"
            _launch_device[1, k_eq_v, cache_is_int8, mx_block, interleaved](
                ctx, args, hvx_mask()
            )
        elif launch == 3:
            name = "deferred npu launch"
            _launch_deferred_npu[k_eq_v, interleaved](ctx, args, kv_elems)
        elif launch == 4:
            name = "deferred decode kernel, all cores"
            _launch_device_deferred[DRAGONFLY_NUM_CORES, k_eq_v, interleaved](
                ctx, args, kv_elems, NPU_ALL_THREADS
            )
        else:
            name = "deferred decode kernel, 1 core"
            _launch_device_deferred[1, k_eq_v, interleaved](
                ctx, args, kv_elems, hvx_mask()
            )
        ctx.enqueue_copy(q_h, q_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.enqueue_copy(scale_h, scale_d)
        ctx.synchronize()
        var q_diff = _count_diff(
            q_h.unsafe_ptr().unsafe_bitcast[UInt8](),
            q_ref.unsafe_ptr().unsafe_bitcast[UInt8](),
            q_bytes,
        )
        var kv_diff = _count_diff(
            kv_h.unsafe_ptr(), kv_ref.unsafe_ptr(), kv_bytes
        )
        var scale_diff = _count_diff(
            scale_h.unsafe_ptr().unsafe_bitcast[UInt8](),
            scale_ref.unsafe_ptr().unsafe_bitcast[UInt8](),
            scale_bytes,
        )
        var ok = q_diff == 0 and kv_diff == 0 and scale_diff == 0
        passed = passed and ok
        print(
            "    ",
            name,
            ": q_out byte mismatches=",
            q_diff,
            " kv=",
            kv_diff,
            " scales=",
            scale_diff,
            " ->",
            "PASS" if ok else "FAIL",
        )

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = qkv_h^
    _ = freqs_h^
    _ = q_gamma_h^
    _ = k_gamma_h^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^
    _ = qkv_d^
    _ = freqs_d^
    _ = q_gamma_d^
    _ = k_gamma_d^
    _ = q_d^
    _ = kv_d^
    _ = scale_d^
    _ = roff_d^
    _ = clen_d^
    _ = lut_d^
    return passed


def run_deferred_stress(
    ctx: DeviceContext,
    label: String,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_size: Int,
    page_size: Int,
    batch_size: Int,
    q_len: Int,
    base_prior: Int,
    num_iterations: Int,
    seed: UInt32,
) raises -> Bool:
    """Hammers the deferred-KV launches with concurrent per-thread mapping.

    Every vector thread of every core maps and unmaps cache blocks at the same
    time as its siblings, and the positions shift every iteration so the
    threads switch blocks (release one mapping, take the next) at a different
    item each time. Each iteration byte-compares both deferred prefill
    launches against the pointer-mode production launch.
    """
    var total_seq_len = batch_size * q_len
    var q_dim = num_q_heads * head_size
    var kv_row = num_kv_heads * head_size
    var combined_dim = q_dim + 2 * kv_row
    var num_layers = 2
    var layer_idx = 1
    # The largest position any iteration reaches, so one freqs table serves
    # them all.
    var max_pos = base_prior + 35 + q_len
    var pages_per_seq = ceildiv(max_pos, page_size)
    var num_blocks = batch_size * pages_per_seq
    var qkv_elems = total_seq_len * combined_dim
    var q_elems = total_seq_len * q_dim
    var freq_elems = max_pos * head_size
    var kv_elems = num_blocks * 2 * num_layers * page_size * kv_row
    var kv_bytes = kv_elems * 2
    var lut_elems = batch_size * pages_per_seq

    var qkv_h = List(length=qkv_elems, fill=Scalar[DTYPE](0))
    var freqs_h = List(length=freq_elems, fill=Scalar[DTYPE](0))
    var q_gamma_h = List(length=head_size, fill=Scalar[DTYPE](0))
    var k_gamma_h = List(length=head_size, fill=Scalar[DTYPE](0))
    var q_init = List(length=q_elems, fill=Scalar[DTYPE](-7.0))
    var kv_init = List(length=kv_bytes, fill=UInt8(0xA5))
    var roff_h = List(
        length=batch_size + 1,
        fill_with=lambda (b: Int) {q_len} -> UInt32: UInt32(b * q_len),
    )
    var clen_h = List(length=batch_size, fill=UInt32(0))
    # Physical blocks in reverse, so the lookup matters and no two adjacent
    # items of a sequence share a block id with its neighbour sequence's.
    var lut_h = List(
        length=lut_elems,
        fill_with=lambda (i: Int) {num_blocks} -> UInt32: UInt32(
            num_blocks - 1 - i
        ),
    )

    var rng = Rng(seed)
    for i in range(qkv_elems):
        qkv_h[i] = Scalar[DTYPE](rng.next_signed() * 2.0)
    for i in range(freq_elems):
        freqs_h[i] = Scalar[DTYPE](rng.next_signed())
    for i in range(head_size):
        q_gamma_h[i] = Scalar[DTYPE](rng.next_signed())
        k_gamma_h[i] = Scalar[DTYPE](rng.next_signed())

    var qkv_d = ctx.enqueue_create_buffer[DTYPE](qkv_elems)
    var freqs_d = ctx.enqueue_create_buffer[DTYPE](freq_elems)
    var q_gamma_d = ctx.enqueue_create_buffer[DTYPE](head_size)
    var k_gamma_d = ctx.enqueue_create_buffer[DTYPE](head_size)
    var q_d = ctx.enqueue_create_buffer[DTYPE](q_elems)
    var kv_d = ctx.enqueue_create_buffer[.uint8](kv_bytes)
    var scale_d = ctx.enqueue_create_buffer[.float16](1)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](lut_elems)
    ctx.enqueue_copy(qkv_d, qkv_h)
    ctx.enqueue_copy(freqs_d, freqs_h)
    ctx.enqueue_copy(q_gamma_d, q_gamma_h)
    ctx.enqueue_copy(k_gamma_d, k_gamma_h)
    ctx.enqueue_copy(roff_d, roff_h)
    ctx.enqueue_copy(lut_d, lut_h)

    var args = Args(
        qkv_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        freqs_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        q_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        roff_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        clen_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        kv_d.unsafe_ptr()
        .unsafe_bitcast[Scalar[DTYPE]]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        lut_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        q_gamma_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        k_gamma_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        scale_d.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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

    var q_bytes = q_elems * 2
    var q_ref = List(length=q_elems, fill=Scalar[DTYPE](0))
    var kv_ref = List(length=kv_bytes, fill=UInt8(0))
    var q_h = List(length=q_elems, fill=Scalar[DTYPE](0))
    var kv_h = List(length=kv_bytes, fill=UInt8(0))

    print("  ", label, ": ", num_iterations, " iterations")
    var failed = 0
    for i in range(num_iterations):
        # Shift the cached length every iteration: the block boundary crosses
        # the rows at a different token each time, so every thread's switch
        # point moves.
        var prior = base_prior + (i % 36)
        for b in range(batch_size):
            clen_h[b] = UInt32(prior)
        ctx.enqueue_copy(clen_d, clen_h)

        ctx.enqueue_copy(q_d, q_init)
        ctx.enqueue_copy(kv_d, kv_init)
        _launch_production[False, False, 32](ctx, args)
        ctx.enqueue_copy(q_ref, q_d)
        ctx.enqueue_copy(kv_ref, kv_d)

        # The deferred op launch, then the deferred decode kernel, each
        # byte-compared against the pointer-mode reference above.
        ctx.enqueue_copy(q_d, q_init)
        ctx.enqueue_copy(kv_d, kv_init)
        _launch_deferred_npu[False](ctx, args, kv_elems)
        ctx.enqueue_copy(q_h, q_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.synchronize()
        var npu_q = _count_diff(
            q_h.unsafe_ptr().unsafe_bitcast[UInt8](),
            q_ref.unsafe_ptr().unsafe_bitcast[UInt8](),
            q_bytes,
        )
        var npu_kv = _count_diff(
            kv_h.unsafe_ptr(), kv_ref.unsafe_ptr(), kv_bytes
        )

        ctx.enqueue_copy(q_d, q_init)
        ctx.enqueue_copy(kv_d, kv_init)
        _launch_device_deferred[DRAGONFLY_NUM_CORES, False](
            ctx, args, kv_elems, NPU_ALL_THREADS
        )
        ctx.enqueue_copy(q_h, q_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.synchronize()
        var dec_q = _count_diff(
            q_h.unsafe_ptr().unsafe_bitcast[UInt8](),
            q_ref.unsafe_ptr().unsafe_bitcast[UInt8](),
            q_bytes,
        )
        var dec_kv = _count_diff(
            kv_h.unsafe_ptr(), kv_ref.unsafe_ptr(), kv_bytes
        )

        var ok = npu_q == 0 and npu_kv == 0 and dec_q == 0 and dec_kv == 0
        if not ok:
            failed += 1
        print(
            "    iter ",
            i,
            " prior=",
            prior,
            ": deferred npu q_out byte mismatches=",
            npu_q,
            " kv=",
            npu_kv,
            ", deferred decode q_out=",
            dec_q,
            " kv=",
            dec_kv,
            " ->",
            "PASS" if ok else "FAIL",
        )

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = qkv_h^
    _ = freqs_h^
    _ = q_gamma_h^
    _ = k_gamma_h^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^
    _ = qkv_d^
    _ = freqs_d^
    _ = q_gamma_d^
    _ = k_gamma_d^
    _ = q_d^
    _ = kv_d^
    _ = scale_d^
    _ = roff_d^
    _ = clen_d^
    _ = lut_d^
    return failed == 0


def main() raises:
    print("== test_rope_norm_split_store_device ==")
    var all_passed = True
    with DeviceContext.qaic() as ctx:
        # Gemma4's sliding layers: heads of 256 with a V projection.
        comptime for int8_case in range(2):
            comptime cache_is_int8 = int8_case == 1
            var cache = String("int8") if cache_is_int8 else String("fp16")
            all_passed &= run_case[256, False, cache_is_int8](
                ctx,
                "sliding d=256 " + cache + " decode B=3 prior=200",
                8,
                4,
                128,
                3,
                1,
                200,
                0x1F2E3D4C,
            )
            all_passed &= run_case[256, False, cache_is_int8](
                ctx,
                "sliding d=256 " + cache + " prefill B=2 q=37 prior=100",
                8,
                4,
                128,
                2,
                37,
                100,
                0x5B6A7988,
            )
            # Gemma4's global layers: heads of 512 with no V projection.
            all_passed &= run_case[512, True, cache_is_int8](
                ctx,
                "global d=512 k_eq_v " + cache + " decode B=2 prior=29",
                8,
                2,
                16,
                2,
                1,
                29,
                0x9C8D7E6F,
            )
            all_passed &= run_case[512, True, cache_is_int8](
                ctx,
                "global d=512 k_eq_v " + cache + " prefill B=1 q=33 prior=0",
                8,
                2,
                16,
                1,
                33,
                0,
                0x13579BDF,
            )
            # Gemma 4's unsharded (TP1) head counts.
            all_passed &= run_case[256, False, cache_is_int8](
                ctx,
                "sliding d=256 32q/16kv " + cache + " decode B=3 prior=200",
                32,
                16,
                128,
                3,
                1,
                200,
                0x2A3B4C5D,
            )
            all_passed &= run_case[256, False, cache_is_int8](
                ctx,
                "sliding d=256 32q/16kv "
                + cache
                + " prefill B=2 q=37 prior=100",
                32,
                16,
                128,
                2,
                37,
                100,
                0x6E7F8091,
            )
            all_passed &= run_case[512, True, cache_is_int8](
                ctx,
                "global d=512 k_eq_v 32q/4kv " + cache + " prefill B=1 q=33",
                32,
                4,
                16,
                1,
                33,
                0,
                0xA2B3C4D5,
            )
            # 64 items fill one item per worker; 65 (5 heads, 13 tokens) make
            # the last run short.
            all_passed &= run_case[256, False, cache_is_int8](
                ctx,
                "sliding d=256 " + cache + " decode B=8 prior=50 (64 items)",
                8,
                4,
                128,
                8,
                1,
                50,
                0xE6F70819,
            )
            all_passed &= run_case[256, False, cache_is_int8](
                ctx,
                "sliding d=256 5q/1kv "
                + cache
                + " prefill B=1 q=13 (65 items)",
                5,
                1,
                128,
                1,
                13,
                7,
                0x3C4D5E6F,
            )
            # Long runs: 8192 items, 128 a worker on all cores.
            all_passed &= run_case[256, False, cache_is_int8](
                ctx,
                "sliding d=256 32q/16kv " + cache + " prefill B=1 q=256",
                32,
                16,
                128,
                1,
                256,
                0,
                0x718293A4,
            )
        # Interleaved RoPE through every launch, deferred included.
        all_passed &= run_case[256, False, False, True](
            ctx,
            "sliding d=256 interleaved fp16 prefill B=2 q=37 prior=100",
            8,
            4,
            128,
            2,
            37,
            100,
            0x51A2B3C4,
        )
        # Concurrent per-thread mapping under block-switch churn.
        all_passed &= run_deferred_stress(
            ctx,
            "deferred stress d=256 B=2 q=37",
            8,
            4,
            256,
            128,
            2,
            37,
            92,
            50,
            0x60D1E2F3,
        )
    if not all_passed:
        print("FAIL")
        exit(1)
    print("PASS")
