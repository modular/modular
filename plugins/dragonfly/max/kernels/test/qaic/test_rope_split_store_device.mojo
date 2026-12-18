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

from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.rope_split_store import (
    rope_split_store_paged_ragged_device,
    rope_split_store_paged_ragged_npu,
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


def _count_diff(
    a: ImmPointer[Scalar[DTYPE], _], b: ImmPointer[Scalar[DTYPE], _], n: Int
) -> Int:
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
    after `prior_len` cached ones, with the production launch and with the
    device function on three other launch shapes, and compares the bits."""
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
    var q_unwritten = q_elems - _count_diff(
        q_ref.unsafe_ptr(), q_init.unsafe_ptr(), q_elems
    )
    var kv_written = _count_diff(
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

    for launch in range(3):
        ctx.enqueue_copy(q_d, q_init)
        ctx.enqueue_copy(kv_d, kv_init)
        var name: String
        if launch == 0:
            name = "all cores, all threads"
            _launch_device[DRAGONFLY_NUM_CORES, interleaved](
                ctx, args, NPU_ALL_THREADS
            )
        elif launch == 1:
            name = "3 cores, all threads"
            _launch_device[3, interleaved](ctx, args, NPU_ALL_THREADS)
        else:
            name = "1 core, HVX threads"
            _launch_device[1, interleaved](ctx, args, hvx_mask())
        ctx.enqueue_copy(q_h, q_d)
        ctx.enqueue_copy(kv_h, kv_d)
        ctx.synchronize()
        var q_diff = _count_diff(q_h.unsafe_ptr(), q_ref.unsafe_ptr(), q_elems)
        var kv_diff = _count_diff(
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
    if not all_passed:
        print("FAIL")
        exit(1)
    print("PASS")
