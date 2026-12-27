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
"""`qwen4_exp.ple_hash_gather`: the PLE n-gram hash and row gather on the
device, for a resident shard of the MXFP4 table."""

from std.math import align_up, ceildiv

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
)

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..glm53.common import NUM_COMPUTE_THREADS
from .._device import DRAGONFLY
from ..glm53.layer_common import F16Ptr, U32Ptr, U8Ptr
from ..ple.gather import (
    PLE_MXFP4_BLOCK,
    _ple_decode_row,
    ple_mxfp4_bytes_per_row,
)
from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps

comptime _MAX_CTX: Int = 4
"""Most preceding tokens an n-gram reads (`ngram_size - 1`)."""


@always_inline
def _vtcm(nbytes: Int) -> Int:
    return align_up(nbytes, HVX_VECTOR_SIZE)


@always_inline
def _mod_u63(value: UInt64, m: UInt64) -> UInt64:
    """`value % m` for `value < 2**63` by shift and subtract (no 64-bit
    divide)."""
    var r = UInt64(0)
    for i in range(63):
        r = (r << 1) | ((value >> UInt64(62 - i)) & 1)
        if r >= m:
            r -= m
    return r


@always_inline
def _word64(consts: U32Ptr, i: Int) -> UInt64:
    """Little-endian 64-bit value of words `2 * i` and `2 * i + 1`."""
    return UInt64(consts.unsafe_load(2 * i)) | (
        UInt64(consts.unsafe_load(2 * i + 1)) << 32
    )


@always_inline
def _token_at(
    toks: U32Ptr,
    base: Int,
    prev: U32Ptr,
    request: Int,
    ctx_len: Int,
    g: Int,
    p: Int,
    s: Int,
) -> UInt32:
    """Token `s` before row `g` (local position `p`): in this step's ids or
    the carried ids."""
    if p >= s:
        return toks.unsafe_load(g - s - base)
    return prev.unsafe_load(request * ctx_len + ctx_len - (s - p))


@inline(.never)
def _ple_hash_rows(
    rows_v: Pointer[Int32, MutUnsafeAnyOrigin],
    mix_v: Pointer[UInt64, MutUnsafeAnyOrigin],
    toks: U32Ptr,
    base: Int,
    offsets: U32Ptr,
    prev: U32Ptr,
    consts: U32Ptr,
    lo: Int,
    hi: Int,
    n_seq: Int,
    heads: Int,
    ctx_len: Int,
    table_rows: Int,
):
    """Writes `rows_v[(t - lo) * heads + h]` for tokens `[lo, hi)`; a row
    outside the table reads row 0 rather than fault."""
    var head_at = 2 * (ctx_len + 1)
    var eos = consts.unsafe_load(head_at + 3 * heads)
    var request = 0
    for t in range(lo, hi):
        while (
            request + 1 < n_seq and Int(offsets.unsafe_load(request + 1)) <= t
        ):
            request += 1
        var p = t - Int(offsets.unsafe_load(request))
        var acc = UInt64(toks.unsafe_load(t - base)) * _word64(consts, 0)
        var valid = True
        for s in range(1, ctx_len + 1):
            var src = _token_at(toks, base, prev, request, ctx_len, t, p, s)
            valid = valid and src != eos
            var shifted = src if valid else eos
            acc = acc ^ (UInt64(shifted) * _word64(consts, s))
            mix_v.unsafe_store(s - 1, acc)
        for h in range(heads):
            var order = Int(consts.unsafe_load(head_at + 3 * h))
            var size = UInt64(consts.unsafe_load(head_at + 3 * h + 1))
            var offset = Int(consts.unsafe_load(head_at + 3 * h + 2))
            var row = Int(_mod_u63(mix_v.unsafe_load(order), size)) + offset
            if row < 0 or row >= table_rows:
                row = 0
            rows_v.unsafe_store((t - lo) * heads + h, Int32(row))


@inline(.never)
def _ple_gather_rows[
    K: Int
](
    emb: F16Ptr,
    table: U8Ptr,
    rows_v: Pointer[Int32, MutUnsafeAnyOrigin],
    bufs: U8Ptr,
    lo: Int,
    hi: Int,
    heads: Int,
    tid: Int,
):
    """Per item: DMA the packed row (the next in flight), decode it, DMA the
    `[K]` row to `emb[t, head * K]`; as `_ple_gather_items`."""
    var n = (hi - lo) * heads
    var row_bytes = ple_mxfp4_bytes_per_row(K)
    # `_ple_decode_row` loads whole HVX vectors past the row's code bytes.
    var buf_bytes = _vtcm(row_bytes + HVX_VECTOR_SIZE)
    var out_bytes = _vtcm(K * 2)
    var embed = heads * K
    var h_row = DMAOps.submit_linear(
        UInt32(tid),
        table.unsafe_offset(Int(rows_v.unsafe_load(0)) * row_bytes),
        UInt32(row_bytes),
        bufs,
        True,
        UInt32(0),
    )
    var h_out0 = UInt32(0)
    var h_out1 = UInt32(0)
    for k in range(n):
        var row_v = bufs.unsafe_offset((k % 2) * buf_bytes)
        var out_v = bufs.unsafe_offset(
            2 * buf_bytes + (k % 2) * out_bytes
        ).unsafe_bitcast[Float16]()
        var h_cur = h_row
        if k + 1 < n:
            h_row = DMAOps.submit_linear(
                UInt32(tid),
                table.unsafe_offset(Int(rows_v.unsafe_load(k + 1)) * row_bytes),
                UInt32(row_bytes),
                bufs.unsafe_offset(((k + 1) % 2) * buf_bytes),
                True,
                UInt32(0),
            )
        _ = DMAOps.wait(h_cur)
        if k >= 2:
            # `out_v` still feeds the copy of item k - 2.
            _ = DMAOps.wait(h_out0 if k % 2 == 0 else h_out1)
        _ple_decode_row[K](out_v, row_v)
        var last = k + 1 == n
        var h = DMAOps.submit_linear(
            UInt32(tid),
            out_v.unsafe_bitcast[UInt8](),
            UInt32(K * 2),
            emb.unsafe_offset(
                (lo + k // heads) * embed + (k % heads) * K
            ).unsafe_bitcast[UInt8](),
            last or k + 2 < n,
            UInt32(1) if last else UInt32(0),
        )
        if k % 2 == 0:
            h_out0 = h
        else:
            h_out1 = h
    _ = DMAOps.wait(h_out0 if (n - 1) % 2 == 0 else h_out1)


@inline(.never)
def qwen4_exp_ple_hash_kernel[
    K: Int
](
    emb: F16Ptr,
    ids: U8Ptr,
    offsets: U32Ptr,
    consts: U32Ptr,
    table: U8Ptr,
    rows: Int,
    n_seq: Int,
    heads: Int,
    ctx_len: Int,
    table_rows: Int,
):
    """`qwen4_exp.ple_hash_gather`: hash then gather, on the HVX threads."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(DRAGONFLY_NUM_CORES, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var w = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var per = ceildiv(rows, workers)
    var lo = min(rows, w * per)
    var hi = min(rows, lo + per)
    if lo >= hi:
        return

    var row_bytes = ple_mxfp4_bytes_per_row(K)
    var base = max(lo - ctx_len, 0)
    var toks_bytes = _vtcm(4 * (per + ctx_len))
    var off_bytes = _vtcm(4 * (n_seq + 1))
    var prev_bytes = _vtcm(4 * n_seq * ctx_len)
    var const_bytes = _vtcm(4 * (2 * (ctx_len + 1) + 3 * heads + 1))
    var mix_bytes = _vtcm(8 * _MAX_CTX)
    var rows_bytes = _vtcm(4 * per * heads)
    var bufs_bytes = 2 * _vtcm(row_bytes + HVX_VECTOR_SIZE) + 2 * _vtcm(K * 2)
    var per_thread = (
        toks_bytes
        + off_bytes
        + prev_bytes
        + const_bytes
        + mix_bytes
        + rows_bytes
        + bufs_bytes
    )
    # Sized for `per` tokens, so every thread's slice has the same stride.
    var max_thread = per_thread
    var vtcm = VTCMAllocator()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * max_thread).unsafe_offset(
        tid * max_thread
    )
    var toks_v = mine
    var off_v = mine.unsafe_offset(toks_bytes)
    var prev_v = off_v.unsafe_offset(off_bytes)
    var const_v = prev_v.unsafe_offset(prev_bytes)
    var mix_v = const_v.unsafe_offset(const_bytes)
    var rows_v = mix_v.unsafe_offset(mix_bytes)
    var bufs_v = rows_v.unsafe_offset(rows_bytes)

    # The carried ids follow the step's `rows` token ids in `ids`.
    var h0 = DMAOps.submit_linear_copy(
        UInt32(tid),
        ids.unsafe_offset(4 * base),
        4 * (hi - base),
        toks_v,
        UInt32(0),
    )
    var h1 = DMAOps.submit_linear_copy(
        UInt32(tid),
        offsets.unsafe_bitcast[UInt8](),
        4 * (n_seq + 1),
        off_v,
        UInt32(0),
    )
    var h2 = DMAOps.submit_linear_copy(
        UInt32(tid),
        ids.unsafe_offset(4 * rows),
        4 * n_seq * ctx_len,
        prev_v,
        UInt32(0),
    )
    var h3 = DMAOps.submit_linear_copy(
        UInt32(tid),
        consts.unsafe_bitcast[UInt8](),
        4 * (2 * (ctx_len + 1) + 3 * heads + 1),
        const_v,
        UInt32(0),
    )
    _ = DMAOps.wait(h0)
    _ = DMAOps.wait(h1)
    _ = DMAOps.wait(h2)
    _ = DMAOps.wait(h3)

    var rows_p = rows_v.unsafe_bitcast[Int32]()
    _ple_hash_rows(
        rows_p,
        mix_v.unsafe_bitcast[UInt64](),
        toks_v.unsafe_bitcast[UInt32](),
        base,
        off_v.unsafe_bitcast[UInt32](),
        prev_v.unsafe_bitcast[UInt32](),
        const_v.unsafe_bitcast[UInt32](),
        lo,
        hi,
        n_seq,
        heads,
        ctx_len,
        table_rows,
    )
    _ple_gather_rows[K](emb, table, rows_p, bufs_v, lo, hi, heads, tid)


@always_inline
def _t_u8(t: Some[Tensor]) -> U8Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[UInt8]()
    )


@always_inline
def _t_u32(t: Some[Tensor]) -> U32Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[UInt32]()
    )


@always_inline
def _t_f16(t: Some[Tensor]) -> F16Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Float16]()
    )


def ple_hash_gather_launch[
    K: Int
](
    ctx: DeviceContext,
    emb: F16Ptr,
    ids: U8Ptr,
    offsets: U32Ptr,
    consts: U32Ptr,
    table: U8Ptr,
    rows: Int,
    n_seq: Int,
    heads: Int,
    ctx_len: Int,
    table_rows: Int,
) raises:
    """One launch of `qwen4_exp_ple_hash_kernel` on every core."""
    comptime kernel = qwen4_exp_ple_hash_kernel[K]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        emb,
        ids,
        offsets,
        consts,
        table,
        rows,
        n_seq,
        heads,
        ctx_len,
        table_rows,
    )


@extensibility.register("qwen4_exp.ple_hash_gather", DRAGONFLY)
struct Qwen4ExpPleHashGather:
    """`emb [T, heads * K]` fp16: the rows each token's n-gram hash selects
    from the resident `table`; values `ids`, `row_offsets`, `consts`."""

    @staticmethod
    def execute[
        K: Int,
        heads: Int,
        ctx_len: Int,
    ](
        emb: Some[Output & Tensor],
        ids: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        consts: Some[Input & Tensor],
        table: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.ple_hash_gather"
        comptime assert conforms_to(type_of(emb), TileTensorable)
        comptime assert conforms_to(type_of(ids), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(consts), TileTensorable)
        comptime assert conforms_to(type_of(table), TileTensorable)
        comptime assert type_of(emb).dtype == DType.float16
        comptime assert type_of(emb).rank == 2
        comptime assert type_of(ids).dtype == DType.uint8
        comptime assert type_of(ids).rank == 2
        comptime assert type_of(row_offsets).dtype == DType.uint32
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(consts).dtype == DType.uint32
        comptime assert type_of(consts).rank == 1
        comptime assert type_of(table).dtype == DType.uint8
        comptime assert type_of(table).rank == 2
        comptime assert (
            K > 0 and K % PLE_MXFP4_BLOCK == 0
        ), "K must be a positive multiple of 32"
        comptime assert heads >= 1
        comptime assert ctx_len >= 1 and ctx_len <= _MAX_CTX
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var row_bytes = ple_mxfp4_bytes_per_row(K)
        var rows = Int(emb.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var n_seq = Int(row_offsets.shape()[0].value()) - 1
        if Int(emb.shape()[1].value()) != heads * K:
            raise Error(name, ": emb must be [T, heads * K]")
        if Int(table.shape()[1].value()) != row_bytes:
            raise Error(name, ": table rows must be ", row_bytes, " bytes")
        if (
            Int(ids.shape()[1].value()) != row_bytes
            or Int(ids.shape()[0].value()) != rows
        ):
            raise Error(name, ": ids must be [T, ", row_bytes, "] bytes")
        if 4 * rows + 4 * n_seq * ctx_len > rows * row_bytes:
            raise Error(name, ": ids hold fewer bytes than T + B * ctx ids")
        if Int(consts.shape()[0].value()) != 2 * (ctx_len + 1) + 3 * heads + 1:
            raise Error(name, ": consts must hold the hash constants")
        if rows == 0:
            return
        ple_hash_gather_launch[K](
            ctx,
            _t_f16(emb),
            _t_u8(ids),
            _t_u32(row_offsets),
            _t_u32(consts),
            _t_u8(table),
            rows,
            n_seq,
            heads,
            ctx_len,
            Int(table.shape()[0].value()),
        )
