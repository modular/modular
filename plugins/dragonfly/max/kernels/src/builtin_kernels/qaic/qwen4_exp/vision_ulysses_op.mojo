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
"""Ulysses sequence parallelism for the vision tower: the all-to-all fused with
the RoPE and head padding that surround it."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.math import align_down, align_up
from std.sys.info import size_of

from max.gpu.host import DeviceContext
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBuf,
    QAicBufferDescriptor,
    QAicJitScalarArg,
    qaic_launch,
    qaic_get_jit_buffer,
)
from qaic_max.qshmem_device import (
    QSHMEM_CMP_GE,
    QSHMEM_SIGNAL_SET,
    qshmem_my_pe,
    qshmem_n_pes,
)
from qaic_max.sync import sync_hvx_threads_across_nsps
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..qccl_comms import _collective_group_base
from ..qshmem_allreduce import (
    HVX_THREAD_MASK,
    SINGLE_THREAD_MASK,
    _AR_NUM_COMPUTE_THREADS,
    _AR_PROGRESS_DONE,
    _AR_PROGRESS_DONE_SENT_BASE,
    _AR_PROGRESS_ENTER,
    _AR_PROGRESS_GET_BASE,
    _AR_PROGRESS_GETS_DONE,
    _AR_PROGRESS_READY_SENT_BASE,
    _AR_PROGRESS_SLOT_PUBLISHED,
    _AR_PROGRESS_WAIT_PEER_DONE_BASE,
    _AR_PROGRESS_WAIT_PEER_READY_BASE,
    _QSHMEM_AR_MAX_RANKS,
    _SP_HEADER_BYTES,
    _ar_desc,
    _ar_require_pow2,
    _qshmem_ep_set,
    _qshmem_signal_retry,
    _qshmem_wait_until_retry,
)
from ..qshmem_sp import (
    _SP_A2A_SIGNAL_DONE_BASE,
    _SP_A2A_SIGNAL_READY_BASE,
    _SP_HDR_A2A_PROGRESS,
    _SP_HDR_A2A_SEQ,
    _sp_get_chunked,
    sp_rows,
    sp_valid_rows,
)
from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from .vision_rope_pad_op import _VEC_W, _rope_row, _wait

comptime _BytePtr = Pointer[UInt8, MutUnsafeAnyOrigin]
comptime _WordPtr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime _F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime _ZERO_BYTES: Int = 16384
"""Zero source per thread in VTCM, the unit of the pad and tail zeroing."""
comptime _MAX_DMA_BYTES: Int = 65535
"""A 2-D DMA descriptor's width and stride fields are 16 bits."""


@inline(.always)
def _publish_and_enter(
    header: _WordPtr,
    signals: _WordPtr,
    seq: UInt32,
    pe: Int,
    n_pes: Int,
):
    """READY to every peer, then wait for every peer's READY."""
    var signals_any = signals.as_unsafe_any_origin()
    header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_SLOT_PUBLISHED
    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_SP_A2A_SIGNAL_READY_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _SP_HDR_A2A_PROGRESS
        )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _SP_HDR_A2A_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _SP_A2A_SIGNAL_READY_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )


@inline(.always)
def _send_done(
    header: _WordPtr, signals: _WordPtr, seq: UInt32, pe: Int, p: Int
):
    """Tells peer `p` this rank finished pulling from it."""
    _qshmem_signal_retry(
        signals.as_unsafe_any_origin().unsafe_offset(
            _SP_A2A_SIGNAL_DONE_BASE + pe
        ),
        seq,
        QSHMEM_SIGNAL_SET,
        Int32(p),
    )
    header.unsafe_offset(
        _SP_HDR_A2A_PROGRESS
    )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)


@inline(.always)
def _wait_all_done(
    header: _WordPtr, signals: _WordPtr, seq: UInt32, pe: Int, n_pes: Int
):
    """Waits until every peer finished pulling from this rank."""
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _SP_HDR_A2A_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _SP_A2A_SIGNAL_DONE_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
    header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_GETS_DONE


@inline(.always)
def _pick(t: Int, q: _BytePtr, k: _BytePtr, v: _BytePtr) -> _BytePtr:
    if t == 0:
        return q
    if t == 1:
        return k
    return v


@inline(.never)
def qshmem_vision_rope_a2a_fwd_kernel(
    q_out: _BytePtr,
    k_out: _BytePtr,
    v_out: _BytePtr,
    qkv_b: _BytePtr,
    cos_b: _BytePtr,
    sin_b: _BytePtr,
    sp_data: _BytePtr,
    signals: _WordPtr,
    rank: Int,
    n_ranks: Int,
    rows_per_rank: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
    block_bytes: Int,
):
    """RoPE, stage, exchange and unpack, on every core's HVX threads."""
    var thread_id = Int(npu_thread_idx())
    var core_id = Int(npu_core_idx())
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var worker_id = core_id * _AR_NUM_COMPUTE_THREADS + thread_id
    var is_lead = core_id == 0 and thread_id == 0
    var tid = UInt32(thread_id)
    var pe = rank
    var n_pes = n_ranks
    var header = sp_data.unsafe_bitcast[UInt32]()
    var blocks = sp_data.unsafe_offset(_SP_HEADER_BYTES)
    var qkv = qkv_b.unsafe_bitcast[Float16]()
    var cos = cos_b.unsafe_bitcast[Float16]()
    var sin = sin_b.unsafe_bitcast[Float16]()
    var hg = heads // n_pes
    var width = heads * head_dim
    var gw = hg * head_dim
    var my_rows = sp_valid_rows(pe, rows_per_rank, total_rows)
    var out_head_row = hg * pad_w * 2

    var seq: UInt32 = 0
    if is_lead:
        seq = header.unsafe_offset(_SP_HDR_A2A_SEQ)[] + 1
        header.unsafe_offset(_SP_HDR_A2A_SEQ)[] = seq
        header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_ENTER

    var in_bytes = align_up(5 * width * 2, HVX_VECTOR_SIZE)
    var cs_bytes = align_up(width * 2, HVX_VECTOR_SIZE)
    var per_thread = in_bytes + 2 * cs_bytes + _ZERO_BYTES
    var vtcm = VTCMAllocator()
    var base = vtcm.alloc(_AR_NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        thread_id * per_thread
    )
    var row_in = base.unsafe_bitcast[Float16]()
    var cos_v = base.unsafe_offset(in_bytes).unsafe_bitcast[Float16]()
    var sin_v = base.unsafe_offset(in_bytes + cs_bytes).unsafe_bitcast[
        Float16
    ]()
    var zeros = base.unsafe_offset(in_bytes + 2 * cs_bytes)
    for i in range(0, _ZERO_BYTES // 2, _VEC_W):
        zeros.unsafe_bitcast[Float16]().unsafe_store[width=_VEC_W](
            i, SIMD[DType.float16, _VEC_W](0)
        )

    # Zeroing, split over workers by item: the pad columns of every head row,
    # then the whole rows past each source's valid ones.
    var item = 0
    var pad_row_bytes = (pad_w - head_dim) * 2
    if pad_row_bytes > 0:
        var head_rows = n_pes * rows_per_rank * hg
        var chunk_rows = _ZERO_BYTES // pad_row_bytes
        for t in range(3):
            var out = _pick(t, q_out, k_out, v_out)
            for first in range(0, head_rows, chunk_rows):
                if item % n_workers == worker_id:
                    _wait(
                        DMAOps.submit_2d(
                            tid,
                            zeros,
                            out.unsafe_offset(first * pad_w * 2 + head_dim * 2),
                            UInt32(min(chunk_rows, head_rows - first)),
                            UInt32(pad_row_bytes),
                            UInt32(pad_w * 2),
                            UInt32(pad_row_bytes),
                            UInt32(0),
                        )
                    )
                item += 1
    for p in range(n_pes):
        var v = sp_valid_rows(p, rows_per_rank, total_rows)
        var tail_bytes = (rows_per_rank - v) * out_head_row
        var tail_off = (p * rows_per_rank + v) * out_head_row
        for t in range(3):
            var out = _pick(t, q_out, k_out, v_out)
            for done in range(0, tail_bytes, _ZERO_BYTES):
                if item % n_workers == worker_id:
                    _wait(
                        DMAOps.submit_linear_copy(
                            tid,
                            zeros,
                            min(_ZERO_BYTES, tail_bytes - done),
                            out.unsafe_offset(tail_off + done),
                            UInt32(0),
                        )
                    )
                item += 1

    # One row per iteration: RoPE in place, so VTCM holds `[q; k; v]`.
    var section = my_rows * gw * 2
    for r in range(worker_id, my_rows, n_workers):
        var h_in = DMAOps.submit_linear_copy(
            tid,
            qkv.unsafe_offset(r * 5 * width).unsafe_bitcast[UInt8](),
            5 * width * 2,
            row_in.unsafe_bitcast[UInt8](),
            UInt32(0),
        )
        var h_cos = DMAOps.submit_linear_copy(
            tid,
            cos.unsafe_offset(r * width).unsafe_bitcast[UInt8](),
            width * 2,
            cos_v.unsafe_bitcast[UInt8](),
            UInt32(0),
        )
        var h_sin = DMAOps.submit_linear_copy(
            tid,
            sin.unsafe_offset(r * width).unsafe_bitcast[UInt8](),
            width * 2,
            sin_v.unsafe_bitcast[UInt8](),
            UInt32(0),
        )
        _wait(h_in)
        _wait(h_cos)
        _wait(h_sin)
        _rope_row(
            row_in, row_in, row_in.unsafe_offset(3 * width), cos_v, sin_v, width
        )
        _rope_row(
            row_in.unsafe_offset(width),
            row_in.unsafe_offset(width),
            row_in.unsafe_offset(4 * width),
            cos_v,
            sin_v,
            width,
        )
        var staged = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        for d in range(n_pes):
            if d == pe:
                continue
            staged[d] = DMAOps.submit_2d(
                tid,
                row_in.unsafe_offset(d * gw).unsafe_bitcast[UInt8](),
                blocks.unsafe_offset((n_pes + d) * block_bytes + r * gw * 2),
                UInt32(3),
                UInt32(gw * 2),
                UInt32(section),
                UInt32(width * 2),
                UInt32(0),
            )
        var own = Array[UInt32, 3](fill=0)
        for t in range(3):
            own[t] = DMAOps.submit_2d(
                tid,
                row_in.unsafe_offset(t * width + pe * gw).unsafe_bitcast[
                    UInt8
                ](),
                _pick(t, q_out, k_out, v_out).unsafe_offset(
                    (pe * rows_per_rank + r) * out_head_row
                ),
                UInt32(hg),
                UInt32(head_dim * 2),
                UInt32(pad_w * 2),
                UInt32(head_dim * 2),
                UInt32(0),
            )
        for d in range(n_pes):
            if d != pe:
                _wait(staged[d])
        for t in range(3):
            _wait(own[t])

    # Every staging block is complete and every zeroing retired.
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())
    if not is_lead:
        return

    _publish_and_enter(header, signals, seq, pe, n_pes)

    # Rotated, so the ranks' first pulls hit different sources. The previous
    # source's unpack overlaps this pull and is waited before the next issues.
    var prev = Array[UInt32, 3](fill=0)
    var has_prev = False
    for j in range(1, n_pes):
        var p = (pe + j) % n_pes
        var v = sp_valid_rows(p, rows_per_rank, total_rows)
        if v > 0:
            header.unsafe_offset(
                _SP_HDR_A2A_PROGRESS
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            var landing = blocks.unsafe_offset(p * block_bytes)
            _sp_get_chunked(
                landing,
                blocks.unsafe_offset((n_pes + pe) * block_bytes),
                3 * v * gw * 2,
                p,
            )
            if has_prev:
                for t in range(3):
                    _wait(prev[t])
            for t in range(3):
                prev[t] = DMAOps.submit_2d(
                    UInt32(0),
                    landing.unsafe_offset(t * v * gw * 2),
                    _pick(t, q_out, k_out, v_out).unsafe_offset(
                        p * rows_per_rank * out_head_row
                    ),
                    UInt32(v * hg),
                    UInt32(head_dim * 2),
                    UInt32(pad_w * 2),
                    UInt32(head_dim * 2),
                    UInt32(0),
                )
            has_prev = True
        _send_done(header, signals, seq, pe, p)

    _wait_all_done(header, signals, seq, pe, n_pes)
    # The next call's gets land in the same blocks: every unpack retires first.
    if has_prev:
        for t in range(3):
            _wait(prev[t])
    header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_DONE


@inline(.never)
def qshmem_vision_a2a_rev_kernel(
    x: _BytePtr,
    output: _BytePtr,
    sp_data: _BytePtr,
    signals: _WordPtr,
    rows_per_rank: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
    block_bytes: Int,
):
    """Stages un-padded head groups, exchanges, and writes `output`'s column
    blocks, on NSP0 thread 0 under the all-to-all's protocol and counter."""
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var header = sp_data.unsafe_bitcast[UInt32]()
    var blocks = sp_data.unsafe_offset(_SP_HEADER_BYTES)
    var hg = heads // n_pes
    var row_bytes = hg * head_dim * 2
    var out_row_bytes = n_pes * row_bytes
    var my_rows = sp_valid_rows(pe, rows_per_rank, total_rows)

    var seq = header.unsafe_offset(_SP_HDR_A2A_SEQ)[] + 1
    header.unsafe_offset(_SP_HDR_A2A_SEQ)[] = seq
    header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_ENTER

    var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
    var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)
    for k in range(n_pes):
        var k_rows = sp_valid_rows(k, rows_per_rank, total_rows)
        if k_rows > 0:
            handles[k] = DMAOps.submit_2d(
                UInt32(0),
                x.unsafe_offset(k * rows_per_rank * hg * pad_w * 2),
                blocks.unsafe_offset((n_pes + k) * block_bytes),
                UInt32(k_rows * hg),
                UInt32(head_dim * 2),
                UInt32(head_dim * 2),
                UInt32(pad_w * 2),
                UInt32(0),
            )
            pending[k] = True
    for k in range(n_pes):
        if pending[k]:
            _wait(handles[k])
            pending[k] = False

    _publish_and_enter(header, signals, seq, pe, n_pes)

    if my_rows > 0:
        handles[pe] = DMAOps.submit_2d(
            UInt32(0),
            blocks.unsafe_offset((n_pes + pe) * block_bytes),
            output.unsafe_offset(pe * row_bytes),
            UInt32(my_rows),
            UInt32(row_bytes),
            UInt32(out_row_bytes),
            UInt32(row_bytes),
            UInt32(0),
        )
        pending[pe] = True

    for j in range(1, n_pes):
        var p = (pe + j) % n_pes
        if my_rows > 0:
            header.unsafe_offset(
                _SP_HDR_A2A_PROGRESS
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            var landing = blocks.unsafe_offset(p * block_bytes)
            _sp_get_chunked(
                landing,
                blocks.unsafe_offset((n_pes + pe) * block_bytes),
                my_rows * row_bytes,
                p,
            )
            handles[p] = DMAOps.submit_2d(
                UInt32(0),
                landing,
                output.unsafe_offset(p * row_bytes),
                UInt32(my_rows),
                UInt32(row_bytes),
                UInt32(out_row_bytes),
                UInt32(row_bytes),
                UInt32(0),
            )
            pending[p] = True
        _send_done(header, signals, seq, pe, p)

    # The rows past this rank's valid ones are zero, as in the plain a2a.
    var tail = output.unsafe_offset(my_rows * out_row_bytes)
    var tail_bytes = (rows_per_rank - my_rows) * out_row_bytes
    var vec_bytes = align_down(tail_bytes, HVX_VECTOR_SIZE)
    for i in range(0, vec_bytes, HVX_VECTOR_SIZE):
        tail.unsafe_store[HVX_VECTOR_SIZE](
            i, SIMD[DType.uint8, HVX_VECTOR_SIZE](0)
        )
    for i in range(vec_bytes, tail_bytes):
        tail.unsafe_offset(i)[] = 0

    _wait_all_done(header, signals, seq, pe, n_pes)
    for p in range(n_pes):
        if pending[p]:
            _wait(handles[p])
    header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_DONE


def _enqueue[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
](
    ctx: DeviceContext,
    bufs: ImmSpan[QAicBufferDescriptor, _],
    sizes: ImmSpan[Int, _],
    sp_buf: QAicBuf,
    n_cores: Int,
    thread_mask: UInt32,
) raises:
    """Launches `kernel` on `n_cores` cores with `bufs` as every core's pointer
    arguments and `sizes` as the inline scalars after them."""
    var n_bufs = len(bufs)
    var n_args = n_bufs + len(sizes)
    var scalars = List(length=n_args, fill=QAicJitScalarArg(0, 0))
    for i in range(len(sizes)):
        scalars[n_bufs + i] = QAicJitScalarArg(
            UInt64(Int(sizes.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    var descs = List(
        length=n_args * n_cores,
        fill=_ar_desc(
            sp_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for c in range(n_cores):
        for i in range(n_bufs):
            descs[c * n_args + i] = bufs[i]
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        n_args,
        n_cores,
        thread_mask,
        scalar_args=scalars,
    )


def _check_shape[
    name: StaticString
](
    rank: UInt32,
    n_ranks: UInt32,
    rows_per_rank: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
) raises:
    _ar_require_pow2[name](Int(n_ranks))
    if total_rows < 1 or rows_per_rank < sp_rows(total_rows, Int(n_ranks)):
        raise Error(
            name,
            ": ",
            rows_per_rank,
            " rows per rank cannot hold ",
            total_rows,
            " rows over ",
            n_ranks,
            " ranks",
        )
    if heads < 1 or heads % Int(n_ranks) != 0 or head_dim < 1:
        raise Error(name, ": heads must split evenly over the ranks")
    if pad_w < head_dim or pad_w * 2 > _MAX_DMA_BYTES:
        raise Error(name, ": pad width must be in [head_dim, 32767]")
    if (heads // Int(n_ranks) * head_dim * 2) % 4 != 0:
        raise Error(name, ": a head group is not whole words")


def qshmem_vision_rope_a2a_fwd_rank(
    q_pad: Pointer[NoneType, MutAnyOrigin],
    k_pad: Pointer[NoneType, MutAnyOrigin],
    v_pad: Pointer[NoneType, MutAnyOrigin],
    qkv: Pointer[NoneType, MutAnyOrigin],
    cos: Pointer[NoneType, MutAnyOrigin],
    sin: Pointer[NoneType, MutAnyOrigin],
    rows_per_rank: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's fused RoPE + all-to-all; needs the EP/SP regions
    and never blocks on peers."""
    comptime name = "qwen4_exp.vision_rope_a2a_fwd"
    _check_shape[name](
        rank, n_ranks, rows_per_rank, total_rows, heads, head_dim, pad_w
    )
    var set = _qshmem_ep_set(n_ranks, _collective_group_base(ctx, rank))
    var index = Int(rank)
    var width = heads * head_dim
    var group_bytes = heads // Int(n_ranks) * head_dim * 2
    var block_bytes = set[].ep_cfg.sp_block_bytes()
    if 3 * rows_per_rank * group_bytes > block_bytes:
        raise Error(
            name,
            ": ",
            rows_per_rank,
            " rows of q, k and v head groups exceed an sp_data block of ",
            block_bytes,
            " bytes, sized by the EP config given to setup ",
            set[].ep_cfg,
        )

    comptime kernel = qshmem_vision_rope_a2a_fwd_kernel
    var sp_buf = set[].sp_data_bufs[index]
    var out_bytes = UInt64(
        Int(n_ranks) * rows_per_rank * heads // Int(n_ranks) * pad_w * 2
    )

    var qb, qo, _ = qaic_get_jit_buffer(ctx, q_pad)
    var kb, ko, _ = qaic_get_jit_buffer(ctx, k_pad)
    var vb, vo, _ = qaic_get_jit_buffer(ctx, v_pad)
    var xb, xo, _ = qaic_get_jit_buffer(ctx, qkv)
    var cb, co, _ = qaic_get_jit_buffer(ctx, cos)
    var sb, so, _ = qaic_get_jit_buffer(ctx, sin)
    var bufs: List[QAicBufferDescriptor] = [
        _ar_desc(qb, qo, out_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF),
        _ar_desc(kb, ko, out_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF),
        _ar_desc(vb, vo, out_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF),
        _ar_desc(
            xb,
            xo,
            UInt64(rows_per_rank * 5 * width * 2),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
        _ar_desc(
            cb,
            co,
            UInt64(rows_per_rank * width * 2),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
        _ar_desc(
            sb,
            so,
            UInt64(rows_per_rank * width * 2),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
        _ar_desc(
            sp_buf,
            UInt64(0),
            set[].sp_data_bytes,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
        _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            UInt64(4096),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
    ]
    var sizes: List[Int] = [
        index,
        Int(n_ranks),
        rows_per_rank,
        total_rows,
        heads,
        head_dim,
        pad_w,
        block_bytes,
    ]
    _enqueue[kernel](
        ctx,
        bufs,
        sizes,
        sp_buf,
        DRAGONFLY_NUM_CORES,
        HVX_THREAD_MASK,
    )


def qshmem_vision_a2a_rev_rank(
    output: Pointer[NoneType, MutAnyOrigin],
    x: Pointer[NoneType, MutAnyOrigin],
    rows_per_rank: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's un-pad + reverse all-to-all of `[n*P, heads/n,
    pad_w]` into `[P, heads*head_dim]`."""
    comptime name = "qwen4_exp.vision_a2a_rev"
    _check_shape[name](
        rank, n_ranks, rows_per_rank, total_rows, heads, head_dim, pad_w
    )
    var set = _qshmem_ep_set(n_ranks, _collective_group_base(ctx, rank))
    var index = Int(rank)
    var group_bytes = heads // Int(n_ranks) * head_dim * 2
    var block_bytes = set[].ep_cfg.sp_block_bytes()
    if rows_per_rank * group_bytes > block_bytes:
        raise Error(
            name,
            ": ",
            rows_per_rank,
            " rows of ",
            group_bytes,
            " bytes exceed an sp_data block of ",
            block_bytes,
            " bytes, sized by the EP config given to setup ",
            set[].ep_cfg,
        )

    comptime kernel = qshmem_vision_a2a_rev_kernel
    var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, x)
    var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, output)
    var sp_buf = set[].sp_data_bufs[index]

    var bufs: List[QAicBufferDescriptor] = [
        _ar_desc(
            in_buf,
            in_off,
            UInt64(
                Int(n_ranks) * rows_per_rank * heads // Int(n_ranks) * pad_w * 2
            ),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
        _ar_desc(
            out_buf,
            out_off,
            UInt64(rows_per_rank * heads * head_dim * 2),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
        _ar_desc(
            sp_buf,
            UInt64(0),
            set[].sp_data_bytes,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
        _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            UInt64(4096),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
    ]
    var sizes: List[Int] = [
        rows_per_rank,
        total_rows,
        heads,
        head_dim,
        pad_w,
        block_bytes,
    ]
    _enqueue[kernel](ctx, bufs, sizes, sp_buf, 1, SINGLE_THREAD_MASK)


@extensibility.register("qwen4_exp.vision_rope_a2a_fwd", DRAGONFLY)
struct Qwen4ExpVisionRopeA2aFwd:
    """Operands: `qkv` (P, 5W), `cos`/`sin` (P, W), `rows_marker` uint8[S]
    fp16; outputs `q_pad`, `k_pad`, `v_pad` (n*P, heads/n, hp)."""

    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
    ](
        q_pad: Some[Output & Tensor],
        k_pad: Some[Output & Tensor],
        v_pad: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        cos: Some[Input & Tensor],
        sin: Some[Input & Tensor],
        rows_marker: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.vision_rope_a2a_fwd"
        comptime assert conforms_to(type_of(q_pad), TileTensorable)
        comptime assert conforms_to(type_of(k_pad), TileTensorable)
        comptime assert conforms_to(type_of(v_pad), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(cos), TileTensorable)
        comptime assert conforms_to(type_of(sin), TileTensorable)
        comptime assert type_of(q_pad).rank == 3
        comptime assert type_of(k_pad).rank == 3
        comptime assert type_of(v_pad).rank == 3
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(cos).rank == 2
        comptime assert type_of(sin).rank == 2
        comptime assert type_of(rows_marker).rank == 1
        comptime assert type_of(q_pad).dtype == DType.float16
        comptime assert type_of(k_pad).dtype == DType.float16
        comptime assert type_of(v_pad).dtype == DType.float16
        comptime assert type_of(qkv).dtype == DType.float16
        comptime assert type_of(cos).dtype == DType.float16
        comptime assert type_of(sin).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var total_rows = Int(rows_marker.shape()[0].value())
        var rows_per_rank = Int(qkv.shape()[0].value())
        var width = Int(cos.shape()[1].value())
        var group_heads = Int(q_pad.shape()[1].value())
        var pad_w = Int(q_pad.shape()[2].value())
        var heads = group_heads * num_ranks
        if width % heads != 0:
            raise Error(name, ": cos width must be heads * head_dim")
        if (
            Int(qkv.shape()[1].value()) != 5 * width
            or Int(cos.shape()[0].value()) != rows_per_rank
            or Int(sin.shape()[0].value()) != rows_per_rank
            or Int(sin.shape()[1].value()) != width
        ):
            raise Error(name, ": qkv must be [P, 5W], cos/sin [P, W]")
        if (
            Int(q_pad.shape()[0].value()) != num_ranks * rows_per_rank
            or Int(k_pad.shape()[0].value()) != num_ranks * rows_per_rank
            or Int(v_pad.shape()[0].value()) != num_ranks * rows_per_rank
            or Int(k_pad.shape()[1].value()) != group_heads
            or Int(v_pad.shape()[1].value()) != group_heads
            or Int(k_pad.shape()[2].value()) != pad_w
            or Int(v_pad.shape()[2].value()) != pad_w
        ):
            raise Error(name, ": q/k/v_pad must each be [n*P, heads/n, pad_w]")
        qshmem_vision_rope_a2a_fwd_rank(
            q_pad.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            k_pad.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            v_pad.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            qkv.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            cos.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            sin.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            rows_per_rank,
            total_rows,
            heads,
            width // heads,
            pad_w,
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )


@extensibility.register("qwen4_exp.vision_a2a_rev", DRAGONFLY)
struct Qwen4ExpVisionA2aRev:
    """Operands: `attn_out` (n*P, heads/n, hp) fp16, `rows_marker` uint8[S];
    output `o` (P, heads * head_dim)."""

    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
    ](
        o: Some[Output & Tensor],
        attn_out: Some[Input & Tensor],
        rows_marker: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.vision_a2a_rev"
        comptime assert conforms_to(type_of(o), TileTensorable)
        comptime assert conforms_to(type_of(attn_out), TileTensorable)
        comptime assert type_of(o).rank == 2
        comptime assert type_of(attn_out).rank == 3
        comptime assert type_of(rows_marker).rank == 1
        comptime assert type_of(o).dtype == DType.float16
        comptime assert type_of(attn_out).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var total_rows = Int(rows_marker.shape()[0].value())
        var rows_per_rank = Int(o.shape()[0].value())
        var width = Int(o.shape()[1].value())
        var group_heads = Int(attn_out.shape()[1].value())
        var pad_w = Int(attn_out.shape()[2].value())
        var heads = group_heads * num_ranks
        if width % heads != 0:
            raise Error(name, ": o width must be heads * head_dim")
        if Int(attn_out.shape()[0].value()) != num_ranks * rows_per_rank:
            raise Error(name, ": attn_out must be [n*P, heads/n, pad_w]")
        qshmem_vision_a2a_rev_rank(
            o.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            attn_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            rows_per_rank,
            total_rows,
            heads,
            width // heads,
            pad_w,
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )
