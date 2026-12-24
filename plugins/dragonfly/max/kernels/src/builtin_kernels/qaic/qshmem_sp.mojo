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
"""Sequence-parallel split, allgather and reduce-scatter for expert
parallelism.

Token-routed expert parallelism keeps activations sequence-parallel between
the collectives: rank `r` holds rows `[r*P, r*P + valid_r)` of an `[S, H]`
tensor, padded to `P = ceil(S/N)` rows so that no kernel ever sees a zero-row
tensor. `distributed.dragonfly.sp.split` cuts a rank's share out locally;
`distributed.dragonfly.sp.allgather` reassembles `[S, H]` on every rank;
`distributed.dragonfly.sp.reduce_scatter` sums every rank's `[S, H]` and leaves each rank
its own share of the sum.

The allgather is the qshmem allgather protocol (`qshmem_allreduce.mojo`) with
ragged per-rank row counts. It runs in the `sp_data` region `qshmem_setup`
allocates, block `p` holding rank `p`'s rows, so a rank lands peer `p`'s rows
in its own block `p` with one locally computed address. Per-call sizes ride as
inline scalars, so a call writes nothing from the host, whatever its size.

The reduce-scatter is the first stage of the 2-stage allreduce with ragged
partitions: rank `r` stages the rows each peer `k` owns into its block
`N + k`, pulls its own rows from every peer's block `N + r` into its block
`p`, and every core of the rank sums them. It lands in the allgather's blocks:
each collective collects every peer's DONE before it exits, so a rank never
has both in flight.

`DragonflySpAllToAll` adds a forward and a reverse all-to-all over the same region,
with its own signal bases and header words.
"""

from std.math import align_down, ceildiv
from std.sys.info import size_of

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext, DeviceContextArray

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qshmem import qshmem_copy
from qaic_max.host.qaic import (
    qaic_launch,
    QAIC_COPY_FROM_DEVICE,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    QAicJitScalarArg,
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

from ._device import DRAGONFLY
from .qccl_comms import _collective_group_base
from .qshmem_allreduce import (
    HVX_LANES,
    HVX_THREAD_MASK,
    SINGLE_THREAD_MASK,
    _AR2_PART_BYTES,
    _AR_PROGRESS_DONE,
    _AR_PROGRESS_DONE_SENT_BASE,
    _AR_PROGRESS_ENTER,
    _AR_PROGRESS_GET_BASE,
    _AR_PROGRESS_GETS_DONE,
    _AR_PROGRESS_READY_SENT_BASE,
    _AR_PROGRESS_SLOT_PUBLISHED,
    _AR_PROGRESS_WAIT_PEER_DONE_BASE,
    _AR_PROGRESS_WAIT_PEER_READY_BASE,
    _AR_NUM_COMPUTE_THREADS,
    _QSHMEM_AR_MAX_RANKS,
    _SP_AG_SIGNAL_DONE_BASE,
    _SP_AG_SIGNAL_READY_BASE,
    _SP_HEADER_BYTES,
    _SP_RS_SIGNAL_DONE_BASE,
    _SP_RS_SIGNAL_READY_BASE,
    _ar2_reduce_partition,
    _ar_desc,
    _ar_require_pow2,
    _ar_worker_span,
    _qshmem_ep_set,
    _qshmem_ready_set,
    _qshmem_signal_retry,
    _qshmem_uint_get_retry,
    _qshmem_wait_until_retry,
)
from .utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps

comptime _SP_HDR_AG_SEQ: Int = 0
"""`sp_data` header word holding the allgather's device-maintained call
counter, the only one this module writes it from. Zeroed at allocation."""

comptime _SP_HDR_RS_SEQ: Int = 1
"""`sp_data` header word holding the reduce-scatter's device-maintained call
counter. Zeroed at allocation."""

comptime _SP_HDR_PROGRESS: Int = 2
"""The allgather's progress marker, in the `_AR_PROGRESS_*` codes; see
`qshmem_sp_read_progress`."""

comptime _SP_HDR_STATUS: Int = 3
"""Scratch status word for diagnostic kernels; the collectives leave it."""

comptime _SP_HDR_RS_PROGRESS: Int = 4
"""The reduce-scatter's progress marker, in the `_AR_PROGRESS_*` codes."""

comptime _SP_GET_CHUNK_BYTES: Int = Int(_AR2_PART_BYTES)
"""Largest single get a collective issues: the 2-stage allreduce's partition
size."""


@inline(.always)
def sp_rows(total_rows: Int, num_ranks: Int) -> Int:
    """Rows every rank holds of a `total_rows` tensor, padding included."""
    return ceildiv(total_rows, num_ranks)


@inline(.always)
def sp_valid_rows(rank: Int, rows_per_rank: Int, total_rows: Int) -> Int:
    """Real (unpadded) rows rank `rank` holds: zero past the end of the
    tensor, short for the rank holding its tail."""
    var start = rank * rows_per_rank
    if start >= total_rows:
        return 0
    return min(rows_per_rank, total_rows - start)


# ===-----------------------------------------------------------------------===#
# distributed.dragonfly.sp.split
# ===-----------------------------------------------------------------------===#


def _sp_split_kernel(
    x: Pointer[UInt8, MutUnsafeAnyOrigin],
    x_sp: Pointer[UInt8, MutUnsafeAnyOrigin],
    valid_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    src_offset: Int,
    copy_bytes: Int,
    total_bytes: Int,
    valid: Int,
):
    """Copies `copy_bytes` of `x` from `src_offset` into `x_sp`, zeroes the
    rest of `x_sp`, and records `valid`. One thread: the copy is the DMA
    engine's, and the zero tail is at most one rank's padding."""
    if Int(npu_thread_idx()) != 0:
        return

    valid_rows[] = UInt32(valid)
    if copy_bytes > 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0), x.unsafe_offset(src_offset), copy_bytes, x_sp, 0
            )
        )

    # Only after the copy retires, so the fill never overlaps the in-flight
    # copy.
    var tail = x_sp.unsafe_offset(copy_bytes)
    var tail_bytes = total_bytes - copy_bytes
    var vec_bytes = align_down(tail_bytes, HVX_VECTOR_SIZE)
    for i in range(0, vec_bytes, HVX_VECTOR_SIZE):
        tail.unsafe_store[HVX_VECTOR_SIZE](
            i, SIMD[DType.uint8, HVX_VECTOR_SIZE](0)
        )
    for i in range(vec_bytes, tail_bytes):
        tail.unsafe_offset(i)[] = 0


def sp_split_rank(
    x_sp: Pointer[UInt8, MutUnsafeAnyOrigin],
    valid_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    x: Pointer[UInt8, MutUnsafeAnyOrigin],
    total_rows: Int,
    row_bytes: Int,
    rank: Int,
    num_ranks: Int,
    ctx: DeviceContext,
) raises:
    """Enqueues rank `rank`'s split of an `[total_rows, row_bytes]` tensor
    into its `[sp_rows(total_rows, num_ranks), row_bytes]` share."""
    var rows_per_rank = sp_rows(total_rows, num_ranks)
    var valid = sp_valid_rows(rank, rows_per_rank, total_rows)
    var compiled = ctx.compile_function[_sp_split_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        compiled,
        x,
        x_sp,
        valid_rows,
        rank * rows_per_rank * row_bytes,
        valid * row_bytes,
        rows_per_rank * row_bytes,
        valid,
    )


@extensibility.register("distributed.dragonfly.sp.split", DRAGONFLY)
struct DragonflySpSplit:
    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
    ](
        x_sp: Some[Output & Tensor],
        valid_rows: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Cuts this rank's `[ceil(S/N), H]` share out of `[S, H]`, zeroing
        the padding rows, and writes how many rows are real."""
        comptime assert conforms_to(type_of(x_sp), TileTensorable)
        comptime assert conforms_to(type_of(valid_rows), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime dtype = type_of(x_sp).dtype
        comptime assert type_of(x_sp).rank == 2
        comptime assert type_of(valid_rows).rank == 1
        comptime assert type_of(valid_rows).dtype == DType.uint32
        comptime assert type_of(x).rank == 2
        comptime assert type_of(x).dtype == dtype
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "distributed.dragonfly.sp.split: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var total_rows = Int(x.shape()[0].value())
        var hidden = Int(x.shape()[1].value())
        if (
            Int(x_sp.shape()[0].value()) != sp_rows(total_rows, num_ranks)
            or Int(x_sp.shape()[1].value()) != hidden
        ):
            raise Error(
                (
                    "distributed.dragonfly.sp.split: x_sp must be [ceil(S/N),"
                    " H] = ["
                ),
                sp_rows(total_rows, num_ranks),
                ", ",
                hidden,
                "]",
            )
        sp_split_rank(
            x_sp.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[UInt8](),
            valid_rows.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            x.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            total_rows,
            hidden * size_of[dtype](),
            rank_id,
            num_ranks,
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# distributed.dragonfly.sp.allgather
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _sp_get_chunked(
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    nbytes: Int,
    pe: Int,
):
    """Pulls `nbytes` at `src` of peer `pe`'s region into `dst` of this one.

    The get moves whole words, so an `nbytes` of 2 mod 4 moves 2 bytes past
    both ends; blocks are 128-byte multiples no smaller than `nbytes`, which
    keeps that word inside the source block and the landing block.
    """
    var done = 0
    while done < nbytes:
        var chunk = min(_SP_GET_CHUNK_BYTES, nbytes - done)
        _qshmem_uint_get_retry(
            dst.unsafe_offset(done)
            .unsafe_bitcast[UInt32]()
            .as_unsafe_any_origin(),
            src.unsafe_offset(done)
            .unsafe_bitcast[UInt32]()
            .as_unsafe_any_origin(),
            UInt32(ceildiv(chunk, 4)),
            Int32(pe),
        )
        done += chunk


@inline(.never)
def qshmem_sp_allgather_kernel[
    sync_cores: Bool = False
](
    x_sp: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[UInt8, MutUnsafeAnyOrigin],
    sp_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    rows_per_rank: Int,
    total_rows: Int,
    row_bytes: Int,
    block_bytes: Int,
):
    """`_sp_allgather_body`, alone on NSP0 or (`sync_cores`) launched on every
    core: the entry barrier holds NSP0 until every core retired the launch
    before it (the producer of `x_sp`)."""
    comptime if sync_cores:
        var thread_id = Int(npu_thread_idx())
        sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())
        if Int(npu_core_idx()) == 0 and thread_id == 0:
            _sp_allgather_body(
                x_sp,
                output,
                sp_data,
                signals,
                rows_per_rank,
                total_rows,
                row_bytes,
                block_bytes,
            )
        sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())
    else:
        _sp_allgather_body(
            x_sp,
            output,
            sp_data,
            signals,
            rows_per_rank,
            total_rows,
            row_bytes,
            block_bytes,
        )


@inline(.never)
def _sp_allgather_body(
    x_sp: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[UInt8, MutUnsafeAnyOrigin],
    sp_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    rows_per_rank: Int,
    total_rows: Int,
    row_bytes: Int,
    block_bytes: Int,
):
    """Gathers every rank's valid rows of `x_sp` into `output` on NSP0.

    Protocol invariants are the qshmem allgather's: a device-maintained
    sequence in the `sp_data` header, sender-indexed sequence-valued signals
    on this path's own words, an entry barrier before any get, and the mutual
    DONE before exit. A peer with no valid rows is skipped but still owed its
    DONE, and still sends its READY.
    """
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var signals_any = signals.as_unsafe_any_origin()
    var header = sp_data.unsafe_bitcast[UInt32]()
    var blocks = sp_data.unsafe_offset(_SP_HEADER_BYTES)

    var seq = header.unsafe_offset(_SP_HDR_AG_SEQ)[] + 1
    header.unsafe_offset(_SP_HDR_AG_SEQ)[] = seq
    header.unsafe_offset(_SP_HDR_PROGRESS)[] = _AR_PROGRESS_ENTER

    var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
    var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)

    # Peers can only pull from a qshmem region, so this rank's rows are staged
    # into its block. The copy straight to the output needs no peer, so it
    # runs underneath the whole exchange.
    var my_bytes = sp_valid_rows(pe, rows_per_rank, total_rows) * row_bytes
    if my_bytes > 0:
        var staged = DMAOps.submit_linear_copy(
            UInt32(0), x_sp, my_bytes, blocks.unsafe_offset(pe * block_bytes), 0
        )
        handles[pe] = DMAOps.submit_linear_copy(
            UInt32(0),
            x_sp,
            my_bytes,
            output.unsafe_offset(pe * rows_per_rank * row_bytes),
            0,
        )
        pending[pe] = True
        _ = DMAOps.wait(staged)
    header.unsafe_offset(_SP_HDR_PROGRESS)[] = _AR_PROGRESS_SLOT_PUBLISHED

    for p in range(n_pes):
        if p == pe:
            continue
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_SP_AG_SIGNAL_READY_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _SP_HDR_PROGRESS
        )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

    # Entry barrier, as in the 1-stage kernel: no get of this call starts
    # until every rank has retired the previous one.
    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _SP_HDR_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _SP_AG_SIGNAL_READY_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )

    # Rotated, so the ranks' first pulls hit different sources.
    for j in range(1, n_pes):
        var p = (pe + j) % n_pes
        var p_bytes = sp_valid_rows(p, rows_per_rank, total_rows) * row_bytes
        if p_bytes > 0:
            header.unsafe_offset(
                _SP_HDR_PROGRESS
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            var block = blocks.unsafe_offset(p * block_bytes)
            _sp_get_chunked(block, block, p_bytes, p)
            handles[p] = DMAOps.submit_linear_copy(
                UInt32(0),
                block,
                p_bytes,
                output.unsafe_offset(p * rows_per_rank * row_bytes),
                0,
            )
            pending[p] = True
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_SP_AG_SIGNAL_DONE_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _SP_HDR_PROGRESS
        )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    for p in range(n_pes):
        if p == pe:
            continue
        header.unsafe_offset(
            _SP_HDR_PROGRESS
        )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
        _qshmem_wait_until_retry(
            signals.unsafe_offset(
                _SP_AG_SIGNAL_DONE_BASE + p
            ).as_unsafe_any_origin(),
            QSHMEM_CMP_GE,
            seq,
        )
    header.unsafe_offset(_SP_HDR_PROGRESS)[] = _AR_PROGRESS_GETS_DONE

    # The next call's gets land in the same blocks, so every copy out of them
    # retires first.
    for p in range(n_pes):
        if pending[p]:
            _ = DMAOps.wait(handles[p])
    header.unsafe_offset(_SP_HDR_PROGRESS)[] = _AR_PROGRESS_DONE


def qshmem_sp_allgather_rank[
    dtype: DType, sync_cores: Bool = False
](
    output: Pointer[NoneType, MutAnyOrigin],
    x_sp: Pointer[NoneType, MutAnyOrigin],
    rows_per_rank: Int,
    total_rows: Int,
    hidden: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's allgather of `[rows_per_rank, hidden]` shares into
    `[total_rows, hidden]`.

    Needs the regions `qshmem_setup` allocates; the ranks rendezvous on
    device, so the call does not block on its peers.

    Raises:
        If the rank count is not a power of two, `rows_per_rank` is not
        `ceil(total_rows / n_ranks)`, the EP/SP regions are missing, or a
        share does not fit one `sp_data` block.
    """
    _ar_require_pow2["qshmem_sp_allgather"](Int(n_ranks))
    if total_rows < 1 or rows_per_rank < sp_rows(total_rows, Int(n_ranks)):
        raise Error(
            "qshmem_sp_allgather: ",
            rows_per_rank,
            " rows per rank do not split ",
            total_rows,
            " rows over ",
            n_ranks,
            " ranks",
        )
    var set = _qshmem_ep_set(n_ranks, _collective_group_base(ctx, rank))
    var index = Int(rank)
    var row_bytes = hidden * size_of[dtype]()
    if row_bytes % 4 != 0:
        raise Error(
            "qshmem_sp_allgather: rows of ",
            row_bytes,
            " bytes are not whole words, and the qshmem get moves words",
        )
    var block_bytes = set[].ep_cfg.sp_block_bytes()
    if rows_per_rank * row_bytes > block_bytes:
        raise Error(
            "qshmem_sp_allgather: ",
            rows_per_rank,
            " rows of ",
            row_bytes,
            " bytes exceed an sp_data block of ",
            block_bytes,
            " bytes, sized by the EP config given to setup ",
            set[].ep_cfg,
        )

    comptime kernel = qshmem_sp_allgather_kernel[sync_cores]

    var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, x_sp)
    var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, output)
    var sp_buf = set[].sp_data_bufs[index]

    # The four sizes ride as inline scalars, in kernel-argument order; the
    # recorder copies their bytes, so their descriptors are placeholders.
    comptime _NARGS = 8
    comptime _FIRST_SCALAR = 4
    var sizes: List[Int] = [rows_per_rank, total_rows, row_bytes, block_bytes]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    var descs = List(
        length=_NARGS,
        fill=_ar_desc(
            sp_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for i in range(_FIRST_SCALAR, _NARGS):
        scalars[i] = QAicJitScalarArg(
            UInt64(Int(sizes.unsafe_ptr().unsafe_offset(i - _FIRST_SCALAR))),
            UInt32(size_of[Int]()),
        )
    descs[0] = _ar_desc(
        in_buf,
        in_off,
        UInt64(rows_per_rank * row_bytes),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    descs[1] = _ar_desc(
        out_buf,
        out_off,
        UInt64(total_rows * row_bytes),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    descs[2] = _ar_desc(
        sp_buf,
        UInt64(0),
        set[].sp_data_bytes,
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    descs[3] = _ar_desc(
        set[].signal_bufs[index],
        UInt64(0),
        UInt64(4096),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    comptime if sync_cores:
        var core_descs = List(
            length=_NARGS * DRAGONFLY_NUM_CORES,
            fill_with=lambda (i: Int) {
                imm descs
            } -> QAicBufferDescriptor: descs[i % _NARGS],
        )
        qaic_launch[kernel](
            ctx,
            core_descs.unsafe_ptr(),
            _NARGS,
            DRAGONFLY_NUM_CORES,
            HVX_THREAD_MASK,
            scalar_args=scalars,
        )
    else:
        qaic_launch[kernel](
            ctx,
            descs.unsafe_ptr(),
            _NARGS,
            1,
            SINGLE_THREAD_MASK,
            scalar_args=scalars,
        )
    # The launch reads this list only through its address; keep it alive past
    # the launch.
    _ = sizes^


# Per-device, like `matmul.gemv_allreduce`: `ops.custom` takes one device, so each
# rank's graph carries its own instance, told its rank by a parameter, and the
# ranks rendezvous on device through the signal words.
@extensibility.register("distributed.dragonfly.sp.allgather", DRAGONFLY)
struct DragonflySpAllgather:
    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
    ](
        output: Some[Output & Tensor],
        x_sp: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Reassembles `[S, H]` from every rank's `[ceil(S/N), H]` share."""
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x_sp), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(x_sp).rank == 2
        comptime assert type_of(x_sp).dtype == dtype
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "distributed.dragonfly.sp.allgather: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "distributed.dragonfly.sp.allgather on QAIC: fp16/bf16 only"
        if Int(output.shape()[1].value()) != Int(x_sp.shape()[1].value()):
            raise Error(
                "distributed.dragonfly.sp.allgather: input and output widths"
                " differ"
            )
        qshmem_sp_allgather_rank[dtype](
            output.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            x_sp.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            Int(x_sp.shape()[0].value()),
            Int(output.shape()[0].value()),
            Int(x_sp.shape()[1].value()),
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# distributed.dragonfly.sp.reduce_scatter
# ===-----------------------------------------------------------------------===#


@inline(.never)
def qshmem_sp_reduce_scatter_kernel[
    dtype: DType
](
    x: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    x_sp: MutPointer[Scalar[dtype], MutUnsafeAnyOrigin],
    sp_data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
    rank: Int,
    n_ranks: Int,
    rows_per_rank: Int,
    total_rows: Int,
    hidden: Int,
    block_bytes: Int,
):
    """Sums every rank's `x` and writes this rank's rows of the sum to `x_sp`,
    zero-padded, on every core.

    Core 0's thread 0 alone stages and moves rows, under the qshmem allgather's
    protocol invariants on the reduce-scatter's own sequence counter and
    signal words; a rank with no real rows still sends and owes every signal.
    Every HVX thread of every core then reduces a slice, as in the 2-stage
    allreduce: this rank's own rows first, then each peer's in rank order, in
    fp32.
    """
    var thread_id = Int(npu_thread_idx())
    var core_id = Int(npu_core_idx())
    var n_workers = Int(npu_num_cores()) * _AR_NUM_COMPUTE_THREADS
    var worker_id = core_id * _AR_NUM_COMPUTE_THREADS + thread_id
    var is_lead = core_id == 0 and thread_id == 0
    var header = sp_data.unsafe_bitcast[UInt32]()
    var blocks = sp_data.unsafe_offset(_SP_HEADER_BYTES)
    var row_bytes = hidden * size_of[dtype]()
    var my_rows = sp_valid_rows(rank, rows_per_rank, total_rows)

    # Entry barrier: the lead stages `x`, which every core's previous launch
    # wrote, so no core may still be running it.
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    var seq: UInt32 = 0
    if is_lead:
        var signals_any = signals.as_unsafe_any_origin()
        seq = header.unsafe_offset(_SP_HDR_RS_SEQ)[] + 1
        header.unsafe_offset(_SP_HDR_RS_SEQ)[] = seq
        header.unsafe_offset(_SP_HDR_RS_PROGRESS)[] = _AR_PROGRESS_ENTER

        # Peers can only pull from a qshmem region, so the rows each peer owns
        # are staged into this rank's block for it.
        var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
        var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)
        for k in range(n_ranks):
            var k_bytes = (
                sp_valid_rows(k, rows_per_rank, total_rows) * row_bytes
            )
            if k != rank and k_bytes > 0:
                handles[k] = DMAOps.submit_linear_copy(
                    UInt32(0),
                    x.unsafe_bitcast[UInt8]().unsafe_offset(
                        k * rows_per_rank * row_bytes
                    ),
                    k_bytes,
                    blocks.unsafe_offset((n_ranks + k) * block_bytes),
                    0,
                )
                pending[k] = True
        for k in range(n_ranks):
            if pending[k]:
                _ = DMAOps.wait(handles[k])
        header.unsafe_offset(
            _SP_HDR_RS_PROGRESS
        )[] = _AR_PROGRESS_SLOT_PUBLISHED

        for p in range(n_ranks):
            if p == rank:
                continue
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_SP_RS_SIGNAL_READY_BASE + rank),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )
            header.unsafe_offset(
                _SP_HDR_RS_PROGRESS
            )[] = _AR_PROGRESS_READY_SENT_BASE + UInt32(p)

        # Entry barrier: no get of this call starts until every rank has
        # retired the previous one.
        for p in range(n_ranks):
            if p == rank:
                continue
            header.unsafe_offset(
                _SP_HDR_RS_PROGRESS
            )[] = _AR_PROGRESS_WAIT_PEER_READY_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _SP_RS_SIGNAL_READY_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )

        # Rotated, so the ranks' first pulls hit different sources.
        for j in range(1, n_ranks):
            var p = (rank + j) % n_ranks
            if my_rows > 0:
                header.unsafe_offset(
                    _SP_HDR_RS_PROGRESS
                )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
                _sp_get_chunked(
                    blocks.unsafe_offset(p * block_bytes),
                    blocks.unsafe_offset((n_ranks + rank) * block_bytes),
                    my_rows * row_bytes,
                    p,
                )
            _qshmem_signal_retry(
                signals_any.unsafe_offset(_SP_RS_SIGNAL_DONE_BASE + rank),
                seq,
                QSHMEM_SIGNAL_SET,
                Int32(p),
            )
            header.unsafe_offset(
                _SP_HDR_RS_PROGRESS
            )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    # Every landing has arrived; all threads share the reduce.
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())

    # One span per worker over the whole share, so no two workers write the
    # same vector: it reduces the real rows in it and zeroes the padding.
    var start, count = _ar_worker_span(
        rows_per_rank * hidden, worker_id, n_workers
    )
    var real = min(start + count, my_rows * hidden)
    if real > start:
        _ar2_reduce_partition(
            x.unsafe_offset(rank * rows_per_rank * hidden + start),
            blocks.unsafe_bitcast[Scalar[dtype]]().unsafe_offset(start),
            block_bytes // size_of[dtype](),
            n_ranks,
            rank,
            x_sp.unsafe_offset(start),
            real - start,
        )
    var pad_start = max(start, my_rows * hidden)
    var pad_count = start + count - pad_start
    var vec_count = align_down(max(pad_count, 0), HVX_LANES)
    for i in range(pad_start, pad_start + vec_count, HVX_LANES):
        x_sp.unsafe_store[HVX_LANES](i, SIMD[dtype, HVX_LANES](0))
    for i in range(pad_start + vec_count, pad_start + pad_count):
        x_sp.unsafe_offset(i)[] = 0

    if is_lead:
        for p in range(n_ranks):
            if p == rank:
                continue
            header.unsafe_offset(
                _SP_HDR_RS_PROGRESS
            )[] = _AR_PROGRESS_WAIT_PEER_DONE_BASE + UInt32(p)
            _qshmem_wait_until_retry(
                signals.unsafe_offset(
                    _SP_RS_SIGNAL_DONE_BASE + p
                ).as_unsafe_any_origin(),
                QSHMEM_CMP_GE,
                seq,
            )
        header.unsafe_offset(_SP_HDR_RS_PROGRESS)[] = _AR_PROGRESS_DONE

    # Exit barrier: the next launch reads every core's slice of `x_sp`.
    sync_hvx_threads_across_nsps(UInt32(thread_id), npu_num_cores())


def qshmem_sp_reduce_scatter_rank[
    dtype: DType
](
    output: Pointer[NoneType, MutAnyOrigin],
    x: Pointer[NoneType, MutAnyOrigin],
    rows_per_rank: Int,
    total_rows: Int,
    hidden: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's reduce-scatter of `[total_rows, hidden]` into its
    `[rows_per_rank, hidden]` share of the sum.

    Needs the regions `qshmem_setup` allocates. The kernel is compiled for
    `dtype` here, so any 2-byte dtype serves.

    Raises:
        If the rank count is not a power of two, `rows_per_rank` is not
        `ceil(total_rows / n_ranks)`, the EP/SP regions are missing, or a
        share does not fit one `sp_data` block.
    """
    comptime assert (
        size_of[dtype]() == 2
    ), "qshmem_sp_reduce_scatter: the SP regions hold 2-byte elements"
    _ar_require_pow2["qshmem_sp_reduce_scatter"](Int(n_ranks))
    if total_rows < 1 or rows_per_rank != sp_rows(total_rows, Int(n_ranks)):
        raise Error(
            "qshmem_sp_reduce_scatter: ",
            rows_per_rank,
            " rows per rank do not split ",
            total_rows,
            " rows over ",
            n_ranks,
            " ranks",
        )
    var set = _qshmem_ep_set(n_ranks, _collective_group_base(ctx, rank))
    var index = Int(rank)
    var row_bytes = hidden * size_of[dtype]()
    if row_bytes % 4 != 0:
        raise Error(
            "qshmem_sp_reduce_scatter: rows of ",
            row_bytes,
            " bytes are not whole words, and the qshmem get moves words",
        )
    var block_bytes = set[].ep_cfg.sp_block_bytes()
    if rows_per_rank * row_bytes > block_bytes:
        raise Error(
            "qshmem_sp_reduce_scatter: ",
            rows_per_rank,
            " rows of ",
            row_bytes,
            " bytes exceed an sp_data block of ",
            block_bytes,
            " bytes, sized by the EP config given to setup ",
            set[].ep_cfg,
        )

    comptime kernel = qshmem_sp_reduce_scatter_kernel[dtype]
    var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, x)
    var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, output)
    var sp_buf = set[].sp_data_bufs[index]

    # Every core takes the same buffers and slices the reduce by worker
    # index; the six sizes ride as inline scalars, shared by every core. The
    # scalars hold only their addresses, so the sizes are freed after the
    # enqueue, which copies their bytes.
    comptime _NARGS = 10
    comptime _FIRST_SCALAR = 4
    comptime n_cores = DRAGONFLY_NUM_CORES
    var sizes: List[Int] = [
        index,
        Int(n_ranks),
        rows_per_rank,
        total_rows,
        hidden,
        block_bytes,
    ]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(_FIRST_SCALAR, _NARGS):
        scalars[i] = QAicJitScalarArg(
            UInt64(Int(sizes.unsafe_ptr().unsafe_offset(i - _FIRST_SCALAR))),
            UInt32(size_of[Int]()),
        )
    var one = List(
        length=_NARGS,
        fill=_ar_desc(
            sp_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    one[0] = _ar_desc(
        in_buf,
        in_off,
        UInt64(total_rows * row_bytes),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    one[1] = _ar_desc(
        out_buf,
        out_off,
        UInt64(rows_per_rank * row_bytes),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    one[2] = _ar_desc(
        sp_buf,
        UInt64(0),
        set[].sp_data_bytes,
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    one[3] = _ar_desc(
        set[].signal_bufs[index],
        UInt64(0),
        UInt64(4096),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    var descs = List(
        length=_NARGS * n_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % _NARGS
        ],
    )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        n_cores,
        HVX_THREAD_MASK,
        scalar_args=scalars,
    )
    # The launch reads this list only through its address; keep it alive past
    # the launch.
    _ = sizes^


@extensibility.register("distributed.dragonfly.sp.reduce_scatter", DRAGONFLY)
struct DragonflySpReduceScatter:
    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
    ](
        x_sp: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Sums every rank's `[S, H]` and writes this rank's
        `[ceil(S/N), H]` share of the sum, zero-padded."""
        comptime assert conforms_to(type_of(x_sp), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime dtype = type_of(x_sp).dtype
        comptime assert type_of(x_sp).rank == 2
        comptime assert type_of(x).rank == 2
        comptime if ctx.target.is_cpu():
            raise Error(
                "distributed.dragonfly.sp.reduce_scatter: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "distributed.dragonfly.sp.reduce_scatter on QAIC: fp16/bf16 only"
        if Int(Int(x_sp.shape()[1].value())) != Int(Int(x.shape()[1].value())):
            raise Error(
                "distributed.dragonfly.sp.reduce_scatter: input and output"
                " widths differ"
            )
        qshmem_sp_reduce_scatter_rank[dtype](
            x_sp.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            x.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            Int(Int(x_sp.shape()[0].value())),
            Int(Int(x.shape()[0].value())),
            Int(Int(x.shape()[1].value())),
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# distributed.dragonfly.sp.all_to_all
# ===-----------------------------------------------------------------------===#

comptime _SP_A2A_SIGNAL_READY_BASE: Int = 24 * _QSHMEM_AR_MAX_RANKS
comptime _SP_A2A_SIGNAL_DONE_BASE: Int = 25 * _QSHMEM_AR_MAX_RANKS
"""All-to-all signal slots, words `[192, 208)`, indexed by sender; 128..191 are
taken by the layer and Qwen all-reduces."""

comptime _SP_HDR_A2A_SEQ: Int = 5
"""`sp_data` header word holding the all-to-all's device-maintained call
counter. Zeroed at allocation."""

comptime _SP_HDR_A2A_PROGRESS: Int = 6
"""The all-to-all's progress marker, in the `_AR_PROGRESS_*` codes."""

comptime _A2A_FORWARD: Int = 0
comptime _A2A_REVERSE: Int = 1


@inline(.never)
def qshmem_sp_all_to_all_kernel(
    x: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[UInt8, MutUnsafeAnyOrigin],
    sp_data: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    mode: Int,
    rows_per_rank: Int,
    total_rows: Int,
    row_bytes: Int,
    block_bytes: Int,
):
    """Swaps row chunks between every pair of ranks, on NSP0 thread 0, with
    the reduce-scatter's stage-1 protocol on its own counter and signals.
    Chunk `k` of `x` is `rows_per_rank` rows; see `DragonflySpAllToAll`."""
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var signals_any = signals.as_unsafe_any_origin()
    var header = sp_data.unsafe_bitcast[UInt32]()
    var blocks = sp_data.unsafe_offset(_SP_HEADER_BYTES)
    var reverse = mode == _A2A_REVERSE
    var chunk_stride = rows_per_rank * row_bytes
    var out_row_bytes = n_pes * row_bytes if reverse else row_bytes
    var my_rows = sp_valid_rows(pe, rows_per_rank, total_rows)

    var seq = header.unsafe_offset(_SP_HDR_A2A_SEQ)[] + 1
    header.unsafe_offset(_SP_HDR_A2A_SEQ)[] = seq
    header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_ENTER

    var staged = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
    var is_staged = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)
    var handles = Array[UInt32, _QSHMEM_AR_MAX_RANKS](fill=0)
    var pending = Array[Bool, _QSHMEM_AR_MAX_RANKS](fill=False)

    # Peers can only pull from a qshmem region, so each peer's chunk is staged
    # into this rank's block `N+k`.
    for k in range(n_pes):
        if k == pe:
            continue
        var k_rows = sp_valid_rows(k, rows_per_rank, total_rows)
        var send_rows = k_rows if reverse else my_rows
        if send_rows > 0:
            staged[k] = DMAOps.submit_linear_copy(
                UInt32(0),
                x.unsafe_offset(k * chunk_stride),
                send_rows * row_bytes,
                blocks.unsafe_offset((n_pes + k) * block_bytes),
                0,
            )
            is_staged[k] = True

    # The own chunk needs no peer, so it copies straight out underneath the
    # exchange.
    if my_rows > 0:
        if reverse:
            handles[pe] = DMAOps.submit_2d_region(
                UInt32(0),
                x.unsafe_offset(pe * chunk_stride),
                output.unsafe_offset(pe * row_bytes),
                UInt32(my_rows),
                UInt32(row_bytes),
                UInt32(out_row_bytes),
                UInt32(row_bytes),
                True,
                False,
                UInt32(0),
            )
        else:
            handles[pe] = DMAOps.submit_linear_copy(
                UInt32(0),
                x.unsafe_offset(pe * chunk_stride),
                my_rows * row_bytes,
                output.unsafe_offset(pe * chunk_stride),
                0,
            )
        pending[pe] = True

    for k in range(n_pes):
        if is_staged[k]:
            _ = DMAOps.wait(staged[k])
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

    # Entry barrier: no get of this call starts until every rank has retired
    # the previous one.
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

    # Rotated, so the ranks' first pulls hit different sources.
    for j in range(1, n_pes):
        var p = (pe + j) % n_pes
        var recv_rows = my_rows if reverse else sp_valid_rows(
            p, rows_per_rank, total_rows
        )
        if recv_rows > 0:
            header.unsafe_offset(
                _SP_HDR_A2A_PROGRESS
            )[] = _AR_PROGRESS_GET_BASE + UInt32(p)
            var landing = blocks.unsafe_offset(p * block_bytes)
            _sp_get_chunked(
                landing,
                blocks.unsafe_offset((n_pes + pe) * block_bytes),
                recv_rows * row_bytes,
                p,
            )
            if reverse:
                handles[p] = DMAOps.submit_2d_region(
                    UInt32(0),
                    landing,
                    output.unsafe_offset(p * row_bytes),
                    UInt32(recv_rows),
                    UInt32(row_bytes),
                    UInt32(out_row_bytes),
                    UInt32(row_bytes),
                    True,
                    False,
                    UInt32(0),
                )
            else:
                handles[p] = DMAOps.submit_linear_copy(
                    UInt32(0),
                    landing,
                    recv_rows * row_bytes,
                    output.unsafe_offset(p * chunk_stride),
                    0,
                )
            pending[p] = True
        _qshmem_signal_retry(
            signals_any.unsafe_offset(_SP_A2A_SIGNAL_DONE_BASE + pe),
            seq,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )
        header.unsafe_offset(
            _SP_HDR_A2A_PROGRESS
        )[] = _AR_PROGRESS_DONE_SENT_BASE + UInt32(p)

    # The reverse output's padding rows are zero, as the other SP ops leave
    # theirs; the copies above write only rows below `my_rows`.
    if reverse:
        var tail = output.unsafe_offset(my_rows * out_row_bytes)
        var tail_bytes = (rows_per_rank - my_rows) * out_row_bytes
        var vec_bytes = align_down(tail_bytes, HVX_VECTOR_SIZE)
        for i in range(0, vec_bytes, HVX_VECTOR_SIZE):
            tail.unsafe_store[HVX_VECTOR_SIZE](
                i, SIMD[DType.uint8, HVX_VECTOR_SIZE](0)
            )
        for i in range(vec_bytes, tail_bytes):
            tail.unsafe_offset(i)[] = 0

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

    # The next call's gets land in the same blocks, so every copy out of them
    # retires first.
    for p in range(n_pes):
        if pending[p]:
            _ = DMAOps.wait(handles[p])
    header.unsafe_offset(_SP_HDR_A2A_PROGRESS)[] = _AR_PROGRESS_DONE


def qshmem_sp_all_to_all_rank[
    dtype: DType
](
    output: Pointer[NoneType, MutAnyOrigin],
    x: Pointer[NoneType, MutAnyOrigin],
    mode: Int,
    rows_per_rank: Int,
    total_rows: Int,
    width: Int,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's all-to-all of `rows_per_rank`-row chunks with
    `total_rows` real; needs the EP/SP regions, never blocks on peers."""
    _ar_require_pow2["qshmem_sp_all_to_all"](Int(n_ranks))
    if mode != _A2A_FORWARD and mode != _A2A_REVERSE:
        raise Error("qshmem_sp_all_to_all: mode ", mode, " is not 0 or 1")
    if total_rows < 1 or rows_per_rank < sp_rows(total_rows, Int(n_ranks)):
        raise Error(
            "qshmem_sp_all_to_all: ",
            rows_per_rank,
            " rows per rank cannot hold ",
            total_rows,
            " rows over ",
            n_ranks,
            " ranks",
        )
    var set = _qshmem_ep_set(n_ranks, _collective_group_base(ctx, rank))
    var index = Int(rank)
    var row_bytes = width * size_of[dtype]()
    if row_bytes % 4 != 0:
        raise Error(
            "qshmem_sp_all_to_all: rows of ",
            row_bytes,
            " bytes are not whole words, and the qshmem get moves words",
        )
    var block_bytes = set[].ep_cfg.sp_block_bytes()
    if rows_per_rank * row_bytes > block_bytes:
        raise Error(
            "qshmem_sp_all_to_all: ",
            rows_per_rank,
            " rows of ",
            row_bytes,
            " bytes exceed an sp_data block of ",
            block_bytes,
            " bytes, sized by the EP config given to setup ",
            set[].ep_cfg,
        )

    comptime kernel = qshmem_sp_all_to_all_kernel

    var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, x)
    var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, output)
    var sp_buf = set[].sp_data_bufs[index]

    # The five sizes ride as inline scalars, in kernel-argument order.
    comptime _NARGS = 9
    comptime _FIRST_SCALAR = 4
    var sizes: List[Int] = [
        mode,
        rows_per_rank,
        total_rows,
        row_bytes,
        block_bytes,
    ]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    var descs = List(
        length=_NARGS,
        fill=_ar_desc(
            sp_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for i in range(_FIRST_SCALAR, _NARGS):
        scalars[i] = QAicJitScalarArg(
            UInt64(Int(sizes.unsafe_ptr().unsafe_offset(i - _FIRST_SCALAR))),
            UInt32(size_of[Int]()),
        )
    var payload_bytes = UInt64(Int(n_ranks) * rows_per_rank * row_bytes)
    descs[0] = _ar_desc(
        in_buf, in_off, payload_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    descs[1] = _ar_desc(
        out_buf, out_off, payload_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    descs[2] = _ar_desc(
        sp_buf, UInt64(0), set[].sp_data_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    descs[3] = _ar_desc(
        set[].signal_bufs[index],
        UInt64(0),
        UInt64(4096),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        1,
        SINGLE_THREAD_MASK,
        scalar_args=scalars,
    )
    # The launch reads this list only through its address; keep it alive past
    # the launch.
    _ = sizes^


@extensibility.register("distributed.dragonfly.sp.all_to_all", DRAGONFLY)
struct DragonflySpAllToAll:
    @staticmethod
    def execute[
        mode: Int,
        rank_id: Int,
        num_ranks: Int,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        rows_marker: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Mode 0: `[n, P, C]` to `[n*P, C]`, rank `s`'s rows at `s*P`. Mode 1:
        `[n*P, C]` to `[P, n*C]`, rank `j`'s chunk at columns `j*C`. Rank `s`
        owns rows `s*P..` of `S = len(rows_marker)`, `P >= ceil(S/n)`."""
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(x).dtype == dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(rows_marker).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "distributed.dragonfly.sp.all_to_all: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16 or dtype == .bfloat16
        ), "distributed.dragonfly.sp.all_to_all on QAIC: fp16/bf16 only"
        comptime assert mode == _A2A_FORWARD or mode == _A2A_REVERSE, (
            "distributed.dragonfly.sp.all_to_all: mode is 0 (forward) or 1"
            " (reverse)"
        )
        var total_rows = Int(rows_marker.shape()[0].value())
        var rows_per_rank: Int
        var width: Int
        comptime if mode == _A2A_FORWARD:
            comptime assert type_of(x).rank == 3
            rows_per_rank = Int(x.shape()[1].value())
            width = Int(x.shape()[2].value())
            if (
                Int(x.shape()[0].value()) != num_ranks
                or Int(output.shape()[0].value()) != num_ranks * rows_per_rank
                or Int(output.shape()[1].value()) != width
            ):
                raise Error(
                    "distributed.dragonfly.sp.all_to_all: forward maps [n, P,"
                    " C] to [n*P, C]"
                )
        else:
            comptime assert type_of(x).rank == 2
            width = Int(x.shape()[1].value())
            rows_per_rank = Int(output.shape()[0].value())
            if (
                Int(x.shape()[0].value()) != num_ranks * rows_per_rank
                or Int(output.shape()[1].value()) != num_ranks * width
            ):
                raise Error(
                    "distributed.dragonfly.sp.all_to_all: reverse maps [n*P, C]"
                    " to [P, n*C]"
                )
        qshmem_sp_all_to_all_rank[dtype](
            output.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[NoneType](),
            x.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType](),
            mode,
            rows_per_rank,
            total_rows,
            width,
            UInt32(rank_id),
            UInt32(num_ranks),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# Diagnostics
# ===-----------------------------------------------------------------------===#


comptime _SP_HDR_WORDS: Int = 7
"""Header words the diagnostics read back: the allgather, reduce-scatter and
all-to-all sequence counters and progress markers, and the status word."""


def qshmem_sp_read_header_word[
    num_devices: Int
](dev_ctxs: DeviceContextArray, word: Int, base: Int = 0) raises -> Array[
    UInt32, num_devices
]:
    """Reads one `sp_data` header word from every rank by host copy.

    `base` is the device id of the group's rank 0.

    `0xFFFFFFFF` for a rank whose readback fails, and for every rank when no
    set with EP/SP regions exists. The copy blocks with no timeout, so call it
    only after the kernels retired or against a device known to be healthy.

    Raises:
        If `word` is not one of the first `_SP_HDR_WORDS` header words.
    """
    if word < 0 or word >= _SP_HDR_WORDS:
        raise Error(
            "qshmem_sp_read_header_word: word ",
            word,
            " outside the ",
            _SP_HDR_WORDS,
            "-word header",
        )
    var out = Array[UInt32, num_devices](fill=UInt32(0xFFFFFFFF))
    if case .some(set) = _qshmem_ready_set(UInt32(num_devices), base):
        if not set[].has_ep:
            return out^
        var host = List[UInt32](length=_SP_HDR_WORDS, fill=0)
        for i in range(num_devices):
            try:
                qshmem_copy(
                    dev_ctxs[i],
                    set[].sp_data_bufs[i],
                    host.unsafe_ptr().unsafe_bitcast[UInt8](),
                    UInt64(_SP_HDR_WORDS * 4),
                    QAIC_COPY_FROM_DEVICE,
                )
                out[i] = host[word]
            except:
                pass
    return out^


def qshmem_sp_read_progress[
    num_devices: Int
](
    dev_ctxs: DeviceContextArray, reduce_scatter: Bool = False, base: Int = 0
) raises -> Array[UInt32, num_devices]:
    """Every rank's allgather progress marker, or reduce-scatter's with
    `reduce_scatter` (`_AR_PROGRESS_DONE` once a call retired), for locating
    where a hung rank stopped. `base` is the device id of the group's rank 0.
    See `qshmem_sp_read_header_word` for the failure values and the caveat."""
    return qshmem_sp_read_header_word[num_devices](
        dev_ctxs,
        _SP_HDR_RS_PROGRESS if reduce_scatter else _SP_HDR_PROGRESS,
        base,
    )
