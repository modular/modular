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
"""The graph's 2-stage qshmem allreduce, enqueued from a custom op's launcher
(T6 stage 2). `qwen4_exp.gdn_layer` runs its prefill as three compute kernels
and enqueues this collective after the first two, on the same stream."""

from max.gpu.host import DeviceContext
from std.math import align_up, ceildiv
from std.sys.info import size_of
from std.utils import StaticTuple

from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    qaic_get_jit_buffer,
    qaic_launch,
)

from qaic_max.target import NPU_ALL_THREADS

from ..qshmem_allreduce import (
    HVX_LANES,
    HVX_THREAD_MASK,
    QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS,
    _AR2_DATA_BUF_BYTES,
    _QSHMEM_AR_MAX_RANKS,
    _AR_NUM_COMPUTE_THREADS,
    _ar_desc,
    _ar_require_pow2,
    _ar2_data_buf_bytes_for,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    _qshmem_ar2_big_for_rank,
    qshmem_allreduce_2stage_kernel,
    qshmem_allreduce_put_body,
)
from ..utils import DRAGONFLY_NUM_CORES
from .moe_prefill import PREFILL_ROWS


comptime QWEN4_AR2_HIDDEN: Int = 2560
"""Hidden size (fp16 elements per token row) the prefill allreduce slot is
sized for: Qwen3.8-Flash-Next's. A model or call with a larger payload only
chains in more launches; nothing else depends on it."""

comptime QWEN4_AR2_ROWS: Int = 5 * PREFILL_ROWS
"""Token rows one prefill allreduce launch covers: the 4096-class payload plus
one `PREFILL_ROWS` granule, so a 4096-4100 token call is a single launch (the
arena row classes are powers of two of `PREFILL_ROWS`)."""

comptime QWEN4_AR2_SLOT_ELEMS: Int = QWEN4_AR2_ROWS * QWEN4_AR2_HIDDEN
"""Elements of the qwen4_exp prefill allreduce raw slot (25 MiB of fp16). The
Qwen-owned DATA buffer is `_ar2_data_buf_bytes_for` of it per rank, in device
DDR."""

comptime QWEN4_AR2_SIGNAL_OFFSET: Int = 16 * _QSHMEM_AR_MAX_RANKS
"""Signal-word shift of the Qwen-owned 2-stage kernel: past every range the
shared set uses (1-stage, 2-stage, allgather, EP/SP end at word 16 x ranks), so
its header counter and the shared 2-stage one never meet on a signal."""


def qwen4_exp_ar_slot_elems() -> Int:
    """The largest chunk, in elements, of a prefill allreduce: the slot of the
    Qwen-owned buffer, `QWEN4_AR2_SLOT_ELEMS`."""
    return QWEN4_AR2_SLOT_ELEMS


def qwen4_exp_ar_balanced() -> Bool:
    """Whether a chain takes equal chunks of the fewest launches (see
    `qwen4_exp_ar_plan`)."""
    return True


def qwen4_exp_ar_plan(
    count: Int,
    slot_elems: Int,
    capacity: Int,
    num_ranks: Int,
    balance: Bool,
    mut total: Int,
) -> Int:
    """Chunk size (elements) of a `count`-element payload past the slot
    (`slot_elems`: the shared set's cap or the Qwen-owned buffer's), and in
    `total` the elements the chain reduces (`total >= count`)."""
    var min_chunks = ceildiv(count, slot_elems)
    if capacity > 0 and balance:
        var unit = HVX_LANES * num_ranks
        var even = align_up(ceildiv(count, min_chunks), unit)
        if even <= slot_elems and even * min_chunks <= capacity:
            total = even * min_chunks
            return even
    total = count
    for n in range(min_chunks, 2 * min_chunks + 1):
        if count % n == 0:
            return count // n
    return slot_elems


def qwen4_exp_allreduce_2stage[
    dtype: DType
](
    ctx: DeviceContext,
    rank_id: UInt32,
    num_ranks: UInt32,
    in_ptr: Pointer[NoneType, MutUnsafeAnyOrigin],
    out_ptr: Pointer[NoneType, MutUnsafeAnyOrigin],
    count: Int,
    slot_elems: Int = QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS,
    capacity: Int = 0,
    balance: Bool = False,
) raises:
    """This rank's half of `qshmem_allreduce_2stage`: the exact per-rank enqueue
    (`qshmem_allreduce.mojo`'s `launch[index]()` closure)."""
    comptime elem_bytes = size_of[dtype]()
    comptime assert elem_bytes == 2, "qshmem allreduce: fp16/bf16 only"
    _ar_require_pow2["qwen4_exp.ar_2stage"](Int(num_ranks))

    if count > slot_elems:
        var total = count
        var chunk_elems = qwen4_exp_ar_plan(
            count, slot_elems, capacity, Int(num_ranks), balance, total
        )
        var done = 0
        while done < total:
            var this_count = total - done
            if this_count > chunk_elems:
                this_count = chunk_elems
            var byte_off = done * elem_bytes
            qwen4_exp_allreduce_2stage[dtype](
                ctx,
                rank_id,
                num_ranks,
                in_ptr.unsafe_bitcast[UInt8]()
                .unsafe_offset(byte_off)
                .unsafe_bitcast[NoneType](),
                out_ptr.unsafe_bitcast[UInt8]()
                .unsafe_offset(byte_off)
                .unsafe_bitcast[NoneType](),
                this_count,
                slot_elems,
                # The chunk is at most `chunk_elems`, which never exceeds the
                # slot, so the call takes the single-enqueue path below and
                # neither value is read.
                0,
                False,
            )
            done += this_count
        return

    var set = _qshmem_allreduce_state_for_rank(ctx, rank_id, num_ranks)
    var signal_buf = set[].signal_bufs[Int(rank_id)]
    var use_big = slot_elems > QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS
    comptime big_slot_bytes = UInt64(QWEN4_AR2_SLOT_ELEMS * elem_bytes)
    if use_big:
        _qshmem_ar2_big_for_rank[
            dtype, big_slot_bytes, QWEN4_AR2_SIGNAL_OFFSET
        ](ctx, set, rank_id, num_ranks)
    var data_buf = (
        set[]
        .big_data_bufs[Int(rank_id)] if use_big else set[]
        .data2_bufs[Int(rank_id)]
    )
    var data_bytes = _ar2_data_buf_bytes_for(
        big_slot_bytes
    ) if use_big else _AR2_DATA_BUF_BYTES

    var in_buf, in_off, _ = qaic_get_jit_buffer(ctx, in_ptr)
    var out_buf, out_off, _ = qaic_get_jit_buffer(ctx, out_ptr)

    var nbytes = UInt32(count * elem_bytes)
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(
            to=set[].big_header_nbytes[Int(rank_id)]
        ) if use_big else Pointer(to=set[].header2_nbytes[Int(rank_id)]),
        nbytes,
        already_drained=False,
        site="ar2stage_size",
        rank=Int(rank_id),
        drains=Pointer(to=set[].drains[Int(rank_id)]),
    )

    var payload_bytes = UInt64(count * elem_bytes)
    comptime n_cores = DRAGONFLY_NUM_CORES
    var one: List[QAicBufferDescriptor] = [
        _ar_desc(in_buf, in_off, payload_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF),
        _ar_desc(
            out_buf, out_off, payload_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
        _ar_desc(
            data_buf, UInt64(0), data_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
        _ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    ]
    var descs = List(
        length=4 * n_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[i % 4],
    )
    if use_big:
        qaic_launch[
            qshmem_allreduce_2stage_kernel[
                dtype, big_slot_bytes, QWEN4_AR2_SIGNAL_OFFSET
            ]
        ](ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK)
    else:
        qaic_launch[qshmem_allreduce_2stage_kernel[dtype]](
            ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK
        )
