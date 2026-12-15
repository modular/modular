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
"""The MoE segment with the FFN allreduce, residual add and next-layer norm.

`moe.minimax_m3_moe_segment_fall` ends at the FFN partial, and the graph
then runs `mo.composite.distributed.allreduce_add_rms_norm_quant_fp8` (a
qshmem allreduce dispatch plus a `residual_add_rms_norm_kernel` dispatch)
before the next layer's attention segment. This op absorbs that composite,
the way the attention segment already ends in its o_proj, allreduce,
residual and norm tail, and writes the composite's two outputs: the updated
residual stream and the normed hidden.

At one row (the decode band) the whole layer is one launch per rank:
`m31_moe_segment_tail1_kernel` runs the segment megakernel, then NSP0's
qshmem 1-stage allreduce in place on the partial, then the production
residual+norm kernel, with the norm in its own output. hidden, inter and
rows are comptime, so the launch needs no params carrier, and the one
launch serves only shards whose routed and shared widths agree. The qshmem
regions sit outside the JIT buffer map, so the launch goes through the
explicit JIT-args path.

Past one row the op runs the fall op's own path into the residual output,
then the composite's own steps per rank: the qshmem allreduce that
`allreduce_sum` would pick for that payload (1-stage up to its mesh cap,
the equal-chunk 2-stage chain past it), in place, then
`residual_add_rms_norm`. Same kernels, same chunking, same operands as the
composite, so the bits match. The fall op runs its MLP chain once per tile
of the rows its regions hold, so a step larger than the regions issues
more dispatches than the composite.
"""

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)


@always_inline
def _tensor_ptr[
    dtype: DType
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    """Returns the base pointer of a trait-bound tensor operand."""
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


from std.sys import size_of

from max.gpu.host import DeviceContext

from qaic_max.host.qshmem import qshmem_enabled
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBuf,
    QAicBufferDescriptor,
    qaic_get_jit_buffer,
    qaic_launch,
)

from qaic_std.target import npu_core_idx, npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS

from ._device import DRAGONFLY
from .m31_moe_segment import _m31seg_sync_hvx, m31_moe_segment_kernel
from .m31_moe_segment_fall import (
    _moeseg_dim,
    _moeseg_regions,
    _moeseg_run,
    _moeseg_widths,
)
from .minimax_m3_router import (
    NUM_EXPERTS,
    ROUTE_GEMV_MAX_ROWS,
    ROUTED_SCALING_FACTOR,
    TOP_K,
)
from .qshmem_allreduce import (
    HVX_THREAD_MASK,
    QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS,
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _AR2_DATA_BUF_BYTES,
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_require_pow2,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage_kernel,
    qshmem_allreduce_2stage_kernel,
)
from .rms_norm import residual_add_rms_norm, residual_add_rms_norm_kernel
from .utils import DRAGONFLY_NUM_CORES, global_barrier

comptime M31MOE_TAIL_DECODE_BAND: Int = 1
"""The rows the one-launch tail serves."""


def m31seg_idx_words[E: Int, TOP_K: Int]() -> Int:
    """The folded index region's u32 words: the counting sort's five outputs
    at comptime offsets, sized for the router GEMV's whole decode band so the
    layout never depends on the row count."""
    return 2 * (ROUTE_GEMV_MAX_ROWS * TOP_K) + 2 * E + 3


@inline(.never)
def m31_moe_segment_tail1_kernel[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    scaling: Float32,
    hidden: Int,
    inter: Int,
    epsilon: Float32,
    weight_offset: Scalar[.float16],
](
    res_out: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_out: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_w: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float32, MutUnsafeAnyOrigin],
    s_gate_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    s_up_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    s_down_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    e_gate_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    e_up_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    e_down_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    picks: Pointer[Int32, MutUnsafeAnyOrigin],
    groups: Pointer[Int32, MutUnsafeAnyOrigin],
    weights: Pointer[Float16, MutUnsafeAnyOrigin],
    logits: Pointer[Float32, MutUnsafeAnyOrigin],
    idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    permuted: Pointer[Float16, MutUnsafeAnyOrigin],
    s_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    s_up: Pointer[Float16, MutUnsafeAnyOrigin],
    s_act: Pointer[Float16, MutUnsafeAnyOrigin],
    s_out: Pointer[Float16, MutUnsafeAnyOrigin],
    r_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    r_up: Pointer[Float16, MutUnsafeAnyOrigin],
    r_act: Pointer[Float16, MutUnsafeAnyOrigin],
    r_down: Pointer[Float16, MutUnsafeAnyOrigin],
    restored: Pointer[Float16, MutUnsafeAnyOrigin],
    ri: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    qsh_data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    qsh_tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    qsh_signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """One decode row's MoE segment plus the composite it replaces.

    Args:
        res_out: `[1, hidden]`: the segment's FFN partial, reduced in place
            across the ranks, then the updated residual stream
            (`outputs_residual`).
        norm_out: `[1, hidden]`, the next layer's normed hidden (`outputs`).
        A: `[rows, hidden]` fp16, the post-attention-norm hidden state.
        gate_w: `[E, hidden]` fp16 router gate.
        bias: `[E]` f32 score correction bias.
        s_gate_w: The shared expert's gate packed MXFP6 grid (`ceildiv(N, 32)`
            tiles x `ceildiv(K, 128)` chunks x 3200 B).
        s_up_w: The shared expert's up packed MXFP6 grid, laid out as
            `s_gate_w`.
        s_down_w: The shared expert's down packed MXFP6 grid, laid out as
            `s_gate_w`.
        e_gate_w: The routed experts' gate packed MXFP4 grids
            `[E, tiles, chunks * 2176]`, every expert stacked.
        e_up_w: The routed experts' up packed MXFP4 grids, laid out as
            `e_gate_w`.
        e_down_w: The routed experts' down packed MXFP4 grids, laid out as
            `e_gate_w`.
        picks: The routing prefix's selected experts.
        groups: The routing prefix's selected expert groups.
        weights: The routing prefix's expert weights.
        logits: `[rows, E]` f32 router scratch.
        idx: The counting sort's five outputs in one u32 region
            (`m31seg_idx_words`): token_expert_order, restore_token_order,
            expert_start_indices, expert_ids (as Int32), expert_usage_stats.
        permuted: `[rows * TOP_K, hidden]` fp16, the hidden rows in expert
            order.
        s_gate: The shared expert's `[rows, inter]` gate intermediate.
        s_up: The shared expert's `[rows, inter]` up intermediate.
        s_act: The shared expert's `[rows, inter]` activation.
        s_out: The shared expert's `[rows, hidden]` down output.
        r_gate: The routed experts' `[rows * TOP_K, inter]` gate intermediate.
        r_up: The routed experts' `[rows * TOP_K, inter]` up intermediate.
        r_act: The routed experts' `[rows * TOP_K, inter]` activation.
        r_down: The routed experts' `[rows * TOP_K, hidden]` down output.
        restored: `[rows * TOP_K, hidden]`, the routed outputs back in token
            order.
        ri: The residual input.
        gamma: The next layer's norm weight.
        qsh_data: This rank's qshmem symmetric data region.
        qsh_tcm: This rank's qshmem VTCM scratch.
        qsh_signals: This rank's qshmem signal words.
    """
    comptime rows = M31MOE_TAIL_DECODE_BAND
    comptime n_max = ROUTE_GEMV_MAX_ROWS * TOP_K
    comptime off_rto = n_max
    comptime off_esi = 2 * n_max
    comptime off_eid = 2 * n_max + E + 1
    comptime off_stat = 2 * n_max + 2 * E + 1

    m31_moe_segment_kernel[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        scaling=scaling,
    ](
        res_out,
        A,
        gate_w,
        bias,
        s_gate_w,
        s_up_w,
        s_down_w,
        e_gate_w,
        e_up_w,
        e_down_w,
        picks,
        groups,
        weights,
        logits,
        idx,
        idx.unsafe_offset(off_rto),
        idx.unsafe_offset(off_esi),
        idx.unsafe_offset(off_eid).unsafe_bitcast[Int32](),
        idx.unsafe_offset(off_stat),
        permuted,
        s_gate,
        s_up,
        s_act,
        s_out,
        r_gate,
        r_up,
        r_act,
        r_down,
        restored,
        hidden,
        inter,
        rows,
    )

    # The segment's add phase ends without a barrier, so the collective
    # first meets every core at one; the qshmem device APIs are NSP0-only.
    global_barrier[num_cores]()
    _m31seg_sync_hvx()
    if (
        Int(npu_core_idx()) == 0
        and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
    ):
        qshmem_allreduce_1stage_kernel[.float16](
            res_out.as_unsafe_any_origin(),
            res_out.as_unsafe_any_origin(),
            qsh_data,
            qsh_tcm,
            qsh_signals,
        )
    global_barrier[num_cores]()
    _m31seg_sync_hvx()
    residual_add_rms_norm_kernel[dtype=.float16, num_cores=num_cores](
        norm_out,
        res_out,
        res_out,
        ri,
        gamma,
        rows,
        hidden,
        epsilon,
        weight_offset,
    )


comptime _T1_NARGS = 31
comptime _T1_NOPS = 28


def m31_moe_segment_tail1_rank[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    scaling: Float32,
    hidden: Int,
    inter: Int,
    epsilon: Float32,
](
    ctx: DeviceContext,
    op_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], _T1_NOPS],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """Enqueues one rank's tail1 launch through the explicit JIT-args path.

    `op_ptrs` are the kernel's 28 op buffers in signature order. Each maps
    at its buffer's full lookup extent, the three qshmem regions follow
    them, and the scalar array is all zero entries:
    every runtime number is comptime here.
    """
    _ar_require_pow2["m31_moe_segment_tail1_rank"](Int(n_ranks))
    comptime fn_ = m31_moe_segment_tail1_kernel[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        scaling=scaling,
        hidden=hidden,
        inter=inter,
        epsilon=epsilon,
        weight_offset=Scalar[.float16](0.0),
    ]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(M31MOE_TAIL_DECODE_BAND * hidden * size_of[Float16]()),
        already_drained=False,
        site="m31_moe_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )

    comptime _JB = Tuple[QAicBuf, UInt64, UInt64]
    var jbs = List[_JB](capacity=_T1_NOPS)
    for i in range(_T1_NOPS):
        jbs.append(qaic_get_jit_buffer(ctx, op_ptrs[i]))

    comptime assert _T1_NOPS + 3 == _T1_NARGS, "slot layout mismatch"
    var one = List(
        length=_T1_NARGS,
        fill=_ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for i in range(_T1_NOPS):
        var jb = jbs[i]
        one[i] = _ar_desc(
            jb[0], jb[1], jb[2] - jb[1], QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
    one[_T1_NOPS] = _ar_desc(
        data_buf,
        UInt64(0),
        _AR_DATA_BUF_BYTES,
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    one[_T1_NOPS + 1] = _ar_desc(
        tcm_buf,
        UInt64(0),
        _AR_TCM_BUF_BYTES,
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    var descs = List(
        length=_T1_NARGS * num_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % _T1_NARGS
        ],
    )
    qaic_launch[fn_](
        ctx,
        descs.unsafe_ptr(),
        _T1_NARGS,
        num_cores,
        UInt32(NPU_ALL_THREADS),
    )


def _moetail_allreduce_rank(
    ctx: DeviceContext,
    ptr: MutPointer[NoneType, MutAnyOrigin],
    count: Int,
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One rank's share of `allreduce_sum`'s qshmem route, in place on `ptr`.

    The same choice `allreduce_sum` makes for `count` fp16 elements (the
    1-stage mesh up to its 8-rank-halved cap, the 2-stage chain past it,
    chunked evenly the way `qshmem_allreduce_2stage` chunks), the same
    kernels and header bookkeeping, enqueued for this rank alone:
    every rank's op makes the same call, so the collective stays in step.
    """
    comptime elem_bytes = size_of[Float16]()
    _ar_require_pow2["m31 moe tail allreduce"](Int(n_ranks))
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var buf, off, _ = qaic_get_jit_buffer(ctx, ptr)
    var signal_buf = set[].signal_bufs[index]

    var mesh_max = QSHMEM_ALLREDUCE_MAX_ELEMS // (2 if n_ranks >= 8 else 1)
    if count <= mesh_max:
        var data_buf = set[].data_bufs[index]
        _ar_sync_header_nbytes(
            ctx,
            data_buf,
            Pointer(to=set[].header_nbytes[index]),
            UInt32(count * elem_bytes),
            already_drained=False,
            site="m31_moe_size",
            rank=index,
            drains=Pointer(to=set[].drains[index]),
        )
        var payload = UInt64(count * elem_bytes)
        var descs: List[QAicBufferDescriptor] = [
            _ar_desc(buf, off, payload, QAIC_DEV_BUF_RESIDENT_CMD_BUF),
            _ar_desc(buf, off, payload, QAIC_DEV_BUF_RESIDENT_CMD_BUF),
            _ar_desc(
                data_buf,
                UInt64(0),
                _AR_DATA_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                set[].tcm_bufs[index],
                UInt64(0),
                _AR_TCM_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
            _ar_desc(
                signal_buf,
                UInt64(0),
                UInt64(4096),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        ]
        qaic_launch[qshmem_allreduce_1stage_kernel[.float16]](
            ctx, descs.unsafe_ptr(), 5, 1, HVX_THREAD_MASK
        )
        return

    var chunk_elems = count
    if count > QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS:
        var min_chunks = (
            count + QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS - 1
        ) // QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS
        chunk_elems = QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS
        for n in range(min_chunks, 2 * min_chunks + 1):
            if count % n == 0:
                chunk_elems = count // n
                break
    var data2_buf = set[].data2_bufs[index]
    comptime n_cores = DRAGONFLY_NUM_CORES
    var descs = List(
        length=4 * n_cores,
        fill=_ar_desc(
            signal_buf,
            UInt64(0),
            UInt64(4096),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
    )
    var done = 0
    while done < count:
        var this_count = min(count - done, chunk_elems)
        _ar_sync_header_nbytes(
            ctx,
            data2_buf,
            Pointer(to=set[].header2_nbytes[index]),
            UInt32(this_count * elem_bytes),
            already_drained=False,
            site="m31_moe2_size",
            rank=index,
            drains=Pointer(to=set[].drains[index]),
        )
        var c_off = off + UInt64(done * elem_bytes)
        var payload = UInt64(this_count * elem_bytes)
        for c in range(n_cores):
            descs[c * 4] = _ar_desc(
                buf, c_off, payload, QAIC_DEV_BUF_RESIDENT_CMD_BUF
            )
            descs[c * 4 + 1] = _ar_desc(
                buf, c_off, payload, QAIC_DEV_BUF_RESIDENT_CMD_BUF
            )
            descs[c * 4 + 2] = _ar_desc(
                data2_buf,
                UInt64(0),
                _AR2_DATA_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
        qaic_launch[qshmem_allreduce_2stage_kernel[.float16]](
            ctx, descs.unsafe_ptr(), 4, n_cores, HVX_THREAD_MASK
        )
        done += this_count


@always_inline
def _vp[T: AnyType](p: Pointer[T, _]) -> MutPointer[NoneType, MutAnyOrigin]:
    return (
        p.unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .as_unsafe_any_origin()
    )


@extensibility.register("moe.minimax_m3_moe_segment_tail", DRAGONFLY)
struct MinimaxM3MoeSegmentTail:
    """The MoE segment, the FFN allreduce, the residual add and the next
    layer's RMSNorm as one op; see the module docstring.

    The operands are `moe.minimax_m3_moe_segment_fall`'s, plus a 21st region
    (`idx`, the folded counting-sort outputs the one-launch path reads), the
    residual input and the next layer's norm weight. The two outputs are the
    composite's: the updated residual stream and the normed hidden.
    """

    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
        hidden: Int,
        inter: Int,
        num_experts: Int = NUM_EXPERTS,
        top_k: Int = TOP_K,
        routed_scaling_factor: Float32 = ROUTED_SCALING_FACTOR,
        num_cores: Int = DRAGONFLY_NUM_CORES,
        epsilon: Float32 = 1e-6,
    ](
        res_out: Some[Output & Tensor],
        norm_out: Some[Output & Tensor],
        a: Some[Input & Tensor],
        gate_w: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        s_gate_w: Some[Input & Tensor],
        s_up_w: Some[Input & Tensor],
        s_down_w: Some[Input & Tensor],
        e_gate_w: Some[Input & Tensor],
        e_up_w: Some[Input & Tensor],
        e_down_w: Some[Input & Tensor],
        picks_t: Some[MutableInput & Tensor],
        groups_t: Some[MutableInput & Tensor],
        weights_t: Some[MutableInput & Tensor],
        logits_t: Some[MutableInput & Tensor],
        logits_h_t: Some[MutableInput & Tensor],
        permuted_t: Some[MutableInput & Tensor],
        teo_t: Some[MutableInput & Tensor],
        rto_t: Some[MutableInput & Tensor],
        esi_t: Some[MutableInput & Tensor],
        ids_t: Some[MutableInput & Tensor],
        stats_t: Some[MutableInput & Tensor],
        s_gate_t: Some[MutableInput & Tensor],
        s_up_t: Some[MutableInput & Tensor],
        s_act_t: Some[MutableInput & Tensor],
        s_out_t: Some[MutableInput & Tensor],
        r_gate_t: Some[MutableInput & Tensor],
        r_up_t: Some[MutableInput & Tensor],
        r_act_t: Some[MutableInput & Tensor],
        r_down_t: Some[MutableInput & Tensor],
        restored_t: Some[MutableInput & Tensor],
        idx_t: Some[MutableInput & Tensor],
        ri: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Runs the segment and the composite's steps; see the module
        docstring for the row dispatch.

        Raises:
            Error: Without qshmem (the QCCL fallback is the flag-off graph),
                on a shape disagreement, or on an undersized working or idx
                region.
        """
        comptime assert conforms_to(type_of(res_out), TileTensorable)
        comptime assert conforms_to(type_of(norm_out), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(gate_w), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert conforms_to(type_of(s_gate_w), TileTensorable)
        comptime assert conforms_to(type_of(s_up_w), TileTensorable)
        comptime assert conforms_to(type_of(s_down_w), TileTensorable)
        comptime assert conforms_to(type_of(e_gate_w), TileTensorable)
        comptime assert conforms_to(type_of(e_up_w), TileTensorable)
        comptime assert conforms_to(type_of(e_down_w), TileTensorable)
        comptime assert conforms_to(type_of(picks_t), TileTensorable)
        comptime assert conforms_to(type_of(groups_t), TileTensorable)
        comptime assert conforms_to(type_of(weights_t), TileTensorable)
        comptime assert conforms_to(type_of(logits_t), TileTensorable)
        comptime assert conforms_to(type_of(logits_h_t), TileTensorable)
        comptime assert conforms_to(type_of(permuted_t), TileTensorable)
        comptime assert conforms_to(type_of(teo_t), TileTensorable)
        comptime assert conforms_to(type_of(rto_t), TileTensorable)
        comptime assert conforms_to(type_of(esi_t), TileTensorable)
        comptime assert conforms_to(type_of(ids_t), TileTensorable)
        comptime assert conforms_to(type_of(stats_t), TileTensorable)
        comptime assert conforms_to(type_of(s_gate_t), TileTensorable)
        comptime assert conforms_to(type_of(s_up_t), TileTensorable)
        comptime assert conforms_to(type_of(s_act_t), TileTensorable)
        comptime assert conforms_to(type_of(s_out_t), TileTensorable)
        comptime assert conforms_to(type_of(r_gate_t), TileTensorable)
        comptime assert conforms_to(type_of(r_up_t), TileTensorable)
        comptime assert conforms_to(type_of(r_act_t), TileTensorable)
        comptime assert conforms_to(type_of(r_down_t), TileTensorable)
        comptime assert conforms_to(type_of(restored_t), TileTensorable)
        comptime assert conforms_to(type_of(idx_t), TileTensorable)
        comptime assert conforms_to(type_of(ri), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(res_out).dtype == DType.float16
        comptime assert type_of(res_out).rank == 2
        comptime assert type_of(norm_out).dtype == DType.float16
        comptime assert type_of(norm_out).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(gate_w).dtype == DType.float16
        comptime assert type_of(gate_w).rank == 2
        comptime assert type_of(bias).dtype == DType.float32
        comptime assert type_of(bias).rank == 1
        comptime assert type_of(s_gate_w).dtype == DType.uint16
        comptime assert type_of(s_gate_w).rank == 2
        comptime assert type_of(s_up_w).dtype == DType.uint16
        comptime assert type_of(s_up_w).rank == 2
        comptime assert type_of(s_down_w).dtype == DType.uint16
        comptime assert type_of(s_down_w).rank == 2
        comptime assert type_of(e_gate_w).dtype == DType.uint8
        comptime assert type_of(e_gate_w).rank == 3
        comptime assert type_of(e_up_w).dtype == DType.uint8
        comptime assert type_of(e_up_w).rank == 3
        comptime assert type_of(e_down_w).dtype == DType.uint8
        comptime assert type_of(e_down_w).rank == 3
        comptime assert type_of(picks_t).dtype == DType.int32
        comptime assert type_of(picks_t).rank == 1
        comptime assert type_of(groups_t).dtype == DType.int32
        comptime assert type_of(groups_t).rank == 1
        comptime assert type_of(weights_t).dtype == DType.float16
        comptime assert type_of(weights_t).rank == 1
        comptime assert type_of(logits_t).dtype == DType.float32
        comptime assert type_of(logits_t).rank == 1
        comptime assert type_of(logits_h_t).dtype == DType.float16
        comptime assert type_of(logits_h_t).rank == 1
        comptime assert type_of(permuted_t).dtype == DType.float16
        comptime assert type_of(permuted_t).rank == 1
        comptime assert type_of(teo_t).dtype == DType.uint32
        comptime assert type_of(teo_t).rank == 1
        comptime assert type_of(rto_t).dtype == DType.uint32
        comptime assert type_of(rto_t).rank == 1
        comptime assert type_of(esi_t).dtype == DType.uint32
        comptime assert type_of(esi_t).rank == 1
        comptime assert type_of(ids_t).dtype == DType.int32
        comptime assert type_of(ids_t).rank == 1
        comptime assert type_of(stats_t).dtype == DType.uint32
        comptime assert type_of(stats_t).rank == 1
        comptime assert type_of(s_gate_t).dtype == DType.float16
        comptime assert type_of(s_gate_t).rank == 1
        comptime assert type_of(s_up_t).dtype == DType.float16
        comptime assert type_of(s_up_t).rank == 1
        comptime assert type_of(s_act_t).dtype == DType.float16
        comptime assert type_of(s_act_t).rank == 1
        comptime assert type_of(s_out_t).dtype == DType.float16
        comptime assert type_of(s_out_t).rank == 1
        comptime assert type_of(r_gate_t).dtype == DType.float16
        comptime assert type_of(r_gate_t).rank == 1
        comptime assert type_of(r_up_t).dtype == DType.float16
        comptime assert type_of(r_up_t).rank == 1
        comptime assert type_of(r_act_t).dtype == DType.float16
        comptime assert type_of(r_act_t).rank == 1
        comptime assert type_of(r_down_t).dtype == DType.float16
        comptime assert type_of(r_down_t).rank == 1
        comptime assert type_of(restored_t).dtype == DType.float16
        comptime assert type_of(restored_t).rank == 1
        comptime assert type_of(idx_t).dtype == DType.uint32
        comptime assert type_of(idx_t).rank == 1
        comptime assert type_of(ri).dtype == DType.float16
        comptime assert type_of(ri).rank == 2
        comptime assert type_of(gamma).dtype == DType.float16
        comptime assert type_of(gamma).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "minimax_m3_moe_segment_tail: unsupported target ",
                ctx.target.device_kind_label(),
            )
        if not qshmem_enabled(ctx):
            raise Error(
                "minimax_m3_moe_segment_tail needs qshmem, which every M3.1"
                " collective runs on"
            )
        var rows = Int(a.shape()[0].value())
        if rows < 1:
            raise Error("minimax_m3_moe_segment_tail: rows must be positive")
        _moeseg_dim[1](a, hidden, "a's width")
        _moeseg_dim[0](res_out, rows, "res_out's rows")
        _moeseg_dim[1](res_out, hidden, "res_out's width")
        _moeseg_dim[0](norm_out, rows, "norm_out's rows")
        _moeseg_dim[1](norm_out, hidden, "norm_out's width")
        _moeseg_dim[0](ri, rows, "ri's rows")
        _moeseg_dim[1](ri, hidden, "ri's width")
        _moeseg_dim[0](gamma, hidden, "gamma's width")
        var s_inter, r_inter = _moeseg_widths(
            a,
            gate_w,
            bias,
            s_gate_w,
            s_up_w,
            s_down_w,
            e_gate_w,
            e_up_w,
            e_down_w,
            num_experts,
        )
        if s_inter != inter:
            raise Error("minimax_m3_moe_segment_tail: inter must be ", inter)
        var tile_rows = _moeseg_regions(
            [
                Int(picks_t.shape()[0].value()),
                Int(groups_t.shape()[0].value()),
                Int(weights_t.shape()[0].value()),
                Int(logits_t.shape()[0].value()),
                Int(logits_h_t.shape()[0].value()),
                Int(permuted_t.shape()[0].value()),
                Int(teo_t.shape()[0].value()),
                Int(rto_t.shape()[0].value()),
                Int(esi_t.shape()[0].value()),
                Int(ids_t.shape()[0].value()),
                Int(stats_t.shape()[0].value()),
                Int(s_gate_t.shape()[0].value()),
                Int(s_up_t.shape()[0].value()),
                Int(s_act_t.shape()[0].value()),
                Int(s_out_t.shape()[0].value()),
                Int(r_gate_t.shape()[0].value()),
                Int(r_up_t.shape()[0].value()),
                Int(r_act_t.shape()[0].value()),
                Int(r_down_t.shape()[0].value()),
                Int(restored_t.shape()[0].value()),
            ],
            rows,
            hidden,
            s_inter,
            r_inter,
            num_experts,
            top_k,
        )

        # The one launch is compiled at one comptime `inter` for both
        # expert stacks.
        if rows == M31MOE_TAIL_DECODE_BAND and r_inter == inter:
            comptime words = m31seg_idx_words[num_experts, top_k]()
            if Int(idx_t.shape()[0].value()) < words:
                raise Error(
                    "minimax_m3_moe_segment_tail: the idx region needs ",
                    words,
                    " words",
                )
            var ops: Array[MutPointer[NoneType, MutAnyOrigin], _T1_NOPS] = [
                _vp(_tensor_ptr[DType.float16](res_out)),
                _vp(_tensor_ptr[DType.float16](norm_out)),
                _vp(_tensor_ptr[DType.float16](a)),
                _vp(_tensor_ptr[DType.float16](gate_w)),
                _vp(_tensor_ptr[DType.float32](bias)),
                _vp(_tensor_ptr[DType.uint16](s_gate_w)),
                _vp(_tensor_ptr[DType.uint16](s_up_w)),
                _vp(_tensor_ptr[DType.uint16](s_down_w)),
                _vp(_tensor_ptr[DType.uint8](e_gate_w)),
                _vp(_tensor_ptr[DType.uint8](e_up_w)),
                _vp(_tensor_ptr[DType.uint8](e_down_w)),
                _vp(_tensor_ptr[DType.int32](picks_t)),
                _vp(_tensor_ptr[DType.int32](groups_t)),
                _vp(_tensor_ptr[DType.float16](weights_t)),
                _vp(_tensor_ptr[DType.float32](logits_t)),
                _vp(_tensor_ptr[DType.uint32](idx_t)),
                _vp(_tensor_ptr[DType.float16](permuted_t)),
                _vp(_tensor_ptr[DType.float16](s_gate_t)),
                _vp(_tensor_ptr[DType.float16](s_up_t)),
                _vp(_tensor_ptr[DType.float16](s_act_t)),
                _vp(_tensor_ptr[DType.float16](s_out_t)),
                _vp(_tensor_ptr[DType.float16](r_gate_t)),
                _vp(_tensor_ptr[DType.float16](r_up_t)),
                _vp(_tensor_ptr[DType.float16](r_act_t)),
                _vp(_tensor_ptr[DType.float16](r_down_t)),
                _vp(_tensor_ptr[DType.float16](restored_t)),
                _vp(_tensor_ptr[DType.float16](ri)),
                _vp(_tensor_ptr[DType.float16](gamma)),
            ]
            m31_moe_segment_tail1_rank[
                num_cores=num_cores,
                E=num_experts,
                TOP_K=top_k,
                scaling=routed_scaling_factor,
                hidden=hidden,
                inter=inter,
                epsilon=epsilon,
            ](ctx, ops, UInt32(rank_id), UInt32(num_ranks))
            return

        var res_p = _tensor_ptr[DType.float16](res_out).as_unsafe_any_origin()
        _moeseg_run[
            num_experts,
            top_k,
            routed_scaling_factor,
            num_cores,
        ](
            res_p,
            a,
            gate_w,
            bias,
            s_gate_w,
            s_up_w,
            s_down_w,
            e_gate_w,
            e_up_w,
            e_down_w,
            _tensor_ptr[DType.int32](picks_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.int32](groups_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](weights_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float32](logits_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](logits_h_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](permuted_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.uint32](teo_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.uint32](rto_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.uint32](esi_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.int32](ids_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.uint32](stats_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](s_gate_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](s_up_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](s_act_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](s_out_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](r_gate_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](r_up_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](r_act_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](r_down_t).as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](restored_t).as_unsafe_any_origin(),
            s_inter,
            r_inter,
            tile_rows,
            ctx,
        )
        _moetail_allreduce_rank(
            ctx, _vp(res_p), rows * hidden, UInt32(rank_id), UInt32(num_ranks)
        )
        residual_add_rms_norm[num_cores=num_cores](
            _tensor_ptr[DType.float16](norm_out).as_unsafe_any_origin(),
            res_p,
            res_p,
            _tensor_ptr[DType.float16](ri)
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            _tensor_ptr[DType.float16](gamma)
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            rows,
            hidden,
            epsilon,
            Scalar[.float16](0.0),
            ctx,
        )
