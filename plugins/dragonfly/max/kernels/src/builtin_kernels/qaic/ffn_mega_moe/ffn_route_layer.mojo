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
"""`moe.gemma4_moe_route_ffn`: from the attention allreduce to the
feed-forward allreduce in one launch.

The routing kernel (`gemma4_moe_route.mojo`) and the fused feed-forward
kernel (`ffn_layer_gemv.mojo`) each end at a cross-core barrier and start
from DDR, so their phases chain in one kernel with a barrier between: the
norms, the router GEMV, the softmax / top-k, the counting sort, the
expert-order gather, then the gate|up tiles and the down tiles with the
combine. Every phase is the stand-alone kernel's own function, so the
outputs are those kernels' outputs to the bit. Past either kernel's decode
bound the two stand-alone dispatches run back to back instead.
"""

from max.gpu.host import DeviceContext, Dim

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from qaic_max.host.qaic import (
    qaic_launch,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    QAicJitScalarArg,
)

from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    NPU_ALL_THREADS,
)
from std.sys import size_of
from std.utils import StaticTuple

from .._device import DRAGONFLY
from ..fused_attn_mxfp6 import _tensor_desc
from ..fused_gemv_allreduce import (
    _allreduce_1stage_rank,
    _allreduce_2stage_rank,
)
from ..qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_require_pow2,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage_body,
)

from ..gemma4_moe_route import (
    ROUTE_GEMV_MAX_ROWS,
    _VEC_W,
    _route_phase_gather,
    _route_phase_front_one_row,
    _route_phase_gemv,
    _route_phase_indices,
    _route_phase_norms,
    _route_phase_topk,
    gemma4_moe_route_dispatch,
)
from ..mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)
from ..utils import global_barrier
from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from .ffn_layer_gemv import (
    _layer_phase1,
    _layer_phase1_routed,
    _layer_phase2,
    _layer_phase2_spans,
    ffn_layer_gemv_applies,
    ffn_layer_gemv_dispatch,
)
from .ffn_mega import FFN_NUM_CORES
from qaic_max.dma import DMAPointer, DMAPointerSource
from qaic_max.qshim import INVALID_UDMA_HANDLE
from std.math import ceildiv

comptime _TILE_ROWS: Int = 32
comptime _MXFP6_CHUNK_K: Int = MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE


comptime GEMMA4_SHARED_GEMV_MAX_ROWS: Int = 16
"""The most rows, decode or prefill, the Gemma 4 shared MLP runs as one GEMV
launch. Above it the HMX matmul's flat cost beats the GEMV's per-row cost,
even with the two extra launches."""


@inline(.always)
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


def check_route_ffn_modes[
    one_row: Bool,
    split_combine: Bool,
    early_p1: Bool,
    early_p2: Bool,
    route_only: Bool,
]():
    """Fails compilation for a `gemma4_moe_route_ffn_body` mode combination
    it can't run.

    Parameters:
        one_row: Whether the caller only ever passes one row.
        split_combine: Whether the caller combines the routed rows.
        early_p1: Whether phase 1's first window is issued early.
        early_p2: Whether phase 2's transfers are issued early.
        route_only: Whether the body stops after the gather.
    """
    comptime assert one_row or not early_p1, "the early round is one-row only"
    comptime assert not (route_only and one_row), "route_only is multi-row"
    comptime assert (
        one_row and split_combine
    ) or not early_p2, "the early phase 2 is one-row and split only"


@inline(.never)
def gemma4_moe_route_ffn_body[
    S: DMAPointerSource,
    //,
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    split_combine: Bool = False,
    one_row: Bool = False,
    early_p1: Bool = False,
    early_p2: Bool = False,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    route_only: Bool = False,
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: DMAPointer[Float16, _],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: DMAPointer[UInt8, S],
    W_sdn: DMAPointer[UInt8, S],
    W_egu: DMAPointer[UInt8, S],
    W_edn: DMAPointer[UInt8, S],
    root: Float16,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
    p1_first: UInt32 = INVALID_UDMA_HANDLE,
    front_w: UInt32 = INVALID_UDMA_HANDLE,
):
    """The route op's five phases then the feed-forward op's two, a
    cross-core barrier between each. `@inline(.never)` on every phase is
    load-bearing; the second feed-forward phase is ended by the caller.
    `one_row` says the caller only ever passes one row, which drops the
    multi-row phases from the build. With `split_combine` that phase leaves
    the routed experts' unweighted
    rows in `expert_in` (free once the first phase has read it) and the
    caller combines them into `c` with `_combine_expert_partials` after the
    barrier. With `early_p1` (one-row path only) phase 1 deals its units as
    `phase1_issue_first` assumes, and a valid `p1_first` is this worker's
    first window, already issued by it; a valid `front_w` is this thread's
    router weight transfer, issued by `route_front_issue_weights` (one-row
    path only). With `early_p2` (one-row path with `split_combine` only)
    each worker issues its phase 2 transfers as soon as its phase 1 tiles
    are done. With `route_only` (multi-row only) it returns once the gather
    has filled `expert_in`, and the caller runs the feed-forward."""
    check_route_ffn_modes[
        one_row, split_combine, early_p1, early_p2, route_only
    ]()
    var total_tokens = num_rows * TOP_K
    var leg_s = _round_up(inter, _TILE_ROWS)
    var leg_e = _round_up(moe_dim, _TILE_ROWS)
    if one_row or num_rows == 1:
        _route_phase_front_one_row[num_cores, multiply_before_cast=True](
            residual_out,
            mlp_in,
            expert_x,
            router_in,
            scores,
            attn,
            residual,
            gamma_post,
            gamma_ffn,
            gamma_exp,
            router_scale,
            router_w,
            root,
            hidden,
            E,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
            front_w,
        )
    else:
        _route_phase_norms[num_cores=num_cores, multiply_before_cast=True](
            residual_out,
            mlp_in,
            expert_x,
            router_in,
            attn,
            residual,
            gamma_post,
            gamma_ffn,
            gamma_exp,
            router_scale,
            root,
            num_rows,
            hidden,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
        )
        global_barrier[num_cores]()
        _route_phase_gemv[num_cores](
            scores, router_in, router_w, num_rows, hidden, E
        )
    global_barrier[num_cores]()
    var p2_early = (INVALID_UDMA_HANDLE, INVALID_UDMA_HANDLE)
    if one_row or num_rows == 1:
        p2_early = _layer_phase1_routed[
            num_cores,
            E,
            TOP_K,
            write_expert_in=not split_combine,
            early=early_p1,
            early_p2=early_p2,
        ](
            gu_s,
            gu_e,
            mlp_in,
            expert_x,
            W_sgu,
            W_egu,
            scores,
            per_expert_scale,
            router_idx,
            router_weight,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            restore_token_order,
            token_expert_order,
            expert_in,
            hidden,
            2 * leg_s,
            2 * leg_e,
            W_sdn,
            W_edn,
            inter,
            moe_dim,
            p1_first,
        )
    else:
        _route_phase_topk[num_cores, E, TOP_K](
            router_idx, router_weight, scores, per_expert_scale, num_rows
        )
        global_barrier[num_cores]()
        _route_phase_indices(
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
            router_idx,
            total_tokens,
            E,
        )
        global_barrier[num_cores]()
        _route_phase_gather[num_cores, TOP_K](
            expert_in, expert_x, token_expert_order, total_tokens, hidden
        )
        global_barrier[num_cores]()
        comptime if route_only:
            return
        _layer_phase1[num_cores](
            gu_s,
            gu_e,
            mlp_in,
            expert_in,
            W_sgu,
            W_egu,
            W_sgu,
            W_egu,
            expert_start_indices,
            expert_ids,
            E,
            hidden,
            2 * leg_s,
            2 * leg_e,
            num_rows,
            total_tokens,
        )
    global_barrier[num_cores]()
    comptime if split_combine:
        _layer_phase2_spans[
            num_cores,
            TOP_K,
            gelu_scale_s,
            gelu_scale_e,
            early=early_p2,
            act_s=act_s,
            act_e=act_e,
        ](
            c,
            expert_in,
            gu_s,
            gu_e,
            W_sdn,
            W_edn,
            expert_ids,
            restore_token_order,
            router_idx,
            E,
            hidden,
            inter,
            moe_dim,
            num_rows,
            total_tokens,
            p2_early[0],
            p2_early[1],
        )
    else:
        _layer_phase2[
            num_cores, TOP_K, gelu_scale_s, gelu_scale_e, act_s, act_e
        ](
            c,
            gu_s,
            gu_e,
            W_sdn,
            W_edn,
            expert_start_indices,
            expert_ids,
            restore_token_order,
            router_weight,
            E,
            hidden,
            inter,
            moe_dim,
            num_rows,
            total_tokens,
        )


@inline(.never)
def gemma4_moe_route_ffn_kernel[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_sdn: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_egu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_edn: Pointer[UInt8, MutUnsafeAnyOrigin],
    root: Float16,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
):
    """Device entry point: `gemma4_moe_route_ffn_body`; its docstring
    describes the phases."""
    gemma4_moe_route_ffn_body[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        act_s=act_s,
        act_e=act_e,
    ](
        c,
        residual_out,
        mlp_in,
        expert_in,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        restore_token_order,
        token_expert_order,
        expert_x,
        router_in,
        scores,
        gu_s,
        gu_e,
        attn,
        residual,
        gamma_post,
        gamma_ffn,
        gamma_exp,
        router_scale,
        router_w,
        per_expert_scale,
        W_sgu,
        W_sdn,
        W_egu,
        W_edn,
        root,
        num_rows,
        hidden,
        inter,
        moe_dim,
        eps_post,
        eps_ffn,
        eps_exp,
        eps_gate,
    )


@inline(.never)
def gemma4_moe_route_ffn_allreduce_kernel[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_sdn: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_egu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_edn: Pointer[UInt8, MutUnsafeAnyOrigin],
    root: Float16,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """`gemma4_moe_route_ffn_kernel`, then the qshmem allreduce of `c` in
    place as one more phase: the `[rows, 2 * hidden]` partials of every
    rank summed on core 0's HVX threads, the payload size passed in rather
    than read from the rank state's header (see
    `qshmem_allreduce_1stage_body`). Same gating as the attention
    composite's variant: the layer wants every thread, the collective
    exactly the HVX threads of core 0."""
    gemma4_moe_route_ffn_kernel[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        act_s=act_s,
        act_e=act_e,
    ](
        c,
        residual_out,
        mlp_in,
        expert_in,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        restore_token_order,
        token_expert_order,
        expert_x,
        router_in,
        scores,
        gu_s,
        gu_e,
        attn,
        residual,
        gamma_post,
        gamma_ffn,
        gamma_exp,
        router_scale,
        router_w,
        per_expert_scale,
        W_sgu,
        W_sdn,
        W_egu,
        W_edn,
        root,
        num_rows,
        hidden,
        inter,
        moe_dim,
        eps_post,
        eps_ffn,
        eps_exp,
        eps_gate,
    )
    global_barrier[num_cores]()
    if (
        Int(npu_core_idx()) == 0
        and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
    ):
        qshmem_allreduce_1stage_body[.float16](
            c.as_unsafe_any_origin(),
            c.as_unsafe_any_origin(),
            data,
            tcm,
            signals,
            UInt32(num_rows * 2 * hidden * size_of[Float16]()),
        )
    global_barrier[num_cores]()


def _route_ffn_allreduce_launch[
    num_cores: Int,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 28],
    root: Float16,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One launch of `gemma4_moe_route_ffn_allreduce_kernel` through the
    explicit-descriptor dispatch, the only one that can name the
    collective's symmetric regions, which are raw buffers outside the JIT
    buffer map; the tensor descriptors reproduce what the direct
    dispatch builds and the scalars ride inline, as
    `_attn_mxfp6_decode_fused` does. `ptrs` holds the kernel's 28 pointer
    arguments in signature order."""
    comptime kernel = gemma4_moe_route_ffn_allreduce_kernel[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        act_s=act_s,
        act_e=act_e,
    ]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]

    # Argument slots in kernel-signature order: 28 tensors, 9 scalars, then
    # the three symmetric regions.
    comptime _NPTR = 28
    comptime _NSCALAR = 9
    comptime _NARGS = _NPTR + _NSCALAR + 3
    var root_h: List[Float16] = [root]
    var ints: List[Int] = [num_rows, hidden, inter, moe_dim]
    var eps: List[Float32] = [eps_post, eps_ffn, eps_exp, eps_gate]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    scalars[_NPTR] = QAicJitScalarArg(
        UInt64(Int(root_h.unsafe_ptr())), UInt32(size_of[Float16]())
    )
    for i in range(4):
        scalars[_NPTR + 1 + i] = QAicJitScalarArg(
            UInt64(Int(ints.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    for i in range(4):
        scalars[_NPTR + 5 + i] = QAicJitScalarArg(
            UInt64(Int(eps.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Float32]()),
        )

    var one = List(
        length=_NARGS,
        fill=_ar_desc(
            data_buf, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for i in range(_NPTR):
        one[i] = _tensor_desc(ctx, ptrs[i])
    one[_NPTR + _NSCALAR + 0] = _ar_desc(
        data_buf, UInt64(0), _AR_DATA_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    one[_NPTR + _NSCALAR + 1] = _ar_desc(
        tcm_buf, UInt64(0), _AR_TCM_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    one[_NPTR + _NSCALAR + 2] = _ar_desc(
        signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    var descs = List(
        length=_NARGS * num_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % _NARGS
        ],
    )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        num_cores,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = root_h^
    _ = ints^
    _ = eps^


def _route_ffn_unfused_allreduce(
    ctx: DeviceContext,
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    num_rows: Int,
    hidden: Int,
    rank_id: Int,
    num_ranks: Int,
) raises:
    """The stand-alone qshmem collective over `c` `[rows, 2 * hidden]` in
    place, for the launches that could not carry it as a phase.

    Reduced as two `rows * hidden` halves, the size of attention's own
    collective in the same layer: the two share a cached payload size, and
    every change of it drains the device before rewriting the header."""
    var nelems = num_rows * hidden
    for half in range(2):
        var c_p = c.unsafe_offset(half * nelems).unsafe_bitcast[NoneType]()
        if nelems <= QSHMEM_ALLREDUCE_MAX_ELEMS:
            _allreduce_1stage_rank[.float16](
                c_p, c_p, nelems, UInt32(rank_id), UInt32(num_ranks), ctx
            )
        else:
            _allreduce_2stage_rank[.float16](
                c_p, c_p, nelems, UInt32(rank_id), UInt32(num_ranks), ctx
            )


@extensibility.register("moe.gemma4_moe_route_ffn", DRAGONFLY)
struct Gemma4MoeRouteFFN:
    """See the module docstring. Inputs are the attention output, the
    residual stream, the three norm gammas, the router's scale, weight and
    per-expert scale, then the shared MLP's packed gate|up and down grids,
    the experts' two packed stacks and `moe_dim` as a runtime scalar
    (`b_scale` is never read). Outputs are the feed-forward
    `[rows, 2 * hidden]` partials, the routing outputs (the residual stream,
    the shared MLP's input, the expert input, the top-k indices and weights,
    the five tables, the three route scratches) and the two gate|up
    scratches."""

    @staticmethod
    def execute[
        num_experts: Int,
        top_k: Int,
        inter: Int,
        eps_post_attn: Float32,
        eps_pre_ffn: Float32,
        eps_pre_expert: Float32,
        eps_gate: Float32,
        root: Float32,
        loss_scale_recip_shared: Int = 1,
        loss_scale_recip_moe: Int = 1,
        rank_id: Int = 0,
        num_ranks: Int = 0,
    ](
        c: Some[Output & Tensor],
        residual_out: Some[Output & Tensor],
        mlp_in: Some[Output & Tensor],
        expert_in: Some[Output & Tensor],
        router_idx: Some[Output & Tensor],
        router_weight: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        token_expert_order: Some[Output & Tensor],
        expert_x: Some[Output & Tensor],
        router_in: Some[Output & Tensor],
        scores: Some[Output & Tensor],
        gu_shared: Some[Output & Tensor],
        gu_experts: Some[Output & Tensor],
        attn: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        gamma_post_attn: Some[Input & Tensor],
        gamma_pre_ffn: Some[Input & Tensor],
        gamma_pre_expert: Some[Input & Tensor],
        router_scale: Some[Input & Tensor],
        router_w: Some[Input & Tensor],
        per_expert_scale: Some[Input & Tensor],
        w_shared_gate_up: Some[Input & Tensor],
        w_shared_down: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        moe_dim_scalar: UInt32,
        b_scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(residual_out), TileTensorable)
        comptime assert conforms_to(type_of(mlp_in), TileTensorable)
        comptime assert conforms_to(type_of(expert_in), TileTensorable)
        comptime assert conforms_to(type_of(router_idx), TileTensorable)
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(type_of(expert_x), TileTensorable)
        comptime assert conforms_to(type_of(router_in), TileTensorable)
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime assert conforms_to(type_of(gu_shared), TileTensorable)
        comptime assert conforms_to(type_of(gu_experts), TileTensorable)
        comptime assert conforms_to(type_of(attn), TileTensorable)
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert), TileTensorable)
        comptime assert conforms_to(type_of(router_scale), TileTensorable)
        comptime assert conforms_to(type_of(router_w), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(residual_out).rank == 2
        comptime assert type_of(mlp_in).rank == 2
        comptime assert type_of(expert_in).rank == 2
        comptime assert type_of(router_idx).rank == 2
        comptime assert type_of(router_weight).rank == 2
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(expert_x).rank == 2
        comptime assert type_of(router_in).rank == 2
        comptime assert type_of(scores).rank == 2
        comptime assert type_of(gu_shared).rank == 2
        comptime assert type_of(gu_experts).rank == 2
        comptime assert type_of(attn).rank == 2
        comptime assert type_of(residual).rank == 2
        comptime assert type_of(gamma_post_attn).rank == 1
        comptime assert type_of(gamma_pre_ffn).rank == 1
        comptime assert type_of(gamma_pre_expert).rank == 1
        comptime assert type_of(router_scale).rank == 1
        comptime assert type_of(router_w).rank == 2
        comptime assert type_of(per_expert_scale).rank == 1
        comptime assert type_of(w_shared_gate_up).rank == 2
        comptime assert type_of(w_shared_down).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(b_scale).rank == 2
        comptime assert type_of(b_scale).dtype == DType.uint8
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "gemma4_moe_route_ffn: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            num_experts > 0 and top_k > 0 and inter > 0
        ), "gemma4_moe_route_ffn: bad params"
        _ = b_scale
        var moe_dim = Int(moe_dim_scalar)
        if moe_dim <= 0:
            raise Error("gemma4_moe_route_ffn: moe_dim must be positive")
        var num_rows = Int(Int(attn.shape()[0].value()))
        var hidden = Int(Int(attn.shape()[1].value()))
        var total = num_rows * top_k
        var leg_s = _round_up(inter, _TILE_ROWS)
        var leg_e = _round_up(moe_dim, _TILE_ROWS)
        if residual.shape() != attn.shape():
            raise Error("gemma4_moe_route_ffn: attn and residual shapes differ")
        if (
            residual_out.shape() != attn.shape()
            or mlp_in.shape() != attn.shape()
            or expert_x.shape() != attn.shape()
            or router_in.shape() != attn.shape()
        ):
            raise Error("gemma4_moe_route_ffn: a [rows, hidden] output is off")
        if (
            Int(Int(c.shape()[0].value())) != num_rows
            or Int(Int(c.shape()[1].value())) != 2 * hidden
        ):
            raise Error("gemma4_moe_route_ffn: c must be [rows, 2 * hidden]")
        # The fused launch calls the router GEMV directly, which has no K
        # tail, so it needs the dispatch's own length check.
        if hidden % _VEC_W != 0:
            raise Error("gemma4_moe_route_ffn: hidden must be a multiple of 64")
        if (
            Int(Int(expert_in.shape()[0].value())) != total
            or Int(Int(expert_in.shape()[1].value())) != hidden
        ):
            raise Error(
                "gemma4_moe_route_ffn: expert_in must be [rows * top_k, hidden]"
            )
        if (
            Int(Int(scores.shape()[0].value())) != num_rows
            or Int(Int(scores.shape()[1].value())) != num_experts
        ):
            raise Error(
                "gemma4_moe_route_ffn: scores must be [rows, num_experts]"
            )
        if (
            Int(Int(router_idx.shape()[0].value())) != num_rows
            or Int(Int(router_idx.shape()[1].value())) != top_k
            or Int(Int(router_weight.shape()[0].value())) != num_rows
            or Int(Int(router_weight.shape()[1].value())) != top_k
        ):
            raise Error(
                "gemma4_moe_route_ffn: router outputs must be [rows, top_k]"
            )
        if (
            Int(Int(expert_start_indices.shape()[0].value())) != num_experts + 1
            or Int(Int(expert_ids.shape()[0].value())) != num_experts
            or Int(Int(expert_usage_stats.shape()[0].value())) != 2
            or Int(Int(restore_token_order.shape()[0].value())) != total
            or Int(Int(token_expert_order.shape()[0].value())) != total
        ):
            raise Error("gemma4_moe_route_ffn: a routing table's shape is off")
        if (
            Int(Int(gamma_post_attn.shape()[0].value())) != hidden
            or Int(Int(gamma_pre_ffn.shape()[0].value())) != hidden
            or Int(Int(gamma_pre_expert.shape()[0].value())) != hidden
            or Int(Int(router_scale.shape()[0].value())) != hidden
        ):
            raise Error("gemma4_moe_route_ffn: every gamma must be [hidden]")
        if (
            Int(Int(router_w.shape()[0].value())) != num_experts
            or Int(Int(router_w.shape()[1].value())) != hidden
        ):
            raise Error(
                "gemma4_moe_route_ffn: router_w must be [num_experts, hidden]"
            )
        if Int(Int(per_expert_scale.shape()[0].value())) != num_experts:
            raise Error(
                "gemma4_moe_route_ffn: per_expert_scale must be [num_experts]"
            )
        if Int(Int(gu_shared.shape()[0].value())) != num_rows or Int(
            Int(gu_shared.shape()[1].value())
        ) != (2 * leg_s):
            raise Error(
                "gemma4_moe_route_ffn: gu_shared must be [rows, 2 *"
                " round32(inter)]"
            )
        if Int(Int(gu_experts.shape()[0].value())) != total or Int(
            Int(gu_experts.shape()[1].value())
        ) != (2 * leg_e):
            raise Error(
                "gemma4_moe_route_ffn: gu_experts must be [rows * top_k, 2 *"
                " round32(moe_dim)]"
            )
        if (
            Int(Int(w_gate_up.shape()[0].value())) != num_experts
            or Int(Int(w_down.shape()[0].value())) != num_experts
        ):
            raise Error(
                "gemma4_moe_route_ffn: expert stacks must hold E experts"
            )
        var chunk_bytes = Int(MXFP6_NUM_BYTES_PER_CHUNK)
        if Int(Int(w_shared_gate_up.shape()[0].value())) * Int(
            Int(w_shared_gate_up.shape()[1].value())
        ) * 2 != (
            ceildiv(2 * leg_s, MXFP6_BLOCK_SIZE)
            * ceildiv(hidden, _MXFP6_CHUNK_K)
            * chunk_bytes
        ):
            raise Error(
                "gemma4_moe_route_ffn: w_shared_gate_up byte size is off"
            )
        if Int(Int(w_shared_down.shape()[0].value())) * Int(
            Int(w_shared_down.shape()[1].value())
        ) * 2 != (
            ceildiv(hidden, MXFP6_BLOCK_SIZE)
            * ceildiv(inter, _MXFP6_CHUNK_K)
            * chunk_bytes
        ):
            raise Error("gemma4_moe_route_ffn: w_shared_down byte size is off")
        if (
            Int(Int(w_gate_up.shape()[0].value()))
            * Int(Int(w_gate_up.shape()[1].value()))
            * Int(Int(w_gate_up.shape()[2].value()))
            * 2
            != num_experts
            * ceildiv(2 * leg_e, MXFP6_BLOCK_SIZE)
            * ceildiv(hidden, _MXFP6_CHUNK_K)
            * chunk_bytes
        ):
            raise Error("gemma4_moe_route_ffn: w_gate_up byte size is off")
        if (
            Int(Int(w_down.shape()[0].value()))
            * Int(Int(w_down.shape()[1].value()))
            * Int(Int(w_down.shape()[2].value()))
            * 2
            != num_experts
            * ceildiv(hidden, MXFP6_BLOCK_SIZE)
            * ceildiv(moe_dim, _MXFP6_CHUNK_K)
            * chunk_bytes
        ):
            raise Error("gemma4_moe_route_ffn: w_down byte size is off")

        comptime gelu_scale_s = 1.0 / Float64(loss_scale_recip_shared)
        comptime gelu_scale_e = 1.0 / Float64(loss_scale_recip_moe)
        var fused = num_rows <= ROUTE_GEMV_MAX_ROWS and ffn_layer_gemv_applies(
            FFN_NUM_CORES, num_experts, num_rows, top_k, hidden, inter, moe_dim
        )
        # With ranks, `c` leaves the op already summed across them: in the
        # fused launch as a final in-kernel phase, otherwise as the
        # unfused collective after the dispatches, routed by payload the
        # way the attention composite routes its own.
        var in_kernel_ar = False
        if num_ranks > 1:
            _ar_require_pow2["gemma4_moe_route_ffn"](num_ranks)
            in_kernel_ar = (
                fused and num_rows * 2 * hidden <= QSHMEM_ALLREDUCE_MAX_ELEMS
            )
        if in_kernel_ar:
            var ptrs = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 28](
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                residual_out.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                mlp_in.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                expert_in.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                router_idx.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                router_weight.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                expert_start_indices.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                expert_ids.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                expert_usage_stats.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                restore_token_order.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                token_expert_order.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                expert_x.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                router_in.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                scores.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                gu_shared.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                gu_experts.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[NoneType](),
                attn.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                residual.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                gamma_post_attn.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                gamma_pre_ffn.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                gamma_pre_expert.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                router_scale.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                router_w.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                per_expert_scale.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                w_shared_gate_up.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                w_shared_down.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                w_gate_up.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
                w_down.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType](),
            )
            _route_ffn_allreduce_launch[
                num_cores=FFN_NUM_CORES,
                E=num_experts,
                TOP_K=top_k,
                gelu_scale_s=gelu_scale_s,
                gelu_scale_e=gelu_scale_e,
            ](
                ctx,
                ptrs,
                Float16(root),
                num_rows,
                hidden,
                inter,
                moe_dim,
                eps_post_attn,
                eps_pre_ffn,
                eps_pre_expert,
                eps_gate,
                UInt32(rank_id),
                UInt32(num_ranks),
            )
            return
        if fused:
            var c_p = (
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var ro_p = (
                residual_out.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var mi_p = (
                mlp_in.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var ei_p = (
                expert_in.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var ri_p = (
                router_idx.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var rw_p = (
                router_weight.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var esi_p = (
                expert_start_indices.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var eid_p = (
                expert_ids.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var eus_p = (
                expert_usage_stats.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var rto_p = (
                restore_token_order.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var teo_p = (
                token_expert_order.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var ex_p = (
                expert_x.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var rin_p = (
                router_in.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var sc_p = (
                scores.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var gus_p = (
                gu_shared.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var gue_p = (
                gu_experts.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
            var at_p = (
                attn.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var rs_p = (
                residual.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var gp_p = (
                gamma_post_attn.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var gf_p = (
                gamma_pre_ffn.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var ge_p = (
                gamma_pre_expert.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var rsc_p = (
                router_scale.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var rwt_p = (
                router_w.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var pes_p = (
                per_expert_scale.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            )
            var sgu_p = (
                w_shared_gate_up.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.uint8]]()
            )
            var sdn_p = (
                w_shared_down.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.uint8]]()
            )
            var egu_p = (
                w_gate_up.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.uint8]]()
            )
            var edn_p = (
                w_down.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.uint8]]()
            )
            var root_v = Float16(root)
            var rows_v = num_rows
            var hidden_v = hidden
            var inter_v = inter
            var moe_dim_v = moe_dim
            var e_post = eps_post_attn
            var e_ffn = eps_pre_ffn
            var e_exp = eps_pre_expert
            var e_gate = eps_gate

            @__allow_legacy_any_origin_fields
            def kernel() {
                var c_p,
                var ro_p,
                var mi_p,
                var ei_p,
                var ri_p,
                var rw_p,
                var esi_p,
                var eid_p,
                var eus_p,
                var rto_p,
                var teo_p,
                var ex_p,
                var rin_p,
                var sc_p,
                var gus_p,
                var gue_p,
                var at_p,
                var rs_p,
                var gp_p,
                var gf_p,
                var ge_p,
                var rsc_p,
                var rwt_p,
                var pes_p,
                var sgu_p,
                var sdn_p,
                var egu_p,
                var edn_p,
                var root_v,
                var rows_v,
                var hidden_v,
                var inter_v,
                var moe_dim_v,
                var e_post,
                var e_ffn,
                var e_exp,
                var e_gate,
            }:
                gemma4_moe_route_ffn_kernel[
                    num_cores=FFN_NUM_CORES,
                    E=num_experts,
                    TOP_K=top_k,
                    gelu_scale_s=gelu_scale_s,
                    gelu_scale_e=gelu_scale_e,
                ](
                    c_p,
                    ro_p,
                    mi_p,
                    ei_p,
                    ri_p,
                    rw_p,
                    esi_p,
                    eid_p,
                    eus_p,
                    rto_p,
                    teo_p,
                    ex_p,
                    rin_p,
                    sc_p,
                    gus_p,
                    gue_p,
                    at_p,
                    rs_p,
                    gp_p,
                    gf_p,
                    ge_p,
                    rsc_p,
                    rwt_p,
                    pes_p,
                    sgu_p,
                    sdn_p,
                    egu_p,
                    edn_p,
                    root_v,
                    rows_v,
                    hidden_v,
                    inter_v,
                    moe_dim_v,
                    e_post,
                    e_ffn,
                    e_exp,
                    e_gate,
                )

            var func = ctx.compile_closure[type_of(kernel)]()
            ctx.enqueue_closure(
                func,
                kernel,
                grid_dim=Dim(FFN_NUM_CORES),
                block_dim=Dim(NPU_ALL_THREADS),
            )
            if num_ranks > 1:
                _route_ffn_unfused_allreduce(
                    ctx,
                    c.to_tile_tensor[DType.float16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr(),
                    num_rows,
                    hidden,
                    rank_id,
                    num_ranks,
                )
            return

        gemma4_moe_route_dispatch[E=num_experts, TOP_K=top_k](
            ctx,
            residual_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            mlp_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            router_idx.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            router_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_ids.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_usage_stats.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            restore_token_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            token_expert_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_x.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            router_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            scores.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            attn.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            residual.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_post_attn.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_pre_ffn.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_pre_expert.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            router_scale.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            router_w.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            per_expert_scale.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Float16(root),
            num_rows,
            hidden,
            eps_post_attn,
            eps_pre_ffn,
            eps_pre_expert,
            eps_gate,
        )
        ffn_layer_gemv_dispatch[
            TOP_K=top_k,
            loss_scale_recip_s=loss_scale_recip_shared,
            loss_scale_recip_e=loss_scale_recip_moe,
            num_cores=FFN_NUM_CORES,
            shared_gemv_max_rows=GEMMA4_SHARED_GEMV_MAX_ROWS,
        ](
            ctx,
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            mlp_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            w_shared_gate_up.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            w_shared_down.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            w_gate_up.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            w_down.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            gu_shared.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            gu_experts.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_ids.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            restore_token_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            router_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            token_expert_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            num_experts,
            hidden,
            inter,
            moe_dim,
            num_rows,
        )
        if num_ranks > 1:
            _route_ffn_unfused_allreduce(
                ctx,
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                num_rows,
                hidden,
                rank_id,
                num_ranks,
            )
