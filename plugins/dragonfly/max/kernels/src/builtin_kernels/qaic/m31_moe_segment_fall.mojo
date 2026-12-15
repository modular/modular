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
"""The MoE segment op over any row count.

The megakernel (`m31_moe_segment.mojo`) runs the whole MoE segment -- the
routing, the routed experts, the shared expert and their add -- as one
launch, but only over the decode band. The
served graph is ragged: one call site sees the decode rows and the prefill
chunks, and the backend has no cheap graph-level conditional. So this op
dispatches on the row count at execution: inside the band the one-launch
megakernel, past it the unfused chain composed from the production
dispatches the graph itself lowers to, with vectorized swiglu and add
launches.

The op declares one output, `seg_out`. Its twenty working regions (the
routing outputs, the permute, the routed and shared intermediates) are
mutable graph Buffers the host allocates once at load, each its own device
buffer, so no launch receives two pointers into one descriptor. Declaring
them as per-execution outputs instead made the engine reallocate ~19 MB per
MoE layer execution.

The routed GEMMs take their intermediate width from the routed grids
(`e_gate_w`'s row tiles), the shared GEMMs theirs from the shared grid
(`s_gate_w`'s); the one-launch megakernel serves only shards where the
two agree."""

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


from std.math import ceildiv

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration


from ._device import DRAGONFLY
from .grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    grouped_gemv_mxfp4_applies,
    grouped_gemv_mxfp4_dispatch,
)
from .grouped_matmul_ragged.grouped_matmul_ragged import _identity_epilogue
from .grouped_matmul_ragged.grouped_matmul_ragged_kernel import (
    _GROUPED_NUM_CORES,
    _GROUPED_SCHED_MC,
    grouped_matmul_ragged_dispatch,
)
from .m31_moe_segment import (
    m31_moe_segment_kernel,
    m31_moe_segment_kernel_fits,
    m31seg_add_kernel,
    m31seg_restore_kernel,
    m31seg_swiglu_kernel,
)
from .matmul import matmul
from .minimax_m3_router import (
    NUM_EXPERTS,
    ROUTE_GEMV_MAX_ROWS,
    ROUTED_SCALING_FACTOR,
    TOP_K,
)
from .minimax_m3_router_moe import _router_moe_launch
from .moe_combine import moe_combine
from .mxfp4 import MXFP4_NUM_BYTES_PER_CHUNK
from .mxfp6 import MXFP6_NUM_BYTES_PER_CHUNK
from .utils import DRAGONFLY_NUM_CORES


# ===----------------------------------------------------------------------=== #
# Launched phases (the host side never calls a device body directly).
# ===----------------------------------------------------------------------=== #


def _m31seg_launch_swiglu[
    num_cores: Int
](
    ctx: DeviceContext,
    act_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_v: Pointer[Float16, MutUnsafeAnyOrigin],
    up_v: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
) raises:
    """Enqueues the segment's SwiGLU phase as its own launch -- the host
    side must never call the phase body directly, whose sync packet the
    x86 host compile cannot parse."""
    var compiled = ctx.compile_function[m31seg_swiglu_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        act_out,
        gate_v,
        up_v,
        count,
    )


def _m31seg_launch_restore[
    num_cores: Int
](
    ctx: DeviceContext,
    restored: Pointer[Float16, MutUnsafeAnyOrigin],
    down: Pointer[Float16, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    n: Int,
    k_len: Int,
) raises:
    """Enqueues the restore-gather phase as its own launch."""
    var compiled = ctx.compile_function[m31seg_restore_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        restored,
        down,
        restore_token_order,
        n,
        k_len,
    )


def _m31seg_launch_add[
    num_cores: Int
](
    ctx: DeviceContext,
    seg_out: Pointer[Float16, MutUnsafeAnyOrigin],
    lhs: Pointer[Float16, MutUnsafeAnyOrigin],
    rhs: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
) raises:
    """Enqueues the routed+shared add phase as its own launch."""
    var compiled = ctx.compile_function[m31seg_add_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        seg_out,
        lhs,
        rhs,
        count,
    )


def _moe_grouped_mxfp4(
    ctx: DeviceContext,
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_experts: Int,
    total_rows: Int,
    k: Int,
    n: Int,
) raises:
    """One grouped MXFP4 matmul over the production registration's own
    split: the small-rows GEMV dispatch inside its band, the tiled HMX
    path past it."""
    if grouped_gemv_mxfp4_applies(
        _GROUPED_NUM_CORES, num_experts, total_rows, k, n
    ):
        grouped_gemv_mxfp4_dispatch[num_cores=_GROUPED_NUM_CORES](
            ctx,
            c,
            a,
            b,
            expert_start_indices,
            expert_ids,
            num_experts,
            total_rows,
            k,
            n,
        )
        return
    grouped_matmul_ragged_dispatch[
        dtype=DType.float16,
        sched_mc=_GROUPED_SCHED_MC,
        num_cores=_GROUPED_NUM_CORES,
        b_form="mxfp4",
    ](
        ctx,
        a,
        b.unsafe_bitcast[Float16]().as_unsafe_any_origin(),
        c,
        expert_start_indices,
        expert_ids,
        num_experts,
        k,
        n,
        _identity_epilogue,
    )


# ===----------------------------------------------------------------------=== #
# Operand checks.
# ===----------------------------------------------------------------------=== #


def _moeseg_dim[
    axis: Int
](t: Some[Tensor], want: Int, what: StaticString) raises:
    """Raises unless dimension `axis` of `t` is `want`."""
    var got = Int(t.shape()[axis].value())
    if got != want:
        raise Error(
            "minimax_m3_moe_segment: ", what, " is ", got, ", must be ", want
        )


def _moeseg_widths(
    a: Some[Input & Tensor],
    gate_w: Some[Input & Tensor],
    bias: Some[Input & Tensor],
    s_gate_w: Some[Input & Tensor],
    s_up_w: Some[Input & Tensor],
    s_down_w: Some[Input & Tensor],
    e_gate_w: Some[Input & Tensor],
    e_up_w: Some[Input & Tensor],
    e_down_w: Some[Input & Tensor],
    num_experts: Int,
) raises -> Tuple[Int, Int]:
    """Checks the weights against the hidden width and each other, and
    returns `(shared_inter, routed_inter)`.

    Both widths come from their gate grid's row tiles: the MXFP6 and MXFP4
    grids pack `ceildiv(N, 32)` tiles of `ceildiv(K, 128)` chunks, so a
    width is `tiles * 32`.
    """
    var hidden = Int(a.shape()[1].value())
    var s_inter = Int(s_gate_w.shape()[0].value()) * 32
    var r_inter = Int(e_gate_w.shape()[1].value()) * 32
    comptime S_CHUNK = Int(MXFP6_NUM_BYTES_PER_CHUNK) // 2
    comptime E_CHUNK = Int(MXFP4_NUM_BYTES_PER_CHUNK)
    _moeseg_dim[0](gate_w, num_experts, "gate_w's expert count")
    _moeseg_dim[1](gate_w, hidden, "gate_w's width")
    _moeseg_dim[0](bias, num_experts, "bias's expert count")
    _moeseg_dim[1](s_gate_w, ceildiv(hidden, 128) * S_CHUNK, "s_gate_w's row")
    _moeseg_dim[0](s_up_w, s_inter // 32, "s_up_w's row tiles")
    _moeseg_dim[1](s_up_w, ceildiv(hidden, 128) * S_CHUNK, "s_up_w's row")
    _moeseg_dim[0](s_down_w, ceildiv(hidden, 32), "s_down_w's row tiles")
    _moeseg_dim[1](s_down_w, ceildiv(s_inter, 128) * S_CHUNK, "s_down_w's row")
    _moeseg_dim[0](e_gate_w, num_experts, "e_gate_w's expert count")
    _moeseg_dim[2](e_gate_w, ceildiv(hidden, 128) * E_CHUNK, "e_gate_w's row")
    _moeseg_dim[0](e_up_w, num_experts, "e_up_w's expert count")
    _moeseg_dim[1](e_up_w, r_inter // 32, "e_up_w's row tiles")
    _moeseg_dim[2](e_up_w, ceildiv(hidden, 128) * E_CHUNK, "e_up_w's row")
    _moeseg_dim[0](e_down_w, num_experts, "e_down_w's expert count")
    _moeseg_dim[1](e_down_w, ceildiv(hidden, 32), "e_down_w's row tiles")
    _moeseg_dim[2](e_down_w, ceildiv(r_inter, 128) * E_CHUNK, "e_down_w's row")
    return (s_inter, r_inter)


def _moeseg_regions(
    sizes: List[Int],
    rows: Int,
    hidden: Int,
    s_inter: Int,
    r_inter: Int,
    num_experts: Int,
    top_k: Int,
) raises -> Int:
    """Returns the rows one pass of the segment runs: `rows`, or fewer when
    the working regions hold fewer, in which case the unfused chain runs
    the step in tiles of that many rows.

    `sizes` are the twenty regions' element counts in operand order.

    Raises:
        Error: If a fixed-size region is short, or a row-scaled region
            cannot hold one row.
    """
    # Each region's elements per row, or 0 for the fixed-size ones.
    var per_row: List[Int] = [
        top_k,  # picks
        top_k,  # groups
        top_k,  # weights
        num_experts,  # logits
        num_experts,  # logits_h
        top_k * hidden,  # permuted
        top_k,  # token_expert_order
        top_k,  # restore_token_order
        0,  # expert_start_indices
        0,  # expert_ids
        0,  # expert_usage_stats
        s_inter,  # s_gate
        s_inter,  # s_up
        s_inter,  # s_act
        hidden,  # s_out
        top_k * r_inter,  # r_gate
        top_k * r_inter,  # r_up
        top_k * r_inter,  # r_act
        top_k * hidden,  # r_down
        top_k * hidden,  # restored
    ]
    var fixed: List[Int] = [num_experts + 1, num_experts, 2]
    if len(sizes) != len(per_row):
        raise Error(
            "minimax_m3_moe_segment: ",
            len(sizes),
            " regions, needs ",
            len(per_row),
        )
    var tile = rows
    var f = 0
    for i in range(len(per_row)):
        if per_row[i] == 0:
            if sizes[i] < fixed[f]:
                raise Error(
                    "minimax_m3_moe_segment: working region ",
                    i,
                    " holds ",
                    sizes[i],
                    " elements, needs ",
                    fixed[f],
                )
            f += 1
        else:
            tile = min(tile, sizes[i] // per_row[i])
    if tile < 1:
        raise Error(
            "minimax_m3_moe_segment: the working regions hold no whole row"
        )
    return tile


# ===----------------------------------------------------------------------=== #
# The registration.
# ===----------------------------------------------------------------------=== #


def _moeseg_run[
    num_experts: Int,
    top_k: Int,
    routed_scaling_factor: Float32,
    num_cores: Int,
](
    seg_out_p: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Some[Input & Tensor],
    gate_w: Some[Input & Tensor],
    bias: Some[Input & Tensor],
    s_gate_w: Some[Input & Tensor],
    s_up_w: Some[Input & Tensor],
    s_down_w: Some[Input & Tensor],
    e_gate_w: Some[Input & Tensor],
    e_up_w: Some[Input & Tensor],
    e_down_w: Some[Input & Tensor],
    picks_p: Pointer[Int32, MutUnsafeAnyOrigin],
    groups_p: Pointer[Int32, MutUnsafeAnyOrigin],
    weights_p: Pointer[Float16, MutUnsafeAnyOrigin],
    logits_p: Pointer[Float32, MutUnsafeAnyOrigin],
    logits_h_p: Pointer[Float16, MutUnsafeAnyOrigin],
    permuted_p: Pointer[Float16, MutUnsafeAnyOrigin],
    teo_p: Pointer[UInt32, MutUnsafeAnyOrigin],
    rto_p: Pointer[UInt32, MutUnsafeAnyOrigin],
    esi_p: Pointer[UInt32, MutUnsafeAnyOrigin],
    ids_p: Pointer[Int32, MutUnsafeAnyOrigin],
    stats_p: Pointer[UInt32, MutUnsafeAnyOrigin],
    s_gate_p: Pointer[Float16, MutUnsafeAnyOrigin],
    s_up_p: Pointer[Float16, MutUnsafeAnyOrigin],
    s_act_p: Pointer[Float16, MutUnsafeAnyOrigin],
    s_out_p: Pointer[Float16, MutUnsafeAnyOrigin],
    r_gate_p: Pointer[Float16, MutUnsafeAnyOrigin],
    r_up_p: Pointer[Float16, MutUnsafeAnyOrigin],
    r_act_p: Pointer[Float16, MutUnsafeAnyOrigin],
    r_down_p: Pointer[Float16, MutUnsafeAnyOrigin],
    restored_p: Pointer[Float16, MutUnsafeAnyOrigin],
    s_inter: Int,
    r_inter: Int,
    tile_rows: Int,
    ctx: DeviceContext,
) raises:
    """Runs the segment into `seg_out_p` (`[rows, hidden]`): one launch
    inside the decode band, the unfused chain's own dispatches past it, in
    tiles of `tile_rows` rows.

    The caller has checked the operands (`_moeseg_widths`,
    `_moeseg_regions`); `s_inter` and `r_inter` are the shared and routed
    intermediate widths those checks returned, and `tile_rows` the rows the
    regions hold.
    """
    comptime assert conforms_to(type_of(a), TileTensorable)
    comptime assert conforms_to(type_of(gate_w), TileTensorable)
    comptime assert conforms_to(type_of(bias), TileTensorable)
    comptime assert conforms_to(type_of(s_gate_w), TileTensorable)
    comptime assert conforms_to(type_of(s_up_w), TileTensorable)
    comptime assert conforms_to(type_of(s_down_w), TileTensorable)
    comptime assert conforms_to(type_of(e_gate_w), TileTensorable)
    comptime assert conforms_to(type_of(e_up_w), TileTensorable)
    comptime assert conforms_to(type_of(e_down_w), TileTensorable)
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
    comptime if ctx.target.is_cpu():
        raise Error(
            "minimax_m3_moe_segment_fall: unsupported target ",
            ctx.target.device_kind_label(),
        )
    comptime assert (
        0 < top_k <= num_experts
    ), "minimax_m3_moe_segment_fall: top_k must be in [1, num_experts]"
    var rows = Int(a.shape()[0].value())
    var hidden = Int(a.shape()[1].value())
    if rows < 1:
        raise Error("minimax_m3_moe_segment_fall: rows must be positive")

    # The megakernel's grouped GEMV stages at most its own row budget
    # (GROUPED_GEMV_SMALL_ROWS_MAX routed rows) and tile list, which
    # ai200's fewer workers fill at 3 rows; its debug_asserts compile
    # out, so the band check here is what keeps it in bounds. Rows past it
    # take the unfused chain, which is correct at any count. The one launch
    # runs both expert stacks at one intermediate width. At 2-4 rows the
    # per-row GEMV frames race on the VTCM restage without the separators
    # the kernel places.
    if (
        rows <= tile_rows
        and s_inter == r_inter
        and m31_moe_segment_kernel_fits(
            num_cores, num_experts, top_k, rows, hidden, r_inter
        )
    ):
        comptime fn_ = m31_moe_segment_kernel[
            num_cores=num_cores,
            E=num_experts,
            TOP_K=top_k,
            scaling=routed_scaling_factor,
        ]
        var compiled = ctx.compile_function[fn_]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            seg_out_p,
            _tensor_ptr[DType.float16](a),
            _tensor_ptr[DType.float16](gate_w),
            _tensor_ptr[DType.float32](bias),
            _tensor_ptr[DType.uint16](s_gate_w).unsafe_bitcast[UInt8](),
            _tensor_ptr[DType.uint16](s_up_w).unsafe_bitcast[UInt8](),
            _tensor_ptr[DType.uint16](s_down_w).unsafe_bitcast[UInt8](),
            _tensor_ptr[DType.uint8](e_gate_w),
            _tensor_ptr[DType.uint8](e_up_w),
            _tensor_ptr[DType.uint8](e_down_w),
            picks_p,
            groups_p,
            weights_p,
            logits_p,
            teo_p,
            rto_p,
            esi_p,
            ids_p,
            stats_p,
            permuted_p,
            s_gate_p,
            s_up_p,
            s_act_p,
            s_out_p,
            r_gate_p,
            r_up_p,
            r_act_p,
            r_down_p,
            restored_p,
            hidden,
            r_inter,
            rows,
        )
        return

    # ===== Past the band: the unfused chain's own stages, per tile. =====
    # The regions hold `tile_rows` rows, so a larger step runs the chain
    # over consecutive row tiles; every stage is per token, so the tiles
    # are independent.
    var a_p = _tensor_ptr[DType.float16](a)
    for r0 in range(0, rows, tile_rows):
        var t = min(tile_rows, rows - r0)
        var n = t * top_k
        var tile_a = a_p.unsafe_offset(r0 * hidden)
        var tile_out = seg_out_p.unsafe_offset(r0 * hidden)
        _router_moe_launch[
            num_cores=num_cores,
            E=num_experts,
            TOP_K=top_k,
            scaling=routed_scaling_factor,
        ](
            ctx,
            picks_p,
            groups_p,
            weights_p,
            logits_p,
            logits_h_p,
            tile_a,
            _tensor_ptr[DType.float16](gate_w),
            _tensor_ptr[DType.float32](bias),
            permuted_p,
            teo_p,
            rto_p,
            esi_p,
            ids_p,
            stats_p,
            t,
            hidden,
        )

        _moe_grouped_mxfp4(
            ctx,
            r_gate_p,
            permuted_p,
            _tensor_ptr[DType.uint8](e_gate_w),
            esi_p,
            ids_p,
            num_experts,
            n,
            hidden,
            r_inter,
        )
        _moe_grouped_mxfp4(
            ctx,
            r_up_p,
            permuted_p,
            _tensor_ptr[DType.uint8](e_up_w),
            esi_p,
            ids_p,
            num_experts,
            n,
            hidden,
            r_inter,
        )
        _m31seg_launch_swiglu[num_cores=num_cores](
            ctx, r_act_p, r_gate_p, r_up_p, n * r_inter
        )
        _moe_grouped_mxfp4(
            ctx,
            r_down_p,
            r_act_p,
            _tensor_ptr[DType.uint8](e_down_w),
            esi_p,
            ids_p,
            num_experts,
            n,
            r_inter,
            hidden,
        )
        _m31seg_launch_restore[num_cores=num_cores](
            ctx, restored_p, r_down_p, rto_p, n, hidden
        )
        moe_combine[
            dtype=DType.float16,
            acc_dtype=DType.float32,
            num_cores=num_cores,
        ](
            restored_p,
            weights_p,
            tile_out,
            t,
            top_k,
            hidden,
            ctx,
        )

        # The shared expert: the graph's `mo.matmul.mxfp6` non-folded path
        # at the tile's rows -- the tiled HMX matmul over the packed grid,
        # with the registration's own b_transposed=True (the [N,K]
        # fixed-grid orientation) -- then the same swiglu leaf and the down
        # projection.
        matmul[
            num_cores=num_cores,
            tile_mode=1,
            b_transposed=True,
            b_mxfp6=True,
        ](
            s_gate_p,
            tile_a,
            _tensor_ptr[DType.uint16](s_gate_w).unsafe_bitcast[Float16](),
            Int32(t),
            Int32(hidden),
            Int32(s_inter),
            ctx,
        )
        matmul[
            num_cores=num_cores,
            tile_mode=1,
            b_transposed=True,
            b_mxfp6=True,
        ](
            s_up_p,
            tile_a,
            _tensor_ptr[DType.uint16](s_up_w).unsafe_bitcast[Float16](),
            Int32(t),
            Int32(hidden),
            Int32(s_inter),
            ctx,
        )
        _m31seg_launch_swiglu[num_cores=num_cores](
            ctx, s_act_p, s_gate_p, s_up_p, t * s_inter
        )
        matmul[
            num_cores=num_cores,
            tile_mode=1,
            b_transposed=True,
            b_mxfp6=True,
        ](
            s_out_p,
            s_act_p,
            _tensor_ptr[DType.uint16](s_down_w).unsafe_bitcast[Float16](),
            Int32(t),
            Int32(s_inter),
            Int32(hidden),
            ctx,
        )
        _m31seg_launch_add[num_cores=num_cores](
            ctx, tile_out, tile_out, s_out_p, t * hidden
        )


@extensibility.register("moe.minimax_m3_moe_segment_fall", DRAGONFLY)
struct MinimaxM3MoeSegmentFall:
    """The MoE segment over any row count, one live output, its working
    regions as mutable graph Buffers: each region is its own QAicBuf, so no
    launch receives two pointers into one descriptor. The op sits on its
    device's side-effect chain."""

    @staticmethod
    def execute[
        num_experts: Int = NUM_EXPERTS,
        top_k: Int = TOP_K,
        routed_scaling_factor: Float32 = ROUTED_SCALING_FACTOR,
        num_cores: Int = DRAGONFLY_NUM_CORES,
    ](
        seg_out: Some[Output & Tensor],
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
        ctx: DeviceContext,
    ) raises:
        """Checks the operands and forwards to `_moeseg_run`; see the module
        docstring for the operands and the row dispatch.

        Parameters:
            num_experts: The routed expert count.
            top_k: The experts each token selects.
            routed_scaling_factor: The renormalized weights' scale.
            num_cores: The NSP cores to launch over.

        Raises:
            Error: If a shape is wrong or a working region is too small for
                the rows.
        """
        comptime assert conforms_to(type_of(seg_out), TileTensorable)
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
        comptime assert type_of(seg_out).dtype == DType.float16
        comptime assert type_of(seg_out).rank == 2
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
        var rows = Int(a.shape()[0].value())
        var hidden = Int(a.shape()[1].value())
        _moeseg_dim[0](seg_out, rows, "seg_out's rows")
        _moeseg_dim[1](seg_out, hidden, "seg_out's width")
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
        _moeseg_run[
            num_experts,
            top_k,
            routed_scaling_factor,
            num_cores,
        ](
            _tensor_ptr[DType.float16](seg_out).as_unsafe_any_origin(),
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
