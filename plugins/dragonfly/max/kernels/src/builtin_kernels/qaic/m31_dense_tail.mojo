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
"""M3.1's dense MLP with the FFN allreduce, residual add and next-layer norm.

The dense layers (0-2) run `gate_proj`, `up_proj`, the SwiGLU-oai
elementwise and the row-parallel `down_proj` as separate graph dispatches,
then `mo.composite.distributed.allreduce_add_rms_norm_quant_fp8` (a qshmem
allreduce plus `residual_add_rms_norm_kernel`). This op runs all of it and
writes the composite's two outputs, the updated residual stream and the
normed hidden, the way `moe.minimax_m3_moe_segment_tail` does for the MoE
layers.

At one row the whole sublayer is one launch per rank: the MoE segment's
shared-expert phases at the dense width (the gate and up `gemv_mxfp6`
frames, the scalar SwiGLU-oai leaf, the down `gemv_mxfp6` frame), then the
tail of `m31_moe_segment_tail1_kernel` (NSP0's qshmem 1-stage allreduce in
place on the partial, then `residual_add_rms_norm_kernel`). Every phase is
the kernel the graph's own dispatch runs at that shape, so the bits match;
the leaf stands in for the graph's fused SwiGLU kernel, which runs its
scalar body throughout at one row (see `_dense_swiglu_graph`).

Past one row the op runs the same kernels the graph lowers to, as their
own launches: `matmul.mxfp6`'s routing (the batched GEMV band, then the
tiled HMX matmul), the graph's own fused SwiGLU elementwise body (see
`_dense_swiglu_graph`), the composite's qshmem allreduce and
`residual_add_rms_norm`. When the regions hold fewer rows than the step,
the MLP kernels run once per tile of the rows they hold, so an 8192-row
step at 1024-row regions issues the MLP chain 8 times.

The three intermediates live in the MoE segment's `r_gate`, `r_up` and
`r_act` regions: graph Buffers allocated once at load and idle between MoE
layers, so the op needs no per-execution scratch.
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


from std.math import min
from std.sys import simd_width_of, size_of
from std.utils.index import IndexList

from layout import Coord, coord_to_index_list
from max.algorithm import elementwise
from nn.activations import gelu_quick

from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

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
from .gemv_mxfp6 import MXFP6_GEMV_WIN_CHUNKS, gemv_mxfp6_kernel
from .m31_moe_segment import (
    _LIMIT,
    _m31seg_swiglu_rows_phase,
    _m31seg_sync_hvx,
)
from .m31_moe_segment_tail import _moetail_allreduce_rank, _vp
from .matmul import matmul
from .qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_require_pow2,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage_kernel,
)
from .rms_norm import residual_add_rms_norm, residual_add_rms_norm_kernel
from .utils import DRAGONFLY_NUM_CORES, global_barrier


@inline(.never)
def m31_dense_tail1_kernel[
    num_cores: Int,
    hidden: Int,
    inter: Int,
    epsilon: Float32,
    weight_offset: Scalar[.float16],
](
    res_out: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_out: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    up_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    down_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    g: Pointer[Float16, MutUnsafeAnyOrigin],
    u: Pointer[Float16, MutUnsafeAnyOrigin],
    act: Pointer[Float16, MutUnsafeAnyOrigin],
    ri: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    qsh_data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    qsh_tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    qsh_signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """One decode row's dense MLP plus the composite it replaces.

    Args:
        res_out: `[1, hidden]`: the down projection's partial, reduced in
            place across the ranks, then the updated residual stream.
        norm_out: `[1, hidden]`, the next layer's normed hidden.
        A: The post-attention normed hidden, `[1, hidden]`.
        gate_w: The gate projection's packed MXFP6 grid, `[inter, hidden]`
            logical.
        up_w: The up projection's packed MXFP6 grid, `[inter, hidden]`
            logical.
        down_w: The down projection's packed MXFP6 grid, `[hidden, inter]`
            logical.
        g: `[inter]` DDR intermediate, the gate projection.
        u: `[inter]` DDR intermediate, the up projection.
        act: `[inter]` DDR intermediate, the gated activation.
        ri: The residual input.
        gamma: The next layer's norm weight.
        qsh_data: This rank's qshmem symmetric data region.
        qsh_tcm: This rank's qshmem VTCM scratch.
        qsh_signals: This rank's qshmem signal words.
    """
    gemv_mxfp6_kernel[num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS](
        g, A, gate_w, hidden, inter
    )
    _m31seg_sync_hvx()
    gemv_mxfp6_kernel[num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS](
        u, A, up_w, hidden, inter
    )
    _m31seg_sync_hvx()
    global_barrier[num_cores]()
    _m31seg_swiglu_rows_phase(act, g, u, inter)
    global_barrier[num_cores]()
    gemv_mxfp6_kernel[num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS](
        res_out, act, down_w, inter, hidden
    )
    _m31seg_sync_hvx()

    # The qshmem device APIs are NSP0-only, so every core's slice of the
    # partial must land before NSP0 reduces it.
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
        1,
        hidden,
        epsilon,
        weight_offset,
    )


comptime _D1_NOPS = 11
comptime _D1_NARGS = _D1_NOPS + 3


def m31_dense_tail1_rank[
    num_cores: Int,
    hidden: Int,
    inter: Int,
    epsilon: Float32,
](
    ctx: DeviceContext,
    op_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], _D1_NOPS],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """Enqueues one rank's dense tail1 launch through the explicit JIT-args
    path, `m31_moe_segment_tail1_rank`'s form: the op buffers map at their
    full lookup extents, the qshmem regions after them, and
    every scalar is comptime."""
    _ar_require_pow2["m31_dense_tail1_rank"](Int(n_ranks))
    comptime fn_ = m31_dense_tail1_kernel[
        num_cores=num_cores,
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
        UInt32(hidden * size_of[Float16]()),
        already_drained=False,
        site="m31_dense_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )

    comptime _JB = Tuple[QAicBuf, UInt64, UInt64]
    var jbs = List[_JB](capacity=_D1_NOPS)
    for i in range(_D1_NOPS):
        jbs.append(qaic_get_jit_buffer(ctx, op_ptrs[i]))

    var one = List(
        length=_D1_NARGS,
        fill=_ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    for i in range(_D1_NOPS):
        var jb = jbs[i]
        one[i] = _ar_desc(
            jb[0], jb[1], jb[2] - jb[1], QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
    one[_D1_NOPS] = _ar_desc(
        data_buf, UInt64(0), _AR_DATA_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    one[_D1_NOPS + 1] = _ar_desc(
        tcm_buf, UInt64(0), _AR_TCM_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    var descs = List(
        length=_D1_NARGS * num_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % _D1_NARGS
        ],
    )
    qaic_launch[fn_](
        ctx,
        descs.unsafe_ptr(),
        _D1_NARGS,
        num_cores,
        UInt32(NPU_ALL_THREADS),
    )


# The width the graph's fused SwiGLU elementwise kernel runs at: the widest
# of f32's and f16's on the device, as `get_simd_width_for_dtypes` picks it.
comptime _DENSE_EW_WIDTH = max(
    simd_width_of[DType.float32, target=default_qaic_accelerator()](),
    simd_width_of[DType.float16, target=default_qaic_accelerator()](),
)


@__allow_legacy_any_origin_fields
def _dense_swiglu_graph(
    ctx: DeviceContext,
    act: Pointer[Float16, MutUnsafeAnyOrigin],
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    up: Pointer[Float16, MutUnsafeAnyOrigin],
    rows: Int,
    inter: Int,
) raises:
    """Launches the graph's own fused SwiGLU-oai kernel body over
    `[rows, inter]`: the chain the graph compiler emits for `swiglu_oai`
    (`gate_c * sigmoid(gate_c * alpha)` rewritten to `mo.gelu_quick`), at
    the fused kernel's SIMD width, through the same rank-2 `elementwise`.

    The segment's SwiGLU leaf is bit-identical to the scalar body only.
    Past one row the graph's kernel runs most elements through its
    64-lane vector body (vector fp16<->f32 conversions, vector exp and
    divide), whose bits differ from the scalar body's: with the leaf in
    its place, about 2% of each dense layer's output elements changed at
    1024 rows. At one row each of the 64 HVX workers gets 24 of the
    shard's 1536 elements, less than a vector, so the graph's kernel runs
    the scalar body throughout, which the leaf matches.
    """

    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var act, var gate, var up, var inter}:
        var idx = rebind[IndexList[2]](coord_to_index_list(coord))
        var off = idx[0] * inter + idx[1]
        var g = gate.unsafe_load[width=width](off).cast[.float32]()
        var gelu = gelu_quick(min(g, SIMD[.float32, width](_LIMIT)))
        var u = up.unsafe_load[width=width](off).cast[.float32]()
        var up1 = max(
            min(u, SIMD[.float32, width](_LIMIT)),
            SIMD[.float32, width](-_LIMIT),
        ) + SIMD[.float32, width](1.0)
        act.unsafe_store[width=width](off, (gelu * up1).cast[.float16]())

    elementwise[simd_width=_DENSE_EW_WIDTH](body, Coord(rows, inter), ctx)


@extensibility.register("mlp.minimax_m3_dense_tail", DRAGONFLY)
struct MinimaxM3DenseTail:
    """The dense MLP, the FFN allreduce, the residual add and the next
    layer's RMSNorm as one op; see the module docstring.

    Operands: the normed hidden, the three packed MXFP6 grids, the three
    scratch regions (the MoE segment's `r_gate`, `r_up`, `r_act`), the
    residual input and the next layer's norm weight. The two outputs are
    the composite's: the updated residual stream and the normed hidden.
    """

    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
        hidden: Int,
        inter: Int,
        num_cores: Int = DRAGONFLY_NUM_CORES,
        epsilon: Float32 = 1e-6,
    ](
        res_out: Some[Output & Tensor],
        norm_out: Some[Output & Tensor],
        a: Some[Input & Tensor],
        gate_w: Some[Input & Tensor],
        up_w: Some[Input & Tensor],
        down_w: Some[Input & Tensor],
        g_t: Some[MutableInput & Tensor],
        u_t: Some[MutableInput & Tensor],
        act_t: Some[MutableInput & Tensor],
        ri: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Runs the dense MLP and the composite's steps; see the module
        docstring for the row dispatch.

        Raises:
            Error: Without qshmem, on a shape disagreement, or on scratch
                regions too small for the rows.
        """
        comptime assert conforms_to(type_of(res_out), TileTensorable)
        comptime assert conforms_to(type_of(norm_out), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(gate_w), TileTensorable)
        comptime assert conforms_to(type_of(up_w), TileTensorable)
        comptime assert conforms_to(type_of(down_w), TileTensorable)
        comptime assert conforms_to(type_of(g_t), TileTensorable)
        comptime assert conforms_to(type_of(u_t), TileTensorable)
        comptime assert conforms_to(type_of(act_t), TileTensorable)
        comptime assert conforms_to(type_of(ri), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert type_of(res_out).dtype == DType.float16
        comptime assert type_of(res_out).rank == 2
        comptime assert type_of(norm_out).dtype == DType.float16
        comptime assert type_of(norm_out).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(gate_w).dtype == DType.uint16
        comptime assert type_of(gate_w).rank == 2
        comptime assert type_of(up_w).dtype == DType.uint16
        comptime assert type_of(up_w).rank == 2
        comptime assert type_of(down_w).dtype == DType.uint16
        comptime assert type_of(down_w).rank == 2
        comptime assert type_of(g_t).dtype == DType.float16
        comptime assert type_of(g_t).rank == 1
        comptime assert type_of(u_t).dtype == DType.float16
        comptime assert type_of(u_t).rank == 1
        comptime assert type_of(act_t).dtype == DType.float16
        comptime assert type_of(act_t).rank == 1
        comptime assert type_of(ri).dtype == DType.float16
        comptime assert type_of(ri).rank == 2
        comptime assert type_of(gamma).dtype == DType.float16
        comptime assert type_of(gamma).rank == 1
        comptime if ctx.target.is_cpu():
            raise Error(
                "minimax_m3_dense_tail: unsupported target ",
                ctx.target.device_kind_label(),
            )
        if not qshmem_enabled(ctx):
            raise Error(
                "minimax_m3_dense_tail needs qshmem, which every M3.1"
                " collective runs on"
            )
        var rows = Int(a.shape()[0].value())
        if rows < 1:
            raise Error("minimax_m3_dense_tail: rows must be positive")
        if (
            Int(a.shape()[1].value()) != hidden
            or Int(ri.shape()[1].value()) != hidden
        ):
            raise Error("minimax_m3_dense_tail: hidden must be ", hidden)
        # The regions may hold fewer rows than the step: the multi-row path
        # then runs the MLP in tiles of the rows they hold.
        var tile_rows = rows
        for n in [
            Int(g_t.shape()[0].value()),
            Int(u_t.shape()[0].value()),
            Int(act_t.shape()[0].value()),
        ]:
            tile_rows = min(tile_rows, n // inter)
        if tile_rows < 1:
            raise Error(
                "minimax_m3_dense_tail: a scratch region holds no whole",
                " row of ",
                inter,
                " elements",
            )

        if rows == 1:
            var ops: Array[MutPointer[NoneType, MutAnyOrigin], _D1_NOPS] = [
                _vp(_tensor_ptr[DType.float16](res_out)),
                _vp(_tensor_ptr[DType.float16](norm_out)),
                _vp(_tensor_ptr[DType.float16](a)),
                _vp(_tensor_ptr[DType.uint16](gate_w)),
                _vp(_tensor_ptr[DType.uint16](up_w)),
                _vp(_tensor_ptr[DType.uint16](down_w)),
                _vp(_tensor_ptr[DType.float16](g_t)),
                _vp(_tensor_ptr[DType.float16](u_t)),
                _vp(_tensor_ptr[DType.float16](act_t)),
                _vp(_tensor_ptr[DType.float16](ri)),
                _vp(_tensor_ptr[DType.float16](gamma)),
            ]
            m31_dense_tail1_rank[
                num_cores=num_cores,
                hidden=hidden,
                inter=inter,
                epsilon=epsilon,
            ](ctx, ops, UInt32(rank_id), UInt32(num_ranks))
            return

        var res_p = _tensor_ptr[DType.float16](res_out).as_unsafe_any_origin()
        var a_p = (
            _tensor_ptr[DType.float16](a)
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )
        var g_p = _tensor_ptr[DType.float16](g_t).as_unsafe_any_origin()
        var u_p = _tensor_ptr[DType.float16](u_t).as_unsafe_any_origin()
        var act_p = _tensor_ptr[DType.float16](act_t).as_unsafe_any_origin()
        for r0 in range(0, rows, tile_rows):
            var t = min(tile_rows, rows - r0)
            var tile_a = a_p.unsafe_offset(r0 * hidden)
            var tile_res = res_p.unsafe_offset(r0 * hidden)
            # `matmul.mxfp6`'s unfolded route: the batched GEMV band, else
            # the tiled HMX matmul over the [N, K] packed grid.
            matmul[
                num_cores=num_cores,
                tile_mode=1,
                b_transposed=True,
                b_mxfp6=True,
            ](
                g_p,
                tile_a,
                _tensor_ptr[DType.uint16](gate_w)
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Float16]()
                .as_unsafe_any_origin(),
                Int32(t),
                Int32(hidden),
                Int32(inter),
                ctx,
            )
            matmul[
                num_cores=num_cores,
                tile_mode=1,
                b_transposed=True,
                b_mxfp6=True,
            ](
                u_p,
                tile_a,
                _tensor_ptr[DType.uint16](up_w)
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Float16]()
                .as_unsafe_any_origin(),
                Int32(t),
                Int32(hidden),
                Int32(inter),
                ctx,
            )
            _dense_swiglu_graph(ctx, act_p, g_p, u_p, t, inter)
            matmul[
                num_cores=num_cores,
                tile_mode=1,
                b_transposed=True,
                b_mxfp6=True,
            ](
                tile_res,
                act_p,
                _tensor_ptr[DType.uint16](down_w)
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Float16]()
                .as_unsafe_any_origin(),
                Int32(t),
                Int32(inter),
                Int32(hidden),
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
