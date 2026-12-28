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
"""The qwen4_exp hyper-connection site as two custom ops, `qwen4_exp.hc_read`
and `qwen4_exp.hc_write`, each routing decode or prefill by row count in its
launcher (`glm53/kda_layer.mojo::_kda_layer_launch`'s pattern."""

from std.math import ceildiv

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
)

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_core_idx, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..glm53.layer_common import F16Ptr, U8Ptr
from ..mxfp6 import MXFP6_BLOCK_SIZE, MXFP6_NUM_BYTES_PER_CHUNK
from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from .hc_site import (
    HC_DECODE_MAX_ROWS,
    DRAGONFLY_HC_READ_FUSED,
    HcSiteScratch,
    hc_prefill_b_scratch_bytes,
    hc_read_decode_body,
    hc_read_prefill_body,
    hc_write_body,
)
from .layer_arena import prefill_row_class
from .vtcm_map import NORMED_SLOT_BYTES

comptime _HC_CORES: Int = DRAGONFLY_NUM_CORES
comptime _HC_EPS: Float32 = 1e-6
"""`GatedResidual`'s default `eps`; the Python side only routes sites with it."""
comptime _VEC_W: Int = 64
comptime _MXFP6_CHUNK_K: Int = 128
"""K values one MXFP6 chunk covers."""
comptime _COPY_ELEMS: Int = 8192
"""fp16 elements per transfer of the inject copy-out."""


@inline(.never)
def _hc_copy_out(dst: F16Ptr, src: F16Ptr, count: Int):
    """Copies `count` fp16 from the arena to the output on core 0, thread 0,
    through VTCM, by DMA. The bodies' inject region is padded for a block
    read past the last token; the output tensor is not."""
    if Int(npu_core_idx()) != 0 or Int(npu_thread_idx()) != 0:
        return
    var vtcm = VTCMAllocator()
    var buf = vtcm.alloc(_COPY_ELEMS * 2).unsafe_bitcast[Float16]()
    var done = 0
    while done < count:
        var n = min(_COPY_ELEMS, count - done)
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(0),
                src.unsafe_offset(done).unsafe_bitcast[UInt8](),
                UInt32(n * 2),
                buf.unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(0),
                buf.unsafe_bitcast[UInt8](),
                UInt32(n * 2),
                dst.unsafe_offset(done).unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )
        done += n


def qwen4_exp_hc_read_decode_kernel[
    num_cores: Int, mxfp6: Bool
](
    x_out: F16Ptr,
    inject_out: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    arena: U8Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
):
    """Decode read: the GEMV phases, `rows <= HC_DECODE_MAX_ROWS`."""
    var s = HcSiteScratch(0, rows, hidden, hc, lowrank)
    var inject = arena.unsafe_offset(s.inject).unsafe_bitcast[Float16]()
    hc_read_decode_body[num_cores, HC_DECODE_MAX_ROWS, _HC_EPS, mxfp6](
        x_out,
        inject,
        hs,
        norm_w,
        w_down,
        w_up,
        w_inject,
        arena,
        s,
        rows,
        hidden,
        hc,
        lowrank,
    )
    _hc_copy_out(inject_out, inject, rows * hc)


def qwen4_exp_hc_read_prefill_kernel[
    num_cores: Int, mxfp6: Bool
](
    x_out: F16Ptr,
    inject_out: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    arena: U8Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
):
    """Prefill read: HMX low-rank GEMMs over row tiles."""
    var s = HcSiteScratch(0, rows, hidden, hc, lowrank)
    var inject = arena.unsafe_offset(s.inject).unsafe_bitcast[Float16]()
    hc_read_prefill_body[num_cores, _HC_EPS, mxfp6](
        x_out,
        inject,
        hs,
        norm_w,
        w_down,
        w_up,
        w_inject,
        arena,
        s,
        b_scratch,
        rows,
        hidden,
        hc,
        lowrank,
    )
    _hc_copy_out(inject_out, inject, rows * hc)


def qwen4_exp_hc_write_kernel[
    num_cores: Int
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    y: F16Ptr,
    inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
):
    """Write: columns over the workers at decode, tokens at prefill (the body
    branches on `rows`)."""
    hc_write_body[num_cores](out_hs, hs, y, inject, rows, hidden, hc)


@always_inline
def _h(t: Some[Tensor]) -> F16Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Float16]()
    )


@always_inline
def _u8(t: Some[Tensor]) -> U8Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[UInt8]()
    )


@always_inline
def _ho(t: Some[Tensor]) -> F16Ptr:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[Float16]()
    )


def _check_hc_site(
    name: StaticString,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    norm_w: Tuple[Int],
    w_down: Tuple[Int, Int],
    w_up: Tuple[Int, Int],
    w_inject: Tuple[Int, Int],
) raises:
    """Raises unless the operands are one site's: `norm_w [C*H]`,
    `w_down [R, C*H]`, `w_up [C*H, R]`, `w_inject [C, C*H]`."""
    if rows < 1:
        raise Error(name, ": needs at least one row")
    if hidden % _VEC_W != 0 or lowrank % _VEC_W != 0:
        raise Error(name, ": hidden and lowrank must be multiples of ", _VEC_W)
    if hc < 1:
        raise Error(name, ": hc out of range")
    var width = hc * hidden
    if norm_w[0] != width:
        raise Error(name, ": hc_norm weight must be [hc * hidden]")
    if w_down[0] != lowrank or w_down[1] != width:
        raise Error(name, ": W_down must be [lowrank, hc * hidden]")
    if w_up[0] != width or w_up[1] != lowrank:
        raise Error(name, ": W_up must be [hc * hidden, lowrank]")
    if w_inject[0] != hc or w_inject[1] != width:
        raise Error(name, ": W_inject must be [hc, hc * hidden]")


def _hc_read_launch[
    mxfp6: Bool
](
    ctx: DeviceContext,
    mixed: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
) raises:
    """The launcher's route: decode or prefill kernel on the row count."""
    # Prefill sizes by row class: the kernels lay out from `rows`, inside it.
    var cap_rows = rows
    if rows > HC_DECODE_MAX_ROWS:
        cap_rows = prefill_row_class(rows)
    var arena = ctx.enqueue_create_buffer[DType.uint8](
        HcSiteScratch(0, cap_rows, hidden, hc, lowrank).total
    )
    var arena_ptr = arena.unsafe_ptr().as_unsafe_any_origin()
    if rows <= HC_DECODE_MAX_ROWS:
        comptime if DRAGONFLY_HC_READ_FUSED and not mxfp6:
            # The fused body keeps the normed stack in a fixed VTCM slot.
            if rows * hc * hidden * 2 > NORMED_SLOT_BYTES or lowrank % 64 != 0:
                raise Error(
                    "qwen4_exp.hc_read: the fused decode read needs rows * hc"
                    " * hidden * 2 <= NORMED_SLOT_BYTES and lowrank % 64 == 0"
                )
        comptime kernel = qwen4_exp_hc_read_decode_kernel[_HC_CORES, mxfp6]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=_HC_CORES),
            compiled,
            mixed,
            inject,
            hs,
            norm_w,
            w_down,
            w_up,
            w_inject,
            arena_ptr,
            rows,
            hidden,
            hc,
            lowrank,
        )
    else:
        var b_scratch = ctx.enqueue_create_buffer[DType.uint8](
            hc_prefill_b_scratch_bytes(cap_rows, hidden, hc, lowrank, mxfp6)
        )
        comptime kernel = qwen4_exp_hc_read_prefill_kernel[_HC_CORES, mxfp6]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=_HC_CORES),
            compiled,
            mixed,
            inject,
            hs,
            norm_w,
            w_down,
            w_up,
            w_inject,
            arena_ptr,
            b_scratch.unsafe_ptr().as_unsafe_any_origin(),
            rows,
            hidden,
            hc,
            lowrank,
        )
        _ = b_scratch^
    _ = arena^


def _check_hc_outputs(
    name: StaticString,
    rows: Int,
    hidden: Int,
    hc: Int,
    mixed: Tuple[Int, Int],
    inject: Tuple[Int, Int],
) raises:
    if (
        mixed[0] != rows
        or mixed[1] != hidden
        or inject[0] != rows
        or inject[1] != hc
    ):
        raise Error(name, ": outputs must be [T, hidden] and [T, hc]")


@extensibility.register("qwen4_exp.hc_read", DRAGONFLY)
struct Qwen4ExpHcRead:
    """One device's hyper-connection read. Outputs: `mixed [T, hidden]` and
    `inject [T, hc]` (the raw dots, see the module docstring)."""

    @staticmethod
    def execute(
        mixed: Some[Output & Tensor],
        inject: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        norm_w: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        w_up: Some[Input & Tensor],
        w_inject: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.hc_read"
        comptime assert conforms_to(type_of(mixed), TileTensorable)
        comptime assert conforms_to(type_of(inject), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(norm_w), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(w_up), TileTensorable)
        comptime assert conforms_to(type_of(w_inject), TileTensorable)
        comptime assert type_of(mixed).dtype == DType.float16
        comptime assert type_of(mixed).rank == 2
        comptime assert type_of(inject).dtype == DType.float16
        comptime assert type_of(inject).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(norm_w).dtype == DType.float16
        comptime assert type_of(norm_w).rank == 1
        comptime assert type_of(w_down).dtype == DType.float16
        comptime assert type_of(w_down).rank == 2
        comptime assert type_of(w_up).dtype == DType.float16
        comptime assert type_of(w_up).rank == 2
        comptime assert type_of(w_inject).dtype == DType.float16
        comptime assert type_of(w_inject).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var hc = Int(w_inject.shape()[0].value())
        var lowrank = Int(w_down.shape()[0].value())
        var width = Int(hs.shape()[1].value())
        if hc < 1 or width % hc != 0:
            raise Error(name, ": hs width must be a multiple of hc")
        var hidden = width // hc
        _check_hc_site(
            name,
            rows,
            hidden,
            hc,
            lowrank,
            (Int(norm_w.shape()[0].value()),),
            (Int(w_down.shape()[0].value()), Int(w_down.shape()[1].value())),
            (Int(w_up.shape()[0].value()), Int(w_up.shape()[1].value())),
            (
                Int(w_inject.shape()[0].value()),
                Int(w_inject.shape()[1].value()),
            ),
        )
        _check_hc_outputs(
            name,
            rows,
            hidden,
            hc,
            (Int(mixed.shape()[0].value()), Int(mixed.shape()[1].value())),
            (Int(inject.shape()[0].value()), Int(inject.shape()[1].value())),
        )
        _hc_read_launch[False](
            ctx,
            _ho(mixed),
            _ho(inject),
            _h(hs),
            _h(norm_w),
            _u8(w_down),
            _u8(w_up),
            _h(w_inject),
            rows,
            hidden,
            hc,
            lowrank,
        )


@extensibility.register("qwen4_exp.hc_read_mxfp6", DRAGONFLY)
struct Qwen4ExpHcReadMxfp6:
    """`qwen4_exp.hc_read` with `w_down` and `w_up` as MXFP6 fixed grids
    (`uint16`, `matmul.mxfp6`'s operand; the module docstring has their
    shapes). `norm_w`, `w_inject` and the activations stay fp16."""

    @staticmethod
    def execute[
        lowrank: Int,
    ](
        mixed: Some[Output & Tensor],
        inject: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        norm_w: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        w_up: Some[Input & Tensor],
        w_inject: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.hc_read_mxfp6"
        comptime assert conforms_to(type_of(mixed), TileTensorable)
        comptime assert conforms_to(type_of(inject), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(norm_w), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(w_up), TileTensorable)
        comptime assert conforms_to(type_of(w_inject), TileTensorable)
        comptime assert type_of(mixed).dtype == DType.float16
        comptime assert type_of(mixed).rank == 2
        comptime assert type_of(inject).dtype == DType.float16
        comptime assert type_of(inject).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(norm_w).dtype == DType.float16
        comptime assert type_of(norm_w).rank == 1
        comptime assert type_of(w_down).dtype == DType.uint16
        comptime assert type_of(w_down).rank == 2
        comptime assert type_of(w_up).dtype == DType.uint16
        comptime assert type_of(w_up).rank == 2
        comptime assert type_of(w_inject).dtype == DType.float16
        comptime assert type_of(w_inject).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var hc = Int(w_inject.shape()[0].value())
        var width = Int(hs.shape()[1].value())
        if hc < 1 or width % hc != 0:
            raise Error(name, ": hs width must be a multiple of hc")
        var hidden = width // hc
        if rows < 1:
            raise Error(name, ": needs at least one row")
        if hidden % _VEC_W != 0 or lowrank % _VEC_W != 0:
            raise Error(
                name, ": hidden and lowrank must be multiples of ", _VEC_W
            )
        if Int(norm_w.shape()[0].value()) != width:
            raise Error(name, ": hc_norm weight must be [hc * hidden]")
        if Int(w_inject.shape()[1].value()) != width:
            raise Error(name, ": W_inject must be [hc, hc * hidden]")
        # The fixed grid has no natural [N, K] view: check each grid's shape
        # against its (N, K) as `matmul.mxfp6` checks its byte count.
        var down_rows = ceildiv(lowrank, MXFP6_BLOCK_SIZE)
        var down_cols = (
            ceildiv(width, _MXFP6_CHUNK_K) * Int(MXFP6_NUM_BYTES_PER_CHUNK) // 2
        )
        if (
            Int(w_down.shape()[0].value()) != down_rows
            or Int(w_down.shape()[1].value()) != down_cols
        ):
            raise Error(
                name,
                ": W_down must be the MXFP6 grid [",
                down_rows,
                ", ",
                down_cols,
                "] of [lowrank, hc * hidden]",
            )
        var up_rows = ceildiv(width, MXFP6_BLOCK_SIZE)
        var up_cols = (
            ceildiv(lowrank, _MXFP6_CHUNK_K)
            * Int(MXFP6_NUM_BYTES_PER_CHUNK)
            // 2
        )
        if (
            Int(w_up.shape()[0].value()) != up_rows
            or Int(w_up.shape()[1].value()) != up_cols
        ):
            raise Error(
                name,
                ": W_up must be the MXFP6 grid [",
                up_rows,
                ", ",
                up_cols,
                "] of [hc * hidden, lowrank]",
            )
        _check_hc_outputs(
            name,
            rows,
            hidden,
            hc,
            (Int(mixed.shape()[0].value()), Int(mixed.shape()[1].value())),
            (Int(inject.shape()[0].value()), Int(inject.shape()[1].value())),
        )
        _hc_read_launch[True](
            ctx,
            _ho(mixed),
            _ho(inject),
            _h(hs),
            _h(norm_w),
            _u8(w_down),
            _u8(w_up),
            _h(w_inject),
            rows,
            hidden,
            hc,
            lowrank,
        )


@extensibility.register("qwen4_exp.hc_write", DRAGONFLY)
struct Qwen4ExpHcWrite:
    """One device's hyper-connection write: `out [T, hc * hidden] = hs + 2 *
    sigmoid(inject / hc) * y`."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        y: Some[Input & Tensor],
        inject: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.hc_write"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(inject), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(y).dtype == DType.float16
        comptime assert type_of(y).rank == 2
        comptime assert type_of(inject).dtype == DType.float16
        comptime assert type_of(inject).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var hc = Int(inject.shape()[1].value())
        var hidden = Int(y.shape()[1].value())
        if rows < 1 or hc < 1 or hidden % _VEC_W != 0:
            raise Error(name, ": bad shapes")
        if (
            Int(hs.shape()[1].value()) != hc * hidden
            or Int(y.shape()[0].value()) != rows
            or Int(inject.shape()[0].value()) != rows
            or Int(output.shape()[0].value()) != rows
            or Int(output.shape()[1].value()) != hc * hidden
        ):
            raise Error(
                name, ": hs [T, hc*hidden], y [T, hidden], inject [T, hc]"
            )
        comptime kernel = qwen4_exp_hc_write_kernel[_HC_CORES]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=_HC_CORES),
            compiled,
            _ho(output),
            _h(hs),
            _h(y),
            _h(inject),
            rows,
            hidden,
            hc,
        )
