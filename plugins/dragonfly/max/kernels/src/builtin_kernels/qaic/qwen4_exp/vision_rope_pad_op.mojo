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
"""The vision tower's RoPE and head padding in one launch, for q, k and v
together (they share no data dependency)."""

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
)

from std.math import align_up

from max.gpu.host import DeviceContext
from qaic_max import NPUExecutionConfiguration
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..glm53.common import NUM_COMPUTE_THREADS
from ..glm53.layer_common import F16Ptr
from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps

comptime _CORES: Int = DRAGONFLY_NUM_CORES
comptime _VEC_W: Int = 64
"""HVX fp16 lanes: a 128-byte vector over 2-byte values."""
comptime _MAX_DMA_BYTES: Int = 65535
"""A 2-D DMA descriptor's width and stride fields are 16 bits."""


@inline(.always)
def _wait(handle: UInt32):
    _ = DMAOps.wait(handle)


@inline(.always)
def _kv_row_off(r: Int, page: Int, row_elems: Int) -> Int:
    """Element offset of row `r` from the K (or V) base: flat when `page` is
    0, else page `r // page` of `[pages, 2, page]` rows (V base = K + page)."""
    if page == 0:
        return r * row_elems
    return ((r // page) * 2 * page + r % page) * row_elems


@inline(.always)
def _scatter_heads(
    tid: UInt32,
    src: F16Ptr,
    dst: F16Ptr,
    zeros: F16Ptr,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
):
    """One row's `heads` contiguous `head_dim` runs of `src` to `dst`'s
    `pad_w`-strided heads, and zeros into each head's pad."""
    var data = DMAOps.submit_2d_unsafe(
        tid,
        src.unsafe_bitcast[UInt8](),
        dst.unsafe_bitcast[UInt8](),
        UInt32(heads),
        UInt32(head_dim * 2),
        UInt32(pad_w * 2),
        UInt32(head_dim * 2),
        True,
        0,
    )
    if pad_w > head_dim:
        var pad = DMAOps.submit_2d_unsafe(
            tid,
            zeros.unsafe_bitcast[UInt8](),
            dst.unsafe_offset(head_dim).unsafe_bitcast[UInt8](),
            UInt32(heads),
            UInt32((pad_w - head_dim) * 2),
            UInt32(pad_w * 2),
            UInt32((pad_w - head_dim) * 2),
            True,
            0,
        )
        _wait(pad)
    _wait(data)


@inline(.always)
def _rope_row(
    dst: F16Ptr, x: F16Ptr, x_rot: F16Ptr, cos: F16Ptr, sin: F16Ptr, n: Int
):
    """`dst = x * cos + x_rot * sin` over `n` values, fp32 inside."""
    var i = 0
    while i + _VEC_W <= n:
        var c = cos.unsafe_load[width=_VEC_W](i).cast[.float32]()
        var s = sin.unsafe_load[width=_VEC_W](i).cast[.float32]()
        var a = x.unsafe_load[width=_VEC_W](i).cast[.float32]()
        var b = x_rot.unsafe_load[width=_VEC_W](i).cast[.float32]()
        dst.unsafe_store[width=_VEC_W](i, (a * c + b * s).cast[.float16]())
        i += _VEC_W
    while i < n:
        var v = Float32(x.unsafe_offset(i)[]) * Float32(
            cos.unsafe_offset(i)[]
        ) + Float32(x_rot.unsafe_offset(i)[]) * Float32(sin.unsafe_offset(i)[])
        dst.unsafe_offset(i)[] = Float16(v)
        i += 1


def qwen4_exp_vision_rope_pad_kernel[
    packed_kv: Bool
](
    q_out: F16Ptr,
    a_out: F16Ptr,
    b_out: F16Ptr,
    qkv: F16Ptr,
    cos: F16Ptr,
    sin: F16Ptr,
    rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
    page: Int,
):
    """`a_out`/`b_out` are `k_pad`/`v_pad` (`packed_kv=False`) or `kv` and an
    unused pointer (`packed_kv=True`); `page` > 0 pages K/V rows."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(_CORES, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var width = heads * head_dim
    var pad = (pad_w - head_dim) * heads
    var in_bytes = align_up(5 * width * 2, HVX_VECTOR_SIZE)
    var cs_bytes = align_up(width * 2, HVX_VECTOR_SIZE)
    var zero_bytes = align_up(max(pad, 1) * 2, HVX_VECTOR_SIZE)
    var per_thread = in_bytes + 4 * cs_bytes + zero_bytes
    var vtcm = VTCMAllocator()
    var base = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var row_in = base.unsafe_bitcast[Float16]()
    var cos_v = base.unsafe_offset(in_bytes).unsafe_bitcast[Float16]()
    var sin_v = base.unsafe_offset(in_bytes + cs_bytes).unsafe_bitcast[
        Float16
    ]()
    var q_v = base.unsafe_offset(in_bytes + 2 * cs_bytes).unsafe_bitcast[
        Float16
    ]()
    var k_v = base.unsafe_offset(in_bytes + 3 * cs_bytes).unsafe_bitcast[
        Float16
    ]()
    var zeros = base.unsafe_offset(in_bytes + 4 * cs_bytes).unsafe_bitcast[
        Float16
    ]()
    for i in range(pad):
        zeros.unsafe_offset(i)[] = Float16(0)

    var t = UInt32(tid)
    var first = Int(npu_core_idx()) + cores * tid
    for r in range(first, rows, workers):
        var h_in = DMAOps.submit_linear_copy(
            t,
            qkv.unsafe_offset(r * 5 * width).unsafe_bitcast[UInt8](),
            5 * width * 2,
            row_in.unsafe_bitcast[UInt8](),
            0,
        )
        var h_cos = DMAOps.submit_linear_copy(
            t,
            cos.unsafe_offset(r * width).unsafe_bitcast[UInt8](),
            width * 2,
            cos_v.unsafe_bitcast[UInt8](),
            0,
        )
        var h_sin = DMAOps.submit_linear_copy(
            t,
            sin.unsafe_offset(r * width).unsafe_bitcast[UInt8](),
            width * 2,
            sin_v.unsafe_bitcast[UInt8](),
            0,
        )
        _wait(h_in)
        _wait(h_cos)
        _wait(h_sin)
        _rope_row(
            q_v,
            row_in,
            row_in.unsafe_offset(3 * width),
            cos_v,
            sin_v,
            width,
        )
        _rope_row(
            k_v,
            row_in.unsafe_offset(width),
            row_in.unsafe_offset(4 * width),
            cos_v,
            sin_v,
            width,
        )
        _scatter_heads(
            t,
            q_v,
            q_out.unsafe_offset(r * heads * pad_w),
            zeros,
            heads,
            head_dim,
            pad_w,
        )
        comptime if packed_kv:
            var kv_row = a_out.unsafe_offset(r * 2 * width)
            var h_k = DMAOps.submit_linear_copy(
                t,
                k_v.unsafe_bitcast[UInt8](),
                width * 2,
                kv_row.unsafe_bitcast[UInt8](),
                0,
            )
            var h_v = DMAOps.submit_linear_copy(
                t,
                row_in.unsafe_offset(2 * width).unsafe_bitcast[UInt8](),
                width * 2,
                kv_row.unsafe_offset(width).unsafe_bitcast[UInt8](),
                0,
            )
            _wait(h_k)
            _wait(h_v)
        else:
            _scatter_heads(
                t,
                k_v,
                a_out.unsafe_offset(_kv_row_off(r, page, heads * pad_w)),
                zeros,
                heads,
                head_dim,
                pad_w,
            )
            _scatter_heads(
                t,
                row_in.unsafe_offset(2 * width),
                b_out.unsafe_offset(_kv_row_off(r, page, heads * pad_w)),
                zeros,
                heads,
                head_dim,
                pad_w,
            )


def qwen4_exp_vision_kv_pad_kernel(
    k_out: F16Ptr,
    v_out: F16Ptr,
    kv: F16Ptr,
    rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
    page: Int,
):
    """Whole rows per worker: `kv` row in, `k` and `v` scattered and padded;
    `page` > 0 pages the K/V rows."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(_CORES, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var width = heads * head_dim
    var pad = (pad_w - head_dim) * heads
    var in_bytes = align_up(2 * width * 2, HVX_VECTOR_SIZE)
    var zero_bytes = align_up(max(pad, 1) * 2, HVX_VECTOR_SIZE)
    var per_thread = in_bytes + zero_bytes
    var vtcm = VTCMAllocator()
    var base = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var row_in = base.unsafe_bitcast[Float16]()
    var zeros = base.unsafe_offset(in_bytes).unsafe_bitcast[Float16]()
    for i in range(pad):
        zeros.unsafe_offset(i)[] = Float16(0)
    var t = UInt32(tid)
    var first = Int(npu_core_idx()) + cores * tid
    for r in range(first, rows, workers):
        _wait(
            DMAOps.submit_linear_copy(
                t,
                kv.unsafe_offset(r * 2 * width).unsafe_bitcast[UInt8](),
                2 * width * 2,
                row_in.unsafe_bitcast[UInt8](),
                0,
            )
        )
        _scatter_heads(
            t,
            row_in,
            k_out.unsafe_offset(_kv_row_off(r, page, heads * pad_w)),
            zeros,
            heads,
            head_dim,
            pad_w,
        )
        _scatter_heads(
            t,
            row_in.unsafe_offset(width),
            v_out.unsafe_offset(_kv_row_off(r, page, heads * pad_w)),
            zeros,
            heads,
            head_dim,
            pad_w,
        )


def qwen4_exp_vision_kv_tail_kernel(
    kv: F16Ptr, rows: Int, total_rows: Int, page: Int, row_elems: Int
):
    """Zeros rows `[rows, total_rows)` of the paged K and V blocks (V is
    `page` rows after K in each page), `row_elems` values per row."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(_CORES, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var row_bytes = align_up(row_elems * 2, HVX_VECTOR_SIZE)
    var vtcm = VTCMAllocator()
    var zeros = (
        vtcm.alloc(NUM_COMPUTE_THREADS * row_bytes)
        .unsafe_offset(tid * row_bytes)
        .unsafe_bitcast[Float16]()
    )
    for i in range(row_elems):
        zeros.unsafe_offset(i)[] = Float16(0)
    var t = UInt32(tid)
    var first = Int(npu_core_idx()) + cores * tid
    for r in range(rows + first, total_rows, workers):
        var k_off = _kv_row_off(r, page, row_elems)
        var h_k = DMAOps.submit_linear_copy(
            t,
            zeros.unsafe_bitcast[UInt8](),
            row_elems * 2,
            kv.unsafe_offset(k_off).unsafe_bitcast[UInt8](),
            0,
        )
        var h_v = DMAOps.submit_linear_copy(
            t,
            zeros.unsafe_bitcast[UInt8](),
            row_elems * 2,
            kv.unsafe_offset(k_off + page * row_elems).unsafe_bitcast[UInt8](),
            0,
        )
        _wait(h_k)
        _wait(h_v)


def _zero_page_tail(
    name: StaticString,
    ctx: DeviceContext,
    kv: F16Ptr,
    rows: Int,
    page: Int,
    num_pages: Int,
    row_elems: Int,
) raises:
    var total_rows = page * num_pages
    if total_rows < rows:
        raise Error(name, ": the pages hold fewer rows than the sequence")
    if row_elems * 2 > _MAX_DMA_BYTES:
        raise Error(name, ": a K/V row exceeds one DMA")
    if total_rows == rows:
        return
    comptime kernel = qwen4_exp_vision_kv_tail_kernel
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=_CORES),
        compiled,
        kv,
        rows,
        total_rows,
        page,
        row_elems,
    )


def _check_and_launch[
    packed_kv: Bool
](
    name: StaticString,
    ctx: DeviceContext,
    q_out: F16Ptr,
    a_out: F16Ptr,
    b_out: F16Ptr,
    qkv: F16Ptr,
    cos: F16Ptr,
    sin: F16Ptr,
    rows: Int,
    heads: Int,
    head_dim: Int,
    pad_w: Int,
    page: Int,
) raises:
    if pad_w < head_dim or pad_w * 2 > _MAX_DMA_BYTES:
        raise Error(name, ": pad width must be in [head_dim, 32767]")
    comptime kernel = qwen4_exp_vision_rope_pad_kernel[packed_kv]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=_CORES),
        compiled,
        q_out,
        a_out,
        b_out,
        qkv,
        cos,
        sin,
        rows,
        heads,
        head_dim,
        pad_w,
        page,
    )


@extensibility.register("qwen4_exp.vision_rope_pad", DRAGONFLY)
struct Qwen4ExpVisionRopePad:
    """Operands: `qkv` (rows, 5H), `cos`/`sin` (rows, H) fp16; outputs
    `q_pad`, `k_pad`, `v_pad` (rows, heads, pad_w) fp16."""

    @staticmethod
    def execute(
        q_pad: Some[Output & Tensor],
        k_pad: Some[Output & Tensor],
        v_pad: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        cos: Some[Input & Tensor],
        sin: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.vision_rope_pad"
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
        var rows = Int(q_pad.shape()[0].value())
        var heads = Int(q_pad.shape()[1].value())
        var pad_w = Int(q_pad.shape()[2].value())
        var width = Int(cos.shape()[1].value())
        if heads < 1 or width % heads != 0:
            raise Error(name, ": cos width must be heads * head_dim")
        if (
            Int(qkv.shape()[0].value()) != rows
            or Int(qkv.shape()[1].value()) != 5 * width
            or Int(cos.shape()[0].value()) != rows
            or Int(sin.shape()[0].value()) != rows
            or Int(sin.shape()[1].value()) != width
        ):
            raise Error(name, ": qkv must be [rows, 5H], cos/sin [rows, H]")
        if (
            Int(k_pad.shape()[0].value()) != rows
            or Int(k_pad.shape()[1].value()) != heads
            or Int(k_pad.shape()[2].value()) != pad_w
            or Int(v_pad.shape()[0].value()) != rows
            or Int(v_pad.shape()[1].value()) != heads
            or Int(v_pad.shape()[2].value()) != pad_w
        ):
            raise Error(name, ": q_pad, k_pad and v_pad shapes must match")
        _check_and_launch[False](
            name,
            ctx,
            q_pad.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            k_pad.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            v_pad.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            qkv.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            cos.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            sin.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            rows,
            heads,
            width // heads,
            pad_w,
            0,
        )


@extensibility.register("qwen4_exp.vision_rope_kv", DRAGONFLY)
struct Qwen4ExpVisionRopeKv:
    """Operands as `qwen4_exp.vision_rope_pad`; outputs `q_pad` (rows,
    heads, pad_w) and `kv` (rows, 2H) = `[rope(k); v]`."""

    @staticmethod
    def execute(
        q_pad: Some[Output & Tensor],
        kv: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        cos: Some[Input & Tensor],
        sin: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.vision_rope_kv"
        comptime assert conforms_to(type_of(q_pad), TileTensorable)
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(cos), TileTensorable)
        comptime assert conforms_to(type_of(sin), TileTensorable)
        comptime assert type_of(q_pad).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(cos).rank == 2
        comptime assert type_of(sin).rank == 2
        comptime assert type_of(q_pad).dtype == DType.float16
        comptime assert type_of(kv).dtype == DType.float16
        comptime assert type_of(qkv).dtype == DType.float16
        comptime assert type_of(cos).dtype == DType.float16
        comptime assert type_of(sin).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var rows = Int(q_pad.shape()[0].value())
        var heads = Int(q_pad.shape()[1].value())
        var pad_w = Int(q_pad.shape()[2].value())
        var width = Int(cos.shape()[1].value())
        if heads < 1 or width % heads != 0:
            raise Error(name, ": cos width must be heads * head_dim")
        if (
            Int(qkv.shape()[0].value()) != rows
            or Int(qkv.shape()[1].value()) != 5 * width
            or Int(cos.shape()[0].value()) != rows
            or Int(sin.shape()[0].value()) != rows
            or Int(sin.shape()[1].value()) != width
        ):
            raise Error(name, ": qkv must be [rows, 5H], cos/sin [rows, H]")
        if (
            Int(kv.shape()[0].value()) != rows
            or Int(kv.shape()[1].value()) != 2 * width
        ):
            raise Error(name, ": kv must be [rows, 2H]")
        var kv_ptr = (
            kv.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16]()
        )
        _check_and_launch[True](
            name,
            ctx,
            q_pad.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            kv_ptr,
            kv_ptr,
            qkv.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            cos.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            sin.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            rows,
            heads,
            width // heads,
            pad_w,
            0,
        )


@extensibility.register("qwen4_exp.vision_kv_pad", DRAGONFLY)
struct Qwen4ExpVisionKvPad:
    """Operand `kv` (rows, 2H) fp16; outputs `k_pad`, `v_pad` (rows, heads,
    pad_w) fp16, `H = heads * head_dim`."""

    @staticmethod
    def execute(
        k_pad: Some[Output & Tensor],
        v_pad: Some[Output & Tensor],
        kv: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.vision_kv_pad"
        comptime assert conforms_to(type_of(k_pad), TileTensorable)
        comptime assert conforms_to(type_of(v_pad), TileTensorable)
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert type_of(k_pad).rank == 3
        comptime assert type_of(v_pad).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(k_pad).dtype == DType.float16
        comptime assert type_of(v_pad).dtype == DType.float16
        comptime assert type_of(kv).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var rows = Int(k_pad.shape()[0].value())
        var heads = Int(k_pad.shape()[1].value())
        var pad_w = Int(k_pad.shape()[2].value())
        var width = Int(kv.shape()[1].value()) // 2
        if (
            heads < 1
            or width % heads != 0
            or Int(kv.shape()[1].value()) != 2 * width
        ):
            raise Error(name, ": kv must be [rows, 2 * heads * head_dim]")
        var head_dim = width // heads
        if (
            Int(kv.shape()[0].value()) != rows
            or Int(v_pad.shape()[0].value()) != rows
            or Int(v_pad.shape()[1].value()) != heads
            or Int(v_pad.shape()[2].value()) != pad_w
        ):
            raise Error(name, ": k_pad and v_pad must be [rows, heads, pad_w]")
        if pad_w < head_dim or pad_w * 2 > _MAX_DMA_BYTES:
            raise Error(name, ": pad width must be in [head_dim, 32767]")
        comptime kernel = qwen4_exp_vision_kv_pad_kernel
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=_CORES),
            compiled,
            k_pad.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            v_pad.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            kv.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            rows,
            heads,
            head_dim,
            pad_w,
            0,
        )
