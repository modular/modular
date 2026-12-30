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
"""`moe.gemma4_moe_tail`: a Gemma4 MoE layer's tail as one launch.

After the feed-forward side's allreduce a layer ends with four norms, an
add and a scale, each its own dispatch on the unfused graph:

```text
a      = rms_norm(mlp, gamma_mlp)          post_feedforward_layernorm_1
b      = rms_norm(moe, gamma_moe)          post_feedforward_layernorm_2
h      = a + b
r      = layer_scalar * (residual + rms_norm(h, gamma_post))
normed = rms_norm(r, gamma_next)           the next layer's input_layernorm
```

Every value depends only on its own row, so the chain is row-local: rows
are dealt across cores and across a core's HVX threads, and each thread
walks its rows through the chain in VTCM with no barrier between steps.
The arithmetic is `RMSNorm2Pass`'s, the same code `mo.composite.reduce.rms_norm`
and `norm.rms_norm_fused_residual_scale_norm` run, with the add
rounded to fp16 as `mo.add` rounds it, so the result is bit-identical to
the unfused chain (`test_gemma4_moe_tail.mojo`).

`mlp` and `moe` are read through one row stride, so they may be the two
halves of a single `[rows, 2 * length]` tensor (the fused feed-forward
op's output after one allreduce) or two separate `[rows, length]`
tensors. The last layer has no next input norm: with `next_norm` off the
final norm is skipped and `normed` is left unwritten.

`Gemma4MoeTailOp` and `Gemma4MoeTailCatOp` register both forms as
declarative ops, so that a graph blob can run the tail between a layer's
feed-forward side and the next layer's attention.
"""

from std.math import ceildiv
from std.sys import size_of
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.utils import StaticTuple

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import (
    sync_hvx_threads,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .declarative import LaunchConfig, _num_cores, _rows_and_length
from .rms_norm import DMA_THREAD, NUM_COMPUTE_THREADS, RMSNorm2Pass
from .topk import _core_row_range
from .utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps


@inline(.always)
def _tail_rows[
    dtype: DType, //, multiply_before_cast: Bool, next_norm: Bool
](
    normed_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    r_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    moe_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ri_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    h_vtcm: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_next: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scale: Scalar[dtype=dtype],
    rows: Int,
    length: Int,
    thread_id: UInt32,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post: Float32,
    eps_next: Float32,
):
    """This thread's rows of one tile through the chain. Threads diverge by
    returning out of this inlined frame, as `_rms_norm_epilogue_rows` does;
    a callee entered by only some of a core's threads wedges the device."""
    if thread_id >= UInt32(NUM_COMPUTE_THREADS):
        return
    var rows_per_thread = ceildiv(rows, Int(NUM_COMPUTE_THREADS))
    var start_row = Int(thread_id) * rows_per_thread
    if start_row >= rows:
        return
    var end_row = min(start_row + rows_per_thread, rows)

    comptime Norm = RMSNorm2Pass[
        dtype, multiply_before_cast=multiply_before_cast
    ]
    var k_mlp = Norm(length, eps_mlp, 0)
    var k_moe = Norm(length, eps_moe, 0)
    var k_post = Norm(length, eps_post, 0)
    var k_next = Norm(length, eps_next, 0)

    for i in range(start_row, end_row):
        var off = i * length
        var mlp_row = mlp_vtcm.unsafe_offset(off)
        var moe_row = moe_vtcm.unsafe_offset(off)
        var ri_row = ri_vtcm.unsafe_offset(off)
        var a_row = a_vtcm.unsafe_offset(off)
        var b_row = b_vtcm.unsafe_offset(off)
        var h_row = h_vtcm.unsafe_offset(off)
        var r_row = r_vtcm.unsafe_offset(off)

        var inv_a = k_mlp.pass1(mlp_row)
        k_mlp.pass2(a_row, mlp_row, g_mlp, inv_a)
        var inv_b = k_moe.pass1(moe_row)
        k_moe.pass2(b_row, moe_row, g_moe, inv_b)
        k_post.add(h_row, a_row, b_row)
        var inv_h = k_post.pass1(h_row)
        k_post.pass2_epilogue[add=True, scale=True](
            r_row, h_row, g_post, inv_h, ri_row, scale
        )
        comptime if next_norm:
            var inv_r = k_next.pass1(r_row)
            k_next.pass2(normed_vtcm.unsafe_offset(off), r_row, g_next, inv_r)


@always_inline
def _tail_copy_row[
    dtype: DType, //
](
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
):
    comptime width = HVX_VECTOR_SIZE // size_of[dtype]()
    var n_vec = length // width
    for v in range(n_vec):
        dst.unsafe_store[width=width](
            v * width, src.unsafe_load[width=width](v * width)
        )
    for k in range(n_vec * width, length):
        dst.unsafe_offset(k)[] = src.unsafe_offset(k)[]


@inline(.always)
def _tail_norm[
    dtype: DType, //, multiply_before_cast: Bool
](
    thread_id: Int,
    role: Int,
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
    eps: Float32,
):
    """Thread `role`'s step of `_tail_rows`: one gamma norm."""
    if thread_id != role:
        return
    var k = RMSNorm2Pass[dtype, multiply_before_cast=multiply_before_cast](
        length, eps, 0
    )
    var inv = k.pass1(src)
    k.pass2(dst, src, gamma, inv)


@inline(.always)
def _tail_residual[
    dtype: DType, //, multiply_before_cast: Bool
](
    thread_id: Int,
    r: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    h: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    a: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    g_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ri: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scale: Scalar[dtype],
    length: Int,
    eps_post: Float32,
):
    """Thread 0's step of `_tail_rows`: the add, then the post norm into
    the scaled residual."""
    if thread_id != 0:
        return
    var k_post = RMSNorm2Pass[dtype, multiply_before_cast=multiply_before_cast](
        length, eps_post, 0
    )
    k_post.add(h, a, b)
    var inv_h = k_post.pass1(h)
    k_post.pass2_epilogue[add=True, scale=True](r, h, g_post, inv_h, ri, scale)


@inline(.never)
def gemma4_moe_tail_one_row[
    dtype: DType,
    //,
    multiply_before_cast: Bool = True,
    next_norm: Bool = True,
    tail_core: Int = 0,
](
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_next: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    length: Int,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post: Float32,
    eps_next: Float32,
):
    """`gemma4_moe_tail_kernel` for one row, on core `tail_core`'s HVX
    threads.

    With one row the kernel runs on core 0's thread 0 between ten waited
    transfers, and a transfer's submit costs about as much as copying a
    row. Here the four threads copy the seven input rows into VTCM, the
    two input norms run on two threads, thread 0 runs the rest of the
    chain, and the outputs are written with vector stores, with the same
    `_tail_rows` arithmetic. Other cores and threads return at once.
    """
    comptime assert NUM_COMPUTE_THREADS >= 4, "the copies take four threads"
    var thread_id = Int(npu_thread_idx())
    if Int(npu_core_idx()) != tail_core or thread_id >= NUM_COMPUTE_THREADS:
        return
    var vtcm = VTCMAllocator[Scalar[dtype]]()
    comptime per_vec = HVX_VECTOR_SIZE // size_of[dtype]()
    var stride = (length + per_vec - 1) // per_vec * per_vec
    var rows = vtcm.alloc(12 * stride)

    @__allow_legacy_any_origin_fields
    def row(
        i: Int,
    ) {imm rows, imm stride} -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
        return rows.unsafe_offset(i * stride)

    var srcs = StaticTuple[Pointer[Scalar[dtype], MutUnsafeAnyOrigin], 8](
        mlp,
        moe,
        residual_in,
        gamma_mlp,
        gamma_moe,
        gamma_post,
        gamma_next,
        mlp,
    )
    _tail_copy_row(row(thread_id), srcs[thread_id], length)
    if thread_id + 4 < 7:
        _tail_copy_row(row(thread_id + 4), srcs[thread_id + 4], length)
    var scale = layer_scalar[]
    sync_hvx_threads(UInt32(thread_id))
    var a = row(7)
    var b = row(8)
    var h = row(9)
    var r = row(10)
    var n = row(11)
    _tail_norm[multiply_before_cast=multiply_before_cast](
        thread_id, 0, a, row(0), row(3), length, eps_mlp
    )
    _tail_norm[multiply_before_cast=multiply_before_cast](
        thread_id, 1, b, row(1), row(4), length, eps_moe
    )
    sync_hvx_threads(UInt32(thread_id))
    _tail_residual[multiply_before_cast=multiply_before_cast](
        thread_id, r, h, a, b, row(5), row(2), scale, length, eps_post
    )
    sync_hvx_threads(UInt32(thread_id))
    if thread_id == 1:
        _tail_copy_row(residual_out, r, length)
    comptime if next_norm:
        _tail_norm[multiply_before_cast=multiply_before_cast](
            thread_id, 0, n, r, row(6), length, eps_next
        )
        if thread_id == 0:
            _tail_copy_row(normed, n, length)


@inline(.never)
def gemma4_moe_tail_kernel[
    dtype: DType,
    //,
    num_cores: Int,
    multiply_before_cast: Bool = True,
    next_norm: Bool = True,
](
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_next: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    in_row_stride: Int,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post: Float32,
    eps_next: Float32,
):
    """Device entry point. `mlp` and `moe` rows are `in_row_stride`
    elements apart (`length` for separate tensors, `2 * length` for the
    halves of one); every other matrix is `[num_rows, length]` dense.
    The gammas are `[length]`, `layer_scalar` is `[1]`."""
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())

    var rows_this_core, start_row = _core_row_range(
        core_id, num_rows, num_cores
    )
    if rows_this_core <= 0:
        return

    var row_bytes = length * elem_size
    var vtcm = VTCMAllocator[Scalar[dtype]]()

    # VTCM: [ 4 gammas | scalar | mlp | moe | ri | a | b | h | r | normed ],
    # the eight tile regions equal and vector-aligned.
    comptime NUM_TILE_REGIONS = 8
    var g_mlp = vtcm.alloc(length)
    var g_moe = vtcm.alloc(length)
    var g_post = vtcm.alloc(length)
    var g_next = vtcm.alloc(length)
    var scalar_vtcm = vtcm.alloc(1)
    var region_stride = (
        vtcm.remaining() // NUM_TILE_REGIONS // HVX_VECTOR_SIZE
    ) * (HVX_VECTOR_SIZE // elem_size)
    assert region_stride >= length, "gemma4 moe tail: row too wide for VTCM"
    var rows_per_tile = min(region_stride // length, rows_this_core)
    var base = vtcm.alloc(NUM_TILE_REGIONS * region_stride)
    var mlp_vtcm = base
    var moe_vtcm = base.unsafe_offset(region_stride)
    var ri_vtcm = base.unsafe_offset(2 * region_stride)
    var a_vtcm = base.unsafe_offset(3 * region_stride)
    var b_vtcm = base.unsafe_offset(4 * region_stride)
    var h_vtcm = base.unsafe_offset(5 * region_stride)
    var r_vtcm = base.unsafe_offset(6 * region_stride)
    var normed_vtcm = base.unsafe_offset(7 * region_stride)

    if thread_id == DMA_THREAD:
        var h1 = DMAOps.submit_linear(
            thread_id,
            gamma_mlp.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g_mlp.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h2 = DMAOps.submit_linear(
            thread_id,
            gamma_moe.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g_moe.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h3 = DMAOps.submit_linear(
            thread_id,
            gamma_post.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g_post.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h4 = DMAOps.submit_linear(
            thread_id,
            gamma_next.unsafe_bitcast[UInt8](),
            UInt32(row_bytes),
            g_next.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var hs = DMAOps.submit_linear(
            thread_id,
            layer_scalar.unsafe_bitcast[UInt8](),
            UInt32(elem_size),
            scalar_vtcm.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h1)
        _ = DMAOps.wait(h2)
        _ = DMAOps.wait(h3)
        _ = DMAOps.wait(h4)
        _ = DMAOps.wait(hs)
    _ = sync_threads(thread_id)
    var scale = scalar_vtcm.unsafe_offset(0)[]

    var num_tiles = ceildiv(rows_this_core, rows_per_tile)
    for tile in range(num_tiles):
        var tile_start = start_row + tile * rows_per_tile
        var tile_rows = min(
            rows_per_tile, start_row + rows_this_core - tile_start
        )
        var tile_bytes = UInt32(tile_rows * row_bytes)

        if thread_id == DMA_THREAD:
            var h_mlp = DMAOps.submit_2d_unsafe(
                thread_id,
                mlp.unsafe_offset(tile_start * in_row_stride).unsafe_bitcast[
                    UInt8
                ](),
                mlp_vtcm.unsafe_bitcast[UInt8](),
                UInt32(tile_rows),
                UInt32(row_bytes),
                UInt32(row_bytes),
                UInt32(in_row_stride * elem_size),
                True,
                0,
            )
            var h_moe = DMAOps.submit_2d_unsafe(
                thread_id,
                moe.unsafe_offset(tile_start * in_row_stride).unsafe_bitcast[
                    UInt8
                ](),
                moe_vtcm.unsafe_bitcast[UInt8](),
                UInt32(tile_rows),
                UInt32(row_bytes),
                UInt32(row_bytes),
                UInt32(in_row_stride * elem_size),
                True,
                0,
            )
            var h_ri = DMAOps.submit_linear(
                thread_id,
                residual_in.unsafe_offset(tile_start * length).unsafe_bitcast[
                    UInt8
                ](),
                tile_bytes,
                ri_vtcm.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            _ = DMAOps.wait(h_mlp)
            _ = DMAOps.wait(h_moe)
            _ = DMAOps.wait(h_ri)
        _ = sync_threads(thread_id)

        _tail_rows[
            multiply_before_cast=multiply_before_cast, next_norm=next_norm
        ](
            normed_vtcm,
            r_vtcm,
            mlp_vtcm,
            moe_vtcm,
            ri_vtcm,
            a_vtcm,
            b_vtcm,
            h_vtcm,
            g_mlp,
            g_moe,
            g_post,
            g_next,
            scale,
            tile_rows,
            length,
            thread_id,
            eps_mlp,
            eps_moe,
            eps_post,
            eps_next,
        )
        _ = sync_threads(thread_id)

        if thread_id == DMA_THREAD:
            var h_r = DMAOps.submit_linear(
                thread_id,
                r_vtcm.unsafe_bitcast[UInt8](),
                tile_bytes,
                residual_out.unsafe_offset(tile_start * length).unsafe_bitcast[
                    UInt8
                ](),
                True,
                1,
            )
            _ = DMAOps.wait(h_r)
            comptime if next_norm:
                var h_n = DMAOps.submit_linear(
                    thread_id,
                    normed_vtcm.unsafe_bitcast[UInt8](),
                    tile_bytes,
                    normed.unsafe_offset(tile_start * length).unsafe_bitcast[
                        UInt8
                    ](),
                    True,
                    1,
                )
                _ = DMAOps.wait(h_n)


def gemma4_moe_tail[
    dtype: DType,
    //,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    multiply_before_cast: Bool = True,
    next_norm: Bool = True,
](
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    residual_in: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_post: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma_next: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_rows: Int,
    length: Int,
    in_row_stride: Int,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post: Float32,
    eps_next: Float32,
    ctx: DeviceContext,
) raises:
    """Compiles and enqueues `gemma4_moe_tail_kernel`."""
    if num_rows < 1 or length < 1:
        raise Error("gemma4_moe_tail: rows and length must be positive")
    if in_row_stride < length:
        raise Error("gemma4_moe_tail: the input row stride is under length")
    comptime func = gemma4_moe_tail_kernel[
        dtype=dtype,
        num_cores=num_cores,
        multiply_before_cast=multiply_before_cast,
        next_norm=next_norm,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        normed,
        residual_out,
        mlp,
        moe,
        residual_in,
        gamma_mlp,
        gamma_moe,
        gamma_post,
        gamma_next,
        layer_scalar,
        num_rows,
        length,
        in_row_stride,
        eps_mlp,
        eps_moe,
        eps_post,
        eps_next,
    )


def _tail_num_rows(
    op: StaticString,
    normed: Some[Tensor],
    residual_out: Some[Tensor],
    residual_in: Some[Tensor],
    gamma_mlp: Some[Tensor],
    gamma_moe: Some[Tensor],
    gamma_post: Some[Tensor],
    gamma_next: Some[Tensor],
    layer_scalar: Some[Tensor],
) raises -> Int:
    """Returns the rows of `residual_in`, flattened to `[rows, length]`.

    Raises:
        If `normed` or `residual_out` doesn't have `residual_in`'s rows and
        length, a gamma isn't `length` elements, or `layer_scalar` isn't one
        element.
    """
    var num_rows, length = _rows_and_length(residual_in)
    var normed_rows, normed_length = _rows_and_length(normed)
    var out_rows, out_length = _rows_and_length(residual_out)
    if (
        normed_rows != num_rows
        or normed_length != length
        or out_rows != num_rows
        or out_length != length
    ):
        raise Error(op, ": normed and residual_out must match residual_in")
    if (
        Int(gamma_mlp.shape().product()) != length
        or Int(gamma_moe.shape().product()) != length
        or Int(gamma_post.shape().product()) != length
        or Int(gamma_next.shape().product()) != length
    ):
        raise Error(op, ": every gamma must be one row of the hidden size")
    if Int(layer_scalar.shape().product()) != 1:
        raise Error(op, ": layer_scalar must be one element")
    return num_rows


@always_inline
def _tail_device[
    dtype: DType,
    //,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post: Float32,
    eps_next: Float32,
    next_norm: Bool,
    multiply_before_cast: Bool,
](
    normed: Some[Output & TileTensorable],
    residual_out: Some[Output & TileTensorable],
    mlp: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    moe: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    in_row_stride: Int,
    residual_in: Some[Input & TileTensorable],
    gamma_mlp: Some[Input & TileTensorable],
    gamma_moe: Some[Input & TileTensorable],
    gamma_post: Some[Input & TileTensorable],
    gamma_next: Some[Input & TileTensorable],
    layer_scalar: Some[Input & TileTensorable],
):
    """Runs `gemma4_moe_tail_kernel` on this core, with `mlp` and `moe` rows
    `in_row_stride` elements apart."""
    comptime assert (
        type_of(normed).dtype == dtype
        and type_of(residual_out).dtype == dtype
        and type_of(residual_in).dtype == dtype
        and type_of(gamma_mlp).dtype == dtype
        and type_of(gamma_moe).dtype == dtype
        and type_of(gamma_post).dtype == dtype
        and type_of(gamma_next).dtype == dtype
        and type_of(layer_scalar).dtype == dtype
    ), "gemma4_moe_tail: dtype mismatch"
    var num_rows, length = _rows_and_length(residual_in)
    comptime T = Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    # The outputs are mutable already; `rebind` only names their concrete
    # pointer types.
    # TODO(HWB-505): Drop the mutable casts of the inputs and the unsafe
    # origins once `gemma4_moe_tail_kernel` takes untracked-origin pointers,
    # immutable for its inputs.
    # Splitting the rows over every core leaves cores past `num_rows` idle, so
    # the kernel runs only on the cores `execute_configuration` asks for.
    gemma4_moe_tail_kernel[
        num_cores=DRAGONFLY_NUM_CORES,
        multiply_before_cast=multiply_before_cast,
        next_norm=next_norm,
    ](
        rebind[T](normed.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()),
        rebind[T](
            residual_out.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
        ),
        mlp,
        moe,
        rebind[T](
            residual_in.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[T](
            gamma_mlp.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[T](
            gamma_moe.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[T](
            gamma_post.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[T](
            gamma_next.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        rebind[T](
            layer_scalar.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        ),
        num_rows,
        length,
        in_row_stride,
        eps_mlp,
        eps_moe,
        eps_post,
        eps_next,
    )


@extensibility.register("moe.gemma4_moe_tail", DRAGONFLY)
struct Gemma4MoeTailOp:
    """Computes a Gemma4 MoE layer's tail over two separate feed-forward
    outputs, `mlp` and `moe`, each shaped like `residual_in`:
    `moe.gemma4_moe_tail`.
    """

    @staticmethod
    def execute_configuration(
        normed: Some[Tensor],
        residual_out: Some[Tensor],
        mlp: Some[Tensor],
        moe: Some[Tensor],
        residual_in: Some[Tensor],
        gamma_mlp: Some[Tensor],
        gamma_moe: Some[Tensor],
        gamma_post: Some[Tensor],
        gamma_next: Some[Tensor],
        layer_scalar: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits each core's rows among its
        HVX threads.

        Raises:
            If an operand's shape doesn't match `residual_in`'s.
        """
        comptime op = "moe.gemma4_moe_tail"
        var num_rows = _tail_num_rows(
            op,
            normed,
            residual_out,
            residual_in,
            gamma_mlp,
            gamma_moe,
            gamma_post,
            gamma_next,
            layer_scalar,
        )
        var length = _rows_and_length(residual_in)[1]
        var mlp_rows, mlp_length = _rows_and_length(mlp)
        var moe_rows, moe_length = _rows_and_length(moe)
        if (
            mlp_rows != num_rows
            or mlp_length != length
            or moe_rows != num_rows
            or moe_length != length
        ):
            raise Error(op, ": mlp and moe must match residual_in")
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device[
        eps_mlp: Float32,
        eps_moe: Float32,
        eps_post: Float32,
        eps_next: Float32,
        next_norm: Bool = True,
        multiply_before_cast: Bool = True,
    ](
        normed: Some[Output & TileTensorable],
        residual_out: Some[Output & TileTensorable],
        mlp: Some[Input & TileTensorable],
        moe: Some[Input & TileTensorable],
        residual_in: Some[Input & TileTensorable],
        gamma_mlp: Some[Input & TileTensorable],
        gamma_moe: Some[Input & TileTensorable],
        gamma_post: Some[Input & TileTensorable],
        gamma_next: Some[Input & TileTensorable],
        layer_scalar: Some[Input & TileTensorable],
    ):
        comptime T = Pointer[Scalar[type_of(mlp).dtype], MutUnsafeAnyOrigin]
        _tail_device[
            eps_mlp=eps_mlp,
            eps_moe=eps_moe,
            eps_post=eps_post,
            eps_next=eps_next,
            next_norm=next_norm,
            multiply_before_cast=multiply_before_cast,
        ](
            normed,
            residual_out,
            rebind[T](
                mlp.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[T](
                moe.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            _rows_and_length(residual_in)[1],
            residual_in,
            gamma_mlp,
            gamma_moe,
            gamma_post,
            gamma_next,
            layer_scalar,
        )


@extensibility.register("moe.gemma4_moe_tail.cat", DRAGONFLY)
struct Gemma4MoeTailCatOp:
    """Computes a Gemma4 MoE layer's tail over one feed-forward output, `ffn`,
    each row of which is `[mlp | moe]`, twice as long as a row of
    `residual_in`: `moe.gemma4_moe_tail.cat`, which follows the fused
    feed-forward op's single allreduce.
    """

    @staticmethod
    def execute_configuration(
        normed: Some[Tensor],
        residual_out: Some[Tensor],
        ffn: Some[Tensor],
        residual_in: Some[Tensor],
        gamma_mlp: Some[Tensor],
        gamma_moe: Some[Tensor],
        gamma_post: Some[Tensor],
        gamma_next: Some[Tensor],
        layer_scalar: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on one core per row, up to every core, with every
        thread of each core; the device body splits each core's rows among its
        HVX threads.

        Raises:
            If `ffn` doesn't have `residual_in`'s rows at twice their length,
            or another operand's shape doesn't match `residual_in`'s.
        """
        comptime op = "moe.gemma4_moe_tail.cat"
        var num_rows = _tail_num_rows(
            op,
            normed,
            residual_out,
            residual_in,
            gamma_mlp,
            gamma_moe,
            gamma_post,
            gamma_next,
            layer_scalar,
        )
        var length = _rows_and_length(residual_in)[1]
        var ffn_rows, ffn_length = _rows_and_length(ffn)
        if ffn_rows != num_rows or ffn_length != 2 * length:
            raise Error(op, ": ffn must be [rows, 2 * hidden]")
        return LaunchConfig(num_cores=_num_cores(num_rows))

    @staticmethod
    def execute_device[
        eps_mlp: Float32,
        eps_moe: Float32,
        eps_post: Float32,
        eps_next: Float32,
        next_norm: Bool = True,
        multiply_before_cast: Bool = True,
    ](
        normed: Some[Output & TileTensorable],
        residual_out: Some[Output & TileTensorable],
        ffn: Some[Input & TileTensorable],
        residual_in: Some[Input & TileTensorable],
        gamma_mlp: Some[Input & TileTensorable],
        gamma_moe: Some[Input & TileTensorable],
        gamma_post: Some[Input & TileTensorable],
        gamma_next: Some[Input & TileTensorable],
        layer_scalar: Some[Input & TileTensorable],
    ):
        comptime T = Pointer[Scalar[type_of(ffn).dtype], MutUnsafeAnyOrigin]
        var length = _rows_and_length(residual_in)[1]
        var mlp = rebind[T](
            ffn.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )
        _tail_device[
            eps_mlp=eps_mlp,
            eps_moe=eps_moe,
            eps_post=eps_post,
            eps_next=eps_next,
            next_norm=next_norm,
            multiply_before_cast=multiply_before_cast,
        ](
            normed,
            residual_out,
            mlp,
            mlp.unsafe_offset(length),
            2 * length,
            residual_in,
            gamma_mlp,
            gamma_moe,
            gamma_post,
            gamma_next,
            layer_scalar,
        )
