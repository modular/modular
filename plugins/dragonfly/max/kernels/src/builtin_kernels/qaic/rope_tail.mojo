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
"""`rope.tail`: interleaved RoPE, in place, on the last 64 channels of every
head of a `[T, H, D]` fp16 tensor, at each row's position, by a host-built
table; with `inverse`, rotation by the conjugate. `rope.tail_out` writes the
same values to a separate output and leaves the input unchanged.

Target: dragonfly (AI100 aic100 and AI200 aic200); core and thread counts come from
the target.

The GPU form is `deepseekV4_modulev3.layers.rope.apply_rope_tail`: the query
heads' tails rotate after `wq_b`, and the attention output's tails rotate back
(`inverse`) before the grouped output projection. The table is the layer's
`freqs_cis_base()`, `[positions, 32, 2]` fp32 `(cos, sin)` pairs viewed as
`[positions, 64]`: a YaRN table on compressed layers, a plain one on the
others, built on the host.
"""

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .glm53.common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from .utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps

comptime ROPE_TAIL_DIM: Int = 64
"""Trailing channels of a head that rotate, 32 interleaved pairs."""

comptime _MAX_TILE_ROWS: Int = 256
comptime _F16_BYTES: Int = 2


@always_inline
def row_position(
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    row: Int,
) -> Tuple[Int, Int]:
    """Returns row `row`'s sequence `b` and position `cache_lengths[b] + i`,
    `i` its index in the sequence. Both tables are in VTCM."""
    var b = 0
    while b + 1 < batch and Int(row_offsets.unsafe_offset(b + 1)[]) <= row:
        b += 1
    return (
        b,
        Int(cache_lengths.unsafe_offset(b)[])
        + row
        - Int(row_offsets.unsafe_offset(b)[]),
    )


# Out of line with HVX metadata: inlined under a compute-thread test, its
# vector code can be hoisted onto the DMA thread, which has no vector unit.
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def rope_tail_rows[
    inverse: Bool
](
    rows: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
    heads: Int,
    row_stride: Int,
    col: Int,
):
    """Rotates `ROPE_TAIL_DIM` channels at column `col` of VTCM rows
    `[first, last)` in place, row `r` by `freqs` row `r // heads`.

    Channel pairs `(2i, 2i + 1)` are complex values times `cos + i sin` (its
    conjugate with `inverse`), in fp32 with one rounding to fp16."""
    comptime W = ROPE_TAIL_DIM
    for r in range(first, last):
        var off = r * row_stride + col
        var re_im = rows.unsafe_load[width=W](off).deinterleave()
        var cs = freqs.unsafe_load[width=W]((r // heads) * W).deinterleave()
        var re = re_im[0].cast[.float32]()
        var im = re_im[1].cast[.float32]()
        var c = cs[0]
        var s = cs[1]
        comptime if inverse:
            s = -s
        var out_re = re * c - im * s
        var out_im = re * s + im * c
        rows.unsafe_store[width=W](
            off, out_re.cast[.float16]().interleave(out_im.cast[.float16]())
        )


@always_inline
def load_rope_rows(
    tid: UInt32,
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    freqs_v: Pointer[Float32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    t0: Int,
    n: Int,
):
    """Copies the table rows of rows `t0..t0 + n` into `freqs_v`, one copy per
    run of one sequence's consecutive positions. The DMA thread's; every copy
    is waited. `row_offsets` and `cache_lengths` are in VTCM."""
    comptime row_bytes = ROPE_TAIL_DIM * 4
    var t = 0
    while t < n:
        var seq_pos = row_position(row_offsets, cache_lengths, batch, t0 + t)
        var seq_end = Int(row_offsets.unsafe_offset(seq_pos[0] + 1)[])
        var run = min(n - t, seq_end - (t0 + t))
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                freqs.unsafe_offset(seq_pos[1] * ROPE_TAIL_DIM).unsafe_bitcast[
                    UInt8
                ](),
                run * row_bytes,
                freqs_v.unsafe_offset(t * ROPE_TAIL_DIM).unsafe_bitcast[
                    UInt8
                ](),
                0,
            )
        )
        t += run


@always_inline
def load_row_tables(
    tid: UInt32,
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    meta_v: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
):
    """Copies `row_offsets [batch + 1]` then `cache_lengths [batch]` into
    `meta_v`. The DMA thread's; every copy is waited."""
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            tid,
            row_offsets.unsafe_bitcast[UInt8](),
            (batch + 1) * 4,
            meta_v.unsafe_bitcast[UInt8](),
            0,
        )
    )
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            tid,
            cache_lengths.unsafe_bitcast[UInt8](),
            batch * 4,
            meta_v.unsafe_offset(batch + 1).unsafe_bitcast[UInt8](),
            0,
        )
    )


@inline(.never)
def rope_tail_body[
    num_cores: Int, inverse: Bool, out_of_place: Bool = False
](
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
):
    """Rotates the tails of `x [total_rows, heads, head_dim]` in place, or
    with `out_of_place` writes `x` with rotated tails to `y` (`x` is then
    only read).

    Rows split over `num_cores` cores and the compute threads. Per tile of
    rows the DMA thread moves the tails (whole heads with `out_of_place`) in
    with one 2-D transfer, the table rows with one copy per run, and the
    same channels back out with one 2-D transfer."""
    var tail_bytes = ROPE_TAIL_DIM * _F16_BYTES
    comptime if out_of_place:
        tail_bytes = head_dim * _F16_BYTES
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    var rows = split_range(core, total_rows, num_cores)
    if rows[1] <= rows[0]:
        return

    var vtcm = VTCMAllocator()
    var meta_v = vtcm.alloc[UInt32](2 * batch + 1)
    var budget = vtcm.remaining() - 4 * HVX_VECTOR_SIZE
    var tile = min(
        _MAX_TILE_ROWS, budget // (heads * tail_bytes + ROPE_TAIL_DIM * 4)
    )
    var tails_v = vtcm.alloc[Float16](tile * heads * (tail_bytes // _F16_BYTES))
    var freqs_v = vtcm.alloc[Float32](tile * ROPE_TAIL_DIM)
    var lengths_v = meta_v.unsafe_offset(batch + 1)
    var head_bytes = head_dim * _F16_BYTES
    var col = head_dim - ROPE_TAIL_DIM
    # Column of the moved channels in `x`, and of the tail in VTCM.
    var src_col = col
    var tail_col = 0
    comptime if out_of_place:
        src_col = 0
        tail_col = col

    if tid == DMA_THREAD:
        load_row_tables(tid, row_offsets, cache_lengths, meta_v, batch)

    var t0 = rows[0]
    while t0 < rows[1]:
        var n = min(tile, rows[1] - t0)
        var src = x.unsafe_offset(t0 * heads * head_dim + src_col)
        var dst = src
        comptime if out_of_place:
            dst = y.unsafe_offset(t0 * heads * head_dim)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_2d_unsafe(
                    tid,
                    src.unsafe_bitcast[UInt8](),
                    tails_v.unsafe_bitcast[UInt8](),
                    UInt32(n * heads),
                    UInt32(tail_bytes),
                    UInt32(tail_bytes),
                    UInt32(head_bytes),
                    True,
                    0,
                )
            )
            load_rope_rows(tid, freqs, freqs_v, meta_v, lengths_v, batch, t0, n)
        sync_threads(tid)

        if is_compute:
            var mine = split_range(Int(tid), n * heads, NUM_COMPUTE_THREADS)
            rope_tail_rows[inverse](
                tails_v,
                freqs_v,
                mine[0],
                mine[1],
                heads,
                tail_bytes // _F16_BYTES,
                tail_col,
            )
        sync_threads(tid)

        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_2d_unsafe(
                    tid,
                    tails_v.unsafe_bitcast[UInt8](),
                    dst.unsafe_bitcast[UInt8](),
                    UInt32(n * heads),
                    UInt32(tail_bytes),
                    UInt32(head_bytes),
                    UInt32(tail_bytes),
                    True,
                    0,
                )
            )
        sync_threads(tid)
        t0 += n


def _rope_tail_kernel[
    num_cores: Int, inverse: Bool
](
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
):
    """Monomorphic entry for `compile_function`: `rope_tail_body`."""
    rope_tail_body[num_cores, inverse](
        x,
        x,
        freqs,
        row_offsets,
        cache_lengths,
        batch,
        total_rows,
        heads,
        head_dim,
    )


def _rope_tail_out_kernel[
    num_cores: Int, inverse: Bool
](
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
):
    """Monomorphic entry for `compile_function`: `rope_tail_body`, out of
    place."""
    rope_tail_body[num_cores, inverse, out_of_place=True](
        x,
        y,
        freqs,
        row_offsets,
        cache_lengths,
        batch,
        total_rows,
        heads,
        head_dim,
    )


def _check_head_dim(head_dim: Int) raises:
    if head_dim < ROPE_TAIL_DIM or head_dim % ROPE_TAIL_DIM != 0:
        raise Error("rope.tail: head_dim must be a multiple of 64")


def rope_tail[
    inverse: Bool, num_cores: Int = DRAGONFLY_NUM_CORES
](
    ctx: DeviceContext,
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
) raises:
    """Launches `rope_tail_body` over `num_cores` NSPs."""
    if total_rows == 0:
        return
    _check_head_dim(head_dim)
    comptime kernel = _rope_tail_kernel[num_cores, inverse]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        x,
        freqs,
        row_offsets,
        cache_lengths,
        batch,
        total_rows,
        heads,
        head_dim,
    )


def rope_tail_out[
    inverse: Bool, num_cores: Int = DRAGONFLY_NUM_CORES
](
    ctx: DeviceContext,
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    y: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    total_rows: Int,
    heads: Int,
    head_dim: Int,
) raises:
    """Launches `rope_tail_body` over `num_cores` NSPs, reading `x` and
    writing `y`."""
    if total_rows == 0:
        return
    _check_head_dim(head_dim)
    comptime kernel = _rope_tail_out_kernel[num_cores, inverse]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        x,
        y,
        freqs,
        row_offsets,
        cache_lengths,
        batch,
        total_rows,
        heads,
        head_dim,
    )


def _check_tables(
    name: StaticString,
    freqs: Some[Tensor],
    input_row_offsets: Some[Tensor],
    cache_lengths: Some[Tensor],
) raises -> Int:
    """Returns the batch size; raises unless the table operands are
    `rope.tail`'s."""
    comptime assert type_of(freqs).dtype == .float32
    comptime assert type_of(input_row_offsets).dtype == .uint32
    comptime assert type_of(cache_lengths).dtype == .uint32
    comptime assert type_of(freqs).rank == 2
    var batch = Int(cache_lengths.shape()[0].value())
    if Int(input_row_offsets.shape()[0].value()) != batch + 1:
        raise Error(name, ": input_row_offsets must be [batch + 1]")
    if Int(freqs.shape()[1].value()) != ROPE_TAIL_DIM:
        raise Error(name, ": freqs must be [positions, 64]")
    return batch


@extensibility.register("rope.tail", DRAGONFLY)
struct RopeTail:
    """Rotates the last 64 channels of every head in place (see the module
    docstring).

    Values: `x [T, H, D]` fp16 (mutated, `D` a multiple of 64), `freqs
    [positions, 64]` fp32, `input_row_offsets [B + 1]` and `cache_lengths
    [B]` uint32 (row `i` of sequence `b` is at position `cache_lengths[b] +
    i`). Parameter `inverse`. No output."""

    @staticmethod
    def execute[
        inverse: Bool,
    ](
        x: Some[MutableInput & Tensor],
        freqs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "rope.tail"
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(x).dtype == .float16
        comptime assert type_of(x).rank == 3
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = _check_tables(name, freqs, input_row_offsets, cache_lengths)
        rope_tail[inverse](
            ctx,
            x.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            Int(x.shape()[0].value()),
            Int(x.shape()[1].value()),
            Int(x.shape()[2].value()),
        )


@extensibility.register("rope.tail_out", DRAGONFLY)
struct RopeTailOut:
    """`rope.tail` out of place: `output` gets `x` with the last 64 channels
    of every head rotated, `x` is unchanged.

    Values: `output [T, H, D]` and `x [T, H, D]` fp16 (`D` a multiple of 64),
    then `rope.tail`'s `freqs`, `input_row_offsets` and `cache_lengths`.
    Parameter `inverse`."""

    @staticmethod
    def execute[
        inverse: Bool,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "rope.tail_out"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(output).dtype == .float16
        comptime assert type_of(x).dtype == .float16
        comptime assert type_of(output).rank == 3
        comptime assert type_of(x).rank == 3
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = _check_tables(name, freqs, input_row_offsets, cache_lengths)
        comptime for i in range(3):
            if Int(output.shape()[i].value()) != Int(x.shape()[i].value()):
                raise Error(name, ": output must match x's shape")
        rope_tail_out[inverse](
            ctx,
            x.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            freqs.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            Int(x.shape()[0].value()),
            Int(x.shape()[1].value()),
            Int(x.shape()[2].value()),
        )
