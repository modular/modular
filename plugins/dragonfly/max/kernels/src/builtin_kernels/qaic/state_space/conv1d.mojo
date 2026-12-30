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
"""Gated DeltaNet causal depthwise conv1d for the Dragonfly NPU backend.

The NPU implementation of the `gated_delta_conv1d_fwd` custom op, used by the
Gated DeltaNet layers of Qwen3.5 and Qwen3.8-Flash-Next and the KDA layers of
GLM-5.3-Flash (all use `kernel_size=4`). The GPU reference is
`max/kernels/src/state_space/gated_delta_conv1d.mojo`; per sequence `b` and
channel `c`:

```text
ext      = concat(pool[slot_idx[b], c, :], qkv[tokens of b, c])   oldest first
out[t,c] = sum_k weight[c, k] * ext[t + k]                        k = 0 .. K-1
pool[slot_idx[b], c, :] = last K-1 entries of ext
```

With `SILU`, `out[t,c]` is SiLU of the fp32 sum, as the GLM layer asks.
Without it the conv has no activation,
and the Qwen layers apply SiLU to its output.
`SILU` compiles for fp32 activations only, which the stock op passes:
the vector kernel faults the device with SiLU on bf16 activations,
and no caller passes fp16 ones.

Operands (see `max/python/max/nn/_graph_ops/state_space/gated_delta.py`):

    conv_output_ragged : [total_seq_len, conv_dim]                (OUT)
    qkv_input_ragged   : [total_seq_len, conv_dim]
    conv_weight        : [conv_dim, kernel_size]
    conv_state         : [max_slots, conv_dim, kernel_size - 1]   (MUTATED)
    slot_idx           : [batch_size]                             uint32
    input_row_offsets  : [batch_size + 1]                         uint32

`gated_delta_conv1d_fwd_npu` (`kernel_size=4`) is one launch over every
core, each staging its operands in VTCM by DMA and accumulating in fp32 HVX
vectors. A row at least three tokens into its sequence reads only input
rows: those rows are split evenly across the cores, which stage whole rows
plus the three before them. A sequence's first three rows read its pool
window, and the write-back reads its last three rows: those, for every
sequence, are split across the cores by channel slice, so each pool element
is read and then written by one core. Decode, one row per sequence, runs
entirely on that path. The pool window is channel major, `[c, 3]`, and is
gathered into one vector per tap with a shuffle; the weights, `[c, 4]`, with
two deinterleaves. bf16 converts to and from fp32 in integer arithmetic,
which HVX has natively. When `conv_dim` is not a whole number of vectors,
`gated_delta_conv1d_fwd_scalar_npu` runs one channel per `elementwise`
work-item instead. `work_dtype` and `state_dtype` are independent: Qwen keeps
the pool in fp32 and the activations in the model dtype.

No two sequences of a batch may share a pool slot.
"""

from std.math import ceildiv
from std.sys import size_of

from max.algorithm import elementwise
from max.gpu.host import DeviceContext
from layout import Coord, coord_to_index_list

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import npu_core_idx, npu_num_cores, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator
from std.utils.index import IndexList

from qaic_max import hvx_math

from ..topk import _core_row_range
from ..utils import DoubleBufferState, DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from qaic_max.mapping import DeferredBuffer
from .deferred_state import NoRegionMap, RegionMap, deferred_pool, state_at
from .hvx import (
    COMPUTE_THREADS,
    DMA_THREAD,
    F32_LANES,
    dma_copy,
    from_f32,
    to_f32,
    vector_lanes,
)


comptime _MAX_EDGE_SEQS: Int = 32
"""Sequences whose pool window one core stages per round."""


def conv_pool_channels(conv_dim: Int) -> Int:
    """Returns the channels per row of a Qwen conv-state pool: `conv_dim`
    rounded up to a power of two, so a row divides the recurrent row and the
    KV huge page stays small. Channels past `conv_dim` are never read."""
    var channels = 1
    while channels < conv_dim:
        channels *= 2
    return channels


def conv1d_vector_lanes[dtype: DType]() -> Int:
    """Returns the channels one HVX vector covers for `dtype`.

    One HVX vector of that element size: 32 for fp32, 64 for fp16 and bf16.
    """
    return vector_lanes[dtype]()


@always_inline
def _activate[SILU: Bool](acc: SIMD) -> type_of(acc):
    comptime assert acc.dtype == DType.float32
    comptime if SILU:
        return hvx_math.silu(acc)
    return acc


def _window_gather_mask[
    width: Int, phase: Int
]() -> Array[SIMDLength, 4 * width]:
    """Lane `i < width` takes lane `3 * i + phase`: one tap of a `[c, 3]`
    window."""
    var mask = Array[SIMDLength, 4 * width](fill=0)
    for i in range(width):
        mask[i] = 3 * i + phase
    return mask^


def _window_scatter_mask[width: Int]() -> Array[SIMDLength, 4 * width]:
    """Lane `3 * i + j` takes lane `j * width + i`: three tap vectors back
    into a `[c, 3]` window."""
    var mask = Array[SIMDLength, 4 * width](fill=0)
    for p in range(3 * width):
        mask[p] = (p % 3) * width + p // 3
    return mask^


@always_inline
def _taps[
    work_dtype: DType, //, width: Int
](weight: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin], c: Int) -> Array[
    SIMD[DType.float32, width], 4
]:
    """Loads the four taps of channels `[c, c + width)` from `[c, 4]`."""
    var even, odd = weight.unsafe_load[width=4 * width](4 * c).deinterleave()
    var w0, w2 = even.deinterleave()
    var w1, w3 = odd.deinterleave()
    var taps = Array[SIMD[DType.float32, width], 4](uninitialized=True)
    taps[0] = to_f32(rebind[SIMD[work_dtype, width]](w0))
    taps[1] = to_f32(rebind[SIMD[work_dtype, width]](w1))
    taps[2] = to_f32(rebind[SIMD[work_dtype, width]](w2))
    taps[3] = to_f32(rebind[SIMD[work_dtype, width]](w3))
    return taps^


@always_inline
def _dma_submit(
    thread_id: UInt32,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    size_bytes: Int,
    mut handles: Array[UInt32, 4 * _MAX_EDGE_SEQS],
    mut count: Int,
):
    if size_bytes > 0:
        handles[count] = DMAOps.submit_linear_copy(
            thread_id, src, size_bytes, dst, 0
        )
        count += 1


@always_inline
def _dma_wait_all(handles: Array[UInt32, 4 * _MAX_EDGE_SEQS], count: Int):
    for i in range(count):
        _ = DMAOps.wait(handles[i])


@__llvm_metadata(`llvm.hexagon_hvx`)
def _conv1d_body_rows[
    work_dtype: DType, //, SILU: Bool = False
](
    out_tile: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    in_tile: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    weight: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    conv_dim: Int,
    c_lo: Int,
    c_hi: Int,
    t_lo: Int,
    t_hi: Int,
    out_base: Int,
    in_base: Int,
):
    """Computes rows `[t_lo, t_hi)` and channels `[c_lo, c_hi)` from VTCM.

    Every row's window lies in its own sequence's input. Row `r` of the
    ragged batch is row `r - out_base` of `out_tile` and `r - in_base` of
    `in_tile`; `c_lo` and `c_hi` are whole vectors.
    """
    comptime LANES = conv1d_vector_lanes[work_dtype]()
    for c in range(c_lo, c_hi, LANES):
        var w = _taps[LANES](weight, c)
        for t in range(t_lo, t_hi):
            var first = (t - 3 - in_base) * conv_dim + c
            var acc = w[0] * to_f32(in_tile.unsafe_load[width=LANES](first))
            comptime for k in range(1, 4):
                acc += w[k] * to_f32(
                    in_tile.unsafe_load[width=LANES](first + k * conv_dim)
                )
            out_tile.unsafe_store[width=LANES](
                (t - out_base) * conv_dim + c,
                from_f32[work_dtype](_activate[SILU](acc)),
            )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _conv1d_seq_edges[
    work_dtype: DType,
    state_dtype: DType,
    //,
    WRITE_STATE: Bool,
    SILU: Bool = False,
](
    head_out: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    edge_rows: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    window: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    weight: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    width: Int,
    c_lo: Int,
    c_hi: Int,
    seq_len: Int,
):
    """Computes one sequence's first three rows and its new pool window, for
    channels `[c_lo, c_hi)` of a `width`-channel slice.

    `edge_rows` holds the sequence's first `min(seq_len, 3)` input rows of
    the slice, then, from row 3, its last three when `seq_len > 3`.
    `window` is the slice's staged `[width, 3]` pool window, rewritten in
    place, and `weight` the slice's `[width, 4]` taps.
    """
    comptime L = F32_LANES
    var n_head = min(seq_len, 3)
    var tail_first = max(0, seq_len - 3)
    for c in range(c_lo, c_hi, L):
        var w = _taps[L](weight, c)
        var flat = window.unsafe_load[width=4 * L](3 * c)
        var old = Array[SIMD[DType.float32, L], 3](uninitialized=True)
        comptime for j in range(3):
            old[j] = to_f32(
                flat.shuffle[_window_gather_mask[L, j]()]().slice[L]()
            )

        comptime for m in range(3):
            if m < n_head:
                var acc = SIMD[DType.float32, L](0)
                comptime for k in range(4):
                    comptime if m + k < 3:
                        acc += w[k] * old[m + k]
                    else:
                        acc += w[k] * to_f32(
                            edge_rows.unsafe_load[width=L](
                                (m + k - 3) * width + c
                            )
                        )
                head_out.unsafe_store[width=L](
                    m * width + c, from_f32[work_dtype](_activate[SILU](acc))
                )

        comptime if WRITE_STATE:
            var new = Array[SIMD[DType.float32, L], 3](uninitialized=True)
            comptime for j in range(3):
                var e = seq_len + j
                if e < 3:
                    new[j] = old[e]
                else:
                    var r = e - 3
                    var slot = r if r < 3 else 3 + r - tail_first
                    new[j] = to_f32(
                        edge_rows.unsafe_load[width=L](slot * width + c)
                    )
            var joined = (
                new[0].join(new[1]).join(new[2].join(SIMD[DType.float32, L](0)))
            )
            var packed = from_f32[state_dtype](
                joined.shuffle[_window_scatter_mask[L]()]()
            )
            comptime for part in range(3):
                window.unsafe_store[width=L](
                    3 * c + part * L, packed.slice[L, offset=part * L]()
                )


def _tile_bounds(
    tile_idx: Int, r0: Int, r1: Int, tile_rows: Int
) -> Tuple[Int, Int]:
    """Returns the row range `[tile_start, tile_end)` of body tile
    `tile_idx`."""
    var tile_start = r0 + tile_idx * tile_rows
    var tile_end = min(tile_start + tile_rows, r1)
    return tile_start, tile_end


def _tile_body_meta(
    roff: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    cursor: Int,
    tile_start: Int,
    tile_end: Int,
) -> Tuple[Int, Bool]:
    """Returns the tile's first sequence, scanned forward from `cursor`, and
    whether the tile has any body rows.

    Callers must call this for tiles in increasing `tile_start` order,
    threading each call's first result back in as the next call's `cursor`.
    """
    var first_seq = cursor
    while (
        first_seq < batch_size
        and Int(roff.unsafe_offset(first_seq + 1)[]) <= tile_start
    ):
        first_seq += 1
    var tile_has_body = False
    var b = first_seq
    while b < batch_size and Int(roff.unsafe_offset(b)[]) < tile_end:
        var lo = max(tile_start, Int(roff.unsafe_offset(b)[]) + 3)
        if lo < min(tile_end, Int(roff.unsafe_offset(b + 1)[])):
            tile_has_body = True
        b += 1
    return first_seq, tile_has_body


@always_inline
def _tile_compute[
    work_dtype: DType, //, SILU: Bool = False
](
    out_tile: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    in_tile: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    weight: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    roff: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    conv_dim: Int,
    first_seq: Int,
    tile_start: Int,
    tile_end: Int,
    in_base: Int,
    v_lo: Int,
    v_hi: Int,
):
    """Computes every sequence's body rows landing in `[tile_start,
    tile_end)`, for channels `[v_lo, v_hi)`."""
    var b = first_seq
    while b < batch_size and Int(roff.unsafe_offset(b)[]) < tile_end:
        var lo = max(tile_start, Int(roff.unsafe_offset(b)[]) + 3)
        var hi = min(tile_end, Int(roff.unsafe_offset(b + 1)[]))
        if lo < hi:
            _conv1d_body_rows[SILU=SILU](
                out_tile,
                in_tile,
                weight,
                conv_dim,
                v_lo,
                v_hi,
                lo,
                hi,
                tile_start,
                in_base,
            )
        b += 1


@always_inline
def _tile_store[
    work_dtype: DType, //
](
    thread_id: UInt32,
    conv_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    out_tile: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    roff: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    conv_dim: Int,
    row_bytes: Int,
    first_seq: Int,
    tile_start: Int,
    tile_end: Int,
    mut handles: Array[UInt32, 4 * _MAX_EDGE_SEQS],
    mut count: Int,
):
    """Submits, non-blocking, every sequence's body-row store landing in
    `[tile_start, tile_end)`."""
    var b = first_seq
    while b < batch_size and Int(roff.unsafe_offset(b)[]) < tile_end:
        var lo = max(tile_start, Int(roff.unsafe_offset(b)[]) + 3)
        var hi = min(tile_end, Int(roff.unsafe_offset(b + 1)[]))
        if lo < hi:
            _dma_submit(
                thread_id,
                conv_output.unsafe_offset(lo * conv_dim).unsafe_bitcast[
                    UInt8
                ](),
                out_tile.unsafe_offset(
                    (lo - tile_start) * conv_dim
                ).unsafe_bitcast[UInt8](),
                (hi - lo) * row_bytes,
                handles,
                count,
            )
            if count > 4 * _MAX_EDGE_SEQS - 7:
                _dma_wait_all(handles, count)
                count = 0
        b += 1


def _gated_delta_conv1d_kernel[
    work_dtype: DType,
    state_dtype: DType,
    //,
    WRITE_STATE: Bool,
    num_cores: Int,
    SILU: Bool = False,
    deferred: Bool = False,
](
    conv_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    qkv_input: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    conv_weight: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    conv_state: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    conv_dim: Int,
    state_stride: Int,
    state_elems: Int = 0,
):
    comptime LANES = conv1d_vector_lanes[work_dtype]()
    comptime W_BYTES = size_of[Scalar[work_dtype]]()
    comptime S_BYTES = size_of[Scalar[state_dtype]]()

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_dma = thread_id == DMA_THREAD
    var is_compute = Int(thread_id) < COMPUTE_THREADS
    debug_assert(
        num_cores == Int(npu_num_cores()),
        "conv1d splits rows over every core of the comptime count",
    )

    # Deferred: `conv_state` is a handle, and the DMA thread maps each
    # sequence's row from the window read to the write-back's wait.
    comptime MapT = (
        RegionMap[state_dtype, _MAX_EDGE_SEQS] if deferred else NoRegionMap
    )
    var state_map: MapT
    comptime if deferred:
        state_map = RegionMap[state_dtype, _MAX_EDGE_SEQS](
            deferred_pool[state_dtype](conv_state, state_elems)
        )
    else:
        state_map = NoRegionMap()

    var vtcm = VTCMAllocator()
    var roff = vtcm.alloc[UInt32](batch_size + 1)
    var slots = vtcm.alloc[UInt32](max(batch_size, 1))
    var weight = vtcm.alloc[Scalar[work_dtype]](conv_dim * 4)

    if is_dma:
        dma_copy(
            thread_id,
            roff.unsafe_bitcast[UInt8](),
            row_offsets.unsafe_bitcast[UInt8](),
            (batch_size + 1) * 4,
        )
        dma_copy(
            thread_id,
            slots.unsafe_bitcast[UInt8](),
            slot_idx.unsafe_bitcast[UInt8](),
            batch_size * 4,
        )
        dma_copy(
            thread_id,
            weight.unsafe_bitcast[UInt8](),
            conv_weight.unsafe_bitcast[UInt8](),
            conv_dim * 4 * W_BYTES,
        )
    _ = sync_threads(thread_id)

    # Sequence edges: every sequence's first three rows and its pool
    # write-back, for this core's slice of the channels. One core both reads
    # and writes a pool element.
    var slice_groups, first_group = _core_row_range(
        core_id, conv_dim // LANES, num_cores
    )
    var e_c0 = first_group * LANES
    var e_width = slice_groups * LANES
    var e_chunk = ceildiv(e_width // F32_LANES, COMPUTE_THREADS) * F32_LANES
    var e_lo = min(Int(thread_id) * e_chunk, e_width)
    var e_hi = min(e_lo + e_chunk, e_width)

    # One fp32 vector of slack after each window absorbs the gather's
    # over-read.
    var window_stride = 3 * e_width + 4 * F32_LANES
    var windows = vtcm.alloc[Scalar[state_dtype]](
        _MAX_EDGE_SEQS * window_stride
    )
    var edge_rows = vtcm.alloc[Scalar[work_dtype]](_MAX_EDGE_SEQS * 6 * e_width)
    var head_out = vtcm.alloc[Scalar[work_dtype]](_MAX_EDGE_SEQS * 3 * e_width)

    var next_seq = 0
    while e_width > 0:
        var ids = Array[Int, _MAX_EDGE_SEQS](fill=0)
        var count = 0
        while next_seq < batch_size and count < _MAX_EDGE_SEQS:
            if Int(roff.unsafe_offset(next_seq + 1)[]) > Int(
                roff.unsafe_offset(next_seq)[]
            ):
                ids[count] = next_seq
                count += 1
            next_seq += 1
        if count == 0:
            break

        if is_dma:
            var handles = Array[UInt32, 4 * _MAX_EDGE_SEQS](fill=0)
            var n_handles = 0
            for i in range(count):
                var b = ids[i]
                var start = Int(roff.unsafe_offset(b)[])
                var seq_len = Int(roff.unsafe_offset(b + 1)[]) - start
                var rows = edge_rows.unsafe_offset(i * 6 * e_width)
                _dma_submit(
                    thread_id,
                    windows.unsafe_offset(i * window_stride).unsafe_bitcast[
                        UInt8
                    ](),
                    state_at[deferred](
                        conv_state,
                        state_map,
                        Int(slots.unsafe_offset(b)[]),
                        state_stride * 3,
                        e_c0 * 3,
                    ).unsafe_bitcast[UInt8](),
                    3 * e_width * S_BYTES,
                    handles,
                    n_handles,
                )
                for r in range(min(seq_len, 3)):
                    _dma_submit(
                        thread_id,
                        rows.unsafe_offset(r * e_width).unsafe_bitcast[UInt8](),
                        qkv_input.unsafe_offset(
                            (start + r) * conv_dim + e_c0
                        ).unsafe_bitcast[UInt8](),
                        e_width * W_BYTES,
                        handles,
                        n_handles,
                    )
                if seq_len > 3:
                    for r in range(3):
                        _dma_submit(
                            thread_id,
                            rows.unsafe_offset(
                                (3 + r) * e_width
                            ).unsafe_bitcast[UInt8](),
                            qkv_input.unsafe_offset(
                                (start + seq_len - 3 + r) * conv_dim + e_c0
                            ).unsafe_bitcast[UInt8](),
                            e_width * W_BYTES,
                            handles,
                            n_handles,
                        )
                if n_handles > 4 * _MAX_EDGE_SEQS - 7:
                    _dma_wait_all(handles, n_handles)
                    n_handles = 0
            _dma_wait_all(handles, n_handles)
        _ = sync_threads(thread_id)

        if is_compute:
            for i in range(count):
                var b = ids[i]
                _conv1d_seq_edges[WRITE_STATE=WRITE_STATE, SILU=SILU](
                    head_out.unsafe_offset(i * 3 * e_width),
                    edge_rows.unsafe_offset(i * 6 * e_width),
                    windows.unsafe_offset(i * window_stride),
                    weight.unsafe_offset(e_c0 * 4),
                    e_width,
                    e_lo,
                    e_hi,
                    Int(roff.unsafe_offset(b + 1)[])
                    - Int(roff.unsafe_offset(b)[]),
                )
        _ = sync_threads(thread_id)

        if is_dma:
            var handles = Array[UInt32, 4 * _MAX_EDGE_SEQS](fill=0)
            var n_handles = 0
            for i in range(count):
                var b = ids[i]
                var start = Int(roff.unsafe_offset(b)[])
                var seq_len = Int(roff.unsafe_offset(b + 1)[]) - start
                for r in range(min(seq_len, 3)):
                    _dma_submit(
                        thread_id,
                        conv_output.unsafe_offset(
                            (start + r) * conv_dim + e_c0
                        ).unsafe_bitcast[UInt8](),
                        head_out.unsafe_offset(
                            (i * 3 + r) * e_width
                        ).unsafe_bitcast[UInt8](),
                        e_width * W_BYTES,
                        handles,
                        n_handles,
                    )
                comptime if WRITE_STATE:
                    _dma_submit(
                        thread_id,
                        state_at[deferred](
                            conv_state,
                            state_map,
                            Int(slots.unsafe_offset(b)[]),
                            state_stride * 3,
                            e_c0 * 3,
                        ).unsafe_bitcast[UInt8](),
                        windows.unsafe_offset(i * window_stride).unsafe_bitcast[
                            UInt8
                        ](),
                        3 * e_width * S_BYTES,
                        handles,
                        n_handles,
                    )
            _dma_wait_all(handles, n_handles)
            comptime if deferred:
                state_map.release()

    # Sequence bodies: rows whose whole window is input rows, split by row,
    # and double-buffered across tiles: the DMA thread prefetches tile N+1's
    # input while compute works tile N, and defers waiting on tile N's
    # output store until tile N+1's own store has been submitted.
    var rows_this_core, r0 = _core_row_range(
        core_id, Int(roff.unsafe_offset(batch_size)[]), num_cores
    )
    var r1 = r0 + rows_this_core
    var has_body = False
    for b in range(batch_size):
        if max(r0, Int(roff.unsafe_offset(b)[]) + 3) < min(
            r1, Int(roff.unsafe_offset(b + 1)[])
        ):
            has_body = True
    if not has_body:
        return

    var row_bytes = conv_dim * W_BYTES
    var groups = conv_dim // LANES
    var group_chunk = ceildiv(groups, COMPUTE_THREADS)
    var v_lo = min(Int(thread_id) * group_chunk, groups) * LANES
    var v_hi = min(Int(thread_id) * group_chunk + group_chunk, groups) * LANES

    # One vector of slack per region (in_tile, out_tile) absorbs the
    # allocator's alignment.
    var tile_rows_single = (vtcm.remaining() // row_bytes - 3 - 2) // 2
    assert (
        tile_rows_single >= 1
    ), "gated_delta_conv1d_fwd: conv_dim too wide for VTCM"

    if rows_this_core <= tile_rows_single:
        # The whole core's row range already fits one VTCM tile: nothing for
        # double buffering to overlap, and forcing a second, smaller tile
        # here would only add pipeline bookkeeping with no load to hide
        # behind compute. Run it as the original single-shot tile.
        var in_base = max(r0 - 3, 0)
        var in_tile = vtcm.alloc[Scalar[work_dtype]](
            (rows_this_core + 3) * conv_dim
        )
        var out_tile = vtcm.alloc[Scalar[work_dtype]](rows_this_core * conv_dim)
        if is_dma:
            dma_copy(
                thread_id,
                in_tile.unsafe_bitcast[UInt8](),
                qkv_input.unsafe_offset(in_base * conv_dim).unsafe_bitcast[
                    UInt8
                ](),
                (r1 - in_base) * row_bytes,
            )
        _ = sync_threads(thread_id)
        if is_compute:
            _tile_compute[SILU=SILU](
                out_tile,
                in_tile,
                weight,
                roff,
                batch_size,
                conv_dim,
                0,
                r0,
                r1,
                in_base,
                v_lo,
                v_hi,
            )
        _ = sync_threads(thread_id)
        if is_dma:
            var handles = Array[UInt32, 4 * _MAX_EDGE_SEQS](fill=0)
            var count = 0
            _tile_store(
                thread_id,
                conv_output,
                out_tile,
                roff,
                batch_size,
                conv_dim,
                row_bytes,
                0,
                r0,
                r1,
                handles,
                count,
            )
            _dma_wait_all(handles, count)
        return

    # Each pipeline stage needs its own in_tile (tile_rows + 3 rows) and
    # out_tile (tile_rows rows); one vector of slack per region, four
    # regions, absorbs the allocator's alignment.
    var tile_rows = (vtcm.remaining() // row_bytes - 10) // 4
    assert tile_rows >= 1, "gated_delta_conv1d_fwd: conv_dim too wide for VTCM"

    var in_tile = Array[Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    var out_tile = Array[Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin], 2](
        uninitialized=True
    )
    in_tile[0] = vtcm.alloc[Scalar[work_dtype]]((tile_rows + 3) * conv_dim)
    out_tile[0] = vtcm.alloc[Scalar[work_dtype]](tile_rows * conv_dim)
    in_tile[1] = vtcm.alloc[Scalar[work_dtype]]((tile_rows + 3) * conv_dim)
    out_tile[1] = vtcm.alloc[Scalar[work_dtype]](tile_rows * conv_dim)

    var num_tiles = ceildiv(r1 - r0, tile_rows)
    var meta_cursor = 0

    var t_lo = Array[Int, 2](fill=0)
    var t_hi = Array[Int, 2](fill=0)
    var in_base = Array[Int, 2](fill=0)
    var first_seq = Array[Int, 2](fill=0)
    var tile_has_body = Array[Bool, 2](fill=False)
    var load_handle = Array[UInt32, 2](fill=0)
    var store_handles = Array[Array[UInt32, 4 * _MAX_EDGE_SEQS], 2](
        uninitialized=True
    )
    store_handles[0] = Array[UInt32, 4 * _MAX_EDGE_SEQS](fill=0)
    store_handles[1] = Array[UInt32, 4 * _MAX_EDGE_SEQS](fill=0)
    var store_count = Array[Int, 2](fill=0)

    var buf = DoubleBufferState()
    t_lo[buf.curr], t_hi[buf.curr] = _tile_bounds(0, r0, r1, tile_rows)
    in_base[buf.curr] = max(t_lo[buf.curr] - 3, 0)
    first_seq[buf.curr], tile_has_body[buf.curr] = _tile_body_meta(
        roff, batch_size, meta_cursor, t_lo[buf.curr], t_hi[buf.curr]
    )
    meta_cursor = first_seq[buf.curr]
    if is_dma and tile_has_body[buf.curr]:
        load_handle[buf.curr] = DMAOps.submit_linear_copy(
            thread_id,
            qkv_input.unsafe_offset(
                in_base[buf.curr] * conv_dim
            ).unsafe_bitcast[UInt8](),
            (t_hi[buf.curr] - in_base[buf.curr]) * row_bytes,
            in_tile[buf.curr].unsafe_bitcast[UInt8](),
            0,
        )

    for tile_idx in range(num_tiles - 1):
        var prev_has_body = tile_has_body[buf.next]

        t_lo[buf.next], t_hi[buf.next] = _tile_bounds(
            tile_idx + 1, r0, r1, tile_rows
        )
        in_base[buf.next] = max(t_lo[buf.next] - 3, 0)
        first_seq[buf.next], tile_has_body[buf.next] = _tile_body_meta(
            roff, batch_size, meta_cursor, t_lo[buf.next], t_hi[buf.next]
        )
        meta_cursor = first_seq[buf.next]

        if is_dma:
            if tile_has_body[buf.next]:
                load_handle[buf.next] = DMAOps.submit_linear_copy(
                    thread_id,
                    qkv_input.unsafe_offset(
                        in_base[buf.next] * conv_dim
                    ).unsafe_bitcast[UInt8](),
                    (t_hi[buf.next] - in_base[buf.next]) * row_bytes,
                    in_tile[buf.next].unsafe_bitcast[UInt8](),
                    0,
                )
            if tile_has_body[buf.curr]:
                _ = DMAOps.wait(load_handle[buf.curr])
        _ = sync_threads(thread_id)

        if tile_has_body[buf.curr] and is_compute:
            _tile_compute[SILU=SILU](
                out_tile[buf.curr],
                in_tile[buf.curr],
                weight,
                roff,
                batch_size,
                conv_dim,
                first_seq[buf.curr],
                t_lo[buf.curr],
                t_hi[buf.curr],
                in_base[buf.curr],
                v_lo,
                v_hi,
            )
        _ = sync_threads(thread_id)

        if is_dma:
            if tile_has_body[buf.curr]:
                store_count[buf.curr] = 0
                _tile_store(
                    thread_id,
                    conv_output,
                    out_tile[buf.curr],
                    roff,
                    batch_size,
                    conv_dim,
                    row_bytes,
                    first_seq[buf.curr],
                    t_lo[buf.curr],
                    t_hi[buf.curr],
                    store_handles[buf.curr],
                    store_count[buf.curr],
                )
            if tile_idx != 0 and prev_has_body:
                _dma_wait_all(store_handles[buf.next], store_count[buf.next])

        buf.toggle()

    # Tail: finish the last tile, already prefetched into buf.curr.
    if is_dma and tile_has_body[buf.curr]:
        _ = DMAOps.wait(load_handle[buf.curr])
    _ = sync_threads(thread_id)

    if tile_has_body[buf.curr] and is_compute:
        _tile_compute[SILU=SILU](
            out_tile[buf.curr],
            in_tile[buf.curr],
            weight,
            roff,
            batch_size,
            conv_dim,
            first_seq[buf.curr],
            t_lo[buf.curr],
            t_hi[buf.curr],
            in_base[buf.curr],
            v_lo,
            v_hi,
        )
    _ = sync_threads(thread_id)

    if is_dma:
        if tile_has_body[buf.curr]:
            store_count[buf.curr] = 0
            _tile_store(
                thread_id,
                conv_output,
                out_tile[buf.curr],
                roff,
                batch_size,
                conv_dim,
                row_bytes,
                first_seq[buf.curr],
                t_lo[buf.curr],
                t_hi[buf.curr],
                store_handles[buf.curr],
                store_count[buf.curr],
            )
        if num_tiles > 1 and tile_has_body[buf.next]:
            _dma_wait_all(store_handles[buf.next], store_count[buf.next])
        if tile_has_body[buf.curr]:
            _dma_wait_all(store_handles[buf.curr], store_count[buf.curr])


def gated_delta_conv1d_fwd_npu[
    work_dtype: DType,
    state_dtype: DType,
    //,
    *,
    KERNEL_SIZE: Int,
    WRITE_STATE: Bool = True,
    SILU: Bool = False,
](
    conv_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    qkv_input: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    conv_weight: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    conv_state: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    conv_dim: Int,
    ctx: DeviceContext,
    state_stride: Int = 0,
) raises:
    """Runs the conv over a ragged batch, one launch across every core.

    All tensors are row-major and contiguous: `qkv_input` and `conv_output`
    step `conv_dim` per token, `conv_weight` steps `KERNEL_SIZE` per channel,
    and the pool steps `conv_dim * (KERNEL_SIZE - 1)` per slot.

    Parameters:
        work_dtype: The dtype of the input, weight and output.
        state_dtype: The dtype of the conv-state pool.
        KERNEL_SIZE: The conv width.
        WRITE_STATE: Whether to write each sequence's last window back.
        SILU: Whether each output is SiLU of the fp32 sum,
            for fp32 activations only.

    Args:
        conv_output: The `[total_seq_len, conv_dim]` output.
        qkv_input: The `[total_seq_len, conv_dim]` input.
        conv_weight: The `[conv_dim, KERNEL_SIZE]` weights.
        conv_state: The `[max_slots, conv_dim, KERNEL_SIZE - 1]` pool.
        slot_idx: The `[batch_size]` pool slot of each sequence.
        row_offsets: The `[batch_size + 1]` ragged row offsets.
        batch_size: The number of sequences.
        conv_dim: The channel count, a multiple of
            `conv1d_vector_lanes[work_dtype]()`.
        ctx: The device context.
        state_stride: The pool's channel stride, or 0 for `conv_dim`.

    Raises:
        If `conv_dim` is not a whole number of vectors, or the launch fails.
    """
    comptime assert KERNEL_SIZE == 4, (
        "gated_delta_conv1d_fwd_npu: the taps are deinterleaved for"
        " kernel_size 4"
    )
    comptime assert (
        not SILU or work_dtype == DType.float32
    ), "gated_delta_conv1d_fwd_npu: SILU takes fp32 activations only"

    comptime LANES = conv1d_vector_lanes[work_dtype]()
    if conv_dim % LANES != 0:
        raise Error(
            "gated_delta_conv1d_fwd_npu: conv_dim must be a multiple of ",
            LANES,
        )

    comptime kernel = _gated_delta_conv1d_kernel[
        work_dtype=work_dtype,
        state_dtype=state_dtype,
        WRITE_STATE=WRITE_STATE,
        SILU=SILU,
        num_cores=DRAGONFLY_NUM_CORES,
    ]
    var stride = state_stride if state_stride > 0 else conv_dim
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        conv_output,
        qkv_input,
        conv_weight,
        conv_state,
        slot_idx,
        row_offsets,
        batch_size,
        conv_dim,
        stride,
        0,
    )


def gated_delta_conv1d_fwd_scalar_npu[
    work_dtype: DType,
    state_dtype: DType,
    //,
    *,
    KERNEL_SIZE: Int,
    WRITE_STATE: Bool = True,
    SILU: Bool = False,
](
    conv_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    qkv_input: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    conv_weight: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    conv_state: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    conv_dim: Int,
    ctx: DeviceContext,
    state_stride: Int = 0,
) raises:
    """Runs the conv over a ragged batch, one channel per work-item.

    The fallback for a `conv_dim` that is not a whole number of
    `conv1d_vector_lanes[work_dtype]()` channels, with the same operands and
    results as `gated_delta_conv1d_fwd_npu`.

    Parameters:
        work_dtype: The dtype of the input, weight and output.
        state_dtype: The dtype of the conv-state pool.
        KERNEL_SIZE: The conv width.
        WRITE_STATE: Whether to write each sequence's last window back.
        SILU: Whether each output is SiLU of the fp32 sum,
            for fp32 activations only.

    Args:
        conv_output: The `[total_seq_len, conv_dim]` output.
        qkv_input: The `[total_seq_len, conv_dim]` input.
        conv_weight: The `[conv_dim, KERNEL_SIZE]` weights.
        conv_state: The `[max_slots, conv_dim, KERNEL_SIZE - 1]` pool.
        slot_idx: The `[batch_size]` pool slot of each sequence.
        row_offsets: The `[batch_size + 1]` ragged row offsets.
        batch_size: The number of sequences.
        conv_dim: The channel count.
        ctx: The device context.
        state_stride: The pool's channel stride, or 0 for `conv_dim`.

    Raises:
        If the launch fails.
    """
    comptime assert (
        KERNEL_SIZE >= 2
    ), "gated_delta_conv1d_fwd on QAIC: kernel_size must be >= 2"
    comptime assert (
        not SILU or work_dtype == DType.float32
    ), "gated_delta_conv1d_fwd_scalar_npu: SILU takes fp32 activations only"
    comptime K_MINUS_1 = KERNEL_SIZE - 1

    var p_out = conv_output
    var p_in = qkv_input
    var p_w = conv_weight
    var p_state = conv_state
    var p_slot = slot_idx
    var p_roff = row_offsets
    var v_conv_dim = conv_dim
    var v_stride = state_stride if state_stride > 0 else conv_dim

    @__allow_legacy_any_origin_fields
    def conv_body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var p_out,
        var p_in,
        var p_w,
        var p_state,
        var p_slot,
        var p_roff,
        var v_conv_dim,
        var v_stride,
    }:
        var idx = rebind[IndexList[2]](coord_to_index_list(coord))
        var batch_item = idx[0]
        var channel = idx[1]

        var seq_start = Int(p_roff.unsafe_offset(batch_item)[])
        var seq_end = Int(p_roff.unsafe_offset(batch_item + 1)[])
        var state_base = (
            Int(p_slot.unsafe_offset(batch_item)[]) * v_stride + channel
        ) * K_MINUS_1

        var taps = SIMD[DType.float32, KERNEL_SIZE](0)
        comptime for k in range(KERNEL_SIZE):
            taps[k] = Float32(p_w.unsafe_offset(channel * KERNEL_SIZE + k)[])

        var window = Array[Float32, K_MINUS_1](uninitialized=True)
        comptime for j in range(K_MINUS_1):
            window[j] = Float32(p_state.unsafe_offset(state_base + j)[])

        for t in range(seq_start, seq_end):
            var x = Float32(p_in.unsafe_offset(t * v_conv_dim + channel)[])
            var acc = taps[0] * window[0]
            comptime for k in range(1, K_MINUS_1):
                acc += taps[k] * window[k]
            acc += taps[K_MINUS_1] * x
            p_out.unsafe_offset(t * v_conv_dim + channel)[] = Scalar[
                work_dtype
            ](_activate[SILU](acc))
            comptime for j in range(K_MINUS_1 - 1):
                window[j] = window[j + 1]
            window[K_MINUS_1 - 1] = x

        comptime if WRITE_STATE:
            comptime for j in range(K_MINUS_1):
                p_state.unsafe_offset(state_base + j)[] = Scalar[state_dtype](
                    window[j]
                )

    elementwise[simd_width=1](
        conv_body,
        Coord(IndexList[2](batch_size, conv_dim)),
        ctx,
    )
