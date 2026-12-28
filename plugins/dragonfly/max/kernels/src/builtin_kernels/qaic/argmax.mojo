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
"""Dragonfly overlay of `mo.reduce.arg_max`.

Without it, the graph compiler fuses the stock `ArgMax` monoid
into a generated rowwise kernel, which has no dragonfly path.
The results follow that monoid: ties go to the lower index, a NaN never wins,
and a row with no value above the dtype's lowest gets index 0.

Floats compare as monotone uint32 keys, with NaN below every real value,
because a float compare on the device can let a NaN win.

A few long last-axis rows, such as those of logits,
are each split across every compute thread of every core,
and the per-thread partials meet in the workspace after a barrier.
Each core's DMA thread copies the core's slice of the rows into VTCM,
one tile ahead of the scan.
Other rows are scanned whole, one per thread.
"""

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
    Workspace,
    workspace_to_tile_tensor,
)

from std.collections import Array
from std.math import align_down, ceildiv, inf, iota
from std.sys import size_of

from qaic_max.sync import sync_threads
from qaic_max.target import dma_thread_id, npu_core_idx, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .declarative import LaunchConfig
from .fused_token_sampling import _NUM_COMPUTE_THREADS, _W, _work_split
from .reduce import _reduce_view
from .utils import DRAGONFLY_NUM_CORES, global_barrier, monotone_key
from qaic_max.dma import DMAOps

comptime _slots = DRAGONFLY_NUM_CORES * _NUM_COMPUTE_THREADS
"""Compute threads in one launch, each with its own scratch slot per row."""

comptime _dma_thread = UInt32(dma_thread_id())

comptime _tile_bytes = 64 * 1024
"""Bytes in each of a core's two VTCM tiles."""


@inline(.always)
def _split_rows(num_outer: Int, axis_len: Int, inner: Int) -> Bool:
    """Returns whether each row is split across every compute thread.

    The split syncs every thread for each row,
    which on ai100 costs about as much as a whole-row scan of 1024 elements,
    so it wins only for rows over 1024 times longer than their count.
    """
    return inner == 1 and axis_len >= max(_slots * _W, num_outer * 1024)


@inline(.always)
def _key_dtype[dtype: DType]() -> DType:
    """Returns the type that `_key` maps a `dtype` value to."""
    return DType.uint32 if dtype.is_floating_point() else dtype


@inline(.always)
def _lowest_key[dtype: DType]() -> Scalar[_key_dtype[dtype]()]:
    """Returns the key of `-inf`, or the lowest integer.

    Only a larger key replaces it, so it is the identity of the scans.
    """
    comptime if dtype.is_floating_point():
        return rebind[Scalar[_key_dtype[dtype]()]](
            monotone_key[width=1](-inf[dtype]())
        )
    else:
        return Scalar[_key_dtype[dtype]()].min


@inline(.always)
def _key[
    dtype: DType, width: Int
](x: SIMD[dtype, width]) -> SIMD[_key_dtype[dtype](), width]:
    """Maps `x` to keys whose integer order is the order of `x`."""
    comptime if dtype.is_floating_point():
        return rebind[SIMD[_key_dtype[dtype](), width]](monotone_key(x))
    else:
        return rebind[SIMD[_key_dtype[dtype](), width]](x)


@inline(.always)
def _beats[
    dtype: DType
](
    value: Scalar[dtype], idx: Int32, best: Scalar[dtype], best_idx: Int32
) -> Bool:
    """Returns whether `(value, idx)` replaces `(best, best_idx)`."""
    return value > best or (value == best and idx < best_idx)


# TODO(HWONB-1319): The scans stay out of line,
# since vector loops written inline in a kernel entry can hang it.


@inline(.never)
def _scan_contiguous[
    dtype: DType
](
    row: ImmPointer[Scalar[dtype], _],
    start: Int,
    vec_end: Int,
    end: Int,
) -> Tuple[Scalar[_key_dtype[dtype]()], Int32]:
    """Returns the max key of `row[start:end]` and its lowest index.

    A slice with no key above `_lowest_key` returns `(_lowest_key, 0)`.
    """
    var acc = SIMD[_key_dtype[dtype](), _W](_lowest_key[dtype]())
    var acc_idx = SIMD[DType.int32, _W](0)
    var idx = iota[DType.int32, _W](Int32(start))
    var i = start
    # SAFETY: callers pass `start <= vec_end <= end` inside the row,
    # with `vec_end - start` a multiple of `_W`.
    while i < vec_end:
        var v = _key(row.unsafe_load[width=_W](i))
        var take = v.gt(acc)
        acc = take.select(v, acc)
        acc_idx = take.select(idx, acc_idx)
        idx += Int32(_W)
        i += _W
    var best = acc.reduce_max()
    var best_idx = (
        acc.eq(best)
        .select(acc_idx, SIMD[DType.int32, _W](Int32.max))
        .reduce_min()
    )
    # The tail's indices are past every lane's, so only a larger value wins.
    while i < end:
        var v = _key[width=1](row.unsafe_offset(i)[])
        if v > best:
            best = v
            best_idx = Int32(i)
        i += 1
    return (best, best_idx)


@inline(.never)
def _scan_strided[
    dtype: DType
](row: ImmPointer[Scalar[dtype], _], length: Int, stride: Int) -> Int32:
    """Returns the lowest index of the max of a strided row.

    The row is `row[0 : length * stride : stride]`.
    """
    var best = _lowest_key[dtype]()
    var best_idx = Int32(0)
    # SAFETY: the row holds `length` elements `stride` apart.
    for i in range(length):
        var v = _key[width=1](row.unsafe_offset(i * stride)[])
        if v > best:
            best = v
            best_idx = Int32(i)
    return best_idx


@inline(.always)
def _submit_tile[
    dtype: DType
](
    input: ImmPointer[Scalar[dtype], _],
    dst: MutPointer[Scalar[dtype], _],
    axis_len: Int,
    c0: Int,
    n: Int,
    tiles: Int,
    step: Int,
) -> UInt32:
    """Starts the copy of tile `step % tiles` of row `step // tiles` into `dst`.

    Each row of a core's slice is the `n` columns from `c0`.
    """
    comptime tile = _tile_bytes // size_of[dtype]()
    var r, k = divmod(step, tiles)
    var size = min(tile, n - k * tile) * size_of[dtype]()
    # SAFETY: the tile lies inside row `r` of the input, and `dst` holds a tile.
    var src = input.unsafe_offset(r * axis_len + c0 + k * tile)
    return DMAOps.submit_linear_copy(
        _dma_thread,
        src.unsafe_bitcast[UInt8](),
        size,
        dst.unsafe_bitcast[UInt8](),
        0,
    )


@inline(.never)
def _arg_max_split_kernel[
    dtype: DType, out_dtype: DType
](
    output: MutPointer[Scalar[out_dtype], MutUnsafeUntrackedOrigin],
    input: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    scratch_values: MutPointer[
        Scalar[_key_dtype[dtype]()], MutUnsafeUntrackedOrigin
    ],
    scratch_indices: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    num_rows: Int,
    length: Int,
):
    """Writes the argmax of each of the `num_rows` contiguous rows of `input`
    into `output`, with each row split across every compute thread,
    whose partials meet in the scratch.
    """
    var core = npu_core_idx()
    var thread = npu_thread_idx()
    var is_compute = thread < _NUM_COMPUTE_THREADS
    var slot = core * _NUM_COMPUTE_THREADS + thread

    comptime tile = _tile_bytes // size_of[dtype]()
    # `_split_rows` leaves every core at least one column.
    var cols = ceildiv(length, DRAGONFLY_NUM_CORES)
    var c0 = core * cols
    var n = min(cols, length - c0)
    var tiles = ceildiv(n, tile)
    var steps = num_rows * tiles
    var vtcm = VTCMAllocator[Scalar[dtype]]()
    var buf0 = vtcm.alloc(tile).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var buf1 = vtcm.alloc(tile).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var handle = Array[UInt32, 2](fill=0)
    var best = _lowest_key[dtype]()
    var best_idx = Int32(0)
    var thread_id = UInt32(thread)
    if thread_id == _dma_thread:
        handle[0] = _submit_tile(input, buf0, length, c0, n, tiles, 0)
    for step in range(steps):
        var cur = step % 2
        var cur_buf = buf0 if cur == 0 else buf1
        var next_buf = buf1 if cur == 0 else buf0
        if thread_id == _dma_thread:
            if step + 1 < steps:
                handle[1 - cur] = _submit_tile(
                    input, next_buf, length, c0, n, tiles, step + 1
                )
            _ = DMAOps.wait(handle[cur])
        sync_threads(thread_id)
        if is_compute:
            var r, k = divmod(step, tiles)
            var start, vec_end, end = _work_split(
                thread_id, 0, min(tile, n - k * tile)
            )
            var v, i = _scan_contiguous(cur_buf.as_imm(), start, vec_end, end)
            # Later tiles hold higher indices, so only a larger key wins.
            if v > best:
                best = v
                best_idx = i + Int32(c0 + k * tile)
            if k == tiles - 1:
                # SAFETY: `workspace_size` holds `num_rows * _slots` entries.
                scratch_values.unsafe_offset(r * _slots + slot)[] = best
                scratch_indices.unsafe_offset(r * _slots + slot)[] = best_idx
                best = _lowest_key[dtype]()
                best_idx = 0
        # The DMA thread refills this tile only after every scan of it.
        sync_threads(thread_id)

    global_barrier[DRAGONFLY_NUM_CORES]()

    if not is_compute:
        return
    var r = slot
    # SAFETY: `r < num_rows` and `s < _slots` stay inside the scratch,
    # and `output` holds `num_rows` indices.
    while r < num_rows:
        var best = scratch_values.unsafe_offset(r * _slots)[]
        var best_idx = scratch_indices.unsafe_offset(r * _slots)[]
        for s in range(1, _slots):
            var v = scratch_values.unsafe_offset(r * _slots + s)[]
            var i = scratch_indices.unsafe_offset(r * _slots + s)[]
            if _beats(v, i, best, best_idx):
                best = v
                best_idx = i
        output.unsafe_offset(r)[] = best_idx.cast[out_dtype]()
        r += _slots


@inline(.never)
def _arg_max_rows_kernel[
    dtype: DType, out_dtype: DType
](
    output: MutPointer[Scalar[out_dtype], MutUnsafeUntrackedOrigin],
    input: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    num_outer: Int,
    axis_len: Int,
    inner: Int,
):
    """Writes the argmax of `input`, viewed as `[num_outer, axis_len, inner]`,
    over its middle axis, into `output` as `[num_outer, inner]`,
    with each row scanned whole by one compute thread.
    """
    var thread = npu_thread_idx()
    if thread >= _NUM_COMPUTE_THREADS:
        return
    var r = npu_core_idx() * _NUM_COMPUTE_THREADS + thread
    # SAFETY: `r < num_outer * inner` indexes `output`,
    # and each row starts inside the input with `inner` between its elements.
    while r < num_outer * inner:
        var outer, col = divmod(r, inner)
        var row = input.unsafe_offset(outer * axis_len * inner + col)
        var best_idx: Int32
        if inner == 1:
            var vec_end = align_down(axis_len, _W)
            best_idx = _scan_contiguous(row, 0, vec_end, axis_len)[1]
        else:
            best_idx = _scan_strided(row, axis_len, inner)
        output.unsafe_offset(r)[] = best_idx.cast[out_dtype]()
        r += _slots


@inline(.always)
def _reduce_dim[axis: Int, rank: Int]() -> Int:
    """Returns the reduced `axis`, counted from the front."""
    return axis + rank if axis < 0 else axis


@extensibility.register("mo.reduce.arg_max", DRAGONFLY)
struct ArgMaxOp:
    """Dragonfly `mo.reduce.arg_max`, run on every core.

    The workspace holds the partials of split rows:
    `_slots` keys per row, then as many int32 indices.
    """

    @staticmethod
    def workspace_size[axis: Int](input: Some[Tensor]) -> Int:
        """Returns the bytes of the partials of split rows.

        Other rows need none, but a launch rejects a buffer at address 0,
        so the size is at least 1.
        """
        comptime reduce_dim = _reduce_dim[axis, type_of(input).rank]()
        var num_outer, axis_len, inner = _reduce_view[reduce_dim](input)
        if not _split_rows(num_outer, axis_len, inner):
            return 1
        comptime key_dtype = _key_dtype[type_of(input).dtype]()
        comptime entry_bytes = size_of[key_dtype]() + size_of[DType.int32]()
        return max(1, num_outer * _slots * entry_bytes)

    @staticmethod
    def execute_configuration[
        axis: Int
    ](output: Some[Tensor], input: Some[Tensor]) raises -> LaunchConfig:
        """Returns a launch on every core.

        A split row needs every core at its barrier.

        Raises:
            If the reduced axis is longer than an int32 index reaches.
        """
        comptime reduce_dim = _reduce_dim[axis, type_of(input).rank]()
        var _, axis_len, _ = _reduce_view[reduce_dim](input)
        if axis_len > Int(Int32.max):
            raise Error("mo.reduce.arg_max: the reduced axis exceeds int32")
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device[
        axis: Int
    ](
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        workspace: Some[Workspace],
    ):
        comptime rank = type_of(input).rank
        comptime assert type_of(output).rank == rank
        comptime dtype = type_of(input).dtype
        comptime out_dtype = type_of(output).dtype
        comptime assert dtype.is_numeric(), "arg_max needs numeric values"
        comptime assert out_dtype.is_integral(), "arg_max needs integer indices"
        comptime reduce_dim = _reduce_dim[axis, rank]()
        comptime assert 0 <= reduce_dim < rank, "arg_max axis out of range"
        # `_lowest_key` keys `-inf`, the stock identity only for these floats.
        comptime assert not dtype.is_floating_point() or dtype in (
            DType.float16,
            DType.bfloat16,
            DType.float32,
        ), "arg_max takes float16, bfloat16, or float32 floats"
        comptime key_dtype = _key_dtype[dtype]()

        var num_outer, axis_len, inner = _reduce_view[reduce_dim](input)
        if num_outer * inner == 0:
            return
        # SAFETY: the graph keeps `output` and `input` alive past this call.
        var output_ptr = (
            output.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var input_ptr = (
            input.to_tile_tensor()
            .unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        if _split_rows(num_outer, axis_len, inner):
            var entries = num_outer * _slots
            # SAFETY: the workspace outlives this call,
            # and `workspace_size` puts `entries` indices after the keys.
            var scratch_values = workspace_to_tile_tensor[key_dtype](
                workspace, entries
            ).unsafe_ptr()
            var scratch_indices = scratch_values.unsafe_offset(
                entries
            ).unsafe_bitcast[Int32]()
            _arg_max_split_kernel(
                output_ptr,
                input_ptr,
                scratch_values,
                scratch_indices,
                num_outer,
                axis_len,
            )
        else:
            _arg_max_rows_kernel(
                output_ptr, input_ptr, num_outer, axis_len, inner
            )
