# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Joins states across the participants of a row on a GPU.

`lanes` joins the lanes of an aligned group of a warp and `workers` joins the
threads of a block; `WarpReducer` and `BlockReducer` are the `Reducer`s built
on them. Every participant gets the result.
"""

from std.bit import log2_floor
from std.sys import size_of
from std.sys.info import is_apple_gpu

from max.gpu import WARP_SIZE, barrier, lane_id, syncwarp, thread_idx, warp_id
from max.gpu.primitives import block, warp

from .. import fold
from ..reduce_op import ReduceOp, Reducer

# A state with more fields than this goes through shared memory: one
# shuffle per field per step stops paying for itself.
comptime _SHUFFLE_MAX_FIELDS = 4


@inline(.always)
def _fits_shuffle[S: ReduceOp]() -> Bool:
    """Returns whether every field of `S` moves in one shuffle per step."""
    comptime count = reflect[S].field_count()
    var fits = count <= _SHUFFLE_MAX_FIELDS
    comptime for i in range(count):
        comptime bytes = size_of[reflect[S].field_types()[i]]()
        fits = fits and (bytes == 1 or bytes == 2 or bytes == 4 or bytes == 8)
    return fits


@inline(.always)
def _shuffle_join[S: ReduceOp, group: Int](mut state: S):
    """Joins `state` across each aligned group of `group` lanes with a
    `shuffle_xor` butterfly; every lane ends with its group's join.

    Each field moves at its own size, so a 2-byte or 1-byte field needs no
    packing into a word with its neighbours.
    """
    comptime for step in reversed(range(log2_floor(group))):
        var stride = UInt32(1 << step)
        var partner = state
        comptime for i in range(reflect[S].field_count()):
            comptime bytes = size_of[reflect[S].field_types()[i]]()
            comptime offset = reflect[S].field_offset[index=i]()
            var mine = (
                Pointer(to=state).unsafe_bitcast[UInt8]().unsafe_offset(offset)
            )
            var theirs = (
                Pointer(to=partner)
                .unsafe_bitcast[UInt8]()
                .unsafe_offset(offset)
            )
            comptime if bytes == 8:
                theirs.unsafe_bitcast[UInt64]()[] = warp.shuffle_xor(
                    mine.unsafe_bitcast[UInt64]()[], stride
                )
            elif bytes == 4:
                theirs.unsafe_bitcast[UInt32]()[] = warp.shuffle_xor(
                    mine.unsafe_bitcast[UInt32]()[], stride
                )
            elif bytes == 2:
                theirs.unsafe_bitcast[UInt16]()[] = warp.shuffle_xor(
                    UInt32(mine.unsafe_bitcast[UInt16]()[]), stride
                ).cast[DType.uint16]()
            else:
                theirs[] = warp.shuffle_xor(UInt32(mine[]), stride).cast[
                    DType.uint8
                ]()
        state.join(partner)


@inline(.always)
def lanes[
    S: ReduceOp, //, warps_per_block: Int, group: Int = WARP_SIZE
](mut state: S):
    """Joins `state` across each aligned group of `group` lanes of a warp;
    every lane ends with its group's join.

    A small state moves through registers (`_shuffle_join`). A larger one
    goes through the group's slice of shared memory, with a `syncwarp` after
    every step: the lanes diverge on `lane < stride`, and a block-wide
    barrier would deadlock a warp that has no row to join.

    Parameters:
        S: The monoid.
        warps_per_block: The warps of the launching block; the shared
            memory holds one slot per lane of the block.
        group: The lanes that join, a power of two up to `WARP_SIZE`.

    Args:
        state: This lane's state; on return, its group's join.
    """
    comptime assert (
        group > 0 and group & (group - 1) == 0 and group <= WARP_SIZE
    ), "a lane group is a power of two up to WARP_SIZE"
    comptime if _fits_shuffle[S]():
        _shuffle_join[S, group](state)
    else:
        @__address_space(.shared)
        var storage = Array[S, warps_per_block * WARP_SIZE](uninitialized=True)
        var slots = storage.unsafe_ptr()
        var base = (
            Int(warp_id()) * WARP_SIZE + (Int(lane_id()) // group) * group
        )
        var lane = Int(lane_id()) % group
        slots.unsafe_offset(base + lane)[] = state
        syncwarp()
        comptime steps = log2_floor(group)
        comptime for level in range(steps):
            comptime stride = 1 << (steps - 1 - level)
            if lane < stride:
                var joined = slots.unsafe_offset(base + lane)[]
                joined.join(slots.unsafe_offset(base + lane + stride)[])
                slots.unsafe_offset(base + lane)[] = joined
            syncwarp()
        state = slots.unsafe_offset(base)[]


@inline(.always)
def workers[S: ReduceOp, //, block_size: Int](mut state: S):
    """Joins `state` across the `block_size` threads of a block; every
    thread ends with the block's join.

    A small state joins within each warp, then warp 0 joins one state per
    warp from shared memory. A larger one takes a shared-memory tree over
    every thread.

    Parameters:
        S: The monoid.
        block_size: The threads of the launching block.

    Args:
        state: This thread's state; on return, the block's join.
    """
    comptime assert (
        block_size % WARP_SIZE == 0
        and block_size & (block_size - 1) == 0
        and block_size // WARP_SIZE <= WARP_SIZE
    ), "a block is a power of two of whole warps, at most WARP_SIZE warps"
    comptime if _fits_shuffle[S]():
        _shuffle_join[S, WARP_SIZE](state)
        comptime warps = block_size // WARP_SIZE
        @__address_space(.shared)
        var storage = Array[S, warps](uninitialized=True)
        var slots = storage.unsafe_ptr()
        var warp_index = Int(warp_id())
        var lane = Int(lane_id())
        if lane == 0:
            slots.unsafe_offset(warp_index)[] = state
        barrier()
        if warp_index == 0:
            state = slots.unsafe_offset(lane)[] if lane < warps else S()
            _shuffle_join[S, WARP_SIZE](state)
            if lane == 0:
                slots[] = state
        barrier()
        state = slots[]
    else:
        @__address_space(.shared)
        var storage = Array[S, block_size](uninitialized=True)
        var slots = storage.unsafe_ptr()
        var thread = Int(thread_idx.x)
        slots.unsafe_offset(thread)[] = state
        barrier()
        comptime steps = log2_floor(block_size)
        comptime for level in range(steps):
            comptime stride = 1 << (steps - 1 - level)
            if thread < stride:
                var joined = slots.unsafe_offset(thread)[]
                joined.join(slots.unsafe_offset(thread + stride)[])
                slots.unsafe_offset(thread)[] = joined
            barrier()
        state = slots[]
    # The last read of `slots` has no barrier after it, so a fast warp's
    # next join could overwrite a slot a slow warp still reads. Apple GPUs
    # lose this race (seen as run-to-run differences in layer_norm).
    comptime if is_apple_gpu():
        barrier()


@inline(.always)
def _widened[dtype: DType]() -> DType:
    """Returns the type a warp or block reduction runs in for `dtype`: the
    hardware reduces 32-bit and wider values, so narrower integers and
    `bool` widen to 32 bits."""
    comptime if dtype == DType.bool or (
        dtype.is_integral() and size_of[dtype]() < 4
    ):
        return DType.int32 if dtype.is_signed() else DType.uint32
    else:
        return dtype


struct WarpReducer[warps_per_block: Int, group: Int = WARP_SIZE](
    Reducer, TrivialRegisterPassable
):
    """A `Reducer` whose participants are an aligned group of lanes of one
    warp: the whole warp, or the group a short row gets.

    Parameters:
        warps_per_block: The warps of the launching block.
        group: The lanes that share a row, a power of two up to
            `WARP_SIZE`.
    """

    @inline(.always)
    def __init__(out self):
        """Returns the reducer."""
        pass

    @inline(.always)
    def sum[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the sum of every lane of `value` across the group.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This thread's lanes.

        Returns:
            The sum, on every lane of the group.
        """
        comptime wide = _widened[dtype]()
        return warp.lane_group_sum[num_lanes=Self.group](
            value.cast[wide]().reduce_add()
        ).cast[dtype]()

    @inline(.always)
    def max[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the maximum of every lane of `value` across the group.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This thread's lanes.

        Returns:
            The maximum, on every lane of the group.
        """
        comptime wide = _widened[dtype]()
        return warp.lane_group_max[num_lanes=Self.group](
            value.cast[wide]().reduce_max()
        ).cast[dtype]()

    @inline(.always)
    def min[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the minimum of every lane of `value` across the group.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This thread's lanes.

        Returns:
            The minimum, on every lane of the group.
        """
        comptime wide = _widened[dtype]()
        return warp.lane_group_min[num_lanes=Self.group](
            value.cast[wide]().reduce_min()
        ).cast[dtype]()

    @inline(.always)
    def fold[S: ReduceOp](self, state: S) -> S.Lanes[1]:
        """Folds this thread's lanes, then joins across the group.

        Parameters:
            S: The monoid.

        Args:
            state: This thread's state.

        Returns:
            The group's join, on every lane of the group.
        """
        var one = fold.lanes(state)
        lanes[Self.warps_per_block, Self.group](one)
        return one


struct BlockReducer[block_size: Int](Reducer, TrivialRegisterPassable):
    """A `Reducer` whose participants are the threads of one block.

    Parameters:
        block_size: The threads of the launching block.
    """

    @inline(.always)
    def __init__(out self):
        """Returns the reducer."""
        pass

    @inline(.always)
    def sum[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the sum of every lane of `value` across the block.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This thread's lanes.

        Returns:
            The sum, on every thread.
        """
        comptime wide = _widened[dtype]()
        return block.sum[block_size=Self.block_size, broadcast=True](
            value.cast[wide]().reduce_add()
        ).cast[dtype]()

    @inline(.always)
    def max[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the maximum of every lane of `value` across the block.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This thread's lanes.

        Returns:
            The maximum, on every thread.
        """
        comptime wide = _widened[dtype]()
        return block.max[block_size=Self.block_size, broadcast=True](
            value.cast[wide]().reduce_max()
        ).cast[dtype]()

    @inline(.always)
    def min[
        dtype: DType, width: SIMDLength, //
    ](self, value: SIMD[dtype, width]) -> Scalar[dtype]:
        """Returns the minimum of every lane of `value` across the block.

        Parameters:
            dtype: The element type.
            width: The number of lanes.

        Args:
            value: This thread's lanes.

        Returns:
            The minimum, on every thread.
        """
        comptime wide = _widened[dtype]()
        return block.min[block_size=Self.block_size, broadcast=True](
            value.cast[wide]().reduce_min()
        ).cast[dtype]()

    @inline(.always)
    def fold[S: ReduceOp](self, state: S) -> S.Lanes[1]:
        """Folds this thread's lanes, then joins across the block.

        Parameters:
            S: The monoid.

        Args:
            state: This thread's state.

        Returns:
            The block's join, on every thread.
        """
        var one = fold.lanes(state)
        workers[Self.block_size](one)
        return one
