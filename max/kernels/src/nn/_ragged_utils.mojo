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

from std.sys.info import simd_width_of

from max.algorithm.functional import elementwise
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu
from algorithm.bisect import bisect_right
from layout import TileTensor
from layout import Coord
from layout.coord import DynamicCoord


@inline(.always)
def get_batch_from_row_offsets(
    row_offsets: TileTensor[mut=False, .uint32, ...], tok_idx: Int
) -> Int:
    """Calculate the batch_idx for the given flattened token_idx using row_offsets.
    """
    comptime assert row_offsets.flat_rank == 1

    var row_offsets_size = row_offsets.num_elements()

    assert tok_idx >= 0 and tok_idx < Int(
        row_offsets[row_offsets_size - 1]
    ), "tok_idx is out of range of row_offsets"

    # The last batch whose first row is at or before `tok_idx`; the final
    # offset is the total, so the search stops before it.
    return max(
        bisect_right(
            row_offsets_size - 1,
            tok_idx,
            lambda i {row_offsets}: Int(row_offsets[i]),
        )
        - 1,
        0,
    )


@inline(.always)
def get_batch_and_token_idx_from_row_offsets(
    row_offsets: TileTensor[mut=False, .uint32, ...], tok_idx: Int
) -> Tuple[Int, Int]:
    """Calculate the batch_idx for the given flattened token_idx using row_offsets.
    """
    comptime assert row_offsets.flat_rank == 1

    var batch_idx = get_batch_from_row_offsets(row_offsets, tok_idx)
    var batch_start = row_offsets[batch_idx]
    assert tok_idx >= Int(
        batch_start
    ), "tok_idx is before its batch's first row"
    return batch_idx, Int(UInt32(tok_idx) - batch_start)


def merge_ragged_tensors[
    rank: Int,
    dtype: DType,
    //,
    padded_b: Bool = False,
](
    c: TileTensor[mut=True, dtype, ...],
    c_row_offsets: TileTensor[mut=True, .uint32, ...],
    a: TileTensor[mut=False, dtype, ...],
    a_row_offsets: TileTensor[mut=False, .uint32, ...],
    b: TileTensor[mut=False, dtype, ...],
    b_row_offsets: TileTensor[mut=False, .uint32, ...],
    ctx: DeviceContext,
) raises:
    """Merges two ragged tensors batch by batch.

    Batch `i` of the output holds the `a` rows of batch `i`, then the
    `b` rows of batch `i`. `a` may carry padding rows past its live
    total, as a padded bucket does: they copy to the end of the output,
    after every row of `b`. With `padded_b`, `b` may carry padding rows
    past its live total: they copy after the last batch's rows. The
    output offsets skip both.
    """
    comptime assert c.flat_rank == rank, "c.flat_rank must equal rank"
    comptime assert a.flat_rank == rank, "a.flat_rank must equal rank"
    comptime assert b.flat_rank == rank, "b.flat_rank must equal rank"
    comptime assert (
        c_row_offsets.flat_rank == 1
    ), "c_row_offsets.flat_rank must be 1"
    comptime assert (
        a_row_offsets.flat_rank == 1
    ), "a_row_offsets.flat_rank must be 1"
    comptime assert (
        b_row_offsets.flat_rank == 1
    ), "b_row_offsets.flat_rank must be 1"

    @inline(.always)
    def merge_fn[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == rank, "Invalid rank passed to the kernel"

        var a_tensor_size = Int(a.dim[0]())
        var is_tensor_a = Int(idx[0]) < a_tensor_size

        var src_row_idx = Int(idx[0])
        # Rows of a padded `a` past its live total belong to no batch.
        var is_a_padding = is_tensor_a and src_row_idx >= Int(
            a_row_offsets[Int(a_row_offsets.dim[0]()) - 1]
        )
        var batch_id: Int
        if is_a_padding:
            batch_id = Int(a_row_offsets.dim[0]()) - 2
        elif is_tensor_a:
            batch_id = get_batch_from_row_offsets(a_row_offsets, src_row_idx)
        else:
            src_row_idx -= a_tensor_size
            comptime if padded_b:
                # The padding tail repeats the last batch.
                if src_row_idx < Int(
                    b_row_offsets[Int(b_row_offsets.dim[0]()) - 1]
                ):
                    batch_id = get_batch_from_row_offsets(
                        b_row_offsets, src_row_idx
                    )
                else:
                    batch_id = Int(b_row_offsets.dim[0]()) - 2
            else:
                batch_id = get_batch_from_row_offsets(
                    b_row_offsets, src_row_idx
                )

        var dst_row_idx: Int = src_row_idx

        if is_a_padding:
            # Past every row of `b` too, so that no live row is overwritten.
            dst_row_idx += Int(b.dim[0]())
        elif is_tensor_a:
            dst_row_idx += Int(b_row_offsets[batch_id])
        else:
            dst_row_idx += Int(a_row_offsets[batch_id + 1])

        # Both coordinates keep `idx`'s trailing elements and carry their own
        # row: the source row to load from, and the row to store to.
        var src_idx = DynamicCoord[.int, rank]()
        var dst_idx = DynamicCoord[.int, rank]()
        comptime for i in range(1, rank):
            src_idx.replace_dynamic[i](Int(idx[i]))
            dst_idx.replace_dynamic[i](Int(idx[i]))
        src_idx.replace_dynamic[0](src_row_idx)
        dst_idx.replace_dynamic[0](dst_row_idx)

        # The elementwise function takes care of handling the scenario where
        # tensors' last dimension is not multiple of simdwidth. It will call
        # this `merge_fn`function with width = 1 for the last few elements.
        var val: SIMD[dtype, width]
        if is_tensor_a:
            val = a.load[width=width](src_idx)
        else:
            val = b.load[width=width](src_idx)

        c.store(dst_idx, val)

        # Update the row offsets if this is the first element of the batch
        var is_first_element = (
            is_tensor_a
            and not is_a_padding
            and src_row_idx == Int(a_row_offsets[batch_id])
        )

        comptime for i in range(1, rank):
            if idx[i].value() != 0:
                is_first_element = False

        if is_first_element:
            c_row_offsets[batch_id] = UInt32(dst_row_idx)

            # No next batch writes the trailing boundary, so the last one does,
            # using the same `a_off + b_off` sum as every other boundary. Not
            # the buffers' combined extent: that agrees only when each input is
            # exactly its ragged content, which a padded bucket is not.
            if batch_id == Int(c_row_offsets.dim[0]()) - 2:
                c_row_offsets[batch_id + 1] = UInt32(
                    Int(a_row_offsets[batch_id + 1])
                    + Int(b_row_offsets[batch_id + 1])
                )

    comptime target_simd_width = simd_width_of[dtype, target=ctx.target]()
    comptime kernel_simd_width = 1 if rank == 1 else target_simd_width

    elementwise[
        simd_width=kernel_simd_width,
        _trace_description="merge_ragged_tensors",
    ](merge_fn, c.layout.shape_coord(), ctx)


def eagle_prefill_shift_tokens[
    dtype: DType
](
    output: TileTensor[mut=True, dtype, ...],
    tokens: TileTensor[mut=False, dtype, ...],
    offsets: TileTensor[mut=False, .uint32, ...],
    shift_next_tokens: TileTensor[mut=False, dtype, ...],
    ctx: DeviceContext,
) raises:
    """Shift ragged tokens left by 1 per request, appending bonus tokens."""
    comptime assert output.flat_rank == 1
    comptime assert tokens.flat_rank == 1
    comptime assert offsets.flat_rank == 1
    comptime assert shift_next_tokens.flat_rank == 1

    @inline(.always)
    def shift_fn[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == 1

        var i = Int(idx[0])

        # Shift left by 1 per batch, append bonus token
        var batch_id = get_batch_from_row_offsets(offsets, i)
        var end = Int(offsets[batch_id + 1])

        if i < end - 1:
            # Not the last position: copy from next position
            output.store((i,), tokens.load((i + 1,)))
        else:
            # Last position in batch: append shift_next_tokens
            output.store(
                (i,),
                shift_next_tokens.load((batch_id,)),
            )

    var shape = Coord(Int(output.dim[0]()))

    elementwise[
        simd_width=1,
        _trace_description="eagle_prefill_shift_tokens",
    ](shift_fn, shape, ctx)
