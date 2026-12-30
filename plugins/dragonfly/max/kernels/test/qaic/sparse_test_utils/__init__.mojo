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

"""Shared setup and reference for the block-sparse attention tests and bench.

The indexer's output is int32 `[num_kv_heads, rows, k]`: one list of logical
128-token block ids per KV head and query row, best block first, padded with
-1. The reference attends, per row and per query head, over only the keys of
the blocks in that head's KV-head list, at their true positions.
"""

from std.math import exp as std_exp, sqrt as std_sqrt

comptime BLOCK_TOKENS = 128

# Which blocks each query row's lists select (see `fill_indexer_lists`).
comptime SELECT_ALL = 0
comptime SELECT_ROW_SUBSETS = 1
comptime SELECT_SHARED_SUBSET = 2
# `SELECT_ROW_SUBSETS` with every fourth list slot (the first of each 4-slot run,
# so the first slot of a core's share when cores take 1, 2 or 4 slots) turned
# into -1 unless it holds the row's own block: -1 inside the list, not only
# at its tail.
comptime SELECT_HOLES = 3
# `SELECT_ROW_SUBSETS` with every list whose (KV head + row) is 1 mod 3 left
# entirely -1: nothing selected, so the output row of that head must be 0.
comptime SELECT_EMPTY_ROWS = 4


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def write_score_ordered(
    list: Pointer[Int32, MutUnsafeAnyOrigin],
    list_len: Int,
    ids: Pointer[Int32, MutUnsafeAnyOrigin],
    count: Int,
    shuffle: Bool,
    mut rng: Rng,
):
    """Writes `ids[0:count]` to a list, -1 padded: in a random (score) order if
    `shuffle`, else as given (ascending, the order the dense walk has).

    Shuffles `ids` in place; entries beyond `list_len` are dropped.
    """
    for i in range(count - 1 if shuffle else 0, 0, -1):
        var j = Int(rng.next_u32() % UInt32(i + 1))
        var t = ids.unsafe_offset(i)[]
        ids.unsafe_offset(i)[] = ids.unsafe_offset(j)[]
        ids.unsafe_offset(j)[] = t
    for i in range(list_len):
        list.unsafe_offset(i)[] = ids.unsafe_offset(
            i
        )[] if i < count else Int32(-1)


def fill_indexer_lists(
    sel: Pointer[Int32, MutUnsafeAnyOrigin],
    num_lists: Int,
    batch_size: Int,
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    selected_block_count: Int,
    page_size: Int,
    mode: Int,
    mut rng: Rng,
):
    """Fills `sel` as `[num_lists, total_rows, selected_block_count]`, one list
    per KV head and query row, like the MiniMax indexer.

    `SELECT_ALL`: every block up to the row's own. `SELECT_ROW_SUBSETS`: the
    row's own block (forced in) plus random earlier ones, independently per
    list and row. `SELECT_SHARED_SUBSET`: one set per (list, request), the
    first block, the first row's own block and the last block of the request
    plus random ones, used by all of its
    rows. Every list is -1 padded; all but `SELECT_ALL` are shuffled (best block
    first), `SELECT_ALL` stays ascending so a dense walk is bit-identical.
    """
    var k = selected_block_count
    var total_rows = Int(q_offsets.unsafe_offset(batch_size)[])
    var ids = List(length=k, fill=Int32(0))
    for h in range(num_lists):
        for b in range(batch_size):
            var first_row = Int(q_offsets.unsafe_offset(b)[])
            var q_len = Int(q_offsets.unsafe_offset(b + 1)[]) - first_row
            var cache_len = Int(cache_lengths.unsafe_offset(b)[])
            var last_block = (cache_len + q_len - 1) // page_size
            var shared_count = 0
            if mode == SELECT_SHARED_SUBSET:
                # Block 0, the first row's own block and the last block always
                # in, so every row has a visible key (also inside a window).
                var first_block = cache_len // page_size
                ids[0] = Int32(0)
                shared_count = 1
                for blk in range(1, last_block):
                    if blk == first_block or (
                        shared_count < k - 2 and rng.next_unit() < 0.4
                    ):
                        ids[shared_count] = Int32(blk)
                        shared_count += 1
                if last_block > 0:
                    ids[shared_count] = Int32(last_block)
                    shared_count += 1
            for r in range(q_len):
                var own_block = (cache_len + r) // page_size
                var count = 0
                if mode == SELECT_SHARED_SUBSET:
                    count = shared_count
                else:
                    for blk in range(own_block):
                        if count < k - 1 and (
                            mode == SELECT_ALL or rng.next_unit() < 0.35
                        ):
                            ids[count] = Int32(blk)
                            count += 1
                    ids[count] = Int32(own_block)
                    count += 1
                if mode == SELECT_EMPTY_ROWS and (h + first_row + r) % 3 == 1:
                    count = 0
                var list = sel.unsafe_offset(
                    (h * total_rows + first_row + r) * k
                )
                write_score_ordered(
                    list, k, ids.unsafe_ptr(), count, mode != SELECT_ALL, rng
                )
                if mode == SELECT_HOLES:
                    for i in range(0, k, 4):
                        if Int(list.unsafe_offset(i)[]) != own_block:
                            list.unsafe_offset(i)[] = Int32(-1)


def list_selects(list: ImmPointer[Int32, _], list_len: Int, block: Int) -> Bool:
    for i in range(list_len):
        if Int(list.unsafe_offset(i)[]) == block:
            return True
    return False


def sparse_reference_fp32[
    kv_dtype: DType
](
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Scalar[kv_dtype], _],
    o_ref: MutPointer[Float32, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    lut: ImmPointer[UInt32, _],
    selected_blocks: ImmPointer[Int32, _],
    selected_block_count: Int,
    max_pages_per_seq: Int,
    batch_size: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
):
    """Computes, per query row and head, causal attention over only the blocks
    that row's KV-head list selects, with every key at its true position (and
    inside the sliding window, if any). `kv_blocks` is
    `[num_blocks, 2, page_size, n_kv_heads, head_dim]`, already dequantized.
    """
    var H = n_heads
    var Hkv = n_kv_heads
    var D = head_dim
    var group_size = H // Hkv
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))
    var row_stride = Hkv * D
    var layer_stride = page_size * row_stride
    var block_stride = 2 * layer_stride
    var total_rows = Int(q_offsets.unsafe_offset(batch_size)[])
    for b in range(batch_size):
        var q_seq_start = Int(q_offsets.unsafe_offset(b)[])
        var q_len_b = Int(q_offsets.unsafe_offset(b + 1)[]) - q_seq_start
        var cache_len_b = Int(cache_lengths.unsafe_offset(b)[])
        var kv_len_b = cache_len_b + q_len_b
        var scores = List(length=kv_len_b, fill=Float32(0))
        for h in range(H):
            var kv_h = h // group_size
            for qr in range(q_len_b):
                var row = q_seq_start + qr
                var list = selected_blocks.unsafe_offset(
                    (kv_h * total_rows + row) * selected_block_count
                )
                var q_global = cache_len_b + qr
                var max_s = Float32(-1.0e30)
                for c in range(kv_len_b):
                    var keep = (
                        c <= q_global
                        and (local_window == 0 or c > q_global - local_window)
                        and list_selects(
                            list, selected_block_count, c // BLOCK_TOKENS
                        )
                    )
                    if not keep:
                        scores[c] = Float32(-1.0e30)
                        continue
                    var page_idx, row_in_page = divmod(c, page_size)
                    var block_id = Int(
                        lut.unsafe_offset(b * max_pages_per_seq + page_idx)[]
                    )
                    var acc = Float32(0.0)
                    for d in range(D):
                        acc += (
                            q.unsafe_offset(row * H * D + h * D + d)[].cast[
                                .float32
                            ]()
                            * kv_blocks.unsafe_offset(
                                block_id * block_stride
                                + row_in_page * row_stride
                                + kv_h * D
                                + d
                            )[].cast[.float32]()
                        )
                    scores[c] = acc * inv_sqrt_d
                    if scores[c] > max_s:
                        max_s = scores[c]
                var ssum = Float32(0.0)
                for c in range(kv_len_b):
                    if scores[c] > Float32(-1.0e29):
                        scores[c] = std_exp(scores[c] - max_s)
                        ssum += scores[c]
                    else:
                        scores[c] = Float32(0.0)
                for d in range(D):
                    var acc2 = Float32(0.0)
                    for c in range(kv_len_b):
                        if scores[c] == Float32(0.0):
                            continue
                        var page_idx, row_in_page = divmod(c, page_size)
                        var block_id = Int(
                            lut.unsafe_offset(
                                b * max_pages_per_seq + page_idx
                            )[]
                        )
                        acc2 += (
                            scores[c]
                            * kv_blocks.unsafe_offset(
                                block_id * block_stride
                                + layer_stride
                                + row_in_page * row_stride
                                + kv_h * D
                                + d
                            )[].cast[.float32]()
                            / ssum
                        )
                    o_ref.unsafe_offset(row * H * D + h * D + d)[] = acc2
