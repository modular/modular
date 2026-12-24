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

from std.collections import Set
from std.math import rsqrt
from std.random import random_ui64, seed

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Coord, Idx, TileTensor, row_major
from layout._fillers import random
from std.memory import unsafe_memcpy
from nn.attention.cpu.mha import flash_attention_kv_cache
from nn.attention.mha_mask import CausalMask
from std.testing import assert_almost_equal, assert_not_equal


comptime kv_params_llama3 = KVCacheStaticParams(num_heads=8, head_size=128)
comptime llama_num_q_heads = 32
# One page per sequence holds its whole context.
comptime page_size = 128


def execute_ragged_flash_attention[
    num_q_heads: Int, dtype: DType, kv_params: KVCacheStaticParams
](
    valid_lengths_list: List[Int],
    cache_lengths_list: List[Int],
    num_layers: Int,
    layer_idx: Int,
) raises:
    comptime num_blocks = 32
    # The origins below are placeholders: only the origin-independent
    # blocks_tt_layout is queried from this alias. The collection itself is
    # built at its constructor call below, with origins inferred from the
    # argument tensors.
    comptime BlocksLayout = PagedKVCacheCollection[
        dtype,
        kv_params,
        page_size,
        MutUnsafeUntrackedOrigin,
        ImmUnsafeUntrackedOrigin,
        ImmUnsafeUntrackedOrigin,
        MutUnsafeUntrackedOrigin,
    ].blocks_tt_layout

    var batch_size = len(valid_lengths_list)
    debug_assert(
        batch_size < num_blocks,
        "batch_size passed to unit test (",
        batch_size,
        ") is larger than configured num_blocks (",
        num_blocks,
        ")",
    )
    assert len(valid_lengths_list) == len(
        cache_lengths_list
    ), "expected valid_lengths and cache_lengths size to be equal"

    var input_row_offsets_buf = List(length=batch_size + 1, fill=UInt32(0))
    var input_row_offsets = TileTensor(
        Span(input_row_offsets_buf), row_major(len(input_row_offsets_buf))
    ).reshape(Coord(Int64(batch_size + 1)))
    var cache_lengths_buf = List(length=batch_size, fill=UInt32(0))
    var cache_lengths = TileTensor(
        Span(cache_lengths_buf), row_major(len(cache_lengths_buf))
    ).reshape(Coord(Int64(batch_size)))
    var valid_lengths_buf = List(length=batch_size, fill=UInt32(0))
    var valid_lengths = TileTensor(
        Span(valid_lengths_buf), row_major(len(valid_lengths_buf))
    ).reshape(Coord(Int64(batch_size)))

    var total_length = 0
    var max_context_length = 0
    var max_prompt_length = 0
    for i in range(batch_size):
        input_row_offsets[i] = UInt32(total_length)
        cache_lengths[i] = UInt32(cache_lengths_list[i])
        valid_lengths[i] = UInt32(valid_lengths_list[i])
        max_context_length = max(
            max_context_length, cache_lengths_list[i] + valid_lengths_list[i]
        )
        max_prompt_length = max(max_prompt_length, valid_lengths_list[i])
        total_length += valid_lengths_list[i]
    input_row_offsets[batch_size] = UInt32(total_length)
    assert max_context_length <= page_size, "context must fit in one page"

    # CPU cache attention specializes its work count on the query head axis.
    var q_ragged_buf = List(
        length=total_length * num_q_heads * kv_params.head_size,
        fill=Scalar[dtype](0),
    )
    var q_ragged = TileTensor(
        Span(q_ragged_buf), row_major(len(q_ragged_buf))
    ).reshape(
        Coord(Int64(total_length), Idx[num_q_heads], Idx[kv_params.head_size])
    )
    random(q_ragged)

    var q_padded_buf = List(
        length=batch_size
        * max_prompt_length
        * num_q_heads
        * kv_params.head_size,
        fill=Scalar[dtype](0),
    )
    var q_padded = TileTensor(
        Span(q_padded_buf), row_major(len(q_padded_buf))
    ).reshape(
        Coord(
            Int64(batch_size),
            Int64(max_prompt_length),
            Idx[num_q_heads],
            Idx[kv_params.head_size],
        )
    )

    # copy over the ragged values to the padded tensor.
    # Don't worry about padded values, we won't read them.
    for bs in range(batch_size):
        var unpadded_seq_len = valid_lengths_list[bs]
        var ragged_start_idx = Int(input_row_offsets[bs])
        var padded_ptr = q_padded.ptr_at_offset(Coord(bs, 0, 0, 0))
        var ragged_ptr = q_ragged.ptr_at_offset(Coord(ragged_start_idx, 0, 0))
        unsafe_memcpy(
            dest=padded_ptr,
            src=ragged_ptr,
            count=unpadded_seq_len * num_q_heads * kv_params.head_size,
        )

    # initialize reference output
    var ref_output_buf = List(
        length=batch_size
        * max_prompt_length
        * num_q_heads
        * kv_params.head_size,
        fill=Scalar[dtype](9999),
    )
    var ref_output = TileTensor(
        Span(ref_output_buf), row_major(len(ref_output_buf))
    ).reshape(
        Coord(
            Int64(batch_size),
            Int64(max_prompt_length),
            Idx[num_q_heads],
            Idx[kv_params.head_size],
        )
    )

    var test_output_buf = List(
        length=total_length * num_q_heads * kv_params.head_size,
        fill=Scalar[dtype](-9999),
    )
    var test_output = TileTensor(
        Span(test_output_buf), row_major(len(test_output_buf))
    ).reshape(
        Coord(Int64(total_length), Idx[num_q_heads], Idx[kv_params.head_size])
    )

    # initialize our KVCache
    var kv_block_buf = List(
        length=num_blocks
        * 2
        * num_layers
        * page_size
        * kv_params.num_heads
        * kv_params.head_size,
        fill=Scalar[dtype](0),
    )
    var native_blocks_shape = Coord[*BlocksLayout.shape_types]()
    native_blocks_shape[0] = Int64(num_blocks)
    native_blocks_shape[2] = Int64(num_layers)
    var native_blocks_strides = Coord[*BlocksLayout.stride_types]()
    native_blocks_strides[1] = native_blocks_shape[2] * Int64(
        native_blocks_strides[2].value()
    )
    native_blocks_strides[0] = (
        Int64(native_blocks_shape[1].value()) * native_blocks_strides[1]
    )
    var kv_block = TileTensor(
        Span(kv_block_buf), row_major(len(kv_block_buf))
    ).reshape(BlocksLayout(native_blocks_shape, native_blocks_strides))
    random(kv_block)
    var lookup_table_buf = List(length=batch_size, fill=UInt32(0))
    var lookup_table = TileTensor(
        Span(lookup_table_buf), row_major(len(lookup_table_buf))
    ).reshape(Coord(Int64(batch_size), Int64(1)))

    # hacky way to select random blocks.
    var block_idx_set = Set[Int]()
    var idx = 0
    while idx < batch_size:
        var randval = Int(random_ui64(0, num_blocks - 1))
        if randval in block_idx_set:
            continue

        block_idx_set.add(randval)
        lookup_table[idx, 0] = UInt32(randval)
        idx += 1

    var kv_collection = PagedKVCacheCollection[
        dtype, kv_params, page_size, scales_origin=MutUnsafeUntrackedOrigin
    ](
        kv_block,
        cache_lengths.as_imm(),
        lookup_table.as_imm(),
        UInt32(max_prompt_length),
        UInt32(max_context_length),
    )

    # FIXME: K/V are disjoint views of one allocation, but origin tracking
    # cannot express that attention only reads both views.
    var k_cache = kv_collection.get_key_cache(layer_idx).unsafe_origin_cast()
    var v_cache = kv_collection.get_value_cache(layer_idx).unsafe_origin_cast()

    # ragged execution
    flash_attention_kv_cache(
        q_ragged.as_imm(),
        input_row_offsets.as_imm(),
        # Assume self attention: Q and KV sequence lengths are equal.
        input_row_offsets.as_imm(),
        k_cache,
        v_cache,
        CausalMask(),
        rsqrt(Float32(kv_params.head_size)),
        test_output,
    )
    # padded execution
    flash_attention_kv_cache(
        q_padded.as_imm(),
        k_cache,
        v_cache,
        CausalMask(),
        rsqrt(Float32(kv_params.head_size)),
        ref_output,
    )

    var ref_out = ref_output
    var test_out = test_output
    for bs in range(batch_size):
        var prompt_len = Int(valid_lengths[bs])
        var ragged_offset = Int(input_row_offsets[bs])
        for s in range(prompt_len):
            for h in range(num_q_heads):
                for hd in range(kv_params.head_size):
                    try:
                        assert_not_equal(ref_out[bs, s, h, hd][0], 9999)
                        assert_not_equal(
                            test_out[ragged_offset + s, h, hd][0], -9999
                        )
                        assert_almost_equal(
                            ref_out[bs, s, h, hd][0],
                            test_out[ragged_offset + s, h, hd][0],
                        )
                    except e:
                        print(
                            "MISMATCH:",
                            bs,
                            s,
                            h,
                            hd,
                            ref_out[bs, s, h, hd][0],
                            test_out[ragged_offset + s, h, hd][0],
                        )
                        raise e^


comptime dtype = DType.float32


def execute_flash_attention_suite() raises:
    for bs in [1, 16]:
        var ce_cache_sizes = List[Int]()
        var ce_seq_lens = List[Int]()
        var tg_cache_sizes = List[Int]()
        var tg_seq_lens = List[Int]()
        for _ in range(bs):
            tg_seq_lens.append(1)
            tg_cache_sizes.append(Int(random_ui64(1, 100)))
            ce_seq_lens.append(Int(random_ui64(1, 100)))
            ce_cache_sizes.append(0)
        print("CE", bs, dtype)
        execute_ragged_flash_attention[
            llama_num_q_heads, dtype, kv_params_llama3
        ](ce_seq_lens, ce_cache_sizes, 2, 1)

        print("TG", bs, dtype)
        execute_ragged_flash_attention[
            llama_num_q_heads, dtype, kv_params_llama3
        ](tg_seq_lens, tg_cache_sizes, 2, 0)

    # Edge-case specific tests
    # Case 0: token gen in one batch, context encoding in another
    var c0_seq_lens: List[Int] = [25, 1]
    var c0_cache_sizes: List[Int] = [0, 25]

    execute_ragged_flash_attention[llama_num_q_heads, dtype, kv_params_llama3](
        c0_seq_lens, c0_cache_sizes, 2, 0
    )


def main() raises:
    seed(42)
    execute_flash_attention_suite()
