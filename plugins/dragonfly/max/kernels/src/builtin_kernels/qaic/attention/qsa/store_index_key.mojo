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
"""The write side of the paged QSA raw index-key cache.

The indexer caches each token's key raw, before its norm and RoPE, because
`compress_keys.mojo` derives everything downstream from the raw rows. Rows
land in plane 0 of the `[pages, 2, layers, page_size, head_dim]` pool at the
address `_qsa_cache_row` gives, so the store and the compressor always agree
on where a token lives; plane 1 is never touched.

In deferred-KV mode the pool arrives as an unmapped `DeferredBuffer`, and
each storing thread maps the page it writes through `KVBlockMapping`, in one
device launch with the elementwise launch's work deal.
"""

from max.algorithm import elementwise
from max.gpu.host import DeviceContext

from layout import Coord, coord_to_index_list
from std.utils.index import IndexList
from std.math import ceildiv

from qaic_max import NPUExecutionConfiguration
from qaic_max.mapping import DeferredBuffer
from qaic_max.target import (
    hvx_mask,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)

from ...kv_cache.deferred import KVBlockMapping, KVCacheArg
from .compress_keys import _qsa_cache_row
from ...rope_split_store import VW, _copy_vec
from ...utils import DRAGONFLY_NUM_CORES


@inline(.always)
def _qsa_batch_of(
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    token: Int,
) -> Int:
    """Returns the sequence that owns flat row `token`.

    Requires `token < row_offsets[batch_size]`; the linear scan is cheap
    because a step holds few sequences.
    """
    for b in range(batch_size):
        if token < Int(row_offsets.unsafe_offset(b + 1)[]):
            return b
    return batch_size - 1


@inline(.always)
def _qsa_store_one[
    dtype: DType,
    head_dim: Int,
    deferred_kv: Bool,
](
    x_k: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    mapping: Pointer[KVBlockMapping[dtype], MutUnsafeAnyOrigin],
    token: Int,
    batch_size: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
):
    """Stores `x_k`'s row `token` at its absolute position, one work item.

    The shared body of the elementwise closure and of the deferred-KV device
    launch. In deferred mode the page is mapped through `mapping`, one page
    at a time; in pointer mode the launch maps the whole pool.
    """
    var b = _qsa_batch_of(input_row_offsets, batch_size, token)
    var local_row = token - Int(input_row_offsets.unsafe_offset(b)[])
    var abs_pos = Int(cache_lengths.unsafe_offset(b)[]) + local_row
    var dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    comptime if deferred_kv:
        var logical_page, page_offset = divmod(abs_pos, page_size)
        var physical_page = Int(
            kv_lookup_table.unsafe_offset(b * lut_stride + logical_page)[]
        )
        # The page's stride is its two planes of every layer; the row's
        # in-page offset is its layer and token.
        var page_elems = 2 * num_layers * page_size * head_dim
        var cache = mapping[].block(kv_blocks, physical_page, page_elems)
        dst = cache.unsafe_offset(
            (layer_idx * page_size + page_offset) * head_dim
        )
    else:
        dst = _qsa_cache_row[dtype](
            kv_blocks,
            kv_lookup_table,
            b,
            abs_pos,
            page_size,
            lut_stride,
            num_layers,
            layer_idx,
            head_dim,
        )
    _copy_vec[W=VW](x_k, token * head_dim, dst, 0, head_dim)


def qsa_store_index_key_npu[
    dtype: DType,
    //,
    head_dim: Int,
    deferred_kv: Bool = False,
](
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    x_k: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    total_tokens: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    ctx: DeviceContext,
) raises:
    """Writes `x_k`'s `total_tokens` raw keys into the paged index-K cache.

    Args:
        kv_blocks: `[pages, 2, layers, page_size, head_dim]` cache pool
            (plane 0 written; plane 1 untouched), a pointer the launch maps
            or a `DeferredBuffer` it maps none of (`deferred_kv`).
        kv_lookup_table: `[batch, lut_stride]`; sequence `b`'s logical page
            `p` is at physical page `kv_lookup_table[b * lut_stride + p]`.
        x_k: `[total_tokens, head_dim]`, this forward's raw index keys.
        input_row_offsets: `[batch + 1]` ragged token offsets.
        cache_lengths: `[batch]`, each sequence's valid key count *before*
            this forward -- token `i` of sequence `b` lands at absolute
            position `cache_lengths[b] + i`.
        batch_size: Sequences in this step.
        total_tokens: Rows of `x_k`.
        page_size: Tokens per page.
        lut_stride: `kv_lookup_table`'s column count.
        num_layers: Layers the cache's page holds.
        layer_idx: This layer's index within the cache.
        ctx: Device context.
    """
    comptime if deferred_kv:
        # The elementwise closure cannot carry a `DeferredBuffer` (the
        # launch would have to map it like a pointer), so the deferred mode
        # runs as one device launch with the same work deal.
        comptime kernel = qsa_store_index_key_device[
            dtype=dtype, head_dim=head_dim, num_cores=DRAGONFLY_NUM_CORES
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(hvx_mask()),
            ),
            compiled,
            x_k,
            kv_blocks,
            kv_lookup_table,
            input_row_offsets,
            cache_lengths,
            batch_size,
            total_tokens,
            page_size,
            lut_stride,
            num_layers,
            layer_idx,
        )
    else:
        var p_blocks = kv_blocks
        var p_lut = kv_lookup_table
        var p_xk = x_k
        var p_roff = input_row_offsets
        var p_clen = cache_lengths
        var v_batch = batch_size
        var v_ps = page_size
        var v_luts = lut_stride
        var v_layers = num_layers
        var v_layer = layer_idx

        @__allow_legacy_any_origin_fields
        def body[
            width: Int, alignment: Int = 1
        ](coord: Coord) {
            var p_blocks,
            var p_lut,
            var p_xk,
            var p_roff,
            var p_clen,
            var v_batch,
            var v_ps,
            var v_luts,
            var v_layers,
            var v_layer,
        }:
            var index = rebind[IndexList[1]](coord_to_index_list(coord))
            var token = index[0]
            _qsa_store_one[dtype, head_dim, deferred_kv=False](
                p_xk,
                p_blocks,
                p_lut,
                p_roff,
                p_clen,
                # The pointer mode never maps; the state pointer is unused.
                Pointer[
                    KVBlockMapping[dtype], MutUnsafeAnyOrigin
                ].unsafe_dangling(),
                token,
                v_batch,
                v_ps,
                v_luts,
                v_layers,
                v_layer,
            )

        elementwise[simd_width=1](body, Coord(total_tokens), ctx)


@__llvm_metadata(`llvm.hexagon_hvx`)
def qsa_store_index_key_device[
    dtype: DType,
    //,
    head_dim: Int,
    num_cores: Int,
](
    x_k: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: DeferredBuffer[dtype],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    input_row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    total_tokens: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
):
    """The deferred-KV store: every HVX thread maps the pages it writes.

    The work deal is `rope_norm_split_store_paged_ragged_device`'s: the
    tokens go to the HVX threads in contiguous ranges, core by core, so the
    deferred mode writes the same rows the elementwise launch does.
    """
    comptime num_threads = num_hvx_threads()
    var thread = npu_thread_idx()
    var cores = min(num_cores, npu_num_cores())
    var core = npu_core_idx()
    if thread >= num_threads or core >= cores:
        return

    # One page mapped at a time, replaced when a token writes another page;
    # the stores are synchronous, so the old page can go first.
    var mapping = KVBlockMapping[dtype]()
    var map_ptr = Pointer(to=mapping).as_unsafe_any_origin()

    var chunk = ceildiv(total_tokens, cores * num_threads)
    var start = (core * num_threads + thread) * chunk
    var end = min(start + chunk, total_tokens)
    for token in range(start, end):
        _qsa_store_one[dtype, head_dim, deferred_kv=True](
            x_k,
            kv_blocks,
            kv_lookup_table,
            input_row_offsets,
            cache_lengths,
            map_ptr,
            token,
            batch_size,
            page_size,
            lut_stride,
            num_layers,
            layer_idx,
        )
