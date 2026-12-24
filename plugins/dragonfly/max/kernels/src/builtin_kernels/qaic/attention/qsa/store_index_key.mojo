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
"""

from max.algorithm import elementwise
from max.gpu.host import DeviceContext

from layout import Coord, coord_to_index_list
from std.utils.index import IndexList

from .compress_keys import _qsa_cache_row
from ...rope_split_store import VW, _copy_vec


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


def qsa_store_index_key_npu[
    dtype: DType,
    //,
    head_dim: Int,
](
    kv_blocks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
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
            (plane 0 written; plane 1 untouched).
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
        var b = _qsa_batch_of(p_roff, v_batch, token)
        var local_row = token - Int(p_roff.unsafe_offset(b)[])
        var abs_pos = Int(p_clen.unsafe_offset(b)[]) + local_row
        var dst = _qsa_cache_row[dtype](
            p_blocks,
            p_lut,
            b,
            abs_pos,
            v_ps,
            v_luts,
            v_layers,
            v_layer,
            head_dim,
        )
        _copy_vec[W=VW](p_xk, token * head_dim, dst, 0, head_dim)

    elementwise[simd_width=1](body, Coord(total_tokens), ctx)
