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
"""The device-side form of `attention.mha.ragged.paged` and of
`attention.mha.ragged.paged.mxint8`, for an fp16 or a per-block MXINT8 KV
cache.

`flash_attention_ragged_paged_dispatch` picks the decode or the prefill body on
the host and launches it on that body's threads. A declarative kernel has no
host code to make that choice, so `mha_ragged_paged_device` makes it on the
device instead, or at compile time when the query and sequence counts are
static: launched on every thread, it runs the body the dispatcher would launch,
instantiated the same way, on that body's threads, and the other threads
return.
"""

from qaic_max.target import npu_thread_idx

from ._mha_per_tile import _launch_fatal, fa_paged_table_fits
from ..rope_split_store import mxint8_block
from .fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged,
)
from .fa_decode_hvx_ragged_paged_quantised import fa_decode_hvx_ragged_paged_fp8
from .mha_ragged_paged import (
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    _INT8_KV_DEQ,
    _INT8_KV_PERCHAN,
    _INT8_KV_PERHEAD,
    _INT8_KV_PERTOKEN,
    _MC_PREFILL_ENABLED,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
)


@inline(.always)
def _in_mask[mask: UInt32]() -> Bool:
    """Returns whether the calling thread is one of `mask`'s."""
    return (mask >> UInt32(npu_thread_idx())) & 1 == 1


# Each body sits behind a frame of its own: folding a body's loop nest into a
# kernel that also holds the other one is the frame bloat that
# `_fa_decode_paged_step` (`fused_attn_mxfp6.mojo`) documents as hanging the
# device.
@inline(.never)
def _decode[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    cache_is_int8: Bool,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
):
    comptime if cache_is_int8:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            max_batch=_FA_PAGED_MAX_BATCH,
            max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            kv_is_mxint8=True,
            mx_block=mxint8_block[head_dim](),
        ](
            q,
            kv_blocks.unsafe_bitcast[UInt8](),
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            scale,
            # The fp8 lookup table is unread on the MXINT8 path, and the block
            # scales are applied in the widen, so the fold scales are 1.
            kv_blocks,
            Float32(1.0),
            Float32(1.0),
            kv_scales,
        )
        return
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=_FA_PAGED_MAX_BATCH,
        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        local_window=local_window,
        num_hvx_threads=FA_DECODE_NUM_HVX,
        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


@inline(.never)
def _prefill[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    multicast_kv: Bool,
    cache_is_int8: Bool,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
):
    comptime if cache_is_int8:
        flash_attention_ragged_paged[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            max_batch=_FA_PAGED_MAX_BATCH,
            max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
            local_window=local_window,
            multicast_kv=multicast_kv,
            kv_is_int8=True,
            int8_dequant=_INT8_KV_DEQ,
            mx_block=mxint8_block[head_dim](),
        ](
            q,
            kv_blocks,
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            scale,
            kv_scales,
        )
        return
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=_FA_PAGED_MAX_BATCH,
        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        local_window=local_window,
        multicast_kv=multicast_kv,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def mha_ragged_paged_device[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    static_total_q_len: Int = -1,
    static_batch_size: Int = -1,
    cache_is_int8: Bool = False,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_q_len: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """Runs ragged attention over the paged KV cache, choosing the decode or
    the prefill body as `flash_attention_ragged_paged_dispatch` does on the
    host.

    When `static_total_q_len` and `static_batch_size` are both known, the
    choice is made at compile time and the kernel holds only the chosen body.
    Otherwise the kernel holds both and chooses on the device.

    Launch it on `num_cores` cores with every thread. Where the dispatcher
    raises for a batch or a page table past its caps, this ends the launch
    with a FATAL log, which the host reports as a failed launch.

    Parameters:
        num_cores: The number of cores the launch runs.
        n_heads: The number of query heads.
        head_dim: The size of each head.
        n_kv_heads: The number of KV heads.
        page_size: The number of tokens in a KV cache page.
        local_window: The sliding-window width, or 0 for full causal attention.
        static_total_q_len: `total_q_len` if it is known at compile time, or
            -1.
        static_batch_size: `batch_size` if it is known at compile time, or -1.
        cache_is_int8: Whether the cache holds per-block MXINT8 values, with
            their scales in `kv_scales`, rather than fp16 values.

    Constraints:
        A static batch size must not exceed the bodies' batch cap. An int8
        cache must use the per-block MXINT8 format.

    Args:
        q: The queries, `[total_q_len, n_heads, head_dim]`.
        kv_blocks: The paged KV cache,
            `[blocks, 2, num_layers, page_size, n_kv_heads, head_dim]`, typed
            as fp16 even when it holds int8 values.
        output: The attention output, shaped as `q`.
        q_offsets: The `batch_size + 1` ragged offsets of each sequence's
            queries.
        cache_lengths: Each sequence's cache length before this step.
        kv_lookup_table: Each sequence's pages, `[batch_size,
            max_pages_per_seq]`.
        total_q_len: The number of queries across the batch.
        max_pages_per_seq: The number of columns of `kv_lookup_table`.
        num_layers: The number of layers in `kv_blocks`.
        layer_idx: The layer to attend over.
        batch_size: The number of sequences.
        scale: The scale applied to the attention scores.
        kv_scales: For an int8 cache, the paged per-block scales, shaped as
            `kv_blocks` with `head_dim` cut to `head_dim / mxint8_block`. Not
            read for an fp16 cache.
    """
    comptime assert (
        static_batch_size <= _FA_PAGED_MAX_BATCH
    ), "mha ragged paged: batch size beyond the kernel limit"
    # The frozen per-head, per-channel and per-token int8 formats read their
    # scales differently from the per-block bodies this runs, so turning one on
    # must break the build rather than change the numerics.
    comptime assert not cache_is_int8 or not (
        _INT8_KV_PERHEAD or _INT8_KV_PERCHAN or _INT8_KV_PERTOKEN
    ), "mha ragged paged: an int8 cache must use the per-block MXINT8 format"
    # Both bodies abort past these caps; the device-side check protects
    # the offsets DMAs below from overflowing their VTCM regions.
    if not fa_paged_table_fits(batch_size, max_pages_per_seq):
        _launch_fatal[
            "mha ragged paged: batch size or page table beyond the kernel"
            " limits\n"
        ]()
        return

    # The dispatcher's decode rule: one query per sequence, a head dim of whole
    # HVX vectors, and pages of whole 128-key tiles.
    comptime decode_ok = (
        head_dim % 64 == 0 and page_size >= 128 and page_size % 128 == 0
    )
    # Every launch pays for the size of the kernel's image, so with both counts
    # static the body that can't run stays out of it.
    comptime static_counts = static_total_q_len >= 0 and static_batch_size >= 0
    comptime static_decode = (
        decode_ok and static_counts and static_total_q_len == static_batch_size
    )
    comptime if decode_ok and (static_decode or not static_counts):
        if static_decode or total_q_len == batch_size:
            if _in_mask[FA_DECODE_THREAD_MASK]():
                _decode[
                    num_cores=num_cores,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    n_kv_heads=n_kv_heads,
                    page_size=page_size,
                    local_window=local_window,
                    cache_is_int8=cache_is_int8,
                ](
                    q,
                    kv_blocks,
                    output,
                    q_offsets,
                    cache_lengths,
                    kv_lookup_table,
                    kv_scales,
                    max_pages_per_seq,
                    num_layers,
                    layer_idx,
                    batch_size,
                    scale,
                )
            return

    comptime if not static_decode:
        # The dispatcher's int8 caller never multicasts the prefill KV.
        comptime multicast_kv = _MC_PREFILL_ENABLED and not cache_is_int8
        comptime prefill_mask = fa_ragged_paged_thread_mask[
            local_window=local_window,
            n_kv_heads=n_kv_heads,
            multicast_kv=multicast_kv,
        ]()
        if _in_mask[prefill_mask]():
            _prefill[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                multicast_kv=multicast_kv,
                cache_is_int8=cache_is_int8,
            ](
                q,
                kv_blocks,
                output,
                q_offsets,
                cache_lengths,
                kv_lookup_table,
                kv_scales,
                max_pages_per_seq,
                num_layers,
                layer_idx,
                batch_size,
                scale,
            )
