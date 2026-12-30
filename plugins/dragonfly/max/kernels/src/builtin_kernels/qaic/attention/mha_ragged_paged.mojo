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

"""Ragged FlashAttention with paged KV cache for QA100.

Registers `attention.mha.ragged.paged` with the canonical signature so QAIC plugs into
the same GC entry point B200/AMD use. Production callers (Gemma 4 etc.) reach
this kernel through `flash_attention_ragged` in `max.nn._graph_ops`.

`kv_blocks` layout (rank-6): `[num_blocks, 2, num_layers, page_size, n_kv_heads,
head_dim]`. K is dim-1 index 0, V is dim-1 index 1. Each `(batch_idx, page_idx)`
maps to a `block_id` via `kv_lookup_table[batch_idx, page_idx]`; within a block
the row stride is `n_kv_heads * head_dim`. With `BN=64`, the kernel requires
`page_size >= BN && page_size % BN == 0` so any BN-aligned tile lies in one
page (single DMA per tile, matches B200's `block_paged_ptr[BN]` constraint).

`cache_lengths[b]` is the pre-step length (same convention as
`rope_split_store_ragged` and the GPU paged MHA, which does
`num_keys = seq_len + start_pos` internally). The store writes this step's
K/V at `[cache_lengths[b], cache_lengths[b] + q_len_b)`; we attend over
`[0, cache_lengths[b] + q_len_b)` with `current_t = cache_lengths[b]`.

`max_prompt_length`, `max_cache_length`, and `mha_decode_dispatch_metadata` are
accepted by the canonical signature for B200's decode-partition scheduling;
QAIC ignores them.
"""
from qaic_max import NPUExecutionConfiguration

from qaic_max.mapping import DeferredBuffer

from qaic_max.hmx import (
    HMX_ALIGNMENT,
    HMXMatmulDims,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
)
from qaic_max.qshim import (
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_udma_wait,
    qshim_wait_on_multicast,
)
from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_gpu_info
from std.bit import log2_floor
from std.math import ceildiv
from std.sys import size_of

import extensibility
from extensibility import (
    Fused,
    Input,
    LoadAccess,
    MutableInput,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
)
from layout import TensorLayout, TileTensor

from .._device import DRAGONFLY
from ..rope_split_store import mxint8_block
from ..pipeline import QaicPipelineSync, sync_threads_in_mask_all_nsps
from qaic_max.sync import create_syncpoint
from ..softmax.only_softmax import OnlineState
from ..sparse_gather import leading_valid_rows, two_cache_rows
from ..utils import pointer_tile, read_cycle_counter, require_packed_pages
from qaic_max.dma import DMAOps, DMAPointer

from .online_softmax import FA_O_ACC_DTYPE, FA_STATE_DTYPE, head_sink
from ..kv_cache.deferred import (
    KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
    KV_PAGE_MAP_DEFAULT_SLOTS,
    KVCacheArg,
    DMAKVMap,
    KVPageMap,
    check_page_map_in_flight,
    NoPageMap,
    deferred_kv_blocks,
)
from ._mha_per_tile import (
    BM,
    BN,
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    check_fa_paged_table,
    fa_paged_max_batch,
    fa_paged_max_lut_pages_per_seq,
    fa_paged_table_fits,
    FA_NUM_CORES,
    FA_THREAD_MASK,
    FAPerQContext,
    KV_PREFETCH_STAGES,
    KV_RING_STAGES,
    PV_STAGES,
    PagedTileMeta,
    SP_STAGES,
    SPARSE_MAX_QUERY_ROWS,
    _fa_bulk_load_and_convert_kv,
    _fa_per_tile_body,
    _make_q1_ctx,
    _sparse_ids_in_sequence,
    _launch_fatal,
    _sparse_submit_row_lists,
    _sparse_live_block_count,
    _sparse_meta_stride,
)
from ._mha_per_tile_split_barrier import (
    FA_NUM_HVX,
    FA_NUM_SFM_HVX,
    FA_NUM_HVX_TEAMS,
    FA_THREAD_MASK_SB,
    _fa_bar_sb,
    _fa_per_tile_body as _fa_per_tile_body_sb,
)
from .fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    _dec_accum_chunk,
    fa_decode_hvx_ragged_paged_deferred,
    _dec_partial_weights,
    _dec_store_reduced,
    fa_decode_hvx_ragged_paged,
)
from .fa_decode_hvx_ragged_paged_quantised import fa_decode_hvx_ragged_paged_fp8


def _validate_paged_mask[mask_str: StaticString, local_window_size: Int]():
    comptime assert (
        mask_str == "causal"
        or mask_str == "sliding_window_causal"
        or mask_str == "sliding_window_noncausal"
    ), "QAIC paged attention: unsupported mask"
    comptime if mask_str != "causal":
        comptime assert local_window_size > 0, (
            "QAIC paged attention: sliding-window masks require a positive"
            " local_window_size"
        )


# int8-KV per-tensor folded dequant (Stage A). The write path
# (rope_split_store) quantizes K/V with a fixed `_INT8_KV_INV_SCALE` multiply;
# the read path widens int8 -> fp16 and multiplies by this reciprocal, folded
# into the softmax scale (K) and the output scale (V) on decode, and applied
# during the int8 -> fp16 widen on prefill. Keep in sync with
# `rope_norm_split_store_paged_ragged_npu`'s `int8_inv_scale` default (16.0).
comptime _INT8_KV_INV_SCALE: Float32 = 16.0
comptime _INT8_KV_DEQ: Float32 = 1.0 / _INT8_KV_INV_SCALE

# PER-HEAD int8-KV A/B selector (edit + recompile). When
# True, the int8 KV path uses a FROZEN per-kv-head scale that folds into the FA
# softmax/output scale (decode) and the int8->fp16 widen (prefill) -- the
# per-tensor fold generalized from 1 to Hkv constants (NATIVE scale-free widen,
# no per-block broadcast). The per-head DEQ table `[num_layers, 2, Hkv]` reuses
# the `kv_scales` operand (no new graph input). Mutually exclusive with the
# per-block MXINT8 path; default False keeps per-block. Keep in sync with
# `rope_split_store.mojo`'s `_INT8_KV_PERHEAD`.
comptime _INT8_KV_PERHEAD: Bool = False

# PER-CHANNEL int8-KV A/B selector (edit + recompile; mutually exclusive with
# `_INT8_KV_PERHEAD` / per-block MXINT8 / per-tensor). FROZEN per-(kv-head,
# head_dim channel) scale -- a D-vector per head that isolates gemma4's
# persistent per-channel outliers (the accuracy thesis). Applied in the
# int8->fp16 widen on both prefill and decode (it cannot fold to a scalar
# sf32/out_scale like per-head, since it varies per channel). The DEQ table
# `[num_layers, 2, Hkv, head_dim]` reuses the `kv_scales` operand front (no new
# graph input, no Python scale-shape change). Realizes the design's per-page x
# per-channel scheme via the decode-safe FROZEN-per-channel form (design
# "alternative C"; per-128-token-page adaptivity needs KV read-back on decode
# append and is deferred). Keep in sync with `rope_split_store.mojo`'s
# `_INT8_KV_PERCHAN`.
comptime _INT8_KV_PERCHAN: Bool = False

# PER-TOKEN int8-KV A/B selector (edit + recompile; mutually exclusive with
# `_INT8_KV_PERHEAD` / `_INT8_KV_PERCHAN` / per-block MXINT8 / per-tensor). ONE
# fp16 absmax scale per (token, kv-head), constant across head_dim but VARYING
# per key -- so it cannot fold into the launch-constant sf32/out_scale like
# per-head/per-tensor. Decode routes to `fa_decode_hvx_ragged_paged_fp8` with
# `kv_is_pertoken_int8=True` (native widen, then the per-key K deq multiplies
# the QK score column and the per-key V deq the softmax probability column).
# Prefill reuses the MXINT8 fused-crouton widen with `mx_block == head_dim` (`SB
# == 1`, one scale slot per token). Both read the SAME paged `kv_scales` ring
# the write populates (`sb == 1`), so no new graph operand. Keep in sync with
# `rope_split_store.mojo`'s `_INT8_KV_PERTOKEN`.
comptime _INT8_KV_PERTOKEN: Bool = False

# Full-model toggle for the GLOBAL-prefill cross-core multicast-KV crouton
# dedup (the registered `attention.mha.ragged.paged` op has no attribute to carry it
# yet). False = production; set True to A/B the engaged bulk path on GLOBAL
# prefill (safe only for kv_len <= 2048 = the flat CR-region cap). Numerically
# bit-identical to production (validated by the FA-kernel prefill mc A/B). Only
# wired to the fp16 canonical path -- the int8 paths keep it False so
# the engaged fp16 bulk-convert never runs on an int8 cache.
comptime _MC_PREFILL_ENABLED: Bool = False

# TEMPORARY controlled full-pipeline probe. When enabled, the test harness uses
# analytical Q/K/V data and the split body caps the KV loop at three tiles to
# exercise QK, softmax, PV, deferred correction, finalize, and output DMA.
comptime FA_DEBUG_QK_ONLY: Bool = False

# EXPERIMENTAL decode kernel version: route all-decode GLOBAL launches through
# the split-barrier HMX body with the GQA group's q heads packed as the rows of
# one M-tile and the KV range split across cores (see `fa_decode_hmx_kv_split`).
# False = production (`fa_decode_hvx_ragged_paged`). Flip to A/B through the op.
comptime _FA_USE_HMX_DECODE: Bool = False

# Multicast syncpoints the target exposes (MCSP_0 .. MCSP_15); the tree reduce
# uses `num_cores - 1` of them, one per edge.
comptime _HMX_DEC_MC_SYNCPOINTS: Int = 16

# Longest per-sequence query run MLA sends down the absorbed decode path
# (speculative verify); longer runs go to prefill. Same bound and rule as the
# GPU MLA graph op (`MLA_DECODE_MAX_SEQ_LEN`).
comptime MLA_DECODE_MAX_SEQ_LEN: Int = 8

# M tiles one verify pass over the keys holds per core (`HMX_DEC_VERIFY_NQ`): 8
# holds a q_len 8 draft in one pass whenever a token is at most 32 rows (16 or
# 32 heads, and the 2-D version at any head count).
comptime _HMX_DEC_VERIFY_TILES: Int = 8

# `instrumented` profile layout for the HMX kernel (diagnosis only). Per core:
# `[LAUNCH: HMX_DEC_PROF_LAUNCH_SLOTS][TILES: HMX_DEC_PROF_TILES * 16]` UInt64
# PCYCLE stamps; the tile region is the split-barrier body's own `kvi * 16 +
# slot` layout indexed by the core's LOCAL tile ordinal. Launch slots (T0 of
# each core): 0 kernel entry, 1 HMX path entry (metadata DMA + pipes done), 2
# after the pre-body all-thread barrier, 3 before the first body call, 4 after
# it returns (partial exported), 5 after the tree reduce, 6 after the root
# store, 7 kernel exit. The buffer rides the fp16 path's never-read `kv_scales`
# operand so the production signature is untouched.
comptime HMX_DEC_PROF_LAUNCH_SLOTS: Int = 8
comptime HMX_DEC_PROF_TILES: Int = 64
comptime HMX_DEC_PROF_CORE_STRIDE: Int = (
    HMX_DEC_PROF_LAUNCH_SLOTS + HMX_DEC_PROF_TILES * 16
)


@inline(.always)
def fa_decode_hmx_selected[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    local_window: Int,
]() -> Bool:
    """Whether the HMX decode kernel (`fa_decode_hmx_kv_split`) is selectable
    for this shape.

    GLOBAL only (the heads-as-rows Q tile shares one key position across
    rows, which a sliding lower bound would break), `head_dim` a whole number
    of 64-lane chunks, and a power-of-two core count whose binary reduce tree
    fits the multicast syncpoints; fp16 and MXINT8 per-block int8 both
    qualify. A group wider than one M-tile is split into `BM`-row head
    blocks; when the blocks are full and their count is a power of two
    dividing the core count, the cores are partitioned 2D (key groups x head
    groups, see `HMX_DEC_HEAD_GROUPS`), otherwise every core walks all blocks
    over its own key slice.
    With `hmx_dec_unit_cores` set, the cores of each unit walk all blocks.
    """
    return (
        (local_window == 0)
        and (n_heads % n_kv_heads == 0)
        and (head_dim % 64 == 0)
        and num_cores > 1
        and num_cores.is_power_of_two()
        and (num_cores - 1 <= _HMX_DEC_MC_SYNCPOINTS)
    )


@inline(.nodebug)
def fa_ragged_paged_thread_mask[
    local_window: Int = 0,
    n_kv_heads: Int = 1,
    multicast_kv: Bool = False,
]() -> UInt32:
    """Returns the launch mask `flash_attention_ragged_paged` requires.

    The launch mask is NOT a property of the kernel symbol -- it is a property
    of the body the comptime parameters select, so every caller that builds its
    own `enqueue_function` must derive it from the SAME predicate the kernel
    branches on rather than hardcoding `FA_THREAD_MASK`. Passing the narrow mask
    to the split-barrier body launches only Team A and the HMX thread; Team B
    never starts, so T8 starves on `sp_done` acks and the kernel never
    completes.

    The `engage_mc` instantiation returns early through the NON-split
    `_fa_per_tile_body`, whose `sync_threads_in_mask_all_nsps[FA_THREAD_MASK]`
    cross-core rendezvous is FA_NUM_HVX-wide, so it keeps the narrow mask.

    On aic100 the two masks are equal and this is a no-op.

    Parameters:
        local_window: Sliding-window width; 0 for global attention.
        n_kv_heads: KV head count.
        multicast_kv: Whether cross-core multicast-KV dedup is compiled in.

    Returns:
        The per-core thread bitmask to pass as `block_dim`.
    """
    comptime engage_mc = multicast_kv and (local_window == 0) and (
        n_kv_heads == 1
    )
    comptime if engage_mc:
        return FA_THREAD_MASK
    else:
        return FA_THREAD_MASK_SB


@always_inline
def _token_pack_split[
    cache_length_accurate: Bool
](q_len: Int, cache_len: Int, width: Int, pass_tokens: Int) -> Tuple[
    Int, Int, Int
]:
    """Splits one request of a token-packed launch.

    Returns the leading rows that see at most `width` keys (packed), the
    passes of `pass_tokens` key positions they take, and the first row's
    key position.
    """
    var p0 = cache_len - q_len if cache_length_accurate else cache_len
    var dense = min(max(width - p0, 0), q_len)
    var passes = 0
    if dense > 0:
        passes = (p0 + dense - 1) // pass_tokens - p0 // pass_tokens + 1
    return (dense, passes, p0)


def flash_attention_ragged_paged[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    max_batch: Int = _FA_PAGED_MAX_BATCH,
    max_lut_pages_per_seq: Int = _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    local_window: Int = 0,
    causal: Bool = True,
    lazy_rescale_threshold: Float32 = 5.5,
    n_q_tile: Int = 4,
    # int8-KV read support. When True, `kv_blocks` points at an int8 paged cache
    # (passed as an fp16-typed pointer, re-bitcast to int8 inside the crouton
    # load path): the K/V tiles are DMA'd as int8 and widened to fp16 (native
    # `vunpackb`+`vcvt.hf.h`, dequant `int8_dequant`) before the HMX crouton
    # convert, so QK/PV/softmax/output stay byte-identical to the fp16 path.
    kv_is_int8: Bool = False,
    int8_dequant: Float32 = 1.0,
    # MXINT8 (per-`mx_block` int8): 0 = per-tensor `int8_dequant`; > 0 reads a
    # per-(token, head, D/mx_block) absmax scale from the paged `kv_scales`
    # buffer and widens per block (the write-side stores per-block absmax). Set
    # when `kv_is_int8`. mx_block == 0 keeps the per-tensor path.
    mx_block: Int = 0,
    # MXINT8: page `kv_scales` through the table that `selected_blocks`
    # carries, whose page ids can differ from those of `kv_lookup_table`.
    # False reads the scales through `kv_lookup_table`.
    scales_lut: Bool = False,
    # PER-HEAD int8 (kv_is_int8 + mx_block == 0): widen with a FROZEN
    # per-kv-head deq (distinct K/V) from the resident per-head table (reused
    # `kv_scales`), via the two-step `_widen_i8_to_f16_deq` -- NOT the
    # fused-crouton per-block path (mx_block == 0 => FUSE_INT8_CROUTON is
    # False). Preserves qaic_sync.
    kv_is_perhead_int8: Bool = False,
    # PER-CHANNEL int8 (kv_is_int8 + mx_block == 0): widen with a FROZEN
    # per-(kv-head, head_dim channel) deq D-vector from the resident table
    # (reused `kv_scales`), via `_widen_i8_to_f16_perchan` -- same two-step
    # round trip as per-head, per-channel scale instead of a scalar. Preserves
    # qaic_sync (mx_block == 0 => not fused).
    kv_is_perchan_int8: Bool = False,
    # Mirrors the B200 convention (sm100/mha_1q.mojo +
    # sm100/mla_decode_dispatch.mojo): False = `cache_lengths[b]` is pre-step
    # (cache manager hasn't written this step's
    #         tokens yet — the first iteration). Kernel adds q_len_b internally
    # to
    #         derive effective kv_len. This is the current QAIC behavior.
    # True  = `cache_lengths[b]` is already the total kv_len (steady-state —
    # cache
    #         manager wrote and updated the count before calling us). Kernel
    # uses
    #         cache_lengths as-is; current_t is back-derived as cache_lengths -
    # q_len.
    _is_cache_length_accurate: Bool = False,
    # Cross-core multicast-KV crouton dedup (GLOBAL fp16 prefill only). Default
    # False => the whole engaged branch is comptime-elided and production is
    # byte-for-byte the split-barrier path below. When True it ENGAGES only for
    # the per-device GLOBAL shape (`local_window == 0`, `n_kv_heads == 1`) where
    # every active core croutonises the SAME kv_head-0 K/V: the group leader
    # (lowest active core) load+croutonises the full KV once into the flat CR
    # region and multicast-broadcasts the crouton to the peers, who consume it
    # instead of re-croutonising. See the `engage_mc` branch.
    multicast_kv: Bool = False,
    # A/B sub-toggle within the engaged path (only meaningful when
    # `multicast_kv=True`). False = dedup ON (leader broadcasts, peers consume).
    # True = dedup OFF baseline (every core self-croutonises in parallel, no
    # broadcast) -- the mc-OFF arm of the clean FA-level A/B, identical VTCM
    # layout + compute so only the convert-dedup differs.
    mc_self_convert: Bool = False,
    # Start the prefill tile walk at the first tile the sliding window can
    # reach instead of at tile 0. Comptime no-op at `local_window == 0`;
    # exposed so an A/B can hold both arms in one binary.
    sliding_window_tile_bound: Bool = True,
    # MXINT8 only: prefetch the per-block KV scale tiles with the K/V ring
    # instead of submitting and waiting them inline on the load thread's serial
    # path. Comptime no-op at `mx_block == 0`; exposed so an A/B can hold both
    # arms in one binary.
    kv_scale_prefetch: Bool = True,
    # EXPERIMENTAL decode kernel version (all batches `q_len == 1`, GLOBAL,
    # fp16). Per (batch, kv_head) the `group_size` q heads of the single token
    # become the rows of ONE M-tile (their rows are contiguous at stride
    # `head_dim` in the HSD layout, so no gather), and the KV tile range is
    # split across the cores: every core runs the split-barrier body over its
    # own contiguous slice, exports an unnormalized `(O, m, l)` partial per
    # head, and a binary multicast tree reduces the partials onto the top core,
    # which normalizes and stores. Off by default; the generic per-(head,
    # q-tile) walk below is byte-for-byte unchanged when False. Requires
    # `fa_decode_hmx_selected`.
    fa_decode_hmx_kv_split: Bool = False,
    # Diagnosis only, HMX kernel only: stamp PCYCLE into `kv_scales`
    # reinterpreted as UInt64 (see `HMX_DEC_PROF_CORE_STRIDE`). Never set on
    # production paths.
    instrumented: Bool = False,
    # HMX kernel K/V transfer geometry (the kernel version owns its rings): tile
    # rows per DMA (`page_size % hmx_dec_bn == 0`), prefetch distance (pipe
    # depth, power of two) and ring slot count (`> hmx_dec_prefetch`). Defaults
    # = the generic path.
    hmx_dec_bn: Int = BN,
    hmx_dec_prefetch: Int = KV_PREFETCH_STAGES,
    hmx_dec_ring: Int = KV_RING_STAGES,
    # PV / output width, at most `head_dim` (QK width). MLA prefill narrows V
    # to 128 against a 192-wide K; `head_dim` for MHA / GQA. Not the
    # `fa_decode_hmx_kv_split` kernel version.
    v_head_dim: Int = head_dim,
    # Decompressed MLA prefill: the last `k_rope_dim` K columns come from the
    # paged latent cache `k_rope_cache` (`[num_blocks, 1, num_layers,
    # page_size, 1, mla_cache_dim]`, trailing columns, one row shared by every
    # head), addressed by the same lookup table as `kv_blocks`. `kv_blocks`
    # then holds the decompressed K nope and V, `head_dim - k_rope_dim` wide.
    k_rope_dim: Int = 0,
    mla_cache_dim: Int = 576,
    # Rank-6 cache dim-1 extent. 2 = a K slot and a V slot per token (MHA /
    # GQA). 1 = one latent row per token that is BOTH K and V (MLA absorbed
    # decode, `[num_blocks, 1, num_layers, page_size, 1, 576]`): the row is
    # DMA'd once and croutonised twice (cm for K, rm for V). Supported on the
    # `fa_decode_hmx_kv_split` kernel version only; 2 is byte-identical to the
    # unparameterised kernel.
    kv_pair_dim: Int = 2,
    # Leading columns of each head's PV row that are written out; the rest are
    # computed and dropped. `head_dim` for MHA / GQA. MLA absorbed decode keeps
    # the 512 latent columns and drops the 64 rope columns, so the output is
    # `[total_q, H, out_dim]`. `fa_decode_hmx_kv_split` kernel version only;
    # elsewhere it equals `v_head_dim` (PV computed narrow, every column
    # stored).
    out_dim: Int = v_head_dim,
    # `fa_decode_hmx_kv_split` kernel version only: 0 = the shape rule, 1 = the
    # 1-D kernel version, the head-block count = the 2-D kernel version (see
    # `HMX_DEC_HEAD_GROUPS`).
    hmx_dec_head_groups: Int = 0,
    # `fa_decode_hmx_kv_split` decode (`draft_len == 1`) only: cores that share
    # one (token, KV head) unit; the other `num_cores / hmx_dec_unit_cores`
    # unit slots run different units at the same time. 0 = every core on one
    # unit (the key split over all cores).
    hmx_dec_unit_cores: Int = 0,
    # `fa_decode_hmx_kv_split` only: longest query run per sequence it accepts.
    # 1 = decode. Above 1 (speculative verify) a sequence's (token, head)
    # rows share the M tiles and one pass over its keys, causal per row
    # (see `HMX_DEC_VERIFY_NQ`). With `selected_token_count` it is instead the
    # most tokens one pass packs, at any run length.
    draft_len: Int = 1,
    # int8 A/B knobs (see `_convert`); defaults = shipped.
    int8_sc_hoist: Bool = True,
    int8_aligned_loads: Bool = True,
    int8_fused: Bool = True,
    int8_own_pack: Bool = False,
    int8_shared_builder: Bool = True,
    # Adds each head's `sinks` logit to its softmax denominator.
    has_sink: Bool = False,
    # Sparse attention: entries in each query row's list of selected 128-key
    # blocks, per KV head (`selected_blocks`). The K/V walk covers only the
    # union of a request's rows' blocks for the KV head, streamed through the
    # same ring at their true positions. For decode and speculative verify only: a request has at most
    # `MLA_DECODE_MAX_SEQ_LEN` query rows. 0 = dense, compiled byte-for-byte as
    # before.
    selected_block_count: Int = 0,
    # Token-sparse attention (k-pooled DSA, GLM-5.3-Flash): entries in each
    # query row's list of selected token positions, per KV head
    # (`selected_tokens`). Every row is its own (row, KV head) unit, decode
    # and prefill alike, and its key walk is its own list in the indexer's
    # order up to the first -1 (the indexer packs valid positions first, as
    # B200 reads them), gathered through the body's `sparse_kv` load. Only
    # the key load changes. HMX key-split kernel
    # version, shared latent row, fp16. 0 = dense, compiled as before.
    # Above `draft_len` 1 the caller guarantees that a row that sees at most
    # `selected_token_count` keys lists every one of them in order (GLM's
    # indexer: at most 512 complete pools). Such rows are packed up to
    # `draft_len` tokens per pass, which walks its last row's list once with
    # each row causal; every other row stays its own unit.
    selected_token_count: Int = 0,
    # Token-sparse only: `selected_tokens` holds physical cache rows,
    # `block_id * page_size + offset` (B200's sparse MLA encoding with
    # `physical_indices`), not request-local positions. The key gather reads
    # them with no page-table lookup, so the kernel neither loads
    # `kv_lookup_table` nor caps `max_pages_per_seq` at
    # `max_lut_pages_per_seq`.
    selected_tokens_physical: Bool = False,
    # Physical token-sparse only: the first `selected_tokens_split` entries of
    # a row's list are rows of `kv_blocks`, the rest rows of the second cache
    # passed in `k_rope_cache` (same row layout; the key-split kernel version
    # reads no rope cache), each part with its valid rows
    # first and -1 after. The walk is the first part's valid rows, then the
    # second part's. 0 = one cache.
    selected_tokens_split: Int = 0,
    # Token-sparse only: the rows the walk takes. False on
    # `token_walk_listed` skips the rows whose list leaves out keys they see;
    # False on `token_walk_dense` skips the rows that list every key they see
    # (see `_token_pack_split`). A launch can then run the two kinds as two
    # instantiations, each with its own VTCM layout.
    token_walk_dense: Bool = True,
    token_walk_listed: Bool = True,
    # Token-sparse, `draft_len == 1` only: VTCM bytes that keep a prefix of the
    # current request's latent rows on the core. The load thread copies the
    # rows a unit sees in once per request, and the convert threads copy each
    # key tile's listed rows from there, in place of one DDR descriptor per
    # selected pool. A unit that sees more rows than fit takes the DDR gather.
    # The crouton ring shrinks to make room. 0 = off.
    sparse_resident_bytes: Int = 0,
    # Deferred-KV mode: the cache arrives unmapped as a `DeferredBuffer` (fp16
    # only) and the load thread maps, on demand, the runs of consecutive
    # blocks its K/V DMAs read, through a `KVPageMap` of `kv_map_slots` slots
    # whose runs stay within `kv_map_max_run_bytes`. `kv_blocks` is then
    # dangling and the K/V bases' in-block offsets ride in the paged meta as
    # Ints. False compiles none of the deferred path.
    deferred_kv: Bool = False,
    kv_map_slots: Int = KV_PAGE_MAP_DEFAULT_SLOTS,
    kv_map_max_run_bytes: Int = KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
    # DMA-KV mode (see `KVCacheArg`): the load thread DMAs each K/V tile from
    # its block's 64-bit address through a `DMAKVMap`. Exclusive with
    # `deferred_kv`; the same cache-layout limits apply.
    dma_kv: Bool = False,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv, dma_kv],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Scalar[dtype],
    # MXINT8 per-block dequant scales (paged, head_dim -> D/mx_block). Read only
    # on the `mx_block > 0` path; dangling otherwise. Passed as an fp16 pointer
    # (the scale buffer is fp16, unlike the int8-reinterpreted `kv_blocks`).
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # Paged latent cache the K rope columns are read from (see `k_rope_dim`),
    # or the second cache of `selected_tokens_split`; dangling otherwise.
    k_rope_cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # int8 `k_rope_cache` only: its MXINT8 scales, the latent layout with
    # `mla_cache_dim -> mla_cache_dim / mx_block`.
    k_rope_scales: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # Per-head sink logits `[n_heads]`, read only when `has_sink`.
    sinks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # `[n_kv_heads, total_q, selected_block_count]` logical block ids per KV head
    # and query row, as the indexer emits them: any order, -1 padded. Read only
    # when `selected_block_count > 0`, and a launch may omit it only then:
    # device kernels get no parameter defaults. With `scales_lut`, which
    # excludes a sparse walk, it carries the page table of `kv_scales` instead,
    # the uint32 ids of a `kv_lookup_table`.
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # `[n_kv_heads, total_q, selected_token_count]` token positions local to
    # each row's request, as the k-pool indexer packs them (selected pools in
    # score order, each expanded to its tokens, then the tail, then -1), or
    # with `selected_tokens_physical` their physical cache rows. Read only
    # when `selected_token_count > 0`.
    selected_tokens: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
) where (hmx_dec_prefetch == 1 or hmx_dec_prefetch.is_power_of_two()):
    """Ragged + paged FlashAttention. HSD-ragged Q `[total_q_S, H, D]`,
    rank-6 paged KV blocks `[num_blocks, 2, num_layers, page_size, Hkv, D]`,
    per-seq pages via `kv_lookup_table[B, max_pages_per_seq]`.
    """
    # Deferred and DMA-KV mode share one property: no NSP pointer reaches the
    # pool, so each K/V tile's source comes from the page map.
    comptime no_pool_ptr = deferred_kv or dma_kv
    comptime assert not (
        deferred_kv and dma_kv
    ), "flash_attention_ragged_paged: deferred_kv and dma_kv are exclusive"
    comptime if no_pool_ptr:
        comptime assert (
            dtype == DType.float16
        ), "flash_attention_ragged_paged: deferred/DMA KV needs an fp16 cache"
        comptime assert (
            not multicast_kv
            and not fa_decode_hmx_kv_split
            and not kv_is_int8
            and selected_block_count == 0
            and selected_token_count == 0
            and kv_pair_dim == 2
            and k_rope_dim == 0
            and not instrumented
        ), (
            "flash_attention_ragged_paged: deferred/DMA KV supports the plain"
            " two-slot fp16 cache only (no multicast, HMX key split, int8,"
            " selected blocks or tokens, shared latent rows, rope columns or"
            " instrumentation)"
        )
    comptime if deferred_kv:
        # The initial prefetch fills KV_PREFETCH_STAGES tiles and the tile
        # loop hoists each next DMA KV_PREFETCH_STAGES tiles ahead of the
        # tile it waits, so at most that many tiles' K/V DMAs are ever in
        # flight; the page map needs more slots than that, or an evicted
        # run could still have a DMA reading it.
        comptime assert kv_map_slots > KV_PREFETCH_STAGES, (
            "flash_attention_ragged_paged: the deferred-KV page map needs"
            " more slots than the K/V ring keeps DMAs in flight"
        )
        check_page_map_in_flight[kv_map_slots, kv_map_max_run_bytes]()
    comptime assert not (has_sink and no_pool_ptr), (
        "flash_attention_ragged_paged: attention sinks are not wired into"
        " the deferred entry"
    )
    comptime assert not (
        has_sink
        and (multicast_kv or (fa_decode_hmx_kv_split and draft_len > 1))
    ), (
        "flash_attention_ragged_paged: attention sinks are wired into the"
        " split-barrier prefill body and the HMX key-split decode merge only"
    )
    comptime assert not (
        selected_block_count > 0 and not fa_decode_hmx_kv_split
    ), (
        "flash_attention_ragged_paged: block-sparse attention is wired into"
        " the HMX key-split decode kernel only"
    )
    comptime assert selected_token_count == 0 or (
        fa_decode_hmx_kv_split
        and (draft_len == 1 or (hmx_dec_unit_cores == 1 and n_kv_heads == 1))
        and selected_block_count == 0
        and kv_pair_dim == 1
        and not kv_is_int8
        and selected_token_count * 4 <= 65535
    ), (
        "flash_attention_ragged_paged: token-sparse attention is wired into"
        " the HMX key-split kernel version on an fp16 shared latent row, with"
        " a row list that fits one descriptor; above draft_len 1 (packed"
        " prefix rows) one core per unit and one KV head"
    )
    comptime assert (
        not selected_tokens_physical or selected_token_count > 0
    ), "flash_attention_ragged_paged: physical rows are a token-sparse walk"
    comptime assert selected_tokens_split == 0 or (
        selected_tokens_physical
        and 0 < selected_tokens_split < selected_token_count
        and draft_len == 1
    ), (
        "flash_attention_ragged_paged: a two-cache list is a physical"
        " token-sparse decode walk with entries in both parts"
    )
    comptime assert (token_walk_dense and token_walk_listed) or (
        selected_token_count > 0
        and (token_walk_listed or draft_len > 1)
        and (token_walk_dense or draft_len == 1)
    ), (
        "flash_attention_ragged_paged: a token walk filter needs token-sparse"
        " attention; a pack walk drops only listed rows, a unit walk only"
        " dense rows"
    )
    comptime assert sparse_resident_bytes == 0 or (
        selected_token_count > 0 and draft_len == 1 and n_kv_heads == 1
    ), (
        "flash_attention_ragged_paged: a resident latent prefix is wired for"
        " the token-sparse unit walk on one KV head"
    )
    comptime assert not (
        selected_tokens_physical and sparse_resident_bytes > 0
    ), (
        "flash_attention_ragged_paged: the resident latent prefix reads the"
        " page table, which physical rows skip"
    )
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime group_size = H // Hkv
    comptime D = head_dim
    comptime DV = v_head_dim
    comptime assert v_head_dim % 64 == 0 and v_head_dim <= head_dim, (
        "attention.mha.ragged.paged on QAIC: v_head_dim must be a multiple of"
        " 64 and at most head_dim"
    )
    comptime assert k_rope_dim == 0 or (
        dtype == DType.float16
        and local_window == 0
        and not fa_decode_hmx_kv_split
        and k_rope_dim % 64 == 0
        and k_rope_dim <= mla_cache_dim
        and v_head_dim == head_dim - k_rope_dim
        and (
            not kv_is_int8
            or (
                mx_block > 0
                and int8_fused
                and not kv_is_perhead_int8
                and not kv_is_perchan_int8
                and k_rope_dim % mx_block == 0
                and mla_cache_dim % mx_block == 0
            )
        )
    ), (
        "attention.mha.ragged.paged on QAIC: k_rope_dim is global, not the"
        " fa_decode_hmx_kv_split kernel version, needs v_head_dim =="
        " head_dim - k_rope_dim (the K nope / V width), and on int8 the"
        " fused MXINT8 path with blocks dividing the rope and latent"
    )
    comptime assert kv_pair_dim == 1 or kv_pair_dim == 2, (
        "attention.mha.ragged.paged on QAIC: kv_pair_dim must be 1 (shared row)"
        " or 2"
    )
    comptime KV_SHARED = kv_pair_dim == 1
    comptime assert out_dim % 64 == 0 and out_dim <= D, (
        "attention.mha.ragged.paged on QAIC: out_dim must be a multiple of 64"
        " and at most head_dim"
    )
    # MXINT8 per-head_dim block count (D / mx_block); 1 when mx_block == 0 (the
    # per-tensor / fp16 path) so the comptime div stays well-defined. The scale
    # ring is only allocated/read when `kv_is_int8 and mx_block > 0`.
    comptime _SB = (D // mx_block) if mx_block > 0 else 1
    comptime State = OnlineState[FA_STATE_DTYPE, 1]
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime Q_BYTES = BM * D * DT_BYTES
    comptime K_BYTES = BN * D * DT_BYTES
    comptime V_BYTES = BN * DV * DT_BYTES
    # Two-level chunked CR buffer: each of the `chunk_count` ring slots holds
    # up to `chunk_cap_tiles` croutonised KV tiles (1 MiB/slot => 4 MiB total
    # for K + V at chunk_count=2). num_chunks == 1 (whole KV fits one slot)
    # degenerates to the bulk regime; > 1 streams chunk-at-a-time. The body
    # handles both.
    comptime CR_PER_SLOT_BYTES = 1024 * 1024
    comptime chunk_cap_tiles = CR_PER_SLOT_BYTES // max(K_BYTES, V_BYTES) if (
        max(K_BYTES, V_BYTES) <= CR_PER_SLOT_BYTES
    ) else 1
    # CR ring depth (convert<->compute overlap; double-buffer minimum = 2).
    # Threaded to the body's `chunk_count` param, the chunk_ready pipe depth,
    # and the CR VTCM alloc. Must be a power of 2 (QaicPipelineSync depth).
    comptime chunk_count: Int = 2
    comptime S_BYTES = BM * BN * DT_BYTES
    comptime O_BYTES = BM * DV * DT_BYTES
    comptime O_ACC_BYTES = BM * DV * size_of[Scalar[FA_O_ACC_DTYPE]]()
    comptime RS_BYTES = BM * size_of[State]()
    # The per-row correction plus the split-barrier body's copy of the
    # previous tile's (see `_deferred_phase_c`).
    comptime CORR_BYTES = 2 * BM * DT_BYTES
    # HSD row strides on the Q/O side (no cross-batch padding).
    comptime q_row_stride_elems = H * D
    comptime o_row_stride_elems = H * out_dim
    # Per-head K / V width in `kv_blocks`: head_dim, less the rope columns
    # that come from `k_rope_cache`.
    comptime DC = D - k_rope_dim
    # KV row stride inside a paged block: n_kv_heads * DC.
    comptime kv_row_stride_elems = Hkv * DC
    # MXINT8 scales per head per token in `kv_scales` (the K tile's scale row
    # is `_SB` wide; the rope scales come from `k_rope_scales`).
    comptime _SBC = (DC // mx_block) if mx_block > 0 else 1
    # The 2-D DMA descriptor packs widths and strides into 16-bit fields. The
    # `fa_decode_hmx_kv_split` kernel version never puts an `H * D` stride in a
    # field (it walks per head).
    comptime if not fa_decode_hmx_kv_split:
        comptime assert (
            q_row_stride_elems * DT_BYTES < 65536
            and o_row_stride_elems * DT_BYTES < 65536
            and kv_row_stride_elems * (1 if kv_is_int8 else DT_BYTES) < 65536
        ), (
            "attention.mha.ragged.paged on QAIC: a DMA row stride exceeds 16"
            " bits"
        )
    # BN-aligned tiles must lie within one page so a single DMA suffices.
    # Matches B200's `block_paged_ptr[BN]` constraint at gpu/mha.mojo:758-771.
    comptime assert page_size >= BN and page_size % BN == 0, (
        "attention.mha.ragged.paged on QAIC: page_size must be >= BN=64 and a"
        " multiple of BN"
    )
    # VTCM scratch sizes for q_offsets, cache_lengths, kv_lookup_table.
    comptime Q_OFFSETS_BYTES = (max_batch + 1) * 4
    comptime CACHE_LEN_BYTES = max_batch * 4
    # Physical rows: no table. The dense walk's tile offsets, computed and
    # unused on the token-sparse walk, still index it by key slot.
    comptime _NUM_LUT_BYTES = (
        ceildiv(selected_token_count, page_size)
        * 4 if selected_tokens_physical else max_batch
        * max_lut_pages_per_seq
        * 4
    )
    comptime assert not scales_lut or (
        kv_is_int8
        and mx_block > 0
        and selected_block_count == 0
        and selected_token_count == 0
    ), "scales_lut pages the MXINT8 scales of a dense walk"
    # The scale page table follows the value page table in one allocation.
    comptime LUT_BYTES = _NUM_LUT_BYTES * (2 if scales_lut else 1)

    # ---- KV-outer / group-inner convert-reuse budget (comptime dispatch) ----
    # Convert each KV chunk to crouton ONCE per body call and amortize it
    # across the co-located GQA group of query heads (all sharing this kv_h's
    # K/V): the caller packs the group's run into ONE body call (up to
    # PACK_MAX-wide q_ctx) instead of capping at n_q_tile and re-converting per
    # pack. Online-softmax keeps each packed head's accumulators (Q_cr, S/P
    # rings, PV_cr, O_acc, rs, corr) VTCM-resident for the whole KV stream, so
    # the per-head footprint grows with the pack width. `reuse_fits` is a pure
    # comptime bool: if the PACK_MAX-wide per-head state + shared rings + the
    # chunk_count CR ring fit VTCM (8 MiB on hexagonv68), take the reuse path;
    # else fall back to n_q_tile Q-outer packing. Comptime, so exactly one arm
    # compiles per shape.
    comptime _per_head_bytes = (
        2 * Q_BYTES
        + 2 * SP_STAGES * S_BYTES
        + PV_STAGES * O_BYTES
        + O_BYTES
        + O_ACC_BYTES
        + RS_BYTES
        + CORR_BYTES
    )
    comptime _shared_bytes = (
        KV_RING_STAGES * (K_BYTES + V_BYTES)
        # int8-KV: extra 1-byte/elem K+V DMA rings (widened into the fp16
        # rings).
        + (2 * KV_RING_STAGES * BN * D * 1 if kv_is_int8 else 0)
        # MXINT8: extra fp16 K+V per-block scale rings (BN x D/mx_block each,
        # +128 B/slot over-read pad; see the scale-ring alloc below).
        + (
            2
            * KV_RING_STAGES
            * (BN * _SB * 2 + 128) if (kv_is_int8 and mx_block > 0) else 0
        )
        + Q_OFFSETS_BYTES
        + CACHE_LEN_BYTES
        + LUT_BYTES
    )
    comptime _cr_bytes = chunk_count * chunk_cap_tiles * (K_BYTES + V_BYTES)
    # Per-NSP VTCM budget (8 MiB hexagonv68 aic100 / 16 MiB hexagonv81 aic200),
    # same arch-derived pattern as `DRAGONFLY_NUM_CORES`.
    comptime _VTCM_BYTES = Int(
        default_qaic_gpu_info().shared_memory_per_multiprocessor
    )
    # Slack for per-alloc HMX_ALIGNMENT(2048) padding (~104 aligned allocs at
    # PACK_MAX=8, D=512).
    comptime _VTCM_MARGIN = 256 * 1024
    # The decode HMX kernel (see `fa_decode_hmx_kv_split`) uses slot 0 only and
    # owns its K/V rings, so it drops the generic pack to width 1 to keep a
    # deeper / wider ring inside the VTCM budget. The generic walk is not
    # reachable on that instantiation (the kernel version returns, or bails on a
    # non-decode launch).
    comptime engage_hmx_dec = fa_decode_hmx_kv_split and fa_decode_hmx_selected[
        num_cores, n_heads, n_kv_heads, head_dim, local_window
    ]()
    comptime if fa_decode_hmx_kv_split:
        comptime assert engage_hmx_dec, (
            "fa_decode_hmx_kv_split requested for an ineligible shape; gate the"
            " instantiation on fa_decode_hmx_selected"
        )
        comptime assert (
            page_size % hmx_dec_bn == 0 and hmx_dec_bn % 32 == 0
        ), "hmx_dec_bn must divide page_size and be a multiple of 32"
        comptime assert (
            hmx_dec_ring > hmx_dec_prefetch
        ), "hmx_dec_ring must exceed hmx_dec_prefetch"
        comptime if kv_is_int8:
            comptime assert (
                mx_block > 0
                and not kv_is_perhead_int8
                and not kv_is_perchan_int8
                and not instrumented
            ), (
                "the fa_decode_hmx_kv_split version reads int8 as MXINT8"
                " per-block scales only, and `instrumented` rides the kv_scales"
                " operand"
            )
    comptime assert (
        not KV_SHARED and out_dim == v_head_dim
    ) or engage_hmx_dec, (
        "kv_pair_dim == 1 / out_dim < head_dim are wired for the hmx version"
        " only"
    )
    # `fa_decode_hmx_kv_split` head-block partition. A group wider than `BM` is
    # `HMX_DEC_NBLK` blocks of `BM` heads-as-rows; the cores are factored into
    # `HMX_DEC_HEAD_GROUPS` head groups x `HMX_DEC_KEY_GROUPS` key groups and
    # the reduce tree spans only the `HMX_DEC_KEY_GROUPS` cores of a head group.
    # Two kernel versions:
    #   `HMX_DEC_HEAD_GROUPS == HMX_DEC_NBLK`: one block per core over
    # 1/`HMX_DEC_KEY_GROUPS` of the keys.
    #     Shallowest tree, but every head group streams and croutonises the
    #     whole cache (`HMX_DEC_NBLK` x the DDR traffic).
    #   `HMX_DEC_HEAD_GROUPS == 1`: every core walks ALL blocks, as `HMX_DEC_NQ`
    # per-Q contexts
    #     of one body call, against ONE stream of its 1/`num_cores` slice:
    #     each tile is loaded and converted once and hit by `HMX_DEC_NQ` QK/PV
    #     MMAs. Full-width tree; `HMX_DEC_NQ` x the per-Q VTCM state.
    # `hmx_dec_head_groups` selects; 0 takes the 2-D kernel version whenever the
    # blocks are full and their count divides the core count,
    # unless `hmx_dec_unit_cores` is set. Both keep the row
    # counts comptime: the reduce and store closures loop over them, and a
    # runtime bound would cost a frame slot in every instantiation, GQA
    # included.
    comptime HMX_DEC_NBLK = ceildiv(group_size, BM)
    comptime _HMX_DEC_HEAD_GROUPS_AUTO = HMX_DEC_NBLK if (
        hmx_dec_unit_cores == 0
        and HMX_DEC_NBLK.is_power_of_two()
        and HMX_DEC_NBLK <= num_cores
        and group_size % BM == 0
    ) else 1
    comptime HMX_DEC_HEAD_GROUPS = (
        hmx_dec_head_groups if hmx_dec_head_groups
        > 0 else _HMX_DEC_HEAD_GROUPS_AUTO
    )
    comptime if fa_decode_hmx_kv_split:
        comptime assert HMX_DEC_HEAD_GROUPS == 1 or (
            HMX_DEC_HEAD_GROUPS == HMX_DEC_NBLK
            and HMX_DEC_HEAD_GROUPS.is_power_of_two()
            and HMX_DEC_HEAD_GROUPS <= num_cores
            and group_size % BM == 0
        ), (
            "hmx_dec_head_groups must be 1 or the head-block count, a power of"
            " two dividing num_cores, with full BM-row blocks"
        )
    comptime HMX_DEC_KEY_GROUPS = (
        hmx_dec_unit_cores if hmx_dec_unit_cores
        > 0 else num_cores // HMX_DEC_HEAD_GROUPS
    )
    # Independent (token, KV head) units in flight: cores are `SLOTS` groups of
    # `HMX_DEC_KEY_GROUPS`; the head-block split and the unit slots exclude
    # each other.
    comptime HMX_DEC_SLOTS = num_cores // HMX_DEC_KEY_GROUPS if (
        HMX_DEC_HEAD_GROUPS == 1
    ) else 1
    comptime if fa_decode_hmx_kv_split and hmx_dec_unit_cores > 0:
        comptime assert (
            HMX_DEC_HEAD_GROUPS == 1
            and hmx_dec_unit_cores.is_power_of_two()
            and hmx_dec_unit_cores <= num_cores
            and (draft_len == 1 or selected_token_count > 0)
        ), (
            "hmx_dec_unit_cores: one head group, power of two, decode or"
            " token-sparse"
        )
    comptime HMX_DEC_NQ = HMX_DEC_NBLK // HMX_DEC_HEAD_GROUPS
    # Rows this core owns per (batch, kv_head): the whole group on the 1-D
    # kernel version, one block on the 2-D kernel version. Q rows of one body
    # call and slots of the exchange region alike.
    comptime HMX_DEC_ROWS = group_size if HMX_DEC_HEAD_GROUPS == 1 else BM
    # Speculative verify (`draft_len > 1`) packs a sequence's (query token,
    # head) rows into the M tiles, token major, `HMX_DEC_ROWS` rows per token,
    # so each key tile is loaded and croutonised once for all the draft tokens a
    # pass holds rather than once per token. A pass is `HMX_DEC_VERIFY_NQ`
    # tiles,
    # `HMX_DEC_VERIFY_ROWS` rows; a draft that does not fit takes more passes.
    # At
    # `draft_len == 1` both are the decode values.
    comptime _HMX_DEC_VERIFY_NQ_WANT = ceildiv(HMX_DEC_ROWS * draft_len, BM)
    comptime _HMX_DEC_VERIFY_NQ_CAP = (
        _HMX_DEC_VERIFY_TILES if _HMX_DEC_VERIFY_TILES
        > HMX_DEC_NQ else HMX_DEC_NQ
    )
    comptime HMX_DEC_VERIFY_NQ = HMX_DEC_NQ if draft_len == 1 else (
        _HMX_DEC_VERIFY_NQ_WANT if _HMX_DEC_VERIFY_NQ_WANT
        < _HMX_DEC_VERIFY_NQ_CAP else _HMX_DEC_VERIFY_NQ_CAP
    )
    comptime HMX_DEC_VERIFY_ROWS = (
        HMX_DEC_ROWS if draft_len == 1 else HMX_DEC_VERIFY_NQ * BM
    )
    # Token-sparse prefill (`draft_len > 1`): the rows that list every key
    # they see share passes of whole tokens, as verify packs a draft. A pass
    # starts at a multiple of its size in key positions, so its rows walk the
    # same key tiles; every other row is a single-token item.
    comptime token_pack = selected_token_count > 0 and draft_len > 1
    comptime TOKEN_PACK_MAX = HMX_DEC_VERIFY_ROWS // HMX_DEC_ROWS
    comptime TOKEN_PACK_MIN = max(BM // HMX_DEC_ROWS, 1)
    comptime if token_pack:
        comptime assert (
            TOKEN_PACK_MAX.is_power_of_two()
            and TOKEN_PACK_MIN.is_power_of_two()
            and TOKEN_PACK_MIN <= TOKEN_PACK_MAX
            and hmx_dec_bn % TOKEN_PACK_MAX == 0
        ), "token_pack: power-of-two passes that divide a key tile"
    comptime _NQT = HMX_DEC_VERIFY_NQ if engage_hmx_dec else n_q_tile
    comptime reuse_fits = (
        (
            group_size * _per_head_bytes
            + _shared_bytes
            + _cr_bytes
            + _VTCM_MARGIN
        )
        <= _VTCM_BYTES
    ) and not engage_hmx_dec
    # Widest pack the reuse path allocates for. The run-length ladder only
    # emits power-of-2 pack widths <= PACK_MAX, so a non-power-of-2 group_size
    # is handled by rounding the effective pack down (arrays are sized to
    # group_size, harmlessly over-allocating the unused high slots).
    comptime PACK_MAX = group_size if reuse_fits else _NQT

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    comptime assert (
        not instrumented or fa_decode_hmx_kv_split
    ), "instrumented is wired for the fa_decode_hmx_kv_split version only"
    var hmx_dec_prof = Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if instrumented:
        hmx_dec_prof = kv_scales.unsafe_bitcast[UInt64]().unsafe_offset(
            core_id * HMX_DEC_PROF_CORE_STRIDE
        )
        if thread_id == 0:
            hmx_dec_prof[] = read_cycle_counter()

    # The pool as a plain pointer: real in pointer mode, dangling and never
    # read in deferred and DMA-KV mode, for the paths (HMX key split,
    # multicast, the sparse walks) those modes exclude and that need a
    # pointer.
    var kv_pool: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    comptime if no_pool_ptr:
        kv_pool = Pointer[Scalar[dtype], MutUnsafeAnyOrigin].unsafe_dangling()
    else:
        kv_pool = kv_blocks

    # Driver clamps the launch to the live NSP count; re-derive it (PR #96056).
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    # Dispatcher also guards these; the device-side check protects the offsets
    # DMAs below from overflowing their VTCM regions.
    comptime if selected_block_count > 0:
        if (
            batch_size > max_batch
            or batch_size <= 0
            or max_pages_per_seq > max_lut_pages_per_seq
        ):
            _launch_fatal[
                "sparse decode: batch size or page table beyond the kernel"
                " limits\n"
            ]()
            return
    if batch_size <= 0:
        return
    # A launch past these caps aborts: an unwritten output would pass for a
    # result. Physical rows read no page table, so a width of 0 checks the
    # batch cap alone.
    var table_width = 0
    comptime if not selected_tokens_physical:
        table_width = max_pages_per_seq
    if not fa_paged_table_fits(
        batch_size, table_width, max_batch, max_lut_pages_per_seq
    ):
        _launch_fatal[
            "mha ragged paged: batch size or page table beyond the kernel"
            " limits\n"
        ]()
        return

    var hmx_tid = UInt32(hmx_thread_id())
    var is_hmx = thread_id == hmx_tid
    var is_dma = is_hmx
    # HVX is the low `FA_NUM_HVX` LAUNCHED compute threads, not the arch's
    # native `num_hvx_threads()` (4 aic100 / 8 aic200) -- the dedicated DMA
    # thread sits above them and must not claim an HVX row slice (the
    # partitioning below is `thread_id * rows_per_hvx`), and on aic200 only
    # FA_NUM_HVX threads are actually launched under FA_THREAD_MASK.
    var is_hvx = thread_id < UInt32(FA_NUM_HVX)

    # Split-barrier HVX teams (see `_mha_per_tile_split_barrier`'s
    # `FA_NUM_HVX_TEAMS`).
    # The split-barrier body launches FA_NUM_HVX_TOTAL HVX threads under
    # FA_THREAD_MASK_SB and splits them into two DISJOINT teams of FA_NUM_HVX
    # that never join the same counting barrier -- Team A converts (K/V rm ->
    # crouton in, O crouton -> rm out), Team B does softmax + correction.
    #
    # `team_tid` is the team-LOCAL id (0..FA_NUM_HVX-1) and is what every
    # row/pair partition downstream must index by (`team_tid * rows_per_hvx`,
    # `range(team_tid, n, FA_NUM_HVX)`, `_hp_first_owned_pair`): each partition
    # is sized for a team of FA_NUM_HVX, so feeding it a raw aic200 `thread_id`
    # of 4..7 would run off the end of the tile. The raw `thread_id` is still
    # what DMA submit/wait and the instrumentation timestamps use.
    #
    # SINGLE-TEAM ARCHES (aic100, FA_NUM_HVX_TEAMS == 1): there is no second
    # team to hand the softmax role to, so BOTH roles collapse onto the one
    # team -- `is_cvt == is_sfm == is_hvx` and `team_tid == thread_id`, which
    # reproduces the pre-team body exactly (one team doing convert THEN softmax
    # in program order). Deriving `is_sfm` as "the upper team" instead would
    # make it comptime-false here and nothing would run softmax or init O_acc,
    # hanging T8 on `sp_done_consumer.wait()`.
    comptime _one_team = FA_NUM_HVX_TEAMS == 1
    var is_cvt = thread_id < UInt32(FA_NUM_HVX)
    var is_sfm = is_cvt if _one_team else (
        thread_id >= UInt32(FA_NUM_HVX)
        and thread_id < UInt32(FA_NUM_HVX + FA_NUM_SFM_HVX)
    )
    var team_tid = thread_id % UInt32(FA_NUM_HVX)

    # VTCM layout (same K/V/S/P ring as the cached kernel, plus lookup_table).
    # Per-Q state (Q_rm, Q_cr, S/P ring, PV_cr, O_acc, O_rm, rs, corr) is
    # allocated PACK_MAX times so a body call can pack up to PACK_MAX Q-tiles:
    # the reuse path packs the co-located GQA group; the fallback packs
    # n_q_tile (PACK_MAX == n_q_tile there). Single-Q calls use slot 0 only.
    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    # Multicast dst offsets are measured from the device's VTCM base.
    var vtcm_origin = Int(vtcm.base)
    var Q_rm_arr = Array[Int, PACK_MAX](fill=Int(0))
    var Q_cr_arr = Array[Int, PACK_MAX](fill=Int(0))
    comptime for _qi in range(PACK_MAX):
        Q_rm_arr[_qi] = Int(vtcm.alloc(Q_BYTES))
    comptime for _qi in range(PACK_MAX):
        Q_cr_arr[_qi] = Int(vtcm.alloc(Q_BYTES))
    var K_rm_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    var V_rm_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    comptime if not engage_hmx_dec:
        for _s in range(KV_RING_STAGES):
            K_rm_addr[_s] = Int(vtcm.alloc(K_BYTES))
        for _s in range(KV_RING_STAGES):
            V_rm_addr[_s] = Int(vtcm.alloc(V_BYTES))
    # int8-KV: separate 1-byte/elem K/V DMA rings. The body DMAs int8 tiles here
    # and widens them into the fp16 K_rm/V_rm rings before the crouton convert.
    # Comptime-gated so the fp16 VTCM layout is byte-identical when off.
    comptime KV_BYTES_I8 = BN * D * 1
    var K_rm_i8_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    var V_rm_i8_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    comptime if kv_is_int8:
        for _s in range(KV_RING_STAGES):
            K_rm_i8_addr[_s] = Int(vtcm.alloc(KV_BYTES_I8))
        for _s in range(KV_RING_STAGES):
            V_rm_i8_addr[_s] = Int(vtcm.alloc(KV_BYTES_I8))
    # MXINT8: per-block scale rings (fp16, BN x D/mx_block per slot), parallel
    # to the int8 KV ring. `_load` DMAs each tile's scales into slot [stage];
    # the convert reads them. Comptime-gated so the fp16 / per-tensor layout is
    # byte-identical when off.
    comptime SCALE_BYTES = BN * _SB * 2
    # +128 B (one HVX vector) tail pad per slot: `_convert`'s
    # `_widen_i8_to_f16_mxblock` loads each row's scales with `load[width=64]`,
    # over-reading `(64 - _SB)` fp16 past the last row. Padding each slot keeps
    # the over-read inside mapped VTCM independent of the neighbouring bump
    # order (mirrors the decode kernel's scale-scratch pad). Gated on the MXINT8
    # path, so the fp16 / per-tensor VTCM layout is byte-identical.
    comptime SCALE_SLOT_BYTES = SCALE_BYTES + 128
    var K_sc_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    var V_sc_addr = Array[Int, KV_RING_STAGES](fill=Int(0))
    comptime if kv_is_int8 and mx_block > 0:
        for _s in range(KV_RING_STAGES):
            K_sc_addr[_s] = Int(vtcm.alloc(SCALE_SLOT_BYTES))
        for _s in range(KV_RING_STAGES):
            V_sc_addr[_s] = Int(vtcm.alloc(SCALE_SLOT_BYTES))
    # Chunk-resident crouton buffers (CR ring, depth chunk_count). Each slot
    # holds `chunk_cap_tiles` croutonised KV tiles; the body streams
    # chunk-at-a-time through these.
    var K_cr_chunk_addr = Array[Int, chunk_count](fill=Int(0))
    var V_cr_chunk_addr = Array[Int, chunk_count](fill=Int(0))
    # Verify: the crouton ring slot takes the VTCM the draft's M tiles, rings
    # and exchange region leave, up to the decode's 1 MiB slot. Terms mirror
    # the budget assert below.
    comptime _HMX_DEC_TILE_BYTES = hmx_dec_bn * D * DT_BYTES
    comptime _HMX_DEC_KV_COPIES = 1 if KV_SHARED else 2
    comptime _HMX_DEC_V_PER_Q = (
        2 * Q_BYTES
        + 2 * SP_STAGES * (S_BYTES + BM * hmx_dec_bn * DT_BYTES)
        + (PV_STAGES + 1) * O_BYTES
        + O_ACC_BYTES
        + 2 * HMX_ALIGNMENT
    )
    comptime _HMX_DEC_V_I8 = (
        KV_RING_STAGES * 2 * (KV_BYTES_I8 + SCALE_SLOT_BYTES)
        + hmx_dec_ring
        * _HMX_DEC_KV_COPIES
        * (hmx_dec_bn * D + hmx_dec_bn * _SB * 2 + 128)
    ) if kv_is_int8 else 0
    comptime _HMX_DEC_V_FIXED = (
        HMX_DEC_VERIFY_NQ * _HMX_DEC_V_PER_Q
        + hmx_dec_ring * _HMX_DEC_KV_COPIES * _HMX_DEC_TILE_BYTES
        + 2
        * HMX_DEC_VERIFY_ROWS
        * ((D * 4 + 8 + HMX_ALIGNMENT - 1) // HMX_ALIGNMENT)
        * HMX_ALIGNMENT
        + _HMX_DEC_V_I8
        + LUT_BYTES
        + sparse_resident_bytes
    )
    comptime _HMX_DEC_V_CR_FIT = (
        _VTCM_BYTES - _VTCM_MARGIN - _HMX_DEC_V_FIXED
    ) // (2 * chunk_count * _HMX_DEC_TILE_BYTES)
    comptime _HMX_DEC_V_CR_MAX = CR_PER_SLOT_BYTES // _HMX_DEC_TILE_BYTES
    comptime HMX_DEC_V_CR_TILES = (
        _HMX_DEC_V_CR_FIT if _HMX_DEC_V_CR_FIT
        < _HMX_DEC_V_CR_MAX else _HMX_DEC_V_CR_MAX
    )
    # A resident latent prefix takes its VTCM from the crouton ring, sized as
    # verify sizes it.
    comptime _HMX_DEC_CR_FILLS = draft_len > 1 or sparse_resident_bytes > 0
    comptime if sparse_resident_bytes > 0:
        comptime assert (
            HMX_DEC_V_CR_TILES >= 1
        ), "no VTCM left for the crouton ring beside the resident latent rows"
    comptime CR_SLOT_BYTES = (
        HMX_DEC_V_CR_TILES * _HMX_DEC_TILE_BYTES
    ) if _HMX_DEC_CR_FILLS else chunk_cap_tiles * K_BYTES
    comptime V_CR_SLOT_BYTES = (
        CR_SLOT_BYTES
    ) if _HMX_DEC_CR_FILLS else chunk_cap_tiles * V_BYTES
    for _s in range(chunk_count):
        K_cr_chunk_addr[_s] = Int(vtcm.alloc(CR_SLOT_BYTES))
    for _s in range(chunk_count):
        V_cr_chunk_addr[_s] = Int(vtcm.alloc(V_CR_SLOT_BYTES))
    var S_addr_flat = Array[Int, SP_STAGES * PACK_MAX](fill=Int(0))
    var P_addr_flat = Array[Int, SP_STAGES * PACK_MAX](fill=Int(0))
    comptime for _qi in range(PACK_MAX):
        for _s in range(SP_STAGES):
            S_addr_flat[_qi * SP_STAGES + _s] = Int(vtcm.alloc(S_BYTES))
    comptime for _qi in range(PACK_MAX):
        for _s in range(SP_STAGES):
            P_addr_flat[_qi * SP_STAGES + _s] = Int(vtcm.alloc(S_BYTES))
    var PV_cr_arr = Array[Int, PACK_MAX](fill=Int(0))
    var O_acc_cr_arr = Array[Int, PACK_MAX](fill=Int(0))
    var O_rm_arr = Array[Int, PACK_MAX](fill=Int(0))
    comptime for _qi in range(PACK_MAX):
        PV_cr_arr[_qi] = Int(vtcm.alloc(PV_STAGES * O_BYTES))
    comptime for _qi in range(PACK_MAX):
        O_acc_cr_arr[_qi] = Int(vtcm.alloc(O_ACC_BYTES))
    comptime for _qi in range(PACK_MAX):
        O_rm_arr[_qi] = Int(vtcm.alloc(O_BYTES))
    var rs_arr = Array[Int, PACK_MAX](fill=Int(0))
    var corr_arr = Array[Int, PACK_MAX](fill=Int(0))
    comptime for _qi in range(PACK_MAX):
        rs_arr[_qi] = Int(vtcm.alloc[alignment=8](RS_BYTES))
    comptime for _qi in range(PACK_MAX):
        corr_arr[_qi] = Int(vtcm.alloc[alignment=8](CORR_BYTES))
    var qoffs_raw = vtcm.alloc[alignment=8](Q_OFFSETS_BYTES)
    var clens_raw = vtcm.alloc[alignment=8](CACHE_LEN_BYTES)
    var lut_raw = vtcm.alloc[alignment=8](LUT_BYTES)
    # Block-sparse decode: one record per (KV head, query row), the row's own
    # list as the indexer emits it (see `_sparse_submit_row_lists`).
    comptime SPARSE_STRIDE = _sparse_meta_stride[selected_block_count]()
    var sparse_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if selected_block_count > 0:
        sparse_raw = vtcm.alloc[alignment=8](
            SPARSE_MAX_QUERY_ROWS * Hkv * SPARSE_STRIDE * 4
        )
    # Token-sparse: the current unit's list (copied in; its leading valid
    # entries are the walk's key rows) and the walk length the load thread
    # hands the other threads.
    var token_rows_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var token_count_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if selected_token_count > 0:
        comptime if selected_tokens_split > 0:
            # The word before the list holds the second cache's byte offset
            # from the first (see `two_cache_rows`).
            token_rows_raw = vtcm.alloc[alignment=8](
                selected_token_count * 4 + 8
            ).unsafe_offset(8)
        else:
            token_rows_raw = vtcm.alloc[alignment=8](selected_token_count * 4)
        token_count_raw = vtcm.alloc[alignment=8](8)
    # `fa_decode_hmx_kv_split` exchange region: `[OWN: HMX_DEC_ROWS slots][PEER:
    # HMX_DEC_ROWS slots]`, each slot `[O: D fp32][m][l]` padded to
    # HMX_ALIGNMENT, identical on every core so one broadcast of OWN lands in
    # the receiver's PEER and the two partials of a head sit a comptime
    # `HMX_DEC_HALF_F32` apart (the decode kernel's exchange layout). Plus the
    # per-NSP multicast dst-offset table and the one offset scalar it points at.
    comptime HMX_DEC_SLOT_BYTES = (
        (D * 4 + 8 + HMX_ALIGNMENT - 1) // HMX_ALIGNMENT
    ) * HMX_ALIGNMENT
    comptime HMX_DEC_SLOT_F32 = HMX_DEC_SLOT_BYTES // 4
    comptime HMX_DEC_HALF_BYTES = HMX_DEC_VERIFY_ROWS * HMX_DEC_SLOT_BYTES
    comptime HMX_DEC_HALF_F32 = HMX_DEC_VERIFY_ROWS * HMX_DEC_SLOT_F32
    comptime HMX_DEC_PTR_BYTES = size_of[Pointer[UInt32, MutUnsafeAnyOrigin]]()
    var hmx_dec_xch_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var hmx_dec_mc_off_raw = Pointer[
        UInt8, MutUnsafeAnyOrigin
    ].unsafe_dangling()
    var hmx_dec_dstoff_raw = Pointer[
        UInt8, MutUnsafeAnyOrigin
    ].unsafe_dangling()
    # The kernel version's own K/V ring (`hmx_dec_ring` slots of `hmx_dec_bn`
    # rows) and S/P rings (`BM x hmx_dec_bn`); the generic ones are sized for
    # `BN` and are not allocated on this instantiation.
    comptime HMX_DEC_KV_BYTES = hmx_dec_bn * D * DT_BYTES
    comptime HMX_DEC_S_BYTES = BM * hmx_dec_bn * DT_BYTES
    comptime HMX_DEC_CHUNK_CAP = CR_PER_SLOT_BYTES // HMX_DEC_KV_BYTES if (
        HMX_DEC_KV_BYTES <= CR_PER_SLOT_BYTES
    ) else 1
    var hmx_dec_K_rm_addr = Array[Int, hmx_dec_ring](fill=Int(0))
    var hmx_dec_V_rm_addr = Array[Int, hmx_dec_ring](fill=Int(0))
    var hmx_dec_S_addr = Array[Int, SP_STAGES](fill=Int(0))
    var hmx_dec_P_addr = Array[Int, SP_STAGES](fill=Int(0))
    # int8: the kernel version's 1-byte K ring and per-block scale ring
    # (`hmx_dec_bn` rows x
    # `_SB` fp16 + the widen's 128 B over-read pad), depth `hmx_dec_ring`. A
    # shared latent row is one int8 tile and one scale tile, so V aliases K on
    # both.
    comptime HMX_DEC_KV_BYTES_I8 = hmx_dec_bn * D
    comptime HMX_DEC_SCALE_SLOT_BYTES = hmx_dec_bn * _SB * 2 + 128
    comptime if engage_hmx_dec and draft_len > 1:
        # Everything this instantiation allocates, less the small alignment-8
        # scalars `_VTCM_MARGIN` covers.
        comptime _per_q = (
            2 * Q_BYTES
            + 2 * SP_STAGES * (S_BYTES + HMX_DEC_S_BYTES)
            + (PV_STAGES + 1) * O_BYTES
            + O_ACC_BYTES
            + 2 * HMX_ALIGNMENT
        )
        comptime _i8_rings = (
            KV_RING_STAGES * 2 * (KV_BYTES_I8 + SCALE_SLOT_BYTES)
            + hmx_dec_ring
            * (1 if KV_SHARED else 2)
            * (HMX_DEC_KV_BYTES_I8 + HMX_DEC_SCALE_SLOT_BYTES)
        ) if kv_is_int8 else 0
        comptime _verify_vtcm = (
            HMX_DEC_VERIFY_NQ * _per_q
            + 2 * chunk_count * CR_SLOT_BYTES
            + hmx_dec_ring * (1 if KV_SHARED else 2) * HMX_DEC_KV_BYTES
            + 2 * HMX_DEC_HALF_BYTES
            + _i8_rings
            + LUT_BYTES
        )
        comptime assert (
            HMX_DEC_V_CR_TILES >= 1
        ), "no VTCM left for the verify crouton ring"
        comptime assert (
            _verify_vtcm + _VTCM_MARGIN <= _VTCM_BYTES
        ), "verify M tiles and crouton ring exceed the VTCM budget"
    var hmx_dec_K_rm_i8_addr = Array[Int, hmx_dec_ring](fill=Int(0))
    var hmx_dec_V_rm_i8_addr = Array[Int, hmx_dec_ring](fill=Int(0))
    var hmx_dec_Ksc_addr = Array[Int, hmx_dec_ring](fill=Int(0))
    var hmx_dec_Vsc_addr = Array[Int, hmx_dec_ring](fill=Int(0))
    # S/P rings of contexts 1.. on the 1-D kernel version (context 0 uses the
    # above).
    var hmx_dec_S_addr_flat = Array[Int, HMX_DEC_VERIFY_NQ * SP_STAGES](
        fill=Int(0)
    )
    var hmx_dec_P_addr_flat = Array[Int, HMX_DEC_VERIFY_NQ * SP_STAGES](
        fill=Int(0)
    )
    comptime if engage_hmx_dec:
        hmx_dec_xch_raw = vtcm.alloc(2 * HMX_DEC_HALF_BYTES)
        hmx_dec_mc_off_raw = vtcm.alloc[alignment=8](
            num_cores * HMX_DEC_PTR_BYTES
        )
        hmx_dec_dstoff_raw = vtcm.alloc[alignment=8](4)
        for _s in range(hmx_dec_ring):
            hmx_dec_K_rm_addr[_s] = Int(vtcm.alloc(HMX_DEC_KV_BYTES))
        comptime if KV_SHARED:
            hmx_dec_V_rm_addr = hmx_dec_K_rm_addr.copy()
        else:
            for _s in range(hmx_dec_ring):
                hmx_dec_V_rm_addr[_s] = Int(vtcm.alloc(HMX_DEC_KV_BYTES))
        for _s in range(SP_STAGES):
            hmx_dec_S_addr[_s] = Int(vtcm.alloc(HMX_DEC_S_BYTES))
        for _s in range(SP_STAGES):
            hmx_dec_P_addr[_s] = Int(vtcm.alloc(HMX_DEC_S_BYTES))
        comptime if kv_is_int8:
            for _s in range(hmx_dec_ring):
                hmx_dec_K_rm_i8_addr[_s] = Int(vtcm.alloc(HMX_DEC_KV_BYTES_I8))
            for _s in range(hmx_dec_ring):
                hmx_dec_Ksc_addr[_s] = Int(vtcm.alloc(HMX_DEC_SCALE_SLOT_BYTES))
            comptime if KV_SHARED:
                hmx_dec_V_rm_i8_addr = hmx_dec_K_rm_i8_addr.copy()
                hmx_dec_Vsc_addr = hmx_dec_Ksc_addr.copy()
            else:
                for _s in range(hmx_dec_ring):
                    hmx_dec_V_rm_i8_addr[_s] = Int(
                        vtcm.alloc(HMX_DEC_KV_BYTES_I8)
                    )
                for _s in range(hmx_dec_ring):
                    hmx_dec_Vsc_addr[_s] = Int(
                        vtcm.alloc(HMX_DEC_SCALE_SLOT_BYTES)
                    )
        comptime if HMX_DEC_VERIFY_NQ > 1:
            comptime for _qi in range(1, HMX_DEC_VERIFY_NQ):
                for _s in range(SP_STAGES):
                    hmx_dec_S_addr_flat[_qi * SP_STAGES + _s] = Int(
                        vtcm.alloc(HMX_DEC_S_BYTES)
                    )
            comptime for _qi in range(1, HMX_DEC_VERIFY_NQ):
                for _s in range(SP_STAGES):
                    hmx_dec_P_addr_flat[_qi * SP_STAGES + _s] = Int(
                        vtcm.alloc(HMX_DEC_S_BYTES)
                    )
    # Resident latent rows, row `r` of the request at `r * D`; the request and
    # the row count it holds are the load thread's own scalars.
    comptime RESIDENT_ROWS = sparse_resident_bytes // (D * DT_BYTES)
    var resident_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if sparse_resident_bytes > 0:
        resident_raw = vtcm.alloc(RESIDENT_ROWS * D * DT_BYTES)
    # PER-HEAD / PER-CHANNEL int8 FROZEN deq table (this layer), resident.
    # Reuses the `kv_scales` operand as the source (no new graph input); DMA'd
    # to VTCM once below.  Per-head: `2*Hkv` fp16 (scalar per head).
    # Per-channel:
    # `2*Hkv*head_dim` fp16 (D-vector per head).  +128 B tail pad for DMA slack.
    # Dummy alloc unless per-head / per-channel.
    comptime _PHS_N = (2 * Hkv * head_dim) if kv_is_perchan_int8 else (2 * Hkv)
    var PHS_v = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if kv_is_perhead_int8 or kv_is_perchan_int8:
        PHS_v = vtcm.alloc(_PHS_N * 2 + 128)
    var phs_vtcm = PHS_v.unsafe_bitcast[Float16]()

    # Slot-0 aliases for the single-Q tail (`_make_q1_ctx`).
    var Q_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Q_rm_arr[0]
    )
    var Q_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Q_cr_arr[0]
    )
    var PV_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=PV_cr_arr[0]
    )
    var O_acc_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=O_acc_cr_arr[0]
    )
    var O_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=O_rm_arr[0]
    )
    var S_addr = Array[Int, SP_STAGES](fill=Int(0))
    var P_addr = Array[Int, SP_STAGES](fill=Int(0))
    for _s in range(SP_STAGES):
        S_addr[_s] = S_addr_flat[_s]
        P_addr[_s] = P_addr_flat[_s]
    var rs = Pointer[State, MutUnsafeAnyOrigin](unsafe_from_address=rs_arr[0])
    var corr = Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
        unsafe_from_address=corr_arr[0]
    )
    var q_offs = qoffs_raw.unsafe_bitcast[UInt32]()
    var c_lens = clens_raw.unsafe_bitcast[UInt32]()
    var lut_vtcm = lut_raw.unsafe_bitcast[UInt32]()
    var scale_lut_vtcm = lut_vtcm
    comptime if scales_lut:
        scale_lut_vtcm = lut_raw.unsafe_offset(_NUM_LUT_BYTES).unsafe_bitcast[
            UInt32
        ]()

    # DMA q_offsets, cache_lengths, kv_lookup_table into VTCM once per NSP.
    if is_dma:
        var hq = DMAOps.submit_2d_unsafe(
            thread_id,
            q_offsets.unsafe_bitcast[UInt8](),
            qoffs_raw,
            UInt32(1),
            UInt32((batch_size + 1) * 4),
            UInt32((batch_size + 1) * 4),
            UInt32((batch_size + 1) * 4),
            True,
            0,
        )
        # Sparse: the length and lookup-table transfers are in flight with the
        # offsets and the row lists, so the lists cost no extra round trip.
        comptime if selected_block_count == 0:
            _ = qshim_udma_wait(hq)
        var hcl = DMAOps.submit_2d_unsafe(
            thread_id,
            cache_lengths.unsafe_bitcast[UInt8](),
            clens_raw,
            UInt32(1),
            UInt32(batch_size * 4),
            UInt32(batch_size * 4),
            UInt32(batch_size * 4),
            True,
            0,
        )
        comptime if selected_block_count == 0:
            _ = qshim_udma_wait(hcl)
        # kv_lookup_table is row-major [B, max_pages_per_seq] uint32. DMA `B`
        # rows of `max_pages_per_seq * 4` bytes each. Dst stride matches src
        # stride so indexing in VTCM is `b * max_pages_per_seq + page_idx`.
        # The region form splits the copy when the row width overflows a
        # native 2-D descriptor's 16-bit width field.
        var hlut = UInt32(0)
        comptime if not selected_tokens_physical:
            hlut = DMAOps.submit_2d_region(
                thread_id,
                kv_lookup_table.unsafe_bitcast[UInt8](),
                lut_raw,
                UInt32(batch_size),
                UInt32(max_pages_per_seq * 4),
                UInt32(max_pages_per_seq * 4),
                UInt32(max_pages_per_seq * 4),
                True,
                False,
                0,
            )
        comptime if selected_block_count > 0:
            _ = qshim_udma_wait(hq)
            # Before the fetch writes one record per (KV head, row).
            if Int(q_offs.unsafe_offset(batch_size)[]) > SPARSE_MAX_QUERY_ROWS:
                _launch_fatal[
                    "sparse decode: query rows beyond SPARSE_MAX_QUERY_ROWS\n"
                ]()
                return
            var hlist = _sparse_submit_row_lists[selected_block_count](
                thread_id,
                selected_blocks,
                sparse_raw.unsafe_bitcast[UInt32](),
                0,
                Hkv * Int(q_offs.unsafe_offset(batch_size)[]),
            )
            _ = qshim_udma_wait(hcl)
            _ = qshim_udma_wait(hlut)
            _ = qshim_udma_wait(hlist)
        else:
            comptime if not selected_tokens_physical:
                _ = qshim_udma_wait(hlut)
        comptime if scales_lut:
            var hslut = DMAOps.submit_2d_region(
                thread_id,
                selected_blocks.unsafe_bitcast[UInt8](),
                scale_lut_vtcm.unsafe_bitcast[UInt8](),
                UInt32(batch_size),
                UInt32(max_pages_per_seq * 4),
                UInt32(max_pages_per_seq * 4),
                UInt32(max_pages_per_seq * 4),
                True,
                False,
                0,
            )
            _ = qshim_udma_wait(hslut)
        # PER-HEAD / PER-CHANNEL int8: DMA this layer's FROZEN deq table
        # resident to VTCM (reads the reused `kv_scales` operand; `_PHS_N` =
        # 2*Hkv scalars for per-head, 2*Hkv*head_dim for per-channel). Read
        # below per work-unit.
        comptime if kv_is_perhead_int8 or kv_is_perchan_int8:
            var hphs = DMAOps.submit_linear(
                thread_id,
                kv_scales.unsafe_offset(Int(layer_idx) * _PHS_N).unsafe_bitcast[
                    UInt8
                ](),
                UInt32(_PHS_N * 2),
                PHS_v,
                True,
                0,
            )
            _ = qshim_udma_wait(hphs)
    _fa_bar_sb(thread_id)

    # 1-producer (T4) / 4-consumer (T0-T3) pipe for the K/V RM ring.
    # Every HVX thread calls both `wait()` and `done()` independently;
    # the pipe knows num_consumers=FA_NUM_HVX and only recycles a slot after all
    # 4 acks. Used by the body's DMA -> croutonise load loop for every chunk.
    var kv_rm_pipe = QaicPipelineSync[
        KV_PREFETCH_STAGES, num_consumers=FA_NUM_HVX
    ].create[name="fa_ragged_paged_kv_rm_pipe"]()
    var kv_rm_producer = kv_rm_pipe.producer()
    var kv_rm_consumer = kv_rm_pipe.consumer()
    # Per-team named barriers, each FA_NUM_HVX-way. Two syncpoints rather than
    # one because the HVX threads form two DISJOINT teams (convert / softmax)
    # that must never join the same counting barrier -- a single 8-way
    # `qaic_sync` is exactly the symmetric-8 rendezvous that deadlocks. T4
    # (HMX/DMA) participates in neither. On aic100 `sfm_sync` is created but
    # never waited on (Team B is comptime-empty).
    var cvt_sync = create_syncpoint[name="fa_ragged_paged_cvt_sync"]()
    var sfm_sync = create_syncpoint[name="fa_ragged_paged_sfm_sync"]()
    # Per-chunk CR ring WAR gate (depth chunk_count, default 2). 4-producer
    # (HVX T0-T3) / 1-consumer (T4). The 4 HVX threads reserve a chunk's CR
    # slot before its first croutonise and ack it after its last; T4 frees the
    # slot after the chunk's last MMA-PV read.
    var chunk_ready_pipe = QaicPipelineSync[
        chunk_count, num_producers=FA_NUM_HVX
    ].create[name="fa_ragged_paged_chunk_ready_pipe"]()
    var chunk_ready_producer = chunk_ready_pipe.producer()
    var chunk_ready_consumer = chunk_ready_pipe.consumer()
    # Separate convert->QK ordering pipe: gates each tile's QK on that tile's
    # OWN convert. The `chunk_ready` pipe above is the CR-slot WAR gate whose
    # release lags by a chunk, so it must not also gate the convert->QK read
    # (that would read a stale CR slot).
    var convert_ready_pipe = QaicPipelineSync[
        chunk_count, num_producers=FA_NUM_HVX
    ].create[name="fa_ragged_paged_convert_ready_pipe"]()
    var convert_ready_producer = convert_ready_pipe.producer()
    var convert_ready_consumer = convert_ready_pipe.consumer()
    # 1-producer (T4) / 4-consumer (T0-T3) pipe for the HMX-QK ->
    # HVX-softmax handoff on the S ring (depth SP_STAGES). T4
    # signals QK done after dispatching HMX-QK; each HVX thread waits for
    # that signal before reading S_addr in softmax.
    var qk_done_pipe = QaicPipelineSync[
        SP_STAGES, num_consumers=FA_NUM_SFM_HVX
    ].create[name="fa_ragged_paged_qk_done_pipe"]()
    var qk_done_producer = qk_done_pipe.producer()
    var qk_done_consumer = qk_done_pipe.consumer()
    # 4-producer (HVX T0-T3) / 1-consumer (T4) pipe for the HVX-softmax ->
    # HMX-PV handoff on the P ring (depth SP_STAGES). Mirror
    # image of the qk_done pipe above. Each HVX thread signals softmax(K)
    # done (P_addr[K % SP_STAGES] written); T4 waits for all 4 acks before
    # dispatching HMX-PV(K) in the next iteration, which reads that P slot.
    var sp_done_pipe = QaicPipelineSync[
        SP_STAGES, num_producers=FA_NUM_SFM_HVX, num_consumers=1
    ].create[name="fa_ragged_paged_sp_done_pipe"]()
    var sp_done_producer = sp_done_pipe.producer()
    var sp_done_consumer = sp_done_pipe.consumer()
    # 1-producer (T4) / 4-consumer (T0-T3) pipe for the HMX-PV -> HVX
    # epilogue handoff on the PV_cr ring (depth PV_STAGES). T4 signals each
    # PV write done; each HVX thread waits before reading a PV_cr slot in the
    # deferred epilogue read. The tile path carries this transitively via
    # kv_rm, but the bulk path (num_chunks==1) has no per-iter kv_rm firing
    # and needs this explicit gate.
    var pv_done_pipe = QaicPipelineSync[
        PV_STAGES, num_consumers=FA_NUM_SFM_HVX
    ].create[name="fa_ragged_paged_pv_done_pipe"]()
    var pv_done_producer = pv_done_pipe.producer()
    var pv_done_consumer = pv_done_pipe.consumer()
    # Epilogue last-PV ordering pipe: 1-producer (T4) / 4-consumer (T0-T3),
    # depth 1. T4 signals after the post-loop HMX-PV(last_kvi) write of
    # PV_cr[(N-1) % PV_STAGES]; each HVX thread waits before `_finalize_hvx`
    # reads that slot. The fused finalize's own `pv_done` waits only require
    # produced >= N-1, so they do NOT gate T4's N-th produce; this pipe's
    # `consumer.wait()` blocks until produced == N (its `syncht` in T4's
    # `_mma_pv` drains the HMX store; the release/acquire on `produced`
    # publishes it), the same ordering the main-loop deferred epilogue reads
    # already use per non-last tile.
    var pv_last_pipe = QaicPipelineSync[1, num_consumers=FA_NUM_SFM_HVX].create[
        name="fa_ragged_paged_pv_last_pipe"
    ]()
    var pv_last_producer = pv_last_pipe.producer()
    var pv_last_consumer = pv_last_pipe.consumer()
    # 1-producer (T4) / 4-consumer (T0-T3) pipe for the Q DMA -> HVX
    # convert handoff. T4 signals Q DMA done after `qshim_udma_wait`; each
    # HVX thread waits before the crouton convert reads Q_rm. Depth 1 gives
    # per-work-item back-pressure on the single Q_rm buffer -- T4's
    # producer.wait() blocks its next-work-item Q DMA until HVX has fired all
    # 4 consumer.done() acks for the previous work-item's convert read.
    var q_dma_done_pipe = QaicPipelineSync[1, num_consumers=FA_NUM_HVX].create[
        name="fa_ragged_paged_q_dma_done_pipe"
    ]()
    var q_dma_done_producer = q_dma_done_pipe.producer()
    var q_dma_done_consumer = q_dma_done_pipe.consumer()
    # 4-producer (HVX T0-T3) / 1-consumer (T4) pipe for the Q crouton
    # convert -> HMX-QK handoff. Each HVX thread signals its share of the
    # Q_cr write done; T4 waits once (hoisted before the main kvi loop)
    # before the first HMX-QK reads Q_cr. Depth 1 gives per-work-item
    # back-pressure on the single Q_cr buffer -- HVX blocks on the next
    # work-item until T4 has fired consumer.done() for the previous.
    var q_cr_ready_pipe = QaicPipelineSync[1, num_producers=FA_NUM_HVX].create[
        name="fa_ragged_paged_q_cr_ready_pipe"
    ]()
    var q_cr_ready_producer = q_cr_ready_pipe.producer()
    var q_cr_ready_consumer = q_cr_ready_pipe.consumer()
    # 4-producer (HVX T0-T3) / 1-consumer (T4) pipe for the epilogue
    # normalize -> DMA-out handoff. Each HVX thread signals its share of
    # the O_rm write done; T4 waits before the DMA-out submit and acks
    # after `qshim_udma_wait`. Depth 1 gives per-work-item back-pressure
    # on the single O_rm buffer -- HVX blocks on the next work-item
    # until T4 has fired consumer.done() for the previous work-item's
    # DMA-out completion.
    var o_rm_ready_pipe = QaicPipelineSync[1, num_producers=FA_NUM_HVX].create[
        name="fa_ragged_paged_o_rm_ready_pipe"
    ]()
    var o_rm_ready_producer = o_rm_ready_pipe.producer()
    var o_rm_ready_consumer = o_rm_ready_pipe.consumer()
    # 1-producer (T4) / 4-consumer (Team A) pipe for the end-of-work-item
    # signal. T4 signals after `qshim_udma_wait` on the output DMA; each Team-A
    # thread waits at the end of `_convert_to_rm` so it cannot reuse Q/O scratch
    # while T4 is still reading O_rm. Team B is gated separately by
    # `o_acc_ready`; no pipe endpoint spans both teams.
    var work_item_done_pipe = QaicPipelineSync[
        1, num_consumers=FA_NUM_HVX
    ].create[name="fa_ragged_paged_work_item_done_pipe"]()
    var work_item_done_producer = work_item_done_pipe.producer()
    var work_item_done_consumer = work_item_done_pipe.consumer()
    # Team B -> Team A `O_acc_cr` handoff, depth 1. The two HVX teams hold
    # DISJOINT syncpoints by construction, so the one buffer they share (Team B
    # finalizes it, Team A converts it to row-major) is fenced by a pipe rather
    # than a barrier. Both endpoints are FA_NUM_HVX-way: Team B's 4 `done()`s
    # publish the finalized O_acc, Team A's 4 `done()`s after its last read
    # WAR-gate Team B's next-work-item zero-fill. Two separate arities would be
    # wrong -- each side is one full team.
    var o_acc_ready_pipe = QaicPipelineSync[
        1, num_producers=FA_NUM_SFM_HVX, num_consumers=FA_NUM_HVX
    ].create[name="fa_ragged_paged_o_acc_ready_pipe"]()
    var o_acc_ready_producer = o_acc_ready_pipe.producer()
    var o_acc_ready_consumer = o_acc_ready_pipe.consumer()

    # ---- EXPERIMENTAL decode kernel version: heads-as-rows M-tile + key-range
    # split. ---- Sits ahead of the work scan because that scan hands the `H`
    # decode work items to `H` cores and returns the rest, whereas this kernel
    # version needs every core (each owns a KV slice) and one work item per
    # (batch, kv_head).
    comptime if engage_hmx_dec:
        var hmx_dec_all_decode = True
        for b in range(batch_size):
            comptime if token_pack:
                pass
            elif draft_len > 1:
                if (
                    Int(q_offs.unsafe_offset(b + 1)[])
                    - Int(q_offs.unsafe_offset(b)[])
                    > draft_len
                ):
                    hmx_dec_all_decode = False
            elif selected_block_count == 0 and selected_token_count == 0:
                if (
                    Int(q_offs.unsafe_offset(b + 1)[])
                    - Int(q_offs.unsafe_offset(b)[])
                    != 1
                ):
                    hmx_dec_all_decode = False
        # Every core reads the same `q_offs`, so all cores take the same
        # branch and the barrier counts below stay matched. This instantiation
        # has no generic rings, so a non-decode launch is unsupported here.
        comptime if selected_block_count > 0:
            if not hmx_dec_all_decode:
                _launch_fatal[
                    "sparse decode: a request has more query rows than"
                    " draft_len\n"
                ]()
                return
        if not hmx_dec_all_decode:
            return
        if hmx_dec_all_decode:
            # The kernel version's own K/V DMA-complete pipe, at its own depth.
            var hmx_dec_kv_rm_pipe = QaicPipelineSync[
                hmx_dec_prefetch, num_consumers=FA_NUM_HVX
            ].create[name="fa_ragged_paged_m8_kv_rm_pipe"]()
            var hmx_dec_kv_rm_producer = hmx_dec_kv_rm_pipe.producer()
            var hmx_dec_kv_rm_consumer = hmx_dec_kv_rm_pipe.consumer()
            comptime if instrumented:
                if thread_id == 0:
                    hmx_dec_prof.unsafe_offset(1)[] = read_cycle_counter()
            if is_hmx:
                _ = hmx_matmul_bias_init_16b()
            _fa_bar_sb(thread_id)
            comptime if instrumented:
                if thread_id == 0:
                    hmx_dec_prof.unsafe_offset(2)[] = read_cycle_counter()
            var hmx_dec_q_flat = hmx_flat_dims_yd(BM, D)
            var hmx_dec_qk_dims = HMXMatmulDims(BM, hmx_dec_bn, D)
            var hmx_dec_pv_dims = HMXMatmulDims(BM, D, hmx_dec_bn)
            comptime hmx_dec_layer_stride = page_size * Hkv * D
            var hmx_dec_dim1_stride = num_layers * hmx_dec_layer_stride
            var hmx_dec_block_stride = kv_pair_dim * hmx_dec_dim1_stride
            # MXINT8 scale buffer: the cache's rank-6 layout with `D -> _SB`.
            comptime hmx_dec_scale_layer_stride = page_size * Hkv * _SB
            var hmx_dec_scale_dim1_stride = (
                num_layers * hmx_dec_scale_layer_stride
            )
            var hmx_dec_scale_block_stride = (
                kv_pair_dim * hmx_dec_scale_dim1_stride
            )
            comptime assert HMX_DEC_KEY_GROUPS.is_power_of_two()
            comptime HMX_DEC_ROUNDS = Int(log2_floor(HMX_DEC_KEY_GROUPS))
            comptime HMX_DEC_D_VEC = D // 64
            comptime HMX_DEC_OUT_VEC = out_dim // 64
            comptime HMX_DEC_NHVX = FA_NUM_HVX
            var xch_f32 = hmx_dec_xch_raw.unsafe_bitcast[Float32]()
            var mc_offsets = hmx_dec_mc_off_raw.unsafe_bitcast[
                Pointer[UInt32, MutUnsafeAnyOrigin]
            ]()
            var dstoff_p = hmx_dec_dstoff_raw.unsafe_bitcast[UInt32]()
            # One offset scalar for the whole launch: every tree edge
            # broadcasts the sender's OWN block into the receiver's PEER
            # block, and both sit at the same offsets on every core.
            if is_dma:
                for c in range(num_cores):
                    mc_offsets.unsafe_offset(c)[] = Pointer[
                        UInt32, MutUnsafeAnyOrigin
                    ].unsafe_dangling()
                dstoff_p[] = UInt32(
                    Int(hmx_dec_xch_raw) + HMX_DEC_HALF_BYTES - vtcm_origin
                )
            var tidx = Int(team_tid)
            # Key-group index (low `HMX_DEC_ROUNDS` bits of the core id) and
            # head group (the rest); the tree's bit walk runs over
            # `hmx_dec_key_group`, so a send target `core_id | bit` stays inside
            # the head group.
            var hmx_dec_key_group = core_id
            var hmx_dec_head_group = 0
            var hmx_dec_slot = 0
            comptime if HMX_DEC_HEAD_GROUPS > 1:
                hmx_dec_key_group = core_id & (HMX_DEC_KEY_GROUPS - 1)
                hmx_dec_head_group = core_id >> HMX_DEC_ROUNDS
            elif HMX_DEC_SLOTS > 1:
                hmx_dec_key_group = core_id & (HMX_DEC_KEY_GROUPS - 1)
                hmx_dec_slot = core_id >> HMX_DEC_ROUNDS

            # One work item per sequence on decode; on verify one per pass of
            # `HMX_DEC_VERIFY_ROWS` packed rows of a sequence.
            var hmx_dec_items = batch_size
            comptime if draft_len > 1 and not token_pack:
                hmx_dec_items = 0
                for bb in range(batch_size):
                    hmx_dec_items += ceildiv(
                        (
                            Int(q_offs.unsafe_offset(bb + 1)[])
                            - Int(q_offs.unsafe_offset(bb)[])
                        )
                        * HMX_DEC_ROWS,
                        HMX_DEC_VERIFY_ROWS,
                    )
            # Decode: one unit per (token, KV head), `HMX_DEC_SLOTS` at a time.
            # Every core runs the same number of waves; a slot with no unit
            # left in the last wave walks an empty range and skips the store.
            # A sparse launch, or one that sets a unit size, walks one unit per
            # (token, KV head); plain dense decode keeps one item per request
            # over all its KV heads, as before.
            comptime unit_walk = draft_len == 1 and (
                selected_block_count > 0
                or selected_token_count > 0
                or hmx_dec_unit_cores > 0
            )
            var hmx_dec_total_rows = 0
            # Rows the unit walk takes: all of them, or only the listed ones.
            var unit_rows = 0
            comptime if unit_walk:
                hmx_dec_total_rows = Int(q_offs.unsafe_offset(batch_size)[])
                unit_rows = hmx_dec_total_rows
                comptime if not token_walk_dense:
                    unit_rows = 0
                    for bb in range(batch_size):
                        var q_len_bb = Int(
                            q_offs.unsafe_offset(bb + 1)[]
                        ) - Int(q_offs.unsafe_offset(bb)[])
                        unit_rows += (
                            q_len_bb
                            - _token_pack_split[_is_cache_length_accurate](
                                q_len_bb,
                                Int(c_lens.unsafe_offset(bb)[]),
                                selected_token_count,
                                1,
                            )[0]
                        )
                hmx_dec_items = ceildiv(unit_rows * Hkv, HMX_DEC_SLOTS)
            # Token pack: the pass size is the smallest that still gives every
            # slot a pass, so a short prompt spreads over the cores.
            var tp_tokens = TOKEN_PACK_MAX
            var tp_items = 0
            comptime if token_pack:
                hmx_dec_total_rows = Int(q_offs.unsafe_offset(batch_size)[])
                var dense_rows = 0
                for bb in range(batch_size):
                    var q_len_bb = Int(q_offs.unsafe_offset(bb + 1)[]) - Int(
                        q_offs.unsafe_offset(bb)[]
                    )
                    dense_rows += _token_pack_split[_is_cache_length_accurate](
                        q_len_bb,
                        Int(c_lens.unsafe_offset(bb)[]),
                        selected_token_count,
                        1,
                    )[0]
                tp_tokens = TOKEN_PACK_MIN
                while (
                    tp_tokens < TOKEN_PACK_MAX
                    and tp_tokens * HMX_DEC_SLOTS < dense_rows
                ):
                    tp_tokens *= 2
                for bb in range(batch_size):
                    var q_len_bb = Int(q_offs.unsafe_offset(bb + 1)[]) - Int(
                        q_offs.unsafe_offset(bb)[]
                    )
                    var split = _token_pack_split[_is_cache_length_accurate](
                        q_len_bb,
                        Int(c_lens.unsafe_offset(bb)[]),
                        selected_token_count,
                        tp_tokens,
                    )
                    tp_items += split[1]
                    comptime if token_walk_listed:
                        tp_items += q_len_bb - split[0]
                hmx_dec_items = ceildiv(tp_items, HMX_DEC_SLOTS)
            # Load thread: the request whose rows sit in the resident prefix,
            # and how many of them.
            var resident_b = -1
            var resident_n = 0
            for hmx_dec_item in range(hmx_dec_items):
                var b = hmx_dec_item
                var hmx_dec_pass = 0
                var kv_first = 0
                var kv_end = Hkv
                var unit_live = True
                var hmx_dec_t = 0
                # Token pack: this item's first token and token count. A
                # request's passes come first, then its listed rows.
                var tp_t = 0
                var tp_n = 1
                comptime if token_pack:
                    var item = hmx_dec_item * HMX_DEC_SLOTS + hmx_dec_slot
                    unit_live = item < tp_items
                    if not unit_live:
                        item = 0
                    b = 0
                    while True:
                        var q_len_bb = Int(q_offs.unsafe_offset(b + 1)[]) - Int(
                            q_offs.unsafe_offset(b)[]
                        )
                        var split = _token_pack_split[
                            _is_cache_length_accurate
                        ](
                            q_len_bb,
                            Int(c_lens.unsafe_offset(b)[]),
                            selected_token_count,
                            tp_tokens,
                        )
                        if item < split[1]:
                            var p0 = split[2]
                            var lo = (p0 // tp_tokens + item) * tp_tokens
                            var hi = min(lo + tp_tokens, p0 + split[0])
                            lo = max(lo, p0)
                            tp_t = lo - p0
                            tp_n = hi - lo
                            break
                        item -= split[1]
                        comptime if token_walk_listed:
                            if (
                                item < q_len_bb - split[0]
                                or b == batch_size - 1
                            ):
                                tp_t = split[0] + item
                                break
                            item -= q_len_bb - split[0]
                        else:
                            if b == batch_size - 1:
                                break
                        b += 1
                    if not unit_live:
                        tp_t = 0
                        tp_n = 1
                comptime if unit_walk:
                    var unit = hmx_dec_item * HMX_DEC_SLOTS + hmx_dec_slot
                    unit_live = unit < unit_rows * Hkv
                    if not unit_live:
                        unit = 0
                    var row = unit // Hkv
                    kv_first = unit - row * Hkv
                    kv_end = kv_first + 1
                    b = 0
                    comptime if token_walk_dense:
                        while Int(q_offs.unsafe_offset(b + 1)[]) <= row:
                            b += 1
                        hmx_dec_t = row - Int(q_offs.unsafe_offset(b)[])
                    else:
                        # `row` counts listed rows; a request's listed rows
                        # follow its dense ones.
                        while True:
                            var q_len_bb = Int(
                                q_offs.unsafe_offset(b + 1)[]
                            ) - Int(q_offs.unsafe_offset(b)[])
                            var dense_bb = _token_pack_split[
                                _is_cache_length_accurate
                            ](
                                q_len_bb,
                                Int(c_lens.unsafe_offset(b)[]),
                                selected_token_count,
                                1,
                            )[
                                0
                            ]
                            if row < q_len_bb - dense_bb or b == batch_size - 1:
                                hmx_dec_t = dense_bb + row
                                break
                            row -= q_len_bb - dense_bb
                            b += 1
                comptime if draft_len > 1 and not token_pack:
                    b = 0
                    hmx_dec_pass = hmx_dec_item
                    while True:
                        var n_pass_b = ceildiv(
                            (
                                Int(q_offs.unsafe_offset(b + 1)[])
                                - Int(q_offs.unsafe_offset(b)[])
                            )
                            * HMX_DEC_ROWS,
                            HMX_DEC_VERIFY_ROWS,
                        )
                        if hmx_dec_pass < n_pass_b:
                            break
                        hmx_dec_pass -= n_pass_b
                        b += 1
                var q_seq_start = Int(q_offs.unsafe_offset(b)[])
                comptime if unit_walk:
                    q_seq_start += hmx_dec_t
                comptime if token_pack:
                    q_seq_start += tp_t
                var cache_len_b = Int(c_lens.unsafe_offset(b)[])
                var kv_len_b = cache_len_b
                var current_t = cache_len_b
                # This work item's Q rows and the packed index of its first.
                var hmx_dec_rows = HMX_DEC_ROWS
                var hmx_dec_row_lo = 0
                comptime if token_pack:
                    # The key walk and its length come from the item's last
                    # row's list below.
                    hmx_dec_rows = tp_n * HMX_DEC_ROWS
                elif draft_len > 1:
                    # Draft token `s` sits at `t0 + s` and sees keys
                    # `[0, t0 + s]`, applied per row in the score tile; the
                    # pass reads keys through its last token.
                    var q_len_b = (
                        Int(q_offs.unsafe_offset(b + 1)[]) - q_seq_start
                    )
                    var t0 = cache_len_b
                    comptime if _is_cache_length_accurate:
                        t0 = cache_len_b - q_len_b
                    hmx_dec_row_lo = hmx_dec_pass * HMX_DEC_VERIFY_ROWS
                    hmx_dec_rows = q_len_b * HMX_DEC_ROWS - hmx_dec_row_lo
                    if hmx_dec_rows > HMX_DEC_VERIFY_ROWS:
                        hmx_dec_rows = HMX_DEC_VERIFY_ROWS
                    kv_len_b = (
                        t0
                        + (hmx_dec_row_lo + hmx_dec_rows - 1) // HMX_DEC_ROWS
                        + 1
                    )
                    # Scaled position of the first row (`rows_per_pos`).
                    current_t = t0 * HMX_DEC_ROWS + hmx_dec_row_lo
                else:
                    # Token `t` of the request sits at `cache_len + t` and sees
                    # the keys up to it.
                    comptime if not _is_cache_length_accurate:
                        kv_len_b += 1
                    comptime if _is_cache_length_accurate:
                        current_t -= 1
                    comptime if unit_walk:
                        comptime if _is_cache_length_accurate:
                            kv_len_b += hmx_dec_t - (
                                Int(q_offs.unsafe_offset(b + 1)[])
                                - Int(q_offs.unsafe_offset(b)[])
                                - 1
                            )
                            current_t = kv_len_b - 1
                        else:
                            kv_len_b += hmx_dec_t
                            current_t = kv_len_b - 1
                # Contiguous, balanced key-range split over the key group:
                # `n_tiles % HMX_DEC_KEY_GROUPS` cores take one extra tile; a
                # core past the end takes none and exports an empty partial.
                var n_tiles = ceildiv(kv_len_b, hmx_dec_bn)
                var tiles_base = n_tiles // HMX_DEC_KEY_GROUPS
                var tiles_rem = n_tiles % HMX_DEC_KEY_GROUPS
                var tile_lo = hmx_dec_key_group * tiles_base + (
                    hmx_dec_key_group if hmx_dec_key_group
                    < tiles_rem else tiles_rem
                )
                var tile_n = tiles_base + (
                    1 if hmx_dec_key_group < tiles_rem else 0
                )
                var sparse_b = Pointer[
                    UInt32, MutUnsafeAnyOrigin
                ].unsafe_dangling()
                var meta_pages = max_pages_per_seq
                comptime if selected_tokens_physical:
                    meta_pages = 0
                var paged_meta = PagedTileMeta(
                    lut_vtcm,
                    meta_pages,
                    page_size,
                    hmx_dec_block_stride,
                    kv_row_stride_elems,
                    b,
                )
                var hmx_dec_scale_meta = PagedTileMeta()
                comptime if kv_is_int8:
                    hmx_dec_scale_meta = PagedTileMeta(
                        scale_lut_vtcm,
                        max_pages_per_seq,
                        page_size,
                        hmx_dec_scale_block_stride,
                        Hkv * _SB,
                        b,
                    )
                var kv_resident_on = False
                for kv_h in range(kv_first, kv_end):
                    # Sparse: this KV head's own list is the walk, so its live
                    # slots are what the key group splits (the slots, not the
                    # key range, are the tiles).
                    comptime if selected_block_count > 0:
                        comptime assert (
                            128 % hmx_dec_bn == 0
                        ), "a sparse block must be a whole number of tiles"
                        sparse_b = sparse_raw.unsafe_bitcast[
                            UInt32
                        ]().unsafe_offset(
                            (kv_h * hmx_dec_total_rows + q_seq_start)
                            * SPARSE_STRIDE
                        )
                        if not _sparse_ids_in_sequence[selected_block_count](
                            sparse_b,
                            ceildiv(
                                cache_len_b
                                + (
                                    0 if _is_cache_length_accurate else Int(
                                        q_offs.unsafe_offset(b + 1)[]
                                    )
                                    - Int(q_offs.unsafe_offset(b)[])
                                ),
                                128,
                            ),
                        ):
                            _launch_fatal[
                                "sparse decode: a selected block id is past"
                                " the sequence (HMX)\n"
                            ]()
                            return
                        n_tiles = _sparse_live_block_count[
                            selected_block_count
                        ](sparse_b, ceildiv(kv_len_b, 128)) * (
                            128 // hmx_dec_bn
                        )
                        tiles_base = n_tiles // HMX_DEC_KEY_GROUPS
                        tiles_rem = n_tiles % HMX_DEC_KEY_GROUPS
                        tile_lo = hmx_dec_key_group * tiles_base + (
                            hmx_dec_key_group if hmx_dec_key_group
                            < tiles_rem else tiles_rem
                        )
                        tile_n = tiles_base + (
                            1 if hmx_dec_key_group < tiles_rem else 0
                        )
                    # Token-sparse: the walk is this row's list in the
                    # indexer's order, up to its first -1; its slots are what
                    # the key group splits, and the walk sees all of them, so
                    # the mask bounds are the slot count (the convert zeroes
                    # the last tile's padded rows). Every core of the group
                    # reads the same list.
                    comptime if selected_token_count > 0:
                        var token_rows = token_rows_raw.unsafe_bitcast[Int32]()
                        var token_count = token_count_raw.unsafe_bitcast[
                            UInt32
                        ]()
                        if is_dma:
                            var n_keys = 0
                            if unit_live:
                                _ = qshim_udma_wait(
                                    DMAOps.submit_linear(
                                        thread_id,
                                        selected_tokens.unsafe_offset(
                                            (
                                                kv_h * hmx_dec_total_rows
                                                + q_seq_start
                                                + tp_n
                                                - 1
                                            )
                                            * selected_token_count
                                        ).unsafe_bitcast[UInt8](),
                                        UInt32(selected_token_count * 4),
                                        token_rows_raw,
                                        True,
                                        0,
                                    )
                                )
                                comptime if selected_tokens_split > 0:
                                    n_keys = two_cache_rows[
                                        selected_tokens_split,
                                        selected_token_count,
                                    ](token_rows)
                                    # The key gather's base for this KV head.
                                    var kv_base = kv_pool.unsafe_offset(
                                        Int(layer_idx) * hmx_dec_layer_stride
                                        + kv_h * D
                                    )
                                    token_rows.unsafe_offset(-1)[] = Int32(
                                        Int(k_rope_cache) - Int(kv_base)
                                    )
                                else:
                                    n_keys = leading_valid_rows(
                                        token_rows, selected_token_count
                                    )
                            token_count[] = UInt32(n_keys)
                            # The unit sees rows `[0, kv_len_b)` of its
                            # request; copy the ones not yet resident.
                            comptime if sparse_resident_bytes > 0:
                                var on = unit_live and kv_len_b <= RESIDENT_ROWS
                                if on:
                                    if b != resident_b:
                                        resident_b = b
                                        resident_n = 0
                                    var src = kv_pool.unsafe_offset(
                                        Int(layer_idx) * hmx_dec_layer_stride
                                    ).unsafe_bitcast[UInt8]()
                                    var r = resident_n
                                    var h: UInt32 = 0
                                    while r < kv_len_b:
                                        var page = r // page_size
                                        var in_page = r - page * page_size
                                        var n = min(
                                            page_size - in_page, kv_len_b - r
                                        )
                                        var blk = Int(
                                            lut_vtcm.unsafe_offset(
                                                b * max_pages_per_seq + page
                                            )[]
                                        )
                                        h = DMAOps.submit_2d_region(
                                            thread_id,
                                            src.unsafe_offset(
                                                (
                                                    blk * hmx_dec_block_stride
                                                    + in_page
                                                    * kv_row_stride_elems
                                                )
                                                * DT_BYTES
                                            ),
                                            resident_raw.unsafe_offset(
                                                r * D * DT_BYTES
                                            ),
                                            UInt32(n),
                                            UInt32(D * DT_BYTES),
                                            UInt32(D * DT_BYTES),
                                            UInt32(
                                                kv_row_stride_elems * DT_BYTES
                                            ),
                                            r + n == kv_len_b,
                                            r > resident_n,
                                            0,
                                        )
                                        r += n
                                    if kv_len_b > resident_n:
                                        _ = qshim_udma_wait(h)
                                        resident_n = kv_len_b
                                token_count.unsafe_offset(1)[] = UInt32(
                                    1 if on else 0
                                )
                        _fa_bar_sb(thread_id)
                        comptime if sparse_resident_bytes > 0:
                            kv_resident_on = token_count.unsafe_offset(1)[] != 0
                        kv_len_b = Int(token_count[])
                        if unit_live and kv_len_b == 0:
                            _launch_fatal[
                                "token-sparse attention: a query row selects"
                                " no key it can see\n"
                            ]()
                            return
                        # Token pack: the pass's first row sits `tp_n - 1`
                        # positions before the key count's last; scaled by
                        # `rows_per_pos`, every head row of a token shares it.
                        comptime if token_pack:
                            current_t = (kv_len_b - tp_n) * HMX_DEC_ROWS
                        else:
                            current_t = kv_len_b - 1
                        paged_meta.sparse_rows = (
                            token_rows.as_imm().unsafe_origin_cast[
                                ImmUnsafeUntrackedOrigin
                            ]()
                        )
                        n_tiles = ceildiv(kv_len_b, hmx_dec_bn)
                        tiles_base = n_tiles // HMX_DEC_KEY_GROUPS
                        tiles_rem = n_tiles % HMX_DEC_KEY_GROUPS
                        tile_lo = hmx_dec_key_group * tiles_base + (
                            hmx_dec_key_group if hmx_dec_key_group
                            < tiles_rem else tiles_rem
                        )
                        tile_n = tiles_base + (
                            1 if hmx_dec_key_group < tiles_rem else 0
                        )
                    comptime if unit_walk or token_pack:
                        if not unit_live:
                            tile_n = 0
                    # This core's `HMX_DEC_ROWS` q heads for the token are
                    # consecutive `D`-strided rows of the HSD Q starting at
                    # block `hb`, so context `qi` (Q tile `t = qi`) loads
                    # rows `qi * BM` on with row stride `D` and no gather;
                    # the output rows land the same way on the root's
                    # store.
                    var hb = 0
                    comptime if HMX_DEC_HEAD_GROUPS > 1:
                        hb = hmx_dec_head_group
                    var q_head_ddr = q.unsafe_offset(
                        q_seq_start * q_row_stride_elems
                    ).unsafe_offset((kv_h * group_size + hb * BM) * D)
                    var out_head_ddr = output.unsafe_offset(
                        q_seq_start * o_row_stride_elems
                    ).unsafe_offset((kv_h * group_size + hb * BM) * out_dim)
                    # int8: `kv_blocks` is an fp16-typed view of the int8
                    # cache, so advance in bytes and re-type.
                    var k_layer_off = (
                        Int(layer_idx) * hmx_dec_layer_stride + kv_h * D
                    )
                    var v_layer_off = (
                        (kv_pair_dim - 1) * hmx_dec_dim1_stride
                        + Int(layer_idx) * hmx_dec_layer_stride
                        + kv_h * D
                    )
                    var k_layer_base = kv_pool.unsafe_offset(k_layer_off)
                    var v_layer_base = kv_pool.unsafe_offset(v_layer_off)
                    comptime if kv_is_int8:
                        k_layer_base = (
                            kv_pool.unsafe_bitcast[Int8]().unsafe_offset(
                                k_layer_off
                            )
                        ).unsafe_bitcast[Scalar[dtype]]()
                        v_layer_base = (
                            kv_pool.unsafe_bitcast[Int8]().unsafe_offset(
                                v_layer_off
                            )
                        ).unsafe_bitcast[Scalar[dtype]]()
                    var hmx_dec_scale_k = Pointer[
                        Float16, MutUnsafeAnyOrigin
                    ].unsafe_dangling()
                    var hmx_dec_scale_v = Pointer[
                        Float16, MutUnsafeAnyOrigin
                    ].unsafe_dangling()
                    comptime if kv_is_int8:
                        hmx_dec_scale_k = kv_scales.unsafe_offset(
                            Int(layer_idx) * hmx_dec_scale_layer_stride
                        ).unsafe_offset(kv_h * _SB)
                        hmx_dec_scale_v = (
                            kv_scales.unsafe_offset(
                                (kv_pair_dim - 1) * hmx_dec_scale_dim1_stride
                            )
                            .unsafe_offset(
                                Int(layer_idx) * hmx_dec_scale_layer_stride
                            )
                            .unsafe_offset(kv_h * _SB)
                        )
                    var hmx_dec_ctx = Array[
                        FAPerQContext[dtype], HMX_DEC_VERIFY_NQ
                    ](fill=FAPerQContext[dtype]())
                    comptime for qi in range(HMX_DEC_VERIFY_NQ):
                        var S_q = hmx_dec_S_addr.copy()
                        var P_q = hmx_dec_P_addr.copy()
                        comptime if qi > 0:
                            for _s in range(SP_STAGES):
                                S_q[_s] = hmx_dec_S_addr_flat[
                                    qi * SP_STAGES + _s
                                ]
                                P_q[_s] = hmx_dec_P_addr_flat[
                                    qi * SP_STAGES + _s
                                ]
                        var q_ctx_ddr = q_head_ddr
                        comptime if draft_len > 1:
                            # Packed row `f0` is head `f0 % HMX_DEC_ROWS` of
                            # token `f0 // HMX_DEC_ROWS`; a tile's rows are
                            # contiguous. The body adds `qi * BM` rows.
                            var f0 = hmx_dec_row_lo + qi * BM
                            q_ctx_ddr = q.unsafe_offset(
                                (q_seq_start + f0 // HMX_DEC_ROWS)
                                * q_row_stride_elems
                                + (
                                    kv_h * group_size
                                    + hb * BM
                                    + f0 % HMX_DEC_ROWS
                                    - qi * BM
                                )
                                * D
                            )
                        hmx_dec_ctx[qi] = FAPerQContext[dtype](
                            q_head_ddr=q_ctx_ddr,
                            out_head_ddr=out_head_ddr,
                            Q_rm=Q_rm_arr[qi],
                            Q_cr=Q_cr_arr[qi],
                            S_addr=S_q,
                            P_addr=P_q,
                            PV_cr=PV_cr_arr[qi],
                            O_acc_cr=O_acc_cr_arr[qi],
                            O_rm=O_rm_arr[qi],
                            rs=Pointer[State, MutUnsafeAnyOrigin](
                                unsafe_from_address=rs_arr[qi]
                            ),
                            corr=Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
                                unsafe_from_address=corr_arr[qi]
                            ),
                            t=qi,
                        )
                    comptime if instrumented:
                        if thread_id == 0 and b == 0 and kv_h == 0:
                            hmx_dec_prof.unsafe_offset(
                                3
                            )[] = read_cycle_counter()
                    _fa_per_tile_body_sb[
                        head_dim=D,
                        q_row_stride_elems=D,
                        kv_row_stride_elems=kv_row_stride_elems,
                        o_row_stride_elems=D,
                        chunk_cap_tiles=(
                            HMX_DEC_V_CR_TILES
                        ) if _HMX_DEC_CR_FILLS else HMX_DEC_CHUNK_CAP,
                        chunk_count=chunk_count,
                        local_window=0,
                        paged=True,
                        instrumented=instrumented,
                        lazy_rescale_threshold=lazy_rescale_threshold,
                        N_Q=HMX_DEC_VERIFY_NQ,
                        kv_is_int8=kv_is_int8,
                        mx_block=mx_block,
                        kv_scale_prefetch=kv_scale_prefetch,
                        int8_sc_hoist=int8_sc_hoist,
                        int8_aligned_loads=int8_aligned_loads,
                        int8_fused=int8_fused,
                        int8_own_pack=int8_own_pack,
                        int8_shared_builder=int8_shared_builder,
                        _BN=hmx_dec_bn,
                        kv_split_partial=True,
                        kv_ring=hmx_dec_ring,
                        kv_prefetch=hmx_dec_prefetch,
                        kv_shared=KV_SHARED,
                        rows_per_pos=HMX_DEC_ROWS if draft_len > 1 else 1,
                        sparse_kv=selected_token_count > 0,
                        kv_page_size=page_size if selected_token_count
                        > 0 else 0,
                        selected_block_count=selected_block_count,
                        sparse_physical=selected_tokens_physical,
                        sparse_two_bases=selected_tokens_split > 0,
                        sparse_resident=sparse_resident_bytes > 0,
                    ](
                        hmx_dec_ctx,
                        k_layer_base,
                        v_layer_base,
                        hmx_dec_rows,
                        kv_len_b,
                        current_t,
                        hmx_dec_K_rm_addr,
                        hmx_dec_V_rm_addr,
                        K_cr_chunk_addr,
                        V_cr_chunk_addr,
                        hmx_dec_q_flat,
                        hmx_dec_qk_dims,
                        hmx_dec_pv_dims,
                        thread_id,
                        is_hmx,
                        is_dma,
                        is_hvx,
                        is_cvt,
                        is_sfm,
                        team_tid,
                        scale,
                        paged_meta,
                        tile_ts_buf=hmx_dec_prof.unsafe_offset(
                            HMX_DEC_PROF_LAUNCH_SLOTS
                        ),
                        kv_tile_lo=tile_lo,
                        kv_tile_n=tile_n,
                        sparse=sparse_b,
                        kv_resident=resident_raw.unsafe_bitcast[
                            Scalar[dtype]
                        ](),
                        kv_resident_on=kv_resident_on,
                        xch_out=xch_f32,
                        xch_slot_f32=HMX_DEC_SLOT_F32,
                        # fp16 passes the body's own defaults as temporaries,
                        # exactly what an omitted argument materialises.
                        K_rm_i8_addr=(
                            hmx_dec_K_rm_i8_addr.copy() if kv_is_int8 else Array[
                                Int, hmx_dec_ring
                            ](
                                fill=Int(0)
                            )
                        ),
                        V_rm_i8_addr=(
                            hmx_dec_V_rm_i8_addr.copy() if kv_is_int8 else Array[
                                Int, hmx_dec_ring
                            ](
                                fill=Int(0)
                            )
                        ),
                        Ksc_addr=hmx_dec_Ksc_addr.copy() if kv_is_int8 else (
                            Array[Int, hmx_dec_ring](fill=Int(0))
                        ),
                        Vsc_addr=hmx_dec_Vsc_addr.copy() if kv_is_int8 else (
                            Array[Int, hmx_dec_ring](fill=Int(0))
                        ),
                        kv_scale_k_base=hmx_dec_scale_k if kv_is_int8 else (
                            Pointer[
                                Float16, MutUnsafeAnyOrigin
                            ].unsafe_dangling()
                        ),
                        kv_scale_v_base=hmx_dec_scale_v if kv_is_int8 else (
                            Pointer[
                                Float16, MutUnsafeAnyOrigin
                            ].unsafe_dangling()
                        ),
                        scale_paged_meta=(
                            hmx_dec_scale_meta.copy() if kv_is_int8 else PagedTileMeta()
                        ),
                        kv_rm_producer=hmx_dec_kv_rm_producer,
                        kv_rm_consumer=hmx_dec_kv_rm_consumer,
                        cvt_syncpoint=cvt_sync,
                        sfm_syncpoint=sfm_sync,
                        chunk_ready_producer=chunk_ready_producer,
                        chunk_ready_consumer=chunk_ready_consumer,
                        convert_ready_producer=convert_ready_producer,
                        convert_ready_consumer=convert_ready_consumer,
                        qk_done_producer=qk_done_producer,
                        qk_done_consumer=qk_done_consumer,
                        sp_done_producer=sp_done_producer,
                        sp_done_consumer=sp_done_consumer,
                        pv_done_producer=pv_done_producer,
                        pv_done_consumer=pv_done_consumer,
                        pv_last_producer=pv_last_producer,
                        pv_last_consumer=pv_last_consumer,
                        q_dma_done_producer=q_dma_done_producer,
                        q_dma_done_consumer=q_dma_done_consumer,
                        q_cr_ready_producer=q_cr_ready_producer,
                        q_cr_ready_consumer=q_cr_ready_consumer,
                        o_rm_ready_producer=o_rm_ready_producer,
                        o_rm_ready_consumer=o_rm_ready_consumer,
                        work_item_done_producer=work_item_done_producer,
                        work_item_done_consumer=work_item_done_consumer,
                        o_acc_ready_producer=o_acc_ready_producer,
                        o_acc_ready_consumer=o_acc_ready_consumer,
                    )

                    # ---- Binary tree reduce over the head group's key
                    # cores (the decode kernel's across-heads tree, on the
                    # prefill roles). At round `r` the core whose bit `r`
                    # is clear sends its OWN block to the core whose bit
                    # `r` is set, which merges it in place; one syncpoint per
                    # edge across the whole launch (`num_cores -
                    # HMX_DEC_HEAD_GROUPS` in total), so none is reused. The
                    # root is the group's top core. The barrier first makes
                    # every Team-A export visible before the load thread
                    # broadcasts.
                    comptime if instrumented:
                        if thread_id == 0 and b == 0 and kv_h == 0:
                            hmx_dec_prof.unsafe_offset(
                                4
                            )[] = read_cycle_counter()
                    _fa_bar_sb(thread_id)
                    var hmx_dec_xfer_bytes = HMX_DEC_HALF_BYTES
                    comptime if draft_len > 1:
                        hmx_dec_xfer_bytes = hmx_dec_rows * HMX_DEC_SLOT_BYTES
                    for r in range(HMX_DEC_ROUNDS):
                        var bit = 1 << r
                        var lowmask = bit - 1
                        var in_tree = (hmx_dec_key_group & lowmask) == lowmask
                        var is_recv = in_tree and (hmx_dec_key_group & bit) != 0
                        # Edges of the rounds before `r`, then this
                        # round's edges of the lower head groups, then the
                        # edge's rank within the group.
                        var sp_edge: UInt32
                        comptime if HMX_DEC_HEAD_GROUPS > 1 or HMX_DEC_SLOTS > 1:
                            sp_edge = UInt32(
                                HMX_DEC_HEAD_GROUPS
                                * HMX_DEC_SLOTS
                                * (
                                    HMX_DEC_KEY_GROUPS
                                    - (HMX_DEC_KEY_GROUPS >> r)
                                )
                                + (hmx_dec_head_group + hmx_dec_slot)
                                * (HMX_DEC_KEY_GROUPS >> (r + 1))
                                + (hmx_dec_key_group >> (r + 1))
                            )
                        else:
                            sp_edge = UInt32(
                                num_cores
                                - (num_cores >> r)
                                + (core_id >> (r + 1))
                            )
                        if is_dma:
                            if in_tree and not is_recv:
                                var dest = core_id | bit
                                mc_offsets.unsafe_offset(dest)[] = dstoff_p
                                _ = qshim_multicast_xfer(
                                    thread_id,
                                    hmx_dec_xch_raw,
                                    mc_offsets,
                                    UInt32(1) << UInt32(dest),
                                    sp_edge,
                                    UInt32(hmx_dec_xfer_bytes),
                                )
                            elif is_recv:
                                _ = qshim_wait_on_multicast(sp_edge)
                        _fa_bar_sb(thread_id)
                        if is_recv and is_cvt:
                            # Behind a frame boundary: HVX vector work under
                            # a runtime role predicate must not be hoisted
                            # across the barriers around it.
                            # Verify: the pass's live rows only; a separate
                            # closure keeps the decode one's captures as is.
                            comptime if draft_len > 1:

                                @__llvm_metadata(`llvm.hexagon_hvx`)
                                @__allow_legacy_any_origin_fields
                                def _hmx_dec_tree_step_rows(n_rows: Int) {imm}:
                                    for hh in range(n_rows):
                                        var own = xch_f32.unsafe_offset(
                                            hh * HMX_DEC_SLOT_F32
                                        )
                                        var Mt = Float32(0)
                                        var Lt = Float32(0)
                                        var wt = Array[Float32, 2](
                                            fill=Float32(0)
                                        )
                                        _dec_partial_weights[
                                            NPART=2, MS_STRIDE=HMX_DEC_HALF_F32
                                        ](
                                            own.unsafe_offset(D),
                                            own.unsafe_offset(D).unsafe_offset(
                                                1
                                            ),
                                            0,
                                            Mt,
                                            Lt,
                                            wt,
                                        )
                                        for vi in range(
                                            tidx, HMX_DEC_D_VEC, HMX_DEC_NHVX
                                        ):
                                            own.unsafe_store[
                                                width=64,
                                                alignment=HVX_VECTOR_SIZE,
                                            ](
                                                vi * 64,
                                                _dec_accum_chunk[
                                                    NPART=2,
                                                    PART_STRIDE=HMX_DEC_HALF_F32,
                                                ](own, 0, vi, wt),
                                            )

                                _hmx_dec_tree_step_rows(hmx_dec_rows)
                            else:

                                @__llvm_metadata(`llvm.hexagon_hvx`)
                                @__allow_legacy_any_origin_fields
                                def _hmx_dec_tree_step() {imm}:
                                    for hh in range(HMX_DEC_ROWS):
                                        var own = xch_f32.unsafe_offset(
                                            hh * HMX_DEC_SLOT_F32
                                        )
                                        var Mt = Float32(0)
                                        var Lt = Float32(0)
                                        var wt = Array[Float32, 2](
                                            fill=Float32(0)
                                        )
                                        _dec_partial_weights[
                                            NPART=2, MS_STRIDE=HMX_DEC_HALF_F32
                                        ](
                                            own.unsafe_offset(D),
                                            own.unsafe_offset(D).unsafe_offset(
                                                1
                                            ),
                                            0,
                                            Mt,
                                            Lt,
                                            wt,
                                        )
                                        for vi in range(
                                            tidx, HMX_DEC_D_VEC, HMX_DEC_NHVX
                                        ):
                                            own.unsafe_store[
                                                width=64,
                                                alignment=HVX_VECTOR_SIZE,
                                            ](
                                                vi * 64,
                                                _dec_accum_chunk[
                                                    NPART=2,
                                                    PART_STRIDE=HMX_DEC_HALF_F32,
                                                ](own, 0, vi, wt),
                                            )

                                _hmx_dec_tree_step()
                        _fa_bar_sb(thread_id)
                        if is_recv and is_cvt and tidx == 0:
                            # `m` / `l` are the sources every thread read to
                            # build its weights; commit them only once all
                            # are past the barrier above. Scalar only.
                            for hh in range(HMX_DEC_VERIFY_ROWS):
                                comptime if draft_len > 1:
                                    if hh >= hmx_dec_rows:
                                        break
                                var own = xch_f32.unsafe_offset(
                                    hh * HMX_DEC_SLOT_F32
                                )
                                var Mc = Float32(0)
                                var Lc = Float32(0)
                                var wc = Array[Float32, 2](fill=Float32(0))
                                _dec_partial_weights[
                                    NPART=2, MS_STRIDE=HMX_DEC_HALF_F32
                                ](
                                    own.unsafe_offset(D),
                                    own.unsafe_offset(D).unsafe_offset(1),
                                    0,
                                    Mc,
                                    Lc,
                                    wc,
                                )
                                own.unsafe_offset(D)[] = Mc
                                own.unsafe_offset(D + 1)[] = Lc
                        # Cross-core boundary between rounds so the PEER
                        # block is provably free before the next round
                        # writes it.
                        _fa_bar_sb(thread_id)
                        if is_dma:
                            _ = qshim_sync_nsps(UInt32((1 << num_cores) - 1))
                        _fa_bar_sb(thread_id)
                    comptime if instrumented:
                        if thread_id == 0 and b == 0 and kv_h == 0:
                            hmx_dec_prof.unsafe_offset(
                                5
                            )[] = read_cycle_counter()

                    if (
                        hmx_dec_key_group == HMX_DEC_KEY_GROUPS - 1
                        and is_cvt
                        and unit_live
                    ):
                        comptime if draft_len > 1:

                            @__llvm_metadata(`llvm.hexagon_hvx`)
                            @__allow_legacy_any_origin_fields
                            def _hmx_dec_root_store_rows(n_rows: Int) {imm}:
                                for hh in range(n_rows):
                                    # Packed row `f` is head `f % HMX_DEC_ROWS`
                                    # of token `f // HMX_DEC_ROWS`.
                                    var f = hmx_dec_row_lo + hh
                                    var own = xch_f32.unsafe_offset(
                                        hh * HMX_DEC_SLOT_F32
                                    )
                                    _dec_store_reduced[
                                        D=D,
                                        D_VEC=HMX_DEC_OUT_VEC,
                                        NHVX=HMX_DEC_NHVX,
                                        NPART=1,
                                        PART_STRIDE=HMX_DEC_HALF_F32,
                                        MS_STRIDE=HMX_DEC_HALF_F32,
                                        pv_fmac=False,
                                    ](
                                        own.unsafe_offset(D),
                                        own.unsafe_offset(D).unsafe_offset(1),
                                        own,
                                        output.unsafe_offset(
                                            (q_seq_start + f // HMX_DEC_ROWS)
                                            * o_row_stride_elems
                                        ).unsafe_offset(
                                            (
                                                kv_h * group_size
                                                + hb * BM
                                                + f % HMX_DEC_ROWS
                                            )
                                            * out_dim
                                        ),
                                        0,
                                        tidx,
                                    )

                            _hmx_dec_root_store_rows(hmx_dec_rows)
                        else:
                            comptime if has_sink:
                                # The sink joins each head's denominator at
                                # the root, after every core's partial.
                                @__llvm_metadata(`llvm.hexagon_hvx`)
                                @__allow_legacy_any_origin_fields
                                def _hmx_dec_root_store_sink() {imm}:
                                    for hh in range(HMX_DEC_ROWS):
                                        var own = xch_f32.unsafe_offset(
                                            hh * HMX_DEC_SLOT_F32
                                        )
                                        _dec_store_reduced[
                                            D=D,
                                            D_VEC=HMX_DEC_OUT_VEC,
                                            NHVX=HMX_DEC_NHVX,
                                            NPART=1,
                                            PART_STRIDE=HMX_DEC_HALF_F32,
                                            MS_STRIDE=HMX_DEC_HALF_F32,
                                            pv_fmac=False,
                                            has_sink=True,
                                        ](
                                            own.unsafe_offset(D),
                                            own.unsafe_offset(D).unsafe_offset(
                                                1
                                            ),
                                            own,
                                            out_head_ddr.unsafe_offset(
                                                hh * out_dim
                                            ),
                                            0,
                                            tidx,
                                            sink=head_sink[True](
                                                sinks,
                                                kv_h * group_size
                                                + hb * BM
                                                + hh,
                                            ),
                                        )

                                _hmx_dec_root_store_sink()
                            else:

                                @__llvm_metadata(`llvm.hexagon_hvx`)
                                @__allow_legacy_any_origin_fields
                                def _hmx_dec_root_store() {imm}:
                                    for hh in range(HMX_DEC_ROWS):
                                        var own = xch_f32.unsafe_offset(
                                            hh * HMX_DEC_SLOT_F32
                                        )
                                        _dec_store_reduced[
                                            D=D,
                                            D_VEC=HMX_DEC_OUT_VEC,
                                            NHVX=HMX_DEC_NHVX,
                                            NPART=1,
                                            PART_STRIDE=HMX_DEC_HALF_F32,
                                            MS_STRIDE=HMX_DEC_HALF_F32,
                                            pv_fmac=False,
                                        ](
                                            own.unsafe_offset(D),
                                            own.unsafe_offset(D).unsafe_offset(
                                                1
                                            ),
                                            own,
                                            out_head_ddr.unsafe_offset(
                                                hh * out_dim
                                            ),
                                            0,
                                            tidx,
                                        )

                                _hmx_dec_root_store()
                    comptime if instrumented:
                        if thread_id == 0 and b == 0 and kv_h == 0:
                            hmx_dec_prof.unsafe_offset(
                                6
                            )[] = read_cycle_counter()
            comptime if instrumented:
                if thread_id == 0:
                    hmx_dec_prof.unsafe_offset(7)[] = read_cycle_counter()
            return

    # Per-NSP work scan; total_work drives the per-core work split below.
    var total_work = 0
    for b in range(batch_size):
        var q_len_b = Int(q_offs.unsafe_offset(b + 1)[]) - Int(
            q_offs.unsafe_offset(b)[]
        )
        var num_q_tiles_b = ceildiv(q_len_b, BM)
        total_work += num_q_tiles_b * H

    var work_per_core = ceildiv(total_work, effective_num_cores)
    var w_start = core_id * work_per_core
    if w_start >= total_work:
        return
    var w_end = w_start + work_per_core
    if w_end > total_work:
        w_end = total_work
    if is_hmx:
        _ = hmx_matmul_bias_init_16b()
    _fa_bar_sb(thread_id)

    var q_flat = hmx_flat_dims_yd(BM, D)
    var qk_dims = HMXMatmulDims(BM, BN, D)
    var pv_dims = HMXMatmulDims(BM, DV, BN)

    # Paged-block stride bookkeeping (rank-6 [num_blocks, kv_pair_dim,
    # num_layers, page_size, Hkv, D]).
    comptime layer_stride_elems = page_size * Hkv * DC
    var dim1_stride_elems = num_layers * layer_stride_elems
    var block_stride_elems = kv_pair_dim * dim1_stride_elems

    # The load thread's page map (deferred-KV or DMA-KV mode).
    # Every thread builds one -- the init maps nothing -- but only the load
    # thread's is ever read, because it is the only thread that forms KV DDR
    # addresses; `release` below likewise runs on the load thread only, after
    # its last K/V DMA has completed. Pointer mode holds a zero-size
    # `NoPageMap`, so none of this exists there.
    comptime MapT = DMAKVMap[dtype] if dma_kv else (
        KVPageMap[
            dtype, kv_map_slots, kv_map_max_run_bytes
        ] if deferred_kv else NoPageMap
    )
    var kv_page_map: MapT
    comptime if dma_kv:
        kv_page_map = DMAKVMap[dtype](kv_blocks, block_stride_elems)
    elif deferred_kv:
        kv_page_map = KVPageMap[dtype, kv_map_slots, kv_map_max_run_bytes](
            kv_blocks, block_stride_elems
        )
    else:
        kv_page_map = NoPageMap()
    var kv_page_map_ptr: Pointer[MapT, MutUnsafeAnyOrigin]
    comptime if no_pool_ptr:
        # `MapT` refines to the map inside this branch; rebind names the
        # pointer in the declared type.
        kv_page_map_ptr = rebind[Pointer[MapT, MutUnsafeAnyOrigin]](
            Pointer(to=kv_page_map).as_unsafe_any_origin()
        )
    else:
        kv_page_map_ptr = Pointer[MapT, MutUnsafeAnyOrigin].unsafe_dangling()

    # MXINT8 scale-buffer strides: same rank-6 paged layout, head_dim ->
    # D/mx_block.
    comptime scale_layer_stride = page_size * Hkv * _SBC
    var scale_dim1_stride = num_layers * scale_layer_stride
    var scale_block_stride = 2 * scale_dim1_stride
    comptime scale_row_stride = Hkv * _SBC

    # Cross-core multicast-KV crouton dedup (GLOBAL prefill; comptime-gated).
    #
    # Engages only for the per-device GLOBAL shape where `n_kv_heads == 1`, so
    # every active core croutonises the SAME kv_head-0 K/V -- a `num_cores`-way
    # redundant load+convert. The group LEADER (lowest active core, never core
    # 15) load+croutonises the whole kv_head-0 KV once into the flat CR region
    # and `qshim_multicast_xfer`-broadcasts the crouton to the peers; peers
    # `qshim_wait_on_multicast` and CONSUME it instead of re-croutonising. A
    # single cross-core group barrier per prefill batch drains the broadcast
    # (post-before-wait -> acyclic) before the unchanged per-core compute reads
    # the CR region. The convert output is bit-identical whether a core made the
    # crouton itself or received the leader's copy (a pure VTCM->VTCM byte
    # copy), so mc-ON == mc-OFF numerically.
    #
    # Bulk residency: the two `chunk_count` CR slots are contiguous in VTCM, so
    # `K_cr_chunk_addr[0]` / `V_cr_chunk_addr[0]` are the base of a flat
    # `chunk_count * chunk_cap_tiles`-tile crouton array. Engaged shapes require
    # `kv_len <= BULK_CAP_TILES * BN` (32*64 = 2048 at D=512); the compute reads
    # the resident crouton via `_fa_per_tile_body[kv_pre_converted=True]`.
    comptime engage_mc = (
        multicast_kv
        and (local_window == 0)
        and (Hkv == 1)
        and (v_head_dim == head_dim)
        and k_rope_dim == 0
    )
    comptime if engage_mc:
        comptime BULK_CAP_TILES = chunk_count * chunk_cap_tiles
        comptime KV_CR_TILE_BYTES = BN * D * DT_BYTES
        comptime PTR_BYTES = size_of[Pointer[UInt32, MutUnsafeAnyOrigin]]()

        var K_cr_bulk_addr = K_cr_chunk_addr[0]
        var V_cr_bulk_addr = V_cr_chunk_addr[0]

        # Multicast group topology (runtime): all active cores {0 .. n_active-1}
        # share kv_head 0. leader = core 0 (never core 15 as a source; never
        # core 0 as a receiver). group_mask drives the periodic cross-core
        # barrier; peer_mask is the broadcast destination set.
        var n_active = ceildiv(total_work, work_per_core)
        if n_active > effective_num_cores:
            n_active = effective_num_cores
        var leader_core = 0
        var is_leader = core_id == leader_core
        var group_mask: UInt32 = 0
        var peer_mask: UInt32 = 0
        for c in range(n_active):
            group_mask |= UInt32(1) << UInt32(c)
            if c != leader_core:
                peer_mask |= UInt32(1) << UInt32(c)

        # Leader-side multicast dst-offset table: every peer receives at the
        # SAME VTCM offset as the source (identical per-core layout), so all
        # peer entries point at one shared offset scalar rewritten per K/V xfer.
        var mc_off_raw = vtcm.alloc[alignment=8](num_cores * PTR_BYTES)
        var dstoff_raw = vtcm.alloc[alignment=8](4)
        var mc_offsets = mc_off_raw.unsafe_bitcast[
            Pointer[UInt32, MutUnsafeAnyOrigin]
        ]()
        var dstoff_p = dstoff_raw.unsafe_bitcast[UInt32]()
        comptime if not mc_self_convert:
            if is_dma and is_leader:
                for c in range(num_cores):
                    if (c != leader_core) and (
                        ((peer_mask >> UInt32(c)) & UInt32(1)) == UInt32(1)
                    ):
                        mc_offsets.unsafe_offset(c)[] = dstoff_p
                    else:
                        mc_offsets.unsafe_offset(c)[] = Pointer[
                            UInt32, MutUnsafeAnyOrigin
                        ].unsafe_dangling()

        var K_cr_dummy = Array[Int, KV_RING_STAGES](fill=Int(0))
        var V_cr_dummy = Array[Int, KV_RING_STAGES](fill=Int(0))

        var cum_b = 0
        for b_mc in range(batch_size):
            var q_seq_start = Int(q_offs.unsafe_offset(b_mc)[])
            var q_len_b = Int(q_offs.unsafe_offset(b_mc + 1)[]) - q_seq_start
            var nqt = ceildiv(q_len_b, BM)
            var batch_cum = cum_b
            cum_b += nqt * H
            # Decode batches (q_len==1) route through the decode kernel, not
            # here; the engaged prefill path skips them. All cores see the same
            # q_offs so they agree on which batches to skip -> matched barrier
            # counts across the group.
            if q_len_b <= 1:
                continue

            var cache_len_b = Int(c_lens.unsafe_offset(b_mc)[])
            var kv_len_b = cache_len_b
            var current_t = cache_len_b
            comptime if not _is_cache_length_accurate:
                kv_len_b += q_len_b
            comptime if _is_cache_length_accurate:
                current_t -= q_len_b
            var num_kv_tiles_b = ceildiv(kv_len_b, BN)

            # kv_head 0 layer bases + paged meta.
            var k_layer_base = kv_pool.unsafe_offset(
                Int(layer_idx) * layer_stride_elems
            )
            var v_layer_base = kv_pool.unsafe_offset(
                (kv_pair_dim - 1) * dim1_stride_elems
            ).unsafe_offset(Int(layer_idx) * layer_stride_elems)
            var paged_meta = PagedTileMeta(
                lut_vtcm,
                max_pages_per_seq,
                page_size,
                block_stride_elems,
                kv_row_stride_elems,
                b_mc,
            )

            # ---- Cooperative convert of kv_head 0's full crouton. ----
            comptime if mc_self_convert:
                # mc-OFF baseline: every core self-croutonises (parallel,
                # num_cores-way redundant).
                _fa_bulk_load_and_convert_kv[
                    head_dim=D,
                    kv_row_stride_elems=kv_row_stride_elems,
                    paged=True,
                ](
                    k_layer_base,
                    v_layer_base,
                    kv_len_b,
                    K_rm_addr,
                    V_rm_addr,
                    K_cr_bulk_addr,
                    V_cr_bulk_addr,
                    qk_dims.weight,
                    pv_dims.weight,
                    thread_id,
                    is_dma,
                    paged_meta,
                )
            else:
                # mc-ON: leader croutonises once + broadcasts; peers receive.
                # Post-before-wait: the leader submits both async broadcasts
                # then hits the barrier; peers wait on the broadcasts then hit
                # the barrier -- an acyclic wait graph, no per-tile blocking.
                if is_leader:
                    _fa_bulk_load_and_convert_kv[
                        head_dim=D,
                        kv_row_stride_elems=kv_row_stride_elems,
                        paged=True,
                    ](
                        k_layer_base,
                        v_layer_base,
                        kv_len_b,
                        K_rm_addr,
                        V_rm_addr,
                        K_cr_bulk_addr,
                        V_cr_bulk_addr,
                        qk_dims.weight,
                        pv_dims.weight,
                        thread_id,
                        is_dma,
                        paged_meta,
                    )
                    if is_dma and peer_mask != UInt32(0):
                        var bcast_bytes = UInt32(
                            num_kv_tiles_b * KV_CR_TILE_BYTES
                        )
                        dstoff_p[] = UInt32(K_cr_bulk_addr - vtcm_origin)
                        _ = qshim_multicast_xfer(
                            thread_id,
                            Pointer[UInt8, MutUnsafeAnyOrigin](
                                unsafe_from_address=K_cr_bulk_addr
                            ),
                            mc_offsets,
                            peer_mask,
                            UInt32(0),
                            bcast_bytes,
                        )
                        dstoff_p[] = UInt32(V_cr_bulk_addr - vtcm_origin)
                        _ = qshim_multicast_xfer(
                            thread_id,
                            Pointer[UInt8, MutUnsafeAnyOrigin](
                                unsafe_from_address=V_cr_bulk_addr
                            ),
                            mc_offsets,
                            peer_mask,
                            UInt32(1),
                            bcast_bytes,
                        )
                else:
                    if is_dma and peer_mask != UInt32(0):
                        _ = qshim_wait_on_multicast(UInt32(0))
                        _ = qshim_wait_on_multicast(UInt32(1))

            # ---- Cross-core group barrier: all group cores rendezvous; the
            # broadcast is drained (peers hold the full crouton) and the CR
            # region is safe for the per-core compute below. Uses the exact FA
            # thread set (not the arch-wide HVX+HMX accessor mask), same as the
            # decode multicast barrier -- see `sync_threads_in_mask_all_nsps`
            # docstring for why this matters on aic200. ----
            sync_threads_in_mask_all_nsps[FA_THREAD_MASK](thread_id, group_mask)

            # ---- Per-core compute over this core's owned work items in batch
            # b_mc, reading the resident crouton (kv_pre_converted). Same math
            # as the production body -> mc output is bit-identical. ----
            var lo = batch_cum if batch_cum > w_start else w_start
            var hi = cum_b if cum_b < w_end else w_end
            var w_per_kvh_b = group_size * nqt
            for w in range(lo, hi):
                var residual = w - batch_cum
                var group_idx = (residual % w_per_kvh_b) // nqt
                var t = residual % nqt
                var h = group_idx  # kv_h == 0
                var q_head_ddr = q.unsafe_offset(
                    q_seq_start * q_row_stride_elems
                ).unsafe_offset(h * D)
                var out_head_ddr = output.unsafe_offset(
                    q_seq_start * o_row_stride_elems
                ).unsafe_offset(h * D)
                _fa_per_tile_body[
                    head_dim=D,
                    q_row_stride_elems=q_row_stride_elems,
                    kv_row_stride_elems=kv_row_stride_elems,
                    o_row_stride_elems=o_row_stride_elems,
                    local_window=local_window,
                    paged=True,
                    kv_pre_converted=True,
                    lazy_rescale_threshold=lazy_rescale_threshold,
                ](
                    _make_q1_ctx(
                        q_head_ddr,
                        out_head_ddr,
                        Q_rm,
                        Q_cr,
                        S_addr,
                        P_addr,
                        PV_cr,
                        O_acc_cr,
                        O_rm,
                        rs,
                        corr,
                        t,
                    ),
                    k_layer_base,
                    v_layer_base,
                    q_len_b,
                    kv_len_b,
                    current_t,
                    K_rm_addr,
                    K_cr_dummy,
                    V_rm_addr,
                    V_cr_dummy,
                    q_flat,
                    qk_dims,
                    pv_dims,
                    thread_id,
                    is_hmx,
                    is_dma,
                    is_hvx,
                    scale,
                    paged_meta,
                    K_cr_bulk_addr=K_cr_bulk_addr,
                    V_cr_bulk_addr=V_cr_bulk_addr,
                )
        return

    # Seek once to the batch containing w_start.
    var cum = 0
    var b = 0
    var num_q_tiles_b = ceildiv(
        Int(q_offs.unsafe_offset(1)[]) - Int(q_offs[]), BM
    )
    while b < batch_size and cum + num_q_tiles_b * H <= w_start:
        cum += num_q_tiles_b * H
        b += 1
        if b < batch_size:
            num_q_tiles_b = ceildiv(
                Int(q_offs.unsafe_offset(b + 1)[])
                - Int(q_offs.unsafe_offset(b)[]),
                BM,
            )

    # Per-work-item dispatch. Pack consecutive (b, kv_h)-sharing work units
    # into a single multi-Q body call so the per-chunk croutonise amortises
    # across them; the body walks the page table via paged_meta to compute
    # per-tile DMA source offsets.
    var w = w_start
    while w < w_end:
        while b < batch_size and cum + num_q_tiles_b * H <= w:
            cum += num_q_tiles_b * H
            b += 1
            if b < batch_size:
                num_q_tiles_b = ceildiv(
                    Int(q_offs.unsafe_offset(b + 1)[])
                    - Int(q_offs.unsafe_offset(b)[]),
                    BM,
                )
        # GQA-aware within-batch decomposition (see mha_ragged.mojo).
        var residual = w - cum
        var w_per_kvh_b = group_size * num_q_tiles_b
        var kv_h, batch_rem = divmod(residual, w_per_kvh_b)
        var group_idx, t = divmod(batch_rem, num_q_tiles_b)
        var h = kv_h * group_size + group_idx

        var q_seq_start = Int(q_offs.unsafe_offset(b)[])
        var q_len_b_now = Int(q_offs.unsafe_offset(b + 1)[]) - q_seq_start
        var cache_len_b = Int(c_lens.unsafe_offset(b)[])
        # See top-of-fn comment on _is_cache_length_accurate.
        var kv_len_b = cache_len_b
        var current_t = cache_len_b
        comptime if not _is_cache_length_accurate:
            kv_len_b += q_len_b_now
        comptime if _is_cache_length_accurate:
            current_t -= q_len_b_now

        var q_head_ddr = q.unsafe_offset(
            q_seq_start * q_row_stride_elems
        ).unsafe_offset(h * D)
        var out_head_ddr = output.unsafe_offset(
            q_seq_start * o_row_stride_elems
        ).unsafe_offset(h * out_dim)
        # KV head/layer base. All strides are element counts
        # (dtype-independent); only the byte multiplier differs. fp16: advance
        # in fp16 elements. int8:
        # `kv_blocks` is an fp16-typed reinterpret of the int8 cache, so form
        # the int8-correct byte address (1 byte/elem) then re-type fp16 -- keeps
        # the body's `k_head_ddr` param type unchanged (it re-bitcasts to
        # bytes).
        var k_layer_base: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        var v_layer_base: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        var k_layer_off = Int(layer_idx) * layer_stride_elems + kv_h * DC
        var v_layer_off = (
            (kv_pair_dim - 1) * dim1_stride_elems
            + Int(layer_idx) * layer_stride_elems
            + kv_h * DC
        )
        # The K/V bases' in-block byte offsets, which pointer mode bakes into
        # the bases and deferred mode rides in the paged meta instead.
        var k_base_off_bytes = 0
        var v_base_off_bytes = 0
        comptime if no_pool_ptr:
            # The load thread's page map forms each block's address, so the
            # bases stay dangling and the meta's offsets carry the in-block
            # offset (layer + kv head).
            k_layer_base = Pointer[
                Scalar[dtype], MutUnsafeAnyOrigin
            ].unsafe_dangling()
            v_layer_base = Pointer[
                Scalar[dtype], MutUnsafeAnyOrigin
            ].unsafe_dangling()
            k_base_off_bytes = k_layer_off * DT_BYTES
            v_base_off_bytes = v_layer_off * DT_BYTES
        elif kv_is_int8:
            k_layer_base = (
                kv_pool.unsafe_bitcast[Int8]().unsafe_offset(k_layer_off)
            ).unsafe_bitcast[Scalar[dtype]]()
            v_layer_base = (
                kv_pool.unsafe_bitcast[Int8]().unsafe_offset(v_layer_off)
            ).unsafe_bitcast[Scalar[dtype]]()
        else:
            k_layer_base = kv_pool.unsafe_offset(k_layer_off)
            v_layer_base = kv_pool.unsafe_offset(v_layer_off)

        var paged_meta = PagedTileMeta[MapT](
            lut_vtcm,
            max_pages_per_seq,
            page_size,
            block_stride_elems,
            kv_row_stride_elems,
            b,
            kv_page_map_ptr,
            ceildiv(kv_len_b, page_size),
            k_base_off_bytes,
            v_base_off_bytes,
        )

        # MXINT8 per-(layer, kv_h) scale bases + paged meta (same lut, scale
        # strides; head_dim -> D/mx_block). Pointer arithmetic only; `kv_scales`
        # is dangling and never dereferenced unless mx_block > 0.
        var scale_k_base = kv_scales.unsafe_offset(
            Int(layer_idx) * scale_layer_stride
        ).unsafe_offset(kv_h * _SBC)
        var scale_v_base = (
            kv_scales.unsafe_offset(scale_dim1_stride)
            .unsafe_offset(Int(layer_idx) * scale_layer_stride)
            .unsafe_offset(kv_h * _SBC)
        )
        # PER-HEAD int8: this kv-head's FROZEN deqs from the resident VTCM table
        # (K then V).  Constant per work-unit; threaded to the two-step widen as
        # distinct K/V dequants.  Non-perhead paths keep int8_dequant for both.
        var deq_k_use = int8_dequant
        var deq_v_use = int8_dequant
        comptime if kv_is_perhead_int8:
            deq_k_use = Float32(phs_vtcm.unsafe_offset(kv_h)[])
            deq_v_use = Float32(phs_vtcm.unsafe_offset(Hkv + kv_h)[])
        # PER-CHANNEL int8: this kv-head's FROZEN per-channel deq D-vector bases
        # in the resident VTCM table (K at [.,0,kv_h,:], V at [.,1,kv_h,:]).
        # Threaded to the two-step widen; dangling unless per-channel.
        var perchan_k_ptr = phs_vtcm
        var perchan_v_ptr = phs_vtcm
        comptime if kv_is_perchan_int8:
            perchan_k_ptr = phs_vtcm.unsafe_offset(kv_h * head_dim)
            perchan_v_ptr = phs_vtcm.unsafe_offset(
                Hkv * head_dim
            ).unsafe_offset(kv_h * head_dim)
        var scale_paged_meta = PagedTileMeta(
            scale_lut_vtcm,
            max_pages_per_seq,
            page_size,
            scale_block_stride,
            scale_row_stride,
            b,
        )
        # K rope source: this layer's latent rows, trailing columns; same
        # lookup table, latent block geometry.
        var rope_base = k_rope_cache
        var rope_paged_meta = PagedTileMeta()
        var rope_sc_base = k_rope_scales
        var rope_sc_paged_meta = PagedTileMeta()
        comptime if k_rope_dim > 0:
            var rope_off = (
                Int(layer_idx) * page_size * mla_cache_dim
                + mla_cache_dim
                - k_rope_dim
            )
            comptime if kv_is_int8:
                rope_base = (
                    k_rope_cache.unsafe_bitcast[Int8]().unsafe_offset(rope_off)
                ).unsafe_bitcast[Scalar[dtype]]()
                comptime LSB = mla_cache_dim // mx_block
                rope_sc_base = k_rope_scales.unsafe_offset(
                    Int(layer_idx) * page_size * LSB
                ).unsafe_offset((mla_cache_dim - k_rope_dim) // mx_block)
                rope_sc_paged_meta = PagedTileMeta(
                    lut_vtcm,
                    max_pages_per_seq,
                    page_size,
                    num_layers * page_size * LSB,
                    LSB,
                    b,
                )
            else:
                rope_base = k_rope_cache.unsafe_offset(rope_off)
            rope_paged_meta = PagedTileMeta(
                lut_vtcm,
                max_pages_per_seq,
                page_size,
                num_layers * page_size * mla_cache_dim,
                mla_cache_dim,
                b,
            )

        # ---- Dispatch: convert-reuse (KV-outer/group-inner) vs Q-outer ----
        # `reuse_fits` (comptime) selects ONE pack policy; the single-Q tail is
        # shared. Both KV regimes route through the body (bulk-eligible =>
        # num_chunks==1). `handled` records whether a multi-Q pack already
        # dispatched + advanced w.
        var handled = False
        comptime if reuse_fits:
            # Convert-reuse: pack the co-located same-(b, kv_h) run into ONE
            # body call so the per-chunk crouton convert amortizes across the
            # whole GQA group. `run` = consecutive same-(b, kv_h) work items
            # from w, bounded by this core's w_end and the current kv_h's end.
            # The ladder packs the widest power-of-2 NQ <= min(run, PACK_MAX);
            # a lone tail (run == 1) falls to the shared single-Q tail below.
            var kv_h_end = cum + (kv_h + 1) * w_per_kvh_b
            var run = w_end - w
            if kv_h_end - w < run:
                run = kv_h_end - w
            comptime for _shift in range(5):
                comptime NQ = 32 >> _shift
                comptime if NQ >= 2 and NQ <= PACK_MAX:
                    if (not handled) and run >= NQ:
                        var q_ctx = Array[FAPerQContext[dtype], NQ](
                            fill=FAPerQContext[dtype]()
                        )
                        comptime for qi in range(NQ):
                            var residual_q = (w + qi) - cum
                            var group_idx_q = (
                                residual_q % w_per_kvh_b
                            ) // num_q_tiles_b
                            var t_q = residual_q % num_q_tiles_b
                            var h_q = kv_h * group_size + group_idx_q
                            var S_addr_q = Array[Int, SP_STAGES](fill=Int(0))
                            var P_addr_q = Array[Int, SP_STAGES](fill=Int(0))
                            for _s in range(SP_STAGES):
                                S_addr_q[_s] = S_addr_flat[qi * SP_STAGES + _s]
                                P_addr_q[_s] = P_addr_flat[qi * SP_STAGES + _s]
                            q_ctx[qi] = FAPerQContext[dtype](
                                q_head_ddr=q.unsafe_offset(
                                    q_seq_start * q_row_stride_elems
                                ).unsafe_offset(h_q * D),
                                out_head_ddr=output.unsafe_offset(
                                    q_seq_start * o_row_stride_elems
                                ).unsafe_offset(h_q * out_dim),
                                Q_rm=Q_rm_arr[qi],
                                Q_cr=Q_cr_arr[qi],
                                S_addr=S_addr_q,
                                P_addr=P_addr_q,
                                PV_cr=PV_cr_arr[qi],
                                O_acc_cr=O_acc_cr_arr[qi],
                                O_rm=O_rm_arr[qi],
                                rs=Pointer[State, MutUnsafeAnyOrigin](
                                    unsafe_from_address=rs_arr[qi]
                                ),
                                corr=Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
                                    unsafe_from_address=corr_arr[qi]
                                ),
                                t=t_q,
                                sink=head_sink[has_sink](sinks, h_q),
                            )
                        _fa_per_tile_body_sb[
                            head_dim=D,
                            has_sink=has_sink,
                            v_dim=DV,
                            k_rope_dim=k_rope_dim,
                            rope_row_stride_elems=mla_cache_dim,
                            q_row_stride_elems=q_row_stride_elems,
                            kv_row_stride_elems=kv_row_stride_elems,
                            o_row_stride_elems=o_row_stride_elems,
                            chunk_cap_tiles=chunk_cap_tiles,
                            chunk_count=chunk_count,
                            local_window=local_window,
                            causal=causal,
                            paged=True,
                            lazy_rescale_threshold=lazy_rescale_threshold,
                            N_Q=NQ,
                            kv_is_int8=kv_is_int8,
                            mx_block=mx_block,
                            kv_is_perhead_int8=kv_is_perhead_int8,
                            kv_is_perchan_int8=kv_is_perchan_int8,
                            debug_qk_only=FA_DEBUG_QK_ONLY,
                            sliding_window_tile_bound=sliding_window_tile_bound,
                            kv_scale_prefetch=kv_scale_prefetch,
                            int8_sc_hoist=int8_sc_hoist,
                            int8_aligned_loads=int8_aligned_loads,
                            MapT=MapT,
                        ](
                            q_ctx,
                            k_layer_base,
                            v_layer_base,
                            q_len_b_now,
                            kv_len_b,
                            current_t,
                            K_rm_addr,
                            V_rm_addr,
                            K_cr_chunk_addr,
                            V_cr_chunk_addr,
                            q_flat,
                            qk_dims,
                            pv_dims,
                            thread_id,
                            is_hmx,
                            is_dma,
                            is_hvx,
                            is_cvt,
                            is_sfm,
                            team_tid,
                            scale,
                            paged_meta,
                            int8_dequant=deq_k_use,
                            int8_deq_v=deq_v_use,
                            perchan_k=perchan_k_ptr,
                            perchan_v=perchan_v_ptr,
                            K_rm_i8_addr=K_rm_i8_addr,
                            V_rm_i8_addr=V_rm_i8_addr,
                            Ksc_addr=K_sc_addr,
                            Vsc_addr=V_sc_addr,
                            kv_scale_k_base=scale_k_base,
                            kv_scale_v_base=scale_v_base,
                            scale_paged_meta=scale_paged_meta,
                            k_rope_ddr=rope_base,
                            rope_paged_meta=rope_paged_meta.copy(),
                            k_rope_sc_ddr=rope_sc_base,
                            rope_sc_paged_meta=rope_sc_paged_meta.copy(),
                            kv_rm_producer=kv_rm_producer,
                            kv_rm_consumer=kv_rm_consumer,
                            cvt_syncpoint=cvt_sync,
                            sfm_syncpoint=sfm_sync,
                            chunk_ready_producer=chunk_ready_producer,
                            chunk_ready_consumer=chunk_ready_consumer,
                            convert_ready_producer=convert_ready_producer,
                            convert_ready_consumer=convert_ready_consumer,
                            qk_done_producer=qk_done_producer,
                            qk_done_consumer=qk_done_consumer,
                            sp_done_producer=sp_done_producer,
                            sp_done_consumer=sp_done_consumer,
                            pv_done_producer=pv_done_producer,
                            pv_done_consumer=pv_done_consumer,
                            pv_last_producer=pv_last_producer,
                            pv_last_consumer=pv_last_consumer,
                            q_dma_done_producer=q_dma_done_producer,
                            q_dma_done_consumer=q_dma_done_consumer,
                            q_cr_ready_producer=q_cr_ready_producer,
                            q_cr_ready_consumer=q_cr_ready_consumer,
                            o_rm_ready_producer=o_rm_ready_producer,
                            o_rm_ready_consumer=o_rm_ready_consumer,
                            work_item_done_producer=work_item_done_producer,
                            work_item_done_consumer=work_item_done_consumer,
                            o_acc_ready_producer=o_acc_ready_producer,
                            o_acc_ready_consumer=o_acc_ready_consumer,
                        )
                        w += NQ
                        handled = True
        else:
            # Q-outer fallback. Pack exactly n_q_tile if w..w+n_q_tile-1 share
            # batch b and kv_h; otherwise fall to the shared single-Q tail.
            var last_w = w + _NQT - 1
            if (
                last_w < w_end
                and last_w < cum + num_q_tiles_b * H
                and ((last_w - cum) // w_per_kvh_b) == kv_h
            ):
                var q_ctx = Array[FAPerQContext[dtype], _NQT](
                    fill=FAPerQContext[dtype]()
                )
                comptime for qi in range(_NQT):
                    var w_q = w + qi
                    var residual_q = w_q - cum
                    var group_idx_q = (
                        residual_q % w_per_kvh_b
                    ) // num_q_tiles_b
                    var t_q = residual_q % num_q_tiles_b
                    var h_q = kv_h * group_size + group_idx_q
                    var S_addr_q = Array[Int, SP_STAGES](fill=Int(0))
                    var P_addr_q = Array[Int, SP_STAGES](fill=Int(0))
                    for _s in range(SP_STAGES):
                        S_addr_q[_s] = S_addr_flat[qi * SP_STAGES + _s]
                        P_addr_q[_s] = P_addr_flat[qi * SP_STAGES + _s]
                    q_ctx[qi] = FAPerQContext[dtype](
                        q_head_ddr=q.unsafe_offset(
                            q_seq_start * q_row_stride_elems
                        ).unsafe_offset(h_q * D),
                        out_head_ddr=output.unsafe_offset(
                            q_seq_start * o_row_stride_elems
                        ).unsafe_offset(h_q * out_dim),
                        Q_rm=Q_rm_arr[qi],
                        Q_cr=Q_cr_arr[qi],
                        S_addr=S_addr_q,
                        P_addr=P_addr_q,
                        PV_cr=PV_cr_arr[qi],
                        O_acc_cr=O_acc_cr_arr[qi],
                        O_rm=O_rm_arr[qi],
                        rs=Pointer[State, MutUnsafeAnyOrigin](
                            unsafe_from_address=rs_arr[qi]
                        ),
                        corr=Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
                            unsafe_from_address=corr_arr[qi]
                        ),
                        t=t_q,
                        sink=head_sink[has_sink](sinks, h_q),
                    )
                _fa_per_tile_body_sb[
                    head_dim=D,
                    has_sink=has_sink,
                    v_dim=DV,
                    k_rope_dim=k_rope_dim,
                    rope_row_stride_elems=mla_cache_dim,
                    q_row_stride_elems=q_row_stride_elems,
                    kv_row_stride_elems=kv_row_stride_elems,
                    o_row_stride_elems=o_row_stride_elems,
                    chunk_cap_tiles=chunk_cap_tiles,
                    chunk_count=chunk_count,
                    local_window=local_window,
                    causal=causal,
                    paged=True,
                    lazy_rescale_threshold=lazy_rescale_threshold,
                    N_Q=_NQT,
                    kv_is_int8=kv_is_int8,
                    mx_block=mx_block,
                    kv_is_perhead_int8=kv_is_perhead_int8,
                    kv_is_perchan_int8=kv_is_perchan_int8,
                    debug_qk_only=FA_DEBUG_QK_ONLY,
                    sliding_window_tile_bound=sliding_window_tile_bound,
                    kv_scale_prefetch=kv_scale_prefetch,
                    MapT=MapT,
                ](
                    q_ctx,
                    k_layer_base,
                    v_layer_base,
                    q_len_b_now,
                    kv_len_b,
                    current_t,
                    K_rm_addr,
                    V_rm_addr,
                    K_cr_chunk_addr,
                    V_cr_chunk_addr,
                    q_flat,
                    qk_dims,
                    pv_dims,
                    thread_id,
                    is_hmx,
                    is_dma,
                    is_hvx,
                    is_cvt,
                    is_sfm,
                    team_tid,
                    scale,
                    paged_meta,
                    int8_dequant=deq_k_use,
                    int8_deq_v=deq_v_use,
                    perchan_k=perchan_k_ptr,
                    perchan_v=perchan_v_ptr,
                    K_rm_i8_addr=K_rm_i8_addr,
                    V_rm_i8_addr=V_rm_i8_addr,
                    Ksc_addr=K_sc_addr,
                    Vsc_addr=V_sc_addr,
                    kv_scale_k_base=scale_k_base,
                    kv_scale_v_base=scale_v_base,
                    scale_paged_meta=scale_paged_meta,
                    k_rope_ddr=rope_base,
                    rope_paged_meta=rope_paged_meta.copy(),
                    k_rope_sc_ddr=rope_sc_base,
                    rope_sc_paged_meta=rope_sc_paged_meta.copy(),
                    kv_rm_producer=kv_rm_producer,
                    kv_rm_consumer=kv_rm_consumer,
                    cvt_syncpoint=cvt_sync,
                    sfm_syncpoint=sfm_sync,
                    chunk_ready_producer=chunk_ready_producer,
                    chunk_ready_consumer=chunk_ready_consumer,
                    convert_ready_producer=convert_ready_producer,
                    convert_ready_consumer=convert_ready_consumer,
                    qk_done_producer=qk_done_producer,
                    qk_done_consumer=qk_done_consumer,
                    sp_done_producer=sp_done_producer,
                    sp_done_consumer=sp_done_consumer,
                    pv_done_producer=pv_done_producer,
                    pv_done_consumer=pv_done_consumer,
                    pv_last_producer=pv_last_producer,
                    pv_last_consumer=pv_last_consumer,
                    q_dma_done_producer=q_dma_done_producer,
                    q_dma_done_consumer=q_dma_done_consumer,
                    q_cr_ready_producer=q_cr_ready_producer,
                    q_cr_ready_consumer=q_cr_ready_consumer,
                    o_rm_ready_producer=o_rm_ready_producer,
                    o_rm_ready_consumer=o_rm_ready_consumer,
                    work_item_done_producer=work_item_done_producer,
                    work_item_done_consumer=work_item_done_consumer,
                    o_acc_ready_producer=o_acc_ready_producer,
                    o_acc_ready_consumer=o_acc_ready_consumer,
                )
                w += _NQT
                handled = True

        # Shared single-Q tail (uses slot 0). Reached when no multi-Q pack
        # formed (reuse: run==1 at a core/kv_h boundary; fallback: can't pack
        # n_q_tile). Same body, N_Q=1.
        if not handled:
            _fa_per_tile_body_sb[
                head_dim=D,
                has_sink=has_sink,
                v_dim=DV,
                k_rope_dim=k_rope_dim,
                rope_row_stride_elems=mla_cache_dim,
                q_row_stride_elems=q_row_stride_elems,
                kv_row_stride_elems=kv_row_stride_elems,
                o_row_stride_elems=o_row_stride_elems,
                chunk_cap_tiles=chunk_cap_tiles,
                chunk_count=chunk_count,
                local_window=local_window,
                causal=causal,
                paged=True,
                lazy_rescale_threshold=lazy_rescale_threshold,
                kv_is_int8=kv_is_int8,
                mx_block=mx_block,
                kv_is_perhead_int8=kv_is_perhead_int8,
                kv_is_perchan_int8=kv_is_perchan_int8,
                debug_qk_only=FA_DEBUG_QK_ONLY,
                sliding_window_tile_bound=sliding_window_tile_bound,
                kv_scale_prefetch=kv_scale_prefetch,
                MapT=MapT,
            ](
                _make_q1_ctx(
                    q_head_ddr,
                    out_head_ddr,
                    Q_rm,
                    Q_cr,
                    S_addr,
                    P_addr,
                    PV_cr,
                    O_acc_cr,
                    O_rm,
                    rs,
                    corr,
                    t,
                    head_sink[has_sink](sinks, h),
                ),
                k_layer_base,
                v_layer_base,
                q_len_b_now,
                kv_len_b,
                current_t,
                K_rm_addr,
                V_rm_addr,
                K_cr_chunk_addr,
                V_cr_chunk_addr,
                q_flat,
                qk_dims,
                pv_dims,
                thread_id,
                is_hmx,
                is_dma,
                is_hvx,
                is_cvt,
                is_sfm,
                team_tid,
                scale,
                paged_meta,
                int8_dequant=deq_k_use,
                int8_deq_v=deq_v_use,
                perchan_k=perchan_k_ptr,
                perchan_v=perchan_v_ptr,
                K_rm_i8_addr=K_rm_i8_addr,
                V_rm_i8_addr=V_rm_i8_addr,
                Ksc_addr=K_sc_addr,
                Vsc_addr=V_sc_addr,
                kv_scale_k_base=scale_k_base,
                kv_scale_v_base=scale_v_base,
                scale_paged_meta=scale_paged_meta,
                k_rope_ddr=rope_base,
                rope_paged_meta=rope_paged_meta.copy(),
                k_rope_sc_ddr=rope_sc_base,
                rope_sc_paged_meta=rope_sc_paged_meta.copy(),
                kv_rm_producer=kv_rm_producer,
                kv_rm_consumer=kv_rm_consumer,
                cvt_syncpoint=cvt_sync,
                sfm_syncpoint=sfm_sync,
                chunk_ready_producer=chunk_ready_producer,
                chunk_ready_consumer=chunk_ready_consumer,
                convert_ready_producer=convert_ready_producer,
                convert_ready_consumer=convert_ready_consumer,
                qk_done_producer=qk_done_producer,
                qk_done_consumer=qk_done_consumer,
                sp_done_producer=sp_done_producer,
                sp_done_consumer=sp_done_consumer,
                pv_done_producer=pv_done_producer,
                pv_done_consumer=pv_done_consumer,
                pv_last_producer=pv_last_producer,
                pv_last_consumer=pv_last_consumer,
                q_dma_done_producer=q_dma_done_producer,
                q_dma_done_consumer=q_dma_done_consumer,
                q_cr_ready_producer=q_cr_ready_producer,
                q_cr_ready_consumer=q_cr_ready_consumer,
                o_rm_ready_producer=o_rm_ready_producer,
                o_rm_ready_consumer=o_rm_ready_consumer,
                work_item_done_producer=work_item_done_producer,
                work_item_done_consumer=work_item_done_consumer,
                o_acc_ready_producer=o_acc_ready_producer,
                o_acc_ready_consumer=o_acc_ready_consumer,
            )
            w += 1

    # Deferred-KV mode: the load thread has waited its ring empty at the last
    # tile of the last work item, so every K/V DMA reading the cache has
    # completed and the mapped runs can go.
    comptime if deferred_kv:
        if is_dma:
            kv_page_map.release()


@inline(.always)
def flash_attention_ragged_paged_deferred[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    max_batch: Int = _FA_PAGED_MAX_BATCH,
    max_lut_pages_per_seq: Int = _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    local_window: Int = 0,
    causal: Bool = True,
    lazy_rescale_threshold: Float32 = 5.5,
    n_q_tile: Int = 4,
    _is_cache_length_accurate: Bool = False,
    sliding_window_tile_bound: Bool = True,
    v_head_dim: Int = head_dim,
    out_dim: Int = v_head_dim,
    # See `flash_attention_ragged_paged`.
    kv_map_slots: Int = KV_PAGE_MAP_DEFAULT_SLOTS,
    kv_map_max_run_bytes: Int = KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
    # DMA-KV mode instead of deferred-KV mode.
    dma_kv: Bool = False,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, not dma_kv, dma_kv],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Scalar[dtype],
    sinks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """Ragged + paged FlashAttention over a deferred or DMA-KV cache.

    Thin entry over `flash_attention_ragged_paged[deferred_kv=True]`, or with
    `dma_kv` over its DMA-KV mode: the load thread maps, on demand, the runs
    of consecutive blocks its K/V DMAs read, or DMAs from each block's 64-bit
    address, so what one launch can map does not bound the pool.
    fp16 caches and the plain two-slot layout only; the body rejects the rest.
    """
    flash_attention_ragged_paged[
        dtype=dtype,
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=max_batch,
        max_lut_pages_per_seq=max_lut_pages_per_seq,
        local_window=local_window,
        causal=causal,
        lazy_rescale_threshold=lazy_rescale_threshold,
        n_q_tile=n_q_tile,
        _is_cache_length_accurate=_is_cache_length_accurate,
        sliding_window_tile_bound=sliding_window_tile_bound,
        v_head_dim=v_head_dim,
        out_dim=out_dim,
        deferred_kv=not dma_kv,
        dma_kv=dma_kv,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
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
        sinks=sinks,
    )


@inline(.always)
def _mxint8_block_or_zero[cache_is_int8: Bool, head_dim: Int]() -> Int:
    """The op's `mx_block`: the head dim's MXINT8 block on an int8 cache, 0
    (per-tensor path, scale ring unused) on fp16. Kept behind a `comptime if`
    so an fp16 instantiation never evaluates the block's divisibility assert.
    """
    comptime if cache_is_int8:
        return mxint8_block[head_dim]()
    else:
        return 0


@inline(.always)
def _mla_decode_hmx_min_kv[n_heads: Int](batch_size: Int) -> Int:
    """Smallest cache length at which the split-barrier HMX kernel beats the HVX
    decode kernel for MLA absorbed decode with `n_heads` query heads per
    latent head, from the measured 16 x 6 x 8 sweep (`bench_fa_mla_decode`,
    both latent rows). Below it the HVX kernel wins, because the HMX kernel's
    fixed per-launch cost exceeds a whole HVX call; above it the HMX kernel
    wins, by more as the cache deepens. The per-head-count shape: at 16
    heads the HMX kernel needs about 4096 tokens of work per launch; at 32 the
    HVX kernel holds until 4096 keys at every batch; at 64 and 128 the 2-D
    partition pulls the crossover down to 1024-2048 and 512-1024 keys.
    """
    comptime if n_heads <= 16:
        return max(1024, ceildiv(4096, batch_size))
    elif n_heads <= 32:
        return 4096
    elif n_heads <= 64:
        return 1024 if batch_size >= 4 else 2048
    else:
        return 512 if batch_size >= 8 else 1024


# Cache length from which the 1-D HMX version (one head group, one stream of
# each core's key slice) beats the 2-D one; at and above it the 1-D version
# never lost, across both latent rows and both KV dtypes. 16384 is measured
# and still goes 2-D in almost every cell, so lowering the boundary there
# would cost far more than it gains in the two cells it helps: 64 heads on the
# 576-wide row, which the 512-wide row at the same head count contradicts, so
# those want a per-geometry rule rather than a lower boundary. Only 16384 to
# 32768 is unmeasured.
comptime _MLA_DECODE_1D_MIN_KV: Int = 32768

# `mla_decode_select_kernel` results.
comptime MLA_DECODE_HVX: Int = 0
comptime MLA_DECODE_HMX_2D: Int = 1
comptime MLA_DECODE_HMX_1D: Int = 2


@inline(.always)
def mla_decode_select_kernel[
    n_heads: Int, kv_is_int8: Bool = False
](batch_size: Int, max_kv: Int, max_prompt_len: Int = 1) -> Int:
    """Picks the MLA absorbed-decode kernel version for a batch: the HVX decode
    kernel below `_mla_decode_hmx_min_kv` (fp16 decode only: there is no
    int8 HVX MLA kernel, and a verify launch, `max_prompt_len > 1`, needs
    the HMX kernel), the 1-D HMX kernel version from `_MLA_DECODE_1D_MIN_KV`
    when the group is wider than one M-tile (at 32 heads or fewer the two
    HMX kernel versions are one instantiation), the 2-D HMX kernel version
    otherwise. `max_kv` is the batch's longest cache.
    """
    comptime if not kv_is_int8:
        if max_prompt_len == 1 and max_kv < _mla_decode_hmx_min_kv[n_heads](
            batch_size
        ):
            return MLA_DECODE_HVX
    comptime if ceildiv(n_heads, BM) > 1:
        if max_prompt_len > 1:
            # Verify takes the 2-D version. `bench_fa_mla_verify` measured it
            # faster than the 1-D one at every q_len 2 to 8, cache 4096 and
            # 32768, 64 and 128 heads, fp16 and int8, including where the 1-D
            # one requests half the cache traffic: its 16-way reduce over up
            # to 256 packed rows, and at 128 heads its extra passes, cost more
            # than the traffic saves.
            return MLA_DECODE_HMX_2D
        if max_kv >= _MLA_DECODE_1D_MIN_KV:
            return MLA_DECODE_HMX_1D
    return MLA_DECODE_HMX_2D


def _mla_decode_hvx_entry[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
):
    """Monomorphic entry for `compile_function`: the kernel's `dtype` is
    inferred from its arguments and cannot be bound on a bare alias."""
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        num_hvx_threads=FA_DECODE_NUM_HVX,
        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
        kv_pair_dim=1,
        out_dim=out_dim,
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


def _mla_decode_hmx_entry[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
    kv_is_int8: Bool,
    hmx_dec_head_groups: Int,
    draft_len: Int = 1,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Monomorphic entry for `compile_function` (see `_mla_decode_hvx_entry`).
    `kv_blocks` is the fp16-typed view of the cache on int8 too."""
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        kv_is_int8=kv_is_int8,
        mx_block=_mxint8_block_or_zero[kv_is_int8, head_dim](),
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=out_dim,
        hmx_dec_head_groups=hmx_dec_head_groups,
        draft_len=draft_len,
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


def mla_decode_ragged_paged_dispatch[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
    kv_is_int8: Bool = False,
](
    ctx: DeviceContext,
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    max_prompt_len: Int = 1,
) raises:
    """Launches the fastest MLA absorbed-decode kernel version for the batch.

    `max_prompt_len` is the batch's longest per-sequence query run: 1 is
    decode, up to `MLA_DECODE_MAX_SEQ_LEN` is speculative verify, which takes
    the HMX kernel with packed rows sized for that many tokens. Longer runs
    raise; choosing prefill (which needs the up-projected K and V) is the
    caller's decision, not this dispatcher's.

    One latent row per token serves as K and V (`kv_pair_dim == 1`); `out_dim`
    leading PV columns are kept. The kernel versions are comptime-distinct
    instantiations (the HMX partition sizes VTCM), chosen at runtime on the
    batch and on the batch's longest cache, taken as `max_pages_per_seq *
    page_size` (the lookup table is as wide as the longest sequence): the HVX
    decode kernel below `_mla_decode_hmx_min_kv`, the 2-D HMX kernel version
    above it, the 1-D HMX kernel version from `_MLA_DECODE_1D_MIN_KV` when the
    group is wider than one M-tile (at 32 heads or fewer the two HMX kernel
    versions are the same instantiation). An int8 cache has no HVX MLA kernel,
    so it always takes HMX.
    """
    comptime assert n_heads <= 128 and n_heads % 16 == 0, (
        "mla_decode_ragged_paged_dispatch: the selector is fitted for 16, 32,"
        " 64 and 128 heads per latent head"
    )
    if max_prompt_len > MLA_DECODE_MAX_SEQ_LEN:
        raise Error(
            "mla_decode_ragged_paged_dispatch: max_prompt_len exceeds"
            " MLA_DECODE_MAX_SEQ_LEN"
        )
    comptime two_versions = ceildiv(n_heads, BM) > 1
    var version = mla_decode_select_kernel[n_heads, kv_is_int8](
        batch_size, max_pages_per_seq * page_size, max_prompt_len
    )

    comptime if not kv_is_int8:
        if version == MLA_DECODE_HVX:
            comptime hvx_kernel = _mla_decode_hvx_entry[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                out_dim=out_dim,
                page_size=page_size,
            ]
            var compiled_hvx = ctx.compile_function[hvx_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=num_cores,
                    core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                ),
                compiled_hvx,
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
            return

    comptime if two_versions:
        if version == MLA_DECODE_HMX_1D:
            _mla_decode_hmx_launch[
                num_cores,
                n_heads,
                head_dim,
                out_dim,
                page_size,
                kv_is_int8,
                hmx_dec_head_groups=1,
            ](
                ctx,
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

    # A verify launch (the selector sends it to the 2-D version) runs the
    # instantiation sized for exactly its `max_prompt_len` draft tokens, the
    # comptime `q_seq_len` ladder of `flare_mla_decoding_dispatch`.
    comptime for s in range(2, MLA_DECODE_MAX_SEQ_LEN + 1):
        if max_prompt_len == s:
            _mla_decode_hmx_launch[
                num_cores,
                n_heads,
                head_dim,
                out_dim,
                page_size,
                kv_is_int8,
                hmx_dec_head_groups=0,
                draft_len=s,
            ](
                ctx,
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
    _mla_decode_hmx_launch[
        num_cores,
        n_heads,
        head_dim,
        out_dim,
        page_size,
        kv_is_int8,
        hmx_dec_head_groups=0,
    ](
        ctx,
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


def _mla_decode_hmx_launch[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
    kv_is_int8: Bool,
    hmx_dec_head_groups: Int,
    draft_len: Int = 1,
](
    ctx: DeviceContext,
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
) raises:
    comptime hmx_dec_kernel = _mla_decode_hmx_entry[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        out_dim=out_dim,
        page_size=page_size,
        kv_is_int8=kv_is_int8,
        hmx_dec_head_groups=hmx_dec_head_groups,
        draft_len=draft_len,
    ]
    var compiled = ctx.compile_function[hmx_dec_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores,
            core_thread_mask=UInt32(
                fa_ragged_paged_thread_mask[n_kv_heads=1]()
            ),
        ),
        compiled,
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


# ---------------------------------------------------------------------------
# Block-sparse decode dispatch (MiniMax M3 indexer): picks the engine and the
# cores per (token, KV head) unit for a launch.
#
# A launch has `units = total_rows * n_kv_heads` independent units. `g` cores
# share a unit (K/V read once, split by tile, merged by a tree of `log2 g`
# rounds) and `num_cores / g` units run at once, so a launch takes
# `ceildiv(units * g, num_cores)` waves of
# `ceildiv(live_blocks, g) + combine * log2(g)` block-times, `combine` being the
# cost of one tree round in blocks. `combine` is the only fitted constant, per
# engine, in quarter blocks so the rule stays integer: HVX 4 (1.0), HMX 7
# (1.75). Fitted on the 188 cases of `bench_fa_sparse_ab` (`GRID=0`) and checked
# on its 248 held-out cases (`GRID=1`: other batch sizes, draft counts and
# depths): its mean regret against the best measured unit size is near zero
# on both engines, far below that of always g=1 or always g=16.
# ---------------------------------------------------------------------------
comptime SPARSE_DECODE_AUTO: Int = 0
comptime SPARSE_DECODE_HVX: Int = 1
comptime SPARSE_DECODE_HMX: Int = 2

comptime _SPARSE_COMBINE_QUARTERS_HVX: Int = 4
comptime _SPARSE_COMBINE_QUARTERS_HMX: Int = 7


@inline(.always)
def sparse_decode_cores_per_unit(
    total_rows: Int,
    n_kv_heads: Int,
    live_blocks: Int,
    num_cores: Int,
    hmx: Bool,
) -> Int:
    """Cores per unit for a sparse decode launch: the smallest power of two up
    to `num_cores` with the lowest modelled cost (see the block comment above).

    Args:
        total_rows: Query rows in the launch (requests times draft tokens).
        n_kv_heads: KV heads; every row is one unit per KV head.
        live_blocks: Blocks a unit walks: the list length, or fewer on a short
            cache.
        num_cores: Cores in the launch.
        hmx: Whether the HMX engine runs the launch.
    """
    var combine = (
        _SPARSE_COMBINE_QUARTERS_HMX if hmx else _SPARSE_COMBINE_QUARTERS_HVX
    )
    var units = total_rows * n_kv_heads
    var best_g = 1
    var best_cost = 0
    var g = 1
    var rounds = 0
    while g <= num_cores:
        var cost = ceildiv(units * g, num_cores) * (
            4 * ceildiv(live_blocks, g) + combine * rounds
        )
        if g == 1 or cost < best_cost:
            best_g = g
            best_cost = cost
        g *= 2
        rounds += 1
    return best_g


def _sparse_decode_hvx_entry[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    selected_block_count: Int,
    unit_cores: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    sinks_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
    total_rows: Int,
):
    """Monomorphic entry for `compile_function` with every operand required, so
    a launch cannot leave one undelivered (a device kernel gets no defaults)."""
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=_FA_PAGED_MAX_BATCH,
        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        num_hvx_threads=FA_DECODE_NUM_HVX,
        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
        selected_block_count=selected_block_count,
        hvx_unit_cores=unit_cores,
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
        sinks=sinks_unused,
        selected_blocks=selected_blocks,
        total_rows=total_rows,
    )


def _sparse_decode_hvx_int8_entry[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    selected_block_count: Int,
    unit_cores: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    deq_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
    total_rows: Int,
):
    """`_sparse_decode_hvx_entry` for an MXINT8 cache."""
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=_FA_PAGED_MAX_BATCH,
        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        num_hvx_threads=FA_DECODE_NUM_HVX,
        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
        kv_is_mxint8=True,
        mx_block=mxint8_block[head_dim](),
        selected_block_count=selected_block_count,
        hvx_unit_cores=unit_cores,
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
        deq_unused,
        mx_scale=kv_scales,
        selected_blocks=selected_blocks,
        total_rows=total_rows,
    )


def _sparse_decode_hmx_entry[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    selected_block_count: Int,
    kv_is_int8: Bool,
    unit_cores: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    rope_cache_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    rope_scales_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    sinks_unused: Pointer[Float16, MutUnsafeAnyOrigin],
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """`_sparse_decode_hvx_entry` for the HMX decode kernel."""
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=_FA_PAGED_MAX_BATCH,
        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        kv_is_int8=kv_is_int8,
        mx_block=_mxint8_block_or_zero[kv_is_int8, head_dim](),
        fa_decode_hmx_kv_split=True,
        selected_block_count=selected_block_count,
        hmx_dec_unit_cores=unit_cores,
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
        rope_cache_unused,
        rope_scales_unused,
        sinks_unused,
        selected_blocks,
    )


def flash_attention_sparse_decode_dispatch[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    selected_block_count: Int,
    kv_is_int8: Bool = False,
    engine: Int = SPARSE_DECODE_AUTO,
    unit_cores: Int = -1,
](
    ctx: DeviceContext,
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    total_rows: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
) raises:
    """Launches block-sparse decode for the indexer's lists with the engine and
    the cores per unit the launch is fastest with.

    `selected_blocks` is int32 `[n_kv_heads, total_rows, selected_block_count]`,
    each list the row's logical 128-token block ids, best first, -1 for an
    unselected slot (anywhere in the list). A request may carry several query
    rows (draft tokens); each row is a unit of its own at position
    `cache_length + t`. GLOBAL layers only.

    The engine is HMX where the HMX decode kernel is selectable
    (`fa_decode_hmx_selected`), except one row on one KV head, where HVX's
    default distribution measured faster (`bench_fa_sparse_engines`, paired:
    HMX is faster in every other cell). `engine`
    and `unit_cores` (0 is the HVX default distribution) force a choice for a
    benchmark. The cores per unit come from `sparse_decode_cores_per_unit`.

    Raises:
        Error: For a launch the kernels cannot run: more query rows than
            `SPARSE_MAX_QUERY_ROWS`, fewer rows than requests, a batch or page
            table past the compile-time caps.
    """
    comptime assert selected_block_count > 0, "sparse decode needs lists"
    comptime assert page_size == 128, "indexer blocks are 128 tokens"
    comptime assert num_cores.is_power_of_two(), "unit sizes are powers of two"
    comptime hmx_ok = fa_decode_hmx_selected[
        num_cores, n_heads, n_kv_heads, head_dim, 0
    ]()
    comptime assert (
        engine != SPARSE_DECODE_HMX or hmx_ok
    ), "the HMX decode kernel is not selectable for this shape"
    if batch_size <= 0 or batch_size > _FA_PAGED_MAX_BATCH:
        raise Error(
            "flash_attention_sparse_decode_dispatch: batch_size=",
            batch_size,
            " is outside 1..",
            _FA_PAGED_MAX_BATCH,
        )
    if total_rows < batch_size or total_rows > SPARSE_MAX_QUERY_ROWS:
        raise Error(
            "flash_attention_sparse_decode_dispatch: total_rows=",
            total_rows,
            " must be from batch_size=",
            batch_size,
            " to SPARSE_MAX_QUERY_ROWS=",
            SPARSE_MAX_QUERY_ROWS,
        )
    if (
        max_pages_per_seq <= 0
        or max_pages_per_seq > _FA_PAGED_MAX_LUT_PAGES_PER_SEQ
    ):
        raise Error(
            "flash_attention_sparse_decode_dispatch: max_pages_per_seq=",
            max_pages_per_seq,
            " is outside 1..",
            _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        )
    # HMX unless forced otherwise, except one row on one KV head: the HVX default
    # distribution measured faster there (paired, fp16 and MXINT8).
    var use_hmx = False
    comptime if engine == SPARSE_DECODE_HMX:
        use_hmx = True
    elif engine == SPARSE_DECODE_AUTO and hmx_ok:
        use_hmx = not (total_rows == 1 and n_kv_heads == 1)
    # `max_pages_per_seq` is the table width, an upper bound on the blocks of
    # any request, so a short table bounds the list. Only HMX uses the bound:
    # on caches of 2 to 12 live blocks (`GRID=2`) it cuts the HMX rule's regret
    # but raises the HVX unit-size rule's.
    var live_blocks = selected_block_count
    if use_hmx:
        live_blocks = min(selected_block_count, max_pages_per_seq)
    var g = sparse_decode_cores_per_unit(
        total_rows, n_kv_heads, live_blocks, num_cores, use_hmx
    )
    comptime if unit_cores > 0:
        g = unit_cores
    # One row runs fastest on the HVX default distribution (paired against the
    # unit sizes on one KV head).
    var hvx_default = (not use_hmx) and total_rows == 1
    comptime if unit_cores >= 0:
        hvx_default = unit_cores == 0

    comptime if hmx_ok:
        if use_hmx:
            comptime for e in range(log2_floor(num_cores) + 1):
                comptime unit = 1 << e
                if g == unit:
                    # All cores on one unit is the default instantiation (0).
                    comptime hmx_kernel = _sparse_decode_hmx_entry[
                        num_cores=num_cores,
                        n_heads=n_heads,
                        head_dim=head_dim,
                        n_kv_heads=n_kv_heads,
                        page_size=page_size,
                        selected_block_count=selected_block_count,
                        kv_is_int8=kv_is_int8,
                        unit_cores=0 if unit == num_cores else unit,
                    ]
                    var compiled = ctx.compile_function[hmx_kernel]()
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(
                                fa_ragged_paged_thread_mask[
                                    n_kv_heads=n_kv_heads
                                ]()
                            ),
                        ),
                        compiled,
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
                        kv_scales if kv_is_int8 else kv_blocks,
                        kv_blocks,
                        kv_blocks,
                        kv_blocks,
                        selected_blocks,
                    )
                    return

    comptime for e in range(-1, log2_floor(num_cores) + 1):
        # `e == -1` is the default distribution.
        comptime unit = 0 if e < 0 else 1 << e
        if (e < 0 and hvx_default) or (
            e >= 0 and not hvx_default and g == unit
        ):
            comptime if kv_is_int8:
                comptime hvx_kernel_i8 = _sparse_decode_hvx_int8_entry[
                    num_cores=num_cores,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    n_kv_heads=n_kv_heads,
                    page_size=page_size,
                    selected_block_count=selected_block_count,
                    unit_cores=unit,
                ]
                var compiled_i8 = ctx.compile_function[hvx_kernel_i8]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                    ),
                    compiled_i8,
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
                    kv_blocks,
                    kv_scales,
                    selected_blocks,
                    total_rows,
                )
            else:
                comptime hvx_kernel = _sparse_decode_hvx_entry[
                    num_cores=num_cores,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    n_kv_heads=n_kv_heads,
                    page_size=page_size,
                    selected_block_count=selected_block_count,
                    unit_cores=unit,
                ]
                var compiled = ctx.compile_function[hvx_kernel]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                    ),
                    compiled,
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
                    kv_blocks,
                    selected_blocks,
                    total_rows,
                )
            return


comptime _UncappedKVLaunchArg[dtype: DType, dma_kv: Bool] = (
    Pointer[Scalar[dtype], MutUnsafeAnyOrigin] if dma_kv else DeferredBuffer[
        dtype
    ]
)
"""The pool as a deferred-KV or DMA-KV entry's launch argument: in DMA-KV mode
its pointer, which the launch maps as HSV39 for the entry's `DMAPointer`
parameter; in deferred-KV mode its `DeferredBuffer`."""


@inline(.always)
def _uncapped_kv_arg[
    dtype: DType,
    layout: TensorLayout,
    //,
    dma_kv: Bool,
](
    kv_blocks: TileTensor[dtype, layout, origin=MutUnsafeAnyOrigin],
) -> _UncappedKVLaunchArg[dtype, dma_kv]:
    """Returns the pool as a deferred-KV or DMA-KV entry's launch argument
    (`_UncappedKVLaunchArg`)."""
    comptime if dma_kv:
        return kv_blocks.as_unsafe_any_origin().unsafe_ptr()
    else:
        return deferred_kv_blocks(kv_blocks)


def flash_attention_ragged_paged_dispatch[
    output_dtype: DType,
    q_dtype: DType,
    cache_dtype: DType,
    output_layout: TensorLayout,
    q_layout: TensorLayout,
    kv_blocks_layout: TensorLayout,
    q_offsets_layout: TensorLayout,
    cache_lengths_layout: TensorLayout,
    kv_lookup_table_layout: TensorLayout,
    //,
    num_cores: Int,
    local_window: Int = 0,
    causal: Bool = True,
    # Cross-core multicast-KV crouton dedup on the GLOBAL fp16 prefill path
    # (engages only when `local_window == 0` and `n_kv_heads == 1`; decode
    # routes to `fa_decode_hvx_ragged_paged*` and never sees this). Default
    # False => production split-barrier path, byte-identical codegen. Only the
    # fp16 canonical caller wires this on; the int8 callers keep
    # False.
    multicast_kv: Bool = False,
    # EXPERIMENTAL: send all-decode GLOBAL fp16 launches through the
    # split-barrier HMX body (`fa_decode_hmx_kv_split`) instead of the HVX
    # decode kernel. Default `_FA_USE_HMX_DECODE` (False = production).
    use_hmx_decode: Bool = _FA_USE_HMX_DECODE,
    # Adds each head's `sinks` logit to its softmax denominator (fp16 KV,
    # split-barrier prefill and HVX decode only).
    has_sink: Bool = False,
    # int8 KV: page the scales through `kv_scales_lookup_table`.
    scales_lut: Bool = False,
    # Deferred-KV mode: pass the cache to the kernels as a `DeferredBuffer`
    # the launch maps none of, so what one launch can map does not bound the
    # pool. fp16 only; the int8, multicast and key-split variants take no
    # deferred cache.
    deferred_kv: Bool = False,
    # DMA-KV mode: the kernels take the pool as a `DMAPointer` (see
    # `KVCacheArg`). Exclusive with `deferred_kv`.
    dma_kv: Bool = False,
](
    output: TileTensor[output_dtype, output_layout, origin=MutUnsafeAnyOrigin],
    q: TileTensor[q_dtype, q_layout, origin=MutUnsafeAnyOrigin],
    kv_blocks: TileTensor[
        cache_dtype, kv_blocks_layout, origin=MutUnsafeAnyOrigin
    ],
    q_offsets: TileTensor[.uint32, q_offsets_layout, origin=MutUnsafeAnyOrigin],
    cache_lengths: TileTensor[
        .uint32, cache_lengths_layout, origin=MutUnsafeAnyOrigin
    ],
    kv_lookup_table: TileTensor[
        .uint32, kv_lookup_table_layout, origin=MutUnsafeAnyOrigin
    ],
    layer_idx: UInt32,
    scale: Float16,
    ctx: DeviceContext,
    # MXINT8 per-block-32 dequant scales (paged, head_dim -> D/32). Read only on
    # the int8 path (per-(token, head, block) absmax scale). Dangling for fp16.
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # Per-head sink logits `[n_heads]`, read only when `has_sink`.
    sinks: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # The page table of `kv_scales`, with the shape of `kv_lookup_table`. Read
    # only when `scales_lut`.
    kv_scales_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
) raises:
    comptime assert (
        output_dtype == .float16 and q_dtype == .float16
    ), "qaic attention.mha.ragged.paged: q/out fp16 only"
    comptime assert (
        cache_dtype == .float16 or cache_dtype == .int8
    ), "qaic attention.mha.ragged.paged: KV cache must be fp16 or int8"
    # int8-KV is MXINT8 per-block (`mxint8_block[D]()`): decode routes to the
    # native-widen fp8 kernel with `kv_is_mxint8=True`; prefill widens int8 ->
    # fp16 per block inside the crouton-load path. Both read per-(token, head,
    # block) scales.
    comptime cache_is_int8 = cache_dtype == DType.int8
    comptime assert (
        not scales_lut or cache_is_int8
    ), "qaic attention.mha.ragged.paged: scales_lut needs an int8 KV cache"
    comptime assert not (
        has_sink and (cache_is_int8 or use_hmx_decode or multicast_kv)
    ), (
        "qaic attention.mha.ragged.paged: attention sinks need fp16 KV, the HVX"
        " decode and the non-multicast prefill"
    )
    comptime assert not (
        deferred_kv and dma_kv
    ), "qaic attention.mha.ragged.paged: deferred_kv and dma_kv are exclusive"
    comptime if deferred_kv or dma_kv:
        comptime assert (
            not cache_is_int8
            and not use_hmx_decode
            and not multicast_kv
            and not scales_lut
            and not has_sink
        ), (
            "qaic attention.mha.ragged.paged (deferred/DMA KV): fp16 KV and"
            " the plain decode/prefill bodies only"
        )
    comptime H = q.static_shape[1]
    comptime D = q.static_shape[2]
    comptime _MX_BLOCK = _mxint8_block_or_zero[cache_is_int8, D]()
    # kv_blocks shape: [num_blocks, 2, num_layers, page_size, Hkv, head_dim]
    comptime page_size = kv_blocks.static_shape[3]
    comptime Hkv = kv_blocks.static_shape[4]

    var B = Int(q_offsets.dim[0]()) - 1
    var num_layers = Int(kv_blocks.dim[2]())
    var max_pages_per_seq = Int(kv_lookup_table.dim[1]())

    check_fa_paged_table(
        "qaic attention.mha.ragged.paged",
        B,
        max_pages_per_seq,
        fa_paged_max_batch[dma_kv],
        fa_paged_max_lut_pages_per_seq[dma_kv],
    )

    # Decode fast-path: every batch has q_len=1, D is a multiple of the
    # HVX width (64), and the kv-tile (BN_DEC_PAGED) fits inside one
    # page. Sliding-window is applied in-kernel via local_window.
    var total_S = Int(q.dim[0]())
    var all_decode = total_S == B
    comptime _DECODE_BN: Int = 128
    comptime decode_ok = (
        D % 64 == 0 and page_size >= _DECODE_BN and page_size % _DECODE_BN == 0
    )
    comptime if decode_ok:
        if all_decode:
            comptime if cache_is_int8:
                comptime if _INT8_KV_PERHEAD:
                    # PER-HEAD int8-KV decode: NATIVE scale-free widen; this
                    # kv-head's FROZEN deq folds into sf32 (K) / out_scale (V)
                    # from the resident per-head table.  `deq_table` (E4M3UZ
                    # vlut) and `mx_scale` are unused, so both are dangling.
                    # qk/out scale 1.0.  The per-head deq table reuses
                    # `kv_scales` (no new graph input).
                    comptime decode_kernel_ph = fa_decode_hvx_ragged_paged_fp8[
                        dtype=DType.float16,
                        num_cores=num_cores,
                        n_heads=H,
                        head_dim=D,
                        n_kv_heads=Hkv,
                        page_size=page_size,
                        max_batch=_FA_PAGED_MAX_BATCH,
                        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
                        local_window=local_window,
                        num_hvx_threads=FA_DECODE_NUM_HVX,
                        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                        kv_is_perhead_int8=True,
                    ]
                    var compiled_ph = ctx.compile_function[decode_kernel_ph]()
                    var kv_u8_ph = (
                        kv_blocks.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_bitcast[UInt8]()
                    )
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                        ),
                        compiled_ph,
                        q.as_unsafe_any_origin().unsafe_ptr(),
                        kv_u8_ph,
                        output.as_unsafe_any_origin().unsafe_ptr(),
                        q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                        cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                        kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                        max_pages_per_seq,
                        num_layers,
                        layer_idx,
                        B,
                        scale,
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Float32(1.0),
                        Float32(1.0),
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        kv_scales,
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                        0,
                    )
                    return
                elif _INT8_KV_PERCHAN:
                    # PER-CHANNEL int8-KV decode: native scale-free widen then a
                    # per-channel `vmpy.hf.hf` by this kv-head's FROZEN deq
                    # D-vector from the resident table (no sf32/out_scale fold
                    # -- per-channel can't fold to a scalar).  `deq_table`
                    # (E4M3UZ vlut) and `mx_scale` are unused, so both are
                    # dangling.  The per-channel deq table reuses `kv_scales`
                    # (no new graph input).
                    comptime decode_kernel_pc = fa_decode_hvx_ragged_paged_fp8[
                        dtype=DType.float16,
                        num_cores=num_cores,
                        n_heads=H,
                        head_dim=D,
                        n_kv_heads=Hkv,
                        page_size=page_size,
                        max_batch=_FA_PAGED_MAX_BATCH,
                        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
                        local_window=local_window,
                        num_hvx_threads=FA_DECODE_NUM_HVX,
                        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                        kv_is_perchan_int8=True,
                    ]
                    var compiled_pc = ctx.compile_function[decode_kernel_pc]()
                    var kv_u8_pc = (
                        kv_blocks.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_bitcast[UInt8]()
                    )
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                        ),
                        compiled_pc,
                        q.as_unsafe_any_origin().unsafe_ptr(),
                        kv_u8_pc,
                        output.as_unsafe_any_origin().unsafe_ptr(),
                        q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                        cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                        kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                        max_pages_per_seq,
                        num_layers,
                        layer_idx,
                        B,
                        scale,
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Float32(1.0),
                        Float32(1.0),
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        kv_scales,
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                        0,
                    )
                    return
                elif _INT8_KV_PERTOKEN:
                    # PER-TOKEN int8-KV decode: native scale-free widen, then
                    # this key's per-token K deq multiplies the QK score column
                    # and its V deq the softmax probability column (see the
                    # `kv_is_pertoken_int8` path in the fp8 decode kernel).  The
                    # per-(token, head) scales come through the SAME paged
                    # `kv_scales` ring as MXINT8 but with `_SB == 1` (one fp16
                    # per key).  `deq_table` (E4M3UZ vlut) is unused, so it is
                    # dangling.  qk/out scale are 1.0 (the per-key scale is
                    # applied in the columns, not folded).
                    # Enqueue is identical to the MXINT8 branch (single trailing
                    # `mx_scale`).
                    comptime decode_kernel_pt = fa_decode_hvx_ragged_paged_fp8[
                        dtype=DType.float16,
                        num_cores=num_cores,
                        n_heads=H,
                        head_dim=D,
                        n_kv_heads=Hkv,
                        page_size=page_size,
                        max_batch=_FA_PAGED_MAX_BATCH,
                        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
                        local_window=local_window,
                        num_hvx_threads=FA_DECODE_NUM_HVX,
                        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                        kv_is_pertoken_int8=True,
                        scales_lut=scales_lut,
                    ]
                    var compiled_pt = ctx.compile_function[decode_kernel_pt]()
                    var kv_u8_pt = (
                        kv_blocks.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_bitcast[UInt8]()
                    )
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                        ),
                        compiled_pt,
                        q.as_unsafe_any_origin().unsafe_ptr(),
                        kv_u8_pt,
                        output.as_unsafe_any_origin().unsafe_ptr(),
                        q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                        cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                        kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                        max_pages_per_seq,
                        num_layers,
                        layer_idx,
                        B,
                        scale,
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Float32(1.0),
                        Float32(1.0),
                        kv_scales,
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        # `selected_blocks` carries the scale page table.
                        kv_scales_lookup_table.unsafe_bitcast[Int32](),
                        0,
                    )
                    return
                else:
                    # int8-KV decode = MXINT8 per-block-32: native
                    # `vunpackb`+`vcvt.hf.h` widen then per-(token, block) scale
                    # multiply from the paged `kv_scales` buffer (DMA'd per
                    # tile).  `deq_table` (E4M3UZ vlut) is unused here, so it
                    # is dangling.  qk/out scale are 1.0 (the block scale is
                    # applied in the widen, not folded).
                    comptime decode_kernel_i8 = fa_decode_hvx_ragged_paged_fp8[
                        dtype=DType.float16,
                        num_cores=num_cores,
                        n_heads=H,
                        head_dim=D,
                        n_kv_heads=Hkv,
                        page_size=page_size,
                        max_batch=_FA_PAGED_MAX_BATCH,
                        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
                        local_window=local_window,
                        num_hvx_threads=FA_DECODE_NUM_HVX,
                        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                        kv_is_mxint8=True,
                        mx_block=_MX_BLOCK,
                        scales_lut=scales_lut,
                    ]
                    var compiled_i8 = ctx.compile_function[decode_kernel_i8]()
                    var kv_u8 = (
                        kv_blocks.as_unsafe_any_origin()
                        .unsafe_ptr()
                        .unsafe_bitcast[UInt8]()
                    )
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                        ),
                        compiled_i8,
                        q.as_unsafe_any_origin().unsafe_ptr(),
                        kv_u8,
                        output.as_unsafe_any_origin().unsafe_ptr(),
                        q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                        cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                        kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                        max_pages_per_seq,
                        num_layers,
                        layer_idx,
                        B,
                        scale,
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Float32(1.0),
                        Float32(1.0),
                        kv_scales,
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        # `selected_blocks` carries the scale page table.
                        kv_scales_lookup_table.unsafe_bitcast[Int32](),
                        0,
                    )
                    return
            else:
                comptime hmx_dec_ok = use_hmx_decode and fa_decode_hmx_selected[
                    num_cores, H, Hkv, D, local_window
                ]()
                comptime if hmx_dec_ok:
                    comptime hmx_dec_kernel = flash_attention_ragged_paged[
                        dtype=DType.float16,
                        num_cores=num_cores,
                        n_heads=H,
                        head_dim=D,
                        n_kv_heads=Hkv,
                        page_size=page_size,
                        max_batch=_FA_PAGED_MAX_BATCH,
                        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
                        local_window=local_window,
                        fa_decode_hmx_kv_split=True,
                    ]
                    # The HMX kernel runs the split-barrier body, so its launch
                    # mask is that body's, derived from the same predicate.
                    comptime hmx_dec_mask = fa_ragged_paged_thread_mask[
                        local_window=local_window,
                        n_kv_heads=Hkv,
                        multicast_kv=False,
                    ]()
                    var compiled_hmx = ctx.compile_function[hmx_dec_kernel]()
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(hmx_dec_mask),
                        ),
                        compiled_hmx,
                        q.as_unsafe_any_origin().unsafe_ptr(),
                        kv_blocks.as_unsafe_any_origin().unsafe_ptr(),
                        output.as_unsafe_any_origin().unsafe_ptr(),
                        q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                        cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                        kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                        max_pages_per_seq,
                        num_layers,
                        layer_idx,
                        B,
                        scale,
                        # fp16 has no scale operand; a registered, never-read
                        # stand-in (same idiom as the prefill launch below).
                        kv_blocks.as_unsafe_any_origin().unsafe_ptr(),
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                    )
                    return
                comptime if deferred_kv or dma_kv:
                    comptime decode_kernel_def = (
                        fa_decode_hvx_ragged_paged_deferred[
                            dtype=DType.float16,
                            num_cores=num_cores,
                            n_heads=H,
                            head_dim=D,
                            n_kv_heads=Hkv,
                            page_size=page_size,
                            max_batch=fa_paged_max_batch[dma_kv],
                            max_lut_pages_per_seq=(
                                fa_paged_max_lut_pages_per_seq[dma_kv]
                            ),
                            local_window=local_window,
                            num_hvx_threads=FA_DECODE_NUM_HVX,
                            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                            dma_kv=dma_kv,
                        ]
                    )
                    var compiled_decode_def = ctx.compile_function[
                        decode_kernel_def
                    ]()
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                        ),
                        compiled_decode_def,
                        q.as_unsafe_any_origin().unsafe_ptr(),
                        _uncapped_kv_arg[dma_kv](kv_blocks),
                        output.as_unsafe_any_origin().unsafe_ptr(),
                        q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                        cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                        kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                        max_pages_per_seq,
                        num_layers,
                        layer_idx,
                        B,
                        scale,
                        # A launch passes every declared argument; the deferred
                        # entry's trailing defaults are passed dangling.
                        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    )
                    return
                comptime decode_kernel = fa_decode_hvx_ragged_paged[
                    dtype=DType.float16,
                    num_cores=num_cores,
                    n_heads=H,
                    head_dim=D,
                    n_kv_heads=Hkv,
                    page_size=page_size,
                    max_batch=_FA_PAGED_MAX_BATCH,
                    max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
                    local_window=local_window,
                    num_hvx_threads=FA_DECODE_NUM_HVX,
                    load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                    # Dispatch wrapper defaults to False (first-iter
                    # convention). Flip once the canonical graph op exposes the
                    # attribute.
                    has_sink=has_sink,
                ]
                var compiled_decode = ctx.compile_function[decode_kernel]()
                comptime if has_sink:
                    ctx.enqueue_function(
                        NPUExecutionConfiguration(
                            num_cores=num_cores,
                            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                        ),
                        compiled_decode,
                        q.as_unsafe_any_origin().unsafe_ptr(),
                        kv_blocks.as_unsafe_any_origin().unsafe_ptr(),
                        output.as_unsafe_any_origin().unsafe_ptr(),
                        q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                        cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                        kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                        max_pages_per_seq,
                        num_layers,
                        layer_idx,
                        B,
                        scale,
                        sinks,
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                        0,
                    )
                    return
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                    ),
                    compiled_decode,
                    q.as_unsafe_any_origin().unsafe_ptr(),
                    kv_blocks.as_unsafe_any_origin().unsafe_ptr(),
                    output.as_unsafe_any_origin().unsafe_ptr(),
                    q_offsets.as_unsafe_any_origin().unsafe_ptr(),
                    cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
                    kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
                    max_pages_per_seq,
                    num_layers,
                    layer_idx,
                    B,
                    scale,
                    Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                    0,
                )
                return

    comptime _PREFILL_MASK = fa_ragged_paged_thread_mask[
        local_window=local_window, n_kv_heads=Hkv, multicast_kv=multicast_kv
    ]()

    comptime if deferred_kv or dma_kv:
        comptime prefill_kernel_def = flash_attention_ragged_paged_deferred[
            dtype=DType.float16,
            num_cores=num_cores,
            n_heads=H,
            head_dim=D,
            n_kv_heads=Hkv,
            page_size=page_size,
            max_batch=fa_paged_max_batch[dma_kv],
            max_lut_pages_per_seq=fa_paged_max_lut_pages_per_seq[dma_kv],
            local_window=local_window,
            causal=causal,
            dma_kv=dma_kv,
        ]
        var compiled_prefill_def = ctx.compile_function[prefill_kernel_def]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores, core_thread_mask=UInt32(_PREFILL_MASK)
            ),
            compiled_prefill_def,
            q.as_unsafe_any_origin().unsafe_ptr(),
            _uncapped_kv_arg[dma_kv](kv_blocks),
            output.as_unsafe_any_origin().unsafe_ptr(),
            q_offsets.as_unsafe_any_origin().unsafe_ptr(),
            cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
            kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
            max_pages_per_seq,
            num_layers,
            layer_idx,
            B,
            scale,
            # A launch passes every declared argument; the deferred entry's
            # trailing default is passed dangling.
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
        )
        return

    comptime kernel = flash_attention_ragged_paged[
        dtype=DType.float16,
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        n_kv_heads=Hkv,
        page_size=page_size,
        max_batch=_FA_PAGED_MAX_BATCH,
        max_lut_pages_per_seq=_FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        local_window=local_window,
        causal=causal,
        multicast_kv=multicast_kv,
        kv_is_int8=cache_is_int8,
        int8_dequant=_INT8_KV_DEQ if cache_is_int8 else Float32(1.0),
        # PER-HEAD / PER-CHANNEL prefill: mx_block == 0 (two-step widen) with a
        # FROZEN per-kv-head scalar (per-head) or per-channel D-vector
        # (per-channel) read from the reused `kv_scales` operand (enqueued
        # below). PER-TOKEN prefill: mx_block == D reuses the MXINT8
        # fused-crouton widen with SB == D/D == 1, so the per-block scale
        # broadcast collapses to the single per-(token, head) scale slot --
        # exactly the per-token dequant, no new prefill path.  Default stays
        # per-block MXINT8. All mutually exclusive.
        mx_block=(
            D if _INT8_KV_PERTOKEN else (
                0 if (_INT8_KV_PERHEAD or _INT8_KV_PERCHAN) else _MX_BLOCK
            )
        ),
        kv_is_perhead_int8=_INT8_KV_PERHEAD,
        kv_is_perchan_int8=_INT8_KV_PERCHAN,
        has_sink=has_sink,
        # The per-head and per-channel tables are not paged.
        scales_lut=scales_lut and not (_INT8_KV_PERHEAD or _INT8_KV_PERCHAN),
        # GC reg keeps the default (False) for now; flip after the canonical
        # graph op exposes _is_cache_length_accurate as an attribute callers
        # can set per-step (matches B200 sm100 pattern).
    ]
    var compiled = ctx.compile_function[kernel]()

    # int8-KV: the cache pointer is int8; hand the fp16-typed kernel an fp16
    # reinterpret of it (the kernel re-bitcasts to int8 for the widen). fp16
    # cache passes the pointer unchanged.
    var kv_ptr_fp16 = (
        kv_blocks.as_unsafe_any_origin().unsafe_ptr().unsafe_bitcast[Float16]()
    )
    # int8 prefill reads the real paged scales (per-block absmax / per-head
    # deq); fp16 has no scale operand, so `kv_scales` is dangling there.
    comptime if cache_is_int8:
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores, core_thread_mask=UInt32(_PREFILL_MASK)
            ),
            compiled,
            q.as_unsafe_any_origin().unsafe_ptr(),
            kv_ptr_fp16,
            output.as_unsafe_any_origin().unsafe_ptr(),
            q_offsets.as_unsafe_any_origin().unsafe_ptr(),
            cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
            kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
            max_pages_per_seq,
            num_layers,
            layer_idx,
            B,
            scale,
            kv_scales,
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            # `selected_blocks` carries the scale page table.
            kv_scales_lookup_table.unsafe_bitcast[Int32](),
            Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
        )
    elif has_sink:
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores, core_thread_mask=UInt32(_PREFILL_MASK)
            ),
            compiled,
            q.as_unsafe_any_origin().unsafe_ptr(),
            kv_ptr_fp16,
            output.as_unsafe_any_origin().unsafe_ptr(),
            q_offsets.as_unsafe_any_origin().unsafe_ptr(),
            cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
            kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
            max_pages_per_seq,
            num_layers,
            layer_idx,
            B,
            scale,
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            sinks,
            Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
        )
    else:
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores, core_thread_mask=UInt32(_PREFILL_MASK)
            ),
            compiled,
            q.as_unsafe_any_origin().unsafe_ptr(),
            kv_ptr_fp16,
            output.as_unsafe_any_origin().unsafe_ptr(),
            q_offsets.as_unsafe_any_origin().unsafe_ptr(),
            cache_lengths.as_unsafe_any_origin().unsafe_ptr(),
            kv_lookup_table.as_unsafe_any_origin().unsafe_ptr(),
            max_pages_per_seq,
            num_layers,
            layer_idx,
            B,
            scale,
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
        )


@extensibility.register("attention.mha.ragged.paged", DRAGONFLY)
struct QaicMhaRaggedPaged:
    """QAIC overlay of attention.mha.ragged.paged. The operand list must track
    monorepo's `Struct_mha_ragged_paged_scalar_args`
    (`max/kernels/src/graph_compiler/builtin_kernels/attention.mojo`) exactly,
    because MGP matches this overlay against the canonical registration by
    arity — and an operand added there is silent here until the graph fails to
    compile, so re-check it after any merge that touches the canonical op.
    fp16 KV only. Per-block int8 KV (which needs a paged scale operand) routes
    through the separate QAIC-only `attention.mha.ragged.paged.mxint8` op in
    `declarative.mojo`, or from the built-in `flash_attention_ragged` through
    the `.scaled` op below.

    `deferred_kv` passes the cache as a `DeferredBuffer` the launch maps
    none of, so the pool is not bounded by what one launch can map
    (KV_PAGE_MAP_WINDOW_BYTES per device).
    """

    @staticmethod
    def execute[
        MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
        //,
        mask_str: StaticString,
        local_window_size: Int = -1,
        deferred_kv: Bool = False,
        dma_kv: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        mha_decode_dispatch_metadata: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        mask_operands: TensorTuple[*MaskIns],
        ctx: DeviceContext,
    ) raises:
        _validate_paged_mask[mask_str, local_window_size]()
        comptime assert (
            len(MaskIns) == 0
        ), "QAIC paged attention supports no mask that reads tensors"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(
            type_of(mha_decode_dispatch_metadata), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime q_dtype = type_of(q).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(mixed_step_split).dtype == DType.uint32
        comptime assert type_of(mha_decode_dispatch_metadata).rank == 1
        comptime assert (
            type_of(mha_decode_dispatch_metadata).dtype == DType.int64
        )
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attention.mha.ragged.paged on QAIC: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            q_dtype == .float16
            and out_dtype == .float16
            and cache_dtype == .float16
        ), (
            "attention.mha.ragged.paged on QAIC: fp16 only (int8 KV ->"
            " .mxint8 or .scaled op)"
        )
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "attention.mha.ragged.paged",
        )
        # QAIC ignores GPU decode-partition hints; the NSP work scan handles
        # parallelization without them.
        _ = max_prompt_length
        _ = max_cache_length
        _ = mha_decode_dispatch_metadata
        # The NSP work scan takes the whole batch in one launch, so the
        # mixed-step split record has nothing to choose.
        _ = mixed_step_split

        # local_window_size == -1 means full causal; remap to kernel sentinel.
        comptime _local_window = (
            local_window_size if local_window_size > 0 else 0
        )
        comptime _causal = mask_str != "sliding_window_noncausal"

        # Pass scale inline as a scalar (broadcast on-device); a small device
        # buffer descriptor here triggers a QAIC completion-path hazard under
        # async submission ("Response hdr size is zero" / QS_ERROR).
        flash_attention_ragged_paged_dispatch[
            num_cores=FA_NUM_CORES,
            local_window=_local_window,
            causal=_causal,
            multicast_kv=_MC_PREFILL_ENABLED,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            pointer_tile(output.to_tile_tensor[out_dtype]()),
            pointer_tile(q.to_tile_tensor[q_dtype]()),
            pointer_tile(kv_blocks.to_tile_tensor[cache_dtype]()),
            pointer_tile(input_row_offsets.to_tile_tensor[DType.uint32]()),
            pointer_tile(cache_lengths.to_tile_tensor[DType.uint32]()),
            pointer_tile(kv_lookup_table.to_tile_tensor[DType.uint32]()),
            layer_idx,
            scale.cast[.float16](),
            ctx,
        )


@extensibility.register("attention.mha.ragged.paged.sink_weights", DRAGONFLY)
struct QaicMhaRaggedPagedSinkWeights:
    """QAIC overlay of attention.mha.ragged.paged.sink_weights: `attention.mha.ragged.paged`
    with a learned per-head logit added to every softmax denominator. Its
    operand list tracks the canonical `Struct_mha_ragged_paged_sink_weights_
    scalar_args` the same way `QaicMhaRaggedPaged` tracks its op. fp16 KV
    only.
    """

    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        sink_weights: Some[Input & Tensor],
        mha_decode_dispatch_metadata: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(sink_weights), TileTensorable)
        comptime assert conforms_to(
            type_of(mha_decode_dispatch_metadata), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime q_dtype = type_of(q).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime assert type_of(sink_weights).rank == 1
        comptime assert type_of(sink_weights).dtype == q_dtype
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(mixed_step_split).dtype == DType.uint32
        comptime assert type_of(mha_decode_dispatch_metadata).rank == 1
        comptime assert (
            type_of(mha_decode_dispatch_metadata).dtype == DType.int64
        )
        comptime if not ctx.target.is_accelerator():
            raise Error(
                (
                    "attention.mha.ragged.paged.sink_weights on QAIC:"
                    " unsupported target "
                ),
                ctx.target.device_kind_label(),
            )
        comptime assert (
            q_dtype == .float16
            and out_dtype == .float16
            and cache_dtype == .float16
        ), "attention.mha.ragged.paged.sink_weights on QAIC: fp16 only"
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "attention.mha.ragged.paged.sink_weights",
        )
        if Int(sink_weights.shape()[0].value()) != Int(q.shape()[1].value()):
            raise Error(
                (
                    "attention.mha.ragged.paged.sink_weights on QAIC:"
                    " sink_weights has "
                ),
                sink_weights.shape()[0].value(),
                " entries for ",
                q.shape()[1].value(),
                " heads",
            )
        _ = max_prompt_length
        _ = max_cache_length
        _ = mha_decode_dispatch_metadata
        _ = mixed_step_split

        comptime _local_window = (
            local_window_size if local_window_size > 0 else 0
        )

        flash_attention_ragged_paged_dispatch[
            num_cores=FA_NUM_CORES,
            local_window=_local_window,
            multicast_kv=False,
            has_sink=True,
        ](
            pointer_tile(output.to_tile_tensor[out_dtype]()),
            pointer_tile(q.to_tile_tensor[q_dtype]()),
            pointer_tile(kv_blocks.to_tile_tensor[cache_dtype]()),
            pointer_tile(input_row_offsets.to_tile_tensor[DType.uint32]()),
            pointer_tile(cache_lengths.to_tile_tensor[DType.uint32]()),
            pointer_tile(kv_lookup_table.to_tile_tensor[DType.uint32]()),
            layer_idx,
            scale.cast[.float16](),
            ctx,
            sinks=sink_weights.to_tile_tensor[q_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16]()
            .as_unsafe_any_origin(),
        )


@extensibility.register("attention.mha.ragged.paged.scaled", DRAGONFLY)
struct QaicMhaRaggedPagedScaled:
    """Per-block MXINT8 int8-KV FA read: the kernel of the built-in
    `flash_attention_ragged` over a scaled quantized cache. Same operands as
    `attention.mha.ragged.paged` plus a paged fp16 `kv_scales` buffer, its page
    stride and its lookup table (inserted after `max_cache_length`, matching
    `flatten_without_attention_dispatch_metadata`). The fp16 path keeps using
    `attention.mha.ragged.paged` above (byte-identical)."""

    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        # Paged per-(token, head, D/32) absmax dequant scales (fp16), written by
        # the rope-split-store `.scaled` op. Read per tile by the int8 widen.
        kv_scales: Some[MutableInput & Tensor],
        kv_scales_page_stride: Some[Input & Tensor],
        # Page lookup table for `kv_scales`, whose page ids can differ from
        # those of `kv_lookup_table`.
        kv_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        mha_decode_dispatch_metadata: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        _validate_paged_mask[mask_str, local_window_size]()
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(kv_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(kv_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(mha_decode_dispatch_metadata), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime q_dtype = type_of(q).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(kv_scales).dtype == DType.float16
        comptime assert type_of(kv_scales_page_stride).rank == 1
        comptime assert type_of(kv_scales_page_stride).dtype == DType.int64
        comptime assert type_of(kv_scales_lookup_table).rank == 2
        comptime assert type_of(kv_scales_lookup_table).dtype == DType.uint32
        comptime assert type_of(mha_decode_dispatch_metadata).rank == 1
        comptime assert (
            type_of(mha_decode_dispatch_metadata).dtype == DType.int64
        )
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(mixed_step_split).dtype == DType.uint32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                (
                    "attention.mha.ragged.paged.scaled on QAIC: unsupported"
                    " target "
                ),
                ctx.target.device_kind_label(),
            )
        comptime assert (
            q_dtype == .float16 and out_dtype == .float16
        ), "attention.mha.ragged.paged.scaled on QAIC: q/out fp16 only"
        comptime assert (
            cache_dtype == .int8
        ), "attention.mha.ragged.paged.scaled on QAIC: KV cache must be int8"
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "attention.mha.ragged.paged.scaled",
        )
        require_packed_pages(
            kv_scales_page_stride.to_tile_tensor[DType.int64](),
            "attention.mha.ragged.paged.scaled (kv_scales)",
        )
        _ = max_prompt_length
        _ = max_cache_length
        if Int(kv_scales_lookup_table.shape()[1].value()) != Int(
            kv_lookup_table.shape()[1].value()
        ):
            raise Error(
                "attention.mha.ragged.paged.scaled on QAIC: the kv_scales and"
                " KV lookup tables differ in width"
            )
        _ = mha_decode_dispatch_metadata
        _ = mixed_step_split

        comptime _local_window = (
            local_window_size if local_window_size > 0 else 0
        )
        comptime _causal = mask_str != "sliding_window_noncausal"

        flash_attention_ragged_paged_dispatch[
            num_cores=FA_NUM_CORES,
            local_window=_local_window,
            causal=_causal,
            scales_lut=True,
        ](
            pointer_tile(output.to_tile_tensor[out_dtype]()),
            pointer_tile(q.to_tile_tensor[q_dtype]()),
            pointer_tile(kv_blocks.to_tile_tensor[cache_dtype]()),
            pointer_tile(input_row_offsets.to_tile_tensor[DType.uint32]()),
            pointer_tile(cache_lengths.to_tile_tensor[DType.uint32]()),
            pointer_tile(kv_lookup_table.to_tile_tensor[DType.uint32]()),
            layer_idx,
            scale.cast[.float16](),
            ctx,
            kv_scales=kv_scales.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            kv_scales_lookup_table=kv_scales_lookup_table.to_tile_tensor[
                DType.uint32
            ]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
