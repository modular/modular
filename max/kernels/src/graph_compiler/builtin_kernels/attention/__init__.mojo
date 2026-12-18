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


# ===-----------------------------------------------------------------------===#
# General imports
# ===-----------------------------------------------------------------------===#

"""Registers attention graph ops (MHA, MLA, fused QKV) and dispatches them to the `nn.attention` kernels."""

from std.collections import OptionalReg
from std.builtin.device_passable import DeviceTypeEncoder
import extensibility

# ===-----------------------------------------------------------------------===#
# Kernel imports
# ===-----------------------------------------------------------------------===#

from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Coord, Idx
from layout.tile_tensor import row_major as tt_row_major
from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_config
from kv_cache.paged_sparse_kv_index_remap import (
    NoRemap,
    PagedKVRemap,
    PagedKVScaleRemap,
    SparseIndexRemap,
    paged_sparse_kv_index_remap,
    sparse_selection_rows,
)
from kv_cache.types import KVCacheStaticParams, KVCollectionT
from linalg.mx_format import MXFormat
from layout import (
    coord_to_index_list,
    DefaultEngine,
    row_major,
    RowMajorLayout,
    TensorEngine,
    TensorLayout,
    TileTensor,
    UNKNOWN_VALUE,
)
from nn.attention.cpu.mha import flash_attention as nn_flash_attention
from nn.kv_cache import (
    generic_flash_attention_kv_cache_padded,
    generic_fused_qkv_matmul_kv_cache_bshd_paged,
    generic_get_paged_cache,
    generic_get_paged_cache_with_scales,
    _scaled_cache_fp8_tail_size,
    paged_cache_rows,
)
from nn.kv_cache_ragged import (
    generic_cross_attention_kv_cache,
    generic_flare_mla_decode_kv_cache_ragged,
    generic_flare_mla_decompress_k_cache_ragged_paged,
    generic_flare_mla_prefill_kv_cache_ragged,
    generic_flare_mla_prefill_ragged_paged_plan,
    _launch_flash_attention_with_mask,
    generic_flash_attention_kv_cache_ragged,
    generic_flash_attention_kv_cache_ragged_sink,
    generic_fused_qk_rope_bshd_paged_ragged,
    generic_fused_qkv_index_matmul_kv_cache_paged_ragged,
    generic_fused_qkv_index_matmul_kv_cache_paged_ragged_scale_float4,
    generic_fused_qkv_matmul_kv_cache_paged_ragged,
    generic_fused_qkv_matmul_kv_cache_paged_ragged_bias,
    generic_fused_qkv_matmul_kv_cache_paged_ragged_scale,
    generic_fused_qkv_matmul_kv_cache_paged_ragged_scale_float4,
)
from nn.attention.gpu.mha import flash_attention, flash_attention_ragged
from nn.attention.mha_utils import (
    ImmutTileTensor1D,
    immut_tile_tensor_1d,
)
from nn.attention.gpu.mha_decode_partition_heuristic import (
    amd_sparse_mla_inplace_decode_num_partitions,
)
from nn.attention.mha_mask import MHAMask
from nn.attention.operand_masks import (
    RelativeLogitsMask as OperandRelativeLogitsMask,
)
from nn.attention.gpu.nvidia.sm100.dispatch import (
    mha_split_kv_decode_num_partitions,
)
from kv_cache.mixed_step_split import (
    MIXED_STEP_DECODE_WIDTH,
    MIXED_STEP_SPLIT_SIZE,
    MixedSplit,
    is_packed,
    read_mixed_split,
    rebase_row_offsets,
)
from nn.attention.mha_utils import (
    NonNullPointer,
    dispatch_mask,
    maybe_null_pointer,
)
from nn.attention.gpu.mla_graph import (
    AMDMLAGraph,
    LegacyNVMLAGraph,
    MLAGraphKernels,
    SM100MLAGraph,
    mla_prefill_branch_fp8,
    mla_prefill_branch_bf16,
    mla_decode_branch_fp8,
    mla_decode_branch_bf16,
    mla_graph_takes_decode_branch,
    mla_sparse_check_topk_lengths,
    mla_sparse_prefill_on_decode_kernel,
    mla_prefill_decode_graph_fp8,
    mla_prefill_decode_graph_bf16,
    mla_store_ragged_paged,
)
from nn.attention.gpu.mla_index_fp8 import (
    BlockSplitTopk,
    IndexerTopk,
    mla_indexer_ragged_float8_paged,
    mla_indexer_ragged_float8_paged_cp,
)
from nn.attention.gpu.cp_merge_topk import cp_merge_topk
from nn.attention.gpu.cp_partials import cp_merge_partials, cp_pack_partials
from nn.topk_filtered import FilteredTopk
from nn.attention.compress_windows import compress_windows_ragged_paged
from nn.attention.dsv4_attention_prep import dsv4_qkv_prep_ragged_paged
from nn.attention.indexer_score import indexer_score_ragged_paged
from nn.attention.gpu.mla_common import SparseRowLayout
from nn.attention.gpu.nvidia.sm100.mla_decode_dispatch import (
    sparse_decode_partitions_for_rows,
)
from max.runtime.tracing import Trace, TraceLevel, get_safe_task_id
from extensibility import (
    Fused,
    Input,
    Loadable,
    LoadAccess,
    MutableInput,
    Output,
    Tensor,
    TensorTuple,
    TileTensorable,
    unsafe_fused_view,
    UnsafeFusedView,
)
from std.logger import Logger
from std.memory import MutOpaquePointer
from std.sys import simd_width_of

comptime logger = Logger()


# ===-----------------------------------------------------------------------===#
from builtin_kernels.rowwise_normalization import layer_norm_warp_lane
from max.gpu import WARP_SIZE, lane_id
from max.gpu.primitives import warp
from nn.attention.gpu.mla_index_kpool import (
    kpool_append_ragged_paged,
    kpool_append_ragged_paged_knorm,
    kpool_compress_kernel,
    KPOOL_EXPAND_BLOCK_SIZE,
    KPOOL_KNORM_LANE,
    kpool_expand_topk_kernel,
    kpool_pool_store_ragged_paged,
    kpool_ring_close_kernel,
    kpool_seed_tail_kernel,
    kpool_seed_tail_knorm,
    kpool_tail_update_kernel,
)

from builtin_kernels._coords import _unsafe_str_to_coord
from .mha_dispatch import (
    _execute_mha_ragged_paged_scalar_args,
    _unmarshal_mha_decode_dispatch_metadata,
)
from nn.attention.gpu.mha import MHADecodeDispatchMetadata


comptime SM100 = (
    extensibility.ACCELERATOR
    & extensibility.CUDA
    & extensibility.arch("sm_100a")
)
"""Holds for CUDA devices with the `sm_100a` architecture."""

comptime SM103 = (
    extensibility.ACCELERATOR
    & extensibility.CUDA
    & extensibility.arch("sm_103a")
)
"""Holds for CUDA devices with the `sm_103a` architecture."""


@extensibility.register("attention.mla.kpool.expand_topk")
struct MLAKPoolExpandTopK:
    """Registers the `attention.mla.kpool.expand_topk` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        *,
        kpool: Int,
        pool_topk: Int,
        always_select_tail: Bool,
        own_group: Bool = False,
    ](
        out_indices: Some[Output & Tensor],
        pool_ids: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Turns selected pool ids back into the token positions they cover.

        The indexer selects pools; attention reads tokens. Pool `p` covers
        positions `[p * kpool, (p + 1) * kpool)`, so the selection widens from
        `pool_topk` to `pool_topk * kpool`. Each row is packed: the selected
        pools in selection order, then the tail, then `-1`, never a clamped
        valid position, which would point attention at a token the indexer did
        not choose.

        Parameters:
            kpool: Tokens per pool.
            pool_topk: Pools selected per query; the width of `pool_ids`.
            always_select_tail: Append the `kpool - 1` positions after the last
                complete pool -- the query's most recent tokens.
            own_group: Append the query's own group instead, query included:
                `kpool` columns, of which the query's offset in its group plus
                one are valid. Requires `always_select_tail`.

        Args:
            out_indices: Output `[total_seq_len, pool_topk * kpool + tail]`
                token positions, `-1` where unused.
            pool_ids: Selected pool ids `[total_seq_len, pool_topk]`.
            input_row_offsets: Token row offsets per request, `[batch + 1]`.
            cache_lengths: Cached tokens per request, `[batch]`.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(out_indices), TileTensorable)
        comptime assert conforms_to(type_of(pool_ids), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(out_indices).rank == 2
        comptime assert type_of(pool_ids).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        var out_tt = out_indices.to_tile_tensor[.int32]()
        var pool_tt = pool_ids.to_tile_tensor[.int32]()
        var iro_tt = input_row_offsets.to_tile_tensor[.uint32]()
        var clen_tt = cache_lengths.to_tile_tensor[.uint32]()

        var total_seq_len = Int(pool_ids.shape()[0].value())
        if total_seq_len == 0:
            # The architecture sets `supports_empty_batches`, so a step with
            # no tokens reaches here, and a zero-width grid is a launch error.
            # The sibling kpool registrations guard the same way.
            return

        ctx.enqueue_function[
            kpool_expand_topk_kernel[
                out_tt.LayoutType,
                out_tt.origin,
                type_of(pool_tt.as_imm()).LayoutType,
                ImmOrigin(pool_tt.origin),
                type_of(iro_tt.as_imm()).LayoutType,
                ImmOrigin(iro_tt.origin),
                type_of(clen_tt.as_imm()).LayoutType,
                out_tt.Engine,
                type_of(pool_tt.as_imm()).Engine,
                type_of(iro_tt.as_imm()).Engine,
                type_of(clen_tt.as_imm()).Engine,
                kpool,
                pool_topk,
                always_select_tail,
                own_group,
            ]
        ](
            out_tt,
            pool_tt.as_imm(),
            iro_tt.as_imm(),
            clen_tt.as_imm(),
            Int32(total_seq_len),
            execution_config=pdl_launch_config(
                grid_dim=(total_seq_len, 1, 1),
                block_dim=(KPOOL_EXPAND_BLOCK_SIZE, 1, 1),
                pdl_level=PDLLevel.ON,
            ),
        )


@extensibility.register("attention.mla.kpool.compress")
struct MLAKPoolCompress:
    """Registers the `attention.mla.kpool.compress` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
    ](
        pooled: Some[Output & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        pool_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Compresses each complete k-pool into one candidate key.

        Parameters:
            head_dim: Channels per key; also the kernel's block width.
            kpool: Tokens per pool.

        Args:
            pooled: Output `[total_pools, head_dim]` pooled keys.
            k: Layer-normed indexer keys `[total_tokens, head_dim]`.
            gate: Per-token gate scores `[total_tokens, head_dim]`.
            ape: Within-pool position embedding `[kpool, head_dim]`, float32.
            input_row_offsets: Token row offsets `[batch + 1]`.
            pool_row_offsets: Pool row offsets `[batch + 1]`.
            cache_lengths: Cached-prefix length per request `[batch]`. A pool
                covers absolute positions, so this is what places the call's
                tokens on the pool grid.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(pooled), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(pool_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(pooled).rank == 2
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(pool_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        var pooled_tt = pooled.to_tile_tensor()
        var k_tt = k.to_tile_tensor()
        var gate_tt = gate.to_tile_tensor()
        var ape_tt = ape.to_tile_tensor[.float32]()
        var iro_tt = input_row_offsets.to_tile_tensor[.uint32]()
        var pro_tt = pool_row_offsets.to_tile_tensor[.uint32]()
        var clen_tt = cache_lengths.to_tile_tensor[.uint32]()

        var total_pools = Int(pooled.shape()[0].value())
        if total_pools == 0:
            # A step can legitimately close no pool: a decode step carries one
            # token per request, and a pool needs `kpool` of them. There is
            # nothing to compress, and a zero-width grid is a launch error.
            return

        ctx.enqueue_function[
            kpool_compress_kernel[
                type_of(k).dtype,
                type_of(k_tt.as_imm()).LayoutType,
                ImmOrigin(k_tt.origin),
                type_of(gate_tt.as_imm()).LayoutType,
                ImmOrigin(gate_tt.origin),
                type_of(ape_tt.as_imm()).LayoutType,
                ImmOrigin(ape_tt.origin),
                type_of(iro_tt.as_imm()).LayoutType,
                ImmOrigin(iro_tt.origin),
                type_of(pro_tt.as_imm()).LayoutType,
                ImmOrigin(pro_tt.origin),
                type_of(clen_tt.as_imm()).LayoutType,
                pooled_tt.LayoutType,
                pooled_tt.origin,
                type_of(k_tt.as_imm()).Engine,
                type_of(gate_tt.as_imm()).Engine,
                type_of(ape_tt.as_imm()).Engine,
                type_of(iro_tt.as_imm()).Engine,
                type_of(pro_tt.as_imm()).Engine,
                type_of(clen_tt.as_imm()).Engine,
                pooled_tt.Engine,
                head_dim,
                kpool,
            ]
        ](
            pooled_tt,
            k_tt.as_imm(),
            gate_tt.as_imm(),
            ape_tt.as_imm(),
            iro_tt.as_imm(),
            pro_tt.as_imm(),
            clen_tt.as_imm(),
            execution_config=pdl_launch_config(
                grid_dim=(total_pools, 1, 1),
                block_dim=(head_dim, 1, 1),
                pdl_level=PDLLevel.ON,
            ),
        )


@extensibility.register("attention.mla.kpool.seed_tail")
struct MLAKPoolSeedTail:
    """Registers the `attention.mla.kpool.seed_tail` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
    ](
        # `tail` is a slot-indexed ring, read+written in place at
        # `slot_idx[r]`. It must be a `MutableInput` (not an `Output`) so
        # the graph binds the caller's persistent ring rather than treating
        # it as a freshly-produced output -- mirroring the `state_pool`
        # precedent in `kda.mojo`.
        tail: Some[MutableInput & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        slot_idx: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Stashes a prefill chunk's trailing tokens into the tail ring.

        Whole pools compress directly from `k`/`gate`; the tokens after the
        last complete pool are that request's in-progress pool and have
        nowhere else to go until later tokens complete it, so they seed this
        per-request ring. `attention.mla.kpool.ring_close` reads them back and
        closes the pool once it fills.

        Parameters:
            head_dim: Channels per key; also the kernel's block width.
            kpool: Tokens per pool.

        Args:
            tail: Persistent slot-indexed ring `[max_slots, 2, kpool,
                head_dim]`, mutated in place.
            k: Layer-normed indexer keys `[total_tokens, head_dim]`.
            gate: Per-token gate scores `[total_tokens, head_dim]`.
            input_row_offsets: Token row offsets per request `[batch + 1]`.
            cache_lengths: Cached tokens per request `[batch]`.
            slot_idx: Ring slot per request `[batch]`.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(tail), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(slot_idx).rank == 1
        var tail_tt = tail.to_tile_tensor()
        var k_tt = k.to_tile_tensor()
        var gate_tt = gate.to_tile_tensor()
        var iro_tt = input_row_offsets.to_tile_tensor[.uint32]()
        var clen_tt = cache_lengths.to_tile_tensor[.uint32]()
        var slot_tt = slot_idx.to_tile_tensor[.uint32]()

        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        if batch_size == 0:
            # A step can legitimately carry no requests, and a zero-width
            # grid is a launch error.
            return

        ctx.enqueue_function[
            kpool_seed_tail_kernel[
                type_of(k).dtype,
                tail_tt.LayoutType,
                tail_tt.origin,
                type_of(k_tt.as_imm()).LayoutType,
                ImmOrigin(k_tt.origin),
                type_of(gate_tt.as_imm()).LayoutType,
                ImmOrigin(gate_tt.origin),
                type_of(iro_tt.as_imm()).LayoutType,
                ImmOrigin(iro_tt.origin),
                type_of(clen_tt.as_imm()).LayoutType,
                type_of(slot_tt.as_imm()).LayoutType,
                ImmOrigin(slot_tt.origin),
                tail_tt.Engine,
                type_of(k_tt.as_imm()).Engine,
                type_of(gate_tt.as_imm()).Engine,
                type_of(iro_tt.as_imm()).Engine,
                type_of(clen_tt.as_imm()).Engine,
                type_of(slot_tt.as_imm()).Engine,
                head_dim,
                kpool,
            ]
        ](
            tail_tt,
            k_tt.as_imm(),
            gate_tt.as_imm(),
            iro_tt.as_imm(),
            clen_tt.as_imm(),
            slot_tt.as_imm(),
            Int32(batch_size),
            execution_config=pdl_launch_config(
                grid_dim=(batch_size, 1, 1),
                block_dim=(head_dim, 1, 1),
                pdl_level=PDLLevel.ON,
            ),
        )


@inline(.always)
def _kpool_normed_key_lane[
    dtype: DType, //, head_dim: Int
](
    k: Some[Loadable],
    gamma: TileTensor[dtype, ...],
    beta: TileTensor[dtype, ...],
    epsilon: Scalar[dtype],
    row: Int,
) -> SIMD[dtype, KPOOL_KNORM_LANE]:
    """Returns the calling lane's channels of key `row`, layer-normed.

    Lane `l` of the calling warp gets channels `[KPOOL_KNORM_LANE * l,
    KPOOL_KNORM_LANE * (l + 1))`, with the bits
    `mo.composite.reduce.layer_norm` stores for them. The norm holds the key
    as that kernel does (`layer_norm_warp_lane`): `head_dim / width` lanes at
    the dtype's SIMD width, each further group of lanes on the same key. A
    shuffle then hands each lane its channels. Every lane of the warp must
    call it.

    Parameters:
        dtype: The keys' dtype (inferred).
        head_dim: Channels per key, `WARP_SIZE * KPOOL_KNORM_LANE`.

    Args:
        k: The raw keys' access-enabled fused view, `[total_tokens,
            head_dim]`, in `dtype`.
        gamma: The norm's scale, `[head_dim]`.
        beta: The norm's shift, `[head_dim]`.
        epsilon: The norm's epsilon, in the keys' dtype.
        row: The key to norm.

    Returns:
        This lane's channels of the normed key.
    """
    comptime assert (
        head_dim == WARP_SIZE * KPOOL_KNORM_LANE
    ), "a key is one warp pass of KPOOL_KNORM_LANE channels a lane"
    comptime width = simd_width_of[dtype]()
    comptime lanes = head_dim // width
    comptime per_lane = width // KPOOL_KNORM_LANE
    comptime assert (
        width % KPOOL_KNORM_LANE == 0 and lanes * width == head_dim
    ), "the norm's lanes hold whole KPOOL_KNORM_LANE pieces"
    var lane = Int(lane_id())
    var col = (lane % lanes) * width
    var normed = layer_norm_warp_lane[
        width=width, warps_per_block=head_dim // WARP_SIZE, lanes=lanes
    ](
        rebind[SIMD[dtype, width]](
            k.load[width=width, element_alignment=width](Coord(row, col))
        ),
        gamma.load[width=width](Coord(col)),
        beta.load[width=width](Coord(col)),
        epsilon,
    )
    var held = warp.shuffle_idx(normed, UInt32(lane // per_lane))
    var piece = held.slice[KPOOL_KNORM_LANE]()
    comptime for j in range(1, per_lane):
        if lane % per_lane == j:
            piece = held.slice[KPOOL_KNORM_LANE, offset=j * KPOOL_KNORM_LANE]()
    return piece


@extensibility.register("attention.mla.kpool.seed_tail.knorm")
struct MLAKPoolSeedTailKNorm:
    """Registers the `attention.mla.kpool.seed_tail.knorm` graph op with the
    graph compiler.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
    ](
        # Mutated in place; see `MLAKPoolSeedTail`.
        tail: Some[MutableInput & Tensor],
        k: Some[Input & Fused & LoadAccess & Tensor],
        gate: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        slot_idx: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        k_beta: Some[Input & Tensor],
        k_epsilon: Float32,
        ctx: DeviceContext,
    ) raises:
        """Stashes a call's trailing keys, layer-normed in the kernel, and
        their gate scores in the tail ring.

        Stores what `attention.mla.kpool.seed_tail` stores given
        `layer_norm(k)`; see `kpool_seed_tail_knorm`. `k` and `gate` are fused
        inputs, so slices of one projection reach it as views.

        Parameters:
            head_dim: Channels per key; also the kernel's block width.
            kpool: Tokens per pool.

        Args:
            tail: Persistent slot-indexed ring `[max_slots, 2, kpool,
                head_dim]`, mutated in place.
            k: Raw indexer keys `[total_tokens, head_dim]`.
            gate: Per-token gate scores `[total_tokens, head_dim]`.
            input_row_offsets: Token row offsets per request `[batch + 1]`.
            cache_lengths: Cached tokens per request `[batch]`.
            slot_idx: Ring slot per request `[batch]`.
            k_gamma: The key norm's scale `[head_dim]`.
            k_beta: The key norm's shift `[head_dim]`.
            k_epsilon: The key norm's epsilon.
            ctx: Device context for GPU execution.
        """
        comptime dtype = type_of(k).dtype
        comptime assert conforms_to(type_of(tail), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_beta), TileTensorable)
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(gate).dtype == dtype
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(k_beta).rank == 1
        comptime assert conforms_to(type_of(k), UnsafeFusedView)
        comptime assert conforms_to(type_of(gate), UnsafeFusedView)
        var k_view = unsafe_fused_view(k)
        comptime assert conforms_to(type_of(k_view), Loadable)
        var gate_view = unsafe_fused_view(gate)
        comptime assert conforms_to(type_of(gate_view), Loadable)
        var gamma_tt = k_gamma.to_tile_tensor[dtype]()
        var beta_tt = k_beta.to_tile_tensor[dtype]()
        var epsilon = k_epsilon.cast[dtype]()

        @inline(.always)
        def k_norm_fn(
            row: Int,
        ) {var k_view, var gamma_tt, var beta_tt, var epsilon} -> SIMD[
            dtype, KPOOL_KNORM_LANE
        ]:
            return _kpool_normed_key_lane[head_dim=head_dim](
                k_view, gamma_tt, beta_tt, epsilon, row
            )

        @inline(.always)
        def gate_fn(row: Int, c: Int) {var gate_view} -> Scalar[dtype]:
            return rebind[Scalar[dtype]](
                gate_view.load[width=1, element_alignment=1](Coord(row, c))
            )

        kpool_seed_tail_knorm[head_dim=head_dim, kpool=kpool](
            tail.to_tile_tensor[dtype](),
            k_norm_fn,
            gate_fn,
            input_row_offsets.to_tile_tensor[.uint32]().as_imm(),
            cache_lengths.to_tile_tensor[.uint32]().as_imm(),
            slot_idx.to_tile_tensor[.uint32]().as_imm(),
            ctx,
        )


@extensibility.register("attention.mla.kpool.ring_close")
struct MLAKPoolRingClose:
    """Registers the `attention.mla.kpool.ring_close` graph op with the graph
    compiler.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
    ](
        pooled: Some[Output & Tensor],
        closed_pool: Some[Output & Tensor],
        # `tail` is only read here, but `attention.mla.kpool.seed_tail` mutates the
        # same buffer in this same step (to extend whatever pool this op
        # leaves pending), so it must stay a `MutableInput` argument to get
        # correct ordering against that writer -- mirroring how
        # `MLAIndexerRaggedFloat8Paged` above reads `k_blocks`/`k_scales`
        # through `MutableInputTensor` even though it never writes them,
        # because `kv_cache.store.paged.ragged` does.
        tail: Some[MutableInput & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        slot_idx: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Closes each request's pending tail-ring pool, ragged and
        unconditional -- see `kpool_ring_close_kernel`'s docstring for the
        pool-splitting semantics this implements.

        Parameters:
            head_dim: Channels per key; also the kernel's block width.
            kpool: Tokens per pool.

        Args:
            pooled: Output `[batch, head_dim]` pooled keys, meaningful only
                where `closed_pool` is non-negative.
            closed_pool: Output `[batch]` pool id closed this call, or -1.
            tail: Persistent slot-indexed ring `[max_slots, 2, kpool,
                head_dim]`. Read only.
            k: This call's layer-normed keys `[total_tokens, head_dim]`.
            gate: This call's gate scores `[total_tokens, head_dim]`.
            ape: Within-pool position embedding `[kpool, head_dim]`, float32.
            input_row_offsets: Token row offsets per request `[batch + 1]`.
            cache_lengths: Cached-prefix length per request `[batch]`.
            slot_idx: Ring slot per request `[batch]`.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(pooled), TileTensorable)
        comptime assert conforms_to(type_of(closed_pool), TileTensorable)
        comptime assert conforms_to(type_of(tail), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert type_of(pooled).rank == 2
        comptime assert type_of(closed_pool).rank == 1
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(slot_idx).rank == 1
        var pooled_tt = pooled.to_tile_tensor()
        var closed_tt = closed_pool.to_tile_tensor[.int32]()
        var tail_tt = tail.to_tile_tensor()
        var k_tt = k.to_tile_tensor()
        var gate_tt = gate.to_tile_tensor()
        var ape_tt = ape.to_tile_tensor[.float32]()
        var iro_tt = input_row_offsets.to_tile_tensor[.uint32]()
        var clen_tt = cache_lengths.to_tile_tensor[.uint32]()
        var slot_tt = slot_idx.to_tile_tensor[.uint32]()

        var batch_size = Int(pooled.shape()[0].value())
        if batch_size == 0:
            # A step can legitimately carry no requests, and a zero-width
            # grid is a launch error.
            return

        ctx.enqueue_function[
            kpool_ring_close_kernel[
                type_of(k).dtype,
                pooled_tt.LayoutType,
                pooled_tt.origin,
                closed_tt.LayoutType,
                closed_tt.origin,
                type_of(tail_tt.as_imm()).LayoutType,
                ImmOrigin(tail_tt.origin),
                type_of(k_tt.as_imm()).LayoutType,
                ImmOrigin(k_tt.origin),
                type_of(gate_tt.as_imm()).LayoutType,
                ImmOrigin(gate_tt.origin),
                type_of(ape_tt.as_imm()).LayoutType,
                ImmOrigin(ape_tt.origin),
                type_of(iro_tt.as_imm()).LayoutType,
                ImmOrigin(iro_tt.origin),
                type_of(clen_tt.as_imm()).LayoutType,
                type_of(slot_tt.as_imm()).LayoutType,
                ImmOrigin(slot_tt.origin),
                pooled_tt.Engine,
                closed_tt.Engine,
                type_of(tail_tt.as_imm()).Engine,
                type_of(k_tt.as_imm()).Engine,
                type_of(gate_tt.as_imm()).Engine,
                type_of(ape_tt.as_imm()).Engine,
                type_of(iro_tt.as_imm()).Engine,
                type_of(clen_tt.as_imm()).Engine,
                type_of(slot_tt.as_imm()).Engine,
                head_dim,
                kpool,
            ]
        ](
            pooled_tt,
            closed_tt,
            tail_tt.as_imm(),
            k_tt.as_imm(),
            gate_tt.as_imm(),
            ape_tt.as_imm(),
            iro_tt.as_imm(),
            clen_tt.as_imm(),
            slot_tt.as_imm(),
            Int32(batch_size),
            execution_config=pdl_launch_config(
                grid_dim=(batch_size, 1, 1),
                block_dim=(head_dim, 1, 1),
                pdl_level=PDLLevel.ON,
            ),
        )


@extensibility.register("attention.mla.kpool.append.paged")
struct MLAKPoolAppendPaged:
    """Registers the `attention.mla.kpool.append.paged` graph op with the graph
    compiler.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
        quantization_granularity: Int,
    ](
        # Read only, but `attention.mla.kpool.seed_tail` writes the ring this
        # same step and must run after this op; see `MLAKPoolRingClose`.
        tail: Some[MutableInput & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        slot_idx: Some[Input & Tensor],
        scale_ub: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        k_scales_blocks: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        """Pools, FP8-quantizes and caches every k-pool this call completes.

        One launch for what `attention.mla.kpool.ring_close`,
        `attention.mla.kpool.compress`, `quantize_dynamic_scaled_float8` and
        the paged K and K-scale stores do together; see `kpool_append_ragged_paged`.

        Parameters:
            head_dim: Channels per key; also the kernel's block width.
            kpool: Tokens per pool.
            quantization_granularity: Cache values per scale.

        Args:
            tail: Persistent slot-indexed ring `[max_slots, 2, kpool,
                head_dim]`. Read only.
            k: This call's layer-normed keys `[total_tokens, head_dim]`.
            gate: This call's gate scores `[total_tokens, head_dim]`.
            ape: Within-pool position embedding `[kpool, head_dim]`, float32.
            input_row_offsets: Token row offsets per request `[batch + 1]`.
            slot_idx: Ring slot per request `[batch]`.
            scale_ub: Upper bound on a pool's max-abs before its scale.
            kv_blocks: The pooled key cache's pages.
            page_stride: Page stride of `kv_blocks`.
            cache_lengths: Cached-prefix length per request `[batch]`.
            kv_lookup_table: Page table.
            max_prompt_length: Longest new-token count in the batch.
            max_cache_length: Longest cached prefix in the batch.
            k_scales_blocks: The pooled key cache's scale pages.
            scales_page_stride: Page stride of `k_scales_blocks`.
            k_scales_lookup_table: Scale page table.
            layer_idx: The layer's index in the cache.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(tail), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales_blocks), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(k_scales_blocks).rank == 6
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime scale_dtype = type_of(k_scales_blocks).dtype
        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime cache_head_dim = type_of(kv_blocks)._shape_types[
            5
        ].static_value
        comptime num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(kv_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(
            num_heads, cache_head_dim, is_mla
        )

        var k_collection = generic_get_paged_cache_with_scales[
            cache_dtype,
            scale_dtype,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor[cache_dtype]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(kv_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales_blocks.to_tile_tensor[scale_dtype]()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )

        kpool_append_ragged_paged[head_dim=head_dim, kpool=kpool](
            tail.to_tile_tensor[type_of(k).dtype]().as_imm(),
            k.to_tile_tensor().as_imm(),
            gate.to_tile_tensor[type_of(k).dtype]().as_imm(),
            ape.to_tile_tensor[.float32]().as_imm(),
            input_row_offsets.to_tile_tensor[.uint32]().as_imm(),
            cache_lengths.to_tile_tensor[.uint32]().as_imm(),
            slot_idx.to_tile_tensor[.uint32]().as_imm(),
            k_collection.get_key_cache(Int(layer_idx)),
            scale_ub,
            ctx,
        )


@extensibility.register("attention.mla.kpool.append.paged.knorm")
struct MLAKPoolAppendPagedKNorm:
    """Registers the `attention.mla.kpool.append.paged.knorm` graph op with the
    graph compiler.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
        quantization_granularity: Int,
    ](
        # Read only; see `MLAKPoolAppendPaged`.
        tail: Some[MutableInput & Tensor],
        k: Some[Input & Fused & LoadAccess & Tensor],
        gate: Some[Input & Fused & LoadAccess & Tensor],
        ape: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        slot_idx: Some[Input & Tensor],
        scale_ub: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        k_scales_blocks: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        k_gamma: Some[Input & Tensor],
        k_beta: Some[Input & Tensor],
        k_epsilon: Float32,
        ctx: DeviceContext,
    ) raises:
        """Pools, FP8-quantizes and caches every k-pool this call completes,
        layer-norming the raw keys in the kernel.

        Writes the bytes `attention.mla.kpool.append.paged` writes given
        `layer_norm(k)`; see `kpool_append_ragged_paged_knorm`. `k` and `gate`
        are fused inputs, so slices of one projection reach it as views.

        Parameters:
            head_dim: Channels per key; also the kernel's block width.
            kpool: Tokens per pool.
            quantization_granularity: Cache values per scale.

        Args:
            tail: Persistent slot-indexed ring `[max_slots, 2, kpool,
                head_dim]`. Read only.
            k: This call's raw keys `[total_tokens, head_dim]`.
            gate: This call's gate scores `[total_tokens, head_dim]`.
            ape: Within-pool position embedding `[kpool, head_dim]`, float32.
            input_row_offsets: Token row offsets per request `[batch + 1]`.
            slot_idx: Ring slot per request `[batch]`.
            scale_ub: Upper bound on a pool's max-abs before its scale.
            kv_blocks: The pooled key cache's pages.
            page_stride: Page stride of `kv_blocks`.
            cache_lengths: Cached-prefix length per request `[batch]`.
            kv_lookup_table: Page table.
            max_prompt_length: Longest new-token count in the batch.
            max_cache_length: Longest cached prefix in the batch.
            k_scales_blocks: The pooled key cache's scale pages.
            scales_page_stride: Page stride of `k_scales_blocks`.
            k_scales_lookup_table: Scale page table.
            layer_idx: The layer's index in the cache.
            k_gamma: The key norm's scale `[head_dim]`.
            k_beta: The key norm's shift `[head_dim]`.
            k_epsilon: The key norm's epsilon.
            ctx: Device context for GPU execution.
        """
        comptime dtype = type_of(k).dtype
        comptime assert conforms_to(type_of(tail), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_beta), TileTensorable)
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(gate).dtype == dtype
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(k_beta).rank == 1
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales_blocks), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(k_scales_blocks).rank == 6
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime scale_dtype = type_of(k_scales_blocks).dtype
        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime cache_head_dim = type_of(kv_blocks)._shape_types[
            5
        ].static_value
        comptime num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(kv_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(
            num_heads, cache_head_dim, is_mla
        )

        var k_collection = generic_get_paged_cache_with_scales[
            cache_dtype,
            scale_dtype,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor[cache_dtype]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(kv_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales_blocks.to_tile_tensor[scale_dtype]()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )

        comptime assert conforms_to(type_of(k), UnsafeFusedView)
        comptime assert conforms_to(type_of(gate), UnsafeFusedView)
        var k_view = unsafe_fused_view(k)
        comptime assert conforms_to(type_of(k_view), Loadable)
        var gate_view = unsafe_fused_view(gate)
        comptime assert conforms_to(type_of(gate_view), Loadable)
        var gamma_tt = k_gamma.to_tile_tensor[dtype]()
        var beta_tt = k_beta.to_tile_tensor[dtype]()
        var epsilon = k_epsilon.cast[dtype]()

        @inline(.always)
        def k_norm_fn(
            row: Int,
        ) {var k_view, var gamma_tt, var beta_tt, var epsilon} -> SIMD[
            dtype, KPOOL_KNORM_LANE
        ]:
            return _kpool_normed_key_lane[head_dim=head_dim](
                k_view, gamma_tt, beta_tt, epsilon, row
            )

        @inline(.always)
        def gate_fn(row: Int, c: Int) {var gate_view} -> Scalar[dtype]:
            return rebind[Scalar[dtype]](
                gate_view.load[width=1, element_alignment=1](Coord(row, c))
            )

        kpool_append_ragged_paged_knorm[head_dim=head_dim, kpool=kpool](
            tail.to_tile_tensor[dtype]().as_imm(),
            k_norm_fn,
            gate_fn,
            ape.to_tile_tensor[.float32]().as_imm(),
            input_row_offsets.to_tile_tensor[.uint32]().as_imm(),
            cache_lengths.to_tile_tensor[.uint32]().as_imm(),
            slot_idx.to_tile_tensor[.uint32]().as_imm(),
            k_collection.get_key_cache(Int(layer_idx)),
            scale_ub,
            Int(k.shape()[0].value()),
            ctx,
        )


@extensibility.register("attention.mla.kpool.pool_store.paged")
struct MLAKPoolPoolStorePaged:
    """Registers the `attention.mla.kpool.pool_store.paged` graph op with the
    graph compiler.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
        rope_dim: Int,
        quantization_granularity: Int,
    ](
        k: Some[Input & Tensor],
        w_value: Some[Input & Tensor],
        w_gate: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        norm_gamma: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        norm_eps: Float32,
        scale_ub: Float32,
        key_blocks: Some[MutableInput & Tensor],
        key_page_stride: Some[Input & Tensor],
        key_cache_lengths: Some[Input & Tensor],
        key_lookup_table: Some[Input & Tensor],
        key_max_prompt_length: Some[Input & Tensor],
        key_max_cache_length: Some[Input & Tensor],
        key_layer_idx: UInt32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        k_scales_blocks: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        """Pools, norms, ropes and FP8-caches every k-pool this call completes.

        One launch for the Hy4-flash indexer's pooling: the fp32 value and gate
        projections, the softmax pool, the key RMSNorm, the rotary embedding at
        the group's first token, and the FP8 store with a float32 scale. See
        `kpool_pool_store_ragged_paged`.

        Parameters:
            head_dim: Channels per key; also the kernel's block width.
            kpool: Tokens per pool.
            rope_dim: Trailing channels that get rotary embedding.
            quantization_granularity: Cache values per scale.

        Args:
            k: This call's normalized token keys `[total_tokens, head_dim]`.
            w_value: Value projection `[head_dim, head_dim]`, float32.
            w_gate: Gate projection `[head_dim, head_dim]`, float32.
            ape: Within-pool position embedding `[kpool, head_dim]`, float32.
            norm_gamma: RMSNorm scale `[head_dim]`, float32.
            freqs_cis: Rotary table `[max_position, rope_dim]`, cosine and sine
                interleaved.
            input_row_offsets: Token row offsets per request `[batch + 1]`.
            norm_eps: Epsilon of the RMSNorm.
            scale_ub: Upper bound on a pool's max-abs before its scale.
            key_blocks: The token-key leaf's pages.
            key_page_stride: Page stride of `key_blocks`.
            key_cache_lengths: Cached-prefix length per request `[batch]`.
            key_lookup_table: Page table of the token-key leaf.
            key_max_prompt_length: Longest new-token count in the batch.
            key_max_cache_length: Longest cached prefix in the batch.
            key_layer_idx: The layer's index in the token-key leaf.
            kv_blocks: The pooled key cache's pages.
            page_stride: Page stride of `kv_blocks`.
            cache_lengths: Cached-prefix length per request `[batch]`.
            kv_lookup_table: Page table.
            max_prompt_length: Longest new-token count in the batch.
            max_cache_length: Longest cached prefix in the batch.
            k_scales_blocks: The pooled key cache's scale pages.
            scales_page_stride: Page stride of `k_scales_blocks`.
            k_scales_lookup_table: Scale page table.
            layer_idx: The layer's index in the pooled key cache.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(w_value), TileTensorable)
        comptime assert conforms_to(type_of(w_gate), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(key_blocks), TileTensorable)
        comptime assert conforms_to(type_of(key_page_stride), TileTensorable)
        comptime assert conforms_to(type_of(key_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(key_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(key_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(key_max_cache_length), TileTensorable
        )
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales_blocks), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(k).rank == 2
        comptime assert type_of(w_value).rank == 2
        comptime assert type_of(w_gate).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(norm_gamma).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(key_blocks).rank == 6
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(k_scales_blocks).rank == 6

        if Int(k.shape()[0].value()) == 0:
            # A step with no tokens reaches here, and a zero-width grid is a
            # launch error.
            return

        comptime key_dtype = type_of(key_blocks).dtype
        comptime key_kv_params = KVCacheStaticParams(
            type_of(key_blocks)._shape_types[4].static_value,
            type_of(key_blocks)._shape_types[5].static_value,
            type_of(key_blocks)._shape_types[1].static_value == 1,
        )
        var key_collection = generic_get_paged_cache[
            key_dtype,
            key_kv_params,
            type_of(key_blocks)._shape_types[3].static_value,
        ](
            _mut_pointer_tile(key_blocks.to_tile_tensor[key_dtype]()),
            _imm_pointer_tile(key_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(key_cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(key_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(key_max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(key_max_cache_length.to_tile_tensor[.uint32]()),
        )

        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime scale_dtype = type_of(k_scales_blocks).dtype
        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime cache_head_dim = type_of(kv_blocks)._shape_types[
            5
        ].static_value
        comptime num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(kv_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(
            num_heads, cache_head_dim, is_mla
        )
        var pool_collection = generic_get_paged_cache_with_scales[
            cache_dtype,
            scale_dtype,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor[cache_dtype]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(kv_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales_blocks.to_tile_tensor[scale_dtype]()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )

        kpool_pool_store_ragged_paged[
            head_dim=head_dim, kpool=kpool, rope_dim=rope_dim
        ](
            k.to_tile_tensor().as_imm(),
            w_value.to_tile_tensor[.float32]().as_imm(),
            w_gate.to_tile_tensor[.float32]().as_imm(),
            ape.to_tile_tensor[.float32]().as_imm(),
            norm_gamma.to_tile_tensor[.float32]().as_imm(),
            freqs_cis.to_tile_tensor().as_imm(),
            input_row_offsets.to_tile_tensor[.uint32]().as_imm(),
            cache_lengths.to_tile_tensor[.uint32]().as_imm(),
            key_collection.get_key_cache(Int(key_layer_idx)),
            pool_collection.get_key_cache(Int(layer_idx)),
            norm_eps,
            scale_ub,
            ctx,
        )


struct _RebasedRemap[R: SparseIndexRemap](SparseIndexRemap):
    """Rebases a remap's batch entries to a split view's rows.

    A view's kernels resolve a position against entry `b` of the view,
    while the tables a remap reads hold the whole batch, so `b` needs the
    view's first row.
    """

    comptime device_type: AnyType = Self
    """Device-side type alias; the struct is trivially device-passable."""

    comptime enabled = Self.R.enabled
    """Whether `store` writes anything, as the wrapped remap does."""

    var remap: Self.R
    """The whole-batch remap, its output at the view's first token."""
    var first_row: Int32
    """The view's first row in the batch."""

    @inline(.always)
    def __init__(out self, remap: Self.R, first_row: Int):
        """Creates the view's remap.

        Args:
            remap: The whole-batch remap, its output at the view's first
                token.
            first_row: The view's first row in the batch.
        """
        self.remap = remap
        self.first_row = Int32(first_row)

    @inline(.always)
    def offset(self, slots: Int) -> Self:
        """Returns this remap with the wrapped output advanced by `slots`.

        Args:
            slots: Flat slots to advance by.

        Returns:
            The advanced remap.
        """
        return Self(self.remap.offset(slots), Int(self.first_row))

    @inline(.always)
    def store(self, idx: Int, batch: Int, logical: Int32):
        """Writes slot `idx` for the batch row the wrapped remap names.

        Args:
            idx: Flat output slot.
            batch: Batch entry within the view.
            logical: The slot's logical token position, or `-1`.
        """
        self.remap.store(idx, batch + Int(self.first_row), logical)

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)


@inline(.always)
def _split_record_pointer(
    record: TileTensor[mut=False, DType.uint32, address_space=.generic, ...],
) -> ImmPointer[UInt32, ImmAnyOrigin]:
    """Returns the host pointer the split ops read the record through."""
    return record.unsafe_ptr().as_imm().unsafe_origin_cast[ImmAnyOrigin]()


@inline(.always)
def _mla_indexer_ragged_float8_paged_execute[
    R: SparseIndexRemap,
    Topk: IndexerTopk = BlockSplitTopk[],
    //,
    *,
    num_heads: Int,
    depth: Int,
    k: Int,
    quantization_granularity: Int,
    mask_str: StaticString,
    kpool: Int,
    write_logical: Bool,
    own_group: Bool = False,
](
    output_indices: TileTensor[
        mut=True, DType.int32, address_space=.generic, ...
    ],
    q: TileTensor[mut=False, DType.float8_e4m3fn, address_space=.generic, ...],
    qs: TileTensor[mut=False, DType.float32, address_space=.generic, ...],
    input_row_offsets: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    k_blocks: TileTensor[
        mut=True, DType.float8_e4m3fn, address_space=.generic, ...
    ],
    page_stride: TileTensor[
        mut=False, DType.int64, address_space=.generic, ...
    ],
    k_cache_lengths: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    k_lookup_table: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    k_max_prompt_length: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    k_max_cache_length: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    k_scales: TileTensor[mut=True, DType.float32, address_space=.generic, ...],
    scales_page_stride: TileTensor[
        mut=False, DType.int64, address_space=.generic, ...
    ],
    # The scales collection stores both lookup tables under one origin.
    k_scales_lookup_table: TileTensor[
        mut=False,
        DType.uint32,
        _,
        k_lookup_table.origin,
        address_space=.generic,
        ...,
    ],
    layer_idx: UInt32,
    remap: R,
    ctx: DeviceContext,
    mixed_step_split: Optional[ImmPointer[UInt32, ImmAnyOrigin]] = None,
) raises:
    """Shared body of the indexer ops.

    `remap` is the optional second output; `Topk` is the top-k dispatch,
    which the op's registration picks. `mixed_step_split` is the KV cache's
    split record, a host `uint32[MIXED_STEP_SPLIT_SIZE]`: a valid split runs
    the two views, and any other record keeps the whole-batch run.
    """
    comptime assert output_indices.rank == 2
    comptime assert q.rank == 3
    comptime assert qs.rank == 2
    comptime assert input_row_offsets.rank == 1
    comptime assert k_blocks.rank == 6
    comptime assert page_stride.rank == 1
    comptime assert k_cache_lengths.rank == 1
    comptime assert k_lookup_table.rank == 2
    comptime assert k_max_prompt_length.rank == 1
    comptime assert k_max_cache_length.rank == 1
    comptime assert k_scales.rank == 6
    comptime assert scales_page_stride.rank == 1
    comptime assert k_scales_lookup_table.rank == 2
    # Extract cache parameters from block shapes
    comptime page_size = k_blocks.static_shape[3]
    comptime head_dim = k_blocks.static_shape[5]
    comptime k_num_heads = k_blocks.static_shape[4]
    comptime is_mla = k_blocks.static_shape[1] == 1
    comptime kv_params = KVCacheStaticParams(k_num_heads, head_dim, is_mla)
    comptime assert quantization_granularity >= depth, (
        "quantization_granularity must be >= depth for MLA (one scale per"
        " token per head)"
    )

    # K cache with scales (k_s values are stored in k_collection.scales). The
    # builder takes pointer-backed tiles; a non-pointer storage policy aborts
    # here at run time.
    var k_collection = generic_get_paged_cache_with_scales[
        DType.float8_e4m3fn,
        DType.float32,
        kv_params,
        page_size,
        quantization_granularity,
    ](
        _mut_pointer_tile(k_blocks),
        _imm_pointer_tile(page_stride),
        _imm_pointer_tile(k_cache_lengths),
        _imm_pointer_tile(k_lookup_table),
        _imm_pointer_tile(k_max_prompt_length),
        _imm_pointer_tile(k_max_cache_length),
        _mut_pointer_tile(k_scales),
        _imm_pointer_tile(scales_page_stride),
        _imm_pointer_tile(k_scales_lookup_table),
    )

    # The split cuts only query rows, and a pooled row's pool ids are its own
    # request's, so pooled arms split too.
    comptime if ctx.target.is_nvidia_gpu() or ctx.target.is_amd_gpu():
        if case .some(record) = mixed_step_split:
            var batch = Int(input_row_offsets.dim[0]()) - 1
            var max_q_len = Int(k_collection.max_seq_length)
            if max_q_len > MIXED_STEP_DECODE_WIDTH:
                # The record's layout is the host array's, so a view of it
                # needs no caller layout check.
                var split_args = TileTensor(
                    record, tt_row_major(MIXED_STEP_SPLIT_SIZE)
                )
                if case .some(split) = read_mixed_split(
                    split_args,
                    batch,
                    Int(q.dim[0]()),
                    max_q_len,
                    Int(k_collection.max_cache_length),
                ):
                    if (
                        is_packed(q)
                        and is_packed(qs)
                        and is_packed(output_indices)
                        and is_packed(input_row_offsets)
                        and is_packed(k_cache_lengths)
                        and is_packed(k_lookup_table)
                        and is_packed(k_scales)
                        and is_packed(k_scales_lookup_table)
                    ):
                        var row_offsets = (
                            input_row_offsets.unsafe_ptr()
                            .unsafe_mut_cast[True]()
                            .unsafe_origin_cast[MutAnyOrigin]()
                        )
                        for view_idx in range(2):
                            var view = (
                                split.tail if view_idx == 1 else split.head
                            )
                            var view_row_offsets = row_offsets
                            var rebased: Optional[DeviceBuffer[.uint32]] = None
                            if view.first_row != 0:
                                var rebased_buf = rebase_row_offsets[
                                    with_cache_offsets=False
                                ](row_offsets, row_offsets, batch, view, ctx)
                                view_row_offsets = (
                                    rebased_buf.unsafe_ptr().unsafe_origin_cast[
                                        MutAnyOrigin
                                    ]()
                                )
                                rebased = rebased_buf^
                            mla_indexer_ragged_float8_paged[
                                DType.float8_e4m3fn,
                                type_of(k_collection),
                                num_heads,
                                depth,
                                k,
                                mask_str,
                                kpool=kpool,
                                write_logical=write_logical,
                                Topk=Topk,
                                own_group=own_group,
                            ](
                                _mut_pointer_tile(
                                    TileTensor(
                                        output_indices.unsafe_ptr().unsafe_offset(
                                            view.first_token * k
                                        ),
                                        tt_row_major(view.tokens, Idx[k]),
                                    )
                                ),
                                _imm_pointer_tile(
                                    TileTensor(
                                        q.unsafe_ptr().unsafe_offset(
                                            view.first_token * num_heads * depth
                                        ),
                                        tt_row_major(
                                            view.tokens,
                                            Idx[num_heads],
                                            Idx[depth],
                                        ),
                                    )
                                ),
                                _imm_pointer_tile(
                                    TileTensor(
                                        qs.unsafe_ptr().unsafe_offset(
                                            view.first_token * num_heads
                                        ),
                                        tt_row_major(
                                            view.tokens, Idx[num_heads]
                                        ),
                                    )
                                ),
                                _imm_pointer_tile(
                                    TileTensor(
                                        view_row_offsets,
                                        tt_row_major(view.rows + 1),
                                    )
                                ),
                                k_collection.rows_view(
                                    view.first_row,
                                    view.rows,
                                    UInt32(view.max_q_len),
                                    UInt32(view.max_cache_len),
                                ),
                                layer_idx,
                                ctx,
                                _RebasedRemap(
                                    remap.offset(view.first_token * k),
                                    view.first_row,
                                ),
                            )
                            _ = rebased^
                        return

    mla_indexer_ragged_float8_paged[
        DType.float8_e4m3fn,
        type_of(k_collection),
        num_heads,
        depth,
        k,
        mask_str,
        kpool=kpool,
        write_logical=write_logical,
        Topk=Topk,
        own_group=own_group,
    ](
        _mut_pointer_tile(output_indices),
        _imm_pointer_tile(q),
        _imm_pointer_tile(qs),
        _imm_pointer_tile(input_row_offsets),
        k_collection,
        layer_idx,
        ctx,
        remap,
    )


@extensibility.register("attention.mla.indexer.ragged.float8.paged")
struct MLAIndexerRaggedFloat8Paged:
    """Registers the `attention.mla.indexer.ragged.float8.paged` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        *,
        num_heads: Int,
        depth: Int,
        k: Int,
        quantization_granularity: Int,
        mask_str: StaticString,
        kpool: Int = 1,
        deterministic: Bool = True,
        own_group: Bool = False,
    ](
        output_indices: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        k_cache_lengths: Some[Input & Tensor],
        k_lookup_table: Some[Input & Tensor],
        k_max_prompt_length: Some[Input & Tensor],
        k_max_cache_length: Some[Input & Tensor],
        k_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        # Resolves a request's scale pages. Pass `k_lookup_table` itself when
        # the scales share the values' block-id space; pass a distinct table
        # when they are paged independently.
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Compute FP8 attention scores and return top-k key indices per token.

        This kernel is designed for Multi-head Latent Attention (MLA) architectures.
        It computes FP8 matmul between queries and cached keys (with scales), applies
        masking, and returns the indices of the top-k highest-scoring keys per token.
        Scores are aggregated (summed) across all attention heads.

        Parameters:
            num_heads: Number of query attention heads (must be 128).
            depth: Head dimension (must be 128).
            k: Number of top indices to return per token.
            quantization_granularity: Quantization granularity for the K cache.
            mask_str: Mask type - either MaskName.NULL (no mask) or MaskName.CAUSAL.
            kpool: Tokens per pooled cache row. `1` scores one row per token;
                `k > 1` scores one pooled key per `kpool` consecutive tokens,
                so the K cache holds pooled keys and `k` counts pools.
            deterministic: Whether the top-k must place the same columns in
                the same slots on every launch (defaults to `True`). A
                consumer that sums over the slots in order, like the sparse
                MLA softmax, is then bit-reproducible too.
            own_group: Whether the pool the query's last visible token falls
                in is withheld from the candidates (`kpool > 1`). For a
                caller that appends the query's own group itself.

        Args:
            output_indices: Output tensor [total_seq_len, top_k] containing
                top-k key indices per token. Invalid positions (where there are
                fewer than top_k valid keys) are filled with -1.
            q: Query tensor [total_seq_len, num_heads, depth] in FP8.
            qs: Query scales [total_seq_len, num_heads] in float32.
            input_row_offsets: Ragged row offsets [batch_size + 1] for queries.
            k_blocks: Paged K cache blocks [num_blocks, 1, num_layers, page_size,
                num_heads, head_size] in FP8.
            page_stride: Page-to-page distance in elements; -1 when packed.
            k_cache_lengths: Cache lengths [batch_size] - number of cached tokens
                per sequence.
            k_lookup_table: Page lookup table [batch_size, pages_per_seq] mapping
                sequence pages to block indices.
            k_max_prompt_length: Max prompt (query) length scalar tensor [1].
            k_max_cache_length: Max cache length scalar tensor [1].
            k_scales: K scale blocks matching k_blocks shape with scale values.
            scales_page_stride: The same, for the scales leaf.
            k_scales_lookup_table: Page lookup table for the scale blocks
                [batch_size, pages_per_seq]. Equal to `k_lookup_table` when the
                scales share the values' block-id space.
            layer_idx: Layer index for retrieving the correct cache layer.
            mixed_step_split: The KV cache's split record; zeros keep the
                whole-batch route.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(output_indices), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(k_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(k_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(type_of(k_max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert type_of(output_indices).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(k_cache_lengths).rank == 1
        comptime assert type_of(k_lookup_table).rank == 2
        comptime assert type_of(k_max_prompt_length).rank == 1
        comptime assert type_of(k_max_cache_length).rank == 1
        comptime assert type_of(k_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime assert type_of(mixed_step_split).rank == 1
        _mla_indexer_ragged_float8_paged_execute[
            Topk=BlockSplitTopk[deterministic],
            num_heads=num_heads,
            depth=depth,
            k=k,
            quantization_granularity=quantization_granularity,
            mask_str=mask_str,
            kpool=kpool,
            write_logical=True,
            own_group=own_group,
        ](
            output_indices.to_tile_tensor[.int32](),
            q.to_tile_tensor[.float8_e4m3fn](),
            qs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            k_blocks.to_tile_tensor[.float8_e4m3fn](),
            page_stride.to_tile_tensor[.int64](),
            k_cache_lengths.to_tile_tensor[.uint32](),
            k_lookup_table.to_tile_tensor[.uint32](),
            k_max_prompt_length.to_tile_tensor[.uint32](),
            k_max_cache_length.to_tile_tensor[.uint32](),
            k_scales.to_tile_tensor[.float32](),
            scales_page_stride.to_tile_tensor[.int64](),
            k_scales_lookup_table.to_tile_tensor[.uint32](),
            layer_idx,
            NoRemap(),
            ctx,
            _split_record_pointer(mixed_step_split.to_tile_tensor[.uint32]()),
        )


@extensibility.register("attention.mla.indexer.ragged.float8.paged.remap")
struct MLAIndexerRaggedFloat8PagedRemap:
    """Registers the `attention.mla.indexer.ragged.float8.paged.remap` graph op.

    `attention.mla.indexer.ragged.float8.paged` plus a second output: each selected
    position's physical row in the MLA cache, exactly what
    `paged_sparse_kv_index_remap` would compute from the logical output. A
    sparse MLA op given it skips that remap.
    """

    @staticmethod
    def execute[
        *,
        num_heads: Int,
        depth: Int,
        k: Int,
        quantization_granularity: Int,
        mask_str: StaticString,
        write_logical: Bool = False,
        deterministic: Bool = True,
    ](
        output_indices: Some[Output & Tensor],
        physical_indices: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        k_cache_lengths: Some[Input & Tensor],
        k_lookup_table: Some[Input & Tensor],
        k_max_prompt_length: Some[Input & Tensor],
        k_max_cache_length: Some[Input & Tensor],
        k_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        mla_kv_blocks: Some[MutableInput & Tensor],
        mla_lookup_table: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Computes top-k key positions and their physical MLA cache rows.

        Parameters:
            num_heads: Number of query attention heads.
            depth: Head dimension.
            k: Number of top indices to return per token.
            quantization_granularity: Quantization granularity for the K cache.
            mask_str: Mask type - either MaskName.NULL or MaskName.CAUSAL.
            write_logical: Whether to write `output_indices` (defaults to
                `False`). With `False` only the physical rows are written, and
                `output_indices` may have no rows.
            deterministic: Whether the top-k must place the same columns in
                the same slots on every launch (defaults to `True`).

        Args:
            output_indices: Logical top-k key positions `[total_seq_len, k]`,
                `-1` past a token's candidates.
            physical_indices: Physical MLA cache row of each `output_indices`
                slot, `block_id * page_size + offset`, `-1` where the
                position is `-1` or its page is unmapped.
            q: Query tensor [total_seq_len, num_heads, depth] in FP8.
            qs: Query scales [total_seq_len, num_heads] in float32.
            input_row_offsets: Ragged row offsets [batch_size + 1] for queries.
            k_blocks: Paged indexer K cache blocks in FP8.
            page_stride: Page-to-page distance in elements; -1 when packed.
            k_cache_lengths: Cache lengths [batch_size].
            k_lookup_table: Indexer cache page lookup table.
            k_max_prompt_length: Max prompt (query) length scalar tensor [1].
            k_max_cache_length: Max cache length scalar tensor [1].
            k_scales: K scale blocks matching k_blocks shape with scale values.
            scales_page_stride: The same, for the scales leaf.
            k_scales_lookup_table: Page lookup table for the scale blocks.
            layer_idx: Layer index for retrieving the correct cache layer.
            mla_kv_blocks: The MLA cache's blocks; their page count is the
                invalid block id and their page size the remap's.
            mla_lookup_table: The MLA cache's page lookup table
                `[batch_size, pages_per_seq]`.
            mixed_step_split: The KV cache's split record; zeros keep the
                whole-batch route.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(output_indices), TileTensorable)
        comptime assert conforms_to(type_of(physical_indices), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(k_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(k_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(type_of(k_max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(mla_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(mla_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert type_of(output_indices).rank == 2
        comptime assert type_of(physical_indices).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(k_cache_lengths).rank == 1
        comptime assert type_of(k_lookup_table).rank == 2
        comptime assert type_of(k_max_prompt_length).rank == 1
        comptime assert type_of(k_max_cache_length).rank == 1
        comptime assert type_of(k_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime assert type_of(mla_kv_blocks).rank == 6
        comptime assert type_of(mla_lookup_table).rank == 2
        comptime assert type_of(mixed_step_split).rank == 1
        comptime mla_page_size = type_of(mla_kv_blocks)._shape_types[
            3
        ].static_value
        # The remap reads the index tables through their flat pointers; a
        # non-pointer storage policy aborts here at run time.
        var remap = PagedKVRemap[mla_page_size](
            physical_indices.to_tile_tensor[.int32]().unsafe_ptr(),
            mla_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(mla_lookup_table.shape()[1].value()),
            Int(mla_lookup_table.shape()[0].value()),
            UInt32(Int(mla_kv_blocks.shape()[0].value())),
        )
        _mla_indexer_ragged_float8_paged_execute[
            Topk=BlockSplitTopk[deterministic],
            num_heads=num_heads,
            depth=depth,
            k=k,
            quantization_granularity=quantization_granularity,
            mask_str=mask_str,
            kpool=1,
            write_logical=write_logical,
        ](
            output_indices.to_tile_tensor[.int32](),
            q.to_tile_tensor[.float8_e4m3fn](),
            qs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            k_blocks.to_tile_tensor[.float8_e4m3fn](),
            page_stride.to_tile_tensor[.int64](),
            k_cache_lengths.to_tile_tensor[.uint32](),
            k_lookup_table.to_tile_tensor[.uint32](),
            k_max_prompt_length.to_tile_tensor[.uint32](),
            k_max_cache_length.to_tile_tensor[.uint32](),
            k_scales.to_tile_tensor[.float32](),
            scales_page_stride.to_tile_tensor[.int64](),
            k_scales_lookup_table.to_tile_tensor[.uint32](),
            layer_idx,
            remap,
            ctx,
            _split_record_pointer(mixed_step_split.to_tile_tensor[.uint32]()),
        )


@extensibility.register(
    "attention.mla.indexer.ragged.float8.paged.remap.filtered"
)
struct MLAIndexerRaggedFloat8PagedRemapFiltered:
    """Registers the `attention.mla.indexer.ragged.float8.paged.remap.filtered` graph op.

    `attention.mla.indexer.ragged.float8.paged.remap` with the filtered top-k
    select (`nn.topk_filtered.FilteredTopk`): bounded rows that fill the GPU
    keep only the columns at or above a sampled bound before the exact
    select. Same operands, parameters and outputs. Hy4's indexer calls it at
    every step; other score windows keep the shared select.
    """

    @staticmethod
    def execute[
        *,
        num_heads: Int,
        depth: Int,
        k: Int,
        quantization_granularity: Int,
        mask_str: StaticString,
        write_logical: Bool = False,
    ](
        output_indices: Some[Output & Tensor],
        physical_indices: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        k_cache_lengths: Some[Input & Tensor],
        k_lookup_table: Some[Input & Tensor],
        k_max_prompt_length: Some[Input & Tensor],
        k_max_cache_length: Some[Input & Tensor],
        k_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        mla_kv_blocks: Some[MutableInput & Tensor],
        mla_lookup_table: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Computes top-k key positions and their physical MLA cache rows.

        Parameters:
            num_heads: Number of query attention heads.
            depth: Head dimension.
            k: Number of top indices to return per token.
            quantization_granularity: Quantization granularity for the K cache.
            mask_str: Mask type - either MaskName.NULL or MaskName.CAUSAL.
            write_logical: Whether to write `output_indices` (defaults to
                `False`). With `False` only the physical rows are written, and
                `output_indices` may have no rows.

        Args:
            output_indices: Logical top-k key positions `[total_seq_len, k]`,
                `-1` past a token's candidates.
            physical_indices: Physical MLA cache row of each `output_indices`
                slot, `block_id * page_size + offset`, `-1` where the
                position is `-1` or its page is unmapped.
            q: Query tensor [total_seq_len, num_heads, depth] in FP8.
            qs: Query scales [total_seq_len, num_heads] in float32.
            input_row_offsets: Ragged row offsets [batch_size + 1] for queries.
            k_blocks: Paged indexer K cache blocks in FP8.
            page_stride: Page-to-page distance in elements; -1 when packed.
            k_cache_lengths: Cache lengths [batch_size].
            k_lookup_table: Indexer cache page lookup table.
            k_max_prompt_length: Max prompt (query) length scalar tensor [1].
            k_max_cache_length: Max cache length scalar tensor [1].
            k_scales: K scale blocks matching k_blocks shape with scale values.
            scales_page_stride: The same, for the scales leaf.
            k_scales_lookup_table: Page lookup table for the scale blocks.
            layer_idx: Layer index for retrieving the correct cache layer.
            mla_kv_blocks: The MLA cache's blocks; their page count is the
                invalid block id and their page size the remap's.
            mla_lookup_table: The MLA cache's page lookup table
                `[batch_size, pages_per_seq]`.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(output_indices), TileTensorable)
        comptime assert conforms_to(type_of(physical_indices), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(k_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(k_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(type_of(k_max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(mla_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(mla_lookup_table), TileTensorable)
        comptime assert type_of(output_indices).rank == 2
        comptime assert type_of(physical_indices).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(k_cache_lengths).rank == 1
        comptime assert type_of(k_lookup_table).rank == 2
        comptime assert type_of(k_max_prompt_length).rank == 1
        comptime assert type_of(k_max_cache_length).rank == 1
        comptime assert type_of(k_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime assert type_of(mla_kv_blocks).rank == 6
        comptime assert type_of(mla_lookup_table).rank == 2
        comptime mla_page_size = type_of(mla_kv_blocks)._shape_types[
            3
        ].static_value
        # The remap reads the index tables through their flat pointers; a
        # non-pointer storage policy aborts here at run time.
        var remap = PagedKVRemap[mla_page_size](
            physical_indices.to_tile_tensor[.int32]().unsafe_ptr(),
            mla_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(mla_lookup_table.shape()[1].value()),
            Int(mla_lookup_table.shape()[0].value()),
            UInt32(Int(mla_kv_blocks.shape()[0].value())),
        )
        _mla_indexer_ragged_float8_paged_execute[
            Topk=FilteredTopk,
            num_heads=num_heads,
            depth=depth,
            k=k,
            quantization_granularity=quantization_granularity,
            mask_str=mask_str,
            kpool=1,
            write_logical=write_logical,
        ](
            output_indices.to_tile_tensor[.int32](),
            q.to_tile_tensor[.float8_e4m3fn](),
            qs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            k_blocks.to_tile_tensor[.float8_e4m3fn](),
            page_stride.to_tile_tensor[.int64](),
            k_cache_lengths.to_tile_tensor[.uint32](),
            k_lookup_table.to_tile_tensor[.uint32](),
            k_max_prompt_length.to_tile_tensor[.uint32](),
            k_max_cache_length.to_tile_tensor[.uint32](),
            k_scales.to_tile_tensor[.float32](),
            scales_page_stride.to_tile_tensor[.int64](),
            k_scales_lookup_table.to_tile_tensor[.uint32](),
            layer_idx,
            remap,
            ctx,
        )


@inline(.always)
def _mla_indexer_ragged_cp_body[
    R: SparseIndexRemap,
    KCollectionT: KVCollectionT & Deinitable,
    Topk: IndexerTopk = BlockSplitTopk[],
    //,
    *,
    num_heads: Int,
    depth: Int,
    k: Int,
    mask_str: StaticString,
    dcp_size: Int,
    dcp_interleave: Int,
    write_logical: Bool,
](
    output_indices: TileTensor[
        mut=True, DType.int32, address_space=.generic, ...
    ],
    scores: TileTensor[mut=True, DType.bfloat16, address_space=.generic, ...],
    q: TileTensor[mut=False, DType.float8_e4m3fn, address_space=.generic, ...],
    qs: TileTensor[mut=False, DType.float32, address_space=.generic, ...],
    input_row_offsets: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    k_collection: KCollectionT,
    layer_idx: UInt32,
    remap: R,
    cp_rank: ImmPointer[Int32, _],
    mixed_step_split: ImmPointer[UInt32, ImmAnyOrigin],
    ctx: DeviceContext,
) raises:
    """Shared body of the two CP indexer ops.

    `remap` is the registration's remap; `mixed_step_split` is the KV
    cache's split record, a host `uint32[MIXED_STEP_SPLIT_SIZE]`: a valid
    split runs the two views, and any other record keeps the whole-batch
    run.
    """
    comptime assert output_indices.rank == 2
    comptime assert scores.rank == 2
    comptime assert q.rank == 3
    comptime assert qs.rank == 2
    comptime assert input_row_offsets.rank == 1
    comptime if ctx.target.is_nvidia_gpu():
        # The trait hides the collection's max-length fields; the key
        # cache's accessors return the values the kernel sizes its grid from.
        var batch = Int(input_row_offsets.dim[0]()) - 1
        var k_cache = k_collection.get_key_cache(Int(layer_idx))
        var max_q_len = Int(k_cache.max_prompt_length())
        var max_cache_len = Int(k_cache.max_context_length())
        # The SM100 FP8 scorer is the only backend, so the split is an
        # NVIDIA route; other targets keep the whole-batch launch.
        if max_q_len > MIXED_STEP_DECODE_WIDTH:
            # The record's layout is the host array's, so a view of it
            # needs no caller layout check.
            var split_args = TileTensor(
                mixed_step_split, tt_row_major(MIXED_STEP_SPLIT_SIZE)
            )
            if case .some(split) = read_mixed_split(
                split_args,
                batch,
                Int(q.dim[0]()),
                max_q_len,
                max_cache_len,
            ):
                if (
                    is_packed(q)
                    and is_packed(qs)
                    and is_packed(output_indices)
                    and is_packed(scores)
                    and is_packed(input_row_offsets)
                ):
                    var row_offsets = (
                        input_row_offsets.unsafe_ptr()
                        .unsafe_mut_cast[True]()
                        .unsafe_origin_cast[MutAnyOrigin]()
                    )
                    for view_idx in range(2):
                        var view = split.tail if view_idx == 1 else split.head
                        var view_row_offsets = row_offsets
                        var rebased: Optional[DeviceBuffer[.uint32]] = None
                        if view.first_row != 0:
                            var rebased_buf = rebase_row_offsets[
                                with_cache_offsets=False
                            ](row_offsets, row_offsets, batch, view, ctx)
                            view_row_offsets = (
                                rebased_buf.unsafe_ptr().unsafe_origin_cast[
                                    MutAnyOrigin
                                ]()
                            )
                            rebased = rebased_buf^
                        mla_indexer_ragged_float8_paged_cp[
                            DType.float8_e4m3fn,
                            type_of(k_collection),
                            num_heads,
                            depth,
                            k,
                            mask_str,
                            dcp_size,
                            dcp_interleave,
                            write_logical=write_logical,
                            Topk=Topk,
                        ](
                            _mut_pointer_tile(
                                TileTensor(
                                    output_indices.unsafe_ptr().unsafe_offset(
                                        view.first_token * k
                                    ),
                                    tt_row_major(view.tokens, Idx[k]),
                                )
                            ),
                            _mut_pointer_tile(
                                TileTensor(
                                    scores.unsafe_ptr().unsafe_offset(
                                        view.first_token * k
                                    ),
                                    tt_row_major(view.tokens, Idx[k]),
                                )
                            ),
                            _imm_pointer_tile(
                                TileTensor(
                                    q.unsafe_ptr().unsafe_offset(
                                        view.first_token * num_heads * depth
                                    ),
                                    tt_row_major(
                                        view.tokens,
                                        Idx[num_heads],
                                        Idx[depth],
                                    ),
                                )
                            ),
                            _imm_pointer_tile(
                                TileTensor(
                                    qs.unsafe_ptr().unsafe_offset(
                                        view.first_token * num_heads
                                    ),
                                    tt_row_major(view.tokens, Idx[num_heads]),
                                )
                            ),
                            _imm_pointer_tile(
                                TileTensor(
                                    view_row_offsets,
                                    tt_row_major(view.rows + 1),
                                )
                            ),
                            k_collection.rows_view(
                                view.first_row,
                                view.rows,
                                UInt32(view.max_q_len),
                                UInt32(view.max_cache_len),
                            ),
                            layer_idx,
                            ctx,
                            _RebasedRemap(
                                remap.offset(view.first_token * k),
                                view.first_row,
                            ),
                            cp_rank,
                        )
                        _ = rebased^
                    return

    mla_indexer_ragged_float8_paged_cp[
        DType.float8_e4m3fn,
        type_of(k_collection),
        num_heads,
        depth,
        k,
        mask_str,
        dcp_size,
        dcp_interleave,
        write_logical=write_logical,
        Topk=Topk,
    ](
        _mut_pointer_tile(output_indices),
        _mut_pointer_tile(scores),
        _imm_pointer_tile(q),
        _imm_pointer_tile(qs),
        _imm_pointer_tile(input_row_offsets),
        k_collection,
        layer_idx,
        ctx,
        remap,
        cp_rank,
    )


@extensibility.register("attention.mla.indexer.ragged.float8.paged.remap.cp")
struct MLAIndexerRaggedFloat8PagedRemapCP:
    """Registers the `attention.mla.indexer.ragged.float8.paged.remap.cp` graph op.

    `attention.mla.indexer.ragged.float8.paged.remap` for one rank of a decode
    context-parallel (DCP) group. The rank's caches hold only the positions it
    owns, at their local slots (`kv_cache.context_parallel`), behind the
    group's shared lookup tables and global cache lengths. The op selects the
    top-k of those local slots, returns their physical rows, and also returns
    their scores, which the group all-gathers for `attention.mla.cp_merge_topk`.
    """

    @staticmethod
    def execute[
        *,
        num_heads: Int,
        depth: Int,
        k: Int,
        quantization_granularity: Int,
        mask_str: StaticString,
        dcp_size: Int,
        dcp_interleave: Int,
        write_logical: Bool = False,
    ](
        output_indices: Some[Output & Tensor],
        physical_indices: Some[Output & Tensor],
        scores: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        k_cache_lengths: Some[Input & Tensor],
        k_lookup_table: Some[Input & Tensor],
        k_max_prompt_length: Some[Input & Tensor],
        k_max_cache_length: Some[Input & Tensor],
        k_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        mla_kv_blocks: Some[MutableInput & Tensor],
        mla_lookup_table: Some[Input & Tensor],
        dcp_rank: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Selects this rank's local top-k physical rows and their scores.

        Parameters:
            num_heads: Number of query attention heads.
            depth: Head dimension.
            k: Number of local slots to select per token.
            quantization_granularity: Quantization granularity for the K cache.
            mask_str: Mask type - either MaskName.NULL or MaskName.CAUSAL.
            dcp_size: Ranks in the decode context-parallel group.
            dcp_interleave: Consecutive positions a rank owns in turn.
            write_logical: Whether to write `output_indices`, the selected
                local slots (defaults to `False`, which allows no rows).

        Args:
            output_indices: Selected local slots `[total_seq_len, k]`.
            physical_indices: Physical MLA cache row of each selection
                `[total_seq_len, k]`, `-1` past a token's local candidates.
            scores: Each selection's bf16 score `[total_seq_len, k]`, `-inf`
                past a token's local candidates.
            q: Query tensor [total_seq_len, num_heads, depth] in FP8.
            qs: Query scales [total_seq_len, num_heads] in float32.
            input_row_offsets: Ragged row offsets [batch_size + 1] for queries.
            k_blocks: This rank's paged indexer K cache blocks in FP8.
            page_stride: Page-to-page distance in elements; -1 when packed.
            k_cache_lengths: Global cache lengths [batch_size].
            k_lookup_table: Indexer cache page lookup table.
            k_max_prompt_length: Max prompt (query) length scalar tensor [1].
            k_max_cache_length: Global max cache length scalar tensor [1].
            k_scales: K scale blocks matching k_blocks shape with scale values.
            scales_page_stride: The same, for the scales leaf.
            k_scales_lookup_table: Page lookup table for the scale blocks.
            layer_idx: Layer index for retrieving the correct cache layer.
            mla_kv_blocks: This rank's MLA cache blocks.
            mla_lookup_table: The MLA cache's page lookup table
                `[batch_size, pages_per_seq]`.
            dcp_rank: This rank in `[0, dcp_size)`, int32 `[1]` on the device.
            mixed_step_split: The KV cache's split record; zeros keep the
                whole-batch route.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(output_indices), TileTensorable)
        comptime assert conforms_to(type_of(physical_indices), TileTensorable)
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(k_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(k_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(type_of(k_max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(mla_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert conforms_to(type_of(mla_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(dcp_rank), TileTensorable)
        comptime assert type_of(output_indices).rank == 2
        comptime assert type_of(physical_indices).rank == 2
        comptime assert type_of(scores).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(mla_kv_blocks).rank == 6
        comptime assert type_of(mla_lookup_table).rank == 2
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(dcp_rank).rank == 1
        comptime page_size = type_of(k_blocks)._shape_types[3].static_value
        comptime head_dim = type_of(k_blocks)._shape_types[5].static_value
        comptime k_num_heads = type_of(k_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(k_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(k_num_heads, head_dim, is_mla)
        comptime mla_page_size = type_of(mla_kv_blocks)._shape_types[
            3
        ].static_value
        var k_collection = generic_get_paged_cache_with_scales[
            DType.float8_e4m3fn,
            DType.float32,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(k_blocks.to_tile_tensor[.float8_e4m3fn]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(k_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(k_max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(k_max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales.to_tile_tensor[.float32]()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )
        # The remap reads the index tables through their flat pointers; a
        # non-pointer storage policy aborts here at run time.
        var remap = PagedKVRemap[mla_page_size](
            physical_indices.to_tile_tensor[.int32]().unsafe_ptr(),
            mla_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(mla_lookup_table.shape()[1].value()),
            Int(mla_lookup_table.shape()[0].value()),
            UInt32(Int(mla_kv_blocks.shape()[0].value())),
        )
        _mla_indexer_ragged_cp_body[
            num_heads=num_heads,
            depth=depth,
            k=k,
            mask_str=mask_str,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
            write_logical=write_logical,
        ](
            output_indices.to_tile_tensor[.int32](),
            scores.to_tile_tensor[.bfloat16](),
            q.to_tile_tensor[.float8_e4m3fn](),
            qs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            k_collection,
            layer_idx,
            remap,
            dcp_rank.to_tile_tensor[.int32]().unsafe_ptr().as_imm(),
            _split_record_pointer(mixed_step_split.to_tile_tensor[.uint32]()),
            ctx,
        )


@extensibility.register(
    "attention.mla.indexer.ragged.float8.paged.remap.cp.nvfp4"
)
struct MLAIndexerRaggedFloat8PagedRemapCPNVFP4:
    """Registers the `attention.mla.indexer.ragged.float8.paged.remap.cp.nvfp4` graph op.

    `attention.mla.indexer.ragged.float8.paged.remap.cp` for an NVFP4 MLA
    cache, whose scales are paged apart from its values. As in
    `attention.mla.indexer.ragged.float8.paged.remap.nvfp4`, each row of
    `physical_indices` is `2 * k` wide: the selected local slots' physical
    rows in the values, then their rows in the scale pool, both resolved
    through the group's shared lookup tables at the rank's local slot. Feed
    the rows and the scores to `attention.mla.cp_merge_topk` with
    `halves = 2`.
    """

    @staticmethod
    def execute[
        *,
        num_heads: Int,
        depth: Int,
        k: Int,
        quantization_granularity: Int,
        mask_str: StaticString,
        dcp_size: Int,
        dcp_interleave: Int,
        write_logical: Bool = False,
        deterministic: Bool = True,
    ](
        output_indices: Some[Output & Tensor],
        physical_indices: Some[Output & Tensor],
        scores: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        k_cache_lengths: Some[Input & Tensor],
        k_lookup_table: Some[Input & Tensor],
        k_max_prompt_length: Some[Input & Tensor],
        k_max_cache_length: Some[Input & Tensor],
        k_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        mla_kv_blocks: Some[MutableInput & Tensor],
        mla_lookup_table: Some[Input & Tensor],
        mla_kv_scales: Some[MutableInput & Tensor],
        mla_scales_page_stride: Some[Input & Tensor],
        mla_scales_lookup_table: Some[Input & Tensor],
        dcp_rank: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Selects this rank's local top-k value and scale rows, with scores.

        Parameters:
            num_heads: Number of query attention heads.
            depth: Head dimension.
            k: Number of local slots to select per token.
            quantization_granularity: Quantization granularity for the K cache.
            mask_str: Mask type - either MaskName.NULL or MaskName.CAUSAL.
            dcp_size: Ranks in the decode context-parallel group.
            dcp_interleave: Consecutive positions a rank owns in turn.
            write_logical: Whether to write `output_indices`, the selected
                local slots (defaults to `False`, which allows no rows).
            deterministic: Whether the top-k must place the same columns in
                the same slots on every launch (defaults to `True`).

        Args:
            output_indices: Selected local slots `[total_seq_len, k]`.
            physical_indices: `[total_seq_len, 2 * k]`. Columns `[0, k)` are
                each selection's physical MLA cache row, columns `[k, 2 * k)`
                its row in the MLA scale pool; `-1` past a token's local
                candidates or where a page is unmapped.
            scores: Each selection's bf16 score `[total_seq_len, k]`, `-inf`
                past a token's local candidates.
            q: Query tensor [total_seq_len, num_heads, depth] in FP8.
            qs: Query scales [total_seq_len, num_heads] in float32.
            input_row_offsets: Ragged row offsets [batch_size + 1] for queries.
            k_blocks: This rank's paged indexer K cache blocks in FP8.
            page_stride: Page-to-page distance in elements; -1 when packed.
            k_cache_lengths: Global cache lengths [batch_size].
            k_lookup_table: Indexer cache page lookup table.
            k_max_prompt_length: Max prompt (query) length scalar tensor [1].
            k_max_cache_length: Global max cache length scalar tensor [1].
            k_scales: K scale blocks matching k_blocks shape with scale values.
            scales_page_stride: The same, for the scales leaf.
            k_scales_lookup_table: Page lookup table for the scale blocks.
            layer_idx: Layer index for retrieving the correct cache layer.
            mla_kv_blocks: This rank's MLA cache blocks; their page count is
                the invalid block id and their page size the remap's.
            mla_lookup_table: The MLA cache's page lookup table
                `[batch_size, pages_per_seq]`.
            mla_kv_scales: This rank's MLA scale blocks; their page count is
                the invalid scale block id.
            mla_scales_page_stride: Page-to-page distance of `mla_kv_scales`
                in elements; -1 when packed.
            mla_scales_lookup_table: The MLA cache's scales page lookup table
                `[batch_size, pages_per_seq]`.
            dcp_rank: This rank in `[0, dcp_size)`, int32 `[1]` on the device.
            mixed_step_split: The KV cache's split record; zeros keep the
                whole-batch route.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(output_indices), TileTensorable)
        comptime assert conforms_to(type_of(physical_indices), TileTensorable)
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(k_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(k_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(type_of(k_max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(mla_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(mla_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(mla_kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(mla_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(mla_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(dcp_rank), TileTensorable)
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert type_of(output_indices).rank == 2
        comptime assert type_of(physical_indices).rank == 2
        comptime assert type_of(scores).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(mla_kv_blocks).rank == 6
        comptime assert type_of(mla_lookup_table).rank == 2
        comptime assert type_of(mla_kv_scales).rank == 6
        comptime assert type_of(mla_kv_scales).dtype == DType.float8_e4m3fn
        comptime assert type_of(mla_scales_page_stride).rank == 1
        comptime assert type_of(mla_scales_lookup_table).rank == 2
        comptime assert type_of(dcp_rank).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime page_size = type_of(k_blocks)._shape_types[3].static_value
        comptime head_dim = type_of(k_blocks)._shape_types[5].static_value
        comptime k_num_heads = type_of(k_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(k_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(k_num_heads, head_dim, is_mla)
        comptime mla_page_size = type_of(mla_kv_blocks)._shape_types[
            3
        ].static_value
        var k_collection = generic_get_paged_cache_with_scales[
            DType.float8_e4m3fn,
            DType.float32,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(k_blocks.to_tile_tensor[.float8_e4m3fn]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(k_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(k_max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(k_max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales.to_tile_tensor[.float32]()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )
        # The scale pool's blocks sit a page stride apart, which is
        # `rows_per_block` rows of `heads * scales_per_row` elements.
        var mla_kv_scales_tile = mla_kv_scales.to_tile_tensor()
        var scales_row_elems = Int(mla_kv_scales_tile.dim[4]()) * Int(
            mla_kv_scales_tile.dim[5]()
        )
        var scales_page_elems = Int(
            mla_scales_page_stride.to_tile_tensor[.int64]()
            .as_imm()
            .load[width=1](Coord(0))
        )
        if scales_page_elems < 0:
            scales_page_elems = scales_row_elems
            for i in range(1, 4):
                scales_page_elems *= Int(mla_kv_scales_tile.dim(i))
        # The remap reads the index tables through their flat pointers; a
        # non-pointer storage policy aborts here at run time. Its logical
        # input is the rank's local slot, which the shared tables page like a
        # position.
        var remap = PagedKVScaleRemap[mla_page_size, k](
            physical_indices.to_tile_tensor[.int32]().unsafe_ptr(),
            mla_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            mla_scales_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(mla_lookup_table.shape()[1].value()),
            Int(mla_scales_lookup_table.shape()[1].value()),
            Int(mla_lookup_table.shape()[0].value()),
            UInt32(Int(mla_kv_blocks.shape()[0].value())),
            UInt32(Int(mla_kv_scales.shape()[0].value())),
            scales_page_elems // scales_row_elems,
        )
        _mla_indexer_ragged_cp_body[
            num_heads=num_heads,
            depth=depth,
            k=k,
            mask_str=mask_str,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
            write_logical=write_logical,
            Topk=BlockSplitTopk[deterministic],
        ](
            output_indices.to_tile_tensor[.int32](),
            scores.to_tile_tensor[.bfloat16](),
            q.to_tile_tensor[.float8_e4m3fn](),
            qs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            k_collection,
            layer_idx,
            remap,
            dcp_rank.to_tile_tensor[.int32]().unsafe_ptr().as_imm(),
            _split_record_pointer(mixed_step_split.to_tile_tensor[.uint32]()),
            ctx,
        )


@extensibility.register("attention.mla.cp_merge_topk")
struct MLACPMergeTopk:
    """Registers the `attention.mla.cp_merge_topk` graph op.

    Merges a decode context-parallel group's local indexer selections (see
    `attention.mla.indexer.ragged.float8.paged.remap.cp`) into the group's top-k and
    keeps this rank's share, compacted to the front of each row. With
    `halves = 2` (an NVFP4 MLA cache, see
    `attention.mla.indexer.ragged.float8.paged.remap.cp.nvfp4`) each row is the
    selections' value rows then their scale-pool rows, and both halves are
    compacted the same way.

    The result is the packed selection the sparse attention layers consume
    (`split_selection`): one `[T, halves * k + 1]` matrix whose first
    `halves * k` columns hold the kept rows, then `-1`, and whose last column
    holds the count. Writing it directly from the kernel saves the concat
    (and its copies) that packing the rows and the count separately would
    cost.
    """

    @staticmethod
    def execute[
        *,
        dcp_size: Int,
        k: Int,
        halves: Int = 1,
    ](
        selection: Some[Output & Tensor],
        local_rows: Some[Input & Tensor],
        scores: Some[Input & Tensor],
        dcp_rank: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Keeps this rank's selections that are in the group's top-k.

        Parameters:
            dcp_size: Ranks in the decode context-parallel group.
            k: Selections per token, on each rank and after the merge.
            halves: Rows per selection: 1, or 2 for a value row and its
                scale-pool row `k` columns later (defaults to 1).

        Args:
            selection: `[T, halves * k + 1]` int32 this rank's packed
                selection: the kept rows, compacted to the front, then `-1`,
                with `halves = 2` their scale rows following at column `k`,
                and the count in the last column.
            local_rows: `[T, halves * k]` int32 this rank's local selections.
            scores: `[T, dcp_size * k]` bf16 every rank's selection scores,
                rank-major, `-inf` for padding.
            dcp_rank: This rank in `[0, dcp_size)`, int32 `[1]` on the device.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(selection), TileTensorable)
        comptime assert conforms_to(type_of(local_rows), TileTensorable)
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime assert conforms_to(type_of(dcp_rank), TileTensorable)
        comptime assert type_of(selection).rank == 2
        comptime assert type_of(local_rows).rank == 2
        comptime assert type_of(scores).rank == 2
        comptime assert type_of(dcp_rank).rank == 1
        cp_merge_topk[dcp_size, k, halves](
            _mut_pointer_tile(selection.to_tile_tensor[.int32]()),
            _imm_pointer_tile(local_rows.to_tile_tensor[.int32]()),
            _imm_pointer_tile(scores.to_tile_tensor[.bfloat16]()),
            dcp_rank.to_tile_tensor[.int32]().unsafe_ptr().as_imm(),
            ctx,
        )


@extensibility.register("attention.mla.cp_pack_partials")
struct MLACPPackPartials:
    """Registers the `attention.mla.cp_pack_partials` graph op.

    Packs one rank's partial attention output and per-head LSE into one
    chunk per destination rank of its decode context-parallel group, for the
    group's packed all-to-all merge: chunk `r` holds destination `r`'s heads
    as `[D + lanes, h]` rows, the output's `D` features then the LSE lanes,
    each row one value per head. A bfloat16 output carries each float32 LSE
    as three bfloat16 lanes (`lanes = 3`), a float32 output as itself
    (`lanes = 1`). An LSE of `-inf` (a rank with no keys) is clamped to
    `-1e30` so the lanes stay finite and the rank's merge weight is 0.
    """

    @staticmethod
    def execute[
        *,
        dcp_size: Int,
        lanes: Int,
        dtype: DType,
    ](
        packed: Some[Output & Tensor],
        output: Some[Input & Tensor],
        lse: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Packs one rank's partials per destination rank.

        Parameters:
            dcp_size: Ranks in the decode context-parallel group.
            lanes: LSE lanes per head: 3 beside a bfloat16 output, 1 beside
                a float32 one.
            dtype: The output's dtype, bfloat16 or float32.

        Args:
            packed: `[T, dcp_size, (D + lanes) * H / dcp_size]` the packed
                partials, in `dtype`.
            output: `[T, H, D]` the partial attention output, in `dtype`.
            lse: `[T, H]` float32 the per-head base-2 LSE.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(lse), TileTensorable)
        comptime assert type_of(packed).rank == 3
        comptime assert type_of(output).rank == 3
        comptime assert type_of(lse).rank == 2
        cp_pack_partials[dcp_size, lanes, dtype](
            _mut_pointer_tile(packed.to_tile_tensor[dtype]()),
            _imm_pointer_tile(output.to_tile_tensor[dtype]()),
            _imm_pointer_tile(lse.to_tile_tensor[.float32]()),
            ctx,
        )


@extensibility.register("attention.mla.cp_merge_partials")
struct MLACPMergePartials:
    """Registers the `attention.mla.cp_merge_partials` graph op.

    Merges the packed partials a decode context-parallel rank received for
    its own heads into their log-sum-exp weighted sum: sum each chunk's LSE
    lanes in float32, take the peak LSE over the ranks, weight each rank by
    `exp2(lse - peak)` over their sum, and sum the weighted outputs in
    float32 before the one cast to the output dtype.
    """

    @staticmethod
    def execute[
        *,
        dcp_size: Int,
        lanes: Int,
        dtype: DType,
        has_output_gate: Bool = False,
    ](
        merged: Some[Output & Tensor],
        received: Some[Input & Tensor],
        output_gate: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Merges the received partials into this rank's heads.

        Parameters:
            dcp_size: Ranks in the decode context-parallel group.
            lanes: LSE lanes per head: 3 beside a bfloat16 output, 1 beside
                a float32 one.
            dtype: The output's dtype, bfloat16 or float32.
            has_output_gate: Whether to scale the merged output by
                `sigmoid(output_gate)`, so the layer needs no separate
                elementwise pass.

        Args:
            merged: `[T, h, D]` the merged output, `h = H / dcp_size` heads,
                in `dtype`.
            received: `[T, dcp_size, (D + lanes) * h]` the received packed
                partials, in `dtype`.
            output_gate: `[T, h * D]` the per-token output gate, in `dtype`,
                read only beside `has_output_gate`; a caller that folds no
                gate passes `received` here.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(merged), TileTensorable)
        comptime assert conforms_to(type_of(received), TileTensorable)
        comptime assert conforms_to(type_of(output_gate), TileTensorable)
        comptime assert type_of(merged).rank == 3
        comptime assert type_of(received).rank == 3
        cp_merge_partials[dcp_size, lanes, dtype, has_output_gate](
            _mut_pointer_tile(merged.to_tile_tensor[dtype]()),
            _imm_pointer_tile(received.to_tile_tensor[dtype]()),
            _imm_pointer_tile(output_gate.to_tile_tensor[dtype]()),
            ctx,
        )


@extensibility.register("attention.mla.indexer.ragged.float8.paged.remap.nvfp4")
struct MLAIndexerRaggedFloat8PagedRemapNVFP4:
    """Registers the `attention.mla.indexer.ragged.float8.paged.remap.nvfp4` graph op.

    `attention.mla.indexer.ragged.float8.paged.remap` for an NVFP4 MLA cache, whose
    scales are paged apart from its values. Each row of `physical_indices` is
    `2 * k` wide: the selected positions' physical rows in the values, then
    their rows in the scale pool, resolved through the cache's scales lookup
    table. The sparse NVFP4 MLA kernels read the second half instead of
    deriving a scale row from a value row.
    """

    @staticmethod
    def execute[
        *,
        num_heads: Int,
        depth: Int,
        k: Int,
        quantization_granularity: Int,
        mask_str: StaticString,
        write_logical: Bool = False,
    ](
        output_indices: Some[Output & Tensor],
        physical_indices: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        k_cache_lengths: Some[Input & Tensor],
        k_lookup_table: Some[Input & Tensor],
        k_max_prompt_length: Some[Input & Tensor],
        k_max_cache_length: Some[Input & Tensor],
        k_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        mla_kv_blocks: Some[MutableInput & Tensor],
        mla_lookup_table: Some[Input & Tensor],
        mla_kv_scales: Some[MutableInput & Tensor],
        mla_scales_page_stride: Some[Input & Tensor],
        mla_scales_lookup_table: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Computes top-k key positions and their value and scale rows.

        Parameters:
            num_heads: Number of query attention heads.
            depth: Head dimension.
            k: Number of top indices to return per token.
            quantization_granularity: Quantization granularity for the K cache.
            mask_str: Mask type - either MaskName.NULL or MaskName.CAUSAL.
            write_logical: Whether to write `output_indices` (defaults to
                `False`). With `False` only `physical_indices` is written, and
                `output_indices` may have no rows.

        Args:
            output_indices: Logical top-k key positions `[total_seq_len, k]`,
                `-1` past a token's candidates.
            physical_indices: `[total_seq_len, 2 * k]`. Columns `[0, k)` are
                each `output_indices` slot's physical MLA cache row,
                `block_id * page_size + offset`; columns `[k, 2 * k)` are its
                row in the MLA scale pool, `scale_block_id * rows_per_block +
                offset`. `-1` where the position is `-1` or its page is
                unmapped.
            q: Query tensor [total_seq_len, num_heads, depth] in FP8.
            qs: Query scales [total_seq_len, num_heads] in float32.
            input_row_offsets: Ragged row offsets [batch_size + 1] for queries.
            k_blocks: Paged indexer K cache blocks in FP8.
            page_stride: Page-to-page distance in elements; -1 when packed.
            k_cache_lengths: Cache lengths [batch_size].
            k_lookup_table: Indexer cache page lookup table.
            k_max_prompt_length: Max prompt (query) length scalar tensor [1].
            k_max_cache_length: Max cache length scalar tensor [1].
            k_scales: K scale blocks matching k_blocks shape with scale values.
            scales_page_stride: The same, for the scales leaf.
            k_scales_lookup_table: Page lookup table for the scale blocks.
            layer_idx: Layer index for retrieving the correct cache layer.
            mla_kv_blocks: The MLA cache's blocks; their page count is the
                invalid block id and their page size the remap's.
            mla_lookup_table: The MLA cache's page lookup table
                `[batch_size, pages_per_seq]`.
            mla_kv_scales: The MLA cache's scale blocks; their page count is
                the invalid scale block id.
            mla_scales_page_stride: Page-to-page distance of `mla_kv_scales`
                in elements; -1 when packed.
            mla_scales_lookup_table: The MLA cache's scales page lookup table
                `[batch_size, pages_per_seq]`.
            mixed_step_split: The KV cache's split record; zeros keep the
                whole-batch route.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(output_indices), TileTensorable)
        comptime assert conforms_to(type_of(physical_indices), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(k_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(k_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(type_of(k_max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(mla_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(mla_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(mla_kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(mla_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(mla_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert type_of(output_indices).rank == 2
        comptime assert type_of(physical_indices).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(k_cache_lengths).rank == 1
        comptime assert type_of(k_lookup_table).rank == 2
        comptime assert type_of(k_max_prompt_length).rank == 1
        comptime assert type_of(k_max_cache_length).rank == 1
        comptime assert type_of(k_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime assert type_of(mla_kv_blocks).rank == 6
        comptime assert type_of(mla_lookup_table).rank == 2
        comptime assert type_of(mla_kv_scales).rank == 6
        comptime assert type_of(mla_kv_scales).dtype == DType.float8_e4m3fn
        comptime assert type_of(mla_scales_page_stride).rank == 1
        comptime assert type_of(mla_scales_lookup_table).rank == 2
        comptime assert type_of(mixed_step_split).rank == 1
        comptime mla_page_size = type_of(mla_kv_blocks)._shape_types[
            3
        ].static_value
        # The scale pool's blocks sit a page stride apart, which is
        # `rows_per_block` rows of `heads * scales_per_row` elements.
        var mla_kv_scales_tile = mla_kv_scales.to_tile_tensor()
        var scales_row_elems = Int(mla_kv_scales_tile.dim[4]()) * Int(
            mla_kv_scales_tile.dim[5]()
        )
        var scales_page_elems = Int(
            mla_scales_page_stride.to_tile_tensor[.int64]()
            .as_imm()
            .load[width=1](Coord(0))
        )
        if scales_page_elems < 0:
            scales_page_elems = scales_row_elems
            for i in range(1, 4):
                scales_page_elems *= Int(mla_kv_scales_tile.dim(i))
        # The remap reads the index tables through their flat pointers; a
        # non-pointer storage policy aborts here at run time.
        var remap = PagedKVScaleRemap[mla_page_size, k](
            physical_indices.to_tile_tensor[.int32]().unsafe_ptr(),
            mla_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            mla_scales_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(mla_lookup_table.shape()[1].value()),
            Int(mla_scales_lookup_table.shape()[1].value()),
            Int(mla_lookup_table.shape()[0].value()),
            UInt32(Int(mla_kv_blocks.shape()[0].value())),
            UInt32(Int(mla_kv_scales.shape()[0].value())),
            scales_page_elems // scales_row_elems,
        )
        _mla_indexer_ragged_float8_paged_execute[
            num_heads=num_heads,
            depth=depth,
            k=k,
            quantization_granularity=quantization_granularity,
            mask_str=mask_str,
            kpool=1,
            write_logical=write_logical,
        ](
            output_indices.to_tile_tensor[.int32](),
            q.to_tile_tensor[.float8_e4m3fn](),
            qs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            k_blocks.to_tile_tensor[.float8_e4m3fn](),
            page_stride.to_tile_tensor[.int64](),
            k_cache_lengths.to_tile_tensor[.uint32](),
            k_lookup_table.to_tile_tensor[.uint32](),
            k_max_prompt_length.to_tile_tensor[.uint32](),
            k_max_cache_length.to_tile_tensor[.uint32](),
            k_scales.to_tile_tensor[.float32](),
            scales_page_stride.to_tile_tensor[.int64](),
            k_scales_lookup_table.to_tile_tensor[.uint32](),
            layer_idx,
            remap,
            ctx,
            _split_record_pointer(mixed_step_split.to_tile_tensor[.uint32]()),
        )


@extensibility.register("attention.mla.sparse.selection_rows")
struct MLASparseSelectionRows:
    """Registers the `attention.mla.sparse.selection_rows` graph op.

    Maps a top-k selection's logical token positions to the MLA cache rows the
    sparse MLA kernels read, the rows
    `attention.mla.indexer.ragged.float8.paged.remap` writes beside the
    positions it selects. A row names a page of the cache it was resolved
    against, so a pipeline stage resolves the positions the previous stage
    selected against its own cache.
    """

    @staticmethod
    def execute[
        *,
        k: Int,
    ](
        physical_indices: Some[Output & Tensor],
        positions: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        mla_kv_blocks: Some[MutableInput & Tensor],
        mla_lookup_table: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Writes each position's physical row in the MLA cache.

        Parameters:
            k: Positions per row.

        Args:
            physical_indices: `[rows, k]` physical rows, `block_id *
                page_size + offset`, `-1` where the position is `-1` or its
                page is unmapped.
            positions: `[rows, k]` logical token positions, `-1` past a
                token's selection.
            input_row_offsets: Ragged row offsets `[batch_size + 1]`.
            mla_kv_blocks: The MLA cache's blocks; their page count is the
                invalid block id and their page size the remap's.
            mla_lookup_table: The MLA cache's page lookup table
                `[batch_size, pages_per_seq]`.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(physical_indices), TileTensorable)
        comptime assert conforms_to(type_of(positions), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(mla_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(mla_lookup_table), TileTensorable)
        comptime assert type_of(positions).rank == 2
        comptime assert type_of(mla_kv_blocks).rank == 6
        comptime mla_page_size = type_of(mla_kv_blocks)._shape_types[
            3
        ].static_value
        var remap = PagedKVRemap[mla_page_size](
            physical_indices.to_tile_tensor[.int32]().unsafe_ptr(),
            mla_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(mla_lookup_table.shape()[1].value()),
            Int(mla_lookup_table.shape()[0].value()),
            UInt32(Int(mla_kv_blocks.shape()[0].value())),
        )
        sparse_selection_rows(
            remap,
            positions.to_tile_tensor[.int32]().unsafe_ptr().as_imm(),
            input_row_offsets.to_tile_tensor[.uint32]().unsafe_ptr().as_imm(),
            Int(positions.shape()[0].value()),
            k,
            Int(input_row_offsets.shape()[0].value()) - 1,
            ctx,
        )


@extensibility.register("attention.mla.sparse.selection_rows.nvfp4")
struct MLASparseSelectionRowsNVFP4:
    """Registers the `attention.mla.sparse.selection_rows.nvfp4` graph op.

    `attention.mla.sparse.selection_rows` for an NVFP4 MLA cache: each row of
    `physical_indices` is `2 * k` wide, the positions' physical rows in the
    values, then their rows in the scale pool, as
    `attention.mla.indexer.ragged.float8.paged.remap.nvfp4` writes them.
    """

    @staticmethod
    def execute[
        *,
        k: Int,
    ](
        physical_indices: Some[Output & Tensor],
        positions: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        mla_kv_blocks: Some[MutableInput & Tensor],
        mla_lookup_table: Some[Input & Tensor],
        mla_kv_scales: Some[MutableInput & Tensor],
        mla_scales_page_stride: Some[Input & Tensor],
        mla_scales_lookup_table: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Writes each position's value row and scale-pool row.

        Parameters:
            k: Positions per row.

        Args:
            physical_indices: `[rows, 2 * k]`. Columns `[0, k)` are each
                position's physical MLA cache row; columns `[k, 2 * k)` its
                row in the MLA scale pool, `scale_block_id * rows_per_block +
                offset`. `-1` where the position is `-1` or its page is
                unmapped.
            positions: `[rows, k]` logical token positions, `-1` past a
                token's selection.
            input_row_offsets: Ragged row offsets `[batch_size + 1]`.
            mla_kv_blocks: The MLA cache's blocks; their page count is the
                invalid block id and their page size the remap's.
            mla_lookup_table: The MLA cache's page lookup table
                `[batch_size, pages_per_seq]`.
            mla_kv_scales: The MLA cache's scale blocks; their page count is
                the invalid scale block id.
            mla_scales_page_stride: Page-to-page distance of `mla_kv_scales`
                in elements; -1 when packed.
            mla_scales_lookup_table: The MLA cache's scales page lookup table
                `[batch_size, pages_per_seq]`.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(physical_indices), TileTensorable)
        comptime assert conforms_to(type_of(positions), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(mla_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(mla_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(mla_kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(mla_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(mla_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(positions).rank == 2
        comptime assert type_of(mla_kv_blocks).rank == 6
        comptime assert type_of(mla_kv_scales).rank == 6
        comptime mla_page_size = type_of(mla_kv_blocks)._shape_types[
            3
        ].static_value
        # The scale pool's blocks sit a page stride apart, which is
        # `rows_per_block` rows of `heads * scales_per_row` elements.
        var mla_kv_scales_tile = mla_kv_scales.to_tile_tensor()
        var scales_row_elems = Int(mla_kv_scales_tile.dim[4]()) * Int(
            mla_kv_scales_tile.dim[5]()
        )
        var scales_page_elems = Int(
            mla_scales_page_stride.to_tile_tensor[.int64]()
            .as_imm()
            .load[width=1](Coord(0))
        )
        if scales_page_elems < 0:
            scales_page_elems = scales_row_elems
            for i in range(1, 4):
                scales_page_elems *= Int(mla_kv_scales_tile.dim(i))
        var remap = PagedKVScaleRemap[mla_page_size, k](
            physical_indices.to_tile_tensor[.int32]().unsafe_ptr(),
            mla_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            mla_scales_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(mla_lookup_table.shape()[1].value()),
            Int(mla_scales_lookup_table.shape()[1].value()),
            Int(mla_lookup_table.shape()[0].value()),
            UInt32(Int(mla_kv_blocks.shape()[0].value())),
            UInt32(Int(mla_kv_scales.shape()[0].value())),
            scales_page_elems // scales_row_elems,
        )
        sparse_selection_rows(
            remap,
            positions.to_tile_tensor[.int32]().unsafe_ptr().as_imm(),
            input_row_offsets.to_tile_tensor[.uint32]().unsafe_ptr().as_imm(),
            Int(positions.shape()[0].value()),
            k,
            Int(input_row_offsets.shape()[0].value()) - 1,
            ctx,
        )


@extensibility.register("attention.mha.no_cache")
struct FlashAttentionGPU:
    """Registers the `attention.mha.no_cache` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
        //,
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        scale: Float32,
        mask_operands: TensorTuple[*MaskIns],
        ctx: DeviceContext,
    ) raises:
        """`attention.mha.no_cache` is a hand-fused operator which does
        something analogous to the following list of operations.

        **Step 0:
        Transpose:
        query_processed = transpose(query) # BSHD --> BHSD
        key_processed = transpose(key)     # BSHD --> BHDS
        value_processed = transpose(value) # BSHD --> BHSD

        **Step 1:
        attentionMatrix = query_processed @ key_processed

        **Step 2:
        norm = broadcast_to(normScalar, shape_of(attentionMatrix))

        **Step 3:
        # Normalize and apply masking
        attentionMatrixNormMasked = mask_functor(attentionMatrix * scale)

        **Step 4:
        # Apply softmax and reproject result
        attentionMatrixSoftMax = softmax(attentionMatrixNormMasked)
        answer = attentionMatrixSoftMax @ value_processed
        answer = transpose(answer) # BHSD --> BSHD

        Finally, this pattern supports grouped attention patterns. That is if we
        have G groups, then let h = H / G. Key and value are allowed to be BShD
        in these scenarios. Both key and value must be BShD if one is. If this is
        true the following is equivalently run before Step 0:

        ** Step -1:
        key = concat(key, ...) # concat BShD --> BSHD
        value = concat(value, ...) # concat BShD --> BSHD

        The underlying fusion follows ideas taken from the 2022 FlashAttention paper
        by Tri Dao et al.

        Parameters:
            MaskIns: The mask operand types.
            mask_str: Attention mask type string passed to
                `dispatch_mask` to select the mask functor.
            local_window_size: Sliding window size for windowed attention
                (defaults to -1, meaning no window).

        Args:
            output: Output attention tensor with the same shape as `q`.
            q: Query tensor in BSHD layout.
            k: Key tensor in BSHD layout, or BShD for grouped attention.
            v: Value tensor in BSHD layout, or BShD for grouped attention.
            scale: Scaling factor applied to attention scores before softmax.
            mask_operands: The mask's operands; `dispatch_mask` lists what
                each mask reads.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime rank = type_of(output).rank
        comptime assert type_of(q).rank == rank
        comptime assert type_of(k).rank == rank
        comptime assert type_of(v).rank == rank
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        var output_buffer = output.to_tile_tensor()
        var q_buffer = q.to_tile_tensor()
        var k_buffer = k.to_tile_tensor()
        var v_buffer = v.to_tile_tensor()

        def _dispatch_flash_attention[
            mask_t: MHAMask
        ](mask: mask_t) raises {
            var output_buffer,
            var q_buffer,
            var k_buffer,
            var v_buffer,
            imm,
        }:
            flash_attention[](
                output_buffer,
                q_buffer,
                k_buffer,
                v_buffer,
                mask,
                scale,
                ctx,
            )

        dispatch_mask[mask_str, local_window_size](
            mask_operands, _dispatch_flash_attention
        )


@extensibility.register("attention.mha.no_cache", extensibility.CPU)
struct FlashAttentionCPU:
    """Registers the CPU kernel of the `attention.mha.no_cache` graph op with the
    graph compiler."""

    @staticmethod
    def execute[
        MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
        //,
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Fused & LoadAccess & Tensor],
        v: Some[Input & Fused & LoadAccess & Tensor],
        scale: Float32,
        mask_operands: TensorTuple[*MaskIns],
        ctx: DeviceContext,
    ) raises:
        """`attention.mha.no_cache` on CPU: the GPU kernel's computation, with `k`
        and `v` read through loads so that their producers fuse into them.

        Parameters:
            MaskIns: The mask operand types.
            mask_str: Attention mask type string passed to `dispatch_mask`.
            local_window_size: Sliding window size for windowed attention
                (defaults to -1, meaning no window).

        Args:
            output: Output attention tensor with the same shape as `q`.
            q: Query tensor in BSHD layout.
            k: Key tensor in BSHD layout, or BShD for grouped attention.
            v: Value tensor in BSHD layout, or BShD for grouped attention.
            scale: Scaling factor applied to attention scores before softmax.
            mask_operands: The mask's operands; `dispatch_mask` lists what
                each mask reads.
            ctx: Device context for CPU execution.
        """
        comptime assert ctx.target.is_cpu(), "only valid on CPUs"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(q).dtype == dtype
        comptime assert type_of(k).dtype == dtype
        comptime assert type_of(v).dtype == dtype
        comptime assert type_of(q).rank == rank
        comptime assert type_of(k).rank == rank
        comptime assert type_of(v).rank == rank

        comptime assert conforms_to(type_of(k), UnsafeFusedView)
        var k_view = unsafe_fused_view(k)
        comptime assert conforms_to(type_of(k_view), Loadable)
        comptime assert conforms_to(type_of(v), UnsafeFusedView)
        var v_view = unsafe_fused_view(v)
        comptime assert conforms_to(type_of(v_view), Loadable)

        @inline(.always)
        def k_input_fn[
            width: Int
        ](coords: Coord) {var k_view} -> SIMD[dtype, width]:
            return rebind[SIMD[dtype, width]](k_view.load[width=width](coords))

        @inline(.always)
        def v_input_fn[
            width: Int
        ](coords: Coord) {var v_view} -> SIMD[dtype, width]:
            return rebind[SIMD[dtype, width]](v_view.load[width=width](coords))

        var k_shape = k.shape()
        var v_shape = v.shape()

        def _run[mask_t: MHAMask](mask: mask_t) raises {imm}:
            nn_flash_attention(
                k_input_fn,
                v_input_fn,
                q.to_tile_tensor[dtype]().as_imm(),
                k_shape,
                v_shape,
                output.to_tile_tensor[dtype](),
                mask,
                scale,
                ctx=Optional(ctx.assert_cpu_target()),
            )

        dispatch_mask[mask_str, local_window_size](mask_operands, _run)


@extensibility.register("attention.mha.padded.no_cache")
struct PaddedFlashAttentionGPU:
    """Registers the `attention.mha.padded.no_cache` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        valid_length: Some[Input & Tensor],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(valid_length), TileTensorable)
        comptime rank = type_of(output).rank
        comptime assert type_of(q).rank == rank
        comptime assert type_of(k).rank == rank
        comptime assert type_of(v).rank == rank
        comptime assert type_of(valid_length).rank == 1
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        var output_buffer = output.to_tile_tensor()
        var q_buffer = q.to_tile_tensor()
        var k_buffer = k.to_tile_tensor()
        var v_buffer = v.to_tile_tensor()

        comptime valid_length_t = ImmutTileTensor1D[.uint32]
        # `valid_length` is read through its flat pointer; a non-pointer storage policy aborts here at run time.
        var _valid_length = immut_tile_tensor_1d(
            valid_length.to_tile_tensor[.uint32]().unsafe_ptr(),
            Int(valid_length.shape()[0].value()),
        )

        @__allow_legacy_any_origin_fields
        def _dispatch_flash_attention[
            mask_t: MHAMask
        ](mask: mask_t) raises {
            var output_buffer,
            var q_buffer,
            var k_buffer,
            var v_buffer,
            imm,
        }:
            flash_attention[
                _use_valid_length=True,
                _padded_ndbuffer=True,
            ](
                output_buffer,
                q_buffer,
                k_buffer,
                v_buffer,
                mask,
                scale,
                ctx,
                valid_length=OptionalReg[valid_length_t](_valid_length),
            )

        dispatch_mask[mask_str, local_window_size](_dispatch_flash_attention)


def _execute_mha_ragged_no_cache[
    MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
    //,
    *,
    mask_str: StaticString,
    local_window_size: Int,
    sink: Bool,
](
    output: Some[Output & Tensor],
    q: Some[Input & Tensor],
    k: Some[Input & Tensor],
    v: Some[Input & Tensor],
    input_row_offsets: Some[Input & Tensor],
    q_max_seq_len: Some[Input & Tensor],
    scale: Float32,
    mask_operands: TensorTuple[*MaskIns],
    ctx: DeviceContext,
    sink_weights: OptionalReg[ImmutTileTensor1D[type_of(q).dtype]],
) raises:
    """Runs ragged MHA without a KV cache, with or without a per-head sink."""
    comptime assert conforms_to(type_of(output), TileTensorable)
    comptime assert conforms_to(type_of(q), TileTensorable)
    comptime assert conforms_to(type_of(k), TileTensorable)
    comptime assert conforms_to(type_of(v), TileTensorable)
    comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
    comptime assert conforms_to(type_of(q_max_seq_len), TileTensorable)
    comptime rank = type_of(output).rank
    comptime assert type_of(q).rank == rank
    comptime assert type_of(k).rank == rank
    comptime assert type_of(v).rank == rank
    comptime assert type_of(input_row_offsets).rank == 1
    comptime assert type_of(q_max_seq_len).rank == 1
    comptime assert ctx.target.is_gpu(), "only valid on GPUs"

    var output_buffer = output.to_tile_tensor()
    var q_buffer = q.to_tile_tensor()
    var k_buffer = k.to_tile_tensor()
    var v_buffer = v.to_tile_tensor()

    var _input_row_offsets = input_row_offsets.to_tile_tensor[.uint32]()

    @__allow_legacy_any_origin_fields
    def _dispatch_flash_attention[
        mask_t: MHAMask
    ](mask: mask_t) raises {
        var output_buffer,
        var q_buffer,
        var k_buffer,
        var v_buffer,
        imm,
    }:
        flash_attention_ragged[sink=sink](
            output_buffer,
            q_buffer,
            k_buffer,
            v_buffer,
            _input_row_offsets,
            q_max_seq_len.to_tile_tensor[.uint32](),
            mask,
            scale,
            ctx,
            sink_weights=sink_weights,
        )

    dispatch_mask[mask_str, local_window_size](
        mask_operands, _dispatch_flash_attention
    )


@extensibility.register("attention.mha.ragged.no_cache")
struct RaggedFlashAttentionGPU:
    """Registers the `attention.mha.ragged.no_cache` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
        //,
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        q_max_seq_len: Some[Input & Tensor],
        scale: Float32,
        mask_operands: TensorTuple[*MaskIns],
        ctx: DeviceContext,
    ) raises:
        """`attention.mha.ragged.no_cache` computes flash attention for ragged inputs without KV cache.

        The inputs q, k, v are in ragged format with shape [total_seq_len, num_heads, head_dim].
        input_row_offsets indicates where each sequence starts and ends in the ragged tensors.

        Parameters:
            MaskIns: The mask operand types.
            mask_str: Attention mask type string passed to
                `dispatch_mask` to select the mask functor.
            local_window_size: Sliding window size for windowed attention
                (defaults to -1, meaning no window).

        Args:
            output: Output attention tensor with the same shape as `q`.
            q: Query tensor in ragged format with shape
                [total_seq_len, num_heads, head_dim].
            k: Key tensor in ragged format with shape
                [total_seq_len, num_heads, head_dim].
            v: Value tensor in ragged format with shape
                [total_seq_len, num_heads, head_dim].
            input_row_offsets: Row offsets [batch_size + 1] marking the
                start and end of each sequence in the ragged tensors.
            q_max_seq_len: Maximum query sequence length across the batch.
            scale: Scaling factor applied to attention scores before softmax.
            mask_operands: The mask's operands; `dispatch_mask` lists what
                each mask reads.
            ctx: Device context for GPU execution.
        """
        _execute_mha_ragged_no_cache[
            mask_str=mask_str,
            local_window_size=local_window_size,
            sink=False,
        ](
            output,
            q,
            k,
            v,
            input_row_offsets,
            q_max_seq_len,
            scale,
            mask_operands,
            ctx,
            None,
        )


@extensibility.register("attention.mha.ragged.no_cache.sink_weights")
struct RaggedFlashAttentionSinkGPU:
    """Registers the `attention.mha.ragged.no_cache.sink_weights` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
        //,
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        q_max_seq_len: Some[Input & Tensor],
        scale: Float32,
        sink_weights: Some[Input & Tensor],
        mask_operands: TensorTuple[*MaskIns],
        ctx: DeviceContext,
    ) raises:
        """`attention.mha.ragged.no_cache.sink_weights` adds a per-head sink to ragged flash attention.

        `sink_weights` has shape [num_heads] and q's dtype. Each head's sink
        logit adds `exp(sink)` to every query's softmax denominator and
        contributes nothing to the output, like the paged op's
        `sink_weights`. The mask's operands trail `sink_weights`.

        Parameters:
            MaskIns: The mask operand types.
            mask_str: Attention mask type string passed to
                `dispatch_mask` to select the mask functor.
            local_window_size: Sliding window size for windowed attention
                (defaults to -1, meaning no window).

        Args:
            output: Output attention tensor with the same shape as `q`.
            q: Query tensor in ragged format with shape
                [total_seq_len, num_heads, head_dim].
            k: Key tensor in ragged format.
            v: Value tensor in ragged format.
            input_row_offsets: Row offsets [batch_size + 1].
            q_max_seq_len: Maximum query sequence length across the batch.
            scale: Scaling factor applied to attention scores before softmax.
            sink_weights: Per-head sink logits, rank 1.
            mask_operands: The mask's operands.
            ctx: Device context for GPU execution.
        """
        comptime assert conforms_to(type_of(sink_weights), TileTensorable)
        comptime assert type_of(sink_weights).rank == 1
        if Int(sink_weights.shape()[0].value()) != Int(q.shape()[1].value()):
            raise Error("sink_weights must have one entry per query head")
        # `sink_weights` is read through its flat pointer.
        var sink_weights_tt = immut_tile_tensor_1d(
            sink_weights.to_tile_tensor[type_of(q).dtype]().unsafe_ptr(),
            Int(sink_weights.shape()[0].value()),
        )
        _execute_mha_ragged_no_cache[
            mask_str=mask_str,
            local_window_size=local_window_size,
            sink=True,
        ](
            output,
            q,
            k,
            v,
            input_row_offsets,
            q_max_seq_len,
            scale,
            mask_operands,
            ctx,
            OptionalReg[type_of(sink_weights_tt)](sink_weights_tt),
        )


@extensibility.register("kv_cache.fused_qkv_matmul.padded.paged")
struct Struct_fused_qkv_matmul_padded_paged:
    """Registers the `kv_cache.fused_qkv_matmul.padded.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        valid_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(valid_lengths), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(hidden_state).rank == 3
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(valid_lengths).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        generic_fused_qkv_matmul_kv_cache_bshd_paged(
            hidden_state.to_tile_tensor[dtype](),
            weight.to_tile_tensor[dtype](),
            kv_collection,
            layer_idx,
            valid_lengths.to_tile_tensor[.uint32](),
            output.to_tile_tensor[dtype](),
            ctx,
        )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged")
struct Struct_fused_qkv_matmul_padded_ragged:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged(
            hidden_state.to_tile_tensor[type_of(output).dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor(),
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged.quantized")
struct Struct_fused_qkv_matmul_padded_ragged_quantized:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.quantized` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        group_size: Int,
        has_zp_int: Int,
        //,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == type_of(output).dtype
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        # In the group-wise quantization scheme, every `group_size` quantized weights
        # share the same scale. If `has_zp_int` is non-zero, there is also a group-wise
        # zero point that need to be subtracted from the quantized weights.
        comptime has_zp = True if has_zp_int == 1 else False
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged[
            group_size=group_size,
            has_zp=has_zp,
        ](
            hidden_state.to_tile_tensor[type_of(output).dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor(),
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged.bias")
struct Struct_fused_qkv_matmul_padded_ragged_bias:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.bias` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(bias).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_bias(
            hidden_state.to_tile_tensor[type_of(output).dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor(),
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            bias.to_tile_tensor[type_of(output).dtype](),
            ctx,
        )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged.scale")
struct Struct_fused_qkv_matmul_padded_ragged_scale:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.scale` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        kv_type: DType,
        //,
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(hidden_state).dtype
        comptime scale_type = type_of(input_scale).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 2
        comptime assert type_of(weight_scale).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_scale[
            scales_granularity_mnk=(
                m_scale_granularity,
                n_scale_granularity,
                k_scale_granularity,
            ),
        ](
            hidden_state.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor[dtype](),
            input_scale.to_tile_tensor(),
            weight_scale.to_tile_tensor[scale_type](),
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
            None,
        )


@inline(.always)
def _mut_pointer_tile(
    tile: TileTensor[mut=True, address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, tile.origin]:
    """Rebuilds `tile` as a mutable view over its pointer.

    The paged KV cache collection holds pointer-backed tiles, so a projected
    argument with another storage policy aborts here at run time.
    """
    return {ptr = tile.unsafe_ptr(), layout = tile.layout}


@inline(.always)
def _imm_pointer_tile(
    tile: TileTensor[address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, ImmOrigin(tile.origin)]:
    """Rebuilds `tile` as an immutable view over its pointer.

    The scaled fused QKV matmul helpers take pointer-backed tiles, so a
    projected argument with another storage policy aborts here at run time.
    """
    return TileTensor[tile.dtype, tile.LayoutType, ImmOrigin(tile.origin)](
        ptr=tile.unsafe_ptr().as_imm(), layout=tile.layout
    )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged.scale.float4")
struct Struct_fused_qkv_matmul_padded_ragged_scale_float4:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.scale.float4` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        scale_type: DType,
        kv_type: DType,
        //,
        SF_VECTOR_SIZE: Int,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        tensor_sf: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 5
        comptime assert type_of(weight_scale).rank == 5
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_scale_float4[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        ](
            _imm_pointer_tile(hidden_state.to_tile_tensor[dtype]().as_imm()),
            input_row_offsets.to_tile_tensor[.uint32](),
            _imm_pointer_tile(weight.to_tile_tensor[dtype]().as_imm()),
            _imm_pointer_tile(
                input_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            _imm_pointer_tile(
                weight_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            tensor_sf,
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp8")
struct Struct_fused_qkv_matmul_padded_ragged_scale_mxfp8:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp8` graph op with the graph compiler.
    """

    # Delegates to the NVFP4 entry point, which is dual-mode and also handles
    # MXFP8 from its data dtype, scale dtype, and SF_VECTOR_SIZE parameters. The
    # "float4" in the callee name is intentional. Do not split off a separate
    # MXFP8 path.
    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        scale_type: DType,
        kv_type: DType,
        //,
        SF_VECTOR_SIZE: Int,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        tensor_sf: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 5
        comptime assert type_of(weight_scale).rank == 5
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_scale_float4[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        ](
            _imm_pointer_tile(hidden_state.to_tile_tensor[dtype]().as_imm()),
            input_row_offsets.to_tile_tensor[.uint32](),
            _imm_pointer_tile(weight.to_tile_tensor[dtype]().as_imm()),
            _imm_pointer_tile(
                input_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            _imm_pointer_tile(
                weight_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            tensor_sf,
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register(
    "kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp8.amd"
)
struct Struct_fused_qkv_matmul_padded_ragged_scale_mxfp8_amd:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp8.amd` graph op with the graph compiler.
    """

    # CDNA4 sibling of the struct above, delegating to the same dual-mode entry
    # point and the same band routing. It exists only because the scale layout
    # differs by vendor: SM100 wants the rank-5 SF-atom interleave, CDNA4
    # consumes the checkpoint's plain rank-2 [N, K // 32] E8M0 scales.
    # Everything below the entry point is shared.
    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        scale_type: DType,
        kv_type: DType,
        //,
        SF_VECTOR_SIZE: Int,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        tensor_sf: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 2
        comptime assert type_of(weight_scale).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_scale_float4[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        ](
            _imm_pointer_tile(hidden_state.to_tile_tensor[dtype]().as_imm()),
            input_row_offsets.to_tile_tensor[.uint32](),
            _imm_pointer_tile(weight.to_tile_tensor[dtype]().as_imm()),
            _imm_pointer_tile(
                input_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            _imm_pointer_tile(
                weight_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            tensor_sf,
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register(
    "kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp6.amd"
)
struct Struct_fused_qkv_matmul_padded_ragged_scale_mxfp6_amd:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp6.amd` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        scale_type: DType,
        kv_type: DType,
        //,
        SF_VECTOR_SIZE: Int,
        FP6_FORMAT: Int,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        tensor_sf: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 2
        comptime assert type_of(weight_scale).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        comptime assert FP6_FORMAT in (
            0,
            1,
        ), "FP6_FORMAT must be 0 (E2M3) or 1 (E3M2)"
        comptime fmt = (
            MXFormat.FP6_E2M3 if FP6_FORMAT == 0 else MXFormat.FP6_E3M2
        )
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_scale_float4[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
            mx_format=fmt,
        ](
            _imm_pointer_tile(hidden_state.to_tile_tensor[dtype]().as_imm()),
            input_row_offsets.to_tile_tensor[.uint32](),
            _imm_pointer_tile(weight.to_tile_tensor[dtype]().as_imm()),
            _imm_pointer_tile(
                input_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            _imm_pointer_tile(
                weight_scale.to_tile_tensor[scale_type]().as_imm()
            ),
            tensor_sf,
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register(
    "kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp8"
)
struct Struct_fused_qkv_index_matmul_padded_ragged_scale_mxfp8:
    """Registers the `kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp8` graph op with the graph compiler.
    """

    # Dual-cache fused QKV + index-QK matmul for MiniMax-M3. Like the
    # single-cache mxfp8 struct above, this delegates to the dual-mode NVFP4
    # entry point, which also handles MXFP8 (E8M0 scales, SF_VECTOR_SIZE=32)
    # from its dtype/scale-dtype/SF_VECTOR_SIZE parameters. The "float4" in the
    # callee name is intentional; do not split off a separate MXFP8 path.
    #
    # The MAIN cache operands (kv_blocks .. max_cache_length) drive the K/V
    # scatter; the INDEX cache operands (index_kv_blocks .. index_max_cache_length)
    # drive the IndexK scatter. Q is returned in `q_output` [M, q_dim] and IndexQ
    # in `iq_output` [M, iq_dim].
    #
    # `IQ_DIM` is the IndexQ output-band width (num_index_heads * idx_head_dim).
    # It is a parameter because, for the MLA index cache, it cannot be recovered
    # from the index cache's `num_heads` (== 1 for the single latent head).
    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        scale_type: DType,
        kv_type: DType,
        index_kv_type: DType,
        //,
        SF_VECTOR_SIZE: Int,
        IQ_DIM: Int,
    ](
        q_output: Some[Output & Tensor],
        iq_output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        tensor_sf: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_output), TileTensorable)
        comptime assert conforms_to(type_of(iq_output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime output_type = type_of(q_output).dtype
        comptime assert type_of(q_output).rank == 2
        comptime assert type_of(iq_output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 5
        comptime assert type_of(weight_scale).rank == 5
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        comptime assert type_of(index_kv_blocks).dtype == index_kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        var index_kv_collection = generic_get_paged_cache(
            index_kv_blocks.to_tile_tensor(),
            index_page_stride.to_tile_tensor[.int64](),
            index_cache_lengths.to_tile_tensor[.uint32](),
            index_kv_lookup_table.to_tile_tensor[.uint32](),
            index_max_prompt_length.to_tile_tensor[.uint32](),
            index_max_cache_length.to_tile_tensor[.uint32](),
        )
        return (
            generic_fused_qkv_index_matmul_kv_cache_paged_ragged_scale_float4[
                SF_VECTOR_SIZE=SF_VECTOR_SIZE,
            ](
                _imm_pointer_tile(
                    hidden_state.to_tile_tensor[dtype]().as_imm()
                ),
                input_row_offsets.to_tile_tensor[.uint32](),
                _imm_pointer_tile(weight.to_tile_tensor[dtype]().as_imm()),
                _imm_pointer_tile(
                    input_scale.to_tile_tensor[scale_type]().as_imm()
                ),
                _imm_pointer_tile(
                    weight_scale.to_tile_tensor[scale_type]().as_imm()
                ),
                tensor_sf,
                kv_collection,
                index_kv_collection,
                layer_idx,
                IQ_DIM,
                q_output.to_tile_tensor(),
                iq_output.to_tile_tensor[output_type](),
                ctx,
            )
        )


@extensibility.register(
    "kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp8.amd"
)
struct Struct_fused_qkv_index_matmul_padded_ragged_scale_mxfp8_amd:
    """Registers the `kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp8.amd` graph op with the graph compiler.
    """

    # CDNA4 sibling of the struct above, delegating to the same dual-mode
    # entry point and the same column routing. It exists only because the
    # scale layout differs by vendor: SM100 wants the rank-5 SF-atom
    # interleave, CDNA4 consumes the checkpoint's plain rank-2 [N, K // 32]
    # E8M0 scales. Everything below the entry point is shared.
    #
    # The MAIN cache operands (kv_blocks .. max_cache_length) drive the K/V
    # scatter; the INDEX cache operands (index_kv_blocks .. index_max_cache_length)
    # drive the IndexK scatter. Q is returned in `q_output` [M, q_dim] and IndexQ
    # in `iq_output` [M, iq_dim].
    #
    # `IQ_DIM` is the IndexQ output-band width (num_index_heads * idx_head_dim).
    # It is a parameter because, for the MLA index cache, it cannot be recovered
    # from the index cache's `num_heads` (== 1 for the single latent head).
    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        scale_type: DType,
        kv_type: DType,
        index_kv_type: DType,
        //,
        SF_VECTOR_SIZE: Int,
        IQ_DIM: Int,
    ](
        q_output: Some[Output & Tensor],
        iq_output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        tensor_sf: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_output), TileTensorable)
        comptime assert conforms_to(type_of(iq_output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime output_type = type_of(q_output).dtype
        comptime assert type_of(q_output).rank == 2
        comptime assert type_of(iq_output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 2
        comptime assert type_of(weight_scale).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        comptime assert type_of(index_kv_blocks).dtype == index_kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        var index_kv_collection = generic_get_paged_cache(
            index_kv_blocks.to_tile_tensor(),
            index_page_stride.to_tile_tensor[.int64](),
            index_cache_lengths.to_tile_tensor[.uint32](),
            index_kv_lookup_table.to_tile_tensor[.uint32](),
            index_max_prompt_length.to_tile_tensor[.uint32](),
            index_max_cache_length.to_tile_tensor[.uint32](),
        )
        return (
            generic_fused_qkv_index_matmul_kv_cache_paged_ragged_scale_float4[
                SF_VECTOR_SIZE=SF_VECTOR_SIZE,
            ](
                _imm_pointer_tile(
                    hidden_state.to_tile_tensor[dtype]().as_imm()
                ),
                input_row_offsets.to_tile_tensor[.uint32](),
                _imm_pointer_tile(weight.to_tile_tensor[dtype]().as_imm()),
                _imm_pointer_tile(
                    input_scale.to_tile_tensor[scale_type]().as_imm()
                ),
                _imm_pointer_tile(
                    weight_scale.to_tile_tensor[scale_type]().as_imm()
                ),
                tensor_sf,
                kv_collection,
                index_kv_collection,
                layer_idx,
                IQ_DIM,
                q_output.to_tile_tensor(),
                iq_output.to_tile_tensor[output_type](),
                ctx,
            )
        )


@extensibility.register(
    "kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp6.amd"
)
struct Struct_fused_qkv_index_matmul_padded_ragged_scale_mxfp6_amd:
    """Registers the `kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp6.amd` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        scale_type: DType,
        kv_type: DType,
        index_kv_type: DType,
        //,
        SF_VECTOR_SIZE: Int,
        IQ_DIM: Int,
        FP6_FORMAT: Int,
    ](
        q_output: Some[Output & Tensor],
        iq_output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        tensor_sf: Float32,
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_output), TileTensorable)
        comptime assert conforms_to(type_of(iq_output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime output_type = type_of(q_output).dtype
        comptime assert type_of(q_output).rank == 2
        comptime assert type_of(iq_output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 2
        comptime assert type_of(weight_scale).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        comptime assert type_of(index_kv_blocks).dtype == index_kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        var index_kv_collection = generic_get_paged_cache(
            index_kv_blocks.to_tile_tensor(),
            index_page_stride.to_tile_tensor[.int64](),
            index_cache_lengths.to_tile_tensor[.uint32](),
            index_kv_lookup_table.to_tile_tensor[.uint32](),
            index_max_prompt_length.to_tile_tensor[.uint32](),
            index_max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime assert FP6_FORMAT in (
            0,
            1,
        ), "FP6_FORMAT must be 0 (E2M3) or 1 (E3M2)"
        comptime fmt = (
            MXFormat.FP6_E2M3 if FP6_FORMAT == 0 else MXFormat.FP6_E3M2
        )
        return (
            generic_fused_qkv_index_matmul_kv_cache_paged_ragged_scale_float4[
                SF_VECTOR_SIZE=SF_VECTOR_SIZE,
                mx_format=fmt,
            ](
                _imm_pointer_tile(
                    hidden_state.to_tile_tensor[dtype]().as_imm()
                ),
                input_row_offsets.to_tile_tensor[.uint32](),
                _imm_pointer_tile(weight.to_tile_tensor[dtype]().as_imm()),
                _imm_pointer_tile(
                    input_scale.to_tile_tensor[scale_type]().as_imm()
                ),
                _imm_pointer_tile(
                    weight_scale.to_tile_tensor[scale_type]().as_imm()
                ),
                tensor_sf,
                kv_collection,
                index_kv_collection,
                layer_idx,
                IQ_DIM,
                q_output.to_tile_tensor(),
                iq_output.to_tile_tensor[output_type](),
                ctx,
            )
        )


@extensibility.register("kv_cache.fused_qkv_index_matmul.ragged.paged")
struct Struct_fused_qkv_index_matmul_padded_ragged:
    # BF16 (non-scaled) dual-cache fused QKV + index-QK matmul for MiniMax-M3.
    # Non-scaled analog of the mxfp8 struct above: same dual-cache column routing
    # (MAIN K/V scatter + INDEX IndexK scatter) and `IQ_DIM` parameter, but plain
    # BF16 with no block-scaling operands (no input_scale / weight_scale /
    # tensor_sf / SF_VECTOR_SIZE). Hardware-agnostic (AMD CDNA4 + NVIDIA).
    #
    # The MAIN cache operands (kv_blocks .. max_cache_length) drive the K/V
    # scatter; the INDEX cache operands (index_kv_blocks .. index_max_cache_length)
    # drive the IndexK scatter. Q and IndexQ are returned in the combined
    # `output` tensor [M, q_dim + iq_dim].
    #
    # `IQ_DIM` is the IndexQ output-band width (num_index_heads * idx_head_dim).
    # It is a parameter because, for the MLA index cache, it cannot be recovered
    # from the index cache's `num_heads` (== 1 for the single latent head).
    @inline(.always)
    @staticmethod
    def execute[
        kv_type: DType,
        index_kv_type: DType,
        //,
        IQ_DIM: Int,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_cache_length).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        comptime assert type_of(index_kv_blocks).dtype == index_kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        var index_kv_collection = generic_get_paged_cache(
            index_kv_blocks.to_tile_tensor(),
            index_page_stride.to_tile_tensor[.int64](),
            index_cache_lengths.to_tile_tensor[.uint32](),
            index_kv_lookup_table.to_tile_tensor[.uint32](),
            index_max_prompt_length.to_tile_tensor[.uint32](),
            index_max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_index_matmul_kv_cache_paged_ragged(
            hidden_state.to_tile_tensor[dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor[dtype](),
            kv_collection,
            index_kv_collection,
            layer_idx,
            IQ_DIM,
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged.scale.bias")
struct Struct_fused_qkv_matmul_padded_ragged_scale_bias:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.scale.bias` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        kv_type: DType,
        //,
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime dtype = type_of(hidden_state).dtype
        comptime scale_type = type_of(input_scale).dtype
        comptime output_type = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 2
        comptime assert type_of(weight_scale).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(bias).rank == 1
        comptime assert type_of(kv_blocks).dtype == kv_type
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime ExpectedBiasType = TileTensor[
            output_type, RowMajorLayout[Int64], ImmAnyOrigin
        ]
        var bias_tensor = bias.to_tile_tensor[output_type]()
        comptime assert bias_tensor.is_row_major
        var rebound_bias = rebind[ExpectedBiasType](
            bias_tensor.reshape(
                Coord(Int64(bias_tensor.num_elements()))
            ).as_unsafe_any_origin()
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_scale[
            scales_granularity_mnk=(
                m_scale_granularity,
                n_scale_granularity,
                k_scale_granularity,
            ),
        ](
            hidden_state.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor[dtype](),
            input_scale.to_tile_tensor(),
            weight_scale.to_tile_tensor[scale_type](),
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            ctx,
            OptionalReg[ExpectedBiasType](rebound_bias),
        )


@extensibility.register("kv_cache.fused_qkv_matmul.ragged.paged.bias.quantized")
struct Struct_fused_qkv_matmul_padded_ragged_bias_quantized:
    """Registers the `kv_cache.fused_qkv_matmul.ragged.paged.bias.quantized` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        group_size: Int,
        has_zp_int: Int,
        //,
    ](
        output: Some[Output & Tensor],
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == type_of(output).dtype
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(bias).rank == 1
        # In the group-wise quantization scheme, every `group_size` quantized weights
        # share the same scale. If `has_zp_int` is non-zero, there is also a group-wise
        # zero point that need to be subtracted from the quantized weights.
        comptime has_zp = True if has_zp_int == 1 else False
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        return generic_fused_qkv_matmul_kv_cache_paged_ragged_bias[
            group_size=group_size,
            has_zp=has_zp,
        ](
            hidden_state.to_tile_tensor[type_of(output).dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor(),
            kv_collection,
            layer_idx,
            output.to_tile_tensor(),
            bias.to_tile_tensor[type_of(output).dtype](),
            ctx,
        )


@extensibility.register("kv_cache.fused_qk_rope.ragged.paged.with_position_id")
struct Struct_fused_qk_rope_ragged_paged_with_position_id[interleaved: Bool]:
    """Registers the `kv_cache.fused_qk_rope.ragged.paged.with_position_id` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        mrope_section: StaticString,
        cache_dtype: DType,
    ](
        output: Some[Output & Tensor],
        q_proj: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        position_ids: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q_proj), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(position_ids), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q_proj).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(position_ids).rank == 2
        comptime assert type_of(kv_blocks).dtype == cache_dtype
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime mrope = _unsafe_str_to_coord[mrope_section]()
        generic_fused_qk_rope_bshd_paged_ragged[
            interleaved=Self.interleaved,
            has_position_ids=True,
            mrope_types=mrope.Ts,
            mrope_section=mrope,
        ](
            q_proj.to_tile_tensor[type_of(output).dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_collection,
            freqs_cis.to_tile_tensor(),
            position_ids.to_tile_tensor[.uint32](),
            layer_idx,
            output.to_tile_tensor(),
            context,
        )


@extensibility.register("kv_cache.fused_qk_rope.ragged.paged")
struct Struct_fused_qk_rope_ragged_paged[interleaved: Bool]:
    """Registers the `kv_cache.fused_qk_rope.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        cache_dtype: DType,
        v_head_dim: Int = -1,
    ](
        output: Some[Output & Tensor],
        q_proj: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q_proj), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q_proj).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).dtype == cache_dtype
        # Dummy position_ids - won't be used since has_position_ids=False
        var dummy_position_ids = TileTensor(
            MutPointer[UInt32, MutUnsafeUntrackedOrigin].unsafe_dangling(),
            row_major(0, 0),
        )
        var kv_collection = generic_get_paged_cache[v_head_size=v_head_dim](
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        generic_fused_qk_rope_bshd_paged_ragged[
            interleaved=Self.interleaved,
            has_position_ids=False,
        ](
            q_proj.to_tile_tensor[type_of(output).dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_collection,
            freqs_cis.to_tile_tensor(),
            dummy_position_ids,
            layer_idx,
            output.to_tile_tensor(),
            context,
        )


@extensibility.register("attention.mha.padded.paged")
struct Struct_mha_padded_paged:
    """Registers the `attention.mha.padded.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        valid_lengths: Some[Input & Tensor],
        scale: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(valid_lengths), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 4
        comptime assert type_of(q).rank == 4
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(valid_lengths).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        generic_flash_attention_kv_cache_padded[
            mask_str=mask_str,
            local_window_size=local_window_size,
        ](
            q.to_tile_tensor[dtype](),
            kv_collection,
            layer_idx,
            valid_lengths.to_tile_tensor[.uint32](),
            scale,
            output.to_tile_tensor[dtype](),
            context,
        )


@extensibility.register("attention.mha.ragged.paged")
struct Struct_mha_ragged_paged_scalar_args:
    """Registers the `attention.mha.ragged.paged` graph op with the graph compiler.

    `mixed_step_split` is the KV cache's split record
    (`kv_cache.mixed_step_split`). On NVIDIA, a valid record runs the decode
    rows and the prefill rows of one replica batch as two views, each on its
    own route, into the one output. Zeros, an invalid record, a strided
    operand, mask operands other than the relative-logits mask's or another
    target keep the single launch.
    """

    @inline(.always)
    @staticmethod
    def execute[
        MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
        //,
        mask_str: StaticString,
        local_window_size: Int = -1,
        v_head_dim: Int = -1,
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
        context: DeviceContext,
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
        comptime assert conforms_to(
            type_of(mha_decode_dispatch_metadata), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(mha_decode_dispatch_metadata).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        _execute_mha_ragged_paged[
            mask_str=mask_str,
            local_window_size=local_window_size,
            v_head_dim=v_head_dim,
        ](
            output.to_tile_tensor(),
            q.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            layer_idx,
            scale,
            mha_decode_dispatch_metadata.to_tile_tensor[.int64](),
            mixed_step_split.to_tile_tensor[.uint32](),
            mask_operands,
            context,
        )


def _execute_mha_ragged_paged[
    q_dtype: DType,
    output_dtype: DType,
    MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
    //,
    *,
    mask_str: StaticString,
    local_window_size: Int,
    v_head_dim: Int,
    sink: Bool = False,
    SinkLayoutType: TensorLayout = RowMajorLayout[*Coord[Int64].Ts],
    # `sink_weights` is optional, so its engine cannot be inferred.
    SinkEngine: TensorEngine = DefaultEngine[element_width=1],
](
    output: TileTensor[mut=True, output_dtype, address_space=.generic, ...],
    q: TileTensor[q_dtype, address_space=.generic, ...],
    input_row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_blocks: TileTensor[mut=True, address_space=.generic, ...],
    page_stride: TileTensor[
        mut=False, DType.int64, address_space=.generic, ...
    ],
    cache_lengths: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    kv_lookup_table: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    max_prompt_length: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    max_cache_length: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    layer_idx: UInt32,
    scale: Float32,
    mha_decode_dispatch_metadata: TileTensor[
        DType.int64, address_space=.generic, ...
    ],
    mixed_step_split: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    mask_operands: TensorTuple[*MaskIns],
    context: DeviceContext,
    sink_weights: OptionalReg[
        TileTensor[
            q_dtype, SinkLayoutType, ImmUnsafeUntrackedOrigin, Engine=SinkEngine
        ]
    ] = None,
) raises:
    """Runs ragged paged MHA: split by `mixed_step_split` where the
    record and the operands allow it, else one launch."""
    # Mask operands are indexed by the whole batch's sequence ids, which a
    # split view renumbers. Only the relative-logits mask re-bases them, and
    # its decode route is validated on SM100 only.
    comptime if (
        (
            len(MaskIns) == 0
            or (mask_str == "relative_logits" and context.target._is_sm_100x())
        )
        and context.target.is_gpu()
        and context.target.is_nvidia_gpu()
    ):
        if _mha_ragged_mixed_step_split[
            mask_str=mask_str,
            local_window_size=local_window_size,
            sink=sink,
            SinkLayoutType=SinkLayoutType,
            SinkEngine=SinkEngine,
            v_head_dim=v_head_dim,
        ](
            output,
            q,
            input_row_offsets,
            kv_blocks,
            page_stride,
            cache_lengths,
            kv_lookup_table,
            Int(max_prompt_length[0]),
            Int(max_cache_length[0]),
            mixed_step_split,
            layer_idx,
            scale,
            mask_operands,
            context,
            sink_weights,
        ):
            return
    _execute_mha_ragged_paged_scalar_args[
        mask_str=mask_str,
        sink=sink,
        local_window_size=local_window_size,
        SinkLayoutType=SinkLayoutType,
        SinkEngine=SinkEngine,
        v_head_dim=v_head_dim,
    ](
        output,
        q,
        input_row_offsets,
        kv_blocks,
        page_stride,
        cache_lengths,
        kv_lookup_table,
        max_prompt_length,
        max_cache_length,
        layer_idx,
        scale,
        mha_decode_dispatch_metadata,
        mask_operands,
        context,
        sink_weights,
    )


def _mha_ragged_mixed_step_split[
    q_dtype: DType,
    out_dtype: DType,
    MaskIns: TypeList[Trait=Input & Fused & LoadAccess, ...],
    //,
    *,
    mask_str: StaticString,
    local_window_size: Int,
    v_head_dim: Int,
    sink: Bool = False,
    SinkLayoutType: TensorLayout = RowMajorLayout[*Coord[Int64].Ts],
    # `sink_weights` is optional, so its engine cannot be inferred.
    SinkEngine: TensorEngine = DefaultEngine[element_width=1],
](
    output: TileTensor[mut=True, out_dtype, address_space=.generic, ...],
    q: TileTensor[q_dtype, address_space=.generic, ...],
    input_row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_blocks: TileTensor[mut=True, address_space=.generic, ...],
    page_stride: TileTensor[
        mut=False, DType.int64, address_space=.generic, ...
    ],
    cache_lengths: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    kv_lookup_table: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    max_q_len: Int,
    max_cache_len: Int,
    mixed_step_split: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    layer_idx: UInt32,
    scale: Float32,
    mask_operands: TensorTuple[*MaskIns],
    context: DeviceContext,
    sink_weights: OptionalReg[
        TileTensor[
            q_dtype, SinkLayoutType, ImmUnsafeUntrackedOrigin, Engine=SinkEngine
        ]
    ] = None,
) raises -> Bool:
    """Runs ragged MHA on the head view, then on the tail view, into the
    one `output`, when `mixed_step_split` holds a split the operands allow.

    Returns False, with nothing launched, to keep the single launch. `q` and
    `output` are `[tokens, heads, depth]`, so a view is a pointer offset at
    any head count. The split-K combine covers every `q` row it gets, so
    each view gets its own rows and batch-local offsets. With `sink`, each
    view gets the same per-head sink weights. The relative-logits mask reads
    whole-batch operands at the view's first row, so each view shares them.
    """
    if max_q_len <= MIXED_STEP_DECODE_WIDTH:
        return False
    var batch = Int(input_row_offsets.dim[0]()) - 1
    if case .some(split) = read_mixed_split(
        mixed_step_split,
        batch,
        Int(q.dim[0]()),
        max_q_len,
        max_cache_len,
    ):
        if not (
            is_packed(q)
            and is_packed(output)
            and is_packed(input_row_offsets)
            and is_packed(cache_lengths)
            and is_packed(kv_lookup_table)
            and is_packed(mixed_step_split)
        ):
            return False
        comptime num_heads = q.static_shape[1]
        comptime q_depth = q.static_shape[2]
        comptime out_depth = output.static_shape[2]
        comptime kv_heads = kv_blocks.static_shape[4]
        comptime q_row_width = num_heads * q_depth
        comptime out_row_width = num_heads * out_depth
        comptime for view_idx in range(2):
            comptime in_tail = view_idx == 1
            var view = split.tail if in_tail else split.head
            var row_offsets = (
                input_row_offsets.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutAnyOrigin]()
            )
            var rebased: Optional[DeviceBuffer[.uint32]] = None
            comptime if in_tail:
                var rebased_buf = rebase_row_offsets[with_cache_offsets=False](
                    row_offsets, row_offsets, batch, view, context
                )
                row_offsets = rebased_buf.unsafe_ptr().unsafe_origin_cast[
                    MutAnyOrigin
                ]()
                rebased = rebased_buf^
            var cache = paged_cache_rows[v_head_size=v_head_dim](
                kv_blocks,
                page_stride,
                cache_lengths,
                kv_lookup_table,
                mixed_step_split,
                view.first_row,
                view.rows,
                view.lengths_slot,
            )
            var q_view = TileTensor(
                q.unsafe_ptr().unsafe_offset(view.first_token * q_row_width),
                tt_row_major(view.tokens, Idx[num_heads], Idx[q_depth]),
            ).as_imm()
            var offsets_view = TileTensor(
                row_offsets, tt_row_major(view.rows + 1)
            ).as_imm()
            var output_view = TileTensor(
                output.unsafe_ptr().unsafe_offset(
                    view.first_token * out_row_width
                ),
                tt_row_major(view.tokens, Idx[num_heads], Idx[out_depth]),
            )
            var decode_metadata: MHADecodeDispatchMetadata
            comptime if v_head_dim > 0:
                # The split cache's 1Q route launches this count verbatim,
                # so it must be the split-cache policy's, like the engine's.
                decode_metadata = MHADecodeDispatchMetadata(
                    view.rows,
                    view.max_q_len,
                    mha_split_kv_decode_num_partitions[
                        context.default_device_info.sm_count
                    ](
                        view.rows,
                        view.max_cache_len,
                        kv_heads,
                        local_window_size if local_window_size > 0 else 0,
                    ),
                    view.max_cache_len,
                )
            else:
                decode_metadata = MHADecodeDispatchMetadata.from_runtime_values[
                    num_heads, num_heads // kv_heads
                ](view.rows, view.max_q_len, view.max_cache_len, context)
            comptime if mask_str == "relative_logits":
                _launch_flash_attention_with_mask[output_dtype=out_dtype](
                    q_view,
                    offsets_view,
                    cache.get_key_cache(Int(layer_idx)),
                    cache.get_value_cache(Int(layer_idx)),
                    OperandRelativeLogitsMask[
                        local_window_size
                    ].make_at_seq_base(mask_operands, view.first_row),
                    scale,
                    output_view,
                    context,
                    decode_metadata,
                )
            elif sink:
                generic_flash_attention_kv_cache_ragged_sink[
                    mask_str=mask_str,
                    local_window_size=local_window_size,
                    output_dtype=out_dtype,
                ](
                    q_view,
                    offsets_view,
                    cache,
                    layer_idx,
                    scale,
                    output_view,
                    context,
                    sink_weights.value(),
                    decode_metadata,
                )
            else:
                generic_flash_attention_kv_cache_ragged[
                    mask_str=mask_str,
                    local_window_size=local_window_size,
                    output_dtype=out_dtype,
                ](
                    q_view,
                    offsets_view,
                    cache,
                    layer_idx,
                    scale,
                    output_view,
                    context,
                    decode_metadata,
                    TensorTuple(),
                )
            _ = rebased^
        return True
    return False


@extensibility.register("attention.mha.ragged.paged.sink_weights")
struct Struct_mha_ragged_paged_sink_weights_scalar_args:
    """Registers the `attention.mha.ragged.paged.sink_weights` graph op with
    the graph compiler.

    Like `attention.mha.ragged.paged`, it splits a mixed step by the KV
    leaf's `mixed_step_split` record on NVIDIA targets.
    """

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
        v_head_dim: Int = -1,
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
        context: DeviceContext,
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
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(output).dtype == dtype
        comptime assert type_of(q).rank == 3
        comptime assert type_of(q).dtype == dtype
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(sink_weights).rank == 1
        comptime assert type_of(mha_decode_dispatch_metadata).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        var sink_weights_tt = sink_weights.to_tile_tensor[
            type_of(q).dtype
        ]().as_imm()
        _execute_mha_ragged_paged[
            mask_str=mask_str,
            local_window_size=local_window_size,
            v_head_dim=v_head_dim,
            sink=True,
        ](
            output.to_tile_tensor(),
            q.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            layer_idx,
            scale,
            mha_decode_dispatch_metadata.to_tile_tensor[.int64](),
            mixed_step_split.to_tile_tensor[.uint32](),
            TensorTuple(),
            context,
            OptionalReg[type_of(sink_weights_tt)](sink_weights_tt),
        )


trait _MLADecodeRaggedPagedOp:
    """Implements `attention.mla.decode.ragged.paged`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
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
        scalar_args: Some[Input & Tensor],
        context: DeviceContext,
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
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert (
            type_of(kv_blocks)._shape_types[1].static_value == 1
        ), "Only support only_k=True for MLA decompress"
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        generic_flare_mla_decode_kv_cache_ragged[
            mask_str=mask_str,
            kernels=Self.kernels.Kernels,
        ](
            q.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_collection,
            layer_idx,
            scale,
            output.to_tile_tensor(),
            scalar_args.to_tile_tensor[.int64](),
            context,
        )


@extensibility.register("attention.mla.decode.ragged.paged")
struct Struct_mla_decode_ragged_paged(_MLADecodeRaggedPagedOp):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register("attention.mla.decode.ragged.paged", extensibility.HIP)
struct Struct_mla_decode_ragged_paged_amd(_MLADecodeRaggedPagedOp):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.decode.ragged.paged", SM100)
struct Struct_mla_decode_ragged_paged_sm100(_MLADecodeRaggedPagedOp):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.decode.ragged.paged", SM103)
struct Struct_mla_decode_ragged_paged_sm103(_MLADecodeRaggedPagedOp):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLADecodeRaggedPagedScaledOp:
    """Implements `attention.mla.decode.ragged.paged.scaled`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        per_token_scale_rope_aware: Int = 0,
        quantization_granularity: Int = 640,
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
        kv_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        # Resolves a request's scale pages. Pass `kv_lookup_table` itself when
        # the scales share the values' block-id space; pass a distinct table
        # when they are paged independently.
        kv_scales_lookup_table: Some[Input & Tensor],
        q_scales: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        scalar_args: Some[Input & Tensor],
        context: DeviceContext,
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
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(kv_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(q_scales), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime kv_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(kv_scales_lookup_table).rank == 2
        comptime assert type_of(q_scales).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert (
            type_of(kv_blocks)._shape_types[1].static_value == 1
        ), "Only support only_k=True for MLA decompress"

        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime head_dim = type_of(kv_blocks)._shape_types[5].static_value
        comptime kv_num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime kv_params = KVCacheStaticParams(kv_num_heads, head_dim, True)

        var kv_collection = generic_get_paged_cache_with_scales[
            kv_dtype,
            DType.float32,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]().as_imm()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]().as_imm()),
            _imm_pointer_tile(
                kv_lookup_table.to_tile_tensor[.uint32]().as_imm()
            ),
            _imm_pointer_tile(
                max_prompt_length.to_tile_tensor[.uint32]().as_imm()
            ),
            _imm_pointer_tile(
                max_cache_length.to_tile_tensor[.uint32]().as_imm()
            ),
            _mut_pointer_tile(kv_scales.to_tile_tensor[.float32]()),
            _imm_pointer_tile(
                scales_page_stride.to_tile_tensor[.int64]().as_imm()
            ),
            _imm_pointer_tile(
                kv_scales_lookup_table.to_tile_tensor[.uint32]().as_imm()
            ),
        )

        # Get the q_scales raw pointer for per-token Q scaling. The helper
        # takes a mutable pointer but only reads it; a non-pointer storage
        # policy aborts here at run time.
        var q_scale_ptr = (
            q_scales.to_tile_tensor[.float32]()
            .as_imm()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutAnyOrigin]()
        )

        generic_flare_mla_decode_kv_cache_ragged[
            mask_str=mask_str,
            per_token_scale_rope_aware=per_token_scale_rope_aware != 0,
            kernels=Self.kernels.Kernels,
        ](
            q.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_collection,
            layer_idx,
            scale,
            output.to_tile_tensor(),
            scalar_args.to_tile_tensor[.int64](),
            context,
            q_scale_ptr,
        )


@extensibility.register("attention.mla.decode.ragged.paged.scaled")
struct Struct_mla_decode_ragged_paged_scaled(_MLADecodeRaggedPagedScaledOp):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.decode.ragged.paged.scaled", extensibility.HIP
)
struct Struct_mla_decode_ragged_paged_scaled_amd(_MLADecodeRaggedPagedScaledOp):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.decode.ragged.paged.scaled", SM100)
struct Struct_mla_decode_ragged_paged_scaled_sm100(
    _MLADecodeRaggedPagedScaledOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.decode.ragged.paged.scaled", SM103)
struct Struct_mla_decode_ragged_paged_scaled_sm103(
    _MLADecodeRaggedPagedScaledOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLAPrefillRaggedPagedOp:
    """Implements `attention.mla.prefill.ragged.paged`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        buffer_row_offsets: Some[Input & Tensor],
        cache_offsets: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(buffer_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_offsets), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime qkv_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(k).rank == 3
        comptime assert type_of(v).rank == 3
        comptime assert type_of(buffer_row_offsets).rank == 1
        comptime assert type_of(cache_offsets).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        generic_flare_mla_prefill_kv_cache_ragged[
            mask_str=mask_str,
            kernels=Self.kernels.Kernels,
        ](
            q.to_tile_tensor[qkv_dtype](),
            k.to_tile_tensor[qkv_dtype](),
            v.to_tile_tensor[qkv_dtype](),
            buffer_row_offsets.to_tile_tensor[.uint32](),
            cache_offsets.to_tile_tensor[.uint32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_collection,
            layer_idx,
            scale,
            output.to_tile_tensor(),
            context,
        )


@extensibility.register("attention.mla.prefill.ragged.paged")
struct Struct_mla_prefill_ragged_paged(_MLAPrefillRaggedPagedOp):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register("attention.mla.prefill.ragged.paged", extensibility.HIP)
struct Struct_mla_prefill_ragged_paged_amd(_MLAPrefillRaggedPagedOp):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.prefill.ragged.paged", SM100)
struct Struct_mla_prefill_ragged_paged_sm100(_MLAPrefillRaggedPagedOp):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.prefill.ragged.paged", SM103)
struct Struct_mla_prefill_ragged_paged_sm103(_MLAPrefillRaggedPagedOp):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.prefill.ragged.plan")
struct Struct_mla_prefill_ragged_plan:
    """Registers the `attention.mla.prefill.ragged.plan` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        buffer_row_offsets: Some[Output & Tensor],
        cache_offsets: Some[Output & Tensor],
        buffer_lengths: Some[Output & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        buffer_tok_size: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(buffer_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_offsets), TileTensorable)
        comptime assert conforms_to(type_of(buffer_lengths), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(buffer_row_offsets).rank == 2
        comptime assert type_of(cache_offsets).rank == 2
        comptime assert type_of(buffer_lengths).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_blocks)._shape_types[1].static_value == 1, (
            "Expected is_mla=True for MLA decompress, but found both k and"
            " v dimensions."
        )
        # The plan reads only cache lengths, so it builds the collection
        # without scales whatever the cache format, NVFP4 included. That
        # takes the tile overload: the trait one rejects a uint8 cache.
        var kv_collection = generic_get_paged_cache[
            dtype,
            KVCacheStaticParams(
                type_of(kv_blocks)._shape_types[4].static_value,
                type_of(kv_blocks)._shape_types[5].static_value,
                True,
            ),
            type_of(kv_blocks)._shape_types[3].static_value,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor[dtype]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]().as_imm()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]().as_imm()),
            _imm_pointer_tile(
                kv_lookup_table.to_tile_tensor[.uint32]().as_imm()
            ),
            _imm_pointer_tile(
                max_prompt_length.to_tile_tensor[.uint32]().as_imm()
            ),
            _imm_pointer_tile(
                max_cache_length.to_tile_tensor[.uint32]().as_imm()
            ),
        )
        generic_flare_mla_prefill_ragged_paged_plan(
            input_row_offsets.to_tile_tensor[.uint32](),
            kv_collection,
            layer_idx,
            buffer_tok_size,
            buffer_row_offsets.to_tile_tensor[.uint32](),
            cache_offsets.to_tile_tensor[.uint32](),
            buffer_lengths.to_tile_tensor[.int32](),
            context,
        )


@extensibility.register("attention.mla.decompress.k.cache.ragged.paged")
struct Struct_mla_decompress_k_cache_ragged_paged:
    """Registers the `attention.mla.decompress.k.cache.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        k_latent_buffer: Some[Output & Tensor],
        k_buffer: Some[Output & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(k_latent_buffer), TileTensorable)
        comptime assert conforms_to(type_of(k_buffer), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(k_latent_buffer).rank == 2
        comptime assert type_of(k_buffer).rank == 2
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        generic_flare_mla_decompress_k_cache_ragged_paged(
            buffer_row_offsets_1d.to_tile_tensor[.uint32](),
            cache_offsets_1d.to_tile_tensor[.uint32](),
            buffer_length,
            weight.to_tile_tensor[dtype](),
            kv_collection,
            layer_idx,
            k_latent_buffer.to_tile_tensor[dtype](),
            k_buffer.to_tile_tensor[dtype](),
            context,
        )


trait _MLAPrefillGraphPagedOp:
    """Implements `attention.mla.graph.prefill.paged.fp8`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
        mask_str: StaticString,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        w_k_scale: Some[Input & Tensor],
        w_uv_scale: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(w_k_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uv_scale), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime fp8_dtype = type_of(w_k).dtype
        comptime fp8_scale_dtype = type_of(w_k_scale).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(w_k_scale).rank == 2
        comptime assert type_of(w_uv_scale).rank == 3
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor[dtype](),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.graph.prefill.paged.fp8 is only supported on GPU"

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        mla_prefill_branch_fp8[
            m_scale_granularity=m_scale_granularity,
            n_scale_granularity=n_scale_granularity,
            k_scale_granularity=k_scale_granularity,
            mask_str=mask_str,
            kernels=Self.kernels,
        ](
            output.to_tile_tensor(),
            q.to_tile_tensor[dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor(),
            kv_norm_gamma.to_tile_tensor(),
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            buffer_row_offsets_1d.to_tile_tensor[.uint32](),
            cache_offsets_1d.to_tile_tensor[.uint32](),
            Int(buffer_length),
            w_k.to_tile_tensor(),
            w_k_scale.to_tile_tensor(),
            w_uv.to_tile_tensor[fp8_dtype](),
            w_uv_scale.to_tile_tensor[fp8_scale_dtype](),
            kv_input_fn,
            context,
        )


@extensibility.register("attention.mla.graph.prefill.paged.fp8")
struct Struct_mla_prefill_graph_paged(_MLAPrefillGraphPagedOp):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.paged.fp8", extensibility.HIP
)
struct Struct_mla_prefill_graph_paged_amd(_MLAPrefillGraphPagedOp):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.prefill.paged.fp8", SM100)
struct Struct_mla_prefill_graph_paged_sm100(_MLAPrefillGraphPagedOp):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.prefill.paged.fp8", SM103)
struct Struct_mla_prefill_graph_paged_sm103(_MLAPrefillGraphPagedOp):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLADecodeGraphPagedFP8Op:
    """Implements `attention.mla.graph.decode.paged.fp8`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
        mask_str: StaticString,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        w_uk_scale: Some[Input & Tensor],
        w_uv_scale: Some[Input & Tensor],
        scalar_args: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(w_uk_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uv_scale), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime dtype = type_of(output).dtype
        comptime fp8_dtype = type_of(w_uk).dtype
        comptime fp8_scale_dtype = type_of(w_uk_scale).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(w_uk_scale).rank == 3
        comptime assert type_of(w_uv_scale).rank == 3
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor[dtype](),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.graph.decode.paged.fp8 is only supported on GPU"

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_partitions_proj = Int(
            num_partitions_scalar.to_tile_tensor[.int64]().load[width=1](
                Coord(0)
            )
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged.fp8",
            task_id=get_safe_task_id(context),
        ):
            mla_decode_branch_fp8[
                m_scale_granularity=m_scale_granularity,
                n_scale_granularity=n_scale_granularity,
                k_scale_granularity=k_scale_granularity,
                mask_str=mask_str,
                kernels=Self.kernels,
            ](
                output.to_tile_tensor(),
                q.to_tile_tensor[dtype](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor(),
                w_uk_scale.to_tile_tensor(),
                w_uv.to_tile_tensor[fp8_dtype](),
                w_uv_scale.to_tile_tensor[fp8_scale_dtype](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                num_partitions_in=num_partitions_proj,
            )


@extensibility.register("attention.mla.graph.decode.paged.fp8")
struct Struct_mla_decode_graph_paged_fp8(_MLADecodeGraphPagedFP8Op):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.decode.paged.fp8", extensibility.HIP
)
struct Struct_mla_decode_graph_paged_fp8_amd(_MLADecodeGraphPagedFP8Op):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.decode.paged.fp8", SM100)
struct Struct_mla_decode_graph_paged_fp8_sm100(_MLADecodeGraphPagedFP8Op):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.decode.paged.fp8", SM103)
struct Struct_mla_decode_graph_paged_fp8_sm103(_MLADecodeGraphPagedFP8Op):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@inline(.always)
def _sparse_indices_ptr[
    indices_stride: Int
](
    sparse_indices: TileTensor[DType.int32, address_space=.generic, ...],
    num_tokens: Int,
) raises -> MutPointer[Int32, MutAnyOrigin]:
    """Returns the sparse indices after checking their shape.

    The kernels index the buffer flat, `row * indices_stride + slot`, one row
    per query token.
    """
    comptime assert sparse_indices.rank == 2
    if (
        Int(sparse_indices.dim[0]()) != num_tokens
        or Int(sparse_indices.dim[1]()) != indices_stride
    ):
        raise Error("sparse_indices must be [query tokens, indices_stride]")
    return (
        sparse_indices.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )


@inline(.always)
def _sparse_gather_indices[
    page_size: Int,
    indices_stride: Int,
](
    mut scratch: Optional[DeviceBuffer[DType.int32]],
    sparse_indices: TileTensor[DType.int32, address_space=.generic, ...],
    input_row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_lookup_table: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_blocks: TileTensor,
    ctx: DeviceContext,
) raises -> MutPointer[Int32, MutAnyOrigin]:
    """Remaps the logical `sparse_indices` to physical rows in `scratch`.

    The caller keeps `scratch` alive until its kernels are enqueued.
    """
    var buf = ctx.enqueue_create_buffer[.int32](sparse_indices.num_elements())
    var ptr = buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    paged_sparse_kv_index_remap[page_size, indices_stride](
        ptr,
        sparse_indices,
        input_row_offsets,
        kv_lookup_table,
        kv_blocks,
        ctx,
    )
    scratch = buf^
    return ptr


@inline(.always)
def _sparse_decode_indices[
    page_size: Int,
    indices_stride: Int,
    physical_indices: Bool,
](
    mut scratch: Optional[DeviceBuffer[DType.int32]],
    sparse_indices: TileTensor[DType.int32, address_space=.generic, ...],
    input_row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_lookup_table: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_blocks: TileTensor,
    num_tokens: Int,
    ctx: DeviceContext,
) raises -> MutPointer[Int32, MutAnyOrigin]:
    """Returns the sparse indices the decode branch reads.

    The AMD sparse MLA arm gathers paged physical rows, so logical indices are
    remapped for it here; the SM100 kernels look logical indices up
    themselves. Pair with `_sparse_decode_physical`.
    """
    var indices = _sparse_indices_ptr[indices_stride](
        sparse_indices, num_tokens
    )
    comptime if ctx.target.is_amd_gpu() and not physical_indices:
        return _sparse_gather_indices[page_size, indices_stride](
            scratch,
            sparse_indices,
            input_row_offsets,
            kv_lookup_table,
            kv_blocks,
            ctx,
        )
    return indices


@inline(.always)
def _sparse_decode_physical[physical_indices: Bool]() -> Bool:
    """Returns whether `_sparse_decode_indices` returns physical rows."""
    return physical_indices or DeviceContext[].target.is_amd_gpu()


@inline(.always)
def _sparse_prefill_indices[
    page_size: Int,
    indices_stride: Int,
    cache_dtype: DType,
    num_heads: Int,
    physical_indices: Bool,
    q_dtype: DType = DType.bfloat16,
](
    mut scratch: Optional[DeviceBuffer[DType.int32]],
    sparse_indices: TileTensor[DType.int32, address_space=.generic, ...],
    input_row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_lookup_table: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_blocks: TileTensor[cache_dtype, ...],
    max_seq_len: Int,
    ctx: DeviceContext,
) raises -> OptionalReg[MutPointer[Int32, MutAnyOrigin]]:
    """Returns the remapped rows for the prefill branch of a prefill+decode op.

    Without the indexer's physical rows only the prefill branch needs a remap;
    the decode kernels look logical indices up. The result is empty when the
    indexer supplied physical rows or the batch runs a decode kernel.
    """
    comptime if not physical_indices and not mla_sparse_prefill_on_decode_kernel[
        q_dtype, cache_dtype, num_heads
    ]():
        if not mla_graph_takes_decode_branch[
            cache_dtype, num_heads, sparse_mla=True
        ](max_seq_len):
            return _sparse_gather_indices[page_size, indices_stride](
                scratch,
                sparse_indices,
                input_row_offsets,
                kv_lookup_table,
                kv_blocks,
                ctx,
            )
    return None


def _amd_sparse_decode_partitions(
    batch_size: Int, indices_stride: Int, num_heads: Int, ctx: DeviceContext
) raises -> Optional[Int]:
    """Returns the split-K count an FP8 sparse MLA decode op forwards.

    AMD reads the selected rows in place at a count the op sizes itself
    rather than the graph's scalar, so a host whose heuristic follows the
    context (Mach's SM100 port gives 2 below 1.5k tokens, 4x slower) still
    gets the tuned split. MAX's capture key resolves the same function, so
    it equals the launched split. SM100 caps the split by the top-k mask
    itself, which a count would override, so it gets none.
    """
    comptime if ctx.target.is_amd_gpu():
        return amd_sparse_mla_inplace_decode_num_partitions(
            batch_size,
            indices_stride,
            num_heads,
            ctx.device().multiprocessor_count(),
        )
    return None


def _row_invariant_sparse_decode_partitions[
    num_heads: Int,
    cache_dtype: DType,
    rows_per_request: Int,
    has_topk_lengths: Bool,
    mask_str: StaticString,
](
    input_row_offsets: Some[Input & Tensor],
    indices_stride: Int,
    ctx: DeviceContext,
) -> Optional[Int]:
    """Returns the split-K count a sparse decode op forwards, or `None` to
    leave it to the dispatcher.

    With `rows_per_request` set, the count is the shape-pure one a decode step
    and an unfolded verify of that many rows per request share, so both pin one
    split count regardless of how many rows a request carries or how long the
    cache is (see `sparse_decode_partitions_for_rows`, which also records
    where the split boundaries still follow each launch's own length). For the
    FP8 form the op's verify runs, a verify left unpinned picks the same count
    too, because the op forwards its opt-in to the dispatcher with the pin
    (`row_invariant_verify`); the other in-scope forms keep the dispatcher's
    fitted records. Zero keeps
    the dispatcher's own choice. The op's decode arm never folds and takes no
    extra indices; an FP8 cache excludes NVFP4 index rows, and a fixed top-k
    keeps every row's split length the stride the count is sized for. A
    sliding-window mask would cap the dispatcher's split length below the
    stride, so it is rejected too.
    """
    comptime if rows_per_request == 0:
        return None
    else:
        comptime assert (
            ctx.target._has_blackwell_tcgen05()
        ), "a row-invariant sparse MLA split is sized for the SM100 decode"
        comptime assert (
            cache_dtype == DType.float8_e4m3fn
        ), "a row-invariant sparse MLA split needs the FP8 cache's verify split"
        comptime assert (
            not has_topk_lengths
        ), "a row-invariant sparse MLA split needs a fixed top-k"
        comptime assert (
            mask_str != "sliding_window_causal"
            and mask_str != "sliding_window_noncausal"
        ), "a sliding-window mask caps the split length the count is sized for"
        comptime sm_count = ctx.default_device_info.sm_count
        return sparse_decode_partitions_for_rows[
            num_heads, rows_per_request, sm_count // 2
        ](
            Int(input_row_offsets.shape()[0].value()) - 1,
            indices_stride,
            sm_count,
        )


trait _MLADecodeGraphPagedFP8SparseOp:
    """Implements `attention.mla.graph.decode.paged.fp8.sparse`.

    Each registration picks its kernels.

    Under decode context parallelism (`dcp_size > 1`) every rank of the
    group receives the same lookup table and global `cache_lengths`, and the
    fused latent store writes a new token only on the rank that owns its
    position (`ContextParallelLayout[dcp_size, dcp_interleave]`), at that
    rank's local slot. `dcp_rank` is a host scalar after `selection_lag`;
    outside a group (`dcp_size == 1`) the caller passes 0 and the layout never
    reads it.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
        mask_str: StaticString,
        indices_stride: Int,
        # Whether `sparse_indices` holds the indexer's paged physical rows
        # (`attention.mla.indexer.ragged.float8.paged.remap`) rather than logical
        # token positions, which the kernels look up in the page table.
        physical_indices: Bool,
        # Read-once shared-index MTP fold (KERN-3141). Set from the Python
        # `index_share` op attribute (default False -> per-position path,
        # byte-identical). Forwarded to the decode dispatch as
        # `fold_shared_index`.
        index_share: Bool = False,
        # The sparse index producer's row layout (`SparseRowLayout`), which
        # bounds each row by its closed-form valid length. The defaults are
        # plain top-k, which adds no bound.
        index_kpool: Int = 1,
        index_pool_topk: Int = 0,
        index_kpool_select_tail: Bool = True,
        index_kpool_own_group: Bool = False,
        # Set by the Python wrapper from whether each operand was supplied.
        # An absent operand arrives as a placeholder tensor that is never
        # read; the decode kernels are specialized on its absence.
        has_topk_lengths: Bool = True,
        has_attn_sink: Bool = True,
        # Set from the Python `attn_sink_inert` attribute when the caller knows
        # the sink is inert (-1e38); the AMD sparse arms reject a live one.
        attn_sink_inert: Bool = False,
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        w_uk_scale: Some[Input & Tensor],
        w_uv_scale: Some[Input & Tensor],
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        topk_lengths: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        selection_lag: Int32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(w_uk_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uv_scale), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(topk_lengths), TileTensorable)
        comptime assert conforms_to(type_of(attn_sink), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime fp8_dtype = type_of(w_uk).dtype
        comptime fp8_scale_dtype = type_of(w_uk_scale).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(w_uk_scale).rank == 3
        comptime assert type_of(w_uv_scale).rank == 3
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(topk_lengths).rank == 1
        comptime assert type_of(attn_sink).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(q).dtype == dtype
        comptime assert type_of(w_uv).dtype == fp8_dtype
        comptime assert type_of(w_uv_scale).dtype == fp8_scale_dtype
        comptime assert type_of(kv).dtype == DType.bfloat16
        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.decode.paged.fp8.sparse is only supported"
            " on GPU"
        )
        comptime assert not (index_share and physical_indices), (
            "index_share masks a shared row by logical key position, so it"
            " needs logical sparse_indices"
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_tokens = Int(q.shape()[0].value())
        comptime if has_topk_lengths:
            var required_lengths = Int(input_row_offsets.shape()[0].value()) - 1
            if Int(topk_lengths.shape()[0].value()) < required_lengths:
                raise Error(
                    "topk_lengths does not cover its batch/token domain"
                )

        var topk_lengths_ptr = maybe_null_pointer[has_topk_lengths](
            topk_lengths.to_tile_tensor[.int32]().unsafe_ptr()
        )
        var attn_sink_ptr = maybe_null_pointer[has_attn_sink](
            attn_sink.to_tile_tensor[.float32]().unsafe_ptr()
        )
        # Rows the indexer computed for their own token are packed to a
        # closed-form length (`SparseRowLayout`), which the mask applies
        # without reading them. A shared list serving several query positions
        # needs each slot's logical key position for causality. With one query
        # position per sequence, the shared list is just a reused row, which
        # `selection_lag` bounds, and the fold does not launch.
        var logical_indices_ptr = OptionalReg[MutPointer[Int32, MutAnyOrigin]]()
        comptime if index_share:
            if max_prompt_length.to_tile_tensor[.uint32]().unsafe_ptr()[0] > 1:
                logical_indices_ptr = (
                    sparse_indices.to_tile_tensor[.int32]()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_origin_cast[MutAnyOrigin]()
                )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged.fp8.sparse",
            task_id=get_safe_task_id(context),
        ):
            var gather_indices = _sparse_indices_ptr[indices_stride](
                sparse_indices.to_tile_tensor[.int32](), num_tokens
            )
            mla_decode_branch_fp8[
                m_scale_granularity=m_scale_granularity,
                n_scale_granularity=n_scale_granularity,
                k_scale_granularity=k_scale_granularity,
                mask_str=mask_str,
                sparse_mla=True,
                fold_shared_index=index_share,
                physical_indices=physical_indices,
                sparse_row=SparseRowLayout(
                    kpool=index_kpool,
                    pool_topk=index_pool_topk,
                    select_tail=index_kpool_select_tail,
                    own_group=index_kpool_own_group,
                ),
                attn_sink_inert=attn_sink_inert,
                kernels=Self.kernels,
                dcp_size=dcp_size,
                dcp_interleave=dcp_interleave,
            ](
                output.to_tile_tensor[dtype](),
                q.to_tile_tensor[dtype](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor[fp8_dtype](),
                w_uk_scale.to_tile_tensor[fp8_scale_dtype](),
                w_uv.to_tile_tensor[fp8_dtype](),
                w_uv_scale.to_tile_tensor[fp8_scale_dtype](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                gather_indices,
                indices_stride,
                topk_lengths_ptr,
                attn_sink_ptr,
                num_partitions_in=_amd_sparse_decode_partitions(
                    num_tokens,
                    indices_stride,
                    type_of(q)._shape_types[1].static_value,
                    context,
                ),
                logical_indices=logical_indices_ptr,
                selection_lag=Int(selection_lag),
                dcp_rank=Int(dcp_rank),
            )


@extensibility.register("attention.mla.graph.decode.paged.fp8.sparse")
struct Struct_mla_decode_graph_paged_fp8_sparse(
    _MLADecodeGraphPagedFP8SparseOp
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.decode.paged.fp8.sparse", extensibility.HIP
)
struct Struct_mla_decode_graph_paged_fp8_sparse_amd(
    _MLADecodeGraphPagedFP8SparseOp
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.decode.paged.fp8.sparse", SM100)
struct Struct_mla_decode_graph_paged_fp8_sparse_sm100(
    _MLADecodeGraphPagedFP8SparseOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.decode.paged.fp8.sparse", SM103)
struct Struct_mla_decode_graph_paged_fp8_sparse_sm103(
    _MLADecodeGraphPagedFP8SparseOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLAPrefillGraphBF16PagedOp:
    """Implements `attention.mla.graph.prefill.paged`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.graph.prefill.paged is only supported on GPU"

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        mla_prefill_branch_bf16[
            mask_str=mask_str,
            kernels=Self.kernels,
        ](
            output.to_tile_tensor[.bfloat16](),
            q.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor(),
            kv_norm_gamma.to_tile_tensor(),
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            buffer_row_offsets_1d.to_tile_tensor[.uint32](),
            cache_offsets_1d.to_tile_tensor[.uint32](),
            Int(buffer_length),
            w_k.to_tile_tensor[.bfloat16](),
            w_uv.to_tile_tensor[.bfloat16](),
            kv_input_fn,
            context,
        )


@extensibility.register("attention.mla.graph.prefill.paged")
struct Struct_mla_prefill_graph_bf16_paged(_MLAPrefillGraphBF16PagedOp):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register("attention.mla.graph.prefill.paged", extensibility.HIP)
struct Struct_mla_prefill_graph_bf16_paged_amd(_MLAPrefillGraphBF16PagedOp):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.prefill.paged", SM100)
struct Struct_mla_prefill_graph_bf16_paged_sm100(_MLAPrefillGraphBF16PagedOp):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.prefill.paged", SM103)
struct Struct_mla_prefill_graph_bf16_paged_sm103(_MLAPrefillGraphBF16PagedOp):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLADecodeGraphBF16PagedOp:
    """Implements `attention.mla.graph.decode.paged`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.graph.decode.paged is only supported on GPU"

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_partitions_proj = Int(
            num_partitions_scalar.to_tile_tensor[.int64]().load[width=1](
                Coord(0)
            )
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged",
            task_id=get_safe_task_id(context),
        ):
            mla_decode_branch_bf16[
                mask_str=mask_str,
                kernels=Self.kernels,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                num_partitions_in=num_partitions_proj,
            )


@extensibility.register("attention.mla.graph.decode.paged")
struct Struct_mla_decode_graph_bf16_paged(_MLADecodeGraphBF16PagedOp):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register("attention.mla.graph.decode.paged", extensibility.HIP)
struct Struct_mla_decode_graph_bf16_paged_amd(_MLADecodeGraphBF16PagedOp):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.decode.paged", SM100)
struct Struct_mla_decode_graph_bf16_paged_sm100(_MLADecodeGraphBF16PagedOp):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.decode.paged", SM103)
struct Struct_mla_decode_graph_bf16_paged_sm103(_MLADecodeGraphBF16PagedOp):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLADecodeGraphBF16PagedSparseOp:
    """Implements `attention.mla.graph.decode.paged.sparse`.

    Each registration picks its kernels.

    Under decode context parallelism (`dcp_size > 1`) every rank of the
    group receives the same lookup table and global `cache_lengths`, and the
    fused latent store writes a new token only on the rank that owns its
    position (`ContextParallelLayout[dcp_size, dcp_interleave]`), at that
    rank's local slot. `dcp_rank` is a host scalar after `selection_lag`;
    outside a group (`dcp_size == 1`) the caller passes 0 and the layout never
    reads it.

    `mixed_step_split` is the KV cache's split record
    (`kv_cache.mixed_step_split`): on NVIDIA and AMD gfx950 a valid one
    runs the decode rows and the prompt rows of a mixed step as two views,
    each with its own launch; elsewhere, and with zeros, the batch runs whole.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        indices_stride: Int,
        # Whether `sparse_indices` holds the indexer's paged physical rows
        # (`attention.mla.indexer.ragged.float8.paged.remap`) rather than logical
        # token positions, which the kernels look up in the page table.
        physical_indices: Bool,
        # The sparse index producer's row layout (`SparseRowLayout`), which
        # bounds each row by its closed-form valid length. The defaults are
        # plain top-k, which adds no bound.
        index_kpool: Int = 1,
        index_pool_topk: Int = 0,
        index_kpool_select_tail: Bool = True,
        index_kpool_own_group: Bool = False,
        # Set by the Python wrapper from whether each operand was supplied.
        # An absent operand arrives as a placeholder tensor that is never
        # read; the decode kernels are specialized on its absence.
        has_topk_lengths: Bool = True,
        has_attn_sink: Bool = True,
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
        # Set by the Python wrapper for a model without rope: `q` and `kv`
        # carry no rope columns, and the kernels take both rope parts as the
        # zeros a zero-padded input holds. Off unless set.
        nope_inputs: Bool = False,
        # Whether the latent RMSNorm applies gamma in float32 and rounds once.
        kv_norm_multiply_before_cast: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        topk_lengths: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        selection_lag: Int32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(topk_lengths), TileTensorable)
        comptime assert conforms_to(type_of(attn_sink), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(topk_lengths).rank == 1
        comptime assert type_of(attn_sink).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.graph.decode.paged.sparse is only supported on GPU"

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_tokens = Int(q.shape()[0].value())

        comptime if has_topk_lengths:
            var required_lengths = Int(input_row_offsets.shape()[0].value()) - 1
            if Int(topk_lengths.shape()[0].value()) < required_lengths:
                raise Error(
                    "topk_lengths does not cover its batch/token domain"
                )

        var topk_lengths_ptr = maybe_null_pointer[has_topk_lengths](
            topk_lengths.to_tile_tensor[.int32]().unsafe_ptr()
        )
        var attn_sink_ptr = maybe_null_pointer[has_attn_sink](
            attn_sink.to_tile_tensor[.float32]().unsafe_ptr()
        )

        comptime mla_page_size = type_of(kv_blocks)._shape_types[3].static_value

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged.sparse",
            task_id=get_safe_task_id(context),
        ):
            var scratch_sparse_indices = Optional[DeviceBuffer[DType.int32]]()
            var gather_indices = _sparse_decode_indices[
                mla_page_size,
                indices_stride,
                physical_indices,
            ](
                scratch_sparse_indices,
                sparse_indices.to_tile_tensor[.int32](),
                input_row_offsets.to_tile_tensor[.uint32](),
                kv_lookup_table.to_tile_tensor[.uint32](),
                kv_blocks.to_tile_tensor(),
                num_tokens,
                context,
            )
            # The decode view's split-K count is discarded: this op sizes
            # split-K from its own bound, not the host's count.
            var split, _ = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                num_tokens,
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_decode_branch_bf16[
                mask_str=mask_str,
                sparse_mla=True,
                physical_indices=_sparse_decode_physical[physical_indices](),
                sparse_row=SparseRowLayout(
                    kpool=index_kpool,
                    pool_topk=index_pool_topk,
                    select_tail=index_kpool_select_tail,
                    own_group=index_kpool_own_group,
                ),
                kernels=Self.kernels,
                dcp_size=dcp_size,
                dcp_interleave=dcp_interleave,
                nope_inputs=nope_inputs,
                kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                gather_indices,
                indices_stride,
                topk_lengths_ptr,
                attn_sink_ptr,
                num_partitions_in=None,
                selection_lag=Int(selection_lag),
                dcp_rank=Int(dcp_rank),
                mixed_split=split,
            )
            _ = scratch_sparse_indices^


@extensibility.register("attention.mla.graph.decode.paged.sparse")
struct Struct_mla_decode_graph_bf16_paged_sparse(
    _MLADecodeGraphBF16PagedSparseOp
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.decode.paged.sparse", extensibility.HIP
)
struct Struct_mla_decode_graph_bf16_paged_sparse_amd(
    _MLADecodeGraphBF16PagedSparseOp
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.decode.paged.sparse", SM100)
struct Struct_mla_decode_graph_bf16_paged_sparse_sm100(
    _MLADecodeGraphBF16PagedSparseOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.decode.paged.sparse", SM103)
struct Struct_mla_decode_graph_bf16_paged_sparse_sm103(
    _MLADecodeGraphBF16PagedSparseOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLADecodeGraphBF16PagedSparseNVFP4Op:
    """Implements `attention.mla.graph.decode.paged.sparse.nvfp4`.

    Each registration picks its kernels.

    Under decode context parallelism (`dcp_size > 1`) every rank of the
    group receives the same lookup table and global `cache_lengths`, and the
    fused latent store writes a new token only on the rank that owns its
    position (`ContextParallelLayout[dcp_size, dcp_interleave]`), at that
    rank's local slot. `dcp_rank` is a host scalar after `selection_lag`;
    outside a group (`dcp_size == 1`) the caller passes 0 and the layout never
    reads it.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        indices_stride: Int,
        physical_indices: Bool,
        index_kpool: Int = 1,
        index_pool_topk: Int = 0,
        index_kpool_select_tail: Bool = True,
        index_kpool_own_group: Bool = False,
        has_topk_lengths: Bool = True,
        has_attn_sink: Bool = True,
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        topk_lengths: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        selection_lag: Int32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )
        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.decode.paged.sparse.nvfp4 is only supported"
            " on GPU"
        )
        comptime assert physical_indices, (
            "an NVFP4 MLA cache needs the indexer's physical and scale rows,"
            " not token positions"
        )
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(topk_lengths), TileTensorable)
        comptime assert conforms_to(type_of(attn_sink), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(scales_lookup_table).rank == 2
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(topk_lengths).rank == 1
        comptime assert type_of(attn_sink).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache_with_scales(
            kv_blocks.to_tile_tensor[.uint8](),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            kv_scales.to_tile_tensor[.float8_e4m3fn](),
            scales_page_stride.to_tile_tensor[.int64](),
            scales_lookup_table.to_tile_tensor[.uint32](),
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_tokens = Int(q.shape()[0].value())

        var topk_lengths_ptr = maybe_null_pointer[has_topk_lengths](
            topk_lengths.to_tile_tensor[.int32]().unsafe_ptr()
        )
        var attn_sink_ptr = maybe_null_pointer[has_attn_sink](
            attn_sink.to_tile_tensor[.float32]().unsafe_ptr()
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged.sparse.nvfp4",
            task_id=get_safe_task_id(context),
        ):
            var gather_indices = _sparse_indices_ptr[indices_stride](
                sparse_indices.to_tile_tensor[.int32](), num_tokens
            )
            mla_decode_branch_bf16[
                mask_str=mask_str,
                sparse_mla=True,
                physical_indices=physical_indices,
                sparse_row=SparseRowLayout(
                    kpool=index_kpool,
                    pool_topk=index_pool_topk,
                    select_tail=index_kpool_select_tail,
                    own_group=index_kpool_own_group,
                ),
                kernels=Self.kernels,
                dcp_size=dcp_size,
                dcp_interleave=dcp_interleave,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                gather_indices,
                indices_stride,
                topk_lengths_ptr,
                attn_sink_ptr,
                num_partitions_in=None,
                selection_lag=Int(selection_lag),
                dcp_rank=Int(dcp_rank),
            )


# ===-----------------------------------------------------------------------===#
# Sparse MLA decode for decode context parallelism (`.cp`)
#
# Each rank holds a slice of every request's latent cache and attends over the
# selected rows it owns, compacted to the front of each token's index row with
# a per-token valid length, and stores a new token only if it owns the token's
# position. The ops return the attention LSE next to O so the ranks' partial
# results can be merged. They take no attention sink, k-pool row
# layout, shared-index fold or selection lag. They stay registrations of their
# own because of the LSE: an op's output list is fixed (the graph compiler binds
# no empty variadic), so the base ops could only take it as a placeholder
# output every non-CP caller would then allocate. The CP latent store alone is
# a parameter of the base ops.
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _cp_sparse_lengths_ptr(
    sparse_lengths: TileTensor[DType.int32, address_space=.generic, ...],
    num_tokens: Int,
) raises -> NonNullPointer[DType.int32]:
    """Returns the per-token valid lengths of a `.cp` op after checking them.

    The ops run the sparse decode with `skip_masked_tiles`, under which
    `topk_lengths` holds one count per query token.
    """
    comptime assert sparse_lengths.rank == 1
    if Int(sparse_lengths.dim[0]()) != num_tokens:
        raise Error("sparse_lengths must be [query tokens]")
    return NonNullPointer[DType.int32](sparse_lengths)


@inline(.always)
def _cp_check_rank[dcp_size: Int](dcp_rank: Int32) raises:
    """Raises if `dcp_rank` is not a rank of a group of `dcp_size`."""
    if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
        raise Error(t"dcp_rank {dcp_rank} is outside a group of {dcp_size}")


@inline(.always)
def _cp_lse_ptr(
    lse: TileTensor[DType.float32, address_space=.generic, ...],
    num_tokens: Int,
    num_heads: Int,
) raises -> NonNullPointer[DType.float32]:
    """Returns the LSE output of a `.cp` op after checking its shape."""
    comptime assert lse.rank == 2
    if Int(lse.dim[0]()) != num_tokens or Int(lse.dim[1]()) != num_heads:
        raise Error("lse must be [query tokens, num_heads]")
    return NonNullPointer[DType.float32](lse)


@extensibility.register("attention.mla.graph.decode.paged.fp8.sparse.cp")
struct Struct_mla_decode_graph_paged_fp8_sparse_cp:
    """Registers the `attention.mla.graph.decode.paged.fp8.sparse.cp` graph op.

    `attention.mla.graph.decode.paged.fp8.sparse` for decode context parallelism.
    Each query token `t` attends over the first `sparse_lengths[t]` entries of
    its `sparse_indices` row (0 is allowed), and the op also writes `lse`, the
    attention log-sum-exp per (token, head) in base 2:
    `log2(sum_k exp2(q.k * scale * log2(e)))`, before `W_UV`. A token with no
    keys gets `lse = -inf` and `output = 0`. Ranks merge as
    `w_r = exp2(lse_r - max_r lse_r)`, `O = sum_r w_r O_r / sum_r w_r`.
    `split_len_bound` (>0) bounds every length and sizes split-K in place of
    `indices_stride`; it only affects performance. As in the base op with
    `dcp_size > 1`, the fused latent store writes a new token only on the rank
    that owns its position (`ContextParallelLayout[dcp_size,
    dcp_interleave]`), at that rank's local slot; `dcp_rank` is a host scalar
    after `split_len_bound`.
    SM100 only.
    """

    @inline(.always)
    @staticmethod
    def execute[
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
        mask_str: StaticString,
        dcp_size: Int,
        dcp_interleave: Int,
        indices_stride: Int,
        # Whether `sparse_indices` holds the indexer's paged physical rows
        # rather than logical token positions.
        physical_indices: Bool,
    ](
        output: Some[Output & Tensor],
        lse: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        w_uk_scale: Some[Input & Tensor],
        w_uv_scale: Some[Input & Tensor],
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        sparse_lengths: Some[Input & Tensor],
        split_len_bound: Int32,
        dcp_rank: Int32,
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(lse), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(w_uk_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uv_scale), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(sparse_lengths), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime fp8_dtype = type_of(w_uk).dtype
        comptime fp8_scale_dtype = type_of(w_uk_scale).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(lse).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(w_uk_scale).rank == 3
        comptime assert type_of(w_uv_scale).rank == 3
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(sparse_lengths).rank == 1
        comptime assert type_of(q).dtype == dtype
        comptime assert type_of(w_uv).dtype == fp8_dtype
        comptime assert type_of(w_uv_scale).dtype == fp8_scale_dtype
        comptime assert type_of(kv).dtype == DType.bfloat16
        _cp_check_rank[dcp_size](dcp_rank)
        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.decode.paged.fp8.sparse.cp is only supported"
            " on GPU"
        )
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_tokens = Int(q.shape()[0].value())
        var lengths_ptr = _cp_sparse_lengths_ptr(
            sparse_lengths.to_tile_tensor[.int32](), num_tokens
        )
        var lse_ptr = _cp_lse_ptr(
            lse.to_tile_tensor[.float32](),
            num_tokens,
            type_of(q)._shape_types[1].static_value,
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged.fp8.sparse.cp",
            task_id=get_safe_task_id(context),
        ):
            var gather_indices = _sparse_indices_ptr[indices_stride](
                sparse_indices.to_tile_tensor[.int32](), num_tokens
            )
            # The decode view's split-K count is discarded: this op sizes
            # split-K from its own bound, not the host's count.
            var split, _ = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                num_tokens,
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_decode_branch_fp8[
                kernels=SM100MLAGraph,
                m_scale_granularity=m_scale_granularity,
                n_scale_granularity=n_scale_granularity,
                k_scale_granularity=k_scale_granularity,
                mask_str=mask_str,
                sparse_mla=True,
                physical_indices=physical_indices,
                skip_masked_tiles=True,
                dcp_size=dcp_size,
                dcp_interleave=dcp_interleave,
            ](
                output.to_tile_tensor[dtype](),
                q.to_tile_tensor[dtype](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor[fp8_dtype](),
                w_uk_scale.to_tile_tensor[fp8_scale_dtype](),
                w_uv.to_tile_tensor[fp8_dtype](),
                w_uv_scale.to_tile_tensor[fp8_scale_dtype](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                gather_indices,
                indices_stride,
                lengths_ptr,
                lse_out=lse_ptr,
                split_len_bound=Int(split_len_bound),
                dcp_rank=Int(dcp_rank),
                mixed_split=split,
            )


trait _MLADecodeGraphBF16PagedSparseCpOp:
    """Implements `attention.mla.graph.decode.paged.sparse.cp`.

    `attention.mla.graph.decode.paged.sparse` (BF16 weights, BF16 or FP8 latent
    cache) for decode context parallelism; see
    `attention.mla.graph.decode.paged.fp8.sparse.cp` for the per-token lengths, the
    `lse` output, `split_len_bound`, the CP store and the LSE the backends must
    produce.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        dcp_size: Int,
        dcp_interleave: Int,
        indices_stride: Int,
        physical_indices: Bool,
        # Whether `q` is already absorbed, `[q_nope @ w_uk, q_rope]`, so
        # `w_uk` is not read. Decode context parallelism with a gathered
        # query absorbs each rank's heads before the all-gather.
        q_absorbed: Bool = False,
        # Whether `output` is the latent attention output `[T, H,
        # kv_latent_dim]`, so `w_uv` is not read: the ranks merge latents and
        # each applies `w_uv` to its own heads after the merge.
        latent_output: Bool = False,
    ](
        output: Some[Output & Tensor],
        lse: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        sparse_lengths: Some[Input & Tensor],
        split_len_bound: Int32,
        dcp_rank: Int32,
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(lse), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(sparse_lengths), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(lse).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(sparse_lengths).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        _cp_check_rank[dcp_size](dcp_rank)
        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.graph.decode.paged.sparse.cp is only supported on GPU"
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_tokens = Int(q.shape()[0].value())
        var lengths_ptr = _cp_sparse_lengths_ptr(
            sparse_lengths.to_tile_tensor[.int32](), num_tokens
        )
        var lse_ptr = _cp_lse_ptr(
            lse.to_tile_tensor[.float32](),
            num_tokens,
            type_of(q)._shape_types[1].static_value,
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged.sparse.cp",
            task_id=get_safe_task_id(context),
        ):
            var gather_indices = _sparse_indices_ptr[indices_stride](
                sparse_indices.to_tile_tensor[.int32](), num_tokens
            )
            # The decode view's split-K count is discarded: this op sizes
            # split-K from its own bound, not the host's count.
            var split, _ = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                num_tokens,
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_decode_branch_bf16[
                kernels=Self.kernels,
                mask_str=mask_str,
                sparse_mla=True,
                physical_indices=physical_indices,
                skip_masked_tiles=True,
                dcp_size=dcp_size,
                dcp_interleave=dcp_interleave,
                q_absorbed=q_absorbed,
                latent_output=latent_output,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                gather_indices,
                indices_stride,
                lengths_ptr,
                lse_out=lse_ptr,
                split_len_bound=Int(split_len_bound),
                dcp_rank=Int(dcp_rank),
                mixed_split=split,
            )


@extensibility.register("attention.mla.graph.decode.paged.sparse.cp")
struct Struct_mla_decode_graph_bf16_paged_sparse_cp(
    _MLADecodeGraphBF16PagedSparseCpOp
):
    """Registers the op for any device without its own registration."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register(
    "attention.mla.graph.decode.paged.sparse.cp", extensibility.HIP
)
struct Struct_mla_decode_graph_bf16_paged_sparse_cp_amd(
    _MLADecodeGraphBF16PagedSparseCpOp
):
    """Registers the op for AMD GPUs (gfx950)."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.decode.paged.sparse.cp", SM100)
struct Struct_mla_decode_graph_bf16_paged_sparse_cp_sm100(
    _MLADecodeGraphBF16PagedSparseCpOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.decode.paged.sparse.cp", SM103)
struct Struct_mla_decode_graph_bf16_paged_sparse_cp_sm103(
    _MLADecodeGraphBF16PagedSparseCpOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.decode.paged.sparse.nvfp4.cp")
struct Struct_mla_decode_graph_bf16_paged_sparse_nvfp4_cp:
    """Registers the `attention.mla.graph.decode.paged.sparse.nvfp4.cp` graph op.

    `attention.mla.graph.decode.paged.sparse.nvfp4` for decode context parallelism;
    see `attention.mla.graph.decode.paged.fp8.sparse.cp` for the per-token lengths,
    the `lse` output, `split_len_bound` and the CP store. A row of
    `sparse_indices` is `indices_stride / 2` value rows then as many
    scale-pool rows, and a token's length counts entries of each half: the
    compacted value rows sit at `[0, len)` and their scale rows at
    `[indices_stride / 2, indices_stride / 2 + len)`.

    NVIDIA-only: the packed e2m1 latent rows and their scale pool are
    implemented only by the SM100 sparse decode.
    """

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        dcp_size: Int,
        dcp_interleave: Int,
        indices_stride: Int,
        physical_indices: Bool,
        # Whether `q` is already absorbed, `[q_nope @ w_uk, q_rope]`, so
        # `w_uk` is not read. Decode context parallelism with a gathered
        # query absorbs each rank's heads before the all-gather.
        q_absorbed: Bool = False,
        # Whether `output` is the latent attention output `[T, H,
        # kv_latent_dim]`, so `w_uv` is not read: the ranks merge latents and
        # each applies `w_uv` to its own heads after the merge.
        latent_output: Bool = False,
    ](
        output: Some[Output & Tensor],
        lse: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        sparse_lengths: Some[Input & Tensor],
        split_len_bound: Int32,
        dcp_rank: Int32,
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        _cp_check_rank[dcp_size](dcp_rank)
        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.decode.paged.sparse.nvfp4.cp is only supported"
            " on GPU"
        )
        comptime assert physical_indices, (
            "an NVFP4 MLA cache needs the indexer's physical and scale rows,"
            " not token positions"
        )
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(lse), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(sparse_lengths), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(lse).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(scales_lookup_table).rank == 2
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(sparse_lengths).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        comptime assert not context.target.is_amd_gpu(), (
            "attention.mla.graph.decode.paged.sparse.nvfp4.cp is NVIDIA-only:"
            " the packed NVFP4 latent rows and their scale pool are"
            " implemented only by the SM100 sparse decode."
        )
        var kv_collection = generic_get_paged_cache_with_scales(
            kv_blocks.to_tile_tensor[.uint8](),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            kv_scales.to_tile_tensor[.float8_e4m3fn](),
            scales_page_stride.to_tile_tensor[.int64](),
            scales_lookup_table.to_tile_tensor[.uint32](),
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_tokens = Int(q.shape()[0].value())
        var lengths_ptr = _cp_sparse_lengths_ptr(
            sparse_lengths.to_tile_tensor[.int32](), num_tokens
        )
        var lse_ptr = _cp_lse_ptr(
            lse.to_tile_tensor[.float32](),
            num_tokens,
            type_of(q)._shape_types[1].static_value,
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.decode.paged.sparse.nvfp4.cp",
            task_id=get_safe_task_id(context),
        ):
            var gather_indices = _sparse_indices_ptr[indices_stride](
                sparse_indices.to_tile_tensor[.int32](), num_tokens
            )
            # The decode view's split-K count is discarded: this op sizes
            # split-K from its own bound, not the host's count.
            var split, _ = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                num_tokens,
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_decode_branch_bf16[
                kernels=SM100MLAGraph,
                mask_str=mask_str,
                sparse_mla=True,
                physical_indices=physical_indices,
                skip_masked_tiles=True,
                dcp_size=dcp_size,
                dcp_interleave=dcp_interleave,
                q_absorbed=q_absorbed,
                latent_output=latent_output,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                gather_indices,
                indices_stride,
                lengths_ptr,
                lse_out=lse_ptr,
                split_len_bound=Int(split_len_bound),
                dcp_rank=Int(dcp_rank),
                mixed_split=split,
            )


@extensibility.register("attention.mla.graph.decode.paged.sparse.nvfp4")
struct Struct_mla_decode_graph_bf16_paged_sparse_nvfp4(
    _MLADecodeGraphBF16PagedSparseNVFP4Op
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.decode.paged.sparse.nvfp4", extensibility.HIP
)
struct Struct_mla_decode_graph_bf16_paged_sparse_nvfp4_amd(
    _MLADecodeGraphBF16PagedSparseNVFP4Op
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.decode.paged.sparse.nvfp4", SM100)
struct Struct_mla_decode_graph_bf16_paged_sparse_nvfp4_sm100(
    _MLADecodeGraphBF16PagedSparseNVFP4Op
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.decode.paged.sparse.nvfp4", SM103)
struct Struct_mla_decode_graph_bf16_paged_sparse_nvfp4_sm103(
    _MLADecodeGraphBF16PagedSparseNVFP4Op
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLAPrefillGraphDecodePagedFP8Op:
    """Implements `attention.mla.graph.prefill.decode.paged.fp8`.

    Each registration picks its kernels.

    `mixed_step_split` is the KV cache's split record; zeros keep the
    whole-batch route.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
        mask_str: StaticString,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        w_k_scale: Some[Input & Tensor],
        w_uk_scale: Some[Input & Tensor],
        w_uv_scale: Some[Input & Tensor],
        scalar_args: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(w_k_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uk_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uv_scale), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime fp8_dtype = type_of(w_k).dtype
        comptime fp8_scale_dtype = type_of(w_k_scale).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(w_k_scale).rank == 2
        comptime assert type_of(w_uk_scale).rank == 3
        comptime assert type_of(w_uv_scale).rank == 3
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.prefill.decode.paged.fp8 is only supported"
            " on GPU"
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_partitions_proj = Int(
            num_partitions_scalar.to_tile_tensor[.int64]().load[width=1](
                Coord(0)
            )
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.prefill.decode.paged.fp8",
            task_id=get_safe_task_id(context),
        ):
            var split, decode_num_partitions = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                Int(q.to_tile_tensor().dim[0]()),
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_prefill_decode_graph_fp8[
                m_scale_granularity=m_scale_granularity,
                n_scale_granularity=n_scale_granularity,
                k_scale_granularity=k_scale_granularity,
                mask_str=mask_str,
                kernels=Self.kernels,
            ](
                output.to_tile_tensor(),
                q.to_tile_tensor[dtype](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                buffer_row_offsets_1d.to_tile_tensor[.uint32](),
                cache_offsets_1d.to_tile_tensor[.uint32](),
                Int(buffer_length),
                Int(kv_collection.max_seq_length),
                w_k.to_tile_tensor(),
                w_k_scale.to_tile_tensor(),
                w_uk.to_tile_tensor[fp8_dtype](),
                w_uk_scale.to_tile_tensor[fp8_scale_dtype](),
                w_uv.to_tile_tensor[fp8_dtype](),
                w_uv_scale.to_tile_tensor[fp8_scale_dtype](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                num_partitions_in=num_partitions_proj,
                mixed_split=split,
                decode_num_partitions=decode_num_partitions,
            )


@extensibility.register("attention.mla.graph.prefill.decode.paged.fp8")
struct Struct_mla_prefill_graph_decode_paged_fp8(
    _MLAPrefillGraphDecodePagedFP8Op
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.fp8", extensibility.HIP
)
struct Struct_mla_prefill_graph_decode_paged_fp8_amd(
    _MLAPrefillGraphDecodePagedFP8Op
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.prefill.decode.paged.fp8", SM100)
struct Struct_mla_prefill_graph_decode_paged_fp8_sm100(
    _MLAPrefillGraphDecodePagedFP8Op
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.prefill.decode.paged.fp8", SM103)
struct Struct_mla_prefill_graph_decode_paged_fp8_sm103(
    _MLAPrefillGraphDecodePagedFP8Op
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLAPrefillGraphDecodePagedFP8SparseOp:
    """Implements `attention.mla.graph.prefill.decode.paged.fp8.sparse`.

    Each registration picks its kernels.

    `mixed_step_split` is the KV cache's split record; zeros keep the
    whole-batch route.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
        mask_str: StaticString,
        indices_stride: Int,
        # Whether `sparse_indices` holds the indexer's paged physical rows
        # (`attention.mla.indexer.ragged.float8.paged.remap`) rather than logical
        # token positions, which decode looks up in the page table and prefill
        # remaps first.
        physical_indices: Bool,
        # Set by the Python wrapper from whether each operand was supplied.
        # An absent operand arrives as a placeholder tensor that is never
        # read; the decode kernels are specialized on its absence.
        has_topk_lengths: Bool = True,
        has_attn_sink: Bool = True,
        # The sparse index producer's row layout (`SparseRowLayout`), which
        # bounds each row by its closed-form valid length. The defaults are
        # plain top-k, which adds no bound.
        index_kpool: Int = 1,
        index_pool_topk: Int = 0,
        index_kpool_select_tail: Bool = True,
        index_kpool_own_group: Bool = False,
        # Set from the Python `attn_sink_inert` attribute when the caller knows
        # the sink is inert (-1e38); the AMD sparse arms reject a live one.
        attn_sink_inert: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        w_k_scale: Some[Input & Tensor],
        w_uk_scale: Some[Input & Tensor],
        w_uv_scale: Some[Input & Tensor],
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        topk_lengths: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        selection_lag: Int32,
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(w_k_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uk_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_uv_scale), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(topk_lengths), TileTensorable)
        comptime assert conforms_to(type_of(attn_sink), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(w_k_scale).rank == 2
        comptime assert type_of(w_uk_scale).rank == 3
        comptime assert type_of(w_uv_scale).rank == 3
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(topk_lengths).rank == 1
        comptime assert type_of(attn_sink).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        comptime dtype = type_of(output).dtype
        comptime fp8_dtype = type_of(w_k).dtype
        comptime fp8_scale_dtype = type_of(w_k_scale).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(q).dtype == dtype
        comptime assert type_of(w_uk).dtype == fp8_dtype
        comptime assert type_of(w_uv).dtype == fp8_dtype
        comptime assert type_of(w_uk_scale).dtype == fp8_scale_dtype
        comptime assert type_of(w_uv_scale).dtype == fp8_scale_dtype
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert type_of(mixed_step_split).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.prefill.decode.paged.fp8.sparse is only"
            " supported on GPU"
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        comptime mla_page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime num_heads = type_of(q)._shape_types[1].static_value
        var num_tokens = Int(q.shape()[0].value())

        comptime if has_topk_lengths:
            mla_sparse_check_topk_lengths[cache_dtype, num_heads](
                Int(topk_lengths.shape()[0].value()),
                Int(input_row_offsets.shape()[0].value()) - 1,
                num_tokens,
                Int(
                    max_prompt_length.to_tile_tensor[.uint32]().unsafe_ptr()[0]
                ),
            )

        var topk_lengths_ptr = maybe_null_pointer[has_topk_lengths](
            topk_lengths.to_tile_tensor[.int32]().unsafe_ptr()
        )
        var attn_sink_ptr = maybe_null_pointer[has_attn_sink](
            attn_sink.to_tile_tensor[.float32]().unsafe_ptr()
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.prefill.decode.paged.fp8.sparse",
            task_id=get_safe_task_id(context),
        ):
            var decode_indices = _sparse_indices_ptr[indices_stride](
                sparse_indices.to_tile_tensor[.int32](), num_tokens
            )
            var scratch_sparse_indices = Optional[DeviceBuffer[DType.int32]]()
            var prefill_indices = _sparse_prefill_indices[
                mla_page_size,
                indices_stride,
                cache_dtype,
                num_heads,
                physical_indices,
                q_dtype=dtype,
            ](
                scratch_sparse_indices,
                sparse_indices.to_tile_tensor[.int32](),
                input_row_offsets.to_tile_tensor[.uint32](),
                kv_lookup_table.to_tile_tensor[.uint32](),
                kv_blocks.to_tile_tensor(),
                Int(kv_collection.max_seq_length),
                context,
            )
            var split, decode_num_partitions = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                Int(q.to_tile_tensor().dim[0]()),
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_prefill_decode_graph_fp8[
                m_scale_granularity=m_scale_granularity,
                n_scale_granularity=n_scale_granularity,
                k_scale_granularity=k_scale_granularity,
                mask_str=mask_str,
                sparse_mla=True,
                sparse_indices_stride=indices_stride,
                physical_indices=physical_indices,
                # TODO(KERN-3141): fold a shared row here once the decode
                # branch takes the logical positions to mask it by.
                sparse_row=SparseRowLayout(
                    kpool=index_kpool,
                    pool_topk=index_pool_topk,
                    select_tail=index_kpool_select_tail,
                    own_group=index_kpool_own_group,
                ),
                attn_sink_inert=attn_sink_inert,
                kernels=Self.kernels,
            ](
                output.to_tile_tensor[dtype](),
                q.to_tile_tensor[dtype](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                buffer_row_offsets_1d.to_tile_tensor[.uint32](),
                cache_offsets_1d.to_tile_tensor[.uint32](),
                Int(buffer_length),
                Int(kv_collection.max_seq_length),
                w_k.to_tile_tensor[fp8_dtype](),
                w_k_scale.to_tile_tensor[fp8_scale_dtype](),
                w_uk.to_tile_tensor[fp8_dtype](),
                w_uk_scale.to_tile_tensor[fp8_scale_dtype](),
                w_uv.to_tile_tensor[fp8_dtype](),
                w_uv_scale.to_tile_tensor[fp8_scale_dtype](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                decode_indices,
                indices_stride,
                topk_lengths_ptr,
                attn_sink_ptr,
                num_partitions_in=_amd_sparse_decode_partitions(
                    num_tokens,
                    indices_stride,
                    num_heads,
                    context,
                ),
                prefill_d_indices=prefill_indices,
                selection_lag=Int(selection_lag),
                mixed_split=split,
                decode_num_partitions=decode_num_partitions,
            )
            _ = scratch_sparse_indices^


@extensibility.register("attention.mla.graph.prefill.decode.paged.fp8.sparse")
struct Struct_mla_prefill_graph_decode_paged_fp8_sparse(
    _MLAPrefillGraphDecodePagedFP8SparseOp
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.fp8.sparse", extensibility.HIP
)
struct Struct_mla_prefill_graph_decode_paged_fp8_sparse_amd(
    _MLAPrefillGraphDecodePagedFP8SparseOp
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.fp8.sparse", SM100
)
struct Struct_mla_prefill_graph_decode_paged_fp8_sparse_sm100(
    _MLAPrefillGraphDecodePagedFP8SparseOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.fp8.sparse", SM103
)
struct Struct_mla_prefill_graph_decode_paged_fp8_sparse_sm103(
    _MLAPrefillGraphDecodePagedFP8SparseOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLAPrefillGraphDecodeBF16PagedOp:
    """Implements `attention.mla.graph.prefill.decode.paged`.

    Each registration picks its kernels.

    `mixed_step_split` is the KV cache's split record; zeros keep the
    whole-batch route.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        # Set by the Python wrapper from whether the caller supplied one. An
        # absent gate arrives as a placeholder tensor that is never read, and
        # the projection keeps its ungated store.
        has_output_gate: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        output_gate: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(output_gate), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime if has_output_gate:
            comptime assert (
                type_of(output_gate).rank == 2
            ), "the MLA output gate is [tokens, num_heads * v_head_dim]"
            comptime assert (
                type_of(output_gate).dtype == DType.bfloat16
            ), "the MLA output gate is bfloat16, like the output"
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.graph.prefill.decode.paged is only supported on GPU"

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_partitions_proj = Int(
            num_partitions_scalar.to_tile_tensor[.int64]().load[width=1](
                Coord(0)
            )
        )

        # The output gate is a row slice of the fused input projection, so it
        # keeps the parent's row stride; an absent one arrives as a placeholder
        # and is never read.
        var output_gate_ptr = maybe_null_pointer[present=has_output_gate](
            output_gate.to_tile_tensor[.bfloat16]().unsafe_ptr()
        )
        var output_gate_row_stride = 0
        comptime if has_output_gate:
            var gate_strides = output_gate.to_tile_tensor[
                .bfloat16
            ]().layout.stride_coord()
            output_gate_row_stride = Int(gate_strides[0])
            # Both gate consumers (`_mla_gated_w_uv`,
            # `_mla_apply_output_gate`) address the gate's columns as
            # contiguous, so a column-strided gate would read wrong
            # addresses; fail fast instead.
            var gate_col_stride = Int(gate_strides[1])
            if gate_col_stride != 1:
                raise Error(
                    t"the MLA output gate must have column stride 1, got"
                    t" {gate_col_stride}"
                )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.prefill.decode.paged",
            task_id=get_safe_task_id(context),
        ):
            var split, decode_num_partitions = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                Int(q.to_tile_tensor().dim[0]()),
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_prefill_decode_graph_bf16[
                mask_str=mask_str,
                OutputGatePtrType=type_of(output_gate_ptr),
                kernels=Self.kernels,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                buffer_row_offsets_1d.to_tile_tensor[.uint32](),
                cache_offsets_1d.to_tile_tensor[.uint32](),
                Int(buffer_length),
                Int(kv_collection.max_seq_length),
                w_k.to_tile_tensor[.bfloat16](),
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                num_partitions_in=num_partitions_proj,
                mixed_split=split,
                decode_num_partitions=decode_num_partitions,
                output_gate=output_gate_ptr,
                output_gate_row_stride=output_gate_row_stride,
            )


@extensibility.register("attention.mla.graph.prefill.decode.paged")
struct Struct_mla_prefill_graph_decode_bf16_paged(
    _MLAPrefillGraphDecodeBF16PagedOp
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged", extensibility.HIP
)
struct Struct_mla_prefill_graph_decode_bf16_paged_amd(
    _MLAPrefillGraphDecodeBF16PagedOp
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.mla.graph.prefill.decode.paged", SM100)
struct Struct_mla_prefill_graph_decode_bf16_paged_sm100(
    _MLAPrefillGraphDecodeBF16PagedOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.graph.prefill.decode.paged", SM103)
struct Struct_mla_prefill_graph_decode_bf16_paged_sm103(
    _MLAPrefillGraphDecodeBF16PagedOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.mla.store.ragged.paged")
struct Struct_mla_store_ragged_paged:
    """Registers the `attention.mla.store.ragged.paged` graph op with the graph
    compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
    ](
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        epsilon: Float32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        """Stores raw MLA latent rows into the paged cache, normed and roped.

        The store half of `attention.mla.graph.prefill.decode.paged` without the
        attention: each row of `kv` -- a request's `token_idx`-th row, found
        via `input_row_offsets` -- is RMSNormed on its first `kv_lora_rank`
        elements against `kv_norm_gamma`, roped on its trailing rope slice at
        its absolute position `cache_length + token_idx` through `freqs_cis`,
        cast to the cache dtype, and written to `kv_blocks`. Rows a
        speculative drafter stores but never queries need this; the attention
        op always attends every query row, so it cannot stand in for the
        store.

        Args:
            kv: Raw (un-normalized) latent rows, `[total_seq_len,
                kv_lora_rank + qk_rope_head_dim]`, bfloat16.
            input_row_offsets: Row offsets per request, `[batch + 1]`.
            freqs_cis: Interleaved RoPE table, `[max_position,
                qk_rope_head_dim]`; row `cache_length + token_idx` ropes a row.
            kv_norm_gamma: RMSNorm gamma, `[kv_lora_rank]`.
            kv_blocks: The paged cache's blocks, `[pages, 1, layers,
                page_size, 1, kv_lora_rank + qk_rope_head_dim]`.
            page_stride: Page-to-page distance in elements; -1 when packed.
            cache_lengths: Cached tokens per request, `[batch]`.
            kv_lookup_table: Page lookup table, `[batch, pages_per_seq]`.
            max_prompt_length: The batch's max prompt length, `[1]`.
            max_cache_length: The batch's max cache length, `[1]`.
            layer_idx: Layer of the cache to write.
            epsilon: RMSNorm epsilon.
            dcp_rank: This rank's index in the context-parallel group, a host
                scalar. Outside a group (`dcp_size == 1`) it is 0 and the
                layout never reads it.
            context: Device context for GPU execution.
        """
        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.store.ragged.paged is only supported on GPU"
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        comptime cache_head_size = type_of(kv_blocks)._shape_types[
            5
        ].static_value
        comptime kv_norm_dim = type_of(kv_norm_gamma)._shape_types[
            0
        ].static_value
        comptime assert (
            type_of(kv)._shape_types[1].static_value == cache_head_size
        ), "kv's width must equal the MLA cache's head size"
        comptime assert (
            cache_head_size > kv_norm_dim
        ), "the store op needs a rope slice: a cache row wider than kv_norm_dim"

        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )

        var num_rows = Int(kv.shape()[0].value())
        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.store.ragged.paged",
            task_id=get_safe_task_id(context),
        ):
            mla_store_ragged_paged[
                dcp_size=dcp_size, dcp_interleave=dcp_interleave
            ](
                num_rows,
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                epsilon,
                kv_input_fn,
                context,
                Int(dcp_rank),
            )


@extensibility.register("attention.mla.store.ragged.paged.nvfp4")
struct Struct_mla_store_ragged_paged_nvfp4:
    """Registers the `attention.mla.store.ragged.paged.nvfp4` graph op with the
    graph compiler.

    The scaled counterpart of `attention.mla.store.ragged.paged`. A packed
    NVFP4 latent carries a scale pool beside its values, and the unscaled
    registration has no operands to take one, so the two are separate
    registrations rather than one with optional inputs. The cache operands
    arrive in the order `flatten_without_attention_dispatch_metadata` emits
    for quantized cache params.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
    ](
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        epsilon: Float32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        """Stores raw MLA latent rows into a packed NVFP4 paged cache.

        Behaves as `attention.mla.store.ragged.paged`, writing each row of
        `kv` normed, roped and quantized at its absolute position
        `cache_length + token_idx`, but against a cache whose rows are packed
        e2m1 bytes with a per-group scale. The row's trailing rope dims stay
        unscaled FP8, so a row's logical width is twice its scaled prefix
        plus that tail.

        Args:
            kv: Raw (un-normalized) latent rows, `[total_seq_len,
                kv_lora_rank + qk_rope_head_dim]`, bfloat16.
            input_row_offsets: Row offsets per request, `[batch + 1]`.
            freqs_cis: Interleaved RoPE table, `[max_position,
                qk_rope_head_dim]`; row `cache_length + token_idx` ropes a row.
            kv_norm_gamma: RMSNorm gamma, `[kv_lora_rank]`.
            kv_blocks: The paged cache's packed blocks, `[pages, 1, layers,
                page_size, 1, packed_row_bytes]`.
            page_stride: Page-to-page distance in elements; -1 when packed.
            cache_lengths: Cached tokens per request, `[batch]`.
            kv_lookup_table: Page lookup table, `[batch, pages_per_seq]`.
            max_prompt_length: The batch's max prompt length, `[1]`.
            max_cache_length: The batch's max cache length, `[1]`.
            kv_scales: The scale pool, `kv_blocks`'s shape with its last
                dimension the scales per row.
            scales_page_stride: Page-to-page distance of `kv_scales`, which
                pads independently of the values.
            scales_lookup_table: Page lookup table of the scales.
            layer_idx: Layer of the cache to write.
            epsilon: RMSNorm epsilon.
            dcp_rank: This rank's index in the context-parallel group, a host
                scalar. Outside a group (`dcp_size == 1`) it is 0 and the
                layout never reads it.
            context: Device context for GPU execution.
        """
        comptime assert (
            context.target.is_gpu()
        ), "attention.mla.store.ragged.paged.nvfp4 is only supported on GPU"
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(scales_lookup_table), TileTensorable
        )
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime scale_dtype = type_of(kv_scales).dtype
        comptime assert (
            cache_dtype == DType.uint8 and scale_dtype == DType.float8_e4m3fn
        ), "the nvfp4 store takes uint8 values with e4m3 scales"
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(scales_lookup_table).rank == 2
        comptime assert type_of(kv).dtype == DType.bfloat16

        comptime cache_row_bytes = type_of(kv_blocks)._shape_types[
            5
        ].static_value
        comptime scales_per_row = type_of(kv_scales)._shape_types[
            5
        ].static_value
        comptime kv_norm_dim = type_of(kv_norm_gamma)._shape_types[
            0
        ].static_value
        comptime fp8_tail = _scaled_cache_fp8_tail_size[
            cache_dtype, scale_dtype
        ](cache_row_bytes, scales_per_row)
        # Two e2m1 values share a byte over the scaled prefix; the rope dims
        # past the last scale are already one FP8 byte each.
        comptime logical_head_size = (
            2 * (cache_row_bytes - fp8_tail) + fp8_tail
        )
        comptime assert (
            fp8_tail > 0
        ), "the store op needs a rope slice: a row with FP8 tail bytes"
        comptime assert (
            type_of(kv)._shape_types[1].static_value == logical_head_size
        ), "kv's width must equal the cache row's logical head size"
        comptime assert (
            logical_head_size > kv_norm_dim
        ), "the cache row's logical width must exceed kv_norm_dim"

        var kv_collection = generic_get_paged_cache_with_scales(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            kv_scales.to_tile_tensor(),
            scales_page_stride.to_tile_tensor[.int64](),
            scales_lookup_table.to_tile_tensor[.uint32](),
        )

        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )

        var num_rows = Int(kv.shape()[0].value())
        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.store.ragged.paged.nvfp4",
            task_id=get_safe_task_id(context),
        ):
            mla_store_ragged_paged[
                dcp_size=dcp_size, dcp_interleave=dcp_interleave
            ](
                num_rows,
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                epsilon,
                kv_input_fn,
                context,
                Int(dcp_rank),
            )


@inline(.always)
def _mla_mixed_split(
    mixed_step_split: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    num_partitions_scalar: TileTensor[
        mut=False, DType.int64, address_space=.generic, ...
    ],
    input_row_offsets: TileTensor[
        mut=False, DType.uint32, address_space=.generic, ...
    ],
    scalar_args: TileTensor[
        mut=False, DType.int64, address_space=.generic, ...
    ],
    q_rows: Int,
    max_seq_length: Int,
    max_cache_length: Int,
    context: DeviceContext,
) raises -> Tuple[Optional[MixedSplit], Optional[Int]]:
    """Returns the split the record describes for an MLA combined op and
    the decode view's split-K count, or None for both to keep the
    whole-batch route. The dispatch buffer must be packed and hold both
    views' metadata."""
    comptime if not (
        context.target.is_nvidia_gpu() or context.target.is_amd_gpu()
    ):
        return (None, None)
    if Int(num_partitions_scalar.dim[0]()) < 2:
        return (None, None)
    var decode_num_partitions = Int(num_partitions_scalar[1])
    if decode_num_partitions <= 0:
        return (None, None)
    if max_seq_length <= MIXED_STEP_DECODE_WIDTH:
        return (None, None)
    if not (
        is_packed(mixed_step_split)
        and is_packed(input_row_offsets)
        and is_packed(scalar_args)
    ):
        return (None, None)
    if Int(scalar_args.dim[0]()) < 6:
        return (None, None)
    var batch = Int(input_row_offsets.dim[0]()) - 1
    var split = read_mixed_split(
        mixed_step_split,
        batch,
        q_rows,
        max_seq_length,
        max_cache_length,
    )
    if split:
        return (split, Optional[Int](decode_num_partitions))
    return (None, None)


trait _MLAPrefillGraphDecodePagedSparseOp:
    """Implements `attention.mla.graph.prefill.decode.paged.sparse`.

    Each registration picks its kernels.

    `mixed_step_split` is the KV cache's split record
    (`kv_cache.mixed_step_split`).
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        indices_stride: Int,
        # Whether `sparse_indices` holds the indexer's paged physical rows
        # (`attention.mla.indexer.ragged.float8.paged.remap`) rather than logical
        # token positions, which decode looks up in the page table and prefill
        # remaps first.
        physical_indices: Bool,
        # Set by the Python wrapper from whether each operand was supplied.
        # An absent operand arrives as a placeholder tensor that is never
        # read; the decode kernels are specialized on its absence.
        has_topk_lengths: Bool = True,
        has_attn_sink: Bool = True,
        # The sparse index producer's row layout (`SparseRowLayout`), which
        # bounds each row by its closed-form valid length. The defaults are
        # plain top-k, which adds no bound.
        index_kpool: Int = 1,
        index_pool_topk: Int = 0,
        index_kpool_select_tail: Bool = True,
        index_kpool_own_group: Bool = False,
        # Verify height whose split-K count every decode launch of this op
        # takes, so a row's result does not depend on how many rows its
        # request carries; see `_row_invariant_sparse_decode_partitions`.
        # Zero leaves the split to the dispatcher.
        split_rows_per_request: Int = 0,
        # Whether the latent RMSNorm applies gamma in float32 and rounds once.
        kv_norm_multiply_before_cast: Bool = False,
        # Whether row `t` of `sparse_indices` is the causal window of token
        # `t`: the positions `max(t - stride + 1, 0) .. t` in order, valid
        # entries first and `-1` after them. SM100 then runs the packed-window
        # prefill kernel for a prefill batch; see
        # `mla_sm100_prefill_sparse_window`.
        index_is_window: Bool = False,
        # Whether `q` is unscaled and the op applies SSMax from the three
        # trailing operands; absent operands are placeholders never read.
        has_ssmax: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        topk_lengths: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        selection_lag: Int32,
        mixed_step_split: Some[Input & Tensor],
        ssmax_log: Some[Input & Tensor],
        ssmax_s: Some[Input & Tensor],
        ssmax_b: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(topk_lengths), TileTensorable)
        comptime assert conforms_to(type_of(attn_sink), TileTensorable)
        comptime assert conforms_to(type_of(ssmax_log), TileTensorable)
        comptime assert conforms_to(type_of(ssmax_s), TileTensorable)
        comptime assert conforms_to(type_of(ssmax_b), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(topk_lengths).rank == 1
        comptime assert type_of(attn_sink).rank == 1
        comptime if has_ssmax:
            comptime assert type_of(ssmax_log).rank == 1
            comptime assert type_of(ssmax_s).rank == 1
            comptime assert type_of(ssmax_b).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert type_of(mixed_step_split).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.prefill.decode.paged.sparse is only supported"
            " on GPU"
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        comptime mla_page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime num_heads = type_of(q)._shape_types[1].static_value
        var num_tokens = Int(q.shape()[0].value())

        comptime if has_topk_lengths:
            mla_sparse_check_topk_lengths[cache_dtype, num_heads](
                Int(topk_lengths.shape()[0].value()),
                Int(input_row_offsets.shape()[0].value()) - 1,
                num_tokens,
                Int(
                    max_prompt_length.to_tile_tensor[.uint32]().unsafe_ptr()[0]
                ),
            )

        var topk_lengths_ptr = maybe_null_pointer[has_topk_lengths](
            topk_lengths.to_tile_tensor[.int32]().unsafe_ptr()
        )
        var attn_sink_ptr = maybe_null_pointer[has_attn_sink](
            attn_sink.to_tile_tensor[.float32]().unsafe_ptr()
        )
        var ssmax_log_ptr = maybe_null_pointer[has_ssmax](
            ssmax_log.to_tile_tensor[.bfloat16]().unsafe_ptr()
        )
        var ssmax_s_ptr = maybe_null_pointer[has_ssmax](
            ssmax_s.to_tile_tensor[.bfloat16]().unsafe_ptr()
        )
        var ssmax_b_ptr = maybe_null_pointer[has_ssmax](
            ssmax_b.to_tile_tensor[.bfloat16]().unsafe_ptr()
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.prefill.decode.paged.sparse",
            task_id=get_safe_task_id(context),
        ):
            comptime decode_physical = _sparse_decode_physical[
                physical_indices
            ]()
            var scratch_decode_indices = Optional[DeviceBuffer[DType.int32]]()
            var decode_indices = _sparse_decode_indices[
                mla_page_size,
                indices_stride,
                physical_indices,
            ](
                scratch_decode_indices,
                sparse_indices.to_tile_tensor[.int32](),
                input_row_offsets.to_tile_tensor[.uint32](),
                kv_lookup_table.to_tile_tensor[.uint32](),
                kv_blocks.to_tile_tensor(),
                num_tokens,
                context,
            )
            var scratch_sparse_indices = Optional[DeviceBuffer[DType.int32]]()
            var prefill_indices = _sparse_prefill_indices[
                mla_page_size,
                indices_stride,
                cache_dtype,
                num_heads,
                decode_physical,
            ](
                scratch_sparse_indices,
                sparse_indices.to_tile_tensor[.int32](),
                input_row_offsets.to_tile_tensor[.uint32](),
                kv_lookup_table.to_tile_tensor[.uint32](),
                kv_blocks.to_tile_tensor(),
                Int(kv_collection.max_seq_length),
                context,
            )
            var split, decode_num_partitions = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                Int(q.to_tile_tensor().dim[0]()),
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_prefill_decode_graph_bf16[
                mask_str=mask_str,
                sparse_mla=True,
                sparse_indices_stride=indices_stride,
                physical_indices=decode_physical,
                sparse_row=SparseRowLayout(
                    kpool=index_kpool,
                    pool_topk=index_pool_topk,
                    select_tail=index_kpool_select_tail,
                    own_group=index_kpool_own_group,
                ),
                index_is_window=index_is_window,
                kernels=Self.kernels,
                kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                buffer_row_offsets_1d.to_tile_tensor[.uint32](),
                cache_offsets_1d.to_tile_tensor[.uint32](),
                Int(buffer_length),
                Int(kv_collection.max_seq_length),
                w_k.to_tile_tensor[.bfloat16](),
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                decode_indices,
                indices_stride,
                topk_lengths_ptr,
                attn_sink_ptr,
                num_partitions_in=_row_invariant_sparse_decode_partitions[
                    num_heads,
                    cache_dtype,
                    split_rows_per_request,
                    has_topk_lengths,
                    mask_str,
                ](input_row_offsets, indices_stride, context),
                # The pin's own verify is the one launch whose split the
                # dispatcher sizes from the shape rather than the cache; see
                # `_mla_decode_split`.
                row_invariant_verify=split_rows_per_request > 0,
                prefill_d_indices=prefill_indices,
                selection_lag=Int(selection_lag),
                mixed_split=split,
                decode_num_partitions=decode_num_partitions,
                ssmax_log=ssmax_log_ptr,
                ssmax_s=ssmax_s_ptr,
                ssmax_b=ssmax_b_ptr,
            )
            _ = scratch_decode_indices^
            _ = scratch_sparse_indices^


@extensibility.register("attention.mla.graph.prefill.decode.paged.sparse")
struct Struct_mla_prefill_graph_decode_paged_sparse(
    _MLAPrefillGraphDecodePagedSparseOp
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.sparse", extensibility.HIP
)
struct Struct_mla_prefill_graph_decode_paged_sparse_amd(
    _MLAPrefillGraphDecodePagedSparseOp
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.sparse", SM100
)
struct Struct_mla_prefill_graph_decode_paged_sparse_sm100(
    _MLAPrefillGraphDecodePagedSparseOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.sparse", SM103
)
struct Struct_mla_prefill_graph_decode_paged_sparse_sm103(
    _MLAPrefillGraphDecodePagedSparseOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLAPrefillGraphDecodePagedSparseNVFP4Op:
    """Implements `attention.mla.graph.prefill.decode.paged.sparse.nvfp4`.

    Each registration picks its kernels.

    `mixed_step_split` is the KV cache's split record; zeros keep the
    whole-batch route.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        indices_stride: Int,
        physical_indices: Bool,
        has_topk_lengths: Bool = True,
        has_attn_sink: Bool = True,
        index_kpool: Int = 1,
        index_pool_topk: Int = 0,
        index_kpool_select_tail: Bool = True,
        index_kpool_own_group: Bool = False,
        # Sparse prefill converts the context to FP8 once while it has at most
        # this many rows per query token; see `nvfp4_prefill_converts_once`.
        nvfp4_convert_ratio: Int = 0,
        nvfp4_convert_max_rows: Int = 0,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        topk_lengths: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        selection_lag: Int32,
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.prefill.decode.paged.sparse.nvfp4 is only"
            " supported on GPU"
        )
        comptime assert physical_indices, (
            "an NVFP4 MLA cache needs the indexer's physical and scale rows,"
            " not token positions"
        )
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(topk_lengths), TileTensorable)
        comptime assert conforms_to(type_of(attn_sink), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(scales_lookup_table).rank == 2
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(topk_lengths).rank == 1
        comptime assert type_of(attn_sink).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache_with_scales(
            kv_blocks.to_tile_tensor[.uint8](),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            kv_scales.to_tile_tensor[.float8_e4m3fn](),
            scales_page_stride.to_tile_tensor[.int64](),
            scales_lookup_table.to_tile_tensor[.uint32](),
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        comptime mla_page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime num_heads = type_of(q)._shape_types[1].static_value
        var num_tokens = Int(q.shape()[0].value())

        # The prefill-shaped branch reads one length per query token, while
        # the plain decode branch reads one per sequence, so the buffer must
        # cover whichever the batch takes. Sparse prefill over an NVFP4
        # cache that routes to the decode kernel with tile skipping reads
        # per token too.
        comptime if has_topk_lengths:
            mla_sparse_check_topk_lengths[DType.uint8, num_heads](
                Int(topk_lengths.shape()[0].value()),
                Int(input_row_offsets.shape()[0].value()) - 1,
                num_tokens,
                Int(
                    max_prompt_length.to_tile_tensor[.uint32]().unsafe_ptr()[0]
                ),
            )

        var topk_lengths_ptr = maybe_null_pointer[has_topk_lengths](
            topk_lengths.to_tile_tensor[.int32]().unsafe_ptr()
        )
        var attn_sink_ptr = maybe_null_pointer[has_attn_sink](
            attn_sink.to_tile_tensor[.float32]().unsafe_ptr()
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.prefill.decode.paged.sparse.nvfp4",
            task_id=get_safe_task_id(context),
        ):
            var decode_indices = _sparse_indices_ptr[indices_stride](
                sparse_indices.to_tile_tensor[.int32](), num_tokens
            )
            var scratch_sparse_indices = Optional[DeviceBuffer[DType.int32]]()
            var prefill_indices = _sparse_prefill_indices[
                mla_page_size,
                indices_stride,
                DType.uint8,
                num_heads,
                physical_indices,
            ](
                scratch_sparse_indices,
                sparse_indices.to_tile_tensor[.int32](),
                input_row_offsets.to_tile_tensor[.uint32](),
                kv_lookup_table.to_tile_tensor[.uint32](),
                kv_blocks.to_tile_tensor[.uint8](),
                Int(kv_collection.max_seq_length),
                context,
            )
            var split, decode_num_partitions = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                Int(q.to_tile_tensor().dim[0]()),
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_prefill_decode_graph_bf16[
                mask_str=mask_str,
                sparse_mla=True,
                sparse_indices_stride=indices_stride,
                physical_indices=physical_indices,
                sparse_row=SparseRowLayout(
                    kpool=index_kpool,
                    pool_topk=index_pool_topk,
                    select_tail=index_kpool_select_tail,
                    own_group=index_kpool_own_group,
                ),
                nvfp4_convert_ratio=nvfp4_convert_ratio,
                nvfp4_convert_max_rows=nvfp4_convert_max_rows,
                kernels=Self.kernels,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                buffer_row_offsets_1d.to_tile_tensor[.uint32](),
                cache_offsets_1d.to_tile_tensor[.uint32](),
                Int(buffer_length),
                Int(kv_collection.max_seq_length),
                w_k.to_tile_tensor[.bfloat16](),
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                decode_indices,
                indices_stride,
                topk_lengths_ptr,
                attn_sink_ptr,
                num_partitions_in=None,
                prefill_d_indices=prefill_indices,
                selection_lag=Int(selection_lag),
                mixed_split=split,
                decode_num_partitions=decode_num_partitions,
            )
            _ = scratch_sparse_indices^


@extensibility.register("attention.mla.graph.prefill.decode.paged.sparse.nvfp4")
struct Struct_mla_prefill_graph_decode_paged_sparse_nvfp4(
    _MLAPrefillGraphDecodePagedSparseNVFP4Op
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.sparse.nvfp4", extensibility.HIP
)
struct Struct_mla_prefill_graph_decode_paged_sparse_nvfp4_amd(
    _MLAPrefillGraphDecodePagedSparseNVFP4Op
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.sparse.nvfp4", SM100
)
struct Struct_mla_prefill_graph_decode_paged_sparse_nvfp4_sm100(
    _MLAPrefillGraphDecodePagedSparseNVFP4Op
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.sparse.nvfp4", SM103
)
struct Struct_mla_prefill_graph_decode_paged_sparse_nvfp4_sm103(
    _MLAPrefillGraphDecodePagedSparseNVFP4Op
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


trait _MLAPrefillGraphDecodeBF16PagedQuantizedOp:
    """Implements `attention.mla.graph.prefill.decode.paged.quantized`.

    Each registration picks its kernels.

    `mixed_step_split` is the KV cache's split record; zeros keep the
    whole-batch route.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        buffer_row_offsets_1d: Some[Input & Tensor],
        cache_offsets_1d: Some[Input & Tensor],
        buffer_length: Int32,
        w_k: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(
            type_of(buffer_row_offsets_1d), TileTensorable
        )
        comptime assert conforms_to(type_of(cache_offsets_1d), TileTensorable)
        comptime assert conforms_to(type_of(w_k), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(scalar_args), TileTensorable)
        comptime assert conforms_to(
            type_of(num_partitions_scalar), TileTensorable
        )
        comptime assert conforms_to(type_of(mixed_step_split), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(buffer_row_offsets_1d).rank == 1
        comptime assert type_of(cache_offsets_1d).rank == 1
        comptime assert type_of(w_k).rank == 2
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime assert type_of(kv).dtype == DType.bfloat16
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert context.target.is_gpu(), (
            "attention.mla.graph.prefill.decode.paged.quantized is only"
            " supported on GPU"
        )

        comptime assert conforms_to(type_of(kv), UnsafeFusedView)
        var kv_view = unsafe_fused_view(kv)
        comptime assert conforms_to(type_of(kv_view), Loadable)

        @inline(.always)
        def kv_input_fn[
            width: Int
        ](coords: Coord[Int, Int]) {var kv_view} -> SIMD[.bfloat16, width]:
            return rebind[SIMD[.bfloat16, width]](
                kv_view.load[width=width, element_alignment=width](coords)
            )

        var num_partitions_proj = Int(
            num_partitions_scalar.to_tile_tensor[.int64]().load[width=1](
                Coord(0)
            )
        )

        with Trace[TraceLevel.OP, target=context.target.device_kind_label()](
            "attention.mla.graph.prefill.decode.paged.quantized",
            task_id=get_safe_task_id(context),
        ):
            var split, decode_num_partitions = _mla_mixed_split(
                mixed_step_split.to_tile_tensor[.uint32](),
                num_partitions_scalar.to_tile_tensor[.int64](),
                input_row_offsets.to_tile_tensor[.uint32](),
                scalar_args.to_tile_tensor[.int64](),
                Int(q.to_tile_tensor().dim[0]()),
                Int(kv_collection.max_seq_length),
                Int(kv_collection.max_cache_length),
                context,
            )
            mla_prefill_decode_graph_bf16[
                mask_str=mask_str,
                kernels=Self.kernels,
            ](
                output.to_tile_tensor[.bfloat16](),
                q.to_tile_tensor[.bfloat16](),
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor(),
                kv_norm_gamma.to_tile_tensor(),
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                buffer_row_offsets_1d.to_tile_tensor[.uint32](),
                cache_offsets_1d.to_tile_tensor[.uint32](),
                Int(buffer_length),
                Int(kv_collection.max_seq_length),
                w_k.to_tile_tensor[.bfloat16](),
                w_uk.to_tile_tensor[.bfloat16](),
                w_uv.to_tile_tensor[.bfloat16](),
                scalar_args.to_tile_tensor[.int64](),
                kv_input_fn,
                context,
                num_partitions_in=num_partitions_proj,
                mixed_split=split,
                decode_num_partitions=decode_num_partitions,
            )


@extensibility.register("attention.mla.graph.prefill.decode.paged.quantized")
struct Struct_mla_prefill_graph_decode_bf16_paged_quantized(
    _MLAPrefillGraphDecodeBF16PagedQuantizedOp
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.quantized", extensibility.HIP
)
struct Struct_mla_prefill_graph_decode_bf16_paged_quantized_amd(
    _MLAPrefillGraphDecodeBF16PagedQuantizedOp
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.quantized", SM100
)
struct Struct_mla_prefill_graph_decode_bf16_paged_quantized_sm100(
    _MLAPrefillGraphDecodeBF16PagedQuantizedOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register(
    "attention.mla.graph.prefill.decode.paged.quantized", SM103
)
struct Struct_mla_prefill_graph_decode_bf16_paged_quantized_sm103(
    _MLAPrefillGraphDecodeBF16PagedQuantizedOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.cross.ragged.paged")
struct Struct_cross_attention_ragged_paged:
    """Registers the `attention.cross.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        mask_str: StaticString,
        local_window_size: Int = -1,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        q_input_row_offsets: Some[Input & Tensor],
        q_max_seq_len: Some[Input & Tensor],
        kv_input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(
            type_of(q_input_row_offsets), TileTensorable
        )
        comptime assert conforms_to(type_of(q_max_seq_len), TileTensorable)
        comptime assert conforms_to(
            type_of(kv_input_row_offsets), TileTensorable
        )
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(q_input_row_offsets).rank == 1
        comptime assert type_of(q_max_seq_len).rank == 1
        comptime assert type_of(kv_input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        generic_cross_attention_kv_cache[
            mask_str=mask_str,
            local_window_size=local_window_size,
            output_dtype=out_dtype,
        ](
            q.to_tile_tensor(),
            q_input_row_offsets.to_tile_tensor[.uint32](),
            q_max_seq_len.to_tile_tensor[.uint32](),
            kv_input_row_offsets.to_tile_tensor[.uint32](),
            kv_collection,
            layer_idx,
            scale,
            output.to_tile_tensor(),
            context,
        )


# ===-----------------------------------------------------------------------===#
# Latent sparse attention (DeepSeek-V4 CSA): window leaf + compressed leaf
# ===-----------------------------------------------------------------------===#


trait _LatentSparseAttentionRaggedPagedOp:
    """Implements `attention.latent_sparse.ragged.paged`.

    Each registration picks its kernels.
    """

    comptime kernels: MLAGraphKernels

    @inline(.always)
    @staticmethod
    def execute[
        window: Int,
        split_k: Bool = True,
        portable_p_bf16: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        comp_indices: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        swa_kv_blocks: Some[MutableInput & Tensor],
        swa_page_stride: Some[Input & Tensor],
        swa_cache_lengths: Some[Input & Tensor],
        swa_kv_lookup_table: Some[Input & Tensor],
        swa_max_prompt_length: Some[Input & Tensor],
        swa_max_cache_length: Some[Input & Tensor],
        comp_kv_blocks: Some[MutableInput & Tensor],
        comp_page_stride: Some[Input & Tensor],
        comp_cache_lengths: Some[Input & Tensor],
        comp_kv_lookup_table: Some[Input & Tensor],
        comp_max_prompt_length: Some[Input & Tensor],
        comp_max_cache_length: Some[Input & Tensor],
        layer_swa: UInt32,
        layer_comp: UInt32,
        scale: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(comp_indices), TileTensorable)
        comptime assert conforms_to(type_of(attn_sink), TileTensorable)
        comptime assert conforms_to(type_of(swa_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(swa_page_stride), TileTensorable)
        comptime assert conforms_to(type_of(swa_cache_lengths), TileTensorable)
        comptime assert conforms_to(
            type_of(swa_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(swa_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(swa_max_cache_length), TileTensorable
        )
        comptime assert conforms_to(type_of(comp_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(comp_page_stride), TileTensorable)
        comptime assert conforms_to(type_of(comp_cache_lengths), TileTensorable)
        comptime assert conforms_to(
            type_of(comp_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(comp_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(comp_max_cache_length), TileTensorable
        )
        comptime q_type = type_of(output).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(comp_indices).rank == 2
        comptime assert type_of(attn_sink).rank == 1
        comptime assert type_of(swa_kv_blocks).rank == 6
        comptime assert type_of(swa_page_stride).rank == 1
        comptime assert type_of(swa_cache_lengths).rank == 1
        comptime assert type_of(swa_kv_lookup_table).rank == 2
        comptime assert type_of(swa_max_prompt_length).rank == 1
        comptime assert type_of(swa_max_cache_length).rank == 1
        comptime assert type_of(comp_kv_blocks).rank == 6
        comptime assert type_of(comp_page_stride).rank == 1
        comptime assert type_of(comp_cache_lengths).rank == 1
        comptime assert type_of(comp_kv_lookup_table).rank == 2
        comptime assert type_of(comp_max_prompt_length).rank == 1
        comptime assert type_of(comp_max_cache_length).rank == 1
        var swa_collection = generic_get_paged_cache(
            swa_kv_blocks.to_tile_tensor(),
            swa_page_stride.to_tile_tensor[.int64](),
            swa_cache_lengths.to_tile_tensor[.uint32](),
            swa_kv_lookup_table.to_tile_tensor[.uint32](),
            swa_max_prompt_length.to_tile_tensor[.uint32](),
            swa_max_cache_length.to_tile_tensor[.uint32](),
        )
        var comp_collection = generic_get_paged_cache(
            comp_kv_blocks.to_tile_tensor(),
            comp_page_stride.to_tile_tensor[.int64](),
            comp_cache_lengths.to_tile_tensor[.uint32](),
            comp_kv_lookup_table.to_tile_tensor[.uint32](),
            comp_max_prompt_length.to_tile_tensor[.uint32](),
            comp_max_cache_length.to_tile_tensor[.uint32](),
        )
        Self.kernels.latent_sparse_attention[
            window=window,
            split_k=split_k,
            portable_p_bf16=portable_p_bf16,
        ](
            output.to_tile_tensor(),
            q.to_tile_tensor[q_type](),
            input_row_offsets.to_tile_tensor[.uint32](),
            comp_indices.to_tile_tensor[.int32](),
            attn_sink.to_tile_tensor[.float32](),
            swa_collection.get_key_cache(Int(layer_swa)),
            comp_collection.get_key_cache(Int(layer_comp)),
            scale,
            context,
        )


@extensibility.register("attention.latent_sparse.ragged.paged")
struct Struct_latent_sparse_attention_ragged_paged(
    _LatentSparseAttentionRaggedPagedOp
):
    """Registers the op for pre-SM100 NVIDIA GPUs and any other device."""

    comptime kernels: MLAGraphKernels = LegacyNVMLAGraph


@extensibility.register(
    "attention.latent_sparse.ragged.paged", extensibility.HIP
)
struct Struct_latent_sparse_attention_ragged_paged_amd(
    _LatentSparseAttentionRaggedPagedOp
):
    """Registers the op for AMD GPUs."""

    comptime kernels: MLAGraphKernels = AMDMLAGraph


@extensibility.register("attention.latent_sparse.ragged.paged", SM100)
struct Struct_latent_sparse_attention_ragged_paged_sm100(
    _LatentSparseAttentionRaggedPagedOp
):
    """Registers the op for B100 and B200."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.latent_sparse.ragged.paged", SM103)
struct Struct_latent_sparse_attention_ragged_paged_sm103(
    _LatentSparseAttentionRaggedPagedOp
):
    """Registers the op for B300."""

    comptime kernels: MLAGraphKernels = SM100MLAGraph


@extensibility.register("attention.indexer_score.ragged.paged")
struct Struct_indexer_score_ragged_paged:
    """Registers the `attention.indexer_score.ragged.paged` graph op with the graph compiler.

    DeepSeek-V4 lightning-indexer scores: every query row against the live
    entries of one layer of a paged compressed leaf, relu'd, weighted per
    head and summed over the given heads. See `nn.attention.indexer_score`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        num_heads: Int,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        weights: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        base: Some[Input & Tensor],
        cutoff: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(base), TileTensorable)
        comptime assert conforms_to(type_of(cutoff), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(weights).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(base).rank == 1
        comptime assert type_of(cutoff).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        indexer_score_ragged_paged[num_heads=num_heads](
            output.to_tile_tensor[.float32](),
            q.to_tile_tensor(),
            weights.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            base.to_tile_tensor[.int32](),
            cutoff.to_tile_tensor[.int32](),
            collection.get_key_cache(Int(layer)),
            context,
        )


@extensibility.register("attention.compress_windows.ragged.paged")
struct Struct_compress_windows_ragged_paged:
    """Registers the `attention.compress_windows.ragged.paged` graph op with the graph compiler.

    DeepSeek-V4's compressed stream over a ragged chunk: stores the chunk's
    raw projections into a paged state leaf, pools every window it touches
    (reading the positions before the chunk from that leaf), and stores the
    entries into a paged zone leaf. See `nn.attention.compress_windows`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        rotate: Bool,
        groups: Int,
    ](
        output: Some[Output & Tensor],
        kv: Some[Input & Tensor],
        score: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        window_offsets: Some[Input & Tensor],
        starts: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        zone_blocks: Some[MutableInput & Tensor],
        zone_page_stride: Some[Input & Tensor],
        zone_cache_lengths: Some[Input & Tensor],
        zone_lookup_table: Some[Input & Tensor],
        zone_max_prompt_length: Some[Input & Tensor],
        zone_max_cache_length: Some[Input & Tensor],
        layer: UInt32,
        epsilon: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(score), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(norm_weight), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(window_offsets), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(zone_blocks), TileTensorable)
        comptime assert conforms_to(type_of(zone_page_stride), TileTensorable)
        comptime assert conforms_to(type_of(zone_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(zone_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(zone_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(zone_max_cache_length), TileTensorable
        )
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(score).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(norm_weight).rank == 1
        comptime assert type_of(freqs).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(window_offsets).rank == 1
        comptime assert type_of(starts).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == DType.float32
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(zone_blocks).rank == 6
        comptime assert type_of(zone_page_stride).rank == 1
        comptime assert type_of(zone_cache_lengths).rank == 1
        comptime assert type_of(zone_lookup_table).rank == 2
        comptime assert type_of(zone_max_prompt_length).rank == 1
        comptime assert type_of(zone_max_cache_length).rank == 1
        var collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        var zone_collection = generic_get_paged_cache(
            zone_blocks.to_tile_tensor(),
            zone_page_stride.to_tile_tensor[.int64](),
            zone_cache_lengths.to_tile_tensor[.uint32](),
            zone_lookup_table.to_tile_tensor[.uint32](),
            zone_max_prompt_length.to_tile_tensor[.uint32](),
            zone_max_cache_length.to_tile_tensor[.uint32](),
        )
        compress_windows_ragged_paged[rotate=rotate, groups=groups](
            output.to_tile_tensor(),
            kv.to_tile_tensor[.float32](),
            score.to_tile_tensor[.float32](),
            ape.to_tile_tensor[.float32](),
            norm_weight.to_tile_tensor[dtype](),
            freqs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            window_offsets.to_tile_tensor[.uint32](),
            starts.to_tile_tensor[.int32](),
            collection.get_key_cache(Int(layer)),
            collection.get_value_cache(Int(layer)),
            zone_collection.get_key_cache(Int(layer)),
            epsilon,
            context,
        )


@extensibility.register("attention.dsv4.qkv_prep.ragged.paged")
struct Struct_dsv4_qkv_prep_ragged_paged:
    """Registers the `attention.dsv4.qkv_prep.ragged.paged` graph op with the graph compiler.

    The DeepSeek-V4 query's weightless RMS normalize and tail RoPE, and the KV
    latent's RMSNorm, tail RoPE, FP8 QAT round trip and store into the
    sliding-window leaf, in one launch. See `nn.attention.dsv4_attention_prep`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        rope_dim: Int,
    ](
        q_output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Tensor],
        kv_gamma: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer: UInt32,
        kv_col: UInt32,
        epsilon: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(kv_gamma), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(q_output).dtype
        comptime assert type_of(q_output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(kv_gamma).rank == 1
        comptime assert type_of(freqs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        dsv4_qkv_prep_ragged_paged[rope_dim=rope_dim](
            q_output.to_tile_tensor[dtype](),
            q.to_tile_tensor[dtype](),
            kv.to_tile_tensor[dtype](),
            kv_gamma.to_tile_tensor[.float32](),
            freqs.to_tile_tensor[.float32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            collection.get_key_cache(Int(layer)),
            Int(kv_col),
            epsilon,
            context,
        )
