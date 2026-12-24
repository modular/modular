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

"""Provides manually fused GPU graph kernels for Multi-head Latent Attention (MLA).

Defines the fused RoPE and RMSNorm kernel, the FP8 prefill and decode branches,
and the combined prefill-decode graph that up-projects the latent KV cache and
performs MLA attention with dynamic FP8 scaling.
"""


from std.collections import Optional, OptionalReg
from std.math import abs, align_up, ceildiv
from std.memory import bitcast

from std.sys import get_defined_int, simd_width_of, size_of
from std.sys.info import align_of

from max.algorithm.functional import _elementwise_impl_gpu
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    global_idx,
    grid_dim,
    lane_id,
    thread_idx,
)
import max.gpu.primitives.block as block
from max.gpu.compute.mma import mma
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
    wait_on_dependent_grids,
)
from max.gpu.host import DeviceBuffer, DeviceContext, GridBlockLaunchConfig
from max.gpu.host.info import _is_sm10x_gpu
from max.gpu.primitives.warp import shuffle_xor
from layout import (
    Coord,
    Idx,
    TensorEngine,
    TensorLayout,
    TileTensor,
    row_major,
)
from layout.layout import Layout
from layout.layout import ComptimeInt, RowMajorLayout
from linalg.bmm import _batched_matmul_gpu, batched_matmul_dynamic_scaled_fp8
from linalg.matmul import matmul
from std.utils.index import StaticTuple
from std.utils.numerics import get_accum_type, nan
from linalg.fp8_quantization import (
    matmul_dynamic_scaled_fp8,
    quantize_dynamic_scaled_fp8,
    batched_quantize_dynamic_scaled_fp8,
)
from internal_utils.fp8_utils import cast_saturating
from linalg.fp4_utils import (
    NVFP4_SF_DTYPE,
    NVFP4_SF_VECTOR_SIZE,
    nvfp4_kv_group_scale,
    nvfp4_kv_quantize_x8,
)
from nn._ragged_utils import get_batch_and_token_idx_from_row_offsets
from nn.activations import sigmoid
from nn.fused_qk_rope import rope_q_proj, rope_value
from kv_cache.context_parallel import ContextParallelLayout
from kv_cache.types import KVCacheStaticParams
from kv_cache.mixed_step_split import (
    MIXED_STEP_DECODE_WIDTH,
    MixedSplit,
    SplitView,
    is_packed,
    rebase_row_offsets,
)
from nn.kv_cache import KVCollectionT, KVCacheT
from kv_cache.types import PagedKVCache
from nn.attention.latent_sparse_attention import (
    latent_sparse_attention_ragged_paged,
    latent_sparse_attention_ragged_paged_portable,
    latent_sparse_attention_ragged_paged_sm100,
)
from nn.kv_cache_ragged import (
    generic_flare_mla_decode_kv_cache_ragged,
    generic_flare_mla_prefill_kv_cache_ragged,
)
from nn.attention.gpu.mla import (
    AMDMLA,
    LegacyNVMLA,
    MLAKernels,
    MLA_DECODE_MAX_SEQ_LEN,
    SM100MLA,
    _k_cache_to_buffer,
    flare_mla_decoding,
    flare_mla_decoding_rows,
    mla_decode_max_seq_len,
    mla_mask_places_query_span,
    mla_prefill_plan,
)
from nn.attention.gpu.mha_decode_partition_heuristic import (
    amd_sparse_mla_bf16_num_partitions,
    amd_sparse_mla_decode_num_partitions,
    amd_sparse_mla_inplace_decode_num_partitions,
)
from nn.attention.mha_operand import KVCacheMHAOperand, SparseRowsMHAOperand
from nn.attention.gpu.mla_common import (
    SparseRowLayout,
    assert_sparse_row_packed,
)
from nn.attention.mha_mask import PaddingMask, SparseRowsDecodeMask
from nn.attention.mha_utils import (
    MHAConfig,
    NonNullPointer,
    NullPointer,
    OptionalPointer,
    as_optional_reg,
    null_pointer,
    unread_pointer,
)
from nn.attention.gpu.nvidia.sm100.mla_prefill import (
    mla_sm100_prefill_sparse,
    mla_sm100_prefill_sparse_window,
)
from nn.attention.gpu.nvidia.sm100.mla_nvfp4_kv_to_fp8 import (
    mla_prefill_sparse_nvfp4_via_fp8,
    nvfp4_prefill_converts_once,
    nvfp4_prefill_scratch_rows,
)
from nn.attention.gpu.nvidia.sm100.mla_prefill_sparse_qkv_fp8 import (
    mla_prefill_sparse_qkv_fp8,
)
from nn.attention.gpu.nvidia.sm100.mla_prefill_sparse_utils import (
    MLASparseConfig,
    sm100_sparse_mla_heads_ok,
)
from nn.normalization import _rms_norm_warp_tiling_subkernel


def _mla_nvfp4_cache[cache_t: KVCacheT]() -> Bool:
    """Whether this latent cache is packed NVFP4 with E4M3 scales."""
    return (
        cache_t.dtype == .uint8
        and cache_t.quantization_enabled
        and cache_t.scale_dtype == .float8_e4m3fn
    )


def _mla_nvfp4_prefill_can_convert[
    cache_t: KVCacheT, indices_stride: Int, convert_ratio: Int
]() -> Bool:
    """Whether this cache's sparse prefill has a convert-once arm at all."""
    return (
        _mla_nvfp4_cache[cache_t]()
        and convert_ratio > 0
        and (indices_stride // 2) % 4 == 0
    )


def _mla_nvfp4_prefill_converts_once[
    collection_t: KVCollectionT,
    //,
    indices_stride: Int,
    convert_ratio: Int,
    convert_max_rows: Int,
](
    kv_collection: collection_t,
    layer_idx: UInt32,
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    seq_len: Int,
) -> Bool:
    """Whether a sparse prefill over this cache converts its context to FP8
    once, rather than gathering the packed NVFP4 rows directly.

    The graph's routing and the prefill branch both take this answer, so the
    branch always runs the arm the routing chose. The scratch is sized by the
    cache's context, not the prompt.
    """
    comptime if not _mla_nvfp4_prefill_can_convert[
        collection_t.CacheType, indices_stride, convert_ratio
    ]():
        return False
    else:
        return nvfp4_prefill_converts_once(
            nvfp4_prefill_scratch_rows[collection_t.CacheType.page_size_](
                Int(input_row_offsets.dim(0)) - 1,
                Int(
                    kv_collection.get_key_cache(
                        Int(layer_idx)
                    ).max_context_length()
                ),
            ),
            seq_len,
            convert_ratio,
            convert_max_rows,
        )


def _mla_cache_row_elems[kv_params: KVCacheStaticParams, dtype: DType]() -> Int:
    """The logical elements of one latent-cache row.

    A packed NVFP4 (`uint8`) row stores two e2m1 values per byte, except for
    the FP8 rope bytes at its end.
    """
    comptime if dtype == DType.uint8:
        return kv_params.nvfp4_row_elems()
    return kv_params.head_size


def _mla_native_fp8_cache[cache_t: KVCacheT]() -> Bool:
    """Whether the SM100 FP8-Q sparse kernels read this latent cache directly:
    a unit-scale FP8 cache, or packed NVFP4 that they dequantize to FP8."""
    comptime unit_fp8 = (
        cache_t.dtype == .float8_e4m3fn and not cache_t.quantization_enabled
    )
    return unit_fp8 or _mla_nvfp4_cache[cache_t]()


def _mla_sparse_row_topk[cache_t: KVCacheT](indices_stride: Int) -> Int:
    """The top-k slots of a sparse index row `indices_stride` entries wide.

    An NVFP4 cache pages its scales apart from its values, so the indexer
    follows each row's value rows with the matching scale-pool rows.
    """
    comptime if _mla_nvfp4_cache[cache_t]():
        return indices_stride // 2
    return indices_stride


def _mla_sparse_prefill_topk_lengths[
    cache_t: KVCacheT, TopkLengthsPtrType: OptionalPointer
](
    ctx: DeviceContext,
    seq_len: Int,
    indices_stride: Int,
    topk_lengths: TopkLengthsPtrType,
    mut full_topk: Optional[DeviceBuffer[DType.int32]],
) raises -> MutPointer[Int32, MutAnyOrigin]:
    """Returns the per-token top-k lengths the sparse prefill kernels read.

    Absent lengths mean every token keeps its full top-k, which this fills
    into `full_topk`; the caller holds that buffer for the launch.
    """
    comptime if TopkLengthsPtrType.is_null:
        var buf = ctx.enqueue_create_buffer[DType.int32](seq_len)
        buf.enqueue_fill(Int32(_mla_sparse_row_topk[cache_t](indices_stride)))
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        full_topk = buf^
        return ptr
    else:
        return rebind[MutPointer[Int32, MutAnyOrigin]](
            as_optional_reg(topk_lengths).value()
        )


# ===-----------------------------------------------------------------------===#
# Per-vendor graph kernels
# ===-----------------------------------------------------------------------===#


trait MLAGraphKernels:
    """A GPU vendor's kernels for the MLA graph branches.

    Each branch takes one as `kernels`, so a graph op registered for one vendor
    reaches only that vendor's kernels; see `MLAKernels`.
    """

    comptime Kernels: MLAKernels
    """The vendor's MLA decode and prefill dispatch."""

    @staticmethod
    def sparse_prefill[
        collection_t: KVCollectionT,
        AttnSinkPtrType: OptionalPointer,
        //,
        num_heads: Int,
        k_cache_dim: Int,
        kv_latent_dim: Int,
        indices_stride: Int,
        nvfp4_convert_ratio: Int = 0,
        nvfp4_convert_max_rows: Int = 0,
        index_is_window: Bool = False,
    ](
        raw_output: TileTensor[mut=True, address_space=.generic, ...],
        q: TileTensor[address_space=.generic, ...],
        kv_collection: collection_t,
        layer_idx: UInt32,
        input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
        d_indices: MutPointer[Int32, MutAnyOrigin],
        topk_lengths: MutPointer[Int32, MutAnyOrigin],
        attn_sink_ptr: AttnSinkPtrType,
        attn_sink_opt: Optional[ImmPointer[Float32, ImmAnyOrigin]],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Runs sparse MLA prefill attention over the paged latent cache.

        Parameters:
            collection_t: KV collection type (inferred).
            AttnSinkPtrType: `OptionalPointer` type of `attn_sink_ptr`
                (inferred).
            num_heads: Number of query heads.
            k_cache_dim: Width of a latent cache row.
            kv_latent_dim: Width of the latent (value) part of a row.
            indices_stride: Top-k slots per query token.
            nvfp4_convert_ratio: See `nvfp4_prefill_converts_once`; 0 always
                runs the NVFP4 kernel.
            nvfp4_convert_max_rows: See `nvfp4_prefill_converts_once`.
            index_is_window: Whether row `t` of `d_indices` is the causal
                window of token `t`, which lets a vendor with a packed-window
                kernel run it. A vendor without one ignores it: the plain
                sparse prefill gives the same result.

        Args:
            raw_output: Latent attention output, `[seq_len, heads, latent]`.
            q: Absorbed Q, `[seq_len, heads, k_cache_dim]`, staged in FP8 for
                an FP8 or NVFP4 cache.
            kv_collection: Paged latent cache collection.
            layer_idx: Layer whose cache is read.
            input_row_offsets: Ragged query row offsets.
            d_indices: Physical cache rows, `[seq_len, indices_stride]`.
            topk_lengths: Valid slots per query token, `[seq_len]`.
            attn_sink_ptr: Attention sink, typed for the NVFP4 convert path.
            attn_sink_opt: The same sink, nullable at runtime.
            scale: Softmax scale.
            ctx: Device context.
        """
        ...

    @staticmethod
    def latent_sparse_attention[
        q_type: DType,
        out_type: DType,
        //,
        window: Int,
        split_k: Bool = True,
        portable_p_bf16: Bool = False,
    ](
        output: TileTensor[mut=True, out_type, address_space=.generic, ...],
        q: TileTensor[mut=False, q_type, address_space=.generic, ...],
        input_row_offsets: TileTensor[
            mut=False, .uint32, address_space=.generic, ...
        ],
        comp_indices: TileTensor[
            mut=False, .int32, address_space=.generic, ...
        ],
        attn_sink: TileTensor[mut=False, .float32, address_space=.generic, ...],
        swa_cache: PagedKVCache[...],
        comp_cache: PagedKVCache[...],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Runs latent sparse attention; see
        `latent_sparse_attention_ragged_paged`.

        Parameters:
            q_type: Query element type (inferred).
            out_type: Output element type (inferred).
            window: Sliding window length in tokens.
            split_k: Whether the SM100 route may split a row's keys.
            portable_p_bf16: Diagnostic; see
                `latent_sparse_attention_ragged_paged`.

        Args:
            output: ``[num_rows, num_heads, head_dim]``.
            q: ``[num_rows, num_heads, head_dim]``.
            input_row_offsets: ``[batch + 1]`` ragged row offsets of ``q``.
            comp_indices: ``[num_rows, num_comp]`` compressed entry indices.
            attn_sink: ``[num_heads]`` per-head sink logits.
            swa_cache: This layer's sliding-window leaf.
            comp_cache: This layer's compressed leaf.
            scale: Softmax scale.
            ctx: Device context.
        """
        ...


struct AMDMLAGraph(MLAGraphKernels):
    """AMD MLA graph kernels."""

    comptime Kernels = AMDMLA

    @staticmethod
    def sparse_prefill[
        collection_t: KVCollectionT,
        AttnSinkPtrType: OptionalPointer,
        //,
        num_heads: Int,
        k_cache_dim: Int,
        kv_latent_dim: Int,
        indices_stride: Int,
        nvfp4_convert_ratio: Int = 0,
        nvfp4_convert_max_rows: Int = 0,
        index_is_window: Bool = False,
    ](
        raw_output: TileTensor[mut=True, address_space=.generic, ...],
        q: TileTensor[address_space=.generic, ...],
        kv_collection: collection_t,
        layer_idx: UInt32,
        input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
        d_indices: MutPointer[Int32, MutAnyOrigin],
        topk_lengths: MutPointer[Int32, MutAnyOrigin],
        attn_sink_ptr: AttnSinkPtrType,
        attn_sink_opt: Optional[ImmPointer[Float32, ImmAnyOrigin]],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """AMD runs sparse prefill on its decode kernel; see
        `mla_prefill_branch_sparse_fp8`."""
        comptime assert False, (
            "AMD sparse MLA prefill runs the decode kernel over each query"
            " token's rows"
        )

    @staticmethod
    def latent_sparse_attention[
        q_type: DType,
        out_type: DType,
        //,
        window: Int,
        split_k: Bool = True,
        portable_p_bf16: Bool = False,
    ](
        output: TileTensor[mut=True, out_type, address_space=.generic, ...],
        q: TileTensor[mut=False, q_type, address_space=.generic, ...],
        input_row_offsets: TileTensor[
            mut=False, .uint32, address_space=.generic, ...
        ],
        comp_indices: TileTensor[
            mut=False, .int32, address_space=.generic, ...
        ],
        attn_sink: TileTensor[mut=False, .float32, address_space=.generic, ...],
        swa_cache: PagedKVCache[...],
        comp_cache: PagedKVCache[...],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Runs the portable GPU kernel."""
        latent_sparse_attention_ragged_paged_portable[
            window=window,
            split_k=split_k,
            portable_p_bf16=portable_p_bf16,
        ](
            output,
            q,
            input_row_offsets,
            comp_indices,
            attn_sink,
            swa_cache,
            comp_cache,
            scale,
            ctx,
        )


struct SM100MLAGraph(MLAGraphKernels):
    """SM100 (B100, B200, B300) MLA graph kernels."""

    comptime Kernels = SM100MLA

    @staticmethod
    def sparse_prefill[
        collection_t: KVCollectionT,
        AttnSinkPtrType: OptionalPointer,
        //,
        num_heads: Int,
        k_cache_dim: Int,
        kv_latent_dim: Int,
        indices_stride: Int,
        nvfp4_convert_ratio: Int = 0,
        nvfp4_convert_max_rows: Int = 0,
        index_is_window: Bool = False,
    ](
        raw_output: TileTensor[mut=True, address_space=.generic, ...],
        q: TileTensor[address_space=.generic, ...],
        kv_collection: collection_t,
        layer_idx: UInt32,
        input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
        d_indices: MutPointer[Int32, MutAnyOrigin],
        topk_lengths: MutPointer[Int32, MutAnyOrigin],
        attn_sink_ptr: AttnSinkPtrType,
        attn_sink_opt: Optional[ImmPointer[Float32, ImmAnyOrigin]],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Runs the SM100 sparse prefill kernels; see `MLAGraphKernels`."""
        var seq_len = Int(q.dim(0))
        # `d_indices` / `topk_lengths` are int32 buffers reinterpreted as
        # uint32: invalid `-1` slots become 0xFFFFFFFF and are rejected by the
        # kernel's `idx >= 0` gather producer.
        var indices_tt = TileTensor(
            d_indices.unsafe_bitcast[UInt32](),
            row_major(seq_len * indices_stride),
        )
        var topk_lengths_tt = TileTensor(
            topk_lengths.unsafe_bitcast[UInt32](),
            row_major(seq_len),
        )
        var k_cache = kv_collection.get_key_cache(Int(layer_idx))
        comptime if (
            collection_t.CacheType.dtype.is_float8()
            or collection_t.CacheType.dtype == .uint8
        ):
            # An FP8 cache whose head count the native-FP8 tile does not
            # serve has no prefill kernel left: the FP8/BF16-Q prefill kernel
            # went with the route that reached it, and the sparse decode
            # kernel serves every FP8-cache prefill shape.
            comptime assert q.dtype == .float8_e4m3fn, (
                "an FP8 latent cache prefills on the sparse decode kernel at"
                " every head count it can reach; see"
                " `mla_sparse_prefill_on_decode_kernel`"
            )
            # Native-FP8 sparse prefill: the kernel reads the unit-scale FP8
            # latent cache with no dequant. Config knobs follow the kernel's
            # validated tactics: head=128 runs the 2-CTA f8f6f4 tile at
            # b_topk=128/num_mbars=2; head<=64 runs the single-CTA shared-KV
            # tile at b_topk=64 (its only correct PV mn-major layout) with
            # num_mbars=4.
            comptime cta_group = 2 if num_heads == 128 else 1
            comptime b_topk = 128 if cta_group == 2 else 64
            comptime num_mbars = 2 if cta_group == 2 else 4
            comptime config = MLASparseConfig[
                DType.bfloat16,
                b_topk_=b_topk,
                num_mbars_=num_mbars,
                cta_group_=cta_group,
            ](
                num_q_heads=num_heads,
                num_kv_heads=1,
                # Tile stays laid out for 576. The kernel zero-fills the NoPE tail.
                qk_depth=kv_latent_dim + 64,
                input_qk_depth=k_cache_dim,
                v_depth=kv_latent_dim,
                indices_stride=indices_stride,
                group=num_heads,
            )
            var converted = False
            comptime if _mla_nvfp4_prefill_can_convert[
                collection_t.CacheType, indices_stride, nvfp4_convert_ratio
            ]():
                if _mla_nvfp4_prefill_converts_once[
                    indices_stride,
                    nvfp4_convert_ratio,
                    nvfp4_convert_max_rows,
                ](kv_collection, layer_idx, input_row_offsets, seq_len):
                    mla_prefill_sparse_nvfp4_via_fp8[
                        config=config,
                        group=num_heads,
                        q_depth=k_cache_dim,
                        # The converted copy's rows are causal and packed, so
                        # the decode core's bound-only softmax arm is sound
                        # for them.
                        causal=True,
                    ](
                        raw_output,
                        q,
                        k_cache,
                        d_indices,
                        indices_stride,
                        topk_lengths_tt,
                        input_row_offsets,
                        attn_sink_ptr,
                        scale,
                        ctx,
                    )
                    converted = True
            if not converted:
                mla_prefill_sparse_qkv_fp8[
                    config=config,
                    group=num_heads,
                    q_depth=k_cache_dim,
                    scale_block_size=0,
                ](
                    raw_output,
                    q,
                    k_cache,
                    indices_tt,
                    topk_lengths_tt,
                    attn_sink_opt,
                    scale,
                    Int32(indices_stride),
                    ctx,
                )
        elif (
            index_is_window
            and num_heads == 16
            and indices_stride % 128 == 0
            and k_cache_dim == 576
        ):
            mla_sm100_prefill_sparse_window[
                num_q_heads=num_heads,
                qk_depth=k_cache_dim,
                v_depth=kv_latent_dim,
                window=indices_stride,
            ](
                raw_output,
                q,
                k_cache,
                indices_tt,
                topk_lengths_tt,
                attn_sink_opt,
                scale,
                Optional[ImmPointer[UInt32, ImmAnyOrigin]](
                    input_row_offsets.unsafe_ptr().as_unsafe_any_origin()
                ),
                Int(input_row_offsets.dim(0)) - 1,
                ctx,
            )
        else:
            mla_sm100_prefill_sparse[
                num_q_heads=num_heads,
                qk_depth=k_cache_dim,
                v_depth=kv_latent_dim,
                indices_stride=indices_stride,
            ](
                raw_output,
                q,
                k_cache,
                indices_tt,
                topk_lengths_tt,
                attn_sink_opt,
                scale,
                ctx,
            )

    @staticmethod
    def latent_sparse_attention[
        q_type: DType,
        out_type: DType,
        //,
        window: Int,
        split_k: Bool = True,
        portable_p_bf16: Bool = False,
    ](
        output: TileTensor[mut=True, out_type, address_space=.generic, ...],
        q: TileTensor[mut=False, q_type, address_space=.generic, ...],
        input_row_offsets: TileTensor[
            mut=False, .uint32, address_space=.generic, ...
        ],
        comp_indices: TileTensor[
            mut=False, .int32, address_space=.generic, ...
        ],
        attn_sink: TileTensor[mut=False, .float32, address_space=.generic, ...],
        swa_cache: PagedKVCache[...],
        comp_cache: PagedKVCache[...],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Runs the SM100 decode where it applies."""
        latent_sparse_attention_ragged_paged_sm100[
            window=window,
            split_k=split_k,
            portable_p_bf16=portable_p_bf16,
        ](
            output,
            q,
            input_row_offsets,
            comp_indices,
            attn_sink,
            swa_cache,
            comp_cache,
            scale,
            ctx,
        )


struct LegacyNVMLAGraph(MLAGraphKernels):
    """Pre-SM100 NVIDIA MLA graph kernels."""

    comptime Kernels = LegacyNVMLA

    @staticmethod
    def sparse_prefill[
        collection_t: KVCollectionT,
        AttnSinkPtrType: OptionalPointer,
        //,
        num_heads: Int,
        k_cache_dim: Int,
        kv_latent_dim: Int,
        indices_stride: Int,
        nvfp4_convert_ratio: Int = 0,
        nvfp4_convert_max_rows: Int = 0,
        index_is_window: Bool = False,
    ](
        raw_output: TileTensor[mut=True, address_space=.generic, ...],
        q: TileTensor[address_space=.generic, ...],
        kv_collection: collection_t,
        layer_idx: UInt32,
        input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
        d_indices: MutPointer[Int32, MutAnyOrigin],
        topk_lengths: MutPointer[Int32, MutAnyOrigin],
        attn_sink_ptr: AttnSinkPtrType,
        attn_sink_opt: Optional[ImmPointer[Float32, ImmAnyOrigin]],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Sparse MLA prefill has no pre-SM100 NVIDIA kernel."""
        comptime assert False, (
            "Sparse MLA prefill is implemented only for SM100 (B200) and AMD"
            " (gfx950)"
        )

    @staticmethod
    def latent_sparse_attention[
        q_type: DType,
        out_type: DType,
        //,
        window: Int,
        split_k: Bool = True,
        portable_p_bf16: Bool = False,
    ](
        output: TileTensor[mut=True, out_type, address_space=.generic, ...],
        q: TileTensor[mut=False, q_type, address_space=.generic, ...],
        input_row_offsets: TileTensor[
            mut=False, .uint32, address_space=.generic, ...
        ],
        comp_indices: TileTensor[
            mut=False, .int32, address_space=.generic, ...
        ],
        attn_sink: TileTensor[mut=False, .float32, address_space=.generic, ...],
        swa_cache: PagedKVCache[...],
        comp_cache: PagedKVCache[...],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Runs the portable GPU kernel."""
        latent_sparse_attention_ragged_paged_portable[
            window=window,
            split_k=split_k,
            portable_p_bf16=portable_p_bf16,
        ](
            output,
            q,
            input_row_offsets,
            comp_indices,
            attn_sink,
            swa_cache,
            comp_cache,
            scale,
            ctx,
        )


# NVFP4 latent-cache write helper
# ===-----------------------------------------------------------------------===#


@always_inline
def _store_nvfp4_latent_slice[
    dtype: DType, cache_t: KVCacheT, width: Int
](
    k_cache: cache_t,
    batch_idx: Int,
    post_seq_idx: Int,
    col: Int,
    row: SIMD[dtype, width],
    active: Bool,
):
    """Quantizes one thread's slice of an MLA latent row to NVFP4 and stores it.

    Targets NVIDIA SM100. Mirrors the packing and scale conventions of
    `nvfp4_kv_write_row` in `nn/kv_cache.mojo`: packed E2M1 with element 0 in
    the low nibble, one E4M3 scale per 16 elements, per-tensor scale fixed at
    1. A 16-element group spans `16 / width` adjacent lanes, which exchange
    their amax with a pair-scoped shuffle so the helper is safe to call from
    a divergent branch as long as the lanes of one group branch together.

    Parameters:
        dtype: Compute dtype the row was rounded to before quantization.
        cache_t: Type of the paged key cache (a `uint8` NVFP4 cache).
        width: Elements held per thread.

    Args:
        k_cache: The NVFP4 key cache.
        batch_idx: Batch entry of the token.
        post_seq_idx: Cache position the row is written to.
        col: First element column of this thread's slice within the row.
        row: The normed and roped slice, already rounded to `dtype`.
        active: Whether the slice is a real part of the row. Inactive lanes
            must hold zeros and only ever share a group with each other.
    """
    comptime group = NVFP4_SF_VECTOR_SIZE
    comptime assert (
        cache_t.quantization_enabled and cache_t.scale_dtype == NVFP4_SF_DTYPE
    ), "an NVFP4 KV cache needs E4M3 scales"
    comptime assert (
        cache_t.quantization_granularity * 2 == group
    ), "NVFP4 KV scales cover 16 elements (8 packed bytes)"
    comptime assert (
        width % 8 == 0 and group % width == 0
    ), "the per-thread width must tile a 16-element scale group in 8s"

    # A group spans `lanes` adjacent threads.
    comptime lanes = group // width
    var x = row.cast[DType.float32]()
    var amax = abs(x).reduce_max()
    comptime if lanes > 1:
        var group_mask = UInt((1 << lanes) - 1) << UInt(
            lane_id() & ~(lanes - 1)
        )
        comptime for k in range(4):
            comptime if (1 << k) < lanes:
                amax = max(amax, shuffle_xor(group_mask, amax, UInt32(1 << k)))
    var scale = nvfp4_kv_group_scale(amax)

    var packed = SIMD[DType.uint32, width // 8]()
    comptime for w in range(width // 8):
        packed[w] = nvfp4_kv_quantize_x8(x.slice[8, offset=w * 8](), scale)

    if active:
        k_cache.store(
            bs=batch_idx,
            head_idx=0,  # num_k_heads is 1 for MLA
            tok_idx=post_seq_idx,
            head_dim_idx=col // 2,
            val=rebind[SIMD[cache_t.dtype, width // 2]](
                bitcast[DType.uint8, width // 2](packed)
            ),
        )
        if (col // width) % lanes == 0:
            k_cache.store_scale(
                bs=batch_idx,
                head_idx=0,
                tok_idx=post_seq_idx,
                head_dim_idx=col // 2,
                scales=SIMD[NVFP4_SF_DTYPE, 1](scale.cast[NVFP4_SF_DTYPE]()),
            )


# Manually fused MLA RoPE and RMSNorm kernel
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _fused_rope_rmsnorm_quantization_body[
    dtype: DType,
    freq_dtype: DType,
    gamma_dtype: DType,
    QRopeOutputLayoutType: TensorLayout,
    QRopeLayoutType: TensorLayout,
    InputRowOffsetsLayoutType: TensorLayout,
    FreqsCisLayoutType: TensorLayout,
    GammaLayoutType: TensorLayout,
    cache_t: KVCacheT,
    block_size: Int,
    n_rope_blocks: Int,
    n_rms_blocks: Int,
    out_rope_dtype: DType,
    store_only: Bool,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    *,
    QRopeOutputEngine: TensorEngine,
    QRopeEngine: TensorEngine,
    InputRowOffsetsEngine: TensorEngine,
    FreqsCisEngine: TensorEngine,
    GammaEngine: TensorEngine,
    dcp_size: Int,
    dcp_interleave: Int,
    zero_rope: Bool = False,
    kv_norm_multiply_before_cast: Bool,
](
    q_rope_output: TileTensor[
        mut=True,
        out_rope_dtype,
        QRopeOutputLayoutType,
        MutUnsafeUntrackedOrigin,
        Engine=QRopeOutputEngine,
    ],
    q_rope: TileTensor[
        dtype, QRopeLayoutType, ImmUnsafeUntrackedOrigin, Engine=QRopeEngine
    ],
    input_row_offsets: TileTensor[
        .uint32,
        InputRowOffsetsLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=InputRowOffsetsEngine,
    ],
    freqs_cis: TileTensor[
        freq_dtype,
        FreqsCisLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=FreqsCisEngine,
    ],
    gamma: TileTensor[
        gamma_dtype,
        GammaLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=GammaEngine,
    ],
    k_cache: cache_t,
    epsilon: Float32,
    kv_input_fn: KVInputFnType,
    cp: ContextParallelLayout[dcp_size, dcp_interleave],
) -> None:
    """Body of `fused_rope_rmsnorm_quantization_kernel` and its
    context-parallel variant; see the kernel for the operands.

    `cp` maps each token's global position to the rank that stores it and to
    that rank's local cache slot. RoPE uses the global position on every rank;
    only the owning rank writes the latent row. At `dcp_size == 1` every
    token is owned and its slot is its position.

    With `zero_rope` both rope parts are taken as zero and never loaded:
    they rotate zeros, the values a zero-padded input holds there, so the
    stored rows keep the padded input's bits.
    """
    comptime assert (
        cache_t.kv_params.num_heads == 1
    ), "num_heads should be 1 for MLA"
    comptime assert q_rope_output.flat_rank == 3
    comptime assert q_rope.flat_rank == 3
    comptime assert input_row_offsets.flat_rank == 1
    comptime assert freqs_cis.flat_rank == 2
    comptime assert gamma.flat_rank == 1

    # Evidence asserts for TileTensor load/store Coord constraints.
    comptime assert (
        TileTensor[
            freq_dtype, FreqsCisLayoutType, ImmUnsafeUntrackedOrigin
        ].flat_rank
        >= 2
    )
    comptime assert (
        TileTensor[
            gamma_dtype, GammaLayoutType, ImmUnsafeUntrackedOrigin
        ].flat_rank
        >= 1
    )

    comptime num_q_heads = 0 if store_only else q_rope.static_shape[1]
    comptime rope_dim = q_rope.static_shape[2]
    comptime kv_norm_dim = gamma.static_shape[0]
    comptime cache_dtype = cache_t.dtype
    comptime k_width = simd_width_of[dtype]()

    var worker_idx = block_idx.y
    var num_workers = grid_dim.y
    var num_tokens = q_rope.dim(0)

    with PDL():
        for global_token_idx in range(worker_idx, Int(num_tokens), num_workers):
            var batch_idx, token_idx = get_batch_and_token_idx_from_row_offsets(
                input_row_offsets, global_token_idx
            )
            var post_seq_idx = k_cache.cache_length(batch_idx) + token_idx
            # Under decode context parallelism only the owning rank stores the
            # row, at its local slot; RoPE keeps the global position.
            var owned = cp.owns(post_seq_idx)
            var cache_idx = cp.local_slot(post_seq_idx)

            # First n_rope_blocks blocks of this worker process RoPE.
            if block_idx.x < n_rope_blocks:
                comptime q_width = simd_width_of[dtype]()
                comptime assert (
                    rope_dim % q_width == 0
                ), "rope_dim should be divisible by q_width"

                var head_idx, head_dim_idx = divmod(
                    global_idx.x * q_width, rope_dim
                )
                var f_c = freqs_cis.load[width=q_width](
                    (post_seq_idx, head_dim_idx)
                )

                if head_idx < num_q_heads:
                    # One `alignment` covers both the load and the store, so it
                    # must hold for the narrower of the two element types.
                    comptime q_alignment = align_of[
                        SIMD[out_rope_dtype, q_width]
                    ]()
                    comptime if zero_rope:
                        # `rope_q_proj` on the zeros a padded query holds.
                        q_rope_output.store[alignment=q_alignment](
                            Coord(
                                global_token_idx, head_idx, head_dim_idx
                            ).make_dynamic[.int64](),
                            cast_saturating[out_rope_dtype](
                                rope_value(SIMD[dtype, q_width](0), f_c)
                            ),
                        )
                    else:
                        rope_q_proj[interleaved=True, alignment=q_alignment](
                            q_rope,
                            q_rope_output,
                            (global_token_idx, head_idx, head_dim_idx),
                            f_c,
                            rope_dim,
                        )
                elif head_idx == num_q_heads and owned:
                    var val: SIMD[DType.bfloat16, k_width]
                    comptime if zero_rope:
                        val = SIMD[DType.bfloat16, k_width](0)
                    else:
                        val = kv_input_fn[width=k_width](
                            {global_token_idx, kv_norm_dim + head_dim_idx}
                        )
                    var roped_val = rope_value(val, f_c).cast[dtype]()
                    comptime if cache_dtype == DType.uint8:
                        # NVFP4: the rope dims stay FP8, exactly as an FP8
                        # cache stores them, in the bytes after the packed
                        # latent. Rope dominates the attention scores, so e2m1
                        # there costs accuracy.
                        comptime assert (
                            cache_t.kv_params.fp8_tail_size == rope_dim
                        ), "an NVFP4 MLA row ends in its FP8 rope dims"
                        k_cache.store(
                            batch_idx,
                            0,  # num_k_heads is 1 for MLA
                            cache_idx,
                            kv_norm_dim // 2 + head_dim_idx,
                            rebind[SIMD[cache_dtype, k_width]](
                                bitcast[DType.uint8, k_width](
                                    cast_saturating[DType.float8_e4m3fn](
                                        roped_val
                                    )
                                )
                            ),
                        )
                    else:
                        k_cache.store(
                            batch_idx,
                            0,  # num_k_heads is 1 for MLA
                            cache_idx,
                            head_dim_idx + kv_norm_dim,
                            cast_saturating[cache_dtype](roped_val),
                        )

            # The last block of this worker processes RMSNorm.
            elif owned:
                comptime accum_type = get_accum_type[dtype]()
                comptime warps_per_block = block_size // WARP_SIZE

                comptime assert (
                    kv_norm_dim % k_width == 0
                ), "kv_norm_dim should be divisible by k_width"

                var vec_data = SIMD[accum_type, k_width](0)
                var gamma_val = SIMD[gamma_dtype, k_width](0)

                var idx = thread_idx.x * k_width
                if idx < kv_norm_dim:
                    vec_data = kv_input_fn[width=k_width](
                        {global_token_idx, idx}
                    ).cast[accum_type]()
                    # Prefetch gamma before reduction.
                    gamma_val = gamma.load[
                        width=k_width,
                        alignment=align_of[SIMD[gamma_dtype, k_width]](),
                    ](Coord(idx))

                var norm_val = _rms_norm_warp_tiling_subkernel[
                    warps_per_block, kv_norm_multiply_before_cast
                ](
                    global_token_idx,
                    idx,
                    vec_data,
                    gamma_val,
                    epsilon,
                    0.0,
                    kv_norm_dim,
                )

                comptime if cache_dtype == DType.uint8:
                    # NVFP4 quantizes the row rounded to the compute dtype,
                    # and every thread takes part in the group-amax shuffle.
                    _store_nvfp4_latent_slice(
                        k_cache,
                        batch_idx,
                        cache_idx,
                        idx,
                        norm_val.cast[dtype](),
                        idx < kv_norm_dim,
                    )
                else:
                    if idx < kv_norm_dim:
                        k_cache.store(
                            batch_idx,
                            0,  # num_k_heads is 1 for MLA
                            cache_idx,
                            idx,
                            cast_saturating[cache_dtype](norm_val),
                        )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_size))
)
@__name(
    t"fused_rope_rmsnorm_quantization_{dtype}_{out_rope_dtype}_{store_only}{"_round_once" if kv_norm_multiply_before_cast else ""}"
)
def fused_rope_rmsnorm_quantization_kernel[
    dtype: DType,
    freq_dtype: DType,
    gamma_dtype: DType,
    QRopeOutputLayoutType: TensorLayout,
    QRopeLayoutType: TensorLayout,
    InputRowOffsetsLayoutType: TensorLayout,
    FreqsCisLayoutType: TensorLayout,
    GammaLayoutType: TensorLayout,
    cache_t: KVCacheT,
    block_size: Int,
    n_rope_blocks: Int,
    n_rms_blocks: Int,
    out_rope_dtype: DType,
    store_only: Bool,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    *,
    QRopeOutputEngine: TensorEngine,
    QRopeEngine: TensorEngine,
    InputRowOffsetsEngine: TensorEngine,
    FreqsCisEngine: TensorEngine,
    GammaEngine: TensorEngine,
    zero_rope: Bool = False,
    kv_norm_multiply_before_cast: Bool = False,
](
    q_rope_output: TileTensor[
        mut=True,
        out_rope_dtype,
        QRopeOutputLayoutType,
        MutUnsafeUntrackedOrigin,
        Engine=QRopeOutputEngine,
    ],
    q_rope: TileTensor[
        dtype, QRopeLayoutType, ImmUnsafeUntrackedOrigin, Engine=QRopeEngine
    ],
    input_row_offsets: TileTensor[
        .uint32,
        InputRowOffsetsLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=InputRowOffsetsEngine,
    ],
    freqs_cis: TileTensor[
        freq_dtype,
        FreqsCisLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=FreqsCisEngine,
    ],
    gamma: TileTensor[
        gamma_dtype,
        GammaLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=GammaEngine,
    ],
    k_cache: cache_t,
    epsilon: Float32,
    kv_input_fn: KVInputFnType,
) -> None:
    """Fused GPU kernel that applies RoPE to query projections and RMSNorm to KV
    cache, reading the inputs from a KV buffer and quantizing the final results
    before writing to the KVCache object.

    This kernel processes tokens in parallel across GPU blocks, with separate
    block groups handling RoPE and RMSNorm operations. The RoPE blocks apply
    rotary position embeddings to both the query rope part (in-place) and the
    key cache rope part (in-place). The RMSNorm blocks normalize the first
    `kv_norm_dim` elements of the key cache entries.

    Parameters:
        dtype: Data type of query tensors.
        freq_dtype: Data type of frequency cosine/sine values.
        gamma_dtype: Data type of RMSNorm gamma weights.
        QRopeOutputLayoutType: Layout types of the output query rope tensor.
        QRopeLayoutType: Layout types of the input query rope tensor.
        InputRowOffsetsLayoutType: Layout types of the row offset indices tensor.
        FreqsCisLayoutType: Layout types of the frequency tensor.
        GammaLayoutType: Layout types of the gamma weights tensor.
        cache_t: Type of the KV cache.
        block_size: Number of threads per block.
        n_rope_blocks: Number of blocks allocated for RoPE computation.
        n_rms_blocks: Number of blocks allocated for RMSNorm computation.
        out_rope_dtype: Data type of the RoPE output.
        store_only: Skip the query projection when storing cache rows.
        KVInputFnType: Type of the closure that loads the KV latent values.
        QRopeOutputEngine: Storage engine backing the `q_rope_output` tile.
        QRopeEngine: Storage engine backing the `q_rope` tile.
        InputRowOffsetsEngine: Storage engine backing the `input_row_offsets` tile.
        FreqsCisEngine: Storage engine backing the `freqs_cis` tile.
        GammaEngine: Storage engine backing the `gamma` tile.
        zero_rope: Whether both rope parts are taken as zero and never
            loaded (defaults to `False`): `q_rope` gives only its shape and
            the latent is read only below `kv_norm_dim`.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm applies
            `gamma` in float32 and rounds once, rather than rounding before
            `gamma`.

    Args:
        q_rope_output: Output tensor for RoPE-applied query projections.
            Shape: [tot_seq_len, num_heads, rope_dim].
        q_rope: Input query rope projections. Shape: [tot_seq_len, num_heads, rope_dim].
        input_row_offsets: Row offsets indicating request boundaries.
            Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values. Shape: [max_seq_len, rope_dim].
        gamma: RMSNorm gamma weights. Shape: [kv_norm_dim].
        k_cache: Key cache to apply RoPE and RMSNorm to.
        epsilon: Small constant for numerical stability in RMSNorm.
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim.
    """
    _fused_rope_rmsnorm_quantization_body[
        dtype,
        freq_dtype,
        gamma_dtype,
        QRopeOutputLayoutType,
        QRopeLayoutType,
        InputRowOffsetsLayoutType,
        FreqsCisLayoutType,
        GammaLayoutType,
        cache_t,
        block_size,
        n_rope_blocks,
        n_rms_blocks,
        out_rope_dtype,
        store_only,
        KVInputFnType,
        QRopeOutputEngine=QRopeOutputEngine,
        QRopeEngine=QRopeEngine,
        InputRowOffsetsEngine=InputRowOffsetsEngine,
        FreqsCisEngine=FreqsCisEngine,
        GammaEngine=GammaEngine,
        dcp_size=1,
        dcp_interleave=1,
        zero_rope=zero_rope,
        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
    ](
        q_rope_output,
        q_rope,
        input_row_offsets,
        freqs_cis,
        gamma,
        k_cache,
        epsilon,
        kv_input_fn,
        ContextParallelLayout(0),
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_size))
)
@__name(
    t"fused_rope_rmsnorm_quantization_cp{dcp_size}x{dcp_interleave}_{dtype}_{out_rope_dtype}_{store_only}{"_round_once" if kv_norm_multiply_before_cast else ""}"
)
def _fused_rope_rmsnorm_quantization_cp_kernel[
    dtype: DType,
    freq_dtype: DType,
    gamma_dtype: DType,
    QRopeOutputLayoutType: TensorLayout,
    QRopeLayoutType: TensorLayout,
    InputRowOffsetsLayoutType: TensorLayout,
    FreqsCisLayoutType: TensorLayout,
    GammaLayoutType: TensorLayout,
    cache_t: KVCacheT,
    block_size: Int,
    n_rope_blocks: Int,
    n_rms_blocks: Int,
    out_rope_dtype: DType,
    store_only: Bool,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    *,
    QRopeOutputEngine: TensorEngine,
    QRopeEngine: TensorEngine,
    InputRowOffsetsEngine: TensorEngine,
    FreqsCisEngine: TensorEngine,
    GammaEngine: TensorEngine,
    dcp_size: Int,
    dcp_interleave: Int,
    zero_rope: Bool = False,
    kv_norm_multiply_before_cast: Bool,
](
    q_rope_output: TileTensor[
        mut=True,
        out_rope_dtype,
        QRopeOutputLayoutType,
        MutUnsafeUntrackedOrigin,
        Engine=QRopeOutputEngine,
    ],
    q_rope: TileTensor[
        dtype, QRopeLayoutType, ImmUnsafeUntrackedOrigin, Engine=QRopeEngine
    ],
    input_row_offsets: TileTensor[
        .uint32,
        InputRowOffsetsLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=InputRowOffsetsEngine,
    ],
    freqs_cis: TileTensor[
        freq_dtype,
        FreqsCisLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=FreqsCisEngine,
    ],
    gamma: TileTensor[
        gamma_dtype,
        GammaLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=GammaEngine,
    ],
    k_cache: cache_t,
    epsilon: Float32,
    # Precedes `kv_input_fn`, whose captures the launch appends as host args.
    dcp_rank: Int32,
    kv_input_fn: KVInputFnType,
) -> None:
    """`fused_rope_rmsnorm_quantization_kernel` for rank `dcp_rank` of a decode
    context-parallel group of `dcp_size` ranks that own `dcp_interleave`
    consecutive positions in turn.
    """
    _fused_rope_rmsnorm_quantization_body[
        dtype,
        freq_dtype,
        gamma_dtype,
        QRopeOutputLayoutType,
        QRopeLayoutType,
        InputRowOffsetsLayoutType,
        FreqsCisLayoutType,
        GammaLayoutType,
        cache_t,
        block_size,
        n_rope_blocks,
        n_rms_blocks,
        out_rope_dtype,
        store_only,
        KVInputFnType,
        QRopeOutputEngine=QRopeOutputEngine,
        QRopeEngine=QRopeEngine,
        InputRowOffsetsEngine=InputRowOffsetsEngine,
        FreqsCisEngine=FreqsCisEngine,
        GammaEngine=GammaEngine,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        zero_rope=zero_rope,
        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
    ](
        q_rope_output,
        q_rope,
        input_row_offsets,
        freqs_cis,
        gamma,
        k_cache,
        epsilon,
        kv_input_fn,
        ContextParallelLayout[dcp_size, dcp_interleave](Int(dcp_rank)),
    )


@inline(.always)
def mla_fused_rope_rmsnorm_quantization[
    dtype: DType,
    freq_dtype: DType,
    gamma_dtype: DType,
    collection_t: KVCollectionT,
    out_rope_dtype: DType,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    store_only: Bool = False,
    dcp_size: Int = 1,
    dcp_interleave: Int = 1,
    zero_rope: Bool = False,
    kv_norm_multiply_before_cast: Bool = False,
](
    q_rope_output: TileTensor[mut=True, out_rope_dtype, ...],
    q_rope: TileTensor[mut=False, dtype, ...],
    input_row_offsets: TileTensor[mut=False, .uint32, ...],
    freqs_cis: TileTensor[mut=False, freq_dtype, ...],
    gamma: TileTensor[mut=False, gamma_dtype, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    epsilon: Float32,
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    dcp_rank: Int = 0,
) raises:
    """Launches the fused RoPE and RMSNorm kernel for MLA attention.

    This function fuses three operations:
    1. RoPE applied to query and key cache rope parts.
    2. RMSNorm applied to the non-rope portion of the key cache.
    3. Quantization of the final results before writing to the KVCache object.

    Parameters:
        dtype: Data type of query tensors.
        freq_dtype: Data type of frequency cosine/sine values.
        gamma_dtype: Data type of RMSNorm gamma weights.
        collection_t: Type of the KV cache collection.
        out_rope_dtype: Data type of the RoPE output values.
        KVInputFnType: Type of the closure that loads the KV latent values
            (inferred).
        store_only: Skip the query projection when storing cache rows.
        dcp_size: Ranks of the decode context-parallel group that shares
            each request's KV positions; 1 stores every row.
        dcp_interleave: Consecutive positions a rank owns before the next
            rank's turn (see `ContextParallelLayout`).
        zero_rope: Whether both rope parts are taken as zero and never
            loaded (defaults to `False`). They rotate zeros, the values
            zero-padded inputs hold there; `q_rope` gives only its shape and
            the latent is read only below `kv_norm_dim`.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm applies
            `gamma` in float32 and rounds once, rather than rounding before
            `gamma`.

    Args:
        q_rope_output: Output tensor for RoPE-applied query projections.
            Shape: [tot_seq_len, num_heads, rope_dim].
        q_rope: Input query rope projections. Shape: [tot_seq_len, num_heads, rope_dim].
        input_row_offsets: Row offsets indicating request boundaries.
            Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values. Shape: [max_seq_len, rope_dim].
        gamma: RMSNorm gamma weights. Shape: [kv_norm_dim].
        kv_collection: Paged KV cache collection.
        layer_idx: Index of the current transformer layer.
        epsilon: Small constant for numerical stability in RMSNorm.
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim. It runs on the device, so it must copy what
            it captures.
        ctx: Device context for kernel execution.
        dcp_rank: This rank's index in the decode context-parallel group.
            RoPE uses every token's global position; only the rank that owns
            a position stores its row, at its local slot.
    """
    comptime hw_info = ctx.default_device_info
    comptime sm_count = hw_info.sm_count
    comptime num_q_heads = 0 if store_only else q_rope.static_shape[1]
    comptime num_k_heads = 1  # Fixed to 1 for MLA.
    comptime rope_dim = q_rope.static_shape[2]
    comptime kv_norm_dim = gamma.static_shape[0]

    comptime assert (
        q_rope_output.static_shape[2] == rope_dim
    ), "q_rope_output and q_rope must have the same head_size"
    comptime assert (
        q_rope_output.rank == 3 and q_rope.rank == 3
    ), "q_rope_output and q_rope must be rank 3"
    comptime cache_row_elems = _mla_cache_row_elems[
        collection_t.kv_params, collection_t.dtype
    ]()
    comptime assert (
        rope_dim + kv_norm_dim == cache_row_elems
    ), "rope_dim + kv_norm_dim must be equal to kvcache head_size"

    # Default block size used by the `elementwise` function on Blackwell.
    comptime block_size = 128
    comptime kernel_simd_width = simd_width_of[dtype, target=ctx.target]()
    comptime n_rope_elems = (num_q_heads + num_k_heads) * rope_dim

    # Make sure that we can use one block to process the rmsnorm.
    comptime assert kv_norm_dim <= block_size * kernel_simd_width, (
        "kv_norm_dim must be less than or equal to block_size *"
        " kernel_simd_width"
    )
    comptime n_rope_blocks = ceildiv(
        ceildiv(n_rope_elems, kernel_simd_width), block_size
    )
    comptime n_rms_blocks = 1  # Fixed to 1 for MLA.

    var max_workers = (
        sm_count
        * (hw_info.max_thread_block_size // block_size)
        // (n_rope_blocks + n_rms_blocks)
    )
    var num_workers = min(max_workers, Int(q_rope.dim(0)))

    var k_cache = kv_collection.get_key_cache(Int(layer_idx))

    comptime if ContextParallelLayout[dcp_size, dcp_interleave].enabled:
        comptime kernel = _fused_rope_rmsnorm_quantization_cp_kernel[
            dtype,
            freq_dtype,
            gamma_dtype,
            q_rope_output.LayoutType,
            q_rope.LayoutType,
            input_row_offsets.LayoutType,
            freqs_cis.LayoutType,
            gamma.LayoutType,
            type_of(k_cache),
            block_size,
            n_rope_blocks,
            n_rms_blocks,
            out_rope_dtype,
            store_only,
            KVInputFnType=KVInputFnType,
            QRopeOutputEngine=q_rope_output.Engine,
            QRopeEngine=q_rope.Engine,
            InputRowOffsetsEngine=input_row_offsets.Engine,
            FreqsCisEngine=freqs_cis.Engine,
            GammaEngine=gamma.Engine,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
            zero_rope=zero_rope,
            kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
        ]

        ctx.enqueue_function[kernel](
            q_rope_output,
            q_rope.as_imm(),
            input_row_offsets.as_imm(),
            freqs_cis.as_imm(),
            gamma.as_imm(),
            k_cache,
            epsilon,
            Int32(dcp_rank),
            execution_config=pdl_launch_config(
                grid_dim=(n_rope_blocks + n_rms_blocks, num_workers, 1),
                block_dim=block_size,
                pdl_level=PDLLevel.ON,
            ),
            host_args=(kv_input_fn,),
        )
        return

    comptime kernel = fused_rope_rmsnorm_quantization_kernel[
        dtype,
        freq_dtype,
        gamma_dtype,
        q_rope_output.LayoutType,
        q_rope.LayoutType,
        input_row_offsets.LayoutType,
        freqs_cis.LayoutType,
        gamma.LayoutType,
        type_of(k_cache),
        block_size,
        n_rope_blocks,
        n_rms_blocks,
        out_rope_dtype,
        store_only,
        KVInputFnType=KVInputFnType,
        QRopeOutputEngine=q_rope_output.Engine,
        QRopeEngine=q_rope.Engine,
        InputRowOffsetsEngine=input_row_offsets.Engine,
        FreqsCisEngine=freqs_cis.Engine,
        GammaEngine=gamma.Engine,
        zero_rope=zero_rope,
        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
    ]

    ctx.enqueue_function[kernel](
        q_rope_output,
        q_rope.as_imm(),
        input_row_offsets.as_imm(),
        freqs_cis.as_imm(),
        gamma.as_imm(),
        k_cache,
        epsilon,
        execution_config=pdl_launch_config(
            grid_dim=(n_rope_blocks + n_rms_blocks, num_workers, 1),
            block_dim=block_size,
            pdl_level=PDLLevel.ON,
        ),
        host_args=(kv_input_fn,),
    )


# ===-----------------------------------------------------------------------===#
# MLA decode: absorbed query projection folded into the RoPE/RMSNorm launch
# ===-----------------------------------------------------------------------===#


@always_inline
def _ssmax_load[T: OptionalPointer](ptr: T, i: Int) -> Scalar[DType.bfloat16]:
    """Element `i` of a bf16 SSMax operand."""
    comptime assert T.dtype == DType.bfloat16, "SSMax operands are bf16"
    return rebind[Scalar[DType.bfloat16]](ptr.value().unsafe_load[width=1](i))


@always_inline
def _ssmax_factor(
    log_pos: Scalar[DType.bfloat16],
    s: Scalar[DType.bfloat16],
    b: Scalar[DType.bfloat16],
) -> Scalar[DType.bfloat16]:
    """SSMax's per-(row, head) factor as the graph computes it.

    The graph compiler contracts `log * s + b` into one fused multiply-add
    (checked bit for bit against the compiled graph), so the product is not
    rounded to bf16 before the add. Float32 holds the exact bf16 product.
    """
    return (
        log_pos.cast[DType.float32]() * s.cast[DType.float32]()
        + b.cast[DType.float32]()
    ).cast[DType.bfloat16]()


comptime _SSMAX_SCALE_THREADS = 128


def _ssmax_scale_q_kernel[
    SsmaxPtrType: OptionalPointer,
    num_heads: Int,
    head_dim: Int,
](
    out_ptr: MutPointer[Scalar[DType.bfloat16], MutAnyOrigin],
    q_ptr: MutPointer[Scalar[DType.bfloat16], MutAnyOrigin],
    ssmax_log: SsmaxPtrType,
    ssmax_s: SsmaxPtrType,
    ssmax_b: SsmaxPtrType,
    num_vecs: Int32,
):
    """Writes `q * ssmax_factor` as bf16, eight head elements a thread."""
    comptime vecs_per_head = head_dim // 8
    var i = Int(global_idx.x)
    if i >= Int(num_vecs):
        return
    var row_head, vec = divmod(i, vecs_per_head)
    var row, head = divmod(row_head, num_heads)
    var f = _ssmax_factor(
        _ssmax_load(ssmax_log, row),
        _ssmax_load(ssmax_s, head),
        _ssmax_load(ssmax_b, head),
    )
    var val = q_ptr.unsafe_load[width=8, alignment=16](i * 8)
    out_ptr.unsafe_store[alignment=16](i * 8, val * SIMD[DType.bfloat16, 8](f))


def _ssmax_scale_q[
    SsmaxPtrType: OptionalPointer, //, num_heads: Int, head_dim: Int
](
    q: TileTensor[.bfloat16, address_space=.generic, ...],
    ssmax_log: SsmaxPtrType,
    ssmax_s: SsmaxPtrType,
    ssmax_b: SsmaxPtrType,
    ctx: DeviceContext,
) raises -> DeviceBuffer[DType.bfloat16]:
    """Returns `q * ssmax_factor` in a new `[rows, heads, head_dim]` buffer.

    The route for a query that cannot take the factor inside the absorbed-query
    launch: a prefill batch, or a decode that does not take the fold.
    """
    comptime assert head_dim % 8 == 0, "the scale takes 8 elements a thread"
    var rows = Int(q.dim(0))
    var num_vecs = rows * num_heads * (head_dim // 8)
    var scaled = ctx.enqueue_create_buffer[DType.bfloat16](
        rows * num_heads * head_dim
    )
    var q_mut = (
        q.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    ctx.enqueue_function[
        _ssmax_scale_q_kernel[SsmaxPtrType, num_heads, head_dim]
    ](
        scaled.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        q_mut,
        ssmax_log,
        ssmax_s,
        ssmax_b,
        Int32(num_vecs),
        execution_config=GridBlockLaunchConfig(
            grid_dim=max(1, ceildiv(num_vecs, _SSMAX_SCALE_THREADS)),
            block_dim=_SSMAX_SCALE_THREADS,
        ),
    )
    return scaled


comptime _ABSORB_TILE_ROWS = 16
"""Query rows of one absorb tile: the rows of an `m16n8k16` MMA."""
comptime _ABSORB_K_CHUNK = 32
"""Contraction elements a lane loads per chunk: four lanes of 8 contiguous."""


@always_inline
def mla_absorb_q_core[
    dtype: DType,
    out_dtype: DType,
    freq_dtype: DType,
    PosFnType: ImplicitlyCopyable & RegisterPassable & def(Int) -> Int,
    //,
    num_heads: Int,
    nope_dim: Int,
    latent_dim: Int,
    rope_dim: Int,
    n_split: Int,
    SsmaxPtrType: OptionalPointer = NullPointer[DType.bfloat16],
](
    q_ptr: ImmPointer[Scalar[dtype], _],
    w_ptr: ImmPointer[Scalar[dtype], _],
    out_ptr: MutPointer[Scalar[out_dtype], _],
    freqs_ptr: ImmPointer[Scalar[freq_dtype], _],
    freq_stride: Int,
    num_rows: Int,
    pos_of_row: PosFnType,
    absorb_block: Int,
    ssmax_log: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_s: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_b: SsmaxPtrType = null_pointer[SsmaxPtrType](),
):
    """One CTA's share of the absorbed query: head `absorb_block // n_split`,
    columns `absorb_block % n_split` of the latent, every 16-row tile of the
    worker's stride.

    `staged[row, head, :latent_dim] = e4m3(q_nope[row, head] @ w_uk[head]^T)` on
    `m16n8k16` MMAs, and with `ns == 0` the same CTA writes the rotated rope
    slice `staged[row, head, latent_dim:]`. This replaces the W_UK batched matmul
    and the query half of `mla_fused_rope_rmsnorm_quantization`.

    A warp owns 8-column tiles of the latent and keeps its slice of `w_uk` in
    registers across the row tiles. The weight does not depend on the previous
    kernel, so it is read before the programmatic wait.

    The contraction order is permuted: lane `t` of a group holds the 8
    contiguous elements `32c + 8t ..` of the chunk, so both operands load 16
    bytes a lane; A and B use the same permutation, so the sum is the same up
    to float32 association.

    `q_ptr` is `[rows, heads, nope + rope]`, `w_ptr` is `[heads, latent, nope]`
    and `out_ptr` is `[rows, heads, latent + rope]`, all contiguous;
    `freqs_ptr` is the RoPE table with `freq_stride` elements a position, and
    `pos_of_row` maps a row to its position.

    With `SsmaxPtrType` non-null the query is the unscaled one and the role
    applies SSMax itself: `ssmax_log` is each row's `log(pos + 1)` and
    `ssmax_s` and `ssmax_b` are each head's scale and bias, all bf16. A query
    element is scaled as `bf16(q * factor)`, the graph multiply's rounding,
    before the projection and before the rope rotation, so the staged query is
    bit-identical to the one a separate multiply gives. The log is read after
    the programmatic wait because an earlier launch of the step wrote it.

    The staged-query kernel and its Moka component (`Kernels/moka/kernels/moka_mla/absorb_q_plan.mojo`)
    both call this.
    """
    comptime assert dtype == DType.bfloat16, "the absorb role takes bf16"
    comptime assert WARP_SIZE == 32, "needs 32-lane warps"
    comptime q_head_dim = nope_dim + rope_dim
    comptime out_head_dim = latent_dim + rope_dim
    comptime chunks = nope_dim // _ABSORB_K_CHUNK
    comptime n_cta = latent_dim // n_split
    comptime n_warp = n_cta // 4
    comptime n_tiles = n_warp // 8
    comptime assert nope_dim % _ABSORB_K_CHUNK == 0
    comptime assert latent_dim % (n_split * 32) == 0
    comptime assert rope_dim == 0 or rope_dim == 64, "rope_dim is 0 or 64"

    # A worker past the last tile has no rows, so it skips the weight load.
    if Int(block_idx.y) >= ceildiv(num_rows, _ABSORB_TILE_ROWS):
        return

    var head, ns = divmod(absorb_block, n_split)
    var warp = thread_idx.x // WARP_SIZE
    var lane = thread_idx.x % WARP_SIZE
    var g = lane // 4
    var t = lane % 4
    var n_w0 = ns * n_cta + warp * n_warp

    var s_head = Scalar[DType.bfloat16](1)
    var b_head = Scalar[DType.bfloat16](0)
    comptime if not SsmaxPtrType.is_null:
        s_head = _ssmax_load(ssmax_s, head)
        b_head = _ssmax_load(ssmax_b, head)

    var w = StaticTuple[SIMD[DType.bfloat16, 8], n_tiles * chunks]()
    comptime for j in range(n_tiles):
        comptime for c in range(chunks):
            w[j * chunks + c] = w_ptr.unsafe_load[width=8, alignment=16](
                (head * latent_dim + n_w0 + 8 * j + g) * nope_dim
                + c * _ABSORB_K_CHUNK
                + 8 * t
            ).cast[DType.bfloat16]()

    wait_on_dependent_grids()

    var num_tiles = ceildiv(num_rows, _ABSORB_TILE_ROWS)
    for tile in range(Int(block_idx.y), num_tiles, Int(grid_dim.y)):
        var row0 = tile * _ABSORB_TILE_ROWS
        var row_t = row0 + g
        var row_b = row0 + g + 8
        # Rows past the end read the last row; their results are never stored.
        var ld_t = min(row_t, num_rows - 1)
        var ld_b = min(row_b, num_rows - 1)

        var top = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        var bottom = StaticTuple[SIMD[DType.bfloat16, 8], chunks]()
        comptime for c in range(chunks):
            top[c] = q_ptr.unsafe_load[width=8, alignment=16](
                (ld_t * num_heads + head) * q_head_dim
                + c * _ABSORB_K_CHUNK
                + 8 * t
            ).cast[DType.bfloat16]()
            bottom[c] = q_ptr.unsafe_load[width=8, alignment=16](
                (ld_b * num_heads + head) * q_head_dim
                + c * _ABSORB_K_CHUNK
                + 8 * t
            ).cast[DType.bfloat16]()

        comptime if not SsmaxPtrType.is_null:
            var f_t = _ssmax_factor(
                _ssmax_load(ssmax_log, ld_t), s_head, b_head
            )
            var f_b = _ssmax_factor(
                _ssmax_load(ssmax_log, ld_b), s_head, b_head
            )
            comptime for c in range(chunks):
                top[c] = top[c] * SIMD[DType.bfloat16, 8](f_t)
                bottom[c] = bottom[c] * SIMD[DType.bfloat16, 8](f_b)

        comptime for j in range(n_tiles):
            var acc = SIMD[DType.float32, 4](0)
            comptime for c in range(chunks):
                comptime for h in range(2):
                    comptime o = 4 * h
                    # A fragment order: (g, k), (g + 8, k), (g, k + 8),
                    # (g + 8, k + 8), two values each.
                    var a = (
                        top[c]
                        .slice[2, offset=o]()
                        .join(bottom[c].slice[2, offset=o]())
                        .join(
                            top[c]
                            .slice[2, offset=o + 2]()
                            .join(bottom[c].slice[2, offset=o + 2]())
                        )
                    )
                    mma(acc, a, w[j * chunks + c].slice[4, offset=o](), acc)
            var col = n_w0 + 8 * j + 2 * t
            if row_t < num_rows:
                out_ptr.unsafe_store[alignment=2](
                    (row_t * num_heads + head) * out_head_dim + col,
                    cast_saturating[out_dtype](
                        SIMD[DType.float32, 2](acc[0], acc[1])
                    ),
                )
            if row_b < num_rows:
                out_ptr.unsafe_store[alignment=2](
                    (row_b * num_heads + head) * out_head_dim + col,
                    cast_saturating[out_dtype](
                        SIMD[DType.float32, 2](acc[2], acc[3])
                    ),
                )

        comptime if rope_dim > 0:
            if ns == 0:
                # 16 rows x 8 lanes of 8 rope elements.
                var row = row0 + thread_idx.x // 8
                var part = thread_idx.x % 8
                if row < num_rows:
                    var f_c = freqs_ptr.unsafe_load[width=8](
                        pos_of_row(row) * freq_stride + 8 * part
                    )
                    var val = q_ptr.unsafe_load[width=8, alignment=16](
                        (row * num_heads + head) * q_head_dim
                        + nope_dim
                        + 8 * part
                    )
                    comptime if not SsmaxPtrType.is_null:
                        val = (
                            val.cast[DType.bfloat16]()
                            * SIMD[DType.bfloat16, 8](
                                _ssmax_factor(
                                    _ssmax_load(ssmax_log, row),
                                    s_head,
                                    b_head,
                                )
                            )
                        ).cast[dtype]()
                    out_ptr.unsafe_store[alignment=8](
                        (row * num_heads + head) * out_head_dim
                        + latent_dim
                        + 8 * part,
                        cast_saturating[out_dtype](rope_value(val, f_c)),
                    )

    launch_dependent_grids()


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(block_size))
)
@__name(
    t"mla_absorb_q_rope_rmsnorm_{dtype}_{out_rope_dtype}{"_round_once" if kv_norm_multiply_before_cast else ""}{"" if SsmaxPtrType.is_null else "_ssmax"}"
)
def mla_absorb_q_rope_rmsnorm_kernel[
    dtype: DType,
    freq_dtype: DType,
    gamma_dtype: DType,
    QRopeOutputLayoutType: TensorLayout,
    QRopeLayoutType: TensorLayout,
    InputRowOffsetsLayoutType: TensorLayout,
    FreqsCisLayoutType: TensorLayout,
    GammaLayoutType: TensorLayout,
    QLayoutType: TensorLayout,
    WLayoutType: TensorLayout,
    cache_t: KVCacheT,
    block_size: Int,
    n_rope_blocks: Int,
    n_rms_blocks: Int,
    out_rope_dtype: DType,
    num_heads: Int,
    nope_dim: Int,
    latent_dim: Int,
    n_split: Int,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    *,
    QRopeOutputEngine: TensorEngine,
    QRopeEngine: TensorEngine,
    InputRowOffsetsEngine: TensorEngine,
    FreqsCisEngine: TensorEngine,
    GammaEngine: TensorEngine,
    QEngine: TensorEngine,
    WEngine: TensorEngine,
    kv_norm_multiply_before_cast: Bool = False,
    SsmaxPtrType: OptionalPointer = NullPointer[DType.bfloat16],
](
    q_rope_output: TileTensor[
        mut=True,
        out_rope_dtype,
        QRopeOutputLayoutType,
        MutUnsafeUntrackedOrigin,
        Engine=QRopeOutputEngine,
    ],
    q_rope: TileTensor[
        dtype, QRopeLayoutType, ImmUnsafeUntrackedOrigin, Engine=QRopeEngine
    ],
    input_row_offsets: TileTensor[
        .uint32,
        InputRowOffsetsLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=InputRowOffsetsEngine,
    ],
    freqs_cis: TileTensor[
        freq_dtype,
        FreqsCisLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=FreqsCisEngine,
    ],
    gamma: TileTensor[
        gamma_dtype,
        GammaLayoutType,
        ImmUnsafeUntrackedOrigin,
        Engine=GammaEngine,
    ],
    q: TileTensor[dtype, QLayoutType, ImmUnsafeUntrackedOrigin, Engine=QEngine],
    w_uk: TileTensor[
        dtype, WLayoutType, ImmUnsafeUntrackedOrigin, Engine=WEngine
    ],
    k_cache: cache_t,
    epsilon: Float32,
    ssmax_log: SsmaxPtrType,
    ssmax_s: SsmaxPtrType,
    ssmax_b: SsmaxPtrType,
    kv_input_fn: KVInputFnType,
) -> None:
    """One launch for the key half of `fused_rope_rmsnorm_quantization_kernel`
    and the whole query side of an absorbed MLA decode.

    The first `n_rope_blocks + n_rms_blocks` blocks of x run the store-only
    RoPE and RMSNorm of the new latent rows. The remaining `num_heads *
    n_split` blocks of x run `mla_absorb_q_core`: the W_UK projection of the nope
    query and the RoPE of the rope query, written to the staged
    `[rows, heads, latent + rope]` query, which starts `latent_dim` columns
    before `q_rope_output`. Block y is the row worker of both
    roles.

    Parameters:
        dtype: Data type of the query and weights, bf16.
        freq_dtype: Data type of the RoPE coefficients.
        gamma_dtype: Data type of the RMSNorm gamma.
        QRopeOutputLayoutType: Layout of the staged rope output view.
        QRopeLayoutType: Layout of the query rope view.
        InputRowOffsetsLayoutType: Layout of the row offsets.
        FreqsCisLayoutType: Layout of the frequency table.
        GammaLayoutType: Layout of the gamma.
        QLayoutType: Layout of the query, `[rows, heads, nope + rope]`.
        WLayoutType: Layout of `w_uk`, `[heads, latent, nope]`.
        cache_t: Type of the KV cache.
        block_size: Threads per block.
        n_rope_blocks: Blocks of the key RoPE.
        n_rms_blocks: Blocks of the latent RMSNorm.
        out_rope_dtype: Data type of the staged query.
        num_heads: Query heads.
        nope_dim: Contraction width of `w_uk`.
        latent_dim: Latent width, the projection's output columns.
        n_split: Blocks that share one head's latent columns.
        KVInputFnType: Type of the closure that loads the latent rows.
        QRopeOutputEngine: Engine of `q_rope_output`.
        QRopeEngine: Engine of `q_rope`.
        InputRowOffsetsEngine: Engine of `input_row_offsets`.
        FreqsCisEngine: Engine of `freqs_cis`.
        GammaEngine: Engine of `gamma`.
        QEngine: Engine of `q`.
        WEngine: Engine of `w_uk`.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm applies
            `gamma` in float32 and rounds once.
        SsmaxPtrType: `OptionalPointer` type of the SSMax operands; a null
            type leaves `q` as given.

    Args:
        q_rope_output: The staged query's rope view, `[rows, heads, rope]`.
        q_rope: Shape and rope width only; never read.
        input_row_offsets: Row offsets of the requests.
        freqs_cis: The RoPE table.
        gamma: The latent RMSNorm gamma.
        q: The query, `[rows, heads, nope + rope]`, contiguous.
        w_uk: The projection, `[heads, latent, nope]`, contiguous.
        k_cache: The latent cache to store into.
        epsilon: The RMSNorm epsilon.
        ssmax_log: Each row's `log(pos + 1)` in bf16, `[rows]`.
        ssmax_s: Each head's SSMax scale in bf16, `[heads]`.
        ssmax_b: Each head's SSMax bias in bf16, `[heads]`.
        kv_input_fn: Loads the new latent rows.
    """
    if block_idx.x >= n_rope_blocks + n_rms_blocks:

        def pos_of_row(row: Int) {var input_row_offsets, var k_cache} -> Int:
            var batch_idx, token_idx = get_batch_and_token_idx_from_row_offsets(
                input_row_offsets, row
            )
            return k_cache.cache_length(batch_idx) + token_idx

        mla_absorb_q_core[
            num_heads,
            nope_dim,
            latent_dim,
            q_rope.static_shape[2],
            n_split,
        ](
            q.unsafe_ptr(),
            w_uk.unsafe_ptr(),
            q_rope_output.unsafe_ptr().unsafe_offset(-latent_dim),
            freqs_cis.unsafe_ptr(),
            Int(freqs_cis.dim(1)),
            Int(q.dim(0)),
            pos_of_row,
            Int(block_idx.x) - n_rope_blocks - n_rms_blocks,
            ssmax_log,
            ssmax_s,
            ssmax_b,
        )
    else:
        _fused_rope_rmsnorm_quantization_body[
            dtype,
            freq_dtype,
            gamma_dtype,
            QRopeOutputLayoutType,
            QRopeLayoutType,
            InputRowOffsetsLayoutType,
            FreqsCisLayoutType,
            GammaLayoutType,
            cache_t,
            block_size,
            n_rope_blocks,
            n_rms_blocks,
            out_rope_dtype,
            True,
            KVInputFnType,
            QRopeOutputEngine=QRopeOutputEngine,
            QRopeEngine=QRopeEngine,
            InputRowOffsetsEngine=InputRowOffsetsEngine,
            FreqsCisEngine=FreqsCisEngine,
            GammaEngine=GammaEngine,
            dcp_size=1,
            dcp_interleave=1,
            zero_rope=False,
            kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
        ](
            q_rope_output,
            q_rope,
            input_row_offsets,
            freqs_cis,
            gamma,
            k_cache,
            epsilon,
            kv_input_fn,
            ContextParallelLayout(0),
        )


@inline(.always)
def mla_absorb_q_rope_rmsnorm[
    dtype: DType,
    freq_dtype: DType,
    gamma_dtype: DType,
    collection_t: KVCollectionT,
    out_dtype: DType,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    n_split: Int = 4,
    kv_norm_multiply_before_cast: Bool = False,
    SsmaxPtrType: OptionalPointer = NullPointer[DType.bfloat16],
](
    q_rope_output: TileTensor[mut=True, out_dtype, ...],
    q_rope: TileTensor[mut=False, dtype, ...],
    q: TileTensor[mut=False, dtype, ...],
    w_uk: TileTensor[mut=False, dtype, ...],
    input_row_offsets: TileTensor[mut=False, .uint32, ...],
    freqs_cis: TileTensor[mut=False, freq_dtype, ...],
    gamma: TileTensor[mut=False, gamma_dtype, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    epsilon: Float32,
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    ssmax_log: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_s: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_b: SsmaxPtrType = null_pointer[SsmaxPtrType](),
) raises:
    """Launches the absorbed-query and key-store kernel of an MLA decode.

    Replaces `mla_fused_rope_rmsnorm_quantization` followed by the W_UK
    batched matmul of `mla_decode_branch_bf16`, for a bf16 query, an FP8
    staged query and no decode context parallelism. `q_rope_output` is the
    rope view of the staged query `[rows, heads, latent + rope]`;
    `q_rope` is the query's rope view, read only for its shape.

    Parameters:
        dtype: Data type of the query and weights.
        freq_dtype: Data type of the RoPE coefficients.
        gamma_dtype: Data type of the RMSNorm gamma.
        collection_t: Type of the KV cache collection.
        out_dtype: Data type of the staged query.
        KVInputFnType: Type of the closure that loads the latent rows.
        n_split: Blocks that share one head's latent columns.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm applies
            `gamma` in float32 and rounds once.
        SsmaxPtrType: `OptionalPointer` type of the SSMax operands; a null
            type takes `q` as already scaled.

    Args:
        q_rope_output: The rope view of the staged query the attention reads.
        q_rope: The query's rope view.
        q: The query, `[rows, heads, nope + rope]`.
        w_uk: `[heads, latent, nope]`.
        input_row_offsets: Row offsets of the requests.
        freqs_cis: The RoPE table.
        gamma: The latent RMSNorm gamma.
        kv_collection: Paged KV cache collection.
        layer_idx: Index of the current transformer layer.
        epsilon: The RMSNorm epsilon.
        kv_input_fn: Loads the new latent rows.
        ctx: Device context.
        ssmax_log: Each row's `log(pos + 1)` in bf16, `[rows]`; see
            `mla_absorb_q_core`.
        ssmax_s: Each head's SSMax scale in bf16, `[heads]`.
        ssmax_b: Each head's SSMax bias in bf16, `[heads]`.
    """
    comptime hw_info = ctx.default_device_info
    comptime sm_count = hw_info.sm_count
    comptime num_heads = q.static_shape[1]
    comptime rope_dim = q_rope_output.static_shape[2]
    comptime kv_norm_dim = gamma.static_shape[0]
    comptime nope_dim = w_uk.static_shape[2]
    comptime latent_dim = w_uk.static_shape[1]
    comptime assert kv_norm_dim == latent_dim, "the cache latent is w_uk's"
    comptime assert (
        _mla_cache_row_elems[
            collection_t.kv_params, collection_t.CacheType.dtype
        ]()
        == latent_dim + rope_dim
    ), "the staged query is a cache row wide"

    comptime block_size = 128
    comptime kernel_simd_width = simd_width_of[dtype, target=ctx.target]()
    comptime n_rope_blocks = ceildiv(
        ceildiv(rope_dim, kernel_simd_width), block_size
    )
    comptime n_rms_blocks = 1
    comptime absorb_blocks = num_heads * n_split
    comptime assert kv_norm_dim <= block_size * kernel_simd_width

    var num_rows = Int(q.dim(0))
    var max_workers = (
        sm_count
        * (hw_info.max_thread_block_size // block_size)
        // (n_rope_blocks + n_rms_blocks + absorb_blocks)
    )
    var num_workers = min(max_workers, num_rows)

    var k_cache = kv_collection.get_key_cache(Int(layer_idx))

    comptime kernel = mla_absorb_q_rope_rmsnorm_kernel[
        dtype,
        freq_dtype,
        gamma_dtype,
        q_rope_output.LayoutType,
        q_rope.LayoutType,
        input_row_offsets.LayoutType,
        freqs_cis.LayoutType,
        gamma.LayoutType,
        q.LayoutType,
        w_uk.LayoutType,
        type_of(k_cache),
        block_size,
        n_rope_blocks,
        n_rms_blocks,
        out_dtype,
        num_heads,
        nope_dim,
        latent_dim,
        n_split,
        KVInputFnType=KVInputFnType,
        QRopeOutputEngine=q_rope_output.Engine,
        QRopeEngine=q_rope.Engine,
        InputRowOffsetsEngine=input_row_offsets.Engine,
        FreqsCisEngine=freqs_cis.Engine,
        GammaEngine=gamma.Engine,
        QEngine=q.Engine,
        WEngine=w_uk.Engine,
        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
        SsmaxPtrType=SsmaxPtrType,
    ]

    ctx.enqueue_function[kernel](
        q_rope_output,
        q_rope.as_imm(),
        input_row_offsets.as_imm(),
        freqs_cis.as_imm(),
        gamma.as_imm(),
        q.as_imm(),
        w_uk.as_imm(),
        k_cache,
        epsilon,
        ssmax_log,
        ssmax_s,
        ssmax_b,
        host_args=(kv_input_fn,),
        execution_config=pdl_launch_config(
            grid_dim=(
                n_rope_blocks + n_rms_blocks + absorb_blocks,
                num_workers,
                1,
            ),
            block_dim=block_size,
            pdl_level=PDLLevel.ON,
        ),
    )


def mla_store_ragged_paged[
    freq_dtype: DType,
    gamma_dtype: DType,
    collection_t: KVCollectionT,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    dcp_size: Int = 1,
    dcp_interleave: Int = 1,
](
    num_tokens: Int,
    input_row_offsets: TileTensor[mut=False, .uint32, ...],
    freqs_cis: TileTensor[mut=False, freq_dtype, ...],
    gamma: TileTensor[mut=False, gamma_dtype, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    epsilon: Float32,
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    dcp_rank: Int = 0,
) raises:
    """Stores raw MLA latent rows into the paged cache, normed and roped.

    The store half of `mla_prefill_decode_graph_bf16` without the attention:
    the fused RoPE + RMSNorm + quantization kernel runs over every row the
    caller supplies through `kv_input_fn`, RMSNorming the first `kv_norm_dim`
    elements against `gamma`, roping the trailing rope slice at each row's
    absolute position `cache_length + token_idx`, and writing the row to the
    cache in the cache dtype. Rows a drafter stores but never queries need
    this path; the attention graph always attends every query row, so it
    cannot stand in for the store.

    Parameters:
        freq_dtype: Data type of frequency cosine/sine values.
        gamma_dtype: Data type of RMSNorm gamma weights.
        collection_t: Type of the KV cache collection (inferred).
        KVInputFnType: Type of the closure that loads the KV latent values
            (inferred).
        dcp_size: Ranks of the context-parallel group that shares each
            request's KV positions; 1 stores every row.
        dcp_interleave: Consecutive positions a rank owns before the next
            rank's turn (see `ContextParallelLayout`).

    Args:
        num_tokens: Total rows to store; the caller's row count.
        input_row_offsets: Row offsets indicating request boundaries.
            Shape: [num_batches + 1].
        freqs_cis: Precomputed interleaved RoPE frequency values. Shape:
            [max_seq_len, rope_dim]; row `cache_length + token_idx` ropes a
            row.
        gamma: RMSNorm gamma weights. Shape: [kv_norm_dim].
        kv_collection: Paged KV cache collection.
        layer_idx: Index of the current transformer layer.
        epsilon: Small constant for numerical stability in RMSNorm.
        kv_input_fn: Closure that loads the raw KV latent values. Shape:
            [num_tokens, cache_head_dim], where cache_head_dim = kv_norm_dim
            + rope_dim. It runs on the device, so it must copy what it
            captures.
        ctx: Device context for kernel execution.
        dcp_rank: This rank's index in the context-parallel group. Outside a
            group (`dcp_size == 1`) the layout never reads it.
    """
    comptime kv_params = collection_t.kv_params
    comptime assert kv_params.is_mla, "kv_params.is_mla should be true"
    comptime assert kv_params.num_heads == 1, "kv_params.num_heads should be 1"
    comptime cache_row_elems = _mla_cache_row_elems[
        kv_params, collection_t.dtype
    ]()
    comptime kv_norm_dim = gamma.static_shape[0]
    comptime rope_dim = cache_row_elems - kv_norm_dim
    comptime assert (
        rope_dim > 0
    ), "the store op needs a rope slice: a cache row wider than kv_norm_dim"
    comptime assert (
        freqs_cis.static_shape[1] == rope_dim
    ), "freqs_cis's width must equal the cache row's rope slice"

    # A step can legitimately store no rows, and a zero-width grid is a
    # launch error.
    if num_tokens == 0:
        return

    # The store-only specialization uses the query tile for its row count
    # and rope width, but never reads or writes its storage.
    var q_rope_buf = ctx.enqueue_create_buffer[DType.bfloat16](
        num_tokens * rope_dim
    )
    var q_rope = TileTensor(
        q_rope_buf, row_major(num_tokens, Idx[1], Idx[rope_dim])
    )

    mla_fused_rope_rmsnorm_quantization[
        store_only=True, dcp_size=dcp_size, dcp_interleave=dcp_interleave
    ](
        q_rope,
        q_rope.as_unsafe_any_origin(),  # hack aliasing.
        input_row_offsets,
        freqs_cis,
        gamma,
        kv_collection,
        layer_idx,
        epsilon,
        kv_input_fn,
        ctx,
        dcp_rank,
    )


# ===-----------------------------------------------------------------------===#
# Manually fused MLA prefill branch (FP8)
# ===-----------------------------------------------------------------------===#


def mla_prefill_branch_fp8[
    dtype: DType,
    fp8_dtype: DType,
    fp8_scale_dtype: DType,
    collection_t: KVCollectionT,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
    mask_str: StaticString,
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
](
    output: TileTensor[mut=True, dtype, address_space=.generic, ...],
    q: TileTensor[dtype, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    buffer_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    cache_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    buffer_length: Int,
    w_k: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_k_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    w_uv: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_uv_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
) raises:
    """
    This is a manually fused kernel that performs the following operations:
    - Apply RoPE to the query and the key cache (in-place).
    - Apply RMSNorm to the non-rope portion of the key cache (in-place).
    - Copy the KV latent values from PagedKVCache to a contiguous buffer.
    - Quantize the KV latent values to fp8.
    - Up-project the latent KV values to full K and V through two matmuls.
    - Perform MLA prefill.

    Parameters:
        dtype: Data type of the input and output tensors.
        fp8_dtype: Data type of the fp8 input and output tensors.
        fp8_scale_dtype: Data type of the fp8 scale input and output tensors.
        collection_t: Type of the KV collection.
        KVInputFnType: Type of the closure that loads the KV latent
            values (inferred).
        m_scale_granularity: Granularity of the scale for M dimension of the
            matrix multiplication.
        n_scale_granularity: Granularity of the scale for N dimension of the
            matrix multiplication.
        k_scale_granularity: Granularity of the scale for K dimension of the
            matrix multiplication.
        mask_str: Mask variant.
        kernels: The vendor's MLA graph kernels; see `MLAGraphKernels`.

    Args:
        output: Output tensor of shape [tot_seq_len, num_heads, v_head_dim].
        q: Combined query tensor containing both nope and rope parts. Shape:
            [tot_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim].
        input_row_offsets: Indicates where each request starts and ends in
            `q`. Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values for rotary position
            embeddings. Shape: [max_seq_len, qk_rope_head_dim].
        kv_norm_gamma: RMSNorm gamma weights for normalizing the KV cache.
            Shape: [kv_lora_rank].
        kv_collection: Paged KV Cache object.
        layer_idx: Layer index.
        scale: Scale for the attention calculation.
        epsilon: Small constant for numerical stability in RMSNorm.
        buffer_row_offsets: Indicates where each request's KV latent values
            should be stored in the contiguous K buffer. This is a 1D tensor
            of shape [num_batches + 1].
        cache_offsets: Indicates the starting token position in the KV cache
            from which to copy KV latent values for each request. This is a 1D
            tensor of shape [num_batches + 1].
        buffer_length: The total number of tokens in the KV cache. Scalar.
        w_k: Weight matrix for up-projecting the latent cache to full K. Shape:
            [num_heads * qk_nope_head_dim, kv_latent_dim].
        w_k_scale: Scale tensor for `w_k`.
        w_uv: Weight tensor for projecting latent values to V. Shape:
            [num_heads, v_head_dim, kv_latent_dim].
        w_uv_scale: Scale tensor for `w_uv`.
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim. It runs on the device, so it must copy what
            it captures.
        ctx: Device context.
    """
    comptime kv_params = collection_t.kv_params
    comptime assert kv_params.is_mla, "kv_params.is_mla should be true"
    comptime assert kv_params.num_heads == 1, "kv_params.num_heads should be 1"

    comptime num_heads = q.static_shape[1]
    comptime q_head_dim = q.static_shape[2]
    comptime v_head_dim = output.static_shape[2]
    comptime k_cache_dim = kv_params.head_size

    comptime assert w_k.shape_known, "w_k's shape should be static"
    comptime kv_latent_dim = w_k.static_shape[1]
    # Derive the rotary width from cache+latent, not freqs_cis, so a NoPE model
    # with no rotary table can still reach this op.
    comptime qk_rope_head_dim = k_cache_dim - kv_latent_dim
    comptime qk_nope_head_dim = q_head_dim - qk_rope_head_dim
    comptime assert (
        qk_rope_head_dim == 0 or freqs_cis.static_shape[1] == qk_rope_head_dim
    ), "freqs_cis's width should be k_cache_dim - kv_latent_dim."
    comptime assert (
        w_k.static_shape[0] == num_heads * qk_nope_head_dim
    ), "w_k.shape[0] should be equal to num_heads * qk_nope_head_dim"
    comptime assert w_uv.shape_known, "w_uv's shape should be static"
    comptime assert (
        w_uv.static_shape[0] == num_heads
    ), "w_uv.shape[0] should be equal to num_heads"
    comptime assert (
        w_uv.static_shape[1] == v_head_dim
    ), "w_uv.shape[1] should be equal to v_head_dim"
    comptime assert (
        w_uv.static_shape[2] == kv_latent_dim
    ), "w_uv.shape[2] should be equal to kv_latent_dim"

    comptime assert m_scale_granularity == 1, "m_scale_granularity should be 1"
    comptime assert (
        n_scale_granularity == k_scale_granularity
        and n_scale_granularity in (64, 128)
    ), (
        "n_scale_granularity and k_scale_granularity must be equal and in"
        " (64, 128)"
    )

    # Return early if we have no tokens to process.
    if buffer_length == 0:
        return

    var seq_len = Int(q.dim(0))

    # =========================================================================#
    # QK RoPE and K cache RMSNorm                                              #
    # =========================================================================#

    # Create a view of the `q` tensor that only contains the last
    # qk_rope_head_dim columns of each Q head. The reshape pins the static
    # strides, which `q`'s type may not carry.
    var q_rope = q[:, :, Idx[qk_nope_head_dim] :].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )

    # In-place update of the rope part of the `q` tensor
    var q_rope_mut = TileTensor(
        q_rope.unsafe_ptr().unsafe_mut_cast[True](),
        q_rope.layout,
    )

    mla_fused_rope_rmsnorm_quantization(
        q_rope_mut,
        q_rope.as_unsafe_any_origin(),  # hack aliasing.
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        kv_collection,
        layer_idx,
        epsilon,
        kv_input_fn,
        ctx,
    )

    # =========================================================================#
    # Up-project the latent KV cache to full K and V                           #
    # =========================================================================#

    # First, dump the k cache to a contiguous buffer
    # allocate a buffer for raw latent KV values
    var k_latent_buf = ctx.enqueue_create_buffer[dtype](
        buffer_length * kv_latent_dim
    )
    var k_latent = TileTensor(
        k_latent_buf,
        row_major(buffer_length, Idx[kv_latent_dim]),
    )

    # copy the k cache to the latent buffer
    var k_cache = kv_collection.get_key_cache(Int(layer_idx))
    _k_cache_to_buffer(
        buffer_row_offsets,
        cache_offsets,
        k_cache,
        Int32(buffer_length),
        k_latent,
        ctx,
    )

    # quantize the latent KV values to fp8
    # allocate buffers for fp8 latent KV values and scales
    # TODO: Fused the _k_cache_to_buffer with the quantize_dynamic_scaled_fp8
    var fp8_k_latent_buf = ctx.enqueue_create_buffer[fp8_dtype](
        buffer_length * kv_latent_dim
    )
    var fp8_k_latent = TileTensor(
        fp8_k_latent_buf,
        row_major(buffer_length, Idx[kv_latent_dim]),
    )

    # the scales are stored in a transposed, padded format
    comptime scales_m_padding = 16 // size_of[fp8_scale_dtype]()
    var scales_padded_m = align_up(buffer_length, scales_m_padding)
    var fp8_k_latent_scale_buf = ctx.enqueue_create_buffer[fp8_scale_dtype](
        scales_padded_m * ceildiv(kv_latent_dim, k_scale_granularity)
    )
    var fp8_k_latent_scale = TileTensor(
        fp8_k_latent_scale_buf,
        row_major(
            (Idx[ceildiv(kv_latent_dim, k_scale_granularity)], scales_padded_m)
        ),
    )

    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](row: Int, col: Int) {var k_latent} -> SIMD[k_latent.dtype, width]:
        return k_latent.load[width=width]((row, col))

    quantize_dynamic_scaled_fp8[
        in_dtype=k_latent.dtype,
        group_size_or_per_token=k_scale_granularity,
        num_cols=k_latent.static_shape[1],
    ](
        input_fn,
        fp8_k_latent,
        fp8_k_latent_scale,
        1200.0,
        ctx,
        Int(k_latent.dim[0]()),
    )

    # Up-project latent KV values to K.
    var k_buf = ctx.enqueue_create_buffer[dtype](
        buffer_length * num_heads * qk_nope_head_dim
    )
    var k_flat = TileTensor(
        k_buf,
        row_major(buffer_length, Idx[num_heads * qk_nope_head_dim]),
    )
    matmul_dynamic_scaled_fp8[
        input_scale_granularity="block",
        weight_scale_granularity="block",
        m_scale_granularity=m_scale_granularity,
        n_scale_granularity=n_scale_granularity,
        k_scale_granularity=k_scale_granularity,
        transpose_b=True,
    ](
        k_flat,
        fp8_k_latent,
        w_k,
        fp8_k_latent_scale,
        w_k_scale,
        ctx,
    )

    # Reuse decode's rank-3 w_uv by flattening [H, Dv, K] -> [H*Dv, K].
    var w_v = w_uv.reshape(
        row_major(Idx[num_heads * v_head_dim], Idx[kv_latent_dim]),
    )
    var w_v_scale = w_uv_scale.reshape(
        row_major(
            (
                Idx[num_heads * (v_head_dim // n_scale_granularity)],
                Idx[kv_latent_dim // k_scale_granularity],
            )
        ),
    )

    # Up-project latent KV values to V.
    var v_buf = ctx.enqueue_create_buffer[dtype](
        buffer_length * num_heads * v_head_dim
    )
    var v_flat = TileTensor(
        v_buf,
        row_major(buffer_length, Idx[num_heads * v_head_dim]),
    )
    matmul_dynamic_scaled_fp8[
        input_scale_granularity="block",
        weight_scale_granularity="block",
        m_scale_granularity=m_scale_granularity,
        n_scale_granularity=n_scale_granularity,
        k_scale_granularity=k_scale_granularity,
        transpose_b=True,
    ](
        v_flat,
        fp8_k_latent,
        w_v,
        fp8_k_latent_scale,
        w_v_scale,
        ctx,
    )

    var k = TileTensor(
        k_buf,
        row_major((buffer_length, Idx[num_heads], Idx[qk_nope_head_dim])),
    )
    var v = TileTensor(
        v_buf,
        row_major(buffer_length, Idx[num_heads], Idx[v_head_dim]),
    )

    # On AMD a unit-scale FP8 latent cache needs FP8 Q/K/V together for the
    # validated FP8xFP8 path; bf16 Q hits an unsupported fp8xbf16 MFMA.
    comptime stage_prefill_fp8_amd = (
        ctx.target.is_amd_gpu()
        and dtype == .bfloat16
        and collection_t.CacheType.dtype == .float8_e4m3fn
        and not collection_t.CacheType.quantization_enabled
    )
    comptime if stage_prefill_fp8_amd:
        var q_fp8_buf = ctx.enqueue_create_buffer[.float8_e4m3fn](
            seq_len * num_heads * q_head_dim
        )
        var q_fp8 = TileTensor(
            q_fp8_buf,
            row_major(seq_len, Idx[num_heads], Idx[q_head_dim]),
        )
        var q_view = q.as_imm().bitcast[.bfloat16]()
        convert_bf16_to_fp8_e4m3fn(q_view, q_fp8, ctx)

        var k_fp8_buf = ctx.enqueue_create_buffer[.float8_e4m3fn](
            buffer_length * num_heads * qk_nope_head_dim
        )
        var k_fp8 = TileTensor(
            k_fp8_buf,
            row_major((buffer_length, Idx[num_heads], Idx[qk_nope_head_dim])),
        )
        var k_view = k.as_imm().bitcast[.bfloat16]()
        convert_bf16_to_fp8_e4m3fn(k_view, k_fp8, ctx)

        var v_fp8_buf = ctx.enqueue_create_buffer[.float8_e4m3fn](
            buffer_length * num_heads * v_head_dim
        )
        var v_fp8 = TileTensor(
            v_fp8_buf,
            row_major(buffer_length, Idx[num_heads], Idx[v_head_dim]),
        )
        var v_view = v.as_imm().bitcast[.bfloat16]()
        convert_bf16_to_fp8_e4m3fn(v_view, v_fp8, ctx)

        generic_flare_mla_prefill_kv_cache_ragged[
            mask_str=mask_str,
            kernels=kernels.Kernels,
        ](
            q_fp8,
            k_fp8,
            v_fp8,
            buffer_row_offsets,
            cache_offsets,
            input_row_offsets,
            kv_collection,
            layer_idx,
            scale,
            output,
            ctx,
        )
    else:
        generic_flare_mla_prefill_kv_cache_ragged[
            mask_str=mask_str,
            kernels=kernels.Kernels,
        ](
            q,
            k,
            v,
            buffer_row_offsets,
            cache_offsets,
            input_row_offsets,
            kv_collection,
            layer_idx,
            scale,
            output,
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# Manually fused MLA decode branch (FP8)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def quantize_and_bmm_fp8_helper[
    dtype: DType,
    c_dtype: DType,
    fp8_dtype: DType,
    fp8_scale_dtype: DType,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
](
    c: TileTensor[mut=True, c_dtype, address_space=.generic, ...],
    a: TileTensor[dtype, address_space=.generic, ...],
    b: TileTensor[fp8_dtype, address_space=.generic, ...],
    b_scales: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """
    Helper function to quantize and perform a batched matrix multiplication.
    This function uses the transposed view of the input tensor `a`.

    Parameters:
        dtype: Data type of the input tensor `a`.
        c_dtype: Data type of the output tensor `c`. When this is an FP8 type
            the matmul epilogue quantizes as it stores, so no separate
            conversion pass is needed downstream.
        fp8_dtype: Data type of the FP8 quantized tensors.
        fp8_scale_dtype: Data type of the FP8 scale tensors.
        m_scale_granularity: Granularity of the scale for the M dimension of
            the batched matrix multiplication.
        n_scale_granularity: Granularity of the scale for the N dimension of
            the batched matrix multiplication.
        k_scale_granularity: Granularity of the scale for the K dimension of
            the batched matrix multiplication, also the quantization group
            size for `a`.

    Args:
        c: Output tensor for the batched matrix multiplication result. Shape:
            [batch, m, n].
        a: Input tensor to quantize to FP8 and use as the left operand, loaded
            via a transposed view. Shape: [m, batch, k].
        b: FP8 weight tensor used as the right operand. Shape: [batch, n, k].
        b_scales: Scale tensor for `b`.
        ctx: Device context for buffer allocation and kernel execution.
    """

    # Evidence assert for TileTensor load Coord constraint.
    comptime assert type_of(a).flat_rank >= 3

    comptime B = a.static_shape[1]
    comptime K = a.static_shape[2]
    comptime N = b.static_shape[1]

    var m = Int(a.dim(0))

    # allocate buffers for quantized a and its scales
    var fp8_a_buf = ctx.enqueue_create_buffer[fp8_dtype](B * m * K)
    var fp8_a = TileTensor(fp8_a_buf, row_major(Idx[B], m, Idx[K]))

    # the scales are stored in a transposed, padded format
    comptime scales_m_padding = 16 // size_of[fp8_scale_dtype]()
    var scales_padded_m = align_up(m, scales_m_padding)
    var fp8_a_scale_buf = ctx.enqueue_create_buffer[fp8_scale_dtype](
        B * ceildiv(K, k_scale_granularity) * scales_padded_m
    )
    var fp8_a_scale = TileTensor(
        fp8_a_scale_buf,
        row_major(
            (Idx[B], Idx[ceildiv(K, k_scale_granularity)], scales_padded_m)
        ),
    )

    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](batch: Int, row: Int, col: Int) {var a} -> SIMD[dtype, width]:
        # First transpose the q_nope tensor from [row, batch, col] to [batch, row, col].
        comptime assert a.flat_rank == 3
        return a.load[width=width]((row, batch, col))

    batched_quantize_dynamic_scaled_fp8[
        in_dtype=dtype,
        group_size_or_per_token=k_scale_granularity,
        num_cols=K,
    ](
        input_fn,
        fp8_a,
        fp8_a_scale,
        1200.0,
        ctx,
        num_rows=m,
        batch_size=B,
    )

    batched_matmul_dynamic_scaled_fp8[
        input_scale_granularity="block",
        weight_scale_granularity="block",
        m_scale_granularity=m_scale_granularity,
        n_scale_granularity=n_scale_granularity,
        k_scale_granularity=k_scale_granularity,
        transpose_b=True,
    ](
        c,
        fp8_a,
        b,
        fp8_a_scale,
        b_scales,
        ctx,
    )


# AMD sparse MLA decode gathers each token's top-k rows into scratch with the
# kernel below unless the caller supplies a split-K partition count, in which
# case it reads them in place, as prefill always does, through
# `SparseRowsMHAOperand`.
comptime _AMD_SPARSE_MLA_GATHER_VEC = 16


def _amd_sparse_mla_split_len(
    indices_stride: Int, split_len_bound: Int, honor_bound: Bool
) -> Int:
    """Returns the selected-row count an AMD sparse arm sizes its split from.

    `indices_stride` is the sparse index row stride, an upper bound on the
    rows a token attends. A decode context-parallel caller compacts each
    token's selection to its owned rows and passes the tight count as
    `split_len_bound`; 0 means no bound.

    The bound applies only when the launch writes `lse_out` (`honor_bound`),
    as on the dense path (`flare_mla_decoding` sizes its split from the bound
    under `if not LseOutPtrType.is_null`): the captured decode graph sizes its
    grid from the stride alone, so a bound that changed the count would change
    the grid shape of a captured launch.

    Args:
        indices_stride: The sparse index row stride.
        split_len_bound: The caller's tight upper bound on a token's selected
            rows, or 0.
        honor_bound: Whether this launch writes the LSE and so may honour
            `split_len_bound`.

    Returns:
        The row count the arm's partition heuristic should see.
    """
    if honor_bound and split_len_bound > 0:
        return min(indices_stride, split_len_bound)
    return indices_stride


@__name(t"amd_sparse_mla_gather_kv_rows_{k_cache_dim}_{rows_per_block}")
def _amd_sparse_mla_gather_kv_rows[
    CacheT: KVCacheT,
    k_cache_dim: Int,
    rows_per_block: Int,
    has_topk_lengths: Bool = True,
](
    k_cache: CacheT,
    blocks_base: MutPointer[Scalar[CacheT.dtype], MutAnyOrigin],
    d_indices: MutPointer[Int32, MutAnyOrigin],
    topk_lengths: MutPointer[Int32, MutAnyOrigin],
    scratch: MutPointer[Scalar[CacheT.dtype], MutAnyOrigin],
    indices_stride: Int32,
):
    """Gathers selected MLA latent rows from a paged KV cache into scratch.

    Grid: `(ceildiv(indices_stride, rows_per_block), batch_size)`; each
    block packs `rows_per_block` (batch, slot) rows, copied (or
    zero-filled) one `k_cache_dim`-wide row by `thread_idx.x` vector
    lanes of `_AMD_SPARSE_MLA_GATHER_VEC` elements each (`thread_idx.y`
    is the row), so a wavefront moves 64 x 16 B at a stride of 16 B
    instead of 64 scalar bytes. Slots at or past `topk_lengths[batch]`,
    and any `-1` (invalid) index, are zero-filled -- correctness relies on
    the caller masking these columns out (a zero row participates in, and
    would corrupt, an unmasked softmax). Without `has_topk_lengths`, every
    token keeps the full `indices_stride` and `topk_lengths` is not read.
    """
    comptime assert CacheT.kv_params.num_heads == 1, (
        "AMD sparse MLA gather only supports a single-head (absorbed"
        " latent) KV cache."
    )
    comptime assert (
        k_cache_dim % _AMD_SPARSE_MLA_GATHER_VEC == 0
    ), "AMD sparse MLA gather vector lanes must tile k_cache_dim exactly."

    var indices_stride_i = Int(indices_stride)
    var batch_idx = block_idx.y
    var col = block_idx.x * rows_per_block + thread_idx.y
    if col < indices_stride_i:
        var vec_off = thread_idx.x * _AMD_SPARSE_MLA_GATHER_VEC
        var slot = batch_idx * indices_stride_i + col
        var dst = scratch.unsafe_offset(slot * k_cache_dim).unsafe_offset(
            vec_off
        )

        var encoded = d_indices.unsafe_offset(slot)[]
        var topk_len = indices_stride_i
        comptime if has_topk_lengths:
            topk_len = Int(topk_lengths.unsafe_offset(batch_idx)[])
        if col < topk_len and encoded >= 0:
            var virtual_row = Int(k_cache.get_tma_row(encoded))
            var src = blocks_base.unsafe_offset(
                virtual_row * k_cache_dim
            ).unsafe_offset(vec_off)
            dst.unsafe_store(
                src.unsafe_load[width=_AMD_SPARSE_MLA_GATHER_VEC]()
            )
        else:
            dst.unsafe_store(SIMD[CacheT.dtype, _AMD_SPARSE_MLA_GATHER_VEC](0))


@__name(t"amd_sparse_mla_gather_kv_rows_lengths_{k_cache_dim}_{rows_per_block}")
def _amd_sparse_mla_gather_kv_rows_and_lengths[
    CacheT: KVCacheT,
    k_cache_dim: Int,
    rows_per_block: Int,
    has_topk_lengths: Bool = True,
](
    k_cache: CacheT,
    blocks_base: MutPointer[Scalar[CacheT.dtype], MutAnyOrigin],
    d_indices: MutPointer[Int32, MutAnyOrigin],
    topk_lengths: MutPointer[Int32, MutAnyOrigin],
    scratch: MutPointer[Scalar[CacheT.dtype], MutAnyOrigin],
    valid_lengths: MutPointer[UInt32, MutAnyOrigin],
    indices_stride: Int32,
    selection_lag: Int32,
):
    """Gathers like `_amd_sparse_mla_gather_kv_rows` and writes each token's
    valid length for `PaddingMask`, replacing a separate scan launch.

    The length is closed-form, as in SM100 sparse decode: a plain top-k row
    holds `min(top_k, visible)` valid slots followed by `-1` padding, so a
    row selected `selection_lag` tokens earlier holds
    `min(top_k, visible - selection_lag)`. As on SM100,
    `assert_sparse_row_packed` checks that contract in assert-enabled builds
    only for a lagged row; at lag 0 it relies on the indexer's packed-row
    contract. One thread per token writes the length.
    """
    _amd_sparse_mla_gather_kv_rows[
        CacheT,
        k_cache_dim,
        rows_per_block,
        has_topk_lengths=has_topk_lengths,
    ](k_cache, blocks_base, d_indices, topk_lengths, scratch, indices_stride)

    if block_idx.x == 0 and thread_idx.x == 0 and thread_idx.y == 0:
        var batch_idx = block_idx.y
        var stride = Int(indices_stride)
        var topk_len = stride
        comptime if has_topk_lengths:
            topk_len = min(
                max(Int(topk_lengths.unsafe_offset(batch_idx)[]), 0), stride
            )
        # Decode reads one new token per sequence, so it sees the cached
        # keys plus itself.
        var visible = k_cache.cache_length(batch_idx) + 1
        assert_sparse_row_packed[SparseRowLayout()](
            d_indices,
            stride,
            batch_idx,
            visible,
            Int(selection_lag),
            topk_len,
        )
        valid_lengths.unsafe_offset(batch_idx)[] = UInt32(
            min(topk_len, max(visible - Int(selection_lag), 0))
        )


comptime _AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS = 256


@__name("amd_sparse_mla_row_valid_lengths")
def _amd_sparse_mla_row_valid_lengths[
    BLOCK_SIZE: Int = _AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS,
](
    d_indices: MutPointer[Int32, MutAnyOrigin],
    topk_lengths: MutPointer[Int32, MutAnyOrigin],
    valid_lengths: MutPointer[UInt32, MutAnyOrigin],
    indices_stride: Int32,
    zero_row: MutPointer[UInt8, MutAnyOrigin],
    zero_row_bytes: Int32,
):
    """Writes each token's valid prefix length for `PaddingMask`.

    The caller's `topk_lengths` is the constant `index_topk` (the Python
    graph broadcasts it, which is exact for SM100 -- see
    `OffsetPosition.causal_key_count` -- but names no real count), so
    masking with it leaves every zero-filled invalid slot visible to the
    softmax. The indexer's bounded top-k writes the invalid slots as a `-1`
    suffix, so the first negative index is the row's true length.

    Taking the FIRST negative rather than counting the non-negatives matters:
    if a `-1` ever appeared mid-row the count would overcount and re-admit a
    zero row, while the first-negative truncates instead. Truncating loses
    keys; admitting a zero row corrupts the softmax denominator.

    The length is also capped at `topk_lengths[row]`, so a slot past the
    caller's top-k length is never admitted even when its index is valid.

    Block 0 also clears `zero_row`, the row `SparseRowsMHAOperand` reads for
    every slot past a token's valid length, which saves a separate fill
    launch per layer.
    """
    var row = block_idx.x
    if row == 0:
        for i in range(thread_idx.x, Int(zero_row_bytes), BLOCK_SIZE):
            zero_row.unsafe_offset(i)[] = 0
    var base = row * Int(indices_stride)

    # Strided scan: thread `t` examines columns `t, t+BLK, t+2*BLK, ...`
    # and keeps the first negative it sees (or `indices_stride` if none).
    var tid = thread_idx.x
    var stride = Int(indices_stride)
    var local_length = stride
    for col in range(tid, stride, BLOCK_SIZE):
        if d_indices.unsafe_offset(base + col)[] < 0:
            local_length = col
            break

    # Block-reduce the per-thread partial minima with MIN: same reduction as
    # the serial first-negative scan, identical result for any input.
    var block_min = block.min[
        block_size=BLOCK_SIZE,
        broadcast=False,
    ](
        SIMD[DType.int32, 1](local_length)
    )[0]

    if tid == 0:
        var topk_len = min(
            max(Int(topk_lengths.unsafe_offset(row)[]), 0), stride
        )
        valid_lengths.unsafe_offset(row)[] = UInt32(
            min(Int(block_min), topk_len)
        )


@__name("amd_sparse_mla_compact_indices")
def _amd_sparse_mla_compact_indices[
    BLOCK_SIZE: Int = _AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS,
](
    d_indices: MutPointer[Int32, MutAnyOrigin],
    topk_lengths: MutPointer[Int32, MutAnyOrigin],
    compact_indices: MutPointer[Int32, MutAnyOrigin],
    valid_lengths: MutPointer[UInt32, MutAnyOrigin],
    indices_stride: Int32,
    zero_row: MutPointer[UInt8, MutAnyOrigin],
    zero_row_bytes: Int32,
):
    """Moves each row's valid indices to the front and records their count.

    `_amd_sparse_mla_row_valid_lengths` assumes the invalid slots form a `-1`
    suffix. A k-pooled selection breaks that: unselected pools leave `-1`
    holes inside the row, and the always-selected tail columns after them
    hold the query's most recent positions, its own included. Truncating at
    the first `-1` would drop those. Compacting keeps every valid key in
    front of a `-1` suffix, so the count is an exact `PaddingMask` length.
    Order within the row is preserved; attention does not depend on it.

    Only the first `topk_lengths[row]` slots are read, so the count never
    exceeds `topk_lengths[row]`.

    Args:
        d_indices: `[rows, indices_stride]` physical rows, `-1` if unused.
        topk_lengths: Slots of each row to read.
        compact_indices: `[rows, indices_stride]` output, valid indices
            first, then `-1`.
        valid_lengths: `[rows]` output, each row's valid index count.
        indices_stride: Slots per row.
        zero_row: `zero_row_bytes` bytes that block 0 clears.
        zero_row_bytes: Size of `zero_row`.
    """
    var row = block_idx.x
    # The in-place decode reads this row for every padded slot, so it must
    # be zero before any partition runs; the compaction launch precedes it.
    if row == 0:
        for i in range(thread_idx.x, Int(zero_row_bytes), BLOCK_SIZE):
            zero_row.unsafe_offset(i)[] = 0
    var stride = Int(indices_stride)
    var base = row * stride
    var tid = thread_idx.x
    var scan_len = min(max(Int(topk_lengths.unsafe_offset(row)[]), 0), stride)

    # Each thread owns one contiguous run of the row, so a single block scan
    # places every index. Scanning BLOCK_SIZE-wide chunks instead costs two
    # block reductions per chunk, which makes the launch latency-bound.
    var run = ceildiv(scan_len, BLOCK_SIZE)
    var begin = min(tid * run, scan_len)
    var end = min(begin + run, scan_len)
    var count = Int32(0)
    for col in range(begin, end):
        if d_indices.unsafe_offset(base + col)[] >= 0:
            count += 1
    var offset = block.prefix_sum[block_size=BLOCK_SIZE, exclusive=True](count)
    var written = block.sum[block_size=BLOCK_SIZE, broadcast=True](count)
    var dst = base + Int(offset)
    for col in range(begin, end):
        var index = d_indices.unsafe_offset(base + col)[]
        if index >= 0:
            compact_indices.unsafe_offset(dst)[] = index
            dst += 1

    for col in range(Int(written) + tid, stride, BLOCK_SIZE):
        compact_indices.unsafe_offset(base + col)[] = -1
    if tid == 0:
        valid_lengths.unsafe_offset(row)[] = UInt32(written)


# At most MI355X's `grid.z` extent (`MAX_GRID_DIM_Z`, 65536). The decode and
# split-K reduce launch one z-slice per query token.
comptime _AMD_SPARSE_MLA_MAX_LAUNCH_TOKENS = 65535


def _amd_sparse_mla_bf16_rows[
    dtype: DType,
    cache_t: KVCacheT,
    //,
    num_heads: Int,
    k_cache_dim: Int,
    kv_latent_dim: Int,
    max_launch_tokens: Int = _AMD_SPARSE_MLA_MAX_LAUNCH_TOKENS,
    # Presence of the `float32` LSE output; see `mla_splitk_reduce`.
    LseO: OptionalPointer = NullPointer[DType.float32],
](
    output: TileTensor[mut=True, address_space=.generic, ...],
    q: TileTensor[dtype, address_space=.generic, ...],
    k_cache: cache_t,
    indices: MutPointer[Int32, MutAnyOrigin],
    topk_lengths: MutPointer[Int32, MutAnyOrigin],
    indices_stride: Int,
    compact_indices: MutPointer[Int32, MutAnyOrigin],
    valid_lengths: MutPointer[UInt32, MutAnyOrigin],
    zero_row: MutPointer[Scalar[cache_t.dtype], MutAnyOrigin],
    scale: Float32,
    ctx: DeviceContext,
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    lse_out: LseO = null_pointer[LseO](),
    split_len_bound: Int = 0,
) raises:
    """Attends each token's selected rows in place: the AMD sparse rows arm.

    Compacts every token's selection with `_amd_sparse_mla_compact_indices`,
    then decodes over the compacted rows straight from the paged cache, at
    most `max_launch_tokens` tokens per launch.

    `q` and the cache share a dtype in the unit-scale FP8 case, because the
    AMD decode kernel has no BF16-Q / FP8-KV arm below the 576-wide rotary
    row; the caller converts the absorbed query (`mla_decode_branch_bf16`).

    Parameters:
        dtype: Q element type (inferred).
        cache_t: The latent KV cache type (inferred).
        num_heads: Query heads on this device.
        k_cache_dim: Latent plus RoPE width of a cache row.
        kv_latent_dim: Latent width, the output's last dimension.
        max_launch_tokens: Tokens per decode launch.
        LseO: `OptionalPointer` type of `lse_out` (inferred, default null).

    Args:
        output: `[seq_len, num_heads, kv_latent_dim]` row-major output.
        q: `[seq_len, num_heads, k_cache_dim]` row-major absorbed queries.
        k_cache: The latent KV cache.
        indices: `[seq_len, indices_stride]` physical rows, `-1` if unused.
        topk_lengths: Slots of each token's row to read.
        indices_stride: Selected slots per token.
        compact_indices: `[seq_len, indices_stride]` scratch.
        valid_lengths: `[seq_len]` scratch for the compacted counts.
        zero_row: `k_cache_dim` scratch that padded slots read.
        scale: The softmax scale.
        ctx: The device context.
        scalar_args_buf: Precomputed dispatch scalars.
        lse_out: Optional `[seq_len, num_heads]` float32 attention LSE in base
            2, or null. Chunk offsets keep the token rows in order.
        split_len_bound: With `lse_out`, an upper bound on the per-token key
            count that sizes split-K (0 keeps `indices_stride`).
    """
    var seq_len = Int(q.dim[0]())
    ctx.enqueue_function[
        _amd_sparse_mla_compact_indices[
            _AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS
        ]
    ](
        indices,
        topk_lengths,
        compact_indices,
        valid_lengths,
        Int32(indices_stride),
        zero_row.unsafe_bitcast[UInt8](),
        Int32(k_cache_dim * size_of[cache_t.dtype]()),
        execution_config=GridBlockLaunchConfig(
            grid_dim=(seq_len, 1, 1),
            block_dim=(_AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS, 1, 1),
        ),
    )
    comptime q_row_stride = num_heads * k_cache_dim
    comptime output_row_stride = num_heads * kv_latent_dim
    var sm_count = ctx.device().multiprocessor_count()
    for token0 in range(0, seq_len, max_launch_tokens):
        var tokens = min(max_launch_tokens, seq_len - token0)
        var q_rows = TileTensor(
            q.unsafe_ptr().unsafe_offset(token0 * q_row_stride),
            Layout(
                (tokens, Idx[1], Idx[num_heads], Idx[k_cache_dim]),
                (
                    Idx[q_row_stride],
                    Idx[q_row_stride],
                    Idx[k_cache_dim],
                    Idx[1],
                ),
            ),
        )
        var output_rows = TileTensor(
            output.unsafe_ptr().unsafe_offset(token0 * output_row_stride),
            Layout(
                (tokens, Idx[1], Idx[num_heads], Idx[kv_latent_dim]),
                (
                    Idx[output_row_stride],
                    Idx[output_row_stride],
                    Idx[kv_latent_dim],
                    Idx[1],
                ),
            ),
        )
        var lse_chunk = lse_out
        comptime if not LseO.is_null:
            # The plane is [token, head], so a chunk starts at its first token.
            lse_chunk = rebind[LseO](
                NonNullPointer[LseO.dtype, LseO.address_space](
                    as_optional_reg(lse_out)
                    .value()
                    .unsafe_offset(token0 * num_heads)
                )
            )
        var token_valid_lengths = valid_lengths.unsafe_offset(token0)
        var k_rows = SparseRowsMHAOperand[row_width=k_cache_dim](
            KVCacheMHAOperand(k_cache),
            k_cache.blocks_raw_ptr(),
            zero_row,
            compact_indices.unsafe_offset(token0 * indices_stride),
            token_valid_lengths,
            indices_stride,
        )
        flare_mla_decoding_rows[
            config=MHAConfig[dtype](num_heads, k_cache_dim)
        ](
            output_rows,
            q_rows,
            k_rows,
            indices_stride,
            PaddingMask(TileTensor(token_valid_lengths, row_major(tokens))),
            scale,
            ctx,
            scalar_args_buf,
            num_partitions=amd_sparse_mla_bf16_num_partitions(
                tokens,
                _amd_sparse_mla_split_len(
                    indices_stride, split_len_bound, not LseO.is_null
                ),
                num_heads,
                sm_count,
            ),
            lse_out=lse_chunk,
            split_len_bound=split_len_bound,
        )


def mla_decode_branch_fp8[
    dtype: DType,
    fp8_dtype: DType,
    fp8_scale_dtype: DType,
    collection_t: KVCollectionT & Deinitable,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
    mask_str: StaticString,
    sparse_mla: Bool = False,
    # Read-once shared-index MTP fold; threaded to flare_mla_decoding (fp8-KV
    # only; bf16 branch is parity plumbing, always False).
    fold_shared_index: Bool = False,
    # How the sparse index producer packs each row; see flare_mla_decoding.
    sparse_row: SparseRowLayout = SparseRowLayout(),
    # See flare_mla_decoding.
    skip_masked_tiles: Bool = False,
    # Off keeps Q in `dtype`, so the two stagings can be compared.
    fp8_q: Bool = True,
    # Whether `extra_k` is supplied; see `flare_mla_decoding`.
    has_extra_k: Bool = False,
    physical_indices: Bool = True,
    # Presence of `attn_sink_ptr` / `topk_lengths` + `extra_topk_lengths`
    # (inferred from those arguments).
    AttnSinkPtrType: OptionalPointer = NullPointer[DType.float32],
    TopkLengthsPtrType: OptionalPointer = NullPointer[DType.int32],
    # Set only by a caller that knows the sink is the inert -1e38 constant; the
    # AMD sparse arm never reads it, so a live sink must fail loudly.
    attn_sink_inert: Bool = False,
    # Decode context parallelism: the latent store keeps only the positions
    # rank `dcp_rank` owns. The defaults store every position.
    dcp_size: Int = 1,
    dcp_interleave: Int = 1,
    # Presence of `lse_out` (inferred from it).
    LseOutPtrType: OptionalPointer = NullPointer[DType.float32],
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
    # Gates the two-view split loop; the self-call passes False so the
    # loop does not re-instantiate itself.
    allow_split: Bool = True,
](
    output: TileTensor[mut=True, dtype, address_space=.generic, ...],
    q: TileTensor[dtype, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    w_uk: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_uk_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    w_uv: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_uv_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    indices_stride: Int = 0,
    topk_lengths: TopkLengthsPtrType = null_pointer[TopkLengthsPtrType](),
    attn_sink_ptr: AttnSinkPtrType = null_pointer[AttnSinkPtrType](),
    extra_k: Optional[collection_t.CacheType] = None,
    extra_d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    extra_indices_stride: Int = 0,
    extra_topk_lengths: TopkLengthsPtrType = unread_pointer[
        TopkLengthsPtrType
    ](),
    extra_scales_ptr: OptionalReg[MutPointer[Float32, MutAnyOrigin]] = None,
    # Capturable-graph scalar forwarded from the MoGG op input list.
    num_partitions_in: Optional[Int] = None,
    # Logical sparse indices for position-based causal masking; `None` keeps
    # the prior slot-count behavior. See mla_decode_utils.mojo.
    logical_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    # See flare_mla_decoding.
    selection_lag: Int = 0,
    dcp_rank: Int = 0,
    # Optional per-(token, head) LSE output of the attention (before W_UV,
    # which leaves it unchanged) and its split-K sizing bound; see
    # flare_mla_decoding.
    lse_out: LseOutPtrType = null_pointer[LseOutPtrType](),
    split_len_bound: Int = 0,
    # The validated split of the batch into a decode and a prefill view;
    # a split runs one self-call per view, None keeps the whole-batch route.
    mixed_split: Optional[MixedSplit] = None,
) raises:
    """
    This is a manually fused kernel that performs the following operations:
    - Apply RoPE to the query and the key cache (in-place).
    - Apply RMSNorm to the non-rope portion of the key cache (in-place).
    - Project q_nope to kv_latent_dim through a fp8 batched matmul:
        q_nope_proj = q_nope_t @ w_uk.
    - Concatenate q_nope_proj and q_rope:
        q_full = concat(q_nope_proj, q_rope, axis=2).
    - Perform MLA decode.
    - Project raw_output to v_head_dim through another fp8 batched matmul:
        output = raw_output_t @ w_uv.

    Parameters:
        dtype: Data type of the input and output tensors.
        fp8_dtype: Data type of the fp8 input and output tensors.
        fp8_scale_dtype: Data type of the fp8 scale input and output tensors.
        collection_t: Type of the KV collection.
        KVInputFnType: Type of the closure that loads the KV latent
            values (inferred).
        m_scale_granularity: Granularity of the scale for M dimension of the
            matrix multiplication.
        n_scale_granularity: Granularity of the scale for N dimension of the
            matrix multiplication.
        k_scale_granularity: Granularity of the scale for K dimension of the
            matrix multiplication.
        mask_str: Mask variant.
        sparse_mla: Whether to use sparse MLA.
        fold_shared_index: Whether to enable the default-off read-once
            shared-index fold on the sparse FP8 decode path, which packs the
            folded MTP query positions into one CTA and gathers their single
            shared top-k list once.
        sparse_row: How the sparse index producer packs each row, which
            bounds each row by its valid length (defaults to plain top-k).
        skip_masked_tiles: Whether each query token stops at the slots its
            causal key count covers, reading `topk_lengths` per token
            (defaults to `False`); see `flare_mla_decoding`.
        fp8_q: Whether to stage Q in the FP8 cache dtype where the sparse
            decode supports it, so the producers below quantize as they store.
            Off stages Q in `dtype` and routes to the sparse kernel that reads
            a wider Q.
        has_extra_k: Whether `extra_k` is supplied (defaults to False); see
            `flare_mla_decoding`.
        physical_indices: Whether `d_indices` holds paged physical rows rather
            than token positions (defaults to True); see `flare_mla_decoding`.
        AttnSinkPtrType: `OptionalPointer` type of `attn_sink_ptr`
            (inferred, defaults to `NullPointer`).
        TopkLengthsPtrType: `OptionalPointer` type of `topk_lengths` and
            `extra_topk_lengths` (inferred, defaults to `NullPointer`).
        attn_sink_inert: Whether the caller guarantees `attn_sink_ptr` holds
            the inert -1e38 constant. The AMD sparse arm never reads the sink
            and rejects one otherwise.
        dcp_size: Ranks of the decode context-parallel group sharing each
            request's KV positions (defaults to 1, which stores them all).
        dcp_interleave: Consecutive positions a rank owns before the next
            rank's turn (defaults to 1).
        LseOutPtrType: `OptionalPointer` type of `lse_out` (inferred,
            defaults to `NullPointer`).
        kernels: The vendor's MLA graph kernels; see `MLAGraphKernels`.
        allow_split: Whether a passed `mixed_split` may run as two
            self-calls (defaults to True); the per-view calls pass False.

    Args:
        output: Output tensor of shape [tot_seq_len, num_heads, v_head_dim].
        q: Combined query tensor containing both nope and rope parts. Shape:
            [tot_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim].
        input_row_offsets: Indicates where each request starts and ends in
            `q`. Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values for rotary position
            embeddings. Shape: [max_seq_len, qk_rope_head_dim].
        kv_norm_gamma: RMSNorm gamma weights for normalizing the KV cache.
            Shape: [kv_lora_rank].
        kv_collection: Paged KV Cache object.
        layer_idx: Layer index.
        scale: Scale for the attention calculation.
        epsilon: Small constant for numerical stability in RMSNorm.
        w_uk: Weight matrix for projecting the non-rope part of each query head to
            KV latent space. Shape: [num_heads, kv_latent_dim, qk_nope_head_dim].
        w_uk_scale: The scale for the w_uk weight matrix. Shape varies
            depending on the FP8 block-scaling granularity used for weight
            quantization.
        w_uv: Weight matrix for projecting the output of the attention back to
            each head's original space. Shape: [num_heads, v_head_dim, kv_latent_dim].
        w_uv_scale: The scale for the w_uv weight matrix. Shape varies
            depending on the FP8 block-scaling granularity used for weight
            quantization.
        scalar_args_buf: Packed MLA dispatch metadata buffer.
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim. It runs on the device, so it must copy what
            it captures.
        ctx: Device context.
        d_indices: Sparse decode packed indices (null when dense).
        indices_stride: Row stride in ``d_indices``.
        topk_lengths: Per-batch valid top-k counts.
        attn_sink_ptr: Optional per-batch attention sink weights.
        extra_k: Optional second key cache operand (see ``flare_mla_decoding``).
        extra_d_indices: Extra-stream sparse indices.
        extra_indices_stride: Stride for ``extra_d_indices``.
        extra_topk_lengths: Extra-stream per-batch lengths.
        extra_scales_ptr: Extra-stream scales.
        num_partitions_in: Capturable-graph num_partitions override.
        logical_indices: Logical sparse indices for position-based causal
            masking; `None` keeps the prior slot-count behavior.
        selection_lag: Positions between the token each sparse row was
            computed for and the token that reads it.
        dcp_rank: This rank's index in the decode context-parallel group;
            the fused latent store writes only the positions it owns.
        lse_out: Optional `[tot_seq_len, num_heads]` float32 output for the
            attention LSE, base 2 (SM100 sparse with `skip_masked_tiles`
            only); see `flare_mla_decoding`.
        split_len_bound: With `lse_out`, an upper bound on the per-token
            lengths that sizes split-K (0 keeps `indices_stride`).
        mixed_split: The validated split of the batch into a decode and a
            prefill view (defaults to None, one whole-batch route); the
            caller checks the record against the batch before passing one.
    """

    comptime kv_params = collection_t.kv_params
    comptime assert kv_params.is_mla, "kv_params.is_mla should be true"
    comptime assert kv_params.num_heads == 1, "kv_params.num_heads should be 1"

    comptime num_heads = q.static_shape[1]
    comptime q_head_dim = q.static_shape[2]
    comptime v_head_dim = output.static_shape[2]
    comptime k_cache_dim = kv_params.head_size

    comptime assert (
        w_uk.shape_known and w_uv.shape_known
    ), "w_uk and w_uv's shapes should be static"
    comptime kv_latent_dim = w_uk.static_shape[1]
    comptime qk_rope_head_dim = k_cache_dim - kv_latent_dim
    comptime qk_nope_head_dim = q_head_dim - qk_rope_head_dim
    comptime assert (
        qk_rope_head_dim == 0 or freqs_cis.static_shape[1] == qk_rope_head_dim
    ), "freqs_cis's width should be k_cache_dim - kv_latent_dim."
    comptime assert (
        w_uk.static_shape[2] == qk_nope_head_dim
    ), "w_uk.static_shape[2] should be equal to qk_nope_head_dim"
    comptime assert (
        w_uv.static_shape[1] == v_head_dim
    ), "w_uv.static_shape[1] should be equal to v_head_dim"

    var seq_len = Int(q.dim(0))

    if seq_len == 0:
        return

    # One self-call per view, so each view's kernel geometry and split-K
    # count follow its own max query length; refused splits stay whole.
    comptime if (
        allow_split
        and ctx.target.is_nvidia_gpu()
        and not has_extra_k
        and not fold_shared_index
    ):
        if case .some(split) = mixed_split:
            if (
                is_packed(q)
                and is_packed(output)
                and is_packed(input_row_offsets)
            ):
                var batch = Int(input_row_offsets.dim[0]()) - 1
                for i in range(2):
                    var view = split.tail if i == 1 else split.head
                    var row_offsets, rebased = _mla_split_row_offsets(
                        input_row_offsets, view, batch, ctx
                    )
                    var args, args_owned = _mla_split_dispatch_args(
                        scalar_args_buf, view, ctx
                    )
                    var view_collection = kv_collection.rows_view(
                        view.first_row,
                        view.rows,
                        UInt32(view.max_q_len),
                        UInt32(view.max_cache_len),
                    )
                    var first_token = view.first_token

                    @inline(.always)
                    def view_kv_input_fn[
                        width: Int
                    ](coords: Coord[Int, Int]) {
                        var kv_input_fn, var first_token
                    } -> SIMD[DType.bfloat16, width]:
                        return kv_input_fn[width=width](
                            Coord(coords[0] + first_token, coords[1])
                        )

                    mla_decode_branch_fp8[
                        dtype=dtype,
                        fp8_dtype=fp8_dtype,
                        fp8_scale_dtype=fp8_scale_dtype,
                        m_scale_granularity=m_scale_granularity,
                        n_scale_granularity=n_scale_granularity,
                        k_scale_granularity=k_scale_granularity,
                        mask_str=mask_str,
                        sparse_mla=sparse_mla,
                        fold_shared_index=fold_shared_index,
                        sparse_row=sparse_row,
                        skip_masked_tiles=skip_masked_tiles,
                        fp8_q=fp8_q,
                        has_extra_k=has_extra_k,
                        physical_indices=physical_indices,
                        AttnSinkPtrType=AttnSinkPtrType,
                        TopkLengthsPtrType=TopkLengthsPtrType,
                        attn_sink_inert=attn_sink_inert,
                        dcp_size=dcp_size,
                        dcp_interleave=dcp_interleave,
                        LseOutPtrType=LseOutPtrType,
                        kernels=kernels,
                        allow_split=False,
                    ](
                        _mla_split_token_rows(
                            output, view.first_token, view.tokens
                        ),
                        _mla_split_token_rows(q, view.first_token, view.tokens),
                        TileTensor(row_offsets, row_major(view.rows + 1)),
                        freqs_cis,
                        kv_norm_gamma,
                        view_collection,
                        layer_idx,
                        scale,
                        epsilon,
                        w_uk,
                        w_uk_scale,
                        w_uv,
                        w_uv_scale,
                        TileTensor(args, row_major((Idx[3],))),
                        view_kv_input_fn,
                        ctx,
                        _mla_split_indices(
                            d_indices, view.first_token * indices_stride
                        ),
                        indices_stride,
                        _mla_split_offset_pointer(
                            topk_lengths, view.first_token
                        ),
                        attn_sink_ptr,
                        extra_k,
                        extra_d_indices,
                        extra_indices_stride,
                        extra_topk_lengths,
                        extra_scales_ptr,
                        num_partitions_in,
                        logical_indices,
                        selection_lag,
                        dcp_rank,
                        _mla_split_offset_pointer(
                            lse_out, view.first_token * num_heads
                        ),
                        split_len_bound,
                        mixed_split=None,
                    )
                    _ = args_owned^
                    _ = rebased^
                return

    comptime if ctx.target.is_amd_gpu() and sparse_mla:
        # Gather top-k rows into scratch, reuse the dense decode kernel (top-k
        # selection gives causality). Guards reject unsupported features first.
        # The LSE is produced by both sub-arms: each token is its own S=1
        # decode row there, so `lse_out[row, head]` needs no re-keying. An
        # attention sink is refused below unless it is inert, and an inert one
        # adds nothing to the LSE.
        if d_indices is None:
            raise Error("AMD sparse MLA decode requires d_indices.")
        if extra_k is not None:
            raise Error(
                "AMD sparse MLA decode does not support a second (extra)"
                " KV stream."
            )
        if not AttnSinkPtrType.is_null and not attn_sink_inert:
            raise Error(
                "AMD sparse MLA decode does not consume attention sinks; a"
                " caller whose sink is inert must say so with"
                " `attn_sink_inert`."
            )
        if logical_indices is not None:
            raise Error(
                "AMD sparse MLA decode enforces causality via top-k"
                " selection, not logical position; logical_indices is not"
                " honored."
            )
        comptime assert not fold_shared_index, (
            "The read-once shared-index MTP fold is not implemented for"
            " AMD sparse MLA decode."
        )
        comptime assert physical_indices, (
            "AMD sparse MLA decode gathers paged physical rows; logical"
            " d_indices are not supported."
        )
        comptime assert not sparse_row.is_bounded(), (
            "AMD sparse MLA decode supports plain top-k rows only (no k-pool"
            " row layout)."
        )

        # This arm treats every `q` row as its own S=1 sequence (batch =
        # seq_len); a ragged S>1 batch (MTP/spec-decode) runs wrong geometry.
        var num_batches = Int(input_row_offsets.dim(0)) - 1
        if seq_len != num_batches:
            raise Error(
                String(
                    t"AMD sparse MLA decode only supports one query token per"
                    t" sequence (S=1 decode); got {seq_len} query tokens across"
                    t" {num_batches} sequences. Multi-token decode (MTP /"
                    t" speculative-decode verify, S>1) is not implemented on"
                    t" this path."
                )
            )

    # Stage Q in the FP8 cache dtype where the kernel consumes it natively:
    # SM100 sparse decode, and AMD dense decode/prefill (no fp8xbf16 MFMA).
    comptime native_fp8_sparse = (
        fp8_q
        and sparse_mla
        and dtype == .bfloat16
        and _mla_native_fp8_cache[collection_t.CacheType]()
        and _is_sm10x_gpu(ctx.default_device_info)
    )
    # The AMD arm needs FP8 Q whether it runs over the KV cache or a gathered
    # scratch of the same dtype, so this does not gate on `sparse_mla`.
    comptime stage_fp8_amd = (
        ctx.target.is_amd_gpu()
        and collection_t.CacheType.dtype == .float8_e4m3fn
        and not collection_t.CacheType.quantization_enabled
    )
    comptime mla_decode_input_dtype = (
        DType.float8_e4m3fn if native_fp8_sparse else (
            collection_t.CacheType.dtype if stage_fp8_amd else dtype
        )
    )

    # First, create a input buffer for the mla decode kernel
    var mla_decode_input_buf = ctx.enqueue_create_buffer[
        mla_decode_input_dtype
    ](seq_len * num_heads * k_cache_dim)
    var mla_decode_input = TileTensor(
        mla_decode_input_buf,
        row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]),
    )

    # =========================================================================#
    # Project the non-rope part of each query head to kv_latent_dim            #
    # =========================================================================#

    # The first qk_nope_head_dim columns of each Q head will be up-projected to
    # kv_latent_dim through a fp8 batched matmul.

    # We start by create a view of the input tensor `q` that only contains the
    # first qk_nope_head_dim columns of each Q head.
    var q_nope = q.reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_nope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )

    # Then create a view of the mla_decode_input tensor that only contains the
    # first kv_latent_dim columns of each Q head.
    var mla_decode_input_nope = mla_decode_input.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[kv_latent_dim]),
            (Idx[k_cache_dim], Idx[num_heads * k_cache_dim], Idx[1]),
        )
    )

    # Proceed with the fp8 batched matmul
    # This helper function uses the transposed view of the input tensor `q_nope`.
    quantize_and_bmm_fp8_helper[
        m_scale_granularity=m_scale_granularity,
        n_scale_granularity=n_scale_granularity,
        k_scale_granularity=k_scale_granularity,
    ](mla_decode_input_nope, q_nope, w_uk, w_uk_scale, ctx)

    # =========================================================================#
    # QK RoPE and K cache RMSNorm                                              #
    # =========================================================================#

    # Create a view of the `q` tensor that only contains the last
    # qk_rope_head_dim columns of each Q head. The reshape pins the static
    # strides, which `q`'s type may not carry.
    var q_rope = q[:, :, Idx[qk_nope_head_dim] :].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )

    # Create a view of the `mla_decode_input` tensor that only contains the last
    # qk_rope_head_dim columns of each Q head.
    var mla_decode_input_rope = mla_decode_input[
        :, :, Idx[kv_latent_dim] :
    ].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * k_cache_dim], Idx[k_cache_dim], Idx[1]),
        )
    )

    mla_fused_rope_rmsnorm_quantization[
        dcp_size=dcp_size, dcp_interleave=dcp_interleave
    ](
        mla_decode_input_rope,
        q_rope,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        kv_collection,
        layer_idx,
        epsilon,
        kv_input_fn,
        ctx,
        dcp_rank,
    )

    # =========================================================================#
    # MLA decode                                                               #
    # =========================================================================#

    var raw_output_buf = ctx.enqueue_create_buffer[dtype](
        seq_len * num_heads * kv_latent_dim
    )
    # initcheck does not track the SM100 decode's TMA stores, so the quantize
    # below reads `raw_output` as uninitialized. Under the initcheck lane's
    # `FA4_WS_POISON`, the NaN fill silences that false report, and a row the
    # decode fails to write reaches the output as NaN. See KERN-4148.
    comptime if get_defined_int["FA4_WS_POISON", 0]() != 0:
        ctx.enqueue_memset(raw_output_buf, nan[dtype]())
    var raw_output = TileTensor(
        raw_output_buf,
        row_major(seq_len, Idx[num_heads], Idx[kv_latent_dim]),
    )

    comptime if ctx.target.is_amd_gpu() and sparse_mla:
        # Guards for this arm (d_indices presence, extra_k,
        # attn_sink_ptr, logical_indices, fold_shared_index, S=1) already
        # ran above, before the up-projection/RoPE preamble.
        var batch_size = seq_len
        var k_cache = kv_collection.get_key_cache(Int(layer_idx))
        var sm_count = ctx.device().multiprocessor_count()
        # Rows this arm may split over: the index row stride, or the caller's
        # tighter bound when this launch writes the LSE.
        var sparse_split_len = _amd_sparse_mla_split_len(
            indices_stride, split_len_bound, not LseOutPtrType.is_null
        )

        # The graph omits `topk_lengths` when every token keeps the full top-k
        # stride. The kernels then cap at the stride and never read the
        # pointer, which saves a fill launch per layer.
        comptime has_topk_lengths = not TopkLengthsPtrType.is_null
        var decode_topk_lengths = MutPointer[
            Int32, MutAnyOrigin
        ].unsafe_dangling()
        comptime if has_topk_lengths:
            decode_topk_lengths = rebind[MutPointer[Int32, MutAnyOrigin]](
                as_optional_reg(topk_lengths).value()
            )

        # View decode input/output as rank-4 [batch,1,heads,depth]; decode has
        # q_seq_len==1 (batch==seq_len), so a size-1 axis, no data movement.
        var q_padded = mla_decode_input.reshape(
            Layout(
                (batch_size, Idx[1], Idx[num_heads], Idx[k_cache_dim]),
                (
                    Idx[num_heads * k_cache_dim],
                    Idx[num_heads * k_cache_dim],
                    Idx[k_cache_dim],
                    Idx[1],
                ),
            )
        )
        var raw_output_padded = raw_output.reshape(
            Layout(
                (batch_size, Idx[1], Idx[num_heads], Idx[kv_latent_dim]),
                (
                    Idx[num_heads * kv_latent_dim],
                    Idx[num_heads * kv_latent_dim],
                    Idx[kv_latent_dim],
                    Idx[1],
                ),
            )
        )

        # With a split-K partition count from the caller, read the selected
        # rows in place. A decode workgroup's time is a fixed chain (index
        # reads, row reads, softmax, store) more than row bandwidth, so
        # partitions of a few dozen rows run one sequence on many CUs at once.
        # The valid length is derived in-kernel, so the decode and its split-K
        # reduce are the only launches. Without a count the dispatcher would
        # split a 2048-row selection only 8 ways, where in place loses to
        # gather-then-decode (+3.6 us per layer on GLM-5.3, MI355X), so keep
        # the gather.
        if case .some(num_partitions) = num_partitions_in:
            # A caller's bound re-sizes the count it also passed
            # (`amd_sparse_mla_inplace_decode_num_partitions` over the stride):
            # the compacted selection is shorter than the stride.
            var inplace_partitions = num_partitions
            if sparse_split_len < indices_stride:
                inplace_partitions = (
                    amd_sparse_mla_inplace_decode_num_partitions(
                        batch_size, sparse_split_len, num_heads, sm_count
                    )
                )
            var k_rows = SparseRowsMHAOperand[
                row_width=k_cache_dim, predicated=True
            ](
                KVCacheMHAOperand(k_cache),
                k_cache.blocks_raw_ptr(),
                d_indices.value(),
                indices_stride,
                decode_topk_lengths,
                has_topk_lengths,
                selection_lag,
            )
            flare_mla_decoding_rows[
                config=MHAConfig[mla_decode_input_dtype](num_heads, k_cache_dim)
            ](
                raw_output_padded,
                q_padded,
                k_rows,
                indices_stride,
                SparseRowsDecodeMask(k_rows),
                scale,
                ctx,
                scalar_args_buf,
                num_partitions=inplace_partitions,
                lse_out=lse_out,
                split_len_bound=split_len_bound,
            )
        else:
            var scratch_buf = ctx.enqueue_create_buffer[mla_decode_input_dtype](
                batch_size * indices_stride * k_cache_dim
            )
            # 576 / 16 = 36 vector lanes per row x 7 rows = 252 threads
            # (4 wavefronts); grid.x shrinks 7x vs one block per row.
            comptime GATHER_ROWS_PER_BLOCK = 7
            var k_cache_blocks_base = k_cache.blocks_raw_ptr()
            # `topk_lengths` is the constant `index_topk`, so masking with it marks
            # every tile NO_MASK; the gather writes each row's real length.
            var valid_lengths_buf = ctx.enqueue_create_buffer[DType.uint32](
                batch_size
            )
            ctx.enqueue_function[
                _amd_sparse_mla_gather_kv_rows_and_lengths[
                    type_of(k_cache),
                    k_cache_dim,
                    GATHER_ROWS_PER_BLOCK,
                    has_topk_lengths=has_topk_lengths,
                ]
            ](
                k_cache,
                k_cache_blocks_base,
                d_indices.value(),
                decode_topk_lengths,
                scratch_buf.unsafe_ptr(),
                valid_lengths_buf.unsafe_ptr(),
                Int32(indices_stride),
                Int32(selection_lag),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=(
                        ceildiv(indices_stride, GATHER_ROWS_PER_BLOCK),
                        batch_size,
                        1,
                    ),
                    block_dim=(
                        k_cache_dim // _AMD_SPARSE_MLA_GATHER_VEC,
                        GATHER_ROWS_PER_BLOCK,
                        1,
                    ),
                ),
            )

            var k_scratch = TileTensor(
                scratch_buf,
                row_major(batch_size, indices_stride, Idx[1], Idx[k_cache_dim]),
            )
            var amd_lengths_tt = TileTensor(
                valid_lengths_buf.unsafe_ptr(), row_major(batch_size)
            )
            var padding_mask = PaddingMask(amd_lengths_tt)

            flare_mla_decoding[
                config=MHAConfig[mla_decode_input_dtype](
                    num_heads, k_cache_dim
                ),
                decoding_warp_split_k=False,
                kernels=AMDMLA,
            ](
                raw_output_padded,
                q_padded,
                k_scratch,
                padding_mask,
                scale,
                ctx,
                scalar_args_buf,
                num_partitions=amd_sparse_mla_decode_num_partitions(
                    batch_size, sparse_split_len, num_heads, sm_count
                ),
                lse_out=lse_out,
                split_len_bound=split_len_bound,
            )
            _ = valid_lengths_buf^
    else:
        generic_flare_mla_decode_kv_cache_ragged[
            mask_str=mask_str,
            sparse_mla=sparse_mla,
            fold_shared_index=fold_shared_index,
            sparse_row=sparse_row,
            skip_masked_tiles=skip_masked_tiles,
            has_extra_k=has_extra_k,
            physical_indices=physical_indices,
            kernels=kernels.Kernels,
        ](
            mla_decode_input,
            input_row_offsets,
            kv_collection,
            layer_idx,
            scale,
            raw_output,
            scalar_args_buf,
            ctx,
            d_indices=d_indices,
            indices_stride=indices_stride,
            topk_lengths=topk_lengths,
            attn_sink_ptr=attn_sink_ptr,
            extra_k=extra_k,
            extra_d_indices=extra_d_indices,
            extra_indices_stride=extra_indices_stride,
            extra_topk_lengths=extra_topk_lengths,
            extra_scales_ptr=extra_scales_ptr,
            num_partitions_in=num_partitions_in,
            logical_indices=logical_indices,
            selection_lag=selection_lag,
            lse_out=lse_out,
            split_len_bound=split_len_bound,
        )

    # Create a view of the output tensor with logical shape
    # [num_heads, seq_len, v_head_dim], and map directly to
    # [seq_len, num_heads, v_head_dim] physical memory.
    var output_t = output.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[v_head_dim]),
            (Idx[v_head_dim], Idx[num_heads * v_head_dim], Idx[1]),
        )
    )

    # Another batched matmul to project the raw output to the original space
    # This helper function uses the transposed view of the input tensor `raw_output`.
    quantize_and_bmm_fp8_helper[
        dtype=dtype,
        fp8_dtype=fp8_dtype,
        fp8_scale_dtype=fp8_scale_dtype,
        m_scale_granularity=m_scale_granularity,
        n_scale_granularity=n_scale_granularity,
        k_scale_granularity=k_scale_granularity,
    ](output_t, raw_output, w_uv, w_uv_scale, ctx)


@inline(.always)
def mla_prefill_branch_sparse_fp8[
    dtype: DType,
    fp8_dtype: DType,
    fp8_scale_dtype: DType,
    collection_t: KVCollectionT,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
    indices_stride: Int,
    # See `mla_decode_branch_fp8`; this path does not read the sink either.
    attn_sink_inert: Bool = False,
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
](
    output: TileTensor[mut=True, dtype, address_space=.generic, ...],
    q: TileTensor[dtype, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    w_uk: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_uk_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    w_uv: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_uv_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    d_indices: MutPointer[Int32, MutAnyOrigin],
    topk_lengths: MutPointer[Int32, MutAnyOrigin],
    attn_sink_ptr: OptionalReg[MutPointer[Float32, MutAnyOrigin]],
) raises:
    """Sparse MLA prefill branch (DSv3.2/GLM absorbed shape, FP8 weights).

    Reuses `mla_decode_branch_fp8`'s absorbed-Q construction (q_nope up-proj via
    `w_uk` + RoPE/RMSNorm) and the identical `w_uv` output up-projection. On
    SM100 the attention call swaps to `mla_sm100_prefill_sparse[_fp8]` over the
    paged latent cache; the caller (`.fp8.sparse` op) has already remapped
    `d_indices` from logical to physical rows, so they are passed straight
    through. On AMD (no native gather4/TMA sparse prefill kernel), it instead
    runs the dense AMD decode kernel over each query token's selected rows,
    read in place through `SparseRowsMHAOperand`. `d_indices`/`topk_lengths`
    are already `[total_q, indices_stride]`/`[total_q]` (per query token, not
    per sequence), so every row of `q` runs as its own single-token decode
    batch, with no prefill-specific kernel.
    """
    comptime kv_params = collection_t.kv_params
    comptime assert kv_params.is_mla, "kv_params.is_mla should be true"
    comptime assert kv_params.num_heads == 1, "kv_params.num_heads should be 1"

    comptime num_heads = q.static_shape[1]
    comptime q_head_dim = q.static_shape[2]
    comptime v_head_dim = output.static_shape[2]
    comptime k_cache_dim = kv_params.head_size

    comptime assert (
        w_uk.shape_known and w_uv.shape_known
    ), "w_uk and w_uv's shapes should be static"
    comptime kv_latent_dim = w_uk.static_shape[1]
    comptime qk_rope_head_dim = k_cache_dim - kv_latent_dim
    comptime qk_nope_head_dim = q_head_dim - qk_rope_head_dim
    comptime assert (
        qk_rope_head_dim == 0 or freqs_cis.static_shape[1] == qk_rope_head_dim
    ), "freqs_cis's width should be k_cache_dim - kv_latent_dim."
    comptime assert (
        w_uk.static_shape[2] == qk_nope_head_dim
    ), "w_uk.static_shape[2] should be equal to qk_nope_head_dim"
    comptime assert (
        w_uv.static_shape[1] == v_head_dim
    ), "w_uv.static_shape[1] should be equal to v_head_dim"

    var seq_len = Int(q.dim(0))
    if seq_len == 0:
        return

    comptime if ctx.target.is_amd_gpu():
        # Runs before the preamble, so an unsupported combo fails before launch.
        if attn_sink_ptr is not None and not attn_sink_inert:
            raise Error(
                "AMD sparse MLA prefill does not consume attention sinks; a"
                " caller whose sink is inert must say so with"
                " `attn_sink_inert`."
            )

    # Same mixed-precision MMA restriction as the decode arm: stage the absorbed
    # Q in the cache dtype so the cache rows and Q agree.
    comptime stage_fp8_amd = (
        ctx.target.is_amd_gpu()
        and collection_t.CacheType.dtype == .float8_e4m3fn
        and not collection_t.CacheType.quantization_enabled
    )
    comptime mla_decode_input_dtype = (
        collection_t.CacheType.dtype if stage_fp8_amd else dtype
    )

    var mla_decode_input_buf = ctx.enqueue_create_buffer[
        mla_decode_input_dtype
    ](seq_len * num_heads * k_cache_dim)
    var mla_decode_input = TileTensor(
        mla_decode_input_buf,
        row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]),
    )

    var q_nope = q.reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_nope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )
    var mla_decode_input_nope = mla_decode_input.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[kv_latent_dim]),
            (Idx[k_cache_dim], Idx[num_heads * k_cache_dim], Idx[1]),
        )
    )
    quantize_and_bmm_fp8_helper[
        m_scale_granularity=m_scale_granularity,
        n_scale_granularity=n_scale_granularity,
        k_scale_granularity=k_scale_granularity,
    ](mla_decode_input_nope, q_nope, w_uk, w_uk_scale, ctx)

    var q_rope = q[:, :, Idx[qk_nope_head_dim] :].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )
    var mla_decode_input_rope = mla_decode_input[
        :, :, Idx[kv_latent_dim] :
    ].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * k_cache_dim], Idx[k_cache_dim], Idx[1]),
        )
    )
    mla_fused_rope_rmsnorm_quantization(
        mla_decode_input_rope,
        q_rope,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        kv_collection,
        layer_idx,
        epsilon,
        kv_input_fn,
        ctx,
    )

    var raw_output_buf = ctx.enqueue_create_buffer[dtype](
        seq_len * num_heads * kv_latent_dim
    )
    var raw_output = TileTensor(
        raw_output_buf,
        row_major(seq_len, Idx[num_heads], Idx[kv_latent_dim]),
    )

    var attn_sink_opt = Optional[ImmPointer[Float32, ImmAnyOrigin]](None)
    if case .some(attn_sink_ptr) = attn_sink_ptr:
        attn_sink_opt = ImmPointer[Float32, ImmAnyOrigin](attn_sink_ptr)

    var k_cache = kv_collection.get_key_cache(Int(layer_idx))

    comptime if ctx.target.is_amd_gpu():
        # Run the dense decode kernel over each query token's top-k rows, read
        # in place; index buffers are per-token, so each `q` row is S=1.
        var batch_size = seq_len
        # View decode input/output as rank-4 [batch,1,heads,depth]; one slot
        # per gathered row (q_seq_len==1), so a size-1 axis, no data movement.
        var q_padded = mla_decode_input.reshape(
            Layout(
                (batch_size, Idx[1], Idx[num_heads], Idx[k_cache_dim]),
                (
                    Idx[num_heads * k_cache_dim],
                    Idx[num_heads * k_cache_dim],
                    Idx[k_cache_dim],
                    Idx[1],
                ),
            )
        )
        var raw_output_padded = raw_output.reshape(
            Layout(
                (batch_size, Idx[1], Idx[num_heads], Idx[kv_latent_dim]),
                (
                    Idx[num_heads * kv_latent_dim],
                    Idx[num_heads * kv_latent_dim],
                    Idx[kv_latent_dim],
                    Idx[1],
                ),
            )
        )
        # `topk_lengths` is the constant `index_topk`, so derive each gathered
        # row's real length from its `-1` suffix; confined to this AMD arm.
        var valid_lengths_buf = ctx.enqueue_create_buffer[DType.uint32](
            batch_size
        )
        # Slots past a token's valid length read this row; the launch below
        # clears it.
        var zero_row_buf = ctx.enqueue_create_buffer[type_of(k_cache).dtype](
            k_cache_dim
        )
        ctx.enqueue_function[
            _amd_sparse_mla_row_valid_lengths[
                _AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS
            ]
        ](
            d_indices,
            topk_lengths,
            valid_lengths_buf.unsafe_ptr(),
            Int32(indices_stride),
            zero_row_buf.unsafe_ptr().unsafe_bitcast[UInt8](),
            Int32(k_cache_dim * size_of[type_of(k_cache).dtype]()),
            execution_config=GridBlockLaunchConfig(
                grid_dim=(batch_size, 1, 1),
                block_dim=(_AMD_SPARSE_MLA_ROW_VALID_LENGTHS_THREADS, 1, 1),
            ),
        )
        var amd_lengths_tt = TileTensor(
            valid_lengths_buf.unsafe_ptr(), row_major(batch_size)
        )
        var padding_mask = PaddingMask(amd_lengths_tt)

        # Read the selected rows in place instead of gathering a copy.
        var k_rows = SparseRowsMHAOperand[row_width=k_cache_dim](
            KVCacheMHAOperand(k_cache),
            k_cache.blocks_raw_ptr(),
            zero_row_buf.unsafe_ptr(),
            d_indices,
            valid_lengths_buf.unsafe_ptr(),
            indices_stride,
        )
        flare_mla_decoding_rows[
            config=MHAConfig[mla_decode_input_dtype](num_heads, k_cache_dim)
        ](
            raw_output_padded,
            q_padded,
            k_rows,
            indices_stride,
            padding_mask,
            scale,
            ctx,
            scalar_args_buf,
        )
        _ = valid_lengths_buf^
        _ = zero_row_buf^
    else:
        # SM100 runs the native-FP8 sparse prefill kernel when heads fit its
        # tiles (128, or a multiple of 8 in (0,64]); Q is cast to FP8.
        comptime native_fp8_sparse = (
            dtype == .bfloat16
            and _mla_native_fp8_cache[collection_t.CacheType]()
            and _is_sm10x_gpu(ctx.default_device_info)
            and sm100_sparse_mla_heads_ok[num_heads]()
        )
        comptime assert native_fp8_sparse or (
            collection_t.CacheType.dtype != .uint8
        ), "an NVFP4 latent cache needs the SM100 FP8-Q sparse prefill"
        comptime if native_fp8_sparse:
            var q_fp8_buf = ctx.enqueue_create_buffer[.float8_e4m3fn](
                seq_len * num_heads * k_cache_dim
            )
            var q_fp8 = TileTensor(
                q_fp8_buf,
                row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]),
            )
            var mla_decode_input_bf16 = mla_decode_input.bitcast[
                DType.bfloat16
            ]().reshape(row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]))
            convert_bf16_to_fp8_e4m3fn(mla_decode_input_bf16, q_fp8, ctx)
            kernels.sparse_prefill[
                num_heads=num_heads,
                k_cache_dim=k_cache_dim,
                kv_latent_dim=kv_latent_dim,
                indices_stride=indices_stride,
            ](
                raw_output,
                q_fp8,
                kv_collection,
                layer_idx,
                input_row_offsets,
                d_indices,
                topk_lengths,
                NullPointer[DType.float32](),
                attn_sink_opt,
                scale,
                ctx,
            )
        else:
            kernels.sparse_prefill[
                num_heads=num_heads,
                k_cache_dim=k_cache_dim,
                kv_latent_dim=kv_latent_dim,
                indices_stride=indices_stride,
            ](
                raw_output,
                mla_decode_input,
                kv_collection,
                layer_idx,
                input_row_offsets,
                d_indices,
                topk_lengths,
                NullPointer[DType.float32](),
                attn_sink_opt,
                scale,
                ctx,
            )

    var output_t = output.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[v_head_dim]),
            (Idx[v_head_dim], Idx[num_heads * v_head_dim], Idx[1]),
        )
    )
    quantize_and_bmm_fp8_helper[
        dtype=dtype,
        fp8_dtype=fp8_dtype,
        fp8_scale_dtype=fp8_scale_dtype,
        m_scale_granularity=m_scale_granularity,
        n_scale_granularity=n_scale_granularity,
        k_scale_granularity=k_scale_granularity,
    ](output_t, raw_output, w_uv, w_uv_scale, ctx)


# ===-----------------------------------------------------------------------===#
# MLA prefill-decode graph (FP8)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _sparse_prefill_rows[
    physical_indices: Bool
](
    d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]],
    prefill_d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]],
) raises -> MutPointer[Int32, MutAnyOrigin]:
    """Returns the paged physical rows the sparse prefill branch gathers."""
    if case .some(prefill_d_indices) = prefill_d_indices:
        return prefill_d_indices
    comptime if not physical_indices:
        raise Error(
            "sparse prefill needs prefill_d_indices when d_indices holds token"
            " positions"
        )
    return d_indices.value()


def mla_graph_takes_decode_branch[
    cache_dtype: DType,
    num_heads: Int,
    sparse_mla: Bool = False,
    mask_places_query_span: Bool = False,
](max_seq_len: Int) -> Bool:
    """Returns whether `mla_prefill_decode_graph_*` takes its decode branch.

    Parameters:
        cache_dtype: Element type of the latent KV cache.
        num_heads: Number of query attention heads.
        sparse_mla: Whether top-k sparse attention is in use; on AMD it
            routes S>1 to prefill.
        mask_places_query_span: Whether the batch's mask places the query span
            from the comptime query width (see `mla_mask_places_query_span`),
            which excludes the padded short-chunk fold (defaults to `False`).

    Args:
        max_seq_len: Maximum query length in the batch.

    Returns:
        True when `max_seq_len` fits the decode branch's query fold.
    """
    return (
        max_seq_len
        <= mla_decode_max_seq_len[
            cache_dtype, num_heads, sparse_mla, mask_places_query_span
        ]()
    )


def mla_sparse_check_topk_lengths[
    cache_dtype: DType, num_heads: Int
](available: Int, batch_size: Int, num_tokens: Int, max_seq_len: Int) raises:
    """Raises unless a sparse prefill-decode graph op's `topk_lengths` covers
    the branch the batch takes.

    The decode branch reads one length per sequence; a prefill-shaped branch,
    including prefill on the decode kernel, reads one per query token.

    Parameters:
        cache_dtype: Element type of the latent KV cache.
        num_heads: Number of query attention heads.

    Args:
        available: Entries in the `topk_lengths` buffer.
        batch_size: Sequences in the batch.
        num_tokens: Query tokens in the batch.
        max_seq_len: Maximum query length in the batch.
    """
    var required = batch_size
    if not mla_graph_takes_decode_branch[
        cache_dtype, num_heads, sparse_mla=True
    ](max_seq_len):
        required = num_tokens
    if available < required:
        raise Error("topk_lengths does not cover its batch/token domain")


@inline(.always)
def mla_sparse_prefill_on_decode_kernel[
    q_dtype: DType,
    cache_dtype: DType,
    num_heads: Int,
    fp8_q: Bool = True,
    fold_shared_index: Bool = False,
    has_extra_k: Bool = False,
    cache_is_nvfp4: Bool = False,
]() -> Bool:
    """Returns whether sparse prefill of this shape runs the decode kernel.

    FP8 and packed NVFP4 caches do at 8 to 64 heads (a multiple of 8) and at
    128, unless the prefill folds a shared index or appends extra keys. A
    packed NVFP4 cache whose context fits `nvfp4_prefill_converts_once`
    converts once and runs the FP8 copy; otherwise the kernel gathers the
    packed value and scale rows directly. Graph dispatch and sparse-index remap
    preparation share this predicate. Bit-exact FP8/NVFP4 comparisons require
    matching key tiles, CTA grouping, and split configuration.

    Parameters:
        q_dtype: Element type of the query tensor.
        cache_dtype: Element type of the latent KV cache.
        num_heads: Number of query attention heads.
        fp8_q: Whether the decode branch stages Q in the FP8 cache dtype
            (defaults to `True`); see `mla_decode_branch_fp8`.
        fold_shared_index: Whether the decode branch folds a shared top-k
            row, which prefill cannot take (defaults to `False`).
        has_extra_k: Whether an extra-KV segment is supplied, which the
            masked-tile skip does not handle (defaults to `False`).
        cache_is_nvfp4: Whether `cache_dtype` is a packed NVFP4 cache
            (`uint8` with E4M3 scales), which the dtype alone cannot say
            (defaults to `False`). Callers that hold the cache type pass
            `_mla_nvfp4_cache`; the remap helper, which only needs the
            answer for logical indices that NVFP4 ops never supply, keeps
            the default.

    Returns:
        True when the sparse decode kernel serves this shape's prefill.
    """
    comptime heads_ok = sm100_sparse_mla_heads_ok[num_heads]()
    return (
        fp8_q
        and not fold_shared_index
        and not has_extra_k
        and q_dtype == .bfloat16
        and (
            cache_dtype == .float8_e4m3fn
            or (cache_is_nvfp4 and cache_dtype == .uint8)
        )
        and comptime (_is_sm10x_gpu(DeviceContext[].default_device_info))
        and heads_ok
    )


def mla_prefill_decode_graph_fp8[
    dtype: DType,
    fp8_dtype: DType,
    fp8_scale_dtype: DType,
    collection_t: KVCollectionT & Deinitable,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
    mask_str: StaticString,
    sparse_mla: Bool = False,
    sparse_indices_stride: Int = 0,
    # Read-once shared-index MTP fold; threaded to flare_mla_decoding (fp8-KV
    # only; bf16 branch is parity plumbing, always False).
    fold_shared_index: Bool = False,
    # Stage Q in the FP8 cache dtype where the sparse decode supports it; see
    # `mla_decode_branch_fp8`.
    fp8_q: Bool = True,
    # Whether `extra_k` is supplied; see `flare_mla_decoding`.
    has_extra_k: Bool = False,
    physical_indices: Bool = True,
    # How the sparse index producer packs each row; see flare_mla_decoding.
    sparse_row: SparseRowLayout = SparseRowLayout(),
    # Presence of `attn_sink_ptr` / `topk_lengths` + `extra_topk_lengths`
    # (inferred from those arguments).
    AttnSinkPtrType: OptionalPointer = NullPointer[DType.float32],
    TopkLengthsPtrType: OptionalPointer = NullPointer[DType.int32],
    # Forwarded to both branches; see `mla_decode_branch_fp8`.
    attn_sink_inert: Bool = False,
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
    allow_split: Bool = True,
](
    output: TileTensor[mut=True, dtype, address_space=.generic, ...],
    q: TileTensor[dtype, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    buffer_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    cache_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    buffer_length: Int,
    max_seq_len: Int,
    w_k: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_k_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    w_uk: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_uk_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    w_uv: TileTensor[fp8_dtype, address_space=.generic, ...],
    w_uv_scale: TileTensor[fp8_scale_dtype, address_space=.generic, ...],
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    indices_stride: Int = 0,
    topk_lengths: TopkLengthsPtrType = null_pointer[TopkLengthsPtrType](),
    attn_sink_ptr: AttnSinkPtrType = null_pointer[AttnSinkPtrType](),
    extra_k: Optional[collection_t.CacheType] = None,
    extra_d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    extra_indices_stride: Int = 0,
    extra_topk_lengths: TopkLengthsPtrType = unread_pointer[
        TopkLengthsPtrType
    ](),
    extra_scales_ptr: OptionalReg[MutPointer[Float32, MutAnyOrigin]] = None,
    # Capturable-graph scalar forwarded from the MoGG op input list.
    num_partitions_in: Optional[Int] = None,
    prefill_d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    selection_lag: Int = 0,
    mixed_split: Optional[MixedSplit] = None,
    decode_num_partitions: Optional[Int] = None,
) raises:
    """
    This is a manually fused kernel that performs the following operations:
    - Perform MLA prefill or decode based on the maximum sequence length.

    Parameters:
        dtype: Data type of the input and output tensors (inferred).
        fp8_dtype: Data type of the fp8 input and output tensors (inferred).
        fp8_scale_dtype: Data type of the fp8 scale input and output tensors
            (inferred).
        collection_t: Type of the KV collection (inferred).
        KVInputFnType: Type of the closure that loads the KV latent
            values (inferred).
        m_scale_granularity: Granularity of the scale for M dimension of the
            matrix multiplication.
        n_scale_granularity: Granularity of the scale for N dimension of the
            matrix multiplication.
        k_scale_granularity: Granularity of the scale for K dimension of the
            matrix multiplication.
        mask_str: Mask variant.
        sparse_mla: Whether to use sparse MLA (defaults to False).
        sparse_indices_stride: Row stride of the sparse decode index buffer
            (defaults to 0).
        fold_shared_index: Whether to use the read-once shared-index MTP
            fold threaded to `flare_mla_decoding` (defaults to False).
        fp8_q: Whether to stage Q in the FP8 cache dtype on the sparse decode
            path (defaults to True); see `mla_decode_branch_fp8`.
        has_extra_k: Whether `extra_k` is supplied (defaults to False); see
            `flare_mla_decoding`.
        physical_indices: Whether `d_indices` holds paged physical rows rather
            than token positions for the decode branch (defaults to True); see
            `flare_mla_decoding` and `prefill_d_indices`.
        sparse_row: How the sparse index producer packs each row, which
            bounds each decode row by its valid length (defaults to plain
            top-k).
        AttnSinkPtrType: `OptionalPointer` type of `attn_sink_ptr`
            (inferred, defaults to `NullPointer`).
        TopkLengthsPtrType: `OptionalPointer` type of `topk_lengths` and
            `extra_topk_lengths` (inferred, defaults to `NullPointer`).
        attn_sink_inert: Whether the caller guarantees an inert attention
            sink; see `mla_decode_branch_fp8`.
        kernels: The vendor's MLA graph kernels; see `MLAGraphKernels`.
        allow_split: Whether a passed `mixed_split` may run as two
            self-calls (defaults to True); the per-view calls pass False.

    Args:
        output: Output tensor of shape [tot_seq_len, num_heads, v_head_dim].
        q: Combined query tensor containing both nope and rope parts. Shape:
            [tot_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim].
        input_row_offsets: Indicates where each request starts and ends in
            `q`. Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values for rotary position
            embeddings. Shape: [max_seq_len, qk_rope_head_dim].
        kv_norm_gamma: RMSNorm gamma weights for normalizing the KV cache.
            Shape: [kv_lora_rank].
        kv_collection: Paged KV Cache object.
        layer_idx: Layer index.
        scale: Scale for the attention calculation.
        epsilon: Small constant for numerical stability in RMSNorm.
        buffer_row_offsets: Indicates where each request's KV latent values
            should be stored in the contiguous K buffer. This is a 1D tensor
            of shape [num_batches + 1].
        cache_offsets: Indicates the starting token position in the KV cache
            from which to copy KV latent values for each request. This is a 1D
            tensor of shape [num_batches + 1].
        buffer_length: The total number of tokens in the KV cache. Scalar.
        max_seq_len: Maximum sequence length in the batch, used to select
            prefill versus decode.
        w_k: Weight matrix for up-projecting the latent cache to full K. Shape:
            [num_heads * qk_nope_head_dim, kv_latent_dim].
        w_k_scale: Scale tensor for `w_k`.
        w_uk: Weight matrix for projecting the non-rope part of each query head
            to KV latent space. Shape: [num_heads, kv_latent_dim,
            qk_nope_head_dim].
        w_uk_scale: The scale for the `w_uk` weight matrix. Shape varies
            depending on the FP8 block-scaling granularity used for weight
            quantization.
        w_uv: Weight tensor for projecting latent values to V. Shape:
            [num_heads, v_head_dim, kv_latent_dim].
        w_uv_scale: Scale tensor for `w_uv`.
        scalar_args_buf: Packed MLA dispatch metadata buffer.
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim. It runs on the device, so it must copy what
            it captures.
        ctx: Device context.
        d_indices: Sparse decode packed indices (null when dense, defaults to
            None).
        indices_stride: Row stride in `d_indices` (defaults to 0).
        topk_lengths: Per-batch valid top-k counts (defaults to None).
        attn_sink_ptr: Optional per-batch attention sink weights (defaults to
            None).
        extra_k: Optional second key cache operand (see
            `flare_mla_decoding`, defaults to None).
        extra_d_indices: Extra-stream sparse indices (defaults to None).
        extra_indices_stride: Stride for `extra_d_indices` (defaults to 0).
        extra_topk_lengths: Extra-stream per-batch lengths (defaults to None).
        extra_scales_ptr: Extra-stream scales (defaults to None).
        num_partitions_in: Capturable-graph num_partitions override (defaults
            to None).
        prefill_d_indices: Paged physical rows the sparse prefill branch
            gathers in place of `d_indices` (defaults to None, meaning
            `d_indices`). Required without `physical_indices`, since only
            the decode kernels decode token positions.
        selection_lag: Positions between the token each sparse row was
            computed for and the token that reads it; read by the decode
            branch only.
        mixed_split: The validated split of the batch into a decode and a
            prefill view (defaults to None, one whole-batch route); the
            caller checks the record against the batch before passing one.
        decode_num_partitions: The decode view's split-K count, overriding
            the heuristic for that view only (defaults to None).
    """

    var seq_len = q.dim(0)

    if seq_len == 0:
        return

    # Two self-calls, one per view, so each view's route gate sees its own
    # max query length; refused splits fall through to the whole-batch route.
    comptime if (
        allow_split
        and ctx.target.is_nvidia_gpu()
        and not has_extra_k
        and not fold_shared_index
    ):
        if case .some(split) = mixed_split:
            if (
                is_packed(q)
                and is_packed(output)
                and is_packed(input_row_offsets)
            ):
                for i in range(2):
                    var view = split.tail if i == 1 else split.head
                    var args = _mla_split_view[
                        num_heads=q.static_shape[1], sparse_mla=sparse_mla
                    ](
                        view,
                        kv_collection,
                        layer_idx,
                        input_row_offsets,
                        scalar_args_buf,
                        buffer_row_offsets,
                        cache_offsets,
                        buffer_length,
                        num_partitions_in,
                        decode_num_partitions,
                        d_indices,
                        prefill_d_indices,
                        indices_stride,
                        topk_lengths,
                        ctx,
                    )
                    var view_row_offsets = TileTensor(
                        args.row_offsets, row_major(view.rows + 1)
                    )
                    var view_scalar_args = TileTensor(
                        args.scalar_args, row_major((Idx[3],))
                    )
                    var view_buffer_row_offsets = TileTensor(
                        args.plan_row_offsets, row_major(args.plan_rows)
                    )
                    var view_cache_offsets = TileTensor(
                        args.plan_cache_offsets, row_major(args.plan_rows)
                    )

                    var first_token = view.first_token

                    @inline(.always)
                    def view_kv_input_fn[
                        width: Int
                    ](coords: Coord[Int, Int]) {
                        var kv_input_fn, var first_token
                    } -> SIMD[DType.bfloat16, width]:
                        return kv_input_fn[width=width](
                            Coord(coords[0] + first_token, coords[1])
                        )

                    mla_prefill_decode_graph_fp8[
                        dtype=dtype,
                        fp8_dtype=fp8_dtype,
                        fp8_scale_dtype=fp8_scale_dtype,
                        m_scale_granularity=m_scale_granularity,
                        n_scale_granularity=n_scale_granularity,
                        k_scale_granularity=k_scale_granularity,
                        mask_str=mask_str,
                        sparse_mla=sparse_mla,
                        sparse_indices_stride=sparse_indices_stride,
                        fold_shared_index=fold_shared_index,
                        fp8_q=fp8_q,
                        has_extra_k=has_extra_k,
                        physical_indices=physical_indices,
                        sparse_row=sparse_row,
                        AttnSinkPtrType=AttnSinkPtrType,
                        TopkLengthsPtrType=TopkLengthsPtrType,
                        attn_sink_inert=attn_sink_inert,
                        kernels=kernels,
                        allow_split=False,
                    ](
                        _mla_split_token_rows(
                            output, view.first_token, view.tokens
                        ),
                        _mla_split_token_rows(q, view.first_token, view.tokens),
                        view_row_offsets,
                        freqs_cis,
                        kv_norm_gamma,
                        args.collection,
                        layer_idx,
                        scale,
                        epsilon,
                        view_buffer_row_offsets,
                        view_cache_offsets,
                        buffer_length,
                        view.max_q_len,
                        w_k,
                        w_k_scale,
                        w_uk,
                        w_uk_scale,
                        w_uv,
                        w_uv_scale,
                        view_scalar_args,
                        view_kv_input_fn,
                        ctx,
                        args.d_indices,
                        indices_stride,
                        args.topk_lengths,
                        attn_sink_ptr,
                        num_partitions_in=args.num_partitions,
                        prefill_d_indices=args.prefill_d_indices,
                        selection_lag=selection_lag,
                    )
                    _ = args^
                return

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def decode_branch[skip_masked_tiles: Bool]() raises {imm}:
        mla_decode_branch_fp8[
            m_scale_granularity=m_scale_granularity,
            n_scale_granularity=n_scale_granularity,
            k_scale_granularity=k_scale_granularity,
            mask_str=mask_str,
            sparse_mla=sparse_mla,
            fold_shared_index=fold_shared_index,
            fp8_q=fp8_q,
            has_extra_k=has_extra_k,
            physical_indices=physical_indices,
            sparse_row=sparse_row,
            skip_masked_tiles=skip_masked_tiles,
            attn_sink_inert=attn_sink_inert,
            kernels=kernels,
        ](
            output,
            q,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            w_uk,
            w_uk_scale,
            w_uv,
            w_uv_scale,
            scalar_args_buf,
            kv_input_fn,
            ctx,
            d_indices,
            indices_stride,
            topk_lengths,
            attn_sink_ptr,
            extra_k,
            extra_d_indices,
            extra_indices_stride,
            extra_topk_lengths,
            extra_scales_ptr,
            num_partitions_in,
            selection_lag=selection_lag,
        )

    comptime num_heads = q.static_shape[1]
    comptime prefill_on_decode = (
        sparse_mla
        and mla_sparse_prefill_on_decode_kernel[
            dtype,
            collection_t.CacheType.dtype,
            num_heads,
            fp8_q=fp8_q,
            fold_shared_index=fold_shared_index,
            has_extra_k=has_extra_k,
            cache_is_nvfp4=_mla_nvfp4_cache[collection_t.CacheType](),
        ]()
    )

    # When running verification with MTP we want to use the decode branch.
    # AMD sparse is the exception: its decode arm is S=1-only, so `sparse_mla`
    # sends S>1 to the sparse prefill arm instead.
    if mla_graph_takes_decode_branch[
        collection_t.CacheType.dtype,
        num_heads,
        sparse_mla,
        mla_mask_places_query_span[mask_str](),
    ](max_seq_len):
        decode_branch[skip_masked_tiles=False]()
        return

    comptime if prefill_on_decode:
        decode_branch[skip_masked_tiles=True]()
    elif sparse_mla:
        # Sparse MLA prefill is implemented for SM100 and (via the
        # in-place decode composition, see
        # `mla_prefill_branch_sparse_fp8`'s AMD arm) AMD; any other
        # architecture reaching this branch would instantiate SM100-only
        # tcgen05 kernels and fail with an unhelpful message. Fail fast
        # and name the real reason.
        comptime assert (
            _is_sm10x_gpu(ctx.default_device_info) or ctx.target.is_amd_gpu()
        ), (
            "Sparse MLA prefill is implemented only for SM100 (B200) and"
            " AMD (gfx950). This architecture would otherwise attempt to"
            " compile SM100-only tcgen05 kernels."
        )
        # The sparse prefill kernels read a per-token top-k length and
        # branch on the sink at runtime, so hand them that form.
        var full_topk: Optional[DeviceBuffer[DType.int32]] = None
        var prefill_topk_lengths = _mla_sparse_prefill_topk_lengths[
            collection_t.CacheType
        ](ctx, Int(seq_len), sparse_indices_stride, topk_lengths, full_topk)
        var prefill_attn_sink = rebind[
            OptionalReg[MutPointer[Float32, MutAnyOrigin]]
        ](as_optional_reg(attn_sink_ptr))
        # Sparse MLA prefill keeps the BF16-cache kernel; every FP8-shaped
        # cache prefills on the sparse decode kernel instead.
        mla_prefill_branch_sparse_fp8[
            m_scale_granularity=m_scale_granularity,
            n_scale_granularity=n_scale_granularity,
            k_scale_granularity=k_scale_granularity,
            indices_stride=sparse_indices_stride,
            attn_sink_inert=attn_sink_inert,
            kernels=kernels,
        ](
            output,
            q,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            w_uk,
            w_uk_scale,
            w_uv,
            w_uv_scale,
            scalar_args_buf,
            kv_input_fn,
            ctx,
            _sparse_prefill_rows[physical_indices](
                d_indices, prefill_d_indices
            ),
            prefill_topk_lengths,
            prefill_attn_sink,
        )
        _ = full_topk^
    else:
        # Dense prefill for NON-sparse MLA only. Sparse MLA (both bf16 and
        # fp8 caches) is handled by the sparse branch above.
        mla_prefill_branch_fp8[
            m_scale_granularity=m_scale_granularity,
            n_scale_granularity=n_scale_granularity,
            k_scale_granularity=k_scale_granularity,
            mask_str=mask_str,
            kernels=kernels,
        ](
            output,
            q,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            buffer_row_offsets,
            cache_offsets,
            buffer_length,
            w_k,
            w_k_scale,
            w_uv,
            w_uv_scale,
            kv_input_fn,
            ctx,
        )


@inline(.always)
def convert_bf16_to_fp8_e4m3fn(
    input_buffer: TileTensor[mut=False, .bfloat16, ...],
    output_buffer: TileTensor[mut=True, .float8_e4m3fn, ...],
    context: DeviceContext,
) raises:
    """Convert bfloat16 weights to E4M3FN format.

    Args:
        input_buffer: Input tensor in bfloat16 format.
        output_buffer: Output tensor to store E4M3FN format.
        context: Device context for kernel execution.
    """
    # Runtime assertions for dynamic dimensions
    comptime assert (
        input_buffer.rank == output_buffer.rank
    ), "Input and output must have the same rank"

    @inline(.always)
    def convert_kernel[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == 2 or idx.rank == 3, "rank should be 2 or 3"

        output_buffer.store(
            idx,
            cast_saturating[.float8_e4m3fn](input_buffer.load[width](idx)),
        )

    comptime target_simd_width = simd_width_of[
        DType.bfloat16, target=context.target
    ]()

    comptime if input_buffer.rank == 2:
        _elementwise_impl_gpu[
            simd_width=target_simd_width,
            trace_description="mla_bf16_to_fp8_convert",
        ](
            convert_kernel,
            shape=(
                Int(input_buffer.dim[0]()),
                Int(input_buffer.dim[1]()),
            ),
            ctx=context,
        )
    else:
        _elementwise_impl_gpu[
            simd_width=target_simd_width,
            trace_description="mla_bf16_to_fp8_convert",
        ](
            convert_kernel,
            shape=(
                Int(input_buffer.dim[0]()),
                Int(input_buffer.dim[1]()),
                Int(input_buffer.dim[2]()),
            ),
            ctx=context,
        )


# ===-----------------------------------------------------------------------===#
# Output-gated `w_uv` projection (the MLA layer's post-attention gate)
# ===-----------------------------------------------------------------------===#


@inline(.always)
@__allow_legacy_any_origin_fields
def _mla_q_nope_fp8_w_uk[
    num_heads: Int, kv_latent_dim: Int, k_cache_dim: Int
](
    staging_nope: TileTensor[mut=True, _, address_space=.generic, ...],
    q_nope_t: TileTensor[.bfloat16, address_space=.generic, ...],
    w_uk: TileTensor[.bfloat16, address_space=.generic, ...],
    q_fp8: MutPointer[Scalar[.float8_e4m3fn], MutAnyOrigin],
    seq_len: Int,
    ctx: DeviceContext,
) raises:
    """Computes the `q_nope @ w_uk` projection straight into FP8 Q.

    The sparse FP8 arm's Q buffer holds `[seq_len, num_heads, k_cache_dim]`
    FP8; this fills its first `kv_latent_dim` columns per head, which the
    rope kernel's `out_rope_dtype` output fills the rest of. The matmul's
    epilogue stores `cast_saturating[float8_e4m3fn]` of its BF16-rounded
    result -- the same saturating cast the staging pass applied -- so the FP8
    bytes match a BF16 staging write followed by a convert pass bit for bit.
    `staging_nope` only lends the output's shape and strides; the epilogue
    replaces its store, so it is never written.

    Parameters:
        num_heads: Number of query heads.
        kv_latent_dim: Latent columns each Q head's projection writes.
        k_cache_dim: Row width of the FP8 Q buffer.

    Args:
        staging_nope: `[num_heads, seq_len, kv_latent_dim]` view of the BF16
            staging, for the output's shape and strides.
        q_nope_t: `[num_heads, seq_len, qk_nope_head_dim]` transposed Q view.
        w_uk: `[num_heads, kv_latent_dim, qk_nope_head_dim]` projection.
        q_fp8: The FP8 Q buffer's base pointer.
        seq_len: Number of rows.
        ctx: Device context.
    """
    var q_attn_nope = TileTensor(
        q_fp8,
        Layout(
            (Idx[num_heads], seq_len, Idx[kv_latent_dim]),
            (Idx[k_cache_dim], Idx[num_heads * k_cache_dim], Idx[1]),
        ),
    )

    @inline(.always)
    def store_q_fp8[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) {var}:
        comptime assert (
            idx.rank == 3
        ), "the `w_uk` output is [num_heads, seq_len, kv_latent_dim]"
        comptime assert dtype == .bfloat16, "the staged Q is bfloat16"
        q_attn_nope.store(idx, cast_saturating[.float8_e4m3fn](val))

    _batched_matmul_gpu[
        transpose_b=True, pdl_level=PDLLevel.OVERLAP_AT_BEGINNING
    ](staging_nope, q_nope_t, w_uk, store_q_fp8, ctx)


def _mla_gated_w_uv(
    output_t: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    raw_output_t: TileTensor[.bfloat16, address_space=.generic, ...],
    w_uv: TileTensor[.bfloat16, address_space=.generic, ...],
    gate: TileTensor[.bfloat16, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """Computes `output_t = (raw_output_t @ w_uv) * sigmoid(gate)`.

    The `w_uv` projection's own store applies the gate, so the layer needs no
    separate elementwise pass over the attention output. `sigmoid` rounds the
    same way it does there (fp32, then one bfloat16 cast), so the fused result
    is bit-identical to `output * sigmoid(gate)` over the unfused projection.

    Args:
        output_t: `[num_heads, seq_len, v_head_dim]` output view.
        raw_output_t: `[num_heads, seq_len, kv_latent_dim]` attention output.
        w_uv: `[num_heads, v_head_dim, kv_latent_dim]` projection weight.
        gate: `[seq_len, num_heads * v_head_dim]` per-token gate, in any row
            stride.
        ctx: Device context.
    """
    comptime v_head_dim = w_uv.static_shape[1]

    @inline(.always)
    def gated_value[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) {var} -> SIMD[dtype, width]:
        comptime assert (
            idx.rank == 3
        ), "the `w_uv` output is [num_heads, seq_len, v_head_dim]"
        comptime assert dtype == .bfloat16, "the gated store is bfloat16"
        var gate_col = Int(idx[0]) * v_head_dim + Int(idx[2])
        var gate_val = gate.load[
            width=width, alignment=align_of[Scalar[.bfloat16]]()
        ](Coord(Int(idx[1]), gate_col))
        return val * sigmoid[dtype, width](gate_val.cast[dtype]())

    _batched_matmul_gpu[
        transpose_b=True, pdl_level=PDLLevel.OVERLAP_AT_BEGINNING
    ](output_t, raw_output_t, w_uv, gated_value, ctx)


def _mla_apply_output_gate[
    v_head_dim: Int
](
    output: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    gate: Pointer[Scalar[.bfloat16], _],
    gate_row_stride: Int,
    ctx: DeviceContext,
) raises:
    """Multiplies `output` by `sigmoid(gate)` in place, one pass.

    The prefill branch has no `w_uv` projection store to fold the gate into,
    so it applies the same multiply in one pass of its own; see
    `mla_prefill_decode_graph_bf16`'s `output_gate`.

    Parameters:
        v_head_dim: Output width per head.

    Args:
        output: `[seq_len, num_heads, v_head_dim]` tensor to gate.
        gate: `[seq_len, num_heads * v_head_dim]` per-token gate.
        gate_row_stride: Row stride of `gate`, in elements.
        ctx: Device context.
    """

    @inline(.always)
    def gate_kernel[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == 3, "the attention output is rank 3"
        var gate_col = Int(idx[1]) * v_head_dim + Int(idx[2])
        var gate_val = gate.unsafe_offset(
            Int(idx[0]) * gate_row_stride + gate_col
        ).unsafe_load[width=width, alignment=align_of[Scalar[.bfloat16]]()]()
        output.store(
            idx, output.load[width](idx) * sigmoid[.bfloat16, width](gate_val)
        )

    _elementwise_impl_gpu[
        simd_width=simd_width_of[DType.bfloat16, target=ctx.target](),
        trace_description="mla_output_gate",
    ](
        gate_kernel,
        shape=(
            Int(output.dim[0]()),
            Int(output.dim[1]()),
            Int(output.dim[2]()),
        ),
        ctx=ctx,
    )


# ===-----------------------------------------------------------------------===#
# Manually fused MLA prefill branch (BF16)
# ===-----------------------------------------------------------------------===#


def mla_prefill_branch_bf16[
    collection_t: KVCollectionT,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    mask_str: StaticString,
    # Presence of `output_gate` (inferred from its type); see the docstring.
    OutputGatePtrType: OptionalPointer = NullPointer[DType.bfloat16],
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
](
    output: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    q: TileTensor[.bfloat16, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    buffer_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    cache_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    buffer_length: Int,
    w_k: TileTensor[.bfloat16, address_space=.generic, ...],
    w_uv: TileTensor[.bfloat16, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    # Optional per-token output gate; see `mla_prefill_decode_graph_bf16`.
    output_gate: OutputGatePtrType = null_pointer[OutputGatePtrType](),
    output_gate_row_stride: Int = 0,
) raises:
    """BF16 MLA prefill path.

    Applies RoPE and RMSNorm, up-projects latent KV to full K and V, then runs
    prefill attention.

    Parameters:
        collection_t: Type of the KV collection (inferred).
        KVInputFnType: Type of the closure that loads the KV latent
            values (inferred).
        mask_str: Mask variant.
        OutputGatePtrType: `OptionalPointer` type of `output_gate` (inferred,
            defaults to `NullPointer`); a null type applies no gate.
        kernels: The vendor's MLA graph kernels; see `MLAGraphKernels`.

    Args:
        output: Output tensor of shape [tot_seq_len, num_heads, v_head_dim].
        q: Combined query tensor containing both nope and rope parts. Shape:
            [tot_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim].
        input_row_offsets: Indicates where each request starts and ends in
            `q`. Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values for rotary position
            embeddings. Shape: [max_seq_len, qk_rope_head_dim].
        kv_norm_gamma: RMSNorm gamma weights for normalizing the KV cache.
            Shape: [kv_lora_rank].
        kv_collection: Paged KV Cache object.
        layer_idx: Layer index.
        scale: Scale for the attention calculation.
        epsilon: Small constant for numerical stability in RMSNorm.
        buffer_row_offsets: Indicates where each request's KV latent values
            should be stored in the contiguous K buffer. This is a 1D tensor
            of shape [num_batches + 1].
        cache_offsets: Indicates the starting token position in the KV cache
            from which to copy KV latent values for each request. This is a 1D
            tensor of shape [num_batches + 1].
        buffer_length: The total number of tokens in the KV cache. Scalar.
        w_k: Weight matrix for up-projecting the latent cache to full K. Shape:
            [num_heads * qk_nope_head_dim, kv_latent_dim].
        w_uv: Weight tensor for projecting latent values to V. Shape:
            [num_heads, v_head_dim, kv_latent_dim].
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim. It runs on the device, so it must copy what
            it captures.
        ctx: Device context.
        output_gate: Optional bfloat16 `[seq_len, num_heads * v_head_dim]`
            per-token output gate applied in one pass after attention, which
            is the unfused fallback for a caller that could not get the gate
            folded into its own kernel. Row-strided by
            `output_gate_row_stride`.
        output_gate_row_stride: Row stride of `output_gate`, in elements.
    """
    comptime kv_params = collection_t.kv_params
    comptime assert kv_params.is_mla, "kv_params.is_mla should be true"
    comptime assert kv_params.num_heads == 1, "kv_params.num_heads should be 1"

    comptime num_heads = q.static_shape[1]
    comptime q_head_dim = q.static_shape[2]
    comptime v_head_dim = output.static_shape[2]
    comptime k_cache_dim = kv_params.head_size

    comptime assert w_k.shape_known, "w_k's shape should be static"
    comptime kv_latent_dim = w_k.static_shape[1]
    comptime qk_rope_head_dim = k_cache_dim - kv_latent_dim
    comptime qk_nope_head_dim = q_head_dim - qk_rope_head_dim
    comptime assert (
        qk_rope_head_dim == 0 or freqs_cis.static_shape[1] == qk_rope_head_dim
    ), "freqs_cis's width should be k_cache_dim - kv_latent_dim."
    comptime assert (
        w_k.static_shape[0] == num_heads * qk_nope_head_dim
    ), "w_k.shape[0] should be equal to num_heads * qk_nope_head_dim"
    comptime assert w_uv.shape_known, "w_uv's shape should be static"
    comptime assert (
        w_uv.static_shape[0] == num_heads
    ), "w_uv.shape[0] should be equal to num_heads"
    comptime assert (
        w_uv.static_shape[1] == v_head_dim
    ), "w_uv.shape[1] should be equal to v_head_dim"
    comptime assert (
        w_uv.static_shape[2] == kv_latent_dim
    ), "w_uv.shape[2] should be equal to kv_latent_dim"

    if buffer_length == 0:
        return

    var seq_len = Int(q.dim(0))
    if seq_len == 0:
        return

    # =========================================================================#
    # QK RoPE and K cache RMSNorm                                              #
    # =========================================================================#

    # Create a view of the `q` tensor that only contains the last
    # qk_rope_head_dim columns of each Q head. The reshape pins the static
    # strides, which `q`'s type may not carry.
    var q_rope = q[:, :, Idx[qk_nope_head_dim] :].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )

    # In-place update of the rope part of the `q` tensor
    var q_rope_mut = TileTensor(
        q_rope.unsafe_ptr().unsafe_mut_cast[True](),
        q_rope.layout,
    )

    mla_fused_rope_rmsnorm_quantization(
        q_rope_mut,
        q_rope.as_unsafe_any_origin(),  # hack aliasing.
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        kv_collection,
        layer_idx,
        epsilon,
        kv_input_fn,
        ctx,
    )

    # allocate buffers for latent KV
    var k_latent_buf = ctx.enqueue_create_buffer[.bfloat16](
        buffer_length * kv_latent_dim
    )
    var k_latent = TileTensor(
        k_latent_buf,
        row_major(buffer_length, Idx[kv_latent_dim]),
    )

    var buffer_length_int = Int(buffer_length)
    var k_cache = kv_collection.get_key_cache(Int(layer_idx))

    _k_cache_to_buffer(
        buffer_row_offsets,
        cache_offsets,
        k_cache,
        Int32(buffer_length_int),
        k_latent,
        ctx,
    )

    comptime if collection_t.CacheType.dtype.is_float8():
        # Allocate FP8 buffers for K and V
        var k_fp8_buf = ctx.enqueue_create_buffer[.float8_e4m3fn](
            buffer_length * num_heads * qk_nope_head_dim
        )
        var k_fp8_flat = TileTensor(
            k_fp8_buf,
            row_major((buffer_length, Idx[num_heads * qk_nope_head_dim])),
        )

        var v_fp8_buf = ctx.enqueue_create_buffer[.float8_e4m3fn](
            buffer_length * num_heads * v_head_dim
        )
        var v_fp8_flat = TileTensor(
            v_fp8_buf,
            row_major(buffer_length, Idx[num_heads * v_head_dim]),
        )

        # K matmul with internal FP8 conversion
        matmul[transpose_b=True,](
            k_fp8_flat,
            k_latent,
            w_k,
            Optional(ctx),
        )

        var w_v = w_uv.reshape(
            row_major(Idx[num_heads * v_head_dim], Idx[kv_latent_dim]),
        )

        # V matmul with internal FP8 conversion
        matmul[transpose_b=True,](
            v_fp8_flat,
            k_latent,
            w_v,
            Optional(ctx),
        )

        # Create 3D views for attention kernel
        var k_fp8 = TileTensor(
            k_fp8_buf,
            row_major((buffer_length, Idx[num_heads], Idx[qk_nope_head_dim])),
        )
        var v_fp8 = TileTensor(
            v_fp8_buf,
            row_major((buffer_length, Idx[num_heads], Idx[v_head_dim])),
        )

        # Allocate FP8 buffer for Q and convert
        var q_fp8_buf = ctx.enqueue_create_buffer[.float8_e4m3fn](
            seq_len * num_heads * q_head_dim
        )
        var q_fp8 = TileTensor(
            q_fp8_buf,
            row_major(seq_len, Idx[num_heads], Idx[q_head_dim]),
        )
        convert_bf16_to_fp8_e4m3fn(q, q_fp8, ctx)

        # Pass FP8 tensors to attention kernel
        generic_flare_mla_prefill_kv_cache_ragged[
            mask_str=mask_str,
            kernels=kernels.Kernels,
        ](
            q_fp8,
            k_fp8,
            v_fp8,
            buffer_row_offsets,
            cache_offsets,
            input_row_offsets,
            kv_collection,
            layer_idx,
            scale,
            output,
            ctx,
        )
    else:
        # Standard BF16 path
        var k_buf = ctx.enqueue_create_buffer[.bfloat16](
            buffer_length * num_heads * qk_nope_head_dim
        )
        var k_flat = TileTensor(
            k_buf,
            row_major((buffer_length, Idx[num_heads * qk_nope_head_dim])),
        )
        matmul[transpose_b=True](
            k_flat,
            k_latent,
            w_k,
            Optional(ctx),
        )

        var w_v = w_uv.reshape(
            row_major(Idx[num_heads * v_head_dim], Idx[kv_latent_dim]),
        )
        var v_buf = ctx.enqueue_create_buffer[.bfloat16](
            buffer_length * num_heads * v_head_dim
        )
        var v_flat = TileTensor(
            v_buf,
            row_major(buffer_length, Idx[num_heads * v_head_dim]),
        )
        matmul[transpose_b=True](
            v_flat,
            k_latent,
            w_v,
            Optional(ctx),
        )

        var k = TileTensor(
            k_buf,
            row_major((buffer_length, Idx[num_heads], Idx[qk_nope_head_dim])),
        )
        var v = TileTensor(
            v_buf,
            row_major((buffer_length, Idx[num_heads], Idx[v_head_dim])),
        )

        generic_flare_mla_prefill_kv_cache_ragged[
            mask_str=mask_str,
            kernels=kernels.Kernels,
        ](
            q,
            k,
            v,
            buffer_row_offsets,
            cache_offsets,
            input_row_offsets,
            kv_collection,
            layer_idx,
            scale,
            output,
            ctx,
        )

    comptime if not OutputGatePtrType.is_null:
        _mla_apply_output_gate[v_head_dim](
            output,
            rebind[MutPointer[Scalar[.bfloat16], MutAnyOrigin]](
                as_optional_reg(output_gate).value()
            ),
            output_gate_row_stride,
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# Manually fused MLA decode branch (BF16)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _copy_latent_q(
    dst: TileTensor[mut=True, address_space=.generic, ...],
    src: TileTensor[.bfloat16, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """Copies an absorbed query's latent columns into the decode input.

    Both are `[num_heads, seq_len, kv_latent_dim]` views. `dst` is in the
    decode input's dtype; an FP8 one saturates.
    """

    @inline(.always)
    def copy_kernel[width: Int, alignment: Int = 1](idx: Coord) {var}:
        comptime assert idx.rank == 3, "rank should be 3"
        var x = src.load[width](idx)
        comptime if dst.dtype == DType.bfloat16:
            dst.store(idx, rebind[SIMD[dst.dtype, width]](x))
        else:
            dst.store(idx, cast_saturating[dst.dtype](x))

    _elementwise_impl_gpu[
        simd_width=simd_width_of[DType.bfloat16, target=ctx.target](),
        trace_description="mla_copy_latent_q",
    ](
        copy_kernel,
        shape=(Int(src.dim[0]()), Int(src.dim[1]()), Int(src.dim[2]())),
        ctx=ctx,
    )


def mla_decode_branch_bf16[
    collection_t: KVCollectionT & Deinitable,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    mask_str: StaticString,
    sparse_mla: Bool = False,
    physical_indices: Bool = True,
    # How the sparse index producer packs each row; see flare_mla_decoding.
    sparse_row: SparseRowLayout = SparseRowLayout(),
    skip_masked_tiles: Bool = False,
    # Presence of `attn_sink_ptr` / `topk_lengths` + `extra_topk_lengths`
    # (inferred from those arguments).
    AttnSinkPtrType: OptionalPointer = NullPointer[DType.float32],
    TopkLengthsPtrType: OptionalPointer = NullPointer[DType.int32],
    # Decode context parallelism: the latent store keeps only the positions
    # rank `dcp_rank` owns. The defaults store every position.
    dcp_size: Int = 1,
    dcp_interleave: Int = 1,
    # Presence of `lse_out` (inferred from it).
    LseOutPtrType: OptionalPointer = NullPointer[DType.float32],
    # Whether `q` is already absorbed into the latent space,
    # `[q_nope @ w_uk, q_rope]`, so the branch skips the `w_uk` projection.
    q_absorbed: Bool = False,
    # Whether `output` is the attention's latent output, `[.., kv_latent_dim]`,
    # so the branch skips the `w_uv` projection.
    latent_output: Bool = False,
    # Presence of `output_gate` (inferred from its type); see the docstring.
    OutputGatePtrType: OptionalPointer = NullPointer[DType.bfloat16],
    # Whether `q` and `kv_input_fn` carry no rope columns; see the docstring.
    nope_inputs: Bool = False,
    # Whether the bf16-query, FP8-staged decode runs the W_UK projection and
    # the query rope in the key-store launch; off keeps the batched matmul.
    fused_absorb: Bool = True,
    # Presence of the SSMax operands (inferred from them): the query is the
    # unscaled one and the folded absorbed-query launch applies SSMax.
    SsmaxPtrType: OptionalPointer = NullPointer[DType.bfloat16],
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
    kv_norm_multiply_before_cast: Bool = False,
    # Gates the two-view split loop; the self-call passes False so the
    # loop does not re-instantiate itself.
    allow_split: Bool = True,
](
    output: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    q: TileTensor[.bfloat16, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    w_uk: TileTensor[.bfloat16, address_space=.generic, ...],
    w_uv: TileTensor[.bfloat16, address_space=.generic, ...],
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    indices_stride: Int = 0,
    topk_lengths: TopkLengthsPtrType = null_pointer[TopkLengthsPtrType](),
    attn_sink_ptr: AttnSinkPtrType = null_pointer[AttnSinkPtrType](),
    # Capturable-graph scalar forwarded from the MoGG op input list.
    num_partitions_in: Optional[Int] = None,
    # See flare_mla_decoding.
    selection_lag: Int = 0,
    dcp_rank: Int = 0,
    # Optional per-(token, head) LSE output of the attention (before W_UV,
    # which leaves it unchanged) and its split-K sizing bound; see
    # flare_mla_decoding.
    lse_out: LseOutPtrType = null_pointer[LseOutPtrType](),
    split_len_bound: Int = 0,
    # Whether this launch belongs to the row-invariant pin's verify, whose count
    # the capture key needs; see `_mla_decode_split`.
    row_invariant_verify: Bool = False,
    # Optional `[seq_len, num_heads * v_head_dim]` output gate, row-strided by
    # `output_gate_row_stride`; applied in the `w_uv` projection's store. See
    # the docstring.
    output_gate: OutputGatePtrType = null_pointer[OutputGatePtrType](),
    output_gate_row_stride: Int = 0,
    # The validated split of the batch into a decode and a prefill view;
    # a split runs one self-call per view, None keeps the whole-batch route.
    mixed_split: Optional[MixedSplit] = None,
    # SSMax operands, bf16: each row's `log(pos + 1)` `[rows]` and each head's
    # scale and bias `[heads]`. See the docstring.
    ssmax_log: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_s: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_b: SsmaxPtrType = null_pointer[SsmaxPtrType](),
) raises:
    """BF16 MLA decode path.

    Applies RoPE and RMSNorm, projects q_nope to latent space, concatenates with
    q_rope, and runs decode.

    Parameters:
        collection_t: Type of the KV collection (inferred).
        KVInputFnType: Type of the closure that loads the KV latent
            values (inferred).
        mask_str: Mask variant.
        sparse_mla: Whether to use sparse MLA (defaults to False).
        physical_indices: Whether `d_indices` holds paged physical rows rather
            than token positions (defaults to True); see `flare_mla_decoding`.
        sparse_row: How the sparse index producer packs each row, which
            bounds each row by its valid length (defaults to plain top-k).
        skip_masked_tiles: Whether each query token stops at the slots its
            causal key count covers, reading `topk_lengths` per token
            (defaults to `False`); see `flare_mla_decoding`.
        AttnSinkPtrType: `OptionalPointer` type of `attn_sink_ptr`
            (inferred, defaults to `NullPointer`).
        TopkLengthsPtrType: `OptionalPointer` type of `topk_lengths` and
            `extra_topk_lengths` (inferred, defaults to `NullPointer`).
        dcp_size: Ranks of the decode context-parallel group sharing each
            request's KV positions (defaults to 1, which stores them all).
        dcp_interleave: Consecutive positions a rank owns before the next
            rank's turn (defaults to 1).
        LseOutPtrType: `OptionalPointer` type of `lse_out` (inferred,
            defaults to `NullPointer`).
        q_absorbed: Whether `q` already holds each head's latent query,
            `[q_nope @ w_uk, q_rope]` with `q_rope` not yet rotated, so `w_uk`
            is not read (defaults to `False`).
        latent_output: Whether `output` receives the attention's latent
            output, before `w_uv`, so `w_uv` is not read (defaults to
            `False`).
        OutputGatePtrType: `OptionalPointer` type of `output_gate` (inferred,
            defaults to `NullPointer`); a null type applies no gate.
        nope_inputs: Whether `q` holds only each head's non-rope columns,
            `[tot_seq_len, num_heads, qk_nope_head_dim]`, and `kv_input_fn`
            only the latent's first `kv_latent_dim` columns, for a model
            without rope whose cache keeps the rope geometry (defaults to
            `False`). Both rope parts are then the zeros a zero-padded
            input holds, and neither is read.
        fused_absorb: Whether an FP8-staged decode without context
            parallelism folds the W_UK projection and the query rope into the
            key-store launch (defaults to True).
        SsmaxPtrType: `OptionalPointer` type of the SSMax operands (inferred,
            defaults to `NullPointer`). When set, `q` is the unscaled query and
            the folded launch applies SSMax before the projection; that needs
            the fold (`fused_absorb` and the configuration it requires).
        kernels: The vendor's MLA graph kernels; see `MLAGraphKernels`.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm applies
            `gamma` in float32 and rounds once, rather than rounding before
            `gamma` (defaults to False).
        allow_split: Whether a passed `mixed_split` may run as two
            self-calls (defaults to True); the per-view calls pass False.

    Args:
        output: Output tensor of shape [tot_seq_len, num_heads, v_head_dim],
            or [tot_seq_len, num_heads, kv_latent_dim] with `latent_output`.
        q: Combined query tensor containing both nope and rope parts. Shape:
            [tot_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim],
            or [tot_seq_len, num_heads, kv_latent_dim + qk_rope_head_dim]
            with `q_absorbed`, or [tot_seq_len, num_heads, qk_nope_head_dim]
            with `nope_inputs`.
        input_row_offsets: Indicates where each request starts and ends in
            `q`. Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values for rotary position
            embeddings. Shape: [max_seq_len, qk_rope_head_dim].
        kv_norm_gamma: RMSNorm gamma weights for normalizing the KV cache.
            Shape: [kv_lora_rank].
        kv_collection: Paged KV Cache object.
        layer_idx: Layer index.
        scale: Scale for the attention calculation.
        epsilon: Small constant for numerical stability in RMSNorm.
        w_uk: Weight matrix for projecting the non-rope part of each query head
            to KV latent space. Shape: [num_heads, kv_latent_dim,
            qk_nope_head_dim].
        w_uv: Weight matrix for projecting the output of the attention back to
            each head's original space. Shape: [num_heads, v_head_dim,
            kv_latent_dim].
        scalar_args_buf: Packed MLA dispatch metadata buffer.
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim. It runs on the device, so it must copy what
            it captures.
        ctx: Device context.
        d_indices: Sparse decode packed indices (null when dense).
        indices_stride: Row stride in `d_indices` (defaults to 0).
        topk_lengths: Per-batch valid top-k counts.
        attn_sink_ptr: Optional per-batch attention sink weights.
        num_partitions_in: Capturable-graph num_partitions override.
        selection_lag: Positions between the token each sparse row was
            computed for and the token that reads it.
        dcp_rank: This rank's index in the decode context-parallel group;
            the fused latent store writes only the positions it owns.
        lse_out: Optional `[tot_seq_len, num_heads]` float32 output for the
            attention LSE, base 2 (SM100 sparse with `skip_masked_tiles`
            only); see `flare_mla_decoding`.
        split_len_bound: With `lse_out`, an upper bound on the per-token
            lengths that sizes split-K (0 keeps `indices_stride`).
        row_invariant_verify: Whether this launch is the row-invariant pin's
            own verify, which the SM100 dispatcher sizes at the pin's count
            instead of from the live cache; see `_mla_decode_split`.
        output_gate: Optional bfloat16 `[seq_len, num_heads * v_head_dim]`
            per-token output gate, row-strided by `output_gate_row_stride`.
            When present, the `w_uv` projection's store multiplies each value
            by `sigmoid(gate)`, so the caller needs no separate elementwise
            pass. Null applies no gate.
        output_gate_row_stride: Row stride of `output_gate`, in elements.
        mixed_split: The validated split of the batch into a decode and a
            prefill view (defaults to None, one whole-batch route); the
            caller checks the record against the batch before passing one.
        ssmax_log: Each row's `log(pos + 1)` in bf16, `[tot_seq_len]`
            (defaults to null).
        ssmax_s: Each head's SSMax scale in bf16, `[num_heads]`.
        ssmax_b: Each head's SSMax bias in bf16, `[num_heads]`.
    """
    comptime kv_params = collection_t.kv_params
    comptime assert kv_params.is_mla, "kv_params.is_mla should be true"
    comptime assert kv_params.num_heads == 1, "kv_params.num_heads should be 1"

    comptime num_heads = q.static_shape[1]
    comptime q_head_dim = q.static_shape[2]
    comptime v_head_dim = output.static_shape[2]
    comptime k_cache_dim = _mla_cache_row_elems[
        kv_params, collection_t.CacheType.dtype
    ]()

    comptime assert (
        w_uk.shape_known and w_uv.shape_known
    ), "w_uk and w_uv's shapes should be static"
    comptime kv_latent_dim = w_uk.static_shape[1]
    comptime qk_rope_head_dim = k_cache_dim - kv_latent_dim
    comptime qk_nope_head_dim = (
        q_head_dim if nope_inputs else q_head_dim - qk_rope_head_dim
    )
    comptime assert (
        qk_rope_head_dim == 0 or freqs_cis.static_shape[1] == qk_rope_head_dim
    ), "freqs_cis's width should be k_cache_dim - kv_latent_dim."
    comptime assert not (
        nope_inputs and q_absorbed
    ), "an absorbed q has a rope part to rotate"
    comptime if q_absorbed:
        comptime assert (
            qk_nope_head_dim == kv_latent_dim
        ), "an absorbed q holds kv_latent_dim columns before its rope part"
    else:
        comptime assert (
            w_uk.static_shape[2] == qk_nope_head_dim
        ), "w_uk.static_shape[2] should be equal to qk_nope_head_dim"
    comptime if latent_output:
        comptime assert (
            v_head_dim == kv_latent_dim
        ), "a latent output is kv_latent_dim wide"
    else:
        comptime assert (
            w_uv.static_shape[2] == kv_latent_dim
        ), "w_uv.static_shape[2] should be equal to kv_latent_dim"
        comptime assert (
            w_uv.static_shape[1] == v_head_dim
        ), "w_uv.static_shape[1] should be equal to v_head_dim"
    comptime assert (
        not latent_output or OutputGatePtrType.is_null
    ), "an output gate needs the `w_uv` projection it is applied in"

    var seq_len = Int(q.dim(0))
    if seq_len == 0:
        return

    # One self-call per view, so each view's kernel geometry and split-K
    # count follow its own max query length; refused splits stay whole.
    comptime if allow_split and (
        ctx.target.is_nvidia_gpu() or ctx.target.is_amd_gpu()
    ):
        if case .some(split) = mixed_split:
            if (
                is_packed(q)
                and is_packed(output)
                and is_packed(input_row_offsets)
            ):
                var batch = Int(input_row_offsets.dim[0]()) - 1
                for i in range(2):
                    var view = split.tail if i == 1 else split.head
                    var row_offsets, rebased = _mla_split_row_offsets(
                        input_row_offsets, view, batch, ctx
                    )
                    var args, args_owned = _mla_split_dispatch_args(
                        scalar_args_buf, view, ctx
                    )
                    var view_collection = kv_collection.rows_view(
                        view.first_row,
                        view.rows,
                        UInt32(view.max_q_len),
                        UInt32(view.max_cache_len),
                    )
                    var first_token = view.first_token

                    @inline(.always)
                    def view_kv_input_fn[
                        width: Int
                    ](coords: Coord[Int, Int]) {
                        var kv_input_fn, var first_token
                    } -> SIMD[DType.bfloat16, width]:
                        return kv_input_fn[width=width](
                            Coord(coords[0] + first_token, coords[1])
                        )

                    mla_decode_branch_bf16[
                        mask_str=mask_str,
                        sparse_mla=sparse_mla,
                        physical_indices=physical_indices,
                        sparse_row=sparse_row,
                        skip_masked_tiles=skip_masked_tiles,
                        AttnSinkPtrType=AttnSinkPtrType,
                        TopkLengthsPtrType=TopkLengthsPtrType,
                        dcp_size=dcp_size,
                        dcp_interleave=dcp_interleave,
                        LseOutPtrType=LseOutPtrType,
                        OutputGatePtrType=OutputGatePtrType,
                        q_absorbed=q_absorbed,
                        latent_output=latent_output,
                        nope_inputs=nope_inputs,
                        fused_absorb=fused_absorb,
                        kernels=kernels,
                        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
                        allow_split=False,
                    ](
                        _mla_split_token_rows(
                            output, view.first_token, view.tokens
                        ),
                        _mla_split_token_rows(q, view.first_token, view.tokens),
                        TileTensor(row_offsets, row_major(view.rows + 1)),
                        freqs_cis,
                        kv_norm_gamma,
                        view_collection,
                        layer_idx,
                        scale,
                        epsilon,
                        w_uk,
                        w_uv,
                        TileTensor(args, row_major((Idx[3],))),
                        view_kv_input_fn,
                        ctx,
                        _mla_split_indices(
                            d_indices, view.first_token * indices_stride
                        ),
                        indices_stride,
                        _mla_split_offset_pointer(
                            topk_lengths, view.first_token
                        ),
                        attn_sink_ptr,
                        num_partitions_in,
                        selection_lag,
                        dcp_rank,
                        _mla_split_offset_pointer(
                            lse_out, view.first_token * num_heads
                        ),
                        split_len_bound,
                        mixed_split=None,
                        row_invariant_verify=row_invariant_verify,
                        output_gate=_mla_split_offset_pointer(
                            output_gate,
                            first_token * output_gate_row_stride,
                        ),
                        output_gate_row_stride=output_gate_row_stride,
                        ssmax_log=_mla_split_offset_pointer(
                            ssmax_log, first_token
                        ),
                        ssmax_s=ssmax_s,
                        ssmax_b=ssmax_b,
                    )
                    _ = args_owned^
                    _ = rebased^
                return

    # Sparse decode over a unit-scale FP8 latent cache on SM100 stages Q in
    # FP8 so the dispatch routes to the native-FP8 sparse kernel
    # (MLA_SM100_Decode_Sparse_QKV_FP8, SWIZZLE_64B FP8 Q TMA). Other sparse
    # configs keep bf16 Q: the BF16/converter sparse kernels' Q TMA uses
    # SWIZZLE_128B over BK=576 elements, which requires bf16 (1152 B).
    # Non-sparse bf16 decode may still stage Q in the KV cache dtype when the
    # cache is FP8.
    comptime native_fp8_sparse = (
        sparse_mla
        and _mla_native_fp8_cache[collection_t.CacheType]()
        and _is_sm10x_gpu(ctx.default_device_info)
    )

    # One launch folds the W_UK projection and the query rope into the key
    # store, for a bf16 query staged as FP8 without decode context parallelism.
    comptime absorb_fused = (
        fused_absorb
        and native_fp8_sparse
        and not q_absorbed
        and not nope_inputs
        and dcp_size == 1
        and (qk_rope_head_dim == 0 or qk_rope_head_dim == 64)
    )
    comptime assert (
        SsmaxPtrType.is_null or absorb_fused
    ), "SSMax operands need the folded absorbed-query launch"
    comptime mla_decode_input_dtype = (
        DType.float8_e4m3fn if native_fp8_sparse else (
            DType.bfloat16 if sparse_mla else collection_t.CacheType.dtype
        )
    )

    # An AMD sparse decode over a unit-scale FP8 cache stages Q in FP8. Rather
    # than fill the BF16 staging and cast it in a second pass, write each part
    # of Q in FP8 as it is produced: the rope kernel stores its rotated columns
    # through `out_rope_dtype`, and the `w_uk` projection below stores its
    # BF16-rounded result through an epilogue with the same saturating cast.
    # Both round to BF16 exactly as the staging write did, so the FP8 bytes
    # match the two-pass cast bit for bit.
    comptime sparse_fp8_cache = (
        sparse_mla
        and ctx.target.is_amd_gpu()
        and collection_t.CacheType.dtype == .float8_e4m3fn
        and not collection_t.CacheType.quantization_enabled
    )
    comptime assert not (sparse_fp8_cache and q_absorbed), (
        "AMD sparse MLA over an FP8 cache writes Q in FP8 from its rope and"
        " w_uk producers; an absorbed query has neither"
    )
    comptime fold_q_fp8 = sparse_fp8_cache
    var q_num_elems = seq_len * num_heads * k_cache_dim
    # With `fold_q_fp8` the producers write the FP8 buffer directly and this
    # staging is only a shape for the views below, never written or read, so
    # it is sized to one element.
    var mla_decode_input_buf = ctx.enqueue_create_buffer[
        mla_decode_input_dtype
    ](1 if fold_q_fp8 else q_num_elems)
    var mla_decode_input = TileTensor(
        mla_decode_input_buf,
        row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]),
    )

    comptime q_attn_dtype = (
        DType.float8_e4m3fn if sparse_fp8_cache else DType.bfloat16
    )
    var q_attn_buf = DeviceBuffer[q_attn_dtype].empty(ctx)
    comptime if fold_q_fp8:
        q_attn_buf = ctx.enqueue_create_buffer[q_attn_dtype](q_num_elems)

    # =========================================================================#
    # QK RoPE and K cache RMSNorm                                              #
    # =========================================================================#

    # Create a view of the `q` tensor that only contains the last
    # qk_rope_head_dim columns of each Q head. The reshape pins the static
    # strides, which `q`'s type may not carry. Without rope columns
    # (`nope_inputs`) the kernel only takes the view's shape, so it starts at
    # each head's first column.
    comptime q_rope_start = 0 if nope_inputs else qk_nope_head_dim
    var q_rope = q[:, :, Idx[q_rope_start] :].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )

    # Create a view of the `mla_decode_input` tensor that only contains the last
    # qk_rope_head_dim columns of each Q head.
    var mla_decode_input_rope = mla_decode_input[
        :, :, Idx[kv_latent_dim] :
    ].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * k_cache_dim], Idx[k_cache_dim], Idx[1]),
        )
    )

    comptime if absorb_fused:
        mla_absorb_q_rope_rmsnorm[
            kv_norm_multiply_before_cast=kv_norm_multiply_before_cast
        ](
            mla_decode_input_rope,
            q_rope,
            q,
            w_uk,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            epsilon,
            kv_input_fn,
            ctx,
            ssmax_log,
            ssmax_s,
            ssmax_b,
        )
    elif fold_q_fp8:
        var q_attn = TileTensor(
            rebind[MutPointer[Scalar[.float8_e4m3fn], MutAnyOrigin]](
                q_attn_buf.unsafe_ptr()
            ),
            row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]),
        )
        var q_attn_rope = q_attn[:, :, Idx[kv_latent_dim] :].reshape(
            Layout(
                (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
                (Idx[num_heads * k_cache_dim], Idx[k_cache_dim], Idx[1]),
            )
        )
        mla_fused_rope_rmsnorm_quantization[
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
            zero_rope=nope_inputs,
            kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
        ](
            q_attn_rope,
            q_rope,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            epsilon,
            kv_input_fn,
            ctx,
            dcp_rank,
        )
    else:
        mla_fused_rope_rmsnorm_quantization[
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
            zero_rope=nope_inputs,
            kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
        ](
            mla_decode_input_rope,
            q_rope,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            epsilon,
            kv_input_fn,
            ctx,
            dcp_rank,
        )

    # =========================================================================#
    # Project the non-rope part of each query head to kv_latent_dim            #
    # =========================================================================#

    # Create a view of the `q` tensor that only contains the first
    # qk_nope_head_dim columns of each Q head. Also transposed to
    # [num_heads, seq_len, qk_nope_head_dim].
    var q_nope_t = q.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[qk_nope_head_dim]),
            (Idx[q_head_dim], Idx[num_heads * q_head_dim], Idx[1]),
        )
    )

    # Then create a view of the mla_decode_input tensor that only contains the
    # first kv_latent_dim columns of each Q head.
    var mla_decode_input_nope = mla_decode_input.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[kv_latent_dim]),
            (Idx[k_cache_dim], Idx[num_heads * k_cache_dim], Idx[1]),
        )
    )

    comptime if absorb_fused:
        pass
    elif q_absorbed:
        _copy_latent_q(mla_decode_input_nope, q_nope_t, ctx)
    else:
        comptime if fold_q_fp8:
            _mla_q_nope_fp8_w_uk[num_heads, kv_latent_dim, k_cache_dim](
                mla_decode_input_nope,
                q_nope_t,
                w_uk,
                rebind[MutPointer[Scalar[.float8_e4m3fn], MutAnyOrigin]](
                    q_attn_buf.unsafe_ptr()
                ),
                seq_len,
                ctx,
            )
        else:
            _batched_matmul_gpu[
                transpose_b=True, pdl_level=PDLLevel.OVERLAP_AT_BEGINNING
            ](mla_decode_input_nope, q_nope_t, w_uk, ctx)

    # Perform MLA decode. A latent output is the attention's own output, so
    # it needs no staging buffer.
    var raw_output_buf = ctx.enqueue_create_buffer[.bfloat16](
        1 if latent_output else seq_len * num_heads * kv_latent_dim
    )
    var raw_output_ptr = raw_output_buf.unsafe_ptr()
    comptime if latent_output:
        raw_output_ptr = rebind[type_of(raw_output_ptr)](output.unsafe_ptr())
    var raw_output = TileTensor(
        raw_output_ptr,
        row_major(seq_len, Idx[num_heads], Idx[kv_latent_dim]),
    )

    comptime if ctx.target.is_amd_gpu() and sparse_mla:
        # A unit-scale FP8 leaf is the other arm; a quantized one (NVFP4) has
        # no sparse row loader here. `sparse_fp8_cache` is computed before the
        # RoPE call, which writes the FP8 rope columns directly when
        # `fold_q_fp8` holds.
        comptime assert (
            collection_t.CacheType.dtype == .bfloat16 or sparse_fp8_cache
        ), "the AMD sparse MLA arm reads a BF16 or unit-scale FP8 latent cache"
        comptime assert (
            AttnSinkPtrType.is_null
        ), "AMD sparse MLA decode does not consume attention sinks"
        comptime assert (
            not TopkLengthsPtrType.is_null
        ), "AMD sparse MLA decode requires topk_lengths"
        comptime assert physical_indices, (
            "the AMD sparse MLA arm reads paged physical rows; the graph op"
            " remaps logical indices before calling it"
        )
        if case .some(indices) = d_indices:
            var k_cache = kv_collection.get_key_cache(Int(layer_idx))
            var topk_lengths_ptr = rebind[MutPointer[Int32, MutAnyOrigin]](
                as_optional_reg(topk_lengths).value()
            )
            var compact_buf = ctx.enqueue_create_buffer[DType.int32](
                seq_len * indices_stride
            )
            var valid_lengths_buf = ctx.enqueue_create_buffer[DType.uint32](
                seq_len
            )
            var zero_row_buf = ctx.enqueue_create_buffer[
                type_of(k_cache).dtype
            ](k_cache_dim)
            # An FP8 leaf needs FP8 Q: stage the absorbed query with the same
            # saturating cast the fused store quantizes the cache rows with,
            # so both operands share the cache's unit scale. A BF16 leaf
            # consumes the absorbed query in place. With `fold_q_fp8` the rope
            # and `w_uk` producers already wrote the FP8 buffer directly, so
            # each rebind names the dtype its own buffer holds: the staging
            # one when folded, the absorbed query's otherwise.
            var q_attn_ptr = rebind[
                MutPointer[Scalar[q_attn_dtype], MutAnyOrigin]
            ](q_attn_buf.unsafe_ptr())
            comptime if not sparse_fp8_cache:
                q_attn_ptr = rebind[
                    MutPointer[Scalar[q_attn_dtype], MutAnyOrigin]
                ](
                    mla_decode_input.unsafe_ptr().unsafe_origin_cast[
                        MutAnyOrigin
                    ]()
                )
            var q_attn_tt = TileTensor(
                q_attn_ptr,
                row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]),
            )
            _amd_sparse_mla_bf16_rows[
                num_heads,
                k_cache_dim,
                kv_latent_dim,
            ](
                raw_output,
                q_attn_tt,
                k_cache,
                indices,
                topk_lengths_ptr,
                indices_stride,
                compact_buf.unsafe_ptr().as_unsafe_any_origin(),
                valid_lengths_buf.unsafe_ptr().as_unsafe_any_origin(),
                zero_row_buf.unsafe_ptr().as_unsafe_any_origin(),
                scale,
                ctx,
                scalar_args_buf,
                lse_out,
                split_len_bound,
            )
            _ = q_attn_buf^
            _ = compact_buf^
            _ = valid_lengths_buf^
            _ = zero_row_buf^
        else:
            raise Error("AMD sparse MLA decode requires d_indices.")
    else:
        generic_flare_mla_decode_kv_cache_ragged[
            mask_str=mask_str,
            sparse_mla=sparse_mla,
            physical_indices=physical_indices,
            sparse_row=sparse_row,
            skip_masked_tiles=skip_masked_tiles,
            kernels=kernels.Kernels,
        ](
            mla_decode_input,
            input_row_offsets,
            kv_collection,
            layer_idx,
            scale,
            raw_output,
            scalar_args_buf,
            ctx,
            d_indices=d_indices,
            indices_stride=indices_stride,
            topk_lengths=topk_lengths,
            attn_sink_ptr=attn_sink_ptr,
            num_partitions_in=num_partitions_in,
            selection_lag=selection_lag,
            lse_out=lse_out,
            split_len_bound=split_len_bound,
            row_invariant_verify=row_invariant_verify,
        )

    # Create a view of the raw output tensor with logical shape
    # [num_heads, seq_len, kv_latent_dim], and map directly to
    # [seq_len, num_heads, kv_latent_dim] physical memory.
    var raw_output_t = TileTensor(
        raw_output_buf,
        Layout(
            (Idx[num_heads], seq_len, Idx[kv_latent_dim]),
            (Idx[kv_latent_dim], Idx[num_heads * kv_latent_dim], Idx[1]),
        ),
    )

    # Create a view of the output tensor with logical shape
    # [num_heads, seq_len, v_head_dim], and map directly to
    # [seq_len, num_heads, v_head_dim] physical memory.
    var output_t = output.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[v_head_dim]),
            (Idx[v_head_dim], Idx[num_heads * v_head_dim], Idx[1]),
        )
    )

    comptime if not latent_output:
        comptime if OutputGatePtrType.is_null:
            _batched_matmul_gpu[
                transpose_b=True, pdl_level=PDLLevel.OVERLAP_AT_BEGINNING
            ](output_t, raw_output_t, w_uv, ctx)
        else:
            _mla_gated_w_uv(
                output_t,
                raw_output_t,
                w_uv,
                TileTensor(
                    rebind[MutPointer[Scalar[.bfloat16], MutAnyOrigin]](
                        as_optional_reg(output_gate).value()
                    ),
                    Layout(
                        Coord(seq_len, Idx[num_heads * v_head_dim]),
                        Coord(output_gate_row_stride, Idx[1]),
                    ),
                ),
                ctx,
            )


# ===-----------------------------------------------------------------------===#
# Manually fused MLA sparse prefill branch (BF16)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def mla_prefill_branch_sparse_bf16[
    collection_t: KVCollectionT,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    indices_stride: Int,
    # See `nvfp4_prefill_converts_once`; 0 always runs the NVFP4 kernel.
    nvfp4_convert_ratio: Int = 0,
    nvfp4_convert_max_rows: Int = 0,
    AttnSinkPtrType: OptionalPointer = NullPointer[DType.float32],
    # Whether the sparse index rows are causal windows; see
    # `MLAGraphKernels.sparse_prefill`.
    index_is_window: Bool = False,
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
    kv_norm_multiply_before_cast: Bool = False,
](
    output: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    q: TileTensor[.bfloat16, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    w_uk: TileTensor[.bfloat16, address_space=.generic, ...],
    w_uv: TileTensor[.bfloat16, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    d_indices: MutPointer[Int32, MutAnyOrigin],
    topk_lengths: MutPointer[Int32, MutAnyOrigin],
    attn_sink_ptr: AttnSinkPtrType = null_pointer[AttnSinkPtrType](),
) raises:
    """Sparse MLA prefill branch (DSv3.2/GLM absorbed shape, BF16 weights).

    BF16 analogue of `mla_prefill_branch_sparse_fp8`: reuses
    `mla_decode_branch_bf16`'s absorbed-Q construction (q_nope up-proj via `w_uk`
    + RoPE/RMSNorm) and the identical `w_uv` output up-projection, and swaps the
    attention call to the existing `mla_sm100_prefill_sparse` kernel over the
    paged BF16 latent cache. The caller (`.sparse` op) has already remapped
    `d_indices` from logical to physical rows, so they are passed straight
    through. Only supported for a BF16 KV cache.
    """
    comptime kv_params = collection_t.kv_params
    comptime assert kv_params.is_mla, "kv_params.is_mla should be true"
    comptime assert kv_params.num_heads == 1, "kv_params.num_heads should be 1"

    comptime num_heads = q.static_shape[1]
    comptime q_head_dim = q.static_shape[2]
    comptime v_head_dim = output.static_shape[2]
    comptime k_cache_dim = _mla_cache_row_elems[
        kv_params, collection_t.CacheType.dtype
    ]()

    comptime assert (
        w_uk.shape_known and w_uv.shape_known
    ), "w_uk and w_uv's shapes should be static"
    comptime kv_latent_dim = w_uk.static_shape[1]
    comptime qk_rope_head_dim = k_cache_dim - kv_latent_dim
    comptime qk_nope_head_dim = q_head_dim - qk_rope_head_dim
    comptime assert (
        qk_rope_head_dim == 0 or freqs_cis.static_shape[1] == qk_rope_head_dim
    ), "freqs_cis's width should be k_cache_dim - kv_latent_dim."
    comptime assert (
        w_uk.static_shape[2] == qk_nope_head_dim
    ), "w_uk.static_shape[2] should be equal to qk_nope_head_dim"
    comptime assert (
        w_uv.static_shape[1] == v_head_dim
    ), "w_uv.static_shape[1] should be equal to v_head_dim"

    var seq_len = Int(q.dim(0))
    if seq_len == 0:
        return

    # SM100 stages Q in FP8 and runs the native-FP8 sparse prefill kernel when
    # heads fit its tiles (128, or a multiple of 8 in (0,64]); else keep bf16 Q.
    comptime native_fp8_sparse = (
        _mla_native_fp8_cache[collection_t.CacheType]()
        and _is_sm10x_gpu(ctx.default_device_info)
        and sm100_sparse_mla_heads_ok[num_heads]()
    )
    comptime q_staging_dtype = (
        DType.float8_e4m3fn if native_fp8_sparse else DType.bfloat16
    )
    var mla_decode_input_buf = ctx.enqueue_create_buffer[q_staging_dtype](
        seq_len * num_heads * k_cache_dim
    )
    var mla_decode_input = TileTensor(
        mla_decode_input_buf,
        row_major(seq_len, Idx[num_heads], Idx[k_cache_dim]),
    )

    # Transposed view [num_heads, seq_len, qk_nope_head_dim] of the first
    # qk_nope_head_dim columns of each Q head.
    var q_nope_t = q.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[qk_nope_head_dim]),
            (Idx[q_head_dim], Idx[num_heads * q_head_dim], Idx[1]),
        )
    )
    var mla_decode_input_nope = mla_decode_input.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[kv_latent_dim]),
            (Idx[k_cache_dim], Idx[num_heads * k_cache_dim], Idx[1]),
        )
    )
    _batched_matmul_gpu[
        transpose_b=True, pdl_level=PDLLevel.OVERLAP_AT_BEGINNING
    ](mla_decode_input_nope, q_nope_t, w_uk, ctx)

    var q_rope = q[:, :, Idx[qk_nope_head_dim] :].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * q_head_dim], Idx[q_head_dim], Idx[1]),
        )
    )
    var mla_decode_input_rope = mla_decode_input[
        :, :, Idx[kv_latent_dim] :
    ].reshape(
        Layout(
            (seq_len, Idx[num_heads], Idx[qk_rope_head_dim]),
            (Idx[num_heads * k_cache_dim], Idx[k_cache_dim], Idx[1]),
        )
    )
    mla_fused_rope_rmsnorm_quantization[
        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast
    ](
        mla_decode_input_rope,
        q_rope,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        kv_collection,
        layer_idx,
        epsilon,
        kv_input_fn,
        ctx,
    )

    var raw_output_buf = ctx.enqueue_create_buffer[.bfloat16](
        seq_len * num_heads * kv_latent_dim
    )
    var raw_output = TileTensor(
        raw_output_buf,
        row_major(seq_len, Idx[num_heads], Idx[kv_latent_dim]),
    )

    # The NVFP4 convert-once path keeps the sink's comptime type; the other
    # sparse prefill kernels branch on it at runtime.
    var attn_sink_opt = Optional[ImmPointer[Float32, ImmAnyOrigin]](None)
    if case .some(attn_sink) = rebind[
        OptionalReg[MutPointer[Float32, MutAnyOrigin]]
    ](as_optional_reg(attn_sink_ptr)):
        attn_sink_opt = ImmPointer[Float32, ImmAnyOrigin](attn_sink)

    kernels.sparse_prefill[
        num_heads=num_heads,
        k_cache_dim=k_cache_dim,
        kv_latent_dim=kv_latent_dim,
        indices_stride=indices_stride,
        nvfp4_convert_ratio=nvfp4_convert_ratio,
        nvfp4_convert_max_rows=nvfp4_convert_max_rows,
        index_is_window=index_is_window,
    ](
        raw_output,
        mla_decode_input,
        kv_collection,
        layer_idx,
        input_row_offsets,
        d_indices,
        topk_lengths,
        attn_sink_ptr,
        attn_sink_opt,
        scale,
        ctx,
    )

    var raw_output_t = TileTensor(
        raw_output_buf,
        Layout(
            (Idx[num_heads], seq_len, Idx[kv_latent_dim]),
            (Idx[kv_latent_dim], Idx[num_heads * kv_latent_dim], Idx[1]),
        ),
    )
    var output_t = output.reshape(
        Layout(
            (Idx[num_heads], seq_len, Idx[v_head_dim]),
            (Idx[v_head_dim], Idx[num_heads * v_head_dim], Idx[1]),
        )
    )
    _batched_matmul_gpu[
        transpose_b=True, pdl_level=PDLLevel.OVERLAP_AT_BEGINNING
    ](output_t, raw_output_t, w_uv, ctx)


# ===-----------------------------------------------------------------------===#
# MLA prefill-decode graph (BF16)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _mla_split_token_rows(
    t: TileTensor[address_space=.generic, ...],
    first_token: Int,
    tokens: Int,
) -> TileTensor[
    t.dtype,
    RowMajorLayout[
        *Coord[
            Int, ComptimeInt[t.static_shape[1]], ComptimeInt[t.static_shape[2]]
        ].Ts
    ],
    t.origin,
]:
    """Returns the `[tokens, num_heads, depth]` rows of `t` starting at
    `first_token`, as a pointer offset with packed strides."""
    comptime num_heads = t.static_shape[1]
    comptime depth = t.static_shape[2]
    comptime row_width = num_heads * depth
    return {
        ptr = t.unsafe_ptr().unsafe_offset(first_token * row_width),
        layout = row_major(tokens, Idx[num_heads], Idx[depth]),
    }


@inline(.always)
def _mla_split_scalar_args(
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    element_offset: Int,
) -> TileTensor[.int64, RowMajorLayout[ComptimeInt[3]], scalar_args_buf.origin]:
    """Returns a width-3 view of the dispatch values starting at
    `element_offset`."""
    return {
        ptr = scalar_args_buf.unsafe_ptr().unsafe_offset(element_offset),
        layout = row_major((Idx[3],)),
    }


def _mla_split_dispatch_triple_kernel(
    dst: MutPointer[Int64, MutAnyOrigin],
    src: MutPointer[Int64, MutAnyOrigin],
    rows: Int32,
    max_q_len: Int32,
):
    """Writes one view's dispatch triple: its own rows and max query length,
    then the batch's third element, which this route does not read."""
    dst[] = Int64(rows)
    dst.unsafe_offset(1)[] = Int64(max_q_len)
    dst.unsafe_offset(2)[] = src.unsafe_offset(2)[]


def _mla_split_dispatch_args(
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    view: SplitView,
    ctx: DeviceContext,
) raises -> Tuple[
    MutPointer[Int64, MutAnyOrigin], Optional[DeviceBuffer[.int64]]
]:
    """Returns the view's dispatch triple and the buffer to keep alive, if any.

    The decode kernel strides its split-K outputs by the triple's row count, so
    a prefill view needs its own triple rather than the whole batch's.
    """
    # Keyed on the view, not its route: the prefill branch reads no triple.
    if view.is_decode():
        var decode_args = _mla_split_scalar_args(scalar_args_buf, 3)
        return (
            decode_args.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutAnyOrigin](),
            None,
        )
    var triple = ctx.enqueue_create_buffer[.int64](3)
    var triple_ptr = triple.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var batch_args = _mla_split_scalar_args(scalar_args_buf, 0)
    var batch_args_ptr = (
        batch_args.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    ctx.enqueue_function[_mla_split_dispatch_triple_kernel](
        triple_ptr,
        batch_args_ptr,
        Int32(view.rows),
        Int32(view.max_q_len),
        execution_config=GridBlockLaunchConfig(grid_dim=1, block_dim=1),
    )
    return (triple_ptr, triple^)


@inline(.always)
def _mla_split_offset_pointer[T: OptionalPointer](ptr: T, offset: Int) -> T:
    """Returns `ptr` advanced by `offset` elements; a null `T` stays null."""
    comptime if T.is_null:
        return ptr
    else:
        return rebind[T](
            NonNullPointer[T.dtype, T.address_space](
                as_optional_reg(ptr).value().unsafe_offset(offset)
            )
        )


@inline(.always)
def _mla_split_partitions(
    view: SplitView,
    num_partitions_in: Optional[Int],
    decode_num_partitions: Optional[Int],
) -> Optional[Int]:
    """Returns the view's split-K count: a decode view takes
    `decode_num_partitions` when the caller gave a count, and keeps the
    branch's own count when it gave none (the sparse arms); a prefill view
    keeps the caller's count."""
    # Keyed on the view, not its route: the prefill branch reads no count.
    if view.is_decode():
        return decode_num_partitions if num_partitions_in else None
    return num_partitions_in


@inline(.always)
def _mla_split_indices(
    indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]],
    offset: Int,
) -> OptionalReg[MutPointer[Int32, MutAnyOrigin]]:
    """Returns `indices` advanced by `offset` rows; `None` stays `None`."""
    if case .some(ptr) = indices:
        return OptionalReg[MutPointer[Int32, MutAnyOrigin]](
            ptr.unsafe_offset(offset)
        )
    return None


@inline(.always)
def _mla_split_row_offsets(
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    view: SplitView,
    batch: Int,
    ctx: DeviceContext,
) raises -> Tuple[
    MutPointer[UInt32, MutAnyOrigin], Optional[DeviceBuffer[.uint32]]
]:
    """Returns the view's row-offset pointer, rebased, and the buffer to keep
    alive; the buffer is None when the view starts at row 0."""
    var row_offsets = (
        input_row_offsets.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var rebased: Optional[DeviceBuffer[.uint32]] = None
    if view.first_row != 0:
        var rebased_buf = rebase_row_offsets[with_cache_offsets=False](
            row_offsets, row_offsets, batch, view, ctx
        )
        row_offsets = rebased_buf.unsafe_ptr().unsafe_origin_cast[
            MutAnyOrigin
        ]()
        rebased = rebased_buf^
    return (row_offsets, rebased)


@fieldwise_init
struct _MLASplitPrefillPlan:
    """The plan buffers of one split view, kept alive by their holder."""

    var buffer_row_offsets: DeviceBuffer[.uint32]
    var cache_offsets: DeviceBuffer[.uint32]
    var buffer_lengths: DeviceBuffer[.int32]

    @inline(.always)
    def pointers(
        mut self,
    ) -> Tuple[
        MutPointer[UInt32, MutAnyOrigin], MutPointer[UInt32, MutAnyOrigin]
    ]:
        """Returns the buffer row offsets and cache offsets pointers."""
        return (
            self.buffer_row_offsets.unsafe_ptr().unsafe_origin_cast[
                MutAnyOrigin
            ](),
            self.cache_offsets.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        )


def _mla_split_prefill_plan[
    cache_t: KVCacheT,
](
    view_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    k_cache: cache_t,
    buffer_length: Int,
    ctx: DeviceContext,
) raises -> _MLASplitPrefillPlan:
    """Plans one split view's prefill rows into the whole-batch host bound,
    which covers at least the view's rows."""
    var rows = Int(view_row_offsets.dim[0]()) - 1
    var buffer_row_offsets = ctx.enqueue_create_buffer[.uint32](rows + 1)
    var cache_offsets = ctx.enqueue_create_buffer[.uint32](rows + 1)
    var buffer_lengths = ctx.enqueue_create_buffer[.int32](1)
    mla_prefill_plan(
        TileTensor(
            buffer_row_offsets.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            row_major(Idx[1], rows + 1),
        ),
        TileTensor(
            cache_offsets.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            row_major(Idx[1], rows + 1),
        ),
        TileTensor(
            buffer_lengths.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            row_major(Idx[1]),
        ),
        view_row_offsets,
        k_cache,
        UInt32(buffer_length),
        ctx,
    )
    return _MLASplitPrefillPlan(
        buffer_row_offsets^, cache_offsets^, buffer_lengths^
    )


# Threads per block of the per-row top-k gather; the grid covers every row.
comptime _MLA_SPLIT_ROW_THREADS = 128


def _mla_split_row_lengths_kernel(
    dst: MutPointer[Int32, MutAnyOrigin],
    token_lengths: MutPointer[Int32, MutAnyOrigin],
    row_offsets: MutPointer[UInt32, MutAnyOrigin],
    first_row: Int32,
    rows: Int32,
):
    """Writes each view row's last-token top-k length."""
    var b = global_idx.x
    if b < Int(rows):
        dst.unsafe_offset(b)[] = token_lengths.unsafe_offset(
            Int(row_offsets.unsafe_offset(Int(first_row) + b + 1)[]) - 1
        )[]


@inline(.always)
def _mla_split_reads_lengths_per_row[
    cache_dtype: DType, num_heads: Int, sparse_mla: Bool
](max_q_len: Int) -> Bool:
    """Whether the self-call reads one top-k length per row: it takes the
    decode branch with more than one token per row."""
    return max_q_len > 1 and mla_graph_takes_decode_branch[
        cache_dtype, num_heads, sparse_mla
    ](max_q_len)


def _mla_split_topk_lengths[
    TopkLengthsPtrType: OptionalPointer
](
    topk_lengths: TopkLengthsPtrType,
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    first_row: Int,
    rows: Int,
    first_token: Int,
    *,
    per_row: Bool,
    ctx: DeviceContext,
) raises -> Tuple[TopkLengthsPtrType, Optional[DeviceBuffer[.int32]]]:
    """Returns a view's top-k lengths and the buffer to keep alive, if any.

    A mixed step carries one length per query token. A `per_row` view gets
    each row's last-token length, which bounds every token of the row;
    otherwise the view reads the tokens' own lengths from `first_token`.
    """
    comptime if not TopkLengthsPtrType.is_null:
        if per_row:
            comptime assert TopkLengthsPtrType.dtype == DType.int32
            var lengths = ctx.enqueue_create_buffer[.int32](rows)
            ctx.enqueue_function[_mla_split_row_lengths_kernel](
                lengths.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                rebind[MutPointer[Int32, MutAnyOrigin]](
                    as_optional_reg(topk_lengths).value()
                ),
                input_row_offsets.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutAnyOrigin](),
                Int32(first_row),
                Int32(rows),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=max(1, ceildiv(rows, _MLA_SPLIT_ROW_THREADS)),
                    block_dim=_MLA_SPLIT_ROW_THREADS,
                ),
            )
            var view_lengths = rebind[TopkLengthsPtrType](
                NonNullPointer[.int32](lengths)
            )
            return (view_lengths, Optional(lengths^))
    return (
        _mla_split_offset_pointer[TopkLengthsPtrType](
            topk_lengths, first_token
        ),
        None,
    )


@fieldwise_init
struct _MLASplitView[
    collection_t: KVCollectionT & Deinitable,
    TopkLengthsPtrType: OptionalPointer,
](Movable):
    """One split view's operands, its rows of the KV collection, and the
    buffers they point into, which live as long as this value."""

    var collection: Self.collection_t

    @__allow_legacy_any_origin_fields
    var row_offsets: MutPointer[UInt32, MutAnyOrigin]

    @__allow_legacy_any_origin_fields
    var scalar_args: MutPointer[Int64, MutAnyOrigin]
    var num_partitions: Optional[Int]

    @__allow_legacy_any_origin_fields
    var d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]]

    @__allow_legacy_any_origin_fields
    var prefill_d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]]
    var topk_lengths: Self.TopkLengthsPtrType

    @__allow_legacy_any_origin_fields
    var plan_row_offsets: MutPointer[UInt32, MutAnyOrigin]

    @__allow_legacy_any_origin_fields
    var plan_cache_offsets: ImmPointer[UInt32, ImmAnyOrigin]
    var plan_rows: Int
    var _rebased: Optional[DeviceBuffer[.uint32]]
    var _scalar_args: Optional[DeviceBuffer[.int64]]
    var _row_lengths: Optional[DeviceBuffer[.int32]]
    var _plan: Optional[_MLASplitPrefillPlan]


def _mla_split_view[
    collection_t: KVCollectionT & Deinitable,
    TopkLengthsPtrType: OptionalPointer,
    //,
    *,
    num_heads: Int,
    sparse_mla: Bool,
](
    view: SplitView,
    kv_collection: collection_t,
    layer_idx: UInt32,
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    buffer_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    cache_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    buffer_length: Int,
    num_partitions_in: Optional[Int],
    decode_num_partitions: Optional[Int],
    d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]],
    prefill_d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]],
    indices_stride: Int,
    topk_lengths: TopkLengthsPtrType,
    ctx: DeviceContext,
) raises -> _MLASplitView[collection_t, TopkLengthsPtrType]:
    """Returns one view's operands for a combined MLA op's self-call; both
    arms build their views here so they cannot drift apart."""

    comptime assert (
        MIXED_STEP_DECODE_WIDTH == MLA_DECODE_MAX_SEQ_LEN
    ), "the split's decode class and the route's fold cap must agree"
    var view_collection = kv_collection.rows_view(
        view.first_row,
        view.rows,
        UInt32(view.max_q_len),
        UInt32(view.max_cache_len),
    )
    var batch = Int(input_row_offsets.dim[0]()) - 1
    var row_offsets, rebased = _mla_split_row_offsets(
        input_row_offsets, view, batch, ctx
    )
    var scalar_args, scalar_args_owned = _mla_split_dispatch_args(
        scalar_args_buf, view, ctx
    )

    # The self-call's route decides the length form; ask it, not the view.
    var view_topk_lengths, row_lengths = _mla_split_topk_lengths(
        topk_lengths,
        input_row_offsets,
        view.first_row,
        view.rows,
        view.first_token,
        per_row=_mla_split_reads_lengths_per_row[
            collection_t.CacheType.dtype, num_heads, sparse_mla
        ](view.max_q_len),
        ctx=ctx,
    )

    # The whole-batch plan describes rows this view does not hold, so a view
    # that takes the prefill branch plans its own rows.
    var plan: Optional[_MLASplitPrefillPlan] = None
    var plan_row_offsets = (
        buffer_row_offsets.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var plan_cache_offsets = cache_offsets.unsafe_ptr().unsafe_origin_cast[
        ImmAnyOrigin
    ]()
    var plan_rows = batch + 1
    comptime if not sparse_mla:
        if not mla_graph_takes_decode_branch[
            collection_t.CacheType.dtype, num_heads
        ](view.max_q_len):
            var view_plan = _mla_split_prefill_plan(
                TileTensor(row_offsets, row_major(view.rows + 1)),
                view_collection.get_key_cache(Int(layer_idx)),
                buffer_length,
                ctx,
            )
            var plan_pointers = view_plan.pointers()
            plan_row_offsets = plan_pointers[0]
            plan_cache_offsets = (
                plan_pointers[1]
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmAnyOrigin]()
            )
            plan_rows = view.rows + 1
            plan = view_plan^

    return _MLASplitView[collection_t, TopkLengthsPtrType](
        collection=view_collection,
        row_offsets=row_offsets,
        scalar_args=scalar_args,
        num_partitions=_mla_split_partitions(
            view, num_partitions_in, decode_num_partitions
        ),
        d_indices=_mla_split_indices(
            d_indices, view.first_token * indices_stride
        ),
        prefill_d_indices=_mla_split_indices(
            prefill_d_indices, view.first_token * indices_stride
        ),
        topk_lengths=view_topk_lengths,
        plan_row_offsets=plan_row_offsets,
        plan_cache_offsets=plan_cache_offsets,
        plan_rows=plan_rows,
        _rebased=rebased^,
        _scalar_args=scalar_args_owned^,
        _row_lengths=row_lengths^,
        _plan=plan^,
    )


@inline(.always)
def mla_prefill_decode_graph_bf16[
    collection_t: KVCollectionT & Deinitable,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[DType.bfloat16, width],
    //,
    mask_str: StaticString,
    sparse_mla: Bool = False,
    sparse_indices_stride: Int = 0,
    # Whether the sparse indices are paged physical rows rather than token
    # positions; see `flare_mla_decoding`.
    physical_indices: Bool = True,
    # How the sparse index producer packs each row; see flare_mla_decoding.
    sparse_row: SparseRowLayout = SparseRowLayout(),
    # Presence of `attn_sink_ptr` / `topk_lengths` + `extra_topk_lengths`
    # (inferred from those arguments).
    AttnSinkPtrType: OptionalPointer = NullPointer[DType.float32],
    TopkLengthsPtrType: OptionalPointer = NullPointer[DType.int32],
    nvfp4_convert_ratio: Int = 0,
    nvfp4_convert_max_rows: Int = 0,
    # Presence of `output_gate` (inferred from its type); see the docstring.
    OutputGatePtrType: OptionalPointer = NullPointer[DType.bfloat16],
    # Whether the sparse index rows are causal windows, which the prefill
    # branch's packed-window kernel needs; see `MLAGraphKernels.sparse_prefill`.
    index_is_window: Bool = False,
    # Presence of the SSMax operands (inferred from them): `q` is unscaled and
    # the op applies SSMax itself, in the decode branch's absorbed-query launch
    # or in a scale pass before any other branch.
    SsmaxPtrType: OptionalPointer = NullPointer[DType.bfloat16],
    *,
    # Selects the vendor's kernels; see `MLAGraphKernels`.
    kernels: MLAGraphKernels,
    allow_split: Bool = True,
    kv_norm_multiply_before_cast: Bool = False,
](
    output: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    q: TileTensor[.bfloat16, address_space=.generic, ...],
    input_row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[_, address_space=.generic, ...],
    kv_norm_gamma: TileTensor[_, address_space=.generic, ...],
    kv_collection: collection_t,
    layer_idx: UInt32,
    scale: Float32,
    epsilon: Float32,
    buffer_row_offsets: TileTensor[
        mut=False, .uint32, address_space=.generic, ...
    ],
    cache_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    buffer_length: Int,
    max_seq_len: Int,
    w_k: TileTensor[.bfloat16, address_space=.generic, ...],
    w_uk: TileTensor[.bfloat16, address_space=.generic, ...],
    w_uv: TileTensor[.bfloat16, address_space=.generic, ...],
    scalar_args_buf: TileTensor[.int64, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    ctx: DeviceContext,
    d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    indices_stride: Int = 0,
    topk_lengths: TopkLengthsPtrType = null_pointer[TopkLengthsPtrType](),
    attn_sink_ptr: AttnSinkPtrType = null_pointer[AttnSinkPtrType](),
    # Capturable-graph scalar forwarded from the MoGG op input list.
    num_partitions_in: Optional[Int] = None,
    prefill_d_indices: OptionalReg[MutPointer[Int32, MutAnyOrigin]] = None,
    selection_lag: Int = 0,
    mixed_split: Optional[MixedSplit] = None,
    decode_num_partitions: Optional[Int] = None,
    # Whether this launch belongs to the row-invariant pin's verify, whose count
    # the capture key needs; see `_mla_decode_split`.
    row_invariant_verify: Bool = False,
    # Optional `[seq_len, num_heads * v_head_dim]` per-token output gate, which
    # replaces the caller's separate `output * sigmoid(gate)` pass. See the
    # docstring.
    output_gate: OutputGatePtrType = null_pointer[OutputGatePtrType](),
    output_gate_row_stride: Int = 0,
    # SSMax operands, bf16: each row's `log(pos + 1)` `[rows]` and each head's
    # scale and bias `[heads]`. See the docstring.
    ssmax_log: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_s: SsmaxPtrType = null_pointer[SsmaxPtrType](),
    ssmax_b: SsmaxPtrType = null_pointer[SsmaxPtrType](),
) raises:
    """BF16 MLA prefill/decode graph.

    Dispatches to prefill or decode based on max sequence length in the batch.

    Parameters:
        collection_t: Type of the KV collection (inferred).
        KVInputFnType: Type of the closure that loads the KV latent
            values (inferred).
        mask_str: Mask variant.
        sparse_mla: Whether to use sparse MLA (defaults to False).
        sparse_indices_stride: Row stride of the sparse decode index buffer
            (defaults to 0).
        physical_indices: Whether `d_indices` holds paged physical rows rather
            than token positions for the decode branch (defaults to True); see
            `flare_mla_decoding` and `prefill_d_indices`.
        sparse_row: How the sparse index producer packs each row, which
            bounds each decode row by its valid length (defaults to plain
            top-k).
        AttnSinkPtrType: `OptionalPointer` type of `attn_sink_ptr`
            (inferred, defaults to `NullPointer`).
        TopkLengthsPtrType: `OptionalPointer` type of `topk_lengths` and
            `extra_topk_lengths` (inferred, defaults to `NullPointer`).
        nvfp4_convert_ratio: Most context rows per query token at which
            sparse prefill over an NVFP4 cache converts the context to FP8
            once (defaults to 0, never); see `nvfp4_prefill_converts_once`.
        nvfp4_convert_max_rows: Most rows that conversion may allocate
            (defaults to 0).
        OutputGatePtrType: `OptionalPointer` type of `output_gate` (inferred,
            defaults to `NullPointer`); a null type applies no gate.
        index_is_window: Whether the sparse index rows are causal windows,
            which the prefill branch's packed-window kernel needs (defaults to
            False); see `MLAGraphKernels.sparse_prefill`.
        SsmaxPtrType: `OptionalPointer` type of the SSMax operands (inferred,
            defaults to `NullPointer`). When set, `q` is the unscaled query:
            the decode branch applies SSMax in its absorbed-query launch, and
            any other branch runs on `bf16(q * factor)` from a scale pass.
        kernels: The vendor's MLA graph kernels; see `MLAGraphKernels`.
        allow_split: Whether a passed `mixed_split` may run as two
            self-calls (defaults to True); the per-view calls pass False.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm applies
            `gamma` in float32 and rounds once, rather than rounding before
            `gamma` (defaults to False).

    Args:
        output: Output tensor of shape [tot_seq_len, num_heads, v_head_dim].
        q: Combined query tensor containing both nope and rope parts. Shape:
            [tot_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim].
        input_row_offsets: Indicates where each request starts and ends in
            `q`. Shape: [num_batches + 1].
        freqs_cis: Precomputed RoPE frequency values for rotary position
            embeddings. Shape: [max_seq_len, qk_rope_head_dim].
        kv_norm_gamma: RMSNorm gamma weights for normalizing the KV cache.
            Shape: [kv_lora_rank].
        kv_collection: Paged KV Cache object.
        layer_idx: Layer index.
        scale: Scale for the attention calculation.
        epsilon: Small constant for numerical stability in RMSNorm.
        buffer_row_offsets: Indicates where each request's KV latent values
            should be stored in the contiguous K buffer. This is a 1D tensor
            of shape [num_batches + 1].
        cache_offsets: Indicates the starting token position in the KV cache
            from which to copy KV latent values for each request. This is a 1D
            tensor of shape [num_batches + 1].
        buffer_length: The total number of tokens in the KV cache. Scalar.
        max_seq_len: Maximum sequence length in the batch, used to select
            prefill versus decode.
        w_k: Weight matrix for up-projecting the latent cache to full K. Shape:
            [num_heads * qk_nope_head_dim, kv_latent_dim].
        w_uk: Weight matrix for projecting the non-rope part of each query head
            to KV latent space. Shape: [num_heads, kv_latent_dim,
            qk_nope_head_dim].
        w_uv: Weight matrix for projecting the output of the attention back to
            each head's original space. Shape: [num_heads, v_head_dim,
            kv_latent_dim].
        scalar_args_buf: Packed MLA dispatch metadata buffer.
        kv_input_fn: Closure that loads the KV latent values. Shape:
            [tot_seq_len, cache_head_dim]. Where cache_head_dim = kv_lora_rank
            + qk_rope_head_dim. It runs on the device, so it must copy what
            it captures.
        ctx: Device context.
        d_indices: Optional device pointer to packed int32 physical KV row
            indices for sparse decode (defaults to None).
        indices_stride: Stride between batch rows in `d_indices` (defaults
            to 0).
        topk_lengths: Optional per-batch valid top-k counts (defaults to
            None).
        attn_sink_ptr: Optional per-batch attention sink weights (defaults
            to None).
        num_partitions_in: Capturable-graph num_partitions override (defaults
            to None).
        prefill_d_indices: Paged physical rows the sparse prefill branch
            gathers in place of `d_indices` (defaults to None, meaning
            `d_indices`). Required without `physical_indices`, since only
            the decode kernels decode token positions.
        selection_lag: Positions between the token each sparse row was
            computed for and the token that reads it; read by the decode
            branch only.
        mixed_split: The validated split of the batch into a decode and a
            prefill view (defaults to None, one whole-batch route); the
            caller checks the record against the batch before passing one.
        decode_num_partitions: The decode view's split-K count, overriding
            the heuristic for that view only (defaults to None).
        row_invariant_verify: Whether this launch is the row-invariant pin's
            own verify; forwarded to the decode branch, see
            `_mla_decode_split`.
        output_gate: Optional bfloat16 `[seq_len, num_heads * v_head_dim]`
            per-token output gate, row-strided by `output_gate_row_stride`.
            The decode branch applies it inside the `w_uv` projection's store,
            so a caller that would otherwise run `output * sigmoid(gate)`
            saves that launch. The prefill branch has no such store, so it
            falls back to one gated pass, which keeps the result identical at
            every row count. Null applies no gate.
        output_gate_row_stride: Row stride of `output_gate`, in elements.
        ssmax_log: Each row's `log(pos + 1)` in bf16, `[tot_seq_len]`
            (defaults to null).
        ssmax_s: Each head's SSMax scale in bf16, `[num_heads]`.
        ssmax_b: Each head's SSMax bias in bf16, `[num_heads]`.
    """
    comptime assert not sparse_mla or OutputGatePtrType.is_null, (
        "the sparse MLA prefill branch ignores the output gate; gate the"
        " result in the caller instead of passing one here"
    )
    var seq_len = q.dim(0)

    if seq_len == 0:
        return

    # Two self-calls, one per view, so each view's route gate sees its own
    # max query length; refused splits fall through to the whole-batch route.
    comptime if allow_split and (
        ctx.target.is_nvidia_gpu()
        or (ctx.target.is_amd_gpu() and not sparse_mla)
    ):
        if case .some(split) = mixed_split:
            var split_pays = True
            comptime if ctx.target.is_amd_gpu():
                # Past the AMD fold's cap the decode view prefills too, over
                # the whole-batch `buffer_length`, so the split would only
                # repeat that work.
                split_pays = mla_graph_takes_decode_branch[
                    collection_t.CacheType.dtype, q.static_shape[1]
                ](split.decode_view().max_q_len)
            if (
                split_pays
                and is_packed(q)
                and is_packed(output)
                and is_packed(input_row_offsets)
            ):
                for i in range(2):
                    var view = split.tail if i == 1 else split.head
                    var args = _mla_split_view[
                        num_heads=q.static_shape[1], sparse_mla=sparse_mla
                    ](
                        view,
                        kv_collection,
                        layer_idx,
                        input_row_offsets,
                        scalar_args_buf,
                        buffer_row_offsets,
                        cache_offsets,
                        buffer_length,
                        num_partitions_in,
                        decode_num_partitions,
                        d_indices,
                        prefill_d_indices,
                        indices_stride,
                        topk_lengths,
                        ctx,
                    )
                    var view_row_offsets = TileTensor(
                        args.row_offsets, row_major(view.rows + 1)
                    )
                    var view_scalar_args = TileTensor(
                        args.scalar_args, row_major((Idx[3],))
                    )
                    var view_buffer_row_offsets = TileTensor(
                        args.plan_row_offsets, row_major(args.plan_rows)
                    )
                    var view_cache_offsets = TileTensor(
                        args.plan_cache_offsets, row_major(args.plan_rows)
                    )

                    var first_token = view.first_token

                    @inline(.always)
                    def view_kv_input_fn[
                        width: Int
                    ](coords: Coord[Int, Int]) {
                        var kv_input_fn, var first_token
                    } -> SIMD[DType.bfloat16, width]:
                        return kv_input_fn[width=width](
                            Coord(coords[0] + first_token, coords[1])
                        )

                    mla_prefill_decode_graph_bf16[
                        mask_str=mask_str,
                        sparse_mla=sparse_mla,
                        sparse_indices_stride=sparse_indices_stride,
                        physical_indices=physical_indices,
                        sparse_row=sparse_row,
                        AttnSinkPtrType=AttnSinkPtrType,
                        TopkLengthsPtrType=TopkLengthsPtrType,
                        nvfp4_convert_ratio=nvfp4_convert_ratio,
                        nvfp4_convert_max_rows=nvfp4_convert_max_rows,
                        OutputGatePtrType=OutputGatePtrType,
                        index_is_window=index_is_window,
                        kernels=kernels,
                        allow_split=False,
                        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
                    ](
                        _mla_split_token_rows(
                            output, view.first_token, view.tokens
                        ),
                        _mla_split_token_rows(q, view.first_token, view.tokens),
                        view_row_offsets,
                        freqs_cis,
                        kv_norm_gamma,
                        args.collection,
                        layer_idx,
                        scale,
                        epsilon,
                        view_buffer_row_offsets,
                        view_cache_offsets,
                        buffer_length,
                        view.max_q_len,
                        w_k,
                        w_uk,
                        w_uv,
                        view_scalar_args,
                        view_kv_input_fn,
                        ctx,
                        args.d_indices,
                        indices_stride,
                        args.topk_lengths,
                        attn_sink_ptr,
                        args.num_partitions,
                        args.prefill_d_indices,
                        selection_lag,
                        row_invariant_verify=row_invariant_verify,
                        # The view's row 0 is the gate's `first_token` row:
                        # the gate is per token of the whole batch, so a view
                        # that starts `first_token` tokens in reads its rows
                        # from the same offset. AMD takes this split on a
                        # non-sparse mixed step whenever the decode view fits
                        # the decode fold, so the fold rides it live there;
                        # test_mla_output_gate_fold.py runs a mixed step
                        # through it.
                        output_gate=_mla_split_offset_pointer(
                            output_gate,
                            first_token * output_gate_row_stride,
                        ),
                        output_gate_row_stride=output_gate_row_stride,
                        ssmax_log=_mla_split_offset_pointer(
                            ssmax_log, first_token
                        ),
                        ssmax_s=ssmax_s,
                        ssmax_b=ssmax_b,
                    )
                    _ = args^
                return

    # Only the decode branch folds SSMax; any other branch reads `q` scaled, so
    # scale it once and run the whole call again without the operands. Past
    # this point an instance with SSMax operands runs the decode branch only.
    comptime if not SsmaxPtrType.is_null:
        comptime ssmax_heads = q.static_shape[1]
        if not mla_graph_takes_decode_branch[
            collection_t.CacheType.dtype,
            ssmax_heads,
            sparse_mla,
            mla_mask_places_query_span[mask_str](),
        ](max_seq_len):
            var scaled_q = _ssmax_scale_q[ssmax_heads, q.static_shape[2]](
                q, ssmax_log, ssmax_s, ssmax_b, ctx
            )
            mla_prefill_decode_graph_bf16[
                mask_str=mask_str,
                sparse_mla=sparse_mla,
                sparse_indices_stride=sparse_indices_stride,
                physical_indices=physical_indices,
                sparse_row=sparse_row,
                AttnSinkPtrType=AttnSinkPtrType,
                TopkLengthsPtrType=TopkLengthsPtrType,
                nvfp4_convert_ratio=nvfp4_convert_ratio,
                nvfp4_convert_max_rows=nvfp4_convert_max_rows,
                OutputGatePtrType=OutputGatePtrType,
                index_is_window=index_is_window,
                kernels=kernels,
                allow_split=False,
                kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
            ](
                output,
                TileTensor(
                    scaled_q.unsafe_ptr(),
                    row_major(
                        Int(seq_len), Idx[ssmax_heads], Idx[q.static_shape[2]]
                    ),
                ),
                input_row_offsets,
                freqs_cis,
                kv_norm_gamma,
                kv_collection,
                layer_idx,
                scale,
                epsilon,
                buffer_row_offsets,
                cache_offsets,
                buffer_length,
                max_seq_len,
                w_k,
                w_uk,
                w_uv,
                scalar_args_buf,
                kv_input_fn,
                ctx,
                d_indices,
                indices_stride,
                topk_lengths,
                attn_sink_ptr,
                num_partitions_in,
                prefill_d_indices,
                selection_lag,
                decode_num_partitions=decode_num_partitions,
                row_invariant_verify=row_invariant_verify,
                output_gate=output_gate,
                output_gate_row_stride=output_gate_row_stride,
            )
            _ = scaled_q^
            return

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def decode_branch[skip_masked_tiles: Bool]() raises {imm}:
        mla_decode_branch_bf16[
            mask_str=mask_str,
            sparse_mla=sparse_mla,
            physical_indices=physical_indices,
            sparse_row=sparse_row,
            skip_masked_tiles=skip_masked_tiles,
            kernels=kernels,
            kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
        ](
            output,
            q,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            w_uk,
            w_uv,
            scalar_args_buf,
            kv_input_fn,
            ctx,
            d_indices,
            indices_stride,
            topk_lengths,
            attn_sink_ptr,
            num_partitions_in,
            selection_lag=selection_lag,
            row_invariant_verify=row_invariant_verify,
            output_gate=output_gate,
            output_gate_row_stride=output_gate_row_stride,
            ssmax_log=ssmax_log,
            ssmax_s=ssmax_s,
            ssmax_b=ssmax_b,
        )

    comptime num_heads = q.static_shape[1]
    comptime prefill_on_decode = sparse_mla and (
        mla_sparse_prefill_on_decode_kernel[
            DType.bfloat16,
            collection_t.CacheType.dtype,
            num_heads,
            cache_is_nvfp4=_mla_nvfp4_cache[collection_t.CacheType](),
        ]()
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def sparse_prefill_branch() raises {imm}:
        """Runs sparse MLA prefill on the prefill kernels."""
        # Sparse MLA prefill is implemented only for SM100; a non-SM100 build
        # that reaches this branch would instantiate tcgen05 kernels and fail
        # with an unhelpful message. Fail fast and name the real reason.
        comptime assert _is_sm10x_gpu(ctx.default_device_info), (
            "Sparse MLA prefill is implemented only for SM100 (B200). This"
            " architecture would otherwise attempt to compile SM100-only"
            " tcgen05 kernels."
        )
        # The sparse prefill kernels read a per-token top-k length and
        # branch on the sink at runtime, so hand them that form.
        var full_topk: Optional[DeviceBuffer[DType.int32]] = None
        var prefill_topk_lengths = _mla_sparse_prefill_topk_lengths[
            collection_t.CacheType
        ](ctx, Int(seq_len), sparse_indices_stride, topk_lengths, full_topk)
        # Sparse MLA prefill keeps the BF16-cache kernel; every FP8-shaped
        # cache prefills on the sparse decode kernel instead.
        mla_prefill_branch_sparse_bf16[
            indices_stride=sparse_indices_stride,
            nvfp4_convert_ratio=nvfp4_convert_ratio,
            nvfp4_convert_max_rows=nvfp4_convert_max_rows,
            AttnSinkPtrType=AttnSinkPtrType,
            index_is_window=index_is_window,
            kernels=kernels,
            kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
        ](
            output,
            q,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            w_uk,
            w_uv,
            kv_input_fn,
            ctx,
            _sparse_prefill_rows[physical_indices](
                d_indices, prefill_d_indices
            ),
            prefill_topk_lengths,
            attn_sink_ptr,
        )
        _ = full_topk^

    # The fold runs in the cache dtype (the decode branch quantizes Q to
    # `collection_t.CacheType.dtype`), so the decode-vs-prefill threshold keys on
    # the cache dtype, not the BF16 compute dtype: an FP8 cache with
    # num_heads<=AMD_MLA_DECODE_FOLD_MAX_NUM_HEADS routes S>1 to the decode fold
    # (prefill can't serve MTP); a BF16 cache or num_heads>16 returns 1 and routes
    # S>1 to prefill (no large-head decode fold exists), as does AMD sparse at
    # any head count -- its decode arm gathers one slot per row of `q` and is
    # correct only at S=1. Mirrors `mla_prefill_decode_graph_fp8`.
    if mla_graph_takes_decode_branch[
        collection_t.CacheType.dtype,
        num_heads,
        sparse_mla,
        mla_mask_places_query_span[mask_str](),
    ](max_seq_len):
        decode_branch[skip_masked_tiles=False]()
        return

    comptime if prefill_on_decode:
        # A packed cache that can convert its context once (few context rows
        # per query token) runs the converted FP8 copy through the sparse
        # prefill branch; one that cannot runs the direct gather over the
        # packed rows and scales.
        comptime if _mla_nvfp4_prefill_can_convert[
            collection_t.CacheType, sparse_indices_stride, nvfp4_convert_ratio
        ]():
            if _mla_nvfp4_prefill_converts_once[
                sparse_indices_stride,
                nvfp4_convert_ratio,
                nvfp4_convert_max_rows,
            ](kv_collection, layer_idx, input_row_offsets, Int(seq_len)):
                sparse_prefill_branch()
                return
        decode_branch[skip_masked_tiles=True]()
    elif sparse_mla:
        sparse_prefill_branch()
    else:
        # Dense prefill for NON-sparse MLA only. Sparse MLA (both bf16 and
        # fp8 caches) is handled by the sparse branch above.
        mla_prefill_branch_bf16[
            mask_str=mask_str,
            OutputGatePtrType=OutputGatePtrType,
            kernels=kernels,
        ](
            output,
            q,
            input_row_offsets,
            freqs_cis,
            kv_norm_gamma,
            kv_collection,
            layer_idx,
            scale,
            epsilon,
            buffer_row_offsets,
            cache_offsets,
            buffer_length,
            w_k,
            w_uv,
            kv_input_fn,
            ctx,
            output_gate=output_gate,
            output_gate_row_stride=output_gate_row_stride,
        )
