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
"""SM100 (Blackwell) MLA prefill kernels.

Provides dense and sparse multi-latent attention (MLA) prefill entry points
for NVIDIA SM100 GPUs, including the generic (non-blockscale), blockwise-scale,
and sparse (with optional FP8 KV cache) variants.
"""


from kv_cache.types import KVCacheT
from nn.attention.mha_operand import MHAOperand
from nn.attention.mha_utils import MHAConfig, OptionallyStaticInt
from nn.attention.mha_mask import MHAMask
from max.gpu.host import DeviceContext
from layout import TileTensor
from .mla_prefill_generic import mla_sm100_prefill_generic
from .mla_prefill_blockscale import mla_sm100_prefill_blockscale
from .mla_prefill_sparse_utils import MLASparseConfig
from .mla_prefill_sparse import mla_prefill_sparse


@inline(.always)
def mla_sm100_prefill[
    output_type: DType,
    q_type: DType,
    KVType: MHAOperand,
    VType: MHAOperand,
    KRopeType: MHAOperand,
    MaskType: MHAMask,
    MaxPromptLenType: OptionallyStaticInt,
    //,
    config: MHAConfig,
    group: Int,
    q_depth: Int,
    cache_depth: Int,
    _ndbuffer_mha_operand: Bool,
    blockwise_scale: Int = 0,
    # -1 => V width == nope width (DeepSeek); resolved in `MLAConfig.__init__`.
    v_depth: Int = -1,
](
    output: TileTensor[output_type, address_space=.generic, ...],
    q: TileTensor[q_type, address_space=.generic, ...],
    k: KVType,
    v: VType,
    k_rope: KRopeType,
    mask_functor: MaskType,
    valid_length: TileTensor[.uint32, address_space=.generic, ...],
    max_prompt_len: MaxPromptLenType,
    scale: Float32,
    batch_size: Int,
    ctx: DeviceContext,
) raises:
    """Dense MLA prefill dispatcher for SM100 (Blackwell).

    Routes to ``mla_sm100_prefill_generic`` when ``blockwise_scale`` is zero
    and the query, key, value, and rope dtypes all match, otherwise routes
    to ``mla_sm100_prefill_blockscale``. Asserts that the output is BF16 and
    that the key and value share an element dtype.

    Parameters:
        output_type: Output element type (must be ``DType.bfloat16``).
        q_type: Query element type.
        KVType: Key operand type (an ``MHAOperand``).
        VType: Value operand type (an ``MHAOperand``).
        KRopeType: Rope key operand type (an ``MHAOperand``).
        MaskType: Attention mask functor type (an ``MHAMask``).
        MaxPromptLenType: Maximum prompt length type (an
            ``OptionallyStaticInt``).
        config: MHA configuration struct.
        group: Number of query heads per KV head (GQA group size).
        q_depth: Per-head query depth.
        cache_depth: Per-head KV cache depth.
        _ndbuffer_mha_operand: Whether operands are ND buffers.
        blockwise_scale: Blockwise quantization scale size; zero disables
            blockwise scaling and selects the generic path.
        v_depth: Per-head value depth; ``-1`` resolves to the nope width
            (DeepSeek convention) inside ``MLAConfig.__init__``.

    Args:
        output: Output tile tensor with shape
            ``[total_q_tokens, num_q_heads, v_depth]``.
        q: Query tile tensor.
        k: Key operand.
        v: Value operand.
        k_rope: Rope-applied key operand.
        mask_functor: Attention mask functor.
        valid_length: Per-sequence valid lengths (uint32).
        max_prompt_len: Maximum prompt length (static or dynamic).
        scale: Softmax scale.
        batch_size: Number of sequences in the batch.
        ctx: GPU device context.
    """
    comptime assert (
        output_type == .bfloat16
    ), "Only support bfloat16 output for SM100 MLA prefill"
    comptime assert (
        KVType.dtype == VType.dtype
    ), "k and v must share an element dtype for SM100 MLA prefill"

    comptime if blockwise_scale == 0 and (
        KRopeType.dtype == KVType.dtype == q.dtype
    ):
        comptime assert (
            blockwise_scale == 0
        ), "blockwise_scale is not supported for generic MLA prefill"
        mla_sm100_prefill_generic[
            config=config,
            group=Int(group),
            q_depth=q_depth,
            cache_depth=cache_depth,
            _ndbuffer_mha_operand=_ndbuffer_mha_operand,
            v_depth=v_depth,
        ](
            output,
            q,
            k,
            v,
            k_rope,
            mask_functor,
            valid_length,
            max_prompt_len,
            scale,
            batch_size,
            ctx,
        )
    else:
        mla_sm100_prefill_blockscale[
            config=config,
            group=Int(group),
            q_depth=q_depth,
            cache_depth=cache_depth,
            _ndbuffer_mha_operand=_ndbuffer_mha_operand,
            blockwise_scale=blockwise_scale,
            v_depth=v_depth,
        ](
            output,
            q,
            k,
            v,
            k_rope,
            mask_functor,
            valid_length,
            max_prompt_len,
            scale,
            batch_size,
            ctx,
        )


@inline(.always)
def mla_sm100_prefill_sparse[
    output_type: DType,
    q_type: DType,
    cache_t: KVCacheT,
    //,
    num_q_heads: Int,
    qk_depth: Int,
    v_depth: Int,
    indices_stride: Int,
](
    output: TileTensor[output_type, address_space=.generic, ...],
    q: TileTensor[q_type, address_space=.generic, ...],
    kv_cache: cache_t,
    indices: TileTensor[.uint32, address_space=.generic, ...],
    topk_lengths: TileTensor[.uint32, address_space=.generic, ...],
    attn_sink_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    scale: Float32,
    ctx: DeviceContext,
) raises:
    """Sparse MLA prefill (DSv3.2 absorbed shape, BF16, SM100).

    Thin wrapper around ``mla_prefill_sparse`` that builds the
    ``MLASparseConfig`` from the passed dimensions so callers don't have to
    reach into the kernel's config type. The kernel targets the DSv3.2
    absorbed/latent shape and comptime-asserts ``qk_depth==576``,
    ``num_q_heads`` is 128 or 64, and ``num_kv_heads==1``, plus equal
    output/query bit-width. ``v_depth`` is assumed to be 512 (=
    ``kv_lora_rank``) by that shape but is not asserted.

    Parameters:
        output_type: Output element type (must be the same width as
            ``q_type``; the kernel asserts this).
        q_type: Query element type (BF16 in the supported DSv3.2 shape).
        cache_t: KV cache type (typically a paged MLA cache obtained from
            ``kv_collection.get_key_cache(layer_idx)``).
        num_q_heads: Number of query heads (asserted to be 128 or 64).
        qk_depth: Per-head Q/K depth (must be 576 = ``kv_lora_rank(512) +
            qk_rope_head_dim(64)``).
        v_depth: Per-head V depth (512 = ``kv_lora_rank`` for the DSv3.2
            absorbed shape; not asserted).
        indices_stride: Per-query indices buffer stride (= the indexer's
            ``index_topk``). Also used as the runtime ``indices_stride`` to
            the kernel.

    Args:
        output: Output tile tensor with shape
            ``[total_q_tokens, num_q_heads, v_depth]``.
        q: Query tile tensor with shape
            ``[total_q_tokens, num_q_heads, qk_depth]``.
        kv_cache: Paged MLA KV cache for the current layer.
        indices: Per-query gather4 indices, encoded as
            ``Int32(physical_block_id * page_size + token_offset_within_page)``
            (reinterpreted via the ``uint32`` tile-tensor view; ``-1``-bit-pattern
            sentinels are masked out by the kernel's k-valid producer).
        topk_lengths: Per-query effective top-k count (``[total_q_tokens]``).
        attn_sink_ptr: Optional attention sink (one ``Float32`` per query head).
            Pass `None` to skip the sink term in the softmax epilogue.
        scale: Softmax scale (``1 / sqrt(qk_nope_head_dim + qk_rope_head_dim) *
            mscale^2``; for DSv3.2 with mscale=1, ``1 / sqrt(192)``).
        ctx: GPU device context.
    """
    # head128 uses 2SM (cta_group=2, B_TOPK=128); head64 uses single-CTA WS
    # (cta_group=1, B_TOPK=64), which fits SMEM where a 2SM split would not.
    comptime cta_group = 2 if num_q_heads == 128 else 1
    comptime b_topk = 128 if num_q_heads == 128 else 64
    comptime config = MLASparseConfig[
        q_type, b_topk_=b_topk, cta_group_=cta_group
    ](
        num_q_heads=num_q_heads,
        num_kv_heads=1,
        qk_depth=qk_depth,
        v_depth=v_depth,
        indices_stride=indices_stride,
        group=num_q_heads,
    )
    mla_prefill_sparse[
        config=config,
        group=num_q_heads,
        q_depth=qk_depth,
    ](
        output,
        q,
        kv_cache,
        indices,
        topk_lengths,
        attn_sink_ptr,
        scale,
        Int32(indices_stride),
        ctx,
    )


@inline(.always)
def mla_sm100_prefill_sparse_window[
    output_type: DType,
    q_type: DType,
    cache_t: KVCacheT,
    //,
    num_q_heads: Int,
    qk_depth: Int,
    v_depth: Int,
    window: Int,
](
    output: TileTensor[output_type, address_space=.generic, ...],
    q: TileTensor[q_type, address_space=.generic, ...],
    kv_cache: cache_t,
    indices: TileTensor[.uint32, address_space=.generic, ...],
    topk_lengths: TileTensor[.uint32, address_space=.generic, ...],
    attn_sink_ptr: Optional[ImmPointer[Float32, ImmAnyOrigin]],
    scale: Float32,
    input_row_offsets: Optional[ImmPointer[UInt32, ImmAnyOrigin]],
    num_seqs: Int,
    ctx: DeviceContext,
) raises:
    """Sparse MLA prefill of a sliding-window layer (BF16, SM100).

    Like `mla_sm100_prefill_sparse`, for a layer whose index row of token `t`
    is its causal window: the cache positions `max(t - window + 1, 0) .. t`
    in order, valid entries first and `-1` after them, as the decode kernels
    read it (`SparseRowLayout`). Consecutive tokens' windows share all but a
    few keys, so a CTA pair packs `128 / num_q_heads` consecutive tokens of
    one sequence into one 128-row MMA tile and gathers their
    `window + tokens - 1` distinct keys once, instead of padding each token's
    `num_q_heads` rows to a 64-row tile. Row `r` of the tile masks the keys
    outside its own token's window. At 16 heads this is 8 tokens a pair.

    Parameters:
        output_type: Output element type (the width of `q_type`).
        q_type: Query element type (BF16).
        cache_t: Paged MLA KV cache type.
        num_q_heads: Heads per rank. Only 16 is covered by the tests.
        qk_depth: Per-head Q/K depth (576).
        v_depth: Per-head V depth (512).
        window: Keys a token reads, a multiple of 128 (512 for Hy4).

    Args:
        output: `[total_q_tokens, num_q_heads, v_depth]`.
        q: `[total_q_tokens, num_q_heads, qk_depth]`.
        kv_cache: Paged MLA KV cache for the current layer.
        indices: `[total_q_tokens, window]` physical rows, as in
            `mla_sm100_prefill_sparse`. Row `t` must be the window described
            above: the kernel reads one row per slice of tokens and the own
            key of each row after it, and takes a token's position from the
            cache length, so a row with any other layout gives wrong output.
        topk_lengths: Ignored. The kernel derives each row's valid count from
            its position.
        attn_sink_ptr: Optional per-head attention sink, `num_q_heads` floats.
        scale: Softmax scale.
        input_row_offsets: Query row offsets of the batch, `num_seqs + 1`
            entries. A slice of tokens never crosses a sequence.
        num_seqs: Sequences in the batch.
        ctx: GPU device context.
    """
    comptime assert num_q_heads == 16, "only the 16-head window layer is tested"
    comptime config = MLASparseConfig[q_type, b_topk_=128, cta_group_=2](
        num_q_heads=num_q_heads,
        num_kv_heads=1,
        qk_depth=qk_depth,
        v_depth=v_depth,
        indices_stride=window,
        group=num_q_heads,
        pack=128 // num_q_heads,
    )
    mla_prefill_sparse[
        config=config,
        group=num_q_heads,
        q_depth=qk_depth,
    ](
        output,
        q,
        kv_cache,
        indices,
        topk_lengths,
        attn_sink_ptr,
        scale,
        Int32(window),
        ctx,
        input_row_offsets,
        num_seqs,
    )
