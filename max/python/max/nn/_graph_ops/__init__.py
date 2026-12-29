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
"""Helper functions for wrapping custom kv cache/attention related ops."""

from __future__ import annotations

import functools
import math
import os
from collections.abc import (
    Callable,
    Mapping,
    MutableMapping,
    MutableSequence,
    Sequence,
)
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, ParamSpec, TypeVar, cast, overload

import numpy as np
from max._core.dialects import builtin, kgen, mo
from max.driver import (
    Device,
    accelerator_api,
    accelerator_architecture_name,
    accelerator_count,
)
from max.dtype import DType
from max.graph import (
    AlgebraicDim,
    BufferType,
    BufferValue,
    BufferValueLike,
    DeviceKind,
    DeviceRef,
    Dim,
    DimLike,
    Graph,
    StaticDim,
    TensorType,
    TensorValue,
    TensorValueLike,
    Type,
    Value,
    ops,
)
from max.graph.ops import assert_same_device
from max.graph.ops.quantized import repack_gguf_quantized_weights
from max.graph.ops.rms_norm import _float32_attr
from max.graph.quantization import QuantizationConfig, QuantizationEncoding
from max.nn._request_pools import PoolRows
from max.nn.activation import GatedActivation
from max.nn.attention_mask import AttentionMaskVariant, MHAMaskVariant
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    KVCacheParams,
    MHAKVCacheParams,
    PagedCacheValues,
)
from max.nn.kv_cache.input_types import MIXED_STEP_SPLIT_SIZE
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    WeightScaleSpec,
)

# Elements sharing one MX block scale, matching `MXFP8_SF_VECTOR_SIZE` /
# `MXFP4_SF_VECTOR_SIZE` in `linalg` and the `sf_vector_size=32` the MX
# quantize wrappers take.
_MX_SF_VECTOR_SIZE = 32

_MHA_MASK_VARIANT_TO_ATTENTION_MASK = {
    MHAMaskVariant.CAUSAL_MASK: AttentionMaskVariant.CAUSAL_MASK,
    MHAMaskVariant.NULL_MASK: AttentionMaskVariant.NULL_MASK,
    MHAMaskVariant.CHUNKED_CAUSAL_MASK: (
        AttentionMaskVariant.CHUNKED_CAUSAL_MASK
    ),
    MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK: (
        AttentionMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
    ),
    MHAMaskVariant.SLIDING_WINDOW_NONCAUSAL_MASK: (
        AttentionMaskVariant.SLIDING_WINDOW_NONCAUSAL_MASK
    ),
    MHAMaskVariant.SLIDING_WINDOW_BAND_MASK: (
        AttentionMaskVariant.SLIDING_WINDOW_BAND_MASK
    ),
}

KEY_CACHE_INDEX = 0
VALUE_CACHE_INDEX = 1

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _rejects_split_head_dims(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Makes ``fn`` raise for a cache with split key and value widths.

    That is a cache, or cache params, whose rows pack a key and a value of
    different widths.

    Every op ``fn`` emits finds its K and V from a one-plane cache by inferring
    MLA, so it would read such a cache wrong rather than fail. The params are
    checked too, since a collection built field by field can drop its marker.
    """

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        for value in (*args, *kwargs.values()):
            if (
                isinstance(value, KVCacheInputsPerDevice)
                and value.split_head_dims is not None
            ) or (
                isinstance(value, KVCacheParams) and value.has_split_head_dims
            ):
                raise ValueError(
                    f"{fn.__name__} does not read a KV cache whose key and"
                    " value head dims differ."
                )
        return fn(*args, **kwargs)

    return wrapper


def _check_dtype(expected: DType, **tensors: TensorValue | BufferValue) -> None:
    """Raises ``ValueError`` if a tensor kwarg has the wrong dtype.

    Note: The kwarg names are used in the error message, so naming matters.
    """
    for name, t in tensors.items():
        if t.dtype != expected:
            raise ValueError(
                f"expected {name} to have dtype {expected.name}, was {t.dtype}"
            )


def _check_rank(expected: int, **tensors: TensorValue | BufferValue) -> None:
    """Raises ``ValueError`` if a tensor kwarg has the wrong rank.

    Note: The kwarg names are used in the error message, so naming matters.
    """
    for name, t in tensors.items():
        if t.rank != expected:
            raise ValueError(
                f"expected {name} to have rank {expected}, was {t.rank}"
            )


def _check_same_dtype(**tensors: TensorValue | BufferValue) -> None:
    """Raises ``ValueError`` unless all tensor kwargs share one dtype.

    Note: The kwarg names are used in the error message, so naming matters.
    """
    first_name, first = next(iter(tensors.items()))
    for name, t in list(tensors.items())[1:]:
        if t.dtype != first.dtype:
            raise ValueError(
                f"expected {first_name} and {name} to have the same dtype, "
                f"but got {first.dtype} and {t.dtype}, respectively."
            )


def _check_same_device(**tensors: TensorValue | BufferValue) -> None:
    """Raises ``ValueError`` unless all tensor kwargs share one device.

    Note: The kwarg names are used in the error message, so naming matters.
    """
    first_name, first = next(iter(tensors.items()))
    for name, t in list(tensors.items())[1:]:
        if t.device != first.device:
            raise ValueError(
                f"expected {first_name} and {name} to have the same device, "
                f"but got {first.device} and {t.device}, respectively."
            )


def _check_scale_operands(op: str, kv_collection: PagedCacheValues) -> None:
    """Raises ``ValueError`` unless the collection has all its scale operands.

    The flattened collection drops the scales unless all three are set, which
    would give a ``.scaled`` op too few operands.
    """
    if (
        kv_collection.kv_scales is None
        or kv_collection.scales_page_stride is None
        or kv_collection.scales_lookup_table is None
    ):
        raise ValueError(
            f"{op} needs the scale operands of a scaled quantized KV cache"
        )


def _mask_str(mask_variant: MHAMaskVariant) -> str:
    return _MHA_MASK_VARIANT_TO_ATTENTION_MASK[mask_variant].value


def _mha_parameters(
    mask_variant: MHAMaskVariant,
    *,
    local_window_size: int | None = None,
) -> dict[str, int | str | DType]:
    parameters: dict[str, int | str | DType] = {
        "mask_str": _mask_str(mask_variant)
    }
    if local_window_size is not None:
        parameters["local_window_size"] = local_window_size
    return parameters


def ceildiv(n: Dim, d: Dim) -> Dim:
    """Ceiling division.

    Args:
        n: The numerator.
        d: The denominator.

    Returns:
        The ceiling of dividing n by d.
    """
    return (n + d - 1) // d


@_rejects_split_head_dims
def fused_qkv_padded_matmul(
    kv_params: KVCacheParams,
    input: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    valid_lengths: TensorValue,
    n_heads: int,
) -> TensorValue:
    """Computes fused query, key, and value projections with padded input.

    This is for non-ragged (padded batch) inputs where sequences may have
    different actual lengths but are padded to a uniform shape.

    Args:
        kv_params: KV cache parameters.
        input: Input tensor with shape [batch_size, seq_len, hidden_dim].
        wqkv: Weight tensor for Q, K, V projections.
        kv_collection: Paged KV cache collection.
        layer_idx: Layer index for cache lookup (must be uint32).
        valid_lengths: Buffer of shape [batch] containing the valid length for each
            sequence (must be uint32). K and V are only written to cache for
            positions within these lengths.
        n_heads: Number of attention heads.

    Returns:
        Query projections tensor. K and V projections are written to cache.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 3
    _check_rank(input_rank_expected, input=input)

    _check_dtype(DType.uint32, layer_idx=layer_idx, valid_lengths=valid_lengths)

    _check_rank(1, valid_lengths=valid_lengths)

    return ops.inplace_custom(
        "kv_cache.fused_qkv_matmul.padded.paged",
        device=input.device,
        values=[
            input,
            wqkv,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
            valid_lengths,
        ],
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=input.shape[:-1] + [n_heads * kv_params.head_dim],
                device=input.device,
            )
        ],
    )[0].tensor


@_rejects_split_head_dims
def fused_qkv_ragged_matmul(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    bias: TensorValue | None = None,
    _output_dim: int | None = None,
) -> TensorValue:
    """Computes fused query, key, and value projections with ragged input.

    Args:
        kv_params: KVCacheParams object containing key-value cache parameters.
        input: TensorValue representing the input tensor with shape
            [total_seq_len, hidden_dim].
        input_row_offsets: TensorValue indicating the start and end of each
            request in the input tensor with shape [batch_size + 1].
        wqkv: The concatenated Q, K and V projection weights.
        kv_collection: PagedCacheValues object for managing key-value cache.
        layer_idx: TensorValue representing the layer index, expected to have
            dtype uint32.
        n_heads: Number of Query attention heads.
        bias: Optional bias vector concatenated as [q, k, v].
        _output_dim: Optional output dimension. If not provided, the output
            dimension will be [n_heads * head_dim].

    Returns:
        Query projection tensor.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    op_name = "kv_cache.fused_qkv_matmul.ragged.paged"
    values = [
        input,
        input_row_offsets,
        wqkv,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]

    if bias is not None:
        op_name += ".bias"
        values.append(bias)

    output_dim = (
        _output_dim if _output_dim is not None else n_heads * kv_params.head_dim
    )

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=input.shape[:-1] + [output_dim],
                device=input.device,
            )
        ],
    )[0].tensor


def fused_chunked_qkv_rope_store_ragged(
    qkv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    value_scale: float,
    *,
    num_q_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    chunk_padding: int = 0,
) -> TensorValue:
    """Rotates chunked Q/K projections and appends K/V to a paged KV cache.

    Applies partial NeoX RoPE to Q and K, scales V in FP32 before BF16
    rounding, and zero-pads each head to the cache row width. Each contiguous
    input chunk contains its query, key, and value head regions in that
    order. Query rows at or past ``input_row_offsets[-1]`` are left
    unwritten.

    A cache whose rows pack a key and a narrower value
    (:attr:`~max.nn.kv_cache.KVCacheParams.v_head_dim`) is not padded: its
    rows must be ``qk_head_dim + v_head_dim`` wide, keys go to the first
    ``qk_head_dim`` columns, values after them, and the queries are
    ``qk_head_dim`` wide.

    Args:
        qkv: The BF16 projection, ``[tokens, chunks, chunk_width]``, where
            ``chunk_width`` is ``(num_q_heads * qk_head_dim + kv_heads *
            (qk_head_dim + v_head_dim)) // chunks + chunk_padding`` and
            ``kv_heads`` is the cache's KV head count. ``chunks`` must divide
            both head counts.
        input_row_offsets: The uint32 ragged offsets, ``[batch_size + 1]``.
        freqs_cis: The BF16 interleaved RoPE coefficients,
            ``[positions, rotary_width]``, where ``rotary_width`` is at most
            ``qk_head_dim``.
        kv_collection: An unquantized, non-MLA, rank-6 BF16 paged cache on
            the same GPU as ``qkv``.
        layer_idx: The uint32 scalar on the CPU that selects the cache layer.
        value_scale: The finite FP32 scale applied to unpadded values.
        num_q_heads: The total query heads across all input chunks.
        qk_head_dim: The unpadded query and key head width.
        v_head_dim: The unpadded value head width.
        chunk_padding: The trailing projection columns to ignore per chunk,
            a multiple of 8. Defaults to ``0``.

    Returns:
        The rotated BF16 queries, ``[tokens, num_q_heads, row_width]``, where
        ``row_width`` is the cache row width, or ``[tokens, num_q_heads,
        qk_head_dim]`` for a split cache.

    Raises:
        ValueError: If a rank, dtype, or device is unsupported. This includes
            when ``qkv`` is not on a GPU, the cache is quantized or MLA, a
            chunk, frequency, or cache extent is not static, a head or rotary
            width is not a multiple of 8, ``chunk_width`` does not match the
            head counts, or ``value_scale`` is not a finite float32.
    """
    _check_rank(3, qkv=qkv)
    _check_rank(2, freqs_cis=freqs_cis)
    _check_rank(1, input_row_offsets=input_row_offsets)
    _check_rank(0, layer_idx=layer_idx)
    _check_dtype(DType.bfloat16, qkv=qkv, freqs_cis=freqs_cis)
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )
    blocks = kv_collection.kv_blocks
    if blocks.rank != 6 or blocks.dtype != DType.bfloat16:
        raise ValueError(
            f"kv_blocks must be a rank-6 BF16 cache, got rank {blocks.rank}, dtype {blocks.dtype}"
        )
    if kv_collection.kv_scales is not None:
        raise ValueError("quantized KV caches are unsupported")
    if not all(
        isinstance(dim, StaticDim)
        for dim in (*qkv.shape[1:], freqs_cis.shape[1], *blocks.shape[1:])
    ):
        raise ValueError("chunk, frequency, and cache extents must be static")
    chunks, chunk_width = (int(dim) for dim in qkv.shape[1:])
    kv_heads, padded_dim = (int(dim) for dim in blocks.shape[-2:])
    rotary_dim = int(freqs_cis.shape[1])
    split = kv_collection.split_head_dims is not None
    if int(blocks.shape[1]) != (1 if split else 2):
        raise ValueError(
            "cache must have separate K/V planes; MLA is unsupported"
        )
    if split and padded_dim != qk_head_dim + v_head_dim:
        raise ValueError(
            f"a split cache's {padded_dim}-wide rows must hold the {qk_head_dim}"
            f"-wide keys and {v_head_dim}-wide values exactly"
        )
    if chunks <= 0 or num_q_heads <= 0 or kv_heads <= 0:
        raise ValueError("chunk and head counts must be positive")
    if num_q_heads % chunks or kv_heads % chunks:
        raise ValueError(
            f"query and KV heads must be divisible by chunks, got {num_q_heads} Q, {kv_heads} KV, {chunks} chunks"
        )
    if not (0 < qk_head_dim <= padded_dim and 0 < v_head_dim <= padded_dim):
        raise ValueError(
            f"Q/K and V widths must fit the padded cache head, got {qk_head_dim}, {v_head_dim}, cache {padded_dim}"
        )
    if not 0 < rotary_dim <= qk_head_dim:
        raise ValueError(
            f"rotary width must be positive and fit the Q/K head, got {rotary_dim}, Q/K {qk_head_dim}"
        )
    if any(
        dim % 8 for dim in (qk_head_dim, v_head_dim, padded_dim, rotary_dim)
    ):
        raise ValueError("head and rotary widths must be aligned to 8 elements")
    expected_width = (
        num_q_heads * qk_head_dim + kv_heads * (qk_head_dim + v_head_dim)
    ) // chunks
    if chunk_padding < 0 or chunk_padding % 8:
        raise ValueError(
            "chunk padding must be nonnegative and aligned to 8 elements"
        )
    expected_width += chunk_padding
    if chunk_width != expected_width:
        raise ValueError(
            f"chunk width must be {expected_width}, got {chunk_width}"
        )
    if not qkv.device.is_gpu():
        raise ValueError("chunked QKV preparation requires a GPU")
    for name, value in (
        ("freqs_cis", freqs_cis),
        ("input_row_offsets", input_row_offsets),
        ("kv_blocks", blocks),
        ("cache_lengths", kv_collection.cache_lengths),
        ("lookup_table", kv_collection.lookup_table),
    ):
        if value.device != qkv.device:
            raise ValueError(f"{name} must be on the qkv device")
    if layer_idx.device != DeviceRef.CPU():
        raise ValueError("layer_idx must be a CPU scalar")
    if (
        not math.isfinite(value_scale)
        or abs(value_scale) > np.finfo(np.float32).max
    ):
        raise ValueError(
            "value_scale must be finite and representable as float32"
        )
    parameters: dict[str, bool | int] = {
        "qk_head_dim": qk_head_dim,
        "v_head_dim": v_head_dim,
        "chunk_padding": chunk_padding,
    }
    if split:
        parameters["split_cache"] = True
    return ops.inplace_custom(
        "kv_cache.chunked_qkv_rope_store.ragged.paged",
        device=qkv.device,
        values=[
            qkv,
            input_row_offsets,
            freqs_cis,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
            ops.constant(
                value_scale, dtype=DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[
                    qkv.shape[0],
                    num_q_heads,
                    qk_head_dim if split else padded_dim,
                ],
                device=qkv.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def fused_rope_qkv_store_ragged(
    q: TensorValue,
    k: TensorValue,
    v: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    value_scale: float,
) -> TensorValue:
    """Rotates head-major Q/K and appends scaled K/V to a paged cache.

    The head-major counterpart to
    :func:`fused_chunked_qkv_rope_store_ragged`, for a layer whose Q, K and V
    come from three separate projections: partial NeoX RoPE reaches Q and K,
    V is scaled in FP32 before BF16 rounding, and K/V land in the layer's
    pages, all in one launch. Query rows at or past
    ``input_row_offsets[-1]`` are left unwritten.

    Args:
        q: The BF16 queries, ``[tokens, query_heads, head_size]``, where
            ``head_size`` is the cache row width.
        k: The BF16 unrotated keys, ``[tokens, kv_heads, head_size]``, where
            ``kv_heads`` is the cache's KV head count. The op stores the
            rotated keys, so the caller stores no unrotated keys first.
        v: The BF16 unscaled values, ``[tokens, kv_heads, head_size]``.
        input_row_offsets: The uint32 ragged offsets, ``[batch_size + 1]``.
        freqs_cis: The RoPE coefficients, ``[positions, rotary_width]``,
            where ``rotary_width`` is at most ``head_size``. The rotation runs
            in the coefficients' dtype.
        kv_collection: An unquantized, non-MLA, rank-6 BF16 paged cache on
            the same GPU as ``k``, whose key and value head dims match.
        layer_idx: The uint32 scalar on the CPU that selects the cache layer.
        value_scale: The finite FP32 scale applied to V before rounding.

    Returns:
        The rotated BF16 queries, ``[tokens, query_heads, head_size]``.

    Raises:
        ValueError: If shapes, dtypes, devices, or cache layout are
            unsupported.
    """
    _check_rank(3, q=q, k=k, v=v)
    _check_rank(2, freqs_cis=freqs_cis)
    _check_rank(1, input_row_offsets=input_row_offsets)
    _check_rank(0, layer_idx=layer_idx)
    _check_dtype(DType.bfloat16, q=q, k=k, v=v)
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )
    _check_head_major_qkv_store_common(
        k,
        v,
        input_row_offsets,
        freqs_cis,
        kv_collection,
        layer_idx,
        value_scale,
    )
    num_q_heads, q_width = (int(dim) for dim in q.shape[1:])
    if q.device != k.device:
        raise ValueError("q must be on the k device")
    if q.shape[0] != k.shape[0]:
        raise ValueError("Q, K and V must have the same token extent")
    head_size = int(kv_collection.kv_blocks.shape[-1])
    if q_width != head_size:
        raise ValueError(
            f"Q must be {head_size}-wide to fill the cache row, got {q_width}"
        )
    if num_q_heads <= 0:
        raise ValueError("head counts must be positive")
    return ops.inplace_custom(
        "kv_cache.rope_qkv_store.ragged.paged",
        device=q.device,
        values=[
            q,
            k,
            v,
            input_row_offsets,
            freqs_cis,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
            ops.constant(
                value_scale, dtype=DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[q.shape[0], num_q_heads, head_size],
                device=q.device,
            )
        ],
    )[0].tensor


def _check_head_major_qkv_store_common(
    k: TensorValue,
    v: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    value_scale: float,
) -> None:
    """Validates what both head-major rotation-and-store ops require.

    That is everything but the queries: a BF16 rank-6 unquantized cache whose
    rows each hold one head, matching K/V projections, a RoPE table wide
    enough for the rotated prefix, and a finite FP32 value scale.

    Raises:
        ValueError: If any of it is unsupported.
    """
    # The wrappers refuse this first; kept for direct callers and the test.
    if kv_collection.split_head_dims is not None:
        raise ValueError(
            "the head-major rotation and store does not read a KV cache whose"
            " key and value head dims differ."
        )
    blocks = kv_collection.kv_blocks
    if blocks.rank != 6 or blocks.dtype != DType.bfloat16:
        raise ValueError(
            f"kv_blocks must be a rank-6 BF16 cache, got rank {blocks.rank}, dtype {blocks.dtype}"
        )
    if kv_collection.kv_scales is not None:
        raise ValueError("quantized KV caches are unsupported")
    if not all(
        isinstance(dim, StaticDim)
        for dim in (
            *k.shape[1:],
            *v.shape[1:],
            freqs_cis.shape[1],
            *blocks.shape[1:],
        )
    ):
        raise ValueError("head, frequency, and cache extents must be static")
    kv_heads, k_width = (int(dim) for dim in k.shape[1:])
    v_heads, v_width = (int(dim) for dim in v.shape[1:])
    cache_heads, head_size = (int(dim) for dim in blocks.shape[-2:])
    rotary_dim = int(freqs_cis.shape[1])
    if int(blocks.shape[1]) != 2:
        raise ValueError(
            "cache must have separate K/V planes; MLA is unsupported"
        )
    if (k_width, v_width) != (head_size, head_size):
        raise ValueError(
            f"K and V must be {head_size}-wide to fill the cache row, got"
            f" {k_width} and {v_width}"
        )
    if (kv_heads, v_heads) != (cache_heads, cache_heads):
        raise ValueError(
            f"K and V head counts must be the cache's {cache_heads}, got"
            f" {kv_heads} and {v_heads}"
        )
    if k.shape[0] != v.shape[0]:
        raise ValueError("K and V must have the same token extent")
    if kv_heads <= 0:
        raise ValueError("head counts must be positive")
    if not 0 < rotary_dim <= head_size:
        raise ValueError(
            f"rotary width must be positive and fit the Q/K head, got"
            f" {rotary_dim}, head {head_size}"
        )
    if any(dim % 8 for dim in (head_size, rotary_dim)):
        raise ValueError("head and rotary widths must be aligned to 8 elements")
    for name, value in (
        ("v", v),
        ("freqs_cis", freqs_cis),
        ("input_row_offsets", input_row_offsets),
        ("kv_blocks", blocks),
        ("cache_lengths", kv_collection.cache_lengths),
        ("lookup_table", kv_collection.lookup_table),
    ):
        if value.device != k.device:
            raise ValueError(f"{name} must be on the k device")
    if layer_idx.device != DeviceRef.CPU():
        raise ValueError("layer_idx must be a CPU scalar")
    if (
        not math.isfinite(value_scale)
        or abs(value_scale) > np.finfo(np.float32).max
    ):
        raise ValueError(
            "value_scale must be finite and representable as float32"
        )


@_rejects_split_head_dims
def fused_k_rope_v_store_ragged(
    k: TensorValue,
    v: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    value_scale: float,
) -> None:
    """Rotates head-major K and appends scaled K/V to a paged cache.

    Runs :func:`fused_rope_qkv_store_ragged` without the queries, for a call
    that only fills a cache: each token covers its key and value heads alone,
    and the op returns no tensor, so a context write neither rotates its keys
    a second time into a discarded buffer nor allocates one.

    Args:
        k: The BF16 unrotated keys, ``[tokens, kv_heads, head_size]``, where
            ``kv_heads`` and ``head_size`` are the cache's KV head count and
            row width. The op stores the rotated keys, so the caller stores
            no unrotated keys first.
        v: The BF16 unscaled values, ``[tokens, kv_heads, head_size]``.
        input_row_offsets: The uint32 ragged offsets, ``[batch_size + 1]``.
        freqs_cis: The RoPE coefficients, ``[positions, rotary_width]``,
            where ``rotary_width`` is at most ``head_size``. The rotation runs
            in the coefficients' dtype.
        kv_collection: An unquantized, non-MLA, rank-6 BF16 paged cache on
            the same GPU as ``k``, whose key and value head dims match.
        layer_idx: The uint32 scalar on the CPU that selects the cache layer.
        value_scale: The finite FP32 scale applied to V before rounding.

    Raises:
        ValueError: If shapes, dtypes, devices, or cache layout are
            unsupported.
    """
    _check_rank(3, k=k, v=v)
    _check_rank(2, freqs_cis=freqs_cis)
    _check_rank(1, input_row_offsets=input_row_offsets)
    _check_rank(0, layer_idx=layer_idx)
    _check_dtype(DType.bfloat16, k=k, v=v)
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )
    _check_head_major_qkv_store_common(
        k,
        v,
        input_row_offsets,
        freqs_cis,
        kv_collection,
        layer_idx,
        value_scale,
    )
    ops.inplace_custom(
        "kv_cache.k_rope_v_store.ragged.paged",
        device=k.device,
        values=[
            k,
            v,
            input_row_offsets,
            freqs_cis,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
            ops.constant(
                value_scale, dtype=DType.float32, device=DeviceRef.CPU()
            ),
        ],
    )


@_rejects_split_head_dims
def rope_split_store_ragged(
    kv_params: KVCacheParams,
    qkv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    interleaved: bool = True,
    position_ids: TensorValue | None = None,
    mrope_section: list[int] | None = None,
    fuse: bool = True,
    q_out_dtype: DType | None = None,
    q_norm_weight: TensorValue | None = None,
    k_norm_weight: TensorValue | None = None,
    rms_norm_eps: float | None = None,
    k_eq_v: bool = False,
) -> TensorValue:
    """Applies RoPE to Q and K from a flat QKV buffer and stores K/V to the cache.

    Reads from a flat QKV matmul output, applies RoPE to the Q and K
    regions, stores K/V to the paged KV cache, and writes the roped Q to
    the output.

    Args:
        kv_params: The KV cache parameters. ``head_dim`` sets each head's
            width.
        qkv: The flat QKV matmul output,
            ``[total_seq_len, q_dim + k_dim + v_dim]``.
        input_row_offsets: The uint32 ragged offsets, ``[batch_size + 1]``.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, head_dim]``.
        kv_collection: The paged KV cache.
        layer_idx: The uint32 layer index.
        n_heads: The number of query attention heads.
        interleaved: Whether ``freqs_cis`` uses interleaved (re, im) format.
            Defaults to ``True``.
        position_ids: The optional ragged 2D uint32 array of position IDs,
            ``[num_sections, total_seq_len]``. If ``None``, each token's
            position is ``cache_length + token_idx``. When
            ``num_sections > 1``, ``mrope_section`` must be provided.
        mrope_section: The optional list of ints indicating the section of
            the ``head_dim`` to apply RoPE to, one entry per row of
            ``position_ids``. Must be used with ``position_ids``.
        fuse: If ``True`` (the default), emits a single fused custom op. If
            ``False``, emits separate split, rope, and store ops for
            testing graph compiler fusion; that path reads only
            ``kv_params``, ``qkv``, ``input_row_offsets``, ``freqs_cis``,
            ``kv_collection``, ``layer_idx``, ``n_heads``, and
            ``interleaved``.
        q_out_dtype: The dtype for the roped Q output. Defaults to
            ``qkv.dtype``.
        q_norm_weight: The optional per-head RMSNorm gamma ``[head_dim]``
            for Q. When given (with ``k_norm_weight`` and ``rms_norm_eps``),
            the per-head Q/K/V RMS-norm is fused into the op (Q/K use their
            gammas, V is a bare norm), removing the separate norm ops.
            Mutually exclusive with ``position_ids``.
        k_norm_weight: The per-head RMSNorm gamma ``[head_dim]`` for K (see
            ``q_norm_weight``).
        rms_norm_eps: The epsilon for the fused qk-norm; required when
            ``q_norm_weight`` is set.
        k_eq_v: Whether V reuses K's projection. When ``True``, ``qkv`` is
            ``[q|k]`` (no V region) and the kernel reads the K head for both
            the K and V stores, sharing the norm reduction. The op reads it
            only with ``q_norm_weight``. When ``False`` (the default),
            ``qkv`` is ``[q|k|v]``.

    A scaled quantized cache takes the fused qk-norm op with a ``.scaled``
    suffix, which quantizes K and V and stores their per-block scales too.
    Only a target that registers that op runs it.

    Returns:
        The roped Q output, ``[total_seq_len, n_heads * head_dim]``.

    Raises:
        ValueError: If a rank or dtype is unsupported. This includes when
            a scaled quantized KV cache comes without the fused qk-norm or
            without its scale operands, ``mrope_section`` comes without
            ``position_ids`` or its length differs from
            ``position_ids.shape[0]``, only one of ``q_norm_weight`` and
            ``k_norm_weight`` is given, ``q_norm_weight`` comes with
            ``position_ids``, or ``rms_norm_eps`` is missing with
            ``q_norm_weight``.
    """
    _check_rank(2, qkv=qkv)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    scaled_cache = kv_params.quantized_kv_cache
    if scaled_cache:
        assert kv_params.kvcache_quant_config is not None
        if q_norm_weight is None or not fuse:
            raise ValueError(
                "rope_split_store_ragged stores to a scaled quantized KV cache"
                f" (dtype={kv_params.dtype},"
                f" scale_dtype={kv_params.kvcache_quant_config.scale_dtype})"
                " only through the fused qk-norm op."
            )
        _check_scale_operands("rope_split_store_ragged", kv_collection)

    _check_rank(2, freqs_cis=freqs_cis)

    head_dim = kv_params.head_dim
    q_dim = n_heads * head_dim

    if not fuse:
        return _rope_split_store_ragged_unfused(
            kv_params=kv_params,
            qkv=qkv,
            input_row_offsets=input_row_offsets,
            freqs_cis=freqs_cis,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            n_heads=n_heads,
            interleaved=interleaved,
        )

    parameters: dict[str, bool | int | float | str | DType] = {
        "interleaved": interleaved,
    }

    if mrope_section is not None and position_ids is None:
        raise ValueError("mrope_section requires position_ids to be provided")

    if position_ids is not None:
        _check_dtype(DType.uint32, position_ids=position_ids)
        _check_rank(2, position_ids=position_ids)
        if mrope_section is not None:
            if len(mrope_section) != position_ids.shape[0]:
                raise ValueError(
                    "expected mrope_section to have length"
                    f" {position_ids.shape[0]}, was {len(mrope_section)}"
                )
            scaled = [x * 2 for x in mrope_section]
            prefix_sums = [sum(scaled[: i + 1]) for i in range(len(scaled))]
            parameters["mrope_section"] = "_".join(str(x) for x in prefix_sums)
        else:
            parameters["mrope_section"] = ""

    if (q_norm_weight is None) != (k_norm_weight is None):
        raise ValueError(
            "q_norm_weight and k_norm_weight must be provided together"
        )
    if q_norm_weight is not None and position_ids is not None:
        raise ValueError(
            "qk-norm fusion and position_ids are not supported together"
        )

    if position_ids is not None:
        op_name = "kv_cache.rope_split_store.ragged.paged.with_position_id"
        values = [
            qkv,
            input_row_offsets,
            freqs_cis,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            position_ids,
            layer_idx,
        ]
    elif q_norm_weight is not None:
        # Fused per-head Q/K/V RMS-norm folded into the RoPE+store op: q/k use
        # the learned gammas, v is a bare norm.
        assert k_norm_weight is not None
        if rms_norm_eps is None:
            raise ValueError("rms_norm_eps is required with q_norm_weight")
        op_name = "kv_cache.rope_split_store.ragged.paged.with_qk_norm"
        if scaled_cache:
            op_name += ".scaled"
        parameters["epsilon"] = float(rms_norm_eps)
        # When `k_eq_v`, V has no projection: `qkv` is `[q|k]` and the kernel
        # reads the K region for both K and V (sharing one norm reduction)
        # rather than a duplicated V region.
        parameters["k_eq_v"] = k_eq_v
        values = [
            qkv,
            input_row_offsets,
            freqs_cis,
            q_norm_weight,
            k_norm_weight,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
        ]
    else:
        op_name = "kv_cache.rope_split_store.ragged.paged"
        values = [
            qkv,
            input_row_offsets,
            freqs_cis,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
        ]

    return ops.inplace_custom(
        op_name,
        device=qkv.device,
        values=values,
        out_types=[
            TensorType(
                dtype=q_out_dtype if q_out_dtype is not None else qkv.dtype,
                shape=qkv.shape[:-1] + [q_dim],
                device=qkv.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


def _decode_context_parallel_operands(
    op_name: str,
    parameters: MutableMapping[str, Any],
    values: MutableSequence[Value[Any]],
    *,
    dcp_size: int,
    dcp_interleave: int,
    dcp_rank: TensorValue | int,
) -> None:
    """Adds the decode context-parallel operands of a KV-storing op.

    Under decode context parallelism every rank of a group of ``dcp_size``
    receives the same lookup table and global ``cache_lengths``, and stores a
    new token only if it owns the token's position: rank
    ``(pos // dcp_interleave) % dcp_size``, at its local slot. The op takes
    the rank as its last operand. With ``dcp_size == 1`` that operand is a
    constant 0 the op never reads and the parameters keep their defaults, so
    the op specializes exactly as without context parallelism.

    Args:
        op_name: The op, for error messages.
        parameters: The op parameters; gains ``dcp_size`` and
            ``dcp_interleave`` when ``dcp_size > 1``.
        values: The op operands; gains the rank as the last operand.
        dcp_size: Ranks in the decode context-parallel group.
        dcp_interleave: Consecutive positions a rank owns before the next
            rank's turn: 1 stripes tokens, the page size stripes pages.
        dcp_rank: This device's rank in the group, as a Python int or an
            ``int32`` scalar on the host.

    Raises:
        ValueError: If the group or the rank is invalid.
    """
    if dcp_size < 1 or dcp_interleave < 1:
        raise ValueError(
            "dcp_size and dcp_interleave must be positive; got"
            f" dcp_size={dcp_size}, dcp_interleave={dcp_interleave}"
        )
    if dcp_size == 1:
        if not isinstance(dcp_rank, int) or dcp_rank != 0:
            raise ValueError(f"{op_name} with dcp_size=1 takes dcp_rank=0")
        values.append(_no_dcp_rank())
        return
    if isinstance(dcp_rank, int):
        if not 0 <= dcp_rank < dcp_size:
            raise ValueError(
                f"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
            )
        rank = ops.constant(dcp_rank, DType.int32, device=DeviceRef.CPU())
    else:
        if (
            dcp_rank.dtype != DType.int32
            or dcp_rank.rank != 0
            or dcp_rank.device != DeviceRef.CPU()
        ):
            raise ValueError(
                "dcp_rank must be an int32 scalar on the host; got"
                f" {dcp_rank.type}"
            )
        rank = dcp_rank
    parameters["dcp_size"] = dcp_size
    parameters["dcp_interleave"] = dcp_interleave
    values.append(rank)


def _no_dcp_rank() -> TensorValue:
    """The rank operand of a KV-storing op outside a context-parallel group."""
    return ops.constant(0, DType.int32, device=DeviceRef.CPU())


@_rejects_split_head_dims
def store_k_scale_cache_ragged(
    kv_collection: PagedCacheValues,
    x_k_scale: TensorValue,
    input_row_offsets: TensorValue,
    layer_idx: TensorValue,
    quantization_granularity: int,
    *,
    dcp_size: int = 1,
    dcp_interleave: int = 1,
    dcp_rank: TensorValue | int = 0,
) -> None:
    """Stores key scales into the scale pages of a paged KV cache.

    With ``dcp_size > 1`` this device is rank ``dcp_rank`` of a decode
    context-parallel group and stores only the positions it owns; see
    :func:`store_k_cache_ragged`.

    Args:
        kv_collection: The paged KV cache collection to write into. Its
            ``kv_scales``, ``scales_page_stride``, and
            ``scales_lookup_table`` must be set.
        x_k_scale: The rank-3 key scales to store, in the dtype of the
            cache's scale pages.
        input_row_offsets: The ragged row offsets, ``[batch + 1]``.
        layer_idx: The scalar layer index identifying which layer's cache to
            update.
        quantization_granularity: The number of key elements along the head
            dimension that one scale covers.
        dcp_size: The ranks in the decode context-parallel group. Defaults
            to ``1``.
        dcp_interleave: The consecutive positions a rank owns before the
            next rank's turn. Defaults to ``1``.
        dcp_rank: This device's rank in the group, as a Python int or an
            ``int32`` scalar on the host. Defaults to ``0``.

    Raises:
        ValueError: If ``kv_collection`` lacks its scale buffer, scale page
            stride, or scale lookup table, or the decode context-parallel
            arguments are invalid. This includes when ``dcp_size`` or
            ``dcp_interleave`` is less than 1, ``dcp_rank`` is outside the
            group, or ``dcp_size`` is 1 and ``dcp_rank`` is not the int
            ``0``.
    """
    if kv_collection.kv_scales is None:
        raise ValueError(
            "kv_collection.kv_scales is None, expected a buffer value"
        )
    if kv_collection.scales_page_stride is None:
        raise ValueError(
            "kv_collection.scales_page_stride is None, expected a tensor value"
        )
    if kv_collection.scales_lookup_table is None:
        raise ValueError(
            "kv_collection.scales_lookup_table is None, expected a tensor value"
        )
    values: MutableSequence[Value[Any]] = [
        x_k_scale,
        kv_collection.kv_blocks,
        kv_collection.page_stride,
        kv_collection.cache_lengths,
        kv_collection.lookup_table,
        input_row_offsets,
        kv_collection.max_prompt_length,
        kv_collection.max_cache_length,
        kv_collection.kv_scales,
        kv_collection.scales_page_stride,
        kv_collection.scales_lookup_table,
        layer_idx,
    ]
    parameters: dict[str, Any] = {
        "quantization_granularity": quantization_granularity,
    }
    op_name = "kv_cache.store_k_scales.paged.ragged"
    _decode_context_parallel_operands(
        op_name,
        parameters,
        values,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        dcp_rank=dcp_rank,
    )
    ops.inplace_custom(
        op_name,
        device=x_k_scale.device,
        values=values,
        parameters=parameters,
    )


@_rejects_split_head_dims
def indexer_k_norm_quant_store(
    kv_collection: PagedCacheValues,
    keys: TensorValue,
    k_norm_weight: TensorValue,
    k_norm_bias: TensorValue,
    k_norm_epsilon: float,
    input_row_offsets: TensorValue,
    layer_idx: TensorValue,
    quantization_granularity: int,
    *,
    dcp_size: int = 1,
    dcp_interleave: int = 1,
    dcp_rank: TensorValue | int = 0,
) -> None:
    """Normalizes, FP8-quantizes and stores index keys, in one launch.

    One launch replaces, bit for bit, this chain: a biased LayerNorm (bias and
    epsilon as given, ``keep_dtype=False``) over each 128-wide key,
    :func:`quantize_dynamic_scaled_float8` of it with one E8M0 scale per key,
    :func:`store_k_cache_ragged` of the FP8 keys and
    :func:`store_k_scale_cache_ragged` of those scales as float32.

    With ``dcp_size > 1`` this device is rank ``dcp_rank`` of a decode
    context-parallel group and stores only the positions it owns; see
    :func:`store_k_cache_ragged`.

    Args:
        kv_collection: The indexer's FP8 key cache, with float32 scales.
        keys: ``[rows, 128]`` BF16 keys.
        k_norm_weight: ``[128]`` LayerNorm scale weight.
        k_norm_bias: ``[128]`` LayerNorm bias weight.
        k_norm_epsilon: The LayerNorm epsilon.
        input_row_offsets: ``[batch + 1]`` ragged row offsets.
        layer_idx: The layer's slot in the cache.
        quantization_granularity: Channels per stored scale; the kernel stores
            one scale per key, so this must be 128.
        dcp_size: Ranks in the decode context-parallel group.
        dcp_interleave: Consecutive positions a rank owns before the next
            rank's turn.
        dcp_rank: This device's rank in the group, as a Python int or an
            ``int32`` scalar on the host.

    Raises:
        ValueError: If an operand is the wrong rank, dtype or width, or if the
            cache carries no scales.
    """
    _check_rank(2, keys=keys)
    _check_dtype(DType.bfloat16, keys=keys)
    _check_rank(1, k_norm_weight=k_norm_weight, k_norm_bias=k_norm_bias)
    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets)
    if isinstance(keys.shape[1], StaticDim) and int(keys.shape[1]) != 128:
        raise ValueError(
            f"an index key is 128 channels; got {int(keys.shape[1])}"
        )
    if quantization_granularity != 128:
        raise ValueError(
            "the indexer stores one scale per 128-wide key; got"
            f" quantization_granularity={quantization_granularity}"
        )
    if (
        kv_collection.kv_scales is None
        or kv_collection.scales_page_stride is None
        or kv_collection.scales_lookup_table is None
    ):
        raise ValueError("indexer_k_norm_quant_store needs a cache with scales")
    values: MutableSequence[Value[Any]] = [
        keys,
        kv_collection.kv_blocks,
        kv_collection.page_stride,
        kv_collection.cache_lengths,
        kv_collection.lookup_table,
        input_row_offsets,
        kv_collection.max_prompt_length,
        kv_collection.max_cache_length,
        kv_collection.kv_scales,
        kv_collection.scales_page_stride,
        kv_collection.scales_lookup_table,
        layer_idx,
        k_norm_weight,
        k_norm_bias,
        ops.constant(k_norm_epsilon, DType.float32, device=DeviceRef.CPU()),
    ]
    parameters: dict[str, Any] = {
        "quantization_granularity": quantization_granularity,
    }
    op_name = "indexer.k.norm_quant_store.fp8.paged.ragged"
    _decode_context_parallel_operands(
        op_name,
        parameters,
        values,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        dcp_rank=dcp_rank,
    )
    ops.inplace_custom(
        op_name,
        device=keys.device,
        values=values,
        parameters=parameters,
    )


def _check_indexer_k_operands(
    op_name: str,
    kv_collection: PagedCacheValues,
    keys: TensorValue,
    k_norm_weight: TensorValue,
    k_norm_bias: TensorValue,
    *,
    key_col_offset: int,
) -> tuple[BufferValue, TensorValue, TensorValue]:
    """Checks the key-side operands of the indexer key-store ops.

    Returns:
        The cache's ``kv_scales``, ``scales_page_stride``, and
        ``scales_lookup_table``.

    Raises:
        ValueError: If ``keys`` is not a rank-2 BF16 tensor, if
            ``k_norm_weight`` or ``k_norm_bias`` is not rank 1, if ``keys``
            has a static width other than ``key_col_offset + 128``, or if
            ``kv_collection`` lacks its scale operands.
    """
    _check_rank(2, keys=keys)
    _check_dtype(DType.bfloat16, keys=keys)
    _check_rank(1, k_norm_weight=k_norm_weight, k_norm_bias=k_norm_bias)
    if (
        isinstance(keys.shape[1], StaticDim)
        and int(keys.shape[1]) != key_col_offset + 128
    ):
        raise ValueError(
            f"an index key is 128 channels at offset {key_col_offset}; got a"
            f" {int(keys.shape[1])}-wide operand"
        )
    kv_scales = kv_collection.kv_scales
    scales_page_stride = kv_collection.scales_page_stride
    scales_lookup_table = kv_collection.scales_lookup_table
    if (
        kv_scales is None
        or scales_page_stride is None
        or scales_lookup_table is None
    ):
        raise ValueError(f"{op_name} needs a cache with scales")
    return kv_scales, scales_page_stride, scales_lookup_table


def _check_indexer_ssmax_operands(
    positions: TensorValue, ssmax_s: TensorValue, ssmax_b: TensorValue
) -> None:
    """Checks the SSMax operands of the indexer query ops.

    Raises:
        ValueError: If ``ssmax_s`` or ``ssmax_b`` is not BF16, or if
            ``positions`` is not uint32.
    """
    _check_dtype(DType.bfloat16, ssmax_s=ssmax_s, ssmax_b=ssmax_b)
    _check_dtype(DType.uint32, positions=positions)


def _indexer_q_operands(
    q: TensorValue,
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    *,
    rope_dim: int,
) -> TensorValue:
    """Checks the query-side operands of the indexer query ops.

    Returns:
        ``freqs_cis`` on the device of ``q``.

    Raises:
        ValueError: If ``q`` is not a rank-3 BF16 tensor, if
            ``input_row_offsets`` or ``start_pos`` is not uint32, or if
            ``rope_dim`` is nonzero and ``freqs_cis`` is not BF16 or not
            ``rope_dim`` columns wide.
    """
    _check_rank(3, q=q)
    _check_dtype(DType.bfloat16, q=q)
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, start_pos=start_pos
    )
    if rope_dim:
        _check_dtype(DType.bfloat16, freqs_cis=freqs_cis)
        if int(freqs_cis.shape[1]) != rope_dim:
            raise ValueError(
                f"freqs_cis is {freqs_cis.shape[1]} wide; rope_dim={rope_dim}"
            )
    # As in `rope_ragged`: a cross-device table must be materialized on the
    # kernel's device rather than fused in as a view.
    if freqs_cis.device != q.device:
        freqs_cis = freqs_cis.to(q.device)
    return freqs_cis


@_rejects_split_head_dims
def indexer_k_quantize_store(
    kv_collection: PagedCacheValues,
    keys: TensorValue,
    k_norm_weight: TensorValue,
    k_norm_bias: TensorValue,
    k_norm_epsilon: float,
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    layer_idx: TensorValue,
    quantization_granularity: int,
    rope_dim: int = 0,
    key_col_offset: int = 0,
) -> None:
    """Normalizes, rotates, and FP8-quantizes indexer keys into the cache.

    Each key is the last 128 columns of a ``keys`` row. The op applies a
    biased LayerNorm to the key and rounds it to BF16. It applies interleaved
    RoPE to the first ``rope_dim`` columns. It quantizes the key to FP8 E4M3
    with one power-of-two (E8M0) scale. Then it stores the FP8 key and its
    scale, as float32, in ``kv_collection``.

    A key row at offset ``j`` within request ``b`` uses RoPE position
    ``start_pos[b] + j``. It is stored at cache position
    ``cache_lengths[b] + j``. The op skips rows at or past
    ``input_row_offsets[-1]``.

    The op requires a GPU with 32-lane warps.

    Args:
        kv_collection: The indexer's paged key cache, with FP8 E4M3 blocks and
            float32 scales. Its ``kv_scales``, ``scales_page_stride``, and
            ``scales_lookup_table`` must be set.
        keys: The BF16 projection output, ``[rows, key_col_offset + 128]``.
            The key is the last 128 columns.
        k_norm_weight: The LayerNorm scale weight, ``[128]``.
        k_norm_bias: The LayerNorm bias weight, ``[128]``.
        k_norm_epsilon: The LayerNorm epsilon.
        freqs_cis: The BF16 interleaved RoPE table,
            ``[positions, rotary_width]``, where ``rotary_width`` is at least
            ``rope_dim``.
        input_row_offsets: The uint32 ragged row offsets, ``[batch + 1]``.
        start_pos: The uint32 RoPE start position of each request,
            ``[batch]``, with at least one entry per request.
        layer_idx: The uint32 scalar that selects the cache layer.
        quantization_granularity: The number of channels each stored scale
            covers. It must be ``128``.
        rope_dim: The number of leading key columns to rotate, a multiple of 4
            and at most 128. ``0`` rotates none. Defaults to ``0``.
        key_col_offset: The column of ``keys`` where the key starts, which is
            the width of the columns before it in a merged projection.
            Defaults to ``0``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``keys`` is not a rank-2 BF16 tensor.
        ValueError: If ``k_norm_weight`` or ``k_norm_bias`` is not rank 1.
        ValueError: If ``keys`` has a static width other than
            ``key_col_offset + 128``.
        ValueError: If ``kv_collection`` lacks ``kv_scales``,
            ``scales_page_stride``, or ``scales_lookup_table``.
    """
    kv_scales, scales_page_stride, scales_lookup_table = (
        _check_indexer_k_operands(
            "indexer_k_quantize_store",
            kv_collection,
            keys,
            k_norm_weight,
            k_norm_bias,
            key_col_offset=key_col_offset,
        )
    )
    ops.inplace_custom(
        "indexer.k.quantize_store.fp8.paged.ragged",
        device=keys.device,
        values=[
            keys,
            kv_collection.kv_blocks,
            kv_collection.page_stride,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            input_row_offsets,
            kv_collection.max_prompt_length,
            kv_collection.max_cache_length,
            kv_scales,
            scales_page_stride,
            scales_lookup_table,
            layer_idx,
            k_norm_weight,
            k_norm_bias,
            ops.constant(k_norm_epsilon, DType.float32, device=DeviceRef.CPU()),
            freqs_cis,
            start_pos,
        ],
        parameters={
            "quantization_granularity": quantization_granularity,
            "rope_dim": rope_dim,
            "key_col_offset": key_col_offset,
        },
    )


def _indexer_q_quantize(
    op_name: str,
    q: TensorValue,
    ssmax_operands: Sequence[TensorValue],
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    *,
    scales_dtype: DType,
    rope_dim: int,
) -> tuple[TensorValue, TensorValue]:
    """Checks the operands the fused indexer query ops share and stages one.

    Args:
        op_name: The custom op to stage.
        q: ``[rows, heads, 128]`` BF16 query projection.
        ssmax_operands: The op's operands between ``q`` and ``freqs_cis``;
            empty for the op without SSMax.
        freqs_cis: ``[positions, rope_dim]`` BF16 interleaved RoPE table.
        input_row_offsets: ``[batch + 1]`` uint32 ragged row offsets.
        start_pos: ``[batch]`` uint32 RoPE start of each request.
        scales_dtype: The dtype of the ``[rows, heads]`` scales the op writes.
        rope_dim: Leading columns of each head to rotate; 0 for none.

    Returns:
        The ``[rows, heads, 128]`` FP8 query and its ``[rows, heads]`` scales.

    Raises:
        ValueError: If a shared operand has the wrong rank or dtype, or if the
            RoPE table is not ``rope_dim`` wide.
    """
    freqs_cis = _indexer_q_operands(
        q, freqs_cis, input_row_offsets, start_pos, rope_dim=rope_dim
    )
    result = ops.custom(
        op_name,
        device=q.device,
        values=[q, *ssmax_operands, freqs_cis, input_row_offsets, start_pos],
        out_types=[
            TensorType(DType.float8_e4m3fn, q.shape, device=q.device),
            TensorType(scales_dtype, [q.shape[0], q.shape[1]], device=q.device),
        ],
        parameters={"rope_dim": rope_dim},
    )
    return result[0].tensor, result[1].tensor


def indexer_q_ssmax_rope_quantize(
    q: TensorValue,
    positions: TensorValue,
    ssmax_s: TensorValue,
    ssmax_b: TensorValue,
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    *,
    rope_dim: int,
) -> tuple[TensorValue, TensorValue]:
    """Scales, rotates, and FP8-quantizes indexer queries.

    Multiplies each head of ``q`` by its SSMax factor,
    ``ssmax_s * log(positions + 1) + ssmax_b``. Then applies interleaved RoPE
    to the first ``rope_dim`` columns of each head. Last, it quantizes each
    128-wide head to FP8 E4M3 with one E8M0 scale. E8M0 is an 8-bit format
    that holds only a power-of-two exponent.

    A query row at offset ``j`` within request ``b`` uses RoPE position
    ``start_pos[b] + j``. The op leaves rows at or past
    ``input_row_offsets[-1]`` unwritten.

    Like :func:`indexer_q_rope_quantize`, but with the SSMax scaling and with
    E8M0 scales.

    Args:
        q: The BF16 query projection, ``[rows, heads, 128]``.
        positions: The uint32 absolute position of each row for SSMax,
            ``[rows]``.
        ssmax_s: The BF16 SSMax scale of each head, ``[heads]``.
        ssmax_b: The BF16 SSMax bias of each head, ``[heads]``.
        freqs_cis: The BF16 interleaved RoPE table, ``[positions, rope_dim]``.
            The op copies it to the device of ``q`` when it is on another
            device.
        input_row_offsets: The uint32 ragged row offsets, ``[batch + 1]``.
        start_pos: The uint32 RoPE start position of each request,
            ``[batch]``, with at least one entry per request.
        rope_dim: The number of leading columns of each head to rotate, at
            most 128. ``0`` rotates none. It must be a multiple of 128 divided
            by the GPU's warp size, for example 4 on a 32-lane warp.

    Returns:
        A tuple of the FP8 E4M3 queries, ``[rows, heads, 128]``, and their
        E8M0 scales, ``[rows, heads]``, both on the device of ``q``.

    Raises:
        ValueError: If ``q`` is not a rank-3 BF16 tensor.
        ValueError: If ``ssmax_s`` or ``ssmax_b`` is not BF16.
        ValueError: If ``positions``, ``input_row_offsets``, or ``start_pos``
            is not uint32.
        ValueError: If ``rope_dim`` is nonzero and ``freqs_cis`` is not BF16
            or not ``rope_dim`` columns wide.
    """
    _check_indexer_ssmax_operands(positions, ssmax_s, ssmax_b)
    return _indexer_q_quantize(
        "indexer.q.ssmax_rope_quantize.fp8",
        q,
        [positions, ssmax_s, ssmax_b],
        freqs_cis,
        input_row_offsets,
        start_pos,
        scales_dtype=DType.float8_e8m0fnu,
        rope_dim=rope_dim,
    )


@_rejects_split_head_dims
def indexer_qk_ssmax_rope_quantize_store(
    q: TensorValue,
    positions: TensorValue,
    ssmax_s: TensorValue,
    ssmax_b: TensorValue,
    kv_collection: PagedCacheValues,
    keys: TensorValue,
    k_norm_weight: TensorValue,
    k_norm_bias: TensorValue,
    k_norm_epsilon: float,
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    layer_idx: TensorValue,
    quantization_granularity: int,
    *,
    rope_dim: int,
    key_col_offset: int = 0,
) -> tuple[TensorValue, TensorValue]:
    """Runs the query and key indexer epilogues on the same rows in one launch.

    This is :func:`indexer_q_ssmax_rope_quantize` and
    :func:`indexer_k_quantize_store` as one op, and it refuses every operand
    either of them refuses.

    The results are bit-identical to the two ops: the query and its scales
    as :func:`indexer_q_ssmax_rope_quantize` returns them, and the keys and
    their scales stored in ``kv_collection`` as
    :func:`indexer_k_quantize_store` stores them. Both halves read the same
    ``freqs_cis``, ``input_row_offsets`` and ``start_pos``, and rotate the
    same ``rope_dim`` columns. A row at offset ``j`` within request ``b``
    uses RoPE position ``start_pos[b] + j``, and its key is stored at cache
    position ``cache_lengths[b] + j``. The op skips rows at or past
    ``input_row_offsets[-1]``: it leaves their query and scales unwritten
    and does not store their keys.

    The op requires a GPU with 32-lane warps.

    Args:
        q: The BF16 query projection, ``[rows, heads, 128]``.
        positions: The uint32 absolute position of each row for SSMax,
            ``[rows]``.
        ssmax_s: The BF16 SSMax scale of each head, ``[heads]``.
        ssmax_b: The BF16 SSMax bias of each head, ``[heads]``.
        kv_collection: The indexer's paged key cache, with FP8 E4M3 blocks and
            float32 scales. Its ``kv_scales``, ``scales_page_stride``, and
            ``scales_lookup_table`` must be set.
        keys: The BF16 key projection, ``[rows, key_col_offset + 128]``. The
            key is the last 128 columns.
        k_norm_weight: The key LayerNorm scale weight, ``[128]``.
        k_norm_bias: The key LayerNorm bias weight, ``[128]``.
        k_norm_epsilon: The key LayerNorm epsilon.
        freqs_cis: The BF16 interleaved RoPE table, ``[positions, rope_dim]``.
            The op copies it to the device of ``q`` when it is on another
            device.
        input_row_offsets: The uint32 ragged row offsets, ``[batch + 1]``.
        start_pos: The uint32 RoPE start position of each request,
            ``[batch]``, with at least one entry per request.
        layer_idx: The uint32 scalar that selects the cache layer.
        quantization_granularity: The number of channels each stored key
            scale covers. It must be ``128``.
        rope_dim: The number of leading columns of each query head and each
            key to rotate, at most 128. ``0`` rotates none. It must be a
            multiple of 128 divided by the GPU's warp size, which is 4 on the
            32-lane warp the op requires.
        key_col_offset: The column of ``keys`` where the key starts, which is
            the width of the columns before it in a merged projection.
            Defaults to ``0``.

    Returns:
        A tuple of the FP8 E4M3 queries, ``[rows, heads, 128]``, and their
        E8M0 scales, ``[rows, heads]``, both on the device of ``q``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``q`` is not a rank-3 BF16 tensor, or ``keys`` is not
            a rank-2 BF16 tensor.
        ValueError: If ``ssmax_s`` or ``ssmax_b`` is not BF16.
        ValueError: If ``positions``, ``input_row_offsets``, or ``start_pos``
            is not uint32.
        ValueError: If ``k_norm_weight`` or ``k_norm_bias`` is not rank 1.
        ValueError: If ``rope_dim`` is nonzero and ``freqs_cis`` is not BF16
            or not ``rope_dim`` columns wide.
        ValueError: If ``keys`` has a static width other than
            ``key_col_offset + 128``.
        ValueError: If ``kv_collection`` lacks ``kv_scales``,
            ``scales_page_stride``, or ``scales_lookup_table``.
    """
    _check_indexer_ssmax_operands(positions, ssmax_s, ssmax_b)
    # The key checks run before the query operands, which can stage a
    # ``freqs_cis`` transfer, so a rejected call leaves the graph unchanged.
    kv_scales, scales_page_stride, scales_lookup_table = (
        _check_indexer_k_operands(
            "indexer_qk_ssmax_rope_quantize_store",
            kv_collection,
            keys,
            k_norm_weight,
            k_norm_bias,
            key_col_offset=key_col_offset,
        )
    )
    freqs_cis = _indexer_q_operands(
        q, freqs_cis, input_row_offsets, start_pos, rope_dim=rope_dim
    )
    result = ops.inplace_custom(
        "indexer.qk.ssmax_rope_quantize_store.fp8.paged.ragged",
        device=q.device,
        values=[
            q,
            positions,
            ssmax_s,
            ssmax_b,
            keys,
            kv_collection.kv_blocks,
            kv_collection.page_stride,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            input_row_offsets,
            kv_collection.max_prompt_length,
            kv_collection.max_cache_length,
            kv_scales,
            scales_page_stride,
            scales_lookup_table,
            layer_idx,
            k_norm_weight,
            k_norm_bias,
            ops.constant(k_norm_epsilon, DType.float32, device=DeviceRef.CPU()),
            freqs_cis,
            start_pos,
        ],
        out_types=[
            TensorType(DType.float8_e4m3fn, q.shape, device=q.device),
            TensorType(
                DType.float8_e8m0fnu, [q.shape[0], q.shape[1]], device=q.device
            ),
        ],
        parameters={
            "quantization_granularity": quantization_granularity,
            "rope_dim": rope_dim,
            "key_col_offset": key_col_offset,
        },
    )
    return result[0].tensor, result[1].tensor


def indexer_q_rope_quantize(
    q: TensorValue,
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    *,
    rope_dim: int,
) -> tuple[TensorValue, TensorValue]:
    """Rotates and FP8-quantizes indexer queries.

    Applies interleaved RoPE to the first ``rope_dim`` columns of each head,
    then quantizes each 128-wide head to FP8 E4M3 with one power-of-two
    scale. A query row at offset ``j`` within request ``b`` uses RoPE
    position ``start_pos[b] + j``. The op leaves rows at or past
    ``input_row_offsets[-1]`` unwritten.

    Like :func:`indexer_q_ssmax_rope_quantize`, but without the SSMax
    scaling, and with float32 scales.

    Args:
        q: The BF16 query projection, ``[rows, heads, 128]``.
        freqs_cis: The BF16 interleaved RoPE table, ``[positions, rope_dim]``.
            The op copies it to the device of ``q`` when it is on another
            device.
        input_row_offsets: The uint32 ragged row offsets, ``[batch + 1]``.
        start_pos: The uint32 RoPE start position of each request,
            ``[batch]``.
        rope_dim: The number of leading columns of each head to rotate, at
            most 128. ``0`` rotates none. It must be a multiple of 128 divided
            by the GPU's warp size, for example 4 on a 32-lane warp.

    Returns:
        A tuple of the FP8 E4M3 queries, ``[rows, heads, 128]``, and their
        float32 scales, ``[rows, heads]``, both on the device of ``q``.

    Raises:
        ValueError: If ``q`` is not a rank-3 BF16 tensor.
        ValueError: If ``input_row_offsets`` or ``start_pos`` is not uint32.
        ValueError: If ``rope_dim`` is nonzero and ``freqs_cis`` is not BF16
            or not ``rope_dim`` columns wide.
    """
    return _indexer_q_quantize(
        "indexer.q.rope_quantize.fp8",
        q,
        [],
        freqs_cis,
        input_row_offsets,
        start_pos,
        scales_dtype=DType.float32,
        rope_dim=rope_dim,
    )


def indexer_q_rope_weights_quantize(
    q: TensorValue,
    head_weights: TensorValue,
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    *,
    weight_scale: float,
    rope_dim: int,
    rope_tail: bool,
    scorer_heads: int,
) -> tuple[TensorValue, TensorValue]:
    """Applies RoPE to an index query, FP8-quantizes it and scales its weights.

    One launch computes, bit for bit, what this chain does per head: rotate
    ``rope_dim`` interleaved columns (the trailing ones with ``rope_tail``,
    else the leading ones) in ``freqs_cis``'s dtype and round to BF16,
    quantize the 128-wide head to FP8 with a power-of-two scale ``s``, and
    write the weight ``float32(head_weights) * weight_scale * s``. The query
    is repeated to ``scorer_heads`` heads, copy ``k`` of head ``h`` at head
    ``h + k * heads``, and a copy's weight is zero, as a concatenation of
    the query with itself and of the weights with zeroed weights would
    give.

    Args:
        q: ``[rows, heads, 128]`` BF16 query projection.
        head_weights: ``[rows, heads]`` BF16 head weights.
        freqs_cis: ``[positions, rope_dim]`` BF16 or float32 interleaved RoPE
            table.
        input_row_offsets: ``[batch + 1]`` uint32 ragged row offsets.
        start_pos: ``[batch]`` uint32 RoPE start of each request.
        weight_scale: The factor each head weight takes, as float32.
        rope_dim: Columns of each head to rotate; 0 for none.
        rope_tail: Whether the rotated columns are the trailing ones.
        scorer_heads: Heads of the FP8 query, a multiple of ``heads``.

    Returns:
        The ``[rows, scorer_heads, 128]`` FP8 query and its
        ``[rows, scorer_heads]`` float32 weights.

    Raises:
        ValueError: If an operand has the wrong rank or dtype, if the RoPE
            table is not ``rope_dim`` wide, or if ``scorer_heads`` is not a
            multiple of the query's heads.
    """
    _check_rank(3, q=q)
    _check_rank(2, head_weights=head_weights)
    _check_dtype(DType.bfloat16, q=q, head_weights=head_weights)
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, start_pos=start_pos
    )
    heads = int(q.shape[1])
    if int(q.shape[2]) != 128 or int(head_weights.shape[1]) != heads:
        raise ValueError(
            f"q {q.shape} and head_weights {head_weights.shape} do not"
            " describe 128-wide heads"
        )
    if scorer_heads % heads:
        raise ValueError(f"{scorer_heads} scorer heads for {heads} query heads")
    if freqs_cis.dtype not in (DType.bfloat16, DType.float32):
        raise ValueError(f"freqs_cis is {freqs_cis.dtype}")
    if rope_dim and int(freqs_cis.shape[1]) != rope_dim:
        raise ValueError(
            f"freqs_cis is {freqs_cis.shape[1]} wide; rope_dim={rope_dim}"
        )
    if freqs_cis.device != q.device:
        freqs_cis = freqs_cis.to(q.device)
    result = ops.custom(
        "indexer.q.rope_weights_quantize.fp8",
        device=q.device,
        values=[
            q,
            head_weights,
            ops.constant(weight_scale, DType.float32, device=DeviceRef.CPU()),
            freqs_cis,
            input_row_offsets,
            start_pos,
        ],
        out_types=[
            TensorType(
                DType.float8_e4m3fn,
                [q.shape[0], scorer_heads, q.shape[2]],
                device=q.device,
            ),
            TensorType(
                DType.float32, [q.shape[0], scorer_heads], device=q.device
            ),
        ],
        parameters={"rope_dim": rope_dim, "rope_tail": rope_tail},
    )
    return result[0].tensor, result[1].tensor


@_rejects_split_head_dims
def _rope_split_store_ragged_unfused(
    kv_params: KVCacheParams,
    qkv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    interleaved: bool,
) -> TensorValue:
    """Unfused rope + split + store for testing graph compiler fusion.

    Emits separate slice, rope, and store ops instead of a single fused
    custom op, so the graph compiler can attempt to fuse them.
    """
    head_dim = kv_params.head_dim
    assert isinstance(kv_params, MHAKVCacheParams)
    n_kv_heads = kv_params.n_kv_heads
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    # Split QKV into Q, K, V.
    x_q, x_k, x_v = ops.split(qkv, [q_dim, kv_dim, kv_dim], axis=-1)

    # Reshape to [total_seq_len, num_heads, head_dim] for rope.
    x_q = x_q.reshape((-1, n_heads, head_dim))
    x_k = x_k.reshape((-1, n_kv_heads, head_dim))
    x_v = x_v.reshape((-1, n_kv_heads, head_dim))

    # Apply RoPE to Q and K individually.
    xq_rope = rope_ragged(
        x_q,
        input_row_offsets,
        kv_collection.cache_lengths,
        freqs_cis,
        interleaved=interleaved,
    )
    xk_rope = rope_ragged(
        x_k,
        input_row_offsets,
        kv_collection.cache_lengths,
        freqs_cis,
        interleaved=interleaved,
    )

    # Store K and V to cache individually.
    kv_blocks = kv_collection.kv_blocks
    page_stride = kv_collection.page_stride
    cache_lengths = kv_collection.cache_lengths
    lookup_table = kv_collection.lookup_table
    max_prompt_length = kv_collection.max_prompt_length
    max_cache_length = kv_collection.max_cache_length
    ops.inplace_custom(
        "kv_cache.store.paged.ragged",
        device=xk_rope.device,
        values=[
            xk_rope,
            kv_blocks,
            page_stride,
            cache_lengths,
            lookup_table,
            input_row_offsets,
            max_prompt_length,
            max_cache_length,
            layer_idx,
            _no_dcp_rank(),
        ],
        parameters={"key_or_value": 0},
    )
    ops.inplace_custom(
        "kv_cache.store.paged.ragged",
        device=x_v.device,
        values=[
            x_v,
            kv_blocks,
            page_stride,
            cache_lengths,
            lookup_table,
            input_row_offsets,
            max_prompt_length,
            max_cache_length,
            layer_idx,
            _no_dcp_rank(),
        ],
        parameters={"key_or_value": 1},
    )

    # Return flat roped Q [total_seq_len, n_heads * head_dim].
    return xq_rope.reshape((-1, q_dim))


@_rejects_split_head_dims
def _fused_qkv_ragged_matmul_scaled_float8(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    input_scale: TensorValue,
    weight_scale: TensorValue,
    bias: TensorValue | None = None,
    quant_config: QuantConfig | None = None,
    _output_dim: int | None = None,
) -> TensorValue:
    """Computes fused query, key, and value projections with scaled float8 input and weights.

    Args:
        kv_params: KVCacheParams object containing key-value cache parameters.
        input: TensorValue representing the input tensor with shape
            [M=total_seq_len, K=hidden_dim].
        input_row_offsets: TensorValue indicating the start and end of each
            batch in the input tensor with shape [batch_size + 1].
        wqkv: TensorValue representing the weight tensor with shape
            [N=(num_heads + 2 * num_kv_heads) * head_dim, K=hidden_dim].
        kv_collection: PagedCacheValues object for managing key-value cache.
        layer_idx: TensorValue representing the layer index, expected to have
            dtype uint32.
        n_heads: Number of attention heads.
        input_scale: TensorValue representing the input scale tensor. Shape
            varies depending on the quantization config.
        weight_scale: TensorValue representing the weight scale tensor. Shape
            varies depending on the quantization config.
        bias: Optional bias vector concatenated as [q, k, v].
        quant_config: Optional QuantConfig object containing scaled
            quantization parameters. If not provided, the quantization config
            will be inferred from the input and weight scale shapes.
        _output_dim: Optional output dimension. If not provided, the output
            dimension will be [n_heads * head_dim].

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    # Device check - all tensors must be on the same device
    tensors_to_check = [wqkv, input_row_offsets, input_scale, weight_scale]
    if bias is not None:
        tensors_to_check.append(bias)

    if not all(t.device == input.device for t in tensors_to_check):
        raise ValueError(
            "expected all tensors to be on the same device as input"
            f" ({input.device}), but got:\n  wqkv={wqkv.device}\n "
            f" input_row_offsets={input_row_offsets.device}\n "
            f" input_scale={input_scale.device}\n "
            f" weight_scale={weight_scale.device}"
            + ("" if bias is None else f"\n  bias={bias.device}")
        )

    # layer_idx must be a scalar on CPU as it's used for indexing
    if layer_idx.device != DeviceRef.CPU():
        raise ValueError(
            "expected layer_idx to be on CPU device, but got"
            f" {layer_idx.device}"
        )

    # for per-tensor quantization, the scale is a scalar. We view it as a 1x1
    # rank-2 tensor so that we can use the same kernel for per-tensor and
    # per-channel quantization.
    if input_scale.shape in [[], [1]]:
        input_scale = input_scale.reshape([1, 1])

    if weight_scale.shape in [[], [1]]:
        weight_scale = weight_scale.reshape([1, 1])

    # Try to infer the quantization config
    if quant_config is not None:
        scales_granularity_mnk = quant_config.scales_granularity_mnk
    else:
        # with out quant_config, we either use per-tensor or per-channel quantization
        # both dynamic and static tensor wise quantization have weight shape [1, 1]
        if (
            input_scale.shape[0] == 1
            and input_scale.shape[1] == 1
            and weight_scale.shape[0] == 1
            and weight_scale.shape[1] == 1
        ):
            scales_granularity_mnk = (-1, -1, -1)  # per-tensor quantization
        elif input_scale.shape[0] == 1 and weight_scale.shape[1] == 1:
            scales_granularity_mnk = (1, 1, -1)  # per-channel quantization
        else:
            raise ValueError(
                (
                    "Can not infer the quantization config from the input"
                    " tensor shapes"
                ),
                "Please provide a quant_config",
            )

    assert kv_params.page_size is not None
    parameters: dict[str, int | str | DType] = {
        "kv_type": kv_params.dtype,
        "m_scale_granularity": scales_granularity_mnk[0],
        "n_scale_granularity": scales_granularity_mnk[1],
        "k_scale_granularity": scales_granularity_mnk[2],
    }

    op_name = "kv_cache.fused_qkv_matmul.ragged.paged.scale"
    values = [
        input,
        input_row_offsets,
        wqkv,
        input_scale,
        weight_scale,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]
    if bias is not None:
        op_name += ".bias"
        values.append(bias)

    output_dim = (
        _output_dim if _output_dim is not None else n_heads * kv_params.head_dim
    )

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [output_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def _fused_qkv_ragged_matmul_scaled_float4(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    input_scale: TensorValue,
    weight_scale: TensorValue,
    tensor_sf: float | TensorValue,
    kv_scales: TensorValue | None = None,
    sf_vector_size: int = 16,
    _output_dim: int | None = None,
) -> TensorValue:
    """Computes fused query, key, and value projections with scaled float4 input and weights.

    Args:
        kv_params: KVCacheParams object containing key-value cache parameters.
        input: TensorValue representing the input tensor with shape
            [M=total_seq_len, K=hidden_dim].
        input_row_offsets: TensorValue indicating the start and end of each
            batch in the input tensor with shape [batch_size + 1].
        wqkv: TensorValue representing the weight tensor with shape
            [N=(num_heads + 2 * num_kv_heads) * head_dim, K=hidden_dim].
        kv_collection: PagedCacheValues object for managing key-value cache.
        layer_idx: TensorValue representing the layer index, expected to have
            dtype uint32.
        n_heads: Number of attention heads.
        input_scale: TensorValue representing the input scale tensor. Shape
            for blockwise scaling is 5D, for example, [2, 3, 32, 4, 4].
        weight_scale: TensorValue representing the weight scale tensor. Shape
            for blockwise scaling is 5D, for example, [2, 34, 32, 4, 4]
        tensor_sf: Buffer-wise scaling factor equal to weight_scale_2 * input_scale (pre-quantization, non-inverted).
        kv_scales: TBD, used in NVFP4 KV cache, see: https://github.com/NVIDIA/TensorRT-LLM/blob/0ffa77af51b272ba27424564ed253096d6f0f11a/tensorrt_llm/_torch/modules/linear.py#L690
        sf_vector_size: Elements that share one block scale, passed to the op
            as ``SF_VECTOR_SIZE``.
        _output_dim: Optional output dimension. If not provided, the output
            dimension will be [n_heads * head_dim].

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    # Device check - all tensors must be on the same device
    tensors_to_check = [wqkv, input_row_offsets, input_scale, weight_scale]

    if not all(t.device == input.device for t in tensors_to_check):
        raise ValueError(
            "expected all tensors to be on the same device as input"
            f" ({input.device}), but got:\n  wqkv={wqkv.device}\n "
            f" input_row_offsets={input_row_offsets.device}\n "
            f" input_scale={input_scale.device}\n "
            f" weight_scale={weight_scale.device}"
        )

    # layer_idx must be a scalar on CPU as it's used for indexing
    if layer_idx.device != DeviceRef.CPU():
        raise ValueError(
            "expected layer_idx to be on CPU device, but got"
            f" {layer_idx.device}"
        )

    # tensor_sf must be a scalar on CPU as it's used for per-tensor scaling
    if isinstance(tensor_sf, float):
        tensor_sf = ops.constant(
            tensor_sf, DType.float32, device=DeviceRef.CPU()
        )
    elif isinstance(tensor_sf, TensorValue):
        tensor_sf = (
            tensor_sf.cast(DType.float32).to(DeviceRef.CPU()).reshape(())
        )
    else:
        raise ValueError(
            "tensor_sf must be either float or a float32 CPU tensor of rank 0."
        )

    assert kv_params.page_size is not None
    parameters: dict[str, int | str | DType] = {
        "dtype": DType.uint8,
        "scale_type": DType.float8_e4m3fn,
        "kv_type": kv_params.dtype,
        "SF_VECTOR_SIZE": sf_vector_size,
    }

    op_name = "kv_cache.fused_qkv_matmul.ragged.paged.scale.float4"
    values = [
        input,
        input_row_offsets,
        wqkv,
        input_scale,
        weight_scale,
        tensor_sf,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]

    output_dim = (
        _output_dim if _output_dim is not None else n_heads * kv_params.head_dim
    )

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [output_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def _fused_qkv_ragged_matmul_scaled_mxfp8(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    input_scale: TensorValue,
    weight_scale: TensorValue,
    _output_dim: int | None = None,
) -> TensorValue:
    """Computes fused QKV projections with MXFP8 block-scaled input and weights.

    The MXFP8 sibling of :func:`_fused_qkv_ragged_matmul_scaled_float4`:
    ``input`` and ``wqkv`` carry ``float8_e4m3fn`` data with E8M0
    (``float8_e8m0fnu``) block scales over 32-element K blocks. The Q
    projection is returned, while K and V are written in place into
    ``kv_collection``.

    Args:
        kv_params: KVCacheParams object containing key-value cache parameters.
        input: Activation tensor, ``float8_e4m3fn`` with shape
            [M=total_seq_len, K=hidden_dim].
        input_row_offsets: TensorValue indicating the start and end of each
            batch in the input tensor with shape [batch_size + 1].
        wqkv: Weight tensor, ``float8_e4m3fn`` with shape
            [N=(num_heads + 2 * num_kv_heads) * head_dim, K=hidden_dim].
        kv_collection: PagedCacheValues object for managing key-value cache.
        layer_idx: Layer index, expected to have dtype uint32 and live on CPU.
        n_heads: Number of attention heads.
        input_scale: E8M0 input block scales; rank-5 SF-atom layout on SM100,
            rank-2 ``[M, K // 32]`` on CDNA4.
        weight_scale: E8M0 weight block scales; rank-5 SF-atom layout on SM100,
            rank-2 ``[N, K // 32]`` on CDNA4.
        _output_dim: Optional output dimension. Defaults to
            ``n_heads * head_dim``.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    tensors_to_check = [wqkv, input_row_offsets, input_scale, weight_scale]
    if not all(t.device == input.device for t in tensors_to_check):
        raise ValueError(
            "expected all tensors to be on the same device as input"
            f" ({input.device}), but got:\n  wqkv={wqkv.device}\n "
            f" input_row_offsets={input_row_offsets.device}\n "
            f" input_scale={input_scale.device}\n "
            f" weight_scale={weight_scale.device}"
        )

    if layer_idx.device != DeviceRef.CPU():
        raise ValueError(
            "expected layer_idx to be on CPU device, but got"
            f" {layer_idx.device}"
        )

    # MXFP8 block scales fully describe the quantization, but the kernel still
    # multiplies by a per-tensor scale, so pass an identity scale on CPU.
    tensor_sf = ops.constant(1.0, DType.float32, device=DeviceRef.CPU())

    assert kv_params.page_size is not None
    parameters: dict[str, int | str | DType] = {
        "dtype": DType.float8_e4m3fn,
        "scale_type": DType.float8_e8m0fnu,
        "kv_type": kv_params.dtype,
        "SF_VECTOR_SIZE": 32,
    }

    # The two ops share every operand but the scale layout: SM100 takes the
    # rank-5 SF-atom interleave, CDNA4 the checkpoint's rank-2 E8M0 scales.
    op_name = (
        "kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp8.amd"
        if _is_amd_gpu()
        else "kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp8"
    )
    values = [
        input,
        input_row_offsets,
        wqkv,
        input_scale,
        weight_scale,
        tensor_sf,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]

    output_dim = (
        _output_dim if _output_dim is not None else n_heads * kv_params.head_dim
    )

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [output_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def _fused_qkv_ragged_matmul_scaled_mxfp6(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    input_scale: TensorValue,
    weight_scale: TensorValue,
    fp6_format: str = "e2m3",
    _output_dim: int | None = None,
) -> TensorValue:
    """Computes fused QKV projections with MXFP6 block-scaled input and weights.

    The MXFP6 sibling of :func:`_fused_qkv_ragged_matmul_scaled_mxfp8`:
    ``input`` and ``wqkv`` carry packed FP6 data as ``uint8`` (four codes per
    three bytes) with E8M0 (``float8_e8m0fnu``) block scales over 32-element K
    blocks. The Q
    projection is returned, while K and V are written in place into
    ``kv_collection``.

    Args:
        kv_params: KVCacheParams object containing key-value cache parameters.
        input: Packed FP6 activations, ``uint8`` with shape
            [M=total_seq_len, K=hidden_dim * 3 // 4].
        input_row_offsets: TensorValue indicating the start and end of each
            batch in the input tensor with shape [batch_size + 1].
        wqkv: Weight tensor, ``uint8`` with shape
            [N=(num_heads + 2 * num_kv_heads) * head_dim,
            K=hidden_dim * 3 // 4].
        kv_collection: PagedCacheValues object for managing key-value cache.
        layer_idx: Layer index, expected to have dtype uint32 and live on CPU.
        n_heads: Number of attention heads.
        input_scale: E8M0 input block scales, rank-2 ``[M, K // 32]``. CDNA4
            reads the plain layout; this path has no SM100 variant.
        weight_scale: E8M0 weight block scales, rank-2 ``[N, K // 32]``.
        fp6_format: The FP6 element encoding, ``"e2m3"`` or ``"e3m2"``.
        _output_dim: Optional output dimension. Defaults to
            ``n_heads * head_dim``.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    tensors_to_check = [wqkv, input_row_offsets, input_scale, weight_scale]
    if not all(t.device == input.device for t in tensors_to_check):
        raise ValueError(
            "expected all tensors to be on the same device as input"
            f" ({input.device}), but got:\n  wqkv={wqkv.device}\n "
            f" input_row_offsets={input_row_offsets.device}\n "
            f" input_scale={input_scale.device}\n "
            f" weight_scale={weight_scale.device}"
        )

    if layer_idx.device != DeviceRef.CPU():
        raise ValueError(
            "expected layer_idx to be on CPU device, but got"
            f" {layer_idx.device}"
        )

    tensor_sf = ops.constant(1.0, DType.float32, device=DeviceRef.CPU())

    assert kv_params.page_size is not None
    parameters: dict[str, int | str | DType] = {
        "dtype": DType.uint8,
        "scale_type": DType.float8_e8m0fnu,
        "kv_type": kv_params.dtype,
        "SF_VECTOR_SIZE": 32,
        "FP6_FORMAT": _fp6_format_code(fp6_format),
    }

    if not _is_amd_gpu():
        raise ValueError(
            "the fused MXFP6 QKV matmul is CDNA4-only; there is no SM100 path"
        )
    op_name = "kv_cache.fused_qkv_matmul.ragged.paged.scale.mxfp6.amd"
    values = [
        input,
        input_row_offsets,
        wqkv,
        input_scale,
        weight_scale,
        tensor_sf,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]

    output_dim = (
        _output_dim if _output_dim is not None else n_heads * kv_params.head_dim
    )

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [output_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def _fused_qkv_index_ragged_matmul_scaled_mxfp8(
    kv_params: KVCacheParams,
    index_kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    index_kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    num_index_heads: int,
    idx_head_dim: int,
    input_scale: TensorValue,
    weight_scale: TensorValue,
) -> tuple[TensorValue, TensorValue]:
    """Computes MiniMax-M3's fused QKV + index-QK projections in one MXFP8 GEMM.

    A 5-way fusion: ``input`` and ``wqkv`` carry ``float8_e4m3fn`` data with
    E8M0 (``float8_e8m0fnu``) block scales over 32-element K blocks. ``wqkv`` is
    the concatenation ``[Wq | Wk | Wv | Wiq | Wik]`` along the output dimension.
    The single matmul output columns route as:

    - ``Q``       -> returned as the first output, shape ``[M, q_dim]``.
    - ``K`` / ``V`` -> scattered in place into the MAIN ``kv_collection``.
    - ``IndexQ``  -> returned as the second output, shape ``[M, iq_dim]``.
    - ``IndexK``  -> scattered in place into the INDEX ``index_kv_collection``
      (MLA cache: single latent head, head 0, K only).

    The fusion is bit-exact to separate QKV and IndexQK matmuls because every
    band boundary lands on a 128-element scale-block boundary for M3.

    Args:
        kv_params: KVCacheParams for the MAIN (K, V) cache (GQA/MHA, non-MLA).
        index_kv_params: KVCacheParams for the INDEX (IndexK) cache; MLA with a
            single latent head (``is_mla=True``, ``n_kv_heads=1`` for M3).
        input: Activation tensor, ``float8_e4m3fn`` with shape
            [M=total_seq_len, K=hidden_dim].
        input_row_offsets: Ragged offsets ``[batch_size + 1]``, uint32.
        wqkv: Concatenated weight ``[Wq | Wk | Wv | Wiq | Wik]``,
            ``float8_e4m3fn``, shape [N_total, K=hidden_dim] where
            ``N_total = q_dim + 2 * kv_dim + iq_dim + ik_dim``.
        kv_collection: PagedCacheValues for the MAIN cache.
        index_kv_collection: PagedCacheValues for the INDEX cache.
        layer_idx: Layer index, uint32 on CPU.
        n_heads: Number of (main) attention heads. ``q_dim = n_heads *
            head_dim``.
        num_index_heads: Number of index Q heads. ``iq_dim = num_index_heads *
            idx_head_dim``.
        idx_head_dim: Index head dimension; also the single-head IndexK width.
        input_scale: E8M0 input block scales in the rank-5 SF-atom layout.
        weight_scale: E8M0 weight block scales in the rank-5 SF-atom layout.

    Returns:
        A tuple ``(q, index_q)`` of bf16 tensors: ``q`` is ``[M, q_dim]`` and
        ``index_q`` is ``[M, iq_dim]``.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    tensors_to_check = [wqkv, input_row_offsets, input_scale, weight_scale]
    if not all(t.device == input.device for t in tensors_to_check):
        raise ValueError(
            "expected all tensors to be on the same device as input"
            f" ({input.device}), but got:\n  wqkv={wqkv.device}\n "
            f" input_row_offsets={input_row_offsets.device}\n "
            f" input_scale={input_scale.device}\n "
            f" weight_scale={weight_scale.device}"
        )

    if layer_idx.device != DeviceRef.CPU():
        raise ValueError(
            "expected layer_idx to be on CPU device, but got"
            f" {layer_idx.device}"
        )

    # MXFP8 block scales fully describe the quantization, but the kernel still
    # multiplies by a per-tensor scale, so pass an identity scale on CPU.
    tensor_sf = ops.constant(1.0, DType.float32, device=DeviceRef.CPU())

    assert kv_params.page_size is not None
    assert index_kv_params.page_size is not None
    iq_dim = num_index_heads * idx_head_dim
    parameters: dict[str, int | str | DType] = {
        "dtype": DType.float8_e4m3fn,
        "scale_type": DType.float8_e8m0fnu,
        "kv_type": kv_params.dtype,
        "index_kv_type": index_kv_params.dtype,
        "SF_VECTOR_SIZE": 32,
        "IQ_DIM": iq_dim,
    }

    # The two ops share every operand but the scale layout: SM100 takes the
    # rank-5 SF-atom interleave, CDNA4 the checkpoint's rank-2 E8M0 scales.
    op_name = (
        "kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp8.amd"
        if _is_amd_gpu()
        else "kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp8"
    )
    values = [
        input,
        input_row_offsets,
        wqkv,
        input_scale,
        weight_scale,
        tensor_sf,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        *index_kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]

    # Two separate outputs: Q [M, q_dim] and IndexQ [M, iq_dim]. The kernel's
    # store-redirect epilogue routes the Q band to the first output and the
    # IndexQ band to the second, so the downstream reshapes stay contiguous
    # views (no split/copy).
    q_dim = n_heads * kv_params.head_dim

    results = ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [q_dim],
                device=input.device,
            ),
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [iq_dim],
                device=input.device,
            ),
        ],
        parameters=parameters,
    )
    return (results[0].tensor, results[1].tensor)


@_rejects_split_head_dims
def _fused_qkv_index_ragged_matmul_scaled_mxfp6(
    kv_params: KVCacheParams,
    index_kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    index_kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    num_index_heads: int,
    idx_head_dim: int,
    input_scale: TensorValue,
    weight_scale: TensorValue,
    fp6_format: str = "e2m3",
) -> tuple[TensorValue, TensorValue]:
    """Computes MiniMax-M3's fused QKV + index-QK projections in one MXFP6 GEMM.

    A 5-way fusion: ``input`` and ``wqkv`` carry packed FP6 data as ``uint8``
    (four codes per three bytes) with E8M0 (``float8_e8m0fnu``) block scales
    over 32-element K blocks. ``wqkv`` is the concatenation
    ``[Wq | Wk | Wv | Wiq | Wik]`` along the output dimension.
    The single matmul output columns route as:

    - ``Q``       -> returned as the first output, shape ``[M, q_dim]``.
    - ``K`` / ``V`` -> scattered in place into the MAIN ``kv_collection``.
    - ``IndexQ``  -> returned as the second output, shape ``[M, iq_dim]``.
    - ``IndexK``  -> scattered in place into the INDEX ``index_kv_collection``
      (MLA cache: single latent head, head 0, K only).

    Band boundaries land on M3's 128-element scale blocks, so the per-column
    scale lookup matches the split matmuls. The CDNA4 tile picks its split-K
    factor from N, so the concatenated and split GEMMs may still reduce K in a
    different order and differ by a bf16 ULP; see
    `test_fused_qkv_index_matmul_scale_mxfp6.mojo`.

    Args:
        kv_params: KVCacheParams for the MAIN (K, V) cache (GQA/MHA, non-MLA).
        index_kv_params: KVCacheParams for the INDEX (IndexK) cache; MLA with a
            single latent head (``is_mla=True``, ``n_kv_heads=1`` for M3).
        input: Packed FP6 activations, ``uint8`` with shape
            [M=total_seq_len, K=hidden_dim * 3 // 4].
        input_row_offsets: Ragged offsets ``[batch_size + 1]``, uint32.
        wqkv: Concatenated weight ``[Wq | Wk | Wv | Wiq | Wik]``,
            ``uint8``, shape [N_total, K=hidden_dim * 3 // 4] where
            ``N_total = q_dim + 2 * kv_dim + iq_dim + ik_dim``.
        kv_collection: PagedCacheValues for the MAIN cache.
        index_kv_collection: PagedCacheValues for the INDEX cache.
        layer_idx: Layer index, uint32 on CPU.
        n_heads: Number of (main) attention heads. ``q_dim = n_heads *
            head_dim``.
        num_index_heads: Number of index Q heads. ``iq_dim = num_index_heads *
            idx_head_dim``.
        idx_head_dim: Index head dimension; also the single-head IndexK width.
        input_scale: E8M0 input block scales, rank-2 ``[M, K // 32]``.
            CDNA4 reads the plain layout, not SM100's SF-atom interleave.
        weight_scale: E8M0 weight block scales, rank-2 ``[N_total, K // 32]``.
        fp6_format: FP6 encoding of both operands, ``e2m3`` or ``e3m2``.

    Returns:
        A tuple ``(q, index_q)`` of bf16 tensors: ``q`` is ``[M, q_dim]`` and
        ``index_q`` is ``[M, iq_dim]``.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    tensors_to_check = [wqkv, input_row_offsets, input_scale, weight_scale]
    if not all(t.device == input.device for t in tensors_to_check):
        raise ValueError(
            "expected all tensors to be on the same device as input"
            f" ({input.device}), but got:\n  wqkv={wqkv.device}\n "
            f" input_row_offsets={input_row_offsets.device}\n "
            f" input_scale={input_scale.device}\n "
            f" weight_scale={weight_scale.device}"
        )

    if layer_idx.device != DeviceRef.CPU():
        raise ValueError(
            "expected layer_idx to be on CPU device, but got"
            f" {layer_idx.device}"
        )

    tensor_sf = ops.constant(1.0, DType.float32, device=DeviceRef.CPU())

    assert kv_params.page_size is not None
    assert index_kv_params.page_size is not None
    iq_dim = num_index_heads * idx_head_dim
    parameters: dict[str, int | str | DType] = {
        "dtype": DType.uint8,
        "scale_type": DType.float8_e8m0fnu,
        "kv_type": kv_params.dtype,
        "index_kv_type": index_kv_params.dtype,
        "SF_VECTOR_SIZE": 32,
        "FP6_FORMAT": _fp6_format_code(fp6_format),
        "IQ_DIM": iq_dim,
    }

    if not _is_amd_gpu():
        raise ValueError("the fused MXFP6 QKV+IndexQK matmul is CDNA4-only")
    op_name = "kv_cache.fused_qkv_index_matmul.ragged.paged.scale.mxfp6.amd"
    values = [
        input,
        input_row_offsets,
        wqkv,
        input_scale,
        weight_scale,
        tensor_sf,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        *index_kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]

    q_dim = n_heads * kv_params.head_dim

    results = ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [q_dim],
                device=input.device,
            ),
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape[:-1] + [iq_dim],
                device=input.device,
            ),
        ],
        parameters=parameters,
    )
    return (results[0].tensor, results[1].tensor)


@_rejects_split_head_dims
def _fused_qkv_index_ragged_matmul(
    kv_params: KVCacheParams,
    index_kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    index_kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    num_index_heads: int,
    idx_head_dim: int,
) -> TensorValue:
    """Computes MiniMax-M3's fused QKV + index-QK projections in one BF16 GEMM.

    Non-scaled BF16 analog of ``_fused_qkv_index_ragged_matmul_scaled_mxfp8``: a
    5-way fusion over the concatenated weight ``[Wq | Wk | Wv | Wiq | Wik]``
    (along the output dimension), with no block-scaling operands. ``input`` and
    ``wqkv`` are uniform ``bfloat16`` (attention in M3 is not quantized). The
    single matmul output columns route as:

    - ``Q``       -> returned combined output, columns ``[0, q_dim)``.
    - ``K`` / ``V`` -> scattered in place into the MAIN ``kv_collection``.
    - ``IndexQ``  -> returned combined output, columns
      ``[q_dim, q_dim + iq_dim)`` (packed right after ``Q``).
    - ``IndexK``  -> scattered in place into the INDEX ``index_kv_collection``
      (MLA cache: single latent head, head 0, K only).

    The model code splits the returned tensor into ``Q`` and ``IndexQ`` via
    ``ops.split``.

    Args:
        kv_params: KVCacheParams for the MAIN (K, V) cache (GQA/MHA, non-MLA).
        index_kv_params: KVCacheParams for the INDEX (IndexK) cache; MLA with a
            single latent head (``is_mla=True``, ``n_kv_heads=1`` for M3).
        input: Activation tensor, ``bfloat16`` with shape
            [M=total_seq_len, K=hidden_dim].
        input_row_offsets: Ragged offsets ``[batch_size + 1]``, uint32.
        wqkv: Concatenated weight ``[Wq | Wk | Wv | Wiq | Wik]``, ``bfloat16``,
            shape [N_total, K=hidden_dim] where
            ``N_total = q_dim + 2 * kv_dim + iq_dim + ik_dim``.
        kv_collection: PagedCacheValues for the MAIN cache.
        index_kv_collection: PagedCacheValues for the INDEX cache.
        layer_idx: Layer index, uint32 on CPU.
        n_heads: Number of (main) attention heads. ``q_dim = n_heads *
            head_dim``.
        num_index_heads: Number of index Q heads. ``iq_dim = num_index_heads *
            idx_head_dim``.
        idx_head_dim: Index head dimension; also the single-head IndexK width.

    Returns:
        Combined ``[M, q_dim + iq_dim]`` tensor (Q then IndexQ), dtype = input's.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(input=input, wqkv=wqkv)

    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    tensors_to_check = [wqkv, input_row_offsets]
    if not all(t.device == input.device for t in tensors_to_check):
        raise ValueError(
            "expected all tensors to be on the same device as input"
            f" ({input.device}), but got:\n  wqkv={wqkv.device}\n "
            f" input_row_offsets={input_row_offsets.device}"
        )

    if layer_idx.device != DeviceRef.CPU():
        raise ValueError(
            "expected layer_idx to be on CPU device, but got"
            f" {layer_idx.device}"
        )

    assert kv_params.page_size is not None
    assert index_kv_params.page_size is not None
    iq_dim = num_index_heads * idx_head_dim
    parameters: dict[str, int | str | DType] = {
        "kv_type": kv_params.dtype,
        "index_kv_type": index_kv_params.dtype,
        "IQ_DIM": iq_dim,
    }

    op_name = "kv_cache.fused_qkv_index_matmul.ragged.paged"
    values = [
        input,
        input_row_offsets,
        wqkv,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        *index_kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]

    # Combined output: Q (n_heads * head_dim) then IndexQ (iq_dim).
    output_dim = n_heads * kv_params.head_dim + iq_dim

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=input.shape[:-1] + [output_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def unfused_qkv_ragged_matmul_gguf_quantized(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    n_heads: int,
    q_weight: TensorValue,
    k_weight: TensorValue,
    v_weight: TensorValue,
    quantization_encoding_q: QuantizationEncoding,
    quantization_encoding_k: QuantizationEncoding,
    quantization_encoding_v: QuantizationEncoding,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
) -> TensorValue:
    """Computes fused query, key, and value projections with ragged input.

    The weight matrices are quantized, so a ``quantization_config`` must be
    provided.

    ``input`` and ``input_row_offsets`` are used together to implement the ragged
    tensor.
    ``input_row_offsets`` indicates where each batch starts and ends in ``input``

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(DType.float32, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    if (
        not quantization_encoding_q.is_gguf
        or not quantization_encoding_k.is_gguf
        or not quantization_encoding_v.is_gguf
    ):
        raise ValueError(
            "expected quantization_encoding_q, quantization_encoding_k, and"
            " quantization_encoding_v to be gguf, was"
            f" {quantization_encoding_q}, {quantization_encoding_k}, and"
            f" {quantization_encoding_v}"
        )

    assert kv_params.page_size is not None
    parameters: dict[str, int | str | DType] = {
        "quantization_encoding_q": quantization_encoding_q.name,
        "quantization_encoding_k": quantization_encoding_k.name,
        "quantization_encoding_v": quantization_encoding_v.name,
    }

    return ops.inplace_custom(
        "kv_cache.unfused_qkv_matmul.ragged.paged.gguf_quantized",
        device=input.device,
        values=[
            input,
            input_row_offsets,
            repack_gguf_quantized_weights(q_weight, quantization_encoding_q),
            repack_gguf_quantized_weights(k_weight, quantization_encoding_k),
            repack_gguf_quantized_weights(v_weight, quantization_encoding_v),
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
        ],
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=input.shape[:-1] + [n_heads * kv_params.head_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def fused_qkv_ragged_matmul_quantized(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    wqkv: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    quantization_config: QuantizationConfig,
    perm_idx: TensorValue | None = None,
    bias: TensorValue | None = None,
) -> TensorValue:
    """Computes fused query, key, and value projections with ragged input.

    The weight matrices are quantized, so a ``quantization_config`` must be
    provided.

    ``input`` and ``input_row_offsets`` are used together to implement the ragged
    tensor.
    ``input_row_offsets`` indicates where each batch starts and ends in ``input``

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    input_rank_expected = 2
    _check_rank(input_rank_expected, input=input)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    # In the group-wise quantization scheme, every `group_size` quantized weights
    # share the same scale. If `has_zp` is `True`, there is also a group-wise zero
    # point that need to be subtracted from the quantized weights.
    # Since the new extensibility API doesn't currently support `bool` type parameters,
    # we pass `has_zp` as an integer (`has_zp_int`).
    # For GPTQ, `has_zp_int` will always be 0.
    parameters: dict[str, int | str | DType] = {
        "group_size": quantization_config.group_size,
        "has_zp_int": 0,
    }
    if perm_idx:
        input = ops.gather(input, TensorValue(perm_idx), axis=1)
        perm_idx = perm_idx.to(input.type.device or DeviceRef.CPU())
        wqkv = ops.custom(
            "GPTQ_gpu_repack_b4_g128_desc_act",
            wqkv.device,
            [wqkv, perm_idx],
            out_types=[
                TensorType(
                    DType.uint8,
                    ((wqkv.shape[1], wqkv.shape[0])),
                    device=input.type.device or DeviceRef.CPU(),
                )
            ],
        )[0].tensor
    else:
        wqkv = ops.custom(
            "GPTQ_gpu_repack_b4_g128",
            wqkv.device,
            [
                wqkv,
            ],
            out_types=[
                TensorType(
                    DType.uint8,
                    ((wqkv.shape[1], wqkv.shape[0])),
                    device=input.type.device or DeviceRef.CPU(),
                )
            ],
        )[0].tensor

    args = [
        input,
        input_row_offsets,
        wqkv,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]
    if bias is not None:
        args.append(bias)
        bias_name_str = "bias."
    else:
        bias_name_str = ""

    op_name = f"kv_cache.fused_qkv_matmul.ragged.paged.{bias_name_str}quantized"

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=args,
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=input.shape[:-1] + [n_heads * kv_params.head_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def matmul_kv_cache_ragged(
    kv_params: KVCacheParams,
    hidden_states: TensorValue,
    input_row_offsets: TensorValue,
    weight: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
) -> None:
    """Computes key and value projections with ragged input.

    `hidden_states` and `input_row_offsets` are used together to
    implement the ragged tensor.
    `input_row_offsets` indicates where each batch starts and ends in `input`
    """
    _check_same_dtype(hidden_states=hidden_states, weight=weight)

    hidden_states_rank_expected = 2
    _check_rank(hidden_states_rank_expected, hidden_states=hidden_states)

    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets)

    op_name = "kv_cache.kv_matmul.ragged.paged"

    ops.inplace_custom(
        name=op_name,
        device=hidden_states.device,
        values=[
            hidden_states,
            input_row_offsets,
            weight,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
        ],
    )


@_rejects_split_head_dims
def matmul_k_cache_ragged(
    kv_params: KVCacheParams,
    hidden_states: TensorValue,
    input_row_offsets: TensorValue,
    weight: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
) -> None:
    """Computes key projections with ragged input.

    `hidden_states` and `input_row_offsets` are used together to
    implement the ragged tensor.
    `input_row_offsets` indicates where each batch starts and ends in `input`
    """
    _check_same_dtype(hidden_states=hidden_states, weight=weight)

    hidden_states_rank_expected = 2
    _check_rank(hidden_states_rank_expected, hidden_states=hidden_states)

    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets)

    op_name = "kv_cache.k_matmul.ragged.paged"

    ops.inplace_custom(
        name=op_name,
        device=hidden_states.device,
        values=[
            hidden_states,
            input_row_offsets,
            weight,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
        ],
    )


@_rejects_split_head_dims
def matmul_k_cache_ragged_scaled_float8(
    kv_params: KVCacheParams,
    hidden_states: TensorValue,
    input_row_offsets: TensorValue,
    weight: TensorValue,
    input_scale: TensorValue,
    weight_scale: TensorValue,
    kv_collection: PagedCacheValues,
    scales_granularity_mnk: tuple[int, int, int],
    layer_idx: TensorValue,
) -> None:
    """Computes key projections with ragged input with FP8 block scaling.

    Args:
        kv_params: KVCacheParams object containing key-value cache parameters.
        hidden_states: TensorValue representing the input tensor with shape
            [M=total_seq_len, K=hidden_dim].
        input_row_offsets: TensorValue indicating the start and end of each
            batch in the input tensor with shape [batch_size + 1].
        weight: TensorValue representing the weight tensor with shape
            [N=num_heads, K=hidden_dim].
        input_scale: TensorValue representing the input scale tensor with shape
            [ceildiv(K / BLOCK_SIZE_K), ceildiv(M / BLOCK_SIZE_M)].
        weight_scale: TensorValue representing the weight scale tensor with
            shape [ceildiv(N / BLOCK_SIZE_N), ceildiv(K / BLOCK_SIZE_K)].
        kv_collection: PagedCacheValues object for managing key-value cache.
        scales_granularity_mnk: tuple[int, int, int] representing the
            scaling (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K).
        layer_idx: TensorValue representing the layer index, expected to have
            dtype uint32.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_same_dtype(hidden_states=hidden_states, weight=weight)

    hidden_states_rank_expected = 2
    _check_rank(hidden_states_rank_expected, hidden_states=hidden_states)

    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    op_name = "kv_cache.k_matmul.ragged.paged.scale"

    parameters: dict[str, bool | int | str | DType] = {
        "m_scale_granularity": scales_granularity_mnk[0],
        "n_scale_granularity": scales_granularity_mnk[1],
        "k_scale_granularity": scales_granularity_mnk[2],
    }

    ops.inplace_custom(
        name=op_name,
        device=hidden_states.device,
        values=[
            hidden_states,
            input_row_offsets,
            weight,
            input_scale,
            weight_scale,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
        ],
        parameters=parameters,
    )


def fused_qk_ragged_rope(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    freqs_cis: TensorValue,
    layer_idx: TensorValue,
    interleaved: bool = True,
    position_ids: TensorValue | None = None,
    mrope_section: list[int] | None = None,
) -> TensorValue:
    """Applies RoPE to ragged queries and to the keys in the paged KV cache.

    Rotates ``input`` and returns the result, and rotates the layer's keys
    for the new tokens in place in ``kv_collection``. ``input`` and
    ``input_row_offsets`` together form the ragged tensor:
    ``input_row_offsets`` indicates where each sequence starts and ends in
    ``input``. If ``input`` has a dtype other than ``freqs_cis``'s, it is cast
    to the dtype of ``freqs_cis`` for the computation and cast back after.

    When ``freqs_cis`` is narrower than the head, only the last
    ``rope_dim`` columns of each head are rotated.

    With ``position_ids``, the op uses those explicit positions in place of
    ``cache_length + token_idx``, as 3D RoPE in models like Qwen2.5-VL does.

    For a cache whose key and value head dims differ, ``input`` is
    ``head_dim`` wide and the keys rotated in the cache are the rows' first
    ``head_dim`` columns.

    Args:
        kv_params: The KV cache parameters.
        input: The queries, ``[total_seq_len, n_heads, head_dim]``.
        input_row_offsets: The uint32 ragged offsets, ``[batch_size + 1]``.
        kv_collection: The paged KV cache collection whose keys the op
            rotates.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, rope_dim]``, where
            ``rope_dim`` is at most ``head_dim``.
        layer_idx: The uint32 layer index of the cache to rotate.
        interleaved: Whether ``freqs_cis`` uses the interleaved RoPE
            pattern. Defaults to ``True``.
        position_ids: The optional ragged 2D uint32 array of position IDs,
            ``[num_sections, total_seq_len]``. If ``None``, each token's
            position is ``cache_length + token_idx``. When
            ``num_sections > 1``, ``mrope_section`` must be provided to
            indicate each section of the ``head_dim`` to apply RoPE to.
        mrope_section: The optional list of integers indicating the section
            of the ``head_dim`` to apply RoPE to, one entry per row of
            ``position_ids``. Must be used with ``position_ids``.

    Returns:
        The rotated queries, with the shape and dtype of ``input``.

    Raises:
        ValueError: If ``kv_params`` and ``kv_collection`` disagree on whether
            the key and value head dims differ, or an argument is
            unsupported. This includes when ``input_row_offsets``,
            ``layer_idx``, or ``position_ids`` is not uint32,
            ``position_ids`` is not rank 2, ``position_ids`` comes with a
            split cache, ``input`` is not ``kv_params.head_dim`` wide for a
            split cache, or ``mrope_section``'s length differs from
            ``position_ids.shape[0]``.
    """
    split = kv_collection.split_head_dims is not None
    if split != kv_params.has_split_head_dims:
        raise ValueError(
            "kv_params and kv_collection disagree on whether the cache's key"
            " and value head dims differ"
        )
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )

    parameters: dict[str, bool | int | str | DType] = {
        "interleaved": interleaved,
        "cache_dtype": kv_params.dtype,
    }
    if split:
        if position_ids is not None:
            raise ValueError(
                "position_ids are not supported for a cache whose key and"
                " value head dims differ"
            )
        if input.shape[-1] != kv_params.head_dim:
            raise ValueError(
                f"expected input head dim {kv_params.head_dim}, got"
                f" {input.shape[-1]}"
            )
        assert kv_params.v_head_dim is not None
        parameters["v_head_dim"] = kv_params.v_head_dim

    if position_ids is not None:
        _check_dtype(DType.uint32, position_ids=position_ids)
        _check_rank(2, position_ids=position_ids)
        if mrope_section is not None:
            if len(mrope_section) != position_ids.shape[0]:
                raise ValueError(
                    "expected mrope_section to have length"
                    f" {position_ids.shape[0]}, was {len(mrope_section)}"
                )
            # multiplied by 2 because the kernel expects the section to be in terms of head_dim,
            # then calculate the prefix sum of the section
            mrope_section = [x * 2 for x in mrope_section]
            mrope_section = [
                sum(mrope_section[: i + 1]) for i in range(len(mrope_section))
            ]
            # convert mrope_section to a string, with each element separated by "_"
            parameters["mrope_section"] = "_".join(
                str(x) for x in mrope_section
            )
        else:
            parameters["mrope_section"] = ""

    if position_ids is not None:
        op_name = "kv_cache.fused_qk_rope.ragged.paged.with_position_id"
        values = [
            input,
            input_row_offsets,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            freqs_cis,
            position_ids,
            layer_idx,
        ]
    else:
        op_name = "kv_cache.fused_qk_rope.ragged.paged"
        values = [
            input,
            input_row_offsets,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            freqs_cis,
            layer_idx,
        ]

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=input.dtype, shape=input.shape, device=input.device
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def fused_qk_ragged_rms_norm(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    q_gamma: TensorValue,
    k_gamma: TensorValue,
    epsilon: float | np.floating[Any],
    layer_idx: TensorValue,
    weight_offset: float | np.floating[Any],
    multiply_before_cast: bool = True,
) -> TensorValue:
    """Computes fused query-key RMSNorm with ragged inputs and paged KV cache.

    This function applies per-head RMSNorm to the query tensor and to the new
    key entries already written into the paged KV cache. The query tensor is
    returned as a new tensor with the same shape and dtype as ``input``. The key
    cache is normalized in place for only the newly written entries described by
    ``input_row_offsets``.

    Args:
        kv_params: The KV cache parameters.
        input: The query tensor of shape ``[total_seq_len, n_heads, head_dim]``.
        input_row_offsets: The ragged tensor offsets indicating where each
            batch starts and ends in ``input``. Must have dtype ``uint32``.
        kv_collection: The paged KV cache collection containing the key cache.
        q_gamma: The rank-1 query RMSNorm weight. Its size must match
            ``kv_params.head_dim``.
        k_gamma: The rank-1 key RMSNorm weight. Its size must match
            ``q_gamma`` and ``kv_params.head_dim``.
        epsilon: The RMSNorm epsilon value.
        layer_idx: The layer index for the KV cache. Must have dtype ``uint32``.
        weight_offset: The constant offset added to each RMSNorm weight.
        multiply_before_cast: Whether to multiply by the effective weight before
            casting to the output dtype.

    Returns:
        The normalized query tensor with the same shape and dtype as ``input``.

    Raises:
        ValueError: This includes when the input ranks are invalid, the row
            offset or layer index dtypes are invalid, the gamma weights have
            different sizes, or the gamma size does not match the head
            dimension.
    """
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )
    _check_rank(3, input=input)
    _check_rank(1, q_gamma=q_gamma, k_gamma=k_gamma)

    if q_gamma.shape[0] != k_gamma.shape[0]:
        raise ValueError(
            "expected q_gamma and k_gamma to have the same size, got"
            f" {q_gamma.shape[0]} and {k_gamma.shape[0]}"
        )
    if q_gamma.shape[0] != kv_params.head_dim:
        raise ValueError(
            "fused_qk_ragged_rms_norm requires full per-head normalization;"
            f" expected gamma size {kv_params.head_dim} but got"
            f" {q_gamma.shape[0]}"
        )
    if input.shape[2] != kv_params.head_dim:
        raise ValueError(
            "expected input head_dim to match kv_params.head_dim, got"
            f" {input.shape[2]} and {kv_params.head_dim}"
        )

    parameters: dict[str, int | str | DType | bool] = {
        "multiply_before_cast": multiply_before_cast,
    }
    assert kv_params.page_size is not None

    return ops.inplace_custom(
        "kv_cache.fused_qk_rms_norm.ragged.paged",
        device=input.device,
        values=[
            input,
            input_row_offsets,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            q_gamma,
            k_gamma,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
            layer_idx,
            ops.constant(weight_offset, input.dtype, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=input.dtype, shape=input.shape, device=input.device
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def fused_qk_rms_norm_rope_ragged(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    q_gamma: TensorValue,
    k_gamma: TensorValue,
    freqs_cis: TensorValue,
    epsilon: float | np.floating[Any],
    layer_idx: TensorValue,
    weight_offset: float | np.floating[Any],
    interleaved: bool = True,
    multiply_before_cast: bool = True,
    q_out_dtype: DType | None = None,
) -> TensorValue:
    """Computes fused per-head RMSNorm and RoPE with ragged inputs and paged KV cache.

    This fuses :obj:`fused_qk_ragged_rms_norm` and :obj:`fused_qk_ragged_rope`
    into a single GPU launch. It applies per-head RMSNorm to the query tensor
    and to the new key entries written into the paged KV cache, then applies
    RoPE to the normalized values. The query tensor is returned as a new tensor
    with the same shape as ``input``, at ``q_out_dtype`` (default
    ``input.dtype``); the key cache is updated in place for the newly written
    entries.

    The RoPE dimension is taken from ``freqs_cis.shape[1]``. When it is smaller
    than the head dimension, RoPE is applied only to the prefix
    ``[0, rope_dim)`` of each head (non-interleaved layout) and the suffix is
    left un-roped, matching :obj:`fused_qk_ragged_rope`.

    Args:
        kv_params: The KV cache parameters.
        input: The query tensor of shape ``[total_seq_len, n_heads, head_dim]``.
        input_row_offsets: The ragged tensor offsets indicating where each
            batch starts and ends in ``input``. Must have dtype ``uint32``.
        kv_collection: The paged KV cache collection containing the key cache.
        q_gamma: The rank-1 query RMSNorm weight. Its size must match
            ``kv_params.head_dim``.
        k_gamma: The rank-1 key RMSNorm weight. Its size must match ``q_gamma``
            and ``kv_params.head_dim``.
        freqs_cis: The RoPE frequency tensor. Its second dimension determines
            the RoPE dimension. Must share ``input``'s dtype, or be
            ``float32`` (the kernel upcasts freqs to the fp32 accumulator, so a
            higher-precision table is consumed losslessly).
        epsilon: The RMSNorm epsilon value.
        layer_idx: The layer index for the KV cache. Must have dtype ``uint32``.
        weight_offset: The constant offset added to each RMSNorm weight.
        interleaved: Whether to use the interleaved RoPE pattern.
        multiply_before_cast: Whether to multiply by the effective weight
            before rounding the RMSNorm result to ``input``'s dtype. Governs
            that round only, not the ``q_out_dtype`` cast.
        q_out_dtype: Dtype of the returned query tensor (default
            ``input.dtype``). Q rounds to ``input.dtype`` first, so this equals
            a separate ``ops.cast`` bit for bit.

    Returns:
        The normalized and RoPE-applied query tensor with the same shape as
        ``input``, at ``q_out_dtype``.

    Raises:
        ValueError: If the input ranks are invalid, the row offset or layer
            index dtypes are invalid, the gamma weights have different sizes,
            the gamma size does not match the head dimension, or ``freqs_cis``
            dtype neither matches ``input`` nor is ``float32``.
    """
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )
    _check_rank(3, input=input)
    _check_rank(1, q_gamma=q_gamma, k_gamma=k_gamma)
    _check_rank(2, freqs_cis=freqs_cis)

    if q_gamma.shape[0] != k_gamma.shape[0]:
        raise ValueError(
            "expected q_gamma and k_gamma to have the same size, got"
            f" {q_gamma.shape[0]} and {k_gamma.shape[0]}"
        )
    if q_gamma.shape[0] != kv_params.head_dim:
        raise ValueError(
            "fused_qk_rms_norm_rope_ragged requires full per-head"
            f" normalization; expected gamma size {kv_params.head_dim} but got"
            f" {q_gamma.shape[0]}"
        )
    if input.shape[2] != kv_params.head_dim:
        raise ValueError(
            "expected input head_dim to match kv_params.head_dim, got"
            f" {input.shape[2]} and {kv_params.head_dim}"
        )
    # The kernel is freq-dtype-parametric: it loads freqs_cis and upcasts to
    # the fp32 accumulator before the RoPE rotation, so a higher-precision
    # (fp32) freqs table is consumed losslessly regardless of the input dtype.
    # Allow fp32 freqs with a lower-precision input; otherwise require a match.
    if freqs_cis.dtype != input.dtype and freqs_cis.dtype != DType.float32:
        raise ValueError(
            "expected freqs_cis dtype to match input dtype (or be float32),"
            f" got {freqs_cis.dtype} and {input.dtype}"
        )

    parameters: dict[str, bool | int | str | DType] = {
        "interleaved": interleaved,
        "multiply_before_cast": multiply_before_cast,
    }
    assert kv_params.page_size is not None

    return ops.inplace_custom(
        "kv_cache.fused_qk_rms_norm_rope.ragged.paged",
        device=input.device,
        values=[
            input,
            input_row_offsets,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            q_gamma,
            k_gamma,
            freqs_cis,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
            layer_idx,
            ops.constant(weight_offset, input.dtype, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=q_out_dtype or input.dtype,
                shape=input.shape,
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def fused_dual_qk_rms_norm_rope_ragged(
    main_kv_params: KVCacheParams,
    index_kv_params: KVCacheParams,
    main_input: TensorValue,
    index_input: TensorValue,
    input_row_offsets: TensorValue,
    main_kv_collection: PagedCacheValues,
    index_kv_collection: PagedCacheValues,
    q_main_gamma: TensorValue,
    k_main_gamma: TensorValue,
    q_index_gamma: TensorValue,
    k_index_gamma: TensorValue,
    freqs_cis: TensorValue,
    main_epsilon: float | np.floating[Any],
    index_epsilon: float | np.floating[Any],
    layer_idx: TensorValue,
    weight_offset: float | np.floating[Any],
    interleaved: bool = True,
    multiply_before_cast: bool = True,
    q_main_out_dtype: DType | None = None,
) -> tuple[TensorValue, TensorValue]:
    """Fuses two :obj:`fused_qk_rms_norm_rope_ragged` launches into one.

    MiniMax-M3 sparse layers apply the fused per-head RMSNorm+RoPE op twice back
    to back: once for the main GQA Q / K cache and once for the lightning
    indexer's IndexQ / index-K cache. Both bands read (disjoint) slices of the
    same combined QKV+IndexQ matmul output, share ``input_row_offsets``, and
    share ``freqs_cis``, so this runs them in a single GPU launch. Each band's Q
    is returned as a separate tensor; each band's key cache is updated in place.

    All per-head RoPE geometry (dtype, ``freqs_cis.shape[1]`` rope dim,
    ``interleaved``, head dim) must be identical across the two bands; a
    divergence trips a compile-time assert in the kernel rather than silently
    mis-roping a band. The two caches may differ in KV-head count, so this is
    bit-exact to two separate :obj:`fused_qk_rms_norm_rope_ragged` calls,
    including when ``q_main_out_dtype`` narrows the main band.

    Args:
        main_kv_params: KV cache parameters for the main (GQA) cache.
        index_kv_params: KV cache parameters for the index-K cache.
        main_input: The main Q tensor ``[total_seq_len, n_heads, head_dim]``.
        index_input: The indexer Q tensor
            ``[total_seq_len, num_index_heads, head_dim]``.
        input_row_offsets: Ragged offsets shared by both bands. Dtype ``uint32``.
        main_kv_collection: Paged cache holding the main key cache.
        index_kv_collection: Paged cache holding the index-K cache.
        q_main_gamma: Rank-1 main-Q RMSNorm weight (size ``head_dim``).
        k_main_gamma: Rank-1 main-K RMSNorm weight (size ``head_dim``).
        q_index_gamma: Rank-1 index-Q RMSNorm weight (size ``head_dim``).
        k_index_gamma: Rank-1 index-K RMSNorm weight (size ``head_dim``).
        freqs_cis: The shared RoPE frequency table. Its second dimension is the
            RoPE dim. Must share the input dtype or be ``float32``.
        main_epsilon: RMSNorm epsilon for the main band.
        index_epsilon: RMSNorm epsilon for the indexer band.
        layer_idx: The layer index for both caches. Dtype ``uint32``.
        weight_offset: Constant offset added to each RMSNorm weight.
        interleaved: Whether to use the interleaved RoPE pattern (both bands).
        multiply_before_cast: Whether to multiply by the effective weight
            before rounding the RMSNorm result to ``input``'s dtype. Governs
            that round only, not the ``q_main_out_dtype`` cast.
        q_main_out_dtype: Dtype of the returned main query tensor (default
            ``main_input.dtype``); the index band is not retypable. Q rounds to
            ``main_input.dtype`` first, so this equals a separate ``ops.cast``.

    Returns:
        A tuple ``(q_main, q_index)`` of the normalized + RoPE-applied query
        tensors, shaped like ``main_input`` / ``index_input``. ``q_index`` keeps
        ``index_input``'s dtype; ``q_main`` is at ``q_main_out_dtype``.

    Raises:
        ValueError: On invalid ranks/dtypes, mismatched gamma sizes, a gamma
            size that does not match its head dim, a head-dim mismatch between
            the two bands, or a ``freqs_cis`` dtype that neither matches the
            input nor is ``float32``.
    """
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )
    _check_rank(3, main_input=main_input, index_input=index_input)
    _check_rank(
        1,
        q_main_gamma=q_main_gamma,
        k_main_gamma=k_main_gamma,
        q_index_gamma=q_index_gamma,
        k_index_gamma=k_index_gamma,
    )
    _check_rank(2, freqs_cis=freqs_cis)

    for name, q_gamma, k_gamma, kv_params, input in (
        ("main", q_main_gamma, k_main_gamma, main_kv_params, main_input),
        ("index", q_index_gamma, k_index_gamma, index_kv_params, index_input),
    ):
        if q_gamma.shape[0] != k_gamma.shape[0]:
            raise ValueError(
                f"expected {name} q_gamma and k_gamma to have the same size,"
                f" got {q_gamma.shape[0]} and {k_gamma.shape[0]}"
            )
        if q_gamma.shape[0] != kv_params.head_dim:
            raise ValueError(
                "fused_dual_qk_rms_norm_rope_ragged requires full per-head"
                f" normalization; expected {name} gamma size"
                f" {kv_params.head_dim} but got {q_gamma.shape[0]}"
            )
        if input.shape[2] != kv_params.head_dim:
            raise ValueError(
                f"expected {name} input head_dim to match kv_params.head_dim,"
                f" got {input.shape[2]} and {kv_params.head_dim}"
            )

    if main_kv_params.head_dim != index_kv_params.head_dim:
        raise ValueError(
            "fused_dual_qk_rms_norm_rope_ragged requires both bands to share"
            f" head_dim, got {main_kv_params.head_dim} (main) and"
            f" {index_kv_params.head_dim} (index)"
        )
    # The kernel loads freqs_cis and upcasts to the fp32 accumulator, so an fp32
    # table is consumed losslessly regardless of the input dtype.
    if freqs_cis.dtype != main_input.dtype and freqs_cis.dtype != DType.float32:
        raise ValueError(
            "expected freqs_cis dtype to match input dtype (or be float32),"
            f" got {freqs_cis.dtype} and {main_input.dtype}"
        )

    parameters: dict[str, bool | int | str | DType] = {
        "interleaved": interleaved,
        "multiply_before_cast": multiply_before_cast,
    }
    assert main_kv_params.page_size is not None
    assert index_kv_params.page_size is not None

    results = ops.inplace_custom(
        "kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual",
        device=main_input.device,
        values=[
            main_input,
            index_input,
            input_row_offsets,
            *main_kv_collection.flatten_without_attention_dispatch_metadata(),
            *index_kv_collection.flatten_without_attention_dispatch_metadata(),
            q_main_gamma,
            k_main_gamma,
            q_index_gamma,
            k_index_gamma,
            freqs_cis,
            ops.constant(main_epsilon, DType.float32, device=DeviceRef.CPU()),
            ops.constant(index_epsilon, DType.float32, device=DeviceRef.CPU()),
            layer_idx,
            ops.constant(
                weight_offset, main_input.dtype, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=q_main_out_dtype or main_input.dtype,
                shape=main_input.shape,
                device=main_input.device,
            ),
            TensorType(
                dtype=index_input.dtype,
                shape=index_input.shape,
                device=index_input.device,
            ),
        ],
        parameters=parameters,
    )
    return (results[0].tensor, results[1].tensor)


@_rejects_split_head_dims
def fused_dual_qk_rms_norm_rope_nvfp4_ragged(
    main_kv_params: KVCacheParams,
    index_kv_params: KVCacheParams,
    q_main: TensorValue,
    k_main: TensorValue,
    v_main: TensorValue,
    q_index: TensorValue,
    k_index: TensorValue,
    input_row_offsets: TensorValue,
    main_kv_collection: PagedCacheValues,
    index_kv_collection: PagedCacheValues,
    q_main_gamma: TensorValue,
    k_main_gamma: TensorValue,
    q_index_gamma: TensorValue,
    k_index_gamma: TensorValue,
    freqs_cis: TensorValue,
    main_epsilon: float | np.floating[Any],
    index_epsilon: float | np.floating[Any],
    layer_idx: TensorValue,
    weight_offset: float | np.floating[Any],
    interleaved: bool = True,
    multiply_before_cast: bool = True,
    q_main_out_dtype: DType = DType.float8_e4m3fn,
    q_index_out_dtype: DType | None = None,
) -> tuple[TensorValue, TensorValue]:
    """Writes MiniMax-M3's K/V and IndexK from staging into an NVFP4 main cache.

    The counterpart of :obj:`fused_dual_qk_rms_norm_rope_ragged` for a main
    cache with scales, which the projection does not write. All five operands
    are slices of the projection output: Q, K, IndexQ and IndexK are RMS-normed
    and roped, V is stored as is. K and V land in the main cache quantized to
    NVFP4 (one E4M3 scale per 16 elements, per-tensor scale 1); IndexK lands in
    the index cache at its dtype, NVFP4 too when that cache is. Q and IndexQ
    are returned.

    Args:
        main_kv_params: Main cache parameters; must be NVFP4.
        index_kv_params: Index-K cache parameters.
        q_main: Main Q ``[total_seq_len, n_heads, head_dim]``.
        k_main: Main K ``[total_seq_len, n_kv_heads, head_dim]``.
        v_main: Main V, shaped like ``k_main``.
        q_index: IndexQ ``[total_seq_len, num_index_heads, head_dim]``.
        k_index: IndexK ``[total_seq_len, 1, head_dim]``.
        input_row_offsets: Ragged offsets. Dtype ``uint32``.
        main_kv_collection: The main paged cache, with scales.
        index_kv_collection: The index-K paged cache.
        q_main_gamma: Main-Q RMSNorm weight ``[head_dim]``.
        k_main_gamma: Main-K RMSNorm weight ``[head_dim]``.
        q_index_gamma: IndexQ RMSNorm weight ``[head_dim]``.
        k_index_gamma: IndexK RMSNorm weight ``[head_dim]``.
        freqs_cis: The shared RoPE table; input dtype or ``float32``.
        main_epsilon: Main RMSNorm epsilon.
        index_epsilon: Indexer RMSNorm epsilon.
        layer_idx: The layer index. Dtype ``uint32``.
        weight_offset: Constant offset added to each RMSNorm weight.
        interleaved: Whether RoPE rotates adjacent pairs.
        multiply_before_cast: Whether RMSNorm multiplies by the weight before
            rounding to the input dtype.
        q_main_out_dtype: Dtype of the returned main Q.
        q_index_out_dtype: Dtype of the returned IndexQ (default
            ``q_index.dtype``).

    Returns:
        A tuple ``(q_main, q_index)`` of normed and roped queries.

    Raises:
        ValueError: On a main cache that is not NVFP4, mismatched shapes or
            dtypes, or gammas that do not span the head dim.
    """
    if not main_kv_params.is_nvfp4_kv_cache:
        raise ValueError(
            "fused_dual_qk_rms_norm_rope_nvfp4_ragged needs an NVFP4 main"
            f" cache, got dtype {main_kv_params.dtype}"
        )
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, layer_idx=layer_idx
    )
    _check_rank(
        3,
        q_main=q_main,
        k_main=k_main,
        v_main=v_main,
        q_index=q_index,
        k_index=k_index,
    )
    _check_rank(2, freqs_cis=freqs_cis)
    head_dim = main_kv_params.head_dim
    if index_kv_params.head_dim != head_dim:
        raise ValueError(
            "both bands must share head_dim, got"
            f" {head_dim} (main) and {index_kv_params.head_dim} (index)"
        )
    for name, value in (
        ("q_main", q_main),
        ("k_main", k_main),
        ("v_main", v_main),
        ("q_index", q_index),
        ("k_index", k_index),
    ):
        if value.dtype != q_main.dtype:
            raise ValueError(
                f"expected {name} dtype {q_main.dtype}, got {value.dtype}"
            )
        if value.shape[2] != head_dim:
            raise ValueError(
                f"expected {name} head_dim {head_dim}, got {value.shape[2]}"
            )
    for name, gamma in (
        ("q_main_gamma", q_main_gamma),
        ("k_main_gamma", k_main_gamma),
        ("q_index_gamma", q_index_gamma),
        ("k_index_gamma", k_index_gamma),
    ):
        if gamma.rank != 1 or gamma.shape[0] != head_dim:
            raise ValueError(
                f"expected {name} of shape [{head_dim}], got {gamma.shape}"
            )
    if freqs_cis.dtype != q_main.dtype and freqs_cis.dtype != DType.float32:
        raise ValueError(
            "expected freqs_cis dtype to match input dtype (or be float32),"
            f" got {freqs_cis.dtype} and {q_main.dtype}"
        )

    results = ops.inplace_custom(
        "kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual.nvfp4.nvfp4_index"
        if index_kv_params.is_nvfp4_kv_cache
        else "kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual.nvfp4",
        device=q_main.device,
        values=[
            q_main,
            k_main,
            v_main,
            q_index,
            k_index,
            input_row_offsets,
            *main_kv_collection.flatten_without_attention_dispatch_metadata(),
            *index_kv_collection.flatten_without_attention_dispatch_metadata(),
            q_main_gamma,
            k_main_gamma,
            q_index_gamma,
            k_index_gamma,
            freqs_cis,
            ops.constant(main_epsilon, DType.float32, device=DeviceRef.CPU()),
            ops.constant(index_epsilon, DType.float32, device=DeviceRef.CPU()),
            layer_idx,
            ops.constant(weight_offset, q_main.dtype, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=q_main_out_dtype,
                shape=q_main.shape,
                device=q_main.device,
            ),
            TensorType(
                dtype=q_index_out_dtype or q_index.dtype,
                shape=q_index.shape,
                device=q_index.device,
            ),
        ],
        parameters={
            "interleaved": interleaved,
            "multiply_before_cast": multiply_before_cast,
        },
    )
    return (results[0].tensor, results[1].tensor)


def _validate_kv_cache_store_common(
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    key_or_value: int,
) -> None:
    _check_dtype(DType.uint32, layer_idx=layer_idx)
    _check_rank(0, layer_idx=layer_idx)
    _check_rank(6, kv_blocks=kv_collection.kv_blocks)
    _check_rank(1, cache_lengths=kv_collection.cache_lengths)
    _check_rank(2, lookup_table=kv_collection.lookup_table)
    _check_rank(
        1,
        max_prompt_length=kv_collection.max_prompt_length,
        max_cache_length=kv_collection.max_cache_length,
    )
    if key_or_value not in (KEY_CACHE_INDEX, VALUE_CACHE_INDEX):
        raise ValueError(
            "expected key_or_value to be KEY_CACHE_INDEX or VALUE_CACHE_INDEX, "
            f"was {key_or_value}"
        )


def kv_cache_store_paged_ragged(
    kv_collection: PagedCacheValues,
    x_cache: TensorValue,
    input_row_offsets: TensorValue,
    layer_idx: TensorValue,
    *,
    key_or_value: int,
    v_head_dim: int | None = None,
    dcp_size: int = 1,
    dcp_interleave: int = 1,
    dcp_rank: TensorValue | int = 0,
) -> None:
    """Stores key or value tensor into the paged KV cache (ragged inputs).

    Args:
        kv_collection: The paged KV cache collection to write into.
        x_cache: The rank-3 tensor of new projections to store.
        input_row_offsets: Ragged row offsets of shape ``[batch + 1]``.
        layer_idx: Scalar layer index identifying which layer's cache to write.
        key_or_value: Whether to store into the key or the value cache.
        v_head_dim: The value width of a cache whose rows pack a key and a
            value of different widths
            (:attr:`~max.nn.legacy.kv_cache.KVCacheParams.v_head_dim`). Required
            for exactly those caches; ``x_cache`` is then as wide as the key
            or the value it stores.
        dcp_size: Ranks in the decode context-parallel group sharing each
            request's KV positions. Every rank receives the same lookup table
            and global ``cache_lengths``; a row is stored only on the rank
            that owns its position, at that rank's local slot.
        dcp_interleave: Consecutive positions a rank owns before the next
            rank's turn: 1 stripes tokens, the page size stripes pages.
        dcp_rank: This device's rank in the group, as a Python int or an
            ``int32`` scalar on the host.
    """
    split = kv_collection.split_head_dims is not None
    if split != (v_head_dim is not None):
        raise ValueError(
            "v_head_dim must be given exactly for a cache whose key and value"
            f" head dims differ; got v_head_dim={v_head_dim} for a"
            f" {'split' if split else 'unsplit'} cache"
        )
    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets)
    _check_rank(3, x_cache=x_cache)
    _check_rank(1, input_row_offsets=input_row_offsets)
    _validate_kv_cache_store_common(kv_collection, layer_idx, key_or_value)

    parameters: dict[str, int | str | DType] = {
        "key_or_value": key_or_value,
    }
    if v_head_dim is not None:
        row = int(kv_collection.kv_blocks.shape[-1])
        width = (
            row - v_head_dim if key_or_value == KEY_CACHE_INDEX else v_head_dim
        )
        if x_cache.shape[-1] != width:
            raise ValueError(
                f"expected x_cache to be {width} wide for a {row}-wide split"
                f" cache with v_head_dim {v_head_dim}, got {x_cache.shape[-1]}"
            )
        parameters["v_head_dim"] = v_head_dim

    values: MutableSequence[Value[Any]] = [
        x_cache,
        kv_collection.kv_blocks,
        kv_collection.page_stride,
        kv_collection.cache_lengths,
        kv_collection.lookup_table,
        input_row_offsets,
        kv_collection.max_prompt_length,
        kv_collection.max_cache_length,
        layer_idx,
    ]
    op_name = "kv_cache.store.paged.ragged"
    _decode_context_parallel_operands(
        op_name,
        parameters,
        values,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        dcp_rank=dcp_rank,
    )
    ops.inplace_custom(
        op_name,
        device=x_cache.device,
        values=values,
        parameters=parameters,
    )


def store_k_cache_ragged(
    kv_collection: PagedCacheValues,
    x_k: TensorValue,
    input_row_offsets: TensorValue,
    layer_idx: TensorValue,
    *,
    v_head_dim: int | None = None,
    dcp_size: int = 1,
    dcp_interleave: int = 1,
    dcp_rank: TensorValue | int = 0,
) -> None:
    """Stores the key tensor into the paged KV cache for ragged inputs.

    Under decode context parallelism (``dcp_size > 1``) every rank of the
    group receives the same lookup table and global ``cache_lengths``, and
    stores a token only on the rank that owns its position, rank
    ``(pos // dcp_interleave) % dcp_size``, at that rank's local slot.

    Args:
        kv_collection: The paged KV cache collection to write into.
        x_k: The key tensor of rank 3 containing the new key projections.
        input_row_offsets: Ragged tensor row offsets of shape ``[batch + 1]``
            indicating where each sequence starts and ends. Must have dtype
            ``uint32``.
        layer_idx: The scalar layer index (dtype ``uint32``) identifying which
            transformer layer's cache to update.
        v_head_dim: The value width of a cache whose rows pack a key and a
            value of different widths
            (:attr:`~max.nn.kv_cache.KVCacheParams.v_head_dim`). Required for
            those caches and only for them; ``x_k`` is then
            ``row_width - v_head_dim`` wide.
        dcp_size: The ranks in the decode context-parallel group. Defaults
            to ``1``.
        dcp_interleave: The consecutive positions a rank owns before the
            next rank's turn: ``1`` stripes tokens, the page size stripes
            pages. Defaults to ``1``.
        dcp_rank: This device's rank in the group, as a Python int or an
            ``int32`` scalar on the host. Defaults to ``0``.

    Raises:
        ValueError: If a rank, dtype, or width does not match the cache. This
            includes when ``v_head_dim`` is given for an unsplit cache or
            omitted for a split one, ``dcp_size`` or ``dcp_interleave`` is
            less than 1, or ``dcp_rank`` is outside the group.
    """
    kv_cache_store_paged_ragged(
        kv_collection,
        x_k,
        input_row_offsets,
        layer_idx,
        key_or_value=KEY_CACHE_INDEX,
        v_head_dim=v_head_dim,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        dcp_rank=dcp_rank,
    )


def store_v_cache_ragged(
    kv_collection: PagedCacheValues,
    x_v: TensorValue,
    input_row_offsets: TensorValue,
    layer_idx: TensorValue,
    *,
    v_head_dim: int | None = None,
) -> None:
    """Stores the value tensor into the paged KV cache for ragged inputs.

    Args:
        kv_collection: The paged KV cache collection to write into.
        x_v: The value tensor of rank 3 containing the new value projections.
        input_row_offsets: Ragged tensor row offsets of shape ``[batch + 1]``
            indicating where each sequence starts and ends. Must have dtype
            ``uint32``.
        layer_idx: The scalar layer index (dtype ``uint32``) identifying which
            transformer layer's cache to update.
        v_head_dim: The value width of a cache whose rows pack a key and a
            value of different widths
            (:attr:`~max.nn.kv_cache.KVCacheParams.v_head_dim`). Required for
            those caches and only for them; ``x_v`` is then ``v_head_dim``
            wide.

    Raises:
        ValueError: If a rank, dtype, or width does not match the cache. This
            includes when ``v_head_dim`` is given for an unsplit cache or
            omitted for a split one.
    """
    kv_cache_store_paged_ragged(
        kv_collection,
        x_v,
        input_row_offsets,
        layer_idx,
        key_or_value=VALUE_CACHE_INDEX,
        v_head_dim=v_head_dim,
    )


@_rejects_split_head_dims
def kv_cache_gather_rows_ragged(
    kv_collection: PagedCacheValues,
    slots: TensorValue,
    row_offsets: TensorValue,
    layer_idx: TensorValue,
    *,
    key_or_value: int,
) -> TensorValue:
    """Gathers key or value rows out of a paged cache by slot.

    Row ``r`` of ``slots`` addresses the request ``b`` with ``row_offsets[b]
    <= r < row_offsets[b + 1]``, and ``slots[r, j]`` is a slot of that request,
    resolved through its lookup table the way the store op resolves a token.
    A leaf with ``slots_per_page < page_size`` is paged by ``slots_per_page``,
    so its slots are entry indices. The copy is exact, in the cache's dtype.

    Args:
        kv_collection: The paged cache leaf to read (one head per slot).
        slots: ``[rows, n]`` int32 slot indices. Every slot must be
            non-negative and inside its request's allocated pages.
        row_offsets: ``[batch + 1]`` uint32 ragged offsets of the rows of
            ``slots``.
        layer_idx: uint32 scalar, the layer to read.
        key_or_value: Whether to read the key or the value cache.

    Returns:
        ``[rows, n, head_dim]`` in the cache's dtype.
    """
    _check_rank(2, slots=slots)
    _check_rank(1, row_offsets=row_offsets)
    _check_dtype(DType.int32, slots=slots)
    _check_dtype(DType.uint32, row_offsets=row_offsets)
    _validate_kv_cache_store_common(kv_collection, layer_idx, key_or_value)
    kv_blocks = kv_collection.kv_blocks
    if kv_blocks.shape[4] != 1:
        raise ValueError(
            "kv_cache_gather_rows_ragged reads caches with one head per slot,"
            f" got {kv_blocks.shape[4]}"
        )

    return ops.inplace_custom(
        "kv_cache.gather_rows.ragged.paged",
        device=slots.device,
        values=[
            slots,
            row_offsets,
            kv_blocks,
            kv_collection.page_stride,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            kv_collection.max_prompt_length,
            kv_collection.max_cache_length,
            layer_idx,
        ],
        out_types=[
            TensorType(
                kv_blocks.dtype,
                [slots.shape[0], slots.shape[1], kv_blocks.shape[5]],
                slots.device,
            )
        ],
        parameters={"key_or_value": key_or_value},
    )[0].tensor


@dataclass(frozen=True)
class HiSparseParams:
    """The static sizes the HiSparse resolve and gather ops compile with.

    Every request in mixed residency holds ``hot_pages`` pages of hot rows
    plus one state page, and keeps one LRU state per indexer layer.
    """

    hot_pages: int
    """Pages of hot rows per request."""
    num_groups: int
    """Indexer layers, each with its own LRU state."""
    max_misses: int
    """Most distinct host-only selections a request makes per indexer layer
    in one step: every query row's top-k."""
    hash_capacity: int
    """Entries in the per-call selection hash, a power of two above
    ``max_misses``."""

    # The shared memory the resolve kernel's hash may take: the most a
    # block opts into on Hopper and Blackwell. The kernel allocates
    # ``3 * hash_capacity * 4`` bytes of it.
    RESOLVE_HASH_SHARED_MEMORY_BYTES = 232_448

    @classmethod
    def for_top_k(
        cls, *, top_k: int, query_rows: int, page_size: int, num_groups: int
    ) -> HiSparseParams:
        """Sizes the hot buffer as vLLM does, ``(query_rows + 1) * top_k`` rows.

        Args:
            top_k: Selections per query token.
            query_rows: Most query tokens a decoding request runs per step:
                1 without speculation, ``K + 1`` when verifying ``K`` drafts.
            page_size: Rows per cache page.
            num_groups: Indexer layers.

        Returns:
            The sizes, with one spare top-k of LRU slack.

        Raises:
            ValueError: If the hash the sizes imply does not fit the resolve
                kernel's shared memory.
        """
        hot_rows = (query_rows + 1) * top_k
        max_misses = query_rows * top_k
        capacity = 1
        while capacity < max_misses + max_misses // 3:
            capacity *= 2
        hash_bytes = 3 * capacity * 4
        if hash_bytes > cls.RESOLVE_HASH_SHARED_MEMORY_BYTES:
            raise ValueError(
                f"HiSparse's selection hash needs {hash_bytes} bytes of shared"
                " memory, over the"
                f" {cls.RESOLVE_HASH_SHARED_MEMORY_BYTES} the resolve kernel"
                f" may take: top_k {top_k} at speculative width"
                f" {query_rows - 1} runs {query_rows} query rows"
            )
        return cls(
            hot_pages=-(-hot_rows // page_size),
            num_groups=num_groups,
            max_misses=max_misses,
            hash_capacity=capacity,
        )

    def parameters(self) -> dict[str, int]:
        """Returns the ops' compile-time parameters."""
        return {
            "hot_pages": self.hot_pages,
            "num_groups": self.num_groups,
            "max_misses": self.max_misses,
            "hash_capacity": self.hash_capacity,
        }


@_rejects_split_head_dims
def hisparse_resolve(
    physical: TensorValue,
    logical: TensorValue,
    input_row_offsets: TensorValue,
    mla_collection: PagedCacheValues,
    host_table: TensorValue,
    hot_table: TensorValue,
    group: TensorValue,
    params: HiSparseParams,
) -> TensorValue:
    """Redirects sparse MLA selections on host-only pages to hot-buffer rows.

    Use this op for sparse MLA over a cache with some pages only in host
    memory. A selection is *host-only* when its logical page maps to the null
    page ``0`` in the lookup table of ``mla_collection``. Each request
    reserves a *hot buffer*: device cache pages that hold rows copied from
    the host.

    The op returns the selections with each host-only selection rewritten to
    a hot-buffer row:

    - A selection whose position a hot slot already holds reads that slot.
    - A miss takes the least recently used slot that no selection of this
      call hits.

    The op numbers the misses by first reference in (row, top-k) order. It
    queues them in the request's state page, and
    :func:`hisparse_gather_group` copies them from the host. Every other
    selection, including ``-1`` padding, is returned unchanged. A request
    whose state page is ``0`` has no hot buffer, and its selections are
    returned unchanged.

    Args:
        physical: The int32 physical cache rows from the indexer,
            ``[tokens, top_k]``.
        logical: The int32 logical positions of the same selections,
            ``[tokens, top_k]``.
        input_row_offsets: The uint32 ragged offsets, ``[batch + 1]``.
        mla_collection: The MLA paged cache that the rows index.
        host_table: The int32 host mirror page of each logical page,
            ``[batch, pages]``, as wide as the cache's lookup table. ``-1``
            marks a page with no host copy.
        hot_table: The uint32 hot pages of each request followed by its state
            page, ``[batch, hot_pages + 1]``. A state page of ``0`` means the
            request has no hot buffer.
        group: The uint32 scalar on the CPU that gives this indexer layer's
            index among the indexer layers. It selects the layer's LRU state.
            Layers that share one subgraph body each pass their own value at
            run time.
        params: The static sizes: hot pages per request, indexer layer count,
            most misses per request, and hash capacity.

    Returns:
        The int32 rows for sparse MLA, ``[tokens, top_k]``, on the device of
        ``physical``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``physical``, ``logical``, ``host_table``, or
            ``hot_table`` is not rank 2.
        ValueError: If ``input_row_offsets`` is not rank 1.
        ValueError: If ``physical``, ``logical``, or ``host_table`` is not
            int32.
        ValueError: If ``hot_table`` or ``input_row_offsets`` is not uint32.
        ValueError: If ``group`` is not a uint32 tensor on the CPU.
    """
    _check_rank(2, physical=physical, logical=logical)
    _check_rank(1, input_row_offsets=input_row_offsets)
    _check_rank(2, host_table=host_table, hot_table=hot_table)
    _check_dtype(DType.int32, physical=physical, logical=logical)
    _check_dtype(DType.int32, host_table=host_table)
    _check_dtype(DType.uint32, hot_table=hot_table)
    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets)
    _validate_argument_tensor(
        "group", group, dtype=DType.uint32, device=DeviceRef.CPU()
    )
    return ops.inplace_custom(
        "kv_cache.hisparse.resolve.paged",
        device=physical.device,
        values=[
            physical,
            logical,
            input_row_offsets,
            mla_collection.kv_blocks,
            mla_collection.page_stride,
            mla_collection.lookup_table,
            host_table,
            hot_table,
            group,
        ],
        out_types=[TensorType(DType.int32, physical.shape, physical.device)],
        parameters=params.parameters(),
    )[0].tensor


@_rejects_split_head_dims
def hisparse_gather_group(
    mla_collection: PagedCacheValues,
    hot_table: TensorValue,
    host_mirror: TensorValue,
    first_layer_idx: TensorValue,
    layer_count: TensorValue,
    params: HiSparseParams,
) -> None:
    """Copies host-resident MLA cache rows into the hot buffer.

    Use this op with :func:`hisparse_resolve` for sparse MLA over a cache
    with some pages only in host memory. The *host mirror* is the host
    copy of those pages. The *hot buffer* is a set of device cache pages that
    each request reserves for rows copied from the host.

    :func:`hisparse_resolve` queues each miss as a ``(hot row, host row)``
    pair in the request's state page. This op copies each queued host row
    from ``host_mirror`` into its hot row, for ``layer_count`` consecutive
    layers starting at ``first_layer_idx``. Call it after
    :func:`hisparse_resolve` and before the attention of the first of those
    layers. The indexer layer and the layers that reuse its selections then
    read filled hot rows.

    Args:
        mla_collection: The MLA paged cache that holds the hot rows, written
            in place.
        hot_table: The uint32 hot table passed to :func:`hisparse_resolve`,
            ``[batch, hot_pages + 1]``.
        host_mirror: The uint8 host mirror that the device can read,
            ``[bytes]``, with its pages laid out like the cache's pages.
        first_layer_idx: The uint32 scalar on the CPU that selects the first
            layer to copy.
        layer_count: The uint32 scalar on the CPU that sets how many
            consecutive layers to copy.
        params: The static sizes passed to :func:`hisparse_resolve`.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``host_mirror`` is not a rank-1 uint8 tensor.
        ValueError: If ``hot_table`` is not uint32.
        ValueError: If ``first_layer_idx`` or ``layer_count`` is not a uint32
            tensor on the CPU.
    """
    _check_rank(1, host_mirror=host_mirror)
    _check_dtype(DType.uint8, host_mirror=host_mirror)
    _check_dtype(DType.uint32, hot_table=hot_table)
    _validate_argument_tensor(
        "first_layer_idx",
        first_layer_idx,
        dtype=DType.uint32,
        device=DeviceRef.CPU(),
    )
    _validate_argument_tensor(
        "layer_count",
        layer_count,
        dtype=DType.uint32,
        device=DeviceRef.CPU(),
    )
    ops.inplace_custom(
        "kv_cache.hisparse.gather_group.paged",
        device=hot_table.device,
        values=[
            mla_collection.kv_blocks,
            mla_collection.page_stride,
            hot_table,
            host_mirror,
            first_layer_idx,
            layer_count,
        ],
        parameters=params.parameters(),
    )


@_rejects_split_head_dims
def kv_cache_store_paged_padded(
    kv_collection: PagedCacheValues,
    x_cache: TensorValue,
    valid_lengths: TensorValue,
    layer_idx: TensorValue,
    *,
    key_or_value: int,
) -> None:
    """Stores key or value tensor into the paged KV cache (padded inputs)."""
    _check_dtype(DType.uint32, valid_lengths=valid_lengths)
    _check_rank(4, x_cache=x_cache)
    _check_rank(1, valid_lengths=valid_lengths)
    _validate_kv_cache_store_common(kv_collection, layer_idx, key_or_value)

    parameters: dict[str, int | str | DType] = {
        "key_or_value": key_or_value,
    }

    ops.inplace_custom(
        "kv_cache.store.paged.padded",
        device=x_cache.device,
        values=[
            x_cache,
            kv_collection.kv_blocks,
            kv_collection.page_stride,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            valid_lengths,
            kv_collection.max_prompt_length,
            kv_collection.max_cache_length,
            layer_idx,
        ],
        parameters=parameters,
    )


@_rejects_split_head_dims
def store_k_cache_padded(
    kv_collection: PagedCacheValues,
    x_k: TensorValue,
    valid_lengths: TensorValue,
    layer_idx: TensorValue,
) -> None:
    """Stores the key tensor into the paged KV cache for padded inputs.

    Args:
        kv_collection: The paged KV cache collection to write into.
        x_k: The key tensor of rank 4 containing the new key projections.
        valid_lengths: Buffer of shape ``[batch]`` (dtype ``uint32``)
            indicating the actual (non-padded) sequence length for each
            batch element.
        layer_idx: The scalar layer index (dtype ``uint32``) identifying which
            transformer layer's cache to update.
    """
    kv_cache_store_paged_padded(
        kv_collection,
        x_k,
        valid_lengths,
        layer_idx,
        key_or_value=KEY_CACHE_INDEX,
    )


def rope_ragged(
    input: TensorValue,
    input_row_offsets: TensorValue,
    start_pos: TensorValue,
    freqs_cis: TensorValue,
    *,
    interleaved: bool = True,
    rope_first: bool = False,
    output_dtype: DType | None = None,
) -> TensorValue:
    """Applies RoPE to a ragged tensor of attention heads.

    When ``freqs_cis`` is narrower than ``input``'s head dimension, only that
    many columns of each head are rotated and the rest pass through. Those
    rotated columns are the trailing ones by default; set ``rope_first`` to
    rotate the leading ones instead. A ``freqs_cis`` on another device than
    ``input`` is transferred to ``input``'s device first.

    Args:
        input: The heads to rotate, ``[total_seq_len, num_heads, head_dim]``.
        input_row_offsets: The uint32 ragged offsets, ``[batch_size + 1]``,
            indicating where each sequence starts and ends in ``input``.
        start_pos: The uint32 starting position of each sequence,
            ``[batch_size]``.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, rope_dim]``.
        interleaved: Whether ``freqs_cis`` uses interleaved (re, im) format.
            Defaults to ``True``.
        rope_first: Whether the rotated columns lead each head. Defaults to
            ``False``.
        output_dtype: The dtype of the result. Defaults to ``input.dtype``.

    Returns:
        The rotated heads, with the shape of ``input``.

    Raises:
        ValueError: If ``input`` is not rank 3, ``freqs_cis`` is not rank 2,
            or ``input_row_offsets`` or ``start_pos`` is not a rank-1 uint32
            tensor.
    """
    _check_dtype(
        DType.uint32, input_row_offsets=input_row_offsets, start_pos=start_pos
    )
    _check_rank(3, input=input)
    _check_rank(1, input_row_offsets=input_row_offsets, start_pos=start_pos)
    _check_rank(2, freqs_cis=freqs_cis)

    # The rope kernel runs on ``input.device`` (a GPU). If ``freqs_cis`` lives
    # on a different device -- commonly a CPU-resident frequency table that the
    # caller sliced (e.g. ``freqs_cis[:seq_len]``) before passing it in --
    # handing the cross-device value straight to ``ops.custom`` lets the graph
    # compiler fuse the CPU view (the ``mo.slice``) directly into the GPU
    # consumer. That fused view races on the implicit transfer's lifetime and
    # intermittently reads out of bounds under host-side timing jitter. Insert
    # an explicit transfer so the device crossing is a hard fusion barrier and
    # the kernel reads a materialized on-device buffer instead of a fused view.
    if freqs_cis.device != input.device:
        freqs_cis = freqs_cis.to(input.device)

    return Graph.current._add_op_generated(
        mo.CompositeRopeRaggedOp,
        result=TensorType(
            dtype=output_dtype if output_dtype is not None else input.dtype,
            shape=input.shape,
            device=input.device,
        ),
        input=input,
        input_row_offsets=input_row_offsets,
        start_pos=start_pos,
        freqs_cis=freqs_cis,
        interleaved=builtin.BoolAttr(interleaved),
        rope_first=builtin.BoolAttr(rope_first),
        output_param_decls=kgen.ParamDeclArrayAttr([]),
    )[0].tensor


def _apply_rope_with_freqs_cis(
    input: TensorValue,
    freqs_cis: TensorValue,
    *,
    interleaved: bool = True,
) -> TensorValue:
    """Applies RoPE using per-token freqs_cis (no KV cache coupling)."""
    if freqs_cis.rank == 2:
        head_dim = input.shape[-1]
        freqs_cis = freqs_cis.reshape((freqs_cis.shape[0], head_dim // 2, 2))
    freqs_cis = ops.cast(freqs_cis, input.dtype)
    freqs_cis = ops.unsqueeze(freqs_cis, 1)  # [T, 1, D/2, 2]

    if interleaved:
        x_complex = ops.as_interleaved_complex(input)
        x_re = x_complex[..., 0]
        x_im = x_complex[..., 1]
    else:
        half_dim = input.shape[-1] // 2
        x_re = input[..., :half_dim]
        x_im = input[..., half_dim:]

    freqs_re = freqs_cis[..., 0]
    freqs_im = freqs_cis[..., 1]
    rope_re = (x_re * freqs_re) - (x_im * freqs_im)
    rope_im = (x_re * freqs_im) + (x_im * freqs_re)

    if interleaved:
        rope_complex = ops.stack([rope_re, rope_im], axis=-1)
    else:
        rope_complex = ops.concat((rope_re, rope_im), axis=-1)

    return ops.cast(ops.reshape(rope_complex, input.shape), input.dtype)


def _freqs_cis_from_position_ids(
    freqs_cis: TensorValue,
    position_ids: TensorValue,
    *,
    mrope_section: list[int] | None = None,
) -> TensorValue:
    """Builds per-token freqs_cis from a freqs table and explicit position_ids."""
    _check_dtype(DType.uint32, position_ids=position_ids)
    if position_ids.rank == 1:
        position_ids = ops.unsqueeze(position_ids, 0)
    if position_ids.rank != 2:
        raise ValueError(
            "expected position_ids to be 1D or 2D, got rank"
            f" {position_ids.rank}"
        )

    freqs_by_section = ops.gather(input=freqs_cis, indices=position_ids, axis=0)
    if mrope_section is None:
        if position_ids.shape[0] != 1:
            raise ValueError(
                "mrope_section must be provided when position_ids has multiple"
                " sections"
            )
        return freqs_by_section[0]

    if len(mrope_section) != int(position_ids.shape[0]):
        raise ValueError(
            "expected mrope_section to have length "
            f"{position_ids.shape[0]}, was {len(mrope_section)}"
        )

    head_dim = freqs_cis.shape[-1]
    freqs_by_section = freqs_by_section.reshape(
        (position_ids.shape[0], position_ids.shape[1], head_dim // 2, 2)
    )
    freqs_t = freqs_by_section[0]

    h_offset = 1
    w_offset = 2
    step = 3
    h_length = mrope_section[h_offset] * step
    w_length = mrope_section[w_offset] * step

    h_indices = ops.range(
        h_offset,
        h_length,
        step,
        device=position_ids.device,
        dtype=DType.int64,
        out_dim=(h_length + 1) // step,
    )
    w_indices = ops.range(
        w_offset,
        w_length,
        step,
        device=position_ids.device,
        dtype=DType.int64,
        out_dim=(w_length + 1) // step,
    )

    total_seq_len = position_ids.shape[1]
    freqs_h_selected = ops.gather(
        input=freqs_by_section[h_offset], indices=h_indices, axis=1
    )
    h_indices_for_scatter = ops.tile(
        ops.unsqueeze(h_indices, 0), (total_seq_len, 1)
    )
    freqs_t = ops.scatter(
        input=freqs_t,
        updates=freqs_h_selected,
        indices=h_indices_for_scatter,
        axis=1,
    )

    freqs_w_selected = ops.gather(
        input=freqs_by_section[w_offset], indices=w_indices, axis=1
    )
    w_indices_for_scatter = ops.tile(
        ops.unsqueeze(w_indices, 0), (total_seq_len, 1)
    )
    freqs_t = ops.scatter(
        input=freqs_t,
        updates=freqs_w_selected,
        indices=w_indices_for_scatter,
        axis=1,
    )

    return ops.reshape(freqs_t, (total_seq_len, head_dim))


def rope_ragged_with_position_ids(
    input: TensorValue,
    freqs_cis: TensorValue,
    position_ids: TensorValue,
    *,
    mrope_section: list[int] | None = None,
    interleaved: bool = True,
) -> TensorValue:
    """Applies RoPE using explicit position_ids (no KV cache coupling)."""
    _check_dtype(DType.uint32, position_ids=position_ids)
    if position_ids.rank == 1:
        position_ids = ops.unsqueeze(position_ids, 0)
    if position_ids.rank != 2:
        raise ValueError(
            "expected position_ids to be 1D or 2D, got rank"
            f" {position_ids.rank}"
        )

    # Fast path: invoke kernel directly when mrope_section is not used.
    if mrope_section is None:
        # Materialize freqs_cis on the kernel's device before handing it to
        # ``ops.custom``; see the note in ``rope_ragged``. A cross-device
        # (e.g. CPU-resident, sliced) freqs_cis fused into the GPU consumer
        # races on the implicit transfer and reads out of bounds.
        if freqs_cis.device != input.device:
            freqs_cis = freqs_cis.to(input.device)
        total_tokens = ops.cast(
            ops.shape_to_tensor(input.shape)[0], DType.uint32
        ).to(input.device)
        row_offsets = ops.stack(
            [
                ops.constant(0, dtype=DType.uint32, device=input.device),
                total_tokens,
            ],
            axis=0,
        )
        start_pos = ops.constant([0], dtype=DType.uint32, device=input.device)
        return ops.custom(
            "rope.ragged.with_position_id",
            device=input.device,
            values=[
                input,
                row_offsets,
                start_pos,
                freqs_cis,
                position_ids,
            ],
            out_types=[
                TensorType(
                    dtype=input.dtype, shape=input.shape, device=input.device
                )
            ],
            parameters={"interleaved": interleaved},
        )[0].tensor

    # Fallback path for mRoPE sections, keep existing graph implementation.
    per_token_freqs = _freqs_cis_from_position_ids(
        freqs_cis,
        position_ids,
        mrope_section=mrope_section,
    )
    return _apply_rope_with_freqs_cis(
        input, per_token_freqs, interleaved=interleaved
    )


@_rejects_split_head_dims
def flash_attention_padded_kv_cache(
    kv_params: KVCacheParams,
    q: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    valid_lengths: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    local_window_size: int = -1,
) -> TensorValue:
    """Computes flash attention with padded inputs and paged KV cache.

    Args:
        kv_params: KV cache parameters
        q: Query tensor of shape [batch, seq_len, num_heads, head_dim]
        kv_collection: Paged KV cache collection
        layer_idx: Layer index for cache lookup
        valid_lengths: Buffer of shape [batch] with dtype uint32 indicating
            actual (non-padded) sequence lengths for each batch element
        mask_variant: The mask variant to use for attention
        scale: Scaling factor for attention scores
        local_window_size: Local window size for sliding window attention

    Returns:
        Output tensor of shape [batch, seq_len, num_heads, head_dim]

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if valid_lengths.dtype != DType.uint32:
        raise ValueError(
            f"expected uint32 valid_lengths but got {valid_lengths.dtype}"
        )

    if valid_lengths.rank != 1:
        raise ValueError(
            f"expected valid_lengths to be rank 1, got {valid_lengths.rank}"
        )

    if valid_lengths.shape[0] != q.shape[0]:
        raise ValueError(
            f"valid_lengths batch size ({valid_lengths.shape[0]}) must match "
            f"q batch size ({q.shape[0]})"
        )

    parameters = _mha_parameters(
        mask_variant, local_window_size=local_window_size
    )

    return ops.inplace_custom(
        "attention.mha.padded.paged",
        device=q.device,
        values=[
            q,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
            valid_lengths,
            ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[TensorType(dtype=q.dtype, shape=q.shape, device=q.device)],
        parameters=parameters,
    )[0].tensor


def _validate_argument_tensor(
    name: str,
    tensor: TensorValue | BufferValue,
    dtype: DType | None = None,
    rank: int | None = None,
    device: DeviceRef | None = None,
    device_type: DeviceKind | None = None,
) -> None:
    errors = []
    if dtype is not None and tensor.dtype != dtype:
        errors.append(
            f"{name}.dtype was expected to be {dtype} but got {tensor.dtype}"
        )
    if rank is not None and tensor.rank != rank:
        errors.append(
            f"{name}.rank was expected to be {rank} but got {tensor.rank}"
        )
    if device is not None and tensor.device != device:
        errors.append(
            f"{name}.device was expected to be {device} but got {tensor.device}"
        )
    if device_type is not None and tensor.device.device_type != device_type:
        errors.append(
            f"{name}'s device type was expected to be {device_type} but got"
            f" {tensor.device.device_type}"
        )
    if errors:
        raise ValueError("\n".join(errors))


@_rejects_split_head_dims
def _validate_mla_fp8_index_top_k(
    q: TensorValue,
    q_s: TensorValue,
    input_row_offsets: TensorValue,
    k_collection: PagedCacheValues,
    layer_idx: TensorValue,
    top_k: int,
    mask_variant: MHAMaskVariant,
    kpool: int,
) -> None:
    _validate_argument_tensor(
        "q", q, dtype=DType.float8_e4m3fn, rank=3, device_type=DeviceKind.GPU
    )
    _validate_argument_tensor(
        "q_s", q_s, dtype=DType.float32, rank=2, device=q.device
    )

    _validate_argument_tensor(
        "input_row_offsets",
        input_row_offsets,
        dtype=DType.uint32,
        rank=1,
        device=q.device,
    )
    _validate_argument_tensor(
        "k_collection.kv_blocks",
        k_collection.kv_blocks,
        dtype=DType.float8_e4m3fn,
        rank=6,
        device=q.device,
    )
    assert k_collection.kv_scales is not None, (
        "FP8 k_collection must have kv_scales"
    )
    _validate_argument_tensor(
        "k_collection.kv_scales",
        k_collection.kv_scales,
        dtype=DType.float32,
        rank=6,
        device=q.device,
    )

    _validate_argument_tensor(
        "layer_idx", layer_idx, dtype=DType.uint32, device=DeviceRef.CPU()
    )
    if top_k <= 0:
        raise ValueError(f"top_k must be greater than 0, got {top_k}")
    # The kernel's bounded top-k selects at most this many per row
    # (`PERSISTENT_TOPK_MAX_N` in `nn/topk_bitonic.mojo`).
    if top_k > 2048:
        raise ValueError(f"top_k must be at most 2048, got {top_k}")
    if kpool < 1:
        raise ValueError(f"kpool must be at least 1, got {kpool}")

    # Validate mask_variant is supported
    if mask_variant not in (
        MHAMaskVariant.NULL_MASK,
        MHAMaskVariant.CAUSAL_MASK,
    ):
        raise ValueError(
            f"mask_variant must be NULL_MASK or CAUSAL_MASK, got {mask_variant}"
        )


def _mla_fp8_index_top_k(
    q: TensorValue,
    q_s: TensorValue,
    input_row_offsets: TensorValue,
    k_collection: PagedCacheValues,
    layer_idx: TensorValue,
    top_k: int,
    quantization_granularity: int,
    mask_variant: MHAMaskVariant,
    kpool: int,
    mla_collection: PagedCacheValues | None,
    *,
    write_logical: bool,
    deterministic: bool,
    own_group: bool,
) -> list[TensorValue]:
    _validate_mla_fp8_index_top_k(
        q,
        q_s,
        input_row_offsets,
        k_collection,
        layer_idx,
        top_k,
        mask_variant,
        kpool,
    )

    mask_str = _mask_str(mask_variant)
    # An NVFP4 MLA cache pages its scales apart from its values, so its rows
    # carry each selection's scale-pool row after the value row.
    nvfp4_mla = (
        mla_collection is not None
        and mla_collection.kv_blocks.dtype == DType.uint8
    )
    out_type = TensorType(
        dtype=DType.int32,
        shape=(q.shape[0], 2 * top_k if nvfp4_mla else top_k),
        device=q.device,
    )
    parameters: dict[str, bool | int | str | DType] = {
        "num_heads": int(q.shape[1]),
        "depth": int(q.shape[2]),
        "k": top_k,
        "quantization_granularity": quantization_granularity,
        "mask_str": mask_str,
    }
    # The kernels default it to True, so only an opt-out is named. That leaves
    # the graphs of the models that take the default unchanged.
    if not deterministic:
        parameters["deterministic"] = False
    if own_group:
        if kpool < 2:
            raise ValueError("own_group needs a pooled (kpool > 1) selection.")
        parameters["own_group"] = True
    values: list[Value[Any]] = [
        q,
        q_s,
        input_row_offsets,
        *k_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
    ]
    if mla_collection is None:
        assert write_logical, "the plain indexer op writes only logical indices"
        op_name = "attention.mla.indexer.ragged.float8.paged"
        parameters["kpool"] = kpool
        out_types = [out_type]
    else:
        assert kpool == 1, "physical indices need token positions"
        op_name = "attention.mla.indexer.ragged.float8.paged.remap"
        values += [mla_collection.kv_blocks, mla_collection.lookup_table]
        if nvfp4_mla:
            op_name += ".nvfp4"
            assert (
                mla_collection.kv_scales is not None
                and mla_collection.scales_page_stride is not None
                and mla_collection.scales_lookup_table is not None
            ), "an NVFP4 MLA cache must carry its scale operands"
            values += [
                mla_collection.kv_scales,
                mla_collection.scales_page_stride,
                mla_collection.scales_lookup_table,
            ]
        parameters["write_logical"] = write_logical
        # Without the logical store the kernel never touches that output, so
        # it has no rows.
        logical_type = TensorType(
            dtype=DType.int32,
            shape=(q.shape[0] if write_logical else 0, top_k),
            device=q.device,
        )
        out_types = [logical_type, out_type]
    values.append(_mixed_step_split_value(k_collection.mixed_step_split))
    return [
        r.tensor
        for r in ops.inplace_custom(
            op_name,
            device=q.device,
            values=values,
            out_types=out_types,
            parameters=parameters,
        )
    ]


@_rejects_split_head_dims
def mla_fp8_index_top_k(
    q: TensorValue,
    q_s: TensorValue,
    input_row_offsets: TensorValue,
    k_collection: PagedCacheValues,
    layer_idx: TensorValue,
    top_k: int,
    quantization_granularity: int,
    mask_variant: MHAMaskVariant = MHAMaskVariant.CAUSAL_MASK,
    kpool: int = 1,
    *,
    deterministic: bool = True,
    own_group: bool = False,
) -> TensorValue:
    """Selects each token's top-k cached keys from an FP8 indexer cache.

    The sparse attention indexer scores every candidate key in a token's
    request and keeps the ``top_k`` highest. A key's score is the sum over
    heads of ``relu(q . k)`` times that head's ``q_s``, multiplied by the
    key's scale. ``mask_variant`` limits which keys are candidates.

    Args:
        q: The FP8 E4M3 queries on a GPU,
            ``[total_seq_len, num_heads, head_dim]``.
        q_s: The float32 per-head query weights,
            ``[total_seq_len, num_heads]``, on the device of ``q``.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``, on the device of ``q``.
        k_collection: The indexer's paged key cache, with rank-6 FP8 E4M3
            blocks and rank-6 float32 scales, on the device of ``q``.
        layer_idx: The uint32 scalar on the CPU that selects the cache
            layer.
        top_k: The number of indices to return for each token, in
            ``[1, 2048]``.
        quantization_granularity: The number of cache elements per scale, at
            least ``head_dim`` so each key has one scale.
        mask_variant: The mask, ``MHAMaskVariant.CAUSAL_MASK`` or
            ``MHAMaskVariant.NULL_MASK``. Defaults to ``CAUSAL_MASK``.
        kpool: The number of tokens each cache row covers. ``1`` scores one
            row per token. A larger value means each row holds one pooled key
            for ``kpool`` consecutive tokens. ``top_k`` then counts pools, and
            :func:`mla_kpool_expand_topk` expands the returned pool ids to
            token positions. Defaults to ``1``.
        deterministic: Whether the same input always returns the same keys in
            the same columns. With ``False``, the column order can change from
            run to run, and so can which of several keys tied at the threshold
            the op keeps. The column order changes the float32 summation order
            of ops that reduce over the columns, such as the sparse MLA ops.
            ``False`` also lets a few-row, long-context selection take a
            faster kernel that gives up this guarantee. Defaults to ``True``.
        own_group: Whether to leave out the pool that the query's last visible
            token falls in, so the candidates are the pools strictly before
            the query's own group. Requires ``kpool`` greater than 1. For a
            caller that appends the query's own group itself, as
            :func:`mla_kpool_expand_topk` does with ``own_group=True``.
            Defaults to ``False``.

    Returns:
        The int32 key positions, ``[total_seq_len, top_k]``, ``-1`` past a
        token's candidate keys. With ``kpool`` greater than 1, the entries are
        pool ids.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``q`` is not a rank-3 FP8 E4M3 tensor on a GPU.
        ValueError: If ``q_s``, ``input_row_offsets``, or the cache blocks or
            scales have the wrong dtype or rank, or are not on the device of
            ``q``.
        ValueError: If ``layer_idx`` is not a uint32 tensor on the CPU.
        ValueError: If ``top_k`` is outside ``[1, 2048]``.
        ValueError: If ``kpool`` is less than 1.
        ValueError: If ``mask_variant`` is neither ``NULL_MASK`` nor
            ``CAUSAL_MASK``.
    """
    return _mla_fp8_index_top_k(
        q,
        q_s,
        input_row_offsets,
        k_collection,
        layer_idx,
        top_k,
        quantization_granularity,
        mask_variant,
        kpool,
        mla_collection=None,
        write_logical=True,
        deterministic=deterministic,
        own_group=own_group,
    )[0]


@_rejects_split_head_dims
def mla_sparse_selection_rows(
    positions: TensorValue,
    input_row_offsets: TensorValue,
    mla_collection: PagedCacheValues,
) -> TensorValue:
    """Converts selected token positions to MLA cache rows.

    Returns each position's physical row in ``mla_collection``,
    ``block_id * page_size + offset``. These are the rows
    :func:`mla_fp8_index_top_k_with_physical` returns beside the positions
    it selects. A row is valid only for the cache it was computed from. In a
    pipeline-parallel model, each stage converts the previous stage's
    positions against its own cache.

    Args:
        positions: The int32 logical token positions, ``[rows, top_k]``,
            ``-1`` past a token's selection.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``.
        mla_collection: The MLA cache that the returned rows index. An NVFP4
            (uint8) cache must have ``kv_scales``, ``scales_page_stride``,
            and ``scales_lookup_table`` set.

    Returns:
        The int32 physical rows, ``[rows, top_k]``, ``-1`` where the position
        is ``-1`` or its page is unmapped. For an NVFP4 ``mla_collection``,
        the tensor is ``[rows, 2 * top_k]``: the value rows, then each
        position's row in the scale pool.

    Raises:
        ValueError: If ``mla_collection`` has different key and value head
            dims.
    """
    top_k = int(positions.shape[1])
    values: list[Value[Any]] = [
        positions,
        input_row_offsets,
        mla_collection.kv_blocks,
        mla_collection.lookup_table,
    ]
    op_name = "attention.mla.sparse.selection_rows"
    width = top_k
    if mla_collection.kv_blocks.dtype == DType.uint8:
        assert (
            mla_collection.kv_scales is not None
            and mla_collection.scales_page_stride is not None
            and mla_collection.scales_lookup_table is not None
        ), "an NVFP4 MLA cache must carry its scale operands"
        op_name += ".nvfp4"
        width = 2 * top_k
        values += [
            mla_collection.kv_scales,
            mla_collection.scales_page_stride,
            mla_collection.scales_lookup_table,
        ]
    return ops.inplace_custom(
        op_name,
        device=positions.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=(positions.shape[0], width),
                device=positions.device,
            )
        ],
        parameters={"k": top_k},
    )[0].tensor


@_rejects_split_head_dims
def mla_fp8_index_top_k_with_physical(
    q: TensorValue,
    q_s: TensorValue,
    input_row_offsets: TensorValue,
    k_collection: PagedCacheValues,
    mla_collection: PagedCacheValues,
    layer_idx: TensorValue,
    top_k: int,
    quantization_granularity: int,
    mask_variant: MHAMaskVariant = MHAMaskVariant.CAUSAL_MASK,
    *,
    deterministic: bool = True,
) -> tuple[TensorValue, TensorValue]:
    """Selects each token's top-k keys as positions and MLA cache rows.

    Scores keys as :func:`mla_fp8_index_top_k` does. Returns each selected
    key's logical token position and its physical row in
    ``mla_collection``, ``block_id * page_size + offset``. Pass the physical
    rows to the sparse MLA ops as ``sparse_indices`` with
    ``physical_indices=True``.

    Args:
        q: The FP8 E4M3 queries on a GPU,
            ``[total_seq_len, num_heads, head_dim]``.
        q_s: The float32 per-head query weights,
            ``[total_seq_len, num_heads]``, on the device of ``q``.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``, on the device of ``q``.
        k_collection: The indexer's paged key cache, with rank-6 FP8 E4M3
            blocks and rank-6 float32 scales, on the device of ``q``.
        mla_collection: The MLA cache that the physical rows index. An NVFP4
            (uint8) cache must have ``kv_scales``, ``scales_page_stride``,
            and ``scales_lookup_table`` set.
        layer_idx: The uint32 scalar on the CPU that selects the cache
            layer.
        top_k: The number of selections for each token, in ``[1, 2048]``.
        quantization_granularity: The number of cache elements per scale, at
            least ``head_dim`` so each key has one scale.
        mask_variant: The mask, ``MHAMaskVariant.CAUSAL_MASK`` or
            ``MHAMaskVariant.NULL_MASK``. Defaults to ``CAUSAL_MASK``.
        deterministic: Whether the same input always returns the same keys in
            the same columns, as for :func:`mla_fp8_index_top_k`. Defaults to
            ``True``.

    Returns:
        A tuple of the logical positions and the physical rows. The
        positions are int32, ``[total_seq_len, top_k]``, as
        :func:`mla_fp8_index_top_k` returns them. The physical rows are
        int32, ``[total_seq_len, top_k]``, ``-1`` where the position is
        ``-1`` or its page is unmapped. For an NVFP4 ``mla_collection``, the
        physical rows are ``[total_seq_len, 2 * top_k]``: the value rows,
        then each selection's row in the scale pool.

    Raises:
        ValueError: If either cache's key and value head dims differ.
        ValueError: If ``q`` is not a rank-3 FP8 E4M3 tensor on a GPU.
        ValueError: If ``q_s``, ``input_row_offsets``, or the key cache
            blocks or scales have the wrong dtype or rank, or are not on the
            device of ``q``.
        ValueError: If ``layer_idx`` is not a uint32 tensor on the CPU.
        ValueError: If ``top_k`` is outside ``[1, 2048]``.
        ValueError: If ``mask_variant`` is neither ``NULL_MASK`` nor
            ``CAUSAL_MASK``.
    """
    logical, physical = _mla_fp8_index_top_k(
        q,
        q_s,
        input_row_offsets,
        k_collection,
        layer_idx,
        top_k,
        quantization_granularity,
        mask_variant,
        kpool=1,
        mla_collection=mla_collection,
        write_logical=True,
        deterministic=deterministic,
        own_group=False,
    )
    return logical, physical


@_rejects_split_head_dims
def mla_fp8_index_top_k_physical(
    q: TensorValue,
    q_s: TensorValue,
    input_row_offsets: TensorValue,
    k_collection: PagedCacheValues,
    mla_collection: PagedCacheValues,
    layer_idx: TensorValue,
    top_k: int,
    quantization_granularity: int,
    mask_variant: MHAMaskVariant = MHAMaskVariant.CAUSAL_MASK,
    *,
    deterministic: bool = True,
) -> TensorValue:
    """Selects each token's top-k keys and returns their MLA cache rows.

    Scores keys as :func:`mla_fp8_index_top_k` does. Returns each selected
    position as its physical row in ``mla_collection``,
    ``block_id * page_size + offset``, and doesn't return the logical
    positions. Pass the result to the sparse MLA ops as ``sparse_indices``
    with ``physical_indices=True``.

    Args:
        q: The FP8 E4M3 queries on a GPU,
            ``[total_seq_len, num_heads, head_dim]``.
        q_s: The float32 per-head query weights,
            ``[total_seq_len, num_heads]``, on the device of ``q``.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``, on the device of ``q``.
        k_collection: The indexer's paged key cache, with rank-6 FP8 E4M3
            blocks and rank-6 float32 scales, on the device of ``q``.
        mla_collection: The MLA cache that the returned rows index. An NVFP4
            (uint8) cache must have ``kv_scales``, ``scales_page_stride``,
            and ``scales_lookup_table`` set.
        layer_idx: The uint32 scalar on the CPU that selects the cache
            layer.
        top_k: The number of rows to return for each token, in
            ``[1, 2048]``.
        quantization_granularity: The number of cache elements per scale, at
            least ``head_dim`` so each key has one scale.
        mask_variant: The mask, ``MHAMaskVariant.CAUSAL_MASK`` or
            ``MHAMaskVariant.NULL_MASK``. Defaults to ``CAUSAL_MASK``.
        deterministic: Whether the same input always returns the same rows in
            the same columns, as for :func:`mla_fp8_index_top_k`. Defaults to
            ``True``.

    Returns:
        The int32 physical rows, ``[total_seq_len, top_k]``, ``-1`` past a
        token's candidates or where a page is unmapped. For an NVFP4
        ``mla_collection``, the tensor is ``[total_seq_len, 2 * top_k]``: the
        physical rows, then each selection's row in the scale pool.

    Raises:
        ValueError: If either cache's key and value head dims differ.
        ValueError: If ``q`` is not a rank-3 FP8 E4M3 tensor on a GPU.
        ValueError: If ``q_s``, ``input_row_offsets``, or the key cache
            blocks or scales have the wrong dtype or rank, or are not on the
            device of ``q``.
        ValueError: If ``layer_idx`` is not a uint32 tensor on the CPU.
        ValueError: If ``top_k`` is outside ``[1, 2048]``.
        ValueError: If ``mask_variant`` is neither ``NULL_MASK`` nor
            ``CAUSAL_MASK``.
    """
    return _mla_fp8_index_top_k(
        q,
        q_s,
        input_row_offsets,
        k_collection,
        layer_idx,
        top_k,
        quantization_granularity,
        mask_variant,
        kpool=1,
        mla_collection=mla_collection,
        write_logical=False,
        deterministic=deterministic,
        own_group=False,
    )[1]


@_rejects_split_head_dims
def mla_fp8_index_top_k_physical_cp(
    q: TensorValue,
    q_s: TensorValue,
    input_row_offsets: TensorValue,
    k_collection: PagedCacheValues,
    mla_collection: PagedCacheValues,
    layer_idx: TensorValue,
    dcp_rank: TensorValue,
    top_k: int,
    quantization_granularity: int,
    dcp_size: int,
    dcp_interleave: int,
    mask_variant: MHAMaskVariant = MHAMaskVariant.CAUSAL_MASK,
) -> tuple[TensorValue, TensorValue]:
    """Selects one context-parallel rank's top-k cache rows and scores.

    Under *decode context parallelism*, each rank's caches hold only the
    positions it owns, at local slots. The group shares one lookup table
    and global cache lengths. This op scores only this rank's slots, as
    :func:`mla_fp8_index_top_k_physical` does, and returns the selected
    rows and their scores. A query sees only the slots below its global
    causal bound.

    To merge the ranks' selections, all-gather the scores over the group in
    rank order and pass them to :func:`cp_merge_topk`. Over an NVFP4
    ``mla_collection``, pass ``halves=2`` to :func:`cp_merge_topk`.

    Args:
        q: The FP8 E4M3 queries on a GPU,
            ``[total_seq_len, num_heads, head_dim]``.
        q_s: The float32 per-head query weights,
            ``[total_seq_len, num_heads]``, on the device of ``q``.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``, on the device of ``q``.
        k_collection: This rank's paged indexer key cache, with rank-6 FP8
            E4M3 blocks and rank-6 float32 scales, on the device of ``q``.
        mla_collection: This rank's MLA cache, which the returned rows
            index. An NVFP4 (uint8) cache must have ``kv_scales``,
            ``scales_page_stride``, and ``scales_lookup_table`` set.
        layer_idx: The uint32 scalar on the CPU that selects the cache
            layer.
        dcp_rank: The int32 ``[1]`` rank of this device, in
            ``[0, dcp_size)``, on the device of ``q``.
        top_k: The number of local selections for each token, in
            ``[1, 2048]``.
        quantization_granularity: The number of cache elements per scale, at
            least ``head_dim`` so each key has one scale.
        dcp_size: The number of ranks in the group, at least 1.
        dcp_interleave: The number of consecutive positions a rank owns
            before the next rank's turn, at least 1.
        mask_variant: The mask, ``MHAMaskVariant.CAUSAL_MASK`` or
            ``MHAMaskVariant.NULL_MASK``. Defaults to ``CAUSAL_MASK``.

    Returns:
        A tuple of the selected rows and their scores. The rows are int32
        physical rows in ``mla_collection``, ``[total_seq_len, top_k]``,
        ``-1`` past a token's local candidates or where a page is unmapped.
        Over an NVFP4 cache, the rows are ``[total_seq_len, 2 * top_k]``:
        the value rows, then their scale-pool rows. The scores are bfloat16,
        ``[total_seq_len, top_k]``, ``-inf`` past a token's local
        candidates.

    Raises:
        ValueError: If either cache's key and value head dims differ.
        ValueError: If ``dcp_size`` or ``dcp_interleave`` is less than 1.
        ValueError: If ``mla_collection`` is NVFP4 and lacks
            ``kv_scales``, ``scales_page_stride``, or
            ``scales_lookup_table``.
        ValueError: If ``dcp_rank`` is not a rank-1 int32 tensor on the
            device of ``q``.
        ValueError: If ``q`` is not a rank-3 FP8 E4M3 tensor on a GPU.
        ValueError: If ``q_s``, ``input_row_offsets``, or the key cache
            blocks or scales have the wrong dtype or rank, or are not on the
            device of ``q``.
        ValueError: If ``layer_idx`` is not a uint32 tensor on the CPU.
        ValueError: If ``top_k`` is outside ``[1, 2048]``.
        ValueError: If ``mask_variant`` is neither ``NULL_MASK`` nor
            ``CAUSAL_MASK``.
    """
    if dcp_size < 1 or dcp_interleave < 1:
        raise ValueError(
            "dcp_size and dcp_interleave must be positive, got"
            f" {dcp_size} and {dcp_interleave}"
        )
    # An NVFP4 MLA cache pages its scales apart from its values, so its rows
    # carry each selection's scale-pool row after the value row.
    nvfp4_mla = mla_collection.kv_blocks.dtype == DType.uint8
    if nvfp4_mla and (
        mla_collection.kv_scales is None
        or mla_collection.scales_page_stride is None
        or mla_collection.scales_lookup_table is None
    ):
        raise ValueError(
            "an NVFP4 MLA cache must carry its scale operands (kv_scales,"
            " scales_page_stride and scales_lookup_table)"
        )
    _validate_argument_tensor(
        "dcp_rank", dcp_rank, dtype=DType.int32, rank=1, device=q.device
    )
    _validate_mla_fp8_index_top_k(
        q,
        q_s,
        input_row_offsets,
        k_collection,
        layer_idx,
        top_k,
        mask_variant,
        kpool=1,
    )
    rows_type = TensorType(
        dtype=DType.int32,
        shape=(q.shape[0], 2 * top_k if nvfp4_mla else top_k),
        device=q.device,
    )
    op_name = "attention.mla.indexer.ragged.float8.paged.remap.cp"
    values: list[Value[Any]] = [
        q,
        q_s,
        input_row_offsets,
        *k_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        mla_collection.kv_blocks,
        mla_collection.lookup_table,
    ]
    if nvfp4_mla:
        op_name += ".nvfp4"
        assert mla_collection.kv_scales is not None
        assert mla_collection.scales_page_stride is not None
        assert mla_collection.scales_lookup_table is not None
        values += [
            mla_collection.kv_scales,
            mla_collection.scales_page_stride,
            mla_collection.scales_lookup_table,
        ]
    values.append(dcp_rank)
    values.append(_mixed_step_split_value(k_collection.mixed_step_split))
    results = ops.inplace_custom(
        op_name,
        device=q.device,
        values=values,
        out_types=[
            # The logical slots are not written, so they have no rows.
            TensorType(dtype=DType.int32, shape=(0, top_k), device=q.device),
            rows_type,
            TensorType(
                dtype=DType.bfloat16,
                shape=(q.shape[0], top_k),
                device=q.device,
            ),
        ],
        parameters={
            "num_heads": int(q.shape[1]),
            "depth": int(q.shape[2]),
            "k": top_k,
            "quantization_granularity": quantization_granularity,
            "mask_str": _mask_str(mask_variant),
            "dcp_size": dcp_size,
            "dcp_interleave": dcp_interleave,
        },
    )
    return results[1].tensor, results[2].tensor


def cp_merge_topk(
    local_rows: TensorValue,
    scores: TensorValue,
    dcp_rank: TensorValue,
    dcp_size: int,
    halves: int = 1,
) -> TensorValue:
    """Keeps this rank's indexer selections that are in its group's top-k.

    Under decode context parallelism (DCP), each rank of a group stores a
    slice of every request's cache and selects the top-k of its own key slots
    with :func:`mla_fp8_index_top_k_physical_cp`. This op takes every rank's
    selection scores and keeps the ``min(k, candidates)`` highest of the
    ``dcp_size * k`` candidates. It returns the rows of this rank that are
    among them, so the group as a whole keeps its top-k up to ties.

    The result is the packed selection the sparse attention layers consume
    (:func:`split_selection`): one ``[T, halves * k + 1]`` matrix whose first
    ``halves * k`` columns hold this rank's selected rows, compacted to the
    front of each half and then ``-1``, and whose last column holds the count.
    Writing it directly from the kernel avoids the concat (and its copies) of
    packing the rows and the count separately.

    Ties at the threshold go to the lowest columns, so every rank makes the
    same choice. A score of ``-inf`` marks padding and is never selected. A
    selected candidate whose row is ``-1`` is dropped.

    Over an NVFP4 MLA cache each selection is a value row and its scale-pool
    row ``k`` columns later (``halves=2``); the scale rows move with their
    value rows, so both halves of the result are compacted the same way.

    Args:
        local_rows: The int32 selections of this rank on a GPU,
            ``[T, halves * k]``: the value rows, then, with ``halves=2``, their
            scale-pool rows.
        scores: The bfloat16 selection scores of every rank,
            ``[T, dcp_size * k]``, on the device of ``local_rows``. Rank ``r``
            owns columns ``[r * k, (r + 1) * k)``.
        dcp_rank: The int32 ``[1]`` tensor holding this rank, in
            ``[0, dcp_size)``, on the device of ``local_rows``.
        dcp_size: The number of ranks in the DCP group.
        halves: The number of rows per selection: ``1``, or ``2`` for a value
            row and its scale-pool row. Defaults to ``1``.

    Returns:
        ``[T, halves * k + 1]`` int32 this rank's packed selection: the
        selected rows, compacted to the front of each half and then ``-1``,
        with the count in the last column.

    Raises:
        ValueError: If ``local_rows`` is not a rank-2 int32 tensor on a GPU.
        ValueError: If ``scores`` is not a rank-2 bfloat16 tensor on the
            device of ``local_rows``.
        ValueError: If ``dcp_rank`` is not a rank-1 int32 tensor on the device
            of ``local_rows``.
        ValueError: If ``halves`` is not 1 or 2.
        ValueError: If ``halves`` does not divide the width of ``local_rows``.
        ValueError: If ``dcp_size`` is less than 1.
        ValueError: If ``dcp_size * k`` is greater than 16384.
        ValueError: If ``scores`` is not ``dcp_size * k`` columns wide.
    """
    _validate_argument_tensor(
        "local_rows",
        local_rows,
        dtype=DType.int32,
        rank=2,
        device_type=DeviceKind.GPU,
    )
    _validate_argument_tensor(
        "scores",
        scores,
        dtype=DType.bfloat16,
        rank=2,
        device=local_rows.device,
    )
    _validate_argument_tensor(
        "dcp_rank",
        dcp_rank,
        dtype=DType.int32,
        rank=1,
        device=local_rows.device,
    )
    if halves not in (1, 2):
        raise ValueError(f"halves must be 1 or 2, got {halves}")
    if int(local_rows.shape[1]) % halves:
        raise ValueError(
            f"local_rows must be [T, halves * k] with halves={halves}, got"
            f" {local_rows.shape}"
        )
    k = int(local_rows.shape[1]) // halves
    if dcp_size < 1:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    if dcp_size * k > 16384:
        raise ValueError(
            f"dcp_size * k must be at most 16384, got {dcp_size} * {k}"
        )
    if int(scores.shape[1]) != dcp_size * k:
        raise ValueError(
            f"scores must be [T, dcp_size * k] = [T, {dcp_size * k}], got"
            f" {scores.shape}"
        )
    parameters: dict[str, bool | int | str | DType] = {
        "dcp_size": dcp_size,
        "k": k,
    }
    # Emitted only when set, so the plain op is unchanged.
    if halves != 1:
        parameters["halves"] = halves
    selection = ops.custom(
        "attention.mla.cp_merge_topk",
        device=local_rows.device,
        values=[local_rows, scores, dcp_rank],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=(*local_rows.shape[:-1], halves * k + 1),
                device=local_rows.device,
            ),
        ],
        parameters=parameters,
    )
    return selection[0].tensor


_CP_LSE_FLOOR = -1e30
"""A finite stand-in for the ``-inf`` LSE of a rank with no keys, so the
packed lanes stay finite and the rank's merge weight is exactly 0."""

_CP_LN2 = math.log(2.0)
"""The LSE is base 2; ``exp`` is not."""


def _cp_pack_partials_unfused(
    out: TensorValue, lse: TensorValue, dcp_size: int, lanes: int
) -> TensorValue:
    """The packing as graph ops, the CPU arm of :func:`cp_pack_partials`.

    The reference the GPU kernel must match byte for byte: the LSE clamp,
    the lane split, the head-minor row permute and the concat.
    """
    lse = ops.cast(lse, DType.float32)
    lse = ops.max(
        lse, ops.constant(_CP_LSE_FLOOR, DType.float32, device=lse.device)
    )
    tokens = out.shape[0]
    heads, depth = int(out.shape[1]), int(out.shape[2])
    h = heads // dcp_size
    rows = ops.permute(
        ops.reshape(out, [tokens, dcp_size, h, depth]), [0, 1, 3, 2]
    )
    if lanes == 1:
        lane_tensors = [lse]
    else:
        lane_tensors = []
        rest = lse
        for _ in range(lanes):
            lane = ops.cast(rest, out.dtype)
            lane_tensors.append(lane)
            rest = rest - ops.cast(lane, DType.float32)
    packed = ops.concat(
        [
            rows,
            *[
                ops.reshape(lane, [tokens, dcp_size, 1, h])
                for lane in lane_tensors
            ],
        ],
        axis=2,
    )
    return ops.reshape(packed, [tokens, dcp_size, (depth + lanes) * h])


def _cp_merge_partials_unfused(
    received: TensorValue, heads: int, depth: int, dcp_size: int, lanes: int
) -> TensorValue:
    """The merge as graph ops, the CPU arm of :func:`cp_merge_partials`.

    The reference the GPU kernel must match byte for byte: the lane sum,
    the max-shift, the exp2 weights over their sum and the weighted output
    sum, all in float32.
    """
    tokens = received.shape[0]
    width = depth + lanes
    split = ops.reshape(received, [tokens, dcp_size, width, heads])
    outs = ops.cast(split[:, :, :depth, :], DType.float32)
    lane_tensors = ops.cast(split[:, :, depth:, :], DType.float32)
    lse = ops.sum(lane_tensors, axis=2)  # [T, dcp, 1, h]
    # Max-shift before exponentiating.
    peak = ops.max(lse, axis=1)  # [T, 1, 1, h]
    weight = ops.exp((lse - peak) * _CP_LN2)
    weight = weight / ops.sum(weight, axis=1)
    merged = ops.squeeze(ops.sum(outs * weight, axis=1), 1)  # [T, D, h]
    return ops.cast(ops.permute(merged, [0, 2, 1]), received.dtype)


def cp_pack_partials(
    out: TensorValue,
    lse: TensorValue,
    dcp_size: int,
    lanes: int,
) -> TensorValue:
    """Packs one rank's partial attention and LSE per destination rank.

    Under decode context parallelism every rank of a group attends all the
    group's heads over its own keys; the group merges the ranks' partial
    outputs by their log-sum-exp through one packed all-to-all. This packs
    this rank's ``out`` ``[T, H, D]`` and per-head base-2 LSE ``lse``
    ``[T, H]`` (float32) into ``[T, dcp_size, (D + lanes) * h]``, ``h = H /
    dcp_size``: chunk ``r`` holds destination ``r``'s heads as ``[D +
    lanes, h]`` rows, the output's ``D`` features and then the LSE lanes,
    each row one value per head. A bfloat16 output carries each float32 LSE
    as three bfloat16 lanes (``lanes = 3``), a float32 output as itself
    (``lanes = 1``). An LSE of ``-inf`` (a rank with no keys) is clamped to
    ``-1e30`` first, so the lanes stay finite and the rank's merge weight
    is 0.

    On the GPU this is one fused kernel; on the CPU it is the graph-op
    chain above, which the kernel matches byte for byte.

    Args:
        out: The partial attention output, ``[T, H, D]``, bfloat16 or
            float32.
        lse: The per-head base-2 LSE, ``[T, H]``, float32, on ``out``'s
            device.
        dcp_size: Ranks in the decode context-parallel group.
        lanes: LSE lanes per head: 3 beside a bfloat16 output, 1 beside a
            float32 one.

    Returns:
        The packed partials, ``[T, dcp_size, (D + lanes) * h]`` in
        ``out``'s dtype.

    Raises:
        ValueError: If a shape, dtype or device disagrees, ``dcp_size``
            does not divide the heads, or ``lanes`` is not 1 or 3.
    """
    _validate_argument_tensor("out", out, rank=3)
    _validate_argument_tensor(
        "lse", lse, dtype=DType.float32, rank=2, device=out.device
    )
    # The rows are a served graph's symbolic `total_seq_len` and the heads are
    # static, so the two leading extents are compared as dims.
    if lse.shape[0] != out.shape[0] or lse.shape[1] != out.shape[1]:
        raise ValueError(
            "lse must hold one value a head for out's rows and heads:"
            f" out is {out.shape[0]}x{out.shape[1]}, lse is"
            f" {lse.shape[0]}x{lse.shape[1]}"
        )
    if out.dtype not in (DType.bfloat16, DType.float32):
        raise ValueError(
            f"the packed partials are bfloat16 or float32, got {out.dtype}"
        )
    if dcp_size < 1:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    if lanes not in (1, 3):
        raise ValueError(f"lanes must be 1 or 3, got {lanes}")
    heads, depth = int(out.shape[1]), int(out.shape[2])
    if heads % dcp_size:
        raise ValueError(
            f"dcp_size must divide out's {heads} heads, got {dcp_size}"
        )
    if out.device == DeviceRef.CPU():
        return _cp_pack_partials_unfused(out, lse, dcp_size, lanes)
    h = heads // dcp_size
    results = ops.custom(
        "attention.mla.cp_pack_partials",
        device=out.device,
        values=[out, lse],
        out_types=[
            TensorType(
                dtype=out.dtype,
                shape=(out.shape[0], dcp_size, (depth + lanes) * h),
                device=out.device,
            )
        ],
        parameters={
            "dcp_size": dcp_size,
            "lanes": lanes,
            "dtype": out.dtype,
        },
    )
    return results[0].tensor


def cp_merge_partials(
    received: TensorValue,
    heads: int,
    depth: int,
    dcp_size: int,
    lanes: int,
    output_gate: TensorValue | None = None,
) -> TensorValue:
    """Merges the packed partials a rank received for its own heads.

    ``received`` is ``[T, dcp_size, (D + lanes) * h]``: chunk ``s`` holds
    source rank ``s``'s ``[D + lanes, h]`` partials for this rank's ``h``
    heads, as :func:`cp_pack_partials` packed them. Returns ``[T, h, D]``:
    the log-sum-exp weighted sum of the chunks -- sum each chunk's LSE
    lanes in float32, take the peak LSE over the ranks, weight each rank by
    ``exp2(lse - peak)`` over their sum, and sum the weighted outputs in
    float32 before the one cast to the output dtype.

    On the GPU this is one fused kernel; on the CPU it is the graph-op
    chain above, which the kernel matches byte for byte.

    Args:
        received: The received packed partials, ``[T, dcp_size, (D +
            lanes) * h]``, bfloat16 or float32.
        heads: This rank's heads ``h``, the merged output's head count.
        depth: The output's feature width ``D``.
        dcp_size: Ranks in the decode context-parallel group.
        lanes: LSE lanes per head: 3 beside a bfloat16 output, 1 beside a
            float32 one.
        output_gate: The per-token output gate, `[T, h * D]` in
            ``received``'s dtype, in any row stride -- or the wider row it is
            the last ``h * D`` columns of, which is the contiguous form the
            layer's fused input projection already has, so no copy of a
            column slice has to run ahead of this op. Beside it the merge
            also scales its output by ``sigmoid(output_gate)``, as
            ``merged * sigmoid(output_gate)`` would, so the caller needs no
            second pass over the ``[T, h, D]`` output. The arithmetic is the
            same one, so the gated merge is byte-identical to the product.

    Returns:
        The merged output, ``[T, heads, depth]`` in ``received``'s dtype.

    Raises:
        ValueError: If a shape, dtype or device disagrees, or ``lanes`` is
            not 1 or 3.
    """
    _validate_argument_tensor("received", received, rank=3)
    if received.dtype not in (DType.bfloat16, DType.float32):
        raise ValueError(
            f"the packed partials are bfloat16 or float32, got {received.dtype}"
        )
    if dcp_size < 1:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    if lanes not in (1, 3):
        raise ValueError(f"lanes must be 1 or 3, got {lanes}")
    if heads < 1 or depth < 1:
        raise ValueError(
            f"heads and depth must be positive, got {heads} and {depth}"
        )
    if (
        int(received.shape[1]) != dcp_size
        or int(received.shape[2]) != (depth + lanes) * heads
    ):
        raise ValueError(
            f"received must be [T, {dcp_size}, {(depth + lanes) * heads}],"
            f" got {received.shape}"
        )
    if output_gate is not None:
        _validate_argument_tensor("output_gate", output_gate, rank=2)
        # A served ragged decode graph's row extent is the symbolic
        # `total_seq_len`, so the two rows are compared as dims: reading
        # either as an int fails the graph build.
        if (
            output_gate.shape[0] != received.shape[0]
            or int(output_gate.shape[1]) < heads * depth
        ):
            raise ValueError(
                f"output_gate must be [T, {heads * depth}] or a wider row it"
                f" ends, got {output_gate.shape}"
            )
        if output_gate.dtype != received.dtype:
            raise ValueError(
                "output_gate must share the output dtype, got"
                f" {output_gate.dtype} and {received.dtype}"
            )
        if output_gate.device != received.device:
            raise ValueError(
                "output_gate must be on the output's device, got"
                f" {output_gate.device} and {received.device}"
            )
    if received.device == DeviceRef.CPU():
        merged = _cp_merge_partials_unfused(
            received, heads, depth, dcp_size, lanes
        )
        if output_gate is None:
            return merged
        # The chain's arithmetic, in the chain's order: the merged output in
        # its own dtype, times the gate's sigmoid. The gate is the operand's
        # row suffix when it is wider than the gate.
        gate = output_gate[:, int(output_gate.shape[1]) - heads * depth :]
        flat = ops.reshape(merged, [merged.shape[0], heads * depth])
        return ops.reshape(flat * ops.sigmoid(gate), merged.shape)
    results = ops.custom(
        "attention.mla.cp_merge_partials",
        device=received.device,
        # The kernel reads the gate only beside `has_output_gate`; the merge's
        # own input stands in for it otherwise, and costs nothing.
        values=[
            received,
            received if output_gate is None else output_gate,
        ],
        out_types=[
            TensorType(
                dtype=received.dtype,
                shape=(received.shape[0], heads, depth),
                device=received.device,
            )
        ],
        parameters={
            "dcp_size": dcp_size,
            "lanes": lanes,
            "dtype": received.dtype,
            "has_output_gate": output_gate is not None,
        },
    )
    return results[0].tensor


def mla_kpool_compress(
    k: TensorValue,
    gate: TensorValue,
    ape: TensorValue,
    input_row_offsets: TensorValue,
    pool_row_offsets: TensorValue,
    cache_lengths: TensorValue,
    kpool: int,
) -> TensorValue:
    """Compresses each complete k-pool of this call's tokens into one key.

    A *k-pool* is ``kpool`` consecutive tokens of one request that the
    sparse attention indexer scores as one pooled key. Pool ``p`` covers
    absolute positions ``[p * kpool, (p + 1) * kpool)``. For each channel,
    the op takes a float32 softmax of ``gate + ape`` across the pool's
    tokens and uses it to weight their keys.

    The op builds only pools whose tokens all arrive in this call. When a
    request's cached prefix ends partway through a pool, the op skips the
    call's tokens up to the next pool boundary. :func:`mla_kpool_ring_close`
    closes that pool. :func:`mla_kpool_seed_tail` saves the tokens after the
    last complete pool.

    Args:
        k: The layer-normed indexer keys, ``[total_tokens, head_dim]``.
        gate: The gate score of each token, ``[total_tokens, head_dim]``, in
            the dtype of ``k``.
        ape: The float32 within-pool position embedding,
            ``[kpool, head_dim]``.
        input_row_offsets: The uint32 token row offsets of each request,
            ``[batch + 1]``.
        pool_row_offsets: The uint32 pool row offsets of each request,
            ``[batch + 1]``. Request ``b`` owns output rows
            ``[pool_row_offsets[b], pool_row_offsets[b + 1])``. The last entry
            is the total pool count.
        cache_lengths: The uint32 cached-prefix length of each request,
            ``[batch]``, which places the call's tokens on the pool grid.
        kpool: The number of tokens per pool.

    Returns:
        The pooled keys, ``[total_tokens // kpool, head_dim]``, in the dtype
        of ``k``. The op writes rows ``[0, pool_row_offsets[-1])`` and leaves
        the rest unwritten.

    Raises:
        ValueError: If ``kpool`` is less than 1.
        ValueError: If ``k`` or ``gate`` is not rank 2.
        ValueError: If ``k`` and ``gate`` differ in ``head_dim`` or dtype.
        ValueError: If ``ape`` is not ``[kpool, head_dim]``.
    """
    if kpool < 1:
        raise ValueError(f"kpool must be at least 1, got {kpool}")
    if k.rank != 2 or gate.rank != 2:
        raise ValueError(
            f"k and gate must be rank 2, got {k.rank} and {gate.rank}"
        )
    if k.shape[1] != gate.shape[1]:
        raise ValueError(
            "k and gate must share head_dim, got"
            f" {k.shape[1]} and {gate.shape[1]}"
        )
    if k.dtype != gate.dtype:
        raise ValueError(
            f"k and gate must share dtype, got {k.dtype} and {gate.dtype}"
        )
    if ape.rank != 2 or ape.shape[0] != kpool or ape.shape[1] != k.shape[1]:
        raise ValueError(
            f"ape must be [kpool, head_dim] = [{kpool}, {k.shape[1]}], got"
            f" {ape.shape}"
        )

    return ops.custom(
        "attention.mla.kpool.compress",
        device=k.device,
        values=[
            k,
            gate,
            ape,
            input_row_offsets,
            pool_row_offsets,
            cache_lengths,
        ],
        out_types=[
            TensorType(
                dtype=k.dtype,
                shape=(k.shape[0] // kpool, k.shape[1]),
                device=k.device,
            )
        ],
        parameters={"head_dim": int(k.shape[1]), "kpool": kpool},
    )[0].tensor


def mla_kpool_expand_topk(
    pool_ids: TensorValue,
    input_row_offsets: TensorValue,
    cache_lengths: TensorValue,
    kpool: int,
    always_select_tail: bool = True,
    own_group: bool = False,
) -> TensorValue:
    """Expands selected k-pool ids into the token positions they cover.

    Pool ``p`` covers token positions ``[p * kpool, (p + 1) * kpool)``, so
    each row of ``pool_topk`` pool ids becomes ``pool_topk * kpool``
    positions. With ``always_select_tail``, each row also gets the query's
    most recent ``visible % kpool`` positions, which no complete pool covers
    yet. ``visible`` is the request's cache length plus the query's index in
    the request plus 1.

    Each output row holds the selected pools' positions in selection order,
    then the tail positions, then ``-1`` in the remaining columns. The op
    skips negative pool ids, so every valid entry comes before the padding.

    With ``own_group`` the tail is the query's own group instead: the positions
    from the group's first token through the query itself, ``1`` to ``kpool``
    of them. It pairs with ``mla_fp8_index_top_k(..., own_group=True)``, which
    scores only the pools strictly before the query's group.

    Args:
        pool_ids: The int32 selected pool ids,
            ``[total_seq_len, pool_topk]``, ``-1`` where the indexer selected
            no pool.
        input_row_offsets: The uint32 token row offsets of each request,
            ``[batch + 1]``.
        cache_lengths: The uint32 number of cached tokens of each request,
            ``[batch]``.
        kpool: The number of tokens per pool.
        always_select_tail: Whether to append the positions of the
            incomplete trailing pool. Defaults to ``True``.
        own_group: Whether the appended tail is the query's own group, query
            included. Requires ``always_select_tail``. Defaults to ``False``.

    Returns:
        The int32 token positions,
        ``[total_seq_len, pool_topk * kpool + tail]``, ``-1`` where unused.
        ``tail`` is ``kpool`` with ``own_group``, ``kpool - 1`` with
        ``always_select_tail``, and ``0`` otherwise.

    Raises:
        ValueError: If ``kpool`` is less than 1.
        ValueError: If ``pool_ids`` is not rank 2.
        ValueError: If ``own_group`` is set without ``always_select_tail``.
    """
    if kpool < 1:
        raise ValueError(f"kpool must be at least 1, got {kpool}")
    if pool_ids.rank != 2:
        raise ValueError(f"pool_ids must be rank 2, got {pool_ids.rank}")
    if own_group and not always_select_tail:
        raise ValueError("own_group appends the tail, so it needs it enabled.")

    pool_topk = int(pool_ids.shape[1])
    tail_width = (
        kpool if own_group else (kpool - 1 if always_select_tail else 0)
    )

    return ops.custom(
        "attention.mla.kpool.expand_topk",
        device=pool_ids.device,
        values=[pool_ids, input_row_offsets, cache_lengths],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=(pool_ids.shape[0], pool_topk * kpool + tail_width),
                device=pool_ids.device,
            )
        ],
        parameters={
            "kpool": kpool,
            "pool_topk": pool_topk,
            "always_select_tail": always_select_tail,
            **({"own_group": True} if own_group else {}),
        },
    )[0].tensor


def mla_kpool_seed_tail(
    tail: BufferValue,
    k: TensorValue,
    gate: TensorValue,
    input_row_offsets: TensorValue,
    cache_lengths: TensorValue,
    slot_idx: TensorValue,
    kpool: int,
    k_norm_weight: TensorValue | None = None,
    k_norm_bias: TensorValue | None = None,
    k_norm_epsilon: float | None = None,
) -> None:
    """Saves each request's incomplete trailing k-pool to the tail ring.

    :func:`mla_kpool_compress` builds only complete k-pools. For each
    request, this op copies the keys and gate scores of the tokens after its
    last complete pool into the request's ring slot. Those are the positions
    from ``max(cache_length, (end // kpool) * kpool)`` up to ``end``, where
    ``end`` is the cache length plus the request's new tokens. A token at
    ``position`` goes to index ``position % kpool`` of the slot.
    :func:`mla_kpool_ring_close` and :func:`mla_kpool_append` read them once
    later tokens complete the pool.

    Args:
        tail: The persistent ring of incomplete pools, one slot per request,
            ``[max_slots, 2, kpool, head_dim]`` in the dtype of ``k``,
            updated in place. Index 0 of the second axis holds keys, and
            index 1 holds gate scores.
        k: The indexer keys, ``[total_tokens, head_dim]``, layer-normed or
            raw when the key norm arguments are set.
        gate: The gate score of each token, ``[total_tokens, head_dim]``, in
            the dtype of ``k``.
        input_row_offsets: The uint32 token row offsets of each request,
            ``[batch + 1]``.
        cache_lengths: The uint32 cached-prefix length of each request,
            ``[batch]``.
        slot_idx: The uint32 ring slot of each request, ``[batch]``.
        kpool: The number of tokens per pool.
        k_norm_weight: The key LayerNorm scale, ``[head_dim]`` in the dtype
            of ``k``. Set it with ``k_norm_bias`` and ``k_norm_epsilon`` to
            pass raw keys. The op then layer-normalizes each key to the same
            values :func:`~max.graph.ops.layer_norm` gives in the dtype of
            ``k``. Defaults to ``None``, which takes ``k`` as normalized.
        k_norm_bias: The key LayerNorm bias, ``[head_dim]`` in the dtype of
            ``k``. Defaults to ``None``.
        k_norm_epsilon: The key LayerNorm epsilon. Defaults to ``None``.

    Raises:
        ValueError: If ``kpool`` is less than 1.
        ValueError: If ``k`` or ``gate`` is not rank 2.
        ValueError: If ``k`` and ``gate`` differ in ``head_dim`` or dtype.
        ValueError: If only some of ``k_norm_weight``, ``k_norm_bias``, and
            ``k_norm_epsilon`` are set.
        ValueError: If the key norm weights are not rank-1 ``[head_dim]``
            tensors in the dtype of ``k``.
        ValueError: If the key norm is set and ``head_dim`` is not 128.
    """
    if kpool < 1:
        raise ValueError(f"kpool must be at least 1, got {kpool}")
    if k.rank != 2 or gate.rank != 2:
        raise ValueError(
            f"k and gate must be rank 2, got {k.rank} and {gate.rank}"
        )
    if k.shape[1] != gate.shape[1]:
        raise ValueError(
            "k and gate must share head_dim, got"
            f" {k.shape[1]} and {gate.shape[1]}"
        )
    if k.dtype != gate.dtype:
        raise ValueError(
            f"k and gate must share dtype, got {k.dtype} and {gate.dtype}"
        )

    values: list[Value[Any]] = [
        tail,
        k,
        gate,
        input_row_offsets,
        cache_lengths,
        slot_idx,
    ]
    op_name = "attention.mla.kpool.seed_tail"
    if any(x is not None for x in (k_norm_weight, k_norm_bias, k_norm_epsilon)):
        values += _kpool_key_norm_operands(
            k, k_norm_weight, k_norm_bias, k_norm_epsilon
        )
        op_name += ".knorm"
    ops.inplace_custom(
        op_name,
        device=k.device,
        values=values,
        parameters={"head_dim": int(k.shape[1]), "kpool": kpool},
    )


def _kpool_key_norm_operands(
    k: TensorValue,
    weight: TensorValue | None,
    bias: TensorValue | None,
    epsilon: float | None,
) -> list[Value[Any]]:
    """Returns the ``.knorm`` k-pool ops' trailing key-norm operands.

    Raises:
        ValueError: If any of ``weight``, ``bias`` and ``epsilon`` is
            missing, if the weights are not ``[head_dim]`` in ``k``'s dtype,
            or if the keys are not 128 channels wide.
    """
    if weight is None or bias is None or epsilon is None:
        raise ValueError(
            "A key norm needs k_norm_weight, k_norm_bias and k_norm_epsilon."
        )
    _check_rank(1, k_norm_weight=weight, k_norm_bias=bias)
    _check_dtype(k.dtype, k_norm_weight=weight, k_norm_bias=bias)
    if weight.shape[0] != k.shape[1] or bias.shape[0] != k.shape[1]:
        raise ValueError(
            f"The key norm's weights must be [{k.shape[1]}], got"
            f" {weight.shape} and {bias.shape}."
        )
    if k.shape[1] != 128:
        raise ValueError(
            f"The k-pool kernels norm 128-channel keys, got {k.shape[1]}."
        )
    return [
        weight,
        bias,
        ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
    ]


def mla_kpool_ring_close(
    tail: BufferValue,
    k: TensorValue,
    gate: TensorValue,
    ape: TensorValue,
    input_row_offsets: TensorValue,
    cache_lengths: TensorValue,
    slot_idx: TensorValue,
    kpool: int,
) -> tuple[TensorValue, TensorValue]:
    """Closes each request's pending k-pool with this call's first tokens.

    When a request's cached prefix ends partway through a k-pool, the tail
    ring holds that pool's first ``cache_length % kpool`` tokens, written by
    :func:`mla_kpool_seed_tail`. The op pools them with the call's first
    ``kpool - cache_length % kpool`` tokens, using the same per-channel
    softmax as :func:`mla_kpool_compress`. It closes at most one pool per
    request. :func:`mla_kpool_compress` builds the call's later complete
    pools.

    Args:
        tail: The persistent ring of incomplete pools, one slot per request,
            ``[max_slots, 2, kpool, head_dim]`` in the dtype of ``k``. The op
            reads it and doesn't update it.
        k: This call's layer-normed keys, ``[total_tokens, head_dim]``.
        gate: This call's gate scores, ``[total_tokens, head_dim]``, in the
            dtype of ``k``.
        ape: The float32 within-pool position embedding,
            ``[kpool, head_dim]``.
        input_row_offsets: The uint32 token row offsets of each request,
            ``[batch + 1]``.
        cache_lengths: The uint32 cached-prefix length of each request,
            ``[batch]``.
        slot_idx: The uint32 ring slot of each request, ``[batch]``.
        kpool: The number of tokens per pool.

    Returns:
        A tuple of the pooled keys and the closed pool ids. The pooled keys
        are ``[batch, head_dim]`` in the dtype of ``k``, where ``batch`` is
        ``cache_lengths.shape[0]``. The op writes only the rows whose pool id
        is non-negative. The pool ids are int32, ``[batch]``: the id
        ``cache_length // kpool`` of the pool each request closed, or ``-1``
        when the request had no pending pool or too few new tokens to finish
        it.

    Raises:
        ValueError: If ``kpool`` is less than 1.
        ValueError: If ``k`` or ``gate`` is not rank 2.
        ValueError: If ``k`` and ``gate`` differ in ``head_dim`` or dtype.
        ValueError: If ``ape`` is not ``[kpool, head_dim]``.
    """
    if kpool < 1:
        raise ValueError(f"kpool must be at least 1, got {kpool}")
    if k.rank != 2 or gate.rank != 2:
        raise ValueError(
            f"k and gate must be rank 2, got {k.rank} and {gate.rank}"
        )
    if k.shape[1] != gate.shape[1]:
        raise ValueError(
            "k and gate must share head_dim, got"
            f" {k.shape[1]} and {gate.shape[1]}"
        )
    if k.dtype != gate.dtype:
        raise ValueError(
            f"k and gate must share dtype, got {k.dtype} and {gate.dtype}"
        )
    if ape.rank != 2 or ape.shape[0] != kpool or ape.shape[1] != k.shape[1]:
        raise ValueError(
            f"ape must be [kpool, head_dim] = [{kpool}, {k.shape[1]}], got"
            f" {ape.shape}"
        )

    batch = cache_lengths.shape[0]
    results = ops.inplace_custom(
        "attention.mla.kpool.ring_close",
        device=k.device,
        values=[
            tail,
            k,
            gate,
            ape,
            input_row_offsets,
            cache_lengths,
            slot_idx,
        ],
        out_types=[
            TensorType(
                dtype=k.dtype, shape=(batch, k.shape[1]), device=k.device
            ),
            TensorType(dtype=DType.int32, shape=(batch,), device=k.device),
        ],
        parameters={"head_dim": int(k.shape[1]), "kpool": kpool},
    )
    return results[0].tensor, results[1].tensor


def _mixed_step_split_value(
    mixed_step_split: TensorValue | None,
) -> TensorValue:
    """Returns the mixed-step split operand of the ops that can split.

    ``None`` sends zeros, which the ops read as no split, so a caller without a
    split record runs today's routes.
    """
    if mixed_step_split is None:
        return ops.constant(
            np.zeros(MIXED_STEP_SPLIT_SIZE, dtype=np.uint32),
            dtype=DType.uint32,
            device=DeviceRef.CPU(),
        )
    _validate_argument_tensor(
        "mixed_step_split",
        mixed_step_split,
        dtype=DType.uint32,
        rank=1,
        device=DeviceRef.CPU(),
    )
    if (
        isinstance(mixed_step_split.shape[0], StaticDim)
        and int(mixed_step_split.shape[0]) != MIXED_STEP_SPLIT_SIZE
    ):
        raise ValueError(
            f"mixed_step_split must have {MIXED_STEP_SPLIT_SIZE} elements, got"
            f" {mixed_step_split.shape[0]}"
        )
    return mixed_step_split


@_rejects_split_head_dims
def mla_kpool_append(
    tail: BufferValue,
    k: TensorValue,
    gate: TensorValue,
    ape: TensorValue,
    input_row_offsets: TensorValue,
    slot_idx: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    kpool: int,
    quantization_granularity: int,
    scale_ub: float = 1200.0,
    k_norm_weight: TensorValue | None = None,
    k_norm_bias: TensorValue | None = None,
    k_norm_epsilon: float | None = None,
) -> None:
    """Pools, FP8-quantizes, and caches every k-pool this call completes.

    A *k-pool* is ``kpool`` consecutive tokens of one request that the
    sparse attention indexer scores as one pooled key. The op pools each
    k-pool that this call's tokens complete, including a pool it closes
    from the tail ring, as :func:`mla_kpool_ring_close` and
    :func:`mla_kpool_compress` do. It quantizes each pooled key to FP8 E4M3
    with one float32 scale and writes it to ``kv_collection``.

    The cache length of each request places its pools. Pool ``P`` fills
    cache positions ``[P * kpool, (P + 1) * kpool)``, with
    ``head_dim // kpool`` values at each position. Each of those positions
    stores the pool's scale.

    The op reads the tail ring and doesn't update it. Call
    :func:`mla_kpool_seed_tail` after this op.

    Args:
        tail: The persistent ring of incomplete pools, one slot per request,
            ``[max_slots, 2, kpool, head_dim]`` in the dtype of ``k``.
        k: This call's keys, ``[total_tokens, head_dim]``, layer-normed or
            raw when the key norm arguments are set. ``head_dim`` must be a
            multiple of ``kpool``.
        gate: This call's gate scores, ``[total_tokens, head_dim]``, in the
            dtype of ``k``.
        ape: The float32 within-pool position embedding,
            ``[kpool, head_dim]``.
        input_row_offsets: The uint32 token row offsets of each request,
            ``[batch + 1]``.
        slot_idx: The uint32 ring slot of each request, ``[batch]``.
        kv_collection: The pooled key cache, ``head_dim // kpool`` values
            wide at each position. It must have ``kv_scales``,
            ``scales_page_stride``, and ``scales_lookup_table`` set.
        layer_idx: The uint32 scalar that selects the cache layer.
        kpool: The number of tokens per pool.
        quantization_granularity: The number of cache values per scale.
        scale_ub: The upper bound on a pool's maximum absolute value when the
            op computes its scale. Defaults to ``1200.0``.
        k_norm_weight: The key LayerNorm scale, ``[head_dim]`` in the dtype
            of ``k``. Set it with ``k_norm_bias`` and ``k_norm_epsilon`` to
            pass raw keys, which the op normalizes as
            :func:`mla_kpool_seed_tail` does. Defaults to ``None``.
        k_norm_bias: The key LayerNorm bias, ``[head_dim]`` in the dtype of
            ``k``. Defaults to ``None``.
        k_norm_epsilon: The key LayerNorm epsilon. Defaults to ``None``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``kpool`` is less than 1.
        ValueError: If ``k`` or ``gate`` is not rank 2.
        ValueError: If ``k`` and ``gate`` differ in ``head_dim`` or dtype.
        ValueError: If ``ape`` is not ``[kpool, head_dim]``.
        ValueError: If ``kv_collection`` lacks ``kv_scales``,
            ``scales_page_stride``, or ``scales_lookup_table``.
        ValueError: If only some of ``k_norm_weight``, ``k_norm_bias``, and
            ``k_norm_epsilon`` are set.
        ValueError: If the key norm weights are not rank-1 ``[head_dim]``
            tensors in the dtype of ``k``.
        ValueError: If the key norm is set and ``head_dim`` is not 128.
    """
    if kpool < 1:
        raise ValueError(f"kpool must be at least 1, got {kpool}")
    if k.rank != 2 or gate.rank != 2:
        raise ValueError(
            f"k and gate must be rank 2, got {k.rank} and {gate.rank}"
        )
    if k.shape[1] != gate.shape[1] or k.dtype != gate.dtype:
        raise ValueError(
            "k and gate must share head_dim and dtype, got"
            f" {k.shape} {k.dtype} and {gate.shape} {gate.dtype}"
        )
    if ape.rank != 2 or ape.shape[0] != kpool or ape.shape[1] != k.shape[1]:
        raise ValueError(
            f"ape must be [kpool, head_dim] = [{kpool}, {k.shape[1]}], got"
            f" {ape.shape}"
        )
    if (
        kv_collection.kv_scales is None
        or kv_collection.scales_page_stride is None
        or kv_collection.scales_lookup_table is None
    ):
        raise ValueError("mla_kpool_append needs a cache with scales")

    values: list[Value[Any]] = [
        tail,
        k,
        gate,
        ape,
        input_row_offsets,
        slot_idx,
        ops.constant(scale_ub, DType.float32, device=DeviceRef.CPU()),
        kv_collection.kv_blocks,
        kv_collection.page_stride,
        kv_collection.cache_lengths,
        kv_collection.lookup_table,
        kv_collection.max_prompt_length,
        kv_collection.max_cache_length,
        kv_collection.kv_scales,
        kv_collection.scales_page_stride,
        kv_collection.scales_lookup_table,
        layer_idx,
    ]
    op_name = "attention.mla.kpool.append.paged"
    if any(x is not None for x in (k_norm_weight, k_norm_bias, k_norm_epsilon)):
        values += _kpool_key_norm_operands(
            k, k_norm_weight, k_norm_bias, k_norm_epsilon
        )
        op_name += ".knorm"
    ops.inplace_custom(
        op_name,
        device=k.device,
        values=values,
        parameters={
            "head_dim": int(k.shape[1]),
            "kpool": kpool,
            "quantization_granularity": quantization_granularity,
        },
    )


@_rejects_split_head_dims
def mla_kpool_pool_store(
    k: TensorValue,
    w_value: TensorValue,
    w_gate: TensorValue,
    ape: TensorValue,
    norm_gamma: TensorValue,
    freqs_cis: TensorValue,
    input_row_offsets: TensorValue,
    key_collection: PagedCacheValues,
    key_layer_idx: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    kpool: int,
    quantization_granularity: int,
    norm_eps: float,
    scale_ub: float = 1200.0,
) -> None:
    """Pools, norms, ropes and FP8-caches every k-pool this call completes.

    The Hy4-flash indexer's pooling in one launch. Per group of ``kpool``
    token keys ``k_m`` and per channel ``c``::

        v[m, c]  = sum_j w_value[c, j] * k_m[j]
        g[m, c]  = sum_j w_gate[c, j] * k_m[j] + ape[m, c]
        pooled   = sum_m v[m, c] * softmax_m(g[m, c])
        y        = bf16(norm_gamma * pooled * rsqrt(mean(pooled**2) + eps))
        pool key = bf16(interleaved rope of y's trailing rope_dim channels
                        at the group's first token position)

    The projections stay float32 inside the kernel, since a float32 matmul on
    SM100 runs as TF32. The pool key is then quantized as one
    ``float8_e4m3fn`` group with a ``float32`` scale. Pool ``P`` lands at
    ``kv_collection`` positions ``[P * kpool, (P + 1) * kpool)``,
    ``head_dim // kpool`` values each, with the pool's scale in every one of
    them, as :func:`mla_kpool_append` stores it.

    The members of a pool that began in an earlier call are read from
    ``key_collection``, a per-token leaf of ``head_dim``-wide ``k`` rows. This
    op writes the trailing, still incomplete group of each request back to it,
    so the leaf needs no other writer.

    Args:
        k: This call's normalized token keys, ``[total_tokens, head_dim]``,
            the dtype of ``key_collection``.
        w_value: Value projection ``[head_dim, head_dim]`` (output, input),
            float32.
        w_gate: Gate projection ``[head_dim, head_dim]`` (output, input),
            float32.
        ape: Within-pool position embedding, ``[kpool, head_dim]``, float32.
        norm_gamma: RMSNorm scale of the pooled key, ``[head_dim]``, float32.
        freqs_cis: Rotary table ``[max_position, rope_dim]`` with the cosine
            and sine of pair ``i`` at columns ``2 * i`` and ``2 * i + 1``.
            ``rope_dim`` is the number of trailing channels rotated. Round the
            table to bfloat16 to match the reference, which multiplies by
            bfloat16 cosines and sines.
        input_row_offsets: Token row offsets per request, ``[batch + 1]``.
        key_collection: The per-token key leaf, bf16 ``head_dim`` wide, no
            scales.
        key_layer_idx: uint32 scalar, the layer to use in ``key_collection``.
        kv_collection: The pooled key cache, FP8 with float32 scales, one
            ``head_dim // kpool``-wide row per token.
        layer_idx: uint32 scalar, the layer to write in ``kv_collection``.
        kpool: Tokens per pool.
        quantization_granularity: Cache values per scale; ``head_dim``.
        norm_eps: Epsilon of the RMSNorm.
        scale_ub: Upper bound on a pool's max-abs before its scale derives.

    Raises:
        ValueError: If ``kpool`` is not positive, if the operand shapes or
            dtypes disagree, or if the pooled cache carries no scales.
    """
    if kpool < 1:
        raise ValueError(f"kpool must be at least 1, got {kpool}")
    if k.rank != 2:
        raise ValueError(f"k must be rank 2, got {k.rank}")
    head_dim = int(k.shape[1])
    for name, w in (("w_value", w_value), ("w_gate", w_gate)):
        if w.rank != 2 or w.dtype != DType.float32:
            raise ValueError(f"{name} must be a rank 2 float32 tensor")
        if int(w.shape[0]) != head_dim or int(w.shape[1]) != head_dim:
            raise ValueError(
                f"{name} must be [head_dim, head_dim] = [{head_dim},"
                f" {head_dim}], got {w.shape}"
            )
    if (
        ape.rank != 2
        or ape.dtype != DType.float32
        or int(ape.shape[0]) != kpool
        or int(ape.shape[1]) != head_dim
    ):
        raise ValueError(
            f"ape must be float32 [kpool, head_dim] = [{kpool}, {head_dim}],"
            f" got {ape.dtype} {ape.shape}"
        )
    if (
        norm_gamma.rank != 1
        or norm_gamma.dtype != DType.float32
        or int(norm_gamma.shape[0]) != head_dim
    ):
        raise ValueError(
            f"norm_gamma must be float32 [head_dim] = [{head_dim}], got"
            f" {norm_gamma.dtype} {norm_gamma.shape}"
        )
    if freqs_cis.rank != 2:
        raise ValueError(f"freqs_cis must be rank 2, got {freqs_cis.rank}")
    rope_dim = int(freqs_cis.shape[1])
    if rope_dim < 2 or rope_dim % 2 or rope_dim > head_dim:
        raise ValueError(
            f"rope_dim ({rope_dim}) must be a positive even number of at most"
            f" head_dim ({head_dim})"
        )
    if (
        kv_collection.kv_scales is None
        or kv_collection.scales_page_stride is None
        or kv_collection.scales_lookup_table is None
    ):
        raise ValueError(
            "mla_kpool_pool_store needs a pooled cache with scales"
        )
    if key_collection.kv_blocks.dtype != k.dtype:
        raise ValueError(
            "the key leaf and k must share a dtype, got"
            f" {key_collection.kv_blocks.dtype} and {k.dtype}"
        )

    ops.inplace_custom(
        "attention.mla.kpool.pool_store.paged",
        device=k.device,
        values=[
            k,
            w_value,
            w_gate,
            ape,
            norm_gamma,
            freqs_cis,
            input_row_offsets,
            ops.constant(norm_eps, DType.float32, device=DeviceRef.CPU()),
            ops.constant(scale_ub, DType.float32, device=DeviceRef.CPU()),
            key_collection.kv_blocks,
            key_collection.page_stride,
            key_collection.cache_lengths,
            key_collection.lookup_table,
            key_collection.max_prompt_length,
            key_collection.max_cache_length,
            key_layer_idx,
            kv_collection.kv_blocks,
            kv_collection.page_stride,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            kv_collection.max_prompt_length,
            kv_collection.max_cache_length,
            kv_collection.kv_scales,
            kv_collection.scales_page_stride,
            kv_collection.scales_lookup_table,
            layer_idx,
        ],
        parameters={
            "head_dim": head_dim,
            "kpool": kpool,
            "rope_dim": rope_dim,
            "quantization_granularity": quantization_granularity,
        },
    )


@_rejects_split_head_dims
def msa_sparse_indexer(
    kv_params: KVCacheParams,
    index_q: TensorValue,
    input_row_offsets: TensorValue,
    prefix_lens: TensorValue,
    index_kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    score_scratch: BufferValue,
    *,
    num_index_heads: int,
    idx_head_dim: int,
    block_size: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    scale: float,
) -> TensorValue:
    """Selects the top-k key *blocks* per token for MiniMax-M3 sparse attention.

    Computes per-block QK scores against the index-K paged cache (BF16,
    scale-free FP8 e4m3, or packed NVFP4 with E4M3 scales) and returns, for
    each (index head, query token), the ids of the ``topk`` highest-scoring
    128-token blocks. The forward
    sparse-attention op consumes these block ids to gather a sparse KV band.
    The op selects the prefill or decode kernel at runtime from the index-K
    cache's ``max_seq_length``, so the same call serves both paths.

    Args:
        kv_params: Key-value cache parameters for the index-K cache.
        index_q: Index queries. Prefill: ``[total_q, num_index_heads,
            idx_head_dim]``; decode: ``[batch, num_index_heads, idx_head_dim]``.
            BF16, or FP8 e4m3 for an NVFP4 index-K cache.
        input_row_offsets: Ragged query offsets ``[batch + 1]`` uint32 (used on
            the prefill path; on decode it is ``[0, 1, ..., batch]``).
        prefix_lens: Per-row cached-key count ``[batch]`` (the index-K
            ``cache_lengths``). uint32.
        index_kv_collection: Paged index-K cache: BF16 or scale-free e4m3
            without scales, or packed NVFP4 with its E4M3 scales. Its
            ``mixed_step_split`` record splits a mixed batch,
            so the decode rows take the decode routes; it splits on NVIDIA,
            and on AMD at one head per device, and only for packed operands.
        layer_idx: Layer index, uint32, on CPU.
        score_scratch: Persistent FP32 scratch buffer for decode scoring, shape
            ``[num_index_heads, max_rows, MAX_NUM_BLOCKS]``. ``max_rows`` must
            cover ``total_q`` for every decode step served: ``max_batch`` for
            single-token decode, and ``max_batch * (num_draft_tokens + 1)`` for
            the multi-token (MTP / speculative) routes, which write at the
            ragged row ``input_row_offsets[b] + t``. It is persistent because
            decode runs inside the graph-capture region, so the kernel cannot
            allocate a correctly sized buffer per step; a scratch too narrow for
            a multi-token route makes that step fall back to the prefill
            indexer, while single-token decode raises.
        num_index_heads: Number of index (query) heads.
        idx_head_dim: Index head dimension.
        block_size: KV block size in tokens (== page size).
        topk: Number of blocks to select per token.
        init_blocks: Always-keep leading blocks.
        local_blocks: Always-keep trailing/local blocks.
        scale: QK scale.

    Returns:
        Block indices, int32, ``-1``-padded. Prefill: ``[num_index_heads,
        total_q, topk]``; decode: ``[num_index_heads, batch, topk]``.
    """
    # An NVFP4 index-K cache (packed uint8 with E4M3 scales) is scored
    # against an fp8 index Q; every other cache against a bf16 one.
    k_dtype = index_kv_collection.kv_blocks.dtype
    nvfp4_k = k_dtype == DType.uint8
    _validate_argument_tensor(
        "index_q",
        index_q,
        dtype=DType.float8_e4m3fn if nvfp4_k else DType.bfloat16,
        rank=3,
        device_type=DeviceKind.GPU,
    )
    _validate_argument_tensor(
        "input_row_offsets",
        input_row_offsets,
        dtype=DType.uint32,
        rank=1,
        device=index_q.device,
    )
    _validate_argument_tensor(
        "prefix_lens",
        prefix_lens,
        dtype=DType.uint32,
        rank=1,
        device=index_q.device,
    )
    if nvfp4_k:
        if index_kv_collection.kv_scales is None:
            raise ValueError("an NVFP4 index-K cache needs its kv_scales")
    elif k_dtype not in (DType.bfloat16, DType.float8_e4m3fn):
        raise ValueError(
            "index_kv_collection.kv_blocks must be bfloat16, "
            f"float8_e4m3fn or NVFP4 uint8, got {k_dtype}"
        )
    _validate_argument_tensor(
        "index_kv_collection.kv_blocks",
        index_kv_collection.kv_blocks,
        rank=6,
        device=index_q.device,
    )
    _validate_argument_tensor(
        "layer_idx", layer_idx, dtype=DType.uint32, device=DeviceRef.CPU()
    )
    _validate_argument_tensor(
        "score_scratch",
        score_scratch,
        dtype=DType.float32,
        rank=3,
        device=index_q.device,
    )
    scratch_heads = score_scratch.shape[0]
    if int(scratch_heads) != num_index_heads:
        raise ValueError(
            "score_scratch must carry one plane per index head: expected "
            f"shape[0] == {num_index_heads}, got {int(scratch_heads)}"
        )
    if topk <= 0:
        raise ValueError(f"topk must be greater than 0, got {topk}")

    num_rows = index_q.shape[0]

    parameters: dict[str, int | str | DType] = {
        "num_index_heads": num_index_heads,
        "idx_head_dim": idx_head_dim,
        "block_size": block_size,
        "topk": topk,
        "init_blocks": init_blocks,
        "local_blocks": local_blocks,
    }

    if index_kv_collection.attention_dispatch_metadata is None:
        raise ValueError(
            "msa_sparse_indexer requires attention_dispatch_metadata on the"
            " index-K cache: it carries the kernel's msa_scalar_args input."
        )

    # The kernel's operand list ends at msa_scalar_args (fed from
    # attention_dispatch_metadata), so append the metadata explicitly rather
    # than using flatten(), which also emits optional fields the kernel does
    # not take (e.g. draft_attention_dispatch_metadata under speculative
    # decoding) and would shift every operand after them.
    values: list[Value[Any]] = [
        index_q,
        input_row_offsets,
        prefix_lens,
        *index_kv_collection.flatten_without_attention_dispatch_metadata(),
        index_kv_collection.attention_dispatch_metadata,
        layer_idx,
        score_scratch,
        _mixed_step_split_value(index_kv_collection.mixed_step_split),
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
    ]

    return ops.inplace_custom(
        "attention.msa.indexer.ragged.paged.nvfp4"
        if nvfp4_k
        else "attention.msa.indexer.ragged.paged",
        device=index_q.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=(num_index_heads, num_rows, topk),
                device=index_q.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def _kv_cache_row_offsets_ragged(
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
) -> TensorValue:
    """Builds cumulative valid-cache row offsets for a ragged prefill batch.

    Args:
        input_row_offsets: Ragged query offsets ``[batch + 1]`` uint32.
        kv_collection: Paged KV cache collection.

    Returns:
        ``uint32[batch + 1]`` cumulative offsets for the valid K/V rows read by
        sparse attention prefill.
    """
    _validate_argument_tensor(
        "input_row_offsets",
        input_row_offsets,
        dtype=DType.uint32,
        rank=1,
        device_type=DeviceKind.GPU,
    )

    return ops.custom(
        "kv_cache.row_offsets.ragged.paged",
        device=input_row_offsets.device,
        values=[
            input_row_offsets,
            kv_collection.cache_lengths,
        ],
        out_types=[
            TensorType(
                dtype=DType.uint32,
                shape=input_row_offsets.shape,
                device=input_row_offsets.device,
            )
        ],
    )[0].tensor


@_rejects_split_head_dims
def msa_sparse_attention_ragged(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    cache_row_offsets: TensorValue,
    total_context_length: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    block_indices: TensorValue,
    *,
    group: int,
    topk: int,
    sparse_block_size: int,
    scale: float,
) -> TensorValue:
    """Computes MiniMax-M3 block-sparse attention over the main paged KV cache.

    Gathers ``topk`` 128-token KV blocks per (kv head, query token) using the
    block ids produced by :func:`msa_sparse_indexer`, then runs SM100
    block-sparse MHA. The main KV cache is BF16, native FP8 e4m3, or NVFP4;
    ``input`` (the query) must match its dtype, or be FP8 e4m3 for NVFP4, and
    the output is always BF16.
    ``head_dim`` is 128. The op selects the prefill or decode kernel at runtime
    from the main KV cache's ``max_seq_length``, so the same call serves both
    paths.

    Args:
        kv_params: Key-value cache parameters for the main KV cache.
        input: Query tensor ``[total_q, n_heads, head_dim]`` (prefill) or
            ``[batch, n_heads, head_dim]`` (decode); dtype matches the KV cache
            (BF16 or FP8 e4m3), or is FP8 e4m3 for NVFP4.
        input_row_offsets: Ragged query offsets ``[batch + 1]`` uint32.
        cache_row_offsets: Ragged valid-cache offsets ``[batch + 1]`` uint32.
        total_context_length: Total padded cache length for the batch, CPU
            scalar ``[1]`` uint32.
        kv_collection: Main paged KV cache: BF16 or FP8 e4m3 without
            scales, or NVFP4 with its E4M3 scales. Its
            ``mixed_step_split`` record splits a mixed batch; it splits on
            NVIDIA, and on AMD at one head per device, and only for packed
            operands.
        layer_idx: Layer index, uint32, on CPU.
        block_indices: Selected block ids. Prefill: ``[n_kv_heads, total_q,
            topk]``; decode: ``[n_kv_heads, batch, topk]``. int32.
        group: Query heads per kv-head (``n_heads // n_kv_heads``).
        topk: Number of gathered KV blocks per token.
        sparse_block_size: KV block size in tokens; the model's
            ``sparse_attention_config.sparse_block_size``. Must equal the
            KV cache page size and the kernel's ``BN``.
        scale: QK scale.

    Returns:
        Output tensor ``[total_q, n_heads, head_dim]`` (prefill) or
        ``[batch, n_heads, head_dim]`` (decode), BF16.
    """
    values = _msa_sparse_attention_ragged_values(
        input=input,
        input_row_offsets=input_row_offsets,
        cache_row_offsets=cache_row_offsets,
        total_context_length=total_context_length,
        kv_collection=kv_collection,
        layer_idx=layer_idx,
        block_indices=block_indices,
        topk=topk,
        scale=scale,
    )

    return ops.inplace_custom(
        "attention.msa.ragged.paged.nvfp4"
        if kv_params.is_nvfp4_kv_cache
        else "attention.msa.ragged.paged",
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=input.shape,
                device=input.device,
            )
        ],
        parameters={
            "group": group,
            "topk": topk,
            "sparse_block_size": sparse_block_size,
        },
    )[0].tensor


@_rejects_split_head_dims
def msa_sparse_attention_ragged_mxfp8(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    cache_row_offsets: TensorValue,
    total_context_length: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    block_indices: TensorValue,
    *,
    group: int,
    topk: int,
    sparse_block_size: int,
    scale: float,
) -> tuple[TensorValue, TensorValue]:
    """Computes MiniMax-M3 block-sparse attention, emitting MXFP8 + scales.

    AMD (gfx950) variant of :func:`msa_sparse_attention_ragged` whose output
    is the o_proj-ready MXFP8 activation instead of BF16: quantized data
    ``[num_rows, n_heads, head_dim]`` in ``float8_e4m3fn`` plus E8M0 block
    scales ``[num_rows, n_heads * head_dim // 32]`` -- the same pair
    :func:`quantize_dynamic_block_scaled` produces from the BF16 output, so
    it feeds :func:`dynamic_block_scaled_matmul_amd` directly and the
    separate quantize dispatch is skipped. Bit-identical to that unfused
    pair; on split-K decode shapes the quantize fuses into the reduce and
    saves a dispatch. An NVFP4 main cache runs
    ``attention.msa.ragged.paged.nvfp4.mxfp8``.

    Args:
        kv_params: Key-value cache parameters for the main KV cache.
        input: Query tensor ``[total_q, n_heads, head_dim]`` (prefill) or
            ``[batch, n_heads, head_dim]`` (decode); dtype matches the KV
            cache (BF16 or FP8 e4m3), or is FP8 e4m3 for NVFP4.
        input_row_offsets: Ragged query offsets ``[batch + 1]`` uint32.
        cache_row_offsets: Ragged valid-cache offsets ``[batch + 1]`` uint32.
        total_context_length: Total padded cache length for the batch, CPU
            scalar ``[1]`` uint32.
        kv_collection: Main paged KV cache: BF16 or FP8 e4m3 without
            scales, or NVFP4 with its E4M3 scales.
        layer_idx: Layer index, uint32, on CPU.
        block_indices: Selected block ids. Prefill: ``[n_kv_heads, total_q,
            topk]``; decode: ``[n_kv_heads, batch, topk]``. int32.
        group: Query heads per kv-head (``n_heads // n_kv_heads``).
        topk: Number of gathered KV blocks per token.
        sparse_block_size: KV block size in tokens; the model's
            ``sparse_attention_config.sparse_block_size``. Must equal the
            KV cache page size and the kernel's ``BN``.
        scale: QK scale.

    Returns:
        The quantized attention output ``[total_q, n_heads, head_dim]``
        ``float8_e4m3fn`` and its E8M0 block scales ``[total_q,
        n_heads * head_dim // 32]``.
    """
    values = _msa_sparse_attention_ragged_values(
        input=input,
        input_row_offsets=input_row_offsets,
        cache_row_offsets=cache_row_offsets,
        total_context_length=total_context_length,
        kv_collection=kv_collection,
        layer_idx=layer_idx,
        block_indices=block_indices,
        topk=topk,
        scale=scale,
    )

    # One E8M0 scale per block of the flattened [n_heads * head_dim] row,
    # matching `quantize_dynamic_block_scaled`'s rank-2 AMD layout.
    row_width = input.shape[1] * input.shape[2]
    if int(row_width) % _MX_SF_VECTOR_SIZE != 0:
        raise ValueError(
            "n_heads * head_dim must be a multiple of"
            f" {_MX_SF_VECTOR_SIZE}, got {row_width}"
        )

    results = ops.inplace_custom(
        "attention.msa.ragged.paged.nvfp4.mxfp8"
        if kv_params.is_nvfp4_kv_cache
        else "attention.msa.ragged.paged.mxfp8",
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=input.shape,
                device=input.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[input.shape[0], row_width // _MX_SF_VECTOR_SIZE],
                device=input.device,
            ),
        ],
        parameters={
            "group": group,
            "topk": topk,
            "sparse_block_size": sparse_block_size,
        },
    )
    return results[0].tensor, results[1].tensor


@_rejects_split_head_dims
def msa_sparse_attention_ragged_mxfp6(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    cache_row_offsets: TensorValue,
    total_context_length: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    block_indices: TensorValue,
    *,
    group: int,
    topk: int,
    scale: float,
    fp6_format: str = "e2m3",
) -> tuple[TensorValue, TensorValue]:
    """Computes MiniMax-M3 block-sparse attention, emitting packed MXFP6 + scales.

    AMD (gfx950) variant of :func:`msa_sparse_attention_ragged` whose output
    is the o_proj-ready MXFP8 activation instead of BF16: quantized data
    ``[num_rows, n_heads, head_dim]`` in ``float8_e4m3fn`` plus E8M0 block
    scales ``[num_rows, n_heads * head_dim // 32]`` -- the same pair
    :func:`quantize_dynamic_block_scaled` produces from the BF16 output, so
    it feeds :func:`dynamic_block_scaled_matmul_amd` directly and the
    separate quantize dispatch is skipped. Bit-identical to that unfused
    pair; on split-K decode shapes the quantize fuses into the reduce and
    saves a dispatch.

    Args:
        kv_params: Key-value cache parameters for the main KV cache.
        input: Query tensor ``[total_q, n_heads, head_dim]`` (prefill) or
            ``[batch, n_heads, head_dim]`` (decode); dtype matches the KV
            cache (BF16 or FP8 e4m3).
        input_row_offsets: Ragged query offsets ``[batch + 1]`` uint32.
        cache_row_offsets: Ragged valid-cache offsets ``[batch + 1]`` uint32.
        total_context_length: Total padded cache length for the batch, CPU
            scalar ``[1]`` uint32.
        kv_collection: Main paged KV cache (BF16 or FP8 e4m3, no scales).
        layer_idx: Layer index, uint32, on CPU.
        block_indices: Selected block ids. Prefill: ``[n_kv_heads, total_q,
            topk]``; decode: ``[n_kv_heads, batch, topk]``. int32.
        group: Query heads per kv-head (``n_heads // n_kv_heads``).
        topk: Number of gathered KV blocks per token.
        scale: QK scale.
        fp6_format: The FP6 element encoding, ``"e2m3"`` or ``"e3m2"``.

    Returns:
        The quantized attention output ``[total_q, n_heads, head_dim]``
        ``float8_e4m3fn`` and its E8M0 block scales ``[total_q,
        n_heads * head_dim // 32]``.
    """
    values = _msa_sparse_attention_ragged_values(
        input=input,
        input_row_offsets=input_row_offsets,
        cache_row_offsets=cache_row_offsets,
        total_context_length=total_context_length,
        kv_collection=kv_collection,
        layer_idx=layer_idx,
        block_indices=block_indices,
        topk=topk,
        scale=scale,
    )

    row_width = input.shape[1] * input.shape[2]
    if int(row_width) % _MX_SF_VECTOR_SIZE != 0:
        raise ValueError(
            "n_heads * head_dim must be a multiple of"
            f" {_MX_SF_VECTOR_SIZE}, got {row_width}"
        )

    results = ops.inplace_custom(
        "attention.msa.ragged.paged.mxfp6",
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=DType.uint8,
                shape=[input.shape[0], input.shape[1], input.shape[2] * 3 // 4],
                device=input.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[input.shape[0], row_width // _MX_SF_VECTOR_SIZE],
                device=input.device,
            ),
        ],
        parameters={
            "group": group,
            "topk": topk,
            "FP6_FORMAT": _FP6_FORMAT_CODE[fp6_format],
        },
    )
    return results[0].tensor, results[1].tensor


@_rejects_split_head_dims
def _msa_sparse_attention_ragged_values(
    *,
    input: TensorValue,
    input_row_offsets: TensorValue,
    cache_row_offsets: TensorValue,
    total_context_length: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    block_indices: TensorValue,
    topk: int,
    scale: float,
) -> list[Value[Any]]:
    """Validates and builds the shared operand list for the MSA attention ops.

    ``attention.msa.ragged.paged`` and its ``.mxfp8`` variant take the
    identical input operands in the identical order; only their outputs
    differ. Keeping the list in one place keeps them from drifting.
    """
    # The KV cache dtype selects the kernel's compute dtype. `input` (the query)
    # must match `kv_collection.kv_blocks`: BF16, or native FP8 e4m3 for an FP8
    # KV cache. The kernel infers `kv_type` from these operands.
    if input.dtype not in (DType.bfloat16, DType.float8_e4m3fn):
        raise ValueError(
            f"input must be bfloat16 or float8_e4m3fn, got {input.dtype}"
        )
    _validate_argument_tensor(
        "input",
        input,
        rank=3,
        device_type=DeviceKind.GPU,
    )
    _validate_argument_tensor(
        "input_row_offsets",
        input_row_offsets,
        dtype=DType.uint32,
        rank=1,
        device=input.device,
    )
    _validate_argument_tensor(
        "cache_row_offsets",
        cache_row_offsets,
        dtype=DType.uint32,
        rank=1,
        device=input.device,
    )
    _validate_argument_tensor(
        "total_context_length",
        total_context_length,
        dtype=DType.uint32,
        rank=1,
        device=DeviceRef.CPU(),
    )
    if kv_collection.kv_blocks.dtype == DType.uint8:
        # Packed NVFP4 K/V, dequantized to fp8 against an fp8 Q.
        if input.dtype != DType.float8_e4m3fn:
            raise ValueError(
                "an NVFP4 KV cache needs a float8_e4m3fn input, got"
                f" {input.dtype}"
            )
        if kv_collection.kv_scales is None:
            raise ValueError("an NVFP4 KV cache needs its kv_scales")
    elif kv_collection.kv_blocks.dtype != input.dtype:
        raise ValueError(
            "kv_collection.kv_blocks must have the same dtype as input"
            f" ({input.dtype}), got {kv_collection.kv_blocks.dtype}"
        )
    _validate_argument_tensor(
        "kv_collection.kv_blocks",
        kv_collection.kv_blocks,
        rank=6,
        device=input.device,
    )
    _validate_argument_tensor(
        "block_indices",
        block_indices,
        dtype=DType.int32,
        rank=3,
        device=input.device,
    )
    _validate_argument_tensor(
        "layer_idx", layer_idx, dtype=DType.uint32, device=DeviceRef.CPU()
    )
    if topk <= 0:
        raise ValueError(f"topk must be greater than 0, got {topk}")

    if kv_collection.attention_dispatch_metadata is None:
        raise ValueError(
            "msa_sparse_attention_ragged requires"
            " attention_dispatch_metadata on the KV cache: it carries the"
            " kernel's msa_scalar_args input."
        )

    # The kernel's operand list ends at msa_scalar_args (fed from
    # attention_dispatch_metadata), so append the metadata explicitly rather
    # than using flatten(), which also emits optional fields the kernel does
    # not take (e.g. draft_attention_dispatch_metadata under speculative
    # decoding) and would shift every operand after them.
    values: list[Value[Any]] = [
        input,
        input_row_offsets,
        cache_row_offsets,
        total_context_length,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        kv_collection.attention_dispatch_metadata,
        layer_idx,
        block_indices,
        _mixed_step_split_value(kv_collection.mixed_step_split),
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    return values


def flash_attention_gpu(
    q: TensorValue,
    k: TensorValue,
    v: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    local_window_size: int = -1,
    valid_length: TensorValue | None = None,
) -> TensorValue:
    """Computes flash attention over dense batches of attention heads.

    The op runs the attention kernel for the device of ``q``, which can be
    the CPU.

    Args:
        q: The query tensor, of shape ``[batch, seq_len, num_heads,
            head_dim]``.
        k: The key tensor, of shape ``[batch, seq_len, num_heads,
            head_dim]``, in the dtype of ``q``.
        v: The value tensor, of shape ``[batch, seq_len, num_heads,
            head_dim]``, in the dtype of ``q``.
        mask_variant: The mask variant to use for attention.
        scale: The scaling factor for attention scores.
        local_window_size: The local window size for sliding window
            attention. Defaults to ``-1``.
        valid_length: The optional tensor of shape ``[batch]`` with dtype
            uint32. When provided, the op runs the padded kernel variant,
            which respects the valid sequence length of each batch element
            and runs only on a GPU.

    Returns:
        The output tensor, with the shape and dtype of ``q``.

    Raises:
        ValueError: If ``q``, ``k``, and ``v`` differ in dtype or head
            dimension or are not rank 4, or ``valid_length`` is not a rank-1
            uint32 tensor with one entry per batch element.

    The following example applies causal attention to a batch of
    queries on a GPU:

    .. Skipped without an NVIDIA or AMD GPU: the example builds its graph
       for a GPU, and Apple GPUs are untested. The ``start``/``end``
       pair also covers the invisible check, which reads this block's
       results.
    .. skip: start if(__import__("max.driver").driver.accelerator_count() == 0 or __import__("sys").platform == "darwin", reason="requires an NVIDIA or AMD GPU")

    .. code-block:: python

        import numpy as np
        from max.driver import Accelerator, Buffer
        from max.dtype import DType
        from max.engine import InferenceSession
        from max.graph import DeviceRef, Graph, TensorType
        from max.nn.attention_mask import MHAMaskVariant
        from max.nn._graph_ops import flash_attention_gpu

        batch, seq_len, num_heads, head_dim = 2, 8, 4, 128
        shape = [batch, seq_len, num_heads, head_dim]
        qkv_type = TensorType(DType.float32, shape, device=DeviceRef.GPU())

        with Graph(
            "flash_attention_gpu_example",
            input_types=(qkv_type, qkv_type, qkv_type),
        ) as graph:
            # NumPy has no bfloat16, so cast at the graph boundary.
            q, k, v = (
                value.tensor.cast(DType.bfloat16) for value in graph.inputs
            )
            output = flash_attention_gpu(
                q,
                k,
                v,
                mask_variant=MHAMaskVariant.CAUSAL_MASK,
                scale=head_dim**-0.5,
            )
            graph.output(output.cast(DType.float32))

        rng = np.random.default_rng(0)
        q_np, k_np, v_np = (
            rng.standard_normal(shape, dtype=np.float32) for _ in range(3)
        )
        gpu = Accelerator()
        model = InferenceSession(devices=[gpu]).load(graph)
        inputs = [Buffer.from_numpy(x).to(gpu) for x in (q_np, k_np, v_np)]
        result = model.execute(*inputs)[0].to_numpy()
        # result.shape is (2, 8, 4, 128): one attention output per query.

    .. invisible-code-block: python

        from max.driver import (
            bfloat16_as_uint16_to_float32,
            float32_to_bfloat16_as_uint16,
        )

        def round_to_bf16(x):
            return bfloat16_as_uint16_to_float32(
                float32_to_bfloat16_as_uint16(x.astype(np.float32))
            )

        assert output.dtype == DType.bfloat16
        assert result.shape == (batch, seq_len, num_heads, head_dim)
        assert result.dtype == np.float32

        # softmax(Q K^T * scale) V for each batch and head, causal mask.
        qr, kr, vr = (
            round_to_bf16(x).astype(np.float64) for x in (q_np, k_np, v_np)
        )
        scores = np.einsum("bqhd,bkhd->bhqk", qr, kr) * head_dim**-0.5
        future = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        expected = np.einsum("bhqk,bkhd->bqhd", probs, vr)
        np.testing.assert_allclose(result, expected, rtol=2e-2, atol=2e-2)

    .. skip: end
    """
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            "q, k, v must have matching dtypes. Got "
            f"q.dtype={q.dtype}, k.dtype={k.dtype}, v.dtype={v.dtype}"
        )

    expected_rank = 4
    for name, tensor in [("q", q), ("k", k), ("v", v)]:
        if tensor.rank != expected_rank:
            raise ValueError(
                f"{name} must be rank {expected_rank}, got {tensor.rank}"
            )

    # Validate head dimension matches across all inputs
    head_dim = q.shape[-1]
    if k.shape[-1] != head_dim or v.shape[-1] != head_dim:
        raise ValueError(
            "All inputs must have same head_dim. Got "
            f"q: {head_dim}, k: {k.shape[-1]}, v: {v.shape[-1]}"
        )

    # Validate valid_length if provided
    if valid_length is not None:
        if valid_length.dtype != DType.uint32:
            raise ValueError(
                f"valid_length must have dtype uint32, got {valid_length.dtype}"
            )

        if valid_length.rank != 1:
            raise ValueError(
                f"valid_length must be rank 1, got {valid_length.rank}"
            )

        if valid_length.shape[0] != q.shape[0]:
            raise ValueError(
                f"valid_length batch size ({valid_length.shape[0]}) must match "
                f"q batch size ({q.shape[0]})"
            )

    parameters = _mha_parameters(
        mask_variant, local_window_size=local_window_size
    )

    op_name = "attention.mha.no_cache"
    values = [q, k, v]
    if valid_length is not None:
        op_name = "attention.mha.padded.no_cache"
        values.append(valid_length)
    values.append(
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU())
    )

    return ops.custom(
        op_name,
        values=values,
        out_types=[TensorType(dtype=q.dtype, shape=q.shape, device=q.device)],
        parameters=parameters,
        device=q.device,
    )[0].tensor


def masked_flash_attention_gpu(
    q: TensorValue,
    k: TensorValue,
    v: TensorValue,
    mask: TensorValue | None,
    scale: float,
    *,
    causal: bool = False,
) -> TensorValue:
    """Computes flash attention using a materialized additive mask.

    Args:
        q: Query tensor of shape [batch, q_seq_len, num_heads, head_dim]
        k: Key tensor of shape [batch, kv_seq_len, kv_heads, head_dim]. The
            kernel groups kv_heads over q heads, so the caller repeats no
            keys or values.
        v: Value tensor of shape [batch, kv_seq_len, kv_heads, head_dim].
        mask: Additive mask tensor. Rank 3 of shape
            [batch, q_seq_len, kv_seq_len] broadcasts across attention
            heads. Rank 4 of shape [batch, num_heads, q_seq_len,
            kv_seq_len] applies a per-head bias. ``None`` masks nothing;
            with ``causal=True`` it is the lower-triangular causal mask
            instead.
        scale: Scaling factor for attention scores.
        causal: Derive the causal mask arithmetically in the kernel instead
            of reading one. Ignored when ``mask`` is given.

    Returns:
        Output tensor of shape [batch, q_seq_len, num_heads, head_dim]
    """
    _validate_dense_attention(q, k, v, mask)
    return _dense_attention(q, k, v, scale, mask, causal=causal)


def flash_attention(
    q: TensorValue,
    k: TensorValue,
    v: TensorValue,
    scale: float,
    mask: TensorValue | None = None,
) -> TensorValue:
    """Computes flash attention over dense tensors on the device of ``q``.

    Runs the attention kernel for the device of ``q``. The mask, when given,
    is cast to the dtype of ``q``. On GPU, a head dim other than 64 or 128
    runs as separate matmul and softmax ops, unless the heads are grouped.

    Args:
        q: The query tensor, ``[batch, q_seq_len, num_heads, head_dim]``.
        k: The key tensor, ``[batch, kv_seq_len, num_kv_heads, head_dim]``,
            in the dtype of ``q``. ``num_kv_heads`` is ``num_heads`` or, for
            grouped heads, a smaller head count.
        v: The value tensor, ``[batch, kv_seq_len, num_kv_heads,
            head_dim]``, in the dtype of ``q``.
        scale: The scaling factor for attention scores.
        mask: The optional additive mask tensor. Rank 3 of shape
            ``[batch, q_seq_len, kv_seq_len]`` broadcasts across attention
            heads. Rank 4 of shape ``[batch, num_heads, q_seq_len,
            kv_seq_len]`` applies a per-head bias.

    Returns:
        The output tensor, with the shape and dtype of ``q``.

    Raises:
        ValueError: If ``q``, ``k``, and ``v`` differ in dtype, batch size,
            or head dimension, or are not rank 4. This includes when a
            tensor is on another device than ``q``, or ``mask`` is not rank 3
            or 4 or its batch, head, or sequence extents differ from the
            inputs'.
    """
    if mask is not None:
        mask = TensorValue(mask).cast(q.dtype)
    if q.device.is_cpu():
        _validate_dense_attention(q, k, v, mask)
        return _dense_attention(q, k, v, scale, mask)
    # TODO(GEX-4477): The GPU kernel's flash path covers few head dims, and
    # its naive fallback is slower than separate ops (0.6-0.8x at head dim 32
    # on B200). Drop this once the kernel covers small head dims.
    head_dim = q.shape[-1]
    flash_head_dim = isinstance(head_dim, StaticDim) and int(head_dim) in (
        64,
        128,
    )
    if not flash_head_dim and q.shape[2] == k.shape[2]:
        return _unfused_attention(q, k, v, scale, mask)
    _validate_dense_attention(q, k, v, mask)
    return _dense_attention(q, k, v, scale, mask)


def _unfused_attention(
    q: TensorValue,
    k: TensorValue,
    v: TensorValue,
    scale: float,
    mask: TensorValue | None,
) -> TensorValue:
    _validate_dense_attention(q, k, v, mask)
    q, k, v = (ops.permute(x, [0, 2, 1, 3]) for x in (q, k, v))
    scores = (q @ k.transpose(-1, -2)) * scale
    if mask is not None:
        scores += mask if mask.rank == 4 else ops.unsqueeze(mask, 1)
    return ops.permute(ops.softmax(scores) @ v, [0, 2, 1, 3])


def _validate_dense_attention(
    q: TensorValue, k: TensorValue, v: TensorValue, mask: TensorValue | None
) -> None:
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            "q, k, v must have matching dtypes. Got "
            f"q.dtype={q.dtype}, k.dtype={k.dtype}, v.dtype={v.dtype}"
        )

    expected_rank = 4
    for name, tensor in [("q", q), ("k", k), ("v", v)]:
        if tensor.rank != expected_rank:
            raise ValueError(
                f"{name} must be rank {expected_rank}, got {tensor.rank}"
            )

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError(
            "q, k, v batch sizes must match. Got "
            f"q: {q.shape[0]}, k: {k.shape[0]}, v: {v.shape[0]}"
        )

    head_dim = q.shape[-1]
    if k.shape[-1] != head_dim or v.shape[-1] != head_dim:
        raise ValueError(
            "All inputs must have same head_dim. Got "
            f"q: {head_dim}, k: {k.shape[-1]}, v: {v.shape[-1]}"
        )

    _validate_argument_tensor("k", k, device=q.device)
    _validate_argument_tensor("v", v, device=q.device)
    if mask is None:
        return

    if mask.rank not in (3, 4):
        raise ValueError(
            "mask must be rank 3 (broadcast across heads) or rank 4 "
            f"(per-head), got {mask.rank}"
        )

    if mask.shape[0] != q.shape[0]:
        raise ValueError(
            f"mask batch size ({mask.shape[0]}) must match q batch size"
            f" ({q.shape[0]})"
        )

    # Rank-4 masks are per-head: validate num_heads dim matches q.
    if mask.rank == 4:
        num_heads = q.shape[2]  # q is BSHD
        if mask.shape[1] != num_heads:
            raise ValueError(
                f"mask num_heads ({mask.shape[1]}) must match q num_heads "
                f"({num_heads})"
            )

    q_seq_idx = 2 if mask.rank == 4 else 1
    kv_seq_idx = 3 if mask.rank == 4 else 2

    if mask.shape[q_seq_idx] != q.shape[1]:
        raise ValueError(
            f"mask query length ({mask.shape[q_seq_idx]}) must match q "
            f"sequence length ({q.shape[1]})"
        )

    if mask.shape[kv_seq_idx] != k.shape[1]:
        raise ValueError(
            f"mask key length ({mask.shape[kv_seq_idx]}) must match k "
            f"sequence length ({k.shape[1]})"
        )

    _validate_argument_tensor("mask", mask, device=q.device)


def _dense_attention(
    q: TensorValue,
    k: TensorValue,
    v: TensorValue,
    scale: float,
    mask: TensorValue | None,
    *,
    causal: bool = False,
) -> TensorValue:
    values = [
        q,
        k,
        v,
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    parameters: dict[str, int | str | DType] = {"mask_str": "null"}
    if mask is not None:
        # The additive mask's operand trails the op's own.
        values.append(mask)
        parameters = {"mask_str": "additive"}
    elif causal:
        # The kernel derives the lower triangle; no mask is read.
        parameters = {"mask_str": "causal"}
    return ops.custom(
        "attention.mha.no_cache",
        device=q.device,
        values=values,
        out_types=[TensorType(dtype=q.dtype, shape=q.shape, device=q.device)],
        parameters=parameters,
    )[0].tensor


def flash_attention_ragged(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    local_window_size: int = -1,
    sink_weights: TensorValue | None = None,
    rel_logits: TensorValue | None = None,
    output_dtype: DType | None = None,
    token_sink: TensorValue | None = None,
) -> TensorValue:
    """Computes flash self-attention over ragged inputs and a paged KV cache.

    The kernel materializes the attention mask, which ``mask_variant``
    selects. ``input`` and ``input_row_offsets`` together form the ragged
    tensor: ``input_row_offsets`` indicates where each sequence starts and
    ends in ``input``.

    This is self-attention over the cache: each sequence's queries attend
    to the keys and values the cache holds for that sequence, its cached
    tokens followed by its new tokens, so a sequence's key length is its
    cache length plus its query length.

    When ``rel_logits`` is set, the kernel gathers an additive
    relative-position bias by ``rel_dist = q_pos - k_pos`` from a
    ``(total_q_tokens, heads, extent)`` table and adds it on every visible
    position. This path supports only the ``mask_variant`` values
    ``CAUSAL_MASK`` (with ``local_window_size == -1``) and
    ``SLIDING_WINDOW_CAUSAL_MASK`` (with a positive ``local_window_size``);
    ``sink_weights`` and ``rel_logits`` are mutually exclusive.
    ``token_sink`` adds a per-token, per-head sink logit to the
    ``rel_logits`` path.

    For a cache whose key and value head dims differ, ``input`` is
    ``head_dim`` wide and the output is ``v_head_dim`` wide.

    On NVIDIA GPUs, the op splits a mixed batch at the KV collection's
    mixed-step split record and runs its decode rows and prefill rows on
    separate routes into one output, with ``rel_logits`` and ``token_sink``
    too.

    A scaled quantized cache takes ``attention.mha.ragged.paged.scaled``,
    which reads the per-block scales after the cache's own operands and
    dequantizes K and V on read. Its queries stay in the activation dtype
    instead of the cache dtype. Only a target that registers that op runs it,
    and it takes no sink weights, relative logits, or split head dims.

    Args:
        kv_params: The KV cache parameters.
        input: The queries, ``[total_seq_len, num_heads, head_dim]``, in the
            cache's dtype, or in the activation dtype over a scaled quantized
            cache.
        input_row_offsets: The uint32 ragged offsets, ``[batch_size + 1]``.
        kv_collection: The paged KV cache. Its
            ``attention_dispatch_metadata`` must be set.
        layer_idx: The uint32 layer index.
        mask_variant: The type of attention mask to use. With
            ``rel_logits``, only ``CAUSAL_MASK`` and
            ``SLIDING_WINDOW_CAUSAL_MASK`` are supported.
        scale: The value that scales the attention scores.
        local_window_size: The size of the local attention window. Defaults
            to ``-1``, for no local window.
        sink_weights: The optional learnable sink weight of each attention
            head, ``[num_heads]``.
        rel_logits: The optional relative-position bias table,
            ``[total_seq_len, num_heads, extent]``, in the dtype of
            ``input``; row ``r`` matches ``input``'s own ragged-flat row
            convention.
        output_dtype: The dtype of the attention output. Defaults to
            ``input.dtype``.
        token_sink: The optional attention sink logits,
            ``[total_seq_len, num_heads]``, in ``input``'s ragged-flat row
            convention and dtype. Requires ``rel_logits`` and either the
            NVIDIA FlashAttention 4 (FA4) route at a head width other than
            256 or 512, or the FlashAttention 2 (FA2) route. AMD and SM90
            routes are unsupported. Each logit is an extra softmax key,
            scaled by neither ``scale`` nor ``rel_logits``, with a zero
            value, so the
            output is ``softmax([scores, sink]) @ [V, 0]``.

    Returns:
        The attention output, ``[total_seq_len, num_heads, out_dim]``, where
        ``out_dim`` is ``head_dim``, or ``v_head_dim`` for a cache whose key
        and value head dims differ.

    Raises:
        ValueError: If an argument's rank, dtype, or shape is unsupported.
            This includes when ``input`` is not rank 3 or not the cache's
            dtype, ``layer_idx`` or ``input_row_offsets`` is not uint32,
            ``kv_params`` and ``kv_collection`` disagree on split head dims,
            ``kv_collection`` has no attention dispatch metadata,
            ``sink_weights`` and ``rel_logits`` are both given, ``token_sink``
            comes without ``rel_logits`` or on a CPU, or ``rel_logits`` comes
            with an unsupported mask, window, or split cache.
            A scaled quantized cache takes ``input`` in any dtype, and raises
            when it has split head dims or no scale operands, or comes with
            ``sink_weights`` or ``rel_logits``.
    """
    input_rank_expected = 3
    if input.rank != input_rank_expected:
        raise ValueError(
            f"expected input of rank {input_rank_expected} but got {input.rank}"
        )

    scaled = kv_params.quantized_kv_cache
    if scaled:
        if sink_weights is not None or rel_logits is not None:
            raise ValueError(
                "flash_attention_ragged over a scaled quantized KV cache takes"
                " no sink_weights or rel_logits"
            )
        if kv_params.has_split_head_dims:
            raise ValueError(
                "flash_attention_ragged over a scaled quantized KV cache does"
                " not read split key and value head dims"
            )
        _check_scale_operands("flash_attention_ragged", kv_collection)
    elif input.dtype != kv_params.dtype:
        raise ValueError(
            f"expected input to be dtype: {kv_params.dtype}, got {input.dtype}"
        )

    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    split = kv_collection.split_head_dims is not None
    if split != kv_params.has_split_head_dims:
        raise ValueError(
            "kv_params and kv_collection disagree on whether the cache's key"
            " and value head dims differ"
        )
    output_head_dim = input.shape[-1]
    v_head_dim: int | None = None
    if split:
        if rel_logits is not None:
            raise ValueError(
                "rel_logits is not supported for a cache whose key and value"
                " head dims differ"
            )
        if input.shape[-1] != kv_params.head_dim:
            raise ValueError(
                f"expected input head dim {kv_params.head_dim}, got"
                f" {input.shape[-1]}"
            )
        v_head_dim = kv_params.v_head_dim
        assert v_head_dim is not None
        output_head_dim = Dim(v_head_dim)

    if sink_weights is not None and rel_logits is not None:
        raise ValueError(
            "sink_weights and rel_logits are mutually exclusive; pass at most one"
        )

    if token_sink is not None and rel_logits is None:
        raise ValueError("token_sink requires rel_logits")
    if token_sink is not None and input.device.is_cpu():
        raise ValueError(
            "token_sink is read only by the GPU attention kernels; the CPU"
            " kernel would drop it"
        )

    dispatch_metadata = kv_collection.attention_dispatch_metadata
    if dispatch_metadata is None:
        raise ValueError(
            "Expected attention_dispatch_metadata in kv_collection"
        )

    if sink_weights is not None:
        _check_rank(1, sink_weights=sink_weights)
        num_attention_heads = input.shape[1]
        if sink_weights.shape[0] != num_attention_heads:
            raise ValueError(
                f"expected sink_weights to have shape [{num_attention_heads}], "
                f"got {sink_weights.shape}"
            )

    if rel_logits is not None:
        if mask_variant == MHAMaskVariant.CAUSAL_MASK:
            if local_window_size != -1:
                raise ValueError(
                    "rel_logits with MHAMaskVariant.CAUSAL_MASK requires "
                    f"local_window_size == -1, got {local_window_size}"
                )
        elif mask_variant == MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK:
            if local_window_size <= 0:
                raise ValueError(
                    "rel_logits with MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK "
                    "requires a positive local_window_size, got "
                    f"{local_window_size}"
                )
        else:
            raise ValueError(
                "rel_logits requires mask_variant to be CAUSAL_MASK or "
                f"SLIDING_WINDOW_CAUSAL_MASK, got {mask_variant}"
            )
        _check_rank(3, rel_logits=rel_logits)
        _check_same_dtype(input=input, rel_logits=rel_logits)
        if rel_logits.shape[0] != input.shape[0]:
            raise ValueError(
                f"expected rel_logits to hold {input.shape[0]} rows, matching "
                f"input's ragged-flat rows, but got {rel_logits.shape[0]}"
            )
        if rel_logits.shape[1] != input.shape[1]:
            raise ValueError(
                f"expected rel_logits to hold {input.shape[1]} heads, matching "
                f"input's, but got {rel_logits.shape[1]}"
            )
        if token_sink is not None:
            _check_rank(2, token_sink=token_sink)
            _check_same_dtype(input=input, token_sink=token_sink)
            if token_sink.shape != input.shape[:2]:
                raise ValueError(
                    f"expected token_sink of shape {list(input.shape[:2])}, "
                    f"matching input's rows and heads, but got "
                    f"{list(token_sink.shape)}"
                )

        parameters: dict[str, int | str | DType] = {
            "mask_str": "relative_logits",
            "local_window_size": local_window_size,
        }
        op_name = "attention.mha.ragged.paged"
    else:
        parameters = _mha_parameters(
            mask_variant, local_window_size=local_window_size
        )
        op_name = "attention.mha.ragged.paged"
        if sink_weights is not None:
            op_name = "attention.mha.ragged.paged.sink_weights"
        if scaled:
            op_name = "attention.mha.ragged.paged.scaled"
        if v_head_dim is not None:
            parameters["v_head_dim"] = v_head_dim

    values: MutableSequence[Value[Any]] = [
        input,
        input_row_offsets,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        # NOTE: The scale argument to flash attention is constrained to float32.
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    if sink_weights is not None:
        values.append(sink_weights)
    values.append(dispatch_metadata.tensor)
    values.append(_mixed_step_split_value(kv_collection.mixed_step_split))
    if rel_logits is not None:
        # The relative-logits mask's operands trail the op's own.
        values += [rel_logits, kv_collection.cache_lengths, input_row_offsets]
        if token_sink is not None:
            values.append(token_sink)

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=values,
        out_types=[
            TensorType(
                dtype=output_dtype if output_dtype is not None else input.dtype,
                shape=[*input.shape[:-1], output_head_dim],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


def flash_attention_ragged_gpu(
    q: TensorValueLike,
    k: TensorValueLike,
    v: TensorValueLike,
    input_row_offsets: TensorValueLike,
    max_seq_len: TensorValueLike,
    mask_variant: MHAMaskVariant,
    scale: float,
    local_window_size: int = -1,
    segment_ids: TensorValueLike | None = None,
    sink_weights: TensorValueLike | None = None,
) -> TensorValue:
    """Computes flash attention for ragged inputs without a KV cache.

    Runs a GPU-optimized kernel.

    Args:
        q: The query tensor, of shape ``[total_seq_len, num_heads,
            head_dim]`` (ragged).
        k: The key tensor, of shape ``[total_seq_len, num_kv_heads,
            head_dim]`` (ragged), where ``num_kv_heads`` divides
            ``num_heads``.
        v: The value tensor, of shape ``[total_seq_len, num_kv_heads,
            head_dim]`` (ragged).
        input_row_offsets: The buffer of shape ``[batch_size + 1]`` with
            dtype uint32. Indicates where each sequence starts and ends in
            the ragged tensors. The values should be a prefix sum
            (cumulative sum) of sequence lengths.
        max_seq_len: The maximum sequence length across the batch, as a
            rank-1 ``uint32`` tensor on CPU.
        mask_variant: The mask variant to use for attention.
        scale: The scaling factor for attention scores.
        local_window_size: The local window size for sliding window
            attention. With ``SLIDING_WINDOW_BAND_MASK``, a query sees the
            keys of its own sequence less than this many positions away on
            either side. Defaults to ``-1``.
        segment_ids: The optional int32 segment id of each token, of shape
            ``[total_seq_len]``. With it, a segment mask applies, and
            ``mask_variant`` must be ``NULL_MASK`` with no window. A query
            sees a key if and only if either token's id is -1 or the ids are
            equal. Within each sequence the ids must be nondecreasing, with
            -1 the only negative id.
        sink_weights: The optional attention sink logit of each head, of shape
            ``[num_heads]`` and ``q``'s dtype. It acts as one extra key per
            head with no value: ``exp(sink)`` joins every query's softmax
            denominator and adds nothing to the output. It works with every
            mask variant but not with ``segment_ids``.

    Returns:
        The output tensor, with the shape and dtype of ``q``.

    Raises:
        ValueError: If the inputs' dtypes, ranks or shapes disagree, or if
            ``segment_ids`` comes with a mask or a window or doesn't hold
            one id per token.

    The following example applies causal attention to a ragged batch of
    two sequences, of lengths 3 and 5, on a GPU:

    .. Skipped without an NVIDIA or AMD GPU: the kernel has no CPU
       implementation, and Apple GPUs are untested. The ``start``/``end``
       pair also covers the invisible check, which reads this block's
       results.
    .. skip: start if(__import__("max.driver").driver.accelerator_count() == 0 or __import__("sys").platform == "darwin", reason="requires an NVIDIA or AMD GPU")

    .. code-block:: python

        import numpy as np
        from max.driver import Accelerator, Buffer
        from max.dtype import DType
        from max.engine import InferenceSession
        from max.graph import DeviceRef, Graph, TensorType
        from max.nn.attention_mask import MHAMaskVariant
        from max.nn._graph_ops import flash_attention_ragged_gpu

        seq_lens = [3, 5]
        total_seq_len, num_heads, head_dim = sum(seq_lens), 4, 128
        shape = [total_seq_len, num_heads, head_dim]
        qkv_type = TensorType(DType.float32, shape, device=DeviceRef.GPU())

        with Graph(
            "flash_attention_ragged_gpu_example",
            input_types=(
                qkv_type,
                qkv_type,
                qkv_type,
                TensorType(
                    DType.uint32, [len(seq_lens) + 1], device=DeviceRef.GPU()
                ),
                TensorType(DType.uint32, [1], device=DeviceRef.CPU()),
            ),
        ) as graph:
            q, k, v, input_row_offsets, max_seq_len = (
                value.tensor for value in graph.inputs
            )
            # NumPy has no bfloat16, so cast at the graph boundary.
            output = flash_attention_ragged_gpu(
                q.cast(DType.bfloat16),
                k.cast(DType.bfloat16),
                v.cast(DType.bfloat16),
                input_row_offsets,
                max_seq_len,
                mask_variant=MHAMaskVariant.CAUSAL_MASK,
                scale=head_dim**-0.5,
            )
            graph.output(output.cast(DType.float32))

        rng = np.random.default_rng(0)
        q_np, k_np, v_np = (
            rng.standard_normal(shape, dtype=np.float32) for _ in range(3)
        )
        offsets = np.array([0, 3, 8], dtype=np.uint32)
        max_len = np.array([max(seq_lens)], dtype=np.uint32)

        gpu = Accelerator()
        model = InferenceSession(devices=[gpu]).load(graph)
        inputs = [
            Buffer.from_numpy(x).to(gpu) for x in (q_np, k_np, v_np, offsets)
        ]
        # max_seq_len stays on the host.
        inputs.append(Buffer.from_numpy(max_len))
        result = model.execute(*inputs)[0].to_numpy()
        # result.shape is (8, 4, 128): one attention output per token.

    .. invisible-code-block: python

        from max.driver import (
            bfloat16_as_uint16_to_float32,
            float32_to_bfloat16_as_uint16,
        )

        def round_to_bf16(x):
            return bfloat16_as_uint16_to_float32(
                float32_to_bfloat16_as_uint16(x.astype(np.float32))
            )

        assert output.dtype == DType.bfloat16
        assert result.shape == (total_seq_len, num_heads, head_dim)
        assert result.dtype == np.float32

        # Each sequence attends only to its own earlier tokens:
        # softmax(Q K^T * scale) V per sequence and head, causal mask.
        qr, kr, vr = (
            round_to_bf16(x).astype(np.float64) for x in (q_np, k_np, v_np)
        )
        expected = np.empty_like(qr)
        for start, end in zip(offsets[:-1], offsets[1:]):
            n = end - start
            scores = np.einsum(
                "qhd,khd->hqk", qr[start:end], kr[start:end]
            ) * head_dim**-0.5
            future = np.triu(np.ones((n, n), dtype=bool), k=1)
            scores = np.where(future, -np.inf, scores)
            probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            expected[start:end] = np.einsum(
                "hqk,khd->qhd", probs, vr[start:end]
            )
        np.testing.assert_allclose(result, expected, rtol=2e-2, atol=2e-2)

    .. skip: end
    """
    q = TensorValue(q)
    k = TensorValue(k)
    v = TensorValue(v)
    input_row_offsets = TensorValue(input_row_offsets)
    max_seq_len = TensorValue(max_seq_len)

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            "q, k, v must have matching dtypes. Got "
            f"q.dtype={q.dtype}, k.dtype={k.dtype}, v.dtype={v.dtype}"
        )

    expected_rank = 3
    for name, tensor in [("q", q), ("k", k), ("v", v)]:
        if tensor.rank != expected_rank:
            raise ValueError(
                f"{name} must be rank {expected_rank}, got {tensor.rank}"
            )

    # Validate head dimension matches across all inputs
    head_dim = q.shape[-1]
    if k.shape[-1] != head_dim or v.shape[-1] != head_dim:
        raise ValueError(
            "All inputs must have same head_dim. Got "
            f"q: {head_dim}, k: {k.shape[-1]}, v: {v.shape[-1]}"
        )

    # Validate total sequence lengths match
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError(
            "q, k, v must have same total sequence length. Got "
            f"q: {q.shape[0]}, k: {k.shape[0]}, v: {v.shape[0]}"
        )

    num_heads, num_kv_heads = q.shape[1], k.shape[1]
    if num_kv_heads != v.shape[1] or (
        isinstance(num_heads, StaticDim)
        and isinstance(num_kv_heads, StaticDim)
        and int(num_heads) % int(num_kv_heads)
    ):
        raise ValueError(
            "k and v must have the same num_heads, which divides q's. Got "
            f"q: {q.shape[1]}, k: {k.shape[1]}, v: {v.shape[1]}"
        )

    # Validate input_row_offsets
    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "input_row_offsets must have dtype uint32, got"
            f" {input_row_offsets.dtype}"
        )

    if input_row_offsets.rank != 1:
        raise ValueError(
            f"input_row_offsets must be rank 1, got {input_row_offsets.rank}"
        )

    _validate_argument_tensor(
        "max_seq_len", max_seq_len, dtype=DType.uint32, device=DeviceRef.CPU()
    )

    values = [
        q,
        k,
        v,
        input_row_offsets,
        max_seq_len,
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    op_name = "attention.mha.ragged.no_cache"
    if sink_weights is not None:
        if segment_ids is not None:
            raise ValueError(
                "sink_weights is not supported together with segment_ids"
            )
        sink_weights = TensorValue(sink_weights)
        _check_rank(1, sink_weights=sink_weights)
        _check_same_dtype(q=q, sink_weights=sink_weights)
        if sink_weights.shape[0] != num_heads:
            raise ValueError(
                f"expected sink_weights to have shape [{num_heads}], "
                f"got {sink_weights.shape}"
            )
        op_name = "attention.mha.ragged.no_cache.sink_weights"
        # The mask's operands, if any, trail the sink.
        values.append(sink_weights)
    parameters: dict[str, int | str | DType]
    if segment_ids is None:
        parameters = _mha_parameters(
            mask_variant, local_window_size=local_window_size
        )
    else:
        if mask_variant != MHAMaskVariant.NULL_MASK or local_window_size != -1:
            raise ValueError(
                "segment_ids replaces the mask: pass NULL_MASK and no window"
            )
        segment_ids = TensorValue(segment_ids)
        if segment_ids.dtype != DType.int32 or segment_ids.rank != 1:
            raise ValueError(
                "segment_ids must be a rank 1 int32 tensor, got rank"
                f" {segment_ids.rank} {segment_ids.dtype}"
            )
        n_ids, n_tokens = segment_ids.shape[0], q.shape[0]
        if (
            isinstance(n_ids, StaticDim)
            and isinstance(n_tokens, StaticDim)
            and n_ids != n_tokens
        ):
            raise ValueError(
                "segment_ids must hold one id per query token, got"
                f" {n_ids} for {n_tokens} tokens"
            )
        segment_ids = segment_ids.rebind(
            [n_tokens], "segment_ids must hold one id per query token"
        )
        parameters = {"mask_str": "segment"}
        # The segment mask's operands trail the op's own.
        values += [segment_ids, input_row_offsets]

    return ops.custom(
        op_name,
        values=values,
        out_types=[
            TensorType(
                dtype=q.dtype,
                shape=q.shape,
                device=q.device,
            )
        ],
        parameters=parameters,
        device=q.device,
    )[0].tensor


@_rejects_split_head_dims
def flare_mla_decode_ragged(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    scalar_args: TensorValue,
    *,
    qk_rope_dim: int = 64,
) -> TensorValue:
    """Computes flash (self) attention provided the paged KV cache.

    Notably, this materializes the attention mask (dependent on MHAMaskVariant)
    within the kernel.
    `input` and `input_row_offsets` are used together to implement the ragged
    tensor.
    `input_row_offsets` indicates where each batch starts and ends in `input`

    Note that this is self attention and the KV sequence length is
    assumed to be equal to the Q sequence length.
    For KV sequence length != Q sequence length, use `cross_attention_ragged`.
    """
    input_rank_expected = 3
    if input.rank != input_rank_expected:
        raise ValueError(
            f"expected input of rank {input_rank_expected} but got {input.rank}"
        )

    # FP8 KVCache: Q can be bf16 (legacy) or fp8 (native FP8).
    # The underlying Mojo kernel handles both cases natively.
    # Output is always bfloat16 when Q is FP8 (native FP8 path).

    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    if kv_collection.kv_blocks.shape[1] != 1:
        raise ValueError(
            "expected kv_collection.kv_blocks.shape[1] to be 1, got"
            f" {kv_collection.kv_blocks.shape[1]}"
        )

    assert kv_params.page_size is not None
    _reject_nvfp4_mla_kv_cache(kv_params, "attention.mla.decode.ragged.paged")
    parameters = _mha_parameters(mask_variant)

    # Output dtype: always bfloat16 for FP8 Q (native FP8 path produces
    # bfloat16 output), same as input dtype otherwise.
    output_dtype = DType.bfloat16 if input.dtype.is_float8() else input.dtype

    input_values: MutableSequence[Value[Any]] = [
        input,
        input_row_offsets,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        # NOTE: The scale argument to flash attention is constrained to float32.
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
    ]

    op_name = "attention.mla.decode.ragged.paged"
    input_values.append(scalar_args)

    return ops.inplace_custom(
        op_name,
        device=input.device,
        values=input_values,
        out_types=[
            TensorType(
                dtype=output_dtype,
                shape=[
                    input.shape[0],
                    input.shape[1],
                    input.shape[2] - qk_rope_dim,
                ],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def flare_mla_decode_ragged_scaled(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    kv_scales: BufferValue,
    q_scales: TensorValue,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    scalar_args: TensorValue,
    qk_rope_dim: int = 64,
    per_token_scale_rope_aware: bool = False,
    quantization_granularity: int = 640,
) -> TensorValue:
    """MLA decode with explicit per-token KV and Q scale tensors.

    Like ``flare_mla_decode_ragged`` but accepts explicit scale tensors so the
    per-token-scale rope-aware kernel receives real (non-identity) scales.

    Args:
        kv_params: KV cache parameters.
        input: Query tensor [total_tokens, num_heads, head_dim].
        input_row_offsets: Ragged row offsets [batch_size + 1].
        kv_collection: Paged KV cache collection.
        kv_scales: Per-token KV scales buffer
            [num_blocks, 1, 1, page_size, 1, 1] float32.
        q_scales: Per-token Q scales tensor [total_tokens] float32.
        layer_idx: Layer index (uint32, on CPU).
        mask_variant: Attention mask variant.
        scale: Softmax scale (typically 1/sqrt(d_qk)).
        scalar_args: Pre-computed dispatch scalar args (GPU buffer) for CUDA
            graph capture.
        qk_rope_dim: Rope head dimension (default 64).
        per_token_scale_rope_aware: Use FP8+BF16 interleaved layout.
        quantization_granularity: Granularity for KV scale quantization.
            Should equal the KV cache head_dim (640 for rope-aware).

    Returns:
        Output tensor [total_tokens, num_heads, output_dim].
    """
    input_rank_expected = 3
    if input.rank != input_rank_expected:
        raise ValueError(
            f"expected input of rank {input_rank_expected} but got {input.rank}"
        )

    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    if kv_collection.kv_blocks.shape[1] != 1:
        raise ValueError(
            "expected kv_collection.kv_blocks.shape[1] to be 1, got"
            f" {kv_collection.kv_blocks.shape[1]}"
        )

    assert kv_params.page_size is not None
    _reject_nvfp4_mla_kv_cache(
        kv_params, "attention.mla.decode.ragged.paged.scaled"
    )
    parameters = _mha_parameters(mask_variant)
    if per_token_scale_rope_aware:
        parameters["per_token_scale_rope_aware"] = 1
    parameters["quantization_granularity"] = quantization_granularity

    output_dtype = DType.bfloat16 if input.dtype.is_float8() else input.dtype

    if per_token_scale_rope_aware:
        output_last_dim = input.shape[2] - qk_rope_dim * 2
    else:
        output_last_dim = input.shape[2] - qk_rope_dim

    # Scales arrive out of band (kv_scales/q_scales), so the collection itself
    # is unquantized and the scale ops index by the values' lookup table.
    assert kv_collection.kv_scales is None
    return ops.inplace_custom(
        "attention.mla.decode.ragged.paged.scaled",
        device=input.device,
        values=[
            input,
            input_row_offsets,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            kv_scales,
            kv_collection.lookup_table,
            q_scales,
            layer_idx,
            ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
            scalar_args,
        ],
        out_types=[
            TensorType(
                dtype=output_dtype,
                shape=[
                    input.shape[0],
                    input.shape[1],
                    output_last_dim,
                ],
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def flare_mla_prefill_ragged(
    kv_params: KVCacheParams,
    input: TensorValue,
    k: TensorValue,
    v: TensorValue,
    input_row_offsets: TensorValue,
    buffer_row_offsets: TensorValue,
    cache_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    qk_rope_dim: int = 64,
    output_dtype: DType | None = None,
) -> TensorValue:
    """Performs MLA prefill.

    Prefill decompresses the KV tensors, since the cache stores latent
    representations.
    We will decompress the KV tensors into a fixed size buffer to avoid
    out-of-memory errors. In case the total cache length is greater than
    the buffer size, we will process the attention calculation in chunks.

    This MLA prefill kernel will return the output tensor for this iteration
    and the softmax info tensor for this iteration. Such tensors will be used
    by the next iteration of the MLA prefill kernel to continue the attention
    calculation.

    Args:
        kv_params: KVCacheParams
        input: Input tensor
        k: Key tensor
        v: Value tensor
        input_row_offsets: Indicates where each batch starts and ends in `input`
        buffer_row_offsets: Indicates where each batch starts and ends in the buffer
        cache_offsets: Indicates where each batch starts and ends in the KV cache
        kv_collection: KV collection
        layer_idx: Layer index tensor
        mask_variant: Mask variant
        scale: Scale
        qk_rope_dim: QK rope dimension
        output_dtype: Dtype for the attention output. Defaults to ``input.dtype``.
            FP8 inputs typically pass ``bfloat16`` since the MFMA pipeline
            accumulates in f32 and stores bf16.

    Returns:
        The output tensor for this iteration
    """
    input_rank_expected = 3
    if input.rank != input_rank_expected:
        raise ValueError(
            f"expected input of rank {input_rank_expected} but got {input.rank}"
        )

    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    assert kv_params.page_size is not None
    _reject_nvfp4_mla_kv_cache(kv_params, "attention.mla.prefill.ragged.paged")
    parameters = _mha_parameters(mask_variant)

    input_values: MutableSequence[Value[Any]] = [
        input,
        k,
        v,
        buffer_row_offsets,
        cache_offsets,
        input_row_offsets,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
    ]

    results = ops.inplace_custom(
        "attention.mla.prefill.ragged.paged",
        device=input.device,
        values=input_values,
        out_types=[
            TensorType(
                dtype=output_dtype if output_dtype is not None else input.dtype,
                shape=[
                    input.shape[0],
                    input.shape[1],
                    input.shape[2] - qk_rope_dim,
                ],
                device=input.device,
            )
        ],
        parameters=parameters,
    )

    return results[0].tensor


@_rejects_split_head_dims
def flare_mla_prefill_plan(
    kv_params: KVCacheParams,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    buffer_size: int,
    max_chunks: int = 16,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Plans the chunks for MLA prefill through a fixed-size buffer.

    MLA prefill streams each sequence's cached and new tokens through a
    buffer of ``buffer_size`` token rows. A sequence's length is its
    cached tokens plus its new tokens, rounded up to the page size. The op
    lays the sequences end to end and cuts the total into chunks of
    ``buffer_size`` rows.

    For each chunk, the plan records where each sequence starts in the
    buffer, where it starts in its cache, and how many buffer rows the chunk
    fills. The batch's padded lengths must fit in
    ``max_chunks * buffer_size`` rows.

    Args:
        kv_params: The KV cache parameters. ``page_size`` must be set.
        input_row_offsets: The uint32 ragged offsets of the new tokens,
            ``[batch_size + 1]``.
        kv_collection: The MLA paged cache whose cache lengths the plan reads.
        layer_idx: The uint32 layer index.
        buffer_size: The number of token rows in the buffer.
        max_chunks: The number of chunks in the plan. Defaults to ``16``.

    Returns:
        A tuple of three tensors, in the order listed, on the device of
        ``input_row_offsets``:

        - The uint32 buffer row offsets, ``[max_chunks, batch_size + 1]``.
          Entry ``[c, b]`` is the buffer row where sequence ``b`` starts in
          chunk ``c``, and column ``batch_size`` is the chunk's end.
        - The uint32 cache offsets, ``[max_chunks, batch_size + 1]``. In the
          first ``batch_size`` columns, entry ``[c, b]`` is the token of
          sequence ``b`` where chunk ``c`` starts.
        - The int32 buffer lengths, ``[max_chunks]``: the rows chunk ``c``
          fills, or ``-1`` for an unused chunk.

    Raises:
        ValueError: If ``layer_idx`` is not uint32.
        ValueError: If ``input_row_offsets`` is not uint32.
        ValueError: If the cache's key and value head dims differ.
    """
    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    assert kv_params.page_size is not None

    buffer_size_tensor = ops.constant(
        buffer_size, DType.uint32, device=DeviceRef.CPU()
    )

    op_name = "attention.mla.prefill.ragged.plan"
    results = ops.inplace_custom(
        op_name,
        device=input_row_offsets.device,
        values=[
            input_row_offsets,
            # The plan reads only lengths, so every cache format shares one
            # registration.
            *kv_collection.flatten_without_attention_dispatch_metadata(
                include_scales=False
            ),
            layer_idx,
            buffer_size_tensor,
        ],
        out_types=[
            TensorType(
                dtype=DType.uint32,
                shape=[max_chunks, input_row_offsets.shape[0]],
                device=input_row_offsets.device,
            ),  # buffer_row_offsets
            TensorType(
                dtype=DType.uint32,
                shape=[max_chunks, input_row_offsets.shape[0]],
                device=input_row_offsets.device,
            ),  # cache_offsets
            TensorType(
                dtype=DType.int32,
                shape=[max_chunks],
                device=input_row_offsets.device,
            ),  # buffer_lengths
        ],
    )

    return results[0].tensor, results[1].tensor, results[2].tensor


def _validate_mla_prefill_decode_graph_inputs(
    q: TensorValue,
    kv: TensorValue,
    input_row_offsets: TensorValue,
    kv_params: KVCacheParams,
    layer_idx: TensorValue,
    *,
    op_name: str,
    tensor_name: str = "q",
    expected_dtype: DType | None = None,
) -> None:
    input_rank_expected = 3
    if q.rank != input_rank_expected:
        raise ValueError(
            f"expected {tensor_name} of rank {input_rank_expected} but got"
            f" {q.rank}"
        )

    if kv.rank != 2:
        raise ValueError(f"expected kv of rank 2 but got {kv.rank}")

    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    assert kv_params.page_size is not None


def _reject_nvfp4_mla_kv_cache(kv_params: KVCacheParams, op_name: str) -> None:
    """Raises if ``op_name`` would read an NVFP4 latent cache it cannot decode."""
    if kv_params.is_nvfp4_kv_cache:
        raise ValueError(
            f"{op_name} does not support an NVFP4 KV cache. Only the sparse"
            " BF16-weight MLA ops (mla_decode_graph and"
            " mla_prefill_decode_graph with sparse_indices) read one."
        )


NVFP4_MLA_PREFILL_CONVERT_RATIO = 150
"""Default most context rows per query token at which sparse MLA prefill over
an NVFP4 cache converts the context to FP8 once instead of expanding each
selected row per query token. Override with
``MODULAR_MLA_NVFP4_PREFILL_CONVERT_RATIO``; 0 turns the conversion off."""

NVFP4_MLA_PREFILL_CONVERT_MAX_ROWS = 524288
"""Default most context rows that conversion converts (576 bytes each). Past
it the NVFP4 kernel runs. Sized so a single request's prefill converts up to a
512k-token context, where converting stays well ahead of the NVFP4 kernel.
Override with ``MODULAR_MLA_NVFP4_PREFILL_CONVERT_MAX_ROWS``."""


def nvfp4_mla_prefill_convert_ratio() -> int:
    """Returns the rows-per-query-token bound of the NVFP4 prefill conversion."""
    return int(
        os.environ.get(
            "MODULAR_MLA_NVFP4_PREFILL_CONVERT_RATIO",
            NVFP4_MLA_PREFILL_CONVERT_RATIO,
        )
    )


def nvfp4_mla_prefill_convert_max_rows() -> int:
    """Returns the most rows the NVFP4 prefill conversion converts."""
    return int(
        os.environ.get(
            "MODULAR_MLA_NVFP4_PREFILL_CONVERT_MAX_ROWS",
            NVFP4_MLA_PREFILL_CONVERT_MAX_ROWS,
        )
    )


_MLA_SPARSE_PREFILL_MAX_B_TOPK = 128
"""Widest top-k tile of the sparse MLA prefill kernel, to which the
conversion pads each query token's remapped index row."""


def nvfp4_mla_prefill_convert_bytes(
    max_query_tokens: int, top_k: int, row_dim: int, page_size: int
) -> int:
    """Returns the most one sparse MLA prefill call allocates.

    That is the per-device peak for converting an NVFP4 cache's context to
    FP8 once.

    The call allocates the FP8 copy of at most ``max_rows`` context rows, and
    of at most ``ratio`` rows per query token; each query token's ``top_k``
    indices rewritten into that copy as ``int32``; and a ``uint32`` per cache
    block mapping it to its page of the copy. A step's query tokens are rows
    of its context, so they too are at most ``max_rows``. Cache rows are
    addressed as ``int32``, which bounds the blocks at ``2**31 / page_size``.

    Args:
        max_query_tokens: Most query tokens in one prefill step.
        top_k: Context rows each query token attends to.
        row_dim: Elements of one latent cache row (latent plus rope).
        page_size: Tokens per KV cache page.

    Returns:
        The bytes, or 0 when the conversion is off.
    """
    ratio = nvfp4_mla_prefill_convert_ratio()
    if ratio <= 0:
        return 0
    max_rows = nvfp4_mla_prefill_convert_max_rows()
    rows = min(max_rows, ratio * max_query_tokens)
    tokens = min(max_rows, max_query_tokens)
    tile = _MLA_SPARSE_PREFILL_MAX_B_TOPK
    index_row = (top_k + tile - 1) // tile * tile
    return (
        rows * row_dim * DType.float8_e4m3fn.size_in_bytes
        + tokens * index_row * DType.int32.size_in_bytes
        + (2**31 // page_size) * DType.uint32.size_in_bytes
    )


def _nvfp4_mla_op_suffix(
    kv_params: KVCacheParams,
    op_name: str,
    *,
    sparse: bool,
    quant_config: QuantConfig | None,
    physical_indices: bool | None,
    sparse_indices_stride: int | None,
) -> str:
    """Returns the suffix of the op that reads ``kv_params``'s latent cache.

    An NVFP4 cache passes its scale operands, which only the ``.nvfp4``
    registrations of the sparse BF16-weight ops take. It pages its scales
    apart from its values, so those ops read each selected token's scale-pool
    row from the second half of its index row.

    Raises:
        ValueError: If the cache is NVFP4 and the op cannot read it, or its
            ``sparse_indices`` are not the indexer's value rows followed by
            scale rows.
    """
    if not kv_params.is_nvfp4_kv_cache:
        return ""
    if not sparse or quant_config is not None:
        _reject_nvfp4_mla_kv_cache(
            kv_params,
            f"{op_name} {'with FP8 weights' if sparse else 'without sparse_indices'}",
        )
    if (
        physical_indices is not True
        or sparse_indices_stride is None
        or sparse_indices_stride % 2
    ):
        raise ValueError(
            f"{op_name} over an NVFP4 KV cache takes the indexer's physical"
            " rows followed by its scale rows: physical_indices=True and an"
            " even sparse_indices_stride, twice the top-k. Got"
            f" physical_indices={physical_indices},"
            f" sparse_indices_stride={sparse_indices_stride}."
        )
    return ".nvfp4"


def _build_mla_prefill_decode_out_type(
    q: TensorValue,
    v_head_dim: int,
) -> TensorType:
    return TensorType(
        dtype=q.dtype,
        shape=[q.shape[0], q.shape[1], v_head_dim],
        device=q.device,
    )


def _fp8_mla_scale_params(
    quant_config: QuantConfig,
    override: int | None,
) -> dict[str, int]:
    """Returns the scale-granularity parameters the FP8 MLA kernel reads.

    When `override` is `None` the kernel uses the on-disk
    `weight_scale.block_size`. When the per-head row count straddles
    that block, callers pass an explicit override (such as 64 vs the
    on-disk 128); both N- and K-direction matmul granularities take the
    same value because the straddling sits along the M-disk axis.
    """
    assert quant_config.input_scale.block_size is not None
    assert quant_config.weight_scale.block_size is not None
    gran = (
        override
        if override is not None
        else quant_config.weight_scale.block_size[0]
    )
    return {
        "m_scale_granularity": quant_config.input_scale.block_size[0],
        "n_scale_granularity": gran,
        "k_scale_granularity": gran,
    }


@_rejects_split_head_dims
def mla_prefill_graph(
    q: TensorValue,
    kv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_norm_gamma: TensorValue,
    buffer_row_offsets: TensorValue,
    cache_offsets: TensorValue,
    buffer_length: TensorValue,
    w_k: TensorValue,
    w_uv: TensorValue,
    kv_params: KVCacheParams,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    epsilon: float,
    v_head_dim: int,
    *,
    w_k_scale: TensorValue | None = None,
    w_uv_scale: TensorValue | None = None,
    quant_config: QuantConfig | None = None,
    scale_granularity_override: int | None = None,
) -> TensorValue:
    """Computes dense MLA prefill attention over a paged latent cache.

    Normalizes the latent columns of ``kv`` with ``kv_norm_gamma``, applies
    RoPE to the rope columns of ``q`` and ``kv``, and writes the ``kv`` rows
    to the cache. Then it reads each request's latent rows from the cache,
    projects them to keys with ``w_k`` and to values with ``w_uv``, and
    runs prefill attention. With ``quant_config``, the op takes FP8 weights
    and their scales.

    Args:
        q: The queries,
            ``[total_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim]``.
        kv: The bfloat16 latent rows from the first projection,
            ``[total_seq_len, kv_lora_rank + qk_rope_head_dim]``.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, qk_rope_head_dim]``.
        kv_norm_gamma: The RMSNorm gamma for the latent columns,
            ``[kv_lora_rank]``.
        buffer_row_offsets: The uint32 buffer row offsets,
            ``[chunks, batch_size + 1]``, as :func:`flare_mla_prefill_plan`
            returns them. The op reads the first chunk.
        cache_offsets: The uint32 cache start position of each request,
            ``[chunks, batch_size + 1]``, as :func:`flare_mla_prefill_plan`
            returns them. The op reads the first chunk.
        buffer_length: The int32 latent rows of each chunk, ``[chunks]``, as
            :func:`flare_mla_prefill_plan` returns them. The op reads the
            first entry.
        w_k: The weight that projects latent rows to keys,
            ``[num_heads * qk_nope_head_dim, kv_lora_rank]``.
        w_uv: The weight that projects latent rows to values,
            ``[num_heads, v_head_dim, kv_lora_rank]``.
        kv_params: The KV cache parameters.
        kv_collection: The paged latent cache.
        layer_idx: The uint32 layer index.
        mask_variant: The attention mask variant.
        scale: The attention scale.
        epsilon: The RMSNorm epsilon.
        v_head_dim: The width of each output head.
        w_k_scale: The FP8 scale of ``w_k``. Required with ``quant_config``.
            Defaults to ``None``.
        w_uv_scale: The FP8 scale of ``w_uv``. Required with
            ``quant_config``. Defaults to ``None``.
        quant_config: The FP8 quantization config. Its input and weight scale
            block sizes set the matmul scale granularities. Defaults to
            ``None``, which takes BF16 weights.
        scale_granularity_override: The weight scale granularity to use in
            place of ``quant_config.weight_scale.block_size[0]``. Defaults to
            ``None``.

    Returns:
        The attention output, ``[total_seq_len, num_heads, v_head_dim]``, in
        the dtype of ``q``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``q`` is not rank 3 or ``kv`` is not rank 2.
        ValueError: If ``layer_idx`` or ``input_row_offsets`` is not uint32.
        ValueError: If the cache is NVFP4.
    """
    _validate_mla_prefill_decode_graph_inputs(
        q,
        kv,
        input_row_offsets,
        kv_params,
        layer_idx,
        op_name="mla_prefill_graph",
        expected_dtype=kv_params.dtype,
    )
    _reject_nvfp4_mla_kv_cache(kv_params, "mla_prefill_graph")
    parameters = _mha_parameters(mask_variant)

    input_values: MutableSequence[Value[Any]] = [
        q,
        kv,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        buffer_row_offsets[0],  # one-shot prefill.
        cache_offsets[0],  # one-shot prefill.
        buffer_length[0],  # one-shot prefill.
        w_k,
        w_uv,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ops.constant(epsilon, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    op_name = "attention.mla.graph.prefill.paged"

    if quant_config is not None:
        assert w_k_scale is not None and w_uv_scale is not None
        parameters.update(
            _fp8_mla_scale_params(quant_config, scale_granularity_override)
        )
        op_name += ".fp8"
        input_values += [w_k_scale, w_uv_scale]
    else:
        assert w_k_scale is None and w_uv_scale is None, (
            "w_k_scale and w_uv_scale must be None when quant_config is not set"
        )

    return ops.inplace_custom(
        op_name,
        device=q.device,
        values=input_values,
        out_types=[_build_mla_prefill_decode_out_type(q, v_head_dim)],
        parameters=parameters,
    )[0].tensor


def _sparse_mla_operands(
    parameters: MutableMapping[str, int | str | DType],
    device: DeviceRef,
    sparse_indices: TensorValue,
    sparse_indices_stride: int | None,
    physical_indices: bool | None,
    sparse_topk_lengths: TensorValue | None,
    sparse_attn_sink: TensorValue | None,
) -> list[TensorValue]:
    """Validates the sparse MLA decode operands and sets their op parameters.

    Returns:
        The operands in the order the `.sparse` ops take them.
    """
    if sparse_indices_stride is None:
        raise ValueError("sparse_indices requires sparse_indices_stride.")
    if physical_indices is None:
        raise ValueError(
            "sparse_indices requires physical_indices, to say whether they"
            " are physical MLA cache rows or logical token positions."
        )
    if sparse_indices.dtype != DType.int32:
        raise ValueError(
            f"sparse_indices must be int32, got {sparse_indices.dtype}"
        )
    # An absent operand is a comptime op parameter, so the kernels are
    # specialized on it; the op still takes a tensor, which it never reads.
    if sparse_topk_lengths is None:
        parameters["has_topk_lengths"] = False
        sparse_topk_lengths = ops.constant(
            [0], dtype=DType.int32, device=device
        )
    elif sparse_topk_lengths.dtype != DType.int32:
        raise ValueError(
            "sparse_topk_lengths must be int32, got"
            f" {sparse_topk_lengths.dtype}"
        )
    if sparse_attn_sink is None:
        parameters["has_attn_sink"] = False
        sparse_attn_sink = ops.constant([0], dtype=DType.float32, device=device)
    elif sparse_attn_sink.dtype != DType.float32:
        raise ValueError(
            f"sparse_attn_sink must be float32, got {sparse_attn_sink.dtype}"
        )
    parameters["physical_indices"] = physical_indices
    parameters["indices_stride"] = sparse_indices_stride
    return [
        sparse_indices,
        sparse_topk_lengths,
        sparse_attn_sink,
    ]


def _set_sparse_row_layout(
    parameters: MutableMapping[str, int | str | DType],
    has_sparse_indices: bool,
    index_kpool: int,
    index_pool_topk: int,
    index_kpool_select_tail: bool,
    selection_lag: int,
    physical_indices: bool | None,
    index_kpool_own_group: bool = False,
) -> None:
    """Validates a sparse row layout and records it as op parameters.

    The parameters are emitted only when they differ from plain top-k, so
    graphs that do not set them are unchanged.

    Raises:
        ValueError: If the layout or ``physical_indices`` is set without
            sparse indices, or the layout is out of range.
    """
    if not has_sparse_indices and physical_indices is not None:
        raise ValueError("physical_indices requires sparse_indices.")
    sparse_row_set = (
        index_kpool != 1
        or index_pool_topk != 0
        or not index_kpool_select_tail
        or index_kpool_own_group
    )
    if not has_sparse_indices and (sparse_row_set or selection_lag != 0):
        raise ValueError(
            "index_kpool, index_pool_topk, index_kpool_select_tail,"
            " index_kpool_own_group and selection_lag describe"
            " sparse_indices, which is not set."
        )
    if index_kpool < 1 or index_pool_topk < 0 or selection_lag < 0:
        raise ValueError(
            f"Invalid sparse row layout: index_kpool={index_kpool} must be"
            f" at least 1, index_pool_topk={index_pool_topk} and"
            f" selection_lag={selection_lag} must be non-negative."
        )
    if index_kpool_own_group and (
        index_kpool < 2 or not index_kpool_select_tail
    ):
        raise ValueError(
            "index_kpool_own_group needs index_kpool > 1 and"
            " index_kpool_select_tail."
        )
    if sparse_row_set:
        parameters["index_kpool"] = index_kpool
        parameters["index_pool_topk"] = index_pool_topk
        parameters["index_kpool_select_tail"] = index_kpool_select_tail
        if index_kpool_own_group:
            parameters["index_kpool_own_group"] = True


def _set_kv_norm_multiply_before_cast(
    parameters: dict[str, Any], op_name: str, enabled: bool
) -> None:
    # Emitted only when True, so the default op is byte-identical.
    if not enabled:
        return
    if op_name not in (
        "attention.mla.graph.decode.paged.sparse",
        "attention.mla.graph.prefill.decode.paged.sparse",
    ):
        raise ValueError(
            "kv_norm_multiply_before_cast needs the BF16-weight sparse MLA"
            f" op over a BF16 or FP8 cache; {op_name} cannot take it"
        )
    parameters["kv_norm_multiply_before_cast"] = True


@_rejects_split_head_dims
def mla_decode_graph(
    q: TensorValue,
    kv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_norm_gamma: TensorValue,
    w_uk: TensorValue,
    w_uv: TensorValue,
    kv_params: KVCacheParams,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    epsilon: float,
    v_head_dim: int,
    scalar_args: TensorValue,
    num_partitions_scalar: TensorValue,
    *,
    w_uk_scale: TensorValue | None = None,
    w_uv_scale: TensorValue | None = None,
    quant_config: QuantConfig | None = None,
    scale_granularity_override: int | None = None,
    sparse_indices: TensorValue | None = None,
    sparse_topk_lengths: TensorValue | None = None,
    sparse_attn_sink: TensorValue | None = None,
    sparse_indices_stride: int | None = None,
    sparse_attn_sink_inert: bool = False,
    index_share: bool = False,
    physical_indices: bool | None = None,
    index_kpool: int = 1,
    index_pool_topk: int = 0,
    index_kpool_select_tail: bool = True,
    index_kpool_own_group: bool = False,
    selection_lag: int = 0,
    dcp_size: int = 1,
    dcp_interleave: int = 1,
    dcp_rank: TensorValue | int = 0,
    nope_inputs: bool = False,
    kv_norm_multiply_before_cast: bool = False,
) -> TensorValue:
    """Computes MLA decode attention over a paged latent cache.

    Multi-head latent attention (MLA) caches one compressed *latent* row per
    token in place of per-head keys and values. Each row of ``q`` and ``kv``
    splits into *nope* columns, which carry no position, and *rope* columns,
    which take rotary position embeddings.

    The op normalizes and rotates the new ``kv`` rows and writes them to the
    cache. It projects each head's nope query into the latent space with
    ``w_uk`` and attends over the cache. It then projects the result to
    ``v_head_dim`` columns per head with ``w_uv``.

    With ``sparse_indices``, each token attends only to the cache rows its
    row of ``sparse_indices`` names. With ``quant_config``, the op takes FP8
    weights and their scales.

    Args:
        q: The queries, ``[total_seq_len, num_heads, qk_nope_head_dim +
            qk_rope_head_dim]``, nope columns first.
        kv: The latent rows from the first projection,
            ``[num_tokens, kv_lora_rank + qk_rope_head_dim]``.
        input_row_offsets: The uint32 ragged offsets of each request in
            ``q``, ``[num_batches + 1]``.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, qk_rope_head_dim]``.
        kv_norm_gamma: The RMSNorm gamma for the latent columns of ``kv``,
            ``[kv_lora_rank]``.
        w_uk: The weight that projects the nope query into the latent space,
            ``[num_heads, kv_lora_rank, qk_nope_head_dim]``.
        w_uv: The weight that projects the latent attention output,
            ``[num_heads, v_head_dim, kv_lora_rank]``.
        kv_params: The KV cache parameters, with ``page_size`` set.
        kv_collection: The paged latent cache, written in place.
        layer_idx: The uint32 layer index.
        mask_variant: The attention mask variant.
        scale: The attention scale.
        epsilon: The RMSNorm epsilon.
        v_head_dim: The width of each output head.
        scalar_args: The GPU buffer of precomputed scalar arguments, used for
            CUDA graph capture.
        num_partitions_scalar: The runtime scalar that sets the number of
            split-K partitions.
        w_uk_scale: The FP8 scales of ``w_uk``. Required with
            ``quant_config``.
        w_uv_scale: The FP8 scales of ``w_uv``. Required with
            ``quant_config``.
        quant_config: The FP8 quantization config. Defaults to ``None``,
            which takes BF16 weights.
        scale_granularity_override: The FP8 weight scale granularity to use
            in place of the block size in ``quant_config``.
        sparse_indices: The int32 cache entries each token attends to,
            ``[total_seq_len, sparse_indices_stride]``, ``-1`` for an unused
            slot.
        sparse_topk_lengths: The int32 count of valid entries in each row of
            ``sparse_indices``, rank 1. ``None`` uses the full row.
        sparse_attn_sink: The float32 attention sink logits, one per head.
            ``None`` means no sink.
        sparse_indices_stride: The row width of ``sparse_indices``, the
            largest top-k in the batch. Required with ``sparse_indices``. Over
            an NVFP4 cache, it's twice the top-k.
        sparse_attn_sink_inert: Whether the attention sink is inert. The op
            reads it only with ``quant_config``. On AMD GPUs, the FP8 sparse
            op accepts a sink only when this is ``True``. Defaults to
            ``False``.
        index_share: Whether the folded multi-token-prediction (MTP) query
            positions share one top-k list, so the op reads it once. Requires
            ``quant_config``, ``sparse_indices``, and
            ``physical_indices=False``. Defaults to ``False``.
        physical_indices: Whether ``sparse_indices`` holds physical cache
            rows, ``block_id * page_size + offset``, as
            :func:`mla_fp8_index_top_k_physical` returns them. ``False``
            means logical token positions, which the op looks up in the
            cache's page table. Required with ``sparse_indices``.
        index_kpool: The tokens per pooled key in the indexer that produced
            ``sparse_indices``, or ``1`` for a plain top-k list. With
            ``index_pool_topk`` set, the op computes each row's valid length
            from the token's visible key count. Defaults to ``1``.
        index_pool_topk: The most pools the indexer selects, or ``0`` for no
            bound beyond the row width. Defaults to ``0``.
        index_kpool_select_tail: Whether the indexer appends the incomplete
            trailing pool to each row. Defaults to ``True``.
        index_kpool_own_group: Whether each row selects the pools before the
            query's own group and appends that group, query included, as
            :func:`mla_kpool_expand_topk` does with ``own_group``. The valid
            length is then ``kpool * min((visible - 1) // kpool,
            index_pool_topk) + (visible - 1) % kpool + 1``. Defaults to
            ``False``.
        selection_lag: The number of positions between the token a row of
            ``sparse_indices`` was selected for and the token that reads it.
            Defaults to ``0``.
        dcp_size: The number of ranks in the decode context-parallel group.
            Under *decode context parallelism*, each rank stores only the
            positions it owns: rank ``(pos // dcp_interleave) % dcp_size``
            owns position ``pos``. Every rank receives the same lookup table
            and global cache lengths. Requires ``sparse_indices`` when greater
            than 1. Defaults to ``1``.
        dcp_interleave: The number of consecutive positions a rank owns
            before the next rank's turn. ``1`` stripes tokens, and the page
            size stripes pages. Defaults to ``1``.
        dcp_rank: This device's rank in the group, as a Python int or an
            int32 scalar on the host. Defaults to ``0``.
        nope_inputs: Whether ``q`` and ``kv`` have no rope columns, for a
            model without RoPE. ``q`` is then
            ``[total_seq_len, num_heads, qk_nope_head_dim]`` and ``kv`` is
            ``[num_tokens, kv_lora_rank]``. The op treats the rope columns as
            zeros. Requires BF16 weights, ``sparse_indices``, and a cache that
            isn't NVFP4. Defaults to ``False``.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm multiplies
            by ``kv_norm_gamma`` in float32 and rounds to BF16 once. ``False``
            rounds the normalized latent to BF16 before multiplying. Requires
            BF16 weights, ``sparse_indices``, and a BF16 or FP8 cache.
            Defaults to ``False``.

    Returns:
        The attention output in the dtype of ``q``,
        ``[total_seq_len, num_heads, v_head_dim]``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``q`` is not rank 3 or ``kv`` is not rank 2.
        ValueError: If ``layer_idx`` or ``input_row_offsets`` is not uint32.
        ValueError: If ``physical_indices``, a non-default ``index_kpool``,
            ``index_pool_topk``, ``index_kpool_select_tail``, or
            ``selection_lag`` is set without ``sparse_indices``.
        ValueError: If ``index_kpool`` is less than 1, or ``index_pool_topk``
            or ``selection_lag`` is negative.
        ValueError: If ``sparse_indices`` is set without
            ``sparse_indices_stride`` or ``physical_indices``.
        ValueError: If ``sparse_indices`` or ``sparse_topk_lengths`` is not
            int32, or ``sparse_attn_sink`` is not float32.
        ValueError: If ``index_share`` is set without ``quant_config``, or
            with ``physical_indices`` other than ``False``.
        ValueError: If ``nope_inputs`` is set with ``quant_config``, without
            ``sparse_indices``, or over an NVFP4 cache.
        ValueError: If ``nope_inputs`` is set and ``kv`` is not
            ``kv_lora_rank`` wide or ``q`` is not ``qk_nope_head_dim`` wide.
        ValueError: If ``kv_norm_multiply_before_cast`` is set with
            ``quant_config``, without ``sparse_indices``, or over an NVFP4
            cache.
        ValueError: If the cache is NVFP4 and ``sparse_indices`` is unset or
            ``quant_config`` is set.
        ValueError: If the cache is NVFP4 and ``physical_indices`` is not
            ``True`` or ``sparse_indices_stride`` is odd.
        ValueError: If ``dcp_size`` is not 1 and ``sparse_indices`` is
            unset.
        ValueError: If ``dcp_size`` or ``dcp_interleave`` is less than 1.
        ValueError: If ``dcp_rank`` is outside ``[0, dcp_size)``, or is a
            tensor other than an int32 scalar on the host.
        ValueError: If ``dcp_size`` is 1 and ``dcp_rank`` is not the int
            ``0``.
    """
    _validate_mla_prefill_decode_graph_inputs(
        q,
        kv,
        input_row_offsets,
        kv_params,
        layer_idx,
        op_name="mla_decode_graph",
        expected_dtype=kv_params.dtype,
    )
    parameters = _mha_parameters(mask_variant)

    input_values: MutableSequence[Value[Any]] = [
        q,
        kv,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        w_uk,
        w_uv,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ops.constant(epsilon, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    op_name = "attention.mla.graph.decode.paged"

    if quant_config is not None:
        assert w_uk_scale is not None and w_uv_scale is not None
        parameters.update(
            _fp8_mla_scale_params(quant_config, scale_granularity_override)
        )
        op_name += ".fp8"
        input_values += [w_uk_scale, w_uv_scale]

    input_values.append(scalar_args)

    sparse = sparse_indices is not None
    if nope_inputs:
        if (
            quant_config is not None
            or not sparse
            or kv_params.is_nvfp4_kv_cache
        ):
            raise ValueError(
                "nope_inputs requires the BF16 sparse MLA decode op: no"
                " quant_config, sparse_indices set and no NVFP4 cache."
            )
        if kv.shape[1] != kv_norm_gamma.shape[0] or q.shape[2] != w_uk.shape[2]:
            raise ValueError(
                "nope_inputs takes q as [total_seq_len, num_heads,"
                " qk_nope_head_dim] and kv as [num_tokens, kv_lora_rank], got"
                f" q {q.shape}, kv {kv.shape}, w_uk {w_uk.shape} and"
                f" kv_norm_gamma {kv_norm_gamma.shape}."
            )
        # Emitted only when set, so every other caller's op is unchanged.
        parameters["nope_inputs"] = True
    if index_share and physical_indices is not False:
        raise ValueError(
            "index_share masks by logical key position, so it requires"
            " logical sparse_indices (physical_indices=False)."
        )
    _set_sparse_row_layout(
        parameters,
        sparse,
        index_kpool,
        index_pool_topk,
        index_kpool_select_tail,
        selection_lag,
        physical_indices,
        index_kpool_own_group,
    )
    if sparse_indices is not None:
        op_name += ".sparse"
        input_values += _sparse_mla_operands(
            parameters,
            q.device,
            sparse_indices,
            sparse_indices_stride,
            physical_indices,
            sparse_topk_lengths,
            sparse_attn_sink,
        )
        if sparse_attn_sink_inert and quant_config is not None:
            # The AMD sparse arms reject a sink unless its producer says it is
            # inert. Emitted only when True, so off is byte-identical.
            parameters["attn_sink_inert"] = True
        if index_share:
            if quant_config is None:
                raise ValueError(
                    "index_share (read-once shared-KV MTP fold) is only"
                    " supported on the fp8 sparse MLA decode path."
                )
            # Read-once shared-index fold (KERN-3141): the folded q positions
            # share one identical top-k list, so the decode kernel gathers it
            # once. Only emitted when True -> the off path is byte-identical.
            parameters["index_share"] = True

    op_name += _nvfp4_mla_op_suffix(
        kv_params,
        "mla_decode_graph",
        sparse=sparse,
        quant_config=quant_config,
        physical_indices=physical_indices,
        sparse_indices_stride=sparse_indices_stride,
    )
    _set_kv_norm_multiply_before_cast(
        parameters, op_name, kv_norm_multiply_before_cast
    )

    # Capturable-graph scalar is appended after the optional sparse
    # tensors so the input order matches the MoGG op signature
    # (see graph_compiler/builtin_kernels/attention.mojo).
    input_values += [num_partitions_scalar]
    if op_name == "attention.mla.graph.decode.paged.sparse":
        # This arm runs a mixed step's decode and prompt rows as two views.
        input_values.append(
            _mixed_step_split_value(kv_collection.mixed_step_split)
        )
    if sparse:
        # A runtime input rather than an op parameter, so draft steps that
        # differ only in their lag share one compiled kernel.
        input_values.append(
            ops.constant(selection_lag, DType.int32, device=DeviceRef.CPU())
        )
        _decode_context_parallel_operands(
            op_name,
            parameters,
            input_values,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
            dcp_rank=dcp_rank,
        )
    elif dcp_size != 1:
        raise ValueError(
            "mla_decode_graph under decode context parallelism needs"
            " sparse_indices"
        )

    return ops.inplace_custom(
        op_name,
        device=q.device,
        values=input_values,
        out_types=[_build_mla_prefill_decode_out_type(q, v_head_dim)],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def mla_decode_graph_cp(
    q: TensorValue,
    kv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_norm_gamma: TensorValue,
    w_uk: TensorValue,
    w_uv: TensorValue,
    kv_params: KVCacheParams,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    epsilon: float,
    v_head_dim: int,
    scalar_args: TensorValue,
    *,
    sparse_indices: TensorValue,
    sparse_lengths: TensorValue,
    sparse_indices_stride: int,
    split_len_bound: int,
    physical_indices: bool = True,
    w_uk_scale: TensorValue | None = None,
    w_uv_scale: TensorValue | None = None,
    quant_config: QuantConfig | None = None,
    scale_granularity_override: int | None = None,
    dcp_size: int = 1,
    dcp_interleave: int = 1,
    dcp_rank: TensorValue | int = 0,
    q_absorbed: bool = False,
    latent_output: bool = False,
) -> tuple[TensorValue, TensorValue]:
    """Runs sparse MLA decode for decode context parallelism.

    Runs the fused op of :func:`mla_decode_graph` with ``sparse_indices``,
    for a rank that holds a slice of the latent cache, and returns the
    attention output and its log-sum-exp (LSE). Each query token ``t``
    attends over the first ``sparse_lengths[t]`` entries of its
    ``sparse_indices`` row; the op never reads the entries past that. A
    length of ``0`` is allowed, and each token of a ragged row has its own
    length. The op takes no attention sink and runs the SM100 MLA kernels.

    The LSE is per (token, head) in base 2,
    ``log2(sum_k exp2(q.k * scale * log2(e)))``, which ``w_uv`` leaves
    unchanged. A token with no keys gets an LSE of ``-inf`` and an output of
    zero. Ranks merge their outputs with ``w_r = exp2(lse_r - max_r lse_r)``
    and ``O = sum_r w_r O_r / sum_r w_r``. When every rank's LSE for a token
    is ``-inf``, that formula gives NaN, so set the token's output to zero.

    The fused latent store follows :func:`mla_decode_graph`: rank
    ``dcp_rank`` of a group of ``dcp_size`` stores a new token only if it
    owns the token's position, rank ``(pos // dcp_interleave) % dcp_size``,
    at its local slot. With the defaults it stores every position.

    Args:
        q: The query, ``[total_seq_len, num_heads, qk_nope_head_dim +
            qk_rope_head_dim]``, nope columns first, or the absorbed query
            with ``q_absorbed``.
        kv: The latent from the first projection,
            ``[num_tokens, kv_lora_rank + qk_rope_head_dim]``.
        input_row_offsets: The uint32 ragged offsets of each request in
            ``q``, ``[num_batches + 1]``.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, qk_rope_head_dim]``.
        kv_norm_gamma: The RMSNorm gamma applied to the latent columns of
            ``kv`` before they are cached, ``[kv_lora_rank]``.
        w_uk: The weight that projects the nope query into the latent space,
            ``[num_heads, kv_lora_rank, qk_nope_head_dim]``.
        w_uv: The weight that projects the latent attention output,
            ``[num_heads, v_head_dim, kv_lora_rank]``.
        kv_params: The KV cache parameters, whose ``page_size`` must be set.
        kv_collection: The paged latent cache of this rank, written in
            place. Its ``mla_num_partitions`` must be set.
        layer_idx: The uint32 layer index.
        mask_variant: The attention mask variant.
        scale: The attention scale.
        epsilon: The RMSNorm epsilon.
        v_head_dim: The width of each output head.
        scalar_args: The precomputed dispatch scalars, a GPU buffer.
        sparse_indices: The int32 selected cache rows of each token,
            ``[total_seq_len, sparse_indices_stride]``, valid entries first.
            Over an NVFP4 cache a row is the value rows then the scale-pool
            rows, each half compacted the same way, so
            ``sparse_indices_stride`` is twice the top-k.
        sparse_lengths: The int32 count of valid entries per token,
            ``[total_seq_len]`` (per half of the row over an NVFP4 cache),
            each at most the top-k.
        sparse_indices_stride: The row stride of ``sparse_indices``.
        split_len_bound: The host-side upper bound on ``sparse_lengths``
            that sizes the split-K partitions in place of the top-k, for
            example ``ceil(top_k / dcp_size)`` plus slack. ``0`` or less sizes
            from the top-k.
        physical_indices: Whether ``sparse_indices`` holds physical MLA
            cache rows. When ``False``, it holds logical token positions.
            Must be ``True`` when ``dcp_size > 1``, because a rank stores a
            position at its local slot. Defaults to ``True``.
        w_uk_scale: The FP8 scales of ``w_uk``, read only with
            ``quant_config``.
        w_uv_scale: The FP8 scales of ``w_uv``, read only with
            ``quant_config``.
        quant_config: The FP8 quantization config. When set, ``w_uk_scale``
            and ``w_uv_scale`` are required.
        scale_granularity_override: The FP8 scale granularity that replaces
            the weight scale block size from ``quant_config``.
        dcp_size: The number of ranks in the decode context-parallel group.
            Defaults to ``1``.
        dcp_interleave: The consecutive positions a rank owns before the
            next rank's turn: ``1`` stripes tokens, the page size stripes
            pages. Defaults to ``1``.
        dcp_rank: This device's rank in the group, as a Python int or an
            int32 scalar on the host. Defaults to ``0``.
        q_absorbed: Whether ``q`` is already in the latent space,
            ``[total_seq_len, num_heads, kv_lora_rank + qk_rope_head_dim]``:
            each head's ``q_nope @ w_uk`` followed by its unrotated rope
            part. The op then does not read ``w_uk``. Requires BF16 weights.
            Defaults to ``False``.
        latent_output: Whether to return the latent attention output,
            ``[total_seq_len, num_heads, kv_lora_rank]``, without applying
            ``w_uv``. The LSE merge leaves a latent output valid, so decode
            context-parallel ranks can merge latents and each apply ``w_uv``
            to its own heads. Requires BF16 weights. Defaults to ``False``.

    Returns:
        A tuple ``(output, lse)``. ``output`` is in the dtype of ``q``,
        ``[total_seq_len, num_heads, v_head_dim]``, or
        ``[total_seq_len, num_heads, kv_lora_rank]`` with ``latent_output``.
        ``lse`` is float32, ``[total_seq_len, num_heads]``.

    Raises:
        ValueError: If an operand, the cache, or an option combination is
            unsupported. This includes when the cache's key and value head
            dims differ, ``q`` is not rank 3 or ``kv`` not rank 2,
            ``layer_idx`` or ``input_row_offsets`` is not uint32,
            ``sparse_indices`` is not int32, ``sparse_lengths`` is not a
            rank-1 int32 tensor, ``dcp_size > 1`` comes with logical
            indices, ``q_absorbed`` or ``latent_output`` comes with
            ``quant_config``, an absorbed ``q`` is not
            ``kv_lora_rank + qk_rope_head_dim`` wide, an NVFP4 cache comes
            with ``quant_config``, logical indices, or an odd stride, or the
            decode context-parallel arguments are invalid.
    """
    _validate_mla_prefill_decode_graph_inputs(
        q,
        kv,
        input_row_offsets,
        kv_params,
        layer_idx,
        op_name="mla_decode_graph_cp",
        expected_dtype=kv_params.dtype,
    )
    if sparse_indices.dtype != DType.int32:
        raise ValueError(
            f"sparse_indices must be int32, got {sparse_indices.dtype}"
        )
    if sparse_lengths.dtype != DType.int32 or sparse_lengths.rank != 1:
        raise ValueError(
            "sparse_lengths must be a rank-1 int32 tensor, got"
            f" {sparse_lengths.dtype} of rank {sparse_lengths.rank}"
        )
    if dcp_size > 1 and not physical_indices:
        raise ValueError(
            "mla_decode_graph_cp with dcp_size > 1 requires physical_indices:"
            " the cache holds each position at its rank-local slot"
        )
    if (q_absorbed or latent_output) and quant_config is not None:
        raise ValueError(
            "mla_decode_graph_cp takes q_absorbed and latent_output only with"
            " BF16 weights"
        )
    kv_lora_rank = int(w_uk.shape[1])
    if q_absorbed and int(q.shape[2]) != int(kv.shape[1]):
        raise ValueError(
            "an absorbed q is kv_lora_rank + qk_rope_head_dim ="
            f" {int(kv.shape[1])} wide, got {q.shape[2]}"
        )
    parameters = _mha_parameters(mask_variant)
    parameters["physical_indices"] = physical_indices
    parameters["indices_stride"] = sparse_indices_stride
    # Emitted only when set, so the default op is unchanged.
    if q_absorbed:
        parameters["q_absorbed"] = True
    if latent_output:
        parameters["latent_output"] = True

    input_values: MutableSequence[Value[Any]] = [
        q,
        kv,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        w_uk,
        w_uv,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ops.constant(epsilon, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    op_name = "attention.mla.graph.decode.paged"
    if quant_config is not None:
        assert w_uk_scale is not None and w_uv_scale is not None
        parameters.update(
            _fp8_mla_scale_params(quant_config, scale_granularity_override)
        )
        op_name += ".fp8"
        input_values += [w_uk_scale, w_uv_scale]
    op_name += ".sparse"
    op_name += _nvfp4_mla_op_suffix(
        kv_params,
        "mla_decode_graph_cp",
        sparse=True,
        quant_config=quant_config,
        physical_indices=physical_indices,
        sparse_indices_stride=sparse_indices_stride,
    )
    op_name += ".cp"
    input_values += [
        scalar_args,
        sparse_indices,
        sparse_lengths,
        ops.constant(
            max(split_len_bound, 0), DType.int32, device=DeviceRef.CPU()
        ),
    ]
    _decode_context_parallel_operands(
        op_name,
        parameters,
        input_values,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        dcp_rank=dcp_rank,
    )
    # The `.cp` ops have no defaults for the group, so a group of one names it.
    parameters.setdefault("dcp_size", 1)
    parameters.setdefault("dcp_interleave", 1)
    # The `.cp` op declares the capturable-graph scalar and the split record
    # after the group operands, in that order (see attention.mojo).
    assert kv_collection.mla_num_partitions is not None
    input_values += [
        kv_collection.mla_num_partitions,
        _mixed_step_split_value(kv_collection.mixed_step_split),
    ]

    results = ops.inplace_custom(
        op_name,
        device=q.device,
        values=input_values,
        out_types=[
            _build_mla_prefill_decode_out_type(
                q, kv_lora_rank if latent_output else v_head_dim
            ),
            TensorType(
                dtype=DType.float32,
                shape=[q.shape[0], q.shape[1]],
                device=q.device,
            ),
        ],
        parameters=parameters,
    )
    return results[0].tensor, results[1].tensor


@_rejects_split_head_dims
def mla_prefill_decode_graph(
    q: TensorValue,
    kv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_norm_gamma: TensorValue,
    buffer_row_offsets: TensorValue,
    cache_offsets: TensorValue,
    buffer_length: TensorValue,
    w_k: TensorValue,
    w_uk: TensorValue,
    w_uv: TensorValue,
    kv_params: KVCacheParams,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    scale: float,
    epsilon: float,
    v_head_dim: int,
    scalar_args: TensorValue,
    num_partitions_scalar: TensorValue,
    *,
    w_k_scale: TensorValue | None = None,
    w_uk_scale: TensorValue | None = None,
    w_uv_scale: TensorValue | None = None,
    quant_config: QuantConfig | None = None,
    scale_granularity_override: int | None = None,
    sparse_indices: TensorValue | None = None,
    sparse_topk_lengths: TensorValue | None = None,
    sparse_attn_sink: TensorValue | None = None,
    sparse_indices_stride: int | None = None,
    physical_indices: bool | None = None,
    index_kpool: int = 1,
    index_pool_topk: int = 0,
    index_kpool_select_tail: bool = True,
    selection_lag: int = 0,
    sparse_attn_sink_inert: bool = False,
    sparse_split_rows_per_request: int = 0,
    output_gate: TensorValue | None = None,
    kv_norm_multiply_before_cast: bool = False,
    index_kpool_own_group: bool = False,
    sparse_indices_window: bool = False,
    ssmax_log: TensorValue | None = None,
    ssmax_s: TensorValue | None = None,
    ssmax_b: TensorValue | None = None,
) -> TensorValue:
    """Computes MLA prefill or decode attention over a paged latent cache.

    Normalizes and rotates the ``kv`` rows and writes them to the cache, as
    :func:`mla_prefill_graph` does. Then it runs prefill or decode attention
    for the whole batch, chosen from the batch's longest query. Use
    :func:`mla_prefill_graph` or :func:`mla_decode_graph` to run one path
    only.

    With ``quant_config``, the op takes FP8 weights. With ``sparse_indices``,
    each token attends only to the cache entries its row names. An NVFP4
    cache requires ``sparse_indices`` and BF16 weights.

    Args:
        q: The queries,
            ``[total_seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim]``.
        kv: The bfloat16 latent rows from the first projection,
            ``[total_seq_len, kv_lora_rank + qk_rope_head_dim]``.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, qk_rope_head_dim]``.
        kv_norm_gamma: The RMSNorm gamma for the latent columns,
            ``[kv_lora_rank]``.
        buffer_row_offsets: The uint32 prefill buffer row offsets,
            ``[chunks, batch_size + 1]``, as :func:`flare_mla_prefill_plan`
            returns them. The op reads the first chunk.
        cache_offsets: The uint32 prefill cache start positions,
            ``[chunks, batch_size + 1]``, as :func:`flare_mla_prefill_plan`
            returns them. The op reads the first chunk.
        buffer_length: The int32 prefill latent rows of each chunk,
            ``[chunks]``, as :func:`flare_mla_prefill_plan` returns them. The
            op reads the first entry.
        w_k: The prefill weight that projects latent rows to keys.
        w_uk: The decode weight that projects queries into the latent space.
        w_uv: The weight that projects latent rows to values in prefill and
            the latent output in decode.
        kv_params: The KV cache parameters.
        kv_collection: The paged latent cache.
        layer_idx: The uint32 layer index.
        mask_variant: The attention mask variant.
        scale: The attention scale.
        epsilon: The RMSNorm epsilon.
        v_head_dim: The width of each output head.
        scalar_args: The GPU buffer of precomputed scalar arguments, used for
            CUDA graph capture.
        num_partitions_scalar: The runtime scalar that sets the number of
            split-K partitions.
        w_k_scale: The FP8 scale of ``w_k``. Required with ``quant_config``.
            Defaults to ``None``.
        w_uk_scale: The FP8 scale of ``w_uk``. Required with
            ``quant_config``. Defaults to ``None``.
        w_uv_scale: The FP8 scale of ``w_uv``. Required with
            ``quant_config``. Defaults to ``None``.
        quant_config: The FP8 quantization config. Its input and weight scale
            block sizes set the matmul scale granularities. Defaults to
            ``None``, which takes BF16 weights.
        scale_granularity_override: The weight scale granularity to use in
            place of ``quant_config.weight_scale.block_size[0]``. Defaults to
            ``None``.
        sparse_indices: The int32 cache entries each token attends to, as
            for :func:`mla_decode_graph`. Defaults to ``None``, which runs
            dense attention.
        sparse_topk_lengths: The int32 count of valid entries in each row.
            Defaults to ``None``, which uses the full
            ``sparse_indices_stride``.
        sparse_attn_sink: The float32 attention sink weights. Defaults to
            ``None``, which means no sink.
        sparse_indices_stride: The row width of ``sparse_indices``. Required
            with ``sparse_indices``. Over an NVFP4 cache, it's twice the
            top-k. Defaults to ``None``.
        physical_indices: Whether ``sparse_indices`` holds physical cache
            rows (``True``) or logical token positions (``False``). Required
            with ``sparse_indices``, and ``True`` over an NVFP4 cache.
            Defaults to ``None``.
        index_kpool: The tokens per pooled key in the indexer that produced
            ``sparse_indices``, as for :func:`mla_decode_graph`. At least 1.
            Defaults to ``1``.
        index_pool_topk: The most pools the indexer selects. Non-negative.
            Defaults to ``0``.
        index_kpool_select_tail: Whether the indexer appends the incomplete
            trailing pool to each row. Defaults to ``True``.
        index_kpool_own_group: Whether each row selects the pools before the
            query's own group and appends that group, query included, as
            :func:`mla_kpool_expand_topk` does with ``own_group``. The valid
            length is then ``kpool * min((visible - 1) // kpool,
            index_pool_topk) + (visible - 1) % kpool + 1``. Defaults to
            ``False``.
        selection_lag: The number of positions between the token a row of
            ``sparse_indices`` was selected for and the token that reads it.
            Non-negative, and read only by decode. Defaults to ``0``.
        sparse_attn_sink_inert: Whether the attention sink is inert. The op
            reads it only with ``sparse_indices`` and ``quant_config``. On
            AMD GPUs, the FP8 sparse op accepts a sink only when this is
            ``True``. Defaults to ``False``.
        sparse_split_rows_per_request: The rows per request of a speculative
            decoding verify step. When nonzero, every sparse decode step
            splits its reduction as that verify step does, so a one-row
            decode step reduces each row in the verify step's order. ``0``
            leaves the split to the op. Requires BF16 weights,
            ``sparse_indices``, and a cache that isn't NVFP4. Defaults to
            ``0``.
        output_gate: The bfloat16 gate for each token,
            ``[total_seq_len, num_heads * v_head_dim]``, which the op
            multiplies into its output. Requires BF16 weights and no
            ``sparse_indices``. Defaults to ``None``.
        kv_norm_multiply_before_cast: Whether the latent RMSNorm multiplies
            by ``kv_norm_gamma`` in float32 and rounds to BF16 once. ``False``
            rounds the normalized latent to BF16 before multiplying. Requires
            BF16 weights, ``sparse_indices``, and a cache that isn't NVFP4.
            Defaults to ``False``.
        sparse_indices_window: Whether row ``t`` of ``sparse_indices`` is
            the causal window of token ``t``: the positions
            ``max(t - stride + 1, 0) .. t`` in order, valid entries first and
            ``-1`` after them, the layout decode also reads. The SM100 prefill
            then packs consecutive tokens of one sequence into one MMA tile
            and gathers their shared keys once, which is several times faster
            for a sliding-window layer with 16 heads. Any other target or head
            count, and an FP8 cache, runs the plain sparse prefill, whose
            result is the same. Requires ``sparse_indices``, BF16 weights, a
            plain top-k row layout, a stride that is a multiple of 128, and a
            cache that isn't NVFP4. Defaults to ``False``.
        ssmax_log: Each row's ``log(pos + 1)`` for SSMax, bfloat16,
            ``[total_seq_len]``. Set it with ``ssmax_s`` and ``ssmax_b`` and
            pass ``q`` unscaled: the op multiplies each head of ``q`` by
            ``bf16(ssmax_log * ssmax_s + ssmax_b)`` (one fused multiply-add,
            as the graph compiler fuses ``scale_by_log``), which a decode step
            does inside its absorbed-query launch. Requires the sparse op with
            BF16 weights and an FP8 cache. Defaults to ``None``.
        ssmax_s: Each head's SSMax scale, bfloat16, ``[num_heads]``.
        ssmax_b: Each head's SSMax bias, bfloat16, ``[num_heads]``.

    Returns:
        The attention output, ``[total_seq_len, num_heads, v_head_dim]``, in
        the dtype of ``q``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``q`` is not rank 3 or ``kv`` is not rank 2.
        ValueError: If ``layer_idx`` or ``input_row_offsets`` is not uint32.
        ValueError: If ``output_gate`` is set with ``quant_config`` or
            ``sparse_indices``.
        ValueError: If ``output_gate`` is not a bfloat16
            ``[total_seq_len, num_heads * v_head_dim]`` tensor.
        ValueError: If ``physical_indices``, a non-default ``index_kpool``,
            ``index_pool_topk``, ``index_kpool_select_tail``, or
            ``selection_lag`` is set without ``sparse_indices``.
        ValueError: If ``index_kpool`` is less than 1, or ``index_pool_topk``
            or ``selection_lag`` is negative.
        ValueError: If ``sparse_indices`` is set without
            ``sparse_indices_stride`` or ``physical_indices``.
        ValueError: If ``sparse_indices`` or ``sparse_topk_lengths`` is not
            int32, or ``sparse_attn_sink`` is not float32.
        ValueError: If the cache is NVFP4 and ``sparse_indices`` is unset or
            ``quant_config`` is set.
        ValueError: If the cache is NVFP4 and ``physical_indices`` is not
            ``True`` or ``sparse_indices_stride`` is odd.
        ValueError: If ``sparse_split_rows_per_request`` is nonzero with
            ``quant_config``, without ``sparse_indices``, or over an NVFP4
            cache.
        ValueError: If ``kv_norm_multiply_before_cast`` is set with
            ``quant_config``, without ``sparse_indices``, or over an NVFP4
            cache.
        ValueError: If ``sparse_indices_window`` is set on a call that does
            not meet its requirements.
        ValueError: If only some of ``ssmax_log``, ``ssmax_s`` and ``ssmax_b``
            are set, one is not a bfloat16 vector, or the call does not
            resolve to the sparse op with BF16 weights and an FP8 cache.
    """
    _validate_mla_prefill_decode_graph_inputs(
        q,
        kv,
        input_row_offsets,
        kv_params,
        layer_idx,
        op_name="mla_prefill_decode_graph",
        expected_dtype=kv_params.dtype,
    )
    parameters = _mha_parameters(mask_variant)

    # Only the dense BF16-weight op declares the gate operand, and only its
    # `w_uv` projection store can fold the multiply in. The FP8-weight and
    # sparse variants would have to run the gate as a pass of their own, which
    # is what the caller already does, and an operand they do not take would
    # shift every later operand out of place.
    folds_output_gate = quant_config is None and sparse_indices is None

    if output_gate is not None:
        if not folds_output_gate:
            raise ValueError(
                "output_gate needs the dense BF16-weight MLA op, without FP8"
                " weight scales or sparse indices"
            )
        if output_gate.dtype != DType.bfloat16:
            raise ValueError(
                f"expected a bfloat16 output_gate but got {output_gate.dtype}"
            )
        if output_gate.rank != 2 or output_gate.shape[0] != q.shape[0]:
            raise ValueError(
                "expected output_gate of shape [total_seq_len,"
                f" num_heads * v_head_dim] but got {output_gate.shape}"
            )
        gate_width = int(q.shape[1]) * v_head_dim
        if int(output_gate.shape[1]) != gate_width:
            raise ValueError(
                f"expected output_gate's width {gate_width} but got"
                f" {output_gate.shape[1]}"
            )
        parameters["has_output_gate"] = True

    ssmax_operands = (ssmax_log, ssmax_s, ssmax_b)
    has_ssmax = ssmax_log is not None
    if any(v is not None for v in ssmax_operands) and not all(
        v is not None for v in ssmax_operands
    ):
        raise ValueError(
            "ssmax_log, ssmax_s and ssmax_b are set together or not at all"
        )
    if has_ssmax:
        for name, operand in zip(
            ("ssmax_log", "ssmax_s", "ssmax_b"), ssmax_operands, strict=True
        ):
            assert operand is not None
            if operand.dtype != DType.bfloat16 or operand.rank != 1:
                raise ValueError(
                    f"{name} must be a bfloat16 vector, got {operand.dtype}"
                    f" of rank {operand.rank}"
                )
        # Emitted only when set, so every other caller's op is unchanged.
        parameters["has_ssmax"] = True

    input_values: MutableSequence[Value[Any]] = [q]
    if folds_output_gate:
        # The op's gate input; an absent gate reuses `q` as a placeholder that
        # the kernel specializes away.
        input_values.append(output_gate if output_gate is not None else q)
    input_values += [
        kv,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        buffer_row_offsets[0],  # one-shot prefill.
        cache_offsets[0],  # one-shot prefill.
        buffer_length[0],  # one-shot prefill.
        w_k,
        w_uk,
        w_uv,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ops.constant(epsilon, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    op_name = "attention.mla.graph.prefill.decode.paged"

    if quant_config is not None:
        assert (
            w_k_scale is not None
            and w_uk_scale is not None
            and w_uv_scale is not None
        )
        parameters.update(
            _fp8_mla_scale_params(quant_config, scale_granularity_override)
        )
        op_name += ".fp8"
        input_values += [w_k_scale, w_uk_scale, w_uv_scale]

    input_values.append(scalar_args)

    sparse = sparse_indices is not None
    _set_sparse_row_layout(
        parameters,
        sparse,
        index_kpool,
        index_pool_topk,
        index_kpool_select_tail,
        selection_lag,
        physical_indices,
        index_kpool_own_group,
    )
    if sparse_indices_window:
        if sparse_indices is None:
            raise ValueError("sparse_indices_window requires sparse_indices.")
        if quant_config is not None:
            raise ValueError(
                "sparse_indices_window needs the BF16-weight sparse op."
            )
        if index_kpool != 1 or index_pool_topk != 0:
            raise ValueError(
                "sparse_indices_window needs plain top-k rows (index_kpool=1)."
            )
        if kv_params.dtype == DType.uint8:
            raise ValueError(
                "sparse_indices_window does not support a packed NVFP4 cache."
            )
        if (
            sparse_indices_stride is None
            or sparse_indices_stride < 128
            or sparse_indices_stride % 128
        ):
            raise ValueError(
                "sparse_indices_window needs a sparse_indices_stride that is a"
                f" multiple of 128 but got {sparse_indices_stride}."
            )
        parameters["index_is_window"] = True
    if sparse_indices is not None:
        op_name += ".sparse"
        input_values += _sparse_mla_operands(
            parameters,
            q.device,
            sparse_indices,
            sparse_indices_stride,
            physical_indices,
            sparse_topk_lengths,
            sparse_attn_sink,
        )
        if sparse_attn_sink_inert and quant_config is not None:
            # The AMD sparse arms reject a sink unless its producer says it is
            # inert. Emitted only when True, so off is byte-identical.
            parameters["attn_sink_inert"] = True

    nvfp4_suffix = _nvfp4_mla_op_suffix(
        kv_params,
        "mla_prefill_decode_graph",
        sparse=sparse,
        quant_config=quant_config,
        physical_indices=physical_indices,
        sparse_indices_stride=sparse_indices_stride,
    )
    if nvfp4_suffix:
        op_name += nvfp4_suffix
        parameters["nvfp4_convert_ratio"] = nvfp4_mla_prefill_convert_ratio()
        parameters["nvfp4_convert_max_rows"] = (
            nvfp4_mla_prefill_convert_max_rows()
        )
    if has_ssmax and (
        op_name != "attention.mla.graph.prefill.decode.paged.sparse"
        or kv_params.dtype != DType.float8_e4m3fn
    ):
        raise ValueError(
            "ssmax_log needs the sparse op with BF16 weights and an FP8"
            f" cache; {op_name} over a {kv_params.dtype} cache cannot take it"
        )
    if sparse_split_rows_per_request:
        if op_name != "attention.mla.graph.prefill.decode.paged.sparse":
            raise ValueError(
                "sparse_split_rows_per_request needs the sparse op with BF16"
                f" weights and an FP8 cache; {op_name} cannot take it"
            )
        parameters["split_rows_per_request"] = sparse_split_rows_per_request
    _set_kv_norm_multiply_before_cast(
        parameters, op_name, kv_norm_multiply_before_cast
    )

    # Capturable-graph scalar appended after the optional sparse tensors
    # (see MoGG op signature).
    input_values += [num_partitions_scalar]
    if sparse:
        # A runtime input rather than an op parameter, so draft steps that
        # differ only in their lag share one compiled kernel.
        input_values.append(
            ops.constant(selection_lag, DType.int32, device=DeviceRef.CPU())
        )
    # The split ops these Python builders emit, each of which declares the
    # record; the quantized op declares it too but no builder emits it.
    if op_name in (
        "attention.mla.graph.prefill.decode.paged",
        "attention.mla.graph.prefill.decode.paged.fp8",
        "attention.mla.graph.prefill.decode.paged.sparse",
        "attention.mla.graph.prefill.decode.paged.fp8.sparse",
        "attention.mla.graph.prefill.decode.paged.sparse.nvfp4",
    ):
        input_values.append(
            _mixed_step_split_value(kv_collection.mixed_step_split)
        )
    if op_name == "attention.mla.graph.prefill.decode.paged.sparse":
        # The sparse op always takes the three SSMax operands. Absent ones
        # reuse `kv`, a bf16 operand the op never reads for them, so a call
        # without SSMax stages no extra ops.
        for operand in ssmax_operands:
            input_values.append(operand if operand is not None else kv)

    return ops.inplace_custom(
        op_name,
        device=q.device,
        values=input_values,
        out_types=[_build_mla_prefill_decode_out_type(q, v_head_dim)],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def flare_mla_decompress_k_cache(
    kv_params: KVCacheParams,
    buffer_row_offsets_1d: TensorValue,
    cache_offsets_1d: TensorValue,
    buffer_length: TensorValue,
    weight: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    buffer_size: int,
) -> TensorValue:
    """Decompresses the key cache by up-projecting latent representations.

    The up-projection into KV space uses a weight matrix.

    The process involves:

    1. Copying buffer_length latent vectors from the key cache into a contiguous
        buffer (k_latent)
    2. Computing k = k_latent @ weight.T to obtain the decompressed keys

    Returns:
        A tensor of shape [buffer_size, weight.shape[0]] containing the decompressed
        keys. Note that only the first buffer_length tokens are valid.
    """
    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if cache_offsets_1d.dtype != DType.uint32:
        raise ValueError(
            f"expected uint32 cache_offsets but got {cache_offsets_1d.dtype}"
        )

    assert kv_params.page_size is not None
    _reject_nvfp4_mla_kv_cache(
        kv_params, "attention.mla.decompress.k.cache.ragged.paged"
    )

    results = ops.inplace_custom(
        "attention.mla.decompress.k.cache.ragged.paged",
        device=buffer_row_offsets_1d.device,
        values=[
            buffer_row_offsets_1d,
            cache_offsets_1d,
            buffer_length,
            weight,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
        ],
        out_types=[
            TensorType(
                dtype=kv_params.dtype,
                shape=[buffer_size, weight.shape[1]],
                device=buffer_row_offsets_1d.device,
            ),  # k_latent_buffer, only stores intermediate values
            TensorType(
                dtype=kv_params.dtype,
                shape=[buffer_size, weight.shape[0]],
                device=buffer_row_offsets_1d.device,
            ),  # k_buffer
        ],
    )

    return results[1].tensor


@_rejects_split_head_dims
def store_mla_latent_ragged(
    kv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_norm_gamma: TensorValue,
    kv_params: KVCacheParams,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    epsilon: float,
    *,
    dcp_size: int = 1,
    dcp_interleave: int = 1,
    dcp_rank: TensorValue | int = 0,
) -> None:
    """Stores normalized, rotated MLA latent rows in the paged cache.

    Writes the same cache rows as :func:`mla_prefill_decode_graph`. Use it
    for rows that no query reads, such as a speculative drafter's context
    rows. The MLA attention ops store only rows they also attend as queries.

    For each row of ``kv``, at index ``token_idx`` within its request, the
    op RMS-normalizes the first ``kv_lora_rank`` columns with
    ``kv_norm_gamma``. It applies RoPE to the last ``qk_rope_head_dim``
    columns at position ``cache_length + token_idx``. Then it casts the row
    to the cache dtype and writes it to layer ``layer_idx``.

    Args:
        kv: The bfloat16 raw latent rows,
            ``[total_seq_len, kv_lora_rank + qk_rope_head_dim]``, where the
            width is ``kv_params.head_dim``.
        input_row_offsets: The uint32 ragged row offsets,
            ``[batch_size + 1]``.
        freqs_cis: The interleaved RoPE table,
            ``[max_position, qk_rope_head_dim]``.
        kv_norm_gamma: The RMSNorm gamma, ``[kv_lora_rank]``. Its width plus
            the width of ``freqs_cis`` must equal ``kv_params.head_dim``.
        kv_params: The KV cache parameters. ``head_dim`` sets the row width.
        kv_collection: The paged latent cache, either unscaled or NVFP4 with
            ``kv_scales`` set.
        layer_idx: The uint32 layer index.
        epsilon: The RMSNorm epsilon.
        dcp_size: The number of ranks in the decode context-parallel group
            that shares each request's positions. With more than 1, a rank
            stores a row only if it owns the row's position, rank
            ``(position // dcp_interleave) % dcp_size``, at its local slot.
            Defaults to ``1``, which stores every row.
        dcp_interleave: The number of consecutive positions a rank owns
            before the next rank's turn. Defaults to ``1``.
        dcp_rank: This device's rank in the group, as a Python int or an
            int32 scalar on the host. Defaults to ``0``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``kv`` is not a rank-2 bfloat16 tensor
            ``kv_params.head_dim`` wide.
        ValueError: If ``layer_idx`` or ``input_row_offsets`` is not uint32.
        ValueError: If ``kv_norm_gamma`` is not rank 1 or ``freqs_cis`` is
            not rank 2.
        ValueError: If the widths of ``kv_norm_gamma`` and ``freqs_cis`` don't
            sum to ``kv_params.head_dim``.
        ValueError: If the cache is NVFP4 and ``kv_scales`` is unset.
        ValueError: If the cache has scales and isn't NVFP4.
        ValueError: If ``dcp_size`` or ``dcp_interleave`` is less than 1.
        ValueError: If ``dcp_rank`` is outside ``[0, dcp_size)``, or is a
            tensor other than an int32 scalar on the host.
        ValueError: If ``dcp_size`` is 1 and ``dcp_rank`` is not the int
            ``0``.
    """
    if kv.rank != 2:
        raise ValueError(f"expected kv of rank 2 but got {kv.rank}")

    if kv.dtype != DType.bfloat16:
        raise ValueError(f"expected kv to have dtype bfloat16, got {kv.dtype}")

    if kv.shape[1] != kv_params.head_dim:
        raise ValueError(
            f"expected kv to have width {kv_params.head_dim}, got {kv.shape[1]}"
        )

    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    if kv_norm_gamma.rank != 1:
        raise ValueError(
            f"expected kv_norm_gamma of rank 1 but got {kv_norm_gamma.rank}"
        )

    if freqs_cis.rank != 2:
        raise ValueError(
            f"expected freqs_cis of rank 2 but got {freqs_cis.rank}"
        )

    if kv_norm_gamma.shape[0] + freqs_cis.shape[1] != kv_params.head_dim:
        raise ValueError(
            f"expected kv_norm_gamma width {kv_norm_gamma.shape[0]} plus"
            f" freqs_cis width {freqs_cis.shape[1]} to equal the cache head"
            f" size {kv_params.head_dim}"
        )

    assert kv_params.page_size is not None

    # A packed NVFP4 latent needs its scale pool alongside the values, which
    # the unscaled registration has no operands for, so it has its own.
    if kv_params.is_nvfp4_kv_cache:
        if kv_collection.kv_scales is None:
            raise ValueError(
                "an NVFP4 KV cache must carry its scales, but kv_scales is"
                " None."
            )
        op_name = "attention.mla.store.ragged.paged.nvfp4"
    else:
        if kv_collection.kv_scales is not None:
            raise ValueError(
                "store_mla_latent_ragged writes an unscaled latent; a scaled"
                " KV cache other than NVFP4 is not supported."
            )
        op_name = "attention.mla.store.ragged.paged"

    values: MutableSequence[Value[Any]] = [
        kv,
        input_row_offsets,
        freqs_cis,
        kv_norm_gamma,
        *kv_collection.flatten_without_attention_dispatch_metadata(),
        layer_idx,
        ops.constant(epsilon, dtype=DType.float32, device=DeviceRef.CPU()),
    ]
    parameters: dict[str, Any] = {}
    _decode_context_parallel_operands(
        op_name,
        parameters,
        values,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        dcp_rank=dcp_rank,
    )
    ops.inplace_custom(
        op_name,
        device=kv.device,
        values=values,
        parameters=parameters,
    )


@_rejects_split_head_dims
def kv_cache_row_bytes(kv_collection: PagedCacheValues) -> int:
    """Returns the bytes one cache row and its scales take, one head a row.

    That is the row width :func:`kv_cache_pack_owned_rows` packs and
    :func:`kv_cache_unpack_prefix_rows` unpacks.
    """
    blocks = kv_collection.kv_blocks
    value = int(blocks.shape[-1]) * int(blocks.shape[-2])
    row = value * blocks.dtype.size_in_bytes
    scales = kv_collection.kv_scales
    if scales is not None:
        row += int(scales.shape[-1]) * scales.dtype.size_in_bytes
    return row


@_rejects_split_head_dims
def _pcp_row_op(
    name: str, kv_collection: PagedCacheValues
) -> tuple[str, list[Value[Any]]]:
    """Returns a packing op's name and its cache operands."""
    if kv_collection.kv_scales is not None:
        name += ".scaled"
    return name, list(
        kv_collection.flatten_without_attention_dispatch_metadata()
    )


@_rejects_split_head_dims
def kv_cache_pack_owned_rows(
    output: BufferValue,
    row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    *,
    col_offset: int,
    dcp_size: int,
    dcp_interleave: int,
    dcp_rank: TensorValue | int,
) -> None:
    """Packs the cache rows this context-parallel rank stores into a buffer.

    Under decode context parallelism (DCP), the ranks of a group split each
    request's cached positions: rank ``(pos // dcp_interleave) % dcp_size``
    stores position ``pos``. To rebuild a whole-context cache, each rank
    packs the rows it stores with this op. All-gather the packed rows over
    the group, rank-major, and write them to the whole-context cache with
    :func:`kv_cache_unpack_prefix_rows`.

    Request ``b`` takes rows ``[row_offsets[b], row_offsets[b + 1])`` of
    ``output``. Row ``row_offsets[b] + j`` holds the request's local slot
    ``j`` as raw bytes, starting at byte ``col_offset``: the value row, then
    its scales if the cache has them. :func:`kv_cache_row_bytes` returns the
    byte width of a packed row.

    A request needs at least
    ``ceil(cache_length / (dcp_size * dcp_interleave)) * dcp_interleave``
    rows for its global ``cache_length``. The op leaves rows past a rank's
    stored slots, and rows at or past ``row_offsets[-1]``, unchanged.

    Args:
        output: The uint8 packed rows, ``[N, width]``, written in place. Each
            row must have room for a packed row after ``col_offset``.
        row_offsets: The uint32 first row of each request, ``[batch + 1]``.
        kv_collection: This rank's paged cache, with one head per row and
            global cache lengths.
        layer_idx: The uint32 scalar on the host that selects the layer to
            read.
        col_offset: The first byte column of each packed row, a multiple of 4.
        dcp_size: The number of ranks in the DCP group.
        dcp_interleave: The number of consecutive positions a rank stores
            before the next rank's turn.
        dcp_rank: This rank, as a Python int or an int32 scalar on the host.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``col_offset`` is not a multiple of 4.
        ValueError: If ``dcp_size`` or ``dcp_interleave`` is less than 1.
        ValueError: If ``dcp_size`` is 1 and ``dcp_rank`` is not the int
            ``0``.
        ValueError: If ``dcp_rank`` is an int outside ``[0, dcp_size)``.
        ValueError: If ``dcp_rank`` is a tensor other than an int32 scalar on
            the host.
    """
    if col_offset % 4:
        raise ValueError(f"col_offset {col_offset} is not a multiple of 4")
    op_name, cache_values = _pcp_row_op(
        "kv_cache.pcp_pack_rows.paged", kv_collection
    )
    values: MutableSequence[Value[Any]] = [
        output,
        row_offsets,
        *cache_values,
        layer_idx,
    ]
    parameters: dict[str, Any] = {"col_offset": col_offset}
    _decode_context_parallel_operands(
        op_name,
        parameters,
        values,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        dcp_rank=dcp_rank,
    )
    parameters.setdefault("dcp_size", dcp_size)
    parameters.setdefault("dcp_interleave", dcp_interleave)
    ops.inplace_custom(
        op_name,
        device=row_offsets.device,
        values=values,
        parameters=parameters,
    )


@_rejects_split_head_dims
def kv_cache_unpack_prefix_rows(
    gathered: TensorValue,
    row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    *,
    col_offset: int,
    dcp_size: int,
    dcp_interleave: int,
) -> None:
    """Writes a context-parallel group's gathered rows to a whole-context cache.

    Use it after each rank of a decode context-parallel (DCP) group packs its
    rows with :func:`kv_cache_pack_owned_rows` and the group all-gathers them,
    rank-major. The op writes each request's cached positions to
    ``kv_collection``, a cache outside any DCP group, so that one device holds
    every position.

    Row ``s * N + row_offsets[b] + j`` of ``gathered`` holds local slot ``j``
    of request ``b`` on rank ``s``, which is global position ``p`` of that
    request. The op writes the row, and its scales if the cache has them, to
    position ``p`` of request ``b``. It writes every ``p`` below the
    request's cache length in ``kv_collection``.

    Args:
        gathered: The uint8 gathered rows, ``[dcp_size * N, width]``. The row
            count must divide evenly by ``dcp_size``.
        row_offsets: The uint32 row offsets the ranks packed with,
            ``[batch + 1]``.
        kv_collection: The whole-context paged cache, with one head per row,
            written in place.
        layer_idx: The uint32 scalar on the host that selects the layer to
            write.
        col_offset: The first byte column of each packed row, a multiple of 4.
        dcp_size: The number of ranks in the DCP group.
        dcp_interleave: The number of consecutive positions a rank stores
            before the next rank's turn.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``col_offset`` is not a multiple of 4.
    """
    if col_offset % 4:
        raise ValueError(f"col_offset {col_offset} is not a multiple of 4")
    op_name, cache_values = _pcp_row_op(
        "kv_cache.pcp_unpack_rows.paged", kv_collection
    )
    ops.inplace_custom(
        op_name,
        device=row_offsets.device,
        values=[gathered, row_offsets, *cache_values, layer_idx],
        parameters={
            "col_offset": col_offset,
            "dcp_size": dcp_size,
            "dcp_interleave": dcp_interleave,
        },
    )


@_rejects_split_head_dims
def cross_attention_ragged(
    kv_params: KVCacheParams,
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    mask_variant: MHAMaskVariant,
    kv_input_row_offsets: TensorValue,
    q_max_seq_len: TensorValue,
    scale: float,
    local_window_size: int = -1,
    output_dtype: DType | None = None,
) -> TensorValue:
    """Computes cross attention provided the paged KV cache.

    Notably, this materializes the attention mask (dependent on MHAMaskVariant)
    within the kernel.
    `input` and `input_row_offsets` are used together to implement the ragged
    tensor.
    `input_row_offsets` indicates where each batch starts and ends in `input`

    attention, `kv_input_row_offsets` represents the KV sequence length.
    """
    input_rank_expected = 3
    if input.rank != input_rank_expected:
        raise ValueError(
            f"expected input of rank {input_rank_expected} but got {input.rank}"
        )

    if input.dtype != kv_params.dtype:
        raise ValueError(
            f"expected input to be dtype: {kv_params.dtype}, got {input.dtype}"
        )

    if layer_idx.dtype != DType.uint32:
        raise ValueError(f"expected uint32 layer_idx but got {layer_idx.dtype}")

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    _validate_argument_tensor(
        "q_max_seq_len",
        q_max_seq_len,
        dtype=DType.uint32,
        device=DeviceRef.CPU(),
    )

    parameters = _mha_parameters(
        mask_variant, local_window_size=local_window_size
    )

    return ops.inplace_custom(
        "attention.cross.ragged.paged",
        device=input.device,
        values=[
            input,
            input_row_offsets,
            # Plumb in the query max sequence length for cross attention.
            # For self attention this is the same as the KV max seq len stored
            # on the kv_collection, but that isn't the case for cross attention.
            q_max_seq_len,
            kv_input_row_offsets,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            layer_idx,
            # NOTE: The scale argument to flash attention is constrained to float32.
            ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=output_dtype if output_dtype is not None else input.dtype,
                shape=input.shape,
                device=input.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


@_rejects_split_head_dims
def kv_cache_ragged_radd(
    kv_params: KVCacheParams,
    a: TensorValue,
    kv_collection: PagedCacheValues,
    input_row_offsets: TensorValue,
    batch_offset: TensorValue,
    layer_idx: int,
) -> None:
    """This function adds a tensor to a slice of the KVCache, sliced on the batch dimension.

    This expects that the requests which should be sliced out are contiguous and
    in the front of the tensor, and we're only adding to the last requests in the batch.

    Args:
        kv_params: KVCacheParams object containing key-value cache parameters.
        a: The tensor to add to the KVCache.
        kv_collection: The KVCache collection to add to.
        input_row_offsets: The offsets of the input tensor.
        batch_offset: The batch to start applying the r-add to.
        layer_idx: The layer index to add to.
    """
    _check_rank(2, a=a)
    _check_rank(1, input_row_offsets=input_row_offsets)

    if kv_params.page_size is None:
        raise ValueError("Expected kv_params.page_size to be set")

    # slice input_row_offsets to the batch offset
    input_row_offsets = ops.slice_tensor(
        input_row_offsets,
        [(slice(batch_offset, None), Dim("input_row_offsets_slice_len"))],
    )

    ops.inplace_custom(
        "kv_cache.ragged.paged.radd",
        device=input_row_offsets.device,
        values=[
            a,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            input_row_offsets,
            batch_offset,
            ops.constant(layer_idx, DType.uint32, device=DeviceRef.CPU()),
        ],
    )


@_rejects_split_head_dims
def rms_norm_key_cache(
    kv_params: KVCacheParams,
    kv_collection: PagedCacheValues,
    gamma: TensorValue,
    epsilon: float | np.floating[Any],
    layer_idx: TensorValue,
    total_seq_len: Dim,
    input_row_offsets: TensorValue,
    weight_offset: float | np.floating[Any],
    rms_norm_cols: int | None = None,
    multiply_before_cast: bool = True,
    per_head_norm: bool = True,
) -> None:
    """Applies RMSNorm to the new entries in the KV cache.

    When ``per_head_norm`` is ``True`` (the default), RMSNorm is applied
    separately to each head. In this mode, ``gamma`` should have size
    ``[head_dim]`` and normalization occurs across the ``head_dim``
    dimensions within each head. The size of ``gamma`` sets how many
    dimensions are normalized, so a ``gamma`` of another size requires
    ``rms_norm_cols`` equal to that size to confirm the subset.

    When ``per_head_norm`` is ``False``, RMSNorm is applied per token
    across all heads. In this mode, ``gamma`` should have size
    ``[n_kv_heads * head_dim]`` and normalization occurs across all
    dimensions for each token.

    The KV cache collection itself isn't aware of the new cache entries
    until the cache length increment, which happens after the model
    forward, so ``input_row_offsets`` does this bookkeeping.

    Args:
        kv_params: The KV cache parameters.
        kv_collection: The paged KV cache holding the entries to
            normalize.
        gamma: The rank-1 RMSNorm weight, in the cache's dtype.
        epsilon: The epsilon added inside the normalization.
        layer_idx: The index of the layer being normalized.
        total_seq_len: The total sequence length of the ragged batch.
        input_row_offsets: The uint32 ragged offsets delimiting the new
            entries.
        weight_offset: The offset added to ``gamma`` before the multiply.
        rms_norm_cols: The number of columns to normalize. With
            ``per_head_norm``, required when ``gamma``'s size differs from
            ``head_dim``, and must equal that size.
        multiply_before_cast: Whether to multiply by ``gamma`` before
            casting back to the cache dtype. Defaults to ``True``.
        per_head_norm: Whether to normalize each head separately. Defaults
            to ``True``.

    Raises:
        ValueError: If ``gamma`` is not rank 1 or ``input_row_offsets`` is
            not uint32. This includes when, with ``per_head_norm``,
            ``gamma``'s size differs from ``head_dim`` and ``rms_norm_cols``
            is omitted or differs from that size.
        TypeError: If ``gamma``'s dtype differs from the cache's dtype.
    """
    gamma_rank_expected = 1
    if gamma.rank != gamma_rank_expected:
        raise ValueError(
            f"expected gamma of rank {gamma_rank_expected} but got {gamma.rank}"
        )

    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )

    if gamma.shape[0] != kv_params.head_dim and per_head_norm:
        if rms_norm_cols is None:
            raise ValueError(
                "Size of gamma doesn't match head_dim. Please pass"
                " rms_norm_cols explicitly if you intend to apply RMSNorm to"
                " only a subset of head dimensions"
            )
        elif rms_norm_cols != gamma.shape[0]:
            raise ValueError(
                f"expected gamma of size {rms_norm_cols} but got"
                f" {gamma.shape[0]}"
            )

    # TODO: Remove this check once FP8 KVCache is supported (KERN-2394).
    if gamma.dtype != kv_params.dtype:
        raise TypeError(
            f"expected gamma dtype {gamma.dtype} to match KV dtype"
            f" {kv_params.dtype}"
        )

    parameters: dict[str, int | float | str | DType | bool] = {
        "multiply_before_cast": multiply_before_cast,
        "per_head_norm": per_head_norm,
        "epsilon": float(epsilon),
        "weight_offset": float(weight_offset),
    }
    assert kv_params.page_size is not None

    ops.inplace_custom(
        "kv_cache.rms_norm.ragged.paged",
        device=input_row_offsets.device,
        values=[
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            gamma,
            layer_idx,
            ops.cast(TensorValue(total_seq_len), DType.uint32),
            input_row_offsets,
        ],
        parameters=parameters,
    )


@_rejects_split_head_dims
def rms_norm_value_cache(
    kv_params: KVCacheParams,
    kv_collection: PagedCacheValues,
    gamma: TensorValue,
    epsilon: float | np.floating[Any],
    layer_idx: TensorValue,
    total_seq_len: Dim,
    input_row_offsets: TensorValue,
    weight_offset: float | np.floating[Any],
    rms_norm_cols: int | None = None,
    multiply_before_cast: bool = True,
    per_head_norm: bool = True,
) -> None:
    """Applies RMSNorm in place to the _new_ entries in the value cache.

    Semantics match :func:`rms_norm_key_cache`, but updates the value tensor
    for the layer instead of the key tensor.
    """
    gamma_rank_expected = 1
    if gamma.rank != gamma_rank_expected:
        raise ValueError(
            f"expected gamma of rank {gamma_rank_expected} but got {gamma.rank}"
        )
    if input_row_offsets.dtype != DType.uint32:
        raise ValueError(
            "expected uint32 input_row_offsets but got"
            f" {input_row_offsets.dtype}"
        )
    if gamma.shape[0] != kv_params.head_dim and per_head_norm:
        if rms_norm_cols is None:
            raise ValueError(
                "Size of gamma doesn't match head_dim. Please pass"
                " rms_norm_cols explicitly if you intend to apply RMSNorm to"
                " only a subset of head dimensions"
            )
        elif rms_norm_cols != gamma.shape[0]:
            raise ValueError(
                f"expected gamma of size {rms_norm_cols} but got"
                f" {gamma.shape[0]}"
            )
    if gamma.dtype != kv_params.dtype:
        raise TypeError(
            f"expected gamma dtype {gamma.dtype} to match KV dtype"
            f" {kv_params.dtype}"
        )
    parameters: dict[str, int | float | str | DType | bool] = {
        "multiply_before_cast": multiply_before_cast,
        "per_head_norm": per_head_norm,
        "epsilon": float(epsilon),
        "weight_offset": float(weight_offset),
    }
    assert kv_params.page_size is not None
    ops.inplace_custom(
        "kv_cache.rms_norm_value_cache.ragged.paged",
        device=input_row_offsets.device,
        values=[
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            gamma,
            layer_idx,
            ops.cast(TensorValue(total_seq_len), DType.uint32),
            input_row_offsets,
        ],
        parameters=parameters,
    )


def moe_create_indices(
    topk_ids: TensorValue,
    num_local_experts: int,
    *,
    needs_scales_offset: bool = False,
) -> tuple[TensorValue, ...]:
    """Groups routed token slots by expert for a grouped matmul.

    Sorts the slots of ``topk_ids`` by expert id so that each expert's
    slots are contiguous. Returns the maps between slot order and group
    order. Every expert in ``[0, num_local_experts)`` gets one group,
    including empty experts. When ``slots >= num_local_experts - 1``,
    groups are in ascending expert id order. When
    ``slots < num_local_experts - 1``, non-empty experts come first in
    ascending id order, empty experts follow in unspecified order, and the
    last expert stays in the last group. Slot order within each group is
    unspecified. Always read each group's expert from ``expert_ids[g]``.
    The op requires a GPU.

    Args:
        topk_ids: The int32 expert id of each routed slot, ``[slots]``. A
            slot whose id is outside ``[0, num_local_experts)`` joins no
            group.
        num_local_experts: The number of experts on this device.
        needs_scales_offset: Whether to also return each group's scale-tile
            offset. Defaults to ``False``.

    Returns:
        A tuple of the following tensors on the device of ``topk_ids``, in
        the order the op returns them:

        - token_expert_order: The uint32 slot indices in group order,
          ``[slots]``.
        - expert_start_indices: The uint32 start of each group in
          ``token_expert_order``, ``[num_local_experts + 1]``. The last entry
          is the number of slots that joined a group.
        - restore_token_order: The uint32 position of each slot in
          ``token_expert_order``, ``[slots]``. A slot that joins no group
          maps to ``slots``.
        - expert_ids: The int32 expert id of each group,
          ``[num_local_experts]``.
        - expert_usage_stats: The uint32 pair of the largest group's slot
          count and ``num_local_experts``, ``[2]``.
        - scales_offset: Returned only with ``needs_scales_offset``. The
          uint32 ``aligned_start // 128 - start // 128`` of each group,
          ``[num_local_experts]``, where ``start`` is the group's entry in
          ``expert_start_indices`` and ``aligned_start`` is its start when
          every group is padded to a multiple of 128 rows.

    The following example groups eight token assignments by expert, for
    eight experts on a GPU:

    .. Skipped without an NVIDIA or AMD GPU: the kernel has no CPU
       implementation, and Apple GPUs are untested. The ``start``/``end``
       pair also covers the invisible check, which reads this block's
       results.
    .. skip: start if(__import__("max.driver").driver.accelerator_count() == 0 or __import__("sys").platform == "darwin", reason="requires an NVIDIA or AMD GPU")

    .. code-block:: python

        import numpy as np
        from max.driver import Accelerator, Buffer
        from max.dtype import DType
        from max.engine import InferenceSession
        from max.graph import DeviceRef, Graph, TensorType
        from max.nn._graph_ops import moe_create_indices

        num_experts = 8
        topk_ids = np.array([3, 0, 3, 5, 0, 3, 7, 5], dtype=np.int32)

        with Graph(
            "moe_create_indices_example",
            input_types=(
                TensorType(
                    DType.int32, [len(topk_ids)], device=DeviceRef.GPU()
                ),
            ),
        ) as graph:
            outputs = moe_create_indices(
                graph.inputs[0].tensor, num_local_experts=num_experts
            )
            graph.output(*outputs)

        gpu = Accelerator()
        model = InferenceSession(devices=[gpu]).load(graph)
        outputs = model.execute(Buffer.from_numpy(topk_ids).to(gpu))
        (
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
        ) = (buffer.to_numpy() for buffer in outputs)
        # expert_start_indices is [0, 2, 2, 2, 5, 5, 7, 7, 8]: expert 0
        # owns positions 0-1, expert 3 owns 2-4, expert 5 owns 5-6, and
        # expert 7 owns position 7. expert_usage_stats is [3, 8].

    .. invisible-code-block: python

        assert token_expert_order.shape == (len(topk_ids),)
        assert token_expert_order.dtype == np.uint32
        assert restore_token_order.shape == (len(topk_ids),)
        assert restore_token_order.dtype == np.uint32
        assert expert_start_indices.shape == (num_experts + 1,)
        assert expert_start_indices.dtype == np.uint32
        assert expert_ids.shape == (num_experts,)
        assert expert_ids.dtype == np.int32
        assert expert_usage_stats.shape == (2,)
        assert expert_usage_stats.dtype == np.uint32

        counts = np.bincount(topk_ids, minlength=num_experts)
        np.testing.assert_array_equal(
            expert_start_indices, np.concatenate([[0], np.cumsum(counts)])
        )
        # Order within an expert's group is unspecified, so check the
        # expert that each reordered token maps to.
        np.testing.assert_array_equal(
            topk_ids[token_expert_order],
            np.repeat(np.arange(num_experts), counts),
        )
        np.testing.assert_array_equal(
            np.sort(token_expert_order), np.arange(len(topk_ids))
        )
        np.testing.assert_array_equal(
            token_expert_order[restore_token_order], np.arange(len(topk_ids))
        )
        np.testing.assert_array_equal(expert_ids, np.arange(num_experts))
        assert expert_usage_stats[0] == counts.max()
        assert expert_usage_stats[1] == num_experts

    .. skip: end
    """
    op_name = "moe.create.indices"
    if needs_scales_offset:
        op_name += ".with.scales.offset"

    out_types: list[Type[Any]] = [
        TensorType(
            dtype=DType.uint32,
            shape=[topk_ids.shape[0]],
            device=topk_ids.device,
        ),  # token_expert_order
        TensorType(
            dtype=DType.uint32,
            shape=[num_local_experts + 1],
            device=topk_ids.device,
        ),  # expert_start_indices
        TensorType(
            dtype=DType.uint32,
            shape=[topk_ids.shape[0]],
            device=topk_ids.device,
        ),  # restore_token_order
        TensorType(
            dtype=DType.int32,
            shape=[num_local_experts],
            device=topk_ids.device,
        ),  # expert_ids
        TensorType(
            dtype=DType.uint32, shape=[2], device=topk_ids.device
        ),  # expert_usage_stats
    ]

    if needs_scales_offset:
        out_types.append(
            TensorType(
                dtype=DType.uint32,
                shape=[num_local_experts],
                device=topk_ids.device,
            ),
        )

    results = ops.custom(
        op_name,
        device=topk_ids.device,
        values=[
            topk_ids,
        ],
        out_types=out_types,
    )

    return (
        results[0].tensor,
        results[1].tensor,
        results[2].tensor,
        results[3].tensor,
        results[4].tensor,
        *([results[5].tensor] if needs_scales_offset else []),
    )


def moe_finalize(
    down_projs: TensorValue,
    restore_token_order: TensorValue,
    router_weight: TensorValue,
    out_type: DType,
    valid_rows: TensorValue | None = None,
) -> TensorValue:
    """Combines each token's expert outputs into one weighted sum.

    For each token, reads its ``num_experts_per_token`` rows of
    ``down_projs`` through ``restore_token_order``. Scales each row by its
    ``router_weight`` and sums the rows in float32. Returns one row per
    token in ``out_type``. The op requires a GPU.

    Args:
        down_projs: The expert outputs in ``token_expert_order`` row order,
            ``[num_tokens * num_experts_per_token, hidden]``.
        restore_token_order: The uint32 row in ``down_projs`` of each
            token-major index ``token * num_experts_per_token + k``,
            ``[num_tokens * num_experts_per_token]``.
        router_weight: The routing weight of each token's ``k``-th expert,
            ``[num_tokens, num_experts_per_token]``.
        out_type: The dtype of the output.
        valid_rows: The uint32 count of leading rows of ``down_projs`` to
            read, ``[1]``. The op never reads a row at or past it, so that
            row may hold any value. Defaults to ``None``, which reads every
            row.

    Returns:
        The combined output of each token, ``[num_tokens, hidden]``, in
        ``out_type``.
    """
    seq_len = router_weight.shape[0]
    hidden = down_projs.shape[1]
    values = [down_projs, restore_token_order, router_weight]
    if valid_rows is not None:
        values.append(valid_rows)

    result = ops.custom(
        "moe.finalize" if valid_rows is None else "moe.finalize.bounded",
        device=down_projs.device,
        values=values,
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[seq_len, hidden],
                device=down_projs.device,
            )
        ],
    )
    return result[0].tensor


def _usage_stats_on(
    expert_usage_stats: TensorValue, device: DeviceRef, op_name: str
) -> TensorValue:
    """Returns ``expert_usage_stats`` on ``device``, moving it from the CPU.

    Raises:
        ValueError: If ``expert_usage_stats`` is on a device other than the CPU
            and ``device``.
    """
    if expert_usage_stats.device == device:
        return expert_usage_stats
    # This is a graph DeviceRef (``is_cpu()`` method) when building a Graph
    # and a driver Device (``is_host`` property) on the experimental-tensor
    # path.
    src_device = expert_usage_stats.device
    src_is_cpu = (
        src_device.is_cpu()
        if isinstance(src_device, DeviceRef)
        else src_device.is_host
    )
    if not src_is_cpu:
        raise ValueError(
            f"{op_name} expected expert_usage_stats to be host-resident (CPU)"
            f" or already on the compute device, but got {src_device} with"
            f" hidden_states on {device}; a device-to-device transfer of the"
            " expert-usage metadata is not supported."
        )
    return expert_usage_stats.to(device)


def moe_expert_ffn(
    hidden_states: TensorValue,
    w_gate_up: TensorValue,
    w_down: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats: TensorValue,
    *,
    activation: GatedActivation | None = None,
    interleaved: bool = False,
    gate_up_bias: TensorValue | None = None,
    down_bias: TensorValue | None = None,
    restore_token_order: TensorValue | None = None,
    router_weight: TensorValue | None = None,
    out_dtype: DType | None = None,
) -> TensorValue:
    """Runs the routed experts' gated FFN as one op.

    For each group of rows that :func:`moe_create_indices` assigns to expert
    ``e``, computes ``act(x @ w_gate_up[e].T + gate_up_bias[e]) @
    w_down[e].T + down_bias[e]``, where ``act`` is the gated activation of
    each ``(gate, up)`` pair. With ``restore_token_order`` and
    ``router_weight``, the op also combines each token's expert rows as
    :func:`moe_finalize` does. A backend with a fused expert FFN implements
    this op directly; the default kernel composes the grouped matmuls, the
    activation and the combine. The default kernel requires a GPU.

    Args:
        hidden_states: The activations in expert order,
            ``[total_rows, hidden]``.
        w_gate_up: The gate and up weights of each expert,
            ``[num_experts, 2 * moe_dim, hidden]``, with static feature
            dimensions.
        w_down: The down weights of each expert,
            ``[num_experts, hidden, moe_dim]``, with static feature
            dimensions. On an NVIDIA or AMD GPU, ``moe_dim`` must fill
            whole 16-byte vectors, since the stock activation kernel reads
            it in vectors: a multiple of 8 for bfloat16, or of 4 for
            float32. Another backend registers its own kernel for the op and
            checks its own limits when the op compiles.
        expert_start_indices: The uint32 start row of each group in
            ``hidden_states``, with one more entry than there are groups and
            a static length. Its last entry is the row count of
            ``hidden_states``, as :func:`moe_create_indices` writes it.
            Every row must belong to an active group: the op leaves the
            other rows' intermediate values unset, and with a combine it
            adds them to their tokens like any other row.
        expert_ids: The int32 expert of each group, ``-1`` for an idle group.
        expert_usage_stats: The uint32 pair of the largest group's row count
            and the number of active groups, ``[2]``, on the CPU or on the
            device of ``hidden_states``.
        activation: The gated activation, from its ``fused_activation`` and
            constants. Defaults to ``None``, which applies SiLU.
        interleaved: Whether each gate-up row interleaves the pairs,
            ``[gate_0, up_0, gate_1, up_1, ...]``, rather than
            ``[gate | up]``. Defaults to ``False``.
        gate_up_bias: The per-expert bias added before the activation,
            ``[num_experts, 2 * moe_dim]``, in the layout of ``w_gate_up``'s
            rows.
        down_bias: The per-expert bias of the down projection,
            ``[num_experts, hidden]``, which needs ``gate_up_bias``. The op
            adds it to every expert row. When each device computes a partial
            sum of the down projection, as under tensor parallelism, leave it
            out and add it after the all-reduce, so that it is added once.
        restore_token_order: As in :func:`moe_finalize`. Pass it together
            with ``router_weight`` to combine the expert rows per token.
        router_weight: As in :func:`moe_finalize`,
            ``[num_tokens, num_experts_per_token]``.
        out_dtype: The dtype of the combined output. Defaults to ``None``,
            which takes the dtype of ``hidden_states``. Without a combine,
            the output always takes that dtype.

    Returns:
        The expert outputs in expert order, ``[total_rows, hidden]``, or with
        a combine, one row per token, ``[num_tokens, hidden]``.

    Raises:
        ValueError: If an operand has the wrong rank, or the weights' shapes
            disagree with each other or with ``hidden_states``.
        ValueError: If the weights' dtypes differ from ``hidden_states``'s.
        ValueError: If, on an NVIDIA or AMD GPU, ``moe_dim`` doesn't fill
            whole 16-byte vectors.
        ValueError: If ``down_bias`` is given without ``gate_up_bias``, or
            only one of ``restore_token_order`` and ``router_weight`` is
            given.
        ValueError: If a bias's shape differs from the one given above, or
            its dtype isn't floating point.
        ValueError: If ``restore_token_order`` isn't rank-1 uint32, or
            ``router_weight`` isn't rank-2 floating point.
        ValueError: If ``out_dtype`` is set without a combine.
        ValueError: If ``activation`` sets ``gated_activation_fn``.
        ValueError: If an operand other than ``expert_usage_stats`` is on a
            device other than that of ``hidden_states``.
        ValueError: If ``expert_usage_stats`` is on a device other than the
            CPU and the device of ``hidden_states``.
    """
    if hidden_states.rank != 2:
        raise ValueError(
            f"hidden_states must be rank 2, got shape {hidden_states.shape}"
        )
    if w_gate_up.rank != 3 or w_down.rank != 3:
        raise ValueError(
            "w_gate_up and w_down must be rank 3, got shapes"
            f" {w_gate_up.shape} and {w_down.shape}"
        )
    if w_gate_up.dtype != hidden_states.dtype or (
        w_down.dtype != hidden_states.dtype
    ):
        raise ValueError(
            "w_gate_up and w_down must take the dtype of hidden_states"
            f" ({hidden_states.dtype}), got {w_gate_up.dtype} and"
            f" {w_down.dtype}"
        )
    hidden = w_down.shape[1]
    moe_dim = w_down.shape[2]
    if w_gate_up.shape[2] != hidden_states.shape[1] or (
        hidden != hidden_states.shape[1]
    ):
        raise ValueError(
            "the weights' hidden dimension must match hidden_states's,"
            f" {hidden_states.shape[1]}; got w_gate_up {w_gate_up.shape} and"
            f" w_down {w_down.shape}"
        )
    if w_gate_up.shape[1] != 2 * moe_dim or (
        w_gate_up.shape[0] != w_down.shape[0]
    ):
        raise ValueError(
            "w_gate_up must be [num_experts, 2 * moe_dim, hidden] for w_down"
            f" [num_experts, hidden, moe_dim]; got {w_gate_up.shape} and"
            f" {w_down.shape}"
        )
    # This mirrors the stock kernel's comptime assert on moe_dim, to raise a
    # readable error when the graph is built. NVIDIA and AMD GPUs have 128-bit
    # vectors; if that changes, change both checks.
    lanes = 16 // hidden_states.dtype.size_in_bytes
    if (
        accelerator_api() in ("cuda", "hip")
        and isinstance(moe_dim, StaticDim)
        and int(moe_dim) % lanes
    ):
        raise ValueError(
            f"moe_dim must be a multiple of {lanes} for {hidden_states.dtype},"
            f" the activation kernel's vector width; got {int(moe_dim)}"
        )
    num_experts = w_down.shape[0]
    on_device = {
        "hidden_states": hidden_states,
        "w_gate_up": w_gate_up,
        "w_down": w_down,
        "expert_start_indices": expert_start_indices,
        "expert_ids": expert_ids,
    }
    # The operands go in the order the registrations read them: the weights,
    # then the biases, then the routing, then the combine operands.
    values = [hidden_states, w_gate_up, w_down]
    combine: list[TensorValue] = []
    name = "moe.expert.ffn"
    out_rows = hidden_states.shape[0]

    if down_bias is not None and gate_up_bias is None:
        raise ValueError("down_bias needs gate_up_bias")
    bias_parameters: dict[str, bool] = {}
    if gate_up_bias is not None:
        biases = [("gate_up_bias", gate_up_bias, w_gate_up.shape[1])]
        if down_bias is not None:
            biases.append(("down_bias", down_bias, hidden))
        # The default kernel reads each bias row by expert and column without
        # a bounds check, so a bias of another shape would read out of bounds.
        for bias_name, bias, width in biases:
            if bias.rank != 2 or list(bias.shape) != [num_experts, width]:
                raise ValueError(
                    f"expected {bias_name} of shape [{num_experts}, {width}]"
                    f" but got {bias.shape}"
                )
            if not bias.dtype.is_float():
                raise ValueError(
                    f"expected floating point {bias_name}, was {bias.dtype}"
                )
            on_device[bias_name] = bias
        # Without a down bias, the gate-up bias stands in for it unread.
        values += [
            gate_up_bias,
            gate_up_bias if down_bias is None else down_bias,
        ]
        bias_parameters["has_down_bias"] = down_bias is not None
        name += ".bias"

    if (restore_token_order is None) != (router_weight is None):
        raise ValueError("pass restore_token_order and router_weight together")
    if restore_token_order is not None and router_weight is not None:
        _check_rank(1, restore_token_order=restore_token_order)
        _check_rank(2, router_weight=router_weight)
        _check_dtype(DType.uint32, restore_token_order=restore_token_order)
        if not router_weight.dtype.is_float():
            raise ValueError(
                "expected floating point router_weight, was"
                f" {router_weight.dtype}"
            )
        on_device["restore_token_order"] = restore_token_order
        on_device["router_weight"] = router_weight
        combine = [restore_token_order, router_weight]
        name += ".finalize"
        out_rows = router_weight.shape[0]
    elif out_dtype is not None:
        raise ValueError(
            "out_dtype needs restore_token_order and router_weight; without a"
            " combine the output takes the dtype of hidden_states"
        )

    assert_same_device(**on_device)
    parameters: dict[str, bool | int | float | str] = {
        "interleaved": interleaved,
        **(activation or GatedActivation()).kernel_parameters(),
        **bias_parameters,
    }
    expert_usage_stats = _usage_stats_on(
        expert_usage_stats, hidden_states.device, "moe_expert_ffn"
    )
    values += [expert_start_indices, expert_ids, expert_usage_stats, *combine]

    return ops.custom(
        name,
        device=hidden_states.device,
        values=values,
        out_types=[
            TensorType(
                dtype=out_dtype or hidden_states.dtype,
                shape=[out_rows, hidden],
                device=hidden_states.device,
            )
        ],
        parameters=parameters,
    )[0].tensor


def moe_create_indices_with_slots(
    topk_ids: TensorValue,
    slot_weights: TensorValue,
    num_groups: int,
    *,
    slot_stride: int,
    scale_rows: DimLike,
    expert_offset: int = 0,
    local_experts: int | None = None,
) -> tuple[TensorValue, ...]:
    """:func:`moe_create_indices` plus a slot-packed grouped GEMM's row maps.

    For a grouped GEMM over the routed slots sorted by group and packed, that
    reads its A-side scales from 128-row tiles per group (the layout of
    ``needs_scales_offset``). The maps it would otherwise derive from the
    CSR in the graph come out of the same kernel, with the same values.

    Expert ids are mapped to groups first: ``id - expert_offset`` when that
    is in ``[0, local_experts)``, else ``local_experts``. With
    ``num_groups == local_experts + 1`` that last group collects the slots
    of experts held on other devices (expert parallel), so every slot still
    gets order and restore entries.

    Args:
        topk_ids: ``[slots]`` int32 expert id of each routed slot.
        slot_weights: ``[slots]`` float32 routing weight of each slot.
        num_groups: Groups to bucket into, ``local_experts`` or one more.
        slot_stride: Slots per token (``n_experts_per_tok``).
        scale_rows: Length of ``scale_slot``, at least the aligned total of
            the group tiles; ``slots + 128 * num_groups`` always is, and so is
            ``128 * (ceil(slots / 128) + min(num_groups, slots))``.
        expert_offset: Global id of the first local expert.
        local_experts: Experts held locally; ``num_groups`` if ``None``.

    Returns:
        ``token_expert_order``, ``expert_start_indices``,
        ``restore_token_order`` (int32), ``expert_ids`` and
        ``expert_usage_stats`` as :func:`moe_create_indices`, then:

        - scales_offset: ``[num_groups]`` uint32, as ``needs_scales_offset``.
        - slot_token: ``[slots]`` int32, ``token_expert_order // slot_stride``.
        - slot_weight: ``[slots]`` float32,
          ``slot_weights[token_expert_order]``.
        - scale_slot: ``[scale_rows]`` int32, the sorted slot
          whose scales each scale row holds: row ``r`` of group ``g``'s tiles
          holds slot ``expert_start_indices[g] + r`` while ``r`` is below the
          group's count, and every other row holds slot 0.
    """
    if local_experts is None:
        local_experts = num_groups
    if num_groups not in (local_experts, local_experts + 1):
        raise ValueError(
            f"num_groups={num_groups} must be local_experts={local_experts}"
            " or one more"
        )
    if topk_ids.dtype != DType.int32 or slot_weights.dtype != DType.float32:
        raise ValueError(
            "expected int32 topk_ids and float32 slot_weights, got"
            f" {topk_ids.dtype} and {slot_weights.dtype}"
        )
    device = topk_ids.device
    slots = topk_ids.shape[0]

    def out(dtype: DType, length: Any) -> TensorType:
        return TensorType(dtype=dtype, shape=[length], device=device)

    results = ops.custom(
        "moe.create.indices.with.slots",
        device=device,
        values=[topk_ids, slot_weights],
        out_types=[
            out(DType.uint32, slots),  # token_expert_order
            out(DType.uint32, num_groups + 1),  # expert_start_indices
            out(DType.int32, slots),  # restore_token_order
            out(DType.int32, num_groups),  # expert_ids
            out(DType.uint32, 2),  # expert_usage_stats
            out(DType.uint32, num_groups),  # scales_offset
            out(DType.int32, slots),  # slot_token
            out(DType.float32, slots),  # slot_weight
            out(DType.int32, scale_rows),  # scale_slot
        ],
        parameters={
            "slot_stride": slot_stride,
            "expert_offset": expert_offset,
            "local_experts": local_experts,
        },
    )
    return tuple(r.tensor for r in results)


def moe_create_indices_packed(
    routing: TensorValue,
    top_k: int,
    *,
    expert_offset: int,
    local_experts: int,
) -> tuple[TensorValue, ...]:
    """Groups the slots of packed routing rows by local expert.

    Returns the outputs of :func:`moe_create_indices`, plus the routing
    weights, from the rows that :func:`moe_single_group_router_packed`
    writes. The op builds ``local_experts + 1`` groups. Slot
    ``t * top_k + j`` joins group ``id - expert_offset`` when that index is
    in ``[0, local_experts)``. Otherwise it joins the trailing group
    ``local_experts``, so the slots of experts on other devices sort last.
    Slots keep their slot order within a group. The op requires a GPU.

    Args:
        routing: The float32 routing rows, ``[tokens, 2 * top_k]``: each
            token's expert ids, then their weights. Each id is a whole number
            below ``2**24``.
        top_k: The number of experts per token.
        expert_offset: The global id of the first local expert.
        local_experts: The number of experts on this device.

    Returns:
        A tuple of tensors on the device of ``routing``, where ``groups`` is
        ``local_experts + 1`` and ``slots`` is ``tokens * top_k``:

        - token_expert_order: The uint32 slot indices in group order,
          ``[slots]``.
        - expert_start_indices: The uint32 start of each group in
          ``token_expert_order``, ``[groups + 1]``.
        - restore_token_order: The uint32 position of each slot in
          ``token_expert_order``, ``[slots]``.
        - expert_ids: The int32 local index of each group, ``[groups]``.
        - expert_usage_stats: The uint32 pair of the largest group's slot
          count and ``groups``, ``[2]``.
        - scales_offset: The uint32 scale-tile offset of each group,
          ``[groups]``, as :func:`moe_create_indices` computes it.
        - weights: The float32 weights copied from ``routing``,
          ``[tokens, top_k]``.

    Raises:
        ValueError: If ``routing`` is not float32.
        ValueError: If the second dimension of ``routing`` is not
            ``2 * top_k``.
    """
    if routing.dtype != DType.float32 or routing.shape[1] != 2 * top_k:
        raise ValueError(
            f"expected float32 routing of shape [tokens, {2 * top_k}], got"
            f" {routing.dtype} {routing.shape}"
        )
    device = routing.device
    tokens = routing.shape[0]
    slots = tokens * top_k
    groups = local_experts + 1

    def out(dtype: DType, *shape: Any) -> TensorType:
        return TensorType(dtype=dtype, shape=list(shape), device=device)

    results = ops.custom(
        "moe.create.indices.packed",
        device=device,
        values=[routing],
        out_types=[
            out(DType.uint32, slots),  # token_expert_order
            out(DType.uint32, groups + 1),  # expert_start_indices
            out(DType.uint32, slots),  # restore_token_order
            out(DType.int32, groups),  # expert_ids
            out(DType.uint32, 2),  # expert_usage_stats
            out(DType.uint32, groups),  # scales_offset
            out(DType.float32, tokens, top_k),  # weights
        ],
        parameters={
            "top_k": top_k,
            "expert_offset": expert_offset,
            "local_experts": local_experts,
        },
    )
    return tuple(r.tensor for r in results)


_ROUTED_TP_MAX_SLOTS = 1024
"""Routed slots (``tokens * top_k``) the routing kernel sorts in one CTA."""


def _routed_tp_max_blocks(
    tokens: int, tn: int, num_experts: int, top_k: int
) -> int:
    slots = tokens * top_k
    return min(slots, -(-slots // tn) + min(num_experts, slots))


def routed_experts_tp_workspace_bytes(
    max_tokens: int, *, num_experts: int, top_k: int, inter: int
) -> int:
    """Returns the workspace bytes :func:`routed_experts_tp` needs.

    The layout is the kernel's ``RoutedTpWorkspace``: the counters, then the
    routing tables, then the intermediate rows, sized for calls of at most
    ``max_tokens`` tokens. This mirrors ``RoutedTpWorkspace.bytes`` in
    ``nn/moe_routed_experts_tp.mojo``; a change to one changes the other.

    Args:
        max_tokens: The largest token count a call takes.
        num_experts: The experts the weights hold.
        top_k: Experts a token takes.
        inter: The intermediate width of one rank's slice of an expert.

    Returns:
        The size in bytes.
    """
    blocks = rows = 0
    for tn in (8, 16, 32):
        tokens = min(max_tokens, tn if tn < 32 else max_tokens)
        b = _routed_tp_max_blocks(tokens, tn, num_experts, top_k)
        blocks = max(blocks, b)
        rows = max(rows, tn * b)
    tables = (1 + blocks) * 128 + 4 * blocks + 8 * rows
    return -(-tables // 128) * 128 + 2 * inter * rows


def _routed_tp_weight_shapes(
    w_gate_up: TensorValue, w_down: TensorValue
) -> tuple[int, int, int]:
    """Validates the routed-expert weights and returns their sizes.

    Returns:
        ``(num_experts, hidden_size, inter)``.
    """
    _check_rank(3, w_gate_up=w_gate_up, w_down=w_down)
    _check_dtype(DType.bfloat16, w_gate_up=w_gate_up, w_down=w_down)
    _check_same_device(w_gate_up=w_gate_up, w_down=w_down)
    if not w_gate_up.device.is_gpu():
        raise ValueError(
            f"the routed TP experts run on GPU only, got {w_gate_up.device}"
        )
    for name, t in (("w_gate_up", w_gate_up), ("w_down", w_down)):
        if not all(isinstance(d, StaticDim) for d in t.shape):
            raise ValueError(f"expected a static {name} shape, got {t.shape}")
    num_experts, n1, hidden = (int(d) for d in w_gate_up.shape)
    inter = n1 // 2
    if list(w_down.shape) != [num_experts, hidden, inter]:
        raise ValueError(
            f"expected w_down [{num_experts}, {hidden}, {inter}] for w_gate_up"
            f" {w_gate_up.shape}, got {w_down.shape}"
        )
    if hidden % 256 != 0 or inter % 64 != 0:
        raise ValueError(
            "expected a hidden size that is a multiple of 256 and an"
            f" intermediate width that is a multiple of 64, got {hidden} and"
            f" {inter}"
        )
    return num_experts, hidden, inter


def routed_experts_tp(
    x: TensorValue,
    topk_ids: TensorValue,
    w_gate_up: TensorValue,
    w_down: TensorValue,
    workspace: BufferValue,
    *,
    max_tokens: int,
    swiglu_limit: float = 10.0,
) -> TensorValue:
    """Runs one tensor-parallel rank's routed experts at decode.

    Every rank holds every expert at a slice of its intermediate width, so
    each routed slot runs gate_up, the clamped SwiGLU (``gate`` clamped above
    at ``swiglu_limit``, ``up`` to ``[-swiglu_limit, swiglu_limit]``) and
    down on every rank, rounding to bfloat16 after gate_up, after the SiLU
    and after its product with ``up``. The op sorts the slots by expert
    itself, so no ``moe_create_indices`` runs before it, and reads the
    weights in the checkpoint layout. NVIDIA Blackwell (SM100) only.

    The op is for decode: at execution it refuses a step of more than
    ``max_tokens`` tokens or more than 1024 routed slots
    (``tokens * top_k``), so the model dispatches larger steps to another
    path by shape.

    Args:
        x: The token rows, bfloat16. Shape: ``[tokens, hidden_size]``.
        topk_ids: Each token's experts, int32. Shape: ``[tokens, top_k]``.
            The op skips a slot whose id is outside ``[0, num_experts)`` and
            leaves its output row unwritten, so a caller that sums the rows
            must mask such slots.
        w_gate_up: The gate and up projections, bfloat16. Shape:
            ``[num_experts, 2 * inter, hidden_size]``, the gate rows first.
        w_down: The down projection, bfloat16. Shape: ``[num_experts,
            hidden_size, inter]``.
        workspace: A uint8 scratch buffer of at least
            :func:`routed_experts_tp_workspace_bytes` bytes. It needs no
            initial value and keeps nothing between calls.
        max_tokens: The largest token count a call takes, at most
            ``1024 // top_k``.
        swiglu_limit: The SwiGLU clamp.

    Returns:
        One row a routed slot, before the routing weight, bfloat16. Shape:
        ``[tokens * top_k, hidden_size]``, row ``t * top_k + k`` for token
        ``t``'s ``k``-th expert.

    Raises:
        ValueError: If a dtype, rank, shape or device does not match.
    """
    num_experts, hidden, inter = _routed_tp_weight_shapes(w_gate_up, w_down)
    _check_rank(2, x=x, topk_ids=topk_ids)
    _check_rank(1, workspace=workspace)
    _check_dtype(DType.bfloat16, x=x)
    _check_dtype(DType.int32, topk_ids=topk_ids)
    _check_dtype(DType.uint8, workspace=workspace)
    _check_same_device(
        x=x, topk_ids=topk_ids, w_gate_up=w_gate_up, workspace=workspace
    )
    top_k_dim = topk_ids.shape[1]
    if not isinstance(top_k_dim, StaticDim):
        raise ValueError(f"expected a static top_k, got {topk_ids.shape}")
    top_k = int(top_k_dim)
    if x.shape[1] != hidden or topk_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"expected x [tokens, {hidden}] and topk_ids [tokens, {top_k}],"
            f" got {x.shape} and {topk_ids.shape}"
        )
    if max_tokens * top_k > _ROUTED_TP_MAX_SLOTS:
        raise ValueError(
            f"expected max_tokens * top_k <= {_ROUTED_TP_MAX_SLOTS}, got"
            f" {max_tokens} * {top_k}"
        )
    need = routed_experts_tp_workspace_bytes(
        max_tokens, num_experts=num_experts, top_k=top_k, inter=inter
    )
    if isinstance(workspace.shape[0], StaticDim) and (
        int(workspace.shape[0]) < need
    ):
        raise ValueError(
            f"expected a workspace of at least {need} bytes for {max_tokens}"
            f" tokens, got {workspace.shape}"
        )
    device = x.device
    return ops.inplace_custom(
        "moe.routed_experts_tp",
        device=device,
        values=[
            x,
            topk_ids,
            w_gate_up,
            w_down,
            workspace,
            ops.constant(swiglu_limit, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(DType.bfloat16, [x.shape[0] * top_k, hidden], device)
        ],
        parameters={
            "num_experts": num_experts,
            "top_k": top_k,
            "hidden": hidden,
            "inter": inter,
            "max_tokens": max_tokens,
        },
    )[0].tensor


def moe_router_group_limited(
    expert_scores: TensorValue,
    expert_bias: TensorValue,
    n_routed_experts: int,
    n_experts_per_tok: int,
    n_groups: int,
    topk_group: int,
    norm_weights: bool,
    routed_scaling_factor: float,
) -> tuple[TensorValue, TensorValue]:
    """Selects each token's experts with group-limited top-k routing.

    Returns the indices and weights of each token's ``n_experts_per_tok``
    experts. The op selects experts by score plus ``expert_bias``. It
    weights each selected expert by its unbiased score. With
    ``norm_weights``, it normalizes each token's weights to sum to 1. It
    then multiplies the weights by ``routed_scaling_factor``. The op
    requires a GPU.

    With ``n_groups > 1``, the op routes as DeepSeek-V3 does. It splits the
    experts into ``n_groups`` equal groups. It scores each group by the sum
    of its two highest biased scores and keeps the ``topk_group`` best
    groups. It then selects the experts from those groups. The group size
    must divide the GPU's warp width, and ``topk_group *
    n_experts_per_tok`` must be at most the warp width.

    With ``n_groups == 1``, the op selects from all experts and ignores
    ``topk_group``.

    Reference: https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L566

    Args:
        expert_scores: The score of each expert for each token,
            ``[num_tokens, n_routed_experts]``.
        expert_bias: The selection bias of each expert,
            ``[n_routed_experts]``.
        n_routed_experts: The total number of experts, divisible by
            ``n_groups``.
        n_experts_per_tok: The number of experts selected per token.
        n_groups: The number of expert groups.
        topk_group: The number of groups kept per token when
            ``n_groups > 1``.
        norm_weights: Whether to normalize each token's selected weights to
            sum to 1 before scaling.
        routed_scaling_factor: The factor multiplied into every weight after
            normalization.

    Returns:
        A tuple of the following tensors, in the order the op returns
        them:

        - expert_indices: The int32 indices of each token's routed experts,
          ``[num_tokens, n_experts_per_tok]``.
        - expert_weights: The weights of each token's routed experts, in the
          dtype of ``expert_scores``, ``[num_tokens, n_experts_per_tok]``.

    Raises:
        ValueError: If ``expert_bias`` is not rank 1.
        ValueError: If the length of ``expert_bias`` differs from
            ``expert_scores.shape[1]``.

    The following example routes each of four tokens to two of 16 experts
    on a GPU. The experts form four groups of four, and each token draws
    its experts from its two best groups:

    .. Skipped without an NVIDIA or AMD GPU: the kernel has no CPU
       implementation, and Apple GPUs are untested. The ``start``/``end``
       pair also covers the invisible check, which reads this block's
       results.
    .. skip: start if(__import__("max.driver").driver.accelerator_count() == 0 or __import__("sys").platform == "darwin", reason="requires an NVIDIA or AMD GPU")

    .. code-block:: python

        import numpy as np
        from max.driver import Accelerator, Buffer
        from max.dtype import DType
        from max.engine import InferenceSession
        from max.graph import DeviceRef, Graph, TensorType
        from max.nn._graph_ops import moe_router_group_limited

        num_tokens, n_routed_experts = 4, 16

        with Graph(
            "moe_router_group_limited_example",
            input_types=(
                TensorType(
                    DType.float32,
                    [num_tokens, n_routed_experts],
                    device=DeviceRef.GPU(),
                ),
                TensorType(
                    DType.float32, [n_routed_experts], device=DeviceRef.GPU()
                ),
            ),
        ) as graph:
            expert_scores, expert_bias = (
                value.tensor for value in graph.inputs
            )
            expert_indices, expert_weights = moe_router_group_limited(
                expert_scores,
                expert_bias,
                n_routed_experts=n_routed_experts,
                n_experts_per_tok=2,
                n_groups=4,
                topk_group=2,
                norm_weights=True,
                routed_scaling_factor=2.5,
            )
            graph.output(expert_indices, expert_weights)

        rng = np.random.default_rng(0)
        # The router takes activated scores, such as sigmoid outputs.
        logits = rng.standard_normal((num_tokens, n_routed_experts))
        scores = (1 / (1 + np.exp(-logits))).astype(np.float32)
        bias = rng.uniform(-0.1, 0.1, n_routed_experts).astype(np.float32)

        gpu = Accelerator()
        model = InferenceSession(devices=[gpu]).load(graph)
        outputs = model.execute(
            Buffer.from_numpy(scores).to(gpu), Buffer.from_numpy(bias).to(gpu)
        )
        indices, weights = (buffer.to_numpy() for buffer in outputs)
        # indices and weights have shape (4, 2). Each token's two weights
        # sum to routed_scaling_factor (2.5).

    .. invisible-code-block: python

        assert indices.shape == (num_tokens, 2)
        assert indices.dtype == np.int32
        assert weights.shape == (num_tokens, 2)
        assert weights.dtype == np.float32

        # Rank groups by the sum of their top two biased scores, keep the
        # top two groups, then take the top two biased scores among them.
        # Weights are the unbiased scores, normalized, then scaled.
        biased = scores + bias
        grouped = biased.reshape(num_tokens, 4, 4)
        group_scores = np.sort(grouped, axis=-1)[..., -2:].sum(axis=-1)
        top_groups = np.argsort(-group_scores, axis=-1)[:, :2]
        group_of_expert = np.arange(n_routed_experts) // 4
        allowed = (group_of_expert[None, None, :] == top_groups[..., None])
        candidates = np.where(allowed.any(axis=1), biased, -np.inf)
        expected_indices = np.sort(
            np.argsort(-candidates, axis=-1)[:, :2], axis=-1
        )
        expected_weights = np.take_along_axis(scores, expected_indices, -1)
        expected_weights = (
            2.5 * expected_weights / expected_weights.sum(-1, keepdims=True)
        )

        # Sort by expert index, since the kernel's slot order is unspecified.
        order = np.argsort(indices, axis=-1)
        np.testing.assert_array_equal(
            np.take_along_axis(indices, order, -1), expected_indices
        )
        np.testing.assert_allclose(
            np.take_along_axis(weights, order, -1),
            expected_weights,
            rtol=1e-5,
            atol=1e-6,
        )

    .. skip: end
    """
    if expert_bias.rank != 1:
        raise ValueError(
            f"expected expert_bias of rank 1 but got {expert_bias.rank}"
        )
    if expert_bias.shape[0] != expert_scores.shape[1]:
        raise ValueError(
            "expected expert_bias of shape [num_experts] but got"
            f" {expert_bias.shape}"
        )

    if n_groups == 1:
        parameters: dict[str, int | str | DType | bool] = {
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "norm_weights": norm_weights,
        }
        op_name = "moe.single.group.router"
    else:
        parameters = {
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "n_groups": n_groups,
            "topk_group": topk_group,
            "norm_weights": norm_weights,
        }
        op_name = "moe.router.group.limited"

    results = ops.custom(
        op_name,
        device=expert_scores.device,
        values=[
            expert_scores,
            expert_bias,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=[expert_scores.shape[0], n_experts_per_tok],
                device=expert_scores.device,
            ),  # expert_indices
            TensorType(
                dtype=expert_scores.dtype,
                shape=[expert_scores.shape[0], n_experts_per_tok],
                device=expert_scores.device,
            ),  # expert_weights
        ],
        parameters=parameters,
    )

    return (results[0].tensor, results[1].tensor)


def moe_router_softmax_single_group(
    expert_logits: TensorValue,
    expert_bias: TensorValue,
    n_routed_experts: int,
    n_experts_per_tok: int,
    norm_weights: bool,
    routed_scaling_factor: float,
) -> tuple[TensorValue, TensorValue]:
    """Softmaxes each token's logits and selects its top-k experts.

    Equal to :func:`moe_router_group_limited` with ``n_groups=1`` on
    ``softmax(expert_logits, axis=-1)``, computed in one launch: each token's
    warp softmaxes its row, then selects from it, so no softmax launch runs
    first. The row must be 128 wide. The op requires a GPU.

    Args:
        expert_logits: The logit of each expert for each token, float32,
            ``[num_tokens, 128]``.
        expert_bias: The selection bias of each expert, ``[128]``.
        n_routed_experts: The total number of experts, 128.
        n_experts_per_tok: The number of experts selected per token.
        norm_weights: Whether to normalize each token's selected weights to
            sum to 1 before scaling.
        routed_scaling_factor: The factor multiplied into every weight after
            normalization.

    Returns:
        The int32 expert indices and the float32 expert weights, each
        ``[num_tokens, n_experts_per_tok]``.

    Raises:
        ValueError: If ``expert_bias`` is not rank 1 or does not match the
            logits' expert count, or if the logits are not float32.
    """
    if expert_bias.rank != 1:
        raise ValueError(
            f"expected expert_bias of rank 1 but got {expert_bias.rank}"
        )
    if expert_bias.shape[0] != expert_logits.shape[1]:
        raise ValueError(
            "expected expert_bias of shape [num_experts] but got"
            f" {expert_bias.shape}"
        )
    if expert_logits.dtype != DType.float32:
        raise ValueError(
            f"expected float32 logits but got {expert_logits.dtype}"
        )

    results = ops.custom(
        "moe.single.group.router.softmax",
        device=expert_logits.device,
        values=[
            expert_logits,
            expert_bias,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=[expert_logits.shape[0], n_experts_per_tok],
                device=expert_logits.device,
            ),
            TensorType(
                dtype=expert_logits.dtype,
                shape=[expert_logits.shape[0], n_experts_per_tok],
                device=expert_logits.device,
            ),
        ],
        parameters={
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "norm_weights": norm_weights,
        },
    )
    return (results[0].tensor, results[1].tensor)


def moe_single_group_router_packed(
    expert_scores: TensorValue,
    expert_bias: TensorValue,
    n_routed_experts: int,
    n_experts_per_tok: int,
    routed_scaling_factor: float,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Selects each token's top-k experts and also returns packed routing rows.

    Returns the result of :func:`moe_router_group_limited` with
    ``n_groups == 1`` and ``norm_weights=True``. A third output packs each
    token's expert ids, cast to the dtype of ``expert_scores``, and then its
    weights into one row. :func:`moe_create_indices_packed` reads those rows
    when ``expert_scores`` is float32.

    Args:
        expert_scores: The score of each expert for each token,
            ``[num_tokens, n_routed_experts]``.
        expert_bias: The selection bias of each expert,
            ``[n_routed_experts]``.
        n_routed_experts: The total number of experts.
        n_experts_per_tok: The number of experts selected per token.
        routed_scaling_factor: The factor multiplied into every normalized
            weight.

    Returns:
        A tuple of the following tensors, in the order the op returns
        them:

        - expert_indices: The int32 indices of each token's routed experts,
          ``[num_tokens, n_experts_per_tok]``.
        - expert_weights: The weights of each token's routed experts, in the
          dtype of ``expert_scores``, ``[num_tokens, n_experts_per_tok]``.
        - packed: Each token's expert ids, then its weights, in the dtype of
          ``expert_scores``, ``[num_tokens, 2 * n_experts_per_tok]``.
    """
    tokens, device = expert_scores.shape[0], expert_scores.device
    results = ops.custom(
        "moe.single.group.router.packed",
        device=device,
        values=[
            expert_scores,
            expert_bias,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(DType.int32, [tokens, n_experts_per_tok], device),
            TensorType(
                expert_scores.dtype, [tokens, n_experts_per_tok], device
            ),
            TensorType(
                expert_scores.dtype, [tokens, 2 * n_experts_per_tok], device
            ),
        ],
        parameters={
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "norm_weights": True,
        },
    )
    return (results[0].tensor, results[1].tensor, results[2].tensor)


def moe_router_image_bias(
    expert_scores: TensorValue,
    expert_bias: TensorValue,
    image_bias: TensorValue,
    token_ids: TensorValue,
    image_token_id: int,
    n_routed_experts: int,
    n_experts_per_tok: int,
    routed_scaling_factor: float,
) -> tuple[TensorValue, TensorValue]:
    """Routes tokens with a selection bias that depends on the token id.

    Selects ``n_experts_per_tok`` experts for each token by score plus
    bias, where the bias is ``image_bias`` for tokens whose id is
    ``image_token_id`` and ``expert_bias`` for the rest. The weights are the
    unbiased scores of the selected experts, normalized to sum to 1 (a token
    whose selected scores are all zero keeps zero weights), then scaled by
    ``routed_scaling_factor``. Runs one GPU kernel.

    Args:
        expert_scores: The scores for each expert for each token. Shape:
            ``[num_tokens, n_routed_experts]``.
        expert_bias: The selection bias of the other tokens. Shape:
            ``[n_routed_experts]``.
        image_bias: The selection bias of the image tokens. Shape:
            ``[n_routed_experts]``.
        token_ids: The token ids. Shape: ``[num_tokens]``.
        image_token_id: The id that marks an image token.
        n_routed_experts: The total number of experts.
        n_experts_per_tok: The number of experts selected per token.
        routed_scaling_factor: The scalar multiplied into every weight.

    Returns:
        A tuple of the routed experts' indices and weights, each of shape
        ``[num_tokens, n_experts_per_tok]``.

    Raises:
        ValueError: If a bias or the token ids do not match the scores'
            shape.
    """
    for name, bias in (
        ("expert_bias", expert_bias),
        ("image_bias", image_bias),
    ):
        if list(bias.shape) != [expert_scores.shape[1]]:
            raise ValueError(
                f"expected {name} of shape [{expert_scores.shape[1]}] but got"
                f" {bias.shape}"
            )
    if list(token_ids.shape) != [expert_scores.shape[0]]:
        raise ValueError(
            f"expected token_ids of shape [{expert_scores.shape[0]}] but got"
            f" {token_ids.shape}"
        )

    results = ops.custom(
        "moe.single.group.router.image.bias",
        device=expert_scores.device,
        values=[
            expert_scores,
            expert_bias,
            image_bias,
            token_ids,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=[expert_scores.shape[0], n_experts_per_tok],
                device=expert_scores.device,
            ),
            TensorType(
                dtype=expert_scores.dtype,
                shape=[expert_scores.shape[0], n_experts_per_tok],
                device=expert_scores.device,
            ),
        ],
        parameters={
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "norm_weights": True,
            "image_token_id": image_token_id,
        },
    )
    return (results[0].tensor, results[1].tensor)


def _moe_sigmoid_gemv_router_unsupported(
    n_routed_experts: int,
    n_experts_per_tok: int,
    hidden_size: int,
    warp_size: int,
    weight_dtype: DType = DType.float32,
) -> str | None:
    """Returns why the fused sigmoid GEMV router can't run a shape, or None.

    The router runs one warp per token, whose lanes each hold
    ``n_routed_experts / warp_size`` experts, at most 32, and write one
    selected expert each. The gate GEMV reads ``hidden_size`` in 4-wide
    vectors and stages a slice of it for 32 rows in shared memory, which must
    fit in 48 KiB.

    Args:
        n_routed_experts: The number of routed experts.
        n_experts_per_tok: The number of experts selected per token.
        hidden_size: The gate GEMV's reduction length.
        warp_size: The target's warp width (32 on NVIDIA, 64 on AMD).
        weight_dtype: The gate weight's dtype, which the GEMV stages in.

    Returns:
        A description of the first unsupported dimension, or None if the
        kernel supports the shape.
    """
    if (
        n_routed_experts <= 0
        or n_routed_experts % warp_size
        or n_routed_experts > 1024
    ):
        return (
            f"n_routed_experts must be a positive multiple of {warp_size} and"
            f" fit in one block (<= 1024) but got {n_routed_experts}"
        )
    if n_experts_per_tok <= 0 or n_experts_per_tok > warp_size:
        return (
            f"n_experts_per_tok must be in [1, {warp_size}] but got"
            f" {n_experts_per_tok}"
        )
    if hidden_size % 4:
        return f"hidden_size must be a multiple of 4 but got {hidden_size}"
    # Mirrors the kernel's split count: the most splits, up to 16, that keep
    # each slice a whole number of 4-wide vectors.
    num_splits = next(n for n in (16, 8, 4, 2, 1) if hidden_size % (4 * n) == 0)
    smem_bytes = (
        32 * (hidden_size // num_splits + 4) * weight_dtype.size_in_bytes
    )
    if smem_bytes > 48 * 1024:
        return (
            f"hidden_size {hidden_size} needs {smem_bytes} bytes of shared"
            " memory per block, over the 48 KiB limit"
        )
    return None


def _moe_sigmoid_gemv_router(
    hidden_states: TensorValue,
    gate_weight: TensorValue,
    expert_bias: TensorValue,
    n_experts_per_tok: int,
    norm_weights: bool,
    routed_scaling_factor: float,
    scores_dtype: DType | None = None,
) -> tuple[TensorValue, TensorValue]:
    """Computes a sigmoid router gate and selects each token's top-k experts.

    Returns the result of :func:`moe_router_group_limited` with
    ``n_groups == 1`` on the scores
    ``sigmoid(hidden_states.cast(gate_weight.dtype) @ gate_weight.T)``. The
    gate projection accumulates in ``scores_dtype``.

    The op requires an NVIDIA or AMD GPU. In the limits below, the warp
    width ``W`` is 32 on NVIDIA GPUs and 64 on AMD GPUs. The router runs one
    warp per token, each lane holding ``n_routed_experts / W`` experts, at
    most 32. ``n_routed_experts`` must be a multiple of ``W`` and at most
    1024. ``hidden_size`` must be a multiple of 4.

    Args:
        hidden_states: The floating-point token hidden states,
            ``[num_tokens, hidden_size]``.
        gate_weight: The floating-point router weight,
            ``[n_routed_experts, hidden_size]``.
        expert_bias: The selection bias of each expert,
            ``[n_routed_experts]``. It affects which experts the op selects,
            and not their weights.
        n_experts_per_tok: The number of experts selected per token, from 1
            to ``W``.
        norm_weights: Whether to normalize the selected weights to sum to 1
            before scaling.
        routed_scaling_factor: The factor multiplied into every weight.
        scores_dtype: The dtype of the scores and weights, and the dtype the
            gate projection accumulates in: ``gate_weight.dtype`` or
            ``float32``. Defaults to ``None``, which selects
            ``gate_weight.dtype``.

    Returns:
        A tuple of the following tensors, in the order the op returns
        them:

        - expert_indices: The int32 indices of each token's routed experts,
          ``[num_tokens, n_experts_per_tok]``.
        - expert_weights: The weights of each token's routed experts, in
          ``scores_dtype``, ``[num_tokens, n_experts_per_tok]``.

    Raises:
        ValueError: If ``hidden_states`` is not on an NVIDIA or AMD GPU.
        ValueError: If ``hidden_states`` or ``gate_weight`` is not rank 2.
        ValueError: If ``hidden_states`` or ``gate_weight`` is not floating
            point.
        ValueError: If the hidden sizes of the inputs differ.
        ValueError: If ``expert_bias`` is not ``[n_routed_experts]``.
        ValueError: If ``scores_dtype`` is neither ``gate_weight.dtype`` nor
            ``float32``.
        ValueError: If ``n_routed_experts`` is not a multiple of ``W`` or
            exceeds 1024.
        ValueError: If ``n_experts_per_tok`` is outside ``[1, W]``.
        ValueError: If ``ceil(n_routed_experts * n_experts_per_tok / W**2) *
            n_experts_per_tok`` exceeds ``W``.
        ValueError: If ``hidden_size`` is not a multiple of 4.
        ValueError: If the gate projection's slice of ``hidden_size`` needs
            more than 48 KiB of shared memory.
    """
    device = DeviceRef.from_device(hidden_states.device)
    if not device.is_gpu() or _is_apple_gpu():
        raise ValueError(
            "moe_sigmoid_gemv_router is only supported on NVIDIA and AMD GPUs"
        )
    if gate_weight.rank != 2 or hidden_states.rank != 2:
        raise ValueError(
            "expected rank-2 hidden_states and gate_weight but got"
            f" {hidden_states.rank} and {gate_weight.rank}"
        )
    if gate_weight.shape[1] != hidden_states.shape[1]:
        raise ValueError(
            "expected gate_weight of shape [n_routed_experts, hidden_size]"
            f" but got {gate_weight.shape}"
        )
    if expert_bias.rank != 1 or expert_bias.shape[0] != gate_weight.shape[0]:
        raise ValueError(
            "expected expert_bias of shape [n_routed_experts] but got"
            f" {expert_bias.shape}"
        )
    if not gate_weight.dtype.is_float() or not hidden_states.dtype.is_float():
        raise ValueError(
            "expected floating point hidden_states and gate_weight but got"
            f" {hidden_states.dtype} and {gate_weight.dtype}"
        )
    if scores_dtype is None:
        scores_dtype = gate_weight.dtype
    if scores_dtype not in (gate_weight.dtype, DType.float32):
        raise ValueError(
            "expected scores_dtype to be the gate weight's dtype or float32"
            f" but got {scores_dtype}"
        )

    # Check the kernel's shape limits here so an unsupported model fails at
    # graph construction instead of in the Mojo compiler.
    n_routed_experts = int(gate_weight.shape[0])
    reason = _moe_sigmoid_gemv_router_unsupported(
        n_routed_experts=n_routed_experts,
        n_experts_per_tok=n_experts_per_tok,
        hidden_size=int(gate_weight.shape[1]),
        warp_size=64 if _is_amd_gpu() else 32,
        weight_dtype=gate_weight.dtype,
    )
    if reason is not None:
        raise ValueError(reason)

    results = ops.custom(
        "moe.sigmoid.gemv.single.group.router",
        device=device,
        values=[
            hidden_states,
            gate_weight,
            expert_bias,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=[hidden_states.shape[0], n_experts_per_tok],
                device=device,
            ),  # expert_indices
            TensorType(
                dtype=scores_dtype,
                shape=[hidden_states.shape[0], n_experts_per_tok],
                device=device,
            ),  # expert_weights
        ],
        parameters={
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "norm_weights": norm_weights,
        },
    )

    return (results[0].tensor, results[1].tensor)


def _moe_sigmoid_gemv_group_limited_router_unsupported(
    n_routed_experts: int,
    n_experts_per_tok: int,
    n_groups: int,
    topk_group: int,
    hidden_size: int,
    warp_size: int,
    weight_dtype: DType,
) -> str | None:
    """Returns why the fused group-limited router can't run a config, or None.

    One warp sorts each group and scores it by its top two experts, so a
    group holds at least two experts and the top-k, and divides the warp.
    Warp 0 then sorts the group scores and the kept groups' top-k
    candidates, so both counts are powers of two that fit one warp. The
    group scores, two per group, reuse the candidates' shared memory. The
    packed output holds expert ids as floats, which only float32 keeps exact
    for every expert count the kernel takes.

    Args:
        n_routed_experts: The number of routed experts.
        n_experts_per_tok: The number of experts selected per token.
        n_groups: The number of expert groups.
        topk_group: The number of groups kept per token.
        hidden_size: The gate GEMV's reduction length.
        warp_size: The target's warp width (32 on NVIDIA, 64 on AMD).
        weight_dtype: The gate weight's dtype.

    Returns:
        A description of the first unsupported parameter, or None if the
        kernel supports the configuration.
    """
    if weight_dtype != DType.float32:
        return (
            "the packed expert ids need a float32 gate weight but got"
            f" {weight_dtype}"
        )
    if n_groups <= 0 or n_routed_experts <= 0 or n_routed_experts % n_groups:
        return (
            f"{n_routed_experts} routed experts must split evenly into"
            f" {n_groups} groups"
        )
    group_size = n_routed_experts // n_groups
    if group_size < 2 or warp_size % group_size:
        return (
            f"a group of {group_size} experts must hold at least 2 and divide"
            f" the warp width of {warp_size}"
        )
    if not 0 < n_experts_per_tok <= group_size:
        return (
            f"n_experts_per_tok must be in [1, {group_size}], the group size,"
            f" but got {n_experts_per_tok}"
        )
    if not 0 < topk_group <= n_groups:
        return f"topk_group must be in [1, {n_groups}] but got {topk_group}"
    if n_groups & (n_groups - 1):
        return f"n_groups must be a power of two but got {n_groups}"
    candidates = topk_group * n_experts_per_tok
    if candidates > warp_size or candidates & (candidates - 1):
        return (
            f"topk_group {topk_group} x n_experts_per_tok {n_experts_per_tok}"
            f" candidates must be a power of two no wider than the warp width"
            f" of {warp_size}"
        )
    if 2 * n_groups > candidates:
        return (
            f"the {n_groups} groups' 2 scores each must fit the shared memory"
            f" of the {candidates} candidates"
        )
    num_warps = n_routed_experts // warp_size
    phase2_warps = -(-(num_warps * n_experts_per_tok) // warp_size)
    if phase2_warps * n_experts_per_tok > warp_size:
        return (
            f"{n_routed_experts} routed experts with n_experts_per_tok"
            f" {n_experts_per_tok} leaves"
            f" {phase2_warps * n_experts_per_tok} top-k survivors, which"
            f" exceeds the target's warp width of {warp_size}"
        )
    return _moe_sigmoid_gemv_router_unsupported(
        n_routed_experts=n_routed_experts,
        n_experts_per_tok=n_experts_per_tok,
        hidden_size=hidden_size,
        warp_size=warp_size,
        weight_dtype=weight_dtype,
    )


# The tensor-core gate GEMV of `moe.sigmoid.gemv.single.group.router` takes 8
# experts a block and splits the hidden size over 16 warps, 32 values a step
# (max/kernels/src/nn/moe.mojo).
_SIGMOID_GEMV_ROUTER_MMA_EXPERTS = 8
_SIGMOID_GEMV_ROUTER_MMA_HIDDEN = 512


def moe_sigmoid_gemv_router_supports(
    n_routed_experts: int,
    n_experts_per_tok: int,
    hidden_size: int,
    hidden_dtype: DType,
    weight_dtype: DType,
    scores_dtype: DType | None = None,
    *,
    tensor_cores: bool = False,
) -> bool:
    """Returns whether the host's GPU runs a routing config on the fused op.

    On an NVIDIA GPU, :func:`moe_sigmoid_gemv_router` computes the gate GEMV
    on tensor cores for bf16 hidden states and a bf16 gate with float32
    scores, when the expert count is a multiple of 8 and the hidden size a
    multiple of 512. It runs every other config it takes on a CUDA-core
    split-K GEMV.

    Args:
        n_routed_experts: The number of routed experts.
        n_experts_per_tok: The number of experts selected per token.
        hidden_size: The hidden states' width.
        hidden_dtype: The hidden states' dtype.
        weight_dtype: The gate weight's dtype.
        scores_dtype: The dtype of the scores and the routing weights.
            Defaults to ``weight_dtype``.
        tensor_cores: Whether to also require the tensor-core GEMV.

    Returns:
        True if :func:`moe_sigmoid_gemv_router` takes the config on the
        host's NVIDIA or AMD GPU and, with ``tensor_cores``, computes its
        gate GEMV on tensor cores.
    """
    if scores_dtype is None:
        scores_dtype = weight_dtype
    if (
        _is_apple_gpu()
        or not hidden_dtype.is_float()
        or not weight_dtype.is_float()
        or scores_dtype not in (weight_dtype, DType.float32)
        or _moe_sigmoid_gemv_router_unsupported(
            n_routed_experts=n_routed_experts,
            n_experts_per_tok=n_experts_per_tok,
            hidden_size=hidden_size,
            warp_size=64 if _is_amd_gpu() else 32,
            weight_dtype=weight_dtype,
        )
        is not None
    ):
        return False
    return not tensor_cores or (
        not _is_amd_gpu()
        and hidden_dtype == DType.bfloat16
        and weight_dtype == DType.bfloat16
        and scores_dtype == DType.float32
        and n_routed_experts % _SIGMOID_GEMV_ROUTER_MMA_EXPERTS == 0
        and hidden_size % _SIGMOID_GEMV_ROUTER_MMA_HIDDEN == 0
    )


def moe_sigmoid_gemv_group_limited_router_packed_supports(
    n_routed_experts: int,
    n_experts_per_tok: int,
    n_groups: int,
    topk_group: int,
    hidden_size: int,
    weight_dtype: DType,
) -> bool:
    """Returns whether the host's GPU runs a group-limited routing config.

    Args:
        n_routed_experts: The number of routed experts.
        n_experts_per_tok: The number of experts selected per token.
        n_groups: The number of expert groups.
        topk_group: The number of groups kept per token.
        hidden_size: The hidden states' width.
        weight_dtype: The gate weight's dtype.

    Returns:
        True if :func:`moe_sigmoid_gemv_group_limited_router_packed` takes
        the configuration on the host's NVIDIA or AMD GPU.
    """
    return (
        not _is_apple_gpu()
        and _moe_sigmoid_gemv_group_limited_router_unsupported(
            n_routed_experts=n_routed_experts,
            n_experts_per_tok=n_experts_per_tok,
            n_groups=n_groups,
            topk_group=topk_group,
            hidden_size=hidden_size,
            warp_size=64 if _is_amd_gpu() else 32,
            weight_dtype=weight_dtype,
        )
        is None
    )


def moe_sigmoid_gemv_group_limited_router_packed(
    hidden_states: TensorValue,
    gate_weight: TensorValue,
    expert_bias: TensorValue,
    n_experts_per_tok: int,
    n_groups: int,
    topk_group: int,
    norm_weights: bool,
    routed_scaling_factor: float,
) -> TensorValue:
    """Computes a sigmoid router gate and routes with group-limited top-k.

    Returns the result of :func:`moe_router_group_limited` on the scores
    ``sigmoid(hidden_states.cast(gate_weight.dtype) @ gate_weight.T)``. The
    op packs each token's expert ids and weights into one row, as
    :func:`moe_single_group_router_packed` packs them. The packed rows hold
    the expert ids as float32, so the gate weight must be float32. The gate
    projection accumulates in float32.

    The op requires an NVIDIA or AMD GPU. In the bounds below, the warp
    width is 32 on NVIDIA GPUs and 64 on AMD GPUs.

    Args:
        hidden_states: The token hidden states, ``[num_tokens, hidden_size]``.
        gate_weight: The float32 router weight,
            ``[n_routed_experts, hidden_size]``.
        expert_bias: The selection bias of each expert,
            ``[n_routed_experts]``. It affects which experts the op selects,
            and not their weights.
        n_experts_per_tok: The number of experts selected per token, from 1
            to the group size.
        n_groups: The number of expert groups, a power of two that divides
            ``n_routed_experts``. Each group holds at least 2 experts, and the
            group size divides the warp width.
        topk_group: The number of groups kept per token, from 1 to
            ``n_groups``. ``topk_group * n_experts_per_tok`` must be a power
            of two, at most the warp width, and at least ``2 * n_groups``.
        norm_weights: Whether to normalize the selected weights to sum to 1
            before scaling.
        routed_scaling_factor: The factor multiplied into every weight.

    Returns:
        Each token's expert ids, as float32, then their float32 weights,
        ``[num_tokens, 2 * n_experts_per_tok]``.

    Raises:
        ValueError: If ``hidden_states`` is not on an NVIDIA or AMD GPU.
        ValueError: If ``hidden_states`` or ``gate_weight`` is not rank 2.
        ValueError: If the hidden sizes of the inputs differ.
        ValueError: If ``expert_bias`` is not ``[n_routed_experts]``.
        ValueError: If ``gate_weight`` is not float32.
        ValueError: If ``n_groups``, ``topk_group``, or
            ``n_experts_per_tok`` breaks a bound above.
        ValueError: If the expert count, ``n_experts_per_tok``, or
            ``hidden_size`` breaks a limit of
            :func:`moe_sigmoid_gemv_router`.
    """
    device = DeviceRef.from_device(hidden_states.device)
    if not device.is_gpu() or _is_apple_gpu():
        raise ValueError(
            "moe_sigmoid_gemv_group_limited_router_packed is only supported"
            " on NVIDIA and AMD GPUs"
        )
    if gate_weight.rank != 2 or hidden_states.rank != 2:
        raise ValueError(
            "expected rank-2 hidden_states and gate_weight but got"
            f" {hidden_states.rank} and {gate_weight.rank}"
        )
    if gate_weight.shape[1] != hidden_states.shape[1]:
        raise ValueError(
            "expected gate_weight of shape [n_routed_experts, hidden_size]"
            f" but got {gate_weight.shape}"
        )
    if expert_bias.rank != 1 or expert_bias.shape[0] != gate_weight.shape[0]:
        raise ValueError(
            "expected expert_bias of shape [n_routed_experts] but got"
            f" {expert_bias.shape}"
        )
    n_routed_experts = int(gate_weight.shape[0])
    reason = _moe_sigmoid_gemv_group_limited_router_unsupported(
        n_routed_experts=n_routed_experts,
        n_experts_per_tok=n_experts_per_tok,
        n_groups=n_groups,
        topk_group=topk_group,
        hidden_size=int(gate_weight.shape[1]),
        warp_size=64 if _is_amd_gpu() else 32,
        weight_dtype=gate_weight.dtype,
    )
    if reason is not None:
        raise ValueError(reason)

    tokens = hidden_states.shape[0]
    results = ops.custom(
        "moe.sigmoid.gemv.group.limited.router.packed",
        device=device,
        values=[
            hidden_states,
            gate_weight,
            expert_bias,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(DType.int32, [tokens, n_experts_per_tok], device),
            TensorType(gate_weight.dtype, [tokens, n_experts_per_tok], device),
            TensorType(
                gate_weight.dtype, [tokens, 2 * n_experts_per_tok], device
            ),
        ],
        parameters={
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "n_groups": n_groups,
            "topk_group": topk_group,
            "norm_weights": norm_weights,
        },
    )
    return results[2].tensor


def moe_sink_gate_router(
    logits: TensorValue,
    expert_bias: TensorValue,
    global_scale: TensorValue,
    n_routed_experts: int,
    n_experts_per_tok: int,
    n_shared_experts: int,
    route_scale: float,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Fused sigmoid-gate MoE router with always-on sink experts.

    Sink experts are gated shared experts, not attention sinks.

    Selects the top ``n_experts_per_tok`` routed experts by
    ``sigmoid(logits) + expert_bias``, then softmax-normalizes the
    log-sigmoid of those experts' raw logits together with
    ``n_shared_experts`` always-selected sink logits, scaled by
    ``route_scale * global_scale``. This is the Inkling gate formula, run on
    the GPU as a single kernel (``moe.sink.gate.router``, implemented as
    ``sink_gate_router`` in Mojo).

    Args:
        logits: Raw (pre-sigmoid) gate logits, routed experts followed by
            sink experts, in any floating dtype. The kernel scores them in
            float32 and stores the weights in ``logits.dtype``. Shape:
            [num_tokens, at least n_routed_experts + n_shared_experts]; a
            wider row's tail is not read, so a gate weight padded for
            alignment needs no slice.
        expert_bias: Per-routed-expert selection bias. Shape: [n_routed_experts].
        global_scale: Scalar float32 output-scaling weight. Shape: [1].
        n_routed_experts: Total number of routed experts. Must be a positive
            multiple of the target's warp width, no greater than 1024: the
            kernel runs one thread per routed expert.
        n_experts_per_tok: Number of routed experts selected per token.
            Bounded jointly with ``n_routed_experts`` by the top-k's
            surviving candidates having to fit one warp, so the ceiling
            falls as the expert count rises: at a warp width of 32, 256
            experts admit up to 10 per token and 512 up to 8, while at 64
            the same 256 experts admit up to 32.
        n_shared_experts: Number of always-selected sink experts.
            ``n_experts_per_tok + n_shared_experts`` must be a power of two
            no greater than the target's warp width, since the two are
            jointly normalized by a single warp-level reduction.
        route_scale: Scalar output-scaling factor.

    Returns:
        A tuple of three tensors:
        - expert_ids: Selected routed-expert indices. Shape:
            [num_tokens, n_experts_per_tok].
        - expert_weights: Routing weight per selected routed expert. Shape:
            [num_tokens, n_experts_per_tok].
        - sink_weights: Routing weight per sink expert. Shape:
            [num_tokens, n_shared_experts].

    Raises:
        ValueError: If the routing shape is one the kernel cannot compile.
    """
    _check_rank(2, logits=logits)
    _check_rank(1, expert_bias=expert_bias, global_scale=global_scale)
    if not logits.dtype.is_float():
        raise ValueError(f"expected floating point logits, was {logits.dtype}")
    _check_dtype(DType.float32, global_scale=global_scale)

    # The kernel runs one thread per routed expert and normalizes the
    # selected-plus-sink weights with a single warp-level reduction, so both
    # counts are bounded by the target's warp width. Check here so an
    # unsupported checkpoint fails before the Mojo compiler sees it.
    warp_size = 64 if _is_amd_gpu() else 32
    if (
        n_routed_experts <= 0
        or n_routed_experts % warp_size
        or n_routed_experts > 1024
    ):
        raise ValueError(
            f"n_routed_experts must be a positive multiple of {warp_size} and"
            f" fit in one block (<= 1024) but got {n_routed_experts}"
        )
    k_total = n_experts_per_tok + n_shared_experts
    if k_total <= 0 or k_total & (k_total - 1) or k_total > warp_size:
        raise ValueError(
            "n_experts_per_tok + n_shared_experts must be a positive power of"
            f" two no greater than {warp_size} but got {n_experts_per_tok} +"
            f" {n_shared_experts} = {k_total}"
        )
    # The top-k reduces in phases, and warp 0 sorts the last round, so the
    # survivors of the round before it must fit one warp. Rules out shapes
    # like 1024/30/2 that clear the two bounds above.
    num_warps = n_routed_experts // warp_size
    phase2_warps = -(-(num_warps * n_experts_per_tok) // warp_size)
    if phase2_warps * n_experts_per_tok > warp_size:
        raise ValueError(
            f"{n_routed_experts} routed experts with n_experts_per_tok"
            f" {n_experts_per_tok} leaves"
            f" {phase2_warps * n_experts_per_tok} top-k survivors, which"
            f" exceeds the target's warp width of {warp_size}; lower"
            " n_experts_per_tok or n_routed_experts"
        )

    logits_width = logits.shape[1]
    if (
        not isinstance(logits_width, StaticDim)
        or int(logits_width) < n_routed_experts + n_shared_experts
    ):
        raise ValueError(
            "expected logits of shape [num_tokens, at least n_routed_experts +"
            f" n_shared_experts] but got {logits.shape}"
        )
    if expert_bias.shape[0] != n_routed_experts:
        raise ValueError(
            f"expected expert_bias of shape [{n_routed_experts}] but got"
            f" {expert_bias.shape}"
        )
    if global_scale.shape[0] != 1:
        raise ValueError(
            f"expected global_scale of shape [1] but got {global_scale.shape}"
        )

    results = ops.custom(
        "moe.sink.gate.router",
        device=logits.device,
        values=[
            logits,
            expert_bias,
            global_scale,
            ops.constant(route_scale, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=[logits.shape[0], n_experts_per_tok],
                device=logits.device,
            ),  # expert_ids
            TensorType(
                dtype=logits.dtype,
                shape=[logits.shape[0], n_experts_per_tok],
                device=logits.device,
            ),  # expert_weights
            TensorType(
                dtype=logits.dtype,
                shape=[logits.shape[0], n_shared_experts],
                device=logits.device,
            ),  # sink_weights
        ],
        parameters={
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "n_shared_experts": n_shared_experts,
        },
    )

    return (results[0].tensor, results[1].tensor, results[2].tensor)


def _stock_gpu_warp_size() -> int | None:
    """Returns the warp width of the stock GPU kernels on this host.

    Returns None when the accelerator is not an NVIDIA or AMD GPU, as on a
    CPU-only host or a backend that registers its own kernels.
    """
    api = accelerator_api()
    if api == "cuda":
        return 32
    if api == "hip":
        # Matches the HIP plugin's rule: gfx9 runs wave64, later wave32.
        arch = accelerator_architecture_name()
        return 64 if arch.startswith("gfx9") else 32
    return None


def _check_gpu_topk_router_shape(
    n_routed_experts: int, n_experts_per_tok: int
) -> None:
    """Raises if the stock GPU ``topk_router`` can't compile for the shape.

    Mirrors the ``comptime assert``s in ``topk_router`` and ``_block_top_k``,
    so a checkpoint the kernel can't route fails at graph build with the
    reason, not in the Mojo compiler.
    """
    warp_size = _stock_gpu_warp_size()
    if warp_size is None:
        return
    # One thread per expert, padded to whole warps, in one block.
    num_threads = -(-n_routed_experts // warp_size) * warp_size
    if num_threads > 1024:
        raise ValueError(
            "the GPU top-k router takes at most 1024 experts but got"
            f" {n_routed_experts}"
        )
    # Each warp keeps its top k, each warp of those survivors keeps its top
    # k again, and warp 0 sorts what remains, so that must fit one warp.
    num_warps = num_threads // warp_size
    survivors = -(-(num_warps * n_experts_per_tok) // warp_size) * (
        n_experts_per_tok
    )
    if survivors > warp_size:
        raise ValueError(
            f"the GPU top-k router can't select {n_experts_per_tok} of"
            f" {n_routed_experts} experts on {warp_size}-lane warps: its last"
            f" round would sort {survivors} survivors in one warp. It needs"
            " ceil(ceil(E / W) * k / W) * k <= W for E experts, top k and"
            " warp width W."
        )


def moe_topk_router(
    logits: TensorValue,
    n_experts_per_tok: int,
    scoring: Literal["softmax", "sigmoid"] = "softmax",
    norm_weights: bool = True,
    expert_bias: TensorValue | None = None,
    expert_scale: TensorValue | None = None,
    routed_scaling_factor: float = 1.0,
) -> tuple[TensorValue, TensorValue]:
    """Selects each token's top-k experts from its MoE gate logits.

    Scores the logits with a softmax over the experts or a sigmoid of each
    logit, selects the ``n_experts_per_tok`` experts with the largest
    ``score + expert_bias``, and weights each one by its score without the
    bias. With ``norm_weights``, the weights are divided by their sum, and a
    selection whose scores sum to 0 keeps zero weights. Each weight is then
    multiplied by its expert's ``expert_scale`` and by
    ``routed_scaling_factor``.

    The op computes in float32 and stores the weights in ``logits.dtype``, so
    a half-precision model keeps a float32 router without float32 tensors.
    It runs as ``moe.topk.router``, implemented as ``topk_router`` in Mojo.
    On an NVIDIA or AMD GPU, the stock kernel's shape limits are checked
    here: at most 1024 experts, and for ``E`` experts, top ``k`` and warp
    size ``W``, ``ceil(ceil(E / W) * k / W) * k <= W``. On 32-lane warps,
    512 experts allow at most a top 8 and 1024 a top 5; 64-lane wavefronts
    allow up to a top 16 at 1024 experts. Another backend registers its own
    kernel for the op and checks its own limits when the op compiles. Apple
    GPUs are not supported.

    Args:
        logits: Gate logits, in any floating dtype. Shape:
            [num_tokens, n_routed_experts], with a static expert count.
        n_experts_per_tok: Number of experts selected per token.
        scoring: ``"softmax"`` over each token's experts, or ``"sigmoid"`` of
            each logit.
        norm_weights: Whether to divide the selected weights by their sum
            before the scales.
        expert_bias: Per-expert bias added to the score for the selection
            only. Shape: [n_routed_experts]. Defaults to zeros.
        expert_scale: Per-expert scale multiplied into the weight of each
            selected expert. Shape: [n_routed_experts]. Defaults to ones.
        routed_scaling_factor: Scalar multiplied into every weight.

    Returns:
        A tuple of two tensors:
        - expert_ids: The selected experts, highest selection score first,
            ties to the lower expert. Shape: [num_tokens, n_experts_per_tok],
            int32.
        - expert_weights: The weight of each selected expert. Shape:
            [num_tokens, n_experts_per_tok], in ``logits.dtype``.

    Raises:
        ValueError: If an input has the wrong rank, dtype, shape or device,
            ``scoring`` or ``n_experts_per_tok`` is out of range, or the
            stock GPU kernel can't take the shape.
    """
    _check_rank(2, logits=logits)
    if not logits.dtype.is_float():
        raise ValueError(f"expected floating point logits, was {logits.dtype}")
    experts_dim = logits.shape[1]
    if not isinstance(experts_dim, StaticDim):
        raise ValueError(
            f"expected logits with a static expert count but got {logits.shape}"
        )
    n_routed_experts = int(experts_dim)
    if not 0 < n_experts_per_tok <= n_routed_experts:
        raise ValueError(
            f"n_experts_per_tok must be in [1, {n_routed_experts}] but got"
            f" {n_experts_per_tok}"
        )
    if scoring not in ("softmax", "sigmoid"):
        raise ValueError(
            f"scoring must be 'softmax' or 'sigmoid' but got {scoring!r}"
        )
    _check_gpu_topk_router_shape(n_routed_experts, n_experts_per_tok)

    def per_expert(
        name: str, value: TensorValue | None, fill: float
    ) -> TensorValue:
        if value is None:
            return ops.broadcast_to(
                ops.constant(fill, DType.float32, device=logits.device),
                [n_routed_experts],
            )
        if value.rank != 1 or value.shape[0] != n_routed_experts:
            raise ValueError(
                f"expected {name} of shape [{n_routed_experts}] but got"
                f" {value.shape}"
            )
        if not value.dtype.is_float():
            raise ValueError(
                f"expected floating point {name}, was {value.dtype}"
            )
        return value

    expert_bias = per_expert("expert_bias", expert_bias, 0.0)
    expert_scale = per_expert("expert_scale", expert_scale, 1.0)
    assert_same_device(
        logits=logits, expert_bias=expert_bias, expert_scale=expert_scale
    )

    results = ops.custom(
        "moe.topk.router",
        device=logits.device,
        values=[
            logits,
            expert_bias,
            expert_scale,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=[logits.shape[0], n_experts_per_tok],
                device=logits.device,
            ),  # expert_ids
            TensorType(
                dtype=logits.dtype,
                shape=[logits.shape[0], n_experts_per_tok],
                device=logits.device,
            ),  # expert_weights
        ],
        parameters={
            "n_routed_experts": n_routed_experts,
            "n_experts_per_tok": n_experts_per_tok,
            "scoring": scoring,
            "norm_weights": norm_weights,
        },
    )

    return (results[0].tensor, results[1].tensor)


_PRECISE_FP32_MAX_N = 256
"""The SM100 fp32 split-K GEMV's static-N cap.

``has_precise_f32_gemv`` in the SM100 dispatch keeps an fp32 ``transpose_b``
matmul on that GEMV only while the weight's leading dimension (the output
width) is this narrow; a wider one favors the tensor-core tile GEMM at every
row count, so a bounded precise route has no kernel to reach there.
"""
_PRECISE_FP32_MIN_K = 2048
"""That GEMV's static-K floor: below it the many-CTA launch does not pay."""
_PRECISE_FP32_K_ALIGN = 4
"""Its K alignment: the fp32 SIMD width the split-K lanes are cut by."""

MIXED_GEMV_EPILOGUE_MAX_M = 64
"""The last row count `mo.mixed.gemv.epilogue` launches its fused GEMV at.

It is the same 64 ``dispatch.mojo`` crosses an fp32 ``transpose_b`` matmul at:
up to it the matmul runs the split-K GEMV the fused launch reproduces, above it
the TF32 tile GEMM. A caller passes this to keep the op bit-identical to its
chain at every row count; the op carries the same number as
``_MIXED_GEMV_EPILOGUE_MAX_M`` in ``builtin_kernels/linalg.mojo``, which caps
any wider window it is handed.
"""

_ROUTER_GATE_MIXED_GEMV_MAX_M = 128
"""The row window `moe.router.gate.mixed.gemv` defaults to.

A caller that wants the op's own window stages no parameter at all, so the
graph keeps the IR it had before the window became a parameter; the number is
here only so a caller's own window can be compared against it.
"""


def _keeps_precise_fp32(n: int, k: int) -> bool:
    """Returns whether an fp32 ``transpose_b`` matmul of ``[n, k]`` is precise.

    ``has_precise_f32_gemv`` in the SM100 dispatch keeps that matmul on its
    IEEE-fp32 split-K GEMV only for a weight this narrow and a contraction
    this deep; every other shape runs the TF32 tile GEMM at every row count,
    so there is no fp32-precise kernel for a bounded precise route to reach.

    Args:
        n: The weight's leading dimension, which is the output width.
        k: The length of the contraction.
    """
    return (
        n <= _PRECISE_FP32_MAX_N
        and k >= _PRECISE_FP32_MIN_K
        and k % _PRECISE_FP32_K_ALIGN == 0
    )


def _router_gate_mixed_gemv(
    hidden_states: TensorValue,
    gate_weight: TensorValue,
    max_m: int = _ROUTER_GATE_MIXED_GEMV_MAX_M,
    precise_max_m: int = 0,
) -> TensorValue:
    """Computes float32 router logits from bfloat16 activations.

    Returns ``hidden_states @ gate_weight.T`` in float32, for a float32 or
    bfloat16 gate weight. The op requires a GPU.

    Up to ``max_m`` rows, the op reads the bfloat16 activations directly.
    Above that, a float32 gate casts the activations to float32 and runs a
    float32 matmul with TF32 enabled. A positive ``precise_max_m`` keeps
    IEEE float32 precision up to that row count.

    On an SM100 GPU, ``gate_weight`` must be ready before the graph runs: a
    graph constant or an initialized graph input. A gate weight that
    another op in the graph computes is unsupported.

    Args:
        hidden_states: The bfloat16 activations, ``[rows, hidden]``.
        gate_weight: The float32 or bfloat16 gate weight,
            ``[experts, hidden]``, with a static shape, on the device of
            ``hidden_states``.
        max_m: The largest row count that the op computes with its fused
            GEMV route. The cap is 64 rows on AMD GPUs and 128 rows on other
            GPUs. Defaults to ``128``, which keeps every GPU at its cap.
        precise_max_m: The largest row count at which a float32 gate keeps
            IEEE float32 precision above ``max_m`` rows. Defaults to ``0``,
            which leaves TF32 enabled at every row count above ``max_m``. A
            positive value requires an SM100 GPU, a value below 8704, at most
            256 experts, and a hidden size that is at least 2048 and a
            multiple of 4. A bfloat16 gate ignores it.

    Returns:
        The float32 logits, ``[rows, experts]``.

    Raises:
        ValueError: If either input is not rank 2.
        ValueError: If ``hidden_states`` is not bfloat16.
        ValueError: If ``gate_weight`` is neither float32 nor bfloat16.
        ValueError: If the inputs are on different devices.
        ValueError: If ``gate_weight`` has a dynamic shape.
        ValueError: If the hidden sizes of the inputs differ.
        ValueError: If ``precise_max_m`` is positive and the gate has more
            than 256 experts, or a hidden size below 2048 or not a multiple
            of 4.
    """
    # This docstring is also the public doc of
    # ``max.nn.kernels.router_gate_mixed_gemv``, which wraps this builder.
    _check_rank(2, hidden_states=hidden_states, gate_weight=gate_weight)
    _check_dtype(DType.bfloat16, hidden_states=hidden_states)
    if gate_weight.dtype not in (DType.float32, DType.bfloat16):
        raise ValueError(
            "expected gate_weight to have dtype float32 or bfloat16, was"
            f" {gate_weight.dtype}"
        )
    _check_same_device(hidden_states=hidden_states, gate_weight=gate_weight)

    n_dim = gate_weight.shape[0]
    k_dim = gate_weight.shape[1]
    # N/K are inferred from the static gate-weight layout inside the op, so the
    # shape must be known here (the op also asserts this at compile time).
    if not isinstance(n_dim, StaticDim) or not isinstance(k_dim, StaticDim):
        raise ValueError(
            "_router_gate_mixed_gemv requires a static gate-weight shape, got"
            f" {gate_weight.shape}"
        )
    if hidden_states.shape[1] != k_dim:
        raise ValueError(
            "hidden_states K must match gate_weight K, got"
            f" {hidden_states.shape[1]} and {k_dim}"
        )
    # Both parameters are the op's own defaults unless a caller asks for
    # something else, so a graph that asks for neither stages exactly what it
    # staged before either bound existed.
    parameters: dict[str, int] = {}
    if max_m != _ROUTER_GATE_MIXED_GEMV_MAX_M:
        parameters["max_m"] = max_m
    if precise_max_m > 0:
        # That route needs the SM100 fp32 split-K GEMV, whose shape gate a
        # mismatch would only fail deep inside the kernel compile.
        if not _keeps_precise_fp32(n_dim.dim, k_dim.dim):
            raise ValueError(
                "precise_max_m requires an IEEE-fp32 split-K GEMV shape (N at"
                f" most {_PRECISE_FP32_MAX_N}, K at least"
                f" {_PRECISE_FP32_MIN_K} and a multiple of"
                f" {_PRECISE_FP32_K_ALIGN}), got [{n_dim.dim}, {k_dim.dim}]"
            )
        parameters["precise_max_m"] = precise_max_m

    return ops.custom(
        "moe.router.gate.mixed.gemv",
        device=hidden_states.device,
        values=[hidden_states, gate_weight],
        parameters=parameters,
        out_types=[
            TensorType(
                dtype=DType.float32,
                shape=[hidden_states.shape[0], n_dim],
                device=hidden_states.device,
            )
        ],
    )[0].tensor


def _mixed_gemv_epilogue(
    hidden_states: TensorValue,
    weight: TensorValue,
    max_m: int = MIXED_GEMV_EPILOGUE_MAX_M,
) -> TensorValue:
    """Computes ``hidden_states @ weight.T`` from bfloat16 activations.

    Returns the float32 product of bfloat16 activations and a float32
    weight. The graph compiler fuses elementwise ops that consume the
    product, such as a chain of scales, into the op's output store. Like
    :func:`router_gate_mixed_gemv`, but with that fused output store. The op
    requires a GPU.

    On an SM100 GPU, ``weight`` must be ready before the graph runs: a graph
    constant or an initialized graph input. A weight that another op in the
    graph computes is unsupported.

    Args:
        hidden_states: The bfloat16 activations, ``[rows, hidden]``.
        weight: The float32 weight, ``[n, hidden]``, with a static shape, on
            the device of ``hidden_states``.
        max_m: The largest row count that the op computes with its fused
            GEMV route on an SM100 GPU, at most 64. Larger row counts, and
            every row count on other GPUs, cast the activations to float32
            and run a float32 matmul. Defaults to ``64``.

    Returns:
        The float32 product, ``[rows, n]``.

    Raises:
        ValueError: If either input is not rank 2.
        ValueError: If ``hidden_states`` is not bfloat16.
        ValueError: If ``weight`` is not float32.
        ValueError: If the inputs are on different devices.
        ValueError: If ``weight`` has a dynamic shape.
        ValueError: If the hidden sizes of the inputs differ.
    """
    _check_rank(2, hidden_states=hidden_states, weight=weight)
    _check_dtype(DType.bfloat16, hidden_states=hidden_states)
    _check_dtype(DType.float32, weight=weight)
    _check_same_device(hidden_states=hidden_states, weight=weight)

    n_dim = weight.shape[0]
    k_dim = weight.shape[1]
    # N/K are inferred from the static weight layout inside the op, so the
    # shape must be known here (the op also asserts this at compile time).
    if not isinstance(n_dim, StaticDim) or not isinstance(k_dim, StaticDim):
        raise ValueError(
            "_mixed_gemv_epilogue requires a static weight shape, got"
            f" {weight.shape}"
        )
    if hidden_states.shape[1] != k_dim:
        raise ValueError(
            "hidden_states K must match weight K, got"
            f" {hidden_states.shape[1]} and {k_dim}"
        )

    return ops.custom(
        "mo.mixed.gemv.epilogue",
        device=hidden_states.device,
        values=[hidden_states, weight],
        parameters={"max_m": max_m},
        out_types=[
            TensorType(
                dtype=DType.float32,
                shape=[hidden_states.shape[0], n_dim],
                device=hidden_states.device,
            )
        ],
    )[0].tensor


def smallm_streaming_matmul(a: TensorValue, b: TensorValue) -> TensorValue:
    """Computes bf16 ``a @ b^T`` with the MI355X small-M streaming kernel.

    The kernel reads ``b`` in a fragment-major layout that this op permutes
    in the graph with :func:`preshuffle_block_scaled_b`; for a weight ``b``
    the graph compiler runs that once, at model init. The streaming kernel
    serves ``M <= 32`` (its measured win band) and larger batches fall back
    to generic matmul dispatch over the row-major ``b`` at execute time, so
    the op is never worse than the dispatch it replaces. Callers emit this op
    explicitly for decode-band vocab projections; nothing routes here through
    generic matmul dispatch.
    """
    _check_rank(2, a=a, b=b)
    _check_dtype(DType.bfloat16, a=a, b=b)
    _check_same_device(a=a, b=b)

    n_dim, k_dim = b.shape
    if not isinstance(n_dim, StaticDim) or not isinstance(k_dim, StaticDim):
        raise ValueError(
            "smallm_streaming_matmul requires a static weight shape, got"
            f" {b.shape}"
        )
    if int(n_dim) % 16 != 0 or int(k_dim) % 256 != 0:
        raise ValueError(
            "smallm_streaming_matmul requires N % 16 == 0 and K % 256 == 0,"
            f" got [{n_dim}, {k_dim}]"
        )
    if a.shape[1] != k_dim:
        raise ValueError(
            f"activation K must match weight K, got {a.shape[1]} and {k_dim}"
        )
    b_shuffled = preshuffle_block_scaled_b(
        b.reshape([1, n_dim, k_dim])
    ).reshape([n_dim, k_dim])

    # The second output is a graph-managed workspace for the op's activation
    # shuffle (32 rows covers every streaming band; m > 32 falls back and
    # ignores it). Graph memory keeps captured launch pointers valid across
    # device-graph replays, unlike an execute-time transient allocation.
    return ops.custom(
        "matmul.smallm.streaming",
        device=a.device,
        values=[a, b_shuffled, b],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[a.shape[0], n_dim],
                device=a.device,
            ),
            TensorType(
                dtype=DType.bfloat16,
                shape=[32, k_dim],
                device=a.device,
            ),
        ],
    )[0].tensor


def moe_eplb_remap(
    router_idx: TensorValue,
    logcnt: TensorValue,
    log2phy: TensorValue,
    layer_idx: TensorValue,
    *,
    num_log: int,
    max_replicas: int,
    n_experts_per_tok: int,
    hash_decorrelate: bool = False,
) -> TensorValue:
    """Fused EPLB logical-to-physical id remap.

    One Mojo kernel caches the per-layer slice of logcnt and
    log2phy in shared memory and writes physical ids in one launch.

    The replica picker is deterministic position-mod
    (``r = (n*K + k) % logcnt[layer, log]``), bit-identical to the legacy
    chain when ``hash_decorrelate=False``. With ``hash_decorrelate=True``
    the flat position is xor-hashed with a Knuth multiplicative hash of the
    logical id before the modulo, breaking structured position-vs-cnt
    alignment without warp primitives.

    Args:
        router_idx: [num_tokens, n_experts_per_tok] int32 logical
            expert ids from the gate.
        logcnt: [num_moe_layers, num_log] int32 replica count per
            (layer, logical id).
        log2phy: [num_moe_layers, num_log, max_replicas] int32
            physical-id table.
        layer_idx: Rank-0 or rank-1 [1] int32 scalar tensor on the same
            device as router_idx. Rank-0 is reshaped to [1] to match
            the kernel signature.
        num_log: Number of logical experts (comptime).
        max_replicas: Maximum replicas per logical expert (comptime).
        n_experts_per_tok: Top-K experts per token (comptime). Must be a
            power of two.
        hash_decorrelate: If True, xor-hash position before the modulo.
            Defaults to False to preserve legacy routing distribution.

    Returns:
        [num_tokens, n_experts_per_tok] int32 physical expert ids.
    """
    _check_dtype(
        DType.int32,
        router_idx=router_idx,
        logcnt=logcnt,
        log2phy=log2phy,
        layer_idx=layer_idx,
    )
    _check_rank(2, router_idx=router_idx, logcnt=logcnt)
    _check_rank(3, log2phy=log2phy)

    if layer_idx.rank not in (0, 1):
        raise ValueError(
            f"expected layer_idx of rank 0 or 1 but got {layer_idx.rank}"
        )

    # Kernel expects rank-1 [1] — reshape rank-0 scalar without copy.
    if layer_idx.rank == 0:
        layer_idx = ops.reshape(layer_idx, [1])

    if router_idx.shape[1] != n_experts_per_tok:
        raise ValueError(
            "expected router_idx of shape [num_tokens, n_experts_per_tok], "
            f"got shape {router_idx.shape} with n_experts_per_tok="
            f"{n_experts_per_tok}"
        )

    if logcnt.shape[1] != num_log:
        raise ValueError(
            "expected logcnt of shape [num_moe_layers, num_log], "
            f"got shape {logcnt.shape} with num_log={num_log}"
        )

    if log2phy.shape[1] != num_log or log2phy.shape[2] != max_replicas:
        raise ValueError(
            "expected log2phy of shape "
            "[num_moe_layers, num_log, max_replicas], "
            f"got shape {log2phy.shape} with num_log={num_log}, "
            f"max_replicas={max_replicas}"
        )

    parameters: dict[str, bool | int | str | DType] = {
        "num_log": num_log,
        "max_replicas": max_replicas,
        "K": n_experts_per_tok,
        "hash_decorrelate": hash_decorrelate,
    }

    return ops.custom(
        "moe.eplb.remap",
        device=router_idx.device,
        values=[router_idx, logcnt, log2phy, layer_idx],
        out_types=[
            TensorType(
                dtype=DType.int32,
                shape=router_idx.shape,
                device=router_idx.device,
            ),
        ],
        parameters=parameters,
    )[0].tensor


def moe_router_single_group_eplb(
    expert_scores: TensorValue,
    expert_bias: TensorValue,
    logcnt: TensorValue,
    log2phy: TensorValue,
    layer_idx: TensorValue,
    *,
    n_routed_experts: int,
    n_experts_per_tok: int,
    norm_weights: bool,
    num_log: int,
    max_replicas: int,
    hash_decorrelate: bool,
    routed_scaling_factor: float,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Fused single-group MoE router + EPLB log->phy remap.

    Replaces the chained ``moe_router_group_limited`` (n_groups==1) →
    ``moe_eplb_remap`` for the single-group path. Returns physical
    expert ids, logical expert ids,
    and routing weights in one launch.
    """
    if expert_bias.rank != 1:
        raise ValueError(
            f"expected expert_bias of rank 1 but got {expert_bias.rank}"
        )
    if expert_bias.shape[0] != expert_scores.shape[1]:
        raise ValueError(
            f"expected expert_bias of shape [num_experts] but got {expert_bias.shape}"
        )

    _check_dtype(
        DType.int32, logcnt=logcnt, log2phy=log2phy, layer_idx=layer_idx
    )
    _check_rank(2, logcnt=logcnt)
    _check_rank(3, log2phy=log2phy)
    if layer_idx.rank == 0:
        layer_idx = ops.reshape(layer_idx, [1])
    if logcnt.shape[1] != num_log:
        raise ValueError(
            f"expected logcnt of shape [L, num_log], got {logcnt.shape} num_log={num_log}"
        )
    if log2phy.shape[1] != num_log or log2phy.shape[2] != max_replicas:
        raise ValueError(
            f"expected log2phy of shape [L, num_log, max_replicas], got {log2phy.shape}"
        )

    parameters: dict[str, int | str | DType | bool] = {
        "n_routed_experts": n_routed_experts,
        "n_experts_per_tok": n_experts_per_tok,
        "norm_weights": norm_weights,
        "num_log": num_log,
        "max_replicas": max_replicas,
        "hash_decorrelate": hash_decorrelate,
    }

    results = ops.custom(
        "moe.single.group.router.eplb",
        device=expert_scores.device,
        values=[
            expert_scores,
            expert_bias,
            logcnt,
            log2phy,
            layer_idx,
            ops.constant(
                routed_scaling_factor, DType.float32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(  # expert_indices_phy
                dtype=DType.int32,
                shape=[expert_scores.shape[0], n_experts_per_tok],
                device=expert_scores.device,
            ),
            TensorType(  # expert_indices_log
                dtype=DType.int32,
                shape=[expert_scores.shape[0], n_experts_per_tok],
                device=expert_scores.device,
            ),
            TensorType(  # expert_weights
                dtype=expert_scores.dtype,
                shape=[expert_scores.shape[0], n_experts_per_tok],
                device=expert_scores.device,
            ),
        ],
        parameters=parameters,
    )

    return (results[0].tensor, results[1].tensor, results[2].tensor)


def grouped_matmul_ragged(
    hidden_states: TensorValue,
    weight: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats: TensorValue,
) -> TensorValue:
    """Multiplies each group of rows by the weight of the group's expert.

    For each group ``g``, multiplies the rows of ``hidden_states`` from
    ``expert_start_indices[g]`` up to ``expert_start_indices[g + 1]`` by
    ``weight[expert_ids[g]].T``. :func:`moe_create_indices` returns the
    group tensors. The op requires a GPU.

    Args:
        hidden_states: The activations in group order, ``[total_tokens, K]``.
        weight: The expert weights, ``[num_experts, N, K]``.
        expert_start_indices: The uint32 start row of each group in
            ``hidden_states``, with one more entry than there are groups.
        expert_ids: The int32 expert id of each group, ``[num_experts]``.
        expert_usage_stats: The uint32 pair of the largest group's row count
            and the number of groups, ``[2]``, as :func:`moe_create_indices`
            returns it. It is on the CPU or on the device of
            ``hidden_states``. The op copies a CPU value to that device.

    Returns:
        The product, ``[total_tokens, N]``, in the dtype of
        ``hidden_states``.

    Raises:
        ValueError: If ``weight`` is not rank 3.
        ValueError: If ``hidden_states`` is not rank 2.
        ValueError: If the last dimension of ``weight`` differs from the last
            dimension of ``hidden_states``, or its first dimension differs
            from the length of ``expert_ids``.
        ValueError: If ``expert_usage_stats`` is on a device other than the
            CPU and the device of ``hidden_states``.

    The following example multiplies four groups of tokens by the
    weights of four experts on a GPU. The groups hold 3, 1, 2, and 2
    tokens and map to experts 2, 0, 3, and 1:

    .. Skipped without an NVIDIA or AMD GPU: the kernel has no CPU
       implementation, and Apple GPUs are untested. The ``start``/``end``
       pair also covers the invisible check, which reads this block's
       results.
    .. skip: start if(__import__("max.driver").driver.accelerator_count() == 0 or __import__("sys").platform == "darwin", reason="requires an NVIDIA or AMD GPU")

    .. code-block:: python

        import numpy as np
        from max.driver import Accelerator, Buffer
        from max.dtype import DType
        from max.engine import InferenceSession
        from max.graph import DeviceRef, Graph, TensorType
        from max.nn._graph_ops import grouped_matmul_ragged

        num_experts, total_tokens, in_features, out_features = 4, 8, 64, 32
        gpu = DeviceRef.GPU()

        with Graph(
            "grouped_matmul_ragged_example",
            input_types=(
                TensorType(
                    DType.float32, [total_tokens, in_features], device=gpu
                ),
                TensorType(
                    DType.float32,
                    [num_experts, out_features, in_features],
                    device=gpu,
                ),
                TensorType(DType.uint32, [num_experts + 1], device=gpu),
                TensorType(DType.int32, [num_experts], device=gpu),
                TensorType(DType.uint32, [2], device=DeviceRef.CPU()),
            ),
        ) as graph:
            (
                hidden_states,
                weight,
                expert_start_indices,
                expert_ids,
                expert_usage_stats,
            ) = (value.tensor for value in graph.inputs)
            # NumPy has no bfloat16, so cast at the graph boundary.
            output = grouped_matmul_ragged(
                hidden_states.cast(DType.bfloat16),
                weight.cast(DType.bfloat16),
                expert_start_indices,
                expert_ids,
                expert_usage_stats,
            )
            graph.output(output.cast(DType.float32))

        rng = np.random.default_rng(0)
        hidden = rng.uniform(-1, 1, (total_tokens, in_features))
        hidden = hidden.astype(np.float32)
        weights = rng.uniform(-1, 1, (num_experts, out_features, in_features))
        weights = weights.astype(np.float32)
        starts = np.array([0, 3, 4, 6, 8], dtype=np.uint32)
        ids = np.array([2, 0, 3, 1], dtype=np.int32)
        # [max tokens in any group, number of groups]
        usage = np.array([3, num_experts], dtype=np.uint32)

        gpu = Accelerator()
        model = InferenceSession(devices=[gpu]).load(graph)
        inputs = [
            Buffer.from_numpy(x).to(gpu) for x in (hidden, weights, starts, ids)
        ]
        # The usage stats stay on the host.
        inputs.append(Buffer.from_numpy(usage))
        result = model.execute(*inputs)[0].to_numpy()
        # result.shape is (8, 32): each token's row of its expert's output.

    .. invisible-code-block: python

        from max.driver import (
            bfloat16_as_uint16_to_float32,
            float32_to_bfloat16_as_uint16,
        )

        def round_to_bf16(x):
            return bfloat16_as_uint16_to_float32(
                float32_to_bfloat16_as_uint16(x.astype(np.float32))
            )

        assert output.dtype == DType.bfloat16
        assert result.shape == (total_tokens, out_features)
        assert result.dtype == np.float32

        # Each group computes group @ weight[expert].T.
        hidden_r = round_to_bf16(hidden).astype(np.float64)
        weights_r = round_to_bf16(weights).astype(np.float64)
        expected = np.empty((total_tokens, out_features))
        for group, expert in enumerate(ids):
            start, end = starts[group : group + 2]
            expected[start:end] = hidden_r[start:end] @ weights_r[expert].T
        np.testing.assert_allclose(result, expected, rtol=1e-2, atol=5e-2)

    .. skip: end
    """
    if weight.rank != 3:
        raise ValueError(f"expected weight of rank 3 but got {weight.rank}")

    if hidden_states.rank != 2:
        raise ValueError(
            f"expected hidden_states of rank 2 but got {hidden_states.rank}"
        )

    if (
        weight.shape[2] != hidden_states.shape[1]
        or weight.shape[0] != expert_ids.shape[0]
    ):
        raise ValueError(
            "expected weight is of shape [num_experts, *,"
            f" {hidden_states.shape[1]}] but got {weight.shape}"
        )

    expert_usage_stats = _usage_stats_on(
        expert_usage_stats, hidden_states.device, "grouped_matmul_ragged"
    )

    output = ops.custom(
        "matmul.grouped.ragged",
        device=hidden_states.device,
        values=[
            hidden_states,
            weight,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
        ],
        out_types=[
            TensorType(
                dtype=hidden_states.dtype,
                shape=[hidden_states.shape[0], weight.shape[1]],
                device=hidden_states.device,
            ),
        ],
    )[0].tensor

    return output


def grouped_dynamic_block_scaled_matmul_amd_swiglu_quant(
    hidden_states: TensorValue,
    weight: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    estimated_total_m: TensorValue | None = None,
    a_scales_max_padded_m: int = 0,
    decode_grid_m_cap: int = 0,
    decode_grid_m_rows: int = 0,
    out_scales_max_padded_m: int = 0,
    activation: GatedActivation | None = None,
) -> tuple[TensorValue, TensorValue]:
    """Performs a grouped MXFP8 matmul with SwiGLU and requantize fused in.

    Runs gemm1 of an MoE FFN and folds the gated activation plus the MXFP8
    requantize into its epilogue, so the activation leaves the kernel already
    quantized and no standalone activation kernel is needed. Because each
    (gate, up) pair collapses to one output value, the result carries half the
    matmul's N.

    Requires ``weight`` and ``b_scales`` sigma-permuted on N -- gate and up in
    adjacent columns -- since the epilogue pairs columns inside one lane's
    accumulator fragment. AMD preshuffled-B only.

    Args:
        hidden_states: MXFP8 activations, shape ``[total_tokens, K]``.
        weight: Sigma-permuted expert weights, ``[num_experts, N, K]``.
        a_scales: Activation E8M0 scales, ``[num_scale_rows, K/32]``.
        b_scales: Sigma-permuted weight E8M0 scales,
            ``[num_experts, N, K/32]``.
        expert_start_indices: Where each expert's tokens start.
        expert_ids: The expert ID for each group.
        expert_usage_stats_host: ``[max_tokens_per_expert,
            num_active_experts]``.
        estimated_total_m: Row-count estimate used to select the band.
        a_scales_max_padded_m: Nonzero when the INPUT A-scales already sit in
            the per-expert slot layout (the KS224 ``ep_wait`` fold): the
            build-time slot stride the producer wrote them at, so the
            standalone preshuffle is skipped.
        decode_grid_m_cap: Decode-band gate; 0 disables.
        decode_grid_m_rows: Rows grid.y must cover per expert at decode.
        out_scales_max_padded_m: Per-expert slot stride for the EMITTED
            scales. Nonzero writes the 4D slot layout that gemm2 consumes
            without a preshuffle; zero writes plain row-major. Distinct from
            ``a_scales_max_padded_m``, which describes the input.
        activation: The gated activation applied to each ``(gate, up)``
            pair: :class:`~max.nn.legacy.activation.GatedActivation`'s
            ``fused_activation`` with its ``alpha`` and ``limit``. Defaults to
            plain SiLU. It must not set ``gated_activation_fn``, which no
            kernel fuses.

    Returns:
        The MXFP8 activation ``[total_tokens, N/2]`` and its E8M0 block
        scales.
    """
    if weight.rank != 3:
        raise ValueError(f"expected weight of rank 3 but got {weight.rank}")
    if hidden_states.rank != 2:
        raise ValueError(
            f"expected hidden_states of rank 2 but got {hidden_states.rank}"
        )
    if (
        hidden_states.dtype != DType.float8_e4m3fn
        or weight.dtype != DType.float8_e4m3fn
    ):
        raise TypeError(
            "the fused SwiGLU+MXFP8 epilogue is MXFP8-only; hidden_states and"
            f" weight must be float8_e4m3fn but got {hidden_states.dtype},"
            f" {weight.dtype}"
        )
    if (a_scales.dtype != DType.float8_e8m0fnu) or (
        b_scales.dtype != DType.float8_e8m0fnu
    ):
        raise TypeError(
            "a_scales and b_scales must be float8_e8m0fnu but got"
            f" {a_scales.dtype}, {b_scales.dtype}"
        )
    if int(weight.shape[1]) % 2 != 0:
        raise ValueError(
            "the sigma-permuted gate/up weight must have even N but got"
            f" {weight.shape[1]}"
        )
    out_n = weight.shape[1] // 2

    if estimated_total_m is None:
        estimated_total_m_arg = ops.constant(
            0, dtype=DType.uint32, device=hidden_states.device
        )
    else:
        estimated_total_m_arg = estimated_total_m.cast(DType.uint32)

    # Same preshuffle-exactly-once rule as the unfused path: the preb kernel
    # reads A-scales in the 4D grouped layout, and `ep_wait` may already have
    # written them there.
    if a_scales_max_padded_m <= 0:
        a_scales = block_scaled_preshuffle_grouped_scale_4d(
            a_scales,
            expert_start_indices,
            expert_usage_stats_host[0].cast(DType.uint32),
            expert_usage_stats_host[1].cast(DType.uint32),
            num_experts=int(weight.shape[0]),
        )
        max_num_tokens_arg = expert_usage_stats_host[0]
    else:
        max_num_tokens_arg = ops.constant(
            a_scales_max_padded_m,
            dtype=expert_usage_stats_host.dtype,
            device=expert_usage_stats_host.device,
        )

    decode_grid_m_cap_arg = ops.constant(
        decode_grid_m_cap, dtype=DType.uint32, device=DeviceRef.CPU()
    )
    decode_grid_m_rows_arg = ops.constant(
        decode_grid_m_rows, dtype=DType.uint32, device=DeviceRef.CPU()
    )

    # The emitted scales are either one row per token (row-major) or a fixed
    # per-expert slot of `out_scales_max_padded_m` rows, which is what lets
    # gemm2 read them with no preshuffle.
    if out_scales_max_padded_m > 0:
        scales_rows: Dim = Dim(int(weight.shape[0])) * out_scales_max_padded_m
    else:
        scales_rows = hidden_states.shape[0]

    MXFP8_SF_VECTOR_SIZE = 32
    parameters: Mapping[str, bool | int | float | str | DType] = {
        # MXFP8 is one element per byte, so a lane always covers 32 bytes.
        "lane_bytes": 32,
        "scales_max_padded_m": out_scales_max_padded_m,
        **(activation or GatedActivation()).kernel_parameters(),
    }
    outputs = ops.custom(
        "matmul.grouped.block.scaled.amd.swiglu.quant",
        device=hidden_states.device,
        values=[
            hidden_states,
            weight,
            a_scales,
            b_scales,
            expert_start_indices,
            expert_ids,
            max_num_tokens_arg,
            expert_usage_stats_host[1],
            estimated_total_m_arg,
            decode_grid_m_cap_arg,
            decode_grid_m_rows_arg,
        ],
        out_types=[
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[hidden_states.shape[0], out_n],
                device=hidden_states.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[
                    scales_rows,
                    ceildiv(out_n, Dim(MXFP8_SF_VECTOR_SIZE)),
                ],
                device=hidden_states.device,
            ),
        ],
        parameters=parameters,
    )
    return outputs[0].tensor, outputs[1].tensor


def amd_mega_ffn_workspace_words(
    num_experts: int, max_rows: int, dispatch_rows: int, grids: int = 1
) -> int:
    """Returns the u32 words of an AMD MegaFFN persistent workspace.

    For each decode launch grid, one padded counter slot per possible 16-row
    block (each expert adds at most one partial block) and per workgroup of
    the launch (at most 1024); the decode kernel keeps its tail ticket
    cursors in the padding of the first slots, so a region holds nothing past
    them. Then the prefill MegaFFN's region, laid out the same way with a slot
    per 128-row block of the dispatch buffer (``mega_prefill_region_words`` in
    ``mega_ffn_amd_prefill.mojo``), plus its own two parity ticket words.

    Args:
        num_experts: Expert slots of the FFN.
        max_rows: The most rows the GPU can receive inside the MegaFFN's
            band.
        dispatch_rows: Rows of the dispatch buffer the FFN reads, its
            capacity at prefill.
        grids: The decode launch grids the op uses, each on its own counter
            region: 1 at MXFP8, 2 at MXFP4.

    Returns:
        The workspace length in ``uint32`` words.
    """
    pad = 32  # u32 words of a counter slot: mega_ffn_amd_decode.PAD
    blocks = num_experts + -(-max_rows // 16)
    prefill_blocks = num_experts + -(-dispatch_rows // 128)
    return grids * max(blocks, 1024) * pad + max(prefill_blocks, 1024) * pad + 2


def amd_mega_ffn_tp_scratch_bytes(
    num_experts: int, max_rows: int, moe_dim: int
) -> int:
    """Returns the act scratch bytes of a tensor-parallel A8W4 decode MegaFFN.

    One fragment-layout block of 16 rows per possible block: each expert
    with rows adds at most one partial block.

    Args:
        num_experts: Expert slots of the FFN.
        max_rows: The most rows the GPU can receive inside the MegaFFN's
            band.
        moe_dim: The expert width ``I`` on this GPU.

    Returns:
        The scratch length in bytes.
    """
    block_rows = 16
    scale_bytes_per_k_chunk = 512
    k_chunk = 256
    blocks = -(-max_rows // block_rows) + min(num_experts, max_rows)
    # mega_ffn_amd_decode.afrag_bytes at MXFP8
    return blocks * (
        block_rows * moe_dim + scale_bytes_per_k_chunk * -(-moe_dim // k_chunk)
    )


def grouped_ffn_block_scaled_amd(
    hidden_states: TensorValue,
    gate_up_weight: TensorValue,
    a_scales: TensorValue,
    gate_up_scales: TensorValue,
    down_weight: TensorValue,
    down_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    workspace: BufferValue,
    estimated_total_m: TensorValue,
    scales_max_padded_m: int,
    decode_grid_m_cap: int,
    decode_grid_m_rows: int,
    mega_band_m: int,
    mega_max_rows: int,
    prefill_band_m: int = 0,
    prefill_mega: bool = True,
    activation: GatedActivation | None = None,
) -> TensorValue:
    """Runs an MXFP8, MXFP4 or A8W4 MoE FFN on AMD gfx950.

    The FFN is gate/up, activation, down. In its band it is the one-launch MegaFFN; otherwise it runs the chain
    it replaces, bit for bit either way. At MXFP8 that is
    :func:`grouped_dynamic_block_scaled_matmul_amd_swiglu_quant` followed by
    :func:`grouped_dynamic_block_scaled_matmul_amd`; at MXFP4 (``uint8``
    operands) it is :func:`grouped_dynamic_block_scaled_matmul_amd` into
    bf16, the ``ep.fused_silu.mxfp4`` kernel, then
    :func:`grouped_dynamic_block_scaled_matmul_amd`.

    ``scales_max_padded_m=0`` selects A8W4 under tensor parallelism: MXFP8
    ``hidden_states`` against ``uint8`` MXFP4 weights preshuffled by
    :func:`stack_a8w4_mega_ffn_b`, every scale row-major as a shard of the
    checkpoint stores it, the rows grouped by :func:`moe_create_indices`.
    It is bit for bit the chain
    :func:`grouped_dynamic_block_scaled_matmul_amd` into bf16,
    :func:`swiglu_quantize_dynamic_block_scaled`, then
    :func:`grouped_dynamic_block_scaled_matmul_amd` on the row-major weights,
    which cannot read preshuffled ones: the decode MegaFFN runs up to
    ``mega_band_m`` and the prefill MegaFFN above it, its counters in the
    workspace's prefill region.

    Args:
        hidden_states: Rows grouped by expert, ``[total_tokens, H]`` MXFP8
            (also at A8W4) or ``[total_tokens, H / 2]`` packed MXFP4.
        gate_up_weight: Preshuffled gate/up weight, ``[num_experts, 2 * I,
            H]`` sigma-permuted at MXFP8, or ``[num_experts, 2 * I, H / 2]``
            split ``[gate | up]`` at MXFP4 and A8W4.
        a_scales: The rows' E8M0 scales in the per-expert slot layout, or
            row-major ``[total_tokens, H / 32]`` at A8W4.
        gate_up_scales: Preshuffled gate/up weight scales (row-major at
            A8W4).
        down_weight: Preshuffled down weight, ``[num_experts, H, I]``
            (``I / 2`` bytes at MXFP4 and A8W4).
        down_scales: Preshuffled down weight scales (row-major at A8W4).
        expert_start_indices: Where each expert's rows start.
        expert_ids: The expert ID for each slot.
        expert_usage_stats_host: ``[max_tokens_per_expert,
            num_active_experts]``.
        workspace: The persistent MegaFFN counter buffer: minted once per
            call site with ``ops.buffer_create(..., init_value=0)``, sized by
            :func:`amd_mega_ffn_workspace_words` (``grids=2`` at MXFP4 and
            A8W4), never zeroed again.
        estimated_total_m: Row-count estimate that picks the regime.
        scales_max_padded_m: Per-expert slot stride of the scales, or 0
            for A8W4 under tensor parallelism.
        decode_grid_m_cap: Decode-band gate; 0 disables. Ignored at
            ``scales_max_padded_m=0``, where the MegaFFN always runs.
        decode_grid_m_rows: Rows the chain's decode grid covers per expert.
        mega_band_m: The MegaFFN runs when ``estimated_total_m`` is at most
            this (0: never). At ``scales_max_padded_m=0`` it bounds the decode
            kernel instead, and the prefill MegaFFN takes larger steps.
        mega_max_rows: The most rows this GPU can receive inside that band.
        prefill_band_m: Above this ``estimated_total_m`` the op runs the
            prefill GEMMs (0: never), bit for bit the chain's output.
        prefill_mega: Runs that band as one prefill MegaFFN launch rather
            than two GEMM launches.
        activation: The gated activation, as for
            :func:`grouped_dynamic_block_scaled_matmul_amd_swiglu_quant`.

    Returns:
        The bf16 FFN output, ``[total_tokens, H]``.

    Raises:
        ValueError: If ``scales_max_padded_m`` is negative.
        TypeError: If the operand dtypes are not MXFP8, MXFP4 or (at
            ``scales_max_padded_m=0``) A8W4.
    """
    if scales_max_padded_m < 0:
        raise ValueError(
            "scales_max_padded_m must be non-negative but got"
            f" {scales_max_padded_m}"
        )
    tp = scales_max_padded_m == 0
    if hidden_states.dtype not in (DType.float8_e4m3fn, DType.uint8):
        raise TypeError(
            "hidden_states must be float8_e4m3fn (MXFP8) or uint8 (MXFP4)"
            f" but got {hidden_states.dtype}"
        )
    weight_dtype = DType.uint8 if tp else hidden_states.dtype
    if tp and hidden_states.dtype != DType.float8_e4m3fn:
        raise TypeError(
            "row-major A8W4 (scales_max_padded_m=0) takes float8_e4m3fn"
            f" hidden_states but got {hidden_states.dtype}"
        )
    for name, t in (
        ("gate_up_weight", gate_up_weight),
        ("down_weight", down_weight),
    ):
        if t.dtype != weight_dtype:
            raise TypeError(f"{name} must be {weight_dtype} but got {t.dtype}")
    # MXFP4 packs two elements a byte along K
    moe_dim = int(down_weight.shape[2]) * (
        2 if weight_dtype == DType.uint8 else 1
    )
    act_cols = moe_dim // 2 if hidden_states.dtype == DType.uint8 else moe_dim
    if tp:
        max_num_tokens_arg = expert_usage_stats_host[0]
        act_scale_rows: Dim = hidden_states.shape[0]
        scratch_bytes = (
            amd_mega_ffn_tp_scratch_bytes(
                int(gate_up_weight.shape[0]), mega_max_rows, moe_dim
            )
            if mega_band_m > 0
            else 0
        )
    else:
        max_num_tokens_arg = ops.constant(
            scales_max_padded_m,
            dtype=expert_usage_stats_host.dtype,
            device=expert_usage_stats_host.device,
        )
        act_scale_rows = Dim(int(gate_up_weight.shape[0])) * scales_max_padded_m
        scratch_bytes = 0
    results = ops.inplace_custom(
        "moe.grouped.ffn.block.scaled.amd",
        device=hidden_states.device,
        values=[
            hidden_states,
            gate_up_weight,
            a_scales,
            gate_up_scales,
            down_weight,
            down_scales,
            expert_start_indices,
            expert_ids,
            workspace,
            max_num_tokens_arg,
            expert_usage_stats_host[1],
            estimated_total_m.cast(DType.uint32),
            ops.constant(
                decode_grid_m_cap, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
            ops.constant(
                decode_grid_m_rows, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
            ops.constant(
                mega_band_m, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
            ops.constant(
                mega_max_rows, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
            ops.constant(
                prefill_band_m, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
            ops.constant(
                int(prefill_mega), dtype=DType.uint32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[hidden_states.shape[0], down_weight.shape[1]],
                device=hidden_states.device,
            ),
            # The intermediate activation, its scales and the A8W4 decode
            # MegaFFN's scratch: op outputs so the memory planner owns them,
            # as for the two-op chain. Unused by callers.
            TensorType(
                dtype=hidden_states.dtype,
                shape=[hidden_states.shape[0], act_cols],
                device=hidden_states.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[act_scale_rows, -(-moe_dim // _MX_SF_VECTOR_SIZE)],
                device=hidden_states.device,
            ),
            TensorType(
                dtype=DType.uint8,
                shape=[scratch_bytes],
                device=hidden_states.device,
            ),
        ],
        parameters={
            "scales_max_padded_m": scales_max_padded_m,
            **(activation or GatedActivation()).kernel_parameters(),
        },
    )
    return results[0].tensor


def grouped_ffn_blockwise_fp8_amd(
    hidden_states: TensorValue,
    gate_up_weight: TensorValue,
    a_scales: TensorValue,
    gate_up_scales: TensorValue,
    down_weight: TensorValue,
    down_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    workspace: BufferValue,
    estimated_total_m: TensorValue,
    mega_band_m: int,
    mega_max_rows: int,
    activation_fp32: bool = False,
    swiglu_limit: float = 0.0,
) -> TensorValue:
    """Runs a blockwise-FP8 MoE FFN on AMD gfx950 as one MegaFFN launch.

    Bit for bit the chain it replaces: :func:`grouped_dynamic_scaled_fp8_matmul`
    into bf16, the SwiGLU fused into the row-bounded ``(1, 128)`` dynamic
    quantize, then :func:`grouped_dynamic_scaled_fp8_matmul`. Up to
    ``mega_band_m`` estimated rows it runs the decode MegaFFN, above it the
    prefill MegaFFN.

    Args:
        hidden_states: E4M3 rows grouped by expert, ``[total_tokens, H]``.
        gate_up_weight: Gate/up weight split ``[gate | up]``, ``[num_experts,
            2 * I, H]``, in the order :func:`preshuffle_block_scaled_b`
            writes with :data:`BLOCKWISE_FP8_LANE_BYTES`.
        a_scales: The rows' fp32 scales, token-minor ``[H / 128,
            max_rows]``.
        gate_up_scales: Gate/up fp32 weight scales, ``[num_experts,
            2 * I / 128, H / 128]``.
        down_weight: Down weight ``[num_experts, H, I]``, preshuffled as
            ``gate_up_weight``.
        down_scales: Down fp32 weight scales, ``[num_experts, H / 128,
            I / 128]``.
        expert_start_indices: Where each expert's rows start.
        expert_ids: The expert ID for each slot.
        expert_usage_stats_host: ``[max_tokens_per_expert,
            num_active_experts]``.
        workspace: The persistent MegaFFN counter buffer: minted once per
            call site with ``ops.buffer_create(..., init_value=0)``, sized by
            :func:`amd_mega_ffn_workspace_words` with ``grids=2``, never
            zeroed again.
        estimated_total_m: Row-count estimate that picks the regime.
        mega_band_m: The decode MegaFFN runs when ``estimated_total_m`` is
            at most this.
        mega_max_rows: The most rows this GPU can receive inside that band.
        activation_fp32: Runs the SwiGLU in fp32, as the chain does after a
            float32 gate/up cast; otherwise in bf16.
        swiglu_limit: A non-zero value clamps the SwiGLU's inputs,
            ``silu(min(gate, limit)) * clamp(up, -limit, limit)``.

    Returns:
        The bf16 FFN output, ``[total_tokens, H]``.

    Raises:
        TypeError: If the operands are not E4M3 or the scales not fp32.
        ValueError: If an operand's shape does not match ``gate_up_weight``'s.
    """
    for name, t in (
        ("hidden_states", hidden_states),
        ("gate_up_weight", gate_up_weight),
        ("down_weight", down_weight),
    ):
        if t.dtype != DType.float8_e4m3fn:
            raise TypeError(f"{name} must be float8_e4m3fn but got {t.dtype}")
    for name, t in (
        ("a_scales", a_scales),
        ("gate_up_scales", gate_up_scales),
        ("down_scales", down_scales),
    ):
        if t.dtype != DType.float32:
            raise TypeError(f"{name} must be float32 but got {t.dtype}")
    num_experts, n1, hidden = (int(d) for d in gate_up_weight.shape)
    moe_dim = n1 // 2
    # The op sizes everything from gate_up_weight; None matches any rows.
    for name, t, want in (
        ("hidden_states", hidden_states, [None, hidden]),
        ("a_scales", a_scales, [hidden // 128, None]),
        (
            "gate_up_scales",
            gate_up_scales,
            [num_experts, n1 // 128, hidden // 128],
        ),
        ("down_weight", down_weight, [num_experts, hidden, moe_dim]),
        (
            "down_scales",
            down_scales,
            [num_experts, hidden // 128, moe_dim // 128],
        ),
    ):
        if t.rank != len(want) or any(
            w is not None and int(d) != w
            for d, w in zip(t.shape, want, strict=True)
        ):
            raise ValueError(
                f"{name} must be {want} (None: any) for a"
                f" {list(gate_up_weight.shape)} gate_up_weight, but got"
                f" {list(t.shape)}"
            )
    rows = hidden_states.shape[0]
    results = ops.inplace_custom(
        "moe.grouped.ffn.blockwise.fp8.amd",
        device=hidden_states.device,
        values=[
            hidden_states,
            gate_up_weight,
            a_scales,
            gate_up_scales,
            down_weight,
            down_scales,
            expert_start_indices,
            expert_ids,
            workspace,
            expert_usage_stats_host[1],
            estimated_total_m.cast(DType.uint32),
            ops.constant(
                mega_band_m, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
            ops.constant(
                mega_max_rows, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[rows, down_weight.shape[1]],
                device=hidden_states.device,
            ),
            # The prefill MegaFFN's intermediate and its block-major scales:
            # op outputs so the memory planner owns them. Unused by callers.
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[rows, moe_dim],
                device=hidden_states.device,
            ),
            TensorType(
                dtype=DType.float32,
                shape=[rows + 128 * (num_experts + 1), moe_dim // 128],
                device=hidden_states.device,
            ),
        ],
        parameters={
            "scales_max_padded_m": int(a_scales.shape[1]),
            "act_fp32": activation_fp32,
            "swiglu_limit": float(swiglu_limit),
        },
    )
    return results[0].tensor


# MFMA geometry of the AMD preb B layouts, mirroring the constants of the
# same name in `linalg/matmul/gpu/amd/block_scaled_preshuffle_layouts.mojo`.
_MFMA_MN_LANES = 16
_MFMA_K_LANES = 4
_MFMA_LANE_BYTES = 16

MXFP6_LANE_BYTES = 24
"""Bytes one lane feeds the MFMA for FP6 (32 elements x 6 bits).

MXFP4 and MXFP8 both use 16-byte lanes (FP8 splits its 32-byte fragment into
two 16-byte halves at a K stride), so 24 is the only width that needs the
plane-split layout.
"""

BLOCKWISE_FP8_LANE_BYTES = 32
"""Bytes one lane feeds the MFMA in the blockwise-FP8 MegaFFN: a whole
32-byte fragment, K-contiguous as the chain's unscaled MFMAs read it."""


def preshuffle_block_scaled_b(
    weight: TensorValue, lane_bytes: int = _MFMA_LANE_BYTES
) -> TensorValue:
    """Permutes MX expert weights into the AMD preb kernel's B layout.

    A pure byte permutation of constant weights, so the graph compiler hoists
    it into model init. With 16-byte lanes (MXFP4, MXFP8) each
    ``[N, K_BYTES]`` expert becomes ``(N0, K0, KLane=4, NLane=16, KPack=16)``,
    the ``b_5d_grouped_layout`` the kernel reads with coalesced loads. With
    :data:`MXFP6_LANE_BYTES`, no power-of-two load covers a lane, so each MFMA
    tile stores the first 16 bytes of every lane fragment as one plane and the
    last 8 as a second, each ordered ``(KLane, NLane, byte)``; with
    :data:`BLOCKWISE_FP8_LANE_BYTES` both planes are 16 bytes. Lanes are
    counted in bytes, so a wider element type permutes as its bytes would: a
    bf16 weight lands in the B layout of :func:`smallm_streaming_matmul`.

    Args:
        weight: Row-major expert weights ``[E, N, K]`` as the checkpoint
            stores them, with any graph-side reordering of N already applied.
        lane_bytes: Bytes one lane feeds the MFMA: 16,
            :data:`MXFP6_LANE_BYTES` for MXFP6, or
            :data:`BLOCKWISE_FP8_LANE_BYTES` for the blockwise-FP8 MegaFFN.

    Returns:
        The permuted weights, same shape and dtype.

    Raises:
        ValueError: If the weight is not rank 3, ``N`` is not a multiple of 16,
            or a row is not a whole number of MFMA K tiles.
    """
    if lane_bytes not in (
        _MFMA_LANE_BYTES,
        MXFP6_LANE_BYTES,
        BLOCKWISE_FP8_LANE_BYTES,
    ):
        raise ValueError(
            f"unsupported preb lane width {lane_bytes}; expected"
            f" {_MFMA_LANE_BYTES}, {MXFP6_LANE_BYTES} or"
            f" {BLOCKWISE_FP8_LANE_BYTES}"
        )
    if weight.rank != 3:
        raise ValueError(f"expected weight of rank 3 but got {weight.rank}")
    e, n, k = (int(d) for d in weight.shape)
    elem_bytes = weight.dtype.size_in_bytes
    tile_k_bytes = _MFMA_K_LANES * lane_bytes
    if n % _MFMA_MN_LANES or (k * elem_bytes) % tile_k_bytes:
        raise ValueError(
            f"preb weights need N % {_MFMA_MN_LANES} == 0 and K_BYTES %"
            f" {tile_k_bytes} == 0, got {weight.shape} {weight.dtype}"
        )
    lane = lane_bytes // elem_bytes
    n0, k0 = n // _MFMA_MN_LANES, k // (_MFMA_K_LANES * lane)
    if lane_bytes == BLOCKWISE_FP8_LANE_BYTES:
        # One permute rather than the split and concat below: hoisted into
        # init, that form held every layer's intermediate at once, twice the
        # experts at peak; this one peaks one layer above them.
        plane = _MFMA_LANE_BYTES // elem_bytes
        w = weight.reshape([e, n0, _MFMA_MN_LANES, k0, _MFMA_K_LANES, 2, plane])
        # (n0, nlane, k0, klane, plane, byte) -> (n0, k0, plane, klane, nlane,
        # byte)
        return ops.permute(w, [0, 1, 3, 5, 4, 2, 6]).reshape([e, n, k])
    w = weight.reshape([e, n0, _MFMA_MN_LANES, k0, _MFMA_K_LANES, lane])
    # (n0, nlane, k0, klane, byte) -> (n0, k0, klane, nlane, byte)
    w = ops.permute(w, [0, 1, 3, 4, 2, 5])
    if lane_bytes == MXFP6_LANE_BYTES:
        plane = _MFMA_LANE_BYTES // elem_bytes
        planes = ops.split(w, [plane, lane - plane], axis=-1)
        w = ops.concat(
            [plane.reshape([e, n0, k0, -1]) for plane in planes], axis=-1
        )
    return w.reshape([e, n, k])


def stack_blockwise_fp8_b(
    projections: Sequence[TensorValue], experts: int, device: DeviceRef
) -> TensorValue:
    """Stacks FP8 expert projections in the AMD grouped FFN weight layout.

    Returns the same stack as concatenating each expert's projections along
    ``N``, stacking the experts, and applying
    :func:`preshuffle_blockwise_fp8_b`. The result is the weight operand
    :func:`grouped_ffn_blockwise_fp8_amd` reads.

    Args:
        projections: The row-major one-byte FP8 projections on the CPU, each
            ``[N_p, K]``, expert by expert, and each expert's in
            concatenation order. Each ``N_p`` must be a multiple of 16 and
            ``K`` a multiple of 128. Every expert's projections must have the
            first expert's shapes.
        experts: The number of experts, which must divide
            ``len(projections)``.
        device: The device the op builds the stack on.

    Returns:
        The reordered stack, ``[experts, N, K]``, on ``device`` in the dtype
        of the projections. ``N`` is the sum of one expert's ``N_p``.

    Raises:
        ValueError: If ``experts`` is 0 or doesn't divide
            ``len(projections)``.
    """
    if not experts or len(projections) % experts:
        raise ValueError(
            f"{len(projections)} projections do not split into {experts}"
            " experts"
        )
    per_expert = len(projections) // experts
    first = projections[0]
    n = sum(int(p.shape[0]) for p in projections[:per_expert])
    return ops.custom(
        "moe.grouped.ffn.blockwise.fp8.amd.stack_b",
        device=device,
        values=list(projections),
        out_types=[
            TensorType(first.dtype, [experts, n, first.shape[1]], device=device)
        ],
        parameters={"projections": per_expert},
    )[0].tensor


def stack_a8w4_mega_ffn_b(
    projections: Sequence[TensorValue],
    experts: int,
    devices: Sequence[Device | DeviceRef],
    axis: int,
) -> list[TensorValue]:
    """Stacks MXFP4 experts in the A8W4 MegaFFN's B layout, a shard a device.

    For device ``d``: each projection split ``len(devices)`` ways along
    ``axis`` and shard ``d`` taken, each expert's shards concatenated along
    ``N``, the experts stacked, and :func:`preshuffle_block_scaled_b`
    applied, in one pass: the host reads the checkpoint's mmapped bytes once
    per device, in order, and writes each device's stack an expert at a time
    through pinned memory, with no temporary on either side.

    Args:
        projections: Row-major packed ``[N_p, K / 2]`` uint8 projections on
            the CPU, expert by expert, each expert's in concatenation order.
        experts: The number of experts.
        devices: The devices the stacks are built on, in shard order: all
            accelerators, or all the CPU.
        axis: The axis each projection is sharded along: 0 (rows, a
            gate/up) or 1 (K, a down projection).

    Returns:
        One permuted ``[experts, N, K_BYTES]`` uint8 stack per device.

    Raises:
        ValueError: If the projections do not split evenly into experts or
            shards, or are not uint8 on the CPU.
    """
    if not experts or len(projections) % experts:
        raise ValueError(
            f"{len(projections)} projections do not split into {experts}"
            " experts"
        )
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 or 1, got {axis}")
    first = projections[0]
    if first.dtype != DType.uint8 or first.device != DeviceRef.CPU():
        raise ValueError(
            f"expected uint8 projections on the CPU, got {first.dtype} on"
            f" {first.device}"
        )
    per_expert = len(projections) // experts
    rows, k = (int(d) for d in first.shape)
    if (rows, k)[axis] % len(devices):
        raise ValueError(
            f"a [{rows}, {k}] projection does not split {len(devices)} ways"
            f" along axis {axis}"
        )
    n = per_expert * (rows // len(devices) if axis == 0 else rows)
    kb = k // len(devices) if axis == 1 else k
    return [
        r.tensor
        for r in ops.custom(
            "moe.grouped.ffn.a8w4.amd.stack_b",
            device=first.device,
            values=list(projections),
            out_types=[
                TensorType(
                    DType.uint8,
                    [experts, n, kb],
                    device=DeviceRef.from_device(device),
                )
                for device in devices
            ],
            parameters={"projections": per_expert, "axis": axis},
        )
    ]


def preshuffle_block_scaled_b_scales(scales: TensorValue) -> TensorValue:
    """Permutes E8M0 expert weight scales into the AMD preb kernel's layout.

    Each ``[MN, K_SCALES]`` expert becomes ``(MN_block, K_block, K_lane=4,
    MN_lane=16, K_pack=2, MN_pack=2)``: every i32 cell holds the 2x2
    ``(mn_pack, k_pack)`` bytes one lane loads at once, in the order the
    kernel's OPSEL byte selector reads them (``Shuffler.scale_4d_byte_off``).
    Hoisted into model init like :func:`preshuffle_block_scaled_b`.

    Args:
        scales: Row-major E8M0 scales ``[E, MN, K_SCALES]``.

    Returns:
        The permuted scales, same shape and dtype.

    Raises:
        ValueError: If the scales are not rank 3, ``MN`` is not a multiple of
            32, or ``K_SCALES`` is not a multiple of 8.
    """
    if scales.rank != 3:
        raise ValueError(f"expected scales of rank 3 but got {scales.rank}")
    e, mn, k_scales = (int(d) for d in scales.shape)
    if mn % 32 or k_scales % 8:
        raise ValueError(
            "preb scales need MN % 32 == 0 and K_SCALES % 8 == 0, got"
            f" {scales.shape}"
        )
    s = scales.reshape([e, mn // 32, 2, 16, k_scales // 8, 2, 4])
    # (mn_pack, mn_lane, k_block, k_pack, k_lane)
    #   -> (k_block, k_lane, mn_lane, k_pack, mn_pack)
    s = ops.permute(s, [0, 1, 4, 6, 3, 5, 2])
    return s.reshape([e, mn, k_scales])


def grouped_dynamic_block_scaled_matmul_amd(
    hidden_states: TensorValue,
    weight: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    out_type: DType = DType.bfloat16,
    estimated_total_m: TensorValue | None = None,
    preshuffled_b: bool = False,
    a_scales_max_padded_m: int = 0,
    a_scales_max_rows_per_expert: int | None = None,
    decode_grid_m_cap: int = 0,
    decode_grid_m_rows: int = 0,
) -> TensorValue:
    """Computes a grouped MX block-scaled matmul for MoE layers on AMD GPUs.

    Multiplies each expert group's rows of ``hidden_states`` by that
    expert's transposed weight. ``expert_start_indices`` gives the row where
    each group starts, and ``expert_ids`` gives its expert. Every format uses
    ``float8_e8m0fnu`` scales (E8M0, a power of two), one per 32 values
    along ``K``. The operand dtypes select the format:

    - MXFP4: ``uint8`` activations and weights, two 4-bit E2M1 values per
      byte.
    - MXFP8: ``float8_e4m3fn`` activations and weights. MXFP8 requires
      ``preshuffled_b=True``.
    - W4A8: ``float8_e4m3fn`` activations with ``uint8`` MXFP4 weights.
      W4A8 requires row-major weights and scales, and a ``K`` that is a
      multiple of 128.

    Args:
        hidden_states: The rank-2 activations, ``[total_tokens, K / 2]`` in
            ``uint8`` or ``[total_tokens, K]`` in ``float8_e4m3fn``, where
            ``K`` is the unpacked hidden dimension.
        weight: The rank-3 expert weights, ``[num_experts, N, K / 2]`` in
            ``uint8`` or ``[num_experts, N, K]`` in ``float8_e4m3fn``.
        a_scales: The rank-2 ``float8_e8m0fnu`` activation scales with
            ``ceildiv(K, 32)`` columns. They are row-major,
            ``[total_tokens, ceildiv(K, 32)]``, unless
            ``a_scales_max_padded_m`` is nonzero.
        b_scales: The rank-3 ``float8_e8m0fnu`` weight scales,
            ``[num_experts, N, ceildiv(K, 32)]``.
        expert_start_indices: The rank-1 ``uint32`` row offset where each
            expert group starts in ``hidden_states``.
        expert_ids: The rank-1 ``int32`` expert ID of each group, with
            ``num_experts`` entries.
        expert_usage_stats_host: The host tensor holding
            ``[max_tokens_per_expert, num_active_experts]``.
        out_type: The output dtype. Defaults to ``DType.bfloat16``.
        estimated_total_m: The optional host scalar estimate of the rows in
            the call, a performance hint read only with ``preshuffled_b``.
            ``None`` passes ``0``. Defaults to ``None``.
        preshuffled_b: Whether ``weight`` is in the AMD preshuffled layout.
            When ``True`` and ``a_scales_max_padded_m`` is ``0``, the op also
            preshuffles ``a_scales``. Defaults to ``False``.
        a_scales_max_padded_m: The per-expert slot stride that ``a_scales``
            were written with when they are already in the per-expert slot
            layout, or ``0`` for row-major ``a_scales``. Defaults to ``0``.
        a_scales_max_rows_per_expert: The optional upper bound on the
            unpadded rows of one expert, which sets the slot size of the
            preshuffled ``a_scales``. It requires ``preshuffled_b=True`` and
            ``a_scales_max_padded_m=0``. ``None`` sizes each slot by
            ``total_tokens``. Defaults to ``None``.
        decode_grid_m_cap: A performance setting for decode-sized calls, read
            only with ``preshuffled_b``. A nonzero value enables a separate
            decode path, and ``0`` disables it. Defaults to ``0``.
        decode_grid_m_rows: The rows per expert that a decode-sized call
            covers. Read only with ``preshuffled_b``. Defaults to ``0``.

    Returns:
        The product, ``[total_tokens, N]``, in ``out_type`` on the device of
        ``hidden_states``.

    Raises:
        ValueError: If ``weight`` is not rank 3 or ``hidden_states`` is not
            rank 2.
        ValueError: If ``expert_ids`` or ``expert_start_indices`` is not
            rank 1.
        ValueError: If ``a_scales`` is not rank 2 or ``b_scales`` is not
            rank 3.
        ValueError: If the activations and weights differ in logical ``K``.
        ValueError: If ``expert_ids`` does not have ``num_experts`` entries.
        ValueError: If a scale shape does not match the operands.
        ValueError: If W4A8 operands come with ``preshuffled_b=True`` or a
            nonzero ``a_scales_max_padded_m``.
        ValueError: If W4A8 operands have a ``K`` that is not a multiple of
            128.
        ValueError: If ``a_scales_max_rows_per_expert`` is set without
            ``preshuffled_b=True`` and ``a_scales_max_padded_m=0``.
        ValueError: If ``a_scales_max_rows_per_expert`` is not positive.
        TypeError: If the operand dtypes form none of the listed formats.
        TypeError: If ``a_scales`` or ``b_scales`` is not
            ``float8_e8m0fnu``.
        TypeError: If ``expert_ids`` is not ``int32``.
        TypeError: If ``expert_start_indices`` is not ``uint32``.
    """
    if weight.rank != 3:
        raise ValueError(f"expected weight of rank 3 but got {weight.rank}")

    if hidden_states.rank != 2:
        raise ValueError(
            f"expected hidden_states of rank 2 but got {hidden_states.rank}"
        )

    mixed_w4a8 = (
        hidden_states.dtype == DType.float8_e4m3fn
        and weight.dtype == DType.uint8
    )
    equal_mx = hidden_states.dtype == weight.dtype and hidden_states.dtype in (
        DType.uint8,
        DType.float8_e4m3fn,
    )
    if not equal_mx and not mixed_w4a8:
        raise TypeError(
            "operands must share an MX dtype or use E4M3 activations with"
            " packed uint8 MXFP4 weights, but got"
            f" {hidden_states.dtype}, {weight.dtype}"
        )
    a_scales_preshuffled = a_scales_max_padded_m > 0
    if mixed_w4a8 and (preshuffled_b or a_scales_preshuffled):
        raise ValueError(
            "mixed AMD W4A8 requires row-major operands and scales"
        )
    preshuffle_a_scales = preshuffled_b and not a_scales_preshuffled
    if a_scales_max_rows_per_expert is not None and not preshuffle_a_scales:
        raise ValueError(
            "a_scales_max_rows_per_expert requires preshuffled_b=True and"
            " a_scales_max_padded_m=0; it has no effect otherwise"
        )

    a_elems_per_byte = 2 if hidden_states.dtype == DType.uint8 else 1
    b_elems_per_byte = 2 if weight.dtype == DType.uint8 else 1
    hidden_k = hidden_states.shape[1] * a_elems_per_byte
    weight_k = weight.shape[2] * b_elems_per_byte
    if weight_k != hidden_k:
        raise ValueError(
            f"logical K mismatch: activations have {hidden_k}, weights {weight_k}"
        )
    if mixed_w4a8 and int(hidden_k) % 128:
        raise ValueError("mixed AMD W4A8 logical K must be a multiple of 128")

    if (a_scales.dtype != b_scales.dtype) or (
        a_scales.dtype != DType.float8_e8m0fnu
    ):
        raise TypeError(
            "a_scales and b_scales dtypes must be float8_e8m0fnu for MXFP4, "
            f"but got {a_scales.dtype}, {b_scales.dtype}"
        )

    if expert_ids.dtype != DType.int32:
        raise TypeError(
            f"expert_ids dtype must be int32, but got {expert_ids.dtype}"
        )

    if expert_ids.rank != 1:
        raise ValueError(
            f"expected expert_ids of rank 1 but got {expert_ids.rank}"
        )
    if weight.shape[0] != expert_ids.shape[0]:
        raise ValueError(
            f"weight expert extent {weight.shape[0]} must match expert_ids"
            f" length {expert_ids.shape[0]}; weight shape is {weight.shape}"
        )
    if expert_start_indices.dtype != DType.uint32:
        raise TypeError(
            "expert_start_indices dtype must be uint32, but got"
            f" {expert_start_indices.dtype}"
        )
    if expert_start_indices.rank != 1:
        raise ValueError(
            "expected expert_start_indices of rank 1 but got"
            f" {expert_start_indices.rank}"
        )

    if a_scales.rank != 2 or b_scales.rank != 3:
        raise ValueError(
            "expected a_scales of rank 2 and b_scales of rank 3 but got"
            f" {a_scales.rank} and {b_scales.rank}"
        )

    if not preshuffled_b and not a_scales_preshuffled:
        if a_scales.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                "row-major a_scales rows must match activation rows"
            )

    MXFP4_SF_VECTOR_SIZE = 32

    # Shapes are in BYTES, so recover the element count before counting scale
    # groups: MXFP4 stores two elements per byte, MXFP8 one.
    a_scales_dim_1 = ceildiv(
        hidden_states.shape[1] * a_elems_per_byte, Dim(MXFP4_SF_VECTOR_SIZE)
    )
    if a_scales.shape[1] != a_scales_dim_1:
        raise ValueError(
            "a_scales shape must be "
            f"[*, {a_scales_dim_1}]"
            f" but got {a_scales.shape}"
        )

    b_scales_dim_2 = ceildiv(
        weight.shape[2] * b_elems_per_byte, Dim(MXFP4_SF_VECTOR_SIZE)
    )
    if (
        b_scales.shape[0] != weight.shape[0]
        or b_scales.shape[1] != weight.shape[1]
        or b_scales.shape[2] != b_scales_dim_2
    ):
        raise ValueError(
            f"b_scales shape must be [{weight.shape[0]}, {weight.shape[1]},"
            f" {b_scales_dim_2}] but got {b_scales.shape}"
        )

    # `estimated_total_m` defaults to 0 (unknown). When `preshuffled_b` is
    # True, the AMD preb kernel uses it to choose between persistent (small)
    # and direct 3D-grid (large) dispatch paths. Ignored on the dense path.
    #
    # Host-resident, like every caller's own `estimated_total_m`: the kernel
    # takes it as a scalar operand, so building the default on the activation's
    # device fails custom-op verification rather than defaulting.
    if estimated_total_m is None:
        estimated_total_m_arg = ops.constant(
            0, dtype=DType.uint32, device=DeviceRef.CPU()
        )
    else:
        estimated_total_m_arg = estimated_total_m.cast(DType.uint32)

    # The preb kernel expects A-scales in `Shuffler.scale_4d_grouped_layout`
    # (i32 cells of 2x2 E8M0 bytes). Activations are quantized row-major by
    # `quantize_dynamic_block_scaled_mxfp4` upstream, so insert the per-step
    # preshuffle here. B-scales are static and preshuffled once at load.
    #
    # When `a_scales_max_padded_m` is set (the EP path), `ep_wait` or
    # `ep.fused_silu` already wrote the scale directly into the slot layout,
    # so we skip the standalone preshuffle entirely. Preshuffle must run
    # exactly once: non-EP callers leave `a_scales_max_padded_m` at 0.
    if preshuffle_a_scales:
        a_scales = block_scaled_preshuffle_grouped_scale_4d(
            a_scales,
            expert_start_indices,
            expert_usage_stats_host[0].cast(DType.uint32),
            expert_usage_stats_host[1].cast(DType.uint32),
            num_experts=int(weight.shape[0]),
            max_rows_per_expert=a_scales_max_rows_per_expert,
        )

    # The matmul derives the A-scale per-expert slot stride as
    # `align_up(max_num_tokens_per_expert, 32)`. On the non-fused path the
    # standalone preshuffle used the same runtime `expert_usage_stats[0]`, so
    # the writer and reader slot strides agree. On the fused path
    # (`a_scales_preshuffled`), the producer (`ep_wait` or `ep.fused_silu`)
    # wrote the slots with the *graph-build-time* stride
    # `align_up(a_scales_max_padded_m, 32)`; the matmul MUST read with that same
    # constant — NOT the runtime max — or, when the runtime max is below the
    # build-time bound (the common decode case), it reads the wrong expert's
    # scale slot.
    if a_scales_preshuffled:
        max_num_tokens_arg = ops.constant(
            a_scales_max_padded_m,
            dtype=expert_usage_stats_host.dtype,
            device=expert_usage_stats_host.device,
        )
    else:
        max_num_tokens_arg = expert_usage_stats_host[0]

    decode_grid_m_cap_arg = ops.constant(
        decode_grid_m_cap, dtype=DType.uint32, device=DeviceRef.CPU()
    )

    decode_grid_m_rows_arg = ops.constant(
        decode_grid_m_rows, dtype=DType.uint32, device=DeviceRef.CPU()
    )

    output = ops.custom(
        "matmul.grouped.block.scaled.amd",
        device=hidden_states.device,
        values=[
            hidden_states,
            weight,
            a_scales,
            b_scales,
            expert_start_indices,
            expert_ids,
            max_num_tokens_arg,
            expert_usage_stats_host[1],
            estimated_total_m_arg,
            decode_grid_m_cap_arg,
            decode_grid_m_rows_arg,
        ],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[hidden_states.shape[0], weight.shape[1]],
                device=hidden_states.device,
            ),
        ],
        parameters={
            "preshuffled_b": preshuffled_b,
            # Both formats reach the kernel as raw bytes, so this is what tells
            # them apart: 16 bytes per lane at MXFP4, 32 at MXFP8.
            "lane_bytes": 32 // a_elems_per_byte,
        },
    )[0].tensor

    return output


def grouped_dynamic_scaled_mxfp6_matmul(
    hidden_states: TensorValue,
    weight: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    fp6_format: str = "e2m3",
    out_type: DType = DType.bfloat16,
    estimated_total_m: TensorValue | None = None,
    decode_grid_m_cap: int = 0,
    decode_grid_m_rows: int = 0,
    a_scales_max_padded_m: int = 0,
) -> TensorValue:
    """Performs a grouped MXFP6 matmul for MoE layers.

    The FP6 sibling of :func:`grouped_dynamic_scaled_mxfp4_matmul`. Both
    operands are packed FP6 bytes (four codes per three bytes) with E8M0 scales
    over 32-element K blocks.

    Preshuffled-B only: an FP6 lane fragment is 24 bytes and reaches the MFMA
    plane-split, a layout the dense row-major grouped kernel has no path for.
    ``weight`` must therefore already carry the plane-split permutation from
    :func:`preshuffle_block_scaled_b` with ``lane_bytes=MXFP6_LANE_BYTES``.

    Args:
        hidden_states: Packed activations ``[total_tokens, K * 3 // 4]``.
        weight: Plane-split preshuffled expert weights
            ``[num_experts, N, K * 3 // 4]``.
        a_scales: E8M0 activation scales ``[num_scale_rows, K // 32]``.
        b_scales: E8M0 weight scales ``[num_experts, N, K // 32]``.
        expert_start_indices: Where each expert's tokens start.
        expert_ids: The expert ID for each group.
        expert_usage_stats_host: ``[max_tokens_per_expert, num_active_experts]``.
        fp6_format: The FP6 element encoding, ``"e2m3"`` or ``"e3m2"``.
        out_type: Output dtype.
        estimated_total_m: Estimated total token count, used to pick the
            persistent vs direct kernel band.
        decode_grid_m_cap: Decode-band gate; 0 disables.
        decode_grid_m_rows: Rows grid.y must cover per expert on the decode
            bands.
        a_scales_max_padded_m: Nonzero when ``a_scales`` already sit in the
            per-expert ``scale_4d`` slot layout: the build-time slot stride
            their producer wrote them at. Zero preshuffles row-major A-scales
            here.

    Returns:
        The matmul result, ``[total_tokens, N]``.
    """
    if not _is_amd_gpu():
        raise ValueError(
            "MXFP6 is supported on AMD CDNA4 (gfx950) only: the kernels issue"
            " through the f8f6f4 MFMA, which has no NVIDIA equivalent. Use"
            " float8_e4m3fn or float4_e2m1fnx2 on NVIDIA."
        )
    fp6_code = _fp6_format_code(fp6_format)

    if weight.rank != 3:
        raise ValueError(f"expected weight of rank 3 but got {weight.rank}")
    if hidden_states.rank != 2:
        raise ValueError(
            f"expected hidden_states of rank 2 but got {hidden_states.rank}"
        )
    if weight.shape[2] != hidden_states.shape[1]:
        raise ValueError(
            "expected weight of shape [num_experts, *, "
            f"{hidden_states.shape[1]}] but got {weight.shape}"
        )
    if hidden_states.dtype != DType.uint8 or weight.dtype != DType.uint8:
        raise TypeError(
            "MXFP6 operands are packed into uint8 (four codes per three "
            f"bytes), got {hidden_states.dtype}, {weight.dtype}"
        )
    if (
        a_scales.dtype != DType.float8_e8m0fnu
        or b_scales.dtype != DType.float8_e8m0fnu
    ):
        raise TypeError(
            "a_scales and b_scales dtypes must be float8_e8m0fnu, but got "
            f"{a_scales.dtype}, {b_scales.dtype}"
        )
    if expert_ids.dtype != DType.int32:
        raise TypeError(
            f"expert_ids dtype must be int32, but got {expert_ids.dtype}"
        )
    if expert_start_indices.dtype != DType.uint32:
        raise TypeError(
            "expert_start_indices dtype must be uint32, but got"
            f" {expert_start_indices.dtype}"
        )
    if a_scales.rank != 2 or b_scales.rank != 3:
        raise ValueError(
            "expected a_scales of rank 2 and b_scales of rank 3 but got"
            f" {a_scales.rank} and {b_scales.rank}"
        )

    MX_SF_VECTOR_SIZE = 32
    a_scales_dim_1 = ceildiv(
        hidden_states.shape[1] * 4 // 3, Dim(MX_SF_VECTOR_SIZE)
    )
    if a_scales.shape[1] != a_scales_dim_1:
        raise ValueError(
            f"a_scales shape must be [*, {a_scales_dim_1}] but got "
            f"{a_scales.shape}"
        )
    b_scales_dim_2 = ceildiv(weight.shape[2] * 4 // 3, Dim(MX_SF_VECTOR_SIZE))
    if (
        b_scales.shape[0] != weight.shape[0]
        or b_scales.shape[1] != weight.shape[1]
        or b_scales.shape[2] != b_scales_dim_2
    ):
        raise ValueError(
            f"b_scales shape must be [{weight.shape[0]}, {weight.shape[1]},"
            f" {b_scales_dim_2}] but got {b_scales.shape}"
        )

    # Host-resident for the same reason as the MXFP4 sibling: the kernel takes
    # it as a scalar operand.
    if estimated_total_m is None:
        estimated_total_m_arg = ops.constant(
            0, dtype=DType.uint32, device=DeviceRef.CPU()
        )
    else:
        estimated_total_m_arg = estimated_total_m.cast(DType.uint32)

    if a_scales_max_padded_m > 0:
        max_num_tokens_arg = ops.constant(
            a_scales_max_padded_m,
            dtype=expert_usage_stats_host.dtype,
            device=expert_usage_stats_host.device,
        )
    else:
        a_scales = block_scaled_preshuffle_grouped_scale_4d(
            a_scales,
            expert_start_indices,
            expert_usage_stats_host[0].cast(DType.uint32),
            expert_usage_stats_host[1].cast(DType.uint32),
            num_experts=int(weight.shape[0]),
        )
        max_num_tokens_arg = expert_usage_stats_host[0]

    return ops.custom(
        "matmul.grouped.block.scaled.mxfp6",
        device=hidden_states.device,
        values=[
            hidden_states,
            weight,
            a_scales,
            b_scales,
            expert_start_indices,
            expert_ids,
            max_num_tokens_arg,
            expert_usage_stats_host[1],
            estimated_total_m_arg,
            ops.constant(
                decode_grid_m_cap, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
            ops.constant(
                decode_grid_m_rows, dtype=DType.uint32, device=DeviceRef.CPU()
            ),
        ],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[hidden_states.shape[0], weight.shape[1]],
                device=hidden_states.device,
            ),
        ],
        parameters={"FP6_FORMAT": fp6_code},
    )[0].tensor


def _check_a_row_scales(
    a_row_scales: TensorValue,
    hidden_states: TensorValue,
    a_scales: TensorValue,
) -> None:
    """Validates per-row input scales for the grouped NVFP4 matmuls."""
    _check_rank(1, a_row_scales=a_row_scales)
    _check_dtype(DType.bfloat16, a_row_scales=a_row_scales)
    _check_same_device(hidden_states=hidden_states, a_row_scales=a_row_scales)
    if a_row_scales.shape[0] != hidden_states.shape[0]:
        raise ValueError(
            "a_row_scales must have one entry per hidden_states row, but got"
            f" shape {a_row_scales.shape} for hidden_states of shape"
            f" {hidden_states.shape}"
        )
    if (
        hidden_states.dtype != DType.uint8
        or a_scales.dtype != DType.float8_e4m3fn
    ):
        raise TypeError(
            "a_row_scales is only supported for NVFP4 (uint8 hidden_states"
            f" with float8_e4m3fn a_scales), but got {hidden_states.dtype}"
            f" with {a_scales.dtype}"
        )


def grouped_matmul_block_scaled(
    hidden_states: TensorValueLike,
    weight: TensorValueLike,
    a_scales: TensorValueLike,
    b_scales: TensorValueLike,
    expert_start_indices: TensorValueLike,
    a_scale_offsets: TensorValueLike,
    expert_ids: TensorValueLike,
    expert_scales: TensorValueLike,
    expert_usage_stats_host: TensorValueLike,
    out_type: DType = DType.bfloat16,
    estimated_total_m: TensorValueLike | None = None,
    a_row_scales: TensorValueLike | None = None,
) -> TensorValue:
    """Computes a grouped block-scaled matmul for MoE layers.

    Multiplies each expert group's rows of ``hidden_states`` by that
    expert's transposed weight. ``expert_start_indices`` gives the row where
    each group starts, and ``expert_ids`` gives its expert. The op runs on
    NVIDIA SM100 GPUs.

    The operand and scale dtypes select the format. Every format has one
    scale per fixed-size block of values along ``K``:

    - NVFP4: packed ``uint8`` operands, ``float8_e4m3fn`` scales, one per 16
      values.
    - MXFP4: packed ``uint8`` operands, ``float8_e8m0fnu`` scales (E8M0, a
      power of two), one per 32 values.
    - MXFP8: ``float8_e4m3fn`` operands, ``float8_e8m0fnu`` scales, one per
      32 values.
    - W4A8: ``float8_e4m3fn`` activations with packed ``uint8`` weights,
      ``float8_e8m0fnu`` scales, one per 32 values.

    A packed ``uint8`` operand holds two 4-bit E2M1 values per byte, so its
    rows are ``K / 2`` wide. The activation row must be a multiple of 16
    stored elements, so packed FP4 activations need a ``K`` that is a
    multiple of 32. In an MoE down projection, ``K`` is the expert
    intermediate size, so this limits how a tensor-parallel split can divide
    it. W4A8 needs a ``K`` that is a multiple of 128.

    Args:
        hidden_states: The rank-2 activations, ``[total_tokens, K / 2]`` in
            packed ``uint8`` or ``[total_tokens, K]`` in ``float8_e4m3fn``,
            where ``K`` is the unpacked hidden dimension.
        weight: The rank-3 expert weights, ``[num_experts, N, K / 2]`` in
            packed ``uint8`` or ``[num_experts, N, K]`` in
            ``float8_e4m3fn``. Its dtype matches ``hidden_states`` except
            under W4A8. With static shapes, ``num_experts`` can exceed the
            number of groups, for a pool of experts that ``expert_ids``
            indexes into.
        a_scales: The rank-5 activation scales,
            ``[num_scale_rows, K_groups, 32, 4, 4]``, in ``float8_e4m3fn``
            (NVFP4) or ``float8_e8m0fnu`` (MXFP4, MXFP8, and W4A8).
            ``K_groups`` is ``ceildiv(K, 4 * group_size)``, where
            ``group_size`` is the values per scale.
        b_scales: The rank-6 weight scales,
            ``[num_experts, ceildiv(N, 128), K_groups, 32, 4, 4]``, in the
            dtype of ``a_scales``.
        expert_start_indices: The rank-1 ``uint32`` row offset where each
            expert group starts in ``hidden_states``. Offsets must be
            non-decreasing. Any group order is valid. Placing empty groups
            before the last group lets the kernel skip them.
        a_scale_offsets: The rank-1 ``uint32`` offset of each group's first
            scale tile in ``a_scales``.
        expert_ids: The rank-1 ``int32`` expert ID of each group.
        expert_scales: The ``float32`` per-expert scales, ``[num_experts]``,
            that multiply each group's output.
        expert_usage_stats_host: The host tensor holding
            ``[max_tokens_per_expert, num_active_experts]``.
        out_type: The output dtype. Defaults to ``DType.bfloat16``.
        estimated_total_m: The optional host scalar estimate of the rows in
            the call, a performance hint. ``None`` passes
            ``max_tokens_per_expert`` in its place. Defaults to ``None``.
        a_row_scales: The optional ``bfloat16`` per-row input scales,
            ``[total_tokens]``. The op multiplies output row ``m`` by
            ``a_row_scales[m]`` and by its expert scale. This undoes a
            per-token scale applied when quantizing ``hidden_states``. NVFP4
            only. Defaults to ``None``.

    Returns:
        The product, ``[total_tokens, N]``, in ``out_type`` on the device of
        ``hidden_states``.

    Raises:
        ValueError: If an argument has the wrong rank.
        ValueError: If ``expert_ids`` is not ``int32`` or
            ``expert_start_indices`` is not ``uint32``.
        ValueError: If ``hidden_states`` and ``weight`` differ in dtype
            outside W4A8.
        ValueError: If ``a_scales`` and ``b_scales`` differ in dtype.
        ValueError: If the tensor arguments are not on one device.
        ValueError: If the activations and weights differ in logical ``K``.
        ValueError: If ``expert_ids`` has more groups than ``weight`` has
            experts, or a symbolic group count that differs from it.
        ValueError: If a scale shape does not match the operands.
        ValueError: If ``a_row_scales`` is not a rank-1 ``bfloat16`` tensor
            with one entry per row, on the device of ``hidden_states``.
        TypeError: If ``hidden_states`` is neither ``uint8`` nor
            ``float8_e4m3fn``.
        TypeError: If ``a_scales`` is neither ``float8_e4m3fn`` nor
            ``float8_e8m0fnu``.
        TypeError: If ``a_row_scales`` is given for a format other than
            NVFP4.
    """
    hidden_states = TensorValue(hidden_states)
    weight = TensorValue(weight)
    a_scales = TensorValue(a_scales)
    b_scales = TensorValue(b_scales)
    expert_start_indices = TensorValue(expert_start_indices)
    a_scale_offsets = TensorValue(a_scale_offsets)
    expert_ids = TensorValue(expert_ids)
    expert_scales = TensorValue(expert_scales)
    expert_usage_stats_host = TensorValue(expert_usage_stats_host)
    if estimated_total_m is not None:
        estimated_total_m = TensorValue(estimated_total_m)
    if a_row_scales is not None:
        a_row_scales = TensorValue(a_row_scales)
        _check_a_row_scales(a_row_scales, hidden_states, a_scales)

    _check_rank(2, hidden_states=hidden_states)
    _check_rank(3, weight=weight)
    _check_rank(5, a_scales=a_scales)
    _check_rank(6, b_scales=b_scales)
    _check_rank(1, expert_start_indices=expert_start_indices)
    _check_rank(1, a_scale_offsets=a_scale_offsets)
    _check_rank(1, expert_ids=expert_ids)

    _check_dtype(DType.int32, expert_ids=expert_ids)
    _check_dtype(DType.uint32, expert_start_indices=expert_start_indices)

    # W4A8 is the one pair whose operands differ: E4M3 activations against
    # nibble-packed E2M1 weights, which the FP4 TMA copy pads into shared
    # memory. The scale dtype is part of the pair, not incidental: the kernel
    # only implements it on E8M0 group-32 scales, so admitting the mixed pair
    # under NVFP4 scales would trade this graph-build error for a Mojo
    # comptime failure partway through graph compilation.
    is_w4a8 = (
        hidden_states.dtype == DType.float8_e4m3fn
        and weight.dtype == DType.uint8
        and a_scales.dtype == DType.float8_e8m0fnu
    )
    if not is_w4a8:
        _check_same_dtype(hidden_states=hidden_states, weight=weight)
    _check_same_dtype(a_scales=a_scales, b_scales=b_scales)

    _check_same_device(
        hidden_states=hidden_states,
        weight=weight,
        a_scales=a_scales,
        b_scales=b_scales,
        expert_start_indices=expert_start_indices,
        a_scale_offsets=a_scale_offsets,
        expert_ids=expert_ids,
        expert_scales=expert_scales,
    )

    if hidden_states.dtype not in (DType.uint8, DType.float8_e4m3fn):
        raise TypeError(
            "hidden_states dtype must be uint8 (NVFP4/MXFP4) or "
            f"float8_e4m3fn (MXFP8), but got {hidden_states.dtype}"
        )

    if a_scales.dtype not in (DType.float8_e4m3fn, DType.float8_e8m0fnu):
        raise TypeError(
            "a_scales dtype must be float8_e4m3fn (NVFP4) or "
            f"float8_e8m0fnu (MXFP4/MXFP8), but got {a_scales.dtype}"
        )

    # Row lengths are in storage bytes, so a nibble-packed weight row is half
    # the activations'. Compare in elements.
    weight_k_factor = 2 if is_w4a8 else 1
    weight_k = weight.shape[2] * weight_k_factor
    hidden_k = hidden_states.shape[1]
    if weight_k != hidden_k:
        raise ValueError(
            "expected weight is of shape [num_experts, *, "
            f"{hidden_k // weight_k_factor}] but got {weight.shape}"
        )
    # A pool, such as an expert cache, holds more experts than there are
    # groups. A symbolic count cannot be bounded, so it must match exactly.
    num_groups, num_experts = expert_ids.shape[0], weight.shape[0]
    if isinstance(num_groups, StaticDim) and isinstance(num_experts, StaticDim):
        experts_fit = int(num_groups) <= int(num_experts)
    else:
        experts_fit = num_groups == num_experts
    if not experts_fit:
        raise ValueError(
            f"expert_ids has {num_groups} groups but the weight has"
            f" {num_experts} experts; groups may not exceed experts, and a"
            " symbolic count must equal them"
        )

    SF_ATOM_M = [32, 4]
    SF_ATOM_K = 4
    # Infer SF_VECTOR_SIZE from scale dtype: NVFP4=16, MXFP4/MXFP8=32.
    SF_VECTOR_SIZE = 32 if a_scales.dtype == DType.float8_e8m0fnu else 16
    SF_MN_GROUP_SIZE = SF_ATOM_M[0] * SF_ATOM_M[1]  # 128
    SF_K_GROUP_SIZE = SF_ATOM_K * SF_VECTOR_SIZE
    packed_k_factor = 2 if hidden_states.dtype == DType.uint8 else 1
    unpacked_hidden_k = hidden_states.shape[1] * packed_k_factor

    a_scales_dim_1 = ceildiv(unpacked_hidden_k, Dim(SF_K_GROUP_SIZE))
    if (
        a_scales.shape[1] != a_scales_dim_1
        or a_scales.shape[2] != SF_ATOM_M[0]
        or a_scales.shape[3] != SF_ATOM_M[1]
        or a_scales.shape[4] != SF_ATOM_K
    ):
        raise ValueError(
            f"a_scales shape must be [*, {a_scales_dim_1}, {SF_ATOM_M[0]},"
            f" {SF_ATOM_M[1]}, {SF_ATOM_K}] but got {a_scales.shape}"
        )

    b_scales_dim_1 = ceildiv(weight.shape[1], Dim(SF_MN_GROUP_SIZE))
    b_scales_dim_2 = ceildiv(
        weight.shape[2] * weight_k_factor * packed_k_factor,
        Dim(SF_K_GROUP_SIZE),
    )
    if (
        b_scales.shape[0] != weight.shape[0]
        or b_scales.shape[1] != b_scales_dim_1
        or b_scales.shape[2] != b_scales_dim_2
        or b_scales.shape[3] != SF_ATOM_M[0]
        or b_scales.shape[4] != SF_ATOM_M[1]
        or b_scales.shape[5] != SF_ATOM_K
    ):
        raise ValueError(
            f"b_scales shape must be [{weight.shape[0]}, {b_scales_dim_1},"
            f" {b_scales_dim_2}, {SF_ATOM_M[0]}, {SF_ATOM_M[1]}, {SF_ATOM_K}]"
            f" but got {b_scales.shape}"
        )

    output_type = TensorType(
        dtype=out_type,
        shape=[hidden_states.shape[0], weight.shape[1]],
        device=hidden_states.device,
    )
    # Emitted as a first-class composite op (lowers 1:1 to the
    # `mo.composite.grouped_matmul_block_scaled` kernel) so the MegaFFN fusion
    # can match a typed op rather than a string-keyed `mo.custom`.
    output = Graph.current._add_op_generated(
        mo.CompositeGroupedMatmulBlockScaledOp,
        output_type,
        hidden_states,
        weight,
        a_scales,
        b_scales,
        expert_start_indices,
        expert_ids,
        a_scale_offsets,
        expert_scales,
        # Unread placeholder when there are no row scales.
        a_row_scales if a_row_scales is not None else expert_scales,
        estimated_total_m
        if estimated_total_m is not None
        else expert_usage_stats_host[0],
        expert_usage_stats_host[1],
        has_a_row_scales=builtin.BoolAttr(a_row_scales is not None),
    )[0].tensor

    return output


class _PackedWeightFormat(NamedTuple):
    """How one packed weight format is read."""

    op: str
    """The name the kernel is registered under."""

    scale_dtype: DType
    """The element type of its block scales."""

    values_per_byte: int
    """How many K values one packed weight byte holds."""


_WEIGHT_ONLY_MATMUL_FORMATS: dict[DType, _PackedWeightFormat] = {
    DType.uint8: _PackedWeightFormat(
        "matmul.grouped.nvfp4_weight_only", DType.float8_e4m3fn, 2
    ),
    DType.float8_e4m3fn: _PackedWeightFormat(
        "matmul.grouped.mxfp8_weight_only", DType.float8_e8m0fnu, 1
    ),
}


def grouped_matmul_weight_only(
    hidden_states: TensorValueLike,
    weight: TensorValueLike,
    weight_scales: TensorValueLike,
    expert_start_indices: TensorValueLike,
    expert_ids: TensorValueLike,
    expert_scales: TensorValueLike | None = None,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Multiplies each group of rows by its expert's quantized weight.

    For each group ``g``, multiplies the rows of ``hidden_states`` from
    ``expert_start_indices[g]`` up to ``expert_start_indices[g + 1]`` by the
    transposed weight of expert ``expert_ids[g]``. Only the weights are
    quantized. The weight dtype selects the format:

    - ``uint8``: NVFP4. Each byte holds two E2M1 values. A
      ``float8_e4m3fn`` scale covers each 16-element block along ``K``, and
      ``expert_scales`` gives each expert an outer scale.
    - ``float8_e4m3fn``: MXFP8. A ``float8_e8m0fnu`` scale covers each
      32-element block along ``K``.

    The op requires a GPU. Use it on GPUs that can't run
    :func:`grouped_matmul_block_scaled`, which requires an NVIDIA SM100 GPU.

    Args:
        hidden_states: The expert-sorted activations, ``[total_tokens, K]``.
        weight: The quantized expert weights, ``[num_experts, N, K]`` for
            MXFP8 or ``[num_experts, N, K // 2]`` for NVFP4.
        weight_scales: The weight block scales, ``[num_experts, N, K // 32]``
            for MXFP8 or ``[num_experts, N, K // 16]`` for NVFP4.
        expert_start_indices: The rank-1 uint32 start row of each group in
            ``hidden_states``, with one more entry than there are groups.
        expert_ids: The rank-1 int32 expert id of each group.
        expert_scales: The rank-1 float32 outer scale of each expert,
            ``[num_experts]``, multiplied into the group's rows. Required for
            NVFP4 and ignored for MXFP8. Defaults to ``None``.
        out_type: The dtype of the output. Defaults to ``bfloat16``.

    Returns:
        The product, ``[total_tokens, N]``, in ``out_type``.

    Raises:
        ValueError: If an input has the wrong rank.
        ValueError: If ``weight`` is neither ``uint8`` nor ``float8_e4m3fn``.
        ValueError: If ``weight_scales``, ``expert_ids``,
            ``expert_start_indices``, or ``expert_scales`` has the wrong
            dtype.
        ValueError: If NVFP4 arrives without ``expert_scales``.
        ValueError: If the inputs are on different devices.
        ValueError: If a static weight row does not hold ``K`` values.
    """
    hidden_states = TensorValue(hidden_states)
    weight = TensorValue(weight)
    weight_scales = TensorValue(weight_scales)
    expert_start_indices = TensorValue(expert_start_indices)
    expert_ids = TensorValue(expert_ids)

    _check_rank(2, hidden_states=hidden_states)
    _check_rank(3, weight=weight)
    _check_rank(3, weight_scales=weight_scales)
    _check_rank(1, expert_start_indices=expert_start_indices)
    _check_rank(1, expert_ids=expert_ids)

    packed = _WEIGHT_ONLY_MATMUL_FORMATS.get(weight.dtype)
    if packed is None:
        raise ValueError(
            f"unsupported packed weight dtype {weight.dtype}; expected one of"
            f" {', '.join(str(d) for d in _WEIGHT_ONLY_MATMUL_FORMATS)}"
        )
    _check_dtype(packed.scale_dtype, weight_scales=weight_scales)
    _check_dtype(DType.int32, expert_ids=expert_ids)
    _check_dtype(DType.uint32, expert_start_indices=expert_start_indices)

    values: list[TensorValue] = [
        hidden_states,
        weight,
        weight_scales,
        expert_start_indices,
        expert_ids,
    ]
    if weight.dtype == DType.uint8:
        if expert_scales is None:
            raise ValueError("the NVFP4 grouped matmul needs expert_scales")
        expert_scales = TensorValue(expert_scales)
        _check_rank(1, expert_scales=expert_scales)
        _check_dtype(DType.float32, expert_scales=expert_scales)
        values.append(expert_scales)
        _check_same_device(
            hidden_states=hidden_states,
            weight=weight,
            weight_scales=weight_scales,
            expert_start_indices=expert_start_indices,
            expert_ids=expert_ids,
            expert_scales=expert_scales,
        )
    else:
        _check_same_device(
            hidden_states=hidden_states,
            weight=weight,
            weight_scales=weight_scales,
            expert_start_indices=expert_start_indices,
            expert_ids=expert_ids,
        )

    packed_k = weight.shape[2]
    if isinstance(packed_k, StaticDim):
        held = int(packed_k) * packed.values_per_byte
        if held != int(hidden_states.shape[1]):
            raise ValueError(
                f"hidden_states has {hidden_states.shape[1]} columns but the"
                f" weight row holds {held} values"
            )

    output_type = TensorType(
        dtype=out_type,
        shape=[hidden_states.shape[0], weight.shape[1]],
        device=hidden_states.device,
    )
    # The kernel sizes its launch grid from the group count, so it takes that
    # count as a rank-0 host scalar.
    num_active_experts = ops.constant(
        np.array([int(expert_ids.shape[0])], np.uint32),
        DType.uint32,
        device=DeviceRef.CPU(),
    )[0]
    values.append(num_active_experts)
    output = ops.custom(
        packed.op,
        device=hidden_states.device,
        values=values,
        out_types=[output_type],
    )[0].tensor

    return output


def grouped_matmul_blocked_swiglu(
    hidden_states: TensorValue,
    weight: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    expert_start_indices: TensorValue,
    a_scale_offsets: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    expert_scales: TensorValue | None = None,
    c_input_scales: TensorValue | None = None,
    estimated_total_m: TensorValue | None = None,
    activation: GatedActivation | None = None,
    a_row_scales: TensorValue | None = None,
    max_total_m: int = 0,
    prefill_dynamic_claim: bool = False,
) -> tuple[TensorValue, TensorValue]:
    """Computes a grouped block-scaled matmul and SwiGLU for MoE layers.

    Multiplies each expert group's rows by that expert's transposed gate/up
    weight. The op then applies the gated activation to each ``(gate, up)``
    pair and quantizes the result with block scales. It returns the
    quantized activations and their scales, which a following
    :func:`grouped_matmul_block_scaled` reads as its inputs. The op runs on
    NVIDIA SM100 GPUs.

    The op rounds the matmul output to bf16 before the activation, as
    :func:`grouped_matmul_block_scaled` with bf16 output followed by
    :func:`fused_silu_quantized` does. The activation dtype selects the
    output format: ``uint8`` gives NVFP4 and ``float8_e4m3fn`` gives MXFP8.

    Permute ``weight`` and ``b_scales`` on the ``N`` axis before the call,
    so that output columns alternate gate and up values. For a ``[gate | up]``
    weight with ``D = moe_dim`` rows in each half and ``N = 2D``, permuted
    row ``2i`` is gate row ``i`` and permuted row ``2i + 1`` is up row ``i``.

    Args:
        hidden_states: The rank-2 activations, ``[total_tokens, K_stored]``,
            in packed ``uint8`` for NVFP4 or ``float8_e4m3fn`` for MXFP8.
        weight: The rank-3 permuted expert weights,
            ``[num_experts, 2D, K_stored]``, in the dtype of
            ``hidden_states``. For W4A8 (``float8_e4m3fn`` activations), the
            weights are packed ``uint8`` E2M1 values,
            ``[num_experts, 2D, K / 2]``.
        a_scales: The rank-5 activation scales,
            ``[num_scale_rows, K_groups, 32, 4, 4]``, in ``float8_e4m3fn``
            for NVFP4 or ``float8_e8m0fnu`` for MXFP8.
        b_scales: The rank-6 weight scales,
            ``[num_experts, N_groups, K_groups, 32, 4, 4]``, permuted on the
            ``N`` axis like ``weight``, in the dtype of ``a_scales``.
        expert_start_indices: The rank-1 ``uint32`` row offset where each
            expert group starts in ``hidden_states``.
        a_scale_offsets: The rank-1 offset of each group's first scale tile
            in ``a_scales``. The output scales use the same offsets.
        expert_ids: The rank-1 ``int32`` expert ID of each group, with
            ``num_experts`` entries.
        expert_usage_stats_host: The host tensor holding
            ``[max_tokens_per_expert, num_active_experts]``.
        expert_scales: The optional ``float32`` per-expert scales,
            ``[num_experts]``, that multiply the matmul output. ``None`` uses
            ``1.0`` for every expert. Defaults to ``None``.
        c_input_scales: The optional per-expert input scales of the NVFP4
            output quantization. MXFP8 ignores them. ``None`` uses ``1.0``
            for every expert. Defaults to ``None``.
        estimated_total_m: The optional host scalar estimate of the rows in
            the call, a performance hint. ``None`` passes
            ``max_tokens_per_expert`` in its place. Defaults to ``None``.
        activation: The ``GatedActivation`` applied
            to each ``(gate, up)`` pair, with its ``alpha`` and ``limit``. It
            must not set ``gated_activation_fn``. ``None`` applies
            ``GatedActivation()``, plain SiLU. Defaults to ``None``.
        a_row_scales: The optional ``bfloat16`` per-row input scales,
            ``[total_tokens]``. The op multiplies the gate and up values of
            row ``m`` by ``a_row_scales[m]`` and by the expert scale before
            the activation. NVFP4 only. Defaults to ``None``.
        max_total_m: The upper bound on ``total_tokens`` when its dimension
            is dynamic, or ``0`` when unknown. The graph compiler fuses this
            op into a MegaFFN, one kernel for the gate/up projection, the
            activation, and the down projection, only when the row count is
            static or bounded. The fused kernel checks the real row count
            against this bound at run time. Defaults to ``0``.
        prefill_dynamic_claim: Whether a MegaFFN this op fuses into takes its
            prefill work from a shared counter in place of a fixed
            round-robin share. Set it for a layer that runs beside another
            kernel that occupies SMs, such as a pipeline stage's NCCL send.
            The round-robin share waits until that kernel ends. NVFP4 only;
            MXFP8 and W4A8 ignore it. Defaults to ``False``.

    Returns:
        A tuple ``(c_packed, c_swiglu_scales)``. ``c_packed`` is packed
        NVFP4 ``uint8``, ``[total_tokens, D / 2]``, or ``float8_e4m3fn``,
        ``[total_tokens, D]``, for ``float8_e4m3fn`` activations.
        ``c_swiglu_scales`` has the dtype of ``a_scales`` and shape
        ``[num_scale_rows, ceildiv(D, 4 * group_size), 32, 4, 4]``, where
        ``group_size`` is 16 for NVFP4 and 32 otherwise.

    Raises:
        ValueError: If an argument has the wrong rank.
        ValueError: If ``expert_ids`` is not ``int32`` or
            ``expert_start_indices`` is not ``uint32``.
        ValueError: If ``hidden_states`` and ``weight`` differ in dtype
            outside W4A8.
        ValueError: If ``a_scales`` and ``b_scales`` differ in dtype.
        ValueError: If the tensor arguments are not on one device.
        ValueError: If ``weight`` does not match ``K`` or the length of
            ``expert_ids``.
        ValueError: If a static ``N`` is odd.
        ValueError: If ``activation`` sets ``gated_activation_fn``.
        ValueError: If ``a_row_scales`` is not a rank-1 ``bfloat16`` tensor
            with one entry per row, on the device of ``hidden_states``.
        TypeError: If ``hidden_states`` is neither ``uint8`` nor
            ``float8_e4m3fn``.
        TypeError: If ``a_scales`` is neither ``float8_e4m3fn`` nor
            ``float8_e8m0fnu``.
        TypeError: If ``a_row_scales`` is given for a format other than
            NVFP4.
    """
    _check_rank(2, hidden_states=hidden_states)
    _check_rank(3, weight=weight)
    _check_rank(5, a_scales=a_scales)
    _check_rank(6, b_scales=b_scales)
    _check_rank(1, expert_start_indices=expert_start_indices)
    _check_rank(1, a_scale_offsets=a_scale_offsets)
    _check_rank(1, expert_ids=expert_ids)

    _check_dtype(DType.int32, expert_ids=expert_ids)
    _check_dtype(DType.uint32, expert_start_indices=expert_start_indices)

    is_w4a8 = (
        hidden_states.dtype == DType.float8_e4m3fn
        and weight.dtype == DType.uint8
    )
    if not is_w4a8:
        _check_same_dtype(hidden_states=hidden_states, weight=weight)
    _check_same_dtype(a_scales=a_scales, b_scales=b_scales)

    dummy_scale = ops.broadcast_to(
        ops.constant(1.0, DType.float32, device=hidden_states.device),
        expert_ids.shape,
    )
    if expert_scales is None:
        expert_scales = dummy_scale
    if c_input_scales is None:
        c_input_scales = dummy_scale
    if a_row_scales is not None:
        _check_a_row_scales(a_row_scales, hidden_states, a_scales)

    _check_same_device(
        hidden_states=hidden_states,
        weight=weight,
        a_scales=a_scales,
        b_scales=b_scales,
        expert_start_indices=expert_start_indices,
        a_scale_offsets=a_scale_offsets,
        expert_ids=expert_ids,
        expert_scales=expert_scales,
        c_input_scales=c_input_scales,
    )

    if hidden_states.dtype not in (DType.uint8, DType.float8_e4m3fn):
        raise TypeError(
            "hidden_states dtype must be uint8 (NVFP4/MXFP4) or "
            f"float8_e4m3fn (MXFP8), but got {hidden_states.dtype}"
        )

    if a_scales.dtype not in (DType.float8_e4m3fn, DType.float8_e8m0fnu):
        raise TypeError(
            "a_scales dtype must be float8_e4m3fn (NVFP4) or "
            f"float8_e8m0fnu (MXFP4/MXFP8), but got {a_scales.dtype}"
        )

    weight_k = weight.shape[2] * 2 if is_w4a8 else weight.shape[2]
    hidden_k = hidden_states.shape[1]
    if weight_k != hidden_k or weight.shape[0] != expert_ids.shape[0]:
        raise ValueError(
            "expected weight is of shape [num_experts, *, "
            f"{hidden_k}] but got {weight.shape}"
        )

    activation_params = (activation or GatedActivation()).kernel_parameters()
    activation_name = activation_params["activation"]
    swiglu_alpha = activation_params["swiglu_alpha"]
    swiglu_limit = activation_params["swiglu_limit"]
    activation_name = cast(str, activation_name)
    swiglu_alpha = cast(float, swiglu_alpha)
    swiglu_limit = cast(float, swiglu_limit)

    # N = 2D, so weight.shape[1] must be even and D = N // 2.
    n_dim = weight.shape[1]
    if isinstance(n_dim, StaticDim) and int(n_dim) % 2 != 0:
        raise ValueError(
            f"weight.shape[1] (= N = 2D) must be even, got {n_dim}"
        )
    d_dim = n_dim // 2

    is_mxfp8 = hidden_states.dtype == DType.float8_e4m3fn
    c_packed_type = TensorType(
        dtype=DType.float8_e4m3fn if is_mxfp8 else DType.uint8,
        shape=[hidden_states.shape[0], d_dim if is_mxfp8 else d_dim // 2],
        device=hidden_states.device,
    )
    # c_swiglu_scales shares its per-expert SF tile geometry with a_scales
    # (a_scale_offsets is re-used as c_swiglu_scales's per-expert offsets),
    # so its first dim matches a_scales' first dim. K-groups uses D as the
    # un-packed inner dim.
    SF_ATOM_M = [32, 4]
    SF_ATOM_K = 4
    SF_VECTOR_SIZE = 32 if is_mxfp8 else 16
    SF_K_GROUP_SIZE = SF_ATOM_K * SF_VECTOR_SIZE
    c_swiglu_scales_type = TensorType(
        dtype=a_scales.dtype,
        shape=[
            a_scales.shape[0],
            ceildiv(d_dim, Dim(SF_K_GROUP_SIZE)),
            SF_ATOM_M[0],
            SF_ATOM_M[1],
            SF_ATOM_K,
        ],
        device=hidden_states.device,
    )

    # Emitted as a first-class composite op (lowers 1:1 to the
    # `mo.composite.grouped_matmul_swiglu_nvfp4` kernel) so the MegaFFN fusion
    # can match a typed op rather than a string-keyed `mo.custom`. The
    # activation name rides as a string attribute; its constants ride as
    # rank-0 f32 scalars (see `MO_F32ScalarAttr`).
    results = Graph.current._add_op_generated(
        mo.CompositeGroupedMatmulSwigluNvfp4Op,
        c_packed_type,
        c_swiglu_scales_type,
        hidden_states,
        weight,
        a_scales,
        b_scales,
        expert_start_indices,
        expert_ids,
        a_scale_offsets,
        expert_scales,
        # Unread placeholder when there are no row scales.
        a_row_scales if a_row_scales is not None else expert_scales,
        c_input_scales,
        estimated_total_m
        if estimated_total_m is not None
        else expert_usage_stats_host[0],
        expert_usage_stats_host[1],
        has_a_row_scales=builtin.BoolAttr(a_row_scales is not None),
        activation=builtin.StringAttr(activation_name),
        swiglu_alpha=_float32_attr(swiglu_alpha),
        swiglu_limit=_float32_attr(swiglu_limit),
        max_total_m=builtin.IntegerAttr(builtin.IntegerType(64), max_total_m),
        prefill_dynamic_claim=builtin.BoolAttr(prefill_dynamic_claim),
    )

    return results[0].tensor, results[1].tensor


MEGAFFN_MIMO_N1 = 1024
"""MiMo-V2.6-Flash's gate-up rows per rank: an expert's gate row `i` and its up
row `i` in adjacent N rows, the sigma permutation's output."""
MEGAFFN_MIMO_K1 = 4096
MEGAFFN_MIMO_N2 = 4096
MEGAFFN_MIMO_K2 = MEGAFFN_MIMO_N1 // 2
"""The down leg's K: the gate-up tile's SwiGLU width."""
MEGAFFN_MIMO_SLOT_WORDS = 32
"""`uint32` words per pool slot in the `arrival_count` workspace."""
MEGAFFN_MIMO_GEN_WORD = 8
"""Word of pool 0's line that holds the launch generation: one more after every
launch, and the parity the live half of every pool word is chosen by. A launch
outside the band runs the chain and leaves it alone."""
MEGAFFN_MIMO_HWM_WORD = 24
"""Word of pool 0's line that holds one past the highest pool any launch has
counted, which the next launch's clear walks."""
MEGAFFN_MIMO_SLOTS = 4096
"""Pool slots the counters hold, so the most `(expert, m-block)` pools one
launch may have."""
MEGAFFN_MIMO_COUNTER_WORDS = MEGAFFN_MIMO_SLOTS * MEGAFFN_MIMO_SLOT_WORDS
"""The `arrival_count` buffer's word count."""
MEGAFFN_MIMO_STAGES = 6
"""The tuned K-group pipeline depth: 12 K tiles in flight."""
MEGAFFN_MIMO_TASKS = 16
"""The tuned task ring depth."""
MEGAFFN_MIMO_MAX_EXPERTS = 256
"""The walk's expert-scan width: the most experts one launch can route over."""
MEGAFFN_MIMO_MAX_STAGES = 6
"""The deepest K-group ring whose shared-memory layout fits one CTA."""
MEGAFFN_MIMO_MAX_TASKS = 21
"""The deepest task ring whose slots fit the bytes the kernel reserves."""
MEGAFFN_MIMO_MAX_CTAS = 148
"""The most CTAs the walk may launch: one a multiprocessor on the tuned
pipeline's 224 KiB of shared memory, so every CTA is resident. A shallower ring
would allow more."""


def _megaffn_mimo_static(dim: Dim, name: str) -> int:
    """Returns `dim` as an int, refusing a shape the kernel cannot bind.

    Args:
        dim: The dimension to resolve.
        name: What the dimension belongs to, for the error.

    Returns:
        The dimension's size.

    Raises:
        ValueError: If the dimension is not static.
    """
    if not isinstance(dim, StaticDim):
        raise ValueError(f"megaffn mimo needs a static {name}, got {dim}")
    return int(dim)


def _megaffn_mimo_tail(shape: Sequence[Dim]) -> tuple[int, ...]:
    """Returns a scale tile's shape past its leading dimension, as ints.

    Args:
        shape: The tensor's shape.

    Returns:
        The sizes of every dimension but the first.

    Raises:
        ValueError: If one of them is not static.
    """
    return tuple(
        _megaffn_mimo_static(dim, "scale tile dimension") for dim in shape[1:]
    )


def megaffn_mimo_w4a8(
    hidden_states: TensorValueLike,
    w13: TensorValueLike,
    w2: TensorValueLike,
    a_scales: TensorValueLike,
    w13_scales: TensorValueLike,
    w2_scales: TensorValueLike,
    expert_start_indices: TensorValueLike,
    a_scale_offsets: TensorValueLike,
    expert_ids: TensorValueLike,
    expert_scales_l1: TensorValueLike | None,
    expert_scales_l2: TensorValueLike | None,
    arrival_count: BufferValue,
    *,
    band_rows: int,
    floor_rows: int,
    activation: GatedActivation,
    ctas: int = MEGAFFN_MIMO_MAX_CTAS,
    stages: int = MEGAFFN_MIMO_STAGES,
    tasks: int = MEGAFFN_MIMO_TASKS,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Runs a MoE layer's routed expert FFN: one launch inside its band.

    The op is the TileTensor port ``mega_ffn.mega_ffn_mimo`` (registered by
    ``Kernels/lib/graph_compiler/mega_ffn_mimo.mojo``) of the Moka component
    ``Kernels/moka/kernels/moka_ffn/megaffn_plan.mojo``'s W4A8 build, which
    stays the kernel's specification and its reference. It replaces the chain a
    MiMo MoE layer runs today once its routed rows are quantized -- the fused
    gate-up grouped matmul, the intermediate's requantize, then the down grouped
    matmul -- with one launch that hands the gate-up leg's result to the down
    leg inside the kernel, so no second launch and no per-task host work stand
    between the legs. The quantize that produces its operands stays upstream.

    The regime is the op's own choice, from ``hidden_states``' row count: a step
    whose rows fall in ``floor_rows < M <= band_rows`` takes the one launch, and
    every other step is run by the chain's own kernels from inside this op --
    byte for byte what the graph's ``grouped_matmul_blocked_swiglu`` and
    ``grouped_matmul_block_scaled`` put in the graph, so nothing outside the op
    carries a branch. ``band_rows = 0`` leaves every step on that chain, which
    is how a caller disables the one launch without removing the op. The count
    is a host-side shape value, so a captured device graph records the one arm
    its batch takes.

    The expert tile is 128 weight rows of one expert times a pool of 8 of its
    token rows, and every CTA walks its own share of the launch's tiles (all
    gate-up tiles first, then all down tiles) decoding each tile from the
    routing on the device. A down tile reads its pool's intermediate, which the
    gate-up leg wrote to HBM, once the pool's counter shows all of that pool's
    gate-up tiles done.

    Every operand arrives pre-quantized, as the routed batch's routing pass
    leaves it: :func:`moe_create_indices` produces ``expert_start_indices``,
    ``a_scale_offsets`` and ``expert_ids`` (one group per expert, including
    the empty ones, so a group with no tokens is a zero-width range;
    a ``-1`` id is also accepted and marks a slot the walk skips), and the
    row-indices grouped quantize
    (:func:`grouped_quantize_dynamic_block_scaled_with_row_indices`) produces
    the E4M3 rows and their 5-D scale tiles. At least one expert has rows when
    there are tokens, as ``moe_create_indices`` guarantees. The token row count
    is the model's, so it may be a dynamic dimension.

    The shapes are locked to MiMo-V2.6-Flash's per-rank expert slice at tensor
    parallel 4: ``N1 = 1024`` gate-up rows over ``K1 = 4096``, then ``N2 = 4096``
    down rows over ``K2 = N1 // 2 = 512``, the gate-up tile's SwiGLU width.
    Only the expert count may differ, up to the walk's scan width of 256.

    ``arrival_count`` is a persistent workspace, not per-launch state: create it
    once with ``ops.buffer_create(BufferType(DType.uint32,
    [MEGAFFN_MIMO_COUNTER_WORDS], device), init_value=0)`` and pass the same
    buffer to every call. Each launch counts into one half of every pool word,
    chosen by a generation parity the kernel keeps inside the buffer, and
    clears the half its predecessor used. Zeroing it per launch pins the
    generation and disarms that rotation, and one buffer belongs to one
    serialized launch stream: two overlapping launches would interleave the
    halves.

    Args:
        hidden_states: The routed token rows, group-major, E4M3. Shape
            ``[M, K1]``; group ``g`` holds rows ``expert_start_indices[g]`` up
            to ``expert_start_indices[g + 1]``.
        w13: The gate-up weights as packed E2M1, two values a byte, pre-permuted
            on the N axis with ``sigma(2i) = i, sigma(2i+1) = N1 // 2 + i`` so
            that output column ``2i`` carries gate row ``i`` and column
            ``2i + 1`` its up row, which is the pairing the SwiGLU epilogue
            reads (``max.nn.common_layers.quant_ops.sigma_permute_gate_up`` is
            an in-tree producer of the same permutation). Shape
            ``[E, N1, K1 // 2]``.
        w2: The down weights as packed E2M1. Shape ``[E, N2, K2 // 2]``.
        a_scales: The token scale tiles in the tcgen05 5-D layout, one UE8M0
            scale per 32 elements. Shape ``[scale_rows, K1 // 128, 32, 4, 4]``.
        w13_scales: W13's scale tiles, permuted by the same sigma as its rows.
            Shape ``[E, N1 // 128, K1 // 128, 32, 4, 4]``.
        w2_scales: W2's scale tiles. Shape
            ``[E, N2 // 128, K2 // 128, 32, 4, 4]``.
        expert_start_indices: ``moe_create_indices``' per-group first row in
            ``hidden_states``, ``uint32 [E + 1]``, non-decreasing.
        a_scale_offsets: Each group's first 128-row scale group minus its first
            token row's, ``uint32 [E]``.
        expert_ids: ``moe_create_indices``' weight index per group, ``int32
            [E]``. A group with no tokens is a zero-width range the walk
            skips; ``-1`` marks a slot with no weights, which the walk also
            skips.
        expert_scales_l1: The gate-up leg's output scale per expert id,
            ``float32 [E]``, or ``None`` for a scale of 1.0 on every expert,
            which is what the chain's grouped matmul substitutes for MXFP4 and
            MXFP8 weights. The kernel multiplies the scale into its epilogue,
            so the one launch matches the chain's bytes only if both legs see
            the same scale.
        expert_scales_l2: The down leg's output scale per expert id, on the
            same terms as ``expert_scales_l1``.
        arrival_count: The persistent pool counters, ``uint32
            [MEGAFFN_MIMO_COUNTER_WORDS]``, zeroed once at setup.
        band_rows: The most routed rows that still take the one launch.
            Required, not defaulted, because the band is the whole of the
            policy and an omitted bound would silently keep every step on the
            chain. 0 keeps every step on the chain while the op stays staged,
            counters and all, which is still the op's bookkeeping in the graph;
            a model that wants no op in its graph simply does not call this.
        floor_rows: The fewest routed rows that take the one launch,
            exclusive: a step takes it when ``floor_rows < M <= band_rows``.
            Required on the same terms as ``band_rows``.
        activation: The gated activation, applied by the one launch and by the
            chain alike. Required on the same terms as the bounds: left out,
            the call would run plain ``silu`` where the model's chain -- and
            the op's own default -- rounds through bfloat16. It must not set
            ``gated_activation_fn``, which no kernel fuses.
        ctas: The grid, one CTA per SM by default. The walk's stride, so it
            changes which CTA runs which tile, and the grid must fit the device
            at once: every CTA is co-resident, or a down tile's wait would
            starve behind a queued CTA. At the tuned 224 KiB of shared memory
            that is one CTA per SM. A device that holds fewer CTAs at once runs
            the chain instead.
        stages: The K-group pipeline's depth.
        tasks: The task ring's depth.

    Returns:
        A tuple of the bf16 output ``[M, N2]``, the E4M3 intermediate
        ``[M, K2]`` and the intermediate's 5-D UE8M0 scales
        ``[scale_rows, K2 // 128, 32, 4, 4]``.

    Raises:
        TypeError: If the counters are not a buffer value.
        ValueError: If a dtype, rank or device does not match, the MiMo shapes
            do not hold, the expert count exceeds the walk's scan width, the
            pipeline or task ring depth cannot fit shared memory, the grid is
            past one CTA per SM, the band bounds are negative, or the band's
            ceiling may take more pools than ``arrival_count`` holds.
    """
    hidden_states = TensorValue(hidden_states)
    w13 = TensorValue(w13)
    w2 = TensorValue(w2)
    a_scales = TensorValue(a_scales)
    w13_scales = TensorValue(w13_scales)
    w2_scales = TensorValue(w2_scales)
    expert_start_indices = TensorValue(expert_start_indices)
    a_scale_offsets = TensorValue(a_scale_offsets)
    expert_ids = TensorValue(expert_ids)
    if expert_scales_l1 is None or expert_scales_l2 is None:
        unit_scales = ops.broadcast_to(
            ops.constant(1.0, DType.float32, device=hidden_states.device),
            expert_ids.shape,
        )
        if expert_scales_l1 is None:
            expert_scales_l1 = unit_scales
        if expert_scales_l2 is None:
            expert_scales_l2 = unit_scales
    expert_scales_l1 = TensorValue(expert_scales_l1)
    expert_scales_l2 = TensorValue(expert_scales_l2)

    _check_rank(2, hidden_states=hidden_states)
    _check_rank(3, w13=w13, w2=w2)
    _check_rank(5, a_scales=a_scales)
    _check_rank(6, w13_scales=w13_scales, w2_scales=w2_scales)
    _check_rank(1, expert_start_indices=expert_start_indices)
    _check_rank(
        1,
        a_scale_offsets=a_scale_offsets,
        expert_ids=expert_ids,
        expert_scales_l1=expert_scales_l1,
        expert_scales_l2=expert_scales_l2,
    )
    _check_dtype(DType.float8_e4m3fn, hidden_states=hidden_states)
    _check_dtype(DType.uint8, w13=w13, w2=w2)
    _check_dtype(DType.float8_e8m0fnu, a_scales=a_scales)
    _check_same_dtype(
        a_scales=a_scales, w13_scales=w13_scales, w2_scales=w2_scales
    )
    _check_dtype(DType.uint32, expert_start_indices=expert_start_indices)
    _check_dtype(DType.uint32, a_scale_offsets=a_scale_offsets)
    _check_dtype(DType.int32, expert_ids=expert_ids)
    _check_dtype(
        DType.float32,
        expert_scales_l1=expert_scales_l1,
        expert_scales_l2=expert_scales_l2,
    )
    _check_same_device(
        hidden_states=hidden_states,
        w13=w13,
        w2=w2,
        a_scales=a_scales,
        w13_scales=w13_scales,
        w2_scales=w2_scales,
        expert_start_indices=expert_start_indices,
        a_scale_offsets=a_scale_offsets,
        expert_ids=expert_ids,
        expert_scales_l1=expert_scales_l1,
        expert_scales_l2=expert_scales_l2,
    )
    if not hidden_states.device.is_gpu():
        raise ValueError(
            f"megaffn mimo runs on GPU only, got {hidden_states.device}"
        )
    if not isinstance(arrival_count, BufferValue):
        raise TypeError(
            "megaffn mimo takes its counters as a buffer; create it with"
            " ops.buffer_create and pass that value"
        )
    if arrival_count.device != hidden_states.device:
        raise ValueError(
            "megaffn mimo needs the counters on the tokens' device, got"
            f" {arrival_count.device} and {hidden_states.device}"
        )

    experts_dim = w13.shape[0]
    if not isinstance(experts_dim, StaticDim):
        raise ValueError(
            f"expected a static expert count in w13, got {w13.shape}"
        )
    num_experts = int(experts_dim)
    if num_experts > MEGAFFN_MIMO_MAX_EXPERTS:
        raise ValueError(
            "megaffn mimo's walk scans up to"
            f" {MEGAFFN_MIMO_MAX_EXPERTS} experts, got {num_experts}"
        )
    k1 = _megaffn_mimo_static(hidden_states.shape[1], "hidden_states width")
    n1 = _megaffn_mimo_static(w13.shape[1], "w13 rows")
    n2 = _megaffn_mimo_static(w2.shape[1], "w2 rows")
    if (k1, n1, n2) != (
        MEGAFFN_MIMO_K1,
        MEGAFFN_MIMO_N1,
        MEGAFFN_MIMO_N2,
    ):
        raise ValueError(
            "megaffn mimo runs MiMo-V2.6-Flash's expert slice: K1"
            f" {MEGAFFN_MIMO_K1}, N1 {MEGAFFN_MIMO_N1}, N2 {MEGAFFN_MIMO_N2},"
            f" got K1 {k1}, N1 {n1}, N2 {n2}"
        )
    k2 = _megaffn_mimo_static(w2.shape[2], "w2 width") * 2
    if k2 != MEGAFFN_MIMO_K2:
        raise ValueError(
            f"w2 packs K2 = {MEGAFFN_MIMO_K2} two a byte, got {w2.shape}"
        )
    if _megaffn_mimo_static(w13.shape[2], "w13 width") * 2 != k1:
        raise ValueError(f"w13 packs K1 two a byte, got {w13.shape}")
    if _megaffn_mimo_static(w2.shape[0], "w2 experts") != num_experts:
        raise ValueError(
            f"w2 and w13 must hold the same experts, got {w2.shape}"
        )
    if (
        _megaffn_mimo_static(w13_scales.shape[0], "w13_scales experts")
        != num_experts
        or _megaffn_mimo_static(w2_scales.shape[0], "w2_scales experts")
        != num_experts
    ):
        raise ValueError(
            "the weight scale tiles are one expert each, got"
            f" {w13_scales.shape} and {w2_scales.shape} for {num_experts}"
            " experts"
        )
    if _megaffn_mimo_tail(a_scales.shape) != (
        MEGAFFN_MIMO_K1 // 128,
        32,
        4,
        4,
    ):
        raise ValueError(
            f"a_scales must be [rows, K1 // 128, 32, 4, 4], got {a_scales.shape}"
        )
    if _megaffn_mimo_tail(w13_scales.shape) != (
        MEGAFFN_MIMO_N1 // 128,
        MEGAFFN_MIMO_K1 // 128,
        32,
        4,
        4,
    ):
        raise ValueError(
            "w13_scales must be [E, N1 // 128, K1 // 128, 32, 4, 4], got"
            f" {w13_scales.shape}"
        )
    if _megaffn_mimo_tail(w2_scales.shape) != (
        MEGAFFN_MIMO_N2 // 128,
        MEGAFFN_MIMO_K2 // 128,
        32,
        4,
        4,
    ):
        raise ValueError(
            "w2_scales must be [E, N2 // 128, K2 // 128, 32, 4, 4], got"
            f" {w2_scales.shape}"
        )
    if (
        _megaffn_mimo_static(
            expert_start_indices.shape[0], "expert_start_indices entries"
        )
        != num_experts + 1
    ):
        raise ValueError(
            "expert_start_indices holds one row offset an expert and the end,"
            f" got {expert_start_indices.shape} for {num_experts} experts"
        )
    for name, value in (
        ("a_scale_offsets", a_scale_offsets),
        ("expert_ids", expert_ids),
        ("expert_scales_l1", expert_scales_l1),
        ("expert_scales_l2", expert_scales_l2),
    ):
        if _megaffn_mimo_static(value.shape[0], name) != num_experts:
            raise ValueError(
                f"{name} holds one entry an expert, got {value.shape} for"
                f" {num_experts} experts"
            )
    _check_rank(1, arrival_count=arrival_count)
    _check_dtype(DType.uint32, arrival_count=arrival_count)
    if int(arrival_count.shape[0]) < MEGAFFN_MIMO_COUNTER_WORDS:
        raise ValueError(
            "megaffn mimo's counters hold"
            f" {MEGAFFN_MIMO_COUNTER_WORDS} words, got {arrival_count.shape}"
        )
    if not 2 <= stages <= MEGAFFN_MIMO_MAX_STAGES:
        raise ValueError(
            "the K-group ring holds 2 to"
            f" {MEGAFFN_MIMO_MAX_STAGES} stages, got {stages}"
        )
    if not 2 <= tasks <= MEGAFFN_MIMO_MAX_TASKS:
        raise ValueError(
            "the task ring holds 2 to"
            f" {MEGAFFN_MIMO_MAX_TASKS} tasks, got {tasks}"
        )
    if not 1 <= ctas <= MEGAFFN_MIMO_MAX_CTAS:
        raise ValueError(
            "megaffn mimo's grid is one CTA per SM, up to"
            f" {MEGAFFN_MIMO_MAX_CTAS} CTAs, got {ctas}: every CTA must be"
            " co-resident, and at the tuned pipeline's shared memory that is"
            " one CTA a multiprocessor"
        )
    rows = hidden_states.shape[0]
    if band_rows < 0 or floor_rows < 0:
        raise ValueError(
            "the band's bounds are routed-row counts, so neither may be"
            f" negative, got floor {floor_rows} and ceiling {band_rows}"
        )
    # The model's row count is symbolic, so bound the widest step the band
    # admits rather than this graph's rows: a ceiling past the pools would
    # otherwise fail a launch while serving.
    if (
        floor_rows < band_rows
        and band_rows // 8 + num_experts > MEGAFFN_MIMO_SLOTS
    ):
        raise ValueError(
            "megaffn mimo walks one pool for 8 token rows of an expert, so a"
            f" band ceiling of {band_rows} rows over {num_experts} experts"
            f" exceeds the {MEGAFFN_MIMO_SLOTS} pools the counters hold"
        )

    results = ops.inplace_custom(
        "megaffn.mimo.w4a8",
        device=hidden_states.device,
        values=[
            hidden_states,
            w13,
            w2,
            a_scales,
            w13_scales,
            w2_scales,
            expert_start_indices,
            a_scale_offsets,
            expert_ids,
            expert_scales_l1,
            expert_scales_l2,
            arrival_count,
        ],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[rows, n2],
                device=hidden_states.device,
            ),
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[rows, k2],
                device=hidden_states.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[a_scales.shape[0], k2 // 128, 32, 4, 4],
                device=hidden_states.device,
            ),
        ],
        parameters={
            "num_experts": num_experts,
            "ctas": ctas,
            "stages": stages,
            "tasks": tasks,
            "band_rows": band_rows,
            "floor_rows": floor_rows,
            **activation.kernel_parameters(),
        },
    )
    return (results[0].tensor, results[1].tensor, results[2].tensor)


MEGAFFN_DSV41_N1 = 4608
"""DeepSeek-V4.1 Flash's gate-up rows per expert: an expert's gate row `i`
and its up row `i` in adjacent N rows, the sigma permutation's output."""
MEGAFFN_DSV41_K1 = 5120
MEGAFFN_DSV41_N2 = 5120
MEGAFFN_DSV41_K2 = 2304
"""The down leg's K: the gate-up tile's SwiGLU width."""
MEGAFFN_DSV41_SLOT_WORDS = 32
"""`uint32` words per pool slot in the `arrival_count` workspace."""
MEGAFFN_DSV41_SLOTS = 4096
"""Pool slots the counters hold, so the most `(expert, m-block)` pools one
launch may have."""
MEGAFFN_DSV41_COUNTER_WORDS = MEGAFFN_DSV41_SLOTS * MEGAFFN_DSV41_SLOT_WORDS
"""The `arrival_count` buffer's word count."""
MEGAFFN_DSV41_MAX_EXPERTS = 128
"""The fused launch's tested expert count, which is the DSV4.1 drafter's own."""


def megaffn_dsv41_w4a8(
    hidden_states: TensorValueLike,
    w13: TensorValueLike,
    w2: TensorValueLike,
    a_scales: TensorValueLike,
    w13_scales: TensorValueLike,
    w2_scales: TensorValueLike,
    expert_start_indices: TensorValueLike,
    a_scale_offsets: TensorValueLike,
    expert_ids: TensorValueLike,
    expert_scales_l1: TensorValueLike,
    expert_scales_l2: TensorValueLike,
    arrival_count: BufferValue | BufferValueLike,
    *,
    slot_weight: TensorValueLike | None = None,
    activation: GatedActivation | None = None,
    num_experts: int = MEGAFFN_DSV41_MAX_EXPERTS,
) -> TensorValue:
    """Runs a DeepSeek-V4.1 routed FFN as one W4A8 MegaFFN launch.

    The op is the TileTensor port ``megaffn.dsv41.w4a8`` (registered by
    ``Kernels/lib/graph_compiler/mega_ffn.mojo``) of
    ``Kernels/lib/mega_ffn/mega_ffn_dsv41.mojo``'s fused W4A8 kernel. It
    replaces the chain a V4.1 MoE layer whose experts are MXFP4 runs once its
    routed rows are quantized -- the fused gate-up grouped matmul, the clamped
    SwiGLU with its re-quantize, then the down grouped matmul -- with one
    launch that hands the gate-up leg's result to the down leg inside the
    kernel.

    Unlike :func:`grouped_matmul_swiglu`/:func:`grouped_matmul`, whose fusion
    the graph compiler mints from the chain, this op carries ``slot_weight``:
    the drafter multiplies each routed slot's SwiGLU output by its routing
    weight before the down projection, and the weight has to land before the
    intermediate's block amax for the E4M3 codes to be the chain's. Only the
    fused launch implements that, so a batch outside its regime raises instead
    of silently running the chain's; the caller keeps its chain for those.

    The operands arrive pre-quantized, as the layer's routing pass leaves them:
    :func:`grouped_quantize_dynamic_block_scaled` produces the E4M3 rows with
    their 5-D UE8M0 scale tiles, and the experts' W13 has to be stacked
    sigma-permuted on its N axis (``sigma(2i) = i``, ``sigma(2i + 1) =
    N1 / 2 + i``) with its scale tiles permuted alike, as
    :func:`max.nn.common_layers.quant_ops.sigma_permute_gate_up` does for the
    trunk.

    Args:
        hidden_states: The routed rows in group order, E4M3
            ``[M, K1]``. Group ``g`` holds rows
            ``expert_start_indices[g]`` up to ``expert_start_indices[g + 1]``.
        w13: The gate-up weights as packed E2M1, ``[E, N1, K1 / 2]``,
            sigma-permuted on the N axis.
        w2: The down weights as packed E2M1, ``[E, N2, K2 / 2]``.
        a_scales: The tokens' UE8M0 scale tiles, ``[rows, K1 / 128, 32, 4, 4]``.
        w13_scales: W13's scale tiles, ``[E, N1 / 128, K1 / 128, 32, 4, 4]``.
        w2_scales: W2's scale tiles, ``[E, N2 / 128, K2 / 128, 32, 4, 4]``.
        expert_start_indices: Each expert's first row, ``uint32 [E + 1]``.
        a_scale_offsets: Each group's first 128-row scale group minus its first
            token row's, ``uint32 [E]``.
        expert_ids: Each group's expert id, ``int32 [E]``; ``-1`` skips it.
        expert_scales_l1: The gate-up leg's output scale per expert id,
            ``float32 [E]``, typically ones.
        expert_scales_l2: The down leg's output scale per expert id,
            ``float32 [E]``, on the same terms.
        arrival_count: The persistent pool counters, ``uint32
            [MEGAFFN_DSV41_COUNTER_WORDS]``, created once with
            ``ops.buffer_create`` and zeroed at setup. Each launch counts into
            one half of every slot word and clears the half its predecessor
            used, so it must never be re-zeroed per launch and one buffer
            belongs to one serialized launch stream.
        slot_weight: The ``float32 [M]`` routing weight of each row, applied to
            that row's SwiGLU values before the block amax. Defaults to
            ``None``, which reads no weights and puts the op on the trunk's
            epilogue.
        activation: The gated activation. Defaults to plain SiLU; V4.1's is
            ``GatedActivation("silu", limit=10.0)``, the asymmetric clamp.
        num_experts: The routing arrays' expert count, which the weights carry.

    Returns:
        The down projections, bf16 ``[M, N2]``, one row a routed slot and the
        routing weight already applied.

    Raises:
        ValueError: If a rank, dtype or the DSV4.1 Flash expert geometry does
            not match, or the counters are too small.
        TypeError: If ``arrival_count`` is not a buffer value.
    """
    hidden_states = TensorValue(hidden_states)
    w13 = TensorValue(w13)
    w2 = TensorValue(w2)
    a_scales = TensorValue(a_scales)
    w13_scales = TensorValue(w13_scales)
    w2_scales = TensorValue(w2_scales)
    expert_start_indices = TensorValue(expert_start_indices)
    a_scale_offsets = TensorValue(a_scale_offsets)
    expert_ids = TensorValue(expert_ids)
    expert_scales_l1 = TensorValue(expert_scales_l1)
    expert_scales_l2 = TensorValue(expert_scales_l2)
    arrival_count = BufferValue(arrival_count)
    has_slot_weight = slot_weight is not None
    if slot_weight is None:
        # The kernel never reads this operand with `has_slot_weight` off, so
        # an existing routing array stands in rather than a new allocation.
        slot_weight = expert_scales_l1
    slot_weight = TensorValue(slot_weight)

    _check_rank(2, hidden_states=hidden_states)
    _check_rank(3, w13=w13, w2=w2)
    _check_rank(5, a_scales=a_scales)
    _check_rank(6, w13_scales=w13_scales, w2_scales=w2_scales)
    _check_rank(
        1,
        expert_start_indices=expert_start_indices,
        a_scale_offsets=a_scale_offsets,
        expert_ids=expert_ids,
        expert_scales_l1=expert_scales_l1,
        expert_scales_l2=expert_scales_l2,
        slot_weight=slot_weight,
    )
    _check_dtype(DType.float8_e4m3fn, hidden_states=hidden_states)
    _check_dtype(DType.uint8, w13=w13, w2=w2)
    _check_dtype(DType.float8_e8m0fnu, a_scales=a_scales)
    _check_same_dtype(
        a_scales=a_scales, w13_scales=w13_scales, w2_scales=w2_scales
    )
    _check_dtype(DType.uint32, expert_start_indices=expert_start_indices)
    _check_dtype(DType.uint32, a_scale_offsets=a_scale_offsets)
    _check_dtype(DType.int32, expert_ids=expert_ids)
    _check_dtype(DType.float32, slot_weight=slot_weight)
    _check_same_device(
        hidden_states=hidden_states,
        w13=w13,
        w2=w2,
        a_scales=a_scales,
        w13_scales=w13_scales,
        w2_scales=w2_scales,
        expert_start_indices=expert_start_indices,
        a_scale_offsets=a_scale_offsets,
        expert_ids=expert_ids,
        expert_scales_l1=expert_scales_l1,
        expert_scales_l2=expert_scales_l2,
        slot_weight=slot_weight,
    )
    if not hidden_states.device.is_gpu():
        raise ValueError(
            f"megaffn dsv41 runs on GPU only, got {hidden_states.device}"
        )
    if not 1 <= num_experts <= MEGAFFN_DSV41_MAX_EXPERTS:
        raise ValueError(
            "megaffn dsv41 runs up to"
            f" {MEGAFFN_DSV41_MAX_EXPERTS} experts, got {num_experts}"
        )
    shapes = {
        "w13": (w13.shape[1], w13.shape[2]),
        "w2": (w2.shape[1], w2.shape[2]),
        "hidden_states": (hidden_states.shape[1],),
    }
    for name, want in (
        ("w13", (MEGAFFN_DSV41_N1, MEGAFFN_DSV41_K1 // 2)),
        ("w2", (MEGAFFN_DSV41_N2, MEGAFFN_DSV41_K2 // 2)),
        ("hidden_states", (MEGAFFN_DSV41_K1,)),
    ):
        got = tuple(
            int(dim) if isinstance(dim, StaticDim) else dim
            for dim in shapes[name]
        )
        if got != want:
            raise ValueError(
                f"megaffn dsv41 runs the DSV4.1 Flash expert geometry, so"
                f" {name} must be {want}, got {got}"
            )
    if int(arrival_count.shape[0]) < MEGAFFN_DSV41_COUNTER_WORDS:
        raise ValueError(
            "megaffn dsv41's counters hold"
            f" {MEGAFFN_DSV41_COUNTER_WORDS} words, got"
            f" {arrival_count.shape}"
        )

    results = ops.inplace_custom(
        "megaffn.dsv41.w4a8",
        device=hidden_states.device,
        values=[
            hidden_states,
            w13,
            a_scales,
            w13_scales,
            w2,
            w2_scales,
            expert_start_indices,
            expert_ids,
            a_scale_offsets,
            expert_scales_l1,
            expert_scales_l2,
            slot_weight,
            arrival_count,
        ],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[hidden_states.shape[0], MEGAFFN_DSV41_N2],
                device=hidden_states.device,
            )
        ],
        parameters={
            "num_experts": num_experts,
            "has_slot_weight": has_slot_weight,
            **(activation or GatedActivation()).kernel_parameters(),
        },
    )
    return results[0].tensor


def moe_fp8_host_usage_stats(
    usage_stats: TensorValue, num_rows: Dim, num_groups: Dim
) -> TensorValue:
    """Returns the usage stats of an MoE's FP8 grouped matmuls on the host.

    :func:`grouped_dynamic_scaled_fp8_matmul` reads its usage stats from the
    host. Moving device-resident stats there costs a device-to-host copy and
    a stream sync per MoE layer. This op avoids the copy on NVIDIA SM100.

    When ``usage_stats`` is on an accelerator and the graph is built on a
    machine whose accelerator is SM100, the op returns the host tensor
    ``[num_rows, num_groups]`` and copies nothing. ``num_rows`` is an upper
    bound on the largest group. In every other case, the op returns
    ``usage_stats`` unchanged.

    The substitute stats are valid only when every group is active. Pass the
    ``expert_usage_stats`` that :func:`moe_create_indices` returned for this
    call. Quantize the activations with
    :func:`quantize_dynamic_scaled_float8`, which pads the scale rows to 16
    bytes. With unpadded scales, the SM100 matmul sizes its work from
    ``num_rows`` and runs up to ``num_groups`` times more empty blocks than
    the largest group needs.

    Args:
        usage_stats: The ``[max_tokens_per_expert, num_active_experts]``
            tensor from :func:`moe_create_indices`.
        num_rows: The row count of the permuted activations, the length of
            ``token_expert_order``.
        num_groups: The number of expert groups, the length of
            ``expert_ids``.

    Returns:
        A host ``uint32`` tensor of shape ``[2]`` holding
        ``[num_rows, num_groups]`` on SM100, or ``usage_stats`` unchanged.
    """
    if usage_stats.device.is_cpu() or not _is_sm10x_gpu():
        return usage_stats
    return ops.cast(ops.shape_to_tensor([num_rows, num_groups]), DType.uint32)


def grouped_dynamic_scaled_fp8_matmul(
    hidden_states: TensorValue,
    weight: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    out_type: DType = DType.bfloat16,
    static_grid_z: bool = False,
    decode_grid_m_cap: int = 0,
    estimated_total_m: TensorValue | None = None,
) -> TensorValue:
    """Computes a grouped blockwise-scaled FP8 matmul for MoE layers.

    Multiplies each expert group's rows of ``hidden_states`` by that
    expert's transposed weight. ``expert_start_indices`` gives the rows of
    each group, and ``expert_ids`` gives its expert. The op skips a group
    whose expert ID is ``-1``. Activations have one scale per 1x128 block,
    and weights have one scale per 128x128 block. The op runs on NVIDIA
    SM100 and H100 GPUs and on AMD GPUs.

    Args:
        hidden_states: The rank-2 ``float8_e4m3fn`` activations,
            ``[total_tokens, K]``.
        weight: The rank-3 ``float8_e4m3fn`` expert weights, transposed to
            ``[num_experts, N, K]``.
        a_scales: The rank-2 activation scales, ``[K / 128, M_padded]``,
            where ``M_padded`` is at least ``total_tokens``, in ``float32``
            or ``bfloat16``.
        b_scales: The rank-3 weight scales,
            ``[num_experts, N / 128, K / 128]``, in the dtype of
            ``a_scales``.
        expert_start_indices: The rank-1 ``uint32`` row offsets where each
            expert group starts and ends in ``hidden_states``.
        expert_ids: The rank-1 ``int32`` expert ID of each group, with
            ``num_experts`` entries.
        expert_usage_stats_host: The host tensor holding
            ``[max_tokens_per_expert, num_active_experts]``, as
            :func:`moe_fp8_host_usage_stats` returns it.
        input_scale_spec: The activation scale spec, blockwise with block
            size ``(1, 128)``.
        weight_scale_spec: The weight scale spec, blockwise with block size
            ``(128, 128)``.
        out_type: The output dtype. Defaults to ``DType.bfloat16``.
        static_grid_z: Whether to size the work by the static expert count
            in place of the runtime ``num_active_experts``, which makes the
            call safe for graph capture. It is supported only on AMD MI355X
            with float32 scales. Elsewhere, ``True`` fails when the graph
            compiles. Defaults to ``False``.
        decode_grid_m_cap: A bound, derived from the call shape, that keeps
            decode-sized calls safe for graph capture. ``0`` disables it. It
            is supported only on AMD MI355X with float32 scales. Elsewhere, a
            nonzero value raises at run time. Defaults to ``0``.
        estimated_total_m: The optional host scalar estimate of the routed
            rows in the call, a performance hint that SM100 reads. ``None``
            passes ``0``. Defaults to ``None``.

    Returns:
        The product, ``[total_tokens, N]``, in ``out_type`` on the device of
        ``hidden_states``.

    Raises:
        ValueError: If ``weight`` is not rank 3 or ``hidden_states`` is not
            rank 2.
        ValueError: If ``expert_ids`` or ``expert_start_indices`` is not
            rank 1.
        ValueError: If ``a_scales`` is not rank 2 or ``b_scales`` is not
            rank 3.
        ValueError: If ``weight`` does not match the ``K`` of
            ``hidden_states`` or the length of ``expert_ids``.
        ValueError: If either scale spec is not blockwise or has no block
            size.
        ValueError: If the input block size is not ``(1, 128)`` or the
            weight block size is not ``(128, 128)``.
        TypeError: If ``hidden_states`` or ``weight`` is not
            ``float8_e4m3fn``.
        TypeError: If ``a_scales`` and ``b_scales`` differ in dtype, or are
            neither ``float32`` nor ``bfloat16``.
        TypeError: If ``expert_ids`` is not ``int32``.
        TypeError: If ``expert_start_indices`` is not ``uint32``.
    """
    if weight.rank != 3:
        raise ValueError(f"expected weight of rank 3 but got {weight.rank}")

    if hidden_states.rank != 2:
        raise ValueError(
            f"expected hidden_states of rank 2 but got {hidden_states.rank}"
        )

    if (
        weight.shape[2] != hidden_states.shape[1]
        or weight.shape[0] != expert_ids.shape[0]
    ):
        raise ValueError(
            "expected weight is of shape [num_experts, *,"
            f" {hidden_states.shape[1]}] but got {weight.shape}"
        )

    if (hidden_states.dtype != weight.dtype) or (
        hidden_states.dtype != DType.float8_e4m3fn
    ):
        raise TypeError(
            "hidden_states and weight dtypes must be float8_e4m3fn, but got"
            f" {hidden_states.dtype}, {weight.dtype}"
        )

    if (a_scales.dtype != b_scales.dtype) or (
        a_scales.dtype not in (DType.float32, DType.bfloat16)
    ):
        raise TypeError(
            "a_scales and b_scales dtypes must be float32 or bfloat16 and"
            f" match, but got {a_scales.dtype}, {b_scales.dtype}"
        )

    if expert_ids.dtype != DType.int32:
        raise TypeError(
            f"expert_ids dtype must be int32, but got {expert_ids.dtype}"
        )

    if expert_ids.rank != 1:
        raise ValueError(
            f"expected expert_ids of rank 1 but got {expert_ids.rank}"
        )
    if expert_start_indices.dtype != DType.uint32:
        raise TypeError(
            "expert_start_indices dtype must be uint32, but got"
            f" {expert_start_indices.dtype}"
        )
    if expert_start_indices.rank != 1:
        raise ValueError(
            "expected expert_start_indices of rank 1 but got"
            f" {expert_start_indices.rank}"
        )

    if a_scales.rank != 2 or b_scales.rank != 3:
        raise ValueError(
            "expected a_scales of rank 2 and b_scales of rank 3 but got"
            f" {a_scales.rank} and {b_scales.rank}"
        )

    if input_scale_spec.is_block and weight_scale_spec.is_block:
        # a_scale is of shape [ceildiv(K // BLOCK_SIZE), SeqLen-padded]
        # b_scale is of shape [num_of_experts, ceildiv(N // BLOCK_SIZE), ceildiv(K // BLOCK_SIZE)]
        if a_scales.rank != 2:
            raise ValueError(
                f"expected a_scales of rank 2 but got {a_scales.rank}"
            )
        if b_scales.rank != 3:
            raise ValueError(
                f"expected b_scales of rank 3 but got {b_scales.rank}"
            )

        if (
            input_scale_spec.block_size is None
            or weight_scale_spec.block_size is None
        ):
            raise ValueError(
                "both input block_size and weight block_size must be set for"
                " grouped blockwise scaling"
            )

        if (
            input_scale_spec.block_size[0] != 1
            or input_scale_spec.block_size[1] != 128
        ):
            raise ValueError(
                "grouped blockwise scaling only supports (1,128) granularity"
                " for input"
            )
        if (
            weight_scale_spec.block_size[0] != 128
            or weight_scale_spec.block_size[1] != 128
        ):
            raise ValueError(
                "grouped blockwise scaling only supports (128,128) granularity"
                " for weight"
            )
    else:
        raise ValueError("grouped FP8 matmul only supports blockwise scaling")

    decode_grid_m_cap_arg = ops.constant(
        decode_grid_m_cap, dtype=DType.uint32, device=DeviceRef.CPU()
    )
    if estimated_total_m is None:
        estimated_total_m_arg = ops.constant(
            0, dtype=DType.uint32, device=DeviceRef.CPU()
        )
    else:
        estimated_total_m_arg = estimated_total_m.cast(DType.uint32)

    output = ops.custom(
        "matmul.grouped.dynamic.scaled.fp8",
        device=hidden_states.device,
        values=[
            hidden_states,
            weight,
            a_scales,
            b_scales,
            expert_start_indices,
            expert_ids,
            expert_usage_stats_host[0],
            expert_usage_stats_host[1],
            decode_grid_m_cap_arg,
            estimated_total_m_arg,
        ],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[hidden_states.shape[0], weight.shape[1]],
                device=hidden_states.device,
            ),
        ],
        parameters={
            "input_scale_granularity": str(input_scale_spec.granularity),
            "weight_scale_granularity": str(weight_scale_spec.granularity),
            "m_scale_granularity": input_scale_spec.block_size[0],
            "n_scale_granularity": weight_scale_spec.block_size[0],
            "k_scale_granularity": weight_scale_spec.block_size[1],
            "static_grid_z": static_grid_z,
        },
    )[0].tensor

    return output


def _grouped_matmul_rowwise_dynamic_scaled_fp8(
    hidden_states: TensorValue,
    weight: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats_host: TensorValue,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Grouped (ragged MoE) FP8 matmul with rowwise weight + per-token scales.

    Drives ``matmul.grouped.rowwise.dynamic.scaled.fp8`` (NVIDIA SM100 /
    B200). Computes, for each token ``t`` in expert group ``g`` and each output
    channel ``n``::

        out[t, n] = (sum_k a[t, k] * b[expert_ids[g], n, k])
                    * a_scale[t] * b_scale[expert_ids[g], n]

    This is the compressed-tensors FP8-dynamic layout (per-output-channel
    weight scale + per-token dynamic activation scale), e.g.
    ``RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic``. It is distinct
    from :func:`grouped_dynamic_scaled_fp8_matmul`, which handles the
    blockwise (1x128 act / 128x128 weight) layout.

    The kernel applies ``transpose_b=True``: ``weight`` must already be in
    ``[num_experts, N, K]`` orientation (K innermost), and the weight scale is
    per output channel ``N``.

    Args:
        hidden_states: The activations, ``float8_e4m3fn`` rank-2
            ``[total_tokens, K]``.
        weight: The expert weights, ``float8_e4m3fn`` rank-3
            ``[num_experts, N, K]`` (already transposed; K innermost).
        a_scales: Per-token activation scales, ``float32`` rank-2
            ``[total_tokens, 1]``.
        b_scales: Per-output-channel weight scales, ``float32`` rank-3
            ``[num_experts, N, 1]``.
        expert_start_indices: Where each group starts/ends in ``hidden_states``,
            ``uint32`` rank-1.
        expert_ids: The expert id for each group, ``int32`` rank-1.
        expert_usage_stats_host: ``[max_num_tokens_per_expert, num_active_experts]``
            on the host (CPU).
        out_type: The output dtype.

    Returns:
        The matmul output, ``[total_tokens, N]`` in ``out_type``.
    """
    if hidden_states.rank != 2:
        raise ValueError(
            f"expected hidden_states of rank 2 but got {hidden_states.rank}"
        )

    if weight.rank != 3:
        raise ValueError(f"expected weight of rank 3 but got {weight.rank}")

    # transpose_b=True: weight is [E, N, K], so its K dim (axis 2) must match
    # the activation K dim (axis 1).
    if (
        weight.shape[2] != hidden_states.shape[1]
        or weight.shape[0] != expert_ids.shape[0]
    ):
        raise ValueError(
            "expected weight of shape [num_experts, N,"
            f" {hidden_states.shape[1]}] with num_experts ="
            f" {expert_ids.shape[0]} but got {weight.shape}"
        )

    if (hidden_states.dtype != weight.dtype) or (
        hidden_states.dtype != DType.float8_e4m3fn
    ):
        raise TypeError(
            "hidden_states and weight dtypes must be float8_e4m3fn, but got"
            f" {hidden_states.dtype}, {weight.dtype}"
        )

    if a_scales.rank != 2 or b_scales.rank != 3:
        raise ValueError(
            "expected a_scales of rank 2 and b_scales of rank 3 but got"
            f" {a_scales.rank} and {b_scales.rank}"
        )

    if a_scales.dtype != DType.float32 or b_scales.dtype != DType.float32:
        raise TypeError(
            "a_scales and b_scales dtypes must both be float32 for rowwise /"
            f" per-token granularity, but got {a_scales.dtype},"
            f" {b_scales.dtype}"
        )

    # Per-token activation scale: [total_tokens, 1]; per-channel weight scale:
    # [num_experts, N, 1].
    if a_scales.shape[1] != 1:
        raise ValueError(
            "expected per-token a_scales of shape [total_tokens, 1] but got"
            f" {a_scales.shape}"
        )
    if (
        b_scales.shape[2] != 1
        or b_scales.shape[0] != weight.shape[0]
        or b_scales.shape[1] != weight.shape[1]
    ):
        raise ValueError(
            "expected per-channel b_scales of shape [num_experts, N, 1]"
            f" matching weight [num_experts, N, K], but got b_scales"
            f" {b_scales.shape} and weight {weight.shape}"
        )

    if expert_ids.dtype != DType.int32:
        raise TypeError(
            f"expert_ids dtype must be int32, but got {expert_ids.dtype}"
        )

    if expert_ids.rank != 1:
        raise ValueError(
            f"expected expert_ids of rank 1 but got {expert_ids.rank}"
        )

    if expert_start_indices.dtype != DType.uint32:
        raise TypeError(
            "expert_start_indices dtype must be uint32, but got"
            f" {expert_start_indices.dtype}"
        )

    if expert_start_indices.rank != 1:
        raise ValueError(
            "expected expert_start_indices of rank 1 but got"
            f" {expert_start_indices.rank}"
        )

    return ops.custom(
        "matmul.grouped.rowwise.dynamic.scaled.fp8",
        device=hidden_states.device,
        values=[
            hidden_states,
            weight,
            a_scales,
            b_scales,
            expert_start_indices,
            expert_ids,
            expert_usage_stats_host[0],
            expert_usage_stats_host[1],
        ],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[hidden_states.shape[0], weight.shape[1]],
                device=hidden_states.device,
            ),
        ],
    )[0].tensor


def batched_dynamic_scaled_fp8_matmul(
    a: TensorValue,
    b: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Performs a batched blockwise scaled matmul of two tensors with scaling factors.

    Args:
        a: The first tensor to multiply (3D tensor).
        b: The second tensor to multiply, must be transposed (3D tensor).
        a_scales: The scaling factors for the first tensor (3D tensor).
        b_scales: The scaling factors for the second tensor (3D tensor).
        input_scale_spec: The scaling granularity for the input tensor.
        weight_scale_spec: The scaling granularity for the weight tensor.
        out_type: Output dtype.

    Returns:
        The result of the matmul operation.
    """
    if a.dtype != b.dtype:
        raise TypeError(
            f"a and b dtypes must match, but got {a.dtype}, {b.dtype}"
        )

    if a_scales.dtype != b_scales.dtype or a_scales.dtype != DType.float32:
        raise TypeError(
            "a_scales and b_scales dtypes must be float32, but got"
            f" {a_scales.dtype}, {b_scales.dtype}"
        )

    if a.rank != 3 or b.rank != 3:
        raise ValueError("A and B must be rank 3 tensors")

    if a_scales.rank != 3 or b_scales.rank != 3:
        raise ValueError("A_scales and B_scales must be rank 3 tensors")

    if a.shape[0] != b.shape[0]:
        raise ValueError(
            "The batch dimension of b must match the batch dimension of a"
        )

    if a.shape[2] != b.shape[2]:
        raise ValueError("A and B K dimension does not match")

    if a.dtype != b.dtype or a.dtype != DType.float8_e4m3fn:
        raise TypeError(
            f"a and b dtypes must be float8_e4m3fn, but got {a.dtype},"
            f" {b.dtype}"
        )

    if input_scale_spec.is_block and weight_scale_spec.is_block:
        # a_scale is of shape [batch_size, ceildiv(K, BLOCK_SIZE), M-padded]
        # b_scale is of shape [batch_size, ceildiv(N, BLOCK_SIZE), ceildiv(K, BLOCK_SIZE)]
        if a_scales.shape[0] != b_scales.shape[0]:
            raise ValueError(
                "both a_scales and b_scales must have the same shape on the"
                " batch dimension"
            )

        if (
            input_scale_spec.block_size is None
            or weight_scale_spec.block_size is None
        ):
            raise ValueError(
                "both input scale_granularity and weight scale_granularity must"
                " be set for batched blockwise scaling"
            )

        if (
            input_scale_spec.block_size[0] != 1
            or input_scale_spec.block_size[1] != 128
        ):
            raise ValueError(
                "batched blockwise scaling only supports (1,128) granularity"
                " for input"
            )
        if (
            weight_scale_spec.block_size[0] != 128
            or weight_scale_spec.block_size[1] != 128
        ):
            raise ValueError(
                "batched blockwise scaling only supports (128,128) granularity"
                " for weight"
            )
    else:
        raise ValueError("unsupported FP8 scaling granularity")

    result = ops.custom(
        "matmul.batched.dynamic.scaled.fp8",
        device=a.device,
        values=[a, b, a_scales, b_scales],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[a.shape[0], a.shape[1], b.shape[1]],
                device=a.device,
            )
        ],
        parameters={
            "input_scale_granularity": str(input_scale_spec.granularity),
            "weight_scale_granularity": str(weight_scale_spec.granularity),
            "m_scale_granularity": input_scale_spec.block_size[0],
            "n_scale_granularity": weight_scale_spec.block_size[0],
            "k_scale_granularity": weight_scale_spec.block_size[1],
        },
    )[0].tensor

    return result


def quantize_static_scaled_float8(
    x: TensorValue,
    scale: TensorValue,
    scale_is_inverted: bool = True,
    out_type: DType = DType.float8_e4m3fn,
) -> TensorValue:
    """Quantizes a rank-2 tensor to FP8 with a static per-tensor scale.

    Divides each element by ``scale`` in float32 and saturates the result to
    the finite range of ``out_type``. The op runs on GPU only.

    Args:
        x: The rank-2 tensor to quantize, in ``float16``, ``bfloat16``, or
            ``float32``.
        scale: The scalar scale, shape ``[]`` or ``[1]``, on the CPU.
        scale_is_inverted: Whether ``scale`` is the inverted scale. The op
            ignores this value and divides by ``scale`` either way. Defaults
            to ``True``.
        out_type: The FP8 output dtype, ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``. Defaults to ``float8_e4m3fn``.

    Returns:
        The quantized tensor, with the shape of ``x`` and dtype ``out_type``.

    Raises:
        ValueError: If ``scale`` is not a scalar or not on the CPU.
        ValueError: If ``x`` is not rank 2.
        ValueError: If ``x`` is not ``float16``, ``bfloat16``, or
            ``float32``.
    """
    if scale.shape not in [[], [1]]:
        raise ValueError(
            f"expected scale to be a scalar, but got shape of {scale.shape}"
        )

    if x.dtype not in [DType.float16, DType.bfloat16, DType.float32]:
        raise ValueError(
            "expected input dtype to be float16, bfloat16, or float32, but got"
            f" {x.dtype}"
        )

    if x.rank != 2:
        raise ValueError(f"expected input rank to be 2, but got {x.rank}")

    if scale.device != DeviceRef.CPU():
        raise ValueError(f"expected scale to be on CPU, but got {scale.device}")

    return ops.custom(
        "quantization.quantize_static_scaled_float8",
        device=x.device,
        values=[x, scale.reshape([])],
        parameters={"scale_is_inverted": scale_is_inverted},
        out_types=[TensorType(dtype=out_type, shape=x.shape, device=x.device)],
    )[0].tensor


def quantize_tensor_dynamic_scaled_float8(
    input: TensorValue,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    scale_ub: float = 1200.0,
    group_size_or_per_token: int = -1,
    out_type: DType = DType.float8_e4m3fn,
    scales_type: DType = DType.bfloat16,
) -> tuple[TensorValue, TensorValue]:
    """Quantizes a rank-2 tensor to float8 using a dynamic per-tensor scale.

    Args:
        input: The input tensor to quantize.
        input_scale_spec: The scaling granularity for the input tensor.
        weight_scale_spec: The scaling granularity for the weight tensor.
        scale_ub: The upper bound of the scale factor.
        group_size_or_per_token: The group size for quantization. When set to -1,
            the quantization is column-wise.
        out_type: The type of the output tensor.
        scales_type: The type of the scales tensor.

    Returns:
        The quantized tensor and the scales.
    """
    if input.rank != 2:
        raise ValueError("input must be rank 2 tensor")

    if out_type != DType.float8_e4m3fn:
        raise ValueError("out_type must be float8_e4m3fn")

    if not isinstance(input.shape[1], StaticDim):
        raise ValueError(
            "input.shape[1] must be a statically known dimension. Input shape"
            f" received: {input.shape}"
        )

    if not (input_scale_spec.is_tensor and weight_scale_spec.is_tensor):
        raise ValueError(
            "both input and weight must be tensor scaled for tensor scaling"
        )

    if group_size_or_per_token != -1:
        raise ValueError(
            "group_size_or_per_token should be -1 for dynamic tensor scaling so"
            " group_size == num_cols == input.shape[1]"
        )

    result = ops.custom(
        "quantization.quantize_tensor_dynamic_scaled_float8",
        device=input.device,
        values=[
            input,
            ops.constant(scale_ub, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[input.shape[0], input.shape[1]],
                device=input.device,
            ),
            TensorType(
                dtype=scales_type,
                shape=[1, input.shape[0]],
                device=input.device,
            ),
        ],
        parameters={
            "group_size_or_per_token": group_size_or_per_token,
        },
    )

    return result[0].tensor, result[1].tensor


def quantize_dynamic_scaled_float8(
    input: TensorValue,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    scale_ub: float = 1200.0,
    group_size_or_per_token: int = -1,
    out_type: DType = DType.float8_e4m3fn,
    scales_type: DType = DType.bfloat16,
    amax_floor: float = 0.0,
    row_offsets: TensorValue | None = None,
    pow2_scales: bool = False,
) -> tuple[TensorValue, TensorValue]:
    """Quantizes a rank-2 tensor to FP8 with scales computed from its values.

    Each group of ``group_size`` columns in a row gets one scale. With the
    default scale dtypes, the scale is ``min(amax, scale_ub) / fp8_max``.
    ``amax`` is the group's largest absolute value, and ``fp8_max`` is the
    largest finite ``out_type`` value. Each value is divided by its scale
    and saturated to the finite FP8 range. The op runs on GPU only.

    Args:
        input: The tensor to quantize, ``[M, K]``, with a static ``K``.
        input_scale_spec: The activation scale spec. When it or
            ``weight_scale_spec`` is blockwise, both must be.
        weight_scale_spec: The scale spec of the weight of the matmul that
            reads the output.
        scale_ub: The upper bound on a group's amax before the op derives the
            scale. The ``float8_e8m0fnu`` and ``pow2_scales`` paths ignore
            it. Defaults to ``1200.0``.
        group_size_or_per_token: The number of columns per scale, or ``-1``.
            With ``-1``, the group size is ``input_scale_spec.block_size[1]``
            for blockwise specs, and ``K`` (one scale per row) otherwise.
            Defaults to ``-1``.
        out_type: The FP8 output dtype, ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``. Defaults to ``float8_e4m3fn``.
        scales_type: The scale dtype: ``bfloat16``, ``float16``,
            ``float32``, or ``float8_e8m0fnu``. ``float8_e8m0fnu`` is an
            8-bit exponent-only format that gives power-of-two scales, and
            it needs ``float8_e4m3fn`` output. Defaults to ``bfloat16``.
        amax_floor: The lower bound on a group's amax before the op derives
            the scale, for checkpoints trained with a floored activation
            amax. It must be finite and non-negative. A positive value needs
            ``float8_e8m0fnu`` scales or ``pow2_scales``. Defaults to ``0.0``,
            which applies no floor.
        row_offsets: The optional rank-1 ``uint32`` grouped-matmul row
            offsets. The last entry is the number of rows that hold data. The
            op leaves the output and scale rows at or past that count
            unwritten. Defaults to ``None``, which quantizes all ``M`` rows.
        pow2_scales: Whether to derive power-of-two scales, as the
            ``float8_e8m0fnu`` path does, and return them as float32. Needs
            float32 ``scales_type`` and ``float8_e4m3fn`` output. Defaults to
            ``False``.

    Returns:
        A tuple of the quantized tensor, ``[M, K]`` in ``out_type``, and its
        scales, ``[K // group_size, M_padded]`` in ``scales_type``. With
        blockwise specs, ``M_padded`` is ``M`` rounded up to a multiple of
        ``16 // scales_type.size_in_bytes``. Otherwise it is ``M``.

    Raises:
        ValueError: If ``input`` is not rank 2 or its ``K`` is not static.
        ValueError: If ``out_type`` is not ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``.
        ValueError: If only one of the scale specs is blockwise.
        ValueError: If ``amax_floor`` is negative or not finite.
        ValueError: If ``amax_floor`` is positive without ``float8_e8m0fnu``
            scales or ``pow2_scales``, or with ``row_offsets``.
        ValueError: If ``pow2_scales`` is set with a ``scales_type`` other
            than float32, or with ``row_offsets``.
        ValueError: If ``row_offsets`` is not a rank-1 ``uint32`` tensor.
    """
    if pow2_scales and (
        scales_type != DType.float32 or row_offsets is not None
    ):
        raise ValueError(
            "pow2_scales needs float32 scales and no row_offsets, got"
            f" {scales_type}"
        )
    if not math.isfinite(amax_floor) or amax_floor < 0.0:
        raise ValueError(
            f"amax_floor must be finite and non-negative, got {amax_floor}"
        )

    if (
        amax_floor > 0.0
        and scales_type != DType.float8_e8m0fnu
        and not pow2_scales
    ):
        raise ValueError(
            "amax_floor is only supported with float8_e8m0fnu scales, got"
            f" {scales_type}"
        )

    if amax_floor > 0.0 and row_offsets is not None:
        raise ValueError(
            "amax_floor and row_offsets cannot be combined: the row-bounded"
            " op takes no amax_floor parameter"
        )

    group_size, out_types = _dynamic_scaled_float8_quant_out_types(
        input,
        input_scale_spec,
        weight_scale_spec,
        group_size_or_per_token,
        out_type,
        scales_type,
    )

    scale_ub_value = ops.constant(
        scale_ub, DType.float32, device=DeviceRef.CPU()
    )
    if row_offsets is not None:
        if row_offsets.dtype != DType.uint32 or row_offsets.rank != 1:
            raise ValueError(
                "row_offsets must be a rank-1 uint32 tensor, but got"
                f" {row_offsets.rank}-D {row_offsets.dtype}"
            )
        result = ops.custom(
            "quantization.quantize_dynamic_scaled_float8.row_bounded",
            device=input.device,
            values=[input, scale_ub_value, row_offsets],
            out_types=out_types,
            parameters={"group_size_or_per_token": group_size},
        )
        return result[0].tensor, result[1].tensor

    if pow2_scales:
        # A custom op, as for row_offsets: the typed op carries no such
        # attribute, so its fusions never see this variant.
        parameters: dict[str, bool | int | float | str | DType] = {
            "group_size_or_per_token": group_size,
        }
        if amax_floor > 0.0:
            parameters["amax_floor"] = amax_floor
        result = ops.custom(
            "quantization.quantize_dynamic_scaled_float8.pow2_scales",
            device=input.device,
            values=[input, scale_ub_value],
            out_types=out_types,
            parameters=parameters,
        )
        return result[0].tensor, result[1].tensor

    # A typed op, so the graph compiler's RMS-norm and all-reduce fusions can
    # match it.
    output, scales = Graph.current._add_op_generated(
        mo.CompositeQuantizeDynamicScaledFp8Op,
        out_types[0],
        out_types[1],
        input,
        scale_ub_value,
        builtin.IntegerAttr(builtin.IndexType(), group_size),
        _float32_attr(amax_floor) if amax_floor > 0.0 else None,
    )
    return output.tensor, scales.tensor


def _dynamic_scaled_float8_quant_out_types(
    input: TensorValue,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    group_size_or_per_token: int,
    out_type: DType,
    scales_type: DType,
) -> tuple[int, list[TensorType]]:
    """Validates a dynamic-scaled FP8 quantize.

    Returns its group size and ``[quantized, scales]`` output types, shared by
    the standalone and the rms_norm-fused quantize ops so both emit the same
    scale layout.
    """
    if input.rank != 2:
        raise ValueError("input must be rank 2 tensor")

    if out_type not in (DType.float8_e4m3fn, DType.float8_e4m3fnuz):
        raise ValueError("out_type must be float8_e4m3fn or float8_e4m3fnuz")

    if not isinstance(input.shape[1], StaticDim):
        raise ValueError(
            "input.shape[1] must be a statically known dimension. Input shape"
            f" received: {input.shape}"
        )

    if group_size_or_per_token == -1:
        if input_scale_spec.is_block or weight_scale_spec.is_block:
            assert input_scale_spec.block_size is not None
            group_size = input_scale_spec.block_size[1]
        else:
            group_size = int(input.shape[1])
    else:
        group_size = group_size_or_per_token

    a_scales_dim1 = input.shape[0]
    if input_scale_spec.is_block or weight_scale_spec.is_block:
        if not (input_scale_spec.is_block and weight_scale_spec.is_block):
            raise ValueError(
                "both input and weight must be blockwise scaled for blockwise"
                " scaling"
            )

        # For blockwise scaling pad the a_scales to 16 Bytes. This is required by NVIDIA SM90+ TMA instructions
        padding_size = 16 // scales_type.size_in_bytes
        a_scales_dim1 = (
            (input.shape[0] + padding_size - 1) // padding_size
        ) * padding_size

    out_types = [
        TensorType(
            dtype=out_type,
            shape=[input.shape[0], input.shape[1]],
            device=input.device,
        ),
        TensorType(
            dtype=scales_type,
            shape=[input.shape[1] // group_size, a_scales_dim1],
            device=input.device,
        ),
    ]
    return group_size, out_types


def rms_norm_quantize_dynamic_scaled_float8(
    input: TensorValue,
    gamma: TensorValue,
    epsilon: float,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    *,
    weight_offset: float = 0.0,
    multiply_before_cast: bool = False,
    scale_ub: float = 1200.0,
    group_size_or_per_token: int = -1,
    out_type: DType = DType.float8_e4m3fn,
    scales_type: DType = DType.float32,
) -> tuple[TensorValue, TensorValue]:
    """Applies RMSNorm to ``input`` and quantizes the result to FP8.

    Returns the same outputs as :func:`~max.graph.ops.rms_norm` followed by
    :func:`quantize_dynamic_scaled_float8` with the same arguments,
    including the ``[K // group_size, M_padded]`` scale layout. The op
    doesn't return the normalized activation. To get it as well, use
    :func:`rms_norm_quantize_dynamic_scaled_float8_dual`.

    The op takes group scales only, so the group size must be smaller than
    ``K``. The op runs on GPU only.

    Args:
        input: The activation to normalize and quantize, ``[M, K]``, with a
            static ``K``.
        gamma: The RMSNorm weight, ``[K]``, in the dtype of ``input``.
        epsilon: The RMSNorm epsilon.
        input_scale_spec: The activation scale spec. Its ``block_size[1]``
            sets the group size when ``group_size_or_per_token`` is ``-1``.
        weight_scale_spec: The scale spec of the weight of the matmul that
            reads the output. When it or ``input_scale_spec`` is blockwise,
            both must be.
        weight_offset: The constant added to ``gamma``, ``1.0`` for
            Gemma-style norms. Defaults to ``0.0``.
        multiply_before_cast: Whether to multiply by ``gamma`` before the cast
            to the dtype of ``input``. See :func:`~max.graph.ops.rms_norm`.
            Defaults to ``False``.
        scale_ub: The upper bound on a group's largest absolute value before
            the op derives the scale. Defaults to ``1200.0``.
        group_size_or_per_token: The number of columns per scale, a proper
            divisor of ``K``, or ``-1`` to take the group size from
            ``input_scale_spec``. Defaults to ``-1``.
        out_type: The FP8 output dtype, ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``. Defaults to ``float8_e4m3fn``.
        scales_type: The scale dtype. Defaults to ``float32``.

    Returns:
        A tuple of the quantized tensor, ``[M, K]`` in ``out_type``, and its
        scales, ``[K // group_size, M_padded]`` in ``scales_type``. With
        blockwise specs, ``M_padded`` is ``M`` rounded up to a multiple of
        ``16 // scales_type.size_in_bytes``. Otherwise it is ``M``.

    Raises:
        ValueError: If ``input`` is not rank 2 or its ``K`` is not static.
        ValueError: If ``out_type`` is not ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``.
        ValueError: If only one of the scale specs is blockwise.
        ValueError: If the group size is not a proper divisor of ``K``.
        ValueError: If ``gamma`` is not ``[K]`` in the dtype of ``input``.
    """
    group_size, out_types = _dynamic_scaled_float8_quant_out_types(
        input,
        input_scale_spec,
        weight_scale_spec,
        group_size_or_per_token,
        out_type,
        scales_type,
    )
    num_cols = int(input.shape[1])
    if not 0 < group_size < num_cols or num_cols % group_size != 0:
        raise ValueError(
            "rms_norm_quantize_dynamic_scaled_float8 needs a group size that"
            f" is a proper divisor of the row width; got group_size="
            f"{group_size} for {num_cols} columns (per-token scales fuse via"
            " ops.rms_norm + quantize_dynamic_scaled_float8 instead)"
        )
    if gamma.shape != input.shape[-1:] or gamma.dtype != input.dtype:
        raise ValueError(
            f"gamma must be [{num_cols}] in {input.dtype}; got {gamma.shape}"
            f" {gamma.dtype}"
        )

    result = ops.custom(
        "quantization.rms_norm_quantize_dynamic_scaled_float8",
        device=input.device,
        values=[
            input,
            gamma,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
            ops.constant(weight_offset, input.dtype, device=DeviceRef.CPU()),
            ops.constant(scale_ub, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=out_types,
        parameters={
            "group_size_or_per_token": group_size,
            "multiply_before_cast": multiply_before_cast,
        },
    )

    return result[0].tensor, result[1].tensor


def rms_norm_quantize_dynamic_scaled_float8_dual(
    input: TensorValue,
    gamma: TensorValue,
    epsilon: float,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    *,
    weight_offset: float = 0.0,
    multiply_before_cast: bool = False,
    scale_ub: float = 1200.0,
    group_size_or_per_token: int = -1,
    out_type: DType = DType.float8_e4m3fn,
    scales_type: DType = DType.float32,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Applies RMSNorm to ``input`` and returns the result and its FP8 form.

    Returns the normalized activation, plus the same outputs as
    :func:`~max.graph.ops.rms_norm` followed by
    :func:`quantize_dynamic_scaled_float8` with the same arguments,
    including the ``[K // group_size, M_padded]`` scale layout. Use it when
    another op also reads the normalized activation.

    The op takes group scales only, so the group size must be smaller than
    ``K``. The op runs on GPU only.

    Args:
        input: The activation to normalize and quantize, ``[M, K]``, with a
            static ``K``.
        gamma: The RMSNorm weight, ``[K]``, in the dtype of ``input``.
        epsilon: The RMSNorm epsilon.
        input_scale_spec: The activation scale spec. Its ``block_size[1]``
            sets the group size when ``group_size_or_per_token`` is ``-1``.
        weight_scale_spec: The scale spec of the weight of the matmul that
            reads the quantized output. When it or ``input_scale_spec`` is
            blockwise, both must be.
        weight_offset: The constant added to ``gamma``, ``1.0`` for
            Gemma-style norms. Defaults to ``0.0``.
        multiply_before_cast: Whether to multiply by ``gamma`` before the cast
            to the dtype of ``input``. See :func:`~max.graph.ops.rms_norm`.
            Defaults to ``False``.
        scale_ub: The upper bound on a group's largest absolute value before
            the op derives the scale. Defaults to ``1200.0``.
        group_size_or_per_token: The number of columns per scale, a proper
            divisor of ``K``, or ``-1`` to take the group size from
            ``input_scale_spec``. Defaults to ``-1``.
        out_type: The FP8 output dtype, ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``. Defaults to ``float8_e4m3fn``.
        scales_type: The scale dtype. Defaults to ``float32``.

    Returns:
        A tuple of the normalized activation, ``[M, K]`` in the dtype of
        ``input``, the quantized tensor, ``[M, K]`` in ``out_type``, and its
        scales, ``[K // group_size, M_padded]`` in ``scales_type``. With
        blockwise specs, ``M_padded`` is ``M`` rounded up to a multiple of
        ``16 // scales_type.size_in_bytes``. Otherwise it is ``M``.

    Raises:
        ValueError: If ``input`` is not rank 2 or its ``K`` is not static.
        ValueError: If ``out_type`` is not ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``.
        ValueError: If only one of the scale specs is blockwise.
        ValueError: If the group size is not a proper divisor of ``K``.
        ValueError: If ``gamma`` is not ``[K]`` in the dtype of ``input``.
    """
    group_size, out_types = _dynamic_scaled_float8_quant_out_types(
        input,
        input_scale_spec,
        weight_scale_spec,
        group_size_or_per_token,
        out_type,
        scales_type,
    )
    num_cols = int(input.shape[1])
    if not 0 < group_size < num_cols or num_cols % group_size != 0:
        raise ValueError(
            "rms_norm_quantize_dynamic_scaled_float8_dual needs a group size"
            f" that is a proper divisor of the row width; got group_size="
            f"{group_size} for {num_cols} columns"
        )
    if gamma.shape != input.shape[-1:] or gamma.dtype != input.dtype:
        raise ValueError(
            f"gamma must be [{num_cols}] in {input.dtype}; got {gamma.shape}"
            f" {gamma.dtype}"
        )

    result = ops.custom(
        "mo.rms_norm_quantize_dynamic_scaled_float8.dual",
        device=input.device,
        values=[
            input,
            gamma,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
            ops.constant(scale_ub, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(input.dtype, input.shape, device=input.device),
            *out_types,
        ],
        parameters={
            "group_size_or_per_token": group_size,
            "multiply_before_cast": multiply_before_cast,
            "weight_offset": weight_offset,
        },
    )

    return result[0].tensor, result[1].tensor, result[2].tensor


def layer_norm_quantize_dynamic_scaled_float8(
    input: TensorValue,
    gamma: TensorValue,
    beta: TensorValue,
    epsilon: float,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    *,
    scale_ub: float = 1200.0,
    group_size_or_per_token: int = -1,
    out_type: DType = DType.float8_e4m3fn,
    scales_type: DType = DType.float32,
) -> tuple[TensorValue, TensorValue]:
    """Applies layer normalization and quantizes the result to FP8.

    Normalizes each row of ``input`` with a biased layer norm, then
    quantizes the result to FP8 with one dynamic scale per ``group_size``
    columns. The result matches :func:`~max.graph.ops.layer_norm` with
    float32 statistics, rounded to the dtype of ``input``, followed by
    :func:`quantize_dynamic_scaled_float8` with the same arguments. The op
    never writes the normalized activation to memory.

    The group size must be a proper divisor of the row width. For one scale
    per row, call :func:`~max.graph.ops.layer_norm` and then
    :func:`quantize_dynamic_scaled_float8`.

    Args:
        input: The rank-2 activation to normalize and quantize, ``[M, K]``,
            with a static ``K``.
        gamma: The layer norm scale weight, ``[K]``.
        beta: The layer norm bias weight, ``[K]``.
        epsilon: The layer norm epsilon.
        input_scale_spec: The activation scale spec. It supplies the group
            size when ``group_size_or_per_token`` is ``-1``.
        weight_scale_spec: The weight scale spec of the matmul that consumes
            the output.
        scale_ub: The upper bound of the dynamic scale. Defaults to
            ``1200.0``.
        group_size_or_per_token: The columns per scale, or ``-1`` to take the
            activation block size from ``input_scale_spec``. Defaults to
            ``-1``.
        out_type: The FP8 output dtype, ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``. Defaults to ``DType.float8_e4m3fn``.
        scales_type: The scale dtype. Defaults to ``DType.float32``, which
            the blockwise FP8 matmuls require.

    Returns:
        A tuple of the quantized tensor, ``[M, K]`` in ``out_type``, and its
        scales, ``[K // group_size, M_padded]`` in ``scales_type``. With
        blockwise specs, ``M_padded`` is ``M`` rounded up to a multiple of
        ``16 // scales_type.size_in_bytes``. Otherwise it is ``M``.

    Raises:
        ValueError: If ``input`` is not rank 2 or its row width is not
            static.
        ValueError: If ``out_type`` is neither ``float8_e4m3fn`` nor
            ``float8_e4m3fnuz``.
        ValueError: If only one of the scale specs is blockwise.
        ValueError: If the group size is not a proper divisor of the row
            width.
        ValueError: If ``gamma`` or ``beta`` is not ``[K]``.
    """
    group_size, out_types = _dynamic_scaled_float8_quant_out_types(
        input,
        input_scale_spec,
        weight_scale_spec,
        group_size_or_per_token,
        out_type,
        scales_type,
    )
    num_cols = int(input.shape[1])
    if not 0 < group_size < num_cols or num_cols % group_size != 0:
        raise ValueError(
            "layer_norm_quantize_dynamic_scaled_float8 needs a group size that"
            f" is a proper divisor of the row width; got group_size="
            f"{group_size} for {num_cols} columns (per-token scales fuse via"
            " ops.layer_norm + quantize_dynamic_scaled_float8 instead)"
        )
    for name, weight in (("gamma", gamma), ("beta", beta)):
        if weight.shape != input.shape[-1:]:
            raise ValueError(f"{name} must be [{num_cols}]; got {weight.shape}")

    result = ops.custom(
        "mo.layer_norm_quantize_dynamic_scaled_float8",
        device=input.device,
        values=[
            input,
            gamma,
            beta,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
            ops.constant(scale_ub, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=out_types,
        parameters={"group_size_or_per_token": group_size},
    )

    return result[0].tensor, result[1].tensor


def row_invariant_matmul(x: TensorValue, weight: TensorValue) -> TensorValue:
    """Computes ``x @ weight.T`` the same way at every row count.

    Matches ``x @ weight.T`` except that a one-row launch on SM100 runs the
    kernel a multi-row launch runs instead of a GEMV, which reduces ``K`` in
    another order. Each output row is then bit-identical whatever the number
    of rows, which a decode step needs to match its multi-row speculative
    verify.

    Args:
        x: The ``[rows, K]`` BF16 activations.
        weight: The ``[N, K]`` BF16 weight.

    Returns:
        The ``[rows, N]`` BF16 product.

    Raises:
        ValueError: If an operand is not a rank-2 BF16 tensor, or the two
            ``K`` differ.
    """
    for name, value in (("x", x), ("weight", weight)):
        if value.dtype != DType.bfloat16 or value.rank != 2:
            raise ValueError(
                f"row_invariant_matmul takes rank-2 BF16 operands; {name} is"
                f" {value.dtype} of rank {value.rank}"
            )
    if x.shape[1] != weight.shape[1]:
        raise ValueError(
            f"row_invariant_matmul: x has K={x.shape[1]}, weight has"
            f" K={weight.shape[1]}"
        )
    return ops.custom(
        "mo.matmul.row_invariant",
        device=x.device,
        values=[x, weight],
        out_types=[
            TensorType(
                DType.bfloat16, [x.shape[0], weight.shape[0]], device=x.device
            )
        ],
    )[0].tensor


def quantize_dynamic_scaled_float8_grouped_mx(
    input: TensorValue,
    group_starts: TensorValue,
    scale_offsets: TensorValue,
    num_scale_rows: DimLike,
    amax_floor: float = 0.0,
) -> tuple[TensorValue, TensorValue]:
    """Quantizes group-sorted rows to fp8 with the grouped GEMM's MX scales.

    The codes and scales are :func:`quantize_dynamic_scaled_float8`'s with
    ``group_size_or_per_token=128`` and ``float8_e8m0fnu`` scales, bit for
    bit. Each scale is repeated over its four 32-element MX groups and stored
    at the scale row :func:`grouped_matmul_block_scaled` reads for its
    activation row, given the same ``group_starts`` (its
    ``expert_start_indices``) and ``scale_offsets`` (its ``a_scale_offsets``).
    The rest of each group's last 128-row tile is zeroed and tiles no group
    reaches are left unwritten; the GEMM multiplies neither into a stored
    row. Rows past the last group get codes only.

    Args:
        input: ``[rows, K]`` activations, rows sorted by group; ``K`` must be
            static and a multiple of 128.
        group_starts: ``[groups + 1]`` uint32 exclusive prefix sum of the
            group sizes.
        scale_offsets: ``[groups]`` uint32 per-group scale tile offsets.
        num_scale_rows: Scale rows to allocate, at least every group's
            128-row-aligned extent.
        amax_floor: Lower bound on a group's max-abs, as in
            :func:`quantize_dynamic_scaled_float8`.

    Returns:
        The ``[rows, K]`` ``float8_e4m3fn`` codes and the
        ``[ceildiv(num_scale_rows, 128), K / 128, 32, 4, 4]``
        ``float8_e8m0fnu`` scales.
    """
    if input.rank != 2:
        raise ValueError("input must be rank 2 tensor")
    if not isinstance(input.shape[1], StaticDim):
        raise ValueError(
            "input.shape[1] must be a statically known dimension. Input shape"
            f" received: {input.shape}"
        )
    k = int(input.shape[1])
    if k % 128:
        raise ValueError(f"K={k} is not a multiple of 128")
    _check_rank(1, group_starts=group_starts, scale_offsets=scale_offsets)
    _check_dtype(
        DType.uint32, group_starts=group_starts, scale_offsets=scale_offsets
    )
    if not math.isfinite(amax_floor) or amax_floor < 0.0:
        raise ValueError(
            f"amax_floor must be finite and non-negative, got {amax_floor}"
        )

    parameters: dict[str, bool | int | float | str | DType] = {}
    if amax_floor > 0.0:
        parameters["amax_floor"] = amax_floor

    result = ops.custom(
        "quantization.quantize_dynamic_scaled_float8.grouped_mx",
        device=input.device,
        values=[input, group_starts, scale_offsets],
        out_types=[
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[input.shape[0], k],
                device=input.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[
                    ceildiv(Dim(num_scale_rows), Dim(128)),
                    k // 128,
                    32,
                    4,
                    4,
                ],
                device=input.device,
            ),
        ],
        parameters=parameters,
    )
    return result[0].tensor, result[1].tensor


def quantize_dynamic_scaled_float8_grouped_mx_gather(
    input: TensorValue,
    row_index: TensorValue,
    group_starts: TensorValue,
    scale_offsets: TensorValue,
    num_scale_rows: DimLike,
    amax_floor: float = 0.0,
) -> tuple[TensorValue, TensorValue]:
    """Quantizes ``input`` rows gathered by ``row_index`` into MX scale tiles.

    :func:`quantize_dynamic_scaled_float8_grouped_mx` of ``input[row_index]``,
    bit for bit, without materializing the gathered rows.

    Args:
        input: ``[T, K]`` activations; ``K`` must be static and a multiple
            of 128.
        row_index: ``[rows]`` int32; output row ``m`` quantizes
            ``input[row_index[m]]``.
        group_starts: As :func:`quantize_dynamic_scaled_float8_grouped_mx`.
        scale_offsets: As :func:`quantize_dynamic_scaled_float8_grouped_mx`.
        num_scale_rows: As :func:`quantize_dynamic_scaled_float8_grouped_mx`.
        amax_floor: As :func:`quantize_dynamic_scaled_float8_grouped_mx`.

    Returns:
        The ``[rows, K]`` ``float8_e4m3fn`` codes and the
        ``[ceildiv(num_scale_rows, 128), K / 128, 32, 4, 4]``
        ``float8_e8m0fnu`` scales.
    """
    if input.rank != 2:
        raise ValueError("input must be rank 2 tensor")
    if not isinstance(input.shape[1], StaticDim):
        raise ValueError(
            "input.shape[1] must be a statically known dimension. Input shape"
            f" received: {input.shape}"
        )
    k = int(input.shape[1])
    if k % 128:
        raise ValueError(f"K={k} is not a multiple of 128")
    _check_rank(
        1,
        row_index=row_index,
        group_starts=group_starts,
        scale_offsets=scale_offsets,
    )
    _check_dtype(DType.int32, row_index=row_index)
    _check_dtype(
        DType.uint32, group_starts=group_starts, scale_offsets=scale_offsets
    )
    if not math.isfinite(amax_floor) or amax_floor < 0.0:
        raise ValueError(
            f"amax_floor must be finite and non-negative, got {amax_floor}"
        )

    parameters: dict[str, bool | int | float | str | DType] = {}
    if amax_floor > 0.0:
        parameters["amax_floor"] = amax_floor

    result = ops.custom(
        "quantization.quantize_dynamic_scaled_float8.grouped_mx_gather",
        device=input.device,
        values=[input, row_index, group_starts, scale_offsets],
        out_types=[
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[row_index.shape[0], k],
                device=input.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[
                    ceildiv(Dim(num_scale_rows), Dim(128)),
                    k // 128,
                    32,
                    4,
                    4,
                ],
                device=input.device,
            ),
        ],
        parameters=parameters,
    )
    return result[0].tensor, result[1].tensor


def dynamic_scaled_matmul(
    a: TensorValue,
    b: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    input_scale_spec: InputScaleSpec,
    weight_scale_spec: WeightScaleSpec,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Multiplies two FP8 matrices and applies their scales.

    Computes ``a @ b.T`` on a GPU. The op multiplies each output element by
    the scales of ``a`` and ``b`` that cover it. ``input_scale_spec`` and
    ``weight_scale_spec`` set the scale granularity, and they must form one
    of these pairs:

    - Tensor-wise input and weight scales: ``a_scales`` and ``b_scales`` are
      ``[1, 1]``. When the input scale origin is dynamic, the op checks only
      the shape of ``b_scales``.
    - Column-wise input and row-wise weight scales: one scale per token,
      ``a_scales`` ``[1, M]``, and one per output channel, ``b_scales``
      ``[N, 1]``.
    - Blockwise input and weight scales: float32 ``a_scales``
      ``[ceildiv(K, block_k), M_padded]``, as
      :func:`quantize_dynamic_scaled_float8` writes them, and ``b_scales``
      ``[ceildiv(N, block_n), ceildiv(K, block_k)]``. ``M_padded`` is at
      least ``M``.

    Args:
        a: The rank-2 input, ``[M, K]``, in ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``.
        b: The rank-2 weight, transposed to ``[N, K]``, in the dtype of
            ``a``.
        a_scales: The rank-2 scales for ``a``, in ``bfloat16``, ``float16``,
            or ``float32``.
        b_scales: The rank-2 scales for ``b``, in the dtype of ``a_scales``.
        input_scale_spec: The scale granularity of ``a``.
        weight_scale_spec: The scale granularity of ``b``. For blockwise
            scales, its block size sets ``block_n`` and ``block_k``.
        out_type: The output dtype. Defaults to ``DType.bfloat16``.

    Returns:
        The product, ``[M, N]``, in ``out_type`` on the device of ``a``.

    Raises:
        ValueError: If an argument is not rank 2.
        ValueError: If ``a`` and ``b`` differ in ``K``.
        ValueError: If a scale shape does not match its granularity.
        ValueError: If the scale specs form a pair other than the listed
            ones.
        ValueError: If a blockwise spec has no block size.
        TypeError: If ``a`` and ``b`` differ in dtype, or ``a_scales`` and
            ``b_scales`` differ in dtype.
        TypeError: If blockwise scales are not float32.
    """
    if a.rank != 2 or b.rank != 2 or a_scales.rank != 2 or b_scales.rank != 2:
        raise ValueError("All arguments must be rank 2 tensors")

    if a.shape[1] != b.shape[1]:
        raise ValueError(
            "The second dimension of b must match the second dimension of a"
        )

    if input_scale_spec.is_tensor and weight_scale_spec.is_tensor:
        if input_scale_spec.origin.is_dynamic:
            if not (b_scales.shape[0] == b_scales.shape[1] == 1):
                raise ValueError(
                    "scaler weight tensors must be of shape [1, 1] for dynamic"
                    " tensor scaling"
                )
        else:
            if not (
                a_scales.shape[0]
                == a_scales.shape[1]
                == b_scales.shape[0]
                == b_scales.shape[1]
                == 1
            ):
                raise ValueError(
                    "scaler tensors must be of shape [1, 1] for tensor scaling"
                )

    elif input_scale_spec.is_colwise and weight_scale_spec.is_rowwise:
        if a_scales.shape[0] != 1:
            raise ValueError("only per-token scaling is supported for a")

        if b_scales.shape[1] != 1:
            raise ValueError("only channel-wise scaling is supported for b")

    elif input_scale_spec.is_block or weight_scale_spec.is_block:
        if (
            input_scale_spec.block_size is None
            or weight_scale_spec.block_size is None
        ):
            raise ValueError(
                "both input and weight block size must be set for blockwise"
                " scaling"
            )
        if not (input_scale_spec.is_block and weight_scale_spec.is_block):
            raise ValueError(
                "both input and weight must be blockwise scaled for blockwise"
                " scaling"
            )

        if a_scales.dtype != b_scales.dtype or a_scales.dtype != DType.float32:
            raise TypeError(
                "a_scales and b_scales dtypes must be float32, but got"
                f" {a_scales.dtype}, {b_scales.dtype}"
            )

        # a_scale is of shape [ceildiv(K, BLOCK_SIZE), M-padded]
        # b_scale is of shape [ceildiv(N, BLOCK_SIZE), ceildiv(K, BLOCK_SIZE)]
        if a_scales.shape[0] != b_scales.shape[1]:
            raise ValueError(
                "both a_scales and b_scales must have the same shape on the K"
                f" dimension. got a_scales.shape={a_scales.shape} and"
                f" b_scales.shape={b_scales.shape}"
            )

    else:
        raise ValueError("unsupported FP8 scaling granularity")

    if (a.dtype != b.dtype) or (a_scales.dtype != b_scales.dtype):
        raise TypeError(
            f"a and b dtypes {a.dtype}, {b.dtype} must match, "
            f"as do a and b scales dtypes {a_scales.dtype}, {b_scales.dtype}"
        )

    result = ops.custom(
        "matmul.dynamic_scaled_fp8",
        device=a.device,
        values=[a, b, a_scales, b_scales],
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], b.shape[0]], device=a.device
            )
        ],
        parameters={
            "input_scale_granularity": str(input_scale_spec.granularity),
            "weight_scale_granularity": str(weight_scale_spec.granularity),
            "m_scale_granularity": -1
            if input_scale_spec.block_size is None
            else input_scale_spec.block_size[0],
            "n_scale_granularity": -1
            if weight_scale_spec.block_size is None
            else weight_scale_spec.block_size[0],
            "k_scale_granularity": -1
            if weight_scale_spec.block_size is None
            else weight_scale_spec.block_size[1],
        },
    )[0].tensor

    return result


def dynamic_block_scaled_matmul(
    a: TensorValue,
    b: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    tensor_sf: TensorValue | float = 1.0,
    sf_vector_size: int = 16,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Multiplies two NVFP4 or two MXFP8 matrices with block scales.

    Computes ``a @ b.T`` and multiplies the result by ``tensor_sf``. Each run
    of ``sf_vector_size`` values along ``K`` in ``a`` and ``b`` has its own
    scale. The op runs on NVIDIA SM100 and SM120 GPUs.

    The dtype of ``a`` selects the format:

    - NVFP4: ``a`` and ``b`` are ``uint8``, two 4-bit E2M1 values per byte.
      The scales are ``float8_e4m3fn``, one per 16 values.
    - MXFP8: ``a`` and ``b`` are ``float8_e4m3fn``. The scales are
      ``float8_e8m0fnu`` (E8M0, a power of two), one per 32 values.

    Pass both scale tensors in the rank-5 layout that
    :func:`block_scales_interleave` writes.

    Args:
        a: The rank-2 input, ``[M, K_stored]``, where ``K_stored`` is
            ``K / 2`` for NVFP4 and ``K`` for MXFP8.
        b: The rank-2 weight, transposed to ``[N, K_stored]``, in the dtype
            of ``a``.
        a_scales: The rank-5 scales for ``a``,
            ``[ceildiv(M, 128), ceildiv(K, 4 * sf_vector_size), 32, 4, 4]``.
        b_scales: The rank-5 scales for ``b``,
            ``[ceildiv(N, 128), ceildiv(K, 4 * sf_vector_size), 32, 4, 4]``,
            in the dtype of ``a_scales``.
        tensor_sf: The scalar that multiplies the product, as a Python float
            or a float32 scalar tensor. For NVFP4, pass
            ``weight_scale_2 * input_scale`` as stored, without inverting it.
            Defaults to ``1.0``.
        sf_vector_size: The number of ``K`` values one scale covers: ``16``
            for NVFP4 or ``32`` for MXFP8. Defaults to ``16``.
        out_type: The output dtype. Defaults to ``DType.bfloat16``.

    Returns:
        The product, ``[M, N]``, in ``out_type`` on the device of ``a``.

    Raises:
        ValueError: If ``a`` or ``b`` is not rank 2.
        ValueError: If ``a_scales`` or ``b_scales`` is not rank 5.
        ValueError: If ``a`` and ``b`` differ in ``K_stored``.
        ValueError: If ``a`` is neither ``uint8`` nor ``float8_e4m3fn``.
        ValueError: If the scale dtype or ``sf_vector_size`` does not match
            the format.
        ValueError: If a scale shape does not match ``K``, or the shape of
            ``b_scales`` does not match ``N``.
        TypeError: If ``a`` and ``b`` differ in dtype, or ``a_scales`` and
            ``b_scales`` differ in dtype.
    """
    if a.rank != 2 or b.rank != 2:
        raise ValueError("Both a and b must be rank 2 tensors")
    if a_scales.rank != 5 or b_scales.rank != 5:
        raise ValueError("Both a_scales and b_scales must be rank 5 tensors")

    if a.shape[1] != b.shape[1]:
        raise ValueError(
            "The second dimension of b must match the second dimension of a"
        )

    if (a.dtype != b.dtype) or (a_scales.dtype != b_scales.dtype):
        raise TypeError(
            f"a and b dtypes {a.dtype}, {b.dtype} must match, "
            f"as do a and b scales dtypes {a_scales.dtype}, {b_scales.dtype}"
        )

    # Select the quantization format from the operand dtype.
    if a.dtype == DType.uint8:
        # NVFP4: two e2m1 values packed per uint8, so the logical K is doubled
        # relative to the stored K when sizing the scales.
        if a_scales.dtype != DType.float8_e4m3fn:
            raise ValueError("a_scales dtype must be float8_e4m3fn for NVFP4")
        if sf_vector_size != 16:
            raise ValueError("sf_vector_size must be 16 for NVFP4")
        k_packing = 2
    elif a.dtype == DType.float8_e4m3fn:
        # MXFP8: data is not packed, so the stored K is used directly.
        if a_scales.dtype != DType.float8_e8m0fnu:
            raise ValueError("a_scales dtype must be float8_e8m0fnu for MXFP8")
        if sf_vector_size != 32:
            raise ValueError("sf_vector_size must be 32 for MXFP8")
        k_packing = 1
    else:
        raise ValueError(
            "a dtype must be uint8 (NVFP4) or float8_e4m3fn (MXFP8), got"
            f" {a.dtype}"
        )

    SF_ATOM_M = [32, 4]
    SF_ATOM_K = 4
    SF_MN_GROUP_SIZE = SF_ATOM_M[0] * SF_ATOM_M[1]  # 128
    SF_K_GROUP_SIZE = SF_ATOM_K * sf_vector_size

    # scales tensor shape: [ceildiv(MN, SF_MN_GROUP_SIZE),
    #   ceildiv(K, SF_K_GROUP_SIZE), SF_ATOM_M[0], SF_ATOM_M[1], SF_ATOM_K].
    # For NVFP4 each uint8 packs two values, so the logical K is K * k_packing.
    a_scales_dim_1 = ceildiv(a.shape[1] * k_packing, Dim(SF_K_GROUP_SIZE))
    b_scales_dim_0 = ceildiv(b.shape[0], Dim(SF_MN_GROUP_SIZE))
    b_scales_dim_1 = ceildiv(b.shape[1] * k_packing, Dim(SF_K_GROUP_SIZE))
    scales_dim_2 = SF_ATOM_M[0]
    scales_dim_3 = SF_ATOM_M[1]
    scales_dim_4 = SF_ATOM_K

    if (
        a_scales.shape[1] != a_scales_dim_1
        or a_scales.shape[2] != scales_dim_2
        or a_scales.shape[3] != scales_dim_3
        or a_scales.shape[4] != scales_dim_4
    ):
        raise ValueError(
            "a_scales shape must be"
            f" {a_scales_dim_1, scales_dim_2, scales_dim_3, scales_dim_4}, but"
            f" got {a_scales.shape}"
        )

    if (
        b_scales.shape[0] != b_scales_dim_0
        or b_scales.shape[1] != b_scales_dim_1
        or b_scales.shape[2] != scales_dim_2
        or b_scales.shape[3] != scales_dim_3
        or b_scales.shape[4] != scales_dim_4
    ):
        raise ValueError(
            "b_scales shape must be"
            f" {b_scales_dim_0, b_scales_dim_1, scales_dim_2, scales_dim_3, scales_dim_4},"
            f" but got {b_scales.shape}"
        )

    if a_scales.shape[1] != b_scales.shape[1]:
        raise ValueError(
            "a_scales and b_scales must have the same shape on the K"
            f" dimension. got a_scales.shape={a_scales.shape} and"
            f" b_scales.shape={b_scales.shape}"
        )

    tensor_sf_value: TensorValue
    if isinstance(tensor_sf, float):
        tensor_sf_value = ops.constant(
            tensor_sf, DType.float32, device=DeviceRef.CPU()
        )
    else:
        tensor_sf_value = TensorValue(tensor_sf)

    result = ops.custom(
        "matmul.dynamic.block.scaled",
        device=a.device,
        values=[
            a,
            b,
            a_scales,
            b_scales,
            tensor_sf_value,
        ],
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], b.shape[0]], device=a.device
            )
        ],
        parameters={
            "SF_VECTOR_SIZE": sf_vector_size,
        },
    )[0].tensor

    return result


def block_diagonal_block_scaled_matmul(
    a: TensorValue,
    b: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    groups: int,
    tensor_sf: TensorValue | float = 1.0,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Performs a block-diagonal MXFP8 block-scaled matmul on SM100.

    Block ``g`` of ``groups`` multiplies ``a``'s columns
    ``[g * k, (g + 1) * k)`` by ``b``'s rows ``[g * n, (g + 1) * n)`` and
    writes the output's columns ``[g * n, (g + 1) * n)``: the grouped einsum
    ``bgk,gnk->bgn`` with token-major operands. The blocks run as one batched
    kernel over strided views, so no operand is gathered or transposed.

    Args:
        a: ``[m, groups * k]`` ``float8_e4m3fn``, as
            :func:`quantize_dynamic_block_scaled` produces it.
        b: ``[groups * n, k]`` ``float8_e4m3fn``.
        a_scales: ``a``'s ``float8_e8m0fnu`` scales in the rank-5 SF-atom
            layout ``[ceildiv(m, 128), groups * k / 128, 32, 4, 4]``.
        b_scales: ``b``'s scales in the rank-5 SF-atom layout
            ``[groups * n / 128, k / 128, 32, 4, 4]``.
        groups: The number of diagonal blocks.
        tensor_sf: Scalar multiplier applied to the product.
        out_type: The output dtype.

    Returns:
        The ``[m, groups * n]`` product.

    Raises:
        ValueError: If the operands are not MXFP8 or their shapes do not
            split into ``groups`` blocks of whole scale tiles.
    """
    if a.rank != 2 or b.rank != 2:
        raise ValueError("a and b must be rank 2 tensors")
    if a_scales.rank != 5 or b_scales.rank != 5:
        raise ValueError("a_scales and b_scales must be rank 5 tensors")
    if a.dtype != DType.float8_e4m3fn or b.dtype != DType.float8_e4m3fn:
        raise TypeError(
            f"a and b must be float8_e4m3fn, got {a.dtype}, {b.dtype}"
        )
    if (
        a_scales.dtype != DType.float8_e8m0fnu
        or b_scales.dtype != DType.float8_e8m0fnu
    ):
        raise TypeError("a_scales and b_scales must be float8_e8m0fnu")
    k = int(b.shape[1])
    n_total = int(b.shape[0])
    if groups < 1 or n_total % groups or (n_total // groups) % 128:
        raise ValueError(
            f"b's {n_total} rows must split into {groups} blocks of a"
            " multiple of 128 rows"
        )
    if k % 128 or int(a.shape[1]) != groups * k:
        raise ValueError(
            f"a must have {groups} x {k} columns with {k} a multiple of 128,"
            f" got {a.shape}"
        )
    # The row-tile count is symbolic in m, so only the static dims are checked.
    a_scales_shape = [Dim(d) for d in (groups * k // 128, 32, 4, 4)]
    b_scales_shape = [Dim(d) for d in (n_total // 128, k // 128, 32, 4, 4)]
    if list(a_scales.shape)[1:] != a_scales_shape:
        raise ValueError(
            f"a_scales shape must be [*, {groups * k // 128}, 32, 4, 4], got"
            f" {a_scales.shape}"
        )
    if list(b_scales.shape) != b_scales_shape:
        raise ValueError(
            f"b_scales shape must be {b_scales_shape}, got {b_scales.shape}"
        )

    tensor_sf_value = (
        ops.constant(tensor_sf, DType.float32, device=DeviceRef.CPU())
        if isinstance(tensor_sf, float)
        else TensorValue(tensor_sf)
    )
    return ops.custom(
        "matmul.dynamic.block.scaled.block.diagonal",
        device=a.device,
        values=[a, b, a_scales, b_scales, tensor_sf_value],
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], n_total], device=a.device
            )
        ],
        parameters={"groups": groups, "SF_VECTOR_SIZE": 32},
    )[0].tensor


def _apple_weight_only_block_scaled_matmul(
    a: TensorValue,
    b: TensorValue,
    b_scales: TensorValue,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Apple M5 weight-only NVFP4 (W4A16) matmul: ``out = a @ dequant(b).T``.

    The Apple sibling of :func:`dynamic_block_scaled_matmul`. Unlike the NVIDIA
    SM100 path, the activation ``a`` stays in ``bfloat16`` (it is *not*
    dynamically quantized to FP4) and the weight block scales are plain rank-2
    ``[N, K // 16]`` (not the SM100 rank-5 TCGEN05 interleave). The FP4 weight
    is dequantized to bf16 in-register at the MMA loader seam; weights stay
    packed in DRAM.

    The NVFP4 per-tensor ``weight_scale_2`` scalar is *not* an argument here —
    the caller applies it as a post-matmul graph-level multiply.

    Args:
        a: The bf16 activation, shape ``[M, K]``.
        b: The packed FP4 weight, ``uint8`` shape ``[N, K // 2]`` (two ``e2m1``
            nibbles per byte, low nibble first).
        b_scales: The FP8-E4M3 block scales, ``float8_e4m3fn`` shape
            ``[N, K // 16]`` (block size 16 along K).
        out_type: The output dtype (``bfloat16``, ``float16``, or ``float32``).

    Returns:
        The matmul result, shape ``[M, N]``.
    """
    if a.rank != 2 or b.rank != 2:
        raise ValueError("Both a and b must be rank 2 tensors")
    if b_scales.rank != 2:
        raise ValueError("b_scales must be a rank 2 tensor")
    if a.dtype != DType.bfloat16:
        raise ValueError(f"activation a must be bfloat16, got {a.dtype}")
    if b.dtype != DType.uint8:
        raise ValueError(
            f"weight b must be uint8 (fp4-e2m1fnX2), got {b.dtype}"
        )
    if b_scales.dtype != DType.float8_e4m3fn:
        raise ValueError(
            f"b_scales must be float8_e4m3fn, got {b_scales.dtype}"
        )

    result = ops.custom(
        "matmul.weight.only.block.scaled.apple",
        device=a.device,
        values=[a, b, b_scales],
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], b.shape[0]], device=a.device
            )
        ],
    )[0].tensor

    return result


def _apple_weight_only_scaled_float8_matmul(
    a: TensorValue,
    b: TensorValue,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Apple M5 weight-only FP8 (W8A16) matmul: ``out = a @ dequant(b).T``.

    The FP8 sibling of :func:`_apple_weight_only_block_scaled_matmul`. The
    activation ``a`` stays in ``bfloat16`` (it is *not* dynamically quantized to
    FP8) and the FP8-E4M3 weight ``b`` is widened to f32/bf16 at the point of
    consumption; weights stay ``float8_e4m3fn`` in DRAM. Unlike the NVFP4 sibling
    there is no per-block weight scale to pass -- modelopt static FP8 carries one
    per-tensor scalar ``weight_scale``, which the caller applies as a post-matmul
    graph-level multiply (the FP8 analog of NVFP4's ``weight_scale_2``). So this
    op takes neither a scale nor ``input_scale`` (``input_scale`` cancels for a
    bf16 activation).

    Args:
        a: The bf16 activation, shape ``[M, K]``.
        b: The FP8 weight, ``float8_e4m3fn`` shape ``[N, K]`` (``transpose_b``).
        out_type: The output dtype (``bfloat16``, ``float16``, or ``float32``).

    Returns:
        The raw (unscaled) matmul result, shape ``[M, N]``.
    """
    if a.rank != 2 or b.rank != 2:
        raise ValueError("Both a and b must be rank 2 tensors")
    if a.dtype != DType.bfloat16:
        raise ValueError(f"activation a must be bfloat16, got {a.dtype}")
    if b.dtype != DType.float8_e4m3fn:
        raise ValueError(f"weight b must be float8_e4m3fn, got {b.dtype}")
    if a.shape[1] != b.shape[1]:
        raise ValueError("a and b must share the K dimension (a[M,K], b[N,K])")

    result = ops.custom(
        "matmul.weight.only.scaled.float8.apple",
        device=a.device,
        values=[a, b],
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], b.shape[0]], device=a.device
            )
        ],
    )[0].tensor

    return result


def _apple_int8_w8a8_matmul(
    a: TensorValue,
    b: TensorValue,
    b_scale: TensorValue,
    bias: TensorValue | None = None,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Apple M5 int8 W8A8 matmul: ``out = dequant(quant(a) @ b^T)``.

    Fused single graph op wrapping ``int8_matmul.mojo``: the bf16 activation
    ``a`` is dynamically quantized to int8 (symmetric per-token absmax/127)
    *inside* the op, matmul'd against the pre-quantized int8 weight ``b`` on the
    int8 widening-MMA datapath (int32 accumulate), then dequantized by the
    per-token activation scale times the per-output-channel weight scale (with
    an optional bias added after dequant). Keeping the activation quant inside
    the op avoids materializing the int8 activation + its scales as separate
    graph values (and the extra per-Linear dispatches that entails).

    Args:
        a: The bf16 activation, shape ``[M, K]``.
        b: The int8 weight, shape ``[N, K]`` (``transpose_b``; RTN-quantized
            per output channel at load).
        b_scale: The fp32 per-output-channel weight scale, shape ``[N, 1]`` or
            ``[N]``.
        bias: Optional bias in ``out_type``, shape ``[N]``; added after dequant.
        out_type: The output dtype (``bfloat16``, ``float16``, or ``float32``).

    Returns:
        The matmul result, shape ``[M, N]``.
    """
    if a.rank != 2 or b.rank != 2:
        raise ValueError("Both a and b must be rank 2 tensors")
    if a.dtype != DType.bfloat16:
        raise ValueError(f"activation a must be bfloat16, got {a.dtype}")
    if b.dtype != DType.int8:
        raise ValueError(f"weight b must be int8, got {b.dtype}")
    if a.shape[1] != b.shape[1]:
        raise ValueError("a and b must share the K dimension (a[M,K], b[N,K])")

    # The kernel narrows the B row stride (K) and the tile-count math (N) to
    # UInt16 (``MmaOpApple``); K or N > 65535 silently overflows and corrupts
    # the output. The in-kernel ``debug_assert`` is a release no-op, so gate it
    # here at graph build (always on). K and N are static for FLUX Linears.
    n_dim, k_dim = b.shape[0], b.shape[1]
    if isinstance(k_dim, StaticDim) and int(k_dim) > 65535:
        raise ValueError(
            "Apple int8 W8A8 matmul: K (b.shape[1]) must be <= 65535 "
            f"(UInt16 stride limit), got {int(k_dim)}"
        )
    if isinstance(n_dim, StaticDim) and int(n_dim) > 65535:
        raise ValueError(
            "Apple int8 W8A8 matmul: N (b.shape[0]) must be <= 65535 "
            f"(UInt16 stride limit), got {int(n_dim)}"
        )

    # The kernel reads a flat per-channel scale ``[N]``; accept the rowwise
    # ``[N, 1]`` weight-scale layout and squeeze it.
    b_scale = b_scale.to(a.device)
    if b_scale.rank == 2:
        b_scale = ops.reshape(b_scale, [b_scale.shape[0]])
    if b_scale.dtype != DType.float32:
        b_scale = ops.cast(b_scale, DType.float32)

    # Custom-op input arity is fixed per registration, so the optional bias is
    # a separate op name (`.bias`), the same idiom as the FP8 fused-QKV op --
    # not a comptime flag on one op.
    op_name = "matmul.int8.w8a8.apple"
    values = [a, b, b_scale]
    if bias is not None:
        op_name += ".bias"
        values.append(ops.cast(bias.to(a.device), out_type))

    result = ops.custom(
        op_name,
        device=a.device,
        values=values,
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], b.shape[0]], device=a.device
            )
        ],
    )[0].tensor

    return result


def dynamic_block_scaled_matmul_amd(
    a: TensorValue,
    b: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Multiplies two MXFP4 or two MXFP8 matrices with block scales on AMD.

    Computes ``a @ b.T`` with float32 accumulation. Each run of 32 values
    along ``K`` has one ``float8_e8m0fnu`` scale, an 8-bit power of two
    (E8M0). Both scale tensors are row-major. The op runs on AMD CDNA4 GPUs.

    The dtype of ``a`` selects the format: ``uint8`` is MXFP4, two 4-bit
    E2M1 values per byte, and ``float8_e4m3fn`` is MXFP8.

    Args:
        a: The rank-2 input, ``[M, K_stored]``, where ``K_stored`` is
            ``K / 2`` for MXFP4 and ``K`` for MXFP8.
        b: The rank-2 weight, transposed to ``[N, K_stored]``, in the dtype
            of ``a``.
        a_scales: The ``float8_e8m0fnu`` scales for ``a``,
            ``[M, ceildiv(K, 32)]``.
        b_scales: The ``float8_e8m0fnu`` scales for ``b``,
            ``[N, ceildiv(K, 32)]``.
        out_type: The output dtype. Defaults to ``DType.bfloat16``.

    Returns:
        The product, ``[M, N]``, in ``out_type`` on the device of ``a``.

    Raises:
        ValueError: If an argument is not rank 2.
        ValueError: If ``a`` and ``b`` differ in ``K_stored``.
        ValueError: If ``a`` is neither ``uint8`` nor ``float8_e4m3fn``.
        ValueError: If ``a_scales`` is not ``float8_e8m0fnu``.
        ValueError: If the second dimension of a scale tensor is not
            ``ceildiv(K, 32)``.
        TypeError: If ``a`` and ``b`` differ in dtype, or ``a_scales`` and
            ``b_scales`` differ in dtype.
    """
    if a.rank != 2 or b.rank != 2:
        raise ValueError("Both a and b must be rank 2 tensors")
    if a_scales.rank != 2 or b_scales.rank != 2:
        raise ValueError("Both a_scales and b_scales must be rank 2 tensors")

    if a.shape[1] != b.shape[1]:
        raise ValueError(
            "The second dimension of b must match the second dimension of a"
        )

    if (a.dtype != b.dtype) or (a_scales.dtype != b_scales.dtype):
        raise TypeError(
            f"a and b dtypes {a.dtype}, {b.dtype} must match, "
            f"as do a and b scales dtypes {a_scales.dtype}, {b_scales.dtype}"
        )

    # The kernel reads raw bytes and takes the packing as a parameter.
    if a.dtype not in (DType.uint8, DType.float8_e4m3fn):
        raise ValueError(
            "A dtype must be uint8 (MXFP4) or float8_e4m3fn (MXFP8), got "
            f"{a.dtype}"
        )

    if a_scales.dtype != DType.float8_e8m0fnu:
        raise ValueError("a_scales dtype must be float8_e8m0fnu")

    elems_per_byte = 2 if a.dtype == DType.uint8 else 1

    # Validate the scale extents here rather than letting a mis-sized tensor
    # reach the kernel, where it reads out of bounds instead of raising.
    MX_SF_VECTOR_SIZE = 32
    expected_a_scales_k = ceildiv(
        a.shape[1] * elems_per_byte, Dim(MX_SF_VECTOR_SIZE)
    )
    if a_scales.shape[1] != expected_a_scales_k:
        raise ValueError(
            f"a_scales shape must be [*, {expected_a_scales_k}] but got "
            f"{a_scales.shape}"
        )
    expected_b_scales_k = ceildiv(
        b.shape[1] * elems_per_byte, Dim(MX_SF_VECTOR_SIZE)
    )
    if b_scales.shape[1] != expected_b_scales_k:
        raise ValueError(
            f"b_scales shape must be [*, {expected_b_scales_k}] but got "
            f"{b_scales.shape}"
        )

    result = ops.custom(
        "matmul.dynamic.block.scaled.amd",
        device=a.device,
        values=[
            a,
            b,
            a_scales,
            b_scales,
        ],
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], b.shape[0]], device=a.device
            )
        ],
        parameters={"lane_bytes": 32 // elems_per_byte},
    )[0].tensor

    return result


_FP6_FORMAT_CODE = {"e2m3": 0, "e3m2": 1}
"""Maps an FP6 element encoding name to the ``FP6_FORMAT`` op parameter."""


def _fp6_format_code(fp6_format: str) -> int:
    """Validates an FP6 encoding name and returns its op parameter value."""
    try:
        return _FP6_FORMAT_CODE[fp6_format]
    except KeyError:
        raise ValueError(
            f"fp6_format must be one of {sorted(_FP6_FORMAT_CODE)}, got "
            f"{fp6_format!r}"
        ) from None


def dynamic_block_scaled_matmul_mxfp6(
    a: TensorValue,
    b: TensorValue,
    a_scales: TensorValue,
    b_scales: TensorValue,
    fp6_format: str = "e2m3",
    out_type: DType = DType.bfloat16,
    preshuffled_b: bool = False,
) -> TensorValue:
    """Performs a matmul of two MXFP6 tensors with E8M0 block scales.

    The FP6 sibling of :func:`dynamic_block_scaled_matmul_amd`. It is a
    separate op rather than another ``lane_bytes`` value because both FP6
    encodings put 24 bytes in a lane, so the byte count cannot choose between
    them -- the encoding travels as its own parameter.

    AMD CDNA4 (gfx950) only.

    Args:
        a: The activations, packed FP6 bytes ``[M, K * 3 // 4]``.
        b: The weights, packed FP6 bytes ``[N, K * 3 // 4]`` (transposed).
        a_scales: E8M0 activation scales ``[M, K // 32]``.
        b_scales: E8M0 weight scales ``[N, K // 32]``.
        fp6_format: The FP6 element encoding, ``"e2m3"`` or ``"e3m2"``.
        out_type: The dtype of the result.
        preshuffled_b: When True, ``b`` and ``b_scales`` must already be in
            the plane-split / packed-scale layouts produced by
            :func:`preshuffle_block_scaled_b` and
            :func:`preshuffle_block_scaled_b_scales` on a ``[1, N, K]`` view.
            Ignored (falls back to the row-major kernel) for small ``M`` --
            see ``mxfp6_block_scaled_matmul_amd``.

    Returns:
        The result of the matmul operation, ``[M, N]``.
    """
    if not _is_amd_gpu():
        raise ValueError(
            "MXFP6 is supported on AMD CDNA4 (gfx950) only: the kernels issue"
            " through the f8f6f4 MFMA, which has no NVIDIA equivalent. Use"
            " float8_e4m3fn or float4_e2m1fnx2 on NVIDIA."
        )
    fp6_code = _fp6_format_code(fp6_format)

    if a.rank != 2 or b.rank != 2:
        raise ValueError("Both a and b must be rank 2 tensors")
    if a_scales.rank != 2 or b_scales.rank != 2:
        raise ValueError("Both a_scales and b_scales must be rank 2 tensors")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            "MXFP6 matmul operands disagree on packed K: "
            f"a={list(a.shape)} b={list(b.shape)} "
            f"a_scales={list(a_scales.shape)} b_scales={list(b_scales.shape)}. "
            "Both operands are byte-packed (four 6-bit codes per three "
            "bytes), so a logical K of n is n * 3 // 4 columns; a mismatch "
            "usually means one side was sized or sharded on the logical width."
        )
    if a.dtype != DType.uint8 or b.dtype != DType.uint8:
        raise ValueError(
            "MXFP6 operands are packed into uint8 (four codes per three "
            f"bytes), got a={a.dtype}, b={b.dtype}"
        )
    if (
        a_scales.dtype != DType.float8_e8m0fnu
        or b_scales.dtype != DType.float8_e8m0fnu
    ):
        raise ValueError("a_scales and b_scales dtypes must be float8_e8m0fnu")

    MX_SF_VECTOR_SIZE = 32
    expected_scales_k = ceildiv(a.shape[1] * 4 // 3, Dim(MX_SF_VECTOR_SIZE))
    if a_scales.shape[1] != expected_scales_k:
        raise ValueError(
            f"a_scales shape must be [*, {expected_scales_k}] but got "
            f"{a_scales.shape}"
        )
    if b_scales.shape[1] != expected_scales_k:
        raise ValueError(
            f"b_scales shape must be [*, {expected_scales_k}] but got "
            f"{b_scales.shape}"
        )

    return ops.custom(
        "matmul.dynamic.block.scaled.mxfp6",
        device=a.device,
        values=[a, b, a_scales, b_scales],
        out_types=[
            TensorType(
                dtype=out_type, shape=[a.shape[0], b.shape[0]], device=a.device
            )
        ],
        parameters={"FP6_FORMAT": fp6_code, "preshuffled_b": preshuffled_b},
    )[0].tensor


def quantize_dynamic_block_scaled_mxfp6(
    input: TensorValue,
    fp6_format: str = "e2m3",
    scales_type: DType = DType.float8_e8m0fnu,
    out_type: DType = DType.uint8,
) -> tuple[TensorValue, TensorValue]:
    """Dynamically quantizes the input tensor to MXFP6.

    Args:
        input: The tensor to quantize, ``[seq_len, hidden_size]`` bf16.
        fp6_format: The FP6 element encoding, ``"e2m3"`` or ``"e3m2"``.
        scales_type: The dtype of the scales tensor.
        out_type: The dtype of the packed output.

    Returns:
        The packed tensor in ``[seq_len, hidden_size * 3 // 4]`` and the scales
        in ``[seq_len, hidden_size // 32]``.
    """
    if not _is_amd_gpu():
        raise ValueError(
            "MXFP6 is supported on AMD CDNA4 (gfx950) only: the kernels issue"
            " through the f8f6f4 MFMA, which has no NVIDIA equivalent. Use"
            " float8_e4m3fn or float4_e2m1fnx2 on NVIDIA."
        )
    fp6_code = _fp6_format_code(fp6_format)

    if input.rank != 2:
        raise ValueError("input tensor must be rank 2 tensor")
    if input.dtype != DType.bfloat16:
        raise ValueError("input tensor dtype must be bfloat16")
    if out_type != DType.uint8:
        raise ValueError("out_type must be uint8 (packed FP6)")
    if scales_type != DType.float8_e8m0fnu:
        raise ValueError("scales_type must be float8_e8m0fnu for MXFP6")

    MX_SF_VECTOR_SIZE = 32
    if int(input.shape[1]) % MX_SF_VECTOR_SIZE != 0:
        raise ValueError(
            "input.shape[1] must be a multiple of the 32-element MX block"
        )

    result = ops.custom(
        "quantization.quantize.dynamic.block.scaled.mxfp6",
        device=input.device,
        values=[input],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[input.shape[0], input.shape[1] * 3 // 4],
                device=input.device,
            ),
            TensorType(
                dtype=scales_type,
                shape=[
                    input.shape[0],
                    ceildiv(input.shape[1], Dim(MX_SF_VECTOR_SIZE)),
                ],
                device=input.device,
            ),
        ],
        parameters={"FP6_FORMAT": fp6_code},
    )

    return result[0].tensor, result[1].tensor


def _mx_dequant(
    op_name: str,
    packed_weights: TensorValue,
    scales: TensorValue,
    out_type: DType,
    *,
    format_name: str,
    element_dtype: DType,
    elements_per_byte: int,
    allowed_out_types: tuple[DType, ...],
) -> TensorValue:
    """Shared implementation of the E8M0 block-32 dequant ops.

    Validates dtypes, ranks and the statically known shapes (the kernels read
    scales on trust), flattens rank 3 weights, and emits ``op_name``.
    """
    block = 32
    if packed_weights.rank not in (2, 3):
        raise ValueError(
            f"packed_weights must be rank 2 or 3, got {packed_weights.rank}"
        )
    if packed_weights.dtype != element_dtype:
        raise ValueError(
            f"{format_name} weights must be {element_dtype}, got"
            f" {packed_weights.dtype}"
        )
    if scales.dtype != DType.float8_e8m0fnu:
        raise ValueError(f"scales must be float8_e8m0fnu, got {scales.dtype}")
    if out_type not in allowed_out_types:
        raise ValueError(
            f"out_type must be one of {[str(t) for t in allowed_out_types]},"
            f" got {out_type}"
        )
    if scales.rank not in (packed_weights.rank, 5):
        raise ValueError(
            f"scales must be rank {packed_weights.rank} (checkpoint layout) or"
            f" rank 5 (SM100 interleaved), got rank {scales.rank}"
        )
    if scales.rank == 5 and packed_weights.rank != 2:
        raise ValueError(
            "interleaved (rank 5) scales are only supported for rank 2 weights"
        )
    if scales.rank == 5 and out_type not in (DType.bfloat16, DType.float32):
        raise ValueError(
            "interleaved (rank 5) scales support only bfloat16 or float32"
            " output"
        )

    # Flatten leading dims if rank 3
    is_batched_weights = packed_weights.rank == 3
    if is_batched_weights:
        e = packed_weights.shape[0]
        n = packed_weights.shape[1]
        k_packed = packed_weights.shape[2]
        packed_weights = ops.reshape(packed_weights, [e * n, k_packed])
        scales = ops.reshape(scales, [e * n, scales.shape[2]])

    rows = packed_weights.shape[0]
    k_stored = packed_weights.shape[1]
    k = k_stored * elements_per_byte  # Unpacked column count

    if isinstance(k_stored, StaticDim):
        k_static = int(k_stored) * elements_per_byte
        if k_static % block != 0:
            raise ValueError(f"K must be a multiple of {block}, got {k_static}")
        if scales.rank == 2:
            if (
                isinstance(scales.shape[1], StaticDim)
                and int(scales.shape[1]) * block != k_static
            ):
                raise ValueError(
                    f"scales {scales.shape} do not match K = {k_static};"
                    f" expected K//{block} = {k_static // block} scale columns"
                )
        elif isinstance(scales.shape[1], StaticDim):
            # One interleaved atom spans 4 scales, i.e. 128 columns.
            expected = -(-k_static // (block * 4))
            if int(scales.shape[1]) != expected:
                raise ValueError(
                    f"scales {scales.shape} do not match K = {k_static};"
                    f" expected ceildiv(K, {block * 4}) = {expected}"
                )
    if isinstance(rows, StaticDim) and isinstance(scales.shape[0], StaticDim):
        expected_rows = int(rows) if scales.rank == 2 else -(-int(rows) // 128)
        if int(scales.shape[0]) != expected_rows:
            raise ValueError(
                f"scales {scales.shape} do not match {int(rows)} rows;"
                f" expected {expected_rows} in dimension 0"
            )
    if scales.rank == 5:
        trailing = [
            int(d) if isinstance(d, StaticDim) else None
            for d in scales.shape[2:]
        ]
        if trailing != [32, 4, 4]:
            raise ValueError(
                f"interleaved scales must end in [32, 4, 4], got {scales.shape}"
            )

    result = ops.custom(
        op_name,
        device=packed_weights.device,
        values=[packed_weights, scales],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[rows, k],
                device=packed_weights.device,
            )
        ],
    )[0].tensor

    # Reshape back if originally rank 3
    if is_batched_weights:
        result = ops.reshape(result, [e, n, k])

    return result


def mxfp4_dequant(
    packed_weights: TensorValue,
    scales: TensorValue,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Dequantizes MXFP4 weights to BF16, float32, or FP8 on a GPU.

    MXFP4 stores 4-bit E2M1 values, two per byte, with one E8M0 scale per 32
    elements along ``K``. E8M0 is an 8-bit exponent-only format, so every
    scale is a power of two. The op multiplies each value by its block's
    scale. It accepts rank-2 weights and rank-3 expert weights.

    Args:
        packed_weights: The ``uint8`` packed weights, two FP4 values per byte,
            ``[N, K // 2]`` or ``[E, N, K // 2]``. ``K`` must be a multiple of
            32.
        scales: The ``float8_e8m0fnu`` block scales. Either the checkpoint
            layout, ``[N, K // 32]`` (``[E, N, K // 32]`` for rank-3 weights),
            or, for rank-2 weights only, the SM100 interleaved layout,
            ``[ceildiv(N, 128), ceildiv(K, 128), 32, 4, 4]``.
        out_type: The output dtype: ``bfloat16``, ``float32``, or
            ``float8_e4m3fn``. FP8 output needs checkpoint-layout scales.
            Defaults to ``DType.bfloat16``.

    Returns:
        The dequantized weights, ``[N, K]`` or ``[E, N, K]``, in ``out_type``.

    Raises:
        ValueError: If ``packed_weights`` is not a rank-2 or rank-3 ``uint8``
            tensor.
        ValueError: If ``scales`` is not ``float8_e8m0fnu``.
        ValueError: If ``out_type`` is not ``bfloat16``, ``float32``, or
            ``float8_e4m3fn``.
        ValueError: If ``scales`` is neither the rank of ``packed_weights``
            nor rank 5.
        ValueError: If rank-5 scales come with rank-3 weights or with
            ``float8_e4m3fn`` output.
        ValueError: If a static ``K`` is not a multiple of 32.
        ValueError: If a static scale dimension doesn't match the weights.
    """
    return _mx_dequant(
        "quantization.dequant.mxfp4",
        packed_weights,
        scales,
        out_type,
        format_name="MXFP4 packed",
        element_dtype=DType.uint8,
        elements_per_byte=2,
        allowed_out_types=(
            DType.bfloat16,
            DType.float32,
            DType.float8_e4m3fn,
        ),
    )


def mxfp8_dequant(
    weights: TensorValue,
    scales: TensorValue,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Dequantizes MXFP8 weights to BF16 or float32 on a GPU.

    MXFP8 stores FP8 E4M3 values with one E8M0 scale per 32 elements along
    ``K``. E8M0 is an 8-bit exponent-only format, so every scale is a power
    of two. The op computes ``weights * 2^(code - 127)`` for each element,
    where ``code`` is the E8M0 code of the element's block. It accepts
    rank-2 weights and rank-3 expert weights.

    The op runs on GPU only.

    Args:
        weights: The ``float8_e4m3fn`` weights, ``[N, K]`` or ``[E, N, K]``.
            ``K`` must be a multiple of 32.
        scales: The ``float8_e8m0fnu`` block scales. Either the checkpoint
            layout, ``[N, K // 32]`` (``[E, N, K // 32]`` for rank-3 weights),
            or, for rank-2 weights only, the SM100 interleaved layout,
            ``[ceildiv(N, 128), ceildiv(K, 128), 32, 4, 4]``.
        out_type: The output dtype, ``bfloat16`` or ``float32``. Defaults to
            ``bfloat16``.

    Returns:
        The dequantized weights, ``[N, K]`` or ``[E, N, K]``, in ``out_type``.

    Raises:
        ValueError: If ``weights`` is not a rank-2 or rank-3
            ``float8_e4m3fn`` tensor.
        ValueError: If ``scales`` is not ``float8_e8m0fnu``.
        ValueError: If ``out_type`` is not ``bfloat16`` or ``float32``.
        ValueError: If ``scales`` is neither the rank of ``weights`` nor
            rank 5, or is rank 5 with rank-3 weights.
        ValueError: If a static ``K`` is not a multiple of 32.
        ValueError: If a static scale dimension doesn't match the layout.
    """
    return _mx_dequant(
        "quantization.dequant.mxfp8",
        weights,
        scales,
        out_type,
        format_name="MXFP8",
        element_dtype=DType.float8_e4m3fn,
        elements_per_byte=1,
        allowed_out_types=(DType.bfloat16, DType.float32),
    )


def mxfp6_dequant(
    packed_weights: TensorValue,
    scales: TensorValue,
    fp6_format: str = "e2m3",
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Dequantizes MXFP6 packed weights to BF16 or FP8 on GPU.

    The FP6 sibling of :func:`mxfp4_dequant`. Supports rank 2
    ``[N, K * 3 // 4]`` and rank 3 ``[E, N, K * 3 // 4]`` inputs; for rank 3
    the leading dims are flattened, dequantized, and reshaped back.

    Args:
        packed_weights: Packed FP6 bytes, four codes per three bytes.
        scales: Block scales in ``float8_e8m0fnu``, ``[..., N, K // 32]``.
        fp6_format: The FP6 element encoding, ``"e2m3"`` or ``"e3m2"``.
        out_type: Output dtype (``bfloat16`` or ``float8_e4m3fn``).

    Returns:
        The dequantized tensor, ``[N, K]`` or ``[E, N, K]``.
    """
    if not _is_amd_gpu():
        raise ValueError(
            "MXFP6 is supported on AMD CDNA4 (gfx950) only: the kernels issue"
            " through the f8f6f4 MFMA, which has no NVIDIA equivalent. Use"
            " float8_e4m3fn or float4_e2m1fnx2 on NVIDIA."
        )
    fp6_code = _fp6_format_code(fp6_format)

    if packed_weights.rank not in (2, 3):
        raise ValueError(
            f"packed_weights must be rank 2 or 3, got {packed_weights.rank}"
        )
    if scales.rank != packed_weights.rank:
        raise ValueError(
            f"scales rank ({scales.rank}) must match packed_weights rank"
            f" ({packed_weights.rank})"
        )
    if packed_weights.dtype != DType.uint8:
        raise ValueError(
            f"packed_weights must be uint8, got {packed_weights.dtype}"
        )

    is_batched_weights = packed_weights.rank == 3
    if is_batched_weights:
        e = packed_weights.shape[0]
        n = packed_weights.shape[1]
        k_packed = packed_weights.shape[2]
        packed_weights = ops.reshape(packed_weights, [e * n, k_packed])
        scales = ops.reshape(scales, [e * n, scales.shape[2]])

    rows = packed_weights.shape[0]
    k = packed_weights.shape[1] * 4 // 3  # Unpacked column count

    result = ops.custom(
        "quantization.dequant.mxfp6",
        device=packed_weights.device,
        values=[packed_weights, scales],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[rows, k],
                device=packed_weights.device,
            )
        ],
        parameters={"FP6_FORMAT": fp6_code},
    )[0].tensor

    if is_batched_weights:
        result = ops.reshape(result, [e, n, k])

    return result


def _nvfp4_dequant_tensor_sf(tensor_sf: TensorValue | float) -> TensorValue:
    """Returns the NVFP4 decode scale as the float32 CPU scalar the op reads."""
    if isinstance(tensor_sf, (int, float)):
        return ops.constant(
            float(tensor_sf), DType.float32, device=DeviceRef.CPU()
        )
    if isinstance(tensor_sf, TensorValue):
        return tensor_sf.cast(DType.float32).to(DeviceRef.CPU()).reshape(())
    raise ValueError(
        "tensor_sf must be a number or a single-element tensor, got"
        f" {type(tensor_sf).__name__}"
    )


def nvfp4_dequant(
    packed_weights: TensorValue,
    scales: TensorValue,
    tensor_sf: TensorValue | float = 1.0,
    out_type: DType = DType.bfloat16,
) -> TensorValue:
    """Dequantizes NVFP4 weights to BF16 or float32 on a GPU.

    NVFP4 stores 4-bit E2M1 values, two per byte, with one FP8 E4M3 scale
    per 16 elements along ``K`` and one tensor-wide scale. The op computes
    ``(e2m1(w) * abs(scale)) * tensor_sf`` for each element. It is the graph
    op counterpart of
    ``max.pipelines.weights.fp4_quantization.dequantize_nvfp4``. It accepts
    rank-2 weights and rank-3 expert weights.

    Args:
        packed_weights: The ``uint8`` packed weights, two E2M1 values per
            byte with the low nibble first, ``[N, K // 2]`` or
            ``[E, N, K // 2]``. ``K`` must be a multiple of 16.
        scales: The ``float8_e4m3fn`` block scales. Either the checkpoint
            layout, ``[N, K // 16]`` (``[E, N, K // 16]`` for rank-3 weights),
            or, for rank-2 weights only, the SM100 interleaved layout,
            ``[ceildiv(N, 128), ceildiv(K, 64), 32, 4, 4]``, that
            :func:`quantize_dynamic_block_scaled` returns on SM100 and SM120.
        tensor_sf: The tensor-wide decode scale, the checkpoint's
            ``weight_scale_2``: a Python number or a single-element tensor.
            It is the reciprocal of the encode scale that
            :func:`quantize_dynamic_block_scaled` takes. Defaults to ``1.0``.
        out_type: The output dtype, ``bfloat16`` or ``float32``. Defaults to
            ``bfloat16``.

    Returns:
        The dequantized weights, ``[N, K]`` or ``[E, N, K]``, in ``out_type``.

    Raises:
        ValueError: If ``packed_weights`` is not a rank-2 or rank-3 ``uint8``
            tensor.
        ValueError: If ``scales`` is not ``float8_e4m3fn``.
        ValueError: If ``out_type`` is not ``bfloat16`` or ``float32``.
        ValueError: If ``scales`` is neither the rank of ``packed_weights``
            nor rank 5, or is rank 5 with rank-3 weights.
        ValueError: If a static ``K`` is not a multiple of 16.
        ValueError: If a static scale dimension doesn't match the layout.
        ValueError: If ``tensor_sf`` is neither a number nor a tensor.
    """
    if packed_weights.rank not in (2, 3):
        raise ValueError(
            f"packed_weights must be rank 2 or 3, got {packed_weights.rank}"
        )
    if packed_weights.dtype != DType.uint8:
        raise ValueError(
            f"packed_weights must be uint8, got {packed_weights.dtype}"
        )
    if scales.dtype != DType.float8_e4m3fn:
        raise ValueError(f"scales must be float8_e4m3fn, got {scales.dtype}")
    if out_type not in (DType.bfloat16, DType.float32):
        raise ValueError(
            f"out_type must be bfloat16 or float32, got {out_type}"
        )
    if scales.rank not in (packed_weights.rank, 5):
        raise ValueError(
            f"scales must be rank {packed_weights.rank} (checkpoint layout) or"
            f" rank 5 (SM100 interleaved), got rank {scales.rank}"
        )
    if scales.rank == 5 and packed_weights.rank != 2:
        raise ValueError(
            "interleaved (rank 5) scales are only supported for rank 2"
            " packed_weights"
        )

    is_batched_weights = packed_weights.rank == 3
    if is_batched_weights:
        e = packed_weights.shape[0]
        n = packed_weights.shape[1]
        k_packed = packed_weights.shape[2]
        packed_weights = ops.reshape(packed_weights, [e * n, k_packed])
        scales = ops.reshape(scales, [e * n, scales.shape[2]])

    rows = packed_weights.shape[0]
    k_packed = packed_weights.shape[1]
    k = k_packed * 2  # Unpacked column count

    # The kernel reads scales on trust, so check what is statically known.
    if isinstance(k_packed, StaticDim) and int(k_packed) % 8 != 0:
        raise ValueError(f"K must be a multiple of 16, got {int(k_packed) * 2}")
    if scales.rank == 2:
        if isinstance(k_packed, StaticDim) and isinstance(
            scales.shape[1], StaticDim
        ):
            if int(scales.shape[1]) * 16 != int(k_packed) * 2:
                raise ValueError(
                    f"scales {scales.shape} do not match packed_weights"
                    f" {packed_weights.shape}; expected K//16 ="
                    f" {int(k_packed) * 2 // 16} scale columns"
                )
        if (
            isinstance(rows, StaticDim)
            and isinstance(scales.shape[0], StaticDim)
            and int(scales.shape[0]) != int(rows)
        ):
            raise ValueError(
                f"scales {scales.shape} have a different row count than"
                f" packed_weights {packed_weights.shape}"
            )
    else:
        trailing = [
            int(d) if isinstance(d, StaticDim) else None
            for d in scales.shape[2:]
        ]
        if trailing != [32, 4, 4]:
            raise ValueError(
                f"interleaved scales must end in [32, 4, 4], got {scales.shape}"
            )
        if isinstance(rows, StaticDim) and isinstance(
            scales.shape[0], StaticDim
        ):
            if int(scales.shape[0]) != -(-int(rows) // 128):
                raise ValueError(
                    f"scales {scales.shape} do not match {int(rows)} rows;"
                    f" expected ceildiv(rows, 128) = {-(-int(rows) // 128)}"
                )
        if isinstance(k_packed, StaticDim) and isinstance(
            scales.shape[1], StaticDim
        ):
            if int(scales.shape[1]) != -(-(int(k_packed) * 2) // 64):
                raise ValueError(
                    f"scales {scales.shape} do not match K ="
                    f" {int(k_packed) * 2}; expected ceildiv(K, 64) ="
                    f" {-(-(int(k_packed) * 2) // 64)}"
                )

    result = ops.custom(
        "quantization.dequant.nvfp4",
        device=packed_weights.device,
        values=[
            packed_weights,
            scales,
            _nvfp4_dequant_tensor_sf(tensor_sf),
        ],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[rows, k],
                device=packed_weights.device,
            )
        ],
    )[0].tensor

    if is_batched_weights:
        result = ops.reshape(result, [e, n, k])

    return result


def _is_sm10x_gpu() -> bool:
    """Checks if the current accelerator is NVIDIA SM100+ (Blackwell)."""
    try:
        return accelerator_architecture_name().startswith("sm_10")
    except Exception:
        return False


def _is_sm12x_gpu() -> bool:
    """Checks if the current accelerator is NVIDIA SM120/SM121 (consumer Blackwell)."""
    try:
        return accelerator_architecture_name().startswith("sm_12")
    except Exception:
        return False


def _is_apple_gpu() -> bool:
    """Checks if the current accelerator is an Apple (Metal) GPU."""
    try:
        return accelerator_api() == "metal"
    except Exception:
        return False


def _is_amd_gpu() -> bool:
    """Checks if the current accelerator is an AMD (HIP) GPU."""
    try:
        return accelerator_api() == "hip"
    except Exception:
        return False


def _block_scaled_quantize_out_types(
    rows: Dim,
    cols: Dim,
    name: str,
    sf_vector_size: int,
    scales_type: DType,
    out_type: DType,
    device: DeviceRef,
) -> list[TensorType]:
    """Validates a block-scaled quantize format and returns its output types.

    ``rows`` by ``cols`` is the shape that gets quantized, and ``name`` names
    ``cols`` in the alignment error.
    """
    # Select the quantization format from the output dtype.
    if out_type == DType.uint8:
        # NVFP4 / MXFP4: two e2m1 values packed per output byte.
        if scales_type not in (DType.float8_e4m3fn, DType.float8_e8m0fnu):
            raise ValueError(
                "scales_type must be float8_e4m3fn (NVFP4) or float8_e8m0fnu"
                " (MXFP4)"
            )
        if sf_vector_size not in (16, 32):
            raise ValueError("sf_vector_size must be 16 (NVFP4) or 32 (MXFP4)")
        is_packed = True
    elif out_type == DType.float8_e4m3fn:
        # MXFP8: float8 data, not packed.
        if scales_type != DType.float8_e8m0fnu:
            raise ValueError("scales_type must be float8_e8m0fnu for MXFP8")
        if sf_vector_size != 32:
            raise ValueError("sf_vector_size must be 32 for MXFP8")
        is_packed = False
    else:
        raise ValueError(
            "out_type must be uint8 (FP4) or float8_e4m3fn (MXFP8), got"
            f" {out_type}"
        )

    # MXFP4/MXFP8 (sf_vector_size=32) requires K % 32 because the kernel's
    # 4-thread cooperative scale reduction operates on 32-element groups.
    # NVFP4 (sf_vector_size=16) only requires K % 8.
    k_alignment = (
        sf_vector_size if sf_vector_size == 32 else sf_vector_size // 2
    )
    if int(cols) % k_alignment != 0:
        raise ValueError(f"{name} must be a multiple of {k_alignment}")

    if _is_sm10x_gpu() or _is_sm12x_gpu():
        # SM100 / SM120 TCGEN05: rank-5 interleaved scales layout.
        SF_ATOM_M = [32, 4]
        SF_ATOM_K = 4
        SF_MN_GROUP_SIZE = SF_ATOM_M[0] * SF_ATOM_M[1]  # 128
        SF_K_GROUP_SIZE = SF_ATOM_K * sf_vector_size
        scales_shape: list[Dim | int] = [
            ceildiv(rows, Dim(SF_MN_GROUP_SIZE)),
            ceildiv(cols, Dim(SF_K_GROUP_SIZE)),
            SF_ATOM_M[0],
            SF_ATOM_M[1],
            SF_ATOM_K,
        ]
    else:
        # Default: rank-2 scales [M, K // sf_vector_size].
        # TODO: 2D is a proxy for CDNA4. The optimized layout is likely
        # 6D (32x32 tiles) or 7D (16x16 tiles).
        scales_shape = [
            rows,
            ceildiv(cols, Dim(sf_vector_size)),
        ]

    # FP4 packs two values per output byte; MXFP8 stores one value per element.
    quantized_k = cols // 2 if is_packed else cols
    return [
        TensorType(dtype=out_type, shape=[rows, quantized_k], device=device),
        TensorType(dtype=scales_type, shape=scales_shape, device=device),
    ]


def _tensor_sf_value(tensor_sf: TensorValue | float) -> TensorValue:
    """The tensor-wise scale factor as the quantize ops' operand."""
    if isinstance(tensor_sf, float):
        return ops.constant(tensor_sf, DType.float32, device=DeviceRef.CPU())
    return TensorValue(tensor_sf)


def quantize_dynamic_block_scaled(
    input: TensorValue,
    tensor_sf: TensorValue | float = 1.0,
    sf_vector_size: int = 16,
    scales_type: DType = DType.float8_e4m3fn,
    out_type: DType = DType.uint8,  # fp4-e2m1fnX2
) -> tuple[TensorValue, TensorValue]:
    """Quantizes a BF16 tensor to NVFP4, MXFP4, or MXFP8 with block scales.

    Each block of ``sf_vector_size`` consecutive elements in a row gets one
    scale. ``out_type`` and ``scales_type`` select the format:

    - NVFP4: ``out_type=uint8``, ``float8_e4m3fn`` scales, and
      ``sf_vector_size=16``. Each output byte packs two 4-bit E2M1 values.
    - MXFP4: ``out_type=uint8``, ``float8_e8m0fnu`` scales, and
      ``sf_vector_size=32``.
    - MXFP8: ``out_type=float8_e4m3fn``, ``float8_e8m0fnu`` scales, and
      ``sf_vector_size=32``.

    E8M0 (``float8_e8m0fnu``) is an 8-bit exponent-only format, so its
    scales are powers of two. The op runs on NVIDIA SM100 and SM120 GPUs.
    MXFP4 and MXFP8 also run on AMD CDNA4 (MI355X).

    Args:
        input: The BF16 tensor to quantize, ``[M, K]``, with a static ``K``.
            ``K`` must be a multiple of 32 when ``sf_vector_size`` is 32, and
            a multiple of 8 when it is 16.
        tensor_sf: The tensor-wide encode scale for FP4, as a Python float or
            a float32 scalar tensor. It is the reciprocal of the tensor-wide
            decode scale. MXFP8 and the AMD path ignore it. Defaults to
            ``1.0``.
        sf_vector_size: The number of elements per block scale: 16 for NVFP4,
            or 32 for MXFP4 and MXFP8. Defaults to ``16``.
        scales_type: The scale dtype: ``float8_e4m3fn`` for NVFP4, or
            ``float8_e8m0fnu`` for MXFP4 and MXFP8. Defaults to
            ``float8_e4m3fn``.
        out_type: The output dtype: ``uint8`` for packed FP4, or
            ``float8_e4m3fn`` for MXFP8. Defaults to ``uint8``.

    Returns:
        A tuple of the quantized tensor and its scales. The quantized tensor
        is ``[M, K // 2]`` for FP4 and ``[M, K]`` for MXFP8. On SM100 and
        SM120, the scales use the rank-5 interleaved layout,
        ``[ceildiv(M, 128), ceildiv(K, 4 * sf_vector_size), 32, 4, 4]``. On
        other GPUs, they are ``[M, ceildiv(K, sf_vector_size)]``.

    Raises:
        ValueError: If ``input`` is not a rank-2 BF16 tensor.
        ValueError: If ``out_type`` is not ``uint8`` or ``float8_e4m3fn``.
        ValueError: If ``scales_type`` doesn't match the format:
            ``float8_e4m3fn`` or ``float8_e8m0fnu`` for ``uint8`` output, and
            ``float8_e8m0fnu`` for ``float8_e4m3fn`` output.
        ValueError: If ``sf_vector_size`` doesn't match the format: 16 or 32
            for ``uint8`` output, and 32 for ``float8_e4m3fn`` output.
        ValueError: If ``K`` is not a multiple of 32 for 32-element blocks,
            or of 8 for 16-element blocks.
    """
    if input.rank != 2:
        raise ValueError("input tensor must be rank 2 tensor")

    if input.dtype != DType.bfloat16:
        raise ValueError("input tensor dtype must be bfloat16")

    result = ops.custom(
        "quantization.quantize.dynamic.block.scaled",
        device=input.device,
        values=[input, _tensor_sf_value(tensor_sf)],
        out_types=_block_scaled_quantize_out_types(
            input.shape[0],
            input.shape[1],
            "input.shape[1]",
            sf_vector_size,
            scales_type,
            out_type,
            input.device,
        ),
        parameters={
            "SF_VECTOR_SIZE": sf_vector_size,
        },
    )

    return result[0].tensor, result[1].tensor


def moe_gather_quantize_dynamic_block_scaled(
    input: TensorValue,
    token_expert_order: TensorValue,
    *,
    sf_vector_size: int = 32,
    topk: int,
) -> tuple[TensorValue, TensorValue]:
    """Fused MoE fan-out gather + MXFP8 quantize (AMD CDNA4).

    Sorted row ``p`` reads source token row
    ``token_expert_order[p] // topk`` from ``input`` and quantizes it as
    :func:`quantize_dynamic_block_scaled` does on AMD CDNA4, so the fused
    op's payload and scale bytes match the ``F.gather`` +
    ``quantize_dynamic_block_scaled`` pair it replaces. One launch instead
    of two, and the bf16 fan-out copy never materializes.

    Args:
        input: The per-token activations to quantize. Shape:
            ``[num_tokens, K]``, dtype ``bfloat16``.
        token_expert_order: ``moe_create_indices``'s sorted slot order.
            Shape: ``[num_tokens * topk]``, dtype ``uint32``.
        sf_vector_size: The block size for the scaling factors (32 for
            MXFP8).
        topk: Experts per token; must be positive.

    Returns:
        The quantized tensor ``[num_tokens * topk, K]`` and its rank-2
        ``[num_tokens * topk, K // sf_vector_size]`` E8M0 scales,
        row-major.
    """
    if input.rank != 2:
        raise ValueError("input tensor must be rank 2 tensor")

    if input.dtype != DType.bfloat16:
        raise ValueError("input tensor dtype must be bfloat16")

    if token_expert_order.rank != 1:
        raise ValueError("token_expert_order must be rank 1")

    if token_expert_order.dtype != DType.uint32:
        raise ValueError("token_expert_order dtype must be uint32")

    if sf_vector_size != 32:
        raise ValueError("sf_vector_size must be 32 for MXFP8")

    if topk < 1:
        raise ValueError(f"topk must be positive, got {topk}")

    cols = input.shape[1]
    if isinstance(cols, StaticDim) and int(cols) % sf_vector_size != 0:
        raise ValueError(
            f"input.shape[1] must be a multiple of {sf_vector_size}"
        )

    # Static shapes are checked here; the kernel's launcher re-checks the
    # slot count against the real sizes on every launch, which covers the
    # dynamic-dim graph.
    slots = token_expert_order.shape[0]
    rows = input.shape[0]
    if isinstance(slots, StaticDim) and isinstance(rows, StaticDim):
        if int(slots) != int(rows) * topk:
            raise ValueError(
                f"token_expert_order holds {int(slots)} slots but input has"
                f" {int(rows)} tokens at topk {topk}"
            )

    result = ops.custom(
        "mo.moe.gather.quantize.dynamic.block.scaled",
        device=input.device,
        values=[input, token_expert_order],
        out_types=[
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[slots, cols],
                device=input.device,
            ),
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[slots, ceildiv(cols, Dim(sf_vector_size))],
                device=input.device,
            ),
        ],
        parameters={"SF_VECTOR_SIZE": sf_vector_size, "TOPK": topk},
    )
    return result[0].tensor, result[1].tensor


def moe_sort_gather_quantize_dynamic_block_scaled(
    input: TensorValue,
    topk_ids: TensorValue,
    *,
    sf_vector_size: int = 32,
    topk: int,
    num_experts: int,
    cols: int | None = None,
    cast_cols: int = 0,
) -> tuple[TensorValue, ...]:
    """Fused MoE expert sort + fan-out gather + MXFP8 quantize (AMD CDNA4).

    Produces :func:`moe_create_indices`'s five index outputs plus the fused
    gather+quantize's two, in one graph node. At execution the op picks the
    arm by the real slot count: small launches run the one-launch
    sort+gather+quantize kernel, and the rest run ``moe_create_indices``
    followed by the source-major scatter+quantize, falling back to the
    sorted-row :func:`moe_gather_quantize_dynamic_block_scaled` only on
    rows too wide for the source-major CTA -- the serving graph builds
    once over a dynamic token count, so the slot count is only known at
    execution.

    ``expert_start_indices`` and ``expert_ids`` give each expert the same
    slots as :func:`moe_create_indices`, but the groups can come in another
    order. ``expert_usage_stats`` matches it byte for byte.
    ``token_expert_order``
    and ``restore_token_order`` hold a stable grouping -- per-group
    membership, bijection, and ``restore == order^-1`` -- whose intra-expert
    positions were never load-bearing (the reference kernel's follow a
    relaxed-atomic cursor).

    Args:
        input: The per-token activations to quantize. Shape:
            ``[num_tokens, cols]``, dtype ``bfloat16`` -- or ``float32``,
            which rounds through ``bfloat16`` inside the kernel.
        topk_ids: The flat expert assignments. Shape:
            ``[num_tokens * topk]``, dtype ``int32``.
        sf_vector_size: The block size for the scaling factors (32 for
            MXFP8).
        topk: Experts per token; must be positive.
        num_experts: The expert count.
        cols: The quantized row width ``K``, when it is not ``input``'s own
            width: a producer that writes the activations beside other
            columns of the same row -- K3's merged MoE entry GEMM, whose
            latent is the leading slice of one fp32 result -- is read in
            place instead of being copied into a contiguous ``[T, K]``
            tensor first. Defaults to ``input.shape[1]``.
        cast_cols: Width of the bfloat16 window the op also writes from the
            same rows: the ``cast_cols`` columns that follow the ``cols``
            quantized ones, rounded to bfloat16. 0 for a producer row that
            has no such columns, which also skips the rounding.

    Returns:
        A tuple of eight tensors, in :func:`moe_create_indices`'s order
        followed by the quantized pair and the window: ``token_expert_order``
        ``[num_tokens * topk]`` uint32, ``expert_start_indices``
        ``[num_experts + 1]`` uint32, ``restore_token_order``
        ``[num_tokens * topk]`` uint32, ``expert_ids`` ``[num_experts]``
        int32, ``expert_usage_stats`` ``[2]`` uint32, then the quantized
        ``[num_tokens * topk, cols]`` float8_e4m3fn activations, their
        ``[num_tokens * topk, cols // sf_vector_size]`` float8_e8m0fnu
        scales, and the ``[num_tokens, cast_cols]`` bfloat16 window.
    """
    if input.rank != 2:
        raise ValueError("input tensor must be rank 2 tensor")

    # `float32` skips the separate `.cast(DType.bfloat16)` launch a split-K
    # reduce's fp32 output otherwise needs: the op rounds each value through
    # bfloat16 before quantizing, so the payload and scales are the same.
    if input.dtype not in (DType.bfloat16, DType.float32):
        raise ValueError("input tensor dtype must be bfloat16 or float32")

    if topk_ids.rank != 1:
        raise ValueError("topk_ids must be rank 1")

    if topk_ids.dtype != DType.int32:
        raise ValueError("topk_ids dtype must be int32")

    if sf_vector_size != 32:
        raise ValueError("sf_vector_size must be 32 for MXFP8")

    if topk < 1:
        raise ValueError(f"topk must be positive, got {topk}")

    if num_experts < 1:
        raise ValueError(f"num_experts must be positive, got {num_experts}")

    width = input.shape[1]
    if cols is None:
        if not isinstance(width, StaticDim):
            raise ValueError(
                "input.shape[1] must be a static multiple of 32 for the fused"
                " MoE sort+gather+quantize"
            )
        cols = int(width)
    elif not isinstance(width, StaticDim) or cols > int(width):
        raise ValueError(
            f"cols ({cols}) must be at most input.shape[1], which must be"
            " static"
        )
    if cols % sf_vector_size != 0:
        raise ValueError(f"cols must be a multiple of {sf_vector_size}")
    if cast_cols != 0 and (cast_cols < 8 or cast_cols % 8 != 0):
        raise ValueError("cast_cols must be zero or a multiple of 8")
    if cast_cols > 0 and (
        not isinstance(width, StaticDim) or cols + cast_cols > int(width)
    ):
        raise ValueError(
            f"cast_cols ({cast_cols}) must fit inside input.shape[1] behind"
            f" cols ({cols})"
        )

    # Static shapes are checked here; the kernel's launcher re-checks the
    # slot count against the real sizes on every launch, which covers the
    # dynamic-dim graph.
    slots = topk_ids.shape[0]
    rows = input.shape[0]
    if isinstance(slots, StaticDim) and isinstance(rows, StaticDim):
        if int(slots) != int(rows) * topk:
            raise ValueError(
                f"topk_ids holds {int(slots)} slots but input has"
                f" {int(rows)} tokens at topk {topk}"
            )

    result = ops.custom(
        "mo.moe.sort.gather.quantize.dynamic.block.scaled",
        device=input.device,
        values=[input, topk_ids],
        out_types=[
            TensorType(
                dtype=DType.uint32, shape=[slots], device=input.device
            ),  # token_expert_order
            TensorType(
                dtype=DType.uint32,
                shape=[num_experts + 1],
                device=input.device,
            ),  # expert_start_indices
            TensorType(
                dtype=DType.uint32, shape=[slots], device=input.device
            ),  # restore_token_order
            TensorType(
                dtype=DType.int32, shape=[num_experts], device=input.device
            ),  # expert_ids
            TensorType(
                dtype=DType.uint32, shape=[2], device=input.device
            ),  # expert_usage_stats
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[slots, cols],
                device=input.device,
            ),  # quantized
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[slots, ceildiv(Dim(cols), Dim(sf_vector_size))],
                device=input.device,
            ),  # scales
            TensorType(
                dtype=DType.bfloat16,
                shape=[rows, cast_cols],
                device=input.device,
            ),  # window
        ],
        parameters={
            "SF_VECTOR_SIZE": sf_vector_size,
            "TOPK": topk,
            "NUM_EXPERTS": num_experts,
            "NUM_COLS": cols,
            "CAST_COLS": cast_cols,
        },
    )
    return tuple(t.tensor for t in result)


def swiglu_quantize_dynamic_block_scaled(
    gate_up: TensorValue,
    activation: GatedActivation | None = None,
    tensor_sf: TensorValue | float = 1.0,
    sf_vector_size: int = 16,
    scales_type: DType = DType.float8_e4m3fn,
    out_type: DType = DType.uint8,
) -> tuple[TensorValue, TensorValue]:
    """Quantizes the gated activation of a ``[gate | up]`` tensor with block scales.

    One kernel computes what applying ``activation`` to each ``(gate, up)``
    pair, rounding to bfloat16, and then
    :func:`quantize_dynamic_block_scaled` would, without writing the
    activation out. ``gate`` is the first half of each row and ``up`` the
    second. The formats and arguments match
    :func:`quantize_dynamic_block_scaled`. Runs on NVIDIA SM100 and SM120
    (NVFP4 and MXFP8), and on AMD CDNA4 (MI355X) for MXFP4 and MXFP8, with
    rank-2 ``[M, N // 32]`` row-major scales and ``tensor_sf`` fixed at
    1.0 (MXFP4 and MXFP8 are purely block scaled).

    Args:
        gate_up: The bfloat16 input. Shape: ``[M, 2 * N]``.
        activation: The gated activation, from
            :class:`~max.nn.legacy.activation.GatedActivation`'s
            ``fused_activation``, ``alpha`` and ``limit``. Defaults to plain
            SiLU.
        tensor_sf: The tensor-wise scale factor (inverted for NVFP4;
            identity for MXFP8).
        sf_vector_size: The block size for the scaling factors.
            16 for NVFP4, 32 for MXFP4/MXFP8.
        scales_type: The type of the scales tensor.
            ``float8_e4m3fn`` for NVFP4, ``float8_e8m0fnu`` for MXFP4/MXFP8.
        out_type: The type of the output tensor. ``uint8`` for packed FP4 or
            ``float8_e4m3fn`` for MXFP8.

    Returns:
        The quantized ``[M, N]`` activation (``[M, N // 2]`` packed FP4) and
        its scales: rank-5 interleaved on SM100/SM120, rank-2
        ``[M, N // sf_vector_size]`` row-major on AMD.

    Raises:
        ValueError: If the GPU is not SM100, SM120, or AMD CDNA4 (MI355X),
            ``gate_up`` is not a rank-2 bfloat16 tensor with a static even
            width whose halves are whole scale blocks, the format arguments
            do not name a supported format, or the format is NVFP4 on AMD.
    """
    is_amd = _is_amd_gpu()
    if not (is_amd or _is_sm10x_gpu() or _is_sm12x_gpu()):
        raise ValueError(
            "swiglu_quantize_dynamic_block_scaled requires an NVIDIA SM100,"
            " SM120, or AMD CDNA4 (MI355X) GPU"
        )
    if is_amd:
        # The Mojo dispatcher runs the gated MXFP4/MXFP8 kernel on MI355X
        # only; gate here too so other HIP devices fail with the documented
        # error instead of a kernel compile assert.
        architecture = accelerator_architecture_name()
        if not architecture.startswith("gfx950"):
            raise ValueError(
                "swiglu_quantize_dynamic_block_scaled requires an AMD CDNA4"
                f" (MI355X) GPU, got {architecture}"
            )
        if out_type not in (DType.uint8, DType.float8_e4m3fn):
            raise ValueError(
                "swiglu_quantize_dynamic_block_scaled on AMD supports MXFP4"
                " (out_type=uint8) and MXFP8 (out_type=float8_e4m3fn), got"
                f" out_type={out_type}"
            )
        if scales_type != DType.float8_e8m0fnu:
            raise ValueError(
                "scales_type must be float8_e8m0fnu for MXFP4/MXFP8 on AMD,"
                f" got {scales_type}"
            )
        if sf_vector_size != 32:
            raise ValueError(
                "sf_vector_size must be 32 for MXFP4/MXFP8 on AMD, got"
                f" {sf_vector_size}"
            )
        if isinstance(tensor_sf, TensorValue) or float(tensor_sf) != 1.0:
            raise ValueError(
                "tensor_sf must be 1.0 on AMD: MXFP8 is purely block scaled"
            )
    if gate_up.rank != 2:
        raise ValueError("gate_up must be a rank 2 tensor")
    if gate_up.dtype != DType.bfloat16:
        raise ValueError("gate_up dtype must be bfloat16")
    width = gate_up.shape[1]
    if not isinstance(width, StaticDim) or int(width) % 2:
        raise ValueError(
            f"gate_up.shape[1] must be static and even, got {width}"
        )
    if int(width) // 2 % sf_vector_size:
        raise ValueError(
            "gate_up.shape[1] // 2 must be a multiple of sf_vector_size"
            f" ({sf_vector_size}), got {int(width) // 2}"
        )

    result = ops.custom(
        "quantization.swiglu.quantize.dynamic.block.scaled",
        device=gate_up.device,
        values=[gate_up, _tensor_sf_value(tensor_sf)],
        out_types=_block_scaled_quantize_out_types(
            gate_up.shape[0],
            width // 2,
            "gate_up.shape[1] // 2",
            sf_vector_size,
            scales_type,
            out_type,
            gate_up.device,
        ),
        parameters={
            "SF_VECTOR_SIZE": sf_vector_size,
            **(activation or GatedActivation()).kernel_parameters(),
        },
    )

    return result[0].tensor, result[1].tensor


def rope_quantize_dynamic_block_scaled(
    x: TensorValue,
    freqs: TensorValue,
    head_dim: int,
    inverse: bool = False,
    tensor_sf: TensorValue | float = 1.0,
    sf_vector_size: int = 16,
    scales_type: DType = DType.float8_e4m3fn,
    out_type: DType = DType.uint8,
) -> tuple[TensorValue, TensorValue]:
    """Rotates each head's trailing columns by RoPE and quantizes with block scales.

    Each row of ``x`` holds whole heads of ``head_dim`` columns. One kernel
    rotates the last ``rope_dim`` columns of every head as interleaved
    ``(re, im)`` pairs by the row's ``freqs``, rounds them to bfloat16 and
    quantizes the row as :func:`quantize_dynamic_block_scaled` would,
    without writing the rotated input out. The rotation is
    :func:`rope_ragged`'s interleaved arithmetic. The formats and the
    remaining arguments match :func:`quantize_dynamic_block_scaled`. Runs on
    NVIDIA SM100 and SM120.

    Args:
        x: The bfloat16 input. Shape: ``[M, N]`` with ``N`` a multiple of
            ``head_dim``.
        freqs: The float32 ``(cos, sin)`` pairs of each row. Shape:
            ``[M, rope_dim // 2, 2]`` or ``[M, rope_dim]``.
        head_dim: Columns per head.
        inverse: Rotate by the conjugate of each frequency, which undoes a
            forward rotation.
        tensor_sf: The tensor-wise scale factor (inverted for NVFP4;
            identity for MXFP8).
        sf_vector_size: The block size for the scaling factors.
            16 for NVFP4, 32 for MXFP4/MXFP8.
        scales_type: The type of the scales tensor.
            ``float8_e4m3fn`` for NVFP4, ``float8_e8m0fnu`` for MXFP4/MXFP8.
        out_type: The type of the output tensor. ``uint8`` for packed FP4 or
            ``float8_e4m3fn`` for MXFP8.

    Returns:
        The quantized ``[M, N]`` input (``[M, N // 2]`` packed FP4) and its
        rank-5 interleaved scales.

    Raises:
        ValueError: If the GPU is not SM100 or SM120, ``x`` is not a rank-2
            bfloat16 tensor of whole heads, ``freqs`` does not hold one
            float32 row per row of ``x`` with a static width of whole
            8-column chunks, or the format arguments do not name a
            supported format.
    """
    if not (_is_sm10x_gpu() or _is_sm12x_gpu()):
        raise ValueError(
            "rope_quantize_dynamic_block_scaled requires an NVIDIA SM100 or"
            " SM120 GPU"
        )
    if x.rank != 2 or x.dtype != DType.bfloat16:
        raise ValueError("x must be a rank 2 bfloat16 tensor")
    width = x.shape[1]
    if not isinstance(width, StaticDim) or int(width) % head_dim:
        raise ValueError(
            f"x.shape[1] must be a static multiple of head_dim, got {width}"
        )
    if freqs.dtype != DType.float32:
        raise ValueError("freqs dtype must be float32")
    if freqs.rank == 3:
        freqs = ops.reshape(
            freqs, [freqs.shape[0], freqs.shape[1] * freqs.shape[2]]
        )
    if freqs.rank != 2:
        raise ValueError("freqs must be a rank 2 or rank 3 tensor")
    rope_dim = freqs.shape[1]
    if (
        not isinstance(rope_dim, StaticDim)
        or int(rope_dim) % 8
        or head_dim % 8
        or int(rope_dim) > head_dim
    ):
        raise ValueError(
            "freqs must cover a static rope_dim of whole 8-column chunks"
            f" within head_dim {head_dim}, got {rope_dim}"
        )
    freqs = freqs.rebind([x.shape[0], rope_dim])

    result = ops.custom(
        "quantization.rope.quantize.dynamic.block.scaled",
        device=x.device,
        values=[x, freqs, _tensor_sf_value(tensor_sf)],
        out_types=_block_scaled_quantize_out_types(
            x.shape[0],
            width,
            "x.shape[1]",
            sf_vector_size,
            scales_type,
            out_type,
            x.device,
        ),
        parameters={
            "SF_VECTOR_SIZE": sf_vector_size,
            "head_dim": head_dim,
            "inverse": inverse,
        },
    )

    return result[0].tensor, result[1].tensor


def quantize_block_scaled_with_amax(
    input: TensorValue,
    block_amax: TensorValue,
    tensor_sf: TensorValue | float = 1.0,
    sf_vector_size: int = 16,
) -> tuple[TensorValue, TensorValue]:
    """Quantizes a BF16 tensor to NVFP4 using a given amax for each block.

    NVFP4 stores 4-bit E2M1 values, two per byte, with one FP8 E4M3 scale per
    16 elements. Each block's scale comes from its entry in ``block_amax``,
    the block's largest absolute value (amax). Values larger than their
    block's amax saturate to the largest E2M1 value. Otherwise the op
    quantizes like :func:`quantize_dynamic_block_scaled` does for NVFP4.

    The op requires an NVIDIA SM100 or SM120 GPU.

    Args:
        input: The BF16 tensor to quantize, ``[M, N]``. ``N`` must be static
            and a multiple of 16.
        block_amax: The float32 amax of each block,
            ``[M, N // sf_vector_size]``.
        tensor_sf: The tensor-wide encode scale, as a Python float or a
            float32 scalar tensor, as :func:`quantize_dynamic_block_scaled`
            takes it. Defaults to ``1.0``.
        sf_vector_size: The number of elements per block scale. Must be 16.
            Defaults to ``16``.

    Returns:
        A tuple of the packed ``uint8`` FP4 values, ``[M, N // 2]``, and
        their ``float8_e4m3fn`` scales in the rank-5 interleaved layout,
        ``[ceildiv(M, 128), ceildiv(N, 64), 32, 4, 4]``.

    Raises:
        ValueError: If the GPU is not an NVIDIA SM100 or SM120 GPU.
        ValueError: If ``sf_vector_size`` is not 16.
        ValueError: If ``input`` is not a rank-2 BF16 tensor.
        ValueError: If the width of ``input`` is not static or not a multiple
            of 16.
        ValueError: If ``block_amax`` is not a rank-2 float32 tensor.
    """
    if not (_is_sm10x_gpu() or _is_sm12x_gpu()):
        raise ValueError(
            "quantize_block_scaled_with_amax requires an NVIDIA SM100 or"
            " SM120 GPU"
        )
    if sf_vector_size != 16:
        raise ValueError(
            f"quantize_block_scaled_with_amax only supports NVFP4's 16-element"
            f" blocks, got sf_vector_size={sf_vector_size}"
        )
    if input.rank != 2 or input.dtype != DType.bfloat16:
        raise ValueError("input must be a rank 2 bfloat16 tensor")
    width = input.shape[1]
    if not isinstance(width, StaticDim) or int(width) % sf_vector_size:
        raise ValueError(
            f"input.shape[1] must be a static multiple of {sf_vector_size},"
            f" got {width}"
        )
    if block_amax.rank != 2 or block_amax.dtype != DType.float32:
        raise ValueError("block_amax must be a rank 2 float32 tensor")
    block_amax = block_amax.rebind(
        [input.shape[0], int(width) // sf_vector_size]
    )

    result = ops.custom(
        "quantization.quantize.block.scaled.with.amax",
        device=input.device,
        values=[input, block_amax, _tensor_sf_value(tensor_sf)],
        out_types=_block_scaled_quantize_out_types(
            input.shape[0],
            width,
            "input.shape[1]",
            sf_vector_size,
            DType.float8_e4m3fn,
            DType.uint8,
            input.device,
        ),
        parameters={
            "SF_VECTOR_SIZE": sf_vector_size,
        },
    )

    return result[0].tensor, result[1].tensor


def rms_norm_quantize_mxfp8_q_kv(
    x: TensorValue,
    q_weight: TensorValue,
    kv_weight: TensorValue,
    epsilon: float,
    q_cols: int,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """RMS-normalizes the q and kv parts of each row and quantizes q to MXFP8.

    Each row of ``x`` is ``q_cols`` columns of q then the rest as kv. One
    kernel computes what :func:`~max.graph.ops.rms_norm` on each part,
    then :func:`quantize_dynamic_block_scaled` on the normalized q, would,
    without writing the normalized q out. The normalized rows are rounded
    to bfloat16 where ``rms_norm`` rounds them. The two paths differ only in
    the order of each row's sum of squares. Runs on NVIDIA SM100 and SM120.

    Args:
        x: The bfloat16 input. Shape: ``[M, q_cols + kv_cols]``.
        q_weight: The bfloat16 q weight. Shape: ``[q_cols]``.
        kv_weight: The bfloat16 kv weight. Shape: ``[kv_cols]``.
        epsilon: Added to each row's mean square.
        q_cols: The width of the q part. ``q_cols`` and ``kv_cols`` must each
            be a multiple of 256.

    Returns:
        The float8_e4m3fn q ``[M, q_cols]``, its float8_e8m0fnu scales in
        the rank-5 interleaved layout, and the bfloat16 normalized kv
        ``[M, kv_cols]``.

    Raises:
        ValueError: If the GPU is not SM100 or SM120, or the shapes and
            dtypes are not as above.
    """
    if not (_is_sm10x_gpu() or _is_sm12x_gpu()):
        raise ValueError(
            "rms_norm_quantize_mxfp8_q_kv requires an NVIDIA SM100 or SM120 GPU"
        )
    if x.rank != 2 or x.dtype != DType.bfloat16:
        raise ValueError("x must be a rank 2 bfloat16 tensor")
    width = x.shape[1]
    if not isinstance(width, StaticDim):
        raise ValueError(f"x.shape[1] must be static, got {width}")
    kv_cols = int(width) - q_cols
    if q_cols <= 0 or kv_cols <= 0 or q_cols % 256 or kv_cols % 256:
        raise ValueError(
            "q_cols and the kv width must each be a positive multiple of 256,"
            f" got {q_cols} and {kv_cols}"
        )
    for name, weight, cols in (
        ("q_weight", q_weight, q_cols),
        ("kv_weight", kv_weight, kv_cols),
    ):
        if weight.dtype != DType.bfloat16 or list(weight.shape) != [cols]:
            raise ValueError(
                f"{name} must be a bfloat16 tensor of shape [{cols}]"
            )

    q_type, scales_type = _block_scaled_quantize_out_types(
        x.shape[0],
        Dim(q_cols),
        "q_cols",
        32,
        DType.float8_e8m0fnu,
        DType.float8_e4m3fn,
        x.device,
    )
    result = ops.custom(
        "quantization.rms_norm.quantize.mxfp8.q_kv",
        device=x.device,
        values=[
            x,
            q_weight,
            kv_weight,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            q_type,
            scales_type,
            TensorType(DType.bfloat16, [x.shape[0], kv_cols], x.device),
        ],
    )
    return result[0].tensor, result[1].tensor, result[2].tensor


def _rms_norm_quant_mxfp8_validate(
    x: TensorValue, gamma: TensorValue
) -> StaticDim:
    """Shared operand checks for the fused RMSNorm + MXFP8 quantize ops.

    Returns the static column width ``x`` and ``gamma`` share.
    """
    if not _is_sm10x_gpu():
        raise ValueError("rms_norm_quant_mxfp8 requires an NVIDIA SM100 GPU")
    if x.rank != 2 or x.dtype != DType.bfloat16:
        raise ValueError("x must be a rank 2 bfloat16 tensor")
    cols = x.shape[1]
    if not isinstance(cols, StaticDim):
        raise ValueError(f"x.shape[1] must be static, got {cols}")
    # The kernel owns 8 columns per thread over 256-thread blocks and reduces a
    # block scale across a warp, so a row must be a whole number of warps of
    # pieces: cols / 8 a multiple of 32, i.e. cols a multiple of 256. From 8192
    # columns the graph's rms_norm may sum a row in a different order.
    if int(cols) % 256 or int(cols) >= 8192:
        raise ValueError(
            f"x.shape[1] must be a multiple of 256 below 8192, got {cols}"
        )
    if gamma.dtype != DType.bfloat16 or list(gamma.shape) != [cols]:
        raise ValueError(f"gamma must be a bfloat16 tensor of shape [{cols}]")
    return cols


def rms_norm_quant_mxfp8(
    x: TensorValue,
    gamma: TensorValue,
    epsilon: float,
) -> tuple[TensorValue, TensorValue]:
    """RMS-normalizes each row of ``x`` and quantizes it to MXFP8.

    One kernel computes what :func:`~max.graph.ops.rms_norm` (Gemma-style,
    ``weight_offset=1``, ``multiply_before_cast=True``) then
    :func:`quantize_dynamic_block_scaled` would, without writing the
    normalized rows out. The codes and scales equal that unfused chain bit for
    bit. It is the local (single-device) form of
    :func:`~max.graph.ops.allgather_rms_norm_quant_mxfp8` with no gather, for
    the TP=1 input-norm boundary. Runs on NVIDIA SM100.

    Args:
        x: The bfloat16 input, ``[M, cols]`` with a static ``cols`` that is a
            multiple of 256 and below 8192.
        gamma: The bfloat16 RMSNorm weight, ``[cols]``.
        epsilon: Added to each row's mean square.

    Returns:
        The float8_e4m3fn codes ``[M, cols]`` and their float8_e8m0fnu scales
        in the rank-5 interleaved layout
        :func:`quantize_dynamic_block_scaled` produces on SM100/SM120.

    Raises:
        ValueError: If the GPU is not SM100, ``cols`` is not a multiple of 256
            below 8192, or the shapes and dtypes are not as above.
    """
    cols = _rms_norm_quant_mxfp8_validate(x, gamma)
    out_types = _block_scaled_quantize_out_types(
        x.shape[0],
        cols,
        "x.shape[1]",
        32,
        DType.float8_e8m0fnu,
        DType.float8_e4m3fn,
        x.device,
    )
    result = ops.custom(
        "quantization.rms_norm.quantize.mxfp8",
        device=x.device,
        values=[
            x,
            gamma,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=out_types,
    )
    return result[0].tensor, result[1].tensor


def rms_norm_quant_mxfp8_dual(
    x0: TensorValue,
    x1: TensorValue,
    gamma: TensorValue,
    epsilon: float,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue]:
    """:func:`rms_norm_quant_mxfp8` of two inputs sharing one weight, one launch.

    Each input's codes and scales equal what :func:`rms_norm_quant_mxfp8`
    writes for it alone. The two inputs must have the same shape, device and
    dtype. Runs on NVIDIA SM100.

    Args:
        x0: The first bfloat16 input, ``[M, cols]`` with a static ``cols`` that
            is a multiple of 256 and below 8192.
        x1: The second bfloat16 input, the same shape as ``x0``.
        gamma: The bfloat16 RMSNorm weight both inputs share, ``[cols]``.
        epsilon: Added to each row's mean square.

    Returns:
        ``(codes0, scales0, codes1, scales1)``: each input's float8_e4m3fn
        codes ``[M, cols]`` and float8_e8m0fnu rank-5 interleaved scales.

    Raises:
        ValueError: If the GPU is not SM100, ``cols`` is not a multiple of 256
            below 8192, the shapes and dtypes are not as above, or ``x0`` and
            ``x1`` differ in shape or device.
    """
    cols = _rms_norm_quant_mxfp8_validate(x0, gamma)
    if x1.shape != x0.shape or x1.dtype != x0.dtype:
        raise ValueError(
            f"x0 and x1 must share a shape and dtype; got {x0.shape}/{x0.dtype}"
            f" and {x1.shape}/{x1.dtype}"
        )
    if x1.device != x0.device:
        raise ValueError(
            f"x0 and x1 must be on the same device; got {x0.device} and"
            f" {x1.device}"
        )
    out0 = _block_scaled_quantize_out_types(
        x0.shape[0],
        cols,
        "x0.shape[1]",
        32,
        DType.float8_e8m0fnu,
        DType.float8_e4m3fn,
        x0.device,
    )
    result = ops.custom(
        "quantization.rms_norm.quantize.mxfp8.dual",
        device=x0.device,
        values=[
            x0,
            x1,
            gamma,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[*out0, *out0],
    )
    return (
        result[0].tensor,
        result[1].tensor,
        result[2].tensor,
        result[3].tensor,
    )


def grouped_quantize_dynamic_block_scaled(
    input: TensorValue,
    row_offsets: TensorValue,
    scales_offsets: TensorValue,
    expert_ids: TensorValue,
    sf_tensor: TensorValue,
    sf_vector_size: int = 16,
    scales_type: DType = DType.float8_e4m3fn,
    out_type: DType = DType.uint8,
    indices: TensorValue | None = None,
    indices_divisor: int = 1,
    restore: TensorValue | None = None,
    top_k: int = 0,
) -> tuple[TensorValue, TensorValue]:
    """Quantizes grouped MoE rows to NVFP4, MXFP4, or MXFP8 with block scales.

    Each row range of ``input`` belongs to one expert, and ``sf_tensor``
    gives each expert its own tensor-wise scale. The op returns the
    quantized rows and their block scales in the rank-5 layout that
    :func:`grouped_matmul_block_scaled` reads. The scales have
    ``ceildiv(rows, 128) + min(num_groups, rows)`` row tiles, where ``rows``
    is the output row count and ``num_groups`` is the length of
    ``expert_ids``.

    The grouped quantization runs on NVIDIA SM100 GPUs. When the graph is
    built on a machine whose accelerator is not SM100, the op calls
    :func:`quantize_dynamic_block_scaled` on ``input`` with ``sf_tensor[0]``
    as the tensor-wise scale. That path ignores ``row_offsets``,
    ``scales_offsets``, ``expert_ids``, ``indices``, and ``restore``.

    Args:
        input: The rank-2 ``bfloat16`` rows of every expert, concatenated,
            ``[total_tokens, K]``.
        row_offsets: The ``uint32`` cumulative row offsets per expert,
            ``[num_experts + 1]``.
        scales_offsets: The ``uint32`` per-expert scale tile offset
            corrections, ``[num_experts]``.
        expert_ids: The ``int32`` expert ID of each range, ``[num_experts]``.
        sf_tensor: The ``float32`` per-expert tensor-wise scales,
            ``[num_experts]``.
        sf_vector_size: The number of values one scale covers: ``16`` with
            ``float8_e4m3fn`` scales or ``32`` with ``float8_e8m0fnu``
            scales. Defaults to ``16``.
        scales_type: The scale dtype: ``float8_e4m3fn`` for NVFP4, or
            ``float8_e8m0fnu`` (E8M0, a power of two) for MXFP4 and MXFP8.
            Defaults to ``DType.float8_e4m3fn``.
        out_type: The output dtype: ``uint8`` for packed FP4, two values per
            byte, or ``float8_e4m3fn`` for MXFP8. Defaults to
            ``DType.uint8``.
        indices: The optional ``int32`` or ``uint32`` source row of each
            permuted output row, ``[padded_rows]``. Output row ``i`` reads
            input row ``indices[i] // indices_divisor``, and ``rows`` is
            ``indices.shape[0]``. Defaults to ``None``.
        indices_divisor: The divisor applied to each entry of ``indices``.
            Pass the routing slot order from :func:`moe_create_indices` with
            the top-k as the divisor to read each slot's token row. Defaults
            to ``1``.
        restore: The optional ``uint32`` sorted position of each routing
            slot, ``[tokens * top_k]``, as :func:`moe_create_indices` returns
            it. Pass it in place of ``indices``. Input row ``t`` goes to the
            output rows ``restore[t * top_k + k]``, and ``rows`` is
            ``restore.shape[0]``. The op reads and quantizes each token row
            once, and the output matches ``indices`` set to the matching slot
            order. NVFP4 only, with a column count that is a multiple of 64.
            Defaults to ``None``.
        top_k: The routing slots per token, which ``restore`` needs. Defaults
            to ``0``.

    Returns:
        A tuple of the quantized rows and their scales. The rows are
        ``[rows, K // 2]`` in ``uint8`` or ``[rows, K]`` in
        ``float8_e4m3fn``, where ``rows`` is ``total_tokens`` unless
        ``indices`` or ``restore`` sets it. The scales are ``scales_type``,
        ``[num_m_tiles, ceildiv(K, 4 * sf_vector_size), 32, 4, 4]``, where
        ``num_m_tiles`` is the row tile count above. On a machine that is
        not SM100, the outputs are those of
        :func:`quantize_dynamic_block_scaled`.

    Raises:
        ValueError: If ``input`` is not a rank-2 ``bfloat16`` tensor.
        ValueError: If ``out_type`` is neither ``uint8`` nor
            ``float8_e4m3fn``.
        ValueError: If both ``indices`` and ``restore`` are given.
        ValueError: If ``indices`` is neither ``int32`` nor ``uint32``.
        ValueError: If ``indices_divisor`` is less than 1.
        ValueError: If ``restore`` is not ``uint32``.
        ValueError: If ``restore`` is given and ``top_k`` is less than 1.
        ValueError: If ``restore`` is given for a format other than NVFP4.
        ValueError: If, on a machine that is not SM100,
            :func:`quantize_dynamic_block_scaled` rejects the format or
            ``K``.
    """
    if input.rank != 2:
        raise ValueError("input tensor must be rank 2")

    if input.dtype != DType.bfloat16:
        raise ValueError("input tensor dtype must be bfloat16")

    if out_type not in (DType.uint8, DType.float8_e4m3fn):
        raise ValueError("out_type must be uint8 (FP4x2) or float8_e4m3fn")

    if indices is not None and restore is not None:
        raise ValueError("pass indices or restore, not both")
    if indices is not None:
        if indices.dtype not in (DType.int32, DType.uint32):
            raise ValueError("indices dtype must be int32 or uint32")
        if indices_divisor < 1:
            raise ValueError("indices_divisor must be positive")
    if restore is not None:
        if restore.dtype != DType.uint32:
            raise ValueError("restore dtype must be uint32")
        if top_k < 1:
            raise ValueError("restore needs a positive top_k")
        if (out_type, scales_type, sf_vector_size) != (
            DType.uint8,
            DType.float8_e4m3fn,
            16,
        ):
            raise ValueError("restore supports NVFP4 only")

    if not _is_sm10x_gpu():
        # route to the fallback kernel
        return quantize_dynamic_block_scaled(
            input, sf_tensor[0], sf_vector_size, scales_type, out_type
        )

    SF_ATOM_M = [32, 4]
    SF_ATOM_K = 4
    SF_MN_GROUP_SIZE = SF_ATOM_M[0] * SF_ATOM_M[1]  # 128
    SF_K_GROUP_SIZE = SF_ATOM_K * sf_vector_size

    slots = indices if indices is not None else restore
    num_rows = slots.shape[0] if slots is not None else input.shape[0]
    total_m_tiles = ceildiv(num_rows, Dim(SF_MN_GROUP_SIZE))
    # A row belongs to exactly one group, so the number of non-empty groups
    # is bounded by both the group count and the row count; padding one tile
    # per group beyond that bound is wasted work at low occupancy (e.g.
    # single-token decode routed across hundreds of experts).
    total_m_tiles += AlgebraicDim.apply(
        kgen.POC.min, expert_ids.shape[0], num_rows
    )
    scales_shape: list[Dim | int] = [
        total_m_tiles,
        ceildiv(input.shape[1], Dim(SF_K_GROUP_SIZE)),
        SF_ATOM_M[0],
        SF_ATOM_M[1],
        SF_ATOM_K,
    ]

    op_name = "quantization.grouped.quantize.dynamic.block.scaled"
    values = [input, row_offsets, scales_offsets, expert_ids, sf_tensor]
    parameters: dict[str, int] = {}
    if indices is not None:
        op_name = "quantization.grouped.quantize.dynamic.block.scaled.with_row_indices"
        values.append(indices)
        parameters["row_index_divisor"] = indices_divisor
    elif restore is not None:
        op_name = (
            "quantization.grouped.quantize.dynamic.block.scaled.from_sources"
        )
        values.append(restore)
        parameters["top_k"] = top_k

    result = ops.custom(
        op_name,
        device=input.device,
        values=values,
        parameters=parameters,
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[
                    num_rows,
                    input.shape[1]
                    if out_type == DType.float8_e4m3fn
                    else input.shape[1] // 2,
                ],
                device=input.device,
            ),
            TensorType(
                dtype=scales_type,
                shape=scales_shape,
                device=input.device,
            ),
        ],
    )

    return result[0].tensor, result[1].tensor


def grouped_quantize_nvfp4_row_scaled(
    input: TensorValue,
    row_offsets: TensorValue,
    scales_offsets: TensorValue,
    indices: TensorValue | None = None,
    indices_divisor: int = 1,
    relu2: bool = False,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    """Quantizes grouped rows to NVFP4, each row with its own global scale.

    Fuses the row amax into the quantize kernel. The result is bit-identical
    to this chain of ops, which it replaces::

        amax = ops.max(ops.abs(ops.cast(x, float32)), axis=-1)
        row_scales = ops.cast(ops.max(amax / (6 * 448), 1e-30), bfloat16)
        scaled = ops.cast(
            ops.cast(x, float32) * (1.0 / ops.cast(row_scales, float32)),
            bfloat16,
        )
        x_fp4, scales = grouped_quantize_dynamic_block_scaled(
            scaled, ..., sf_tensor=ones, indices=indices
        )

    ``row_scales`` is the ``a_row_scales`` of
    :func:`grouped_matmul_block_scaled`. SM100 only.

    Args:
        input: The BF16 rows, ``[source rows, K]``.
        row_offsets: Cumulative row offsets per expert, ``[num_experts +
            1]``, dtype ``uint32``.
        scales_offsets: Per-expert scale tile offset corrections,
            ``[num_experts]``, dtype ``uint32``.
        indices: Optional source row indices per output row, ``[rows]``,
            dtype ``int32`` or ``uint32``. Output row ``i`` quantizes input
            row ``indices[i] // indices_divisor``, with its own scale. The
            output has ``indices.shape[0]`` rows instead of
            ``input.shape[0]``.
        indices_divisor: The divisor applied to each entry of ``indices``.
        relu2: Whether to quantize ``relu(x) * relu(x)``, rounded to BF16,
            in place of ``x``.

    Returns:
        The packed FP4 rows ``[rows, K // 2]``, the E4M3 block scales in the
        rank-5 interleaved layout ``[total_m_tiles, K_tiles, 32, 4, 4]``, and
        the BF16 row scales ``[rows]``.
    """
    if input.rank != 2:
        raise ValueError("input tensor must be rank 2")
    if input.dtype != DType.bfloat16:
        raise ValueError("input tensor dtype must be bfloat16")
    if int(input.shape[1]) % 8:
        raise ValueError("input columns must be a multiple of 8")
    if indices is not None:
        if indices.dtype not in (DType.int32, DType.uint32):
            raise ValueError("indices dtype must be int32 or uint32")
        if indices_divisor < 1:
            raise ValueError("indices_divisor must be positive")

    SF_ATOM_M = [32, 4]
    SF_ATOM_K = 4
    SF_MN_GROUP_SIZE = SF_ATOM_M[0] * SF_ATOM_M[1]  # 128
    SF_K_GROUP_SIZE = SF_ATOM_K * 16

    num_rows = indices.shape[0] if indices is not None else input.shape[0]
    # The same tile bound as grouped_quantize_dynamic_block_scaled: a row
    # belongs to one expert, so at most min(experts, rows) tiles are partial.
    total_m_tiles = ceildiv(num_rows, Dim(SF_MN_GROUP_SIZE))
    total_m_tiles += AlgebraicDim.apply(
        kgen.POC.min, scales_offsets.shape[0], num_rows
    )

    op_name = "quantization.grouped.quantize.nvfp4.row_scaled"
    values = [input, row_offsets, scales_offsets]
    parameters: dict[str, int] = {"apply_relu2": int(relu2)}
    if indices is not None:
        op_name += ".with_row_indices"
        values.append(indices)
        parameters["row_index_divisor"] = indices_divisor

    result = ops.custom(
        op_name,
        device=input.device,
        values=values,
        parameters=parameters,
        out_types=[
            TensorType(
                dtype=DType.uint8,
                shape=[num_rows, input.shape[1] // 2],
                device=input.device,
            ),
            TensorType(
                dtype=DType.float8_e4m3fn,
                shape=[
                    total_m_tiles,
                    ceildiv(input.shape[1], Dim(SF_K_GROUP_SIZE)),
                    SF_ATOM_M[0],
                    SF_ATOM_M[1],
                    SF_ATOM_K,
                ],
                device=input.device,
            ),
            TensorType(
                dtype=DType.bfloat16,
                shape=[num_rows],
                device=input.device,
            ),
        ],
    )

    return result[0].tensor, result[1].tensor, result[2].tensor


def quantize_dynamic_block_scaled_mxfp4(
    input: TensorValue,
    scales_type: DType = DType.float8_e8m0fnu,
    out_type: DType = DType.uint8,  # fp4-e2m1fnX2
) -> tuple[TensorValue, TensorValue]:
    """Quantizes a BF16 tensor to MXFP4 on an AMD CDNA4 GPU.

    MXFP4 stores 4-bit E2M1 values, two per byte, with one E8M0 scale per
    32 consecutive elements. E8M0 (``float8_e8m0fnu``) is an 8-bit
    exponent-only format, so every scale is a power of two. The op requires
    an AMD CDNA4 GPU, such as MI355X.

    Args:
        input: The BF16 tensor to quantize, ``[M, K]``. ``K`` must be static
            and a multiple of 32.
        scales_type: The scale dtype. Must be ``float8_e8m0fnu``. Defaults to
            ``float8_e8m0fnu``.
        out_type: The output dtype. Must be ``uint8``. Defaults to
            ``uint8``.

    Returns:
        A tuple of the packed ``uint8`` values, ``[M, K // 2]``, and their
        row-major ``float8_e8m0fnu`` scales, ``[M, K // 32]``.

    Raises:
        ValueError: If ``input`` is not a rank-2 BF16 tensor.
        ValueError: If ``out_type`` is not ``uint8``.
        ValueError: If ``scales_type`` is not ``float8_e8m0fnu``.
        ValueError: If ``K`` is not a multiple of 32.
    """
    if input.rank != 2:
        raise ValueError("input tensor must be rank 2 tensor")

    if input.dtype != DType.bfloat16:
        raise ValueError("input tensor dtype must be bfloat16")

    if out_type != DType.uint8:
        raise ValueError("out_type must be uint8 (fp4-e2m1fnX2)")

    if scales_type != DType.float8_e8m0fnu:
        raise ValueError("scales_type must be float8_e8m0fnu for MXFP4")

    MXFP4_SF_VECTOR_SIZE = 32

    if int(input.shape[1]) % MXFP4_SF_VECTOR_SIZE != 0:
        raise ValueError(
            "input.shape[1] must be a multiple of MXFP4_SF_VECTOR_SIZE"
        )

    result = ops.custom(
        "quantization.quantize.dynamic.block.scaled.mxfp4",
        device=input.device,
        values=[input],
        out_types=[
            TensorType(
                dtype=out_type,
                shape=[
                    input.shape[0],
                    input.shape[1] // 2,
                ],  # each output element (uint8) is 2 fp4-e2m1fn values
                device=input.device,
            ),
            TensorType(
                dtype=scales_type,
                shape=[
                    input.shape[0],
                    ceildiv(input.shape[1], Dim(MXFP4_SF_VECTOR_SIZE)),
                ],
                device=input.device,
            ),
        ],
    )

    return result[0].tensor, result[1].tensor


def block_scales_interleave(
    scales: TensorValue,
    sf_vector_size: int = 16,
) -> TensorValue:
    """Interleaves FP4 block scales into the rank-5 layout the matmuls read.

    A block scale is one scale shared by ``sf_vector_size`` consecutive values
    along ``K``. The op converts a row-major scale matrix into the rank-5
    layout that :func:`dynamic_block_scaled_matmul` reads. It pads the rows to
    a multiple of 128 and the scale columns to a multiple of 4, and fills the
    padding with zeros. The op runs on NVIDIA SM100 and SM120 GPUs.

    Args:
        scales: The rank-2 block scales, ``[M, K // sf_vector_size]``, in
            ``float8_e4m3fn`` for NVFP4 or ``float8_e8m0fnu`` for MXFP4.
        sf_vector_size: The number of values one scale covers: ``16`` for
            NVFP4 or ``32`` for MXFP4. Defaults to ``16``.

    Returns:
        The interleaved scales in the dtype and on the device of ``scales``,
        ``[ceildiv(M, 128), ceildiv(K // sf_vector_size, 4), 32, 4, 4]``.

    Raises:
        ValueError: If ``scales`` is not rank 2.
        ValueError: If ``scales`` is neither ``float8_e4m3fn`` nor
            ``float8_e8m0fnu``.
        ValueError: If ``sf_vector_size`` is not ``16`` for
            ``float8_e4m3fn`` scales or ``32`` for ``float8_e8m0fnu`` scales.
    """
    if scales.rank != 2:
        raise ValueError("scales must be a rank 2 tensor")

    if scales.dtype not in (DType.float8_e4m3fn, DType.float8_e8m0fnu):
        raise ValueError(
            "scales dtype must be float8_e4m3fn (NVFP4) or float8_e8m0fnu"
            " (MXFP4)"
        )

    expected_sf_vector_size = 32 if scales.dtype == DType.float8_e8m0fnu else 16
    if sf_vector_size != expected_sf_vector_size:
        raise ValueError(
            "sf_vector_size must match scales dtype:"
            " 16 for float8_e4m3fn (NVFP4),"
            " 32 for float8_e8m0fnu (MXFP4)"
        )

    SF_ATOM_M = [32, 4]
    SF_ATOM_K = 4
    SF_MN_GROUP_SIZE = SF_ATOM_M[0] * SF_ATOM_M[1]  # 128

    # Interleaved scales shape:
    # [ceildiv(M, 128), ceildiv(num_scale_cols, 4), 32, 4, 4].
    scales_dim_0 = ceildiv(scales.shape[0], Dim(SF_MN_GROUP_SIZE))
    scales_dim_1 = ceildiv(scales.shape[1], Dim(SF_ATOM_K))
    scales_dim_2 = SF_ATOM_M[0]
    scales_dim_3 = SF_ATOM_M[1]
    scales_dim_4 = SF_ATOM_K

    result = ops.custom(
        "quantization.interleave.block.scales",
        device=scales.device,
        values=[scales],
        out_types=[
            TensorType(
                dtype=scales.dtype,
                shape=[
                    scales_dim_0,
                    scales_dim_1,
                    scales_dim_2,
                    scales_dim_3,
                    scales_dim_4,
                ],
                device=scales.device,
            ),
        ],
        parameters={
            "SF_VECTOR_SIZE": sf_vector_size,
        },
    )[0].tensor

    return result


def block_scaled_preshuffle_grouped_scale_4d(
    a_scales: TensorValue,
    expert_start_indices: TensorValue,
    max_num_tokens_per_expert: TensorValue,
    num_active_experts: TensorValue,
    num_experts: int,
    max_rows_per_expert: int | None = None,
) -> TensorValue:
    """Applies the per-step A-scale preshuffle for the AMD CDNA4 preb kernel.

    Takes row-major E8M0 A-scales ``[total_tokens, K_SCALES]`` and writes
    cell-packed scales into per-expert fixed-stride slots of stride
    ``align_up(max_num_tokens_per_expert, 32)``. Output slot ``e`` holds
    expert slot ``e``'s scales; the preb matmul reads from
    ``e * max_padded_M`` directly.

    Intended to be inserted before ``block_scaled_grouped_matmul_amd_preb`` when
    ``preshuffled_b=True`` so the matmul sees the cell layout it expects.

    Args:
        a_scales: Rank-2 ``float8_e8m0fnu`` tensor ``[total_tokens, K_SCALES]``
            from ``quantize_dynamic_block_scaled_mxfp4``. ``K_SCALES`` must
            be a multiple of 8.
        expert_start_indices: Rank-1 ``uint32`` cumulative token offsets,
            length ``num_active_experts + 1``.
        max_num_tokens_per_expert: Scalar ``uint32`` upper bound on
            per-expert token count this step.
        num_active_experts: Scalar ``uint32`` number of active expert slots.
        num_experts: Graph-build-time upper bound on ``num_active_experts``
            (such as ``weight.shape[0]``). Used to size the output buffer.
        max_rows_per_expert: Graph-build-time upper bound on the UNPADDED rows
            one expert can hold, used to size its slot. Padded here to the
            kernel's 32-row stride, so pass a token count rather than a padded
            one. ``None`` falls back to ``total_tokens``, which is correct but
            roughly ``top_k``-fold larger per slot than anything the matmul
            reads. Must be positive and bound ``max_num_tokens_per_expert`` at
            every step: too small raises at run time.

    Returns:
        Rank-2 ``float8_e8m0fnu`` tensor ``[num_experts * slot_rows,
        K_SCALES]``, where ``slot_rows`` is ``align_up(max_rows_per_expert,
        32)`` or ``align_up(total_tokens, 32)``. The first ``num_active_experts *
        max_padded_M`` rows are written; the rest is left untouched but
        accessible, and is what ``max_rows_per_expert`` bounds.
    """
    if a_scales.rank != 2:
        raise ValueError(
            f"a_scales must be rank 2 [total_tokens, K_SCALES], got rank"
            f" {a_scales.rank}"
        )
    if a_scales.dtype != DType.float8_e8m0fnu:
        raise ValueError(
            f"a_scales must be float8_e8m0fnu, got {a_scales.dtype}"
        )
    if expert_start_indices.rank != 1:
        raise ValueError(
            "expert_start_indices must be rank 1, got rank"
            f" {expert_start_indices.rank}"
        )
    if max_rows_per_expert is not None and max_rows_per_expert <= 0:
        raise ValueError(
            "max_rows_per_expert must be > 0 when given, got"
            f" {max_rows_per_expert}"
        )

    # The default is not a loose worst case, it is the wrong QUANTITY:
    # `a_scales.shape[0]` counts rows POST-expansion (tokens * top_k), while an
    # expert holds at most the PRE-expansion token count, because a token's
    # top_k picks are distinct. Sizing `num_experts` slots by the former is
    # invisible at decode and fatal at prefill -- 896 experts x 105,760 rows x
    # 112 B is 10.6 GB where 665 MB is addressed, on a model with ~4 GB of
    # headroom. Padded to 32 here rather than at the call site so a caller
    # cannot hand over an unpadded bound and read past the slot. The default
    # needs the padding too: the kernel strides slots by
    # `align_up(max_num_tokens_per_expert, 32)`, which exceeds an unpadded
    # `total_tokens` whenever a step has fewer than 32 rows (every decode).
    rows_bound = (
        a_scales.shape[0]
        if max_rows_per_expert is None
        else max_rows_per_expert
    )
    slot_rows = ((rows_bound + 31) // 32) * 32
    out_rows = num_experts * slot_rows

    return ops.custom(
        "quantization.block.scaled.preshuffle.scale.4d_per_expert",
        device=a_scales.device,
        values=[
            a_scales,
            expert_start_indices,
            max_num_tokens_per_expert,
            num_active_experts,
        ],
        out_types=[
            TensorType(
                dtype=DType.float8_e8m0fnu,
                shape=[out_rows, a_scales.shape[1]],
                device=a_scales.device,
            ),
        ],
    )[0].tensor


def block_scaled_preshuffle_b_5d(b: TensorValue) -> TensorValue:
    """Applies the AMD CDNA4 MXFP4 B 5D preshuffle to a rank-3 weight.

    Reorders the packed-FP4 bytes from ``[E, N, K_BYTES]`` row-major into the
    5D ``(E, N0, K0, KLane=4, NLane=16, KPack=16)`` byte layout expected by
    the ``block_scaled_grouped_matmul_amd_preb`` reader. Output is byte-identical to
    ``Shuffler[E].preshuffle_b_5d`` running on the same input.

    Intended for eager invocation from weight adapters (one-shot graph), not
    inside the main forward graph — the preb matmul kernel reads weights
    that are already in this layout.

    Args:
        b: Rank-3 ``uint8`` tensor ``[E, N, K_BYTES]`` of packed FP4 weights.
            ``N`` must be a multiple of 16 and ``K_BYTES`` a multiple of 64.

    Returns:
        Rank-3 ``uint8`` tensor with the same shape and total byte count as
        ``b``, with bytes reordered to the 5D layout.
    """
    if b.rank != 3:
        raise ValueError("b must be a rank 3 tensor [E, N, K_BYTES]")
    if b.dtype != DType.uint8:
        raise ValueError(f"b must be uint8 (packed MXFP4), got {b.dtype}")

    return ops.custom(
        "quantization.block.scaled.preshuffle.b.5d",
        device=b.device,
        values=[b],
        out_types=[
            TensorType(
                dtype=DType.uint8,
                shape=b.shape,
                device=b.device,
            ),
        ],
    )[0].tensor


def matmul_static_scaled_float8(
    input: TensorValue,
    weight: TensorValue,
    input_scale: TensorValue,
    weight_scale: TensorValue,
) -> TensorValue:
    """Performs a static-scaled float8 matrix multiplication.

    Computes ``input @ weight.T`` where both tensors are float8, dequantized
    using the provided per-tensor CPU scalar scales before accumulation.
    The output is always ``bfloat16``.

    Args:
        input: Input tensor of rank 2 and dtype ``float8_e4m3fn`` or
            ``float8_e4m3fnuz``.
        weight: Weight tensor of rank 2 and matching float8 dtype, laid out
            so that the K dimension matches ``input.shape[1]``.
        input_scale: Scalar scale factor for ``input`` (shape ``[]`` or
            ``[1]``), must reside on CPU.
        weight_scale: Scalar scale factor for ``weight`` (shape ``[]`` or
            ``[1]``), must reside on CPU.

    Returns:
        A :class:`~max.graph.TensorValue` of shape
        ``[input.shape[0], weight.shape[0]]`` and dtype ``bfloat16``.

    Raises:
        ValueError: If scale shapes are not scalar, input or weight are not
            rank 2, K dimensions do not match, or scales are not on CPU.
    """
    if input_scale.shape not in [[], [1]]:
        raise ValueError(
            "expected input_scale to be a scalar, but got shape of"
            f" {input_scale.shape}"
        )
    if weight_scale.shape not in [[], [1]]:
        raise ValueError(
            "expected weight_scale to be a scalar, but got shape of"
            f" {weight_scale.shape}"
        )

    if input.dtype not in (DType.float8_e4m3fn, DType.float8_e4m3fnuz):
        raise ValueError(
            "expected input dtype to be float8_e4m3fn or float8_e4m3fnuz, but"
            f" got {input.dtype}"
        )
    if weight.dtype not in (DType.float8_e4m3fn, DType.float8_e4m3fnuz):
        raise ValueError(
            "expected weight dtype to be float8_e4m3fn or float8_e4m3fnuz, but"
            f" got {weight.dtype}"
        )

    if input.rank != 2:
        raise ValueError(f"expected input rank to be 2, but got {input.rank}")
    if weight.rank != 2:
        raise ValueError(f"expected weight rank to be 2, but got {weight.rank}")

    if input.shape[1] != weight.shape[1]:
        raise ValueError("K dimension does not match for matmul")

    if input_scale.device != DeviceRef.CPU():
        raise ValueError(
            f"expected input_scale to be on CPU, but got {input_scale.device}"
        )

    if weight_scale.device != DeviceRef.CPU():
        raise ValueError(
            f"expected weight_scale to be on CPU, but got {weight_scale.device}"
        )

    return ops.custom(
        "matmul.static_scaled_float8",
        device=input.device,
        values=[
            input,
            weight,
            input_scale.reshape([]),
            weight_scale.reshape([]),
        ],
        out_types=[
            TensorType(
                dtype=DType.bfloat16,
                shape=[input.shape[0], weight.shape[0]],
                device=input.device,
            )
        ],
    )[0].tensor


def needs_fp8_fnuz_conversion() -> bool:
    """Checks if FP8 E4M3FN to FNUZ conversion is needed for AMD GPUs.

    Returns:
        ``True`` if running on AMD GPU with CDNA3 architecture, ``False`` otherwise.
    """
    try:
        return "gfx94" in accelerator_architecture_name()
    except Exception:
        return False


def normalize_e4m3fn_to_e4m3fnuz(
    weight: TensorValue,
    weight_scale: TensorValue,
) -> tuple[TensorValue, TensorValue]:
    """Converts E4M3FN weights to E4M3FNUZ format for AMD GPUs.

    This conversion is necessary because AMD GPUs use the E4M3FNUZ format
    while NVIDIA GPUs use E4M3FN. The key differences are:
    1. The bit pattern 10000000 (-128) represents zero in E4M3FN but NaN in E4M3FNUZ
    2. For the same bit representation, E4M3FNUZ values are half of E4M3FN values

    Args:
        weight: The weight tensor in E4M3FN format.
        weight_scale: The weight scale factor.

    Returns:
        Tuple of (converted_weight, adjusted_weight_scale, adjusted_input_scale).
    """
    if weight.dtype != DType.float8_e4m3fn:
        raise ValueError(
            f"Expected weight dtype to be float8_e4m3fn, but got {weight.dtype}"
        )

    # Convert using custom op that takes float8_e4m3fn input and returns float8_e4m3fnuz
    # Then cast back to float8_e4m3fn to maintain dtype compatibility with kernels
    converted_weight_fnuz = ops.custom(
        "quantization.convert_e4m3fn_to_e4m3fnuz",
        device=weight.device,
        values=[weight],
        out_types=[
            TensorType(
                dtype=DType.float8_e4m3fnuz,
                shape=weight.shape,
                device=weight.device,
            )
        ],
    )[0].tensor

    # Cast back to float8_e4m3fn to maintain kernel compatibility
    # The bit pattern has been converted, but we need FN dtype for the kernels
    # converted_weight = ops.cast(converted_weight_fnuz, DType.float8_e4m3fn)

    # For the same bits representation, e4m3fnuz value is half of
    # the e4m3fn value, so we should double the scaling factor to
    # get the same dequantized value.
    adjusted_weight_scale = weight_scale * ops.constant(
        2.0, weight_scale.dtype, device=weight_scale.device
    )

    return converted_weight_fnuz, adjusted_weight_scale


def convert_weights_to_fp8_fnuz_if_needed(
    weight: TensorValue,
    weight_scale: TensorValue,
) -> tuple[TensorValue, TensorValue]:
    """Converts weights and scales to FP8 FNUZ format if needed for AMD GPUs.

    This utility function checks if FP8 FNUZ conversion is needed, currently onli AMD MI300 GPUs,
    and performs the conversion if required. This centralizes the conversion logic
    that was previously duplicated across multiple files.

    Args:
        weight: The weight tensor to potentially convert.
        weight_scale: The weight scale factor.

    Returns:
        Tuple of (weight, weight_scale) - converted if needed, original otherwise.
    """
    if needs_fp8_fnuz_conversion() and weight.dtype == DType.float8_e4m3fn:
        return normalize_e4m3fn_to_e4m3fnuz(weight, weight_scale)
    return weight, weight_scale


def merge_ragged_tensors(
    a: TensorValue,
    a_row_offsets: TensorValue,
    b: TensorValue,
    b_row_offsets: TensorValue,
    padded_b: bool = False,
) -> tuple[TensorValue, TensorValue]:
    """Merges two ragged tensors into a single ragged tensor.

    Both ragged tensors must have the same batch size (same number of row
    offsets). This function interleaves the rows from each tensor based on
    their row offsets.

    Args:
        a: The first ragged tensor of shape [total_a_rows, ...].
        a_row_offsets: The row offsets of the first ragged tensor,indicating
            where each batch starts and ends in `a`.
        b: The second ragged tensor of shape [total_b_rows, ...].
        b_row_offsets: The row offsets of the second ragged tensor, indicating
            where each batch starts and ends in `b`.
        padded_b: Whether `b` may carry padding rows past its live total. They
            copy after the last batch's rows and the merged offsets skip them.

    Returns:
        A tuple of two tensors:
            - The merged ragged tensor with shape
                [total_a_rows + total_b_rows, ...].
            - The merged row offsets with the same shape as input row offsets.

    The following example interleaves two ragged tensors that share a batch
    size of 2. Row ``a = [1, 2, 3, 4, 5, 6]`` with offsets ``[0, 2, 6]`` and
    row ``b = [7, 8, 9, 10]`` with offsets ``[0, 3, 4]`` merge into
    ``[1, 2, 7, 8, 9, 3, 4, 5, 6, 10]`` with offsets ``[0, 5, 10]``:

    .. code-block:: python

        from max.driver import Accelerator, CPU, accelerator_count
        from max.dtype import DType
        from max.graph import DeviceRef, Graph, TensorType
        from max.nn._graph_ops import merge_ragged_tensors

        device = Accelerator() if accelerator_count() > 0 else CPU()
        device_ref = DeviceRef.from_device(device)

        with Graph(
            "merge_ragged_tensors_example",
            input_types=(
                TensorType(DType.int32, ["a_seq_len"], device=device_ref),
                TensorType(DType.uint32, ["offsets_len"], device=device_ref),
                TensorType(DType.int32, ["b_seq_len"], device=device_ref),
                TensorType(DType.uint32, ["offsets_len"], device=device_ref),
            ),
        ) as graph:
            a, a_row_offsets, b, b_row_offsets = (v.tensor for v in graph.inputs)
            merged_tensor, merged_row_offsets = merge_ragged_tensors(
                a, a_row_offsets, b, b_row_offsets
            )
            graph.output(merged_tensor, merged_row_offsets)
    """
    if a.dtype != b.dtype:
        raise ValueError("a and b must have the same dtype")

    if a_row_offsets.shape[0] != b_row_offsets.shape[0]:
        raise ValueError(
            "a_row_offsets and b_row_offsets must have the same shape"
        )

    c_shape = [a.shape[0] + b.shape[0]] + a.shape[1:]

    results = ops.custom(
        "ragged.merge_ragged_tensors_padded_b"
        if padded_b
        else "ragged.merge_ragged_tensors",
        device=a.device,
        values=[a, a_row_offsets, b, b_row_offsets],
        out_types=[
            TensorType(dtype=a.dtype, shape=c_shape, device=a.device),
            TensorType(
                dtype=DType.uint32, shape=a_row_offsets.shape, device=a.device
            ),
        ],
    )

    return results[0].tensor, results[1].tensor


def mtp_eh_norm(
    embed: TensorValue,
    prev_hidden: TensorValue,
    enorm_weight: TensorValue,
    hnorm_weight: TensorValue,
    epsilon: float,
    block_threads: int | None = None,
) -> TensorValue:
    """Normalizes both inputs of an MTP draft layer into one projection input.

    A multi-token-prediction draft predicts a token two ahead from the
    embedding of the token the target just produced and the target's hidden
    state. Each is RMS-normalized with its own weight, and the pair is
    projected back to one hidden width. This returns that projection's input
    in a single pass.

    Normalization matches :func:`~max.graph.ops.rms_norm` in its Llama-style
    configuration -- ``weight_offset=0`` and ``multiply_before_cast=False``.
    Do not use this with the Gemma-style configuration.

    Args:
        embed: The token embeddings, ``[num_tokens, hidden_size]``.
        prev_hidden: The target hidden states, with the shape, dtype, and
            device of ``embed``.
        enorm_weight: The embedding norm weight, ``[hidden_size]``.
        hnorm_weight: The hidden-state norm weight, ``[hidden_size]``.
        epsilon: The constant added inside the square root.
        block_threads: The threads per block; must be a whole number of
            warps.
            ``None`` picks ``hidden_size // 16``, at which each thread holds
            its 16 columns of the row in registers, when ``hidden_size`` is a
            multiple of 1024 (whole 64-lane warps, so whole warps on 32- and
            64-lane GPUs alike) and that width is at most 1024; otherwise it
            picks 256.

    Returns:
        The projection input, ``[num_tokens, 2 * hidden_size]`` in the dtype
        of ``embed``, with the normalized embedding in the leading columns and
        the normalized hidden state in the trailing ones.

    Raises:
        ValueError: If the inputs disagree in shape, dtype or device, if the
            hidden size is not statically known, if the dtype is float8, or if
            ``block_threads`` is not a positive multiple of 32 no greater than
            1024.
    """
    if embed.shape != prev_hidden.shape:
        raise ValueError(
            "embed and prev_hidden must have the same shape, got"
            f" {embed.shape} and {prev_hidden.shape}"
        )
    if embed.dtype != prev_hidden.dtype:
        raise ValueError(
            "embed and prev_hidden must have the same dtype, got"
            f" {embed.dtype} and {prev_hidden.dtype}"
        )
    if embed.device != prev_hidden.device:
        raise ValueError(
            "embed and prev_hidden must be on the same device, got"
            f" {embed.device} and {prev_hidden.device}"
        )
    for name, w in (
        ("enorm_weight", enorm_weight),
        ("hnorm_weight", hnorm_weight),
    ):
        if w.dtype != embed.dtype:
            raise ValueError(
                f"{name} must match embed's dtype {embed.dtype}, got {w.dtype}"
            )
        if w.device != embed.device:
            raise ValueError(
                f"{name} must be on embed's device {embed.device}, got"
                f" {w.device}"
            )
        if w.shape[0] != embed.shape[1]:
            raise ValueError(
                f"{name} length {w.shape[0]} must equal the hidden size"
                f" {embed.shape[1]}"
            )
    if embed.dtype in (DType.float8_e4m3fn, DType.float8_e5m2):
        raise ValueError(
            f"mtp_eh_norm does not support {embed.dtype}: it accumulates in"
            " float32, where ops.rms_norm reduces float8 in float16"
        )
    if not isinstance(embed.shape[1], StaticDim):
        raise ValueError(
            "the hidden size (embed.shape[1]) must be statically known, got"
            f" {embed.shape[1]}"
        )
    hidden_size = int(embed.shape[1])
    if block_threads is None:
        register_width = hidden_size // 16
        block_threads = (
            register_width
            if hidden_size % (16 * 64) == 0 and register_width <= 1024
            else 256
        )
    if block_threads <= 0 or block_threads % 32 != 0:
        raise ValueError(
            "block_threads must be a positive multiple of 32, got"
            f" {block_threads}"
        )
    if block_threads > 1024:
        raise ValueError(
            "block_threads must not exceed 1024, the largest block any"
            f" supported GPU allows, got {block_threads}"
        )

    return ops.custom(
        "speculative.mtp.eh_norm",
        device=embed.device,
        values=[
            embed,
            prev_hidden,
            enorm_weight,
            hnorm_weight,
            ops.constant(epsilon, dtype=DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=embed.dtype,
                shape=(embed.shape[0], 2 * hidden_size),
                device=embed.device,
            )
        ],
        parameters={
            "hidden_size": hidden_size,
            "block_threads": block_threads,
        },
    )[0].tensor


def eagle_prefill_shift_tokens(
    tokens: TensorValue,
    offsets: TensorValue,
    shift_next_tokens: TensorValue,
) -> TensorValue:
    """Shifts ragged tokens left by 1 per request, appending bonus tokens.

    Args:
        tokens: Flat ragged token sequence of shape ``[total_seq_len]``,
            dtype int64.
        offsets: Row offsets of shape ``[batch_size + 1]``, dtype uint32.
        shift_next_tokens: One token per request of shape ``[batch_size]``,
            dtype int64, to append after shifting.

    Returns:
        Shifted (or copied) tokens with the same shape as ``tokens``.
    """
    results = ops.custom(
        "speculative.eagle_prefill_shift_tokens",
        device=tokens.device,
        values=[tokens, offsets, shift_next_tokens],
        out_types=[
            TensorType(
                dtype=tokens.dtype, shape=tokens.shape, device=tokens.device
            ),
        ],
    )
    return results[0].tensor


def apply_penalties_to_logits(
    logits_buffer: BufferValue,
    frequency_data: TensorValue,
    frequency_offsets: TensorValue,
    *,
    frequency_penalty: TensorValueLike = 0.0,
    presence_penalty: TensorValueLike = 0.0,
    repetition_penalty: TensorValueLike = 1.0,
) -> None:
    """Applies penalties to the logits.

    Args:
        logits_buffer: The buffer to apply penalties to.
        frequency_data: 2d tensor of shape [unique_tokens, 2], where
            the first column indicates the token id and the second column
            indicates the frequency of the token.
        frequency_offsets: 1d tensor of shape [batch_size + 1], indicating
            start of each sequence's data.
        frequency_penalty: The frequency penalty to apply to the model's output.
            A positive value will penalize new tokens based on their frequency
            in the generated text: tokens will receive a penalty proportional
            to the count of appearances.
        presence_penalty: The presence penalty to apply to the model's output
            A positive value will penalize new tokens that have already appeared
            in the generated text at least once by applying a constant penalty.
        repetition_penalty: The repetition penalty to apply to the model's
            output. Values > 1 will penalize new tokens that have already
            appeared in prompt and generated text at least once by dividing the
            logits by the repetition penalty.
    """
    if logits_buffer.rank != 2:
        raise ValueError("logits_buffer must be a 2d buffer")

    if frequency_data.rank != 2:
        raise ValueError("frequency_data must be a 2d tensor")

    if frequency_offsets.rank != 1:
        raise ValueError("frequency_offsets must be a 1d tensor")

    if isinstance(frequency_penalty, float):
        frequency_penalty_tensor = ops.broadcast_to(
            ops.constant(
                frequency_penalty,
                dtype=DType.float32,
                device=logits_buffer.device,
            ),
            [logits_buffer.shape[0]],
        )
    else:
        frequency_penalty_tensor = TensorValue(frequency_penalty)
        if frequency_penalty_tensor.shape[0] != logits_buffer.shape[0]:
            raise ValueError(
                "frequency_penalty tensor shape"
                f" {frequency_penalty_tensor.shape} does not match"
                f" logits_buffer shape {logits_buffer.shape}"
            )

    if isinstance(presence_penalty, float):
        presence_penalty_tensor = ops.broadcast_to(
            ops.constant(
                presence_penalty,
                dtype=DType.float32,
                device=logits_buffer.device,
            ),
            [logits_buffer.shape[0]],
        )
    else:
        presence_penalty_tensor = TensorValue(presence_penalty)
        if presence_penalty_tensor.shape[0] != logits_buffer.shape[0]:
            raise ValueError(
                "presence_penalty tensor shape"
                f" {presence_penalty_tensor.shape} does not match logits_buffer"
                f" shape {logits_buffer.shape}"
            )

    if isinstance(repetition_penalty, float):
        repetition_penalty_tensor = ops.broadcast_to(
            ops.constant(
                repetition_penalty,
                dtype=DType.float32,
                device=logits_buffer.device,
            ),
            [logits_buffer.shape[0]],
        )
    else:
        repetition_penalty_tensor = TensorValue(repetition_penalty)
        if repetition_penalty_tensor.shape[0] != logits_buffer.shape[0]:
            raise ValueError(
                "repetition_penalty tensor shape"
                f" {repetition_penalty_tensor.shape} does not match"
                f" logits_buffer shape {logits_buffer.shape}"
            )

    ops.inplace_custom(
        "sampler.apply_penalties",
        device=logits_buffer.device,
        values=[
            logits_buffer,
            frequency_data,
            frequency_offsets,
            frequency_penalty_tensor,
            presence_penalty_tensor,
            repetition_penalty_tensor,
        ],
    )


def update_frequency_data(
    frequency_data: BufferValue,
    frequency_offsets: TensorValue,
    tokens: TensorValue,
) -> None:
    """Updates the frequency data.

    Args:
        frequency_data: 2d tensor of shape [unique_tokens, 2], where
            the first column indicates the token id and the second column
            indicates the frequency of the token.
        frequency_offsets: 1d tensor of shape [batch_size + 1], indicating
            start of each sequence's data.
        tokens: The tokens to update the frequency data with.
    """
    if frequency_data.rank != 2:
        raise ValueError("frequency_data must be a 2d buffer")

    if frequency_offsets.rank != 1:
        raise ValueError("frequency_offsets must be a 1d tensor")

    if tokens.rank != 1:
        raise ValueError("tokens must be a 1d tensor")

    ops.inplace_custom(
        "sampler.update_frequency_data",
        device=frequency_data.device,
        values=[
            frequency_data,
            frequency_offsets,
            tokens,
        ],
    )


def scatter_set_constant(
    data: BufferValueLike,
    indices: TensorValueLike,
    fill_val: float,
) -> None:
    """Scatters values into a tensor at specified indices."""
    data = BufferValue(data)
    indices = TensorValue(indices)

    if data.rank != 2:
        raise ValueError(
            "scatter_set_constant currently only supports 2d tensors"
        )

    if indices.rank != 2:
        raise ValueError(
            "scatter_set_constant currently only supports 2d indices"
        )

    # Each indices row is a (row, col) coordinate into `data`. The kernel
    # reads indices[i, 1] unconditionally, so a statically-known inner
    # dimension other than 2 would read out of bounds.
    coords_per_index = indices.shape[1]
    if isinstance(coords_per_index, StaticDim) and int(coords_per_index) != 2:
        raise ValueError(
            "scatter_set_constant indices must have shape [num_indices, 2] "
            f"of (row, col) coordinates, got inner dimension {coords_per_index}"
        )

    ops.inplace_custom(
        "gather_scatter.scatter_set_constant",
        device=data.device,
        values=[
            data,
            indices,
            ops.constant(fill_val, data.dtype, device=DeviceRef.CPU()),
        ],
    )


def apply_packed_bitmask(
    logits: TensorValueLike,
    packed: TensorValueLike,
    fill_val: float = -10000.0,
) -> TensorValue:
    """Masks logits with a packed-int32 grammar bitmask in one fused GPU pass.

    Unpacks a packed bitmask (1 bit per token, 32 tokens per ``int32`` word) and
    applies it to ``logits`` without materializing an intermediate bool tensor:
    a token is kept when its bit is set, otherwise its logit is replaced with
    ``fill_val``.

    Args:
        logits: Logits tensor of shape ``[batch, vocab]`` or
            ``[batch, num_positions, vocab]``.
        packed: Packed ``int32`` bitmask of shape ``[..., ceil(vocab / 32)]``
            with leading dims matching ``logits``. A set bit means the token is
            grammar-valid. Trailing 32-bit alignment padding beyond ``vocab`` is
            never read.
        fill_val: Value written for masked-out (grammar-invalid) tokens.

    Returns:
        Masked logits, same shape and dtype as ``logits``.
    """
    logits = TensorValue(logits)
    packed = TensorValue(packed)

    if packed.dtype != DType.int32:
        raise ValueError(
            f"apply_packed_bitmask requires an int32 bitmask, got {packed.dtype}"
        )
    if logits.rank != packed.rank:
        raise ValueError(
            "apply_packed_bitmask requires logits and packed bitmask of equal "
            f"rank, got {logits.rank} and {packed.rank}"
        )
    if logits.rank not in (2, 3):
        raise ValueError(
            f"apply_packed_bitmask requires 2d or 3d logits, got {logits.rank}"
        )

    # The kernel is rank-2 ([rows, vocab]); collapse any leading dims into a
    # single row dimension so a [batch, num_positions, vocab] acceptance-sampler
    # tensor and a [batch, vocab] token-sampler tensor share one code path.
    orig_shape = logits.shape
    if logits.rank == 3:
        rows = logits.shape[0] * logits.shape[1]
        logits_2d = ops.reshape(logits, [rows, logits.shape[2]])
        packed_2d = ops.reshape(packed, [rows, packed.shape[2]])
    else:
        logits_2d = logits
        packed_2d = packed

    masked = ops.custom(
        "sampler.apply_packed_bitmask",
        device=logits.device,
        values=[
            logits_2d,
            packed_2d,
            ops.constant(fill_val, logits.dtype, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=logits.dtype,
                shape=logits_2d.shape,
                device=logits.device,
            )
        ],
    )[0].tensor

    if logits.rank == 3:
        return ops.reshape(masked, orig_shape)
    return masked


def apply_packed_bitmask_with_penalties(
    logits: TensorValueLike,
    packed: TensorValueLike,
    fill_val: float,
    frequency_data: TensorValueLike,
    frequency_offsets: TensorValueLike,
    frequency_penalty: TensorValueLike,
    presence_penalty: TensorValueLike,
) -> TensorValue:
    """Applies a packed grammar bitmask, then presence/frequency penalties.

    Equal to :func:`apply_packed_bitmask` followed by
    :func:`apply_penalties_to_logits` on the kept tokens only, in one output:
    a masked-out or ``-inf`` token is never penalized, so a negative penalty
    cannot lift it back. Zero penalties leave the mask's output unchanged.

    Args:
        logits: ``[rows, vocab]`` or ``[batch, num_positions, vocab]`` logits.
        packed: Packed ``int32`` bitmask with leading dims matching ``logits``.
        fill_val: Value written for masked-out tokens.
        frequency_data: ``[entries, 2]`` int32 CSR of ``[token, count]``; a
            negative token is padding.
        frequency_offsets: ``[rows + 1]`` uint32 start of each logit row's
            entries, rows counted after flattening the leading dims.
        frequency_penalty: ``[rows]`` float32, multiplied by the count.
        presence_penalty: ``[rows]`` float32, subtracted once per seen token.

    Returns:
        Masked, penalized logits, same shape and dtype as ``logits``.
    """
    logits = TensorValue(logits)
    packed = TensorValue(packed)
    if packed.dtype != DType.int32:
        raise ValueError(
            "apply_packed_bitmask_with_penalties requires an int32 bitmask,"
            f" got {packed.dtype}"
        )
    if logits.rank != packed.rank or logits.rank not in (2, 3):
        raise ValueError(
            "apply_packed_bitmask_with_penalties requires 2d or 3d logits and"
            f" a bitmask of equal rank, got {logits.rank} and {packed.rank}"
        )
    orig_shape = logits.shape
    if logits.rank == 3:
        rows = logits.shape[0] * logits.shape[1]
        logits_2d = ops.reshape(logits, [rows, logits.shape[2]])
        packed_2d = ops.reshape(packed, [rows, packed.shape[2]])
    else:
        logits_2d = logits
        packed_2d = packed
    row_dim = logits_2d.shape[0]
    masked = ops.custom(
        "sampler.apply_packed_bitmask_with_penalties",
        device=logits.device,
        values=[
            logits_2d,
            packed_2d,
            ops.constant(fill_val, logits.dtype, device=DeviceRef.CPU()),
            TensorValue(frequency_data),
            TensorValue(frequency_offsets),
            ops.rebind(TensorValue(frequency_penalty), [row_dim]),
            ops.rebind(TensorValue(presence_penalty), [row_dim]),
        ],
        out_types=[
            TensorType(
                dtype=logits.dtype,
                shape=logits_2d.shape,
                device=logits.device,
            )
        ],
    )[0].tensor
    if logits.rank == 3:
        return ops.reshape(masked, orig_shape)
    return masked


def scatter_nd_skip_oob_indices(
    input: TensorValueLike,
    updates: TensorValueLike,
    indices: TensorValueLike,
) -> TensorValue:
    """Scatters updates into a copy of the input, skipping out-of-bounds indices.

    Matches :func:`~max.graph.ops.scatter_nd` except for out-of-bounds
    indices: the op skips the update for an index outside the range
    ``[-dim, dim)`` of the axis it indexes.

    Args:
        input: The tensor to write elements to.
        updates: The elements to write to ``input``, in the dtype of
            ``input``.
        indices: The int32 or int64 indices specifying where to write
            updates. The shape should be ``[num_updates, rank]`` for full
            indexing or ``[num_updates, k]`` for partial indexing where
            ``k < rank``.

    Returns:
        A tensor with the shape and dtype of ``input``, holding the scattered
        result.

    Raises:
        ValueError: If ``input`` and ``updates`` differ in dtype,
            ``indices`` is neither int32 nor int64, or the tensors are on
            different devices.
    """
    input = TensorValue(input)
    updates = TensorValue(updates)
    indices = TensorValue(indices)

    if input.dtype != updates.dtype:
        raise ValueError(
            f"The input dtype ({input.dtype}) and updates dtype"
            f" ({updates.dtype}) must match"
        )

    if indices.dtype not in (DType.int32, DType.int64):
        raise ValueError(
            f"Invalid indices dtype: '{indices.dtype}'. Indices must be of type"
            " int32 or int64."
        )

    assert_same_device(input=input, updates=updates, indices=indices)

    return ops.custom(
        "gather_scatter.scatter_nd.skip_oob_indices",
        device=input.device,
        values=[input, updates, indices],
        out_types=[TensorType(input.dtype, input.shape, device=input.device)],
    )[0].tensor


def top_k_per_row(
    input: TensorValue, k: TensorValue, max_k: int
) -> tuple[TensorValue, TensorValue]:
    """:func:`~max.graph.ops.top_k` over the last axis, with a count per row.

    Row ``r`` gets the first ``k[r]`` picks ``ops.top_k(input, max_k)`` makes
    for it, in descending order; the rest of its ``max_k`` slots hold the
    lowest value of the dtype (``-inf`` for floats) and index ``-1``. Equal
    values may come out in any order, and which of them fill the last slots
    is unspecified. ``input`` must not contain NaN; mask it to ``-inf``
    first if it may.

    Args:
        input: ``[rows, n]`` values to select from.
        k: ``[rows]`` int64 picks per row on ``input``'s device, each in
            ``[0, max_k]``.
        max_k: The output width, at most ``n``.

    Returns:
        ``[rows, max_k]`` values in ``input``'s dtype and their int64 column
        indices.
    """
    _check_rank(2, input=input)
    _check_rank(1, k=k)
    _check_dtype(DType.int64, k=k)
    if not 0 <= max_k <= int(input.shape[1]):
        raise ValueError(f"max_k must be in [0, {input.shape[1]}], got {max_k}")
    rows = input.shape[0]
    values, indices = ops.custom(
        "reduction.top_k.per_row",
        device=input.device,
        values=[input, ops.rebind(k, [rows])],
        out_types=[
            TensorType(input.dtype, [rows, max_k], input.device),
            TensorType(DType.int64, [rows, max_k], input.device),
        ],
        parameters={"max_k": max_k},
    )
    return values.tensor, indices.tensor


def _sampler_parameters(deterministic: bool) -> dict[str, bool] | None:
    # The op defaults to True, so only an opt-out is named. That leaves the
    # graphs that take the default unchanged.
    return None if deterministic else {"deterministic": False}


def topk_fused_sampling(
    logits: TensorValue,
    top_k: TensorValueLike,
    *,
    temperature: TensorValueLike = 1.0,
    max_k: TensorValueLike | None = None,
    min_top_p: TensorValueLike | None = None,
    top_p: TensorValueLike = 1.0,
    min_p: TensorValueLike | None = None,
    seed: TensorValueLike = 0,
    deterministic: bool = True,
) -> TensorValue:
    """Performs top-k sampling with temperature scaling.

    Args:
        logits: Input logits tensor of shape [batch_size, vocab_size].
        top_k: Number of top tokens to consider for sampling. Can be a scalar
            (which will be expanded to batch_size) or a tensor of shape
            [batch_size].
        temperature: Temperature for scaling logits before sampling.
        max_k: Maximum value of k across the batch, or ``-1`` if any row's
            ``top_k`` is ``-1`` or ``0`` (no limit): the kernel resolves a
            row's ``-1`` to ``max_k``. Required when top_k is a tensor.
        min_top_p: Smallest ``top_p`` across the batch, as a scalar for the
            kernel's scalar threshold.
        top_p: Top-p (nucleus) sampling threshold. Can be a scalar or tensor.
        min_p: Per-row min_p probability filtering threshold of shape
            [batch_size]. Tokens with probability below
            ``min_p * max_prob`` are zeroed before sampling.
        seed: Seed for the random number generator. Can be a scalar or tensor.
        deterministic: Whether the GPU sampler takes its deterministic path.
            ``False`` lets it take a faster path that gives up that
            guarantee. The CPU sampler ignores it. Defaults to ``True``.

    Returns:
        Sampled tokens tensor of shape [batch_size, 1].

    Raises:
        ValueError: If input validation fails.
    """
    batch_size = logits.shape[0]
    device = logits.device
    max_k_tensor = max_k

    if isinstance(top_k, int):
        if top_k <= -1:
            raise ValueError(f"top_k must be greater than -1, got {top_k}")

        if top_k == 0:
            top_k = -1

        max_k_tensor = ops.constant(
            top_k, dtype=DType.int64, device=DeviceRef.CPU()
        )
        top_k_tensor = ops.broadcast_to(
            ops.constant(top_k, dtype=DType.int64, device=device), [batch_size]
        )
    else:
        top_k_tensor = TensorValue(top_k)
        top_k_tensor = ops.where(top_k_tensor == 0, -1, top_k_tensor)
        if max_k_tensor is None:
            raise ValueError(
                "max_k must be explicitly set when top_k is a tensor"
            )
        if top_k_tensor.shape[0] != batch_size:
            raise ValueError(
                f"top_k tensor shape {top_k_tensor.shape} does not match"
                f" batch_size {batch_size}"
            )
        max_k_tensor = TensorValue(max_k_tensor)

    if isinstance(temperature, float):
        temperature_tensor = ops.broadcast_to(
            ops.constant(temperature, dtype=DType.float32, device=device),
            [batch_size],
        )
    else:
        temperature_tensor = TensorValue(temperature)
        if temperature_tensor.shape[0] != batch_size:
            raise ValueError(
                f"temperature tensor shape {temperature_tensor.shape} does not"
                f" match batch_size {batch_size}"
            )

    # Handle top_p parameter - can be scalar or tensor
    min_top_p_tensor = min_top_p
    if isinstance(top_p, float | int):
        if top_p <= 0 or top_p > 1:
            raise ValueError(f"expected top_p to be in (0, 1], got {top_p}")
        top_p_tensor = ops.broadcast_to(
            ops.constant(top_p, dtype=DType.float32, device=device),
            [batch_size],
        )
        # Set min_top_p to the scalar value if provided, otherwise use top_p
        min_top_p_value = min_top_p if min_top_p is not None else top_p
        assert isinstance(min_top_p_value, float | int)
        min_top_p_tensor = ops.constant(
            min_top_p_value, dtype=DType.float32, device=DeviceRef.CPU()
        )
    else:
        top_p_tensor = TensorValue(top_p)
        if top_p_tensor.shape[0] != batch_size:
            raise ValueError(
                f"top_p tensor shape {top_p_tensor.shape} does not match"
                f" batch_size {batch_size}"
            )
        # When top_p is a tensor, min_top_p must be provided
        if min_top_p is None:
            raise ValueError(
                "min_top_p must be explicitly set when top_p is a tensor"
            )
        min_top_p_tensor = TensorValue(min_top_p)

    # Handle min_p parameter - per-row tensor
    if min_p is None:
        min_p_tensor = ops.broadcast_to(
            ops.constant(0.0, dtype=DType.float32, device=device),
            [batch_size],
        )
    else:
        min_p_tensor = TensorValue(min_p)
        if min_p_tensor.shape[0] != batch_size:
            raise ValueError(
                f"min_p tensor shape {min_p_tensor.shape} does not match"
                f" batch_size {batch_size}"
            )

    # Handle seed parameter - can be scalar or tensor
    if isinstance(seed, int):
        seed_tensor = ops.broadcast_to(
            ops.constant(seed, dtype=DType.uint64, device=device), [batch_size]
        )
    else:
        seed_tensor = TensorValue(seed)
        if seed_tensor.shape[0] != batch_size:
            raise ValueError(
                f"seed tensor shape {seed_tensor.shape} does not match"
                f" batch_size {batch_size}"
            )

    batch_shape = logits.shape[:-1]

    return ops.custom(
        "sampler.fused_token_sampling",
        device=logits.device,
        values=[
            top_k_tensor,
            max_k_tensor,
            temperature_tensor,
            top_p_tensor,
            min_top_p_tensor,
            min_p_tensor,
            seed_tensor,
            logits,
        ],
        out_types=[
            TensorType(
                dtype=DType.int64, shape=batch_shape + [1], device=device
            )
        ],
        parameters=_sampler_parameters(deterministic),
    )[0].tensor


@overload
def topk_fused_sampling_with_dist(
    logits: TensorValue,
    *,
    top_k: TensorValue,
    temperature: TensorValue,
    top_p: TensorValue,
    seed: TensorValue,
    deterministic: bool = True,
    into: None = None,
) -> tuple[TensorValue, TensorValue]: ...


@overload
def topk_fused_sampling_with_dist(
    logits: TensorValue,
    *,
    top_k: TensorValue,
    temperature: TensorValue,
    top_p: TensorValue,
    seed: TensorValue,
    deterministic: bool = True,
    into: PoolRows | None,
) -> tuple[TensorValue, TensorValue | None]: ...


def topk_fused_sampling_with_dist(
    logits: TensorValue,
    *,
    top_k: TensorValue,
    temperature: TensorValue,
    top_p: TensorValue,
    seed: TensorValue,
    deterministic: bool = True,
    into: PoolRows | None = None,
) -> tuple[TensorValue, TensorValue | None]:
    """Samples a token per row and returns the distribution it came from.

    Applies per-row temperature, top-k and top-p to ``logits``, samples one
    token per row, and also returns the masked, renormalized distribution the
    token was drawn from. Speculative decoding subtracts that distribution to
    build its rejection residual, and reads the sampled token's own
    probability out of it -- a value the sampler must agree with, so it comes
    from the sampling kernel rather than a separate softmax.

    This is the same kernel and the same code path as
    :func:`topk_fused_sampling`, with the distribution write enabled.
    GPU-only.

    Args:
        logits: Raw logits ``[rows, vocab_size]``. Softmax is fused in.
        top_k: Per-row top-k ``[rows]``, int64. ``-1`` disables top-k, which
            is the production sentinel (``SamplingParams`` normalizes ``0``
            to ``-1``).
        temperature: Per-row temperature ``[rows]``, float32. ``0`` is
            clamped, collapsing the row to its argmax.
        top_p: Per-row nucleus threshold ``[rows]``, float32.
        seed: Per-row RNG seed ``[rows]``, uint64.
        deterministic: Whether the sampler takes its deterministic path, as
            for :func:`topk_fused_sampling`. Defaults to ``True``.
        into: The pool row, ``[rows]``, that each row's distribution goes to,
            in place of being returned. Two rows may name the same pool row
            only if the caller ignores what they draw. A pool row wider than
            ``logits`` keeps its tail.

    Returns:
        ``(token_ids, distribution)``: int64 ``[rows]`` and float32
        ``[rows, vocab_size]``, or ``None`` when ``into`` takes it.

    Raises:
        ValueError: If the logits are not rank-2 on GPU, or a per-row
            parameter does not carry exactly one entry per logits row.
    """
    if logits.rank != 2:
        raise ValueError(
            "topk_fused_sampling_with_dist requires rank-2 logits, got "
            f"{logits.rank}"
        )
    if logits.device == DeviceRef.CPU():
        raise ValueError("topk_fused_sampling_with_dist is GPU-only")

    rows = logits.shape[0]
    device = logits.device

    # The kernel indexes all four per row, so a short one is an out-of-bounds
    # device read rather than a graph-construction error.
    for name, param in (
        ("top_k", top_k),
        ("temperature", temperature),
        ("top_p", top_p),
        ("seed", seed),
    ):
        if param.rank != 1 or param.shape[0] != rows:
            raise ValueError(
                f"{name} must be rank-1 with shape [{rows}] to match the"
                f" logits rows, got {param.shape}"
            )

    # The kernel resolves a per-row ``-1`` against this default and then
    # clamps a non-positive k to the vocabulary, so forwarding the sentinel
    # keeps every token for the rows that asked for no top-k. Passing the
    # vocabulary size instead would work but requires a static dimension.
    max_k = ops.constant(-1, DType.int64, DeviceRef.CPU())

    if into is not None:
        tokens = ops.inplace_custom(
            "sampler.fused_token_sampling_into_pool",
            device=device,
            values=[
                into.pool,
                into.rows,
                top_k,
                max_k,
                temperature,
                top_p,
                seed,
                logits,
            ],
            out_types=[TensorType(DType.int64, [rows], device=device)],
            parameters=_sampler_parameters(deterministic),
        )[0].tensor
        return tokens, None

    results = ops.custom(
        "sampler.fused_token_sampling_with_dist",
        device=device,
        values=[top_k, max_k, temperature, top_p, seed, logits],
        out_types=[
            TensorType(dtype=DType.int64, shape=[rows], device=device),
            TensorType(dtype=DType.float32, shape=logits.shape, device=device),
        ],
        parameters=_sampler_parameters(deterministic),
    )
    return results[0].tensor, results[1].tensor


def topk_topp_masked_probs(
    logits: TensorValue,
    *,
    top_k: TensorValue,
    temperature: TensorValue,
    top_p: TensorValue,
) -> TensorValue:
    """Computes each row's top-k/top-p masked softmax, without sampling.

    A token survives the joint constraint iff
    ``e_i = exp((logit_i - row_max) / temperature)`` exceeds the row's
    cutoff, with masked probability ``e_i / kept_mass``; everything else is
    zero. Each output row is that masked renormalized distribution -- the
    same form :func:`topk_fused_sampling_with_dist` emits for the draft, so
    speculative verification reads target probabilities and builds its
    rejection residual from this one tensor with no in-graph rebuild.

    GPU-only, with the same top-k sentinel and tie handling as
    :func:`topk_fused_sampling_with_dist`.

    Args:
        logits: Raw logits ``[rows, vocab_size]``.
        top_k: Per-row top-k ``[rows]``, int64.
        temperature: Per-row temperature ``[rows]``, float32.
        top_p: Per-row nucleus threshold ``[rows]``, float32.

    Returns:
        The masked distribution, float32 ``[rows, vocab_size]``.

    Raises:
        ValueError: If the logits are not rank-2 on GPU.
    """
    if logits.rank != 2:
        raise ValueError(
            f"topk_topp_masked_probs requires rank-2 logits, got {logits.rank}"
        )
    if logits.device == DeviceRef.CPU():
        raise ValueError("topk_topp_masked_probs is GPU-only")

    device = logits.device
    return ops.custom(
        "sampler.topk_topp_masked_probs",
        device=device,
        values=[top_k, temperature, top_p, logits],
        out_types=[
            TensorType(
                dtype=DType.float32,
                shape=logits.shape,
                device=device,
            ),
        ],
    )[0].tensor


def keyed_uniform(seed: TensorValue) -> TensorValue:
    """Draws one uniform value in ``[0, 1)`` per row, keyed off that row's seed.

    :func:`max.graph.ops.random.uniform` reads index 0 of the graph's seed
    tensor and walks the flat element index as its Philox counter, so one
    stream covers the whole tensor. Here each row is its own Philox key: rows
    with equal seeds draw equal values, and a row's draw never depends on how
    many rows share the launch or on where it sits among them.

    Args:
        seed: RNG seed per drawn value, uint64, of any shape.

    Returns:
        The drawn values, ``float32``, shaped like ``seed``.

    Raises:
        ValueError: If the seed is not a uint64 tensor.
    """
    if seed.dtype != DType.uint64:
        raise ValueError(
            f"keyed_uniform requires a uint64 seed, got {seed.dtype}"
        )

    # The kernel keys one Philox stream per row of a flat tensor. Flattening
    # around it lets a caller keep the shape its seeds already have, which for
    # the speculative accept coin is one seed per (request, draft position).
    flat = seed if seed.rank == 1 else ops.reshape(seed, [-1])
    drawn = ops.custom(
        "sampler.keyed_uniform",
        device=flat.device,
        values=[flat],
        out_types=[
            TensorType(
                dtype=DType.float32, shape=[flat.shape[0]], device=flat.device
            )
        ],
    )[0].tensor
    return drawn if seed.rank == 1 else ops.reshape(drawn, seed.shape)


def gumbel_argmax_from_probs(
    probs: TensorValue, *, seed: TensorValue
) -> TensorValue:
    """Draws one token per row, proportionally to unnormalized probabilities.

    Gumbel-max over ``ln(p)``: a zero probability can never win while the row
    has any positive mass, and row normalization does not matter. The Gumbel
    noise is generated inside the kernel from the per-row ``seed``, so rows
    with equal seeds draw with equal noise -- speculative decoding passes one
    seed per request, repeated across its draft positions, to share one noise
    row per request. GPU-only, and not supported on Apple GPUs, where the
    kernel's block reduction cannot cover a full-sized block.

    Args:
        probs: Unnormalized probabilities ``[rows, vocab_size]``, float32.
        seed: Per-row RNG seed ``[rows]``, uint64.

    Returns:
        The drawn token id per row, ``int64 [rows]``.

    Raises:
        ValueError: If the probabilities are not rank-2 on GPU.
    """
    if probs.rank != 2:
        raise ValueError(
            f"gumbel_argmax_from_probs requires rank-2 probs, got {probs.rank}"
        )
    if probs.device == DeviceRef.CPU():
        raise ValueError("gumbel_argmax_from_probs is GPU-only")

    return ops.custom(
        "sampler.gumbel_argmax_from_probs",
        device=probs.device,
        values=[seed, probs],
        out_types=[
            TensorType(
                dtype=DType.int64, shape=[probs.shape[0]], device=probs.device
            )
        ],
    )[0].tensor


def gumbel_argmax_from_residual(
    probs: TensorValue,
    proposal: TensorValue,
    *,
    fallback: TensorValue,
    seed: TensorValue,
) -> TensorValue:
    """Draws one token per row, proportionally to ``max(probs - proposal, 0)``.

    Gumbel-max over ``ln(max(p - q, 0))``: a token with no residual mass can
    never win while the row has any, and row normalization does not matter.
    The subtract and the clamp happen inside the sampling pass, so neither the
    selected proposal mass nor the residual is written to or read from HBM. A
    graph of ``ops.relu(p - q)`` feeding :func:`gumbel_argmax_from_probs` is
    the same draw for two extra ``[rows, vocab_size]`` round-trips plus the
    ops that select the one-hot rows below.

    The noise is generated inside the kernel from the per-row ``seed``, with
    the same per-element sequence :func:`gumbel_argmax_from_probs` uses, so a
    row draws identically whichever of the two it goes through.

    ``fallback`` carries one drafted token id per row: a non-negative entry
    makes that row subtract a one-hot at the token instead of ``proposal``,
    which is exactly the token a rejection step wants removed from a row with
    no proposal distribution. ``-1`` subtracts ``proposal``. GPU-only, and not
    supported on Apple GPUs, where the kernel's block reduction cannot cover a
    full-sized block.

    Args:
        probs: Target probabilities ``[rows, vocab_size]``, float32.
        proposal: Proposal probabilities ``[rows, vocab_size]``, float32 and
            contiguous.
        fallback: Per-row drafted token ids ``[rows]``, int64; ``-1`` for a row
            that should subtract ``proposal``.
        seed: Per-row RNG seed ``[rows]``, uint64.

    Returns:
        The drawn token id per row, ``int64 [rows]``.

    Raises:
        ValueError: If the shapes or dtypes do not match the contract.
    """
    rows = probs.shape[0]
    if proposal.rank != 2:
        raise ValueError(
            f"gumbel_argmax_from_residual requires rank-2 proposal, got"
            f" {proposal.rank}"
        )
    if fallback.rank != 1:
        raise ValueError(
            f"gumbel_argmax_from_residual requires a rank-1 fallback, got"
            f" {fallback.rank}"
        )
    if probs.device == DeviceRef.CPU():
        raise ValueError("gumbel_argmax_from_residual is GPU-only")

    return ops.custom(
        "sampler.gumbel_argmax_from_residual",
        device=probs.device,
        values=[seed, probs, proposal, fallback],
        out_types=[
            TensorType(dtype=DType.int64, shape=[rows], device=probs.device)
        ],
    )[0].tensor


def gumbel_argmax_from_pool_residual(
    probs: TensorValue,
    *,
    proposal: PoolRows,
    fallback: TensorValue,
    seed: TensorValue,
) -> TensorValue:
    """:func:`gumbel_argmax_from_residual` with proposals kept in a pool.

    Row ``r`` subtracts the pool row ``proposal`` names for it; a negative
    entry subtracts nothing. GPU-only.

    Args:
        probs: Target probabilities ``[rows, vocab_size]``, float32.
        proposal: Each row's proposal row, ``[rows]``.
        fallback: Per-row drafted token ids ``[rows]``, int64; ``-1`` for a
            row that subtracts its proposal row.
        seed: Per-row RNG seed ``[rows]``, uint64.

    Returns:
        The drawn token id per row, ``int64 [rows]``.

    Raises:
        ValueError: If the shapes or the device do not match the contract.
    """
    rows = probs.shape[0]
    if proposal.rows.rank != 1 or fallback.rank != 1:
        raise ValueError(
            "gumbel_argmax_from_pool_residual takes rank-1 proposal rows and"
            " fallback"
        )
    if probs.device == DeviceRef.CPU():
        raise ValueError("gumbel_argmax_from_pool_residual is GPU-only")
    return ops.inplace_custom(
        "sampler.gumbel_argmax_from_pool_residual",
        device=probs.device,
        values=[proposal.pool, seed, probs, proposal.rows, fallback],
        out_types=[TensorType(DType.int64, [rows], device=probs.device)],
    )[0].tensor


@overload
def argmax_with_bias(
    logits: TensorValue,
    bias: TensorValue,
    *,
    position: int,
    with_score: Literal[False] = False,
) -> TensorValue: ...


@overload
def argmax_with_bias(
    logits: TensorValue,
    bias: TensorValue,
    *,
    position: int,
    with_score: Literal[True],
) -> tuple[TensorValue, TensorValue]: ...


def argmax_with_bias(
    logits: TensorValue,
    bias: TensorValue,
    *,
    position: int,
    with_score: bool = False,
) -> TensorValue | tuple[TensorValue, TensorValue]:
    """Takes each row's argmax of one position's logits plus a bias.

    Computes ``argmax(logits[:, position, :].cast(float32) +
    bias.cast(float32), axis=-1)`` in one pass, adding in float32 in
    registers. The upcast is exact for 16-bit inputs, so the index equals the
    one ``ops.argmax`` returns on the materialized float32 sum: the lowest
    index wins a tie and NaN never wins. ``logits`` is read in place, so a
    caller that walks the positions of a ``[rows, positions, vocab]`` tensor
    never relays it out. GPU-only.

    With ``with_score``, returns ``(ids, scores)``, the scores fused into the
    same scan. For a row whose float32 sum has a finite maximum the score is
    the one ``top_token_logit`` gives for that sum; a row whose sum holds
    ``+inf`` or has no finite element scores ``+inf``, a rule of this op's
    own, since ``top_token_logit`` skips ``+inf`` elements. Without it,
    returns the ids alone and the kernel never touches the score output.

    Args:
        logits: ``[rows, positions, vocab_size]`` logits.
        bias: ``[rows, vocab_size]`` bias.
        position: The position of ``logits`` to read.
        with_score: Also return the per-row score.

    Returns:
        The argmax per row, ``int64 [rows]``, or with ``with_score`` the
        pair ``(ids, scores)`` with the scores ``float32 [rows]``.

    Raises:
        ValueError: If the ranks are wrong, the position is out of range, or
            the inputs are on the CPU.
    """
    if logits.rank != 3 or bias.rank != 2:
        raise ValueError(
            "argmax_with_bias requires rank-3 logits and rank-2 bias, got "
            f"{logits.rank} and {bias.rank}"
        )
    if logits.device == DeviceRef.CPU():
        raise ValueError("argmax_with_bias is GPU-only")
    positions = logits.shape[1]
    if isinstance(positions, StaticDim) and not 0 <= position < int(positions):
        raise ValueError(
            f"position {position} is outside the {int(positions)} positions"
        )

    results = ops.custom(
        "sampler.argmax_with_bias",
        device=logits.device,
        values=[
            ops.constant(position, DType.int64, device=DeviceRef.CPU()),
            logits,
            bias,
        ],
        out_types=[
            TensorType(
                dtype=DType.int64,
                shape=[logits.shape[0]],
                device=logits.device,
            ),
            # Without the score the kernel never touches this output, so
            # it has no rows.
            TensorType(
                dtype=DType.float32,
                shape=[logits.shape[0] if with_score else 0],
                device=logits.device,
            ),
        ],
        parameters={"with_score": with_score},
    )
    if with_score:
        return results[0].tensor, results[1].tensor
    return results[0].tensor


def top_token_logit(logits: TensorValue) -> TensorValue:
    """Scores each row's top token as ``-log(excluded_mass)``.

    The excluded mass is
    ``sum_{j != top} exp(l_j - l_max) + (ties - 1)`` over one row of
    logits, so the score is the top token's logit with the head's
    renormalization removed. Masked ``-inf`` logits contribute nothing.
    A row whose only finite logit is the top scores ``inf``; the caller
    clamps. Runs on CPU and GPU in one launch.

    Args:
        logits: Logits ``[rows, vocab_size]``, float32 or bfloat16.

    Returns:
        The per-row score, float32 ``[rows, 1]``.

    Raises:
        ValueError: If the logits are not rank-2 floating-point.
    """
    if logits.rank != 2:
        raise ValueError(
            f"top_token_logit requires rank-2 logits, got {logits.rank}"
        )
    if not logits.dtype.is_float():
        raise ValueError(
            f"top_token_logit requires floating-point logits, got"
            f" {logits.dtype}"
        )

    return ops.custom(
        "spec.top_token_logit",
        device=logits.device,
        values=[logits],
        out_types=[
            TensorType(
                dtype=DType.float32,
                shape=[logits.shape[0], Dim(1)],
                device=logits.device,
            ),
        ],
    )[0].tensor


def sgmv_kernel(
    input: TensorValue,
    lora: TensorValue,
    lora_ids: TensorValue,
    lora_ranks: TensorValue,
    input_row_offsets: TensorValue,
    max_lora_seq_len: int,
    lora_end_idx: TensorValue | None = None,
    bias: TensorValue | None = None,
) -> TensorValue:
    """Performs the SGMV kernel for LoRA.

    LoRA agnostic, so the call can perform LoRA A or B.

    Args:
        input: The input tensor.
        lora: The LoRA tensor.
        lora_ids: Ids of the LoRAs used for each sequence
        lora_ranks: The ranks of the LoRAs in the batch.
        input_row_offsets: The sequence offsets that use LoRA
        max_lora_seq_len: The maximum sequence length of any given LoRA in the batch
        lora_end_idx: End index of the LoRA-using region; when given, its
            length sets the output row count.
        bias: The LoRA bias

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_rank(2, input=input)

    _check_rank(3, lora=lora)

    _check_same_dtype(input=input, lora=lora)

    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets)

    M = input.shape[0] if not lora_end_idx else lora_end_idx.shape[0]

    out = ops.custom(
        "matmul.lora_sgmv.ragged",
        device=input.device,
        values=[
            input,
            lora,
            input_row_offsets,
            lora_ids,
            ops.constant(
                max_lora_seq_len,
                DType.uint32,
                device=DeviceRef.CPU(),
            ),
        ],
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=[M, lora.shape[1]],
                device=input.device,
            ),
        ],
    )[0].tensor

    return out


def sgmv_lora_kernel(
    input: TensorValue,
    lora_a: TensorValue,
    lora_b: TensorValue,
    lora_ids: TensorValue,
    lora_ranks: TensorValue,
    grouped_row_offsets: TensorValue,
    lora_end_idx: TensorValue,
    max_lora_seq_len: int,
    bias: TensorValue | None = None,
) -> TensorValue:
    """Computes the SGMV LoRA kernel for some number of LoRAs A and B given the input.

    out = Wx + xAB

    SGMV can be explained by two independent kernels:
        - shrink -> shrinks high-dimensional tensor to low-rank tensor
        - expand -> expands low-rank tensor to high-dimensional tensor

    where v = [0, ...] and y = (some output tensor)

    SGMV-shrink:
        v += xA

    SGMV-expand:
        y += vB

    Args:
        input: The input tensor
        lora_a: The LoRA tensor for A
        lora_b: The LoRA tensor for B
        lora_ids: Ids of the LoRAs used for each sequence
        lora_ranks: The ranks of the LoRAs in the batch.
        grouped_row_offsets: The grouped sequence offsets that use LoRA
        lora_end_idx: End index of the LoRA-using region of the batch, passed
            to the kernel.
        max_lora_seq_len: The maximum sequence length of any given LoRA in the batch
        bias: The LoRA bias

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_rank(2, input=input)

    _check_rank(3, lora_a=lora_a, lora_b=lora_b)

    _check_same_dtype(input=input, lora_a=lora_a, lora_b=lora_b)

    _check_dtype(DType.uint32, grouped_row_offsets=grouped_row_offsets)

    v = sgmv_kernel(
        input,
        lora_a,
        lora_ids,
        lora_ranks,
        grouped_row_offsets,
        max_lora_seq_len,
        lora_end_idx,
        bias,
    )

    output = sgmv_kernel(
        v,
        lora_b,
        lora_ids,
        lora_ranks,
        grouped_row_offsets,
        max_lora_seq_len,
        lora_end_idx,
        bias,
    )

    return output


def sgmv_lora_qkv_shrink(
    input: TensorValue,
    lora_a: TensorValue,
    lora_ids: TensorValue,
    lora_grouped_offsets: TensorValue,
    lora_end_idx: TensorValue,
    max_lora_seq_len: int,
    max_rank: int,
) -> TensorValue:
    """LoRA shrink grouped matmul with planar Q/K/V output.

    Performs the LoRA 'shrink' operation for routed tokens using SGMV (segmented
    grouped matrix-vector multiplication). Computes `[M, K] @ [G, 3*rank, K]^T`
    per active LoRA adapter, then permutes the flat `[M, 3*rank]` result into a
    planar layout `[3, M, rank]` representing separate Q, K, V projections.

    Args:
        input: Routed activation matrix with shape (M, K), where M is the total
            number of tokens and K is the hidden dimension.
        lora_a: Shrink weights for all LoRA adapters, shape (G, 3*rank, K) where
            G is the number of adapters and rank is the LoRA rank.
        lora_ids: Expert/adapter indices for each active group, shape (num_active,).
            Values in range [0, G). May use -1 to indicate inactive slots.
        lora_grouped_offsets: Inclusive prefix sums of tokens per active adapter,
            shape (num_active + 1,). Defines per-adapter [start, end) ranges in
            input. Must be non-decreasing with offsets[0] == 0.
        lora_end_idx: End index of the LoRA-using region; its length sets the
            number of rows.
        max_lora_seq_len: Upper bound on tokens for any active adapter. Used for
            kernel tuning and memory allocation.
        max_rank: The maximum LoRA rank, determines output shape.

    Returns:
        Output tensor with planar Q/K/V layout, shape (3, M, max_rank).

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_rank(2, input=input)

    _check_rank(3, lora_a=lora_a)

    _check_same_dtype(input=input, lora_a=lora_a)

    _check_dtype(DType.uint32, lora_grouped_offsets=lora_grouped_offsets)

    return ops.custom(
        "matmul.lora_sgmv.qkv_shrink.ragged",
        device=input.device,
        values=[
            input,
            lora_a,
            lora_grouped_offsets,
            lora_ids,
            ops.constant(
                max_lora_seq_len,
                DType.uint32,
                device=DeviceRef.CPU(),
            ),
        ],
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=[3, lora_end_idx.shape[0], max_rank],
                device=input.device,
            ),
        ],
    )[0].tensor


def _sgmv_qkv_expand(
    p: TensorValue,
    lora_b: TensorValue,
    lora_ids: TensorValue,
    lora_grouped_offsets: TensorValue,
    q_dim: int,
    kv_dim: int,
    max_lora_seq_len: int,
) -> tuple[TensorValue, TensorValue]:
    """Boundary-aware single-launch LoRA-B expand for fused Q/K/V projections.

    Performs the LoRA 'expand' (up-projection) for routed tokens in ONE grouped
    matmul over a single fused weight, and is correct under grouped-query
    attention (``q_dim != kv_dim``). The kernel selects the Q/K/V boundary
    natively, so no separate K/V offset/id arrays are needed.

    Args:
        p: Planar shrink output, shape (3, M, R) where plane 0/1/2 hold the
            q/k/v low-rank projections.
        lora_b: Fused LoRA-B weight, shape (G, q_dim + 2*kv_dim, R), with output
            rows concatenated along the projection dimension as Q | K | V.
        lora_ids: Adapter indices for each active group, shape (num_active,).
            ``-1`` marks an inactive group.
        lora_grouped_offsets: Inclusive prefix sums of tokens per active adapter,
            shape (num_active + 1,). The same grouping used by the shrink.
        q_dim: Output dimension of the Q projection.
        kv_dim: Output dimension of the K (and V) projection.
        max_lora_seq_len: Upper bound on tokens for any active adapter.

    Returns:
        A tuple ``(q_out, kv_out)`` where ``q_out`` has shape (M, q_dim) and
        ``kv_out`` has shape (2*M, kv_dim) with K rows in [0, M) and V rows in
        [M, 2M) -- the layout consumed by ``kv_cache_ragged_2m_iadd``.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_rank(3, p=p, lora_b=lora_b)

    _check_same_dtype(p=p, lora_b=lora_b)

    _check_dtype(DType.uint32, lora_grouped_offsets=lora_grouped_offsets)

    m_dim = p.shape[1]

    results = ops.custom(
        "matmul.lora_sgmv.qkv_expand.ragged",
        device=p.device,
        values=[
            p,
            lora_b,
            lora_grouped_offsets,
            lora_ids,
            ops.constant(
                max_lora_seq_len,
                DType.uint32,
                device=DeviceRef.CPU(),
            ),
        ],
        out_types=[
            TensorType(
                dtype=p.dtype,
                shape=[m_dim, q_dim],
                device=p.device,
            ),
            TensorType(
                dtype=p.dtype,
                shape=[m_dim * 2, kv_dim],
                device=p.device,
            ),
        ],
    )

    return results[0].tensor, results[1].tensor


@_rejects_split_head_dims
def sgmv_qkv_lora_kernel(
    input: TensorValue,
    lora_a: TensorValue,
    lora_b: TensorValue,
    lora_ids: TensorValue,
    input_row_offsets: TensorValue,
    lora_grouped_offsets: TensorValue,
    lora_end_idx: TensorValue,
    batch_seq_len: TensorValue,
    kv_collection: PagedCacheValues,
    kv_params: KVCacheParams,
    layer_idx: TensorValue,
    q_dim: int,
    kv_dim: int,
    max_lora_seq_len: int,
    max_rank: int,
) -> TensorValue:
    """Computes the SGMV QKV LoRA kernel for Q, K, V projections with LoRA.

    The LoRA 'expand' (up-projection) is a single boundary-aware grouped matmul
    over one fused LoRA-B weight, correct under grouped-query attention
    (``q_dim != kv_dim``). The K/V projections are written directly into the
    paged KV cache; the Q projection is returned.

    Args:
        input: The input tensor.
        lora_a: The fused LoRA A tensor, shape (G, 3*R, K) (q/k/v stacked on
            the rank dim).
        lora_b: The fused LoRA B tensor, shape (G, q_dim + 2*kv_dim, R), with
            output rows concatenated along the projection dimension as Q | K | V.
        lora_ids: IDs of the LoRAs used for each sequence.
        input_row_offsets: The sequence offsets that use LoRA.
        lora_grouped_offsets: Grouped offsets for LoRA sequences.
        lora_end_idx: End index of LoRA tokens in the batch.
        batch_seq_len: Total sequence length of the batch.
        kv_collection: The KV cache.
        kv_params: The key-value cache configuration parameters.
        layer_idx: The layer index to retrieve the KV cache.
        q_dim: Output dimension of the Q projection.
        kv_dim: Output dimension of the K (and V) projection.
        max_lora_seq_len: The maximum sequence length of any given LoRA in the batch.
        max_rank: The maximum rank for the LoRAs.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_rank(2, input=input)

    _check_rank(3, lora_a=lora_a, lora_b=lora_b)

    _check_same_dtype(input=input, lora_a=lora_a, lora_b=lora_b)

    _check_dtype(
        DType.uint32,
        input_row_offsets=input_row_offsets,
        lora_grouped_offsets=lora_grouped_offsets,
        layer_idx=layer_idx,
    )

    # shrink GMM: [M, K] @ [G, 3*R, K] -> planar [3, M, R].
    p = sgmv_lora_qkv_shrink(
        input=input,
        lora_a=lora_a,
        lora_ids=lora_ids,
        lora_grouped_offsets=lora_grouped_offsets,
        lora_end_idx=lora_end_idx,
        max_lora_seq_len=max_lora_seq_len,
        max_rank=max_rank,
    )

    # expand GMM: single boundary-aware launch over the fused LoRA-B weight.
    # q_out: [M, q_dim]; kv_out: [2M, kv_dim] (K rows [0, M), V rows [M, 2M)).
    q_out, kv_out = _sgmv_qkv_expand(
        p=p,
        lora_b=lora_b,
        lora_ids=lora_ids,
        lora_grouped_offsets=lora_grouped_offsets,
        q_dim=q_dim,
        kv_dim=kv_dim,
        max_lora_seq_len=max_lora_seq_len,
    )

    # write [2M, KVdim] directly to the paged cache.
    kv_cache_ragged_2m_iadd(
        kv_params=kv_params,
        a=kv_out,
        kv_collection=kv_collection,
        input_row_offsets=input_row_offsets,
        lora_end_idx=lora_end_idx,
        batch_seq_len=batch_seq_len,
        layer_idx=layer_idx,
    )

    return q_out


def sgmv_qkv_lora_fused(
    input: TensorValue,
    lora_a: TensorValue,
    lora_b: TensorValue,
    lora_ids: TensorValue,
    lora_grouped_offsets: TensorValue,
    lora_end_idx: TensorValue,
    q_dim: int,
    kv_dim: int,
    max_lora_seq_len: int,
    max_rank: int,
) -> TensorValue:
    """Returns the fused ``[q|k|v]`` LoRA contribution for a QKV projection.

    Same shrink + single boundary-aware expand as :func:`sgmv_qkv_lora_kernel`,
    but returns the full ``[q|k|v]`` output of shape ``[M, q_dim + 2*kv_dim]``
    (for the ``M`` LoRA tokens) instead of writing K/V into the cache. The
    caller adds it to the ``qkv`` projection before the fused rope + KV store.

    Args:
        input: The input tensor.
        lora_a: The fused LoRA A tensor, shape (G, 3*R, K) (q/k/v stacked on
            the rank dim).
        lora_b: The fused LoRA B tensor, shape (G, q_dim + 2*kv_dim, R), with
            output rows concatenated along the projection dimension as Q | K | V.
        lora_ids: IDs of the LoRAs used for each sequence.
        lora_grouped_offsets: Grouped offsets for LoRA sequences.
        lora_end_idx: End index of LoRA tokens in the batch.
        q_dim: Output dimension of the Q projection.
        kv_dim: Output dimension of the K (and V) projection.
        max_lora_seq_len: The maximum sequence length of any LoRA in the batch.
        max_rank: The maximum rank for the LoRAs.

    Raises:
        ValueError: on input shapes/dtypes that are invalid for the kernel.
    """
    _check_rank(2, input=input)
    _check_rank(3, lora_a=lora_a, lora_b=lora_b)
    _check_same_dtype(input=input, lora_a=lora_a, lora_b=lora_b)
    _check_dtype(
        DType.uint32,
        lora_grouped_offsets=lora_grouped_offsets,
    )

    m = lora_end_idx.shape[0]

    # shrink GMM: [M, K] @ [G, 3*R, K] -> planar [3, M, R].
    p = sgmv_lora_qkv_shrink(
        input=input,
        lora_a=lora_a,
        lora_ids=lora_ids,
        lora_grouped_offsets=lora_grouped_offsets,
        lora_end_idx=lora_end_idx,
        max_lora_seq_len=max_lora_seq_len,
        max_rank=max_rank,
    )

    # expand GMM: single boundary-aware launch over the fused LoRA-B weight.
    # q_out: [M, q_dim]; kv_out: [2M, kv_dim] (K rows [0, M), V rows [M, 2M)).
    q_out, kv_out = _sgmv_qkv_expand(
        p=p,
        lora_b=lora_b,
        lora_ids=lora_ids,
        lora_grouped_offsets=lora_grouped_offsets,
        q_dim=q_dim,
        kv_dim=kv_dim,
        max_lora_seq_len=max_lora_seq_len,
    )

    # kv_out is [2M, kv_dim] (K then V on dim 0); fold into [M, q_dim+2*kv_dim].
    return ops.concat([q_out, kv_out[:m, :], kv_out[m:, :]], axis=-1)


@_rejects_split_head_dims
def kv_cache_ragged_2m_iadd(
    kv_params: KVCacheParams,
    a: TensorValue,
    kv_collection: PagedCacheValues,
    input_row_offsets: TensorValue,
    lora_end_idx: TensorValue,
    batch_seq_len: TensorValue,
    layer_idx: TensorValue,
) -> None:
    """In-place add to paged KV cache with interleaved K/V layout.

    Performs an in-place addition of new key-value projections to paged KV cache.
    The input tensor `a` uses a "2M" layout where keys and values are interleaved:
    rows [0, m) contain keys and rows [m, 2m) contain values, where m is the number
    of tokens.

    Args:
        kv_params: KV cache configuration parameters.
        a: Input tensor with interleaved K/V data, shape (2*m, hidden_size) where
            m is the number of tokens. Rows [0, m) are keys, rows [m, 2m) are values.
        kv_collection: The paged KV cache collection containing cache blocks,
            cache lengths, lookup tables, and max lengths tensors.
        input_row_offsets: Ragged tensor offsets indicating where each batch starts and ends
        lora_end_idx: End index of LoRA token portion. Marks the boundary between
            LoRA sequences and base model sequences in the batch.
        batch_seq_len: Total sequence length in the batch. Used for indexing
            into the value portion of `a`.
        layer_idx: The transformer layer index to update in the KV cache.

    Raises:
        ValueError: If `a` does not have rank 2.
        ValueError: If `input_row_offsets` does not have rank 1.
    """
    _check_rank(2, a=a)
    _check_rank(1, input_row_offsets=input_row_offsets)

    ops.inplace_custom(
        "kv_cache.ragged.paged.2m_iadd",
        device=input_row_offsets.device,
        values=[
            a,
            *kv_collection.flatten_without_attention_dispatch_metadata(),
            input_row_offsets,
            lora_end_idx,
            batch_seq_len,
            layer_idx,
        ],
    )


def spatial_merge(
    input: TensorValue,
    grid_thw: TensorValue,
    hidden_size: int,
    merge_size: int,
    *,
    out_rows: DimLike,
) -> TensorValue:
    """Merges the spatial patches of ragged vision inputs.

    This operation merges spatial dimensions of input patches according to
    the grid dimensions specified in ``grid_thw``, replicating each grid
    item's spatial rows across its ``t`` temporal slices.

    The kernel consumes ``sum(h * w)`` rows and emits ``sum(t * h * w)``, so
    the caller passes the output row count as ``out_rows``. The two counts
    coincide only when every ``t`` is 1.

    Args:
        input: The input tensor, ``[sum(h * w), hidden_size]``.
        grid_thw: The int64 grid dimensions, ``[batch_size, 3]``, holding
            ``[t, h, w]`` for each batch item, where:

            - ``t`` is the temporal (frame) dimension.
            - ``h`` is the height dimension.
            - ``w`` is the width dimension.

        hidden_size: The hidden dimension size.
        merge_size: The size of the spatial merge blocks, typically 2.
        out_rows: The row count of the output, ``sum(t * h * w)``. Usually
            the patch-row dimension of the caller's ``pixel_values``.

    Returns:
        The output tensor, ``[out_rows, hidden_size]``, in the dtype of
        ``input``.

    Raises:
        ValueError: If ``input`` is not rank 2 or its last dimension differs
            from ``hidden_size``, or ``grid_thw`` is not a rank-2 int64
            tensor with three columns.
    """
    _check_rank(2, input=input)

    _check_dtype(DType.int64, grid_thw=grid_thw)
    _check_rank(2, grid_thw=grid_thw)
    if grid_thw.shape[1] != 3:
        raise ValueError(
            f"expected grid_thw.shape[1] to be 3, got {grid_thw.shape[1]}"
        )

    if input.shape[1] != hidden_size:
        raise ValueError(
            f"expected input.shape[1] to match hidden_size ({hidden_size}), "
            f"got {input.shape[1]}"
        )

    return ops.custom(
        "vision.spatial_merge",
        device=input.device,
        values=[
            input,
            grid_thw,
            ops.constant(
                hidden_size, dtype=DType.int32, device=DeviceRef.CPU()
            ),
            ops.constant(merge_size, dtype=DType.int32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=[out_rows, hidden_size],
                device=input.device,
            )
        ],
    )[0].tensor


def learnable_2d_interp_pos_emb(
    x: TensorValueLike,
    weight: TensorValueLike,
    grid_thws: TensorValueLike,
    time_weight: TensorValueLike,
    interpolation_mode: str = "bicubic",
) -> TensorValue:
    """Applies learnable 2D interpolated position embedding (Kimi K2.5).

    For each video described by ``grid_thws``, interpolates ``weight``
    from (H, W) to (h, w), optionally adds temporal sincos embedding when
    ``t > 1``, and adds the result element-wise to ``x``.

    Args:
        x: Patch embeddings of shape ``(L, dim)``.
        weight: Learnable 2D grid of shape ``(H, W, dim)``.
        grid_thws: Per-video ``(t, h, w)`` of shape ``(N, 3)``, dtype int64.
        time_weight: 1D sincos temporal embedding of shape
            ``(num_frames, dim)``, dtype float32.
        interpolation_mode: Spatial interpolation, ``"bicubic"`` or
            ``"bilinear"``. Bilinear rounds the positional intermediate to
            the input dtype before adding the patch embeddings.

    Returns:
        Tensor of shape ``(L, dim)`` with position embeddings added.

    Raises:
        ValueError: On invalid input shapes or dtypes, or an unsupported
            ``interpolation_mode``.
    """
    if interpolation_mode not in ("bicubic", "bilinear"):
        raise ValueError(
            "interpolation_mode must be 'bicubic' or 'bilinear', got"
            f" {interpolation_mode!r}"
        )
    x = TensorValue(x)
    weight = TensorValue(weight)
    grid_thws = TensorValue(grid_thws)
    time_weight = TensorValue(time_weight)

    _check_rank(2, x=x)
    _check_rank(3, weight=weight)
    if grid_thws.rank != 2 or grid_thws.shape[1] != 3:
        raise ValueError(
            "expected grid_thws of shape (N, 3), got rank="
            f"{grid_thws.rank} shape[1]={grid_thws.shape[1]}"
        )
    if grid_thws.dtype != DType.int64:
        raise ValueError(
            f"expected grid_thws dtype int64, got {grid_thws.dtype}"
        )
    _check_rank(2, time_weight=time_weight)

    return ops.custom(
        "learnable_2d_interp_pos_emb",
        device=x.device,
        values=[x, weight, grid_thws, time_weight],
        parameters={"bilinear": interpolation_mode == "bilinear"},
        out_types=[
            TensorType(
                dtype=x.dtype,
                shape=x.shape,
                device=x.device,
            )
        ],
    )[0].tensor


def sliced_add(
    x: TensorValue,
    y: TensorValue,
    lora_end_idx: TensorValue,
) -> TensorValue:
    """Adds tensors x and y element-wise for rows < lora_end_idx, otherwise copies x.

    This is used for LoRA where only some sequences have LoRA applied.
    For rows in [0, lora_end_idx): c = x + y
    For rows in [lora_end_idx, batch_seq_len): c = x

    Args:
        x: First input tensor.
        y: Second input tensor.
        lora_end_idx: End index of LoRA token portion (rows to apply add).
    """
    return ops.custom(
        "ragged.sliced.add",
        device=x.device,
        values=[
            x,
            y,
            lora_end_idx,
        ],
        out_types=[
            TensorType(
                dtype=x.dtype,
                shape=x.shape,
                device=x.device,
            )
        ],
    )[0].tensor


def inplace_memcpy(dst: BufferValue, src: TensorValue) -> None:
    """Copies `src` into `dst` in place.

    Wraps the `runtime.inplace_memcpy` custom op. Semantically equivalent to
    ``Buffer.inplace_copy_from``, but usable from within a compiled MAX
    graph so the copy can be scheduled alongside other graph work.

    Both operands must have the same dtype and shape. The op supports
    the four combinations expressible with a single `DeviceContext`:
    GPU-to-GPU on the same device, GPU-to-CPU, CPU-to-GPU, and
    CPU-to-CPU. Cross-GPU memcpy (different GPU ids) is rejected; use
    an explicit cross-device transfer for that case.
    The compute device is inferred from the operands: if either lives
    on a GPU the op is scheduled on that GPU, otherwise on CPU.

    Args:
        dst: Destination buffer mutated in place.
        src: Source tensor whose contents are copied into `dst`.
    """
    _check_same_dtype(dst=dst, src=src)
    if dst.shape != src.shape:
        raise ValueError(
            "Expected dst and src to have the same shape, but got "
            f"dst={dst.shape} and src={src.shape}"
        )
    if dst.device.is_gpu() and src.device.is_gpu() and dst.device != src.device:
        raise ValueError(
            "Cross-GPU memcpy is not supported; dst and src must be on "
            f"the same GPU, but got dst={dst.device} and src={src.device}"
        )

    if dst.device.is_gpu():
        compute_device = dst.device
    elif src.device.is_gpu():
        compute_device = src.device
    else:
        compute_device = dst.device

    ops.inplace_custom(
        "runtime.inplace_memcpy",
        device=compute_device,
        values=[dst, src],
        out_types=[],
        parameters={
            "DstDevice": dst.device.device_type.value,
            "SrcDevice": src.device.device_type.value,
        },
    )


def launch_host_func(payload: BufferValue, device: DeviceRef) -> None:
    """Enqueues a Python callback on the device stream.

    Wraps the ``runtime.launch_host_func`` custom op. The callback runs on a
    driver thread once the stream reaches this point, after all preceding
    work has completed.

    The payload buffer must be a CPU-resident int64[2] containing
    ``(trampoline_ptr, user_data_ptr)`` as returned by
    ``driver.__unsafe_pack_py_host_func``.

    Only supported on CUDA devices.

    Args:
        payload: CPU buffer of shape [2] and dtype int64 holding the
            packed callback pointers.
        device: GPU device on whose stream to enqueue the callback.
    """
    if payload.dtype != DType.int64:
        raise ValueError(f"Expected payload dtype int64, got {payload.dtype}")
    if payload.shape != [2]:
        raise ValueError(f"Expected payload shape [2], got {payload.shape}")
    if not device.is_gpu():
        raise ValueError("launch_host_func is only supported on GPU devices")

    ops.inplace_custom(
        "runtime.launch_host_func",
        device=device,
        values=[payload],
        out_types=[],
    )


def wait_host_value_with_dep(
    payload: TensorValue,
    dep: BufferValue,
    device: DeviceRef,
) -> None:
    """Variant of ``wait_host_value`` with a fake mutable dependency.

    Wraps ``runtime.wait_host_value_with_dep``. Behaves identically to
    :func:`wait_host_value` at runtime, but threads ``dep`` through the
    op as a mutated operand so any downstream op that mutates ``dep``
    must chain after the wait completes.

    Use this in place of :func:`wait_host_value` when the next op is an
    :func:`inplace_memcpy` whose dst is the buffer that needs to
    receive host-produced data. Without a shared operand the two
    ``inplace_custom`` ops carry no data dependency, and the graph
    compiler / cuGraph capture is free to parallelise them -- so the
    in-graph H2D can complete before the host callback signals the
    flag, producing one-iter-stale data at the consumer.

    Args:
        payload: CPU tensor of shape ``[2]`` and dtype ``int64`` holding
            ``[CompletionFlag._unsafe_ptr, expected_value]``, read on the
            host when the op runs or records.
        dep: The buffer the downstream op mutates. Threaded through as
            a fake mutable operand here to register a data dependency;
            not otherwise touched by this op.
        device: GPU device on whose stream to insert the wait node.
    """
    if payload.dtype != DType.int64:
        raise ValueError(f"Expected payload dtype int64, got {payload.dtype}")
    if payload.shape != [2]:
        raise ValueError(f"Expected payload shape [2], got {payload.shape}")
    if not device.is_gpu():
        raise ValueError(
            "wait_host_value_with_dep is only supported on GPU devices"
        )

    ops.inplace_custom(
        "runtime.wait_host_value_with_dep",
        device=device,
        values=[payload, dep],
        out_types=[],
    )


def wait_host_value(payload: BufferValue, device: DeviceRef) -> None:
    """Stalls the device stream until a host-visible flag reaches a value.

    Wraps the ``runtime.wait_host_value`` custom op, which lowers to
    ``cuStreamWaitValue64`` / ``hipStreamWaitValue64`` via
    ``DeviceQueue.wait_for_host_value``. Records into a captured device
    graph as a wait-value (batch-mem-op) node, so it can sit inside a
    captured forward graph to gate a downstream consumer kernel on
    CPU-produced data while the rest of the forward body runs
    concurrently.

    The payload buffer must be a CPU-resident ``int64[2]``:

    - ``payload[0]``: raw address of an ``M::Driver::CompletionFlag``
      (as ``u64``), typically obtained from
      ``max.driver.CompletionFlag._unsafe_ptr``. The C++ object must
      outlive any graph execution that references it.
    - ``payload[1]``: the 64-bit value to wait for (the ``int64``
      element is reinterpreted as a ``u64``).

    The payload shape mirrors ``runtime.launch_host_func``'s
    ``[trampoline_ptr, user_data_ptr]`` pair; both ops carry their
    runtime pointers through a single ``int64[2]`` buffer rather than
    a typed graph operand.

    Typically paired with ``launch_host_func`` (or
    ``Device.__unsafe_enqueue_async_py_host_func``) placed earlier in
    the graph: the host callback dispatches CPU work that eventually
    signals the flag, and this op gates the consumer kernel on that
    signal.

    Only supported on CUDA and HIP devices.

    Args:
        payload: CPU buffer of shape ``[2]`` and dtype ``int64`` holding
            ``[CompletionFlag._unsafe_ptr, expected_value]``.
        device: GPU device on whose stream to insert the wait node.
    """
    if payload.dtype != DType.int64:
        raise ValueError(f"Expected payload dtype int64, got {payload.dtype}")
    if payload.shape != [2]:
        raise ValueError(f"Expected payload shape [2], got {payload.shape}")
    if not device.is_gpu():
        raise ValueError("wait_host_value is only supported on GPU devices")

    ops.inplace_custom(
        "runtime.wait_host_value",
        device=device,
        values=[payload],
        out_types=[],
    )


def sleep(duration_sec: BufferValue, device_ref: DeviceRef) -> None:
    """Sleep for the given duration in seconds.

    This kernel is supported on CPUs and GPUs. However, the timing may be completely
    inaccurate on AMD GPUs due to limitation of current time.sleep(...) impl.

    Args:
        duration_sec: The duration to sleep in seconds.
        device_ref: Device the op is placed on.
    """
    # FIXME(GEX-3080): Convert duration_sec to a 0-d scalar instead of 1-d buffer.
    # We currently use 1-d buffer to prevent sleep op from being DCE'd away.
    if duration_sec.shape.static_dims != [1]:
        raise ValueError(
            "Expected duration_sec to have shape [1] but got"
            f" {duration_sec.shape.static_dims}"
        )
    if duration_sec.dtype != DType.float64:
        raise ValueError(
            "Expected duration_sec to have DType.float64 but got"
            f" {duration_sec.dtype}"
        )
    if duration_sec.device != DeviceRef.CPU():
        raise ValueError(
            f"Expected duration_sec to be on cpu but got {duration_sec.device}"
        )

    ops.inplace_custom(
        "runtime.sleep",
        device=device_ref,
        values=[duration_sec],
        out_types=[],
    )


def tpool_patch_merger(
    input: TensorValueLike,
    grid_thws: TensorValueLike,
    kH: int,
    kW: int,
    max_h: int | TensorValueLike,
    max_w: int | TensorValueLike,
) -> TensorValue:
    """Performs temporal pooling patch merger on ragged video tokens.

    For each video in the batch, averages the input across the temporal (T)
    dimension and rearranges the result according to the spatial merge kernel
    (kH, kW).  Each video's T*H*W input tokens are reduced to H*W output
    tokens.  All videos are concatenated contiguously in the output.

    Args:
        input: Input tensor of shape ``[total_input_tokens, D]`` where
            ``total_input_tokens = sum(T_i * H_i * W_i)`` over all videos.
        grid_thws: Grid dimensions tensor of shape ``[n_videos, 3]`` with
            ``(T, H, W)`` per video.  Must have dtype ``int64``.
        kH: Merge kernel height.
        kW: Merge kernel width.
        max_h: Maximum ``H`` across all videos in the batch (for grid sizing).
            May be a Python int (baked as a graph constant) or a
            ``TensorValue`` computed at runtime (such as via ``ops.max``).
        max_w: Maximum ``W`` across all videos in the batch (for grid sizing).
            May be a Python int or a ``TensorValue``.

    Returns:
        Output tensor of shape ``[sum(H_i * W_i), D]``.

    Raises:
        ValueError: On invalid input shapes or dtypes.
    """
    input = TensorValue(input)
    grid_thws = TensorValue(grid_thws)

    _check_rank(2, input=input)

    _check_dtype(DType.int64, grid_thws=grid_thws)
    _check_rank(2, grid_thws=grid_thws)

    if grid_thws.shape[1] != 3:
        raise ValueError(
            f"expected grid_thws.shape[1] to be 3, got {grid_thws.shape[1]}"
        )

    D = input.shape[-1]

    max_h_val = (
        ops.constant(max_h, dtype=DType.int32, device=DeviceRef.CPU())
        if isinstance(max_h, int)
        else TensorValue(max_h)
    )
    max_w_val = (
        ops.constant(max_w, dtype=DType.int32, device=DeviceRef.CPU())
        if isinstance(max_w, int)
        else TensorValue(max_w)
    )
    # Compute exact merged row count dynamically and feed it to the custom-op
    # shape function as an integer scalar tensor.
    total_output_patches = ops.reshape(
        ops.sum(
            grid_thws[:, 1].cast(DType.int32)
            * grid_thws[:, 2].cast(DType.int32),
            axis=0,
        ),
        [],
    ).to(DeviceRef.CPU())

    return ops.custom(
        "tpool_patch_merger",
        device=input.device,
        values=[
            input,
            grid_thws,
            ops.constant(kH, dtype=DType.int32, device=DeviceRef.CPU()),
            ops.constant(kW, dtype=DType.int32, device=DeviceRef.CPU()),
            max_h_val,
            max_w_val,
            total_output_patches,
        ],
        out_types=[
            TensorType(
                dtype=input.dtype,
                shape=["total_output_patches", D],
                device=input.device,
            )
        ],
    )[0].tensor


def row_mean_of_squares(x: TensorValue) -> TensorValue:
    """Computes the per-row mean of squares over the last axis.

    Computes ``out[..., 0] = mean_n(float32(x[..., n]) ** 2)``. The square and
    accumulation always run in ``float32`` regardless of the input dtype, and
    the result is always ``float32``. The output keeps the leading axes with a
    trailing size-1 reduction axis. The graph compiler fuses the cast, the
    square and the mean into one rowwise kernel.

    Args:
        x: The input tensor. Reduction runs over the last axis. Accepts
            ``bfloat16`` or ``float32`` (any rank >= 1).

    Returns:
        A ``float32`` :class:`~max.graph.TensorValue` whose shape matches
        ``x`` with the last axis replaced by ``1``.

    Raises:
        ValueError: If ``x`` dtype is not ``bfloat16`` or ``float32``.
    """
    if x.dtype not in (DType.bfloat16, DType.float32):
        raise ValueError(
            f"row_mean_of_squares expects bfloat16 or float32 input, got "
            f"{x.dtype}"
        )
    xf = ops.cast(x, DType.float32)
    return ops.mean(xf * xf, axis=-1)


def row_mean_of_squares_qk(q: TensorValue, k: TensorValue) -> TensorValue:
    """Fused per-row mean of squares for two operands ``q`` and ``k``.

    For ``q`` of shape ``[M, Nq]`` and ``k`` of shape ``[M, Nk]`` (sharing the
    leading rows dimension but with possibly different column counts), computes
    a ``[M, 2]`` ``float32`` result where column 0 is ``mean_n(q[m, n] ** 2)``
    and column 1 is ``mean_n(k[m, n] ** 2)``. The square and accumulation always
    run in ``float32`` regardless of input dtype.

    This is a single-kernel fusion of two :func:`row_mean_of_squares` calls plus
    a concat, equivalent to
    ``ops.concat([row_mean_of_squares(q), row_mean_of_squares(k)], axis=-1)``
    but with one launch instead of two plus the concat. It is used for the
    cross-head QK-RMSNorm variance statistics in tensor-parallel attention.

    Args:
        q: The Q projection, ``[M, Nq]``. Reduction runs over the last axis.
        k: The K projection, ``[M, Nk]``. Must share ``q``'s rows dim and dtype.

    Returns:
        A ``float32`` :class:`~max.graph.TensorValue` of shape ``[M, 2]``.

    Raises:
        ValueError: If ``q``/``k`` are not rank 2, have mismatched dtypes or
            rows, or use a dtype other than ``bfloat16`` or ``float32``.
    """
    if q.dtype not in (DType.bfloat16, DType.float32):
        raise ValueError(
            f"row_mean_of_squares_qk expects bfloat16 or float32 input, got "
            f"{q.dtype}"
        )
    if q.dtype != k.dtype:
        raise ValueError(
            f"row_mean_of_squares_qk requires matching dtypes, got {q.dtype} "
            f"(q) and {k.dtype} (k)"
        )
    if q.rank != 2 or k.rank != 2:
        raise ValueError(
            f"row_mean_of_squares_qk requires rank-2 inputs, got ranks "
            f"{q.rank} (q) and {k.rank} (k)"
        )

    return ops.custom(
        "reduction.row_mean_of_squares_qk",
        device=q.device,
        values=[q, k],
        out_types=[
            TensorType(
                dtype=DType.float32,
                shape=[q.shape[0], 2],
                device=q.device,
            )
        ],
    )[0].tensor


def apply_qk_rms_norm(
    q: TensorValue,
    k: TensorValue,
    qk_var: TensorValue,
    gamma_q: TensorValue,
    gamma_k: TensorValue,
    epsilon: float | np.floating[Any],
) -> tuple[TensorValue, TensorValue]:
    """Applies QK-RMSNorm to ``q`` and ``k`` from precomputed variance.

    Given the already cross-rank-reduced per-row statistics ``qk_var`` of shape
    ``[M, 2]`` (column 0 = ``mean_n(q[m, n] ** 2)``, column 1 =
    ``mean_n(k[m, n] ** 2)``, ``float32``) and per-column ``float32`` scales
    ``gamma_q``/``gamma_k``, computes in a single kernel launch::

        q_out[m, c] = cast((cast(q[m, c], f32) * rsqrt(qk_var[m, 0] + eps))
                           * gamma_q[c], q.dtype)
        k_out[m, c] = cast((cast(k[m, c], f32) * rsqrt(qk_var[m, 1] + eps))
                           * gamma_k[c], k.dtype)

    This is a single-kernel fusion of the QK-RMSNorm apply chain
    (``rsqrt`` scale, ``gamma`` multiply, and downcast for both Q and K),
    equivalent to::

        qf = ops.cast(q, DType.float32) * ops.rsqrt(qk_var[:, 0:1] + epsilon)
        kf = ops.cast(k, DType.float32) * ops.rsqrt(qk_var[:, 1:2] + epsilon)
        q_out = ops.cast(qf * gamma_q, q.dtype)
        k_out = ops.cast(kf * gamma_k, k.dtype)

    but with one launch instead of ~7 elementwise/slice kernels. The float
    grouping ``((x * rs) * gamma)`` then cast matches the unfused form above. It
    is used for the cross-head QK-RMSNorm apply in tensor-parallel attention,
    where the variance is all-reduced across ranks between its computation
    (:func:`row_mean_of_squares_qk`) and this apply.

    Args:
        q: The Q projection, ``[M, Nq]``. ``bfloat16`` or ``float32``.
        k: The K projection, ``[M, Nk]``. Must share ``q``'s rows dim and dtype.
        qk_var: The reduced variance statistics, ``[M, 2]`` ``float32``.
        gamma_q: The Q norm scale, ``[Nq]`` ``float32``.
        gamma_k: The K norm scale, ``[Nk]`` ``float32``.
        epsilon: The RMSNorm epsilon added to the variance before ``rsqrt``.

    Returns:
        A tuple ``(q_out, k_out)`` of normalized tensors matching the shapes and
        dtype of ``q`` and ``k`` respectively.

    Raises:
        ValueError: If ``q``/``k`` are not rank 2, have mismatched dtypes or
            rows, use a dtype other than ``bfloat16`` or ``float32``, or if the
            ``qk_var``/``gamma_q``/``gamma_k`` shapes or dtypes do not match.
    """
    if q.dtype not in (DType.bfloat16, DType.float32):
        raise ValueError(
            f"apply_qk_rms_norm expects bfloat16 or float32 input, got {q.dtype}"
        )
    if q.dtype != k.dtype:
        raise ValueError(
            f"apply_qk_rms_norm requires matching q/k dtypes, got {q.dtype} "
            f"(q) and {k.dtype} (k)"
        )
    if q.rank != 2 or k.rank != 2:
        raise ValueError(
            f"apply_qk_rms_norm requires rank-2 q/k, got ranks {q.rank} (q) "
            f"and {k.rank} (k)"
        )
    if qk_var.dtype != DType.float32 or qk_var.rank != 2:
        raise ValueError(
            f"apply_qk_rms_norm requires a rank-2 float32 qk_var, got dtype "
            f"{qk_var.dtype} rank {qk_var.rank}"
        )
    if gamma_q.dtype != DType.float32 or gamma_k.dtype != DType.float32:
        raise ValueError(
            f"apply_qk_rms_norm requires float32 gamma, got {gamma_q.dtype} "
            f"(gamma_q) and {gamma_k.dtype} (gamma_k)"
        )
    if gamma_q.rank != 1 or gamma_k.rank != 1:
        raise ValueError(
            f"apply_qk_rms_norm requires rank-1 gamma, got ranks "
            f"{gamma_q.rank} (gamma_q) and {gamma_k.rank} (gamma_k)"
        )

    q_out, k_out = ops.custom(
        "norm.apply_qk_rms_norm",
        device=q.device,
        values=[
            q,
            k,
            qk_var,
            gamma_q,
            gamma_k,
            ops.constant(epsilon, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(dtype=q.dtype, shape=q.shape, device=q.device),
            TensorType(dtype=k.dtype, shape=k.shape, device=k.device),
        ],
    )
    return q_out.tensor, k_out.tensor


@_rejects_split_head_dims
def indexer_score_ragged(
    q: TensorValue,
    weights: TensorValue,
    input_row_offsets: TensorValue,
    base: TensorValue,
    cutoff: TensorValue,
    collection: PagedCacheValues,
    layer: TensorValue,
    *,
    num_candidates: int,
) -> TensorValue:
    """Scores queries against the entries of a paged compressed leaf.

    DeepSeek-V4's lightning indexer: ``score[t, c] = sum_h relu(q[t, h] .
    k[e]) * weights[t, h]`` over the heads in ``q``. The candidate axis is
    ``cap = num_candidates // 2`` columns of entries closed before the chunk
    (column ``c`` is entry ``c``, live while ``c < base[b]``) followed by
    ``cap`` columns of the chunk's windows (column ``cap + w`` is entry
    ``base[b] + w``, live while that entry is below ``cutoff[t]``). Dead
    columns are 0. Every live entry must already be in the leaf; issue the
    store before this op.

    Args:
        q: ``[total_rows, num_heads, head_dim]`` indexer queries, ragged
            over the batch.
        weights: ``[total_rows, num_heads]`` float32 per-head weights.
        input_row_offsets: ``[batch + 1]`` uint32 row offsets of ``q``.
        base: ``[batch]`` int32 entries each request closed before this
            chunk.
        cutoff: ``[total_rows]`` int32 entries each query may see.
        collection: The compressed leaf (single head, paged by entry
            through ``slots_per_page``).
        layer: uint32 scalar, this layer's index in the leaf.
        num_candidates: Width of the candidate axis, even.

    Returns:
        ``[total_rows, num_candidates]`` float32 scores.
    """
    _check_rank(3, q=q)
    _check_rank(2, weights=weights)
    _check_rank(
        1, input_row_offsets=input_row_offsets, base=base, cutoff=cutoff
    )
    _check_dtype(DType.float32, weights=weights)
    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets, layer=layer)
    _check_dtype(DType.int32, base=base, cutoff=cutoff)
    _check_rank(6, kv_blocks=collection.kv_blocks)
    if num_candidates <= 0 or num_candidates % 2:
        raise ValueError(
            f"num_candidates must be positive and even, got {num_candidates}"
        )
    if collection.kv_blocks.shape[5] != q.shape[2]:
        raise ValueError(
            f"q head_dim {q.shape[2]} does not match the leaf's"
            f" {collection.kv_blocks.shape[5]}"
        )

    return ops.inplace_custom(
        "attention.indexer_score.ragged.paged",
        device=q.device,
        values=[
            q,
            weights,
            input_row_offsets,
            base,
            cutoff,
            collection.kv_blocks,
            collection.page_stride,
            collection.cache_lengths,
            collection.lookup_table,
            collection.max_prompt_length,
            collection.max_cache_length,
            layer,
        ],
        out_types=[
            TensorType(DType.float32, [q.shape[0], num_candidates], q.device)
        ],
        parameters={"num_heads": int(q.shape[1])},
    )[0].tensor


@_rejects_split_head_dims
def compress_windows_ragged(
    kv: TensorValue,
    score: TensorValue,
    ape: TensorValue,
    norm_weight: TensorValue,
    freqs: TensorValue,
    input_row_offsets: TensorValue,
    window_offsets: TensorValue,
    starts: TensorValue,
    state: PagedCacheValues,
    zone: PagedCacheValues,
    layer: TensorValue,
    *,
    epsilon: float,
    rotate: bool,
) -> TensorValue:
    """Runs one DeepSeek-V4 compressed stream over a ragged chunk.

    Stores the chunk's raw ``kv`` and ``score`` rows into the ``state`` leaf
    at their positions and pools every window the chunk touches into one
    compressed entry, stored into the ``zone`` leaf at entry
    ``P // ratio + j`` of its request. Request ``b``'s chunk touches
    ``ceil(len_b / ratio)`` windows of ``ratio`` positions, the first at
    ``P - P % ratio`` for ``P = starts[b]``. A window's entry is a per-channel
    softmax over ``score + ape`` weighting ``kv`` across its positions, and
    its predecessor's when ``ape`` is twice the entry's width (the
    predecessor's low half, then the window's high half). Positions before
    ``P`` are read from the state leaf, later ones from ``kv`` and ``score``.
    The entry is then RMS-normed, its trailing ``2 * freqs.shape[1]`` channels
    rotated at the window's first position, and snapped to the FP8 grid on the
    other channels, or with ``rotate`` Hadamard-rotated and snapped to FP4.

    Args:
        kv: ``[total_rows, proj_dim]`` float32 raw ``wkv`` rows of the chunk.
        score: ``[total_rows, proj_dim]`` float32 raw ``wgate`` rows.
        ape: ``[ratio, proj_dim]`` float32 per-slot gate bias.
        norm_weight: ``[head_dim]`` RMSNorm weight, in the entries' dtype.
        freqs: ``[positions, rope_dim // 2, 2]`` float32 rotary cos/sin.
        input_row_offsets: ``[batch + 1]`` uint32 row offsets of ``kv``.
        window_offsets: ``[batch + 1]`` uint32 window offsets, request ``b``
            owning ``ceil(len_b / ratio)`` entries.
        starts: ``[batch]`` int32 tokens cached before the chunk.
        state: The state leaf, one head of ``proj_dim`` float32 channels
            holding ``wkv`` as K and ``wgate`` as V by position.
        zone: The zone leaf, one head of ``head_dim`` channels paged by
            entry.
        layer: uint32 scalar, this layer's index in both leaves.
        epsilon: RMSNorm epsilon.
        rotate: The indexer's variant.

    Returns:
        ``[rows, head_dim]`` entries in ``norm_weight``'s dtype, where
        ``rows = (total_rows + batch * (ratio - 1)) // ratio`` bounds the
        window count. Rows past ``window_offsets[batch]`` are left
        unwritten, as are their zone slots.
    """
    _check_rank(2, kv=kv, score=score, ape=ape)
    _check_rank(
        1,
        norm_weight=norm_weight,
        input_row_offsets=input_row_offsets,
        window_offsets=window_offsets,
        starts=starts,
    )
    _check_rank(3, freqs=freqs)
    _check_rank(6, kv_blocks=state.kv_blocks, zone_blocks=zone.kv_blocks)
    _check_dtype(DType.float32, kv=kv, score=score, ape=ape, freqs=freqs)
    _check_dtype(
        DType.uint32,
        input_row_offsets=input_row_offsets,
        window_offsets=window_offsets,
        layer=layer,
    )
    _check_dtype(DType.int32, starts=starts)
    ratio = int(ape.shape[0])
    head_dim = int(norm_weight.shape[0])
    if ape.shape[1] not in (head_dim, 2 * head_dim):
        raise ValueError(
            f"ape width {ape.shape[1]} is neither the entry width {head_dim}"
            " nor twice it"
        )
    if kv.shape[1] != ape.shape[1] or score.shape[1] != ape.shape[1]:
        raise ValueError(
            f"kv and score must be {ape.shape[1]} wide, got {kv.shape[1]}"
            f" and {score.shape[1]}"
        )

    batch = window_offsets.shape[0] - 1
    rows = (kv.shape[0] + batch * (ratio - 1)) // ratio
    # One thread set per window: splitting a window's positions over several
    # sets merges their softmax sums in another order and changes the entries.
    groups = 1
    return ops.inplace_custom(
        "attention.compress_windows.ragged.paged",
        device=kv.device,
        values=[
            kv,
            score,
            ape,
            norm_weight,
            freqs,
            input_row_offsets,
            window_offsets,
            starts,
            state.kv_blocks,
            state.page_stride,
            state.cache_lengths,
            state.lookup_table,
            state.max_prompt_length,
            state.max_cache_length,
            zone.kv_blocks,
            zone.page_stride,
            zone.cache_lengths,
            zone.lookup_table,
            zone.max_prompt_length,
            zone.max_cache_length,
            layer,
            ops.constant(epsilon, DType.float32, DeviceRef.CPU()),
        ],
        out_types=[TensorType(norm_weight.dtype, [rows, head_dim], kv.device)],
        parameters={"rotate": rotate, "groups": groups},
    )[0].tensor


@_rejects_split_head_dims
def _dsv4_qkv_prep_ragged(
    q: TensorValue,
    kv: TensorValue,
    kv_gamma: TensorValue,
    freqs: TensorValue,
    input_row_offsets: TensorValue,
    swa: PagedCacheValues,
    layer: TensorValue,
    *,
    kv_col: int,
    epsilon: float,
) -> TensorValue:
    """DeepSeek-V4 query and KV-latent preparation in one launch.

    For each query row and head: ``x * rsqrt(mean(x ** 2) + eps)`` over
    ``head_dim`` with no gain, then interleaved RoPE on the trailing
    ``rope_dim`` columns. For each KV row: ``RMSNorm(kv_gamma)``, the same
    RoPE, an FP8 e4m3 quantize/dequantize round trip over 64-column groups of
    the non-RoPE columns with power-of-two scales, and a store into ``swa``
    at the row's absolute position. Every intermediate rounds to ``q``'s
    dtype where the graph composition would.

    Args:
        q: ``[total_rows, num_heads, head_dim]`` raw ``wq_b`` output.
        kv: ``[total_rows, width]`` with the raw ``wkv`` output at columns
            ``kv_col .. kv_col + head_dim``; ``q``'s dtype.
        kv_gamma: ``[head_dim]`` float32 ``kv_norm`` weight.
        freqs: ``[max_seq_len, rope_dim]`` float32 cos/sin interleaved per
            position.
        input_row_offsets: ``[batch + 1]`` uint32 row offsets.
        swa: The sliding-window leaf (one latent head of ``head_dim``).
        layer: uint32 scalar, this layer's index in the leaf.
        kv_col: First ``wkv`` column within ``kv``.
        epsilon: Epsilon of both normalizations.

    Returns:
        ``[total_rows, num_heads, head_dim]`` queries in ``q``'s dtype.
    """
    _check_rank(3, q=q)
    _check_rank(2, kv=kv, freqs=freqs)
    _check_rank(1, kv_gamma=kv_gamma, input_row_offsets=input_row_offsets)
    _check_rank(6, swa_kv_blocks=swa.kv_blocks)
    _check_dtype(q.dtype, kv=kv)
    _check_dtype(DType.float32, kv_gamma=kv_gamma, freqs=freqs)
    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets, layer=layer)
    head_dim = int(q.shape[2])
    if int(kv_gamma.shape[0]) != head_dim:
        raise ValueError(
            f"kv_gamma has {kv_gamma.shape[0]} columns, expected {head_dim}"
        )
    if kv_col < 0 or int(kv.shape[1]) < kv_col + head_dim:
        raise ValueError(
            f"kv of width {kv.shape[1]} has no {head_dim} columns at {kv_col}"
        )
    return ops.inplace_custom(
        "attention.dsv4.qkv_prep.ragged.paged",
        device=q.device,
        values=[
            q,
            kv,
            kv_gamma,
            freqs,
            input_row_offsets,
            swa.kv_blocks,
            swa.page_stride,
            swa.cache_lengths,
            swa.lookup_table,
            swa.max_prompt_length,
            swa.max_cache_length,
            layer,
            ops.constant(kv_col, DType.uint32, DeviceRef.CPU()),
            ops.constant(epsilon, DType.float32, DeviceRef.CPU()),
        ],
        out_types=[TensorType(q.dtype, q.shape, q.device)],
        parameters={"rope_dim": int(freqs.shape[1])},
    )[0].tensor


@_rejects_split_head_dims
def latent_sparse_attention_ragged(
    q: TensorValue,
    input_row_offsets: TensorValue,
    comp_indices: TensorValue,
    attn_sink: TensorValue,
    swa_collection: PagedCacheValues,
    comp_collection: PagedCacheValues,
    layer_swa: TensorValue,
    layer_comp: TensorValue,
    *,
    scale: float,
    window: int,
    split_k: bool = True,
    portable_p_bf16: bool = False,
) -> TensorValue:
    """Sparse attention over a shared K=V latent held in two paged leaves.

    DeepSeek-V4 compressed sparse attention: every head attends to the same
    latent row per key. A query at absolute position ``pos`` (its sequence's
    ``cache_lengths`` plus its offset in the step) sees the window positions
    ``max(0, pos - window + 1) .. pos`` from ``swa_collection`` and the
    compressed entries listed for it in ``comp_indices`` from
    ``comp_collection``. Both leaves must already hold the current step's
    rows; issue the store ops before this one, as for every paged attention.

    ``attn_sink`` enters the denominator only: the max is over the gathered
    scores and ``den += exp(sink - max)``.

    Args:
        q: ``[total_rows, num_heads, head_dim]`` queries, ragged over the
            batch.
        input_row_offsets: ``[batch + 1]`` uint32 row offsets of ``q``.
        comp_indices: ``[total_rows, num_comp]`` int32 entry indices into
            the compressed leaf; ``-1`` marks an unused slot.
        attn_sink: ``[num_heads]`` float32 per-head sink logits.
        swa_collection: The sliding-window leaf (single latent head, paged
            by token position).
        comp_collection: The compressed leaf (single latent head, paged by
            entry through ``slots_per_page``).
        layer_swa: uint32 scalar, this layer's index in the window leaf.
        layer_comp: uint32 scalar, this layer's index in the compressed leaf.
        scale: Softmax scale applied to the scores.
        window: Sliding window length in tokens.
        split_k: Whether the SM100 decode route may split a row's keys
            across CTAs. Its split partial outputs are rounded to ``q``'s
            dtype before they are combined; ``False`` runs one CTA per row
            and rounds the output once.
        portable_p_bf16: Diagnostic. Runs the portable kernel even where the
            SM100 route applies, rounding each attention weight to bfloat16
            before it multiplies its value row.

    Returns:
        ``[total_rows, num_heads, head_dim]`` in ``q``'s dtype.
    """
    _check_rank(3, q=q)
    _check_rank(1, input_row_offsets=input_row_offsets, attn_sink=attn_sink)
    _check_rank(2, comp_indices=comp_indices)
    _check_dtype(DType.uint32, input_row_offsets=input_row_offsets)
    _check_dtype(DType.int32, comp_indices=comp_indices)
    _check_dtype(DType.float32, attn_sink=attn_sink)
    _check_dtype(DType.uint32, layer_swa=layer_swa, layer_comp=layer_comp)
    _check_rank(6, swa_kv_blocks=swa_collection.kv_blocks)
    _check_rank(6, comp_kv_blocks=comp_collection.kv_blocks)
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")

    return ops.inplace_custom(
        "attention.latent_sparse.ragged.paged",
        device=q.device,
        values=[
            q,
            input_row_offsets,
            comp_indices,
            attn_sink,
            swa_collection.kv_blocks,
            swa_collection.page_stride,
            swa_collection.cache_lengths,
            swa_collection.lookup_table,
            swa_collection.max_prompt_length,
            swa_collection.max_cache_length,
            comp_collection.kv_blocks,
            comp_collection.page_stride,
            comp_collection.cache_lengths,
            comp_collection.lookup_table,
            comp_collection.max_prompt_length,
            comp_collection.max_cache_length,
            layer_swa,
            layer_comp,
            ops.constant(scale, DType.float32, DeviceRef.CPU()),
        ],
        out_types=[TensorType(q.dtype, q.shape, q.device)],
        parameters={
            "window": window,
            "split_k": split_k,
            "portable_p_bf16": portable_p_bf16,
        },
    )[0].tensor


def hyper_connection_gates(
    hc_proj: TensorValue,
    pre_post_comb_b: TensorValue,
    pre_post_comb_scale: TensorValue,
    hc_mult: int,
    hc_eps: float,
    hc_sinkhorn_iters: int,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    r"""Computes the Manifold-Constrained Hyper-Connections (mHC) gates.

    Fuses everything an mHC site does between its stream projection and its
    stream collapse into one kernel: the ``pre`` and ``post`` sigmoids, the
    softmax that seeds the ``comb`` mixer, and the ``hc_sinkhorn_iters``
    Sinkhorn-Knopp steps that project ``comb`` onto the doubly-stochastic
    manifold. Reference: Xie et al. 2026, section 2.2 equation 8.

    ``hc_proj`` is the projection of the normalized residual streams, split
    along its last axis into a ``pre`` band, a ``post`` band, and a flattened
    ``hc_mult x hc_mult`` ``comb`` band. ``pre_post_comb_b`` is the matching
    concatenated bias and ``pre_post_comb_scale`` holds one scale per band.
    Every tensor input and every output is ``float32``.

    Rows are independent, so a ragged batch needs no row offsets: fold the
    batch and sequence axes into ``hc_proj``'s leading axis.

    Args:
        hc_proj: The projected residual streams. Shape:
            ``[total_seq_len, 2 * hc_mult + hc_mult ** 2]``.
        pre_post_comb_b: The per-output bias, concatenated in ``pre``,
            ``post``, ``comb`` order. Shape: ``[2 * hc_mult + hc_mult ** 2]``.
        pre_post_comb_scale: The per-band scale, in ``pre``, ``post``,
            ``comb`` order. Shape: ``[3]``.
        hc_mult: The number of parallel residual streams. Must be a power of
            two whose square fits in one warp.
        hc_eps: The epsilon guarding the Sinkhorn divisions.
        hc_sinkhorn_iters: The number of Sinkhorn-Knopp iterations, at
            least 1.

    Returns:
        A tuple of three tensors:

        - ``pre``: stream-collapse weights. Shape: ``[total_seq_len,
          hc_mult]``.
        - ``post``: sublayer-output placement weights in ``[0, 2]``. Shape:
          ``[total_seq_len, hc_mult]``.
        - ``comb``: the row-major stream mixer. Shape: ``[total_seq_len,
          hc_mult ** 2]``.

    Raises:
        ValueError: If a dtype, rank, or width does not match ``hc_mult``, or
            if ``hc_mult`` / ``hc_sinkhorn_iters`` are out of range.
    """
    _check_dtype(
        DType.float32,
        hc_proj=hc_proj,
        pre_post_comb_b=pre_post_comb_b,
        pre_post_comb_scale=pre_post_comb_scale,
    )
    _check_rank(2, hc_proj=hc_proj)
    _check_rank(
        1,
        pre_post_comb_b=pre_post_comb_b,
        pre_post_comb_scale=pre_post_comb_scale,
    )

    if hc_mult < 1 or hc_mult & (hc_mult - 1):
        raise ValueError(
            f"expected hc_mult to be a power of two, got {hc_mult}"
        )
    if hc_sinkhorn_iters < 1:
        raise ValueError(
            f"expected hc_sinkhorn_iters >= 1, got {hc_sinkhorn_iters}"
        )

    mix_width = 2 * hc_mult + hc_mult**2
    if hc_proj.shape[1] != mix_width:
        raise ValueError(
            f"expected hc_proj of width {mix_width} for hc_mult {hc_mult}, got"
            f" {hc_proj.shape[1]}"
        )
    if pre_post_comb_b.shape[0] != mix_width:
        raise ValueError(
            f"expected pre_post_comb_b of size {mix_width} for hc_mult"
            f" {hc_mult}, got {pre_post_comb_b.shape[0]}"
        )
    if pre_post_comb_scale.shape[0] != 3:
        raise ValueError(
            "expected pre_post_comb_scale of size 3, got"
            f" {pre_post_comb_scale.shape[0]}"
        )

    rows = hc_proj.shape[0]
    results = ops.custom(
        "hyper_connection.gates",
        device=hc_proj.device,
        values=[
            hc_proj,
            pre_post_comb_b,
            pre_post_comb_scale,
            ops.constant(hc_eps, DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=DType.float32,
                shape=[rows, hc_mult],
                device=hc_proj.device,
            ),  # pre
            TensorType(
                dtype=DType.float32,
                shape=[rows, hc_mult],
                device=hc_proj.device,
            ),  # post
            TensorType(
                dtype=DType.float32,
                shape=[rows, hc_mult**2],
                device=hc_proj.device,
            ),  # comb
        ],
        parameters={
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": hc_sinkhorn_iters,
        },
    )
    return (results[0].tensor, results[1].tensor, results[2].tensor)


# NOTE: keep these in sync with the comptime asserts of `mhc_pre` in
# max/kernels/src/nn/mhc.mojo: a shape admitted here but not there fails at
# graph compile.
_MHC_PRE_HC_MULT = 4
_MHC_PRE_HIDDEN_STEP = 1024
_MHC_PRE_MAX_HIDDEN = 8192


def _mhc_pre_supports_hidden_size(hidden_size: int) -> bool:
    return (
        hidden_size % _MHC_PRE_HIDDEN_STEP == 0
        and _MHC_PRE_HIDDEN_STEP <= hidden_size <= _MHC_PRE_MAX_HIDDEN
    )


def mhc_pre_supports(
    hc_mult: int,
    hidden_size: int,
    dtype: DType,
    fn_dtype: DType,
    device: Device | DeviceRef,
) -> bool:
    """Returns whether :func:`mhc_pre` runs on this device and shape.

    The kernel projects on CDNA4 bf16 MFMA, so it runs on gfx950 only, and
    is specialized to four bf16 streams whose width is one to eight
    1024-wide blocks.

    Args:
        hc_mult: The number of residual streams.
        hidden_size: The width of one stream.
        dtype: The streams' dtype.
        fn_dtype: The dtype of the stream projection ``hc_fn``.
        device: The device the op would run on.

    Returns:
        True if :func:`mhc_pre` accepts the shape on ``device``.
    """
    if not (
        hc_mult == _MHC_PRE_HC_MULT
        and dtype == DType.bfloat16
        and fn_dtype in (DType.float32, DType.bfloat16)
        and _mhc_pre_supports_hidden_size(hidden_size)
    ):
        return False
    if isinstance(device, DeviceRef):
        # A graph can be built on a host without the GPU it targets.
        if not device.is_gpu() or device.id >= accelerator_count():
            return False
        device = device.to_device()
    return device.api == "hip" and device.architecture_name.startswith("gfx950")


def mhc_pre(
    streams: TensorValue,
    hc_fn: TensorValue,
    base: TensorValue,
    scale: TensorValue,
    *,
    hc_sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    gamma: TensorValue | None = None,
    norm_eps: float | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue]:
    r"""Runs a whole mHC pre site in one op: gates plus stream collapse.

    Fuses what an mHC site does before its sublayer. Per token, with ``x`` the
    streams flattened to ``hc_mult * hidden_size`` values, it computes ``mix =
    (x @ hc_fn.T) * rsqrt(mean(x * x) + rms_eps)``, the ``pre``, ``post`` and
    ``comb`` gates of :func:`hyper_connection_gates` from ``mix``, and
    ``collapsed = sum_j pre[j] * streams[j]`` rounded to the streams' dtype.
    With ``gamma`` the collapsed row is then RMS-normalized and scaled by
    ``gamma``, as the sublayer's input norm would.

    The projection runs on bf16 MFMA with float32 accumulation; a float32
    ``hc_fn`` is split into three bf16 terms whose products are exact. The
    kernel runs on AMD gfx950 GPUs only, with four streams (``hc_mult`` of
    4) and a ``hidden_size`` that is a multiple of 1024 from 1024 to 8192.

    Args:
        streams: The residual streams, bfloat16. Shape: ``[total_seq_len,
            hc_mult, hidden_size]``.
        hc_fn: The stream projection, float32 or bfloat16. Shape: ``[2 *
            hc_mult + hc_mult ** 2, hc_mult * hidden_size]``.
        base: Per-output bias in ``pre``, ``post``, ``comb`` order, float32.
            Shape: ``[2 * hc_mult + hc_mult ** 2]``.
        scale: Per-output scale in ``pre``, ``post``, ``comb`` order,
            float32. Shape: ``[3]``.
        hc_sinkhorn_iters: The number of Sinkhorn-Knopp iterations, at
            least 1.
        rms_eps: The epsilon of the unweighted RMS scale on the projection.
        hc_eps: The epsilon guarding the gates and the Sinkhorn divisions.
        gamma: The weight of an RMSNorm on the collapsed row, in the streams'
            dtype, or ``None`` to skip the norm. Shape: ``[hidden_size]``.
        norm_eps: The epsilon of that RMSNorm; required with ``gamma``.

    Returns:
        A tuple of four tensors:

        - ``post``: sublayer-output placement weights, float32. Shape:
          ``[total_seq_len, hc_mult]``.
        - ``comb``: the stream mixer, float32. Shape: ``[total_seq_len,
          hc_mult, hc_mult]``.
        - ``collapsed``: the sublayer input, normalized with ``gamma`` if
          given, in the streams' dtype. Shape: ``[total_seq_len, hidden_size]``.
        - ``pre``: stream-collapse weights, float32. Shape:
          ``[total_seq_len, hc_mult]``.

    Raises:
        ValueError: If a dtype, rank, shape or device does not match. This
            includes when ``streams`` is not on a GPU, ``hc_mult`` or
            ``hidden_size`` is not static or outside what the kernel
            supports, ``hc_sinkhorn_iters`` is less than 1, or ``gamma`` and
            ``norm_eps`` are not given together.
    """
    _check_rank(3, streams=streams)
    _check_rank(2, hc_fn=hc_fn)
    _check_rank(1, base=base, scale=scale)
    _check_dtype(DType.bfloat16, streams=streams)
    _check_dtype(DType.float32, base=base, scale=scale)
    if hc_fn.dtype not in (DType.float32, DType.bfloat16):
        raise ValueError(
            f"expected hc_fn of float32 or bfloat16, got {hc_fn.dtype}"
        )
    _check_same_device(streams=streams, hc_fn=hc_fn, base=base, scale=scale)
    if not streams.device.is_gpu():
        raise ValueError(f"mhc_pre runs on GPU only, got {streams.device}")
    if (gamma is None) != (norm_eps is None):
        raise ValueError("expected gamma and norm_eps together")
    if hc_sinkhorn_iters < 1:
        raise ValueError(
            f"expected hc_sinkhorn_iters >= 1, got {hc_sinkhorn_iters}"
        )

    hc_dim, hidden_dim = streams.shape[1], streams.shape[2]
    if not isinstance(hc_dim, StaticDim) or not isinstance(
        hidden_dim, StaticDim
    ):
        raise ValueError(
            "expected static hc_mult and hidden_size in streams, got"
            f" {streams.shape}"
        )
    hc_mult, hidden_size = int(hc_dim), int(hidden_dim)
    if hc_mult != _MHC_PRE_HC_MULT:
        raise ValueError(f"expected hc_mult {_MHC_PRE_HC_MULT}, got {hc_mult}")
    if not _mhc_pre_supports_hidden_size(hidden_size):
        raise ValueError(
            f"expected hidden_size a multiple of {_MHC_PRE_HIDDEN_STEP} in"
            f" [{_MHC_PRE_HIDDEN_STEP}, {_MHC_PRE_MAX_HIDDEN}], got"
            f" {hidden_size}"
        )
    mix_width = 2 * hc_mult + hc_mult**2
    if (
        hc_fn.shape[0] != mix_width
        or hc_fn.shape[1] != hc_mult * hidden_size
        or base.shape[0] != mix_width
        or scale.shape[0] != 3
    ):
        raise ValueError(
            f"expected hc_fn [{mix_width}, {hc_mult * hidden_size}], base"
            f" [{mix_width}] and scale [3] for streams {streams.shape}, got"
            f" {hc_fn.shape}, {base.shape} and {scale.shape}"
        )

    device = streams.device
    if gamma is None:
        # The kernel reads no gamma without the norm; this fills the slot.
        gamma = ops.constant([0.0], streams.dtype, device=device)
    else:
        _check_rank(1, gamma=gamma)
        _check_same_dtype(streams=streams, gamma=gamma)
        _check_same_device(streams=streams, gamma=gamma)
        if gamma.shape[0] != hidden_size:
            raise ValueError(
                f"expected gamma [{hidden_size}], got {gamma.shape}"
            )

    rows = streams.shape[0]
    results = ops.custom(
        "hyper_connection.mhc.pre",
        device=device,
        values=[
            streams,
            hc_fn,
            base,
            scale,
            gamma,
            ops.constant(rms_eps, DType.float32, device=DeviceRef.CPU()),
            ops.constant(hc_eps, DType.float32, device=DeviceRef.CPU()),
            ops.constant(
                0.0 if norm_eps is None else norm_eps,
                DType.float32,
                device=DeviceRef.CPU(),
            ),
        ],
        out_types=[
            TensorType(DType.float32, [rows, hc_mult], device=device),
            TensorType(DType.float32, [rows, hc_mult, hc_mult], device=device),
            TensorType(streams.dtype, [rows, hidden_size], device=device),
            TensorType(DType.float32, [rows, hc_mult], device=device),
        ],
        parameters={
            "hc_mult": hc_mult,
            "hidden_size": hidden_size,
            "hc_sinkhorn_iters": hc_sinkhorn_iters,
            "has_norm": norm_eps is not None,
        },
    )
    return (
        results[0].tensor,
        results[1].tensor,
        results[2].tensor,
        results[3].tensor,
    )


# NOTE: keep these in sync with the comptime asserts of `ihc_mix_gemv` and
# `ihc_collapse_rms_norm` in max/kernels/src/nn/ihc.mojo: a shape admitted here
# but not there fails at graph compile.
_IHC_WARP_COLS = 128
_IHC_MAX_WARPS = 8
_IHC_MAX_MIX = 8


def _ihc_splits(k: int) -> int | None:
    """Returns the projection's column splits, or None for a ragged ``k``."""
    cols = min(_IHC_MAX_WARPS, k // _IHC_WARP_COLS) * _IHC_WARP_COLS
    if cols == 0 or k % cols:
        return None
    return k // cols


def _ihc_supports_shape(hc_mult: int, hidden_size: int, num_mix: int) -> bool:
    # The collapse holds the `pre` gates in a SIMD vector of `hc_mult` lanes.
    return (
        hc_mult & (hc_mult - 1) == 0
        and num_mix in (hc_mult, 2 * hc_mult)
        and num_mix % 2 == 0
        and num_mix <= _IHC_MAX_MIX
        and hidden_size % 8 == 0
        and _ihc_splits(hc_mult * hidden_size) is not None
    )


def ihc_pre_supports(
    hc_mult: int,
    hidden_size: int,
    num_mix: int,
    dtype: DType,
    device: Device | DeviceRef,
) -> bool:
    """Returns whether :func:`ihc_pre` runs on this device and shape.

    The projection runs on NVIDIA bfloat16 MMA with 32-lane warps, so the op
    runs on CUDA devices only, on bfloat16 streams.

    Args:
        hc_mult: The number of residual streams.
        hidden_size: The width of one stream.
        num_mix: The number of gate rows, ``hc_mult`` or ``2 * hc_mult``.
        dtype: The streams' dtype.
        device: The device the op would run on.

    Returns:
        True if :func:`ihc_pre` accepts the shape on ``device``.
    """
    if dtype != DType.bfloat16 or not _ihc_supports_shape(
        hc_mult, hidden_size, num_mix
    ):
        return False
    if isinstance(device, DeviceRef):
        # A graph can be built on a host without the GPU it targets.
        if not device.is_gpu() or device.id >= accelerator_count():
            return False
        device = device.to_device()
    return device.api == "cuda"


def ihc_pre(
    streams: TensorValue,
    fn: TensorValue,
    base: TensorValue,
    scale: TensorValue,
    gamma: TensorValue,
    *,
    hc_magnitude: float,
    hc_eps: float,
    rms_eps: float,
    norm_eps: float,
) -> tuple[TensorValue, TensorValue]:
    r"""Runs an iHC pre site in one call: gates, collapse and RMSNorm.

    An identity hyper-connection (iHC) site is an mHC site without the
    ``comb`` mixer. Per token, with
    ``x`` the streams flattened to ``hc_mult * hidden_size`` values, it
    computes ``mix = (x @ fn.T) * rsqrt(mean(x * x) + rms_eps)``, ``pre =
    sigmoid(mix[:hc_mult] * scale[0] + base[:hc_mult]) + hc_eps`` and, when
    ``fn`` has ``2 * hc_mult`` rows, ``post = hc_magnitude *
    sigmoid(mix[hc_mult:] * scale[1] + base[hc_mult:]) + hc_eps``. Then it
    computes ``collapsed = sum_j pre[j] * streams[j]`` rounded to bfloat16,
    and RMS-normalizes it with ``gamma`` as an RMSNorm would.

    Two kernels each read the streams once in bfloat16. The projection runs
    on tensor cores with float32 accumulation, with ``fn`` split into two
    bfloat16 terms. The kernels run on NVIDIA GPUs only.

    Args:
        streams: The residual streams, bfloat16. Shape: ``[total_seq_len,
            hc_mult, hidden_size]``.
        fn: The stream projection, float32. Shape: ``[num_mix, hc_mult *
            hidden_size]``, ``num_mix`` is ``hc_mult`` or ``2 * hc_mult``.
        base: Per-gate bias, float32. Shape: ``[num_mix]``.
        scale: Per-band scale, float32. Shape: ``[num_mix // hc_mult]``.
        gamma: The RMSNorm weight, bfloat16. Shape: ``[hidden_size]``.
        hc_magnitude: The upper bound of ``post``.
        hc_eps: The constant added to every gate.
        rms_eps: The epsilon of the unweighted RMS scale on the projection.
        norm_eps: The epsilon of the RMSNorm.

    Returns:
        A tuple of two tensors:

        - ``normed``: the normalized collapse, bfloat16. Shape:
          ``[total_seq_len, hidden_size]``.
        - ``gates``: ``pre``, then ``post`` if ``fn`` has ``2 * hc_mult``
          rows, float32. Shape: ``[total_seq_len, num_mix]``.

    Raises:
        ValueError: If a dtype, rank, shape or device does not match. This
            includes when ``streams`` is not on a GPU, or ``hc_mult`` or
            ``hidden_size`` is not static or outside what the kernels
            support: ``hc_mult`` must be a power of two, ``num_mix`` even and
            at most 8, and ``hidden_size`` a multiple of 8 whose
            ``hc_mult * hidden_size`` flattened columns split evenly into
            128-column warp tiles.
    """
    _check_rank(3, streams=streams)
    _check_rank(2, fn=fn)
    _check_rank(1, base=base, scale=scale, gamma=gamma)
    _check_dtype(DType.bfloat16, streams=streams, gamma=gamma)
    _check_dtype(DType.float32, fn=fn, base=base, scale=scale)
    _check_same_device(
        streams=streams, fn=fn, base=base, scale=scale, gamma=gamma
    )
    if not streams.device.is_gpu():
        raise ValueError(f"ihc_pre runs on GPU only, got {streams.device}")

    rows, hc_dim, hidden_dim = streams.shape
    if not isinstance(hc_dim, StaticDim) or not isinstance(
        hidden_dim, StaticDim
    ):
        raise ValueError(
            "expected static hc_mult and hidden_size in streams, got"
            f" {streams.shape}"
        )
    hc_mult, hidden_size = int(hc_dim), int(hidden_dim)
    num_mix = int(fn.shape[0])
    k = hc_mult * hidden_size
    if not _ihc_supports_shape(hc_mult, hidden_size, num_mix):
        raise ValueError(
            f"expected a power-of-two hc_mult, {hc_mult} or {2 * hc_mult}"
            f" gate rows (even, at most"
            f" {_IHC_MAX_MIX}) and hidden_size a multiple of 8 whose"
            f" {k} flattened columns split into {_IHC_WARP_COLS}-column"
            f" warps, got fn {fn.shape} for streams {streams.shape}"
        )
    if (
        fn.shape[1] != k
        or base.shape[0] != num_mix
        or scale.shape[0] != num_mix // hc_mult
        or gamma.shape[0] != hidden_size
    ):
        raise ValueError(
            f"expected fn [{num_mix}, {k}], base [{num_mix}], scale"
            f" [{num_mix // hc_mult}] and gamma [{hidden_size}] for streams"
            f" {streams.shape}, got {fn.shape}, {base.shape}, {scale.shape}"
            f" and {gamma.shape}"
        )

    splits = _ihc_splits(k)
    assert splits is not None
    device = streams.device
    partials = ops.custom(
        "hyper_connection.ihc.mix_gemv",
        device=device,
        values=[ops.reshape(streams, [rows, k]), fn],
        out_types=[
            TensorType(DType.float32, [splits, rows, num_mix + 1], device)
        ],
        parameters={"k": k, "num_mix": num_mix},
    )[0].tensor
    normed, gates = ops.custom(
        "hyper_connection.ihc.collapse_rms_norm",
        device=device,
        values=[
            streams,
            partials,
            base,
            scale,
            gamma,
            *(
                ops.constant(v, DType.float32, device=DeviceRef.CPU())
                for v in (hc_magnitude, hc_eps, rms_eps, norm_eps)
            ),
        ],
        out_types=[
            TensorType(streams.dtype, [rows, hidden_size], device),
            TensorType(DType.float32, [rows, num_mix], device),
        ],
        parameters={
            "hc_mult": hc_mult,
            "num_mix": num_mix,
            "num_splits": splits,
            "hidden": hidden_size,
        },
    )
    return normed.tensor, gates.tensor


_IHC_FUSED_COLS = 256
_IHC_FUSED_MAX_CLUSTER = 16


def ihc_pre_fused_supports(
    hc_mult: int,
    hidden_size: int,
    num_mix: int,
    dtype: DType,
    device: Device | DeviceRef,
) -> bool:
    """Returns whether the fused iHC pre ops run on this device and shape.

    :func:`ihc_pre_fused` and :func:`ihc_pre_write_back` use thread block
    clusters, distributed shared memory and programmatic dependent launch on a
    bfloat16 MMA, so they run on NVIDIA Blackwell (SM100) devices only, on four
    bfloat16 streams whose width is a multiple of 256 and at most 4,096.

    Args:
        hc_mult: The number of residual streams.
        hidden_size: The width of one stream.
        num_mix: The number of gate rows, ``hc_mult`` or ``2 * hc_mult``.
        dtype: The streams' dtype.
        device: The device the op would run on.

    Returns:
        True if the ops accept the shape on ``device``.
    """
    if not (
        hc_mult == 4
        and dtype == DType.bfloat16
        and num_mix in (hc_mult, 2 * hc_mult)
        and hidden_size % _IHC_FUSED_COLS == 0
        and hidden_size // _IHC_FUSED_COLS <= _IHC_FUSED_MAX_CLUSTER
    ):
        return False
    if isinstance(device, DeviceRef):
        # A graph can be built on a host without the GPU it targets.
        if not device.is_gpu() or device.id >= accelerator_count():
            return False
        device = device.to_device()
    return device.api == "cuda" and device.architecture_name.startswith("sm_10")


def _ihc_fused_check(
    *,
    streams: TensorValue,
    fn: TensorValue,
    base: TensorValue,
    scale: TensorValue,
    gamma: TensorValue,
) -> tuple[Dim, int, int]:
    """Validates the fused ops' operands and returns the sizes.

    Returns:
        ``(rows, hidden_size, num_mix)``.
    """
    _check_rank(3, streams=streams)
    _check_rank(2, fn=fn)
    _check_rank(1, base=base, scale=scale, gamma=gamma)
    _check_dtype(DType.bfloat16, streams=streams, gamma=gamma)
    _check_dtype(DType.float32, fn=fn, base=base, scale=scale)
    _check_same_device(
        streams=streams, fn=fn, base=base, scale=scale, gamma=gamma
    )
    if not streams.device.is_gpu():
        raise ValueError(
            f"ihc_pre_fused runs on GPU only, got {streams.device}"
        )
    rows, hc_dim, hidden_dim = streams.shape
    if not isinstance(hc_dim, StaticDim) or not isinstance(
        hidden_dim, StaticDim
    ):
        raise ValueError(
            "expected static hc_mult and hidden_size in streams, got"
            f" {streams.shape}"
        )
    hc_mult, hidden_size = int(hc_dim), int(hidden_dim)
    num_mix = int(fn.shape[0])
    if (
        hc_mult != 4
        or num_mix not in (hc_mult, 2 * hc_mult)
        or hidden_size % _IHC_FUSED_COLS != 0
        or hidden_size // _IHC_FUSED_COLS > _IHC_FUSED_MAX_CLUSTER
    ):
        raise ValueError(
            f"expected four streams, {hc_mult} or {2 * hc_mult} gate rows and"
            f" a hidden_size that is a multiple of {_IHC_FUSED_COLS} and at"
            f" most {_IHC_FUSED_COLS * _IHC_FUSED_MAX_CLUSTER}, got fn"
            f" {fn.shape} for streams {streams.shape}"
        )
    if (
        fn.shape[1] != hc_mult * hidden_size
        or base.shape[0] != num_mix
        or scale.shape[0] != num_mix // hc_mult
        or gamma.shape[0] != hidden_size
    ):
        raise ValueError(
            f"expected fn [{num_mix}, {hc_mult * hidden_size}], base"
            f" [{num_mix}], scale [{num_mix // hc_mult}] and gamma"
            f" [{hidden_size}] for streams {streams.shape}, got {fn.shape},"
            f" {base.shape}, {scale.shape} and {gamma.shape}"
        )
    return rows, hidden_size, num_mix


def ihc_pre_fused(
    streams: TensorValue,
    fn: TensorValue,
    base: TensorValue,
    scale: TensorValue,
    gamma: TensorValue,
    *,
    hc_magnitude: float,
    hc_eps: float,
    rms_eps: float,
    norm_eps: float,
) -> tuple[TensorValue, TensorValue]:
    r"""Runs an iHC pre site in one kernel launch.

    The same site as :func:`ihc_pre`, with its gates, collapse and RMSNorm
    computed in one launch from one read of the streams. Its float32 sums of
    the projection differ from :func:`ihc_pre`'s in the order of the
    additions, so the gates agree to float32 rounding rather than bit for bit.
    Check :func:`ihc_pre_fused_supports` first: the op runs on NVIDIA
    Blackwell devices only.

    Args:
        streams: The residual streams, bfloat16. Shape: ``[total_seq_len,
            hc_mult, hidden_size]``.
        fn: The stream projection, float32. Shape: ``[num_mix, hc_mult *
            hidden_size]``, ``num_mix`` is ``hc_mult`` or ``2 * hc_mult``.
        base: Per-gate bias, float32. Shape: ``[num_mix]``.
        scale: Per-band scale, float32. Shape: ``[num_mix // hc_mult]``.
        gamma: The RMSNorm weight, bfloat16. Shape: ``[hidden_size]``.
        hc_magnitude: The upper bound of ``post``.
        hc_eps: Added to every gate.
        rms_eps: Epsilon of the unweighted RMS scale on the projection.
        norm_eps: Epsilon of the RMSNorm.

    Returns:
        A tuple of two tensors:

        - ``normed``: the normalized collapse, bfloat16. Shape:
          ``[total_seq_len, hidden_size]``.
        - ``gates``: ``pre``, then ``post`` if ``fn`` has ``2 * hc_mult``
          rows, float32. Shape: ``[total_seq_len, num_mix]``.

    Raises:
        ValueError: If a dtype, rank, shape or device does not match.
    """
    rows, hidden_size, num_mix = _ihc_fused_check(
        streams=streams, fn=fn, base=base, scale=scale, gamma=gamma
    )
    device = streams.device
    normed, gates = ops.custom(
        "hyper_connection.ihc.pre_fused",
        device=device,
        values=[
            streams,
            fn,
            base,
            scale,
            gamma,
            *(
                ops.constant(v, DType.float32, device=DeviceRef.CPU())
                for v in (hc_magnitude, hc_eps, rms_eps, norm_eps)
            ),
        ],
        out_types=[
            TensorType(streams.dtype, [rows, hidden_size], device),
            TensorType(DType.float32, [rows, num_mix], device),
        ],
        parameters={"hidden": hidden_size, "num_mix": num_mix},
    )
    return normed.tensor, gates.tensor


def ihc_pre_write_back(
    streams: TensorValue,
    y: TensorValue,
    prev_gates: TensorValue,
    fn: TensorValue,
    base: TensorValue,
    scale: TensorValue,
    gamma: TensorValue,
    *,
    hc_magnitude: float,
    hc_eps: float,
    rms_eps: float,
    norm_eps: float,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    r"""Writes a sublayer's output back and runs the next iHC pre site.

    One kernel launch does both. With ``post = prev_gates[:, hc_mult:]``, it forms the new streams
    ``bf16(post[:, :, None] * y[:, None, :] + streams)`` (one fused
    multiply-add in float32, then one rounding) and runs :func:`ihc_pre_fused`
    on them. The streams are read once and the new streams written once, where
    the write-back and :func:`ihc_pre` read them three times. Check
    :func:`ihc_pre_fused_supports` first.

    Args:
        streams: The streams before the write-back, bfloat16. Shape:
            ``[total_seq_len, hc_mult, hidden_size]``.
        y: The previous sublayer's output, bfloat16. Shape:
            ``[total_seq_len, hidden_size]``.
        prev_gates: The ``gates`` the previous site returned, float32. Shape:
            ``[total_seq_len, 2 * hc_mult]``; the kernel reads ``post``, its
            second half.
        fn: The stream projection, float32. Shape: ``[num_mix, hc_mult *
            hidden_size]``, ``num_mix`` is ``hc_mult`` or ``2 * hc_mult``.
        base: Per-gate bias, float32. Shape: ``[num_mix]``.
        scale: Per-band scale, float32. Shape: ``[num_mix // hc_mult]``.
        gamma: The RMSNorm weight, bfloat16. Shape: ``[hidden_size]``.
        hc_magnitude: The upper bound of ``post``.
        hc_eps: Added to every gate.
        rms_eps: Epsilon of the unweighted RMS scale on the projection.
        norm_eps: Epsilon of the RMSNorm.

    Returns:
        A tuple of three tensors:

        - ``new_streams``: the written-back streams, bfloat16. Shape:
          ``[total_seq_len, hc_mult, hidden_size]``.
        - ``normed``: the normalized collapse of ``new_streams``, bfloat16.
          Shape: ``[total_seq_len, hidden_size]``.
        - ``gates``: ``pre``, then ``post`` if ``fn`` has ``2 * hc_mult``
          rows, float32. Shape: ``[total_seq_len, num_mix]``.

    Raises:
        ValueError: If a dtype, rank, shape or device does not match.
    """
    rows, hidden_size, num_mix = _ihc_fused_check(
        streams=streams, fn=fn, base=base, scale=scale, gamma=gamma
    )
    _check_rank(2, y=y, prev_gates=prev_gates)
    _check_dtype(DType.bfloat16, y=y)
    _check_dtype(DType.float32, prev_gates=prev_gates)
    _check_same_device(streams=streams, y=y, prev_gates=prev_gates)
    if (
        y.shape[1] != hidden_size
        or prev_gates.shape[1] != 8
        or y.shape[0] != rows
        or prev_gates.shape[0] != rows
    ):
        raise ValueError(
            f"expected y [{rows}, {hidden_size}] and prev_gates [{rows}, 8]"
            f" for streams {streams.shape}, got {y.shape} and"
            f" {prev_gates.shape}"
        )
    device = streams.device
    new_streams, normed, gates = ops.custom(
        "hyper_connection.ihc.pre_write_back",
        device=device,
        values=[
            streams,
            y,
            prev_gates,
            fn,
            base,
            scale,
            gamma,
            *(
                ops.constant(v, DType.float32, device=DeviceRef.CPU())
                for v in (hc_magnitude, hc_eps, rms_eps, norm_eps)
            ),
        ],
        out_types=[
            TensorType(streams.dtype, [rows, 4, hidden_size], device),
            TensorType(streams.dtype, [rows, hidden_size], device),
            TensorType(DType.float32, [rows, num_mix], device),
        ],
        parameters={"hidden": hidden_size, "num_mix": num_mix},
    )
    return new_streams.tensor, normed.tensor, gates.tensor


def _mhc_post_block_width(dtype: DType) -> int:
    # The narrowest block, 128 threads, covers 128 16-byte vectors of the
    # hidden axis; the kernel takes 256 where those divide it.
    threads_per_block = 128
    vector_bytes = 16
    return threads_per_block * vector_bytes // dtype.size_in_bytes


def mhc_post_supports(hc_mult: int, hidden_size: int, dtype: DType) -> bool:
    """Returns whether :func:`mhc_post` accepts streams of this shape.

    The kernel loads each token's ``post`` and ``comb`` coefficients as one
    vector, so ``hc_mult`` must be a power of two, and splits the hidden axis
    into whole thread blocks.

    Args:
        hc_mult: The number of residual streams.
        hidden_size: The width of one stream.
        dtype: The streams' dtype.

    Returns:
        True if :func:`mhc_post` accepts the shape.
    """
    return (
        hc_mult > 0
        and hc_mult & (hc_mult - 1) == 0
        and hidden_size % _mhc_post_block_width(dtype) == 0
    )


def mhc_post(
    streams: TensorValue,
    y: TensorValue,
    post: TensorValue,
    comb: TensorValue,
) -> TensorValue:
    r"""Writes a sublayer output back into the mHC residual streams.

    Computes ``streams'[t, k] = post[t, k] * y[t] + sum_j comb[t, j, k] *
    streams[t, j]``, that is ``post * y + comb^T @ streams`` per token, in
    float32 with one rounding to the streams' dtype. ``post`` and ``comb``
    are the float32 outputs of :func:`hyper_connection_gates`, with ``comb``
    reshaped to ``[total_seq_len, hc_mult, hc_mult]``.

    The kernel moves 16-byte vectors along the hidden axis and rejects inputs
    that are not laid out for that at execution time, as it does a token count
    that differs between inputs.

    Args:
        streams: The incoming residual streams. Shape: ``[total_seq_len,
            hc_mult, hidden_size]``.
        y: The sublayer output, in the streams' dtype. Shape:
            ``[total_seq_len, hidden_size]``.
        post: The weight of ``y`` in each output stream, float32. Shape:
            ``[total_seq_len, hc_mult]``.
        comb: The stream mixer, float32; ``comb[t, j, k]`` weighs input stream
            ``j`` in output stream ``k``. Shape: ``[total_seq_len, hc_mult,
            hc_mult]``.

    Returns:
        The updated streams, same shape and dtype as ``streams``.

    Raises:
        ValueError: If a dtype, rank or device does not match. This includes
            when ``streams`` is not on a GPU, ``hc_mult`` or ``hidden_size``
            is not static or disagrees between inputs, ``hc_mult`` is not a
            power of two, or ``hidden_size`` is not a multiple of
            ``2048 // streams.dtype.size_in_bytes``, the kernel's block
            width.
    """
    _check_rank(3, streams=streams, comb=comb)
    _check_rank(2, y=y, post=post)
    _check_same_dtype(streams=streams, y=y)
    _check_dtype(DType.float32, post=post, comb=comb)
    _check_same_device(streams=streams, y=y, post=post, comb=comb)
    if not streams.device.is_gpu():
        raise ValueError(f"mhc_post runs on GPU only, got {streams.device}")

    hc_dim, hidden_dim = streams.shape[1], streams.shape[2]
    if not isinstance(hc_dim, StaticDim) or not isinstance(
        hidden_dim, StaticDim
    ):
        raise ValueError(
            "expected static hc_mult and hidden_size in streams, got"
            f" {streams.shape}"
        )
    hc_mult, hidden_size = int(hc_dim), int(hidden_dim)
    if (
        y.shape[1] != hidden_size
        or post.shape[1] != hc_mult
        or comb.shape[1] != hc_mult
        or comb.shape[2] != hc_mult
    ):
        raise ValueError(
            f"expected y [T, {hidden_size}], post [T, {hc_mult}] and comb"
            f" [T, {hc_mult}, {hc_mult}] for streams {streams.shape}, got"
            f" {y.shape}, {post.shape} and {comb.shape}"
        )
    if hc_mult <= 0 or hc_mult & (hc_mult - 1):
        raise ValueError(
            f"expected hc_mult to be a power of two, got {hc_mult}"
        )
    block_width = _mhc_post_block_width(streams.dtype)
    if hidden_size % block_width:
        raise ValueError(
            f"expected hidden_size to be a multiple of {block_width} for"
            f" {streams.dtype}, got {hidden_size}"
        )

    return ops.custom(
        "hyper_connection.mhc.post",
        device=streams.device,
        values=[streams, y, post, comb],
        out_types=[
            TensorType(
                dtype=streams.dtype,
                shape=streams.shape,
                device=streams.device,
            )
        ],
        parameters={"hc_mult": hc_mult, "hidden_size": hidden_size},
    )[0].tensor


def mhc_post_pre(
    streams: TensorValue,
    y: TensorValue,
    post: TensorValue,
    comb: TensorValue,
    hc_fn: TensorValue,
    base: TensorValue,
    scale: TensorValue,
    *,
    hc_sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    gamma: TensorValue | None = None,
    norm_eps: float | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue, TensorValue]:
    r"""Writes a sublayer output back into the streams, then runs the next mHC site.

    Equals :func:`mhc_post` on ``streams``, ``y``, ``post`` and ``comb``
    followed by :func:`mhc_pre` on the updated streams, bit for bit, in one
    op. At decode-sized token counts the write-back runs inside the projection
    launch, which saves one kernel launch per site. gfx950 only; the streams
    and ``hc_fn`` follow :func:`mhc_pre_supports`.

    Args:
        streams: The incoming residual streams, bfloat16. Shape:
            ``[total_seq_len, hc_mult, hidden_size]``.
        y: The sublayer output, bfloat16. Shape: ``[total_seq_len,
            hidden_size]``.
        post: The previous site's ``post``, float32. Shape:
            ``[total_seq_len, hc_mult]``.
        comb: The previous site's stream mixer, float32. Shape:
            ``[total_seq_len, hc_mult, hc_mult]``.
        hc_fn: The new site's stream projection, as for :func:`mhc_pre`.
        base: The new site's per-output bias, as for :func:`mhc_pre`.
        scale: The new site's per-output scale, as for :func:`mhc_pre`.
        hc_sinkhorn_iters: The number of Sinkhorn-Knopp iterations.
        rms_eps: The epsilon of the unweighted RMS scale on the projection.
        hc_eps: The epsilon guarding the gates and the Sinkhorn divisions.
        gamma: The weight of an RMSNorm on the collapsed row, or ``None``.
        norm_eps: The epsilon of that RMSNorm; required with ``gamma``.

    Returns:
        ``(streams, post, comb, collapsed, pre)``: the updated streams, and
        the new site's outputs as :func:`mhc_pre` returns them.

    Raises:
        ValueError: If a dtype, rank, shape or device does not match, as for
            :func:`mhc_pre` and :func:`mhc_post`.
    """
    _check_rank(3, streams=streams, comb=comb)
    _check_rank(2, y=y, post=post, hc_fn=hc_fn)
    _check_rank(1, base=base, scale=scale)
    _check_dtype(DType.bfloat16, streams=streams, y=y)
    _check_dtype(DType.float32, post=post, comb=comb)
    _check_same_device(
        streams=streams,
        y=y,
        post=post,
        comb=comb,
        hc_fn=hc_fn,
        base=base,
        scale=scale,
    )
    # The new site's checks are `mhc_pre`'s, which this op shares.
    if not streams.device.is_gpu():
        raise ValueError(f"mhc_post_pre runs on GPU only, got {streams.device}")
    hc_dim, hidden_dim = streams.shape[1], streams.shape[2]
    if not isinstance(hc_dim, StaticDim) or not isinstance(
        hidden_dim, StaticDim
    ):
        raise ValueError(
            "expected static hc_mult and hidden_size in streams, got"
            f" {streams.shape}"
        )
    hc_mult, hidden_size = int(hc_dim), int(hidden_dim)
    if hc_mult != _MHC_PRE_HC_MULT or not _mhc_pre_supports_hidden_size(
        hidden_size
    ):
        raise ValueError(
            f"expected hc_mult {_MHC_PRE_HC_MULT} and a hidden_size multiple"
            f" of {_MHC_PRE_HIDDEN_STEP} in [{_MHC_PRE_HIDDEN_STEP},"
            f" {_MHC_PRE_MAX_HIDDEN}], got streams {streams.shape}"
        )
    if (
        y.shape[1] != hidden_size
        or post.shape[1] != hc_mult
        or comb.shape[1] != hc_mult
        or comb.shape[2] != hc_mult
    ):
        raise ValueError(
            f"expected y [T, {hidden_size}], post [T, {hc_mult}] and comb"
            f" [T, {hc_mult}, {hc_mult}] for streams {streams.shape}, got"
            f" {y.shape}, {post.shape} and {comb.shape}"
        )
    mix_width = 2 * hc_mult + hc_mult**2
    if (
        hc_fn.dtype not in (DType.float32, DType.bfloat16)
        or hc_fn.shape[0] != mix_width
        or hc_fn.shape[1] != hc_mult * hidden_size
        or base.shape[0] != mix_width
        or scale.shape[0] != 3
    ):
        raise ValueError(
            f"expected float32 or bfloat16 hc_fn [{mix_width},"
            f" {hc_mult * hidden_size}], base [{mix_width}] and scale [3],"
            f" got {hc_fn.dtype} {hc_fn.shape}, {base.shape} and {scale.shape}"
        )
    _check_dtype(DType.float32, base=base, scale=scale)
    if (gamma is None) != (norm_eps is None):
        raise ValueError("expected gamma and norm_eps together")
    if hc_sinkhorn_iters < 1:
        raise ValueError(
            f"expected hc_sinkhorn_iters >= 1, got {hc_sinkhorn_iters}"
        )

    device = streams.device
    if gamma is None:
        gamma = ops.constant([0.0], streams.dtype, device=device)
    else:
        _check_rank(1, gamma=gamma)
        _check_same_dtype(streams=streams, gamma=gamma)
        _check_same_device(streams=streams, gamma=gamma)
        if gamma.shape[0] != hidden_size:
            raise ValueError(
                f"expected gamma [{hidden_size}], got {gamma.shape}"
            )

    rows = streams.shape[0]
    results = ops.custom(
        "hyper_connection.mhc.post_pre",
        device=device,
        values=[
            streams,
            y,
            post,
            comb,
            hc_fn,
            base,
            scale,
            gamma,
            ops.constant(rms_eps, DType.float32, device=DeviceRef.CPU()),
            ops.constant(hc_eps, DType.float32, device=DeviceRef.CPU()),
            ops.constant(
                0.0 if norm_eps is None else norm_eps,
                DType.float32,
                device=DeviceRef.CPU(),
            ),
        ],
        out_types=[
            TensorType(streams.dtype, streams.shape, device=device),
            TensorType(DType.float32, [rows, hc_mult], device=device),
            TensorType(DType.float32, [rows, hc_mult, hc_mult], device=device),
            TensorType(streams.dtype, [rows, hidden_size], device=device),
            TensorType(DType.float32, [rows, hc_mult], device=device),
        ],
        parameters={
            "hc_mult": hc_mult,
            "hidden_size": hidden_size,
            "hc_sinkhorn_iters": hc_sinkhorn_iters,
            "has_norm": norm_eps is not None,
        },
    )
    return (
        results[0].tensor,
        results[1].tensor,
        results[2].tensor,
        results[3].tensor,
        results[4].tensor,
    )


MEGA_MHC_COUNTERS = 1136
"""Arrival counters one ``hyper_connection.mega_mhc`` call keeps. The op checks
the count."""


def _mega_mhc(
    x: TensorValue,
    residual: TensorValue,
    post: TensorValue,
    comb: TensorValue,
    previous_pre: TensorValue | None,
    projection: TensorValue,
    mix_scales: TensorValue,
    mix_bias: TensorValue,
    norm_weight: TensorValue,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    sinkhorn_iters: int,
    rms_norm_eps: float,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue, TensorValue]:
    """Runs one ``hyper_connection.mega_mhc``, shifted given ``previous_pre``.

    Returns:
        The new streams, the new site's ``pre``, ``post`` and ``comb``, and
        the next sublayer's normalized input.

    Raises:
        ValueError: If a dtype, rank or device does not match, or the streams
            are not four of a static width.
    """
    _check_rank(2, x=x, post=post)
    _check_rank(3, residual=residual, comb=comb)
    _check_dtype(
        DType.bfloat16, x=x, residual=residual, norm_weight=norm_weight
    )
    _check_dtype(
        DType.float32,
        post=post,
        comb=comb,
        projection=projection,
        mix_scales=mix_scales,
        mix_bias=mix_bias,
    )
    _check_same_device(
        x=x,
        residual=residual,
        post=post,
        comb=comb,
        projection=projection,
        mix_scales=mix_scales,
        mix_bias=mix_bias,
        norm_weight=norm_weight,
    )
    if previous_pre is not None:
        _check_rank(2, previous_pre=previous_pre)
        _check_dtype(DType.float32, previous_pre=previous_pre)
        _check_same_device(x=x, previous_pre=previous_pre)
    hc_dim, hidden_dim = residual.shape[1], residual.shape[2]
    if not isinstance(hidden_dim, StaticDim) or hc_dim != 4:
        raise ValueError(
            "expected four streams of a static width, got residual"
            f" {residual.shape}"
        )
    hc_mult, hidden = 4, int(hidden_dim)
    device = residual.device
    rows = residual.shape[0]
    results = ops.inplace_custom(
        "hyper_connection.mega_mhc",
        device=device,
        values=[
            x,
            residual,
            post,
            ops.reshape(comb, [rows, hc_mult * hc_mult]),
            # The unshifted collapse never reads this slot.
            previous_pre if previous_pre is not None else post,
            projection,
            mix_scales,
            mix_bias,
            norm_weight,
            ops.buffer_create(
                BufferType(DType.uint64, [MEGA_MHC_COUNTERS], device=device),
                init_value=0,
            ),
        ],
        out_types=[
            TensorType(DType.bfloat16, [rows, hc_mult, hidden], device),
            TensorType(DType.float32, [rows, hc_mult], device),
            TensorType(DType.float32, [rows, hc_mult], device),
            TensorType(DType.float32, [rows, hc_mult * hc_mult], device),
            TensorType(DType.bfloat16, [rows, hidden], device),
        ],
        parameters={
            "hidden": hidden,
            "shifted": previous_pre is not None,
            "hc_norm_eps": hc_norm_eps,
            "hc_pre_eps": hc_pre_eps,
            "hc_post_scale": hc_post_scale,
            "sinkhorn_eps": sinkhorn_eps,
            "sinkhorn_iters": sinkhorn_iters,
            "rms_norm_eps": rms_norm_eps,
        },
    )
    new_residual, new_pre, new_post, new_comb, output = (
        r.tensor for r in results
    )
    return (
        new_residual,
        new_pre,
        new_post,
        ops.reshape(new_comb, [rows, hc_mult, hc_mult]),
        output,
    )


def mega_mhc(
    x: TensorValue,
    residual: TensorValue,
    post: TensorValue,
    comb: TensorValue,
    projection: TensorValue,
    mix_scales: TensorValue,
    mix_bias: TensorValue,
    norm_weight: TensorValue,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    sinkhorn_iters: int,
    rms_norm_eps: float,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue]:
    """Joins two sublayers of a four-stream hyper-connection model in one op.

    Writes the previous sublayer's output back into the residual streams, as
    :func:`mhc_post` does, derives the next sublayer's gates from the new
    streams, and returns its normalized input, in one
    ``hyper_connection.mega_mhc`` call. Unshifted: the collapse uses the new
    site's own ``pre``. SM100 only; the hidden size must be a multiple of
    1024.

    Args:
        x: The previous sublayer's output, bfloat16. Shape:
            ``[total_seq_len, hidden_size]``.
        residual: The incoming streams, bfloat16. Shape: ``[total_seq_len, 4,
            hidden_size]``.
        post: The previous site's ``post``, float32. Shape:
            ``[total_seq_len, 4]``.
        comb: The previous site's stream mixer, float32. Shape:
            ``[total_seq_len, 4, 4]``.
        projection: The gates' projection, float32. Shape: ``[24, 4 *
            hidden_size]``.
        mix_scales: The gates' scales, float32. Shape: ``[3]``.
        mix_bias: The gates' bias, float32. Shape: ``[24]``.
        norm_weight: The next sublayer's RMS norm weight, bfloat16. Shape:
            ``[hidden_size]``.
        hc_norm_eps: The epsilon of the gates' RMS norm.
        hc_pre_eps: The epsilon of the ``pre`` gate.
        hc_post_scale: The scale of the ``post`` gate.
        sinkhorn_eps: The epsilon of the Sinkhorn iterations.
        sinkhorn_iters: The number of Sinkhorn iterations.
        rms_norm_eps: The epsilon of the next sublayer's RMS norm.

    Returns:
        The new streams, bfloat16 ``[total_seq_len, 4, hidden_size]``; the new
        site's ``post``, float32 ``[total_seq_len, 4]``, and ``comb``, float32
        ``[total_seq_len, 4, 4]``; and the next sublayer's normalized input,
        bfloat16 ``[total_seq_len, hidden_size]``.

    Raises:
        ValueError: If a dtype, rank or device does not match, or the streams
            are not four of a static width.
    """
    new_residual, _, new_post, new_comb, output = _mega_mhc(
        x,
        residual,
        post,
        comb,
        None,
        projection,
        mix_scales,
        mix_bias,
        norm_weight,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        sinkhorn_iters,
        rms_norm_eps,
    )
    return new_residual, new_post, new_comb, output


def mega_mhc_shifted(
    x: TensorValue,
    residual: TensorValue,
    post: TensorValue,
    comb: TensorValue,
    previous_pre: TensorValue,
    projection: TensorValue,
    mix_scales: TensorValue,
    mix_bias: TensorValue,
    norm_weight: TensorValue,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    sinkhorn_iters: int,
    rms_norm_eps: float,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue, TensorValue]:
    """Runs one shifted ``hyper_connection.mega_mhc`` step.

    As :func:`mega_mhc`, but the collapse weights the streams with the
    previous site's ``pre`` and the new site's own ``pre`` is returned for
    the next site or the final collapse. SM100 only; the hidden size must
    be a multiple of 1024.

    Args:
        x: The previous sublayer's output, bfloat16. Shape:
            ``[total_seq_len, hidden_size]``.
        residual: The incoming streams, bfloat16. Shape: ``[total_seq_len, 4,
            hidden_size]``.
        post: The previous site's ``post``, float32. Shape:
            ``[total_seq_len, 4]``.
        comb: The previous site's stream mixer, float32. Shape:
            ``[total_seq_len, 4, 4]``.
        previous_pre: The previous site's collapse weights, float32. Shape:
            ``[total_seq_len, 4]``.
        projection: The gates' projection, float32. Shape: ``[24, 4 *
            hidden_size]``.
        mix_scales: The gates' scales, float32. Shape: ``[3]``.
        mix_bias: The gates' bias, float32. Shape: ``[24]``.
        norm_weight: The next sublayer's RMS norm weight, bfloat16. Shape:
            ``[hidden_size]``.
        hc_norm_eps: The epsilon of the gates' RMS norm.
        hc_pre_eps: The epsilon of the ``pre`` gate.
        hc_post_scale: The scale of the ``post`` gate.
        sinkhorn_eps: The epsilon of the Sinkhorn iterations.
        sinkhorn_iters: The number of Sinkhorn iterations.
        rms_norm_eps: The epsilon of the next sublayer's RMS norm.

    Returns:
        The new streams, bfloat16 ``[total_seq_len, 4, hidden_size]``; the
        new site's ``pre``, ``post``, both float32 ``[total_seq_len, 4]``,
        and ``comb``, float32 ``[total_seq_len, 4, 4]``; and the next
        sublayer's normalized input, bfloat16 ``[total_seq_len,
        hidden_size]``.

    Raises:
        ValueError: If a dtype, rank or device does not match, or the streams
            are not four of a static width.
    """
    return _mega_mhc(
        x,
        residual,
        post,
        comb,
        previous_pre,
        projection,
        mix_scales,
        mix_bias,
        norm_weight,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        sinkhorn_iters,
        rms_norm_eps,
    )
