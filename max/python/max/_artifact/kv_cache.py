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
"""The ``kv_cache`` component.

The KV cache a pipeline's graphs were exported for.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, TypeAlias, TypeVar

from max.dtype import DType
from typing_extensions import Self

from .value_types import (
    ArtifactError,
    ArtifactType,
    decode_field,
    decode_object,
    decode_optional,
    expect,
    unknown_fields,
)

_T = TypeVar("_T")

SparseKVForm: TypeAlias = Literal["plain", "scaled_fp8", "nvfp4"]
"""A sparse MLA cache's form, as MAX's ``MLASparseKVForm`` names it."""

POOL_GROUPS = ("full", "sliding_window", "recurrent", "scratch")
"""How the pool reuses and evicts a leaf's pages, as MAX's
``KVCacheGroupId.type`` names it."""


@dataclass(frozen=True)
class KVPoolLeaf:
    """One region of the cache pool a cache occupies.

    It mirrors MAX's ``KVLeafRegion``.

    Args:
        leaf_id: The id the pool keys the leaf's pages by.
        group: How the pool reuses and evicts the leaf's pages, one of
            :data:`POOL_GROUPS`.
        window_size: The sliding window in tokens of a ``sliding_window``
            leaf, else ``None``.
        bytes_per_page: The bytes one page of the leaf holds on one device.
        stride_alignment: What a padded page stride must be a multiple of, or
            ``None`` when the leaf's readers need packed pages.
        request_private: Whether a prefix hit rebuilds the ``sliding_window``
            leaf's pages by replaying the window below it instead of sharing
            them. An artifact recorded before the field existed reads as
            ``False``.
        replayed_window: Whether the ``sliding_window`` leaf is a drafter's
            window, which a prefix hit needs only from the prompt end on.
            Absent from the record when ``False``.
        sparse_offload: Whether a decoding request may give up the leaf's
            older pages to a pinned host mirror (Hybrid HiSparse), as MAX's
            ``MLAKVCacheParams.sparse_offload`` sets it. At most one leaf of
            an artifact sets it, a ``full`` one. An artifact recorded before
            the field existed reads as ``False``.
    """

    leaf_id: str
    group: str
    window_size: int | None
    bytes_per_page: int
    stride_alignment: int | None
    request_private: bool = False
    replayed_window: bool = False
    sparse_offload: bool = False


@dataclass(frozen=True)
class KVCacheQuantization:
    """How a cache's values are quantized.

    It mirrors MAX's ``KVCacheQuantizationConfig``.

    Args:
        scale_dtype: The dtype of the scales.
        quantization_granularity: The elements one scale covers along the
            head dimension.
        fp8_tail_dim: The trailing elements of each head row that a packed
            NVFP4 cache stores as raw FP8 bytes.
    """

    scale_dtype: DType
    quantization_granularity: int
    fp8_tail_dim: int


@dataclass(frozen=True)
class ContextParallel:
    """How a cache splits each request's token positions across ranks.

    It mirrors MAX's ``KVCacheContextParallel``: the positions split across
    ``degree`` consecutive ranks of a replica's tensor-parallel group, and
    position ``p`` lives on rank ``(p // interleave) % degree``. The cache's
    ``slots_per_page`` and its leaves' ``bytes_per_page`` stay one device's
    page.

    Args:
        degree: The ranks that split the positions.
        interleave: The consecutive positions one rank owns before the next
            rank's turn.
    """

    degree: int
    interleave: int


@dataclass(frozen=True)
class CacheDispatch:
    """What a cache's decode dispatch reads, as the kernels' policy takes it.

    It mirrors MAX's ``AttnDispatchDesc``. An engine hands it to the
    kernels' dispatch entry as it is and needs no rule per attention kind.
    A field the cache's attention does not set is ``None``.

    Args:
        kind: The attention family whose policy resolves the dispatch.
        num_q_heads: The query heads on one device.
        num_kv_heads: The key-value heads on one device.
        head_dim: The cache row width the dispatch assumes.
        page_size: The tokens one page holds.
        window_size: The sliding window in tokens.
        sparse_indices_stride: The cache rows a sparse decode selects per
            token.
        kv_dtype: The storage class of the values, an ``AttnKVDType`` value.
        kv_form: The sparse cache form, an ``MLASparseKVForm`` value.
        flags: The yes-or-no facts, an ``AttnDispatchFlag`` bitset.
    """

    kind: str
    num_q_heads: int | None = None
    num_kv_heads: int | None = None
    head_dim: int | None = None
    page_size: int | None = None
    window_size: int | None = None
    sparse_indices_stride: int | None = None
    kv_dtype: int | None = None
    kv_form: int | None = None
    flags: int = 0


_DISPATCH_INT_FIELDS = (
    "num_q_heads",
    "num_kv_heads",
    "head_dim",
    "page_size",
    "window_size",
    "sparse_indices_stride",
    "kv_dtype",
    "kv_form",
)


@dataclass(frozen=True)
class MHAKVCache:
    """A multi-head attention cache the graphs read.

    It mirrors MAX's ``MHAKVCacheParams``.

    Args:
        name: The cache's path in the cache tree, its child keys joined by
            ``.``, or empty for a cache that isn't in a tree.
        dtype: The dtype the cache stores its values in.
        num_layers: The layers the cache holds.
        n_kv_heads: The key-value heads, across every device.
        num_q_heads: The global query heads of the attention that reads the
            cache, or ``None`` when the model does not record them.
        attention_mask_window: The causal mask window in tokens of the
            attention that reads the cache, which can differ from
            ``window_size``, or ``None`` when the model does not record it.
        head_dim: The width of one key head.
        v_head_dim: The width of one value head when it differs from
            ``head_dim``, else ``None``.
        window_size: The sliding window in tokens, or ``None`` for full
            attention.
        allow_kv_head_replication: Whether a head is replicated across
            devices when there are more devices than heads.
        slots_per_page: The storage slots one page holds, fewer than the page
            size when the attention compresses tokens.
        stride_alignment: What a padded page stride must be a multiple of, or
            ``None`` when the cache's readers need packed pages.
        scratch: Whether the cache is one block per request that is never
            published.
        kvcache_quant_config: How the values are quantized, or ``None``.
        speculative_method: The speculative-decoding method whose draft
            forward reads the cache, which then takes a draft dispatch
            record, or ``None``.
        num_draft_tokens: The draft width the cache is sized for, ``0``
            without speculative decoding.
        leaves: The pool leaves the cache occupies.
        context_parallel: How the cache splits token positions across a
            decode context parallel group, or ``None`` when every rank of a
            replica holds them all.
        dispatch: What the cache's decode dispatch reads, or ``None`` for
            a cache whose params state none.
        held_layers: On a pipeline stage whose ``num_layers`` pads to the
            widest stage's, the layers the stage holds in its first slots;
            ``None`` when every slot holds a layer.
    """

    kind: ClassVar[str] = "mha"
    """The ``kind`` the cache is serialized with."""

    name: str
    dtype: DType
    num_layers: int
    n_kv_heads: int
    head_dim: int
    v_head_dim: int | None
    window_size: int | None
    allow_kv_head_replication: bool
    slots_per_page: int
    stride_alignment: int | None
    scratch: bool
    kvcache_quant_config: KVCacheQuantization | None
    speculative_method: str | None
    num_draft_tokens: int
    leaves: tuple[KVPoolLeaf, ...]
    context_parallel: ContextParallel | None = None
    dispatch: CacheDispatch | None = None
    num_q_heads: int | None = None
    attention_mask_window: int | None = None
    held_layers: int | None = None


@dataclass(frozen=True)
class MSAKVCache(MHAKVCache):
    """A MiniMax Sparse Attention (MSA) cache.

    It mirrors MAX's ``MSAKVCacheParams``: a multi-head attention cache read
    through its own attention key.
    """

    kind: ClassVar[str] = "msa"


@dataclass(frozen=True)
class MSAIndexKVCache(MHAKVCache):
    """The index-K cache that MiniMax Sparse Attention's indexer reads.

    It mirrors MAX's ``MSAIndexKVCacheParams``: one key head and no values,
    whole on every tensor-parallel device, read through its own attention key.
    """

    kind: ClassVar[str] = "msa_index"


@dataclass(frozen=True)
class MLAKVCache:
    """A multi-head latent attention cache.

    It mirrors MAX's ``MLAKVCacheParams``.

    Args:
        name: The cache's path in the cache tree.
        dtype: The dtype the cache stores its values in.
        num_layers: The layers the cache holds.
        num_q_heads: The query heads, which the decode kernel's dispatch
            needs.
        head_dim: The width of one latent row.
        v_head_dim: The width of one value head when it differs from
            ``head_dim``, else ``None``.
        window_size: The sliding window in tokens, or ``None``.
        slots_per_page: The storage slots one page holds.
        sparse_indices_stride: The cache rows sparse MLA selects per token, or
            ``None`` for dense MLA.
        stride_alignment: What a padded page stride must be a multiple of, or
            ``None``.
        scratch: Whether the cache is one block per request that is never
            published.
        kvcache_quant_config: How the values are quantized, or ``None``.
        speculative_method: The speculative-decoding method whose draft
            forward reads the cache, or ``None``.
        num_draft_tokens: The draft width the cache is sized for, ``0``
            without speculative decoding.
        leaves: The pool leaves the cache occupies.
        sparse_kv_form: The form sparse MLA decode dispatches on, or ``None``
            for dense MLA. An indexer cache records its MLA cache's form,
            whose capture key it follows.
        context_parallel: How the cache splits token positions across a
            decode context parallel group, or ``None`` when every rank of a
            replica holds them all.
        dispatch: What the cache's decode dispatch reads, or ``None`` for
            a cache whose params state none.
        held_layers: As for :class:`MHAKVCache`.
    """

    kind: ClassVar[str] = "mla"
    """The ``kind`` the cache is serialized with."""

    name: str
    dtype: DType
    num_layers: int
    num_q_heads: int
    head_dim: int
    v_head_dim: int | None
    window_size: int | None
    slots_per_page: int
    sparse_indices_stride: int | None
    stride_alignment: int | None
    scratch: bool
    kvcache_quant_config: KVCacheQuantization | None
    speculative_method: str | None
    num_draft_tokens: int
    leaves: tuple[KVPoolLeaf, ...]
    sparse_kv_form: SparseKVForm | None = None
    context_parallel: ContextParallel | None = None
    dispatch: CacheDispatch | None = None
    held_layers: int | None = None


@dataclass(frozen=True)
class CheckpointNone:
    """A state the engine publishes only where a forward ends.

    It mirrors MAX's ``CheckpointNone``. JSON: ``"none"``.
    """


@dataclass(frozen=True)
class CheckpointEmptyAtPageBoundary:
    """A state that is empty at every page boundary, so a zeroed page is it.

    It mirrors MAX's ``CheckpointEmptyAtPageBoundary``. JSON:
    ``"empty_at_page_boundary"``.
    """


@dataclass(frozen=True)
class CheckpointWritten:
    """A state the graph writes at page boundaries inside a forward.

    It mirrors MAX's ``CheckpointWritten``. JSON:
    ``{"written": {"granularity": G}}``.

    Args:
        granularity: Tokens every checkpoint offset is a multiple of.
    """

    granularity: int


RegionCheckpoint: TypeAlias = (
    CheckpointNone | CheckpointEmptyAtPageBoundary | CheckpointWritten
)
"""What a recurrent state holds at a page boundary inside a forward.

Temporary: it exists only while recurrent-state kernels move to writing
checkpoints inside the forward, and goes away with the engine's
page-boundary cut once every one does.
"""


@dataclass(frozen=True)
class StateRegion:
    """One kind of recurrent state.

    It mirrors MAX's ``RecurrentStateRegion``.

    Args:
        leaf_id: The pool leaf the state occupies.
        num_layers: The layers the state holds.
        row_shape: The shape of one layer's state on one device.
        dtype: The dtype of the state.
        scratch: Whether the state is per-request scratch rather than a
            checkpoint.
        checkpoint: What the state holds at a page boundary inside a
            forward. Temporary, as :data:`RegionCheckpoint` says.
        held_layers: As for :class:`MHAKVCache`.
    """

    leaf_id: str
    num_layers: int
    row_shape: tuple[int, ...]
    dtype: DType
    scratch: bool
    checkpoint: RegionCheckpoint
    held_layers: int | None = None


@dataclass(frozen=True)
class RecurrentStateCache:
    """A cache of recurrent states.

    It mirrors MAX's ``RecurrentStateParams``.

    Args:
        name: The cache's path in the cache tree.
        regions: The states one request occupies, in flatten order.
        leaves: The pool leaves the cache occupies.
        checkpoint_slots: The checkpoints a forward writes per row into the
            regions that are :class:`CheckpointWritten`, the last dimension
            of the graphs' ``checkpoint_tokens`` and ``checkpoint_row_ids``;
            0 when no region is. Temporary, as :data:`RegionCheckpoint`
            says.
    """

    kind: ClassVar[str] = "recurrent"
    """The ``kind`` the cache is serialized with."""

    name: str
    regions: tuple[StateRegion, ...]
    leaves: tuple[KVPoolLeaf, ...]
    checkpoint_slots: int


KVCache = (
    MHAKVCache | MSAKVCache | MSAIndexKVCache | MLAKVCache | RecurrentStateCache
)
"""A cache of any kind the ``kv_cache`` component records."""


@dataclass(frozen=True)
class KVCacheLayout:
    """The KV cache a pipeline artifact's graphs were exported for.

    An engine serving the artifact allocates it.

    ``max export`` copies each value from the pipeline's KV cache parameters
    rather than serializing them, so the artifact's layout doesn't change when
    theirs does. Each cache records its ``kind``, every parameter its graphs
    were built with, and the pool leaves MAX computes for it.

    An artifact of a decoder cut into pipeline stages records each stage's
    caches in ``stage_caches`` in place of ``caches``.

    Args:
        page_size: The tokens one page holds, which every cache shares.
        caches: The caches, in the order the graphs take them as inputs.
        stage_caches: Each pipeline stage's caches, in stage order, each in
            the order the stage's graphs take them as inputs.

    Raises:
        ArtifactError: If the layout records both ``caches`` and
            ``stage_caches``, or fewer than two stages.
    """

    page_size: int
    caches: tuple[KVCache, ...]
    stage_caches: tuple[tuple[KVCache, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.stage_caches and (self.caches or len(self.stage_caches) < 2):
            raise ArtifactError(
                "a layout records its caches, or two or more stages' caches"
            )

    def __serialize__(self) -> Mapping[str, ArtifactType]:
        """Returns the layout as a JSON object."""
        if self.stage_caches:
            return {
                "page_size": self.page_size,
                "stage_caches": [
                    [_serialize_cache(cache) for cache in caches]
                    for caches in self.stage_caches
                ],
            }
        return {
            "page_size": self.page_size,
            "caches": [_serialize_cache(cache) for cache in self.caches],
        }

    @classmethod
    def __deserialize__(cls, value: Mapping[str, ArtifactType]) -> Self:
        """Rebuilds the layout written by :meth:`__serialize__`.

        Raises:
            ArtifactError: If a field is missing, unknown or malformed, or a
                cache is of a kind this layout doesn't record.
        """
        if unknown := unknown_fields(value, cls):
            raise ArtifactError(f"unknown fields {unknown}")
        staged = "stage_caches" in value
        return cls(
            page_size=decode_field(value, "page_size", _int),
            caches=decode_field(value, "caches", _tuple(_cache))
            if "caches" in value or not staged
            else (),
            stage_caches=decode_field(
                value, "stage_caches", _tuple(_tuple(_cache))
            )
            if staged
            else (),
        )


def _check_mha_geometry(kind: str, fields: Mapping[str, ArtifactType]) -> None:
    if kind != MHAKVCache.kind:
        for field in ("num_q_heads", "attention_mask_window"):
            if field in fields:
                raise ArtifactError(f"unexpected field {field} on {kind} cache")


def _serialize_cache(cache: KVCache) -> dict[str, ArtifactType]:
    common: dict[str, ArtifactType] = {
        "name": cache.name,
        "kind": cache.kind,
        "leaves": [_serialize_leaf(leaf) for leaf in cache.leaves],
    }
    if isinstance(cache, RecurrentStateCache):
        return common | {
            "regions": [_serialize_region(region) for region in cache.regions],
            "checkpoint_slots": cache.checkpoint_slots,
        }
    attention: dict[str, ArtifactType] = {
        "dtype": cache.dtype.name,
        "num_layers": cache.num_layers,
        "head_dim": cache.head_dim,
        "v_head_dim": cache.v_head_dim,
        "window_size": cache.window_size,
        "slots_per_page": cache.slots_per_page,
        "stride_alignment": cache.stride_alignment,
        "scratch": cache.scratch,
        "kvcache_quant_config": _serialize_quantization(
            cache.kvcache_quant_config
        ),
        "speculative_method": cache.speculative_method,
        "num_draft_tokens": cache.num_draft_tokens,
        "context_parallel": _serialize_context_parallel(cache.context_parallel),
        "dispatch": _serialize_dispatch(cache.dispatch),
    }
    # Written only when set, so an artifact of a whole decoder is unchanged.
    if cache.held_layers is not None:
        attention["held_layers"] = cache.held_layers
    if isinstance(cache, MLAKVCache):
        return (
            common
            | attention
            | {
                "num_q_heads": cache.num_q_heads,
                "sparse_indices_stride": cache.sparse_indices_stride,
                "sparse_kv_form": cache.sparse_kv_form,
            }
        )
    if cache.num_q_heads is not None:
        attention["num_q_heads"] = cache.num_q_heads
    if cache.attention_mask_window is not None:
        attention["attention_mask_window"] = cache.attention_mask_window
    _check_mha_geometry(cache.kind, attention)
    return (
        common
        | attention
        | {
            "n_kv_heads": cache.n_kv_heads,
            "allow_kv_head_replication": cache.allow_kv_head_replication,
        }
    )


def _serialize_region(region: StateRegion) -> dict[str, ArtifactType]:
    value: dict[str, ArtifactType] = {
        "leaf_id": region.leaf_id,
        "num_layers": region.num_layers,
        "row_shape": list(region.row_shape),
        "dtype": region.dtype.name,
        "scratch": region.scratch,
        "checkpoint": _serialize_checkpoint(region.checkpoint),
    }
    if region.held_layers is not None:
        value["held_layers"] = region.held_layers
    return value


def _serialize_checkpoint(checkpoint: RegionCheckpoint) -> ArtifactType:
    match checkpoint:
        case CheckpointNone():
            return "none"
        case CheckpointEmptyAtPageBoundary():
            return "empty_at_page_boundary"
        case CheckpointWritten(granularity=granularity):
            return {"written": {"granularity": granularity}}


def _serialize_dispatch(
    dispatch: CacheDispatch | None,
) -> dict[str, ArtifactType] | None:
    if dispatch is None:
        return None
    # An unset field is left out, so the record lists what the kind sets.
    fields: dict[str, ArtifactType] = {"kind": dispatch.kind}
    for name in _DISPATCH_INT_FIELDS:
        if (value := getattr(dispatch, name)) is not None:
            fields[name] = value
    if dispatch.flags:
        fields["flags"] = dispatch.flags
    return fields


def _serialize_leaf(leaf: KVPoolLeaf) -> dict[str, ArtifactType]:
    fields: dict[str, ArtifactType] = {
        "leaf_id": leaf.leaf_id,
        "group": leaf.group,
        "window_size": leaf.window_size,
        "bytes_per_page": leaf.bytes_per_page,
        "stride_alignment": leaf.stride_alignment,
    }
    # Written only when set, so a leaf that shares its pages serializes as
    # it did before the field existed.
    if leaf.request_private:
        fields["request_private"] = True
    if leaf.replayed_window:
        fields["replayed_window"] = True
    if leaf.sparse_offload:
        fields["sparse_offload"] = True
    return fields


def _serialize_quantization(
    quantization: KVCacheQuantization | None,
) -> ArtifactType:
    if quantization is None:
        return None
    return {
        "scale_dtype": quantization.scale_dtype.name,
        "quantization_granularity": quantization.quantization_granularity,
        "fp8_tail_dim": quantization.fp8_tail_dim,
    }


def _serialize_context_parallel(
    context_parallel: ContextParallel | None,
) -> ArtifactType:
    if context_parallel is None:
        return None
    return {
        "degree": context_parallel.degree,
        "interleave": context_parallel.interleave,
    }


def _int(value: ArtifactType) -> int:
    return expect(value, int)


def _bool(value: ArtifactType) -> bool:
    return expect(value, bool)


def _str(value: ArtifactType) -> str:
    return expect(value, str)


def _dtype(value: ArtifactType) -> DType:
    name = expect(value, str)
    try:
        return DType[name]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}") from None


def _tuple(
    decoder: Callable[[ArtifactType], _T],
) -> Callable[[ArtifactType], tuple[_T, ...]]:
    return lambda value: tuple(decoder(item) for item in expect(value, list))


_MHA_KINDS: dict[str, type[MHAKVCache]] = {
    cls.kind: cls for cls in (MHAKVCache, MSAKVCache, MSAIndexKVCache)
}


def _cache(value: ArtifactType) -> KVCache:
    obj = dict(expect(value, dict))
    kind = expect(obj.pop("kind"), str)
    if (cls := _MHA_KINDS.get(kind)) is not None:
        return _mha(obj, cls)
    if kind == MLAKVCache.kind:
        return _mla(obj)
    if kind == RecurrentStateCache.kind:
        obj = decode_object(obj, RecurrentStateCache)
        return RecurrentStateCache(
            name=_str(obj["name"]),
            regions=_tuple(_region)(obj["regions"]),
            leaves=_tuple(_leaf)(obj["leaves"]),
            checkpoint_slots=_int(obj["checkpoint_slots"]),
        )
    raise ValueError(f"unknown cache kind {kind!r}")


def _mha(value: dict[str, ArtifactType], cls: type[MHAKVCache]) -> MHAKVCache:
    _check_mha_geometry(cls.kind, value)
    obj = decode_object(value, cls)
    return cls(
        name=_str(obj["name"]),
        dtype=_dtype(obj["dtype"]),
        num_layers=_int(obj["num_layers"]),
        n_kv_heads=_int(obj["n_kv_heads"]),
        num_q_heads=decode_optional(_int)(obj.get("num_q_heads")),
        attention_mask_window=decode_optional(_int)(
            obj.get("attention_mask_window")
        ),
        head_dim=_int(obj["head_dim"]),
        v_head_dim=decode_optional(_int)(obj["v_head_dim"]),
        window_size=decode_optional(_int)(obj["window_size"]),
        allow_kv_head_replication=_bool(obj["allow_kv_head_replication"]),
        slots_per_page=_int(obj["slots_per_page"]),
        stride_alignment=decode_optional(_int)(obj["stride_alignment"]),
        scratch=_bool(obj["scratch"]),
        kvcache_quant_config=decode_optional(_quantization)(
            obj["kvcache_quant_config"]
        ),
        speculative_method=decode_optional(_str)(obj["speculative_method"]),
        num_draft_tokens=_int(obj["num_draft_tokens"]),
        leaves=_tuple(_leaf)(obj["leaves"]),
        # An artifact exported before the field reads as unsplit.
        context_parallel=decode_optional(_context_parallel)(
            obj["context_parallel"]
        ),
        dispatch=decode_optional(_dispatch)(obj["dispatch"]),
        held_layers=decode_optional(_int)(obj.get("held_layers")),
    )


def _mla(value: dict[str, ArtifactType]) -> MLAKVCache:
    obj = decode_object(value, MLAKVCache)
    return MLAKVCache(
        name=_str(obj["name"]),
        dtype=_dtype(obj["dtype"]),
        num_layers=_int(obj["num_layers"]),
        num_q_heads=_int(obj["num_q_heads"]),
        head_dim=_int(obj["head_dim"]),
        v_head_dim=decode_optional(_int)(obj["v_head_dim"]),
        window_size=decode_optional(_int)(obj["window_size"]),
        slots_per_page=_int(obj["slots_per_page"]),
        sparse_indices_stride=decode_optional(_int)(
            obj["sparse_indices_stride"]
        ),
        stride_alignment=decode_optional(_int)(obj["stride_alignment"]),
        scratch=_bool(obj["scratch"]),
        kvcache_quant_config=decode_optional(_quantization)(
            obj["kvcache_quant_config"]
        ),
        speculative_method=decode_optional(_str)(obj["speculative_method"]),
        num_draft_tokens=_int(obj["num_draft_tokens"]),
        leaves=_tuple(_leaf)(obj["leaves"]),
        sparse_kv_form=decode_optional(_sparse_kv_form)(obj["sparse_kv_form"]),
        context_parallel=decode_optional(_context_parallel)(
            obj["context_parallel"]
        ),
        dispatch=decode_optional(_dispatch)(obj["dispatch"]),
        held_layers=decode_optional(_int)(obj.get("held_layers")),
    )


def _dispatch(value: ArtifactType) -> CacheDispatch:
    obj = dict(expect(value, dict))
    if unknown := sorted(set(obj) - {"kind", "flags", *_DISPATCH_INT_FIELDS}):
        raise ValueError(f"unknown fields {unknown}")
    return CacheDispatch(
        kind=_str(obj["kind"]),
        flags=_int(obj.get("flags", 0)),
        **{
            name: _int(obj[name])
            for name in _DISPATCH_INT_FIELDS
            if name in obj
        },
    )


def _sparse_kv_form(value: ArtifactType) -> SparseKVForm:
    match _str(value):
        case "plain":
            return "plain"
        case "scaled_fp8":
            return "scaled_fp8"
        case "nvfp4":
            return "nvfp4"
        case other:
            raise ValueError(f"unknown sparse kv form {other!r}")


def _region(value: ArtifactType) -> StateRegion:
    obj = decode_object(value, StateRegion)
    return StateRegion(
        leaf_id=_str(obj["leaf_id"]),
        num_layers=_int(obj["num_layers"]),
        row_shape=_tuple(_int)(obj["row_shape"]),
        dtype=_dtype(obj["dtype"]),
        scratch=_bool(obj["scratch"]),
        checkpoint=_checkpoint(obj["checkpoint"]),
        held_layers=decode_optional(_int)(obj.get("held_layers")),
    )


def _checkpoint(value: ArtifactType) -> RegionCheckpoint:
    if value == "none":
        return CheckpointNone()
    if value == "empty_at_page_boundary":
        return CheckpointEmptyAtPageBoundary()
    obj = expect(value, dict)
    if set(obj) != {"written"}:
        raise ValueError(f"unknown region checkpoint {value!r}")
    written = decode_object(obj["written"], CheckpointWritten)
    return CheckpointWritten(granularity=_int(written["granularity"]))


def _leaf(value: ArtifactType) -> KVPoolLeaf:
    obj = decode_object(value, KVPoolLeaf)
    group = _str(obj["group"])
    if group not in POOL_GROUPS:
        raise ValueError(f"unknown pool group {group!r}")
    return KVPoolLeaf(
        leaf_id=_str(obj["leaf_id"]),
        group=group,
        window_size=decode_optional(_int)(obj["window_size"]),
        bytes_per_page=_int(obj["bytes_per_page"]),
        stride_alignment=decode_optional(_int)(obj["stride_alignment"]),
        request_private=_bool(obj.get("request_private", False)),
        replayed_window=_bool(obj.get("replayed_window", False)),
        sparse_offload=_bool(obj.get("sparse_offload", False)),
    )


def _quantization(value: ArtifactType) -> KVCacheQuantization:
    obj = decode_object(value, KVCacheQuantization)
    return KVCacheQuantization(
        scale_dtype=_dtype(obj["scale_dtype"]),
        quantization_granularity=_int(obj["quantization_granularity"]),
        fp8_tail_dim=_int(obj["fp8_tail_dim"]),
    )


def _context_parallel(value: ArtifactType) -> ContextParallel:
    obj = decode_object(value, ContextParallel)
    return ContextParallel(
        degree=_int(obj["degree"]), interleave=_int(obj["interleave"])
    )
