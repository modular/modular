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
"""GLM-5.3-Flash's hybrid schedule, cache tree and checkpoint-bound sizing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

from max.dtype import DType
from max.graph import DeviceRef
from max.nn._graph_ops.state_space.kimi_delta import (
    amd_kda_chunk_eligible,
    kda_gate_mode,
    kda_sm100_checkpoints_servable,
)
from max.nn.kv_cache.cache_params import (
    CacheLeafParamInterface,
    KVCacheParamInterface,
    KVCacheQuantizationConfig,
    MLAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
    recurrent_leaf,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.pipeline_stage import PipelineStage
from transformers import PreTrainedConfig

from .layers.indexer_inputs import indexer_selection_width
from .ring import ring_len_for_window
from .state_cache import (
    INDEXER_CACHE_KEY,
    KDA_CHECKPOINT_GRANULARITY,
    KDA_CHECKPOINT_SLOTS,
    MLA_CACHE_KEY,
    STATE_CACHE_KEY,
    TAIL_RING_DTYPE,
    TAIL_RING_LEAF_ID,
    state_regions,
    with_verify_ring,
)

__all__ = [
    "LINEAR_ATTENTION",
    "MLA_KERNEL_LATENT_WIDTH",
    "SPARSE_ATTENTION",
    "construct_kv_params",
    "declared_compute_dtype",
    "declared_kda_dims",
    "declared_state_dtype",
    "get_num_layers",
    "get_text_config",
    "layer_indices",
    "linear_attn_field",
    "recurrent_state_bytes",
    "resolve_layer_types",
    "sparse_cache_indices",
    "stage_layer_types",
    "stage_slots",
]


#: ``layer_types`` value for a KDA linear-attention layer.
LINEAR_ATTENTION = "linear_attention"


#: ``layer_types`` value for a sparse-MLA + DSA-indexer layer.
SPARSE_ATTENTION = "deepseek_sparse_attention"


# TODO(KERN-3520): Pad to this width until we have kernel support for 512.
MLA_KERNEL_LATENT_WIDTH = 576


def _resolve_mla_latent_width(text_config: PreTrainedConfig) -> int:
    native = text_config.kv_lora_rank + text_config.qk_rope_head_dim
    return max(native, MLA_KERNEL_LATENT_WIDTH)


_POOL_DTYPE_MAP = {"bfloat16": DType.bfloat16, "float32": DType.float32}
"""Storage dtypes ``--state-pool-dtype`` accepts."""


class _KdaDims(NamedTuple):
    """The KDA dimensions that size both the layers and the state pools."""

    num_heads: int
    head_dim: int
    conv_kernel_dim: int


def layer_indices(layer_types: Sequence[str], kind: str) -> tuple[int, ...]:
    """Returns the indices of the layers of type ``kind``."""
    return tuple(i for i, t in enumerate(layer_types) if t == kind)


def sparse_cache_indices(
    layer_types: Sequence[str], target_layers: Sequence[int]
) -> tuple[int, ...]:
    """Returns each target layer's slot in the sparse-family caches.

    Only the sparse-MLA layers hold a KV cache, so a drafter's model-layer
    index resolves to its ordinal among them
    (``Glm5NextTextModel.run_layers`` addresses its layers the same way).

    Raises:
        ValueError: If a target layer is out of range or not a
            sparse-attention layer.
    """
    sparse = layer_indices(layer_types, SPARSE_ATTENTION)
    indices = []
    for layer in target_layers:
        if not 0 <= layer < len(layer_types):
            raise ValueError(
                f"no layer {layer} in a {len(layer_types)}-layer schedule"
            )
        if layer_types[layer] != SPARSE_ATTENTION:
            raise ValueError(
                f"layer {layer} is a {layer_types[layer]} layer, not a"
                f" sparse-attention layer, so it holds no cache slot"
            )
        indices.append(sparse.index(layer))
    return tuple(indices)


def stage_layer_types(
    layer_types: Sequence[str], stage: PipelineStage | None
) -> list[str]:
    """Returns the schedule of the layers one pipeline stage builds.

    The whole schedule without a stage.
    """
    if stage is None:
        return list(layer_types)
    return [layer_types[i] for i in stage.layers]


def stage_slots(
    layer_types: Sequence[str],
    kind: str,
    stage: PipelineStage | None,
    *,
    extra_last: int = 0,
) -> int:
    """Returns how many ``kind`` layers a stage's caches hold slots for.

    The stages of a pipeline share one KV pool, which needs the same bytes
    per request in every leaf on every stage. So every stage holds the
    widest stage's count of ``kind`` layers, and a stage with fewer leaves
    its spare slots unused. Without a stage, the whole schedule's count.

    Args:
        layer_types: The whole decoder's schedule.
        kind: :data:`LINEAR_ATTENTION` or :data:`SPARSE_ATTENTION`.
        stage: The stage the config builds, or ``None`` for the whole model.
        extra_last: Slots the last stage holds past its layers: the MTP
            layer's, which is itself a sparse-MLA layer.

    Raises:
        ValueError: If the stage does not carry the whole partition.
    """
    if stage is None or stage.num_stages == 1:
        return len(layer_indices(layer_types, kind)) + extra_last
    counts = [
        sum(1 for i in layers if layer_types[i] == kind)
        for layers in stage.stage_ranges
    ]
    return max(max(counts), counts[-1] + extra_last)


def stage_held(
    layer_types: Sequence[str],
    kind: str,
    stage: PipelineStage | None,
    *,
    extra_last: int = 0,
) -> int | None:
    """Returns how many of a stage's :func:`stage_slots` hold ``kind`` layers.

    A stage holds its own ``kind`` layers in its first slots, and the last
    stage holds the MTP layer's after them. An engine handing a stage's
    layers to a whole decoder reads the count, since the slots alone pad to
    the widest stage's.

    Args:
        layer_types: The whole decoder's schedule.
        kind: :data:`LINEAR_ATTENTION` or :data:`SPARSE_ATTENTION`.
        stage: The stage the config builds, or ``None`` for the whole model.
        extra_last: As for :func:`stage_slots`.

    Returns:
        The count on a stage of two or more, else ``None``: every slot of a
        whole decoder holds a layer.
    """
    if stage is None or stage.num_stages == 1:
        return None
    held = sum(1 for i in stage.layers if layer_types[i] == kind)
    return held + extra_last if stage.is_last else held


def recurrent_state_bytes(
    kv_params: KVCacheParamInterface, num_devices: int
) -> int:
    """Returns the bytes one request's recurrent state occupies.

    The total is summed over ``num_devices``, read off the leaf the cache
    declares.
    """
    state = recurrent_leaf(kv_params)
    if state is None:
        return 0
    return state.bytes_per_state * num_devices


def get_text_config(huggingface_config: PreTrainedConfig) -> PreTrainedConfig:
    """Extracts the text sub-config, tolerating a flat text-only config."""
    return getattr(huggingface_config, "text_config", huggingface_config)


def resolve_layer_types(text_config: PreTrainedConfig) -> list[str]:
    """Returns the per-layer attention family list.

    Prefers the checkpoint's explicit ``layer_types``. Falls back to
    ``linear_attn_config.full_attn_layers``, then to the period-4 rule the
    family uses (sparse where ``idx % 4 == 3``).
    """
    layer_types = getattr(text_config, "layer_types", None)
    if layer_types:
        return list(layer_types)

    num_layers = text_config.num_hidden_layers
    linear_attn_config = getattr(text_config, "linear_attn_config", None) or {}
    if not isinstance(linear_attn_config, Mapping):
        linear_attn_config = vars(linear_attn_config)
    full_attn_layers = linear_attn_config.get("full_attn_layers")
    if full_attn_layers:
        full = set(full_attn_layers)
        return [
            SPARSE_ATTENTION if i in full else LINEAR_ATTENTION
            for i in range(num_layers)
        ]
    return [
        SPARSE_ATTENTION if (i % 4) == 3 else LINEAR_ATTENTION
        for i in range(num_layers)
    ]


_DECLARED_DTYPES = {
    "bfloat16": DType.bfloat16,
    "float16": DType.float16,
    "float32": DType.float32,
}


def declared_compute_dtype(text_config: PreTrainedConfig) -> DType | None:
    """The dtype the checkpoint declares for its unquantized tensors."""
    for attr in ("dtype", "torch_dtype"):
        declared = getattr(text_config, attr, None)
        if isinstance(declared, str) and declared in _DECLARED_DTYPES:
            return _DECLARED_DTYPES[declared]
    return None


def declared_state_dtype(kv_cache_config: KVCacheConfig) -> DType:
    """Returns :attr:`state_dtype` as far as it is knowable pre-``finalize``.

    The state leaves are declared before a quantization scheme resolves,
    and ``cache_dtype`` is not a stand-in: ``--kv-cache-format`` may put
    the MLA latent in fp8 while the KDA pools stay float32.

    Raises:
        ValueError: If ``--state-pool-dtype`` names a dtype the pools
            cannot be stored in.
    """
    override = kv_cache_config.state_pool_dtype
    if override is None:
        return DType.float32
    if override not in _POOL_DTYPE_MAP:
        raise ValueError(
            "state_pool_dtype must be 'bfloat16' or 'float32', got "
            f"{override!r}"
        )
    return _POOL_DTYPE_MAP[override]


def declared_kda_dims(text_config: PreTrainedConfig) -> _KdaDims:
    """Returns the KDA dimensions, keyed by the names HF's config uses.

    The state leaves are declared before an instance exists, so the pools
    cannot read these off :class:`Glm5NextConfig`. Both readers go through
    here instead: sizing the pools off one set of names and the layers off
    another is not a shape error, just a mis-sized pool.
    """
    read = linear_attn_field
    return _KdaDims(
        num_heads=read(text_config, "num_heads", 64),
        head_dim=read(text_config, "head_dim", 128),
        conv_kernel_dim=read(text_config, "short_conv_kernel_size", 4),
    )


def kda_in_forward_checkpoints(
    text_config: PreTrainedConfig,
    kv_cache_config: KVCacheConfig,
    num_devices: int,
    page_size: int,
    staged: bool,
    speculative: bool,
) -> bool:
    """Returns whether the KDA layers write prompt checkpoints in the forward.

    Every path a prompt row can take must write them, or the layer raises at
    graph build. Both need a float32 pool and the ``"safe"`` gate, and land
    checkpoints at multiples of their chunk. The SM100 prefill writes them
    at the head counts it is built for, a verify's prompt rows included;
    the fused fallback it runs at any other count writes none, so those
    layouts keep the engine's cut. The gfx950 chunk pipeline writes them at
    any head count, but a speculative graph sends a draft-free prefill
    through the verify conv, which takes none, so only a non-speculative
    graph checkpoints there. The engine lands checkpoints on page
    boundaries. A pipeline stage takes none, since the engine stamps no
    in-forward checkpoint across stages.

    Args:
        text_config: The model's text config.
        kv_cache_config: The KV cache config, for the state pool dtype.
        num_devices: Devices one replica splits the heads across.
        page_size: Tokens per KV page.
        staged: Whether this export is one pipeline stage.
        speculative: Whether the graph verifies drafts.
    """
    kda_dims = declared_kda_dims(text_config)
    gate_mode = kda_gate_mode(
        linear_attn_field(text_config, "gate_lower_bound", -5.0)
    )
    pool_dtype = declared_state_dtype(kv_cache_config)
    return (
        not staged
        and page_size % KDA_CHECKPOINT_GRANULARITY == 0
        and gate_mode == "safe"
        and pool_dtype == DType.float32
        and (
            kda_sm100_checkpoints_servable(
                kda_dims.num_heads // num_devices, kda_dims.head_dim
            )
            or (
                not speculative
                and amd_kda_chunk_eligible(
                    kda_dims.head_dim, gate_mode, pool_dtype
                )
            )
        )
    )


def linear_attn_field(
    text_config: PreTrainedConfig, name: str, default: Any
) -> Any:
    """Reads one field out of the nested ``linear_attn_config``."""
    linear_attn_config = getattr(text_config, "linear_attn_config", None) or {}
    if not isinstance(linear_attn_config, Mapping):
        linear_attn_config = vars(linear_attn_config)
    return linear_attn_config.get(name, default)


def get_num_layers(huggingface_config: PreTrainedConfig) -> int:
    """The text config's hidden layer count."""
    text_config = get_text_config(huggingface_config)
    return text_config.num_hidden_layers


def construct_kv_params(
    huggingface_config: PreTrainedConfig,
    pipeline_config: PipelineConfig,
    devices: list[DeviceRef],
    kv_cache_config: KVCacheConfig,
    cache_dtype: DType,
) -> KVCacheParamInterface:
    """Builds the MLA, indexer and recurrent-state children of the cache.

    The graph's input types are built from these params, so a state
    derived any later cannot appear among them.
    """
    text_config = get_text_config(huggingface_config)
    layer_types = resolve_layer_types(text_config)
    if SPARSE_ATTENTION not in layer_types:
        raise ValueError(
            "GLM-5.3-Flash needs at least one sparse-attention layer; "
            f"layer_types resolved to {len(layer_types)} entries with none."
        )
    num_draft_layers = 0
    # The MTP layer's row is added only when the checkpoint's
    # own MTP layer is the drafter; an external drafter owns
    # no KV group, so the pools stay at the target's own
    # layer count.
    if pipeline_config.speculative and pipeline_config.draft_model is None:
        num_draft_layers = getattr(text_config, "num_nextn_predict_layers", 1)
        if num_draft_layers == 0:
            raise ValueError(
                "GLM-5.3-Flash speculates with the MTP layer its "
                "checkpoint ships, but this checkpoint declares none "
                "(num_nextn_predict_layers is 0)."
            )
    # A pipeline stage's caches hold only its own layers, padded to the
    # widest stage's. The MTP draft layer is itself sparse MLA and owns a
    # latent, on the last stage; a stage built without the speculative
    # config learns the slot from the partition.
    stage = getattr(pipeline_config.model, "pipeline_stage", None)
    if not isinstance(stage, PipelineStage):
        stage = None
    num_cached_layers = stage_slots(
        layer_types,
        SPARSE_ATTENTION,
        stage,
        extra_last=max(num_draft_layers, stage.draft_slots if stage else 0),
    )

    speculative_method = None
    num_draft_tokens = 0
    if pipeline_config.speculative:
        speculative_method = pipeline_config.speculative.speculative_method
        num_draft_tokens = (
            pipeline_config.speculative.num_speculative_tokens or 0
        )

    mla_quant_config = None
    # An int8 scale dtype declares no scales: the FP8 latent is unit-scale.
    if cache_dtype in (DType.float8_e4m3fn, DType.float8_e4m3fnuz):
        mla_quant_config = KVCacheQuantizationConfig(
            scale_dtype=DType.int8, quantization_granularity=32
        )

    # NoPE: the latent is `kv_lora_rank` wide with no rotary tail, but the
    # SM100 kernels comptime-assert 576, so it is stored padded. See
    # the config's ``mla_latent_pad_to``.
    latent_width = _resolve_mla_latent_width(text_config)
    mla_kv_params = kv_cache_config.to_params(
        dtype=cache_dtype,
        n_kv_heads=1,
        head_dim=latent_width,
        num_layers=num_cached_layers,
        devices=devices,
        data_parallel_degree=pipeline_config.model.data_parallel_degree,
        is_mla=True,
        num_q_heads=text_config.num_attention_heads,
        kvcache_quant_config=mla_quant_config,
        speculative_method=speculative_method,
        num_draft_tokens=num_draft_tokens,
    )
    index_kpool = getattr(text_config, "index_kpool", 4)
    # Each token attends the indexer's selection, k-pool tail included.
    assert isinstance(mla_kv_params, MLAKVCacheParams)
    mla_kv_params = replace(
        mla_kv_params,
        sparse_indices_stride=indexer_selection_width(
            text_config.index_topk,
            index_kpool,
            getattr(text_config, "index_kpool_always_select_tail", True),
        ),
        # The sparse decode passes per-token top-k lengths.
        sparse_fixed_topk=False,
    )

    # The indexer's K cache holds one *pooled* key per `index_kpool` tokens.
    pooled_head_dim, remainder = divmod(text_config.index_head_dim, index_kpool)
    if remainder:
        raise ValueError(
            f"index_head_dim ({text_config.index_head_dim}) must be "
            f"divisible by index_kpool ({index_kpool}) to declare the "
            "pooled key cache."
        )
    if mla_kv_params.page_size % index_kpool != 0:
        raise ValueError(
            f"kv_cache_page_size ({mla_kv_params.page_size}) must be a "
            f"multiple of index_kpool ({index_kpool}): a page that ends "
            "mid-pool would split a pooled key across two pages, and every "
            "leaf of the multi-cache shares one page table."
        )
    indexer_kv_params = kv_cache_config.to_params(
        dtype=DType.float8_e4m3fn,
        n_kv_heads=1,
        head_dim=pooled_head_dim,
        num_layers=mla_kv_params.num_layers,
        devices=devices,
        data_parallel_degree=pipeline_config.model.data_parallel_degree,
        is_mla=True,
        num_q_heads=text_config.num_attention_heads,
        kvcache_quant_config=KVCacheQuantizationConfig(
            scale_dtype=DType.float32,
            quantization_granularity=pooled_head_dim,
        ),
        speculative_method=speculative_method,
        num_draft_tokens=num_draft_tokens,
    )
    assert isinstance(indexer_kv_params, MLAKVCacheParams)
    indexer_kv_params = indexer_kv_params.joining_sparse_dispatch_of(
        mla_kv_params
    )
    # A stage records the slots that hold its own layers, which a hand-off
    # to a whole decoder maps; the MTP layer's slot follows the last stage's.
    held_sparse = stage_held(
        layer_types,
        SPARSE_ATTENTION,
        stage,
        extra_last=max(num_draft_layers, stage.draft_slots if stage else 0),
    )
    held_linear = stage_held(layer_types, LINEAR_ATTENTION, stage)
    if held_sparse is not None:
        mla_kv_params = replace(mla_kv_params, held_layers=held_sparse)
        indexer_kv_params = replace(indexer_kv_params, held_layers=held_sparse)
    children: dict[str, CacheLeafParamInterface] = {
        MLA_CACHE_KEY: mla_kv_params,
        INDEXER_CACHE_KEY: indexer_kv_params,
    }
    num_kda_layers = stage_slots(layer_types, LINEAR_ATTENTION, stage)
    if num_kda_layers:
        kda_dims = declared_kda_dims(text_config)
        # Each replica splits the heads over its own devices: all of them
        # under tensor parallelism, one under data parallelism.
        num_head_devices = len(devices) // max(
            1, pipeline_config.model.data_parallel_degree
        )
        in_forward = kda_in_forward_checkpoints(
            text_config,
            kv_cache_config,
            num_head_devices,
            mla_kv_params.page_size,
            staged=stage is not None,
            speculative=bool(pipeline_config.speculative),
        )
        # A leaf of zero bytes would be a page the pool cannot tile, so a
        # checkpoint with no KDA layers gets the attention children alone.
        children[STATE_CACHE_KEY] = RecurrentStateParams(
            regions=state_regions(
                num_kda_layers=num_kda_layers,
                num_heads=kda_dims.num_heads,
                head_dim=kda_dims.head_dim,
                conv_kernel_dim=kda_dims.conv_kernel_dim,
                # One ring per indexer, so the ring's layer set is the
                # indexer cache's own -- which includes the MTP draft
                # layer, itself a sparse-MLA layer with an indexer.
                num_sparse_layers=indexer_kv_params.num_layers,
                index_kpool=index_kpool,
                index_head_dim=text_config.index_head_dim,
                dtype=declared_state_dtype(kv_cache_config),
                num_devices=num_head_devices,
                in_forward_checkpoints=in_forward,
                # Not `cache_dtype`, which `--kv-cache-format` overrides
                # while the indexer keys stay in the compute dtype.
                tail_ring_dtype=DType.float16
                if declared_compute_dtype(text_config) == DType.float16
                else TAIL_RING_DTYPE,
            ),
            devices=mla_kv_params.devices,
            data_parallel_degree=mla_kv_params.data_parallel_degree,
            checkpoint_slots=KDA_CHECKPOINT_SLOTS if in_forward else 0,
        )
        if held_linear is not None:
            # The tail ring has a row per sparse layer, the KDA leaves one
            # per KDA layer. The verify ring is never handed off.
            state = children[STATE_CACHE_KEY]
            assert isinstance(state, RecurrentStateParams)
            children[STATE_CACHE_KEY] = replace(
                state,
                regions=tuple(
                    replace(
                        region,
                        held_layers=held_sparse
                        if region.leaf_id == TAIL_RING_LEAF_ID
                        else held_linear,
                    )
                    for region in state.regions
                ),
            )
        if pipeline_config.speculative:
            # A speculative verify records its window's KDA updates in
            # this scratch leaf, which the rollback folds once acceptance
            # is known.
            state = children[STATE_CACHE_KEY]
            assert isinstance(state, RecurrentStateParams)
            children[STATE_CACHE_KEY] = replace(
                state,
                regions=with_verify_ring(
                    state.regions,
                    ring_len_for_window(
                        1 + pipeline_config.speculative.draft_width
                    ),
                ),
            )
    return MultiKVCacheParams.from_params(children)
