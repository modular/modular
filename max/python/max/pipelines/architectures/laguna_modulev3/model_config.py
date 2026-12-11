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
"""Config for the Laguna ModuleV3 decoder.

Reads every Laguna-specific HuggingFace field the decoder consumes: per-layer
attention shape and type, per-layer MLP type, the RoPE tables, sigmoid MoE
routing, shared-expert sizing and the softplus attention-output gate. Which
layers are NVFP4 is read off the checkpoint at finalize.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import (
    KVCacheParams,
    KVCacheQuantizationConfig,
    MultiKVCacheParams,
)
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.nn.quant_config import QuantConfig
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import (
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
    parse_quant_config,
)
from max.pipelines.lib.config.model_config import select_quantization_encoding
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
    ModelOutputConfig,
)
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from max.pipelines.weights.quant import (
    apply_fused_kernel_flags,
    build_modelopt_nvfp4_config,
)
from transformers import AutoConfig
from typing_extensions import Self

MODULEV3_PREFIX = "language_model."
"""The segment the decoder's module tree nests every weight under."""

_UNQUANTIZED_DTYPES = (DType.bfloat16, DType.float16, DType.float32)

# A layer's routed experts are packed NVFP4 iff they ship per-group block
# scales.
_EXPERT_BLOCK_SCALE = re.compile(
    r"layers\.(\d+)\.mlp\.experts\.\d+\.(?:gate|up|down)_proj\.weight_scale"
)

# The two other tensors an NVFP4 projection needs beside its block scales,
# the compressed-tensors global scales every Laguna checkpoint stores.
_NVFP4_SCALE_SIBLINGS = ("weight_global_scale", "input_global_scale")


@dataclass(frozen=True)
class LagunaLayerSchedule:
    """Per-layer attention and MLP shape read off a Laguna HuggingFace config.

    Laguna varies attention type, query-head count, MLP type and RoPE table
    from one layer to the next. Resolving all of it once, here, keeps the graph
    code from re-deriving it -- differently each time -- out of raw HF fields.
    """

    layer_types: tuple[str, ...]
    """``"full_attention"`` or ``"sliding_attention"``, one entry per layer."""

    num_heads_per_layer: tuple[int, ...]
    """Query-head count per layer. KV heads stay uniform across layers."""

    mlp_layer_types: tuple[str, ...]
    """``"dense"`` or ``"sparse"``, one entry per layer."""

    gating_mode: str
    """``"per-element"`` (``g_proj`` emits ``heads * head_dim``) or
    ``"per-head"`` (``g_proj`` emits ``heads``). Uniform across layers; a
    ``gating_types`` list that disagrees is rejected rather than reconciled."""

    sliding_window: int | None
    """Window shared by every sliding layer, ``None`` when the model has none.
    Never inferred from the config's ``sliding_window`` field alone: the
    transformers config defaults it to 512 even for all-full-attention models,
    so ``layer_types`` is the only trustworthy discriminator."""

    full_rope: Mapping[str, Any]
    """RoPE table for full-attention layers."""

    sliding_rope: Mapping[str, Any] | None
    """RoPE table for sliding layers, ``None`` when the model has none."""


def read_layer_schedule(huggingface_config: AutoConfig) -> LagunaLayerSchedule:
    """Reads the per-layer schedule out of a Laguna HuggingFace config.

    Every list defaults to the uniform, all-full-attention shape that
    ``poolside/Laguna-M.1-NVFP4`` has. Anything the architecture cannot
    represent -- a list of the wrong length, a missing attention gate,
    per-layer mixed gating, sliding layers with no window, scaled RoPE on a
    sliding layer -- raises rather than silently resolving to a different
    model.

    Args:
        huggingface_config: The HuggingFace model configuration.

    Returns:
        The resolved per-layer schedule.

    Raises:
        ValueError: If the config describes a Laguna variant the
            architecture does not implement.
    """
    num_layers = int(huggingface_config.num_hidden_layers)

    layer_types = list(
        getattr(huggingface_config, "layer_types", None)
        or ["full_attention"] * num_layers
    )
    if len(layer_types) != num_layers:
        raise ValueError(
            f"Laguna layer_types has {len(layer_types)} entries but the "
            f"model has {num_layers} layers."
        )
    # These two strings key the KV tree's children, so an unrecognised one
    # would silently address the wrong cache leaf.
    unknown_types = set(layer_types) - {"full_attention", "sliding_attention"}
    if unknown_types:
        raise ValueError(
            f"Laguna layer_types contains unsupported attention types "
            f"{sorted(unknown_types)}; only 'full_attention' and "
            "'sliding_attention' are supported."
        )

    num_heads_per_layer = list(
        getattr(huggingface_config, "num_attention_heads_per_layer", None)
        or [huggingface_config.num_attention_heads] * num_layers
    )
    if len(num_heads_per_layer) != num_layers:
        raise ValueError(
            f"Laguna num_attention_heads_per_layer has "
            f"{len(num_heads_per_layer)} entries but the model has "
            f"{num_layers} layers."
        )
    num_key_value_heads = huggingface_config.num_key_value_heads
    for layer_idx, heads in enumerate(num_heads_per_layer):
        if heads <= 0 or heads % num_key_value_heads != 0:
            raise ValueError(
                f"Laguna layer {layer_idx} has {heads} query heads, which "
                f"is not a positive multiple of num_key_value_heads "
                f"({num_key_value_heads})."
            )

    mlp_layer_types = list(
        getattr(huggingface_config, "mlp_layer_types", None)
        or ["dense"] + ["sparse"] * (num_layers - 1)
    )
    if len(mlp_layer_types) != num_layers:
        raise ValueError(
            f"Laguna mlp_layer_types has {len(mlp_layer_types)} entries "
            f"but the model has {num_layers} layers."
        )
    mlp_only_layers = getattr(huggingface_config, "mlp_only_layers", None)
    if mlp_only_layers is not None:
        dense_layers = {
            i for i, t in enumerate(mlp_layer_types) if t == "dense"
        }
        if set(mlp_only_layers) != dense_layers:
            raise ValueError(
                f"Laguna mlp_only_layers {sorted(mlp_only_layers)} "
                f"disagrees with the dense entries of mlp_layer_types "
                f"{sorted(dense_layers)}."
            )

    gating = getattr(huggingface_config, "gating", True)
    if gating is True or gating == "per-element":
        gating_mode = "per-element"
    elif gating == "per-head":
        gating_mode = "per-head"
    else:
        raise ValueError(
            "Laguna without an attention gate is not supported "
            f"(gating={gating!r})."
        )
    gating_types = getattr(huggingface_config, "gating_types", None)
    if gating_types is not None:
        expected = gating_mode.replace("-", "_")
        disagreeing = {
            t for t in gating_types if str(t).replace("-", "_") != expected
        }
        if disagreeing:
            raise ValueError(
                f"Laguna gating is {gating_mode!r} but gating_types also "
                f"contains {sorted(disagreeing)}. Per-layer mixed gating "
                "is not supported."
            )

    # The transformers config defaults ``sliding_window`` to 512 whether or
    # not the model has sliding layers, and M.1 ships an explicit 0, so the
    # window is only meaningful once ``layer_types`` says it is.
    has_sliding = "sliding_attention" in layer_types
    sliding_window: int | None = None
    if has_sliding:
        window = getattr(huggingface_config, "sliding_window", None)
        if not window:
            raise ValueError(
                "Laguna config declares sliding_attention layers but "
                f"sliding_window is {window!r}."
            )
        sliding_window = int(window)

    rope_parameters = getattr(huggingface_config, "rope_parameters", {}) or {}
    # Laguna keys the RoPE tables by attention type; fall back to the flat
    # dict so a config written in the unnested form still parses.
    full_rope = rope_parameters.get("full_attention", rope_parameters)
    # transformers folds a flat config's rope_scaling into rope_parameters
    # but leaves rope_theta and partial_rotary_factor as top-level scalars.
    # Reading them beats defaulting theta to 10000 and the rotary factor to
    # 1.0, which is silently wrong rather than an error.
    top_level = {}
    for key in ("rope_theta", "partial_rotary_factor"):
        value = getattr(huggingface_config, key, None)
        if key not in full_rope and value is not None:
            top_level[key] = value
    if top_level:
        full_rope = {**full_rope, **top_level}
    _validate_yarn_attention_factor(full_rope)

    sliding_rope: Mapping[str, Any] | None = None
    if has_sliding:
        # The reference reuses the full-attention table when the sliding
        # one is absent.
        sliding_rope = rope_parameters.get("sliding_attention") or full_rope
        sliding_rope_type = sliding_rope.get("rope_type", "default")
        if sliding_rope_type != "default":
            raise ValueError(
                "Laguna supports only default RoPE on sliding-attention "
                f"layers, got {sliding_rope_type!r}."
            )

    return LagunaLayerSchedule(
        layer_types=tuple(layer_types),
        num_heads_per_layer=tuple(int(h) for h in num_heads_per_layer),
        mlp_layer_types=tuple(mlp_layer_types),
        gating_mode=gating_mode,
        sliding_window=sliding_window,
        full_rope=full_rope,
        sliding_rope=sliding_rope,
    )


def _validate_yarn_attention_factor(full_rope: Mapping[str, Any]) -> None:
    """Rejects a YaRN table whose mscale MAX cannot reproduce.

    ``YarnRotaryEmbedding`` hardcodes the YaRN attention scale as
    ``0.1 * ln(factor) + 1`` and has no hook for the config's own
    ``attention_factor``, so a config that disagrees would be scaled wrongly
    with nothing in the logs to say so.

    Raises:
        ValueError: If the table's ``attention_factor`` is not the value MAX
            computes.
    """
    if full_rope.get("rope_type") != "yarn":
        return
    if "attention_factor" not in full_rope:
        return
    attention_factor = float(full_rope["attention_factor"])
    expected = 0.1 * math.log(float(full_rope["factor"])) + 1.0
    if abs(attention_factor - expected) > 1e-6:
        raise ValueError(
            f"Laguna YaRN attention_factor is {attention_factor}, but MAX "
            f"computes the mscale as 0.1*ln(factor)+1 = {expected} and "
            "cannot be told otherwise."
        )


def _hybrid_kv_params(
    schedule: LagunaLayerSchedule,
    sliding_window: int,
    pipeline_config: PipelineConfig,
    devices: list[DeviceRef],
    kv_cache_config: KVCacheConfig,
    cache_dtype: DType,
    huggingface_config: AutoConfig,
) -> MultiKVCacheParams:
    """Returns the two-leaf cache, sliding first, then full."""
    speculative = pipeline_config.speculative
    leaves = {}
    for layer_type, window in (
        ("sliding_attention", sliding_window),
        ("full_attention", None),
    ):
        leaves[layer_type] = kv_cache_config.to_params(
            dtype=cache_dtype,
            n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=huggingface_config.head_dim,
            num_layers=schedule.layer_types.count(layer_type),
            devices=devices,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            speculative_method=(
                speculative.speculative_method if speculative else None
            ),
            num_draft_tokens=(
                (speculative.num_speculative_tokens or 0) if speculative else 0
            ),
            window_size=window,
        )
    return MultiKVCacheParams.from_params(leaves)


def _decoder_names(
    state_dict: Mapping[str, WeightData],
) -> dict[str, WeightData]:
    """Returns the checkpoint under the decoder stack's own names."""
    return {
        name.removeprefix(MODULEV3_PREFIX): data
        for name, data in state_dict.items()
    }


def _gamma_dtype(state_dict: Mapping[str, WeightData]) -> DType:
    """Returns the one storage dtype every RMSNorm gamma shares.

    Args:
        state_dict: The checkpoint weights.

    Returns:
        The gammas' dtype, or bfloat16 when the checkpoint has none.

    Raises:
        ValueError: If the gammas disagree, which the single-dtype norm
            modules cannot represent.
    """
    dtypes = {
        data.dtype
        for name, data in state_dict.items()
        if name.endswith("norm.weight")
    }
    if len(dtypes) > 1:
        raise ValueError(
            "Laguna RMSNorm gammas must share one storage dtype, but the "
            f"checkpoint mixes {sorted(str(d) for d in dtypes)}."
        )
    return dtypes.pop() if dtypes else DType.bfloat16


def detect_state_dict_dtypes(
    config: LagunaDecoderConfig, state_dict: Mapping[str, WeightData]
) -> None:
    """Reads the gate, correction-bias, attention and embedding dtypes.

    These are kept higher-precision than the FP4 experts and vary by
    checkpoint, so they are read off the loaded tensors rather than assumed
    to be the compute dtype. Each is uniform across layers. Expert precision
    is not: it varies per layer and is resolved separately into
    ``quant_config.mlp_quantized_layers``.

    Args:
        config: The config to set the dtypes on.
        state_dict: The checkpoint weights, under the decoder stack's names.
    """
    for k, v in state_dict.items():
        if k.endswith("mlp.gate.gate_score.weight"):
            config.gate_dtype = v.dtype
        elif k.endswith("mlp.gate.e_score_correction_bias"):
            config.correction_bias_dtype = v.dtype
        elif k.endswith("self_attn.q_proj.weight"):
            config.attn_dtype = v.dtype
    embed = state_dict.get("embed_tokens.weight")
    if embed is not None:
        config.unquantized_dtype = embed.dtype


def shared_experts_weight_dtype(
    state_dict: Mapping[str, WeightData],
    mlp_layer_types: Sequence[str],
) -> DType | None:
    """Returns the shared experts' storage dtype, or ``None`` if packed.

    Args:
        state_dict: The checkpoint weights, under the decoder stack's names.
        mlp_layer_types: Per-layer ``"dense"`` / ``"sparse"`` MLP types.

    Returns:
        The dtype the shared-expert projections are stored in, or ``None``
        when they are packed NVFP4 like the routed experts.

    Raises:
        ValueError: If the sparse layers disagree.
    """
    dtypes = {
        state_dict[name].dtype
        for i, mlp_type in enumerate(mlp_layer_types)
        if mlp_type == "sparse"
        and (name := f"layers.{i}.mlp.shared_experts.gate_proj.weight")
        in state_dict
    }
    if len(dtypes) > 1:
        raise ValueError(
            "Laguna shared experts must share one precision across layers, "
            f"but the checkpoint mixes {sorted(str(d) for d in dtypes)}."
        )
    if not dtypes:
        return None
    shared_dtype = dtypes.pop()
    # Packed FP4 arrives as uint8; anything else is a real storage dtype
    # that keeps the shared experts out of the quantized path.
    return None if shared_dtype == DType.uint8 else shared_dtype


def resolve_nvfp4_quant_config(
    huggingface_config: AutoConfig,
    config: LagunaDecoderConfig,
    state_dict: Mapping[str, WeightData],
) -> None:
    """Derives which layers are NVFP4 from the weights the checkpoint ships.

    Laguna's compute dtype is bf16 (embeddings, attention, norms, lm_head),
    so ``parse_quant_config`` finds no quantization. The checkpoint is
    compressed-tensors NVFP4, numerically identical to modelopt NVFP4 (group
    size 16, e4m3 per-group scales, fp32 global scales) but written with
    ``re:``-prefixed regex ``ignore`` entries that MAX's fnmatch-glob matcher
    cannot read. So the scope of the quantization comes from the state dict
    instead: a layer's experts are packed iff they ship block scales, the
    only signal that survives a checkpoint mixing precisions across layers.

    Args:
        huggingface_config: The HuggingFace model configuration.
        config: The config to set ``quant_config`` on.
        state_dict: The checkpoint weights, under the decoder stack's names.

    Raises:
        ValueError: If a layer ships block scales without the global scales
            the NVFP4 matmul also needs, or if the sparse layers disagree
            about their shared-expert precision.
    """
    if config.quant_config is not None:
        return

    quantized_layers: set[int] = set()
    for name in state_dict:
        match = _EXPERT_BLOCK_SCALE.fullmatch(name)
        if match is None:
            continue
        quantized_layers.add(int(match.group(1)))
        module = name.removesuffix(".weight_scale")
        missing = [
            sibling
            for sibling in _NVFP4_SCALE_SIBLINGS
            if f"{module}.{sibling}" not in state_dict
        ]
        if missing:
            raise ValueError(
                f"{module} ships NVFP4 block scales but not "
                f"{', '.join(missing)}; the NVFP4 matmul needs all three "
                "to dequantize."
            )

    if not quantized_layers:
        # A plain bf16 checkpoint: every MLP stays unquantized.
        return

    mlp_layer_types = config.mlp_layer_types or (
        ["sparse"] * config.num_hidden_layers
    )
    # A dense layer has no experts to sniff, so its own projections decide.
    quantized_layers.update(
        i
        for i, mlp_type in enumerate(mlp_layer_types)
        if mlp_type == "dense"
        and f"layers.{i}.mlp.gate_proj.weight_scale" in state_dict
    )

    # Attention is in every released Laguna's ignore list; trust the weights
    # rather than the list, since packed attention would have to ship a
    # non-float dtype.
    attn_dtype = config.attn_dtype or config.dtype
    attn_quantized_layers = (
        set()
        if attn_dtype in _UNQUANTIZED_DTYPES
        else set(range(config.num_hidden_layers))
    )

    quant_config = build_modelopt_nvfp4_config(
        huggingface_config,
        state_dict,
        # No resolved config: the per-layer sets below replace what its
        # ignore globs would otherwise decide.
        None,
    )
    config.quant_config = apply_fused_kernel_flags(
        dataclasses.replace(
            quant_config,
            mlp_quantized_layers=quantized_layers,
            attn_quantized_layers=attn_quantized_layers,
            shared_experts_weight_dtype=shared_experts_weight_dtype(
                state_dict, mlp_layer_types
            ),
            embedding_output_dtype=config.unquantized_dtype,
        ),
        state_dict,
    )


@dataclass(kw_only=True)
class LagunaDecoderConfig(ArchConfigWithStoredKVParams, ArchConfigWithKVCache):
    """The config of the registered :class:`~.laguna.Laguna` decoder.

    Single-GPU. Attention type, query-head count, MLP type and RoPE table
    vary per layer (:attr:`layer_schedule`); routing is sigmoid with a
    per-expert correction bias, and every sparse layer adds a shared expert.
    Per-layer precision and the dtypes of the unquantized modules are read
    off the checkpoint by :meth:`finalize`.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float4_e2m1fnx2",
    }

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    vocab_size: int
    max_seq_len: int
    dtype: DType
    """The checkpoint's encoding dtype: the packed FP4 dtype on an NVFP4
    checkpoint, so the unquantized modules use :attr:`unquantized_dtype`."""
    devices: list[DeviceRef]
    kv_params: KVCacheParams | MultiKVCacheParams
    """One flat cache, or the two-leaf sliding/full tree when the model has
    sliding-attention layers."""
    attention_multiplier: float
    use_subgraphs: bool = True
    data_parallel_degree: int = 1
    quantization_encoding: SupportedEncoding | None = None

    # --- MoE ---
    num_local_experts: int = 256
    """Number of routed experts per sparse layer."""

    num_experts_per_tok: int = 8
    """Top-k experts selected per token."""

    moe_intermediate_size: int = 512
    """Per-expert intermediate dim of each routed SwiGLU expert."""

    shared_expert_intermediate_size: int = 512
    """Intermediate dim of the always-on shared expert, whose output is added
    to the routed experts'."""

    moe_routed_scaling_factor: float = 2.5
    """Scalar applied to the routed experts' output before the shared
    expert's is added."""

    moe_router_logit_softcapping: float = 0.0
    """If > 0, router logits pass through ``softcap * tanh(logits/softcap)``
    before the sigmoid. Disabled in every released Laguna checkpoint."""

    norm_topk_prob: bool = True
    """Whether the selected top-k routing weights are normalized to sum to
    1."""

    intermediate_size_dense: int = 8192
    """Intermediate dim of the dense-layer MLPs, distinct from
    :attr:`moe_intermediate_size`."""

    mlp_layer_types: list[str] | None = None
    """Per-layer ``"dense"`` or ``"sparse"`` MLP type."""

    layer_schedule: LagunaLayerSchedule | None = None
    """Per-layer attention type, query heads, MLP type, gating mode and RoPE
    tables."""

    # --- Read off the checkpoint by finalize ---
    correction_bias_dtype: DType | None = None
    """Storage dtype of ``e_score_correction_bias``."""

    gate_dtype: DType | None = None
    """Storage dtype of the routed-expert gate."""

    attn_dtype: DType | None = None
    """Storage dtype of the attention projections."""

    unquantized_dtype: DType = DType.bfloat16
    """Storage dtype of the layers the checkpoint leaves unquantized, read off
    ``embed_tokens.weight``."""

    norm_dtype: DType | None = None
    """The one storage dtype of every RMSNorm gamma."""

    rms_norm_eps: float | None = None
    tie_word_embeddings: bool = False
    quant_config: QuantConfig | None = None
    return_logits: ReturnLogits = ReturnLogits.LAST_TOKEN
    return_hidden_states: ReturnHiddenStates = ReturnHiddenStates.NONE

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
        *,
        allow_kv_head_replication: bool = False,
    ) -> KVCacheParams | MultiKVCacheParams:
        """Constructs the KV cache parameters for a Laguna checkpoint.

        A model whose schedule has sliding layers gets a two-leaf tree --
        ``sliding_attention`` first, then ``full_attention`` -- so the
        sliding layers reserve only their window. A model with no sliding
        layer, ``poolside/Laguna-M.1-NVFP4`` among them, keeps a single flat
        cache.

        Args:
            huggingface_config: The HuggingFace configuration object.
            pipeline_config: The MAX Engine pipeline configuration.
            devices: Devices to use for the KV cache.
            kv_cache_config: Configuration for KV cache.
            cache_dtype: Data type for the cache.
            allow_kv_head_replication: Unused: the decoder runs on one
                device.

        Returns:
            A single ``KVCacheParams``, or the hybrid tree when the model has
            sliding-attention layers.
        """
        del allow_kv_head_replication
        schedule = read_layer_schedule(huggingface_config)
        if schedule.sliding_window is not None:
            return _hybrid_kv_params(
                schedule,
                schedule.sliding_window,
                pipeline_config,
                devices,
                kv_cache_config,
                cache_dtype,
                huggingface_config,
            )

        # FP8 KV cache: experimental and not yet accuracy-validated, opted
        # into with ``--kv-cache-format float8_e4m3fn``. ``scale_dtype=int8``
        # selects the unscaled cast path, so it can degrade quality on long
        # contexts.
        kvcache_quant_config = None
        if cache_dtype in (DType.float8_e4m3fn, DType.float8_e4m3fnuz):
            kvcache_quant_config = KVCacheQuantizationConfig(
                scale_dtype=DType.int8, quantization_granularity=32
            )
        return kv_cache_config.to_params(
            dtype=cache_dtype,
            n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=huggingface_config.head_dim,
            num_layers=int(huggingface_config.num_hidden_layers),
            devices=devices,
            data_parallel_degree=max(
                1, int(pipeline_config.model.data_parallel_degree)
            ),
            kvcache_quant_config=kvcache_quant_config,
        )

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes the config from the pipeline configuration.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            model_config: The model whose HuggingFace config is read;
                defaults to ``pipeline_config.model``.
            max_seq_len: The sequence length the cache was sized for.

        Returns:
            The config, before :meth:`finalize` reads the checkpoint.

        Raises:
            ValueError: If the checkpoint has no HuggingFace config.
        """
        huggingface_config = (
            model_config or pipeline_config.model
        ).huggingface_config
        model = pipeline_config.model
        if huggingface_config is None:
            raise ValueError(
                f"HuggingFace config is required for '{model.model_path}', "
                "but config could not be loaded. Please ensure the model "
                "repository contains a valid config.json file."
            )
        quantization_encoding = select_quantization_encoding(
            model, cls.DEFAULT_ENCODING
        )
        devices = [
            DeviceRef(spec.device_type, spec.id) for spec in model.device_specs
        ]
        schedule = read_layer_schedule(huggingface_config)
        return cls(
            hidden_size=huggingface_config.hidden_size,
            num_attention_heads=huggingface_config.num_attention_heads,
            num_key_value_heads=huggingface_config.num_key_value_heads,
            num_hidden_layers=huggingface_config.num_hidden_layers,
            vocab_size=huggingface_config.vocab_size,
            dtype=supported_encoding_dtype(quantization_encoding),
            devices=devices,
            max_seq_len=max_seq_len,
            kv_params=cls.construct_kv_params(
                huggingface_config=huggingface_config,
                pipeline_config=pipeline_config,
                devices=devices,
                kv_cache_config=model.kv_cache,
                cache_dtype=cache_dtype_for_encoding(
                    quantization_encoding, model.kv_cache.kv_cache_format
                ),
            ),
            attention_multiplier=getattr(
                huggingface_config,
                "attention_multiplier",
                math.sqrt(1.0 / float(huggingface_config.head_dim)),
            ),
            use_subgraphs=model.use_subgraphs,
            data_parallel_degree=model.data_parallel_degree,
            quantization_encoding=quantization_encoding,
            # Laguna names the routed-expert count ``num_experts``.
            num_local_experts=getattr(
                huggingface_config,
                "num_experts",
                getattr(huggingface_config, "num_local_experts", 256),
            ),
            num_experts_per_tok=getattr(
                huggingface_config, "num_experts_per_tok", 8
            ),
            moe_intermediate_size=getattr(
                huggingface_config, "moe_intermediate_size", 512
            ),
            shared_expert_intermediate_size=getattr(
                huggingface_config, "shared_expert_intermediate_size", 512
            ),
            moe_routed_scaling_factor=float(
                getattr(huggingface_config, "moe_routed_scaling_factor", 1.0)
            ),
            moe_router_logit_softcapping=float(
                getattr(huggingface_config, "moe_router_logit_softcapping", 0.0)
            ),
            norm_topk_prob=bool(
                getattr(huggingface_config, "norm_topk_prob", True)
            ),
            intermediate_size_dense=getattr(
                huggingface_config, "intermediate_size", 8192
            ),
            mlp_layer_types=list(schedule.mlp_layer_types),
            layer_schedule=schedule,
        )

    def finalize(
        self,
        huggingface_config: AutoConfig,
        state_dict: Mapping[str, WeightData],
        outputs: ModelOutputConfig,
    ) -> None:
        """Completes the config in place with checkpoint-dependent fields.

        The framework finalizes a copy, so the registered config itself never
        changes.

        Args:
            huggingface_config: The HuggingFace model configuration.
            state_dict: The checkpoint weights under the decoder's names.
            outputs: What the built decoder returns.

        Raises:
            NotImplementedError: If the deployment needs more than one device,
                data parallelism or other than last-token logits outside a
                speculative verify, or the checkpoint's attention weights are
                quantized.
        """
        return_logits = outputs.return_logits
        return_hidden_states = outputs.return_hidden_states
        if len(self.devices) != 1:
            raise NotImplementedError(
                "Laguna on ModuleV3 runs on a single GPU; got "
                f"{len(self.devices)} devices."
            )
        # A speculative verify scores every row it checks, and is the only
        # build that taps layers.
        if return_logits != ReturnLogits.LAST_TOKEN and not (
            return_logits == ReturnLogits.VARIABLE
            and return_hidden_states == ReturnHiddenStates.SELECTED_LAYERS
        ):
            raise NotImplementedError(
                "Laguna on ModuleV3 returns last-token logits, or variable"
                " logits for a speculative verify; got "
                f"{return_logits}."
            )
        if self.data_parallel_degree > 1:
            raise NotImplementedError(
                "Laguna on ModuleV3 does not support data parallelism."
            )
        checkpoint = _decoder_names(state_dict)
        self.quant_config = parse_quant_config(
            huggingface_config, checkpoint, self.dtype
        )
        if "tie_word_embeddings" in huggingface_config:
            self.tie_word_embeddings = huggingface_config.tie_word_embeddings
        else:
            self.tie_word_embeddings = (
                getattr(huggingface_config, "tie_word_embeddings", False)
                or "lm_head.weight" not in checkpoint
            )
        self.rms_norm_eps = huggingface_config.rms_norm_eps
        self.return_logits = return_logits
        self.return_hidden_states = return_hidden_states
        # Dtype detection first: the quant resolution reads the attention
        # dtype it finds.
        detect_state_dict_dtypes(self, checkpoint)
        resolve_nvfp4_quant_config(huggingface_config, self, checkpoint)
        attn_dtype = self.attn_dtype or self.unquantized_dtype
        if attn_dtype not in _UNQUANTIZED_DTYPES:
            raise NotImplementedError(
                "Laguna on ModuleV3 needs unquantized attention weights; the "
                f"checkpoint stores q_proj as {attn_dtype}."
            )
        self.norm_dtype = _gamma_dtype(checkpoint)
