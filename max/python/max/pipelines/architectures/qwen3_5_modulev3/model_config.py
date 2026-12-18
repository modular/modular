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
# Ported to ModuleV3 from
# max/python/max/pipelines/architectures/qwen3_5/model_config.py
# at main 4df8111afba.
"""Config for Qwen3.5 models (hybrid linear/full attention)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.quantization import QuantizationEncoding
from max.graph.weights import WeightData
from max.nn.kv_cache import (
    KVCacheParamInterface,
    KVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
    RecurrentStateRegion,
)
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.nn.quant_config import QuantConfig
from max.nn.rope_scaling import Llama3RopeScalingParams
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import select_quantization_encoding
from max.pipelines.lib.graph_specs import GraphRole
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
    ArchConfigWithVisionCache,
    ModelOutputConfig,
)
from max.pipelines.lib.pipeline_variants.utils import get_rope_theta
from max.pipelines.lib.registration_draft import registered_draft
from max.pipelines.lib.registration_runtime import DeploymentConfig
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
    supported_encoding_quantization,
)
from max.pipelines.weights import resolve_hf_quant_config
from transformers.models.auto.configuration_auto import AutoConfig
from typing_extensions import Self, override

from .data_processing import QWEN3_5_MAX_PIXELS
from .quantization import Qwen3_5QuantScheme, parse_quant_scheme
from .state_cache import (
    ATTN_CACHE_KEY,
    GDN_CHECKPOINT_SLOTS,
    STATE_CACHE_KEY,
    attn_cache,
    gated_delta_in_forward_checkpoints,
    linear_state_regions,
    ring_len_for_window,
)

_POOL_DTYPE_MAP = {
    "bfloat16": DType.bfloat16,
    "float32": DType.float32,
}
"""Storage dtypes a state pool may be declared at."""

__all__ = ["Qwen3_5Config", "VisionConfig"]

_DECLARED_DTYPES: dict[str, DType] = {
    "bfloat16": DType.bfloat16,
    "float16": DType.float16,
    "float32": DType.float32,
}


def _declared_dtype(text_config: AutoConfig) -> DType | None:
    """The dtype the checkpoint declares for its unquantized tensors.

    A quantized checkpoint still declares the dtype of everything it left
    alone -- norms, embeddings, the GDN conv, the state pools. Returns None
    when the field is absent or names a dtype outside the set above, leaving
    the caller on its existing fallback.

    ``PretrainedConfig`` normalizes the JSON string into a ``torch.dtype``
    object, so a string match alone reads ``None`` off a config that does
    declare a dtype -- and the caller then falls back to the *storage* dtype,
    which is ``uint8`` on a packed-FP4 encoding. Take the name off either
    form rather than importing torch into the pipeline.
    """
    for attr in ("dtype", "torch_dtype"):
        declared = getattr(text_config, attr, None)
        if declared is None:
            continue
        name = (
            declared
            if isinstance(declared, str)
            else str(declared).removeprefix("torch.")
        )
        if name in _DECLARED_DTYPES:
            return _DECLARED_DTYPES[name]
    return None


def _pair_state_pool_dtype(
    pipeline_config: PipelineConfig, kv_cache_config: KVCacheConfig
) -> DType | None:
    """The state-pool dtype the resolved pairing requires, knob aside.

    A draft whose recurrence rounds to the pool at every call boundary
    registers the dtype that keeps its state trajectory independent of the
    draft's chunking; fp32 storage costs roughly double the per-request
    state memory (74.8 to 149.6 MiB for the 27B checkpoint).
    """
    override = kv_cache_config.state_pool_dtype
    if override is not None:
        return _POOL_DTYPE_MAP[override]
    speculative = pipeline_config.speculative
    method = speculative.speculative_method if speculative is not None else None
    registration = registered_draft(method)
    if registration is None:
        return None
    return registration.state_pool_dtype


@dataclass
class VisionConfig:
    """The Qwen3.5 vision tower's geometry."""

    dtype: DType
    """DType of the vision tower's weights."""

    llm_dtype: DType
    """DType of the embeddings the tower hands the language model."""

    patch_size: int
    """Vision transformer patch size."""

    temporal_patch_size: int
    """Vision transformer temporal patch size."""

    in_channels: int
    """Vision transformer number of input channels."""

    hidden_size: int
    """Hidden size of the vision encoder."""

    num_attention_heads: int
    """Number of attention heads in the vision encoder."""

    depth: int
    """Number of vision transformer layers."""

    intermediate_size: int
    """Intermediate size in the vision encoder's feed-forward layers."""

    out_hidden_size: int
    """Output hidden size of the vision encoder, the language model's."""

    rms_norm_eps: float
    """Epsilon for layer normalization."""

    spatial_merge_size: int
    """Spatial merge size for the vision encoder."""

    num_position_embeddings: int
    """Number of position embeddings for the vision encoder."""

    @classmethod
    def initialize_from_config(
        cls, hf_vision_config: AutoConfig
    ) -> VisionConfig:
        """Initializes the tower's geometry from its Hugging Face config.

        The tower and its output run in bfloat16.
        """
        return cls(
            dtype=DType.bfloat16,
            llm_dtype=DType.bfloat16,
            patch_size=hf_vision_config.patch_size,
            temporal_patch_size=hf_vision_config.temporal_patch_size,
            in_channels=hf_vision_config.in_channels,
            hidden_size=hf_vision_config.hidden_size,
            num_attention_heads=hf_vision_config.num_heads,
            depth=hf_vision_config.depth,
            intermediate_size=hf_vision_config.intermediate_size,
            out_hidden_size=hf_vision_config.out_hidden_size,
            rms_norm_eps=1e-06,
            spatial_merge_size=hf_vision_config.spatial_merge_size,
            num_position_embeddings=hf_vision_config.num_position_embeddings,
        )


@dataclass(kw_only=True)
class Qwen3_5Config(
    ArchConfigWithStoredKVParams,
    ArchConfigWithKVCache,
    ArchConfigWithVisionCache,
    DeploymentConfig,
):
    """Configuration for Qwen3.5 hybrid attention models.

    Qwen3.5 uses a hybrid architecture with both full (standard) attention
    and linear attention (Gated DeltaNet) layers. Every full_attention_interval-th
    layer uses full attention, and the rest use linear attention.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"

    # The decoder binds its own names out of the whole checkpoint; the tower
    # takes the weights under its prefix.
    weight_prefixes: ClassVar[Mapping[str, str]] = MappingProxyType(
        {GraphRole.VISION: "vision_encoder."}
    )
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float32",
        "float8_e4m3fn",
        "float4_e2m1fnx2",
    }

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    rope_theta: float
    rope_scaling_params: Llama3RopeScalingParams | None
    max_seq_len: int
    intermediate_size: int
    interleaved_rope_weights: bool
    vocab_size: int
    dtype: DType
    model_quantization_encoding: QuantizationEncoding | None

    kv_params: KVCacheParamInterface
    """The cache tree: an attention child beside a recurrent-state one.

    :attr:`attn_kv_params` is the leaf the attention layers take.
    """

    return_logits: ReturnLogits = ReturnLogits.LAST_TOKEN
    norm_dtype: DType | None = None
    rms_norm_eps: float | None = None
    tie_word_embeddings: bool = False
    attention_multiplier: float
    devices: list[DeviceRef]
    quant_config: QuantConfig | None = None
    return_hidden_states: ReturnHiddenStates = ReturnHiddenStates.NONE
    target_layer_ids: list[int] | None = None
    use_subgraphs: bool = True
    quantization_encoding: SupportedEncoding | None = None

    # Hybrid attention parameters
    layer_types: list[str] = field(default_factory=list)
    """Per-layer attention type: 'full_attention' or 'linear_attention'."""

    full_attention_interval: int = 4
    """Every N-th layer uses full attention."""

    # Linear attention (Gated DeltaNet) parameters
    linear_key_head_dim: int = 128
    """Key head dimension for linear attention layers."""

    linear_value_head_dim: int = 128
    """Value head dimension for linear attention layers."""

    linear_num_key_heads: int = 16
    """Number of key heads for linear attention layers."""

    linear_num_value_heads: int = 48
    """Number of value heads for linear attention layers."""

    linear_conv_kernel_dim: int = 4
    """Causal conv1d kernel size for linear attention layers."""

    # Qwen3.5-specific full attention parameters
    partial_rotary_factor: float = 0.25
    """Fraction of head_dim that gets rotary position embedding."""

    attn_output_gate: bool = True
    """Whether full attention layers use a sigmoid output gate."""

    mamba_ssm_dtype: DType = DType.float32
    """Dtype for SSM (state space model) computations in linear attention layers."""

    state_pool_dtype: DType | None = None
    """Storage dtype override for the linear-attention state pools.

    ``None`` (the default) stores both pools at :attr:`compute_dtype`
    (bfloat16) — except under a pairing whose draft registration fixes the
    dtype, which resolves it on its own (see :func:`_pair_state_pool_dtype`).
    ``float32`` makes a speculated generation follow the exact state
    trajectory of an unspeculated one — the recurrence rounds to the pool
    dtype only at a call boundary, so a lossy pool makes the trajectory depend
    on speculation's chunking — at roughly double the per-request state memory
    (74.8 to 149.6 MiB for Qwen3.8-27B). Set via the ``state_pool_dtype``
    KV-cache config knob; read through :attr:`state_dtype`."""

    # Vision encoder (optional - text-only models leave these None)
    vision_config: VisionConfig | None = None
    """Vision encoder configuration; None for text-only models."""

    mrope_without_encoder: bool = False
    """Keep M-RoPE on a graph that compiles no vision encoder.

    ``vision_config`` normally carries two facts at once: that an encoder must
    be built, and that images can appear in a request's context. The fused
    speculative graph separates them — it compiles no encoder and takes the
    encoder's output as inputs instead, but a request whose context holds an
    image still needs 3-axis positions for every token after it. Setting this
    keeps :attr:`mrope_enabled` true with ``vision_config`` cleared."""

    image_token_id: int | None = None
    """Token ID used for image placeholders in the input sequence."""

    video_token_id: int | None = None
    """Token ID used for video placeholders in the input sequence."""

    vision_start_token_id: int | None = None
    """Token ID that marks the start of vision content."""

    mrope_section: list[int] | None = None
    """MRoPE section lengths for multimodal rotary position encoding."""

    hf_quantization_config: dict[str, Any] | None = None
    """The checkpoint's resolved Hugging Face quantization config.

    Captured at ``initialize_from_config`` because it lives on the top-level
    multimodal config, while ``finalize`` is handed ``text_config``."""

    quant_scheme: Qwen3_5QuantScheme | None = None
    """Which modules are quantized and how; set by :meth:`_parse_quant_config`."""

    linear_attn_scalar_dtypes: dict[str, DType] = field(default_factory=dict)
    """The dtype the checkpoint stores each gated-DeltaNet scalar weight in,
    keyed ``A_log``, ``dt_bias`` and ``norm.weight``; set by :meth:`finalize`."""

    declared_dtype: DType | None = None
    """The dtype the checkpoint declares for its unquantized tensors.

    Captured at ``initialize_from_config`` so :attr:`compute_dtype` is right
    before ``finalize`` resolves :attr:`quant_scheme`. Memory planning runs in
    that window."""

    @property
    def compute_dtype(self) -> DType:
        """Dtype of activations and every unquantized weight.

        ``dtype`` is the *storage* dtype the resolved encoding implies
        (``uint8`` for packed NVFP4), which is not what the norms, embeddings,
        conv1d or linear-attention state pools use.

        :attr:`quant_scheme` is authoritative but only exists after
        ``finalize``; :attr:`declared_dtype` covers the earlier window so a
        pre-``finalize`` caller does not silently read the storage dtype.
        """
        if self.quant_scheme is not None:
            return self.quant_scheme.compute_dtype
        if self.declared_dtype is not None:
            return self.declared_dtype
        return self.dtype

    @property
    def mrope_enabled(self) -> bool:
        """Whether the model takes 3-axis M-RoPE positions.

        ``vision_config`` stands in for "an image can appear in context",
        and :attr:`mrope_without_encoder` keeps them without the tower.
        """
        return self.mrope_section is not None and (
            self.vision_config is not None or self.mrope_without_encoder
        )

    @property
    def state_dtype(self) -> DType:
        """Storage dtype of the linear-attention state pools.

        Every declarer of a pool buffer reads this one property, since the
        base and fused speculative graphs share one allocation at serve time.
        Never the KV cache's dtype.
        """
        if self.state_pool_dtype is not None:
            return self.state_pool_dtype
        return self.compute_dtype

    @staticmethod
    def declared_state_dtype(
        text_config: AutoConfig,
        pipeline_config: PipelineConfig,
        kv_cache_config: KVCacheConfig,
    ) -> DType:
        """Returns :attr:`state_dtype` as far as it is knowable pre-``finalize``.

        The state leaves are declared before a quantization scheme resolves.
        ``cache_dtype`` is not a stand-in: ``--kv-cache-format`` may put the
        KV in fp8 while the state stays bf16.
        """
        paired = _pair_state_pool_dtype(pipeline_config, kv_cache_config)
        if paired is not None:
            return paired
        return _declared_dtype(text_config) or DType.bfloat16

    def finalize(
        self,
        huggingface_config: AutoConfig,
        state_dict: Mapping[str, WeightData],
        outputs: ModelOutputConfig,
    ) -> Self:
        """Sets the fields that need the checkpoint's weights.

        These are the quantization scheme, the norm dtype and epsilon, the
        tied embeddings, the gated-DeltaNet scalars' dtypes and the outputs
        the decoder returns.
        """
        text_config = self._get_text_config(huggingface_config)
        # Strip the "language_model." or "model." prefix, so the checks below
        # see the decoder's own names.
        if any(k.startswith("language_model.") for k in state_dict):
            normalized_state_dict: dict[str, WeightData] = {
                k.removeprefix("language_model."): v
                for k, v in state_dict.items()
                if k.startswith("language_model.")
            }
        elif any(k.startswith("model.") for k in state_dict):
            normalized_state_dict = {
                k.removeprefix("model."): v
                for k, v in state_dict.items()
                if k.startswith("model.")
            }
        else:
            normalized_state_dict = dict(state_dict)

        quant_config = self._parse_quant_config(normalized_state_dict)

        norm_dtype = None
        if "layers.0.input_layernorm.weight" in normalized_state_dict:
            norm_dtype = normalized_state_dict[
                "layers.0.input_layernorm.weight"
            ].dtype

        self.norm_dtype = norm_dtype
        self.rms_norm_eps = text_config.rms_norm_eps
        # The text sub-config inherits PretrainedConfig's default of True;
        # the checkpoint's value is on the top-level config.
        self.tie_word_embeddings = getattr(
            huggingface_config, "tie_word_embeddings", False
        )
        self.quant_config = quant_config
        self.return_logits = outputs.return_logits
        self.return_hidden_states = outputs.return_hidden_states
        if outputs.target_layer_ids:
            self.target_layer_ids = list(outputs.target_layer_ids)

        for name, weight in state_dict.items():
            _, linear_attn, scalar = name.partition(".linear_attn.")
            if linear_attn and scalar in ("A_log", "dt_bias", "norm.weight"):
                self.linear_attn_scalar_dtypes.setdefault(scalar, weight.dtype)
        return self

    def _parse_quant_config(
        self, state_dict: Mapping[str, WeightData]
    ) -> QuantConfig | None:
        """Parses the mixed NVFP4/FP8 scheme from the top-level config.

        The scheme is read off the top-level config captured at
        initialization. The returned :class:`QuantConfig` -- the NVFP4 one --
        is only the MLP half. Consumers must go through :attr:`quant_scheme`.
        """
        self.quant_scheme = parse_quant_scheme(
            self.hf_quantization_config, state_dict, self.num_hidden_layers
        )
        return self.quant_scheme.mlp if self.quant_scheme else None

    @staticmethod
    def _get_text_config(huggingface_config: AutoConfig) -> AutoConfig:
        """Extract text config, handling both multimodal and text-only models."""
        return getattr(huggingface_config, "text_config", huggingface_config)

    @staticmethod
    def _get_vision_config(huggingface_config: AutoConfig) -> AutoConfig | None:
        """The checkpoint's vision tower config, or None for text-only ones.

        Same shape check ``initialize_from_config`` uses to decide whether to
        build a :class:`VisionConfig`, so the vision-cache facts below and the
        compiled graph agree on whether this checkpoint has a tower.
        """
        vision_config = getattr(huggingface_config, "vision_config", None)
        if vision_config is None or not hasattr(vision_config, "patch_size"):
            return None
        return vision_config

    @classmethod
    def estimate_vision_cache_entry_bytes(
        cls, huggingface_config: AutoConfig
    ) -> int:
        """Estimates per-entry bytes for the Qwen3.5 vision encoder cache.

        Qwen3.5's tower is NaViT-style: an image keeps its aspect ratio and
        yields one token per merged patch, so the config holds no per-image
        token count. The image processor's post-resize pixel ceiling bounds
        it instead: every served image is smart-resized under it, so the
        largest entry the cache can be asked to hold is that ceiling divided
        by the patch area and the spatial merge.

        Returns:
            Estimated bytes per vision cache entry, or 0 for a checkpoint
            with no vision tower.
        """
        vision_config = cls._get_vision_config(huggingface_config)
        if vision_config is None:
            return 0
        patch_area = vision_config.patch_size**2
        merge = getattr(vision_config, "spatial_merge_size", 2)
        max_tokens = QWEN3_5_MAX_PIXELS // (patch_area * merge**2)
        spec = cls.get_vision_cache_row_spec(huggingface_config)
        assert spec is not None
        hidden, dtype = spec
        return max_tokens * hidden * dtype.size_in_bytes

    @classmethod
    def get_vision_cache_row_spec(
        cls, huggingface_config: AutoConfig
    ) -> tuple[int, DType] | None:
        """One embedding row per merged vision token, at the LM hidden size.

        The dtype is the checkpoint's declared one rather than a fixed
        bfloat16, because the block pool has to match the buffers the encoder
        hands it: those are cast to :attr:`compute_dtype`, which for every
        encoding this architecture supports resolves to the declared dtype.
        """
        vision_config = cls._get_vision_config(huggingface_config)
        if vision_config is None:
            return None
        declared = _declared_dtype(cls._get_text_config(huggingface_config))
        return (vision_config.out_hidden_size, declared or DType.bfloat16)

    @override
    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: AutoConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """Bounds against the text config's ``max_position_embeddings``."""
        return super().calculate_max_seq_len(
            cls._get_text_config(huggingface_config),
            model_config,
        )

    @staticmethod
    def _get_layer_types(text_config: AutoConfig) -> list[str]:
        """Return the per-layer attention type list for the model.

        Uses `layer_types` from the config when present; otherwise generates
        it from `full_attention_interval`.
        """
        layer_types = getattr(text_config, "layer_types", [])
        if layer_types:
            return list(layer_types)
        full_interval = getattr(text_config, "full_attention_interval", 4)
        num_layers = text_config.num_hidden_layers
        return [
            "full_attention"
            if (i + 1) % full_interval == 0
            else "linear_attention"
            for i in range(num_layers)
        ]

    @property
    def attn_kv_params(self) -> KVCacheParams:
        """The attention child of :attr:`kv_params`."""
        return attn_cache(self.kv_params)

    @staticmethod
    def _attn_kv_params(
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
        *,
        allow_kv_head_replication: bool = False,
    ) -> KVCacheParams:
        """Returns one leaf over the full-attention layers.

        The forward pass maps each full-attention layer to a sequential KV
        cache index (0, 1, 2, ...) independent of the absolute layer index.
        """
        text_config = Qwen3_5Config._get_text_config(huggingface_config)
        data_parallel_degree = pipeline_config.model.data_parallel_degree
        if data_parallel_degree > 1:
            raise ValueError(
                "Data parallelism is not supported for Qwen3.5 models"
            )
        layer_types = Qwen3_5Config._get_layer_types(text_config)
        num_full_attention_layers = sum(
            1 for lt in layer_types if lt == "full_attention"
        )
        # The MHA kernel selects tile_size == head_dim. The KV cache
        # page_size must be >= tile_size. Qwen3.5 has head_dim=256.
        page_size = kv_cache_config.kv_cache_page_size
        if text_config.head_dim > 128:
            page_size = max(page_size, text_config.head_dim)
        speculative = pipeline_config.speculative
        params = kv_cache_config.to_params(
            allow_kv_head_replication=allow_kv_head_replication,
            dtype=cache_dtype,
            n_kv_heads=text_config.num_key_value_heads,
            head_dim=text_config.head_dim,
            num_layers=num_full_attention_layers,
            devices=devices,
            data_parallel_degree=data_parallel_degree,
            page_size=page_size,
            # A speculative step writes its whole verify window, and the cache
            # reserves a request's pages for it from this. Without it a window
            # that crosses a page writes past them, and the next step loses an
            # accepted token's K/V. The method stays unset, since it adds a
            # draft attention input this graph does not take.
            num_draft_tokens=(
                speculative.num_speculative_tokens or 0 if speculative else 0
            ),
        )
        return params

    @staticmethod
    def _linear_head_dims(text_config: AutoConfig) -> tuple[int, int]:
        """Returns the linear layers' key and value head widths.

        The fallbacks are the published Qwen3.5 geometry. The checkpoint gate
        and the declared regions both read them here, so they agree.
        """
        return (
            getattr(text_config, "linear_key_head_dim", 128),
            getattr(text_config, "linear_value_head_dim", 128),
        )

    @staticmethod
    def _state_regions(
        text_config: AutoConfig,
        *,
        num_linear_layers: int,
        dtype: DType,
        num_devices: int,
        ring_len: int = 0,
        in_forward_checkpoints: bool = False,
    ) -> tuple[RecurrentStateRegion, ...]:
        """Returns the state leaves this checkpoint's linear layers keep.

        The fallbacks are the published Qwen3.5 geometry, left implicit by a
        config predating these fields. A nonzero ``ring_len`` adds the
        speculative verify's ring leaf, and ``in_forward_checkpoints``
        declares the live leaves written inside the forward.
        """
        key_head_dim, value_head_dim = Qwen3_5Config._linear_head_dims(
            text_config
        )
        return linear_state_regions(
            num_linear_layers=num_linear_layers,
            key_head_dim=key_head_dim,
            num_key_heads=getattr(text_config, "linear_num_key_heads", 16),
            value_head_dim=value_head_dim,
            num_value_heads=getattr(text_config, "linear_num_value_heads", 48),
            conv_kernel_dim=getattr(text_config, "linear_conv_kernel_dim", 4),
            dtype=dtype,
            num_devices=num_devices,
            ring_len=ring_len,
            in_forward_checkpoints=in_forward_checkpoints,
        )

    @classmethod
    def _verify_ring_len(cls, pipeline_config: PipelineConfig) -> int:
        """Returns the verify ring length the state cache must hold, or zero.

        A speculative verify records one window of ``K + 1`` tokens in it.
        """
        speculative = pipeline_config.speculative
        if speculative is None:
            return 0
        return ring_len_for_window(1 + speculative.draft_width)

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
    ) -> KVCacheParamInterface:
        """Returns the attention leaf beside the recurrent state.

        The graph's input types are built from these params, so a state
        derived any later cannot appear among them. A model with no
        linear-attention layers gets the attention leaf alone.
        """
        attn = Qwen3_5Config._attn_kv_params(
            huggingface_config=huggingface_config,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
        )
        text_config = Qwen3_5Config._get_text_config(huggingface_config)
        layer_types = Qwen3_5Config._get_layer_types(text_config)
        num_linear_layers = sum(
            1 for lt in layer_types if lt == "linear_attention"
        )
        if num_linear_layers == 0:
            # A leaf of zero bytes would be a page the pool cannot tile.
            return attn
        state_dtype = Qwen3_5Config.declared_state_dtype(
            text_config, pipeline_config, kv_cache_config
        )
        # Whether every prompt path writes the state checkpoints in the
        # forward, so the engine needs no page-boundary cut for them.
        key_head_dim, value_head_dim = Qwen3_5Config._linear_head_dims(
            text_config
        )
        in_forward = gated_delta_in_forward_checkpoints(
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
            state_dtype=state_dtype,
            page_size=attn.page_size,
            staged=pipeline_config.model.pipeline_stage is not None,
            speculative=pipeline_config.speculative is not None,
            per_row_verify=pipeline_config.speculative is not None
            and pipeline_config.speculative.per_row_verify,
        )
        state = RecurrentStateParams(
            regions=Qwen3_5Config._state_regions(
                text_config,
                num_linear_layers=num_linear_layers,
                dtype=state_dtype,
                num_devices=len(devices),
                ring_len=cls._verify_ring_len(pipeline_config),
                in_forward_checkpoints=in_forward,
            ),
            devices=attn.devices,
            data_parallel_degree=attn.data_parallel_degree,
            checkpoint_slots=GDN_CHECKPOINT_SLOTS if in_forward else 0,
        )
        return MultiKVCacheParams.from_params(
            {ATTN_CACHE_KEY: attn, STATE_CACHE_KEY: state}
        )

    @staticmethod
    def calculate_attention_multiplier(
        huggingface_config: AutoConfig,
    ) -> float:
        """Compute attention scaling factor using explicit head_dim."""
        text_config = Qwen3_5Config._get_text_config(huggingface_config)
        return getattr(
            text_config,
            "attention_multiplier",
            math.sqrt(1.0 / float(text_config.head_dim)),
        )

    @staticmethod
    def get_num_layers(huggingface_config: AutoConfig) -> int:
        """How many layers the text tower has."""
        text_config = Qwen3_5Config._get_text_config(huggingface_config)
        return text_config.num_hidden_layers

    def _linear_regions(
        self, ring_len: int = 0
    ) -> tuple[RecurrentStateRegion, ...]:
        """Returns this config's state regions at full width, unsharded.

        Byte counts summed over these are totals across devices.
        """
        num_linear = sum(
            1 for lt in self.layer_types if lt == "linear_attention"
        )
        if num_linear == 0:
            return ()
        return linear_state_regions(
            num_linear_layers=num_linear,
            key_head_dim=self.linear_key_head_dim,
            num_key_heads=self.linear_num_key_heads,
            value_head_dim=self.linear_value_head_dim,
            num_value_heads=self.linear_num_value_heads,
            conv_kernel_dim=self.linear_conv_kernel_dim,
            dtype=self.state_dtype,
            num_devices=1,
            ring_len=ring_len,
        )

    def _per_request_state_bytes(self) -> int:
        """Returns GPU bytes one request's linear-attention state occupies.

        Summed over every device, and derived from the same geometry the cache
        declares its leaves from, so a shape cannot be right in one and wrong
        in the other.
        """
        return sum(region.bytes_per_page for region in self._linear_regions())

    def _per_request_ring_bytes(self, ring_len: int) -> int:
        """Returns the per-request bytes of a verify's ring, padding included.

        The ring is a scratch leaf of the state cache, drawn per request.
        """
        return sum(
            region.bytes_per_page
            for region in self._linear_regions(ring_len)
            if region.scratch
        )

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                f"HuggingFace config is required for "
                f"'{model_config.model_path}', "
                "but config could not be loaded."
            )
        return cls.initialize_from_config(
            pipeline_config,
            huggingface_config,
            model_config,
            max_seq_len=max_seq_len,
        )

    @classmethod
    def initialize_from_config(
        cls,
        pipeline_config: PipelineConfig,
        huggingface_config: AutoConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initialize config from pipeline and HuggingFace configurations.

        Handles both multimodal (Qwen3_5ForConditionalGeneration) and
        text-only (Qwen3_5ForCausalLM) configs by extracting the text config.
        """
        model_config = model_config or pipeline_config.model
        text_config = Qwen3_5Config._get_text_config(huggingface_config)

        # The encoding and the weights' devices follow the pipeline's model;
        # the cache follows ``model_config``.
        quantization_encoding = select_quantization_encoding(
            pipeline_config.model, cls.DEFAULT_ENCODING
        )
        weight_devices = [
            DeviceRef(spec.device_type, spec.id)
            for spec in pipeline_config.model.device_specs
        ]

        kv_cache_config = model_config.kv_cache
        cache_dtype = cache_dtype_for_encoding(
            quantization_encoding,
            model_config.kv_cache.kv_cache_format,
        )
        n_devices = len(model_config.device_specs)
        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs[:n_devices]
        ]

        # Through ``cls`` so a speculative subclass's verify ring reaches
        # memory planning, not only the cache the pipeline model allocates.
        kv_params = cls.construct_kv_params(
            huggingface_config=huggingface_config,
            pipeline_config=pipeline_config,
            devices=device_refs,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
        )
        attention_multiplier = Qwen3_5Config.calculate_attention_multiplier(
            huggingface_config=huggingface_config,
        )

        # Extract rope_theta and partial_rotary_factor.
        # Priority: top-level text_config.rope_theta > rope_parameters.rope_theta
        # > get_rope_theta.  Qwen3.5 stores these inside rope_parameters;
        # some fine-tuned variants may promote rope_theta to the top level.
        rope_theta = get_rope_theta(text_config)
        partial_rotary_factor = 0.25
        rope_params = getattr(text_config, "rope_parameters", None)
        if rope_params is not None:
            if isinstance(rope_params, dict):
                rope_theta = rope_params.get("rope_theta", rope_theta)
                partial_rotary_factor = rope_params.get(
                    "partial_rotary_factor", partial_rotary_factor
                )
            else:
                rope_theta = getattr(rope_params, "rope_theta", rope_theta)
                partial_rotary_factor = getattr(
                    rope_params, "partial_rotary_factor", partial_rotary_factor
                )

        # Top-level text_config.rope_theta takes explicit priority when present.
        if hasattr(text_config, "rope_theta"):
            rope_theta = text_config.rope_theta

        # Hybrid attention parameters
        layer_types = Qwen3_5Config._get_layer_types(text_config)

        # Linear attention parameters
        linear_key_head_dim = getattr(text_config, "linear_key_head_dim", 128)
        linear_value_head_dim = getattr(
            text_config, "linear_value_head_dim", 128
        )
        linear_num_key_heads = getattr(text_config, "linear_num_key_heads", 16)
        linear_num_value_heads = getattr(
            text_config, "linear_num_value_heads", 48
        )
        linear_conv_kernel_dim = getattr(
            text_config, "linear_conv_kernel_dim", 4
        )
        attn_output_gate = getattr(text_config, "attn_output_gate", True)

        _mamba_dtype_map: dict[str, DType] = {
            "float32": DType.float32,
            "bfloat16": DType.bfloat16,
            "float16": DType.float16,
        }
        mamba_ssm_dtype_str = getattr(text_config, "mamba_ssm_dtype", "float32")
        mamba_ssm_dtype = _mamba_dtype_map.get(
            mamba_ssm_dtype_str, DType.float32
        )

        # A user-set pool dtype is rejected when unknown, never defaulted.
        state_pool_dtype_str = model_config.kv_cache.state_pool_dtype
        if state_pool_dtype_str is not None:
            if state_pool_dtype_str not in _POOL_DTYPE_MAP:
                raise ValueError(
                    "state_pool_dtype must be 'bfloat16' or 'float32', got"
                    f" {state_pool_dtype_str!r}"
                )
        state_pool_dtype = _pair_state_pool_dtype(
            pipeline_config, model_config.kv_cache
        )

        # Handle tie_word_embeddings from top-level config
        tie_word_embeddings = getattr(
            huggingface_config, "tie_word_embeddings", False
        )

        # Vision encoder (only present in multimodal checkpoints)
        hf_vision_config = getattr(huggingface_config, "vision_config", None)
        vision_cfg: VisionConfig | None = None
        if hf_vision_config is not None and hasattr(
            hf_vision_config, "patch_size"
        ):
            vision_cfg = VisionConfig.initialize_from_config(hf_vision_config)

        # Multimodal token IDs and MRoPE section
        image_token_id = getattr(huggingface_config, "image_token_id", None)
        video_token_id = getattr(huggingface_config, "video_token_id", None)
        vision_start_token_id = getattr(
            huggingface_config, "vision_start_token_id", None
        )
        mrope_section: list[int] | None = None
        rope_params = getattr(text_config, "rope_parameters", None)
        if rope_params is not None:
            raw_section = (
                rope_params.get("mrope_section")
                if isinstance(rope_params, dict)
                else getattr(rope_params, "mrope_section", None)
            )
            if raw_section is not None:
                mrope_section = list(raw_section)

        config_instance = cls(
            hidden_size=text_config.hidden_size,
            num_attention_heads=text_config.num_attention_heads,
            num_key_value_heads=text_config.num_key_value_heads,
            num_hidden_layers=text_config.num_hidden_layers,
            rope_theta=rope_theta,
            # M-RoPE takes no Llama 3 frequency scaling.
            rope_scaling_params=None,
            intermediate_size=text_config.intermediate_size,
            # Partial RoPE requires interleaved pattern in the kernel
            interleaved_rope_weights=True,
            vocab_size=text_config.vocab_size,
            dtype=supported_encoding_dtype(quantization_encoding),
            model_quantization_encoding=supported_encoding_quantization(
                quantization_encoding
            ),
            max_seq_len=max_seq_len,
            kv_params=kv_params,
            attention_multiplier=attention_multiplier,
            devices=weight_devices,
            use_subgraphs=pipeline_config.model.use_subgraphs,
            tie_word_embeddings=tie_word_embeddings,
            quantization_encoding=quantization_encoding,
            # Hybrid attention parameters
            layer_types=layer_types,
            full_attention_interval=getattr(
                text_config, "full_attention_interval", 4
            ),
            linear_key_head_dim=linear_key_head_dim,
            linear_value_head_dim=linear_value_head_dim,
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            linear_conv_kernel_dim=linear_conv_kernel_dim,
            partial_rotary_factor=partial_rotary_factor,
            attn_output_gate=attn_output_gate,
            mamba_ssm_dtype=mamba_ssm_dtype,
            state_pool_dtype=state_pool_dtype,
            # Vision (optional)
            vision_config=vision_cfg,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            vision_start_token_id=vision_start_token_id,
            mrope_section=mrope_section,
            hf_quantization_config=resolve_hf_quant_config(
                huggingface_config, {}
            ),
            declared_dtype=_declared_dtype(text_config),
        )

        return config_instance
