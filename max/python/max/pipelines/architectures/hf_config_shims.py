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

"""Eagerly-registered HuggingFace ``AutoConfig`` shims.

HuggingFace AutoConfig shims for model_types that the installed version of
transformers does not recognize natively.
"""

import copy
from collections.abc import Mapping
from typing import Any, ClassVar

from max.pipelines.lib._hf_config import register_config_generator
from transformers import AutoConfig, DeepseekV3Config, PreTrainedConfig

# Use the native Gemma4Config if available (transformers >= 5.5.0.dev0),
# otherwise fall back to our shim for older versions.
try:
    from transformers import Gemma4Config as Gemma4HFConfig
except ImportError:

    class Gemma4HFConfig(PreTrainedConfig):  # type: ignore[no-redef]
        """Gemma 4 config for transformers releases that ship none."""

        model_type = "gemma4"

        def __init__(
            self,
            vision_config: Any = None,
            text_config: Any = None,
            *args,
            **kwargs,
        ):
            vision_config = vision_config if vision_config is not None else {}
            text_config = text_config if text_config is not None else {}
            self.vision_config = PreTrainedConfig(**vision_config)
            self.text_config = PreTrainedConfig(**text_config)
            super().__init__(*args, **kwargs)

    try:
        AutoConfig.register("gemma4", Gemma4HFConfig)
    except ValueError:
        pass


class _Gemma4UnifiedHFConfig(Gemma4HFConfig):
    """Config shim for the public "gemma4_unified" model_type (Gemma 4 12B).

    Registered unconditionally: even transformers releases that ship a
    native Gemma4Config may not register the unified model_type.
    """

    model_type = "gemma4_unified"


try:
    AutoConfig.register("gemma4_unified", _Gemma4UnifiedHFConfig)
except ValueError:
    pass


# The gemma4_assistant MTP draft is registered lazily by its arch module,
# too late for the gemma4 MTP recipe's draft config load; register it eagerly.
class _Gemma4AssistantHFConfig(PreTrainedConfig):
    model_type = "gemma4_assistant"


try:
    AutoConfig.register("gemma4_assistant", _Gemma4AssistantHFConfig)
except ValueError:
    pass


# Register custom config since "step3p5" is not in the transformers library.
class Step3p5PreTrainedConfig(PreTrainedConfig):
    """Custom PreTrainedConfig for Step-3.5 so AutoConfig.from_pretrained() works.

    This is the primary location for mapping Step-3.5 field names to the
    standard HuggingFace fields that Llama3Config expects.  A subset of these
    aliases is also applied in Step3p5Config._ensure_hf_config_aliases() as a
    fallback when trust_remote_code=True loads the repo's own config class
    instead of this one.
    """

    model_type = "step3p5"

    def __init__(self, **kwargs: object) -> None:
        # >=5.4 requires len(layer_types) == num_hidden_layers, trim MTP tail.
        # >=5.5 reads max_position_embeddings in __post_init__, so defer rope.
        num_layers = kwargs.get("num_hidden_layers")
        layer_types = kwargs.get("layer_types")
        if isinstance(layer_types, list) and isinstance(num_layers, int):
            kwargs["layer_types"] = layer_types[:num_layers]
        deferred_rope = {
            key: kwargs.pop(key)
            for key in ("rope_scaling", "rope_parameters", "rope_theta")
            if key in kwargs
        }
        super().__init__(**kwargs)
        for key, value in deferred_rope.items():
            setattr(self, key, value)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)
        # Standard field aliases that Llama3Config reads.
        if not hasattr(self, "num_key_value_heads"):
            self.num_key_value_heads = getattr(self, "num_attention_groups", 8)
        if not hasattr(self, "rms_norm_eps"):
            self.rms_norm_eps = 1e-5
        if not hasattr(self, "rope_scaling"):
            self.rope_scaling = None
        if not hasattr(self, "hidden_act"):
            self.hidden_act = "silu"
        # rope_theta may be a per-layer list; preserve it and set scalar.
        # transformers v5 nests rope config inside `rope_parameters`; fall
        # back to that before the 10000 default to avoid silently using a
        # wrong base frequency under v5.
        rope_theta = getattr(self, "rope_theta", None)
        if rope_theta is None:
            rope_params = getattr(self, "rope_parameters", None)
            if isinstance(rope_params, dict):
                rope_theta = rope_params.get("rope_theta")
        if rope_theta is None:
            rope_theta = 10000.0
        self.rope_theta = rope_theta
        if isinstance(rope_theta, list):
            self.per_layer_rope_theta = rope_theta
            self.rope_theta = rope_theta[0] if rope_theta else 10000.0
        elif not hasattr(self, "per_layer_rope_theta"):
            self.per_layer_rope_theta = []


try:
    AutoConfig.register("step3p5", Step3p5PreTrainedConfig)
except ValueError:
    pass  # Already registered


class _KimiK2Config(PreTrainedConfig):
    """Minimal config for the ``kimi_k2`` model type.

    The Eagle3 draft checkpoint (``nvidia/Kimi-K2.5-Thinking-Eagle3``)
    declares ``model_type: "kimi_k2"`` which is not natively registered
    in transformers, and ships no ``auto_map``.  Registering this stub
    lets ``AutoConfig.from_pretrained`` succeed without a manual JSON
    fallback.
    """

    model_type = "kimi_k2"

    def __init__(
        self, max_position_embeddings: int = 262144, **kwargs: object
    ) -> None:
        # transformers >= 5.12 standardizes RoPE params in ``__post_init__``.
        # For scaling rope types (the draft uses ``yarn``) it eagerly reads
        # ``self.max_position_embeddings`` as the ``setdefault`` fallback for
        # ``original_max_position_embeddings``. ``max_position_embeddings`` is
        # not a declared field on the base config, so on this bare stub it is
        # never set before ``__post_init__`` runs, raising ``AttributeError``.
        # Bind it explicitly (from config.json, with a sane default) before
        # delegating to ``super().__init__``.
        self.max_position_embeddings = max_position_embeddings
        super().__init__(**kwargs)


AutoConfig.register("kimi_k2", _KimiK2Config, exist_ok=True)


class DeepseekV32HFConfig(DeepseekV3Config):
    """HuggingFace configuration class for DeepSeek-V3.2 models.

    The ``deepseek_v32`` model type is not natively registered in transformers.
    This subclass of ``DeepseekV3Config`` adds the V3.2-specific fields for
    sparse attention (indexer) and registers itself so that
    ``AutoConfig.from_pretrained`` can load DeepSeek-V3.2 repos.
    """

    model_type = "deepseek_v32"

    def __init__(
        self,
        index_head_dim: int = 128,
        index_n_heads: int = 64,
        index_topk: int = 2048,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.index_topk = index_topk


# Register the config with AutoConfig if not already registered.
# This allows AutoConfig.from_pretrained() to work with deepseek_v32 models.
try:
    AutoConfig.register("deepseek_v32", DeepseekV32HFConfig)
except ValueError:
    # Already registered, which is fine.
    pass


class DeepseekV4HFConfig(PreTrainedConfig):
    """HuggingFace configuration class for DeepSeek-V4-Flash models.

    ``deepseek_v4`` is not registered in transformers and the repo ships no
    ``auto_map``, so ``AutoConfig.from_pretrained`` cannot resolve it. The
    config is flat (no sub-configs) and, unlike V3.2, drops the MLA fields
    (``kv_lora_rank``, ``qk_nope_head_dim``, ``v_head_dim``) and every dense-MLP
    field (``intermediate_size``, ``first_k_dense_replace``, ``moe_layer_freq``)
    -- every layer is MoE and KV is a single ``head_dim``-wide latent. So this
    subclasses ``PreTrainedConfig`` directly and preserves each field verbatim
    rather than inheriting ``DeepseekV3Config``'s shape.
    """

    model_type = "deepseek_v4"

    def __init__(
        self, max_position_embeddings: int = 1048576, **kwargs: Any
    ) -> None:
        # Same trap as ``_KimiK2Config``: transformers >= 5.12 standardizes
        # RoPE params in ``__post_init__`` and, for a scaling rope type (V4
        # ships ``yarn``), eagerly reads ``self.max_position_embeddings`` as the
        # ``setdefault`` fallback for ``original_max_position_embeddings``. It
        # is not a declared field on the base config, so on a bare
        # ``PreTrainedConfig`` subclass it is never set before ``__post_init__``
        # runs. Bind it before delegating.
        self.max_position_embeddings = max_position_embeddings
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


AutoConfig.register("deepseek_v4", DeepseekV4HFConfig, exist_ok=True)


class _DeepseekV41TextHFConfig(PreTrainedConfig):
    """The ``text_config`` half of a DeepSeek-V4.1-Flash config, verbatim.

    transformers >= 5.12 standardizes RoPE params in ``__post_init__`` and,
    for a scaling RoPE type such as ``yarn``, eagerly reads
    ``self.max_position_embeddings``. That field (and ``rope_scaling``) lives
    on ``text_config``, so it is bound here before the base initializer runs.
    """

    model_type = "deepseek_v41_text"

    def __init__(
        self, max_position_embeddings: int = 1048576, **kwargs: Any
    ) -> None:
        self.max_position_embeddings = max_position_embeddings
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


class _DeepseekV41VisionHFConfig(PreTrainedConfig):
    """The ``vision_config`` half of a DeepSeek-V4.1-Flash config, verbatim."""

    model_type = "deepseek_v41_vision"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


class DeepseekV41HFConfig(PreTrainedConfig):
    """HuggingFace configuration class for DeepSeek-V4.1-Flash models.

    ``deepseek_v41`` is not registered in transformers and the repo ships no
    ``auto_map``, so ``AutoConfig.from_pretrained`` cannot resolve it
    without this class. Every model field is nested under ``text_config``
    and ``vision_config``; both become config objects rather than dicts, so
    their fields read as attributes (``config.text_config.<field>``).
    """

    model_type = "deepseek_v41"
    sub_configs = {
        "text_config": _DeepseekV41TextHFConfig,
        "vision_config": _DeepseekV41VisionHFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | _DeepseekV41TextHFConfig | None = None,
        vision_config: dict[str, Any]
        | _DeepseekV41VisionHFConfig
        | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict) or text_config is None:
            text_config = _DeepseekV41TextHFConfig(**(text_config or {}))
        if isinstance(vision_config, dict) or vision_config is None:
            vision_config = _DeepseekV41VisionHFConfig(**(vision_config or {}))
        self.text_config = text_config
        self.vision_config = vision_config
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


try:
    AutoConfig.register("deepseek_v41", DeepseekV41HFConfig)
except ValueError:
    pass


class LagunaHFConfig(PreTrainedConfig):
    """Local config class for poolside's Laguna models (``model_type: laguna``).

    Laguna repos point ``auto_map`` at a remote ``configuration_laguna.py`` that
    is incompatible with the pinned ``huggingface_hub``/``transformers`` (it
    decorates a non-dataclass config with ``@strict`` and uses
    ``auto_docstring``). Registering this minimal subclass lets
    ``AutoConfig.from_pretrained`` load the repo's ``config.json`` directly,
    without ``trust_remote_code`` and without executing the remote config code.
    ``LagunaDecoderConfig`` (the MAX config) reads the raw fields off this
    object (``rope_parameters``, ``mlp_layer_types``, ``num_experts``,
    ``gating``, ...), so any field present in ``config.json`` is preserved as
    an attribute.
    """

    model_type = "laguna"

    def __init__(self, **kwargs: object) -> None:
        # Laguna nests its rope config per attention type, which transformers'
        # flat rope validation rejects, so withhold the rope keys from the base
        # initializer and restore them afterwards.
        deferred_rope = {
            key: kwargs.pop(key)
            for key in ("rope_parameters", "rope_scaling", "rope_theta")
            if key in kwargs
        }
        super().__init__(**kwargs)
        for key, value in deferred_rope.items():
            setattr(self, key, value)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


try:
    AutoConfig.register("laguna", LagunaHFConfig)
except ValueError:
    pass


class BeamHFConfig(LagunaHFConfig):
    """Local config class for Beam models (``model_type: beam``).

    The pinned transformers predates Beam. Like Laguna, Beam keys its
    ``rope_parameters`` by attention type (``None`` for the NoPE
    full-attention layers), so it reuses Laguna's handling of those keys.
    """

    model_type = "beam"


AutoConfig.register("beam", BeamHFConfig, exist_ok=True)


class _MiMoV2HFConfig(PreTrainedConfig):
    """Local config class for MiMo-V2 (``model_type: mimo_v2``).

    MiMo-V2 repos point ``auto_map`` at ``configuration_mimo_v2.py``, so
    ``AutoConfig.from_pretrained`` otherwise demands ``trust_remote_code=True``
    and executes the repo's config code. The published ``config.json`` states
    every field ``MiMoV2Config`` reads, so each is kept verbatim rather than
    re-deriving the repo class's defaults.
    """

    model_type = "mimo_v2"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


AutoConfig.register("mimo_v2", _MiMoV2HFConfig, exist_ok=True)


class _Lfm3HFConfig(PreTrainedConfig):
    """Local config class for LiquidAI LFM3 (``model_type: lfm3``).

    LFM3 repos point ``auto_map`` at ``configuration_lfm3.py``, which the
    installed transformers does not ship. The published ``config.json``
    states every field the decoder reads, so each is kept verbatim.
    """

    model_type = "lfm3"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


AutoConfig.register("lfm3", _Lfm3HFConfig, exist_ok=True)


class _Lfm3VlVisionHFConfig(_Lfm3HFConfig):
    """The LFM3-VL vision tower's config, kept verbatim."""

    model_type = "lfm3_vl_vision"


class _Lfm3VlHFConfig(PreTrainedConfig):
    """Local config class for LiquidAI LFM3-VL (``model_type: lfm3_vl``).

    The repos point ``auto_map`` at remote configuration code, as LFM3's do.
    Both halves become objects because the architecture reads their fields
    by attribute.
    """

    model_type = "lfm3_vl"
    sub_configs = {
        "text_config": _Lfm3HFConfig,
        "vision_config": _Lfm3VlVisionHFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | _Lfm3HFConfig | None = None,
        vision_config: dict[str, Any] | _Lfm3VlVisionHFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(text_config, _Lfm3HFConfig):
            text_config = _Lfm3HFConfig(**(text_config or {}))
        if not isinstance(vision_config, _Lfm3VlVisionHFConfig):
            vision_config = _Lfm3VlVisionHFConfig(**(vision_config or {}))
        self.text_config = text_config
        self.vision_config = vision_config
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


AutoConfig.register("lfm3_vl", _Lfm3VlHFConfig, exist_ok=True)


class _Lfm3AudioEncoderHFConfig(_Lfm3HFConfig):
    """The LFM3 speech encoder's config.

    Its LFM2 stack is ``text_config``.

    The LFM3-Audio export names the downsampler's widths ``dim_in``,
    ``dim_conv`` and ``dim_out``, which become LFM3-Omni's ``num_mel_bins``,
    ``conv_channels`` and ``hidden_size``.
    """

    model_type = "lfm3_audio_encoder"
    sub_configs = {"text_config": _Lfm3HFConfig}

    def __init__(
        self,
        text_config: dict[str, Any] | _Lfm3HFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        for old, new in (
            ("dim_in", "num_mel_bins"),
            ("dim_conv", "conv_channels"),
            ("dim_out", "hidden_size"),
        ):
            if old in kwargs:
                kwargs[new] = kwargs.pop(old)
        text_config = kwargs.pop("lfm", text_config)
        if not isinstance(text_config, _Lfm3HFConfig):
            text_config = _Lfm3HFConfig(**(text_config or {}))
        self.text_config = text_config
        super().__init__(**kwargs)


class _Lfm3AudioHFConfig(PreTrainedConfig):
    """Local config class for LiquidAI LFM3-Audio (``model_type: lfm3_audio``).

    The released ``config.json`` is the training export's: ``lfm`` holds the
    language model, ``encoder`` the speech encoder and ``depthformer`` the
    depth decoder. They become ``text_config``, ``audio_encoder_config`` and
    ``depth_config``, the frame fields take the reference config's names,
    and the special token ids default to the reference config's, which the
    export leaves out.
    """

    model_type = "lfm3_audio"
    sub_configs = {
        "text_config": _Lfm3HFConfig,
        "audio_encoder_config": _Lfm3AudioEncoderHFConfig,
        "depth_config": _Lfm3HFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | _Lfm3HFConfig | None = None,
        audio_encoder_config: dict[str, Any]
        | _Lfm3AudioEncoderHFConfig
        | None = None,
        depth_config: dict[str, Any] | _Lfm3HFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        text_config = kwargs.pop("lfm", text_config)
        audio_encoder_config = kwargs.pop("encoder", audio_encoder_config)
        depth_config = kwargs.pop("depthformer", depth_config)
        if not isinstance(text_config, _Lfm3HFConfig):
            text_config = _Lfm3HFConfig(**(text_config or {}))
        if not isinstance(audio_encoder_config, _Lfm3AudioEncoderHFConfig):
            audio_encoder_config = _Lfm3AudioEncoderHFConfig(
                **(audio_encoder_config or {})
            )
        if not isinstance(depth_config, _Lfm3HFConfig):
            depth_config = _Lfm3HFConfig(**(depth_config or {}))
        self.text_config = text_config
        self.audio_encoder_config = audio_encoder_config
        self.depth_config = depth_config
        for name, default in (
            ("audio_token_id", 125_031),
            ("audio_out_token_id", 125_032),
            ("audio_start_token_id", 125_012),
            ("text_end_token_id", 125_014),
            ("mixed_start_token_id", 125_015),
            ("num_codebooks", kwargs.pop("codebooks", 12)),
            ("codebook_size", kwargs.pop("audio_vocab_size", 2017)),
            ("interleaved_n_text", 6),
            ("interleaved_n_audio", 12),
        ):
            kwargs.setdefault(name, default)
        kwargs.setdefault("audio_eos_code", kwargs["codebook_size"] - 1)
        num_codebooks, steps = (
            kwargs["num_codebooks"],
            kwargs.pop("maskgit_steps", 3),
        )
        kwargs.setdefault(
            "maskgit_schedule",
            [num_codebooks // steps] * (steps - 1)
            + [num_codebooks - num_codebooks // steps * (steps - 1)],
        )
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


AutoConfig.register("lfm3_audio", _Lfm3AudioHFConfig, exist_ok=True)


class _Lfm3OmniHFConfig(_Lfm3AudioHFConfig):
    """Local config class for LiquidAI LFM3-Omni.

    Handles ``model_type: lfm3_omni``: LFM3-Audio's config plus LFM3-VL's
    ``vision_config``.
    """

    model_type = "lfm3_omni"
    sub_configs = {
        **_Lfm3AudioHFConfig.sub_configs,
        "vision_config": _Lfm3VlVisionHFConfig,
    }

    def __init__(
        self,
        vision_config: dict[str, Any] | _Lfm3VlVisionHFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(vision_config, _Lfm3VlVisionHFConfig):
            vision_config = _Lfm3VlVisionHFConfig(**(vision_config or {}))
        self.vision_config = vision_config
        super().__init__(**kwargs)


AutoConfig.register("lfm3_omni", _Lfm3OmniHFConfig, exist_ok=True)


class _KimiK3SubHFConfig(PreTrainedConfig):
    """A Kimi K3 sub-config that preserves every field verbatim.

    ``KimiK3Config`` reads K3's own field names straight off these objects
    (``qk_nope_head_dim``, ``kv_lora_rank``, ``linear_attn_config``,
    ``attn_res_block_size``, ...), none of which ``PreTrainedConfig`` knows,
    so anything not consumed by the base class is kept as an attribute.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


# Defaults from `KimiLinearConfig.__init__` in the repo's
# `configuration_kimi_k3.py`. Replicated rather than imported: the point of the
# shim is to load `config.json` WITHOUT executing repo code, and a default the
# reference applies is part of the config's meaning. Kimi-K3's published
# `config.json` omits `rope_theta` entirely, so without this the architecture
# raises `AttributeError` on the real checkpoint.
_KIMI_K3_TEXT_DEFAULTS: dict[str, Any] = {
    "attn_res_block_size": None,
    "first_k_dense_replace": 0,
    "hidden_act": "silu",
    "initializer_range": 0.02,
    "latent_moe_use_norm": False,
    "linear_attn_config": None,
    "max_position_embeddings": 4096,
    "mla_use_nope": False,
    "mla_use_output_gate": False,
    "moe_layer_freq": 1,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "num_expert_group": 1,
    "num_nextn_predict_layers": 0,
    "num_shared_experts": 0,
    "rms_norm_eps": 1e-6,
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "routed_scaling_factor": 1.0,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "use_grouped_topk": True,
}


class _KimiK3TextHFConfig(_KimiK3SubHFConfig):
    """The ``text_config`` half, with the reference class's defaults applied."""

    model_type = "kimi_linear"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # transformers v5 nests rope under `rope_parameters`; prefer a value the
        # repo actually stated, either spelling, over the reference default.
        if getattr(self, "rope_theta", None) is None:
            rope_params = getattr(self, "rope_parameters", None)
            if isinstance(rope_params, dict):
                self.rope_theta = rope_params.get("rope_theta")
        for key, value in _KIMI_K3_TEXT_DEFAULTS.items():
            if getattr(self, key, None) is None:
                setattr(self, key, value)
        # Two the reference derives rather than defaults. Guarded because
        # transformers instantiates a declared sub-config with no kwargs.
        heads = getattr(self, "num_attention_heads", None)
        hidden = getattr(self, "hidden_size", None)
        if getattr(self, "num_key_value_heads", None) is None and heads:
            self.num_key_value_heads = heads
        if getattr(self, "head_dim", None) is None and heads and hidden:
            self.head_dim = hidden // heads


class KimiK3HFConfig(PreTrainedConfig):
    """Local config class for Kimi K3 (``model_type: kimi_k3``).

    K3 repos point ``auto_map`` at ``configuration_kimi_k3.py``, so
    ``AutoConfig.from_pretrained`` otherwise demands ``trust_remote_code=True``
    and executes the repo's own config code. Registering this subclass lets the
    repo's ``config.json`` load directly instead.

    ``text_config`` becomes an object rather than a dict because
    ``KimiK3Config`` reaches through it by attribute
    (``model_config.py:104``); ``linear_attn_config`` stays a dict because
    that is how ``_layer_indices`` reads it.
    """

    model_type = "kimi_k3"
    sub_configs = {
        "text_config": _KimiK3TextHFConfig,
        "vision_config": _KimiK3SubHFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | _KimiK3TextHFConfig | None = None,
        vision_config: dict[str, Any] | _KimiK3SubHFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict) or text_config is None:
            text_config = _KimiK3TextHFConfig(**(text_config or {}))
        if isinstance(vision_config, dict) or vision_config is None:
            vision_config = _KimiK3SubHFConfig(**(vision_config or {}))
        self.text_config = text_config
        self.vision_config = vision_config
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


try:
    AutoConfig.register("kimi_k3", KimiK3HFConfig)
except ValueError:
    pass


class KimiK31HFConfig(KimiK3HFConfig):
    """Local config class for Kimi K3.1 Pro (``model_type: kimi_k31``).

    K3.1 ships no modeling code, and its ``auto_map.AutoConfig`` points at
    ``configuration_kimi_k3.KimiK3Config``, so ``AutoConfig.from_pretrained``
    otherwise demands ``trust_remote_code=True`` and executes repo code. Its
    text sub-config is K3's field for field -- the checkpoint differs only in
    adding ``dsa_config`` -- so this is K3's shim under K3.1's model type.
    ``dsa_config`` stays the plain dict the checkpoint states it as; the
    architecture's config parses it.
    """

    model_type = "kimi_k31"

    # Declared, though it only forwards, because `PreTrainedConfig` replaces
    # the init of a subclass that defines none with a dataclass init -- which
    # would skip `KimiK3HFConfig.__init__`'s sub-config construction and leave
    # `text_config` a plain dict.
    def __init__(
        self,
        text_config: dict[str, Any] | _KimiK3TextHFConfig | None = None,
        vision_config: dict[str, Any] | _KimiK3SubHFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            text_config=text_config, vision_config=vision_config, **kwargs
        )


AutoConfig.register("kimi_k31", KimiK31HFConfig, exist_ok=True)


# Register Llama4 config shims if the installed transformers version does not
# include native ``llama4``/``llama4_text`` support.
try:
    from transformers import Llama4Config as _Llama4HFConfig
    from transformers import Llama4TextConfig as _Llama4TextHFConfig
except ImportError:

    class _Llama4TextHFConfig(PreTrainedConfig):  # type: ignore[no-redef]
        """Minimal shim for the ``llama4_text`` model type.

        Llama4 stores its text-decoder config under the ``text_config`` key.
        This shim forwards all kwargs so that ``Llama4Config.initialize()``
        can extract every field it needs via ``getattr``.
        """

        model_type = "llama4_text"

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            for k, v in kwargs.items():
                if not hasattr(self, k):
                    setattr(self, k, v)
            # Provide defaults for fields that PreTrainedConfig expects.
            if not hasattr(self, "rope_scaling"):
                self.rope_scaling = None

    try:
        AutoConfig.register("llama4_text", _Llama4TextHFConfig)
    except ValueError:
        pass  # Already registered

    class _Llama4HFConfig(PreTrainedConfig):  # type: ignore[no-redef]
        """Minimal shim for the top-level ``llama4`` model type.

        ``Llama4ForConditionalGeneration`` config.json files nest the text
        decoder config under a ``text_config`` key.  This shim instantiates
        a ``_Llama4TextHFConfig`` for that sub-config so that
        ``Llama4Config.initialize()`` can find it via
        ``getattr(config, "text_config", config)``.
        """

        model_type = "llama4"
        sub_configs = {"text_config": _Llama4TextHFConfig}

        def __init__(
            self,
            text_config: dict[str, Any] | _Llama4TextHFConfig | None = None,
            **kwargs: Any,
        ) -> None:
            if text_config is None:
                text_config = {}
            if isinstance(text_config, dict):
                text_config = _Llama4TextHFConfig(**text_config)
            self.text_config = text_config
            super().__init__(**kwargs)

    try:
        AutoConfig.register("llama4", _Llama4HFConfig)
    except ValueError:
        pass  # Already registered


class _InklingMMHFConfig(PreTrainedConfig):
    """Shim for the top-level ``inkling_mm_model`` model type.

    ``text_config`` and ``vision_config`` become nested
    ``PreTrainedConfig`` objects. Everything else, ``audio_config`` and
    ``mtp_config`` included, stays a plain attribute.
    """

    model_type = "inkling_mm_model"

    def __init__(
        self,
        text_config: Any = None,
        vision_config: Any = None,
        **kwargs: Any,
    ) -> None:
        self.text_config = PreTrainedConfig(**(text_config or {}))
        self.vision_config = PreTrainedConfig(**(vision_config or {}))
        super().__init__(**kwargs)


AutoConfig.register("inkling_mm_model", _InklingMMHFConfig, exist_ok=True)


class _Inkling2HFConfig(PreTrainedConfig):
    """Shim for the top-level ``inkling2`` model type.

    The pinned transformers predates the ``inkling2`` config class, so
    ``AutoConfig`` raises before MAX sees the checkpoint. ``text_config`` and
    ``vision_config`` become nested ``PreTrainedConfig`` objects carrying the
    raw ``config.json`` keys.
    """

    model_type = "inkling2"

    # The reader's field names, each with the name the reference's
    # ``attribute_map`` (``configuration_inkling2.py``) stores it under. A
    # checkpoint saved through the native config writes the stored names.
    text_aliases: ClassVar[dict[str, str]] = {
        "sconv_kernel_size": "conv_kernel_size",
        "intermediate_size": "moe_intermediate_size",
        "model_max_length": "max_position_embeddings",
        "sliding_window_size": "sliding_window",
        "n_routed_experts": "num_local_experts",
        "route_scale": "routed_scaling_factor",
    }
    vision_aliases: ClassVar[dict[str, str]] = {
        "native_patch_size": "patch_size",
        "adapter_merge_size": "spatial_merge_size",
    }

    def __init__(
        self,
        text_config: Any = None,
        vision_config: Any = None,
        **kwargs: Any,
    ) -> None:
        self.text_config = PreTrainedConfig(
            **_with_aliases(text_config, self.text_aliases)
        )
        self.vision_config = PreTrainedConfig(
            **_with_aliases(vision_config, self.vision_aliases)
        )
        super().__init__(**kwargs)


def _with_aliases(
    block: Mapping[str, Any] | PreTrainedConfig | None,
    aliases: Mapping[str, str],
) -> dict[str, Any]:
    """Returns ``block`` with each reader name filled from its stored name."""
    if block is None:
        fields: dict[str, Any] = {}
    elif isinstance(block, PreTrainedConfig):
        fields = block.to_dict()
    else:
        fields = dict(block)
    for name, stored in aliases.items():
        if name not in fields and stored in fields:
            fields[name] = fields[stored]
    return fields


# A transformers release that ships the native config owns the mapping:
# registering over it makes `AutoConfig` hand the reference this shim, which
# its own modeling classes refuse.
try:
    from transformers import Inkling2Config  # noqa: F401
except ImportError:
    AutoConfig.register("inkling2", _Inkling2HFConfig, exist_ok=True)


class _Glm5NextHFConfig(PreTrainedConfig):
    """Shim for GLM-5.3-Flash's ``glm5_next`` model type.

    The enablement PR (huggingface/transformers#48342) is unmerged, so no
    released transformers recognises this checkpoint and ``AutoConfig`` raises
    before MAX sees it. The nested ``text_config`` / ``vision_config`` are the
    only structure MAX reads; everything else on the top level -- the media
    token ids and ``quantization_config`` -- stays a plain attribute.
    """

    model_type = "glm5_next"

    def __init__(
        self,
        text_config: Any = None,
        vision_config: Any = None,
        **kwargs: Any,
    ) -> None:
        self.text_config = PreTrainedConfig(**(text_config or {}))
        self.vision_config = PreTrainedConfig(**(vision_config or {}))
        super().__init__(**kwargs)

    def __getattr__(self, key: str) -> Any:
        """Falls back to ``text_config`` for a decoder field asked for flatly.

        GLM-5.2's config is flat and GLM-5.3-Flash's is nested, so the shared
        DeepSeek-V3.2 code path reads ``topk_method``, ``scoring_func`` and
        friends off the top level and raises here. Delegating is what the
        multimodal configs in transformers do for the same reason, and it keeps
        the difference from leaking into every flat reader.

        Deliberately not a substitute for reading ``text_config`` explicitly:
        ``Glm5NextConfig.initialize`` does that, because a field present on
        both levels with different values would resolve silently here.
        """
        text_config = self.__dict__.get("text_config")
        if text_config is not None and hasattr(text_config, key):
            return getattr(text_config, key)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{key}'"
        )


AutoConfig.register("glm5_next", _Glm5NextHFConfig, exist_ok=True)


class _Glm5NextTextHFConfig(PreTrainedConfig):
    """Shim for the drafter checkpoint's ``glm5_next_text`` model type.

    The DFly2 drafter (AngelSlim/GLM-5.3-Flash-DFly2-B6) declares
    this top-level model type, which no released transformers
    recognises, so ``AutoConfig`` raises before MAX sees the
    config. Every field is forwarded verbatim, the file's own
    text-decoder shim form.
    """

    model_type = "glm5_next_text"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


AutoConfig.register("glm5_next_text", _Glm5NextTextHFConfig, exist_ok=True)


class _Qwen4ExpTextHFConfig(PreTrainedConfig):
    """Shim for the ``qwen4_exp_text`` decoder config.

    Every field is forwarded verbatim; only ``intermediate_size`` is
    defaulted, because :class:`Llama3Config` reads it directly while this
    model has no dense MLP to declare one -- every layer's feed-forward is
    the MoE block.
    """

    model_type = "qwen4_exp_text"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)
        if not hasattr(self, "intermediate_size"):
            self.intermediate_size = getattr(self, "moe_intermediate_size", 0)


class _Qwen4ExpHFConfig(PreTrainedConfig):
    """Shim for the top-level ``qwen4_exp`` model type."""

    model_type = "qwen4_exp"
    sub_configs = {"text_config": _Qwen4ExpTextHFConfig}

    def __init__(
        self,
        text_config: Any = None,
        vision_config: Any = None,
        **kwargs: Any,
    ) -> None:
        self.text_config = _Qwen4ExpTextHFConfig(**(text_config or {}))
        self.vision_config = PreTrainedConfig(**(vision_config or {}))
        super().__init__(**kwargs)


AutoConfig.register("qwen4_exp_text", _Qwen4ExpTextHFConfig, exist_ok=True)
AutoConfig.register("qwen4_exp", _Qwen4ExpHFConfig, exist_ok=True)


# TODO: drop these shims once transformers >= 5.15, which ships native
# muse_glimmer configs. Before switching, note two differences from the
# native 5.17 classes: the vision config's default rope_type is "axial" (it
# overrides the checkpoint's "default"), which _rope_theta in
# muse_glimmer/model_config.py rejects; and a text config without
# rope_parameters defaults to theta 10000 there, 500000 here.
class _MuseGlimmerSubHFConfig(PreTrainedConfig):
    """A Muse Glimmer config that keeps every field and fills reference defaults.

    ``muse_glimmer`` landed in transformers 5.15.0; the defaults follow its
    5.17.0 config classes except where the TODO above says otherwise.
    """

    _defaults: ClassVar[dict[str, Any]] = {}

    def __init__(self, **kwargs: Any) -> None:
        kwargs = {**copy.deepcopy(self._defaults), **kwargs}
        super().__init__(**kwargs)


class _MuseGlimmerTextHFConfig(_MuseGlimmerSubHFConfig):
    model_type = "muse_glimmer_text"
    _defaults: ClassVar[dict[str, Any]] = {
        "head_dim": 128,
        "num_key_value_heads": 2,
        "sliding_window": 2048,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "post_norm_eps": 1e-8,
        "final_logit_softcapping": 20.0,
        "rms_norm_eps": 1e-5,
        "hidden_activation": "silu",
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Derived as in the reference's __post_init__. Guarded because
        # transformers instantiates a declared sub-config with no kwargs.
        n = getattr(self, "num_hidden_layers", None)
        if getattr(self, "layer_types", None) is None and n:
            self.layer_types = [
                "full_attention"
                if (n - 1 - i) % 4 == 0
                else "sliding_attention"
                for i in range(n)
            ]
        if getattr(self, "layer_rope_theta", None) is None and n:
            self.layer_rope_theta = [
                0 if t == "full_attention" else self.rope_theta
                for t in self.layer_types
            ]

    @property
    def rope_theta(self) -> float:
        return self.rope_parameters["rope_theta"]


class _MuseGlimmerVisionHFConfig(_MuseGlimmerSubHFConfig):
    model_type = "muse_glimmer_vision"
    _defaults: ClassVar[dict[str, Any]] = {
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 50,
        "num_attention_heads": 16,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-5,
        "patch_size": 14,
        "patch_temporal": 2,
        "merge_size": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "max_position_embeddings": 1024,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    }

    def __init__(
        self, layer_types: list[str] | None = None, **kwargs: Any
    ) -> None:
        # Set after the base init: its `validate_layer_type` rejects
        # "window_attention", which predates this model in transformers.
        super().__init__(**kwargs)
        n = self.num_hidden_layers
        self.layer_types = layer_types or [
            "full_attention"
            if (i + 1) % 4 == 0 or i == n - 1
            else "window_attention"
            for i in range(n)
        ]


class MuseGlimmerHFConfig(_MuseGlimmerSubHFConfig):
    """Local config class for Muse Glimmer (``model_type: muse_glimmer``)."""

    model_type = "muse_glimmer"
    sub_configs = {
        "text_config": _MuseGlimmerTextHFConfig,
        "vision_config": _MuseGlimmerVisionHFConfig,
    }
    _defaults: ClassVar[dict[str, Any]] = {
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
    }

    def __init__(
        self,
        text_config: dict[str, Any] | _MuseGlimmerTextHFConfig | None = None,
        vision_config: dict[str, Any]
        | _MuseGlimmerVisionHFConfig
        | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict) or text_config is None:
            text_config = _MuseGlimmerTextHFConfig(**(text_config or {}))
        if isinstance(vision_config, dict) or vision_config is None:
            vision_config = _MuseGlimmerVisionHFConfig(**(vision_config or {}))
        self.text_config = text_config
        self.vision_config = vision_config
        super().__init__(**kwargs)


AutoConfig.register("muse_glimmer", MuseGlimmerHFConfig, exist_ok=True)
AutoConfig.register(
    "muse_glimmer_text", _MuseGlimmerTextHFConfig, exist_ok=True
)


# TODO: drop this shim once bazel pins transformers >= 5.16, which
# ships native hy_v4 (huggingface/transformers#48473).
class HYV4HFConfig(PreTrainedConfig):
    """Local config class for Hy4 (``model_type: hy_v4``).

    Defaults and derivations follow transformers 5.17.0's ``HYV4Config``, except
    that ``num_key_value_heads`` stays as published: MLA expands the latent to
    one KV head per query head, and :class:`HYV4Config` derives that on the
    MAX side.
    """

    model_type = "hy_v4"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_local_experts": "n_routed_experts"}
    _defaults: ClassVar[dict[str, Any]] = {
        "vocab_size": 120832,
        "hidden_size": 2816,
        "intermediate_size": 6912,
        "moe_intermediate_size": 768,
        "num_hidden_layers": 34,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "head_dim": 256,
        "hidden_act": "silu",
        "max_position_embeddings": 262144,
        "initializer_range": 0.006,
        "rms_norm_eps": 1e-5,
        "use_cache": True,
        "pad_token_id": 120002,
        "bos_token_id": 120000,
        "eos_token_id": 120025,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "routed_scaling_factor": 2.827,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "mlp_layer_types": None,
        "layer_types": None,
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_n_heads": 16,
        "indexer_types": None,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "learnable_sink_init": 0.0,
        "swiglu_limit": 10.0,
        "rope_parameters": None,
    }

    def __init__(self, **kwargs: Any) -> None:
        kwargs = {**copy.deepcopy(self._defaults), **kwargs}
        n = kwargs["num_hidden_layers"]
        # transformers >= 5.18 writes DSA layers as "indexed_attention"
        # (huggingface/transformers#48974), which 5.12's layer-type
        # validation rejects.
        kwargs["layer_types"] = [
            "deepseek_sparse_attention" if t == "indexed_attention" else t
            for t in kwargs["layer_types"] or ["deepseek_sparse_attention"] * n
        ]
        if kwargs["mlp_layer_types"] is None:
            kwargs["mlp_layer_types"] = ["dense"] * min(1, n) + [
                "sparse"
            ] * max(n - 1, 0)
        if kwargs["indexer_types"] is None:
            kwargs["indexer_types"] = [
                "full" if i == 0 or (i - 1) % 4 == 0 else "shared"
                for i in range(n)
            ]
        kwargs["qk_head_dim"] = (
            kwargs["qk_nope_head_dim"] + kwargs["qk_rope_head_dim"]
        )
        kwargs["head_dim"] = kwargs["qk_rope_head_dim"]
        super().__init__(**kwargs)
        # The base init pops generation parameters; the reference declares it.
        self.use_cache = kwargs["use_cache"]


AutoConfig.register("hy_v4", HYV4HFConfig, exist_ok=True)


class _HYV4VLVisionHFConfig(PreTrainedConfig):
    """The ``vision_config`` half of a Hy4 VL config, verbatim."""

    model_type = "hy_v4_vl_vision"


# TODO: drop this shim once bazel pins transformers >= 5.24, which ships
# native hy_v4_vl.
class HYV4VLHFConfig(PreTrainedConfig):
    """Local config class for Hy4 VL (``model_type: hy_v4_vl``).

    The text model reads ``text_config``, which is a :class:`HYV4HFConfig`.
    """

    model_type = "hy_v4_vl"
    sub_configs = {
        "text_config": HYV4HFConfig,
        "vision_config": _HYV4VLVisionHFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | HYV4HFConfig | None = None,
        vision_config: dict[str, Any] | _HYV4VLVisionHFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(text_config, HYV4HFConfig):
            text_config = HYV4HFConfig(**(text_config or {}))
        if not isinstance(vision_config, _HYV4VLVisionHFConfig):
            vision_config = _HYV4VLVisionHFConfig(**(vision_config or {}))
        self.text_config = text_config
        self.vision_config = vision_config
        super().__init__(**kwargs)


AutoConfig.register("hy_v4_vl", HYV4VLHFConfig, exist_ok=True)


# TODO(abduld): drop these shims once bazel pins a transformers release that
# ships native hy_v4_flash (huggingface/transformers#50903).
class _HYV4FlashTextHFConfig(PreTrainedConfig):
    """Text config of Hy4-flash (``model_type: hy_v4_flash_text``).

    Defaults and derivations follow ``HYV4FlashTextConfig`` of the pull
    request above. The published ``text_config`` labels itself
    ``hy_v4_flash``, which is dropped here. The ``compressed_indexer_*`` and
    ``swa_*`` aliases of the checkpoint stay as stated, and the canonical
    ``index_kpool`` and ``swa_*`` fields derive from them.
    """

    model_type = "hy_v4_flash_text"
    attribute_map = {"num_local_experts": "n_routed_experts"}
    _defaults: ClassVar[dict[str, Any]] = {
        "vocab_size": 120832,
        "hidden_size": 3072,
        "intermediate_size": 13824,
        "moe_intermediate_size": 1536,
        "num_hidden_layers": 42,
        "num_attention_heads": 32,
        "head_dim": 256,
        "hidden_act": "silu",
        "max_position_embeddings": 1048576,
        "initializer_range": 0.006,
        "rms_norm_eps": 1e-5,
        "use_cache": True,
        "pad_token_id": 120002,
        "bos_token_id": 120000,
        "eos_token_id": 120025,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "n_routed_experts": 512,
        "n_shared_experts": 1,
        "num_experts_per_tok": 16,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "mlp_layer_types": None,
        "layer_types": None,
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_n_heads": 16,
        "index_kpool": 4,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "learnable_sink_init": 0.0,
        "swiglu_limit": 10.0,
        "routed_expert_hidden_size": 1536,
        "sliding_window": 512,
        "swa_num_attention_heads": 64,
        "engram_layer_ids": None,
        "engram_max_ngram_size": 3,
        "engram_n_head_per_ngram": 8,
        "engram_n_embed_per_ngram": 768,
        "engram_layer_head_vocab_sizes": None,
        "engram_pad_id": 120002,
        "engram_fp8_embedding": True,
        "engram_seed": 0,
        "engram_lookup_table_size": 120818,
        "rope_parameters": None,
    }

    def __init__(self, **kwargs: Any) -> None:
        kwargs.pop("model_type", None)
        kwargs = {**copy.deepcopy(self._defaults), **kwargs}
        n = kwargs["num_hidden_layers"]
        if "compressed_indexer_compress_ratio" in kwargs:
            kwargs["index_kpool"] = kwargs["compressed_indexer_compress_ratio"]
        # `to_diff_dict` builds a default instance, whose validator needs both.
        kwargs["layer_types"] = kwargs["layer_types"] or [
            "deepseek_sparse_attention"
            if i < 2 or (i - 1) % 4 == 0
            else "sliding_attention"
            for i in range(n)
        ]
        if kwargs["mlp_layer_types"] is None:
            kwargs["mlp_layer_types"] = ["dense"] + ["sparse"] * (n - 1)
        kwargs["num_key_value_heads"] = kwargs["num_attention_heads"]
        kwargs["qk_head_dim"] = (
            kwargs["qk_nope_head_dim"] + kwargs["qk_rope_head_dim"]
        )
        kwargs["head_dim"] = kwargs["qk_rope_head_dim"]
        for name in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
            kwargs.setdefault(f"swa_{name}", kwargs[name])
        rope_parameters = kwargs.pop("rope_parameters") or {}
        super().__init__(**kwargs)
        self.use_cache = kwargs["use_cache"]
        # Transformers >= 5.18 spells DSA layers "indexed_attention" and the
        # base init rewrites the published spelling to it. Bound after the
        # init so every reader sees the published one.
        self.layer_types: list[str] = [
            "deepseek_sparse_attention" if t == "indexed_attention" else t
            for t in self.layer_types
        ]
        self.rope_parameters = {
            "deepseek_sparse_attention"
            if t == "indexed_attention"
            else t: params
            for t, params in rope_parameters.items()
        }


class _HYV4FlashVisionHFConfig(PreTrainedConfig):
    """Vision config of Hy4-flash.

    The published ``vision_config`` labels itself ``hy_v4_flash``, which
    would resolve back to the top-level config.
    """

    model_type = "hy_v4_flash_vision"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)


class HYV4FlashHFConfig(PreTrainedConfig):
    """Local config class for Hy4-flash (``model_type: hy_v4_flash``)."""

    model_type = "hy_v4_flash"
    sub_configs = {
        "text_config": _HYV4FlashTextHFConfig,
        "vision_config": _HYV4FlashVisionHFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | _HYV4FlashTextHFConfig | None = None,
        vision_config: dict[str, Any] | _HYV4FlashVisionHFConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict) or text_config is None:
            text_config = _HYV4FlashTextHFConfig(**(text_config or {}))
        if isinstance(vision_config, dict) or vision_config is None:
            vision_config = _HYV4FlashVisionHFConfig(**(vision_config or {}))
        self.text_config = text_config
        self.vision_config = vision_config
        super().__init__(**kwargs)


AutoConfig.register("hy_v4_flash", HYV4FlashHFConfig, exist_ok=True)
AutoConfig.register("hy_v4_flash_text", _HYV4FlashTextHFConfig, exist_ok=True)

# Use the native FlintConfig if a transformers release ships one;
# otherwise this passthrough shim covers the "flint" model_type.
try:
    from transformers import FlintConfig as FlintHFConfig
except ImportError:

    class FlintHFConfig(PreTrainedConfig):  # type: ignore[no-redef]
        """Configuration shim for the ``flint`` model type.

        Every field comes from the repo's config.json, and unknown
        keyword arguments become attributes on ``PreTrainedConfig``, so
        no field mapping is needed.
        """

        model_type = "flint"


AutoConfig.register("flint", FlintHFConfig, exist_ok=True)


class ErgoHFConfig(PreTrainedConfig):
    """Local config class for Ergo (``model_type: ergo``).

    The pinned transformers predates Ergo, which ships in 5.25. This derives
    the fields the native ``ErgoConfig`` derives from the published ones: the
    attention and MLP layer schedules, the window under its native name, and
    the RoPE parameters keyed by attention type, ``None`` for the
    full-attention layers, which have no positional encoding. It shadows the
    native class, so delete it once the pin reaches 5.25.
    """

    model_type = "ergo"

    def __init__(self, **kwargs: Any) -> None:
        rope_theta = kwargs.pop("rope_theta", 1_000_000.0)
        rope_parameters = kwargs.pop("rope_parameters", None)
        super().__init__(**kwargs)
        n_layers = kwargs.get("num_hidden_layers", 64)
        if kwargs.get("layer_types") is None:
            every = kwargs.get("global_attention_every_n_layers", 4)
            self.layer_types = [
                "sliding_attention" if (i + 1) % every else "full_attention"
                for i in range(n_layers)
            ]
        if kwargs.get("mlp_layer_types") is None:
            n_dense = kwargs.get("num_dense_blocks", 1)
            self.mlp_layer_types = [
                "dense" if i < n_dense else "sparse" for i in range(n_layers)
            ]
        self.sliding_window = kwargs.get(
            "sliding_window", kwargs.get("local_attention_window", 512)
        )
        if rope_parameters is None:
            rope_parameters = {
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": rope_theta,
                },
                "full_attention": None,
            }
        self.rope_parameters = rope_parameters


AutoConfig.register("ergo", ErgoHFConfig, exist_ok=True)


# TODO: drop these shims once transformers >= 5.20, which ships native
# muse_spark configs.
class _MuseSparkTextHFConfig(_MuseGlimmerSubHFConfig):
    """Shim for the ``muse_spark_text`` model type.

    Defaults and derivations follow transformers 5.20.0's
    ``MuseSparkTextConfig``.
    """

    model_type = "muse_spark_text"
    _defaults: ClassVar[dict[str, Any]] = {
        "vocab_size": 202048,
        "hidden_size": 8192,
        "intermediate_size": 16384,
        "num_hidden_layers": 62,
        "num_attention_heads": 128,
        "num_key_value_heads": 16,
        "head_dim": 64,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "sliding_window": 2048,
        "final_logit_softcapping": 20.0,
        "qk_scale_factor": 5.4730064863875,
        "output_multiplier": 0.1767766952966369,
        "post_norm_eps": 1e-8,
        "hidden_act": "silu",
        "moe_intermediate_size": 4096,
        "num_local_experts": 256,
        "num_experts_per_tok": 8,
        "routed_scaling_factor": 1.0,
        "moe_hidden_size": 4096,
        "residual_gate_temperature": 0.3,
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
    }

    def __init__(self, use_cache: bool = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # The base init drops generation parameters such as use_cache; the
        # reference declares it as a field.
        self.use_cache = use_cache
        n = self.num_hidden_layers
        if getattr(self, "mlp_layer_types", None) is None:
            self.mlp_layer_types = ["sparse"] * n
        if getattr(self, "layer_types", None) is None:
            self.layer_types = [
                "full_attention"
                if (n - 1 - i) % 4 == 0
                else "sliding_attention"
                for i in range(n)
            ]
        # Indexed like layer_types' default, not read from layer_types, as in
        # the reference.
        if getattr(self, "layer_rope_theta", None) is None:
            self.layer_rope_theta = [
                0
                if (n - 1 - i) % 4 == 0
                else self.rope_parameters["rope_theta"]
                for i in range(n)
            ]


class _MuseSparkVisionHFConfig(_MuseGlimmerVisionHFConfig):
    model_type = "muse_spark_vision"
    # The reference leaves rope_parameters unset; its tower accepts only
    # rope_type "axial", which the published config states.
    _defaults: ClassVar[dict[str, Any]] = {
        k: v
        for k, v in _MuseGlimmerVisionHFConfig._defaults.items()
        if k != "rope_parameters"
    }

    # PreTrainedConfig replaces the init of a subclass that defines none with
    # a dataclass init, which would skip the layer_types derivation.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class _MuseSparkAudioHFConfig(PreTrainedConfig):
    """Keeps the audio tower's fields; MAX does not load the tower."""

    model_type = "muse_spark_audio"


class MuseSparkHFConfig(_MuseGlimmerSubHFConfig):
    """Local config class for Muse Spark (``model_type: muse_spark``)."""

    model_type = "muse_spark"
    sub_configs = {
        "text_config": _MuseSparkTextHFConfig,
        "vision_config": _MuseSparkVisionHFConfig,
        "audio_config": _MuseSparkAudioHFConfig,
    }
    _defaults: ClassVar[dict[str, Any]] = {
        "image_token_id": 200092,
        "video_token_id": 200091,
        "audio_token_id": 200038,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
    }

    def __init__(
        self,
        text_config: dict[str, Any] | PreTrainedConfig | None = None,
        vision_config: dict[str, Any] | PreTrainedConfig | None = None,
        audio_config: dict[str, Any] | PreTrainedConfig | None = None,
        **kwargs: Any,
    ) -> None:
        for name, value in (
            ("text_config", text_config),
            ("vision_config", vision_config),
            ("audio_config", audio_config),
        ):
            if not isinstance(value, PreTrainedConfig):
                value = self.sub_configs[name](**(value or {}))
            setattr(self, name, value)
        super().__init__(**kwargs)


AutoConfig.register("muse_spark", MuseSparkHFConfig, exist_ok=True)
AutoConfig.register("muse_spark_text", _MuseSparkTextHFConfig, exist_ok=True)


class _K3DSparkHFConfig(PreTrainedConfig):
    """The Kimi K3 DSpark drafter's config (``model_type: k3_dspark``).

    The drafter's model type, which no transformers release ships. The
    drafter is only ever a ``--draft-model``, so the config is read for its
    fields alone; the architecture module (``kimi_k3_modulev3.dspark``) is
    imported lazily, after this config has already loaded.
    """

    model_type = "k3_dspark"

    def __init__(
        self, max_position_embeddings: int = 262144, **kwargs: Any
    ) -> None:
        self.max_position_embeddings = max_position_embeddings
        super().__init__(**kwargs)
        # transformers 5's ``PreTrainedConfig`` does not keep every unknown
        # kwarg as an attribute, and the drafter reads its own fields off this
        # object.
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


class _MistralLarge4TextHFConfig(PreTrainedConfig):
    """The ``text_config`` half of a Mistral Large 4 config, verbatim.

    ``mistral_large4_text`` is not a transformers model type, and MAX reads
    every text field (the per-layer rope/NoPE, KV-source, indexer and MLP
    schedules, the YaRN parameters, the MLA widths) off this object. Nothing is
    aliased: the checkpoint's field names are the ones the model config reads.

    transformers >= 5.12 standardizes RoPE parameters in ``__post_init__`` and,
    for a scaling rope type such as this checkpoint's ``yarn``, eagerly reads
    ``self.max_position_embeddings`` as the ``original_max_position_embeddings``
    fallback. That field is not a declared field on a bare
    ``PreTrainedConfig``, so it is bound before the base initializer runs.

    The same release validates ``layer_types`` against a closed enum
    (``ALLOWED_LAYER_TYPES``, which lists the sparse-attention spellings of
    other families -- ``deepseek_sparse_attention``, ``minimax_m3_sparse`` --
    but not this checkpoint's ``indexed_attention``), and it reads the field off
    the instance rather than the arguments. So the checkpoint's list is bound
    after the base initializer: the config keeps the field verbatim for every
    reader that serializes it back, and MAX's own schedules come from
    ``indexer_types``, ``no_rope_layers`` and ``mlp_layer_types`` anyway.
    """

    model_type = "mistral_large4_text"

    def __init__(
        self,
        max_position_embeddings: int = 1048576,
        num_nextn_predict_layers: int = 0,
        **kwargs: Any,
    ) -> None:
        self.max_position_embeddings = max_position_embeddings
        # The DeepSeek-V3.2 memory planner reads this to reserve NextN/MTP
        # layers. Mistral Large 4's in-checkpoint drafter is DSpark, not a
        # NextN stack, so it holds no such layer.
        self.num_nextn_predict_layers = num_nextn_predict_layers
        layer_types = kwargs.pop("layer_types", None)
        super().__init__(**kwargs)
        if layer_types is not None:
            self.layer_types = layer_types
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


AutoConfig.register("k3_dspark", _K3DSparkHFConfig, exist_ok=True)


class MuseSparkDSparkHFConfig(PreTrainedConfig):
    """Muse Spark's DSpark drafter (``model_type: muse_spark_dspark``).

    The published config is flat. The properties present it in the
    speculators layout ``DSparkSpeculatorsDraftConfig`` parses; the stored
    fields are kept as published.
    """

    model_type = "muse_spark_dspark"
    speculators_model_type = "dspark"

    @property
    def transformer_layer_config(self) -> dict[str, Any]:
        """The draft layers' geometry, as the speculators layout nests it."""
        keys = (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "hidden_act",
            "layer_types",
            "sliding_window",
            "max_position_embeddings",
        )
        return {
            **{key: getattr(self, key) for key in keys},
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": self.rope_theta,
            },
        }

    @property
    def aux_hidden_state_layer_ids(self) -> list[int]:
        """The tapped layers in vLLM's convention.

        Id ``j`` is the input of target layer ``j``, so one past each layer
        whose output is read.
        """
        return [i + 1 for i in self.dflash_config["target_layer_ids"]]


AutoConfig.register("muse_spark_dspark", MuseSparkDSparkHFConfig, exist_ok=True)


class _MistralLarge4VisionHFConfig(PreTrainedConfig):
    """The ``vision_config`` half of a Mistral Large 4 config, verbatim.

    The Pixtral tower is deferred, but the multimodal wrapper still parses the
    block, and its geometry (patch 14, hidden 2048, 30 layers) is not
    ``PixtralVisionConfig``'s required field set, so it reads as a plain config.
    """

    model_type = "mistral_large4_vision"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)


class MistralLarge4HFConfig(PreTrainedConfig):
    """HuggingFace configuration class for Mistral Large 4 models.

    The checkpoint declares ``model_type: mistral_large4``, which no
    transformers release knows and which the repo cannot resolve through
    ``auto_map``, so ``AutoConfig.from_pretrained`` needs this class. Every
    model field nests under ``text_config`` (and, for the deferred Pixtral
    tower, ``vision_config``), so both become config objects whose fields read
    as attributes; ``MistralLarge4Config.get_text_config`` unwraps the text
    half for the model config and the KV plan.
    """

    model_type = "mistral_large4"
    sub_configs = {
        "text_config": _MistralLarge4TextHFConfig,
        "vision_config": _MistralLarge4VisionHFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | _MistralLarge4TextHFConfig | None = None,
        vision_config: dict[str, Any]
        | _MistralLarge4VisionHFConfig
        | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict) or text_config is None:
            text_config = _MistralLarge4TextHFConfig(**(text_config or {}))
        if isinstance(vision_config, dict) or vision_config is None:
            vision_config = _MistralLarge4VisionHFConfig(
                **(vision_config or {})
            )
        self.text_config = text_config
        self.vision_config = vision_config
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)
        # The DeepSeek-V3.2 spine this architecture forks reads the config flat:
        # its max-length helper and memory planner ask the top-level object for
        # `num_hidden_layers`, `moe_intermediate_size`, `index_topk`,
        # `num_nextn_predict_layers` and the rest, none of which exist above
        # `text_config` here. Expose the text config's every field (its class
        # defaults included, which the file does not repeat) at the top level
        # too, never shadowing one the file set.
        for key, value in text_config.to_dict().items():
            if not hasattr(self, key):
                setattr(self, key, value)


AutoConfig.register("mistral_large4", MistralLarge4HFConfig, exist_ok=True)
AutoConfig.register(
    "mistral_large4_text", _MistralLarge4TextHFConfig, exist_ok=True
)

# The NVFP4 release ships ``params.json`` and weights only: no ``config.json``.
# The family's generator turns that ``params.json`` into the config.json a
# hand-prepared export directory holds, so the model loads from its repo id.
# The key set is the claim: a checkpoint of another family is dropped without
# importing the architecture package to be told it is not ours.
register_config_generator(
    "max.pipelines.architectures.mistral_large4_modulev3.model_config",
    "derive_hf_config",
    params_keys=frozenset({"nope", "dsa", "kv_sharing", "ssmax_scaling"}),
)


# The `inkling2` type is registered above from transformers' own class when the
# release ships one and from the shim otherwise, so the looped checkpoint
# subclasses whichever is in force: a run whose transformers predates the family
# would otherwise skip this registration silently. `AutoConfig.register` will
# not bind one class to a second name, hence a subclass rather than a second
# registration of the same class.
try:
    from transformers import Inkling2Config as _Inkling2Base
except ImportError:
    _Inkling2Base = _Inkling2HFConfig


class Inkling2LoopHFConfig(_Inkling2Base):
    """The looped Inkling 2 checkpoint: the same fields plus `loop_config`."""

    model_type = "inkling2_loop"

    @classmethod
    def from_dict(
        cls, config_dict: dict[str, Any], **kwargs: Any
    ) -> "Inkling2LoopHFConfig":
        """Nests both blocks, whichever base class is in force.

        The shim above nests them in ``__init__``. A transformers release that
        ships ``Inkling2Config`` does not, so the very same checkpoint arrives
        with ``text_config`` a plain mapping there. The looped readers take
        attributes off that block, so this class always leaves here with
        configs, aliases applied.
        """
        config = super().from_dict(config_dict, **kwargs)
        for name, aliases in (
            ("text_config", _Inkling2HFConfig.text_aliases),
            ("vision_config", _Inkling2HFConfig.vision_aliases),
        ):
            block = getattr(config, name, None)
            if isinstance(block, Mapping):
                setattr(
                    config,
                    name,
                    PreTrainedConfig(**_with_aliases(block, aliases)),
                )
        return config


AutoConfig.register("inkling2_loop", Inkling2LoopHFConfig, exist_ok=True)
