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
"""Config for DeepSeek-V4.1-Flash models (ModuleV3).

Unlike V4, the published ``config.json`` nests every model field under
``text_config`` (and the vision encoder's under ``vision_config``); see
``hf_config_shims.DeepseekV41HFConfig``. This config flattens the fields it
needs from ``text_config`` onto itself -- so an arch module always sees a
flat ``DeepseekV41Config``, never a sub-config reach-through. It subclasses
``ArchConfigWithKVCache`` directly, *not* ``DeepseekV3Config``: V3's
``__post_init__`` rejects everything but silu/YaRN, which does not fit
V4.1's compress-RoPE schedule.

Only the fields the layer-role resolver and the KV interface need are
resolved here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from max.driver import Buffer, accelerator_api
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.nn.kv_cache import KVCacheParamInterface, spec_decode_cache_slack
from max.nn.outputs import TapSpec
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    QuantFormat,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import _select_quantization_encoding
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    LogitRowsConfig,
)
from max.pipelines.lib.pipeline_variants.utils import get_rope_theta
from max.pipelines.lib.utils import upper_bounded_default
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from max.pipelines.speculative.config import SpeculativeMethod
from max.pipelines.speculative.spec_adapters import served_spec_methods
from transformers import PreTrainedConfig
from typing_extensions import Self, override

from . import interface
from .vision_encoder import DeepseekV41VisionConfig

if TYPE_CHECKING:
    from .dfly import V41DFlyConfig

# DSpark draft stages when the checkpoint config does not say.
_DEFAULT_DSPARK_STAGES = 3

# The registry name whose adapter answers this trunk's served methods.
_ARCH_NAME = "DeepseekV41ForCausalLM"


def _env_switch(name: str, *, default: bool = True) -> bool:
    unset = "1" if default else "0"
    return os.environ.get(name, unset).strip().lower() not in (
        "0",
        "false",
        "off",
    )


# MXFP8 projections on the cluster split-K matmul (default on).
MXFP8_SPLITK_ENV = "MAX_DSV41_MXFP8_SPLITK"


def mxfp8_splitk_enabled() -> bool:
    """Whether the MXFP8 weights run on the cluster split-K matmul.

    The switch covers ``attn.wo_a``, ``attn.wo_b`` and the shared expert.

    On (default): each weight shape and M takes cluster split-K or a
    pair-CTA GEMM (decode or prefill) where measured faster, and the
    production block-scaled matmul otherwise. Off
    (``MAX_DSV41_MXFP8_SPLITK=0``): production at every size.
    """
    return _env_switch(MXFP8_SPLITK_ENV)


FUSED_SHARED_FFN_ENV = "MAX_DSV41_FUSED_SHARED_FFN"


def fused_shared_ffn_enabled() -> bool:
    """Whether the data-parallel shared expert runs as one op.

    On (``MAX_DSV41_FUSED_SHARED_FFN=1``): ``dsv41.shared_ffn.mxfp8``, whose
    gate_up GEMM writes the quantized SwiGLU itself at decode M, two
    launches in place of three, with the same bits. Off (default): the
    gate_up GEMM, the SwiGLU quantize and the down GEMM as separate ops.
    Read when the graph is built.
    """
    return os.environ.get(FUSED_SHARED_FFN_ENV, "0").strip().lower() in (
        "1",
        "true",
        "on",
    )


SHARED_FFN_SIDE_STREAM_ENV = "MAX_DSV41_SHARED_FFN_SIDE_STREAM"


def shared_ffn_side_stream_enabled() -> bool:
    """Whether the trunk's expert-parallel shared expert runs on a side stream.

    Off by default: the shared FFN runs inline. With
    ``MAX_DSV41_SHARED_FFN_SIDE_STREAM=1`` it forks before the gate and
    overlaps the gate, dispatch, routed FFN and combine. The fork has not
    been measured on the unfused expert-parallel path, so it stays opt-in.
    """
    return _env_switch(SHARED_FFN_SIDE_STREAM_ENV, default=False)


ENGRAM_HOST_GATHER_ENV = "MAX_ENGRAM_HOST_GATHER"


def engram_host_gather_enabled() -> bool:
    """Whether full-table Engram lookups hash and gather on host threads.

    On (default, NVIDIA GPUs): from 1,024 tokens CPU threads read the pinned
    tables and the operands reach the GPU in chunks, so no SM reads the
    tables, and data-parallel forwards run the lookup on a side stream that
    overlaps the layers before the first Engram layer. Smaller steps and
    steps a device graph captures run the GPU kernels, on that side stream
    too. Off (``MAX_ENGRAM_HOST_GATHER=0``, and on other GPUs): the GPU
    kernels at every size, on the main stream.
    """
    return accelerator_api() == "cuda" and _env_switch(ENGRAM_HOST_GATHER_ENV)


ENGRAM_SIDE_STREAM_ENV = "MAX_DSV41_ENGRAM_SIDE_STREAM"
ENGRAM_PROJECT_SIDE_STREAM_ENV = "MAX_DSV41_ENGRAM_PROJECT_SIDE_STREAM"


def engram_side_stream_enabled() -> bool:
    """Whether ModuleV3 overlaps the Engram lookup on a side stream.

    Off by default (``MAX_DSV41_ENGRAM_SIDE_STREAM=1`` opts in). When on,
    the trunk launches ``EngramLookup.full_on_side_stream`` before layer 0
    so the lookup runs in parallel with the layers preceding the first
    Engram layer, joins once before that layer, and reuses the joined
    second layer's operand at the second Engram layer.
    """
    return os.environ.get(ENGRAM_SIDE_STREAM_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def engram_project_side_stream_enabled() -> bool:
    """Whether ModuleV3 also runs both Engram ``wkv`` GEMMs on the side stream.

    Requires ``MAX_DSV41_ENGRAM_SIDE_STREAM=1``. When on, the side-stream
    region produces both layers' projected ``[T, (hc_mult + 1) * hidden]``
    bf16 KV tensors directly; ``engram.gate_masked`` consumes them late at
    each Engram layer with no ``engram.join`` copy and no exposed main-stream
    ``wkv`` GEMM.
    """
    return os.environ.get(
        ENGRAM_PROJECT_SIDE_STREAM_ENV, ""
    ).strip().lower() in ("1", "true", "yes", "on")


MAX_IMAGES_PER_REQUEST = "max_images_per_request"
"""The one ``--vision-config-overrides`` key DeepSeek-V4.1 reads."""


def max_images_per_request(pipeline_config: PipelineConfig) -> int | None:
    """Returns the per-request image cap, ``None`` for no cap.

    Set with ``--vision-config-overrides '{"max_images_per_request": N}'``,
    like a per-prompt multimodal limit. ``0`` serves text only: the vision
    encoder is neither loaded nor planned, and the router rejects any
    request with an image.

    Raises:
        ValueError: On any other override key, or a cap that is not a
            non-negative integer.
    """
    overrides = dict(pipeline_config.model.vision_config_overrides)
    unknown = sorted(overrides.keys() - {MAX_IMAGES_PER_REQUEST})
    if unknown:
        raise ValueError(
            f"DeepSeek-V4.1 vision_config_overrides accepts only "
            f"{MAX_IMAGES_PER_REQUEST!r}, got {unknown}"
        )
    cap = overrides.get(MAX_IMAGES_PER_REQUEST)
    if cap is not None and (
        isinstance(cap, bool) or not isinstance(cap, int) or cap < 0
    ):
        raise ValueError(
            f"{MAX_IMAGES_PER_REQUEST} must be a non-negative integer, "
            f"got {cap!r}"
        )
    return cap


def vision_config(
    pipeline_config: PipelineConfig,
) -> DeepseekV41VisionConfig | None:
    """Returns the config of the vision encoder the deployment builds.

    Returns ``None`` without a tower or with images capped at 0.
    """
    huggingface_config = pipeline_config.model.huggingface_config
    if (
        not interface.has_vision_tower(huggingface_config)
        or max_images_per_request(pipeline_config) == 0
    ):
        return None
    return DeepseekV41VisionConfig.from_hf(
        huggingface_config.vision_config.to_dict(),
        DeepseekV41Config.get_text_config(huggingface_config).hidden_size,
    )


def num_dspark_stages(text_config: Any) -> int:
    """The number of DSpark draft stages the checkpoint declares.

    Checkpoint configs name the count either ``n_mtp_layers`` or
    ``num_nextn_predict_layers``. Zero is a meaningful declaration (a
    checkpoint with no drafter), so only a missing field falls through
    to the default.
    """
    n_mtp_layers = getattr(text_config, "n_mtp_layers", None)
    if n_mtp_layers is not None:
        return n_mtp_layers
    num_nextn_layers = getattr(text_config, "num_nextn_predict_layers", None)
    if num_nextn_layers is not None:
        return num_nextn_layers
    return _DEFAULT_DSPARK_STAGES


def dspark_expert_counts(text_config: Any) -> tuple[int, int]:
    """The drafter MoE's (routed experts, experts per token).

    0 or absent falls back to the trunk's count, and the top-k key appears under either
    ``dspark_num_experts_per_tok`` or ``dspark_n_activated_experts``.
    """
    routed = getattr(text_config, "dspark_n_routed_experts", 0) or int(
        text_config.n_routed_experts
    )
    top_k = (
        getattr(text_config, "dspark_num_experts_per_tok", 0)
        or getattr(text_config, "dspark_n_activated_experts", 0)
        or int(text_config.num_experts_per_tok)
    )
    return int(routed), int(top_k)


def dspark_draft_width(
    speculative: Any,
    target_huggingface_config: Any,
    draft_huggingface_config: Any,
) -> int:
    """The DSpark draft width: the checkpoint's ``dspark_block_size``.

    The KV cache reserves room for this many draft tokens per step.

    Raises:
        ValueError: If a different ``num_speculative_tokens`` is requested.
    """
    del draft_huggingface_config
    text_config = DeepseekV41Config.get_text_config(target_huggingface_config)
    block_size = int(getattr(text_config, "dspark_block_size", 5))
    requested = speculative.num_speculative_tokens
    if requested is not None and requested != block_size:
        raise ValueError(
            "DeepSeek-V4.1 DSpark drafts exactly dspark_block_size="
            f"{block_size} tokens per step (the block size the checkpoint "
            "was trained with); got "
            f"num_speculative_tokens={requested}"
        )
    return block_size


def forward_rows(runtime: Any, max_length: int) -> int:
    """Return the widest query batch allowed by the runtime token budget."""
    # Soft budgeting without chunked prefill permits max_length - 1 extra rows.
    return runtime.max_num_input_tokens or (
        runtime.max_batch_input_tokens - 1 + max_length
    )


def draft_rows(pipeline_config: PipelineConfig) -> int:
    """Return the draft rows a verify step adds; needs ``max_batch_size``."""
    speculative = pipeline_config.speculative
    if (
        speculative is None
        or speculative.speculative_method not in served_spec_methods(_ARCH_NAME)
    ):
        return 0
    max_batch_size = pipeline_config.runtime.max_batch_size
    if max_batch_size is None:
        raise ValueError(
            f"DeepSeek-V4.1 {speculative.speculative_method} needs "
            "max_batch_size, which bounds the draft rows a verification "
            "step adds to the forward's rows"
        )
    return max_batch_size * (speculative.num_speculative_tokens or 0)


def dispatch_rows(pipeline_config: PipelineConfig) -> int:
    """Return input rows plus the draft rows.

    Raises:
        ValueError: If a block draft is enabled without ``max_batch_size``.
    """
    return pipeline_config.runtime.max_batch_input_tokens + draft_rows(
        pipeline_config
    )


def position_capacity(config: DeepseekV41Config) -> int:
    """Return ``max_seq_len`` plus the KV pool's speculative slack."""
    return config.max_seq_len + spec_decode_cache_slack(config.kv_params)


def forward_row_bound(pipeline_config: PipelineConfig, max_length: int) -> int:
    """Return the maximum forward rows, including the draft rows."""
    return forward_rows(pipeline_config.runtime, max_length) + draft_rows(
        pipeline_config
    )


class RoutedExpertFormat(Enum):
    """How the trunk's routed experts are quantized.

    Resolved once from the checkpoint's ``quantization_config``
    (:meth:`from_quantization_config`); the weight adapter, the routed
    experts, the expert-parallel dispatch and the memory planner all follow
    it.
    """

    NVFP4 = "nvfp4"
    """W4A4 from NVIDIA ModelOpt: packed E2M1 weights with an E4M3 scale per
    16, a per-expert global scale and a static activation scale."""

    MXFP4 = "mxfp4"
    """W4A8 as DeepSeek releases it: packed E2M1 weights with an E8M0 scale
    per 32, against activations quantized to MXFP8 (E4M3 with an E8M0 scale
    per 32) at run time, as the reference's ``act_quant(x, 32, "ue8m0")``."""

    @classmethod
    def from_quantization_config(
        cls, quantization_config: Mapping[str, Any] | None
    ) -> RoutedExpertFormat:
        """Returns the format a checkpoint's ``quantization_config`` declares.

        A ModelOpt config (``quant_method: "modelopt"``, ``moe_quant_algo``
        or a ``quantized_layers`` map) is NVFP4, and so is a checkpoint
        without ``quantization_config``.
        DeepSeek's own config, ``expert_dtype: "fp4"`` without either, is
        MXFP4.

        Raises:
            ValueError: If ``quantization_config`` declares neither.
        """
        config = quantization_config or {}
        if (
            not config
            or config.get("quant_method") == "modelopt"
            or config.get("moe_quant_algo") is not None
            or "quantized_layers" in config
        ):
            return cls.NVFP4
        if config.get("expert_dtype") == "fp4":
            return cls.MXFP4
        raise ValueError(
            "DeepSeek-V4.1 routed experts need a ModelOpt NVFP4 "
            "quantization_config or expert_dtype 'fp4'; got "
            f"{dict(config)!r}"
        )

    @classmethod
    def of(cls, huggingface_config: object) -> RoutedExpertFormat:
        """Returns the format of a Hugging Face config, as object or mapping."""
        if isinstance(huggingface_config, Mapping):
            return cls.from_quantization_config(
                huggingface_config.get("quantization_config")
            )
        return cls.from_quantization_config(
            getattr(huggingface_config, "quantization_config", None)
        )

    def weight_quant_config(self) -> QuantConfig:
        """The per-expert weight container's format.

        The experts hold no routed layer index: the config names the
        container (:func:`~max.nn.common_layers.quant_ops.quantized_weight`).
        """
        if self is RoutedExpertFormat.NVFP4:
            return QuantConfig.nvfp4(
                mlp_quantized_layers=(), attn_quantized_layers=()
            )
        return QuantConfig.mxfp4(mlp_quantized_layers=())

    @property
    def dispatch_dtype(self) -> DType:
        """The storage dtype of expert-parallel dispatch rows."""
        if self is RoutedExpertFormat.NVFP4:
            return DType.uint8
        return DType.float8_e4m3fn

    def dispatch_quant_config(self, num_layers: int) -> QuantConfig:
        """The format the expert-parallel dispatch quantizes rows to.

        NVFP4 rows quantize against one static per-layer input scale (the
        modelopt activation format); MXFP4 experts read MXFP8 rows, each
        32-value block scaled by its own max. Either way the experts' gate/up
        runs as the fused SwiGLU grouped matmul, which the graph compiler
        fuses with the down projection into one MegaFFN launch.
        """
        if self is RoutedExpertFormat.MXFP4:
            return replace(
                QuantConfig.mxfp8(mlp_quantized_layers=range(num_layers)),
                can_use_fused_swiglu=True,
            )
        return QuantConfig(
            format=QuantFormat.NVFP4,
            input_scale=InputScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                origin=ScaleOrigin.STATIC,
                dtype=DType.float32,
                block_size=(1, 16),
            ),
            weight_scale=WeightScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                dtype=DType.float8_e4m3fn,
                block_size=(1, 16),
            ),
            mlp_quantized_layers=set(range(num_layers)),
            attn_quantized_layers=set(),
            can_use_fused_swiglu=True,
        )


class EngramTableFormat(Enum):
    """How the checkpoint stores the Engram embed tables' codes.

    Resolved from ``quantization_config``'s ``engram_embed_*`` keys
    (:meth:`from_quantization_config`). Either format carries a UE8M0 scale
    per 32 codes, and either is pinned as E4M3 codes: the gather kernels
    read fixed 256-byte rows.
    """

    FP8 = "fp8"
    """E4M3 codes, pinned as stored."""

    MXFP4 = "mxfp4"
    """E2M1 pairs, low nibble first, at half the pinned width. Every E2M1
    value is exact in E4M3, so the pinned table is bit-identical to an FP8
    table of the same values."""

    @classmethod
    def from_quantization_config(
        cls,
        quantization_config: Mapping[str, Any] | None,
        engram_layer_ids: Sequence[int],
    ) -> EngramTableFormat:
        """Returns the format ``quantization_config`` declares the tables in.

        A config without ``engram_embed_quant`` stores FP8 tables.

        Raises:
            ValueError: If the keys declare another format, block size or
                scale dtype, or ``engram_embed_layers`` other than
                ``engram_layer_ids``: one format serves every table.
        """
        config = quantization_config or {}
        quant = str(config.get("engram_embed_quant", cls.FP8.value)).lower()
        if quant not in {member.value for member in cls}:
            raise ValueError(
                "DeepSeek-V4.1 Engram tables expect quantization_config."
                f"engram_embed_quant 'fp8' or 'mxfp4'; got {quant!r}"
            )
        for key, want in (
            ("engram_embed_block_size", "32"),
            ("engram_embed_scale_dtype", "ue8m0"),
        ):
            value = config.get(key)
            if value is not None and str(value).lower() != want:
                raise ValueError(
                    "DeepSeek-V4.1 Engram tables expect quantization_config."
                    f"{key} {want!r}; got {value!r}"
                )
        layers = config.get("engram_embed_layers")
        want_layers = sorted(int(layer) for layer in engram_layer_ids)
        if layers is not None and (
            sorted(int(layer) for layer in layers) != want_layers
        ):
            raise ValueError(
                "DeepSeek-V4.1 Engram tables expect quantization_config."
                f"engram_embed_layers {want_layers}, the engram_layer_ids; "
                f"got {list(layers)!r}"
            )
        return cls(quant)

    @classmethod
    def of(cls, huggingface_config: object) -> EngramTableFormat:
        """Returns the format of a Hugging Face config, as object or mapping."""
        if isinstance(huggingface_config, Mapping):
            quantization_config = huggingface_config.get("quantization_config")
        else:
            quantization_config = getattr(
                huggingface_config, "quantization_config", None
            )
        text = DeepseekV41Config.get_text_config(huggingface_config)
        return cls.from_quantization_config(
            quantization_config, getattr(text, "engram_layer_ids", ())
        )


@dataclass(kw_only=True)
class DeepseekV41Config(LogitRowsConfig, ArchConfigWithKVCache):
    """Configuration for DeepSeek-V4.1-Flash models (ModuleV3).

    Core dimensions mirror ``text_config`` in the published ``config.json``.
    The KV leaves come from :func:`interface.build_kv_params`, which this
    class delegates to.
    """

    # The NVFP4 checkpoint's dense FP8 + expert NVFP4 blocks, and
    # DeepSeek's own FP8 checkpoint with MXFP4 experts; the routed experts'
    # format reads off ``quantization_config`` (:class:`RoutedExpertFormat`).
    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "float4_e2m1fnx2"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "float4_e2m1fnx2",
        "float8_e4m3fn",
    }

    # MAX-specific fields.
    dtype: DType
    kv_params: KVCacheParamInterface
    devices: list[DeviceRef]
    max_seq_len: int
    quantization_encoding: SupportedEncoding | None = None
    data_parallel_degree: int = 1
    raw_checkpoint_weights: bool = False
    """Declare stored checkpoint tensors; weight-only transforms run in init."""
    routed_expert_format: RoutedExpertFormat = RoutedExpertFormat.NVFP4
    taps: tuple[TapSpec, ...] = ()
    """The hidden-state taps the decoder returns, one output each."""
    max_batch_rows: int = 0
    artifact_export: bool = False
    """``PipelineConfig.artifact_export``: the pipeline is built for a
    pipeline artifact, whose graphs take the decoder replay rows and the
    Engram lookback history unless the text config names them."""
    """The most token rows one forward carries, DSpark drafts included.

    Sizes the RoPE tables' padding tail (:func:`forward_row_bound`); ``0``
    takes ``max_seq_len``, one whole prompt.
    """
    # Core dimensions (``text_config``).
    vocab_size: int = 129280
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    rms_norm_eps: float = 1e-20

    # Attention geometry (``text_config``; ``V41Config`` mirrors these for
    # the interface side).
    num_attention_heads: int = 64
    head_dim: int = 512
    q_lora_rank: int = 1280
    o_groups: int = 8
    o_lora_rank: int = 1024
    hc_mult: int = 4
    # CSA2's SWA leaf window; ``interface.kv_leaf_specs`` reads the same
    # field off its own ``V41Config`` copy of the text config.
    sliding_window: int = 128

    has_vision: bool = False
    """Whether the checkpoint has a vision tower
    (:func:`~.interface.has_vision_tower`): its routers then
    hold ``gate.bias_vl``, the selection bias of image-span rows, as the
    interface's leaf contract declares."""

    vision: DeepseekV41VisionConfig | None = None
    """The vision encoder this deployment serves images with; ``None`` when
    it serves text only (:func:`vision_config`)."""

    image_token_id: int | None = None
    """The token every position of an image span carries."""

    # MoE. Both expert counts are published checkpoint keys, so the config
    # keeps them even where a count has no reader yet.
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    moe_intermediate_size: int = 2304
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0

    # Hash routing is gone in V4.1 (every layer is score-routed); kept as a
    # defaulted-absent field so a checkpoint without the key resolves to 0
    # instead of raising.
    num_hash_layers: int = 0

    # Compressed sparse attention (CSA2). One entry per trunk + DSpark
    # layer; the ratio values are 0 (SWA-only) / 1 / 2.
    compress_ratios: list[int] = field(default_factory=list)

    # Per-layer KV/index source and candidate-pool wiring the layer resolver
    # reads; ``candidate_source_layer_id`` default -1 matches the reference's
    # "no candidate pool" sentinel.
    kv_source_layer_ids: list[int] = field(default_factory=list)
    index_source_layer_ids: list[int] = field(default_factory=list)
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0

    # Engram placement (the layout itself is ABI inputs, not config state).
    engram_layer_ids: list[int] = field(default_factory=list)
    engram_num_embeddings: list[int] = field(default_factory=list)

    # DSpark draft-target taps, read by the DSpark drafter. The SWA leaf's
    # draft rows are sized by the draft-stage count
    # (``interface.V41Config.num_dspark_stages``), not this list: the two
    # only coincide on the published checkpoint.
    dspark_target_layer_ids: list[int] = field(default_factory=list)

    # DSpark draft stage count, resolved from ``n_mtp_layers`` /
    # ``num_nextn_predict_layers``. Declared independent of
    # ``dspark_target_layer_ids``: the checkpoint names both, and only the
    # drafter's build asserts they agree.
    num_dspark_layers: int = 3
    # Token id filling the non-anchor draft-block slots; no safe default.
    dspark_noise_token_id: int | None = None
    # Tokens per draft block, anchor included; also the number of
    # speculative tokens per step (:func:`dspark_draft_width`).
    dspark_block_size: int = 5
    # Width of the Markov head's bigram embedding (``markov_head.embed``).
    dspark_markov_rank: int = 256
    # The drafter MoE's expert counts; 0/absent falls back to the trunk's.
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3

    # The DFly2 drafter's fields, from the drafter checkpoint's
    # ``dfly_config`` block; ``None`` on the trunk.
    dfly: V41DFlyConfig | None = None

    # What a DSpark pairing's batching and graph take beside the weights,
    # which the trunk's ``build_module`` sets: the pinned Engram tables and
    # token map by input name, and the trunk's extras the fused graph takes
    # past the canonical tail.
    engram_static_inputs: dict[str, Buffer] = field(default_factory=dict)

    dspark_trailing_inputs: list[tuple[str, TensorType | BufferType]] = field(
        default_factory=list
    )

    # Sparse indexer top-k, one global constant (not per-layer).
    index_topk: int | None = None
    # Indexer geometry (``text_config``): the MXFP4 index-key width and
    # the scoring heads. The interface's ``V41Config`` keeps its own
    # ``index_head_dim`` copy for the KV leaf geometry; both views
    # require the checkpoint's fields (``resolve_text_fields`` reads
    # them like ``V41Config.from_hf`` does).
    index_n_heads: int = 32
    index_head_dim: int = 128

    # RoPE / YaRN: theta 160000 + YaRN factor 16 on compressed layers,
    # theta 10000 on sliding-window-only layers.
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    compress_rope_theta: float = 160000.0

    def __post_init__(self) -> None:
        self.max_batch_rows = self.max_batch_rows or self.max_seq_len
        if self.swiglu_limit > 0 and (
            np.float32(self.swiglu_limit).view(np.uint32) & 0xFFFF
        ):
            raise ValueError(
                f"swiglu_limit {self.swiglu_limit} is not exact in bfloat16"
            )

    def get_kv_params(self) -> KVCacheParamInterface:
        """The KV cache parameters for this config."""
        return self.kv_params

    def get_max_seq_len(self) -> int:
        """The maximum sequence length the config allows."""
        return self.max_seq_len

    @property
    def target_layer_ids(self) -> list[int]:
        """Returns the trunk layers whose states the DSpark stages read.

        A speculative pairing reads them off its draft's config.
        """
        return self.dspark_target_layer_ids

    @property
    def mask_token_id(self) -> int:
        """The token that fills the DSpark block past its anchor."""
        assert self.dspark_noise_token_id is not None
        return self.dspark_noise_token_id

    @staticmethod
    def get_text_config(huggingface_config: Any) -> Any:
        """Normalizes any supported config form to the text config.

        DeepSeek-V4.1-Flash nests every text field under ``text_config``.
        Callers pass either the ``DeepseekV41HFConfig`` wrapper, its already
        unwrapped text config, or a raw mapping -- either the wrapper dict
        ``to_dict`` emits or a bare text mapping. Mappings become
        attribute-accessible so downstream ``getattr``/field reads work.
        """
        if isinstance(huggingface_config, Mapping):
            if "text_config" in huggingface_config:
                huggingface_config = huggingface_config["text_config"]
            if isinstance(huggingface_config, Mapping):
                return SimpleNamespace(**huggingface_config)
            return huggingface_config
        # No ``text_config`` attribute means the input already *is* the
        # text config; return it unchanged instead of unwrapping again.
        return getattr(huggingface_config, "text_config", huggingface_config)

    @classmethod
    def estimate_vision_cache_entry_bytes(
        cls, huggingface_config: PreTrainedConfig
    ) -> int:
        """Returns the bytes of one largest image span's bf16 embeddings.

        Returns 0 without a tower.
        """
        if not interface.has_vision_tower(huggingface_config):
            return 0
        hidden_size = cls.get_text_config(huggingface_config).hidden_size
        return (
            huggingface_config.vision_config.max_image_tokens * hidden_size * 2
        )

    @classmethod
    def get_vision_cache_row_spec(
        cls, huggingface_config: PreTrainedConfig
    ) -> tuple[int, DType] | None:
        """Returns the row of one image span position: text width, bf16.

        Returns ``None`` without a tower.
        """
        if not interface.has_vision_tower(huggingface_config):
            return None
        hidden_size = cls.get_text_config(huggingface_config).hidden_size
        return hidden_size, DType.bfloat16

    @staticmethod
    def construct_kv_params(
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParamInterface:
        """Delegates to :func:`interface.build_kv_params`.

        ``PipelineModel.get_kv_params`` (the pre-``initialize`` early KV-param
        query) calls ``model_config_cls.construct_kv_params`` on the *raw*
        top-level ``huggingface_config``; ``interface.build_kv_params`` needs
        the attributes DeepSeek-V4.1-Flash nests under ``text_config``, so
        this re-reads them into the interface's ``V41Config`` view.
        ``V41Config.from_hf`` takes a JSON mapping (the shape
        ``to_dict`` produces, with registered sub-configs serialized back
        to nested dicts), so the live ``PreTrainedConfig`` is normalized
        with ``to_dict`` first.

        A speculative configuration resolves to its method and draft width,
        so every leaf's pool params plan for the draft rows a verify step
        appends.

        Raises:
            ValueError: If the speculative method is anything but DSpark or
                DFly2, the pairings this trunk serves, or a method is named
                without its ``num_speculative_tokens`` resolved: the draft
                width sizes the pool's per-request blocks and the state
                ring's depth check, so it cannot stay unset.
        """
        del cache_dtype
        speculative_method: SpeculativeMethod | None = None
        num_draft_tokens = 0
        if pipeline_config.speculative:
            speculative_method = pipeline_config.speculative.speculative_method
            served = served_spec_methods(_ARCH_NAME)
            if speculative_method not in (None, *served):
                raise ValueError(
                    "DeepSeek-V4.1 (ModuleV3) speculates only with"
                    f" {' or '.join(sorted(served))}, not"
                    f" {speculative_method}."
                )
            drafts = pipeline_config.speculative.num_speculative_tokens
            if speculative_method is not None and drafts is None:
                raise ValueError(
                    f"{speculative_method} needs num_speculative_tokens "
                    "resolved before the KV cache is sized."
                )
            num_draft_tokens = drafts or 0
        config = huggingface_config.to_dict()
        return interface.build_kv_params(
            config=interface.V41Config.from_hf(
                config, artifact_export=pipeline_config.artifact_export
            ),
            kv_cache_config=kv_cache_config,
            devices=devices,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            speculative_method=speculative_method,
            num_draft_tokens=num_draft_tokens,
        )

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """The longest sequence that fits the KV cache."""
        text_config = cls.get_text_config(huggingface_config)
        return upper_bounded_default(
            upper_bound=text_config.max_position_embeddings,
            default=model_config.max_length,
        )

    @classmethod
    def resolve_text_fields(
        cls, text_config: PreTrainedConfig
    ) -> dict[str, Any]:
        """Flattens the ``text_config`` fields this config resolves, verbatim.

        Returns the kwargs :meth:`initialize` merges with the fields it
        resolves itself (``dtype``, ``kv_params``, ``devices``, ...). Split
        out so a test can exercise field resolution directly, without
        building a full ``PipelineConfig``.
        """
        return dict(
            vocab_size=text_config.vocab_size,
            hidden_size=text_config.hidden_size,
            num_hidden_layers=text_config.num_hidden_layers,
            rms_norm_eps=text_config.rms_norm_eps,
            num_attention_heads=text_config.num_attention_heads,
            head_dim=text_config.head_dim,
            q_lora_rank=text_config.q_lora_rank,
            o_groups=text_config.o_groups,
            o_lora_rank=text_config.o_lora_rank,
            hc_mult=text_config.hc_mult,
            sliding_window=text_config.sliding_window,
            n_routed_experts=text_config.n_routed_experts,
            n_shared_experts=getattr(text_config, "n_shared_experts", 1),
            num_hash_layers=getattr(text_config, "num_hash_layers", 0),
            moe_intermediate_size=text_config.moe_intermediate_size,
            num_experts_per_tok=text_config.num_experts_per_tok,
            routed_scaling_factor=float(
                getattr(text_config, "routed_scaling_factor", 1.5)
            ),
            swiglu_limit=float(getattr(text_config, "swiglu_limit", 10.0)),
            compress_ratios=list(text_config.compress_ratios),
            kv_source_layer_ids=list(text_config.kv_source_layer_ids),
            index_source_layer_ids=list(text_config.index_source_layer_ids),
            candidate_source_layer_id=text_config.candidate_source_layer_id,
            candidate_topk_blocks=getattr(
                text_config, "candidate_topk_blocks", 0
            ),
            candidate_block_size=getattr(
                text_config, "candidate_block_size", 0
            ),
            engram_layer_ids=list(text_config.engram_layer_ids),
            engram_num_embeddings=list(text_config.engram_num_embeddings),
            dspark_target_layer_ids=list(
                getattr(text_config, "dspark_target_layer_ids", [])
            ),
            num_dspark_layers=num_dspark_stages(text_config),
            dspark_noise_token_id=(
                None
                if (
                    noise := getattr(text_config, "dspark_noise_token_id", None)
                )
                is None
                else int(noise)
            ),
            dspark_block_size=int(getattr(text_config, "dspark_block_size", 5)),
            dspark_markov_rank=int(
                getattr(text_config, "dspark_markov_rank", 256)
            ),
            dspark_n_routed_experts=dspark_expert_counts(text_config)[0],
            dspark_num_experts_per_tok=dspark_expert_counts(text_config)[1],
            index_topk=text_config.index_topk,
            index_n_heads=text_config.index_n_heads,
            index_head_dim=text_config.index_head_dim,
            rope_theta=get_rope_theta(text_config),
            rope_scaling=text_config.rope_scaling,
            compress_rope_theta=text_config.compress_rope_theta,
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
        """Initializes a DeepseekV41Config from pipeline configuration."""
        model_config = model_config or pipeline_config.model
        hf_config = model_config.huggingface_config
        if hf_config is None:
            raise ValueError(
                "HuggingFace config is required for"
                f" '{model_config.model_path}', but config could not be"
                " loaded. Please ensure the model repository contains a"
                " valid config.json file."
            )
        text_config = cls.get_text_config(hf_config)
        kv_cache_config = model_config.kv_cache
        quantization_encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        dtype = supported_encoding_dtype(quantization_encoding)

        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs
        ]

        kv_params = cls.construct_kv_params(
            huggingface_config=hf_config,
            pipeline_config=pipeline_config,
            devices=device_refs,
            kv_cache_config=kv_cache_config,
            cache_dtype=dtype,
        )

        return cls(
            dtype=dtype,
            kv_params=kv_params,
            devices=device_refs,
            max_seq_len=max_seq_len,
            quantization_encoding=quantization_encoding,
            data_parallel_degree=model_config.data_parallel_degree,
            max_batch_rows=forward_row_bound(pipeline_config, max_seq_len),
            artifact_export=pipeline_config.artifact_export,
            routed_expert_format=RoutedExpertFormat.of(hf_config),
            has_vision=interface.has_vision_tower(hf_config),
            vision=vision_config(pipeline_config),
            image_token_id=(
                None
                if (token := getattr(hf_config, "image_token_id", None)) is None
                else int(token)
            ),
            **cls.resolve_text_fields(text_config),
        )
