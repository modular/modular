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
"""Flux2 pipeline config, quantization config and model config."""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass
from typing import Any, ClassVar

from max.driver import Device
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    QuantFormat,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
    WeightSource,
)
from max.pipelines.lib import MAXModelConfigBase, SupportedEncoding
from max.pipelines.lib.config import MAXModelConfig, PipelineConfig
from max.pipelines.lib.interfaces import ArchConfig
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from pydantic import Field
from transformers import PreTrainedConfig
from typing_extensions import Self

logger = logging.getLogger("max.pipelines")

# Text sequence length for FLUX.2 pipelines.
# Note: Text embeddings sent to the denoiser must be padded to this length even
# when the given prompt(s) are shorter. The denoiser uses unmasked non-causal
# attention and the padding tokens function as "registers" or "scratch pad".
FLUX2_TEXT_SEQ_LEN: int = 512


@dataclass(kw_only=True)
class Flux2ArchConfig(ArchConfig):
    """Pipeline-level config for Flux2 (implements ArchConfig; no KV cache)."""

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float4_e2m1fnx2",
    }

    pipeline_config: PipelineConfig
    quantization_encoding: SupportedEncoding | None = None

    def get_max_seq_len(self) -> int:
        """The text sequence length Flux 2 was trained at."""
        return FLUX2_TEXT_SEQ_LEN

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """The fixed text sequence length; the checkpoint does not set it."""
        del huggingface_config, model_config
        return FLUX2_TEXT_SEQ_LEN

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Builds the config from the pipeline configuration."""
        return cls(pipeline_config=pipeline_config)


@dataclass(frozen=True)
class Flux2BlockQuant:
    """Per-Linear NVFP4 quant plan for one ``Flux2TransformerBlock``.

    Each field is the :class:`QuantConfig` to apply to the corresponding
    Linear, or ``None`` to leave it in BF16. Construct via :meth:`resolve`
    from the block index + the checkpoint's ``nvfp4_layers_bfl`` metadata.
    """

    attn_qkv: QuantConfig | None = None
    """Self-attn ``to_q``/``to_k``/``to_v`` (BFL ``img_attn.qkv``)."""
    attn_out: QuantConfig | None = None
    """Self-attn ``to_out[0]`` (BFL ``img_attn.proj``)."""
    added_attn_qkv: QuantConfig | None = None
    """Added-attn ``add_{q,k,v}_proj`` (BFL ``txt_attn.qkv``)."""
    added_attn_out: QuantConfig | None = None
    """Added-attn ``to_add_out`` (BFL ``txt_attn.proj``)."""
    ff: QuantConfig | None = None
    """Image FF ``ff.linear_{in,out}`` (BFL ``img_mlp.{0,2}``)."""
    ff_context: QuantConfig | None = None
    """Text FF ``ff_context.linear_{in,out}`` (BFL ``txt_mlp.{0,2}``)."""

    @classmethod
    def resolve(
        cls,
        block_idx: int,
        base: QuantConfig | None,
        nvfp4_layers_bfl: frozenset[str],
    ) -> Flux2BlockQuant:
        """Resolve the per-Linear plan for ``double_blocks.{block_idx}``.

        BFL's NVFP4 exports embed ``_quantization_metadata`` listing each
        Linear that was quantized; layers absent from the list stay BF16.
        When that metadata isn't available (non-NVFP4 runs, or legacy
        checkpoints without metadata), fall back to the dev-NVFP4 uniform
        pattern: img-side attn + both MLPs quantized, txt-side attn BF16.
        """
        if base is None:
            return cls()
        stored = cls._stored(block_idx, base, nvfp4_layers_bfl)
        if not base.is_int8_w8a8:
            return stored
        # int8 W8A8 quantizes every block Linear of both streams. From an
        # NVFP4 checkpoint, a Linear it stores in NVFP4 decodes that weight
        # first (``base``'s source); the others, and every Linear of a bf16
        # checkpoint, quantize their bf16 weight.
        from_bf16 = dataclasses.replace(base, source_format=None)
        return cls(
            **{
                field.name: getattr(stored, field.name) or from_bf16
                for field in dataclasses.fields(cls)
            }
        )

    @classmethod
    def _stored(
        cls,
        block_idx: int,
        base: QuantConfig,
        nvfp4_layers_bfl: frozenset[str],
    ) -> Flux2BlockQuant:
        """``base`` for each Linear the checkpoint stores in NVFP4."""
        if not nvfp4_layers_bfl:
            # Legacy / dev-NVFP4 default: img-side quantized, txt-side BF16.
            return cls(
                attn_qkv=base,
                attn_out=base,
                added_attn_qkv=None,
                added_attn_out=None,
                ff=base,
                ff_context=base,
            )
        prefix = f"double_blocks.{block_idx}"

        def _for(submod: str) -> QuantConfig | None:
            return base if f"{prefix}.{submod}" in nvfp4_layers_bfl else None

        return cls(
            attn_qkv=_for("img_attn.qkv"),
            attn_out=_for("img_attn.proj"),
            added_attn_qkv=_for("txt_attn.qkv"),
            added_attn_out=_for("txt_attn.proj"),
            ff=_for("img_mlp.0"),
            ff_context=_for("txt_mlp.0"),
        )


def _make_nvfp4_config(num_layers: int, num_single_layers: int) -> QuantConfig:
    """Build a QuantConfig for NVFP4 block-scaled quantization.

    Mirrors the modelopt NVFP4 format used by FLUX.2-NVFP4: block size 16
    on the K axis, static per-tensor input scales, FP8 weight scales.
    """
    # BFL ships scales in 5D TCGEN5 interleaved layout flattened to 2D, but
    # that storage can't be K-sharded by slicing axis 1 (the 5D dims mix rows
    # and K-blocks). ``convert_bfl_nvfp4`` deinterleaves to true ``[M, K//16]``
    # in the graph, so ``scales_pre_interleaved`` stays off and the runtime
    # ``block_scales_interleave`` op rebuilds the 5D layout per-shard.
    all_layers = range(num_layers + num_single_layers)
    return QuantConfig.nvfp4(
        mlp_quantized_layers=all_layers,
        attn_quantized_layers=all_layers,
        embedding_output_dtype=DType.bfloat16,
    )


def _make_int8_w8a8_config(
    num_layers: int,
    num_single_layers: int,
    source_format: str | None = None,
) -> QuantConfig:
    """Build a QuantConfig for symmetric int8 W8A8 quantization (Apple M5).

    Per-output-channel (rowwise) int8 weight scales, RTN-quantized from the
    checkpoint when the weights load; per-token (dynamic colwise) int8
    activation scales computed at runtime inside the fused matmul op. Both
    are symmetric absmax/127 with no zero point. ``source_format`` is
    ``"nvfp4"`` for an NVFP4 checkpoint, whose weights decode to bf16 first.
    """
    input_spec = InputScaleSpec(
        granularity=ScaleGranularity.COLWISE,
        origin=ScaleOrigin.DYNAMIC,
        dtype=DType.float32,
    )
    weight_spec = WeightScaleSpec(
        granularity=ScaleGranularity.ROWWISE,
        dtype=DType.float32,
    )
    all_layers = set(range(num_layers + num_single_layers))
    return QuantConfig(
        input_scale=input_spec,
        weight_scale=weight_spec,
        mlp_quantized_layers=all_layers,
        attn_quantized_layers=all_layers,
        embedding_output_dtype=DType.bfloat16,
        format=QuantFormat.INT8_W8A8,
        source=WeightSource.QUANTIZE,
        source_format=source_format,
    )


def _is_apple_m5_or_newer(device: Device) -> bool:
    """Returns whether ``device`` is an Apple M5-or-newer (Metal) GPU.

    A Metal device's architecture major version is its Apple silicon
    generation. Returns ``False`` for a non-Metal device and for a Metal chip
    the driver cannot identify.
    """
    if device.api != "metal":
        return False
    try:
        return device.architecture_version.major >= 5
    except ValueError:
        return False


_warned_deprecated_env_var = False


def _int8_w8a8_env() -> str | None:
    """Reads the int8 W8A8 env override, honoring the deprecated alias.

    ``APPLE_FLUX2_INT8_W8A8`` is the primary name; when it is unset and the
    deprecated ``FLUX2_KLEIN_INT8_W8A8`` is set, that value is honored with
    a one-time warning (the path is Apple-Metal-only and no longer
    klein-only, hence the rename).
    """
    global _warned_deprecated_env_var
    raw = os.environ.get("APPLE_FLUX2_INT8_W8A8")
    if raw is not None:
        return raw
    raw = os.environ.get("FLUX2_KLEIN_INT8_W8A8")
    if raw is not None and not _warned_deprecated_env_var:
        _warned_deprecated_env_var = True
        logger.warning(
            "FLUX2_KLEIN_INT8_W8A8 is deprecated; use APPLE_FLUX2_INT8_W8A8"
            " instead."
        )
    return raw


def _int8_w8a8_forced(devices: list[Device]) -> bool | None:
    """Tri-state ``APPLE_FLUX2_INT8_W8A8`` override.

    Returns True when the env var forces the int8 W8A8 path on, False when
    it forces it off, and None when unset (the caller picks the device
    default). The int8 W8A8 matmul op is Apple-M5-only, so a force-on
    request with any non-M5 device logs a warning and resolves to False
    instead of raising later at graph build.
    """
    raw = _int8_w8a8_env()
    if raw is None:
        return None
    if raw.lower() not in ("1", "true", "yes"):
        return False
    if devices and all(_is_apple_m5_or_newer(d) for d in devices):
        return True
    logger.warning(
        "APPLE_FLUX2_INT8_W8A8=%s requests the int8 W8A8 path, which is only"
        " implemented for Apple M5 GPUs; ignoring it on devices %s.",
        raw,
        [d.label for d in devices],
    )
    return False


def _int8_w8a8_enabled(
    config_dict: dict[str, Any], devices: list[Device]
) -> bool:
    """Whether the int8 W8A8 path is enabled for a bf16 checkpoint.

    Defaults ON for klein (guidance-distilled, ``guidance_embeds: false``)
    checkpoints when every device is an Apple M5 GPU: measured 1.45x faster
    end-to-end than bf16 at faithful quality (PSNR 34.2 dB / SSIM 0.9966,
    1024x1024 4-step renders on FLUX.2-klein-4B). FLUX.2-dev (no
    ``guidance_embeds`` key, defaults True) and non-M5 devices stay on bf16,
    where int8 quality is unvalidated.

    The ``APPLE_FLUX2_INT8_W8A8`` env var is a two-way override: set to
    ``1``/``true``/``yes`` it forces the path on (on Apple M5 devices --
    elsewhere it logs a warning and falls back to bf16, since the int8 op is
    M5-only), set to anything else it forces bf16, and unset picks the device
    default above. The checkpoint stays bf16 either way (weights are
    RTN-quantized at load).
    """
    forced = _int8_w8a8_forced(devices)
    if forced is not None:
        return forced
    if config_dict.get("guidance_embeds", True):
        # Not a klein/distilled checkpoint (e.g. FLUX.2-dev): stay bf16.
        return False
    return bool(devices) and all(_is_apple_m5_or_newer(d) for d in devices)


class Flux2Config(MAXModelConfigBase):
    """Flux 2 configuration."""

    patch_size: int = 1
    in_channels: int = 128
    out_channels: int | None = None
    num_layers: int = 8
    num_single_layers: int = 48
    attention_head_dim: int = 128
    num_attention_heads: int = 48
    joint_attention_dim: int = 15360
    timestep_guidance_channels: int = 256
    mlp_ratio: float = 3.0
    axes_dims_rope: tuple[int, ...] = (32, 32, 32, 32)
    rope_theta: int = 2000
    eps: float = 1e-6
    guidance_embeds: bool = True
    """If False (Klein/distilled), no guidance embedder weights are expected."""
    dtype: DType = DType.bfloat16
    devices: list[DeviceRef] = Field(default_factory=lambda: [DeviceRef.GPU()])
    """Devices for tensor parallelism. ``len(devices) == 1`` (default) runs
    single-GPU; larger lengths shard the denoiser across the listed devices.
    The first device hosts replicated components and any sub-models that
    stay single-device (text encoder, VAE, etc.).
    """
    quant_config: QuantConfig | None = None
    """Quantization config: NVFP4 when the encoding is float4_e2m1fnx2 (or
    int8 W8A8 from it when ``APPLE_FLUX2_INT8_W8A8`` forces the requant on
    Apple M5), int8 W8A8 for a bf16 checkpoint when the int8 path is
    enabled, and ``None`` otherwise."""

    nvfp4_layers_bfl: frozenset[str] = Field(default_factory=frozenset)
    """BFL-named layers that the checkpoint tagged ``nvfp4`` in its
    ``_quantization_metadata``, e.g. ``double_blocks.0.img_attn.qkv``.
    Empty for non-NVFP4 runs OR for legacy checkpoints without metadata,
    in which case the model falls back to the dev-NVFP4 uniform pattern
    (img-side attn + all MLPs quantized, txt-side attn BF16).
    """

    @classmethod
    def initialize_from_config(
        cls,
        config_dict: dict[str, Any],
        encoding: SupportedEncoding,
        devices: list[Device],
    ) -> Self:
        """Builds the config from the checkpoint's ``config.json``."""
        init_dict = {
            key: value
            for key, value in config_dict.items()
            if key in cls.model_fields
        }
        # For NVFP4, the computation dtype stays bfloat16 (FP4 is only for
        # weights); build the QuantConfig so Linear layers know to use the
        # quantized matmul path.
        quant_config: QuantConfig | None = None
        if encoding == "float4_e2m1fnx2":
            quant_config = _make_nvfp4_config(
                init_dict.get("num_layers", 8),
                init_dict.get("num_single_layers", 48),
            )
            if _int8_w8a8_forced(devices):
                # Opt-in NVFP4 -> int8 W8A8 requant (Apple M5): decode the
                # FP4 weights and round them to int8 as they load, trading
                # the W4A16 path for the faster int8 kernel.
                quant_config = _make_int8_w8a8_config(
                    init_dict.get("num_layers", 8),
                    init_dict.get("num_single_layers", 48),
                    source_format="nvfp4",
                )
        elif encoding == "bfloat16" and _int8_w8a8_enabled(init_dict, devices):
            # int8 W8A8 rides on the bf16 checkpoint (weights RTN-quantized
            # as they load); computation dtype stays bfloat16.
            quant_config = _make_int8_w8a8_config(
                init_dict.get("num_layers", 8),
                init_dict.get("num_single_layers", 48),
            )
        raw_dtype = (
            DType.bfloat16
            if quant_config is not None
            else supported_encoding_dtype(encoding)
        )
        init_dict.update(
            {
                "dtype": raw_dtype,
                "devices": [DeviceRef.from_device(d) for d in devices],
                "quant_config": quant_config,
            }
        )
        return cls(**init_dict)
