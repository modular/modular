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

# Touched to bust a stale CI cache entry; safe to remove.

"""Scaled quantization configuration data structures for models."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, TypeVar, overload

from max.driver import accelerator_api
from max.dtype import DType
from max.graph import DeviceRef, Dim, DimLike, Shape, TensorType, TensorValue
from typing_extensions import Self


class _Invertible(Protocol):
    """A tensor that ``1.0 / tensor`` inverts, such as a ModuleV3 tensor."""

    def __rtruediv__(self, lhs: float, /) -> Self: ...


_InvertibleT = TypeVar("_InvertibleT", bound=_Invertible)

NVFP4_BLOCK_SIZE = 16
"""Inputs covered by one NVFP4 weight block scale."""

MXFP4_BLOCK_SIZE = 32
"""Inputs covered by one MXFP4 weight block scale."""

DISABLE_FUSED_SWIGLU_NVFP4_ENV = "MAX_DISABLE_FUSED_SWIGLU_NVFP4"
"""Environment variable that, set to ``1``, leaves
:attr:`QuantConfig.can_use_fused_swiglu` false wherever a config is built, so
the routed experts keep the unfused gate/up, SwiGLU and requantize chain."""

_MXFP8_BLOCK_SIZE = 32
"""Inputs covered by one MXFP8 weight block scale."""


class ScaleGranularity(Enum):
    """Specifies the granularity of the quantization scale factor.

    Determines whether a scale factor applies per-tensor, per-row (often for
    weights), per-column, or per-block within a tensor.
    """

    TENSOR = "tensor"
    """Per-tensor scaling."""

    ROWWISE = "rowwise"
    """Per-row scaling."""

    COLWISE = "colwise"
    """Per-column scaling."""

    BLOCK = "block"
    """Per-block scaling."""

    def __str__(self):
        return self.value


class ScaleOrigin(Enum):
    """Specifies whether the quantization scale is determined statically or dynamically."""

    STATIC = "static"
    """Scales are pre-computed and loaded with the model weights."""

    DYNAMIC = "dynamic"
    """Scales are computed at runtime based on the input data."""

    @property
    def is_dynamic(self) -> bool:
        """Whether the scale origin is dynamic."""
        return self == ScaleOrigin.DYNAMIC

    @property
    def is_static(self) -> bool:
        """Whether the scale origin is static."""
        return self == ScaleOrigin.STATIC


class QuantFormat(Enum):
    """Identifies the quantization format of a model checkpoint."""

    COMPRESSED_TENSORS_FP8 = "compressed-tensors-fp8"
    """FP8 quantization using the compressed-tensors format."""

    FBGEMM_FP8 = "fbgemm-fp8"
    """FP8 quantization using the FBGEMM format."""

    BLOCKSCALED_FP8 = "blockscaled-fp8"
    """FP8 quantization with block-level scaling."""

    MXFP8 = "mxfp8"
    """Microscaling FP8 (MX) quantization: ``float8_e4m3fn`` data with E8M0
    block scales at a 32-element K granularity. Uses the SM100 block-scaled
    tensor-core MMA (``KIND_MXF8F6F4``) rather than the 128-granularity
    blockwise-FP8 path."""

    NVFP4 = "nvfp4"
    """NVIDIA FP4 quantization format."""

    MXFP4 = "mxfp4"
    """Microscaling FP4 (MX) quantization format."""

    MXFP6 = "mxfp6"
    """Microscaling FP6 (MX) quantization: six-bit elements (E2M3 or E3M2)
    packed four-to-three-bytes, with E8M0 block scales at a 32-element K
    granularity. AMD CDNA4 only: routes to the ``f8f6f4`` block-scaled MFMA,
    which selects the operand format per operand. Chosen over MXFP4 where
    accuracy matters -- E2M3 carries the same 3 mantissa bits as FP8 E4M3, so
    A6W6 lands within ~1.3 dB of A8W8 where A4W4 loses ~13 dB."""

    INT8_W8A8 = "int8-w8a8"
    """Symmetric int8 W8A8: per-output-channel (rowwise) int8 weight scales and
    per-token (dynamic rowwise) int8 activation scales, both symmetric
    absmax/127. Weights are RTN-quantized at load (no pre-quantized checkpoint).
    Apple M5 only: routes to the int8 widening-MMA GEMM
    (``int8_matmul.mojo``)."""


class WeightSource(Enum):
    """Where a quantized weight's bytes come from.

    Orthogonal to :class:`QuantFormat`. The format says what a weight *is*
    once quantized -- its grid, scales and byte layout. The source says how
    it got that way, which decides only what the checkpoint holds and who
    does the quantizing.

    Keeping them apart matters because they are read by different code for
    different reasons. A kernel asks about the format; a weight loader asks
    about the source.
    """

    CHECKPOINT = "checkpoint"
    """Pre-quantized on disk: the checkpoint holds packed data and scales."""

    QUANTIZE = "quantize"
    """Native precision on disk, quantized on the fly at first use."""


@dataclass
class WeightScaleSpec:
    """Specifies how weights are scaled for scaled quantization."""

    granularity: ScaleGranularity
    """The :class:`~max.nn.quant_config.ScaleGranularity` of the weight scale factor application."""

    dtype: DType
    """The :class:`~max.dtype.DType` of the weight scale factor(s)."""

    block_size: tuple[int, int] | None = None
    """The :obj:`tuple[int, int]` of the block size for block-wise scaling."""

    def __post_init__(self):
        if self.granularity == ScaleGranularity.BLOCK:
            if self.block_size is None:
                raise ValueError(
                    "block_size must be specified for block-wise scaling"
                )
            if len(self.block_size) != 2:
                raise ValueError("block_size must be a tuple of two integers")

    @property
    def is_tensor(self) -> bool:
        """Whether the weight scale granularity is per-tensor."""
        return self.granularity == ScaleGranularity.TENSOR

    @property
    def is_rowwise(self) -> bool:
        """Whether the weight scale granularity is row-wise."""
        return self.granularity == ScaleGranularity.ROWWISE

    @property
    def is_colwise(self) -> bool:
        """Whether the weight scale granularity is column-wise."""
        return self.granularity == ScaleGranularity.COLWISE

    @property
    def is_block(self) -> bool:
        """Whether the weight scale granularity is block-wise."""
        return self.granularity == ScaleGranularity.BLOCK


@dataclass
class InputScaleSpec:
    """Specifies how input activations are scaled for scaled quantization."""

    granularity: ScaleGranularity
    """The :class:`~max.nn.quant_config.ScaleGranularity` of the input scale factor application."""

    origin: ScaleOrigin
    """The :class:`~max.nn.quant_config.ScaleOrigin` (static or dynamic) of the input scale factor."""

    dtype: DType
    """The :class:`~max.dtype.DType` of the input scale factor(s)."""

    activation_scale_ub: float | None = None
    """An optional upper bound for dynamic activation scaling."""

    block_size: tuple[int, int] | None = None
    """The :obj:`tuple[int, int]` of the block size for block-wise scaling."""

    def __post_init__(self):
        if self.granularity == ScaleGranularity.BLOCK:
            if self.block_size is None:
                raise ValueError(
                    "block_size must be specified for block-wise scaling"
                )
            if len(self.block_size) != 2:
                raise ValueError("block_size must be a tuple of two integers")

    @property
    def is_tensor(self) -> bool:
        """Whether the input scale granularity is per-tensor."""
        return self.granularity == ScaleGranularity.TENSOR

    @property
    def is_rowwise(self) -> bool:
        """Whether the input scale granularity is row-wise."""
        return self.granularity == ScaleGranularity.ROWWISE

    @property
    def is_colwise(self) -> bool:
        """Whether the input scale granularity is column-wise."""
        return self.granularity == ScaleGranularity.COLWISE

    @property
    def is_block(self) -> bool:
        """Whether the input scale granularity is block-wise."""
        return self.granularity == ScaleGranularity.BLOCK


#: The dtype of a weight stored in each format, as its checkpoint holds it.
#: Formats missing here are not stored by a ModuleV3 container, and report
#: bfloat16. :class:`~max.nn.common_layers.quant_tensor.MXFP8Tensor` and its
#: siblings state the same dtype as ``storage_dtype``; a test keeps the two
#: in step.
_STORAGE_DTYPES: dict[QuantFormat, DType] = {
    QuantFormat.BLOCKSCALED_FP8: DType.float8_e4m3fn,
    QuantFormat.NVFP4: DType.uint8,
    QuantFormat.MXFP8: DType.float8_e4m3fn,
    QuantFormat.MXFP4: DType.uint8,
}


@dataclass
class QuantConfig:
    """Configures scaled quantization settings for a layer or model section.

    For example, to configure NVFP4 block-scaled quantization for all layers
    in a 19-layer model:

    .. code-block:: python

        from max.dtype import DType
        from max.nn.quant_config import QuantConfig, QuantFormat
        from max.nn.quant_config import (
            InputScaleSpec,
            ScaleGranularity,
            ScaleOrigin,
            WeightScaleSpec,
        )

        all_layers = set(range(19))

        input_spec = InputScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            origin=ScaleOrigin.STATIC,
            dtype=DType.float32,
            block_size=(1, 16),
        )
        weight_spec = WeightScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            dtype=DType.float8_e4m3fn,
            block_size=(1, 8),
        )
        config = QuantConfig(
            input_scale=input_spec,
            weight_scale=weight_spec,
            mlp_quantized_layers=all_layers,
            attn_quantized_layers=all_layers,
            format=QuantFormat.NVFP4,
        )
    """

    input_scale: InputScaleSpec
    """:class:`~max.nn.quant_config.InputScaleSpec` for input activation scaling."""

    weight_scale: WeightScaleSpec
    """:class:`~max.nn.quant_config.WeightScaleSpec` for weight scaling."""

    mlp_quantized_layers: set[int]
    """Set of layer indices with quantized MLPs.

    MLPs are quantized on an all-or-nothing basis per layer: either all of
    ``gate_proj``, ``down_proj``, and ``up_proj`` are quantized, or all three
    remain in ``bfloat16``.
    """

    attn_quantized_layers: set[int]
    """Set of layer indices with quantized attention projections.

    Attention projections are quantized on an all-or-nothing basis per layer:
    either all of ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` are
    quantized, or all four remain in ``bfloat16``.
    """

    format: QuantFormat
    """The :class:`~max.nn.quant_config.QuantFormat` identifying the quantization format."""

    embedding_output_dtype: DType | None = None
    """The :class:`~max.dtype.DType` of the output from the embedding layer."""

    shared_experts_weight_dtype: DType | None = None
    """Weight storage dtype for MoE shared-expert MLPs when they differ from routed experts.

    When ``None``, shared experts use the same dtype and quantization as routed experts.
    When set (such as :class:`~max.dtype.DType.bfloat16` for mixed Kimi K2.6 NVFP4
    checkpoints), shared-expert linears omit ``quant_config`` while routed experts
    remain quantized.
    """

    bias_dtype: DType | None = None
    """The :class:`~max.dtype.DType` of bias weights."""

    can_use_fused_mlp: bool = False
    """Whether the quantization scales can be used with fused MLP operations."""

    can_use_fused_swiglu: bool = False
    """Whether to use the fused grouped matmul + SwiGLU + NVFP4/MXFP4/MXFP8 quant
    SM100 kernel for the MoE gate/up projection. When ``True``, the MoE layer
    pre-permutes ``gate_up_proj`` and its scales on the N axis
    (``sigma(2i)=i, sigma(2i+1)=D+i``) and dispatches the internal
    ``grouped_matmul_blocked_swiglu`` kernel wrapper. Defaults to ``False``
    so the chained (matmul -> BF16 -> SwiGLU+quant) path is unchanged."""

    scales_pre_interleaved: bool = False
    """Whether weight scales in the checkpoint are already stored in the 5D
    TCGEN-interleaved layout expected by the FP4 matmul kernel (NVFP4 only).
    Note that scales in the 5D TCGEN-interleaved layout are typically flattened
    to 2D ``[M, K//16]`` in the checkpoint."""

    compressed_tensors_global_scales: bool = False
    """Whether the checkpoint stores the NVFP4 per-tensor scales as
    compressed-tensors does (NVFP4 only).

    compressed-tensors stores ``weight_global_scale`` and
    ``input_global_scale``, the reciprocals of modelopt's ``weight_scale_2``
    and ``input_scale``. Layers declare the stored tensors and invert them in
    the graph, so the matmuls see modelopt's scales either way."""

    _mxfp6_element_format: str = "e2m3"

    source: WeightSource = WeightSource.CHECKPOINT
    """Where the weight's bytes come from. See :class:`WeightSource`."""
    """Which OCP FP6 encoding an MXFP6 checkpoint holds. Read through
    :attr:`mxfp6_format`, which rejects the question for non-MXFP6 configs."""

    report_error: bool = False
    """Whether on-the-fly quantizers print their quantization error.

    Only ModuleV3 quantizers read it, and only when ``source`` is
    :attr:`WeightSource.QUANTIZE`. The graph then also dequantizes each
    quantized weight and prints its error against the native-precision
    source, named after the weight.
    """

    mse_sweep_scales: bool = False
    """Whether an on-the-fly NVFP4 quantizer searches a per-block scale.

    Only :class:`~max.nn.common_layers.quant_tensor.NVFP4TensorQuantizer`
    reads it. When set, each block's scale is the multiplier of its abs-max,
    from 0.25 to 4.0 in steps of 0.1 and always including 1.0, with the
    smallest quantization MSE. When unset (the default), the scale is the
    block's own abs-max. Other formats ignore it.
    """

    targets: tuple[str, ...] = ()
    """Regexes searched for in module paths to pick the linears to quantize.

    Used when ``source`` is :attr:`WeightSource.QUANTIZE` and layers are
    selected by name rather than by :attr:`mlp_quantized_layers` /
    :attr:`attn_quantized_layers` indices. Empty means no name-based wrap.
    """

    error_report_dir: Path | None = None
    """Directory for per-weight quantization error dumps.

    When set with :attr:`report_error`, the compiling session prepares this
    directory for the graph's error prints. A later process that runs the
    graph writes dumps here only if it enables the same debug-print option.
    """

    verbose: bool = False
    """Whether to print the patched module before the on-the-fly quantizer count."""

    source_format: str | None = None
    """Optional storage format of the weights quantized on load.

    ``bf16`` or ``fp8`` asserts what the weights that on-the-fly
    quantization targets are stored as: one stored as anything else raises.
    When unset, each weight's own format decides. ``nvfp4`` says the
    checkpoint stores them as NVFP4:
    :func:`~max.nn.common_layers.quant_ops.quantized_weight` then builds each
    as an NVFP4 container that its quantizer decodes.
    """

    @classmethod
    def blockscaled_fp8(
        cls,
        *,
        mlp_quantized_layers: Iterable[int],
        attn_quantized_layers: Iterable[int],
        block_size: int = 128,
        scale_dtype: DType = DType.float32,
        embedding_output_dtype: DType | None = None,
        bias_dtype: DType | None = None,
    ) -> QuantConfig:
        """Builds a block-scaled FP8 E4M3 config, as in DeepSeek-V3's ``fp8``.

        Each weight has one scale per ``block_size`` x ``block_size`` block.
        Activations are quantized at runtime with one scale per token per
        ``block_size`` inputs.

        Args:
            mlp_quantized_layers: Layer indices whose MLPs are quantized.
            attn_quantized_layers: Layer indices whose attention projections
                are quantized.
            block_size: The side of a weight scale block, and the width of an
                activation scale block.
            scale_dtype: The dtype of the weight and activation scales.
            embedding_output_dtype: The dtype of the embedding output.
            bias_dtype: The dtype of the bias weights.

        Returns:
            The config.
        """
        return cls(
            input_scale=InputScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                origin=ScaleOrigin.DYNAMIC,
                dtype=scale_dtype,
                block_size=(1, block_size),
            ),
            weight_scale=WeightScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                dtype=scale_dtype,
                block_size=(block_size, block_size),
            ),
            mlp_quantized_layers=set(mlp_quantized_layers),
            attn_quantized_layers=set(attn_quantized_layers),
            embedding_output_dtype=embedding_output_dtype,
            bias_dtype=bias_dtype,
            format=QuantFormat.BLOCKSCALED_FP8,
        )

    @classmethod
    def mxfp4(
        cls,
        *,
        mlp_quantized_layers: Iterable[int],
        attn_quantized_layers: Iterable[int] = (),
        embedding_output_dtype: DType | None = None,
        bias_dtype: DType | None = None,
        can_use_fused_mlp: bool = False,
    ) -> QuantConfig:
        """Builds an OCP MXFP4 config with dynamic MXFP8 activations.

        Weights are packed E2M1 codes with one E8M0 scale per 32 inputs.
        Activations are quantized at runtime over the same 32-input blocks.

        Args:
            mlp_quantized_layers: Layer indices whose MLPs are quantized.
            attn_quantized_layers: Layer indices whose attention projections
                are quantized.
            embedding_output_dtype: The dtype of the embedding output.
            bias_dtype: The dtype of the bias weights.
            can_use_fused_mlp: Whether the fused MLP path may be used.

        Returns:
            The config.
        """
        return cls(
            input_scale=InputScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                origin=ScaleOrigin.DYNAMIC,
                dtype=DType.float32,
                block_size=(1, MXFP4_BLOCK_SIZE),
            ),
            weight_scale=WeightScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                dtype=DType.float8_e8m0fnu,
                block_size=(1, MXFP4_BLOCK_SIZE),
            ),
            mlp_quantized_layers=set(mlp_quantized_layers),
            attn_quantized_layers=set(attn_quantized_layers),
            embedding_output_dtype=embedding_output_dtype,
            bias_dtype=bias_dtype,
            format=QuantFormat.MXFP4,
            can_use_fused_mlp=can_use_fused_mlp,
        )

    @classmethod
    def mxfp8(
        cls,
        *,
        mlp_quantized_layers: Iterable[int],
        attn_quantized_layers: Iterable[int] = (),
        embedding_output_dtype: DType | None = None,
        bias_dtype: DType | None = None,
        can_use_fused_mlp: bool = False,
    ) -> QuantConfig:
        """Builds an OCP MXFP8 config with dynamic MXFP8 activations.

        Weights are unpacked E4M3 values with one E8M0 scale per 32 inputs.
        Unlike NVFP4 there is no per-tensor second scale level: MXFP8 is pure
        block scaling, so nothing rescales the matmul output.

        Args:
            mlp_quantized_layers: Layer indices whose MLPs are quantized.
            attn_quantized_layers: Layer indices whose attention projections
                are quantized.
            embedding_output_dtype: The dtype of the embedding output.
            bias_dtype: The dtype of the bias weights.
            can_use_fused_mlp: Whether the fused MLP path may be used.

        Returns:
            The config.
        """
        return cls(
            input_scale=InputScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                origin=ScaleOrigin.DYNAMIC,
                dtype=DType.float8_e8m0fnu,
                block_size=(1, _MXFP8_BLOCK_SIZE),
            ),
            weight_scale=WeightScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                dtype=DType.float8_e8m0fnu,
                block_size=(1, _MXFP8_BLOCK_SIZE),
            ),
            mlp_quantized_layers=set(mlp_quantized_layers),
            attn_quantized_layers=set(attn_quantized_layers),
            embedding_output_dtype=embedding_output_dtype,
            bias_dtype=bias_dtype,
            format=QuantFormat.MXFP8,
            can_use_fused_mlp=can_use_fused_mlp,
        )

    @classmethod
    def nvfp4(
        cls,
        *,
        mlp_quantized_layers: Iterable[int],
        attn_quantized_layers: Iterable[int],
        embedding_output_dtype: DType | None = None,
        bias_dtype: DType | None = None,
        shared_experts_weight_dtype: DType | None = None,
        can_use_fused_mlp: bool = False,
        compressed_tensors_global_scales: bool = False,
    ) -> QuantConfig:
        """Builds an NVFP4 config.

        Weights are packed E2M1 codes with one E4M3 scale per 16 inputs and a
        float32 per-tensor scale. The activation's per-tensor scale is static,
        calibrated into the checkpoint; its 16-input block scales are computed
        at runtime against it.

        Args:
            mlp_quantized_layers: Layer indices whose MLPs are quantized.
            attn_quantized_layers: Layer indices whose attention projections
                are quantized.
            embedding_output_dtype: The dtype of the embedding output.
            bias_dtype: The dtype of the bias weights.
            shared_experts_weight_dtype: The weight dtype of the MoE shared
                experts, when it differs from the routed experts'.
            can_use_fused_mlp: Whether the fused MLP path may be used.
            compressed_tensors_global_scales: Whether the checkpoint stores
                the per-tensor scales as compressed-tensors' global scales
                rather than as modelopt's.

        Returns:
            The config.
        """
        return cls(
            input_scale=InputScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                origin=ScaleOrigin.STATIC,
                dtype=DType.float32,
                block_size=(1, NVFP4_BLOCK_SIZE),
            ),
            weight_scale=WeightScaleSpec(
                granularity=ScaleGranularity.BLOCK,
                dtype=DType.float8_e4m3fn,
                block_size=(1, NVFP4_BLOCK_SIZE),
            ),
            mlp_quantized_layers=set(mlp_quantized_layers),
            attn_quantized_layers=set(attn_quantized_layers),
            embedding_output_dtype=embedding_output_dtype,
            bias_dtype=bias_dtype,
            shared_experts_weight_dtype=shared_experts_weight_dtype,
            format=QuantFormat.NVFP4,
            can_use_fused_mlp=can_use_fused_mlp,
            compressed_tensors_global_scales=compressed_tensors_global_scales,
        )

    @property
    def scales_granularity_mnk(self) -> tuple[int, int, int]:
        """The weight and input scale granularities on the M, N, and K axes."""
        m_input_granularity: int
        k_input_granularity: int
        if self.input_scale.is_block:
            input_block_size = self.input_scale.block_size
            assert input_block_size is not None
            m_input_granularity = input_block_size[0]
            k_input_granularity = input_block_size[1]
        elif self.input_scale.is_colwise:
            m_input_granularity = 1
            k_input_granularity = -1  # one scale shared by one token
        elif self.input_scale.is_tensor:
            m_input_granularity = -1
            k_input_granularity = -1
        else:
            raise ValueError("unsupported input scale granularity")

        n_weight_granularity: int
        k_weight_granularity: int
        if self.weight_scale.is_block:
            weight_block_size = self.weight_scale.block_size
            assert weight_block_size is not None
            n_weight_granularity = weight_block_size[0]
            k_weight_granularity = weight_block_size[1]
        elif self.weight_scale.is_rowwise:
            n_weight_granularity = 1
            k_weight_granularity = -1  # one scale shared by one row
        elif self.weight_scale.is_tensor:
            n_weight_granularity = -1
            k_weight_granularity = -1
        else:
            raise ValueError("unsupported weight scale granularity")

        assert k_input_granularity == k_weight_granularity, (
            "k_input_granularity and k_weight_granularity must be the same"
        )

        return (m_input_granularity, n_weight_granularity, k_input_granularity)

    @property
    def is_static(self) -> bool:
        """``True`` if this input scale is static."""
        return self.input_scale.origin == ScaleOrigin.STATIC

    @property
    def is_dynamic(self) -> bool:
        """``True`` if this input scale is dynamic."""
        return self.input_scale.origin == ScaleOrigin.DYNAMIC

    @property
    def quantizes_on_load(self) -> bool:
        """Whether weights arrive in native precision and are quantized here.

        The format says what weights become; this says whether the
        checkpoint already holds them that way.
        """
        return self.source is WeightSource.QUANTIZE

    @property
    def storage_dtype(self) -> DType:
        """The dtype of a weight as the checkpoint holds it.

        A pre-quantized checkpoint holds the format's own dtype (packed
        ``uint8`` for FP4, ``float8_e4m3fn`` for FP8 and MXFP8). A weight
        quantized on load is bfloat16 on disk, whatever it becomes.
        """
        if self.quantizes_on_load:
            return DType.bfloat16
        return _STORAGE_DTYPES.get(self.format, DType.bfloat16)

    @overload
    def per_tensor_scale(self, stored: None) -> None: ...

    @overload
    def per_tensor_scale(self, stored: TensorValue) -> TensorValue: ...

    @overload
    def per_tensor_scale(self, stored: _InvertibleT) -> _InvertibleT: ...

    def per_tensor_scale(
        self, stored: TensorValue | _Invertible | None
    ) -> TensorValue | _Invertible | None:
        """Returns an NVFP4 per-tensor scale as the quantized ops take it.

        That is modelopt's ``input_scale`` or ``weight_scale_2``. A
        checkpoint with :attr:`compressed_tensors_global_scales` stores the
        reciprocal, which this inverts in the graph. Pass a stack of scales
        rather than each scale, so the graph divides once per stack.

        Args:
            stored: The scale or stack of scales as the checkpoint stores
                them, or ``None``.

        Returns:
            The scales the quantized ops take, or ``None``.
        """
        if stored is None or not self.compressed_tensors_global_scales:
            return stored
        return 1.0 / stored

    @property
    def is_nvfp4(self) -> bool:
        """``True`` if this config represents modelopt NVFP4."""
        return self.format == QuantFormat.NVFP4

    @property
    def is_mxfp4(self) -> bool:
        """Returns ``True`` if this config represents MXFP4 quantization."""
        return self.format == QuantFormat.MXFP4

    @property
    def is_mxfp6(self) -> bool:
        """Returns ``True`` if this config represents MXFP6 quantization."""
        return self.format == QuantFormat.MXFP6

    @property
    def is_mxfp8(self) -> bool:
        """Returns ``True`` if this config represents MXFP8 quantization."""
        return self.format == QuantFormat.MXFP8

    @property
    def is_fp4(self) -> bool:
        """``True`` if this config represents any FP4 variant (NVFP4 or MXFP4)."""
        return self.is_nvfp4 or self.is_mxfp4

    @property
    def mxfp6_format(self) -> str:
        """The FP6 element encoding, ``"e2m3"`` or ``"e3m2"``.

        E2M3 is the default: with 3 mantissa bits against E3M2's 2, it is the
        better choice for weights, whose dynamic range a per-32 block scale
        already absorbs.
        """
        if not self.is_mxfp6:
            raise ValueError(f"not an MXFP6 config: {self.format}")
        return self._mxfp6_element_format

    @property
    def is_mx(self) -> bool:
        """``True`` for any OCP microscaling format (MXFP4, MXFP6 or MXFP8).

        These share the E8M0 per-32-element block scale; NVFP4 is excluded, as
        it scales per 16 elements with an FP8 scale.
        """
        return self.is_mxfp4 or self.is_mxfp6 or self.is_mxfp8

    @property
    def mx_element_dtype(self) -> DType:
        """The dtype of one quantized element, for MX formats.

        This is the *logical* element type, not the storage type: sub-byte MX
        weights are stored as packed :obj:`~max.dtype.DType.uint8` bytes, and
        that spelling cannot say which format the bytes hold -- MXFP4 and MXFP6
        share it. Code that needs to branch on the format should branch on this
        instead of pairing ``dtype == DType.uint8`` with an ``is_mxfp6`` flag.

        Raises:
            ValueError: If this config is not an MX format.
        """
        if self.is_mxfp6:
            return (
                DType.float6_e3m2fn
                if self._mxfp6_element_format == "e3m2"
                else DType.float6_e2m3fn
            )
        if self.is_mxfp4:
            return DType.float4_e2m1fn
        if self.is_mxfp8:
            return DType.float8_e4m3fn
        raise ValueError(f"not an MX config: {self.format}")

    @property
    def is_int8_w8a8(self) -> bool:
        """``True`` if this config represents symmetric int8 W8A8."""
        return self.format == QuantFormat.INT8_W8A8

    def shared_experts_dtype(self, routed_weight_dtype: DType) -> DType:
        """Resolve weight dtype for MoE shared-expert MLPs."""
        if self.shared_experts_weight_dtype is not None:
            return self.shared_experts_weight_dtype
        return routed_weight_dtype

    def shared_experts_use_quant(self, routed_weight_dtype: DType) -> bool:
        """Whether shared experts use the same quantized weights as routed experts."""
        return (
            self.shared_experts_dtype(routed_weight_dtype)
            == routed_weight_dtype
        )

    def quantized_scales_type(
        self, quantized_shape: Shape, device_ref: DeviceRef
    ) -> TensorType:
        """The :class:`~max.graph.TensorType` of the scales tensor after dynamic quantization."""
        if self.is_nvfp4:
            return _nvmxf4f8_scales_type(
                quantized_shape, device_ref, DType.float8_e4m3fn, 16
            )
        elif self.is_mxfp4:
            return _mxfp4_scales_type(quantized_shape, device_ref)
        elif self.is_mxfp6:
            return _mxfp6_scales_type(quantized_shape, device_ref)
        elif self.is_mxfp8:
            return _mxfp8_scales_type(quantized_shape, device_ref)
        elif (
            self.input_scale.block_size is not None
            and self.input_scale.block_size == (1, 128)
        ):
            return _blockwise_fp8_scales_type(quantized_shape, device_ref)
        else:
            raise ValueError("Can not determine the quantized scales type")


def fp4_packed_k(in_dim: int, quant_config: QuantConfig | None) -> int:
    """Returns the packed K dimension for sub-byte MX weights, else ``in_dim``.

    FP4 packs two codes per byte and FP6 packs four codes per three bytes, so
    the on-disk K of a quantized weight is measured in bytes and differs from
    its logical K. Formats whose elements are a whole byte pass through.
    """
    if quant_config is None:
        return in_dim
    if quant_config.is_fp4:
        return in_dim // 2
    if quant_config.is_mxfp6:
        return in_dim * 3 // 4
    return in_dim


def ceildiv(n: DimLike, d: DimLike) -> Dim:
    """Returns the ceiling division of ``n`` by ``d``.

    Args:
        n: The numerator as a ``DimLike`` value.
        d: The denominator as a ``DimLike`` value.

    Returns:
        A :class:`~max.graph.Dim` equal to ceil(n / d).
    """
    return (Dim(n) + Dim(d) - Dim(1)) // Dim(d)


def _blockwise_fp8_scales_type(
    quantized_shape: Shape, device_ref: DeviceRef
) -> TensorType:
    """Returns the TensorType of the blockwise FP8 scales tensor."""
    # Blockwise FP8 quantization uses a transposed layout for the scales tensor.
    return TensorType(
        dtype=DType.float32,
        shape=(ceildiv(quantized_shape[1], 128), quantized_shape[0]),
        device=device_ref,
    )


def _nvmxf4f8_scales_type(
    quantized_shape: Shape,
    device_ref: DeviceRef,
    scales_dtype: DType,
    sf_vector_size: int,
) -> TensorType:
    """Returns the NVFP4/MXFP4/MXFP8 scales ``TensorType`` on NVIDIA GPUs."""
    # Nvidia NVFP4/MXFP4/MXFP8 format requires the scales tensor to be in a
    # 128x4 tiled layout. The follow constant needs to be in sync with those
    # defined in `max/kernels/src/linalg/fp4_utils.mojo`.
    #
    # References:
    # - https://docs.nvidia.com/cuda/cublas/#d-block-scaling-factors-layout

    SF_ATOM_M = [32, 4]
    SF_ATOM_K = 4
    SF_MN_GROUP_SIZE = SF_ATOM_M[0] * SF_ATOM_M[1]  # 128
    scales_dim_0 = ceildiv(quantized_shape[0], SF_MN_GROUP_SIZE)
    scales_dim_1 = ceildiv(quantized_shape[1], sf_vector_size * SF_ATOM_K)
    return TensorType(
        dtype=scales_dtype,
        shape=(
            scales_dim_0,
            scales_dim_1,
            SF_ATOM_M[0],
            SF_ATOM_M[1],
            SF_ATOM_K,
        ),
        device=device_ref,
    )


def _mxfp4_scales_type(
    quantized_shape: Shape, device_ref: DeviceRef
) -> TensorType:
    """Returns the TensorType of the MXFP4 scales tensor."""
    api_name = accelerator_api()
    if api_name == "cuda":
        return _nvmxf4f8_scales_type(
            quantized_shape, device_ref, DType.float8_e8m0fnu, 32
        )
    elif api_name == "hip":
        return TensorType(
            dtype=DType.float8_e8m0fnu,
            shape=(quantized_shape[0], ceildiv(quantized_shape[1], 32)),
            device=device_ref,
        )
    else:
        raise ValueError(f"Unsupported accelerator API: {api_name}")


def _mxfp6_scales_type(
    quantized_shape: Shape, device_ref: DeviceRef
) -> TensorType:
    """Returns the TensorType of the MXFP6 scales tensor.

    Identical to MXFP4's: the scale layout depends only on the 32-element block
    granularity, not on the width of the elements inside the block.
    """
    if accelerator_api() != "hip":
        raise ValueError("MXFP6 is only supported on AMD CDNA4 (gfx950)")
    return TensorType(
        dtype=DType.float8_e8m0fnu,
        shape=(quantized_shape[0], ceildiv(quantized_shape[1], 32)),
        device=device_ref,
    )


def _mxfp8_scales_type(
    quantized_shape: Shape, device_ref: DeviceRef
) -> TensorType:
    """Returns the TensorType of the MXFP8 scales tensor."""
    api_name = accelerator_api()
    if api_name == "cuda":
        return _nvmxf4f8_scales_type(
            quantized_shape, device_ref, DType.float8_e8m0fnu, 32
        )
    elif api_name == "hip":
        # Same plain rank-2 layout as MXFP4 on AMD: both formats scale groups of
        # 32 elements, and the difference (packed nibbles vs one byte) is in the
        # quantized operand, not its scales.
        return TensorType(
            dtype=DType.float8_e8m0fnu,
            shape=(quantized_shape[0], ceildiv(quantized_shape[1], 32)),
            device=device_ref,
        )
    else:
        raise ValueError(f"Unsupported accelerator API: {api_name}")
