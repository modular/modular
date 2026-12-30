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

"""Quantization-aware kernel dispatch."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

from max import functional as F
from max.driver import (
    CPU,
    Device,
    accelerator_api,
    accelerator_architecture_name,
)
from max.dtype import DType
from max.graph import DeviceRef, Dim, Graph, StaticDim, TensorValue
from max.nn._graph_ops import _is_amd_gpu, _is_apple_gpu
from max.nn._graph_ops import (
    grouped_matmul_blocked_swiglu as _grouped_matmul_blocked_swiglu,
)
from max.nn._graph_ops.ep import uses_mx_ep_token_format
from max.nn._weight_utils import new_parameter
from max.nn.activation import GatedActivation
from max.nn.ep import Grouped
from max.nn.ep_config import EPConfig
from max.nn.kernels import (
    apple_int8_w8a8_matmul,
    apple_weight_only_block_scaled_matmul,
    block_scales_interleave,
    dynamic_block_scaled_matmul,
    dynamic_block_scaled_matmul_amd,
    dynamic_scaled_matmul,
    fused_silu,
    fused_silu_quantized,
    grouped_dynamic_block_scaled_matmul_amd,
    grouped_dynamic_scaled_fp8_matmul,
    grouped_matmul_block_scaled,
    grouped_matmul_ragged,
    grouped_quantize_dynamic_block_scaled,
    layer_norm_quantize_dynamic_scaled_float8,
    quantize_dynamic_block_scaled,
    quantize_dynamic_block_scaled_mxfp4,
    quantize_dynamic_scaled_float8,
    rms_norm_quantize_dynamic_scaled_float8_dual,
    silu_quantize_fp8,
)
from max.nn.kernels.quant import (
    _FP8_BF16_ACT_OP,
    _FP8_FUSED_REDUCE_OP,
    _fp8_bf16_act_matmul_op,
    _fp8_fused_reduce_matmul_op,
    grouped_ffn_blockwise_fp8_amd,
    grouped_matmul_blocked_swiglu,
    stack_blockwise_mega_ffn_b,
)
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    QuantFormat,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)
from max.tensor import Tensor
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import DeviceMapping, DeviceMesh
from max.tensor.sharding.placements import Sharded

from .quant_tensor import (
    CompressedTensorsNVFP4Tensor,
    FP8BlockActivation,
    FP8BlockTensor,
    Int8Quantizer,
    Int8Tensor,
    MXFP4Quantizer,
    MXFP4Tensor,
    MXFP8Activation,
    MXFP8Quantizer,
    MXFP8Tensor,
    NVFP4Activation,
    NVFP4Tensor,
    NVFP4TensorQuantizer,
    QuantAwareTensor,
    all_compressed_tensors_nvfp4,
    all_fp8_block,
    all_mxfp4,
    all_mxfp8,
    all_nvfp4,
    values_shape,
)

# NVFP4 packs two float4-e2m1 values per byte and uses one float8_e4m3fn scale
# per 16-element block along K.
_NVFP4_SF_VECTOR_SIZE = 16
# Every OCP MX format uses one float8_e8m0fnu scale per 32-element block.
_MX_SF_VECTOR_SIZE = 32


def is_fp8_block_quantized(quant_config: QuantConfig | None) -> bool:
    """Return ``True`` if ``quant_config`` selects FP8 block-scaled weights."""
    return (
        quant_config is not None
        and quant_config.format == QuantFormat.BLOCKSCALED_FP8
    )


def is_nvfp4_quantized(quant_config: QuantConfig | None) -> bool:
    """Return ``True`` if ``quant_config`` selects NVFP4 block-scaled weights."""
    return quant_config is not None and quant_config.is_nvfp4


def is_mxfp8_quantized(quant_config: QuantConfig | None) -> bool:
    """Return ``True`` if ``quant_config`` selects MXFP8 block-scaled weights."""
    return quant_config is not None and quant_config.is_mxfp8


@dataclass(frozen=True)
class EPDispatchPayload:
    """Named, per-device view of the fused EP dispatch outputs.

    - bf16 dispatch: ``tokens``, ``expert_start``, ``expert_ids``,
      ``usage_stats``.
    - FP8 dispatch: adds ``scales``.
    - NVFP4 dispatch: adds ``scales`` and ``scales_offset``; ``usage_stats`` is
      absent (the NVFP4 grouped matmul synthesizes its own host stats).
    - MXFP8 dispatch in the NVIDIA block-scaled layout: adds ``scales`` and
      ``scales_offset`` beside ``usage_stats``.
    """

    tokens: list[Tensor]
    expert_start: list[Tensor]
    expert_ids: list[Tensor]
    usage_stats: list[Tensor] | None = None
    scales: list[Tensor] | None = None
    scales_offset: list[Tensor] | None = None

    @classmethod
    def from_dispatch(
        cls,
        dispatch_results: list[tuple[Tensor, ...]],
        quant_config: QuantConfig | None,
        ep_config: EPConfig,
    ) -> EPDispatchPayload:
        """Parse the per-device dispatch tuples into named per-column fields.

        Args:
            dispatch_results: Per-device dispatch output tuples: the
                kernel's results before the route, then the grouped matmul
                bounds, as :meth:`from_grouped` builds them.
            quant_config: Routed-expert quant config selecting the format.
            ep_config: EP batch-manager config; its ``dispatch_dtype`` decides
                whether a ``scales`` column is present (a separate axis from the
                weight quant format).
        """
        columns = [
            list(column) for column in zip(*dispatch_results, strict=True)
        ]

        if _dispatch_format(quant_config) == QuantFormat.NVFP4:
            tokens, scales, expert_start, scales_offset, expert_ids, _ = columns
            return cls(
                tokens=tokens,
                expert_start=expert_start,
                expert_ids=expert_ids,
                scales=scales,
                scales_offset=scales_offset,
            )
        dispatch_config = ep_config.dispatch_quant_config
        if (
            dispatch_config is not None
            and dispatch_config.is_mxfp8
            and not uses_mx_ep_token_format(ep_config)
        ):
            # The block-scaled layout pads each expert's scales to whole
            # 128-row tiles, located by a per-expert offset, as NVFP4's do.
            (
                tokens,
                scales,
                expert_start,
                scales_offset,
                expert_ids,
                usage_stats,
            ) = columns
            return cls(
                tokens=tokens,
                expert_start=expert_start,
                expert_ids=expert_ids,
                usage_stats=usage_stats,
                scales=scales,
                scales_offset=scales_offset,
            )
        else:
            fp8_dispatch = (
                ep_config.dispatch_dtype.is_float8()
                and ep_config.dispatch_quant_config is not None
            )
            expert_start, expert_ids, usage_stats = columns[-3:]
            for stat in usage_stats:
                assert stat.device.is_host
            return cls(
                tokens=columns[0],
                expert_start=expert_start,
                expert_ids=expert_ids,
                usage_stats=usage_stats,
                scales=columns[1] if fp8_dispatch else None,
            )

    @classmethod
    def from_grouped(
        cls,
        grouped: Grouped,
        quant_config: QuantConfig | None,
        ep_config: EPConfig,
    ) -> EPDispatchPayload:
        """Splits a :mod:`max.nn.ep` dispatch's results into per-device fields.

        Each device's tuple holds the kernel's results in the kernel's order,
        then the grouped matmul bounds, and :meth:`from_dispatch` parses it.
        So every format keeps the columns that :meth:`from_dispatch` keeps.

        Args:
            grouped: The tokens that a :func:`~max.nn.ep.dispatch` received.
            quant_config: Routed-expert quant config selecting the format.
            ep_config: The expert-parallel configuration of the dispatch.
        """
        fields = (
            grouped.tokens,
            grouped.scales,
            grouped.row_scales,
            grouped.expert_start,
            grouped.scales_offset,
            grouped.expert_ids,
            grouped.bounds,
        )
        n_devices = len(grouped.tokens.local_shards)
        # One dispatch launch builds one bounds tensor that every device
        # reads; a launch per device builds one per device.
        columns = [
            list(field.local_shards) * (n_devices // len(field.local_shards))
            for field in fields
            if field is not None
        ]
        return cls.from_dispatch(
            list(zip(*columns, strict=True)), quant_config, ep_config
        )

    def per_device_tokens(
        self,
        *,
        nvfp4_global_scale: Tensor | Sequence[Tensor] | None = None,
    ) -> Sequence[QuantAwareTensor]:
        """Wrap the raw per-device token columns into activations.

        Args:
            nvfp4_global_scale: Uniform NVFP4 activation scale the dispatch
                quantized with (the max static ``input_scale`` across experts),
                or one copy of it per device; required when the payload
                carries NVFP4 tokens.
        """
        if (
            self.scales_offset is not None
            and self.scales is not None
            and self.scales[0].dtype == DType.float8_e8m0fnu
        ):
            return [
                MXFP8Activation(data=d, scales=s, scales_offset=o)
                for d, s, o in zip(
                    self.tokens, self.scales, self.scales_offset, strict=True
                )
            ]
        if self.scales_offset is not None:
            assert self.scales is not None and nvfp4_global_scale is not None, (
                "NVFP4 tokens require dispatch scales and the uniform scale"
            )
            global_scales = (
                [nvfp4_global_scale] * len(self.tokens)
                if isinstance(nvfp4_global_scale, Tensor)
                else nvfp4_global_scale
            )
            return [
                NVFP4Activation(
                    data=d,
                    scales=s,
                    input_scale=g,
                    scales_offset=o,
                )
                for d, s, o, g in zip(
                    self.tokens,
                    self.scales,
                    self.scales_offset,
                    global_scales,
                    strict=True,
                )
            ]
        if self.scales is not None:
            return [
                FP8BlockActivation(data=d, scales=s)
                for d, s in zip(self.tokens, self.scales, strict=True)
            ]
        return self.tokens


def _dispatch_format(quant_config: QuantConfig | None) -> QuantFormat | None:
    """The weight format a grouped matmul will see, or ``None`` if unquantized.

    A quantize-on-load config still becomes this format. The quantizer is
    that format's container, and :func:`grouped_matmul` takes the
    container's path.
    """
    if quant_config is None:
        return None
    return quant_config.format


def ep_requires_dispatch_scales(quant_config: QuantConfig | None) -> bool:
    """Return ``True`` if the EP dispatch kernel needs input scales.

    Takes a routed-expert config. The answer decides how many columns
    :meth:`EPDispatchPayload.from_dispatch` unpacks, so it describes the
    kernel's output shape rather than a preference.

    Raises:
        NotImplementedError: if the config quantizes weights on load. Those
            weights are still native precision when the dispatch runs, and
            answering would decide the payload shape by default.
    """
    if quant_config is not None and quant_config.quantizes_on_load:
        raise NotImplementedError(
            "Dispatch does not support weights quantized on load; got "
            f"source={quant_config.source.value} for "
            f"{quant_config.format.value}. Load a pre-quantized checkpoint "
            "for routed-expert weights."
        )
    return _dispatch_format(quant_config) == QuantFormat.NVFP4


def moe_requires_scales_offsets(quant_config: QuantConfig | None) -> bool:
    """Return ``True`` if the MoE index kernel needs scales offsets.

    The block-scaled grouped matmuls (NVFP4 and MXFP8) read the activation
    scales at per-expert offsets. That follows the format, including when
    the weight is quantized on load: the quantizer is the format's container,
    and :func:`grouped_matmul` requires the offsets for it.
    """
    return _dispatch_format(quant_config) in (
        QuantFormat.NVFP4,
        QuantFormat.MXFP8,
    )


#: The container a pre-quantized checkpoint loads into, per format. Adding a
#: format is an entry here, not a branch in :func:`quantized_weight`.
class _ContainerFactory(Protocol):
    """Builds a zero-filled container for a pre-quantized checkpoint.

    The registries hold classes, so this describes the class object rather
    than the instance. What a format must supply is the ability to build an
    unloaded parameter -- not a common base class, which is why this is a
    protocol and not ``type[QTensor]``.
    """

    def zeros(
        self, shape: tuple[int, int], *, block_size: tuple[int, int]
    ) -> QuantAwareTensor: ...


class _QuantizerFactory(Protocol):
    """Wraps a weight, quantizing it on first use.

    The weight is a native-precision tensor, or an FP8 or NVFP4 container
    that the wrapper decodes first.
    """

    def __call__(
        self,
        tensor: Tensor | FP8BlockTensor | NVFP4Tensor,
        block_size: tuple[int, int],
        *,
        report_error: bool = False,
        mse_sweep_scales: bool = False,
    ) -> QuantAwareTensor: ...


_CONTAINERS: dict[QuantFormat, _ContainerFactory] = {
    QuantFormat.BLOCKSCALED_FP8: FP8BlockTensor,
    QuantFormat.NVFP4: NVFP4Tensor,
    QuantFormat.MXFP8: MXFP8Tensor,
    QuantFormat.MXFP4: MXFP4Tensor,
}

#: The wrapper that quantizes a native-precision weight on first use. Only
#: formats that can be produced on the fly appear here, which is why this is
#: a separate mapping rather than a field on the container.
_QUANTIZERS: dict[QuantFormat, _QuantizerFactory] = {
    QuantFormat.NVFP4: NVFP4TensorQuantizer,
    QuantFormat.MXFP8: MXFP8Quantizer,
    QuantFormat.MXFP4: MXFP4Quantizer,
    QuantFormat.INT8_W8A8: Int8Quantizer,
}


def routed_weight_dtype(quant_config: QuantConfig | None) -> DType:
    """The storage dtype :func:`quantized_weight` picks for ``quant_config``.

    bfloat16 without a config; otherwise :attr:`QuantConfig.storage_dtype`.
    """
    if quant_config is None:
        return DType.bfloat16
    return quant_config.storage_dtype


def quantize_on_load(
    weight: Tensor | FP8BlockTensor | NVFP4Tensor, quant_config: QuantConfig
) -> QuantAwareTensor:
    """Wraps ``weight`` in the quantizer of ``quant_config``'s format.

    ``weight`` is a native-precision tensor, or an :class:`FP8BlockTensor`
    or :class:`NVFP4Tensor` that the quantizer decodes to bfloat16 first. It
    keeps whatever placement it has.

    Raises:
        ValueError: If ``quant_config`` does not quantize on load, or its
            format has no on-the-fly quantizer.
    """
    if not quant_config.quantizes_on_load:
        raise ValueError(
            "quantize_on_load needs a config that quantizes on load; got "
            f"source={quant_config.source.value}"
        )
    if quant_config.format not in _QUANTIZERS:
        known = ", ".join(sorted(f.value for f in _QUANTIZERS))
        raise ValueError(
            f"Quant type {quant_config.format} is not yet supported for "
            f"on-the-fly quantization; known: {known}."
        )
    # A rowwise scale has no block size of its own: its block is one row.
    block_size = quant_config.weight_scale.block_size or (
        1,
        int(values_shape(weight)[-1]),
    )
    return _QUANTIZERS[quant_config.format](
        weight,
        block_size=block_size,
        report_error=quant_config.report_error,
        mse_sweep_scales=quant_config.mse_sweep_scales,
    )


def _on_load_source(
    shape: tuple[int, int], quant_config: QuantConfig
) -> Tensor | NVFP4Tensor:
    """The parameter a quantize-on-load weight's checkpoint bytes fill.

    An NVFP4 source loads as the NVFP4 container, packed data and scales.
    Otherwise the bytes are native precision.
    """
    if quant_config.source_format == "nvfp4":
        return NVFP4Tensor.zeros(shape)
    # Pinned, not left to the ambient default. `Tensor.zeros` picks float32
    # on CPU and bfloat16 on an accelerator, which would make a parameter's
    # dtype depend on the hardware present when it is built -- and disagree
    # with `QuantConfig.storage_dtype`, which tells callers what the
    # checkpoint holds.
    return Tensor.zeros(shape, dtype=quant_config.storage_dtype)


def quantized_weight(
    out_dim: int,
    in_dim: int,
    quant_config: QuantConfig | None,
) -> QuantAwareTensor:
    """Build a Linear-shaped ``[out_dim, in_dim]`` weight parameter.

    The result is the *unloaded* parameter the weight loader binds into, so
    its dtype has to match what the checkpoint holds: a quantized container
    when the bytes are pre-quantized, a float tensor wrapped in a quantizer
    when they are not.

    There are three cases to consider: no config, a pre-quantized checkpoint,
    and quantize-on-load. A weight quantized on load from an NVFP4
    checkpoint (``quant_config.source_format == "nvfp4"``) loads into an
    :class:`NVFP4Tensor` that its quantizer decodes.

    With ``quant_config.report_error``, a quantize-on-load weight also
    prints its quantization error when it is quantized (see
    :class:`~.quant_tensor._Quantizer`).

    Raises:
        ValueError: If ``quant_config.report_error`` is set but the weight is
            not quantized on load, so there is no quantization to measure.
    """
    shape = (int(out_dim), int(in_dim))
    if quant_config is None:
        return new_parameter(shape)
    if quant_config.report_error and not quant_config.quantizes_on_load:
        raise ValueError(
            "report_error needs a weight that is quantized on load; "
            "there is no quantization to measure otherwise"
        )

    if quant_config.quantizes_on_load:
        return quantize_on_load(
            _on_load_source(shape, quant_config), quant_config
        )
    if quant_config.format not in _CONTAINERS:
        known = ", ".join(sorted(f.value for f in _CONTAINERS))
        raise ValueError(
            f"Quant type {quant_config.format} is not yet supported; "
            f"known: {known}."
        )
    block_size = quant_config.weight_scale.block_size
    assert block_size is not None
    # The same format, stored with compressed-tensors' global scales.
    container: _ContainerFactory = (
        CompressedTensorsNVFP4Tensor
        if quant_config.compressed_tensors_global_scales
        else _CONTAINERS[quant_config.format]
    )
    return container.zeros(shape, block_size=block_size)


def stack_blockwise_mega_ffn(
    experts: Sequence[Sequence[QuantAwareTensor]], device: Device
) -> FP8BlockTensor:
    """Stacks FP8 expert weights in the blockwise MegaFFN's 32-byte-lane order.

    As :func:`stack` of each expert's projections concatenated along ``N``,
    with each expert's weight bytes permuted the way the op reads them. The
    host permutes each expert and copies it into ``device``'s stack.

    Args:
        experts: Each expert's :class:`FP8BlockTensor` projections in slot
            order, concatenated in the order given: ``[gate, up]`` or
            ``[down]``.
        device: The device the experts run on.

    Returns:
        The permuted weight stack and the row-major scale stack.
    """
    # The op reads the projections from the host: a join, stack or permute
    # on the device leaves a temporary freed between resident stacks, and
    # those holes left a 0.9-utilization KV cache no contiguous block.
    host = [[_fp8_block_on(p, CPU()) for p in ps] for ps in experts]
    first = host[0][0]
    weight = stack_blockwise_mega_ffn_b(
        [p.weight for ps in host for p in ps],
        len(host),
        DeviceRef.from_device(device),
    )
    scales = F.stack(
        [
            F.concat([p.weight_scale_inv for p in ps], axis=0)
            if len(ps) > 1
            else ps[0].weight_scale_inv
            for ps in host
        ],
        axis=0,
    )
    return FP8BlockTensor(
        weight=weight,
        weight_scale_inv=scales.to(device),
        block_size=first.block_size,
    )


def join_projections(
    projections: Sequence[QuantAwareTensor],
) -> QuantAwareTensor:
    """Returns one expert's projections concatenated along ``N``."""
    if len(projections) == 1:
        return projections[0]
    return concat_weights(*projections, axis=0)


def _fp8_block_on(weight: QuantAwareTensor, device: Device) -> FP8BlockTensor:
    assert isinstance(weight, FP8BlockTensor)
    return FP8BlockTensor(
        weight=weight.weight.to(device),
        weight_scale_inv=weight.weight_scale_inv.to(device),
        block_size=weight.block_size,
    )


def stack(items: list[QuantAwareTensor], axis: int = 0) -> QuantAwareTensor:
    """Stack a homogeneous bundle along ``axis``, dispatching on quant type.

    For FP8 items, both leaves (``weight`` and ``weight_scale_inv``) are stacked and
    rewrapped in an :class:`FP8BlockTensor`; for plain tensors the list is
    stacked directly. Companion to :func:`concat_weights`.

    Args:
        items: Homogeneous list of :class:`QuantAwareTensor`s (all plain
            tensors, or all :class:`FP8BlockTensor`s).
        axis: Axis to stack along (a new dimension is inserted here).

    Returns:
        A single stacked :class:`QuantAwareTensor` of the same kind as
        ``items``.
    """
    first = items[0]
    if isinstance(first, CompressedTensorsNVFP4Tensor):
        assert all_compressed_tensors_nvfp4(items)
        # Stacked before they are inverted: one division per stack.
        return CompressedTensorsNVFP4Tensor(
            weight=F.stack([w.weight for w in items], axis=axis),
            weight_scale=F.stack([w.weight_scale for w in items], axis=axis),
            weight_global_scale=F.stack(
                [w.weight_global_scale for w in items], axis=axis
            ),
            input_global_scale=F.stack(
                [w.input_global_scale for w in items], axis=axis
            ),
            block_size=first.block_size,
        ).as_nvfp4()
    if isinstance(first, FP8BlockTensor):
        assert all_fp8_block(items)
        return FP8BlockTensor(
            weight=F.stack([w.weight for w in items], axis=axis),
            weight_scale_inv=F.stack(
                [w.weight_scale_inv for w in items], axis=axis
            ),
            block_size=first.block_size,
        )
    if isinstance(first, NVFP4Tensor):
        assert all_nvfp4(items)
        return NVFP4Tensor(
            weight=F.stack([w.weight for w in items], axis=axis),
            weight_scale=F.stack([w.weight_scale for w in items], axis=axis),
            weight_scale_2=F.stack(
                [w.weight_scale_2 for w in items], axis=axis
            ),
            input_scale=F.stack([w.input_scale for w in items], axis=axis),
            block_size=first.block_size,
        )
    if isinstance(first, MXFP8Tensor):
        assert all_mxfp8(items)
        return MXFP8Tensor(
            weight=F.stack([w.weight for w in items], axis=axis),
            weight_scale=F.stack([w.weight_scale for w in items], axis=axis),
            block_size=first.block_size,
        )
    if isinstance(first, MXFP4Tensor):
        assert all_mxfp4(items)
        return MXFP4Tensor(
            weight=F.stack([w.weight for w in items], axis=axis),
            weight_scale=F.stack([w.weight_scale for w in items], axis=axis),
            block_size=first.block_size,
        )
    assert all(isinstance(w, Tensor) for w in items)
    return F.stack(list(items), axis=axis)


def combine_quant_per_device(
    items: list[QuantAwareTensor],
    combine: Callable[[list[Tensor]], list[Tensor]],
    *,
    global_scale_items: list[QuantAwareTensor] | None = None,
) -> list[QuantAwareTensor]:
    """Map a per-device leaf transform over a homogeneous bundle.

    ``combine`` merges all items' tensors for one leaf into a per-device list
    (one tensor per mesh device) — for example, a TP shard-and-stack.  For FP8 input,
    ``combine`` is applied to the ``weight`` and ``weight_scale_inv`` leaves
    independently and the per-device leaves are zipped back into one
    :class:`FP8BlockTensor` per device, so the FP8 invariant (``weight`` and
    ``weight_scale_inv`` are each a single :class:`~max.tensor.Tensor`)
    is preserved without the caller transposing a struct-of-lists into a
    list-of-structs.  For plain tensors the per-device list is returned as-is.

    ``combine`` must be leaf-agnostic — read any per-leaf difference (such as the
    block-scale leaf's smaller trailing dim) off the leaf tensors' own shapes
    rather than branching on which leaf it is.

    Args:
        items: Homogeneous list of :class:`QuantAwareTensor`s (all plain
            tensors, or all :class:`FP8BlockTensor`s).
        combine: Callable that merges a list of leaf tensors into a per-device
            list of tensors.
        global_scale_items: Items to read the NVFP4 per-tensor scales from, when
            ``items`` holds more than one entry per expert. The TP gate/up
            bundle interleaves each expert's gate and up weights, which share
            one global scale (see :func:`concat_nvfp4`), so stacking over
            ``items`` would give two entries per expert. Defaults to ``items``.

    Returns:
        One :class:`QuantAwareTensor` per device. For FP8 input, each is an
        :class:`FP8BlockTensor` whose ``weight``/``weight_scale_inv`` are that device's
        leaves; for plain tensors, the per-device list is returned directly.
    """
    first = items[0]
    if isinstance(first, FP8BlockTensor):
        assert all_fp8_block(items)
        data = combine([w.weight for w in items])
        weight_scale_inv = combine([w.weight_scale_inv for w in items])
        return [
            FP8BlockTensor(
                weight=d, weight_scale_inv=s, block_size=first.block_size
            )
            for d, s in zip(data, weight_scale_inv, strict=True)
        ]
    if isinstance(first, CompressedTensorsNVFP4Tensor):
        assert all_compressed_tensors_nvfp4(items)
        ct_scale_items = (
            items if global_scale_items is None else global_scale_items
        )
        assert all_compressed_tensors_nvfp4(ct_scale_items)
        data = combine([w.weight for w in items])
        weight_scale = combine([w.weight_scale for w in items])
        # Stacked before they are inverted: one division per stack.
        weight_scale_2 = 1.0 / F.stack(
            [w.weight_global_scale for w in ct_scale_items], axis=0
        )
        input_scale = 1.0 / F.stack(
            [w.input_global_scale for w in ct_scale_items], axis=0
        )
        return [
            NVFP4Tensor(
                weight=d,
                weight_scale=s,
                weight_scale_2=weight_scale_2,
                input_scale=input_scale,
                block_size=first.block_size,
            )
            for d, s in zip(data, weight_scale, strict=True)
        ]
    if isinstance(first, NVFP4Tensor):
        assert all_nvfp4(items)
        scale_items = (
            items if global_scale_items is None else global_scale_items
        )
        assert all_nvfp4(scale_items)
        data = combine([w.weight for w in items])
        weight_scale = combine([w.weight_scale for w in items])
        weight_scale_2 = F.stack(
            [w.weight_scale_2 for w in scale_items], axis=0
        )
        input_scale = F.stack([w.input_scale for w in scale_items], axis=0)
        return [
            NVFP4Tensor(
                weight=d,
                weight_scale=s,
                weight_scale_2=weight_scale_2,
                input_scale=input_scale,
                block_size=first.block_size,
            )
            for d, s in zip(data, weight_scale, strict=True)
        ]
    if isinstance(first, MXFP8Tensor):
        assert all_mxfp8(items)
        data = combine([w.weight for w in items])
        weight_scale = combine([w.weight_scale for w in items])
        return [
            MXFP8Tensor(weight=d, weight_scale=s, block_size=first.block_size)
            for d, s in zip(data, weight_scale, strict=True)
        ]
    plain = [w for w in items if isinstance(w, Tensor)]
    result: list[QuantAwareTensor] = [*combine(plain)]
    return result


def stack_device_shards(
    shards: Sequence[QuantAwareTensor], axis: int, mesh: DeviceMesh
) -> QuantAwareTensor:
    """Reassembles a per-device weight-shard bundle into one ``Sharded`` tensor."""
    if len(shards) == 1:
        return shards[0]
    mapping = DeviceMapping(mesh, (Sharded(axis=axis),))
    first = shards[0]
    if isinstance(first, FP8BlockTensor):
        assert all_fp8_block(shards)
        return FP8BlockTensor(
            weight=Tensor.from_shard_values(
                [TensorValue(s.weight) for s in shards], mapping
            ),
            weight_scale_inv=Tensor.from_shard_values(
                [TensorValue(s.weight_scale_inv) for s in shards], mapping
            ),
            block_size=first.block_size,
        )
    if isinstance(first, NVFP4Tensor):
        assert all_nvfp4(shards)
        return NVFP4Tensor(
            weight=Tensor.from_shard_values(
                [TensorValue(s.weight) for s in shards], mapping
            ),
            weight_scale=Tensor.from_shard_values(
                [TensorValue(s.weight_scale) for s in shards], mapping
            ),
            weight_scale_2=first.weight_scale_2,
            input_scale=first.input_scale,
            block_size=first.block_size,
        )
    if isinstance(first, MXFP8Tensor):
        assert all_mxfp8(shards)
        return MXFP8Tensor(
            weight=Tensor.from_shard_values(
                [TensorValue(s.weight) for s in shards], mapping
            ),
            weight_scale=Tensor.from_shard_values(
                [TensorValue(s.weight_scale) for s in shards], mapping
            ),
            block_size=first.block_size,
        )
    return Tensor.from_shard_values(
        [TensorValue(s) for s in shards if isinstance(s, Tensor)], mapping
    )


def concat_weights(
    *weights: QuantAwareTensor, axis: int = 0
) -> QuantAwareTensor:
    """Concatenate weights along ``axis``, dispatching on the weight type."""
    if not weights:
        raise ValueError("concat_weights requires at least one tensor")
    if isinstance(weights[0], FP8BlockTensor):
        assert all_fp8_block(weights), (
            "concat_weights requires all weights to be FP8BlockTensor when "
            "the first is"
        )
        return concat_fp8_block(*weights, axis=axis)
    if isinstance(weights[0], NVFP4Tensor):
        assert all_nvfp4(weights), (
            "concat_weights requires all weights to be NVFP4Tensor when the "
            "first is"
        )
        return concat_nvfp4(*weights, axis=axis)
    if isinstance(weights[0], CompressedTensorsNVFP4Tensor):
        assert all_compressed_tensors_nvfp4(weights), (
            "concat_weights requires all weights to be "
            "CompressedTensorsNVFP4Tensor when the first is"
        )
        return concat_compressed_tensors_nvfp4(*weights, axis=axis)
    if isinstance(weights[0], MXFP8Tensor):
        assert all_mxfp8(weights), (
            "concat_weights requires all weights to be MXFP8Tensor when the "
            "first is"
        )
        return concat_mxfp8(*weights, axis=axis)
    if isinstance(weights[0], MXFP4Tensor):
        assert all_mxfp4(weights), (
            "concat_weights requires all weights to be MXFP4Tensor when the "
            "first is"
        )
        return concat_mxfp4(*weights, axis=axis)
    assert all(isinstance(w, Tensor) for w in weights)
    return F.concat(list(weights), axis=axis)


def _fp8_block_specs(
    weight_block: tuple[int, int],
    *,
    input_block: tuple[int, int] = (1, 128),
) -> tuple[InputScaleSpec, WeightScaleSpec]:
    """Standard FP8 block-scale specs for matmul/grouped-matmul kernels."""
    return (
        InputScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            origin=ScaleOrigin.DYNAMIC,
            dtype=DType.float32,
            block_size=input_block,
        ),
        WeightScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            dtype=DType.float32,
            block_size=weight_block,
        ),
    )


def fp8_block_activation_specs(
    weight: FP8BlockTensor,
) -> tuple[InputScaleSpec, WeightScaleSpec]:
    """Returns the block-scale specs an ``FP8BlockTensor`` matmul runs with.

    Activations quantize in ``(1, block_k)`` blocks against the weight's own
    ``(block_m, block_k)`` block size, so a caller that produces the FP8
    activation itself -- the fused norm + quantize, say -- describes the same
    operands the plain matmul would.
    """
    block_m, block_k = weight.block_size
    return _fp8_block_specs((block_m, block_k), input_block=(1, block_k))


def layer_norm_quantize_fp8_block(
    x: Tensor,
    weight: FP8BlockTensor,
    gamma: Tensor,
    beta: Tensor,
    epsilon: float,
) -> FP8BlockActivation:
    """Layer-normalizes ``x`` and FP8 block-quantizes the result in one launch.

    The activation is quantized exactly as :func:`matmul` would quantize ``x``
    for ``weight`` (same ``(1, block_k)`` activation blocks, float32 scales,
    same scale layout), so handing the result back to :func:`matmul` computes
    the same GEMM; only the normalized activation never round-trips through
    HBM.

    Args:
        x: ``[rows, K]`` activations.
        weight: The FP8 block-scaled weight that will consume the result; its
            ``block_k`` is the quantize's group size.
        gamma: ``[K]`` LayerNorm scale.
        beta: ``[K]`` LayerNorm bias.
        epsilon: The LayerNorm epsilon.

    Returns:
        The quantized activation and its block scales.
    """
    block_m, block_k = weight.block_size
    input_spec, weight_spec = _fp8_block_specs(
        (block_m, block_k), input_block=(1, block_k)
    )
    data, scales = layer_norm_quantize_dynamic_scaled_float8(
        x,
        gamma,
        beta,
        epsilon,
        input_spec,
        weight_spec,
        group_size_or_per_token=block_k,
        scales_type=DType.float32,
        out_type=DType.float8_e4m3fn,
    )
    return FP8BlockActivation(data=data, scales=scales)


def rms_norm_quantize_fp8_block(
    x: Tensor,
    weight: FP8BlockTensor,
    gamma: Tensor,
    epsilon: float,
    *,
    weight_offset: float = 0.0,
    multiply_before_cast: bool = False,
) -> tuple[Tensor, FP8BlockActivation]:
    """RMS-normalizes ``x`` and FP8 block-quantizes it in one launch.

    The activation is quantized exactly as :func:`matmul` would quantize ``x``
    for ``weight``, and the normalized row comes back too, so a norm whose
    output has another reader still costs one launch instead of two.

    Args:
        x: ``[rows, K]`` activations.
        weight: The FP8 block-scaled weight that will consume the quantized
            form; its ``block_k`` is the quantize's group size.
        gamma: ``[K]`` RMSNorm weight, in ``x``'s dtype.
        epsilon: The RMSNorm epsilon.
        weight_offset: Constant added to ``gamma`` (Gemma-style norms).
        multiply_before_cast: The RMSNorm gamma-multiply order.

    Returns:
        The normalized ``[rows, K]`` row and the quantized activation.
    """
    block_m, block_k = weight.block_size
    input_spec, weight_spec = _fp8_block_specs(
        (block_m, block_k), input_block=(1, block_k)
    )
    normed, data, scales = rms_norm_quantize_dynamic_scaled_float8_dual(
        x,
        gamma,
        epsilon,
        input_spec,
        weight_spec,
        weight_offset=weight_offset,
        multiply_before_cast=multiply_before_cast,
        group_size_or_per_token=block_k,
        scales_type=DType.float32,
        out_type=DType.float8_e4m3fn,
    )
    return normed, FP8BlockActivation(data=data, scales=scales)


def matmul(
    x: Tensor | FP8BlockActivation,
    weight: QuantAwareTensor,
    *,
    pow2_scales: bool = False,
) -> Tensor:
    """Matmul ``x @ weight.T`` dispatching on the weight type.

    ``weight`` follows the Linear convention: shape ``[out_dim, in_dim]``.

    - ``Tensor`` weight: regular bf16/float matmul.
    - :class:`FP8BlockTensor` weight: quantizes ``x`` to FP8 with
      ``(1, block_k)`` activation blocks, then runs the block-scaled FP8
      matmul kernel and returns bf16.
    - :class:`NVFP4Tensor` weight: normalizes ``x`` by the static
      ``input_scale``, dynamically block-quantizes it to FP4, then runs the
      SM100 block-scaled FP4 matmul and returns bf16.
    - :class:`MXFP8Tensor` weight: dynamically block-quantizes ``x`` to
      MXFP8, then runs the SM100 block-scaled matmul and returns bf16. No
      input scale: MX is pure block scaling.
    - :class:`MXFP4Tensor` weight: dynamically block-quantizes ``x`` to
      MXFP4, then runs the AMD block-scaled matmul and returns bf16. Raises
      off AMD, where there is no MXFP4 matmul.
    - Any on-the-fly quantizer (:class:`NVFP4TensorQuantizer`,
      :class:`MXFP8Quantizer`, :class:`MXFP4Quantizer`): each is its format's
      container, so it takes that container's path and reads the fields of
      its cached quantization.

    ``pow2_scales`` rounds the FP8 block activation scales up to powers of
    two, as DeepGEMM's UE8M0 recipe does. It runs the quantize as a custom
    op, which the graph compiler's norm and all-reduce fusions do not match.
    A pre-quantized FP8 activation rejects it; other formats ignore it.

    Like :func:`max.functional.matmul`, ``x`` may have rank 3 or more. The
    block-scaled kernels accept only rank 2, so a quantized weight flattens
    ``x`` to ``[prod(leading), in_dim]`` and restores the leading dims on
    the output.
    """
    if isinstance(x, Tensor) and x.rank > 2 and not isinstance(weight, Tensor):
        leading_dims = list(x.shape[:-1])
        m_dim = Dim(1)
        for d in leading_dims:
            m_dim = m_dim * d
        out = matmul(
            x.reshape([m_dim, x.shape[-1]]), weight, pow2_scales=pow2_scales
        )
        return out.reshape([*leading_dims, out.shape[-1]])
    if isinstance(weight, FP8BlockTensor):
        return _matmul_fp8_block(x, weight, pow2_scales)
    # A pre-quantized activation is only meaningful for a block-scaled FP8
    # weight; every other format quantizes the float activation itself.
    assert isinstance(x, Tensor), (
        "a pre-quantized activation needs an FP8 block weight"
    )
    if isinstance(weight, NVFP4Tensor):
        return _matmul_nvfp4(x, weight)
    if isinstance(weight, CompressedTensorsNVFP4Tensor):
        return _matmul_nvfp4(x, weight.as_nvfp4())
    if isinstance(weight, MXFP8Tensor):
        return _matmul_mxfp8(x, weight)
    if isinstance(weight, MXFP4Tensor):
        return _matmul_mxfp4(x, weight)
    if isinstance(weight, Int8Tensor):
        return _matmul_int8(x, weight)
    assert isinstance(weight, Tensor)
    return x @ weight.T


def _matmul_int8(x: Tensor, weight: Int8Tensor) -> Tensor:
    """Int8 W8A8 matmul ``x @ weight.T``. Apple M5 GPUs only.

    The op quantizes each token of the bfloat16 ``x`` to int8 itself, runs
    the int8 matmul and scales the result back to bfloat16. Checked up
    front so the failure names the hardware.
    """
    if not _is_apple_gpu():
        raise NotImplementedError(
            "The int8 W8A8 matmul runs only on Apple M5 GPUs."
        )
    return apple_int8_w8a8_matmul(x, weight.weight, weight.weight_scale)


def _matmul_mxfp8(x: Tensor, weight: MXFP8Tensor) -> Tensor:
    """Block-scaled MXFP8 matmul ``x @ weight.T`` with dynamic activation quant.

    MXFP8 is pure block scaling, so no ``tensor_sf`` is threaded through:
    both operands carry their own E8M0 scales and nothing rescales the
    output. Shares the SM100 kernel with NVFP4, which selects the format
    from the operand dtype.
    """
    x_fp8, x_scales = quantize_dynamic_block_scaled(
        x,
        sf_vector_size=_MX_SF_VECTOR_SIZE,
        scales_type=MXFP8Tensor.scale_dtype,
        out_type=MXFP8Tensor.storage_dtype,
    )
    # Lift the rank-2 [N, K // 32] scales the container holds into the
    # rank-5 SF-atom layout the MMA consumes.
    weight_scale = block_scales_interleave(
        weight.weight_scale, sf_vector_size=_MX_SF_VECTOR_SIZE
    )
    return dynamic_block_scaled_matmul(
        x_fp8,
        weight.weight,
        x_scales,
        weight_scale,
        sf_vector_size=_MX_SF_VECTOR_SIZE,
        out_type=DType.bfloat16,
    )


def _matmul_mxfp4(x: Tensor, weight: MXFP4Tensor) -> Tensor:
    """Block-scaled MXFP4 matmul ``x @ weight.T``. AMD CDNA only.

    MXFP4 has no NVIDIA path: the SM100 block-scaled op takes ``uint8``
    operands only with ``float8_e4m3fn`` scales, so MXFP4's E8M0 scales are
    rejected. Checked up front so the failure names the hardware rather than
    surfacing as a scales-dtype mismatch inside the kernel.

    Both operands carry rank-2 ``[N, K // 32]`` scales, which the AMD kernel
    consumes directly -- no SF-atom interleave, unlike
    :func:`_matmul_mxfp8`.
    """
    if not _is_amd_gpu():
        raise NotImplementedError(
            "MXFP4 matmul requires an AMD CDNA GPU. The SM100 block-scaled "
            "kernel supports only NVFP4 or MXFP8; use MXFP8 on NVIDIA."
        )
    x_fp4, x_scales = quantize_dynamic_block_scaled_mxfp4(
        x,
        scales_type=MXFP4Tensor.scale_dtype,
        out_type=MXFP4Tensor.storage_dtype,
    )
    return dynamic_block_scaled_matmul_amd(
        x_fp4,
        weight.weight,
        x_scales,
        weight.weight_scale,
        out_type=DType.bfloat16,
    )


def _matmul_nvfp4(x: Tensor, weight: NVFP4Tensor) -> Tensor:
    """Block-scaled NVFP4 matmul ``x @ weight.T`` with dynamic activation quant.

    On an Apple GPU the activation stays bfloat16 (see
    :func:`_matmul_nvfp4_weight_only`).
    """
    if _is_apple_gpu():
        return _matmul_nvfp4_weight_only(x, weight)
    x_fp4, x_scales = quantize_dynamic_block_scaled(
        x,
        tensor_sf=1.0 / weight.input_scale,
        sf_vector_size=_NVFP4_SF_VECTOR_SIZE,
        scales_type=DType.float8_e4m3fn,
        out_type=DType.uint8,
    )
    weight_scale = block_scales_interleave(
        weight.weight_scale, sf_vector_size=_NVFP4_SF_VECTOR_SIZE
    )
    return dynamic_block_scaled_matmul(
        x_fp4,
        weight.weight,
        x_scales,
        weight_scale,
        tensor_sf=weight.weight_scale_2 * weight.input_scale,
        sf_vector_size=_NVFP4_SF_VECTOR_SIZE,
        out_type=DType.bfloat16,
    )


def _matmul_nvfp4_weight_only(x: Tensor, weight: NVFP4Tensor) -> Tensor:
    """Weight-only NVFP4 (W4A16) matmul ``x @ weight.T``. Apple M5 GPUs.

    The kernel decodes the FP4 weight with its rank-2 block scales as it
    loads it, and multiplies the bfloat16 activation as it is. It applies no
    tensor-wide scale, so ``weight_scale_2`` multiplies the result here, in
    float32 so the scale keeps its precision. ``input_scale`` drops out: it
    only normalizes an activation that is quantized.
    """
    out = apple_weight_only_block_scaled_matmul(
        x, weight.weight, weight.weight_scale, out_type=DType.bfloat16
    )
    scale = weight.weight_scale_2.to(out.mesh)
    return (out.cast(DType.float32) * scale).cast(DType.bfloat16)


def _fp8_decode_servable(
    op: str, weight: FP8BlockTensor, pow2_scales: bool, k: Dim
) -> bool:
    """Whether the matmul runs as the one-launch decode op ``op``.

    The ops are the quantize and the matmul exactly, and fall back to them
    above their row bound, so only the build decides: gfx950, the 128 x 128
    blocks they are validated on, static ``N`` and ``K`` (the ops assert them
    at compile time, where their in-op fallback never runs), and a kernel
    library that registers them. ``MODULAR_FP8_DECODE_GEMM=0`` rolls the new
    ops back to the quantize and matmul pair.
    """
    if os.environ.get("MODULAR_FP8_DECODE_GEMM", "1") == "0":
        return False
    if pow2_scales or weight.block_size != (128, 128):
        return False
    # ``k`` is the activation's contraction width, which the op asserts as
    # well as the weight's two dims.
    if not all(
        isinstance(dim, StaticDim) for dim in (*weight.weight.shape[:2], k)
    ):
        return False
    if (
        weight.weight.dtype != DType.float8_e4m3fn
        or weight.weight_scale_inv.dtype != DType.float32
    ):
        return False
    if not (
        accelerator_api() == "hip"
        and accelerator_architecture_name().startswith("gfx950")
    ):
        return False
    with ensure_context():
        return op in Graph.current._kernel_library


def _matmul_fp8_block(
    x: Tensor | FP8BlockActivation,
    weight: FP8BlockTensor,
    pow2_scales: bool = False,
) -> Tensor:
    """Block-scaled FP8 matmul ``x @ weight.T``.

    Activations are quantized dynamically, unless ``x`` is already an
    :class:`FP8BlockActivation` -- a fused norm+quantize's output, or the EP
    dispatch's -- in which case its bytes and scales are consumed as they are.
    The activation block is ``(1, block_k)`` and the weight block is
    ``(block_m, block_k) = weight.block_size``. The kernel returns bf16.
    """
    block_k = weight.block_size[1]
    input_spec, weight_spec = fp8_block_activation_specs(weight)

    if isinstance(x, FP8BlockActivation):
        # No producer of a pre-quantized activation rounds its scales.
        assert not pow2_scales, "pow2_scales needs an unquantized activation"
        x_fp8, x_scales = x.data, x.scales
        assert x_scales.shape[0] == x_fp8.shape[1] // block_k, (
            "a pre-quantized activation must carry one scale per "
            f"{block_k}-wide block of the weight's contraction axis, got "
            f"{x_scales.shape[0]} scales for {x_fp8.shape[1]} columns"
        )
        if (
            x_fp8.dtype == DType.float8_e4m3fn
            and x_scales.dtype == DType.float32
            and _fp8_decode_servable(
                _FP8_FUSED_REDUCE_OP, weight, False, x_fp8.shape[1]
            )
        ):
            return _fp8_fused_reduce_matmul_op(
                x_fp8, weight.weight, x_scales, weight.weight_scale_inv
            )
    elif x.dtype == DType.bfloat16 and _fp8_decode_servable(
        _FP8_BF16_ACT_OP, weight, pow2_scales, x.shape[1]
    ):
        return _fp8_bf16_act_matmul_op(
            x, weight.weight, weight.weight_scale_inv
        )
    else:
        x_fp8, x_scales = quantize_dynamic_scaled_float8(
            x,
            input_spec,
            weight_spec,
            group_size_or_per_token=block_k,
            scales_type=DType.float32,
            out_type=DType.float8_e4m3fn,
            pow2_scales=pow2_scales,
        )

    return dynamic_scaled_matmul(
        x_fp8,
        weight.weight,
        x_scales,
        weight.weight_scale_inv,
        input_spec,
        weight_spec,
        out_type=DType.bfloat16,
    )


def grouped_matmul(
    x: QuantAwareTensor,
    weight: QuantAwareTensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    expert_usage_stats: Tensor | None,
    *,
    scales_offset: Tensor | None = None,
    out_type: DType = DType.bfloat16,
    estimated_total_m: Tensor | None = None,
    decode_grid_m_cap: int = 0,
    expert_scales: Tensor | None = None,
    pow2_scales: bool = False,
    indices: Tensor | None = None,
    indices_divisor: int = 1,
) -> Tensor:
    """Grouped (MoE) matmul dispatching on the stacked-weight type.

    For a plain ``Tensor`` weight of shape ``[num_experts, N, K]``, this
    falls back to the standard ragged grouped matmul. For an
    :class:`FP8BlockTensor` weight, it runs the block-scaled FP8 grouped
    matmul kernel. For an :class:`NVFP4Tensor` weight, it runs the SM100
    block-scaled FP4 grouped matmul (``scales_offset`` required); likewise
    for an :class:`MXFP8Tensor` weight with the block-scaled FP8 kernel, and
    for an :class:`MXFP4Tensor` weight with it at W4A8 (MXFP8 activations
    against the packed E2M1 weights). The MX branches quantize bf16
    activations here or take :class:`MXFP8Activation` rows as they are. On
    AMD, an MXFP4 weight runs the same W4A8 arithmetic on the AMD grouped
    kernel. That arm takes bf16 activations only, forwards
    ``estimated_total_m`` and ``out_type``, and ignores
    ``expert_usage_stats``, ``scales_offset``, ``decode_grid_m_cap``,
    ``expert_scales`` and ``pow2_scales``.

    Args:
        x: Ragged activations of shape ``[total_tokens, K]``.
        weight: Stacked expert weights, ``[num_experts, N, K]``.
        expert_start_indices: Ragged group offsets, ``uint32``.
        expert_ids: Per-group expert id, ``int32``.
        expert_usage_stats: ``[max_tokens_per_expert, num_active_experts]``
            device tensor. The bf16 fallback requires it on-device (the SM100
            kernel reads ``num_active_experts`` there); the FP8 branch copies it
            to CPU itself. The NVFP4 branch synthesizes its own host stats and
            ignores this (so it may be ``None``).
        scales_offset: Per-expert block-scale offsets from
            :func:`moe_create_indices` with ``needs_scales_offset=True``;
            required for the NVFP4 branch, ignored otherwise.
        out_type: Output dtype for the FP8/NVFP4 branch (bf16 by default).
        estimated_total_m: Host scalar estimate of the non-padded token-expert
            row count. The SM100 NVFP4 dispatch picks its tile regime from it,
            and the MI355 FP8 kernel bounds its grid.y with it; ignored by the
            bf16 branch.
        decode_grid_m_cap: Capture-safe decode grid.y cap for the MI355 FP8
            kernel; 0 disables. Ignored elsewhere.
        expert_scales: The NVFP4 branch's precomputed
            ``weight_scale_2 * input_scale`` on the device; ``None`` derives it.
        pow2_scales: Round the FP8 branch's activation scales up to powers
            of two when it quantizes ``x`` here. A pre-quantized FP8 ``x``
            rejects it; other branches ignore it.
        indices: The source row of each routed row, ``int32`` or ``uint32``,
            ``[routed_rows]``. Routed row ``i`` reads row
            ``indices[i] // indices_divisor`` of a bf16 ``x``. The NVFP4
            branch and the MX branches off AMD quantize through it, so the
            routed rows never materialize in bf16; the other branches gather
            them first. ``None`` reads ``x`` in order.
        indices_divisor: The divisor applied to each entry of ``indices``.
            Pass the slot order from :func:`moe_create_indices` with the
            top-k to read each slot's token row.

    Raises:
        TypeError: If ``indices`` is given with quantized activations.
    """
    if indices is not None and not isinstance(x, Tensor):
        raise TypeError(
            "grouped_matmul reads rows through indices only from bf16"
            f" activations; got {type(x).__name__}."
        )
    if isinstance(weight, NVFP4Tensor):
        if isinstance(x, NVFP4Activation):
            x_fp4, x_scales = x.data, x.scales
            offsets, act_scale = x.scales_offset, x.input_scale
        else:
            assert isinstance(x, Tensor), (
                "NVFP4 grouped matmul expects bf16 activations (quantized here)"
            )
            assert scales_offset is not None, (
                "NVFP4 grouped matmul requires scales_offset from "
                "moe_create_indices(needs_scales_offset=True)"
            )
            offsets = scales_offset
            x_fp4, x_scales = grouped_quantize_dynamic_block_scaled(
                x,
                row_offsets=expert_start_indices,
                scales_offsets=scales_offset,
                expert_ids=expert_ids,
                # NVFP4Tensor keeps its scalars on the host.
                sf_tensor=(1.0 / weight.input_scale).to(x.mesh),
                sf_vector_size=_NVFP4_SF_VECTOR_SIZE,
                scales_type=DType.float8_e4m3fn,
                out_type=DType.uint8,
                indices=indices,
                indices_divisor=indices_divisor,
            )
            act_scale = weight.input_scale
        if expert_scales is None:
            expert_scales = (weight.weight_scale_2 * act_scale).to(x_fp4.mesh)
        return _block_scaled_grouped_matmul(
            x_fp4,
            weight,
            x_scales,
            offsets,
            expert_start_indices,
            expert_ids,
            expert_scales,
            estimated_total_m=estimated_total_m,
            out_type=out_type,
        )
    if isinstance(weight, MXFP4Tensor) and _is_amd_gpu():
        return _grouped_matmul_mxfp4_amd(
            x,
            weight,
            expert_start_indices,
            expert_ids,
            out_type=out_type,
            estimated_total_m=estimated_total_m,
            indices=indices,
            indices_divisor=indices_divisor,
        )
    if isinstance(weight, (MXFP8Tensor, MXFP4Tensor)):
        # Both MX weights read MXFP8 activations: MXFP4 runs W4A8. MX has no
        # per-tensor scale; the kernels take unit ones.
        unit_scales = F.broadcast_to(
            F.constant(1.0, DType.float32, device=expert_ids.device),
            expert_ids.shape,
        )
        if isinstance(x, MXFP8Activation):
            x_fp8, x_scales = x.data, x.scales
            scales_offset = x.scales_offset
        else:
            assert isinstance(x, Tensor), (
                "MX grouped matmul expects bf16 or MXFP8 activations"
            )
            assert scales_offset is not None, (
                "MX grouped matmul requires scales_offset from "
                "moe_create_indices(needs_scales_offset=True)"
            )
            x_fp8, x_scales = grouped_quantize_dynamic_block_scaled(
                x,
                row_offsets=expert_start_indices,
                scales_offsets=scales_offset,
                expert_ids=expert_ids,
                sf_tensor=unit_scales,
                sf_vector_size=_MX_SF_VECTOR_SIZE,
                scales_type=DType.float8_e8m0fnu,
                out_type=DType.float8_e4m3fn,
                indices=indices,
                indices_divisor=indices_divisor,
            )
        return _block_scaled_grouped_matmul(
            x_fp8,
            weight,
            x_scales,
            scales_offset,
            expert_start_indices,
            expert_ids,
            unit_scales,
            estimated_total_m=estimated_total_m,
            out_type=out_type,
        )
    if isinstance(weight, FP8BlockTensor):
        if isinstance(x, FP8BlockActivation):
            # Activations already block-quantized (e.g. by the EP FP8 dispatch
            # or a quantized SiLU); pass them through directly. No such
            # producer rounds its scales.
            assert not pow2_scales, (
                "pow2_scales needs an unquantized activation"
            )
            x_fp8, x_scales = x.data, x.scales
        else:
            assert isinstance(x, Tensor)
            x_fp8, x_scales = _quantize_activation_fp8(
                _gather_rows(x, indices, indices_divisor),
                weight.block_size,
                pow2_scales,
            )
        assert expert_usage_stats is not None
        return _grouped_fp8_matmul(
            x_fp8,
            x_scales,
            weight,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            out_type=out_type,
            estimated_total_m=estimated_total_m,
            decode_grid_m_cap=decode_grid_m_cap,
        )
    assert isinstance(x, Tensor) and isinstance(weight, Tensor)
    assert scales_offset is None
    assert expert_usage_stats is not None
    return grouped_matmul_ragged(
        _gather_rows(x, indices, indices_divisor),
        weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
    )


def _gather_rows(x: Tensor, indices: Tensor | None, divisor: int) -> Tensor:
    """Returns the rows of ``x`` that ``indices // divisor`` selects."""
    if indices is None:
        return x
    return F.gather(x, indices.cast(DType.int32) // divisor, axis=0)


def _grouped_matmul_mxfp4_amd(
    x: QuantAwareTensor,
    weight: MXFP4Tensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    *,
    out_type: DType,
    estimated_total_m: Tensor | None,
    indices: Tensor | None,
    indices_divisor: int,
) -> Tensor:
    """W4A8 grouped matmul on AMD CDNA4: MXFP8 rows against packed MXFP4.

    The AMD kernel reads both operands' E8M0 scales row-major, so the
    activations take the ungrouped quantize and the weight scales skip the
    SM100 interleave. No per-expert scale offsets are needed.
    """
    if not isinstance(x, Tensor):
        raise TypeError(
            "the AMD MXFP4 grouped matmul quantizes bf16 activations itself;"
            f" got {type(x).__name__}. Expert-parallel MXFP8 dispatch rows"
            " are not supported on AMD at W4A8."
        )
    # The ungrouped quantize takes no row indices.
    x = _gather_rows(x, indices, indices_divisor)
    x_fp8, x_scales = quantize_dynamic_block_scaled(
        x,
        sf_vector_size=_MX_SF_VECTOR_SIZE,
        scales_type=MXFP8Tensor.scale_dtype,
        out_type=MXFP8Tensor.storage_dtype,
    )
    # No expert holds more rows than the call routes in total, so the row
    # count bounds the kernel's per-expert row loop.
    usage_stats_host = F.shape_to_tensor(
        [x.shape[0], expert_ids.shape[0]]
    ).cast(DType.uint32)
    return grouped_dynamic_block_scaled_matmul_amd(
        x_fp8,
        weight.weight,
        x_scales,
        weight.weight_scale,
        expert_start_indices,
        expert_ids,
        usage_stats_host,
        out_type=out_type,
        estimated_total_m=estimated_total_m,
    )


def interleave_grouped_scales(
    scales: Tensor, sf_vector_size: int = _NVFP4_SF_VECTOR_SIZE
) -> Tensor:
    """Interleaves each expert's block scales into the TCGEN layout.

    Args:
        scales: The ``[experts, M, K // sf_vector_size]`` block scales, maybe
            sharded on ``M`` or ``K``, in which case each device interleaves
            its share. Rank-6 scales are already interleaved and pass through.
        sf_vector_size: Elements per block: 16 for NVFP4, 32 for MXFP8.

    Returns:
        The ``[experts, ceildiv(M, 128), ceildiv(K // sf_vector_size, 4), 32,
        4, 4]`` scales.
    """
    # The interleave below is one op per expert, which a graph over thousands
    # of experts cannot afford to compile or run, so such callers store their
    # scales interleaved.
    if scales.rank == 6:
        return scales
    num_experts = int(scales.shape[0])
    m = scales.shape[1]
    k = scales.shape[2]
    per_expert = F.split(scales, [1] * num_experts, axis=0)
    return F.stack(
        [
            block_scales_interleave(
                s.reshape([m, k]), sf_vector_size=sf_vector_size
            )
            for s in per_expert
        ],
        axis=0,
    )


def kernel_grouped_scales(
    scales: Tensor, sf_vector_size: int = _NVFP4_SF_VECTOR_SIZE
) -> Tensor:
    """Returns ``scales`` in the grouped matmuls' layout.

    Scales already interleaved by :func:`interleave_grouped_scales` (rank 6)
    pass through, so a caller can interleave a weight's scales once, where
    init owns them, instead of on every call.
    """
    if len(scales.shape) == 6:
        return scales
    return interleave_grouped_scales(scales, sf_vector_size=sf_vector_size)


def _block_scaled_grouped_matmul(
    x_quantized: Tensor,
    weight: NVFP4Tensor | MXFP8Tensor | MXFP4Tensor,
    x_scales: Tensor,
    scales_offset: Tensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    expert_scales: Tensor,
    *,
    estimated_total_m: Tensor | None = None,
    out_type: DType = DType.bfloat16,
) -> Tensor:
    """Block-scaled NVFP4, MXFP8 or W4A8 grouped matmul on quantized rows."""
    b_scales = kernel_grouped_scales(
        weight.weight_scale, sf_vector_size=weight.block_size[1]
    )
    # With no estimate, the dispatcher picks its tile regime from the row
    # count here, so it must be the routed rows, not a prefill-sized bound.
    usage_stats_host = F.shape_to_tensor(
        [x_quantized.shape[0], expert_ids.shape[0]]
    ).cast(DType.uint32)
    return grouped_matmul_block_scaled(
        x_quantized,
        weight.weight,
        x_scales,
        b_scales,
        expert_start_indices,
        scales_offset,
        expert_ids,
        expert_scales,
        usage_stats_host,
        out_type=out_type,
        estimated_total_m=TensorValue(estimated_total_m)
        if estimated_total_m is not None
        else None,
    )


def _sigma_permute_rows(t: Tensor) -> Tensor:
    """Interleaves the gate and up row halves of ``[E, 2D, C]`` stacks."""
    e = int(t.shape[0])
    two_d = int(t.shape[1])
    c = int(t.shape[-1])
    return (
        t.reshape([e, 2, two_d // 2, c])
        .permute([0, 2, 1, 3])
        .reshape([e, two_d, c])
    )


def sigma_permute_gate_up(
    weight: NVFP4Tensor | MXFP4Tensor | MXFP8Tensor,
) -> NVFP4Tensor | MXFP4Tensor | MXFP8Tensor:
    """Interleaves stacked ``[gate; up]`` rows for the fused SwiGLU kernels.

    Dispatches on the weight type: NVFP4 keeps its per-expert scalars
    (:func:`sigma_permute_gate_up_nvfp4`), and the MX formats carry none.
    """
    if isinstance(weight, NVFP4Tensor):
        return sigma_permute_gate_up_nvfp4(weight)
    return type(weight)(
        weight=_sigma_permute_rows(weight.weight),
        weight_scale=_sigma_permute_rows(weight.weight_scale),
        block_size=weight.block_size,
    )


def sigma_permute_gate_up_nvfp4(weight: NVFP4Tensor) -> NVFP4Tensor:
    """Sigma-permutation when fused SwiGLU+NVFP4 is enabled.

    The stacked [2E, scale_m, scale_k] tensor splits to
    [E, 2, scale_m, scale_k], then permute axes 1,2 → collapse to
    [E, 2*scale_m, scale_k] with rows row-interleaved (g_0, u_0, ...).
    This sits before NvMxf4f8Strategy.prepare_weight_scales lifts to the
    5D tcgen05 layout the kernel expects.
    """
    return NVFP4Tensor(
        weight=_sigma_permute_rows(weight.weight),
        weight_scale=_sigma_permute_rows(weight.weight_scale),
        weight_scale_2=weight.weight_scale_2,
        input_scale=weight.input_scale,
        block_size=weight.block_size,
    )


class NVFP4ExpertScales(NamedTuple):
    """An NVFP4 gate/up + down pair's per-expert weight-only scalars.

    Built outside a cond, init computes them once.
    """

    gate_up: Tensor
    """``gate_up.weight_scale_2`` times the dispatch's input scale."""
    down_input_inv: Tensor
    """``1 / down.input_scale``, which the fused SwiGLU re-quantizes with."""
    down: Tensor
    """``down.weight_scale_2 * down.input_scale``."""

    @classmethod
    def of(
        cls, gate_up: NVFP4Tensor, down: NVFP4Tensor, input_scale: Tensor
    ) -> NVFP4ExpertScales:
        """Derives the scalars for activations quantized with ``input_scale``."""
        return cls(
            gate_up.weight_scale_2 * input_scale,
            1.0 / down.input_scale,
            down.weight_scale_2 * down.input_scale,
        )


def grouped_matmul_swiglu_nvfp4_ep(
    tokens: Tensor,
    token_scales: Tensor,
    weight: NVFP4Tensor,
    expert_start_indices: Tensor,
    scales_offset: Tensor,
    expert_ids: Tensor,
    expert_scales: Tensor,
    c_input_scales: Tensor,
    *,
    estimated_total_m: Tensor | None = None,
    activation: GatedActivation | None = None,
    max_total_m: int = 0,
) -> tuple[Tensor, Tensor]:
    """Fused NVFP4 gate/up grouped matmul + SwiGLU + re-quantize (EP path).

    ``c_input_scales`` is the inverted down input scale the kernel takes.
    """
    b_scales = kernel_grouped_scales(weight.weight_scale)
    num_active = int(expert_ids.shape[0])
    usage_stats_host = F.constant(
        [8192, num_active], dtype=DType.uint32, device=CPU()
    )
    c_packed, c_scales = _grouped_matmul_blocked_swiglu(
        TensorValue(tokens),
        TensorValue(weight.weight),
        TensorValue(token_scales),
        TensorValue(b_scales),
        TensorValue(expert_start_indices),
        TensorValue(scales_offset),
        TensorValue(expert_ids),
        TensorValue(usage_stats_host),
        expert_scales=TensorValue(expert_scales.to(tokens.device)),
        c_input_scales=TensorValue(c_input_scales.to(tokens.device)),
        estimated_total_m=TensorValue(estimated_total_m)
        if estimated_total_m is not None
        else None,
        activation=activation,
        max_total_m=max_total_m,
    )
    return Tensor.from_graph_value(c_packed), Tensor.from_graph_value(c_scales)


def grouped_matmul_swiglu_mx_ep(
    tokens: MXFP8Activation,
    weight: MXFP4Tensor | MXFP8Tensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    *,
    estimated_total_m: Tensor | None = None,
    activation: GatedActivation | None = None,
) -> MXFP8Activation:
    """Fused MX gate/up grouped matmul + SwiGLU + MXFP8 re-quantize (EP path).

    ``weight`` must be sigma-permuted (:func:`sigma_permute_gate_up`).
    With the down projection's grouped matmul reading the result, the
    graph compiler fuses the pair into one MegaFFN launch.
    """
    b_scales = interleave_grouped_scales(
        weight.weight_scale, sf_vector_size=_MX_SF_VECTOR_SIZE
    )
    num_active = int(expert_ids.shape[0])
    usage_stats_host = F.constant(
        [8192, num_active], dtype=DType.uint32, device=CPU()
    )
    c_packed, c_scales = grouped_matmul_blocked_swiglu(
        tokens.data,
        weight.weight,
        tokens.scales,
        b_scales,
        expert_start_indices,
        tokens.scales_offset,
        expert_ids,
        usage_stats_host,
        estimated_total_m=estimated_total_m,
        activation=activation,
    )
    return MXFP8Activation(
        data=c_packed, scales=c_scales, scales_offset=tokens.scales_offset
    )


def grouped_matmul_silu(
    tokens: QuantAwareTensor,
    gate_up: QuantAwareTensor,
    down: QuantAwareTensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    expert_usage_stats: Tensor | None,
    quant_config: QuantConfig | None,
    scales_offset: Tensor | None = None,
    estimated_total_m: Tensor | None = None,
    accum_dtype: DType | None = None,
    decode_grid_m_cap: int = 0,
    activation: GatedActivation | None = None,
    swiglu_limit: float = 0.0,
    scales: NVFP4ExpertScales | None = None,
    max_total_m: int = 0,
    pow2_scales: bool = False,
) -> QuantAwareTensor:
    """Gate/up grouped matmul + SwiGLU, returning the down-projection input.

    ``accum_dtype`` upcasts the gate/up output before the SwiGLU, which
    DeepSeek-V3.2's non-expert-parallel MoEs do in float32. GLM's
    expert-parallel MoE keeps bfloat16 so the SwiGLU fuses into the quantize.
    ``activation`` overrides the gated activation (the asymmetric training
    clamp, on V4.1). A non-zero ``swiglu_limit`` clamps the activation's
    inputs, ``silu(min(gate, limit)) * clamp(up, -limit, limit)``, which
    GLM-5.3-Flash needs. The fused NVFP4 path reads ``scales`` when given,
    else derives them. ``max_total_m`` bounds a dynamic token row count, which
    lets the graph compiler fuse the NVFP4 gate/up and down matmuls into one
    MegaFFN launch. ``pow2_scales`` applies to the gate/up input only, as
    :func:`grouped_matmul` takes it.
    """
    # Pre-quantized EP activations carry their own per-expert scale offset;
    # single-device tokens rely on the caller-supplied one.
    offset = (
        tokens.scales_offset
        if isinstance(tokens, (NVFP4Activation, MXFP8Activation))
        else scales_offset
    )
    if (
        isinstance(tokens, MXFP8Activation)
        and quant_config is not None
        and quant_config.can_use_fused_swiglu
        and accum_dtype is None
        and not swiglu_limit
    ):
        assert isinstance(gate_up, (MXFP4Tensor, MXFP8Tensor))
        return grouped_matmul_swiglu_mx_ep(
            tokens,
            gate_up,
            expert_start_indices,
            expert_ids,
            estimated_total_m=estimated_total_m,
            activation=activation,
        )
    if (
        isinstance(tokens, NVFP4Activation)
        and quant_config is not None
        and quant_config.can_use_fused_swiglu
        # The fused kernel computes the activation internally, so it cannot
        # carry a float32 gate/up accumulation. ``ExpertParallelMoE``'s weight
        # layout is gated on the same condition.
        and accum_dtype is None
    ):
        assert isinstance(gate_up, NVFP4Tensor) and isinstance(
            down, NVFP4Tensor
        )
        assert offset is not None
        # The fused kernel takes the clamp as its activation's limit.
        if activation is None and swiglu_limit:
            activation = GatedActivation("silu", limit=swiglu_limit)
        # Gate/up epilogue uses the uniform scale the dispatch quantized with;
        # the down input is re-quantized with the per-expert down.input_scale.
        scales = scales or NVFP4ExpertScales.of(
            gate_up, down, tokens.input_scale
        )
        c_packed, c_scales = grouped_matmul_swiglu_nvfp4_ep(
            tokens.data,
            tokens.scales,
            gate_up,
            expert_start_indices,
            offset,
            expert_ids,
            scales.gate_up,
            scales.down_input_inv,
            estimated_total_m=estimated_total_m,
            activation=activation,
            max_total_m=max_total_m,
        )
        return NVFP4Activation(
            data=c_packed,
            scales=c_scales,
            input_scale=down.input_scale,
            scales_offset=offset,
        )

    gate_up_out = grouped_matmul(
        tokens,
        gate_up,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        scales_offset=scales_offset,
        estimated_total_m=estimated_total_m,
        decode_grid_m_cap=decode_grid_m_cap,
        pow2_scales=pow2_scales,
    )
    # Fuse the down-proj re-quant into the SiLU only when the activation was
    # pre-quantized upstream (EP dispatch); otherwise emit bf16 and let the
    # down matmul quantize.
    prequantized = isinstance(tokens, (FP8BlockActivation, NVFP4Activation))
    # The down matmul quantizes from bf16 only, so a float32 SwiGLU output has
    # to be packed by the fused quantized SiLU. A bf16 output does not need
    # it since the down matmul quantizes bf16 itself, with the same static
    # per-expert input scale, and lands on the same result.
    requant_weight = (
        down
        if prequantized
        or (isinstance(down, NVFP4Tensor) and accum_dtype is not None)
        else None
    )
    out_dtype = gate_up_out.dtype
    if accum_dtype is not None:
        gate_up_out = gate_up_out.cast(accum_dtype)
    silu_out = grouped_silu(
        gate_up_out,
        expert_start_indices,
        requant_weight,
        quant_config,
        scales_offset=offset,
        activation=activation,
        swiglu_limit=swiglu_limit,
        expert_ids=expert_ids,
    )
    # An unquantized down weight takes the SwiGLU back in the activation
    # dtype, as DeepSeek-V3.2 does (``.type_as(x)``). The grouped matmul has
    # no tensor-core path for float32 rows against bf16 weights.
    if accum_dtype is not None and isinstance(down, Tensor):
        assert isinstance(silu_out, Tensor)
        silu_out = silu_out.cast(out_dtype)
    return silu_out


def _quantize_activation_fp8(
    x: Tensor, weight_block: tuple[int, int], pow2_scales: bool = False
) -> tuple[Tensor, Tensor]:
    """Per-token FP8 block quantization of ``x`` matching ``weight_block``."""
    block_m, block_k = weight_block
    input_spec, weight_spec = _fp8_block_specs(
        (block_m, block_k), input_block=(1, block_k)
    )
    return quantize_dynamic_scaled_float8(
        x,
        input_spec,
        weight_spec,
        scales_type=DType.float32,
        out_type=DType.float8_e4m3fn,
        pow2_scales=pow2_scales,
    )


def _grouped_fp8_matmul(
    x_fp8: Tensor,
    x_scales: Tensor,
    weight: FP8BlockTensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    expert_usage_stats: Tensor,
    *,
    out_type: DType = DType.bfloat16,
    estimated_total_m: Tensor | None = None,
    decode_grid_m_cap: int = 0,
) -> Tensor:
    """Block-scaled FP8 grouped matmul on already-quantized activations."""
    block_m, block_k = weight.block_size
    input_spec, weight_spec = _fp8_block_specs(
        (block_m, block_k), input_block=(1, block_k)
    )
    # This kernel reads the usage stats host-side, so copy to CPU here rather
    # than at the call site (the bf16 path needs them on-device).
    usage_stats = expert_usage_stats.to(CPU())
    grid_kwargs: dict[str, Any] = {}
    if _amd_tiled_grouped_fp8(x_scales, weight):
        # MI355 replays decode from a captured device graph, so the grid must
        # not come from runtime reads: grid.z uses the static expert count and
        # grid.y is bounded by this step's routed rows.
        grid_kwargs = {
            "static_grid_z": True,
            "decode_grid_m_cap": decode_grid_m_cap,
        }
        if estimated_total_m is not None:
            usage_stats = _bound_grid_y(usage_stats, estimated_total_m)
    return grouped_dynamic_scaled_fp8_matmul(
        x_fp8,
        weight.weight,
        x_scales,
        weight.weight_scale_inv,
        expert_start_indices,
        expert_ids,
        usage_stats,
        input_spec,
        weight_spec,
        out_type=out_type,
        estimated_total_m=TensorValue(estimated_total_m)
        if estimated_total_m is not None
        else None,
        **grid_kwargs,
    )


def amd_blockwise_mega_band_m(num_experts: int) -> int:
    """Returns the blockwise-FP8 MoE FFN's decode band.

    Up to this ``estimated_total_m`` the op runs its decode MegaFFN, above
    it its prefill MegaFFN. The decode MegaFFN works in 16-row blocks, so it
    wins while the expert slots average few rows: GLM-5.3 (33 slots, EP8)
    crosses over between 384 and 512, GLM-5.3-Flash (145 slots, EP2) still
    wins at 768, the largest step measured.
    """
    return min(11 * num_experts, 768)


def amd_blockwise_mega_max_rows(band: int, n_gpus: int, top_k: int) -> int:
    """Returns the most rows one GPU receives inside the decode band.

    A step of ``T`` tokens has ``estimated_total_m = T * top_k / n_gpus``, so
    inside the band ``T <= band * n_gpus / top_k``: at most ``band * n_gpus``
    routed rows land on one GPU, plus the fused shared expert's ``T``. The
    decode MegaFFN traps past this bound.
    """
    return band * n_gpus + -(-band * n_gpus // top_k)


def grouped_ffn_blockwise_fp8_amd_ep(
    tokens: FP8BlockActivation,
    gate_up: FP8BlockTensor,
    down: FP8BlockTensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    expert_usage_stats: Tensor,
    estimated_total_m: Tensor,
    mega_band_m: int,
    mega_max_rows: int,
    *,
    activation_fp32: bool = False,
    swiglu_limit: float = 0.0,
) -> Tensor:
    """Runs blockwise-FP8 EP experts on MI355 as one MegaFFN launch.

    Bit for bit :func:`grouped_matmul_silu` then :func:`grouped_matmul`.

    Args:
        tokens: The EP dispatch output, its scales token-minor.
        gate_up: The ``[gate | up]`` expert weight stack, as
            :func:`stack_blockwise_mega_ffn` stacks it.
        down: The down expert weight stack, stacked the same way.
        expert_start_indices: Where each expert's rows start.
        expert_ids: The expert ID for each slot.
        expert_usage_stats: ``[max_tokens_per_expert, num_active_experts]``.
        estimated_total_m: Row-count estimate that picks the regime.
        mega_band_m: The decode MegaFFN runs up to this
            ``estimated_total_m`` (see :func:`amd_blockwise_mega_band_m`).
        mega_max_rows: The most rows this GPU receives at decode.
        activation_fp32: Runs the SwiGLU in fp32, as a float32
            ``accum_dtype`` does.
        swiglu_limit: A non-zero value clamps the SwiGLU's inputs.

    Returns:
        The bf16 expert outputs, ``[total_tokens, H]``.
    """
    return grouped_ffn_blockwise_fp8_amd(
        tokens.data,
        tokens.scales,
        gate_up.weight,
        gate_up.weight_scale_inv,
        down.weight,
        down.weight_scale_inv,
        expert_start_indices,
        expert_ids,
        expert_usage_stats.to(CPU()),
        estimated_total_m,
        mega_band_m,
        mega_max_rows,
        activation_fp32,
        swiglu_limit,
    )


def _amd_tiled_grouped_fp8(x_scales: Tensor, weight: FP8BlockTensor) -> bool:
    """Returns whether the FP8 grouped matmul takes the MI355 tiled kernel.

    Mirrors the kernel's ``amd_tiled`` predicate: only that kernel accepts
    the capture-safe grid controls, and the other arms reject them.
    """
    n, k = int(weight.weight.shape[1]), int(weight.weight.shape[2])
    return (
        accelerator_api() == "hip"
        and accelerator_architecture_name().startswith("gfx950")
        and x_scales.dtype == DType.float32
        and weight.weight_scale_inv.dtype == DType.float32
        and n % 128 == 0
        and k % 128 == 0
    )


def _bound_grid_y(usage_stats: Tensor, estimated_total_m: Tensor) -> Tensor:
    """Bounds the usage stats' grid.y hint by the step's routed rows.

    ``usage_stats[0]`` is the prefill-sized dispatch bound; at decode it
    launches mostly empty CTAs. The tiled kernel strides over M tiles, so a
    smaller grid.y only packs the same tiles into fewer CTAs. The floor of 1
    keeps a ``top_k < n_gpus`` estimate that floors to 0 from skipping the
    kernel entirely.
    """
    device = usage_stats.device
    bounded = F.max(
        F.min(usage_stats[0], estimated_total_m.to(device)),
        F.constant(1, DType.uint32, device=device),
    )
    return F.stack([bounded, usage_stats[1]])


def grouped_silu(
    x: Tensor,
    expert_start_indices: Tensor,
    out_weight: QuantAwareTensor | None = None,
    quant_config: QuantConfig | None = None,
    *,
    scales_offset: Tensor | None = None,
    activation: GatedActivation | None = None,
    swiglu_limit: float = 0.0,
    expert_ids: Tensor | None = None,
) -> QuantAwareTensor:
    """SiLU-gate a grouped gate/up output.

    A non-zero ``swiglu_limit`` clamps the gate from above and the up
    projection on both sides before the activation. An NVFP4 ``out_weight``
    needs ``expert_ids``, since its input scales are read by expert id.
    """
    if activation is None and swiglu_limit:
        activation = GatedActivation("silu", limit=swiglu_limit)
    if isinstance(out_weight, NVFP4Tensor):
        assert quant_config is not None and scales_offset is not None
        assert expert_ids is not None
        data, scales = fused_silu_quantized(
            x,
            expert_start_indices,
            quant_config,
            DType.uint8,
            input_scales=out_weight.input_scale,
            scales_offsets=scales_offset,
            activation=activation,
            expert_ids=expert_ids,
        )
        return NVFP4Activation(
            data=data.rebind_mapping(x.mapping),
            scales=scales.rebind_mapping(x.mapping),
            input_scale=out_weight.input_scale,
            scales_offset=scales_offset,
        )
    if isinstance(out_weight, FP8BlockTensor):
        block_m, block_k = out_weight.block_size
        input_spec, weight_spec = _fp8_block_specs(
            (block_m, block_k), input_block=(1, block_k)
        )
        data, scales = silu_quantize_fp8(
            x,
            expert_start_indices,
            input_spec,
            weight_spec,
            block_k,
            activation or GatedActivation(),
        )
        return FP8BlockActivation(
            data=data.rebind_mapping(x.mapping),
            scales=scales.rebind_mapping(x.mapping),
        )
    # Exhaustive: a new quantized down-weight must not silently skip its
    # re-quant by taking the plain bf16 SiLU.
    assert out_weight is None or isinstance(out_weight, Tensor)
    return fused_silu(x, expert_start_indices, activation=activation)


def concat_fp8_block(*tensors: FP8BlockTensor, axis: int = 0) -> FP8BlockTensor:
    """Concatenate two or more :class:`FP8BlockTensor`s along ``axis``."""
    if not tensors:
        raise ValueError("concat_fp8_block requires at least one tensor")
    if axis != 0:
        raise ValueError(
            "FP8BlockTensor concat currently only supports axis=0 (row axis)"
        )
    block_size = tensors[0].block_size
    for q in tensors[1:]:
        if q.block_size != block_size:
            raise ValueError(
                "All FP8BlockTensors must have the same block_size to "
                f"concat; got {block_size} and {q.block_size}"
            )

    data = F.concat([q.weight for q in tensors], axis=0)
    weight_scale_inv = F.concat([q.weight_scale_inv for q in tensors], axis=0)
    return FP8BlockTensor(
        weight=data, weight_scale_inv=weight_scale_inv, block_size=block_size
    )


def pin_shared_quantizer_amax(tensors: Sequence[NVFP4Tensor]) -> None:
    """Pins the max amax onto every fake-quant member of a fused group.

    Pre-quantized tensors already carry a checkpoint global scale and are
    left alone. A mix of fake-quant and pre-quantized tensors cannot share
    one ``weight_scale_2``, so that is rejected before either side is read.
    """
    quantizers = [t for t in tensors if isinstance(t, NVFP4TensorQuantizer)]
    if not quantizers:
        return
    if len(quantizers) != len(tensors):
        raise TypeError(
            "concat_nvfp4 cannot mix fake-quant NVFP4 weights with "
            "pre-quantized NVFP4 weights"
        )
    if len(quantizers) == 1:
        return
    shared = quantizers[0]._reduction_amax()
    for quantizer in quantizers[1:]:
        shared = F.max(shared, quantizer._reduction_amax())
    for quantizer in quantizers:
        quantizer.pin_global_amax(shared)


def concat_nvfp4(*tensors: NVFP4Tensor, axis: int = 0) -> NVFP4Tensor:
    """Concatenate two or more :class:`NVFP4Tensor`s along the row axis.

    Concatenates the packed ``weight`` and per-block ``weight_scale`` along
    ``axis`` (the ``N``/row axis). The per-tensor ``weight_scale_2`` and static
    ``input_scale`` are taken from the first tensor: modelopt emits a shared
    global scale for the fused ``gate``/``up`` projections.

    Fake-quant inputs are quantized here, not before the call. The group
    pins one global amax, the max across its members, so each member's block
    scales match that shared ``weight_scale_2``.
    """
    if not tensors:
        raise ValueError("concat_nvfp4 requires at least one tensor")
    if axis != 0:
        raise ValueError(
            "NVFP4Tensor concat currently only supports axis=0 (row axis)"
        )
    block_size = tensors[0].block_size
    for q in tensors[1:]:
        if q.block_size != block_size:
            raise ValueError(
                "All NVFP4Tensors must have the same block_size to concat; "
                f"got {block_size} and {q.block_size}"
            )
    pin_shared_quantizer_amax(tensors)
    return NVFP4Tensor(
        weight=F.concat([q.weight for q in tensors], axis=0),
        weight_scale=F.concat([q.weight_scale for q in tensors], axis=0),
        weight_scale_2=tensors[0].weight_scale_2,
        input_scale=tensors[0].input_scale,
        block_size=block_size,
    )


def concat_compressed_tensors_nvfp4(
    *tensors: CompressedTensorsNVFP4Tensor, axis: int = 0
) -> CompressedTensorsNVFP4Tensor:
    """Concatenate compressed-tensors NVFP4 weights along the row axis.

    As :func:`concat_nvfp4`, keeping the first tensor's global scales, still
    as stored, so that :func:`stack` inverts a stack of them once.
    """
    if axis != 0:
        raise ValueError(
            "CompressedTensorsNVFP4Tensor concat only supports axis=0 (row "
            "axis)"
        )
    block_size = tensors[0].block_size
    if any(t.block_size != block_size for t in tensors[1:]):
        raise ValueError(
            "All CompressedTensorsNVFP4Tensors must have the same block_size "
            "to concat"
        )
    return CompressedTensorsNVFP4Tensor(
        weight=F.concat([t.weight for t in tensors], axis=0),
        weight_scale=F.concat([t.weight_scale for t in tensors], axis=0),
        weight_global_scale=tensors[0].weight_global_scale,
        input_global_scale=tensors[0].input_global_scale,
        block_size=block_size,
    )


def gate_scaled_nvfp4(gate_up: NVFP4Tensor) -> NVFP4Tensor:
    """A fused gate/up stack carrying only its gate's per-tensor scales.

    ``gate_up`` keeps ``[E, 2]`` ``(gate, up)`` scales; the result keeps the
    gate's, as :func:`concat_nvfp4` does.
    """
    return NVFP4Tensor(
        weight=gate_up.weight,
        weight_scale=gate_up.weight_scale,
        weight_scale_2=gate_up.weight_scale_2[:, 0],
        input_scale=gate_up.input_scale[:, 0],
        block_size=gate_up.block_size,
    )


def fold_up_scale_nvfp4(down: NVFP4Tensor, gate_up: NVFP4Tensor) -> NVFP4Tensor:
    """Folds the up/gate scale ratio of a fused gate/up stack into ``down``.

    A fused gate/up weight keeps only the gate's ``weight_scale_2``, so SwiGLU
    yields ``v / r`` with ``r = up / gate`` scale. Quantizing that with
    ``input_scale / r`` gives ``v``'s FP4 codes, and ``weight_scale_2 * r``
    restores the scale in the down epilogue.
    """
    ratio = gate_up.weight_scale_2[:, 1] / gate_up.weight_scale_2[:, 0]
    # The cast round trip keeps the compiler from folding a consumer's
    # ``1 / input_scale`` into this quotient: one rounding instead of the
    # two the per-expert form gave, and different FP4 codes.
    input_scale = (down.input_scale / ratio).cast(DType.float64)
    return NVFP4Tensor(
        weight=down.weight,
        weight_scale=down.weight_scale,
        weight_scale_2=down.weight_scale_2 * ratio,
        input_scale=input_scale.cast(DType.float32),
        block_size=down.block_size,
    )


def concat_mxfp4(*tensors: MXFP4Tensor, axis: int = 0) -> MXFP4Tensor:
    """Concatenate two or more :class:`MXFP4Tensor`s along an output axis.

    Any axis but the packed K axis: with no per-tensor scale, the weights and
    their block scales concatenate alike, stacked experts included.
    """
    if not tensors:
        raise ValueError("concat_mxfp4 requires at least one tensor")
    block_size = tensors[0].block_size
    if any(q.block_size != block_size for q in tensors[1:]):
        raise ValueError("All MXFP4Tensors must have the same block_size")
    if axis in (-1, len(tensors[0].weight.shape) - 1):
        raise ValueError("MXFP4Tensor concat cannot split the packed K axis")
    return MXFP4Tensor(
        weight=F.concat([q.weight for q in tensors], axis=axis),
        weight_scale=F.concat([q.weight_scale for q in tensors], axis=axis),
        block_size=block_size,
    )


def concat_mxfp8(*tensors: MXFP8Tensor, axis: int = 0) -> MXFP8Tensor:
    """Concatenate two or more :class:`MXFP8Tensor`s along the row axis."""
    if not tensors:
        raise ValueError("concat_mxfp8 requires at least one tensor")
    if axis != 0:
        raise ValueError(
            "MXFP8Tensor concat currently only supports axis=0 (row axis)"
        )
    block_size = tensors[0].block_size
    for q in tensors[1:]:
        if q.block_size != block_size:
            raise ValueError(
                "All MXFP8Tensors must have the same block_size to concat; "
                f"got {block_size} and {q.block_size}"
            )
    return MXFP8Tensor(
        weight=F.concat([q.weight for q in tensors], axis=0),
        weight_scale=F.concat([q.weight_scale for q in tensors], axis=0),
        block_size=block_size,
    )
