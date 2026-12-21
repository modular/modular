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
"""Quantization strategies for MoE layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Protocol

from max.dtype import DType
from max.graph import BufferValue, DeviceRef, TensorValue, ops
from max.nn._graph_ops import (
    MXFP6_LANE_BYTES,
    block_scales_interleave,
    grouped_dynamic_block_scaled_matmul_amd,
    grouped_dynamic_block_scaled_matmul_amd_swiglu_quant,
    grouped_dynamic_scaled_fp8_matmul,
    grouped_dynamic_scaled_mxfp6_matmul,
    grouped_ffn_block_scaled_amd,
    grouped_matmul_block_scaled,
    grouped_matmul_blocked_swiglu,
    grouped_quantize_dynamic_block_scaled,
    preshuffle_block_scaled_b,
    preshuffle_block_scaled_b_scales,
    quantize_dynamic_block_scaled_mxfp4,
    quantize_dynamic_block_scaled_mxfp6,
    quantize_dynamic_scaled_float8,
)
from max.nn._graph_ops.ep import fused_silu_quantized
from max.nn.activation import GatedActivation
from max.nn.quant_config import QuantConfig


@dataclass
class Nvfp4Scales:
    """Bundled scales for NVFP4 quantization.

    Note: ``gate_up_input`` is broadcast-uniform (all experts share the
    global max), whereas ``down_input`` contains genuinely per-expert
    scales.  The non-EP path must account for this asymmetry when
    converting per-expert scales to a single global activation scale.
    """

    gate_up_input: TensorValue
    down_input: TensorValue
    gate_up_expert: TensorValue
    down_expert: TensorValue


class QuantStrategy(Protocol):
    """Quantization strategy for MoE layers."""

    def quantize(
        self,
        tensor: TensorValue,
        group_size: int,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes activations and returns (quantized, scales)."""
        ...

    def grouped_matmul(
        self,
        weight: TensorValue,
        weight_scales: TensorValue,
        expert_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        estimated_total_m: TensorValue | None = None,
        a_scales_max_padded_m: int = 0,
    ) -> TensorValue:
        """Runs grouped matmul for routed experts."""
        ...

    def prepare_weight_scales(
        self,
        gate_up: TensorValue,
        down: TensorValue,
        device: DeviceRef,
    ) -> tuple[TensorValue, TensorValue]:
        """Prepares weight scales for kernel consumption."""
        ...

    def grouped_quantize(
        self,
        tensor: TensorValue,
        group_size: int,
        input_scale: TensorValue | None,
        expert_start: TensorValue,
        scales_offset: TensorValue | None,
        expert_ids: TensorValue,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes activations with per-expert scales and padding."""
        ...

    def fused_silu_quantize(
        self,
        gate_up_projs: TensorValue,
        input_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        max_padded_M: int = 0,
        activation: GatedActivation | None = None,
    ) -> tuple[TensorValue, TensorValue]:
        """Applies gating and quantizes activations for the down proj."""
        ...


def _gated_activation_ops(
    gate_up: TensorValue, activation: GatedActivation
) -> TensorValue:
    """Computes ``activation.fused_activation`` on ``[gate | up]`` rows.

    Graph ops do the work, matching the fused kernels' math.

    Raises:
        ValueError: If ``gated_activation_fn`` is set; these ops compute only
            ``fused_activation``.
        NotImplementedError: If ``fused_activation`` has no graph-op form.
    """
    if activation.gated_activation_fn is not None:
        raise ValueError(
            "a gated_activation_fn is not supported on the graph-op"
            " activation path"
        )
    moe_dim = int(gate_up.shape[1]) // 2
    gate = gate_up[:, :moe_dim]
    up = gate_up[:, moe_dim:]
    name = activation.fused_activation
    if name == "gelu_tanh":
        return ops.gelu(gate, approximate="tanh") * up
    if name not in ("silu", "silu_post_clamp", "swigluoai"):
        raise NotImplementedError(
            f"no graph-op form of the {name!r} activation"
        )
    limit = activation.limit
    if limit != 0.0:
        up = ops.min(ops.max(up, -limit), limit)
    if name == "silu_post_clamp":
        return ops.min(ops.silu(gate), limit) * up
    if limit != 0.0:
        gate = ops.min(gate, limit)
    if name == "swigluoai":
        return gate * ops.sigmoid(gate * activation.alpha) * (up + 1.0)
    return ops.silu(gate) * up


class Fp8Strategy:
    """FP8 quantization for MoE."""

    def __init__(self, config: QuantConfig, dtype: DType):
        self.config = config
        self.dtype = dtype

    def quantize(
        self,
        tensor: TensorValue,
        group_size: int,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes activations to FP8 and returns (quantized, scales)."""
        return quantize_dynamic_scaled_float8(
            tensor,
            self.config.input_scale,
            self.config.weight_scale,
            group_size_or_per_token=group_size,
            out_type=self.dtype,
            scales_type=self.config.weight_scale.dtype,
        )

    def grouped_quantize(
        self,
        tensor: TensorValue,
        group_size: int,
        input_scale: TensorValue | None,
        expert_start: TensorValue,
        scales_offset: TensorValue | None,
        expert_ids: TensorValue,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes to FP8, stopping at the last row ``expert_start`` covers.

        FP8 needs no per-expert scale padding, so this differs from
        :meth:`quantize` only in what it skips: ``tensor`` is the EP receive
        buffer, sized for the worst-case dispatch, and ``expert_start`` ends at
        the row count this step actually received. The rows below that count
        quantize identically either way.
        """
        return quantize_dynamic_scaled_float8(
            tensor,
            self.config.input_scale,
            self.config.weight_scale,
            group_size_or_per_token=group_size,
            out_type=self.dtype,
            scales_type=self.config.weight_scale.dtype,
            row_offsets=expert_start,
        )

    def grouped_matmul(
        self,
        weight: TensorValue,
        weight_scales: TensorValue,
        expert_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        estimated_total_m: TensorValue | None = None,
        a_scales_max_padded_m: int = 0,
    ) -> TensorValue:
        """Runs grouped FP8 matmul for the routed experts.

        ``a_scales_max_padded_m`` is accepted for ``QuantStrategy``
        conformance; it only applies to the MX EP paths and is ignored here.
        """
        hidden, input_scales, expert_start, expert_ids, usage_stats = (
            expert_inputs
        )

        return grouped_dynamic_scaled_fp8_matmul(
            hidden,
            weight,
            input_scales,
            weight_scales,
            expert_start,
            expert_ids,
            usage_stats.to(DeviceRef.CPU()),
            self.config.input_scale,
            self.config.weight_scale,
        )

    def prepare_weight_scales(
        self,
        gate_up: TensorValue,
        down: TensorValue,
        device: DeviceRef,
    ) -> tuple[TensorValue, TensorValue]:
        """Passes FP8 weight scales through without reformatting."""
        return gate_up, down

    def fused_silu_quantize(
        self,
        gate_up_projs: TensorValue,
        input_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        max_padded_M: int = 0,
        activation: GatedActivation | None = None,
    ) -> tuple[TensorValue, TensorValue]:
        """Applies the gated activation and returns quantized activations.

        The activation is plain graph ops feeding the row-bounded quantize,
        which the graph compiler fuses into a single kernel.

        ``max_padded_M`` is accepted for ``QuantStrategy`` conformance; it only
        applies to the MX EP paths and is ignored here.
        """
        _, _, expert_start_indices, expert_ids, _ = expert_inputs
        activated = _gated_activation_ops(
            gate_up_projs, activation or GatedActivation()
        )
        assert self.config.input_scale.block_size is not None
        return self.grouped_quantize(
            activated,
            self.config.input_scale.block_size[1],
            None,
            expert_start_indices,
            None,
            expert_ids,
        )


class _PreparedSwigluOperands(NamedTuple):
    """Operands the fused SwiGLU kernels share, normalized once."""

    hidden: TensorValue
    hidden_scales: TensorValue
    expert_start: TensorValue
    scales_offsets: TensorValue
    expert_ids: TensorValue
    usage_stats: TensorValue
    c_input_scales: TensorValue | None
    expert_scales: TensorValue | None


class NvMxf4f8Strategy:
    """NVIDIA NVFP4/MXFP4/MXFP8 quantization for MoE."""

    def __init__(self, config: QuantConfig, dtype: DType):
        self.config = config
        self.dtype = dtype

    @property
    def is_nvfp4(self) -> bool:
        """Whether this strategy is handling NVFP4 rather than MXFP4 or MXFP8."""
        return self.config.is_nvfp4

    def quantize(
        self,
        tensor: TensorValue,
        group_size: int,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes the weight to NV MXFP4 with FP8 scales."""
        raise NotImplementedError(
            "To quantize to NVFP4/MXFP4/MXFP8, use grouped_quantize instead"
        )

    def grouped_quantize(
        self,
        tensor: TensorValue,
        group_size: int,
        input_scale: TensorValue | None,
        expert_start: TensorValue,
        scales_offset: TensorValue | None,
        expert_ids: TensorValue,
        indices: TensorValue | None = None,
        indices_divisor: int = 1,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes activations per-expert with padded scale alignment."""
        if self.is_nvfp4 and input_scale is None:
            raise ValueError("NVFP4 requires input_scale")
        if scales_offset is None:
            raise ValueError(
                "block-scaled grouped quantize needs scales_offset to place"
                " each expert's padded scale tile"
            )
        sf_tensor = (
            (1.0 / input_scale).to(tensor.device)
            if input_scale is not None
            else ops.broadcast_to(
                ops.constant(1.0, DType.float32, device=tensor.device),
                expert_ids.shape,
            )
        )
        return grouped_quantize_dynamic_block_scaled(
            tensor,
            row_offsets=expert_start,
            scales_offsets=scales_offset,
            expert_ids=expert_ids,
            sf_tensor=sf_tensor,
            sf_vector_size=16 if self.is_nvfp4 else 32,
            scales_type=(
                DType.float8_e4m3fn if self.is_nvfp4 else DType.float8_e8m0fnu
            ),
            out_type=self.dtype,
            indices=indices,
            indices_divisor=indices_divisor,
        )

    def grouped_matmul(
        self,
        weight: TensorValue,
        weight_scales: TensorValue,
        expert_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        estimated_total_m: TensorValue | None = None,
        a_scales_max_padded_m: int = 0,
    ) -> TensorValue:
        """Runs grouped NVIDIA block-scaled matmul with per-expert scales.

        ``a_scales_max_padded_m`` is accepted for ``QuantStrategy``
        conformance; it only applies to the MX EP paths and is ignored here.
        """
        if self.is_nvfp4 and expert_scales is None:
            raise ValueError("NVFP4 requires expert_scales")

        (
            hidden,
            hidden_scales,
            expert_start,
            scales_offsets,
            expert_ids,
            usage_stats,
        ) = expert_inputs

        # Replace the gpu usage stats with a dummy cpu usage stats
        if usage_stats.device.is_gpu():
            usage_stats = ops.constant(
                [8192, int(expert_ids.shape[0])],
                dtype=DType.uint32,
                device=DeviceRef.CPU(),
            )

        if expert_scales is None:
            # Create a dummy expert scales tensor with shape (num_experts,) for
            # MXFP4 and MXFP8.
            expert_scales = ops.broadcast_to(
                ops.constant(1.0, DType.float32, device=hidden.device),
                expert_ids.shape,
            )

        return grouped_matmul_block_scaled(
            hidden,
            weight,
            hidden_scales,
            weight_scales,
            expert_start,
            scales_offsets,
            expert_ids,
            expert_scales.to(hidden.device),
            usage_stats,
            estimated_total_m=estimated_total_m,
        )

    def prepare_weight_scales(
        self,
        gate_up: TensorValue,
        down: TensorValue,
        device: DeviceRef,
    ) -> tuple[TensorValue, TensorValue]:
        """Interleaves NVIDIA block scales for kernel layout."""
        return (
            _nv_interleave_block_scales(gate_up, device),
            _nv_interleave_block_scales(down, device),
        )

    def fused_silu_quantize(
        self,
        gate_up_projs: TensorValue,
        input_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        max_padded_M: int = 0,
        activation: GatedActivation | None = None,
    ) -> tuple[TensorValue, TensorValue]:
        """Applies the gated activation then quantizes the result.

        ``max_padded_M`` is accepted for ``QuantStrategy`` conformance; it only
        applies to the MX EP paths and is ignored here.
        """
        _, _, expert_start_indices, scales_offsets, expert_ids, _ = (
            expert_inputs
        )
        return fused_silu_quantized(
            gate_up_projs,
            expert_start_indices,
            self.config,
            self.dtype,
            input_scales,
            scales_offsets,
            activation=activation,
            expert_ids=expert_ids,
        )

    def prepare_swiglu_operands(
        self,
        expert_inputs: tuple[TensorValue, ...],
        *,
        expert_scales: TensorValue | None = None,
        input_scales: TensorValue | None = None,
    ) -> _PreparedSwigluOperands:
        """Normalizes the operands every fused-SwiGLU kernel call needs.

        Both the chained path and the EP-combine-send path hand the same
        operands to the same kernel, so the two derivations that are easy to
        get wrong live here instead of at each call site: the per-expert
        SiLU-output scale must be INVERTED, and the usage stats must be on the
        host. A call site that re-derived either one silently disagreed with
        this one.

        Args:
            expert_inputs: ``(hidden, hidden_scales, expert_start,
                scales_offsets, expert_ids, usage_stats)``.
            expert_scales: Per-expert matmul-epilogue scaling factors.
            input_scales: Raw per-expert SiLU-output scale.

        Returns:
            The normalized operands.

        Raises:
            ValueError: If NVFP4 is missing a required scale tensor.
        """
        if self.is_nvfp4 and input_scales is None:
            raise ValueError("NVFP4 requires input_scales")
        if self.is_nvfp4 and expert_scales is None:
            raise ValueError("NVFP4 requires expert_scales")

        (
            hidden,
            hidden_scales,
            expert_start,
            scales_offsets,
            expert_ids,
            usage_stats,
        ) = expert_inputs

        # The kernel binds the active-expert count as a HOST scalar.
        if usage_stats.device.is_gpu():
            usage_stats = ops.constant(
                [8192, int(expert_ids.shape[0])],
                dtype=DType.uint32,
                device=DeviceRef.CPU(),
            )

        return _PreparedSwigluOperands(
            hidden=hidden,
            hidden_scales=hidden_scales,
            expert_start=expert_start,
            scales_offsets=scales_offsets,
            expert_ids=expert_ids,
            usage_stats=usage_stats,
            c_input_scales=(
                (1.0 / input_scales).to(hidden.device)
                if input_scales is not None
                else None
            ),
            expert_scales=(
                expert_scales.to(hidden.device)
                if expert_scales is not None
                else None
            ),
        )

    def grouped_matmul_swiglu(
        self,
        weight: TensorValue,
        weight_scales: TensorValue,
        *,
        expert_scales: TensorValue | None = None,
        input_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...],
        estimated_total_m: TensorValue | None = None,
        activation: GatedActivation | None = None,
        a_row_scales: TensorValue | None = None,
        max_total_m: int = 0,
        prefill_dynamic_claim: bool = False,
    ) -> tuple[TensorValue, TensorValue]:
        """Runs the fused quantized grouped matmul + SwiGLU + quant kernel.

        Equivalent to ``grouped_matmul`` followed by ``fused_silu_quantize``,
        but folds both into a single SM100 kernel. The caller must pass a
        sigma-permuted ``weight`` and ``weight_scales`` (see
        ``max.nn._graph_ops.grouped_matmul_blocked_swiglu``); the layout is
        produced by :meth:`MoE.gate_up_proj` and
        :meth:`MoEQuantized.gate_up_proj_scales` when
        ``quant_config.can_use_fused_swiglu`` is set, or ships natively
        (gate, up)-interleaved in the checkpoint (the TP path gated by
        :meth:`MoEQuantized._can_fuse_swiglu_interleaved`).

        Args:
            weight: Sigma-permuted gate/up projection weights.
            weight_scales: Sigma-permuted gate/up projection scales (6D).
            expert_scales: Per-expert matmul-epilogue scaling factors.
                Typically ``nvfp4.gate_up_expert``.
            input_scales: Raw per-expert SiLU-output scale (``nvfp4.down_input``).
                The fused kernel consumes the inverted scale internally; this
                method inverts here to match the chained
                :meth:`fused_silu_quantize` convention.
            expert_inputs: Same tuple shape as :meth:`grouped_matmul`:
                ``(hidden, hidden_scales, expert_start, scales_offsets,
                expert_ids, usage_stats)``.
            estimated_total_m: Estimated total non-padded token count.
            activation: The gated activation the kernel fuses, forwarded to
                ``grouped_matmul_blocked_swiglu``.
            a_row_scales: Optional BF16 scale per ``hidden`` row, applied with
                the expert scale before the SwiGLU. NVFP4 only.
            max_total_m: Upper bound on ``hidden``'s row count when it is
                dynamic, or 0; see ``grouped_matmul_blocked_swiglu``.
            prefill_dynamic_claim: Whether a fused MegaFFN claims its prefill
                tiles from a shared counter; see
                ``grouped_matmul_blocked_swiglu``.

        Returns:
            Tuple ``(c_packed, c_swiglu_scales)`` matching the chained
            reference path byte-for-byte under the kernel's default
            ``match_bf16=True`` setting.
        """
        prepared = self.prepare_swiglu_operands(
            expert_inputs,
            expert_scales=expert_scales,
            input_scales=input_scales,
        )

        return grouped_matmul_blocked_swiglu(
            prepared.hidden,
            weight,
            prepared.hidden_scales,
            weight_scales,
            prepared.expert_start,
            prepared.scales_offsets,
            prepared.expert_ids,
            prepared.usage_stats,
            expert_scales=prepared.expert_scales,
            c_input_scales=prepared.c_input_scales,
            estimated_total_m=estimated_total_m,
            activation=activation,
            a_row_scales=a_row_scales,
            max_total_m=max_total_m,
            prefill_dynamic_claim=prefill_dynamic_claim,
        )


class BlockScaledStrategy:
    """MXFP4 and MXFP8 quantization for MoE on AMD.

    Runs the preshuffled-B grouped matmul
    (`block_scaled_grouped_matmul_amd_preb`). Weights and scales arrive
    row-major, as the checkpoint stores them; the graph permutes them into the
    preb layout, and the graph compiler hoists that into model init, as it
    does the NVIDIA scale interleave.
    """

    def __init__(self, config: QuantConfig, dtype: DType):
        self.config = config
        self.dtype = dtype

    def quantize(
        self,
        tensor: TensorValue,
        group_size: int,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes activations to MXFP4 and returns (quantized, scales)."""
        if self.config.is_mxfp8:
            # Would silently emit MXFP4 otherwise. The MXFP8 path gets its
            # activations from EP dispatch or `fused_silu_quantize`; a
            # standalone MXFP8 activation quantize kernel does not exist yet.
            raise NotImplementedError(
                "standalone MXFP8 activation quantize is not implemented; "
                "MXFP8 activations come from EP dispatch or fused_silu_quantize"
            )
        return quantize_dynamic_block_scaled_mxfp4(
            tensor,
            scales_type=self.config.weight_scale.dtype,
            out_type=DType.uint8,
        )

    def grouped_quantize(
        self,
        tensor: TensorValue,
        group_size: int,
        input_scale: TensorValue | None,
        expert_start: TensorValue,
        scales_offset: TensorValue | None,
        expert_ids: TensorValue,
    ) -> tuple[TensorValue, TensorValue]:
        """Falls back to ungrouped MXFP4 quantization."""
        return self.quantize(tensor, group_size)

    def grouped_matmul(
        self,
        weight: TensorValue,
        weight_scales: TensorValue,
        expert_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        estimated_total_m: TensorValue | None = None,
        a_scales_max_padded_m: int = 0,
        decode_grid_m_cap: int = 0,
        decode_grid_m_rows: int = 0,
    ) -> TensorValue:
        """Runs grouped MXFP4 matmul with per-expert scales."""
        (
            hidden,
            hidden_scales,
            expert_start,
            expert_ids,
            usage_stats,
        ) = expert_inputs

        return grouped_dynamic_block_scaled_matmul_amd(
            hidden,
            preshuffle_block_scaled_b(weight),
            hidden_scales,
            weight_scales,
            expert_start,
            expert_ids,
            usage_stats.to(DeviceRef.CPU()),
            estimated_total_m=estimated_total_m,
            preshuffled_b=True,
            a_scales_max_padded_m=a_scales_max_padded_m,
            decode_grid_m_cap=decode_grid_m_cap,
            decode_grid_m_rows=decode_grid_m_rows,
        )

    def grouped_matmul_swiglu_quant(
        self,
        weight: TensorValue,
        weight_scales: TensorValue,
        expert_inputs: tuple[TensorValue, ...] = (),
        estimated_total_m: TensorValue | None = None,
        a_scales_max_padded_m: int = 0,
        decode_grid_m_cap: int = 0,
        decode_grid_m_rows: int = 0,
        out_scales_max_padded_m: int = 0,
        activation: GatedActivation | None = None,
    ) -> tuple[TensorValue, TensorValue]:
        """Runs gemm1 with the activation and MXFP8 requantize folded in.

        Returns the activation already quantized plus its E8M0 block scales,
        so the caller skips the standalone activation kernel. Output N is half
        the matmul's N, since each (gate, up) pair collapses to one value.

        Args:
            weight: The gate/up weight, sigma-permuted on N so gate and up sit
                in adjacent columns. Split halves cannot be paired in-register
                and are rejected by the kernel's layout assumptions.
            weight_scales: Matching sigma-permuted E8M0 weight scales.
            expert_inputs: The EP dispatch 5-tuple.
            estimated_total_m: Row-count estimate used to pick the band.
            a_scales_max_padded_m: Nonzero when the input A-scales already sit
                in the per-expert slot layout: their build-time slot stride, so
                the standalone preshuffle is skipped.
            decode_grid_m_cap: Band cap for the decode grid.
            decode_grid_m_rows: Worst-case rows one expert can receive.
            out_scales_max_padded_m: Per-expert slot stride for the EMITTED
                scales. Nonzero selects the 4D slot layout that gemm2 reads
                without a preshuffle; zero emits plain row-major.
            activation: The gated activation the epilogue fuses, forwarded to
                ``grouped_dynamic_block_scaled_matmul_amd_swiglu_quant``.

        Returns:
            The MXFP8 activation and its E8M0 block scales.
        """
        (
            hidden,
            hidden_scales,
            expert_start,
            expert_ids,
            usage_stats,
        ) = expert_inputs

        return grouped_dynamic_block_scaled_matmul_amd_swiglu_quant(
            hidden,
            preshuffle_block_scaled_b(weight),
            hidden_scales,
            weight_scales,
            expert_start,
            expert_ids,
            usage_stats.to(DeviceRef.CPU()),
            estimated_total_m=estimated_total_m,
            a_scales_max_padded_m=a_scales_max_padded_m,
            decode_grid_m_cap=decode_grid_m_cap,
            decode_grid_m_rows=decode_grid_m_rows,
            out_scales_max_padded_m=out_scales_max_padded_m,
            activation=activation,
        )

    def grouped_ffn_amd(
        self,
        gate_up_weight: TensorValue,
        gate_up_scales: TensorValue,
        down_weight: TensorValue,
        down_scales: TensorValue,
        workspace: BufferValue,
        expert_inputs: tuple[TensorValue, ...],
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
        """Runs the whole MoE FFN in one op on AMD gfx950.

        That is the one-launch MegaFFN in the decode band, the prefill GEMMs
        above ``prefill_band_m``, else the chain it replaces. At MXFP8 that is
        :meth:`grouped_matmul_swiglu_quant` then :meth:`grouped_matmul`; at
        MXFP4 :meth:`grouped_matmul`, :meth:`fused_silu_quantize`, then
        :meth:`grouped_matmul`.

        Args:
            gate_up_weight: The gate/up weight: sigma-permuted at MXFP8,
                split ``[gate | up]`` at MXFP4.
            gate_up_scales: Its preshuffled E8M0 scales.
            down_weight: The down weight.
            down_scales: Its preshuffled E8M0 scales.
            workspace: The call site's persistent MegaFFN counter buffer.
            expert_inputs: The EP dispatch 5-tuple; the A-scales must be in
                the per-expert slot layout.
            estimated_total_m: Row-count estimate that picks the regime.
            scales_max_padded_m: The slot stride of the A-scales.
            decode_grid_m_cap: Decode-band gate.
            decode_grid_m_rows: Worst-case rows one expert can receive.
            mega_band_m: The MegaFFN's band on ``estimated_total_m``.
            mega_max_rows: The most rows this GPU receives inside it.
            prefill_band_m: The prefill GEMMs' band floor on
                ``estimated_total_m`` (0: never).
            prefill_mega: Runs that band as one MegaFFN launch.
            activation: The gated activation.

        Returns:
            The bf16 FFN output.
        """
        (
            hidden,
            hidden_scales,
            expert_start,
            expert_ids,
            usage_stats,
        ) = expert_inputs
        return grouped_ffn_block_scaled_amd(
            hidden,
            preshuffle_block_scaled_b(gate_up_weight),
            hidden_scales,
            gate_up_scales,
            preshuffle_block_scaled_b(down_weight),
            down_scales,
            expert_start,
            expert_ids,
            usage_stats.to(DeviceRef.CPU()),
            workspace,
            estimated_total_m,
            scales_max_padded_m,
            decode_grid_m_cap,
            decode_grid_m_rows,
            mega_band_m,
            mega_max_rows,
            prefill_band_m=prefill_band_m,
            prefill_mega=prefill_mega,
            activation=activation,
        )

    def prepare_weight_scales(
        self,
        gate_up: TensorValue,
        down: TensorValue,
        device: DeviceRef,
    ) -> tuple[TensorValue, TensorValue]:
        """Permutes the scales into the preb kernel's layout."""
        return (
            preshuffle_block_scaled_b_scales(gate_up.to(device)),
            preshuffle_block_scaled_b_scales(down.to(device)),
        )

    def fused_silu_quantize(
        self,
        gate_up_projs: TensorValue,
        input_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        max_padded_M: int = 0,
        activation: GatedActivation | None = None,
    ) -> tuple[TensorValue, TensorValue]:
        """Applies the gated activation then MXFP4-quantizes, in one kernel."""
        _, _, expert_start_indices, _, _ = expert_inputs
        return fused_silu_quantized(
            gate_up_projs,
            expert_start_indices,
            self.config,
            self.dtype,
            input_scales,
            max_padded_M=max_padded_M,
            activation=activation,
        )


class Mxfp6Strategy:
    """MXFP6 quantization for MoE (A6W6).

    Preshuffled-B only: an FP6 lane fragment is 24 bytes, which the kernel
    reads plane-split, and the dense row-major grouped kernel has no path for
    that layout. The graph permutes the row-major weights into it, as
    :class:`BlockScaledStrategy` does.

    Unlike :class:`Mxfp4Strategy` there is no fused activation kernel, so the
    down-projection input is produced as bf16 SwiGLU followed by a standalone
    MXFP6 quantize. That is a real extra pass over the activations; it is
    correct, and the fusion is a performance item, not a correctness one.
    """

    def __init__(self, config: QuantConfig, dtype: DType) -> None:
        self.config = config
        self.dtype = dtype
        self.fp6_format = config.mxfp6_format

    def quantize(
        self,
        tensor: TensorValue,
        group_size: int,
    ) -> tuple[TensorValue, TensorValue]:
        """Quantizes activations to MXFP6 and returns (quantized, scales)."""
        return quantize_dynamic_block_scaled_mxfp6(
            tensor,
            fp6_format=self.fp6_format,
            scales_type=self.config.weight_scale.dtype,
            out_type=DType.uint8,
        )

    def grouped_quantize(
        self,
        tensor: TensorValue,
        group_size: int,
        input_scale: TensorValue | None,
        expert_start: TensorValue,
        scales_offset: TensorValue | None,
        expert_ids: TensorValue,
    ) -> tuple[TensorValue, TensorValue]:
        """Falls back to ungrouped MXFP6 quantization."""
        return self.quantize(tensor, group_size)

    def grouped_matmul(
        self,
        weight: TensorValue,
        weight_scales: TensorValue,
        expert_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        estimated_total_m: TensorValue | None = None,
        a_scales_max_padded_m: int = 0,
        decode_grid_m_cap: int = 0,
        decode_grid_m_rows: int = 0,
    ) -> TensorValue:
        """Runs the grouped MXFP6 matmul with per-expert scales."""
        (
            hidden,
            hidden_scales,
            expert_start,
            expert_ids,
            usage_stats,
        ) = expert_inputs

        return grouped_dynamic_scaled_mxfp6_matmul(
            hidden,
            preshuffle_block_scaled_b(weight, lane_bytes=MXFP6_LANE_BYTES),
            hidden_scales,
            weight_scales,
            expert_start,
            expert_ids,
            usage_stats.to(DeviceRef.CPU()),
            fp6_format=self.fp6_format,
            estimated_total_m=estimated_total_m,
            decode_grid_m_cap=decode_grid_m_cap,
            decode_grid_m_rows=decode_grid_m_rows,
            a_scales_max_padded_m=a_scales_max_padded_m,
        )

    def prepare_weight_scales(
        self,
        gate_up: TensorValue,
        down: TensorValue,
        device: DeviceRef,
    ) -> tuple[TensorValue, TensorValue]:
        """Permutes the scales into the preb kernel's layout."""
        return (
            preshuffle_block_scaled_b_scales(gate_up.to(device)),
            preshuffle_block_scaled_b_scales(down.to(device)),
        )

    def fused_silu_quantize(
        self,
        gate_up_projs: TensorValue,
        input_scales: TensorValue | None = None,
        expert_inputs: tuple[TensorValue, ...] = (),
        max_padded_M: int = 0,
        activation: GatedActivation | None = None,
    ) -> tuple[TensorValue, TensorValue]:
        """Applies the gated activation and MXFP6-quantizes, in one kernel.

        Emits ``ep.fused_silu.mxfp6`` (``fused_silu_mxfp6_kernel``), matching
        how MXFP4 and MXFP8 drive this step. It replaces a bf16 SwiGLU built
        from graph primitives plus a standalone quantize -- an IR diff against
        MXFP8 showed that costing an extra ``split``/``sigmoid``/``mul``/``max``
        per MoE layer per device (456 of each at dp=2/ep=8) and an extra
        ``quantization.quantize.dynamic.block.scaled.mxfp6``.

        The kernel writes the E8M0 scale straight into the grouped matmul's
        per-expert slot at the ``max_padded_M`` stride. The slot layout is
        shared across MX formats (``scale_4d_slot_byte_off`` keys on
        ``K_SCALES`` and ``MXFP6_SF_VECTOR_SIZE`` is 32 like FP4/FP8), so the
        reader is unchanged.
        """
        _, _, expert_start_indices, _, _ = expert_inputs
        return fused_silu_quantized(
            gate_up_projs,
            expert_start_indices,
            self.config,
            self.dtype,
            input_scales,
            max_padded_M=max_padded_M,
            activation=activation,
        )


# The SM100 block-scaled matmuls read scales in 128-row by 4-column granules,
# each stored as a [32, 4, 4] atom: see `set_scale_factor` in
# `linalg/fp4_utils.mojo`.
_SF_ATOM_ROWS = 32
_SF_GRANULE_ROWS = 128
_SF_ATOM_COLS = 4


def interleaved_block_scales_shape(rows: int, cols: int) -> list[int]:
    """Returns the SM100 interleaved layout's shape for ``[rows, cols]`` scales.

    The layout is ``[rows / 128, cols / 4, 32, 4, 4]``, the shape
    :func:`~max.nn._graph_ops.block_scales_interleave` produces. Scale row ``r``,
    column ``c`` is stored at
    ``[r // 128, c // 4, r % 32, (r % 128) // 32, c % 4]``, so a range of whole
    row granules or whole column granules of the interleaved tensor is the
    interleave of the matching slice of the row-major scales.

    Args:
        rows: The number of scale rows, one per weight output row.
        cols: The number of scale columns, one per 32-element block.

    Returns:
        The rank-5 interleaved shape.

    Raises:
        ValueError: If ``rows`` is not a multiple of 128 or ``cols`` is not a
            multiple of 4.
    """
    if rows % _SF_GRANULE_ROWS or cols % _SF_ATOM_COLS:
        raise ValueError(
            f"block scales [{rows}, {cols}] are not whole "
            f"{_SF_GRANULE_ROWS}x{_SF_ATOM_COLS} interleave granules"
        )
    return [
        rows // _SF_GRANULE_ROWS,
        cols // _SF_ATOM_COLS,
        _SF_ATOM_ROWS,
        _SF_GRANULE_ROWS // _SF_ATOM_ROWS,
        _SF_ATOM_COLS,
    ]


def _nv_interleave_block_scales(
    scales: TensorValue, device: DeviceRef
) -> TensorValue:
    """Interleaves rank-3 block scales for SM100 kernel consumption."""
    if scales.rank != 3:
        raise ValueError(
            f"expected block scales of rank 3 but got {scales.rank}"
        )
    # Only NVFP4 uses one FP8_E4M3FN scale per 16 elements,
    group_size = 16 if scales.dtype == DType.float8_e4m3fn else 32
    num_experts = int(scales.shape[0])
    scales = scales.to(device)
    scale_m = scales.shape[1]
    scale_k = scales.shape[2]
    if int(scale_m) % _SF_GRANULE_ROWS == 0:
        # No row granule spans two experts, so one interleave of all experts'
        # rows is byte-identical to interleaving each expert and stacking.
        interleaved = block_scales_interleave(
            scales.reshape([num_experts * scale_m, scale_k]), group_size
        )
        return interleaved.reshape(
            [num_experts, int(scale_m) // _SF_GRANULE_ROWS]
            + list(interleaved.shape[1:])
        )
    expert_scales = ops.split(scales, [1] * num_experts, axis=0)
    return ops.stack(
        [
            block_scales_interleave(s.reshape([scale_m, scale_k]), group_size)
            for s in expert_scales
        ],
        axis=0,
    )
