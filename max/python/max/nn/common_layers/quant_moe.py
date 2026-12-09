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

"""Quantize-aware MoE layers."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, NamedTuple, TypeVar

from max import functional as F
from max import tree
from max.driver import (
    CPU,
    Device,
    accelerator_api,
    accelerator_architecture_name,
)
from max.dtype import DType
from max.graph import DimLike, Graph, TensorValue
from max.nn import Module
from max.nn._graph_ops.ep import _SHARED_EXPERT_STREAM_ID
from max.nn.activation import GatedActivation
from max.nn.common_layers._sharding import shard_and_stack
from max.nn.common_layers.mesh_axis import DP
from max.nn.common_layers.moe import MoEGate
from max.nn.ep import (
    EPBuffers,
    Grouped,
    Route,
    combine,
    combine_local,
    dispatch,
    dispatch_finish,
    dispatch_local,
    dispatch_start,
    grouped_matmul_bounds,
)
from max.nn.ep_config import EPConfig
from max.nn.kernels import (
    grouped_quantize_dynamic_block_scaled,
    moe_create_indices,
    moe_create_indices_packed,
    moe_finalize,
)
from max.nn.kernels.quant import moe_fp8_host_usage_stats
from max.nn.quant_config import QuantConfig, QuantFormat
from max.nn.sequential import ModuleList
from max.tensor import (
    Tensor,
    default_device,
    default_dtype,
    defaults,
)
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Replicated,
    Sharded,
)
from typing_extensions import Self

from . import quant_ops
from .quant_linear import QuantizedMLP, tensor_parallel_mlp
from .quant_ops import (
    EPDispatchPayload,
    NVFP4ExpertScales,
    ep_requires_dispatch_scales,
    moe_requires_scales_offsets,
    routed_weight_dtype,
)
from .quant_tensor import (
    FP8BlockActivation,
    FP8BlockTensor,
    MXFP8Tensor,
    NVFP4Activation,
    NVFP4Tensor,
    QuantAwareTensor,
    all_compressed_tensors_nvfp4,
    all_nvfp4,
)

_M = TypeVar("_M", bound=Module[..., Any])

_SHARED_EXPERT_OVERLAP_ENV = "MODULAR_OVERLAP_SHARED_EXPERT"
"""Selects where the shared expert runs: ``1`` on a side stream, ``0`` inline.

Unset keeps each layer's own default (see :func:`_shared_expert_overlap`), and
any value other than ``0`` means on, which is the rule every reader of the
variable has always applied.
"""

_AMD_BLOCKWISE_MEGA_FFN_SHAPES = frozenset({(6144, 2048), (4096, 2048)})
"""``(hidden, expert width)`` pairs the blockwise-FP8 AMD MegaFFN is
validated on: GLM-5.3 and GLM-5.3-Flash."""

_AMD_BLOCKWISE_MEGA_FFN_OP = "moe.grouped.ffn.blockwise.fp8.amd"
"""The blockwise-FP8 AMD MegaFFN op, registered only by the closed-source
kernel packages."""


def _blockwise_mega_ffn_amd_is_registered() -> bool:
    """Reports whether the current graph's kernel library has the MegaFFN op.

    A source-only build lacks it, so its experts run the grouped-matmul chain.
    """
    with ensure_context():
        return _AMD_BLOCKWISE_MEGA_FFN_OP in Graph.current._kernel_library


def _shared_expert_overlap(default: bool) -> bool:
    """Reads ``MODULAR_OVERLAP_SHARED_EXPERT`` for one layer's own default.

    ``0`` runs the shared expert inline and every other value on a side
    stream, the rule the expert-parallel forward has applied since the
    variable existed. Parsing it in one place is what keeps the readers
    outside the legacy expert-parallel module agreeing on that. Unset keeps
    the calling layout's shipped behaviour: on for the expert-parallel
    layers, which overlap the shared expert with their dispatch and combine
    (:meth:`QuantizedMoE._compute_shared_experts`), and whatever the layer
    asks for elsewhere -- off in Mistral Large 4, both for its
    expert-parallel layer, whose region is not reproducible, and for its
    tensor-parallel one, which opts in only to measure the overlap.

    Args:
        default: What an unset variable means for this layer.

    Returns:
        Whether to run the shared expert on a side stream.
    """
    raw = os.environ.get(_SHARED_EXPERT_OVERLAP_ENV)
    if raw is None:
        return default
    return raw != "0"


def _on_device(module: _M, device: int) -> _M:
    """Returns a copy of ``module`` holding only its weights on ``device``."""
    return tree.map(
        lambda t: t.local_shards[device], module, leaf=Tensor, shared=True
    )


class _EPExchange:
    """The :mod:`max.nn.ep` exchange, over the buffers of one forward.

    Each dispatch returns the tokens each device received, and each combine
    returns one result per device, in mesh order.
    """

    def __init__(self, layer: ExpertParallelMoE, buffers: EPBuffers) -> None:
        self._config = layer.ep_config
        self._quant_config = layer.quant_config
        self._buffers = buffers
        self._mesh = layer.mesh
        self._grouped: Grouped | None = None
        self._route: Route | None = None

    def _scales(self, input_scales: list[Tensor] | None) -> Tensor | None:
        replicated = DeviceMapping(
            self._mesh, (Replicated(),) * self._mesh.ndim
        )
        return (
            Tensor.from_shard_values(input_scales, replicated)
            if input_scales is not None
            else None
        )

    def _received(self, grouped: Grouped, route: Route) -> EPDispatchPayload:
        self._grouped, self._route = grouped, route
        return EPDispatchPayload.from_grouped(
            grouped, self._quant_config, self._config
        )

    def _sent(self, outputs: list[Tensor]) -> tuple[Tensor, Route]:
        assert self._grouped is not None and self._route is not None
        return (
            Tensor.from_shard_values(outputs, self._grouped.tokens.mapping),
            self._route,
        )

    def dispatch(
        self,
        x: Tensor,
        ids: Tensor,
        input_scales: list[Tensor] | None,
        layer_idx: Tensor | None,
    ) -> EPDispatchPayload:
        return self._received(
            *dispatch(
                self._config,
                self._buffers,
                x,
                ids,
                input_scales=self._scales(input_scales),
                layer_idx=layer_idx,
            )
        )

    def dispatch_local(
        self,
        x: Tensor,
        ids: Tensor,
        input_scales: list[Tensor] | None,
        layer_idx: Tensor | None,
    ) -> EPDispatchPayload:
        return self._received(
            *dispatch_local(
                self._config,
                self._buffers,
                x,
                ids,
                input_scales=self._scales(input_scales),
                layer_idx=layer_idx,
            )
        )

    def dispatch_start(
        self, x: Tensor, ids: Tensor, input_scales: list[Tensor] | None
    ) -> None:
        dispatch_start(
            self._config,
            self._buffers,
            x,
            ids,
            input_scales=self._scales(input_scales),
        )

    def dispatch_finish(
        self, x: Tensor, layer_idx: Tensor | None
    ) -> EPDispatchPayload:
        return self._received(
            *dispatch_finish(
                self._config, self._buffers, x, layer_idx=layer_idx
            )
        )

    def combine(
        self, outputs: list[Tensor], x: Tensor, weights: Tensor
    ) -> list[Tensor]:
        sent, route = self._sent(outputs)
        return list(
            combine(
                self._config, self._buffers, sent, route, x, weights
            ).local_shards
        )

    def combine_local(
        self, outputs: list[Tensor], weights: Tensor, ids: Tensor
    ) -> list[Tensor]:
        sent, route = self._sent(outputs)
        return list(
            combine_local(
                self._config, self._buffers, sent, route, weights, ids
            ).local_shards
        )


def _mesh(target: Device | DeviceMesh | DeviceMapping) -> DeviceMesh:
    """Resolve a transfer target to a :class:`DeviceMesh`."""
    if isinstance(target, DeviceMesh):
        return target
    if isinstance(target, DeviceMapping):
        return target.mesh
    return DeviceMesh.single(target)


def _split_axis(mesh: DeviceMesh) -> str | None:
    """Returns the axis to split a shared expert over; callers hold one axis.

    A ``tp`` spec resolves to replicated on a data-parallel mesh, where every
    device would then add the whole shared expert to its partial sum; there
    the split is over ``dp``. ``None`` is the ``tp`` default.
    """
    return DP if DP in mesh.axis_names else None


def _stack_experts(
    per_expert: list[QuantAwareTensor],
    *,
    shard_axis: int | None,
    mesh: DeviceMesh,
) -> QuantAwareTensor:
    """Stack per-expert weights and optionally scatter across a mesh.

    Args:
        per_expert: One :class:`~.quant_ops.QuantAwareTensor` per global
            expert (homogeneous: all bf16 or all
            :class:`~.quant_tensor.FP8BlockTensor`).
        shard_axis: Tensor axis to shard along for TP; ``None`` for no shard.
        mesh: :class:`~max.tensor.sharding.DeviceMesh` to scatter onto.

    Returns:
        A single stacked :class:`~.quant_ops.QuantAwareTensor`, distributed
        when ``shard_axis`` is provided and ``mesh.num_devices > 1``.
    """
    stacked = quant_ops.stack(per_expert, axis=0)
    if shard_axis is None or mesh.num_devices == 1:
        return stacked
    # Scatter: bf16 path uses Tensor.to(Sharded); FP8 uses FP8BlockTensor.shard.
    if isinstance(stacked, (FP8BlockTensor, NVFP4Tensor, MXFP8Tensor)):
        return stacked.shard(shard_axis, mesh)
    assert isinstance(stacked, Tensor)
    return stacked.to(DeviceMapping(mesh, (Sharded(axis=shard_axis),)))


class ExpertStacks(NamedTuple):
    """What each device's expert matmuls read that no step changes."""

    gate_up: list[QuantAwareTensor]
    down: list[QuantAwareTensor]
    global_scale: list[Tensor] | None
    """The NVFP4 dispatch scale."""
    usage_stats: list[Tensor] | None
    """The exchange's bf16 matmul bounds, which its kernel reads on device."""
    dispatch_scale: list[Tensor] | None = None
    """``1 / global_scale`` for each local expert, quantizing local rows."""
    nvfp4_scales: list[NVFP4ExpertScales] | None = None
    """The NVFP4 matmuls' weight-only scalars."""


def _with_kernel_scales(weight: QuantAwareTensor) -> QuantAwareTensor:
    """``weight`` as the matmuls take it, with its scalars on its device.

    NVFP4 block scales come interleaved for the kernel.
    """
    if not isinstance(weight, NVFP4Tensor):
        return weight
    device = weight.weight.device
    return NVFP4Tensor(
        weight=weight.weight,
        weight_scale=quant_ops.kernel_grouped_scales(
            weight.weight_scale, sf_vector_size=weight.block_size[1]
        ),
        weight_scale_2=weight.weight_scale_2.to(device),
        input_scale=weight.input_scale.to(device),
        block_size=weight.block_size,
    )


def _local_expert_matmul(
    tokens: QuantAwareTensor,
    gate_up: QuantAwareTensor,
    down: QuantAwareTensor,
    expert_start: Tensor,
    expert_ids: Tensor,
    usage_stats: Tensor | None = None,
    quant_config: QuantConfig | None = None,
    scales_offset: Tensor | None = None,
    estimated_total_m: Tensor | None = None,
    accum_dtype: DType | None = None,
    decode_grid_m_cap: int = 0,
    swiglu_limit: float = 0.0,
    scales: NVFP4ExpertScales | None = None,
    activation: GatedActivation | None = None,
    max_total_m: int = 0,
) -> Tensor:
    """Runs local expert matmuls on dispatched tokens."""
    down_in = quant_ops.grouped_matmul_silu(
        tokens,
        gate_up,
        down,
        expert_start,
        expert_ids,
        usage_stats,
        quant_config,
        scales_offset=scales_offset,
        estimated_total_m=estimated_total_m,
        accum_dtype=accum_dtype,
        decode_grid_m_cap=decode_grid_m_cap,
        activation=activation,
        swiglu_limit=swiglu_limit,
        scales=scales,
        max_total_m=max_total_m,
    )
    return quant_ops.grouped_matmul(
        down_in,
        down,
        expert_start,
        expert_ids,
        usage_stats,
        scales_offset=scales_offset,
        estimated_total_m=estimated_total_m,
        decode_grid_m_cap=decode_grid_m_cap,
        expert_scales=scales.down if scales else None,
    )


def _new_expert(
    hidden_dim: int, moe_dim: int, quant_config: QuantConfig | None
) -> QuantizedMLP:
    """Create a new quantized MLP expert."""
    return QuantizedMLP(
        hidden_dim=hidden_dim,
        feed_forward_length=moe_dim,
        quant_config=quant_config,
    )


class QuantizedMoE(Module[..., Tensor]):
    """Mixture of Experts with quantize-aware expert weights."""

    gate: MoEGate
    experts: ModuleList[QuantizedMLP]
    shared_experts: QuantizedMLP | None

    gate_up_accum_dtype: ClassVar[DType | None] = None
    """Upcast applied to the gate/up output before the SwiGLU, when set."""

    combine_accum_dtype: ClassVar[DType | None] = None
    """Accumulation dtype for the router-weight combine and the shared-expert
    add. When set, :meth:`forward` casts back to the input dtype at the end."""

    # ``mlp_cls`` builds the shared expert. DeepSeek-V3.2 substitutes an MLP
    # whose activation runs in float32; the routed experts always take the
    # grouped-matmul path, so only the shared one is parameterized.

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        num_experts_per_token: int,
        moe_dim: int,
        gate_cls: Callable[..., MoEGate] = MoEGate,
        has_shared_experts: bool = False,
        shared_experts_dim: int = 0,
        quant_config: QuantConfig | None = None,
        mlp_cls: Callable[..., QuantizedMLP] = QuantizedMLP,
        swiglu_limit: float = 0.0,
        activation: GatedActivation | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.moe_dim = moe_dim
        self.quant_config = quant_config
        # Clamps the routed experts' activation inputs; the shared expert takes
        # its own through ``mlp_cls``.
        self.swiglu_limit = swiglu_limit
        # The routed experts' gated activation; ``None`` is SiLU.
        self.activation = activation

        self.gate = gate_cls(
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            num_experts_per_token=num_experts_per_token,
        )

        self.shared_experts: QuantizedMLP | None = None
        if has_shared_experts:
            assert shared_experts_dim > 0
            shared_experts_quant_config: QuantConfig | None = None
            if quant_config is not None:
                if quant_config.shared_experts_use_quant(
                    routed_weight_dtype(quant_config)
                ):
                    shared_experts_quant_config = quant_config
            self.shared_experts = mlp_cls(
                hidden_dim=hidden_dim,
                feed_forward_length=shared_experts_dim,
                quant_config=shared_experts_quant_config,
            )

        _, self.mesh = defaults()
        self.experts = self._init_experts()

    def _init_experts(self) -> ModuleList[QuantizedMLP]:
        return ModuleList(
            [
                _new_expert(self.hidden_dim, self.moe_dim, self.quant_config)
                for _ in range(self.num_experts)
            ]
        )

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> Self:
        """Moves the MoE layer to a single device."""
        super().to(target)
        self.mesh = _mesh(target)
        return self

    @property
    def gate_up_proj(self) -> list[QuantAwareTensor]:
        """Per-device ``[gate, up]`` expert-weight bundle."""
        per_expert: list[QuantAwareTensor] = []
        for expert in self.experts:
            assert isinstance(expert, QuantizedMLP)
            per_expert.append(
                quant_ops.concat_weights(
                    expert.gate_proj.weight, expert.up_proj.weight, axis=0
                )
            )
        return [_stack_experts(per_expert, shard_axis=None, mesh=self.mesh)]

    @property
    def down_proj(self) -> list[QuantAwareTensor]:
        """Per-device down-projection weight bundle (bf16 or FP8; one entry)."""
        per_expert: list[QuantAwareTensor] = []
        for expert in self.experts:
            assert isinstance(expert, QuantizedMLP)
            per_expert.append(expert.down_proj.weight)
        return [_stack_experts(per_expert, shard_axis=None, mesh=self.mesh)]

    def _combine_expert_outputs(
        self,
        down_projs: Tensor,
        restore_token_order: Tensor,
        router_weight: Tensor,
        dtype: DType,
    ) -> Tensor:
        """Restores token order and weight-combines the per-token expert outputs."""
        return moe_finalize(
            down_projs, restore_token_order, router_weight, dtype
        )

    def _routed_experts(
        self,
        x: Tensor,
        router_idx: Tensor,
        router_weight: Tensor,
        gate_up: QuantAwareTensor,
        down: QuantAwareTensor,
    ) -> Tensor:
        """Routes one device's tokens through its expert weights."""
        needs_scales_offset = moe_requires_scales_offsets(self.quant_config)

        # Unpack the common five outputs, then pull the offset only when it was
        # requested — one code path, no fork on the return-tuple shape.
        (
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
            *scales_offset_maybe,
        ) = moe_create_indices(
            F.cast(F.reshape(router_idx, [-1]), DType.int32),
            self.num_experts,
            needs_scales_offset=needs_scales_offset,
        )
        scales_offset = scales_offset_maybe[0] if needs_scales_offset else None
        if isinstance(gate_up, FP8BlockTensor) and isinstance(
            down, FP8BlockTensor
        ):
            expert_usage_stats = moe_fp8_host_usage_stats(
                expert_usage_stats,
                token_expert_order.shape[0],
                expert_ids.shape[0],
            )

        permuted_states = F.gather(
            x,
            F.cast(
                token_expert_order // self.num_experts_per_token, DType.int32
            ),
            axis=0,
        )

        down_projs = _local_expert_matmul(
            permuted_states,
            gate_up,
            down,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            quant_config=self.quant_config,
            scales_offset=scales_offset,
            accum_dtype=self.gate_up_accum_dtype,
            swiglu_limit=self.swiglu_limit,
            activation=self.activation,
        )
        return self._combine_expert_outputs(
            down_projs,
            restore_token_order,
            router_weight,
            self.combine_accum_dtype or x.dtype,
        )

    def _shared_experts_inline(
        self, x: Tensor, devices: Sequence[int]
    ) -> list[Tensor]:
        """Runs the shared expert on the main stream for ``devices``.

        Returns:
            One shared-expert output per entry of ``devices``, in order.
        """
        shared_experts = self.shared_experts
        assert shared_experts is not None
        return [
            _on_device(shared_experts, device)(x.local_shards[device])
            for device in list(devices)
        ]

    def _compute_shared_experts(
        self, x: Tensor, devices: Sequence[int]
    ) -> list[Tensor]:
        """Runs the shared expert for ``devices`` on a side stream.

        Honors ``MODULAR_OVERLAP_SHARED_EXPERT`` through
        :func:`_shared_expert_overlap`, whose default here is on because the
        expert-parallel models ship this schedule: ``0`` runs the shared expert
        inline on the main stream instead. Each caller owns that decision, so
        an override can decline the overlap outright
        (:meth:`_shared_experts_inline`), as Mistral Large 4's expert-parallel
        layer does, and a layer with no communication to hide under can call
        this only when the variable is ``1``, as its tensor-parallel one does.

        Args:
            x: The hidden state, replicated or distributed over the mesh.
            devices: The mesh positions to run, in order. These index
                :meth:`Tensor.local_shards`, whose entries are positional: entry
                ``i`` belongs to ``mesh.devices[i]`` whatever that device's id.

        Returns:
            One shared-expert output per entry of ``devices``, in order.
        """
        if not _shared_expert_overlap(default=True):
            return self._shared_experts_inline(x, devices)

        shared_experts = self.shared_experts
        assert shared_experts is not None
        devices = list(devices)

        def run_shared_experts(*inputs: Tensor) -> list[Tensor]:
            return [
                _on_device(shared_experts, device)(shard)
                for device, shard in zip(devices, inputs, strict=True)
            ]

        inputs = [x.local_shards[device] for device in devices]
        return F.side_stream(
            inputs,
            run_shared_experts,
            result_types=[shard.type for shard in inputs],
            stream_id=_SHARED_EXPERT_STREAM_ID,
        )

    @property
    def needs_every_row(self) -> bool:
        """Whether every device must hold every row of the input.

        See :class:`~max.nn.common_layers.moe_exchange.SumsOverDevices`.
        """
        return False

    def complete_rows(self, y: Tensor) -> Tensor:
        """Completes a :meth:`forward` result that the devices hold in parts.

        Args:
            y: What :meth:`forward` returned for rows replicated on the mesh.

        Returns:
            The complete output rows, replicated on the mesh.
        """
        return y

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass for the MoE layer.

        Args:
            x: ``(seq_len, hidden_dim)``.

        Returns:
            ``(seq_len, hidden_dim)``.
        """
        router_idx, router_weight = self.gate(x)
        # Each device routes its own tokens through every expert, so the
        # output rows are placed as the tokens are.
        routed_expert_out = F.call_on_mesh(
            self._routed_experts, x.mesh, out_specs=router_weight.mapping
        )(x, router_idx, router_weight, self.gate_up_proj[0], self.down_proj[0])

        if self.shared_experts is not None:
            shared_out = self.shared_experts(x)
            if self.combine_accum_dtype is not None:
                shared_out = shared_out.cast(self.combine_accum_dtype)
            routed_expert_out += shared_out
        if self.combine_accum_dtype is not None:
            routed_expert_out = routed_expert_out.cast(x.dtype)
        return routed_expert_out


class TensorParallelMoE(QuantizedMoE):
    """Quantize-aware MoE with tensor parallelism."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._initial_moe_dim = self.moe_dim
        self._set_mesh(self.mesh)
        if self.shared_experts is not None:
            self.shared_experts = tensor_parallel_mlp(
                self.shared_experts, _split_axis(self.mesh)
            )
        for n, expert in enumerate(self.experts):
            assert isinstance(expert, QuantizedMLP)
            self.experts[n] = tensor_parallel_mlp(expert)

    def _init_experts(self) -> ModuleList[QuantizedMLP]:
        dtype, mesh = defaults()
        # With multiple devices, build the experts on CPU. Experts are sharded,
        # stacked, and moved to the mesh later.
        placement = (
            contextlib.nullcontext()
            if mesh.num_devices == 1
            else default_device(CPU())
        )
        with placement, default_dtype(dtype):
            return super()._init_experts()

    def _set_mesh(self, mesh: DeviceMesh) -> None:
        if mesh.ndim != 1:
            raise ValueError(
                "Mesh used with TensorParallelMoE must have exactly one device"
                f" axis, but got {mesh}"
            )
        if self._initial_moe_dim % mesh.num_devices != 0:
            raise ValueError(
                f"moe_dim ({self._initial_moe_dim}) must be divisible by the "
                f"number of devices ({mesh.num_devices}) for tensor "
                "parallelism"
            )
        moe_dim = self._initial_moe_dim // mesh.num_devices
        # The down weight is split on K, and its data and block scales are
        # split evenly on their own lengths; they line up only when each
        # device's K slice holds whole scale blocks.
        qc = self.quant_config
        if qc is not None and (qc.is_mxfp8 or qc.is_nvfp4):
            block_size = qc.weight_scale.block_size
            assert block_size is not None
            if moe_dim % block_size[1] != 0:
                raise ValueError(
                    f"moe_dim per device ({moe_dim}) must be a multiple of "
                    f"the weight scale block ({block_size[1]}) for "
                    f"{qc.format} tensor parallelism"
                )
        self.mesh = mesh
        self.moe_dim = moe_dim

    def to(self, target: Device | DeviceMesh | DeviceMapping) -> Self:
        """Moves the MoE layer to a single device."""
        super().to(target)
        self._set_mesh(self.mesh)
        return self

    def _shard_stack_tensors(
        self,
        per_expert: list[Tensor],
        axis: int,
        shard_shape: list[DimLike] | None = None,
    ) -> list[Tensor]:
        """Shard each weight in ``per_expert`` along ``axis`` and stack."""
        shards: list[Tensor] = []
        for shard in shard_and_stack(per_expert, self.mesh.devices, axis=axis):
            assert isinstance(shard, Tensor)
            if shard_shape is not None:
                shard = shard.reshape(shard_shape)
            shards.append(shard)
        return shards

    @property
    def gate_up_proj(self) -> list[QuantAwareTensor]:
        """Per-device ``[gate, up]`` weight bundle, sharded along ``moe_dim``."""
        if self.mesh.num_devices == 1:
            return super().gate_up_proj

        # Interleave per-expert gate/up so each device receives a contiguous
        # ``gate||up`` block of its ``moe_dim`` slice.
        interleaved: list[QuantAwareTensor] = []
        gates: list[QuantAwareTensor] = []
        for e in self.experts:
            assert isinstance(e, QuantizedMLP)
            interleaved.extend((e.gate_proj.weight, e.up_proj.weight))
            gates.append(e.gate_proj.weight)

        def _combine_gate_up(tensors: list[Tensor]) -> list[Tensor]:
            # The shard is along axis 0, so each leaf's trailing dim is
            # preserved: ``hidden_dim`` for the data leaf, ``hidden_dim //
            # block_k`` for the FP8 block-scale leaf. Read it off the leaf
            # rather than discriminating on a leaf name.
            return self._shard_stack_tensors(
                tensors,
                axis=0,
                shard_shape=[self.num_experts, -1, tensors[0].shape[-1]],
            )

        # ``interleaved`` has two entries per expert, but an NVFP4 expert has a
        # single global scale pair shared by its gate and up rows, so those come
        # off the gate weights.
        return quant_ops.combine_quant_per_device(
            interleaved, _combine_gate_up, global_scale_items=gates
        )

    @property
    def down_proj(self) -> list[QuantAwareTensor]:
        """Per-device down-projection weight bundle, sharded along ``moe_dim``."""
        if self.mesh.num_devices == 1:
            return super().down_proj

        down_list: list[QuantAwareTensor] = []
        for e in self.experts:
            assert isinstance(e, QuantizedMLP)
            down_list.append(e.down_proj.weight)

        distributed = _stack_experts(down_list, shard_axis=-1, mesh=self.mesh)
        return list(distributed.local_shards)

    def _routed_experts_out(
        self, x: Tensor, router_idx: Tensor, router_weight: Tensor
    ) -> Tensor:
        """Runs the routed experts over ``x`` as every rank's partial sum.

        Args:
            x: ``(seq_len, hidden_dim)``, replicated over the mesh.
            router_idx: ``(seq_len, num_experts_per_token)``, the gate's picks.
            router_weight: ``(seq_len, num_experts_per_token)``, their weights.

        Returns:
            ``(seq_len, hidden_dim)``, each device's partial sum.
        """
        gate_up = quant_ops.stack_device_shards(
            self.gate_up_proj, axis=1, mesh=self.mesh
        )
        down = quant_ops.stack_device_shards(
            self.down_proj, axis=2, mesh=self.mesh
        )
        # Each device's experts cover its slice of ``moe_dim``, so its outputs
        # are partial sums; the combine is linear, so they stay partial.
        return F.call_on_mesh(
            self._routed_experts,
            self.mesh,
            out_specs=DeviceMapping(self.mesh, (Partial(),)),
        )(x, router_idx, router_weight, gate_up, down)

    def routed_partial_sums(self, x: Tensor) -> Tensor:
        """Runs the routed experts, without the shared experts.

        Args:
            x: ``(seq_len, hidden_dim)``, replicated.

        Returns:
            ``(seq_len, hidden_dim)``, each device's partial sum, in the
            combine dtype.
        """
        router_idx, router_weight = self.gate(x)
        return self._routed_experts_out(x, router_idx, router_weight)

    @property
    def needs_every_row(self) -> bool:
        """Whether every device must hold every row of the input.

        Always, because each device holds a slice of every expert.
        """
        return True

    def complete_rows(self, y: Tensor) -> Tensor:
        """Sums the devices' partial outputs.

        Args:
            y: What :meth:`forward` returned.

        Returns:
            The complete output rows, replicated on the mesh.
        """
        return y.to(DeviceMapping.replicated(y.mesh))

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass for the tensor-parallel MoE layer.

        Args:
            x: ``(seq_len, hidden_dim)``, replicated.

        Returns:
            ``(seq_len, hidden_dim)``, each device's partial sum.
        """
        routed_expert_out = self.routed_partial_sums(x)

        if self.shared_experts is not None:
            shared_out = self.shared_experts(x)
            if self.combine_accum_dtype is not None:
                shared_out = shared_out.cast(self.combine_accum_dtype)
            routed_expert_out += shared_out
        if self.combine_accum_dtype is not None:
            routed_expert_out = routed_expert_out.cast(x.dtype)
        return routed_expert_out


class ExpertParallelMoE(QuantizedMoE):
    """Quantize-aware MoE with expert parallelism.

    Each device owns ``num_experts / n_devices`` routed experts. Tokens are
    routed per device, dispatched to the device owning their assigned expert,
    computed locally, and combined back at the end.

    Places the experts round-robin across the mesh from
    :func:`~max.tensor.default_device` at construction; the
    gate and shared experts are replicated. ``ep_config`` configures the
    exchange.

    With ``shard_shared_expert``, under the all-reduce exchange and an
    unfused shared expert, the shared expert's feed-forward axis is split
    over a one-axis mesh instead, so each device adds a partial sum to its combine
    output and the caller's all-reduce completes both. The shared expert's
    MLP must then split its gate/up output by its own width, not by
    ``feed_forward_length``.
    """

    # Set on the class: a subclass may skip the ``__init__`` that turns it on.
    shard_shared_expert: bool = False

    def __init__(
        self,
        *args,
        ep_config: EPConfig,
        shard_shared_expert: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if (
            shard_shared_expert
            and self.shared_experts is not None
            and ep_config.use_allreduce
            and not ep_config.fused_shared_expert
            # The split is over the mesh's one axis; on a ``(dp, tp)`` mesh
            # a split over ``tp`` would add the shared expert once per
            # replica.
            and self.mesh.ndim == 1
        ):
            self.shard_shared_expert = True
            self.shared_experts = tensor_parallel_mlp(
                self.shared_experts, _split_axis(self.mesh)
            )
        if self.activation is not None:
            # The EP expert paths don't read it yet, so they would run SiLU.
            raise ValueError(
                "ExpertParallelMoE does not support a routed-expert activation"
                " other than SiLU yet"
            )
        if quant_ops.is_mxfp8_quantized(self.quant_config):
            # The EP dispatch quantizes tokens for FP8 and NVFP4 only, and
            # gives the MXFP8 grouped matmul no per-expert scale offsets.
            raise ValueError(
                "ExpertParallelMoE does not support MXFP8 weights yet"
            )
        self.ep_config = ep_config

    @property
    def _num_local_experts(self) -> int:
        return self.num_experts // self.mesh.num_devices

    @staticmethod
    def _check_mesh(mesh: DeviceMesh, num_experts: int) -> None:
        # The experts span every device of the mesh, in row-major order,
        # whatever its axes: on a ``(dp, tp)`` mesh of attention replicas,
        # each device dispatches its own tokens to all of them.
        if num_experts % mesh.num_devices != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by the "
                f"number of devices ({mesh.num_devices}) for expert parallelism"
            )

    def _init_experts(self) -> ModuleList[QuantizedMLP]:
        dtype, mesh = defaults()
        self._check_mesh(mesh, self.num_experts)
        num_local_experts = self.num_experts // mesh.num_devices
        experts: list[QuantizedMLP] = []
        for device in mesh.devices:
            with default_device(device), default_dtype(dtype):
                experts.extend(
                    _new_expert(
                        self.hidden_dim, self.moe_dim, self.quant_config
                    )
                    for _ in range(num_local_experts)
                )
        return ModuleList(experts)

    # ----- EP weight stacking ------------------------------------------------

    @property
    def _uses_fused_swiglu(self) -> bool:
        """Whether the NVFP4 EP gate/up path uses the fused SwiGLU kernel.

        A float32 gate/up accumulation rules the fused kernel out, and so
        does a SwiGLU clamp outside NVFP4 (the NVFP4 kernel takes the clamp
        as its activation's limit), so the sigma permutation this gates must
        come off with it.
        """
        return (
            self.quant_config is not None
            and self.quant_config.can_use_fused_swiglu
            and self.gate_up_accum_dtype is None
            and (not self.swiglu_limit or self.quant_config.is_nvfp4)
        )

    @property
    def gate_up_proj(self) -> list[QuantAwareTensor]:
        """Per-device stacked ``[gate, up]`` weight bundle for local experts."""
        stacked = self._stack_gate_up()
        if self._uses_fused_swiglu:
            permuted: list[QuantAwareTensor] = []
            for w in stacked:
                assert isinstance(w, NVFP4Tensor)
                permuted.append(quant_ops.sigma_permute_gate_up_nvfp4(w))
            return permuted
        return stacked

    def _stack_gate_up(self) -> list[QuantAwareTensor]:
        per_device: list[list[list[QuantAwareTensor]]] = [
            [] for _ in self.mesh.devices
        ]

        config = self.ep_config
        if config.fused_shared_expert and self.shared_experts is not None:
            gate_w = self.shared_experts.gate_proj.weight
            up_w = self.shared_experts.up_proj.weight
            for i in range(self.mesh.num_devices):
                per_device[i].append(
                    [gate_w.local_shards[i], up_w.local_shards[i]]
                )

        for n, expert in enumerate(self.experts):
            assert isinstance(expert, QuantizedMLP)
            idx = n // self._num_local_experts
            per_device[idx].append(
                [expert.gate_proj.weight, expert.up_proj.weight]
            )
        return self._stack_local_experts(per_device)

    @property
    def down_proj(self) -> list[QuantAwareTensor]:
        """Per-device stacked down-projection weight bundle for local experts."""
        per_device: list[list[list[QuantAwareTensor]]] = [
            [] for _ in self.mesh.devices
        ]
        if self.ep_config.fused_shared_expert:
            assert self.shared_experts is not None, (
                "Shared experts must present if fused shared expert is enabled"
            )
            for i in range(self.mesh.num_devices):
                per_device[i].append(
                    [self.shared_experts.down_proj.weight.local_shards[i]]
                )
        for n, expert in enumerate(self.experts):
            assert isinstance(expert, QuantizedMLP)
            idx = n // self._num_local_experts
            per_device[idx].append([expert.down_proj.weight])
        return self._stack_local_experts(per_device)

    def _stack_local_experts(
        self, per_device: list[list[list[QuantAwareTensor]]]
    ) -> list[QuantAwareTensor]:
        """Stacks each device's experts in the MegaFFN's order if it runs.

        Each expert's projections are joined along ``N``.
        """
        if self._blockwise_mega_ffn_amd_eligible():
            return [
                quant_ops.stack_blockwise_mega_ffn(experts, device)
                for experts, device in zip(
                    per_device, self.mesh.devices, strict=True
                )
            ]
        return [
            quant_ops.stack(
                [quant_ops.join_projections(p) for p in experts], axis=0
            )
            for experts in per_device
        ]

    # ----- local expert compute ----------------------------------------------

    def _nvfp4_global_input_scale(self) -> Tensor:
        """Scalar max static gate ``input_scale`` across all experts."""
        gates = [expert.gate_proj.weight for expert in self.experts]
        if all_compressed_tensors_nvfp4(gates):
            # Stacked before they are inverted: one division per stack.
            gate_scales = 1.0 / F.stack(
                [w.input_global_scale for w in gates], axis=0
            )
        else:
            assert all_nvfp4(gates)
            gate_scales = F.stack([w.input_scale for w in gates], axis=0)
        return F.max(gate_scales, axis=0)

    def _blockwise_mega_ffn_amd_eligible(self) -> bool:
        """Whether the gfx950 blockwise-FP8 experts can run as one MegaFFN op.

        The shapes it is validated on are GLM-5.3's, where it matches the
        tiled grouped-matmul chain bit for bit. It needs a single-node EP:
        ``estimated_total_m`` counts only this node's tokens, so it bounds no
        remote node's rows, and the kernel traps
        past its row bound. The SwiGLU runs in bf16 or, after a float32
        gate/up cast, in fp32, either one clamped. The op ships
        only with the closed-source kernels, so the weight stacking and the
        expert compute both fall back to the chain where it is not registered.
        """
        config = self.ep_config
        quant_config = self.quant_config
        accum = self.gate_up_accum_dtype
        return (
            accelerator_api() == "hip"
            and accelerator_architecture_name().startswith("gfx950")
            and config.n_nodes == 1
            and (self.hidden_dim, self.moe_dim)
            in _AMD_BLOCKWISE_MEGA_FFN_SHAPES
            and quant_config is not None
            and quant_config.format == QuantFormat.BLOCKSCALED_FP8
            and quant_config.weight_scale.block_size == (128, 128)
            and (accum is None or accum == DType.float32)
            and _blockwise_mega_ffn_amd_is_registered()
        )

    def expert_stacks(self) -> ExpertStacks:
        """Each device's expert stacks, ready for the grouped matmuls.

        Weight-only work, which init runs once when it is built outside
        control flow; built inside a cond's branch, it runs every step, and
        its host scalars' copies to the devices stop a graph capture.
        """
        devices = self.mesh.devices
        gate_up = [_with_kernel_scales(w) for w in self.gate_up_proj]
        down = [_with_kernel_scales(w) for w in self.down_proj]
        global_scale = usage_stats = dispatch_scale = nvfp4_scales = None
        if ep_requires_dispatch_scales(self.quant_config):
            scale = self._nvfp4_global_input_scale()
            global_scale = [scale.to(d) for d in devices]
            dispatch_scale = [
                F.broadcast_to(1.0 / s, [self._num_local_experts])
                for s in global_scale
            ]
            pairs = [
                (g, d)
                for g, d in zip(gate_up, down, strict=True)
                if isinstance(g, NVFP4Tensor) and isinstance(d, NVFP4Tensor)
            ]
            if len(pairs) == len(devices):
                nvfp4_scales = [
                    NVFP4ExpertScales.of(g, d, s)
                    for (g, d), s in zip(pairs, global_scale, strict=True)
                ]
        if self.quant_config is None:
            stats = grouped_matmul_bounds(self.ep_config)
            usage_stats = [stats.to(d) for d in devices]
        return ExpertStacks(
            gate_up,
            down,
            global_scale,
            usage_stats,
            dispatch_scale,
            nvfp4_scales,
        )

    def _local_compute(
        self,
        payload: EPDispatchPayload,
        global_scale: Tensor | None,
        estimated_total_m: Tensor,
        stacks: ExpertStacks | None = None,
    ) -> list[Tensor]:
        """Runs the per-device expert matmuls on dispatched tokens."""
        # The EP dispatch hands back one bundle per device, so each device's
        # expert matmuls run on its own entries.
        usage_stats = payload.usage_stats
        scales = None
        if stacks is None:
            gate_up, down = self.gate_up_proj, self.down_proj
            tokens = payload.per_device_tokens(nvfp4_global_scale=global_scale)
        else:
            gate_up, down, global_scales, stats, _, scales = stacks
            tokens = payload.per_device_tokens(
                nvfp4_global_scale=global_scales or global_scale
            )
            usage_stats = stats or usage_stats
        config = self.ep_config
        if self._blockwise_mega_ffn_amd_eligible():
            assert usage_stats is not None
            first = gate_up[0]
            assert isinstance(first, FP8BlockTensor)
            band = quant_ops.amd_blockwise_mega_band_m(
                int(first.weight.shape[0])
            )
            mega_max_rows = quant_ops.amd_blockwise_mega_max_rows(
                band, config.n_gpus_per_node, config.top_k
            )
            outputs: list[Tensor] = []
            with ensure_context():
                for i in range(len(tokens)):
                    t, gu, dn = tokens[i], gate_up[i], down[i]
                    assert isinstance(t, FP8BlockActivation)
                    assert isinstance(gu, FP8BlockTensor)
                    assert isinstance(dn, FP8BlockTensor)
                    outputs.append(
                        quant_ops.grouped_ffn_blockwise_fp8_amd_ep(
                            t,
                            gu,
                            dn,
                            payload.expert_start[i],
                            payload.expert_ids[i],
                            usage_stats[i],
                            estimated_total_m,
                            band,
                            mega_max_rows,
                            activation_fp32=self.gate_up_accum_dtype
                            == DType.float32,
                            swiglu_limit=self.swiglu_limit,
                        )
                    )
            return outputs
        # The decode concurrency cap bounds every expert's rows to
        # ``cap * n_ranks / top_k``; 0 leaves the MI355 kernel unbounded.
        decode_grid_m_cap = 0
        if config.max_batch_size > 0:
            n_ranks = config.n_gpus_per_node * config.n_nodes
            decode_grid_m_cap = -(
                -config.max_batch_size * n_ranks // config.top_k
            )
        with ensure_context():
            return [
                _local_expert_matmul(
                    tokens[i],
                    gate_up[i],
                    down[i],
                    payload.expert_start[i],
                    payload.expert_ids[i],
                    usage_stats[i] if usage_stats is not None else None,
                    quant_config=self.quant_config,
                    estimated_total_m=estimated_total_m,
                    accum_dtype=self.gate_up_accum_dtype,
                    decode_grid_m_cap=decode_grid_m_cap,
                    swiglu_limit=self.swiglu_limit,
                    scales=scales[i] if scales else None,
                )
                for i in range(len(tokens))
            ]

    def _local_expert_rows(
        self, down: Tensor, expert_start: Tensor, device: int
    ) -> Tensor:
        """Hook on each device's expert outputs before they are weighed.

        ``down`` holds the routed rows below ``expert_start[-1]``; the rows
        past it may hold anything.
        """
        return down

    def _dispatched_rows(self, x_shards: Sequence[Tensor]) -> Tensor:
        """Returns how many rows the devices dispatch together.

        Times ``top_k / n_gpus_per_node``, it is the estimate of one
        device's expert rows that the grouped matmuls pick their tiles by.
        It sums the devices' shards, so under allreduce, where every device
        holds every row, it counts each row once per device.
        """
        rows = F.shape_to_tensor(x_shards[0].shape)[0]
        for shard in x_shards[1:]:
            rows = rows + F.shape_to_tensor(shard.shape)[0]
        return rows

    def _local_expert_sum(
        self,
        down: Tensor,
        expert_start: Tensor,
        restore: Tensor,
        router_weight: Tensor,
        device: int,
        out_dtype: DType = DType.float32,
    ) -> Tensor:
        """Returns each token's sum of its routed rows by weight.

        Only the rows of ``down`` below ``expert_start[-1]`` are routed here;
        the finalize never reads the rows past it, which may hold NaN. The
        sum accumulates in float32 and rounds once to ``out_dtype``.
        """
        down = self._local_expert_rows(down, expert_start, device)
        return moe_finalize(
            down, restore, router_weight, out_dtype, expert_start[-1:]
        )

    def local_expert_partial_sums(
        self,
        x: Tensor,
        routing: Tensor,
        stacks: ExpertStacks | None = None,
        max_rows: int = 0,
        out_dtype: DType = DType.float32,
    ) -> Tensor:
        """Runs each device's own experts over every row of a replicated ``x``.

        No token exchange: given the replicated routing of all rows, every
        device multiplies only the slots of its own experts and returns their
        weighted sum, accumulated in float32 and rounded once to
        ``out_dtype``. ``routing`` holds each row's expert ids, as float32,
        then their weights (:func:`moe_single_group_router_packed`). The
        result is a :class:`~max.tensor.sharding.Partial` sum, which one
        all-reduce completes. A caller that bounds ``x``'s rows passes the
        bound as ``max_rows``, so the NVFP4 gate/up and down matmuls can fuse
        into one MegaFFN launch.
        """
        config = self.ep_config
        if config.fused_shared_expert:
            raise ValueError(
                "local_expert_partial_sums does not run a fused shared expert"
            )
        n_local = self._num_local_experts
        top_k = self.num_experts_per_token
        estimated_total_m = (
            F.shape_to_tensor(x.shape)[0] * top_k // self.mesh.num_devices
        ).cast(DType.uint32)
        gate_up, down, global_scales, _, dispatch_scale, expert_scales = (
            stacks or self.expert_stacks()
        )

        def local_sum(i: int) -> Tensor:
            x_d = x.local_shards[i]
            routing_d = routing.local_shards[i]
            global_scale = global_scales[i] if global_scales else None
            first = i * n_local
            # Other devices' slots sort last, into a trailing group that the
            # matmuls are not given.
            order, start, restore, expert_ids, stats, offset, weight = (
                moe_create_indices_packed(
                    routing_d,
                    top_k,
                    expert_offset=first,
                    local_experts=n_local,
                )
            )
            start, expert_ids = start[: n_local + 1], expert_ids[:n_local]
            scales_offset = (
                offset[:n_local] if global_scale is not None else None
            )
            # The largest group, a bound for the local ones, and the local
            # groups, kept on the device: a host value here is a per-step
            # copy, which a graph capture rejects.
            usage = F.concat(
                [
                    stats[:1],
                    F.constant([n_local], DType.uint32, device=x_d.device),
                ],
                axis=0,
            )
            tokens: QuantAwareTensor
            if global_scale is None:
                tokens = F.gather(
                    x_d, (order // top_k).cast(DType.int32), axis=0
                )
            else:
                assert scales_offset is not None and dispatch_scale is not None
                # Quantized as the exchange quantizes, with the one scale the
                # fused SwiGLU's gate/up epilogue expects. The quantize reads
                # each slot's token row through the order itself, so neither
                # the token rows nor the sorted copy of x materialize.
                data, scales = grouped_quantize_dynamic_block_scaled(
                    x_d,
                    row_offsets=start,
                    scales_offsets=scales_offset,
                    expert_ids=expert_ids,
                    sf_tensor=dispatch_scale[i],
                    indices=order,
                    indices_divisor=top_k,
                )
                tokens = NVFP4Activation(
                    data=data,
                    scales=scales,
                    input_scale=global_scale,
                    scales_offset=scales_offset,
                )
            out = _local_expert_matmul(
                tokens,
                gate_up[i],
                down[i],
                start,
                expert_ids,
                usage,
                quant_config=self.quant_config,
                scales_offset=scales_offset,
                estimated_total_m=estimated_total_m,
                accum_dtype=self.gate_up_accum_dtype,
                swiglu_limit=self.swiglu_limit,
                scales=expert_scales[i] if expert_scales else None,
                max_total_m=max_rows * top_k,
            )
            return self._local_expert_sum(
                out, start, restore, weight, i, out_dtype
            )

        with ensure_context():
            sums = [local_sum(i) for i in range(self.mesh.num_devices)]
        return Tensor.from_shard_values(
            [TensorValue(s) for s in sums],
            mapping=DeviceMapping(self.mesh, (Partial(),)),
        )

    @property
    def needs_every_row(self) -> bool:
        """Whether every device must hold every row.

        The all-reduce exchange has each device route every row to its own
        experts; the peer-to-peer exchange dispatches a device's own rows.
        """
        return self.ep_config.use_allreduce

    def complete_rows(self, y: Tensor) -> Tensor:
        """Sums the devices' partial outputs under the all-reduce exchange.

        Args:
            y: What :meth:`forward` returned for rows replicated on the mesh.

        Returns:
            The complete output rows, replicated on the mesh.
        """
        if self.ep_config.use_allreduce:
            return F.allreduce_sum(y)
        return y

    def forward(
        self,
        x: Tensor,
        layer_idx: Tensor | None = None,
        stacks: ExpertStacks | None = None,
        *,
        ep: EPBuffers | None = None,
    ) -> Tensor:
        """Expert-parallel forward: gate -> dispatch -> local compute -> combine.

        ``ep`` holds the exchange's buffers. It is optional only to keep the
        override compatible with the base ``forward(self, x)``, and the layer
        raises without it.
        ``layer_idx`` is the int32 ``[1]`` MoE layer index, one shard per
        device; it is required when the EP config counts expert load, and it
        is an operand rather than a constant because layers can share one
        subgraph body. ``stacks`` are the :meth:`expert_stacks` a caller built
        outside control flow, so a cond whose other branch also reads them
        stacks the experts once.

        The layer does not remap router ids by the EPLB placement in
        ``ep.eplb``: its router emits the ids that the exchange dispatches.
        """
        if ep is None:
            raise ValueError("ExpertParallelMoE.forward needs the ep buffers")
        exchange = _EPExchange(self, ep)
        config = self.ep_config

        # Per-device gate computation (replicated router scores).
        router_idx, router_weight = self.gate(x)
        router_idx = router_idx.cast(DType.int32)

        x_shards = list(x.local_shards)
        global_scale: Tensor | None = None
        input_scales: list[Tensor] | None = None
        if ep_requires_dispatch_scales(self.quant_config):
            # Prebuilt stacks already hold the scale on each device, so a
            # cond branch reuses it rather than reducing the host scalars
            # again on every step.
            if stacks is not None and stacks.global_scale is not None:
                device_scales = stacks.global_scale
            else:
                global_scale = self._nvfp4_global_input_scale()
                device_scales = [global_scale] * self.mesh.num_devices
            input_scales = [
                F.broadcast_to(scale, [self.num_experts])
                for scale in device_scales
            ]

        has_unfused_shared = (
            self.shared_experts is not None and not config.fused_shared_expert
        )
        # Split the peer-to-peer dispatch into launch + wait and run the shared
        # expert in between. It reads only ``x``, so it overlaps the EP
        # communication. Only the dispatch splits: the combine's launch and
        # wait have nothing to put between them, so it stays fused.
        overlap_shared_expert = (
            has_unfused_shared
            and not config.use_allreduce
            and not config.nvfp4_dyn_global_scales
        )

        # Dispatch tokens to the device owning each routed expert.
        shared_by_device: dict[int, Tensor] = {}
        if config.use_allreduce:
            payload = exchange.dispatch_local(
                x, router_idx, input_scales, layer_idx
            )
        elif overlap_shared_expert:
            exchange.dispatch_start(x, router_idx, input_scales)
            all_devices = range(self.mesh.num_devices)
            shared_by_device = dict(
                zip(
                    all_devices,
                    self._compute_shared_experts(x, all_devices),
                    strict=True,
                )
            )
            payload = exchange.dispatch_finish(x, layer_idx)
        else:
            payload = exchange.dispatch(x, router_idx, input_scales, layer_idx)

        # Under allreduce, combine outputs are per-device partial sums that get
        # summed later, so add a replicated shared expert on one device only.
        if has_unfused_shared and not overlap_shared_expert:
            devices = (
                [0]
                if config.use_allreduce and not self.shard_shared_expert
                else range(self.mesh.num_devices)
            )
            shared_by_device = dict(
                zip(
                    devices,
                    self._compute_shared_experts(x, devices),
                    strict=True,
                )
            )

        # Estimated total token-expert pairs across all devices.
        total_tokens = self._dispatched_rows(x_shards)
        estimated_total_m = (
            total_tokens * self.num_experts_per_token // config.n_gpus_per_node
        ).cast(DType.uint32)

        # Now each device runs its own experts on the tokens it was sent.
        down_bundle = self._local_compute(
            payload, global_scale, estimated_total_m, stacks
        )

        # Combine expert outputs back to their source devices.
        if config.use_allreduce:
            combine_results = exchange.combine_local(
                down_bundle, router_weight, router_idx
            )
        else:
            # Fused combine: one launch per device instead of the async/wait
            # pair's two. The split's only benefit is an interleaving window
            # for work issued before it, and the shared expert it exists for
            # was issued back before dispatch.
            combine_results = exchange.combine(down_bundle, x, router_weight)

        # The combine returns each device exactly the tokens it dispatched,
        # so the output placement matches the input's.
        outputs: list[Tensor] = []
        for i, out in enumerate(combine_results):
            if i in shared_by_device:
                out = out + shared_by_device[i]
            outputs.append(out.cast(x_shards[i].dtype))
        return Tensor.from_shard_values(
            [TensorValue(shard) for shard in outputs],
            mapping=x.mapping,
        )
