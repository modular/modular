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
"""Kimi K3's latent sparse MoE block.

It runs BF16, or AMD CDNA4 MXFP4 W4A8 under tensor parallelism; expert
parallelism runs BF16 only.
:func:`expert_parallel_latent_moe` rejects an MXFP4 layer: expert
parallelism's quantized dispatch needs its own transport kernels, a
separate piece of work.

The real production checkpoint ships its routed experts MXFP4-only, so
the W4A8 arm below is what actually runs the real model on this hardware
(AMD CDNA4 / MI355X). See ``lossy_mxfp4_activations_available`` for why
the alternatives (BF16 dequant, W4A4) aren't built here instead.

``tensor_parallel_latent_moe`` shards the per-expert FFN width and the
latent exit's input dim across the ``tp`` mesh axis. Unlike the other
sharded layers, this block returns a complete value:
``routed_expert_norm`` cannot read a partial sum, so ``forward()`` reduces
the expert output before the norm, then reduces the exit's and the shared
branch's partial sums together.

``expert_parallel_latent_moe`` gives each device whole experts instead,
exchanging tokens through :mod:`max.nn.ep`.
It dispatches the LATENT activations, not the hidden state, since that is
what the experts actually consume. The block needs no allreduce under
expert parallelism: the combine already returns final, correctly-ordered,
router-weighted output.

``max.nn.common_layers.moe.QuantizedMoE`` cannot be wrapped
whole for this: its
``forward(x)`` calls ``self.gate(x)`` on the SAME ``x`` it dispatches to
experts, so there is no seam to insert K3's entry projection (which must run
BEFORE the gate sees anything, at the full ``hidden_size``, while experts run
at the narrower ``routed_expert_hidden_size`` latent) without also starving
the gate of the width it needs. This block instead calls the same shared
primitives ``QuantizedMoE`` itself calls (``moe_create_indices``,
``grouped_matmul_ragged``, ``moe_finalize``) directly, reusing the
kernel-level infrastructure without reusing the monolithic orchestration
class.

Three non-obvious things this mirrors exactly from the official reference (``modeling_kimi_linear.py:776-832``):

* ``routed_expert_down_proj`` [latent, hidden] is the ENTRY (hidden -> latent)
  and ``routed_expert_up_proj`` [hidden, latent] is the EXIT (latent ->
  hidden) -- inverted from what the names suggest.
* ``routed_expert_norm`` sits BETWEEN the experts and the exit, normalizing
  the weighted-combined LATENT, not the expert input.
* The per-token routing-weight multiply happens IN THE LATENT, via
  :func:`moe_finalize` on the latent-width expert outputs, before the norm
  and before the exit projection -- not after.

``shared_experts`` runs on the original identity at the full hidden width,
never in the latent, and is added last.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.graph.dim import StaticDim
from max.nn import Linear, Module
from max.nn._graph_ops import (
    amd_mega_ffn_workspace_words,
    grouped_ffn_block_scaled_amd,
    moe_sort_gather_quantize_dynamic_block_scaled,
    quantize_dynamic_block_scaled,
    stack_a8w4_mega_ffn_b,
)
from max.nn.activation import GatedActivation
from max.nn.common_layers._sharding import shard_and_stack
from max.nn.common_layers.mesh_axis import EP, TP
from max.nn.ep import EPBuffers, combine, dispatch
from max.nn.ep_config import EPConfig
from max.nn.kernels import (
    grouped_dynamic_block_scaled_matmul_amd,
    grouped_matmul_ragged,
    moe_create_indices,
    moe_finalize,
)
from max.nn.norm import RMSNorm
from max.nn.quant_config import QuantConfig
from max.nn.sequential import ModuleList
from max.support.math import ceildiv
from max.tensor import Tensor, default_device
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    NamedMapping,
    Partial,
)

from .amd_w4a8_validation import validate_amd_packed_k, validate_amd_tp_w4a8
from .mlp import (
    KimiK3DenseMLP,
    kimi_situ_and_mul,
    kimi_situ_and_mul_quantize_mxfp8,
    tensor_parallel_dense_mlp,
)
from .moe_router import make_kimi_k3_moe_router
from .tensor_parallel import check_divisible

# Scale-factor block width for MXFP4/MXFP8: one E8M0 scale per this many
# elements along the contraction axis.
_SF_VECTOR_SIZE = 32

# Per-device K-granule the AMD block-scaled GEMM tiles at.
# ``validate_amd_packed_k`` checks against this.
_AMD_K_GRANULE = 128

# Fallback per-expert token cap; serving passes
# ``KimiK3Config.routed_expert_row_bound`` instead (see ``model_config.py``).
_DEFAULT_MAX_TOKENS_PER_EXPERT = 8192

_AMD_MEGA_FFN_OPS = (
    "moe.grouped.ffn.block.scaled.amd",
    "moe.grouped.ffn.a8w4.amd.stack_b",
)
"""The W4A8 MegaFFN's ops, registered only by the closed-source kernel
packages."""


def _amd_mega_ffn_is_registered() -> bool:
    """Reports whether the current graph's kernel library has the MegaFFN ops.

    A source-only build lacks them, so its experts run the grouped-matmul chain.
    """
    with ensure_context():
        library = Graph.current._kernel_library
        return all(op in library for op in _AMD_MEGA_FFN_OPS)


def _amd_moe_usage_stats(
    expert_ids: Tensor, latent: Tensor, max_tokens_per_expert: int
) -> TensorValue:
    """The host ``[max_tokens_per_expert, num_active_experts]`` pair.

    The AMD grouped GEMM reads it.
    ``moe_create_indices`` leaves
    its own usage stats on device, while the AMD kernel reads element 0 and 1
    of a HOST ``uint32`` pair, so the bound is computed host-side here. A
    bound too small for this step's real token count silently drops an
    expert's tail rows rather than erroring. An unbounded per-expert cap once
    left 98% of one kernel's launched workgroups as dead grid rows (47% of
    decode kernel time).

    ``rows`` is the minimum of the static per-expert budget and this step's
    real token count, since no expert can hold more rows than the batch has
    tokens (a token's ``top_k`` picks are distinct).
    """
    rows = ops.min(
        ops.shape_to_tensor(TensorValue(latent).shape)[0],
        ops.constant(
            max_tokens_per_expert, dtype=DType.int64, device=DeviceRef.CPU()
        ),
    )
    return ops.stack(
        [
            ops.cast(rows, DType.uint32),
            ops.constant(
                int(TensorValue(expert_ids).shape[0]),
                dtype=DType.uint32,
                device=DeviceRef.CPU(),
            ),
        ]
    )


amd_moe_usage_stats = F.functional(_amd_moe_usage_stats)


def _quantize_mxfp8(activations: Tensor) -> tuple[TensorValue, TensorValue]:
    """BF16 activations -> (E4M3 values, E8M0 scales), row-major.

    MXFP8 is purely block scaled (no per-tensor factor), so ``tensor_sf``
    stays the identity.
    """
    return quantize_dynamic_block_scaled(
        TensorValue(activations),
        tensor_sf=1.0,
        sf_vector_size=_SF_VECTOR_SIZE,
        scales_type=DType.float8_e8m0fnu,
        out_type=DType.float8_e4m3fn,
    )


quantize_mxfp8 = F.functional(_quantize_mxfp8)


def _moe_sort_gather_quantize_mxfp8(
    activations: Tensor,
    flat_idx: Tensor,
    topk: int,
    num_experts: int,
    cols: int,
    cast_cols: int = 0,
) -> tuple[TensorValue, ...]:
    """The fused expert sort + fan-out gather + MXFP8 quantize.

    Replaces the ``moe_create_indices`` + ``F.gather`` + ``quantize_mxfp8``
    triple on the W4A8 path with one graph node. The serving graph builds
    once over a dynamic token count, so the op picks its arm at execution
    by the real slot count: decode-sized launches run everything in one
    kernel, larger ones fall back to ``moe_create_indices`` plus the
    source-major scatter+quantize. ``expert_start_indices``,
    ``expert_ids`` and the usage stats stay byte-identical to
    ``moe_create_indices``'s; the order is a valid grouping whose
    intra-expert positions were never load-bearing.

    ``activations`` may be wider than ``cols``: the merged entry GEMM writes
    the latent as the leading columns of one fp32 result, so the op reads
    that window in place rather than a contiguous copy of it, and it rounds
    through bfloat16 itself. The ``cast_cols`` columns that follow ``cols``
    -- the shared expert's gate/up -- are rounded to bfloat16 in the same
    launch and returned as the eighth output, so the exit collective's
    activation needs no cast pass of its own.
    """
    return moe_sort_gather_quantize_dynamic_block_scaled(
        TensorValue(activations),
        TensorValue(flat_idx),
        sf_vector_size=_SF_VECTOR_SIZE,
        topk=topk,
        num_experts=num_experts,
        cols=cols,
        cast_cols=cast_cols,
    )


moe_sort_gather_quantize_mxfp8 = F.functional(_moe_sort_gather_quantize_mxfp8)


def _moe_exit_act_concat(
    latent: TensorValue,
    gate_up: TensorValue,
    *,
    beta: float,
    linear_beta: float | None,
) -> TensorValue:
    """The exit GEMM's ``[normed latent | shared SiTU-and-mul]``, one launch.

    Runs the shared expert's SiTU-and-mul straight into the concatenation's
    own destination beside the normed latent, so the elementwise and the
    concat that produced this activation as two launches are one kernel.

    Args:
        latent: ``[T, latent_cols]`` normed latent, this device's slice.
        gate_up: ``[T, 2 * half_cols]`` shared gate/up projection, gate
            half first.
        beta: ``config.activation_situ_beta``.
        linear_beta: ``config.activation_situ_linear_beta``, or ``None`` for
            no up-half saturation.

    Returns:
        ``[T, latent_cols + half_cols]`` in ``latent``'s dtype.
    """
    if latent.rank != 2 or gate_up.rank != 2:
        raise ValueError("the exit activation's inputs must be rank 2")
    if latent.dtype != gate_up.dtype:
        raise ValueError("the exit activation's inputs must share a dtype")
    latent_dim, gate_dim = latent.shape[1], gate_up.shape[1]
    if not isinstance(latent_dim, StaticDim) or not isinstance(
        gate_dim, StaticDim
    ):
        raise ValueError(
            "the exit activation needs static latent and gate/up widths"
        )
    # `Dim` is not an `int`: narrow each to one before the arithmetic.
    latent_cols = int(latent_dim)
    gate_cols = int(gate_dim)
    if gate_cols % 2 != 0:
        raise ValueError("the exit activation's gate/up width must be even")
    half_cols = gate_cols // 2
    # One thread per 8-element vector, packed: the kernel branches on which
    # side of `latent_cols` a vector sits, so the boundary and both halves
    # are whole vectors.
    vector_width = 8
    simd_width = (
        vector_width
        if latent_cols % vector_width == 0 and half_cols % vector_width == 0
        else 1
    )
    result = ops.custom(
        "moe.exit.act.concat",
        device=latent.device,
        values=[
            latent,
            gate_up,
            ops.constant(beta, DType.float32, device=DeviceRef.CPU()),
            ops.constant(
                linear_beta if linear_beta is not None else 0.0,
                DType.float32,
                device=DeviceRef.CPU(),
            ),
        ],
        out_types=[
            TensorType(
                dtype=latent.dtype,
                shape=[latent.shape[0], latent_cols + half_cols],
                device=latent.device,
            )
        ],
        parameters={"simd_width": simd_width},
    )
    return result[0].tensor


moe_exit_act_concat = F.functional(_moe_exit_act_concat)


stack_mega_ffn_b = F.functional(stack_a8w4_mega_ffn_b)


_SHARED_MEGAFFN_WORKSPACES: dict[tuple[str, int], BufferValue] = {}
"""MegaFFN workspaces a caller minted once for many inline call sites, by
(device, words); empty outside :func:`shared_megaffn_workspaces`."""


@contextlib.contextmanager
def shared_megaffn_workspaces(
    moe: KimiK3LatentMoE, devices: Sequence[DeviceRef]
) -> Iterator[None]:
    """Gives every MegaFFN call inside the block one workspace per device.

    The shared ``moe_block`` subgraph has one MegaFFN call site, so all
    layers share its workspace; a graph that calls the block inline (the
    fused decode MoE's fallback) would otherwise mint one per layer. Layers
    run one after another, which is all the counters need.
    """
    words = amd_mega_ffn_workspace_words(
        moe.num_experts,
        2304,
        moe.max_tokens_per_expert * moe.num_experts_per_token,
        grids=2,
    )
    for d in devices:
        _SHARED_MEGAFFN_WORKSPACES[str(d), words] = ops.buffer_create(
            BufferType(DType.uint32, shape=[words], device=d), init_value=0
        )
    try:
        yield
    finally:
        _SHARED_MEGAFFN_WORKSPACES.clear()


def _amd_w4a8_ffn(
    activations: Tensor,
    a_scales: Tensor,
    gate_up: Tensor,
    gate_up_scales: Tensor,
    down: Tensor,
    down_scales: Tensor,
    expert_start_indices: Tensor,
    expert_ids: Tensor,
    usage_stats: Tensor,
    *,
    beta: float,
    linear_beta: float | None,
    max_rows: int,
) -> TensorValue:
    """One shard's routed FFN as one MegaFFN launch, decode or prefill.

    The weights are in the MegaFFN's preshuffled layout; the output is bit
    for bit what the chain :meth:`KimiK3LatentMoE.forward` runs without it
    computes from the row-major ones. ``max_rows`` bounds a step's routed
    rows, which size the prefill kernel's counters. The counters persist
    across executions: one zeroed buffer per call site.
    """
    # Routed rows a step (tokens x top_k) up to which the MegaFFN runs its
    # decode kernel; more run its prefill kernel. 2304 is 144 tokens, a
    # DSpark-7 verify step at concurrency 16.
    band_rows = 2304
    hidden = TensorValue(activations)
    words = amd_mega_ffn_workspace_words(
        int(gate_up.shape[0]), band_rows, max_rows, grids=2
    )
    workspace = _SHARED_MEGAFFN_WORKSPACES.get((str(hidden.device), words))
    if workspace is None:
        workspace = ops.buffer_create(
            BufferType(DType.uint32, shape=[words], device=hidden.device),
            init_value=0,
        )
    return grouped_ffn_block_scaled_amd(
        hidden,
        TensorValue(gate_up),
        TensorValue(a_scales),
        TensorValue(gate_up_scales),
        TensorValue(down),
        TensorValue(down_scales),
        TensorValue(expert_start_indices),
        TensorValue(expert_ids),
        TensorValue(usage_stats),
        workspace,
        ops.shape_to_tensor(hidden.shape)[0],
        scales_max_padded_m=0,
        decode_grid_m_cap=0,
        decode_grid_m_rows=0,
        mega_band_m=band_rows,
        mega_max_rows=band_rows,
        # as `kimi_situ_and_mul_quantize_mxfp8` builds it
        activation=GatedActivation(
            "situ", alpha=beta, limit=abs(linear_beta or 0.0)
        ),
    )


amd_w4a8_ffn = F.functional(_amd_w4a8_ffn)


class KimiK3ExpertProjection(Module[[], None]):
    """One routed expert's ``[out, in]`` projection, as the checkpoint stores it.

    MXFP4 packs two values per byte along the input (K) axis and carries one
    E8M0 scale per 32 inputs.
    """

    def __init__(self, out_dim: int, in_dim: int, mxfp4: bool) -> None:
        super().__init__()
        if mxfp4:
            self.weight = Tensor.zeros(
                [out_dim, in_dim // 2], dtype=DType.uint8
            )
            self.weight_scale = Tensor.zeros(
                [out_dim, ceildiv(in_dim, _SF_VECTOR_SIZE)],
                dtype=DType.float8_e8m0fnu,
            )
        else:
            self.weight = Tensor.zeros([out_dim, in_dim])


class KimiK3Expert(Module[[], None]):
    """One routed expert, named as the checkpoint names it.

    ``w1`` is gate, ``w3`` is up and ``w2`` is down: the numbering does not
    follow the data flow.
    """

    def __init__(
        self, latent_size: int, moe_intermediate_size: int, mxfp4: bool
    ) -> None:
        super().__init__()
        self.w1 = KimiK3ExpertProjection(
            moe_intermediate_size, latent_size, mxfp4
        )
        self.w2 = KimiK3ExpertProjection(
            latent_size, moe_intermediate_size, mxfp4
        )
        self.w3 = KimiK3ExpertProjection(
            moe_intermediate_size, latent_size, mxfp4
        )


class KimiK3LatentMoE(Module[..., Tensor]):
    """One ``KimiSparseMoeBlock`` whose routed experts live in a latent.

    Single-device, tensor-parallel after :func:`tensor_parallel_latent_moe`,
    or expert-parallel after :func:`expert_parallel_latent_moe` shards it.
    Expert-parallel, built with an ``ep_config``, it runs
    :meth:`expert_parallel_forward` over the exchange's buffers.
    """

    def __init__(
        self,
        hidden_size: int,
        latent_size: int,
        moe_intermediate_size: int,
        shared_intermediate_size: int,
        num_experts: int,
        num_experts_per_token: int,
        beta: float,
        linear_beta: float | None,
        rms_norm_eps: float,
        routed_scaling_factor: float,
        num_expert_group: int,
        topk_group: int,
        moe_renormalize: bool,
        dtype: DType = DType.bfloat16,
        quant_config: QuantConfig | None = None,
        amd_w4a8: bool | None = None,
        max_tokens_per_expert: int = _DEFAULT_MAX_TOKENS_PER_EXPERT,
        amd_mega_ffn: bool = True,
        ep_config: EPConfig | None = None,
    ) -> None:
        """Builds the latent MoE block.

        Args:
            hidden_size: ``config.hidden_size`` -- the block's in/out width and
            the width the shared experts and the gate run at.
            latent_size: ``config.routed_expert_hidden_size``; the routed
            experts' width.
            moe_intermediate_size: ``config.moe_intermediate_size``; a routed
            expert's FFN width.
            shared_intermediate_size: ``config.moe_intermediate_size *
            config.num_shared_experts``.
            num_experts: ``config.num_experts``.
            num_experts_per_token: ``config.num_experts_per_token``.
            beta: ``config.activation_situ_beta``.
            linear_beta: ``config.activation_situ_linear_beta``.
            rms_norm_eps: ``config.rms_norm_eps`` for ``routed_expert_norm``.
            routed_scaling_factor: ``config.routed_scaling_factor``.
            num_expert_group: ``config.num_expert_group``.
            topk_group: ``config.topk_group``.
            moe_renormalize: ``config.moe_renormalize``.
            dtype: Dense (non-expert) weight and activation dtype; the packed
            routed experts only reach this width once dequantized.
            quant_config: When MXFP4, the routed experts are packed uint8 with
            E8M0 block scales; see the module docstring for the compute
            arm this selects.
            amd_w4a8: Whether to run the AMD CDNA4 W4A8 path. ``None`` selects
            it for MXFP4 routed experts via :func:`validate_amd_tp_w4a8`,
            which requires a CDNA 4 target; pass a value to build the graph
            for another target (e.g. a shape-only CPU test).
            max_tokens_per_expert: Rows the W4A8 grouped GEMM sizes its M grid
            for, per expert -- pass ``KimiK3Config.routed_expert_row_bound``.
            Too small silently drops an expert's tail.
            amd_mega_ffn: Run the AMD W4A8 routed FFN as one MegaFFN launch
                at decode and prefill, its weights preshuffled at model init,
                rather than as the grouped-matmul chain. Builds without the
                closed-source kernels keep the chain.
            ep_config: The routed experts' exchange setup, sized for the
                latent width, under expert parallelism.
        """
        super().__init__()
        self.ep_config = ep_config
        self.latent_size = latent_size
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.beta = beta
        self.linear_beta = linear_beta
        self.moe_intermediate_size = moe_intermediate_size
        self.dtype = dtype
        self.max_tokens_per_expert = max_tokens_per_expert
        self.mxfp4 = quant_config is not None and quant_config.is_mxfp4
        self.amd_tp_w4a8 = validate_amd_tp_w4a8(
            mxfp4=self.mxfp4,
            expert_parallel=False,
            dtype=dtype,
            requested=amd_w4a8,
        )
        self.amd_mega_ffn = (
            self.amd_tp_w4a8 and amd_mega_ffn and _amd_mega_ffn_is_registered()
        )

        self.gate = make_kimi_k3_moe_router(
            hidden_dim=hidden_size,
            num_experts=num_experts,
            num_experts_per_token=num_experts_per_token,
            routed_scaling_factor=routed_scaling_factor,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            moe_renormalize=moe_renormalize,
        )

        # ENTRY: hidden -> latent, despite the name (`Linear` stores
        # [out, in], so loading the exit weight here raises rather than
        # silently working).
        self.routed_expert_down_proj = Linear(
            in_dim=hidden_size, out_dim=latent_size, bias=False
        )
        # EXIT: latent -> hidden.
        self.routed_expert_up_proj = Linear(
            in_dim=latent_size, out_dim=hidden_size, bias=False
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=rms_norm_eps)

        # Kept per expert, as the checkpoint stores them, so loading is a
        # rename of the checkpoint's own buffers; the graph stacks them once,
        # at model init. They stay on the host, so each device receives only
        # the stack it runs (or its share of it), never a second copy.
        with default_device(CPU()):
            self.experts = ModuleList(
                [
                    KimiK3Expert(latent_size, moe_intermediate_size, self.mxfp4)
                    for _ in range(num_experts)
                ]
            )

        self.shared_experts = KimiK3DenseMLP(
            hidden_size=hidden_size,
            intermediate_size=shared_intermediate_size,
            beta=beta,
            linear_beta=linear_beta,
        )

    @property
    def experts_gate_up_proj(self) -> Tensor:
        """``[num_experts, 2 * moe_intermediate_size, K]`` gate-then-up weights."""
        return self._stacked("weight", gate_up=True)

    @property
    def experts_gate_up_proj_scale(self) -> Tensor:
        """The MXFP4 gate/up weights' E8M0 scales, in their row order."""
        return self._stacked("weight_scale", gate_up=True)

    @property
    def experts_down_proj(self) -> Tensor:
        """``[num_experts, latent_size, K]`` down weights."""
        return self._stacked("weight", gate_up=False)

    @property
    def experts_down_proj_scale(self) -> Tensor:
        """The MXFP4 down weights' E8M0 scales."""
        return self._stacked("weight_scale", gate_up=False)

    def _stacked(self, leaf: str, *, gate_up: bool) -> Tensor:
        return self._memoized(
            (leaf, gate_up),
            lambda: self._stack_experts(leaf, gate_up=gate_up),
        )

    def _memoized(
        self, key: tuple[str, bool], build: Callable[[], Tensor]
    ) -> Tensor:
        memo: dict[tuple[str, bool], Tensor] | None = getattr(
            self, "_stacked_memo", None
        )
        if memo is None:
            return build()
        if key not in memo:
            memo[key] = build()
        return memo[key]

    @contextlib.contextmanager
    def shared_expert_stacks(self) -> Iterator[None]:
        """Builds each stacked expert weight and the merged entry weight once.

        Inside the block each is built once however many readers it has (the
        fused decode MoE and its chain fallback).
        """
        object.__setattr__(self, "_stacked_memo", {})
        try:
            yield
        finally:
            object.__setattr__(self, "_stacked_memo", None)

    def _stack_experts(self, leaf: str, *, gate_up: bool) -> Tensor:
        """Stacks every expert's ``leaf`` and places it on the layer's mesh.

        Under tensor parallelism each device's gate/up holds, per expert, its
        slice of the gate rows followed by its slice of the up rows, and its
        down holds a slice of the FFN (K) axis, so both split along the FFN
        width. Under expert parallelism each device holds whole experts.

        The MegaFFN's weights land in its preshuffled layout, each device's
        stack written from the host's per-expert buffers with no temporary
        on either side; their scales stay row-major.
        """
        projections = ("w1", "w3") if gate_up else ("w2",)
        parts = [
            getattr(getattr(expert, w), leaf)
            for expert in self.experts
            for w in projections
        ]
        mesh = self.routed_expert_down_proj.weight.mesh
        expert_parallel = EP in mesh.axis_names and mesh.axis_size(EP) > 1
        if self.amd_mega_ffn and leaf == "weight":
            with ensure_context():
                shards = stack_mega_ffn_b(
                    parts,
                    self.num_experts,
                    list(mesh.devices),
                    0 if gate_up else 1,
                )
                if mesh.num_devices == 1:
                    return Tensor.from_shard_values(shards)
                return Tensor.from_shard_values(
                    shards,
                    NamedMapping(
                        mesh, (None, TP, None) if gate_up else (None, None, TP)
                    ),
                )
        if mesh.num_devices > 1 and not expert_parallel:
            # Each device's share -- its [gate_r; up_r] rows, or its slice of
            # the down's K axis -- comes straight out of the host's per-expert
            # buffers, with no host or device temporary.
            axis, spec = (
                (0, (None, TP, None)) if gate_up else (-1, (None, None, TP))
            )
            with ensure_context():
                shards = [
                    shard.reshape([self.num_experts, -1, int(shard.shape[-1])])
                    for shard in shard_and_stack(parts, mesh.devices, axis=axis)
                ]
                return Tensor.from_shard_values(
                    shards, NamedMapping(mesh, spec)
                )
        stacked = F.stack(parts).reshape(
            [self.num_experts, -1, int(parts[0].shape[-1])]
        )
        if mesh.num_devices == 1:
            return stacked.to(mesh.devices[0])
        return stacked.to(NamedMapping(mesh, (EP, None, None)))

    def forward(
        self,
        hidden_states: Tensor,
        ep: EPBuffers | None = None,
    ) -> Tensor:
        """Runs the block over ``hidden_states``.

        Args:
            hidden_states: ``[T, hidden_size]``.
            ep: The exchange's buffers, under expert parallelism.

        Returns:
            ``[T, hidden_size]``, replicated.
        """
        if ep is not None:
            return self.expert_parallel_forward(hidden_states, ep)

        mesh = self.routed_expert_down_proj.weight.mesh
        sharded = TP in mesh.axis_names and mesh.axis_size(TP) > 1
        # The merged entry's shared gate/up window, when this rank computed
        # one: TP=1 runs the shared expert on its own, so there is nothing to
        # narrow.
        shared_gate_up: Tensor | None = None
        if sharded:
            # `latent` comes back in the merged GEMM's own dtype, which is
            # fp32 when the router rode it (its logits keep their fp32
            # accumulation). The W4A8 quantize below rounds it through
            # bfloat16 itself, so only the ragged path pays that cast.
            entry, shared_gate_up, latent, logits = self._merged_entry(
                hidden_states
            )
            topk_idx, topk_weight = (
                self.gate(hidden_states)
                if logits is None
                else self.gate.route(logits)
            )
        else:
            topk_idx, topk_weight = self.gate(hidden_states)
            latent = self.routed_expert_down_proj(hidden_states)
            # At TP=1 nothing merges: the entry projection is its own GEMM
            # and the latent is all of its result.
            entry = latent

        flat_idx = F.cast(F.reshape(topk_idx, [-1]), DType.int32)

        if self.amd_tp_w4a8:
            mesh = latent.mesh

            # Custom ops have no sharding rule, so every output's placement
            # is restated immediately after the call -- same convention as
            # `kda_attention.py`'s `kda_decode`/`kimi_short_conv_qkv` calls.
            def replicated(t: Tensor) -> Tensor:
                return t.rebind_mapping(NamedMapping(mesh, (None,) * t.rank))

            def ffn_sharded(t: Tensor) -> Tensor:
                return t.rebind_mapping(NamedMapping(mesh, (None, TP)))

            # The GEMM reads its usage bound on the HOST; `moe_create_indices`
            # leaves its own on device. See `_amd_moe_usage_stats`. Lives on
            # the CPU, off the GPU mesh entirely -- not rebound, like the
            # dense path's own `expert_start_indices`/`expert_ids`.
            (
                token_expert_order,
                expert_start_indices,
                restore_token_order,
                expert_ids,
                expert_usage_stats,
                quantized,
                act_scales,
                shared_gate_up,
            ) = moe_sort_gather_quantize_mxfp8(
                entry,
                flat_idx,
                self.num_experts_per_token,
                self.num_experts,
                cols=int(latent.shape[1]),
                # The window is this device's column shard of the shared
                # gate/up, so its kernel-visible width is the sharded one
                # (the tensor's own shape reports the unreduced width).
                cast_cols=(
                    0
                    if not isinstance(shared_gate_up, Tensor)
                    else int(shared_gate_up.shape[1]) // mesh.axis_size(TP)
                ),
            )
            usage_stats = amd_moe_usage_stats(
                expert_ids, latent, self.max_tokens_per_expert
            )
            (
                token_expert_order,
                expert_start_indices,
                restore_token_order,
                expert_ids,
                expert_usage_stats,
                quantized,
                act_scales,
                shared_gate_up,
            ) = (
                replicated(token_expert_order),
                replicated(expert_start_indices),
                replicated(restore_token_order),
                replicated(expert_ids),
                replicated(expert_usage_stats),
                replicated(quantized),
                replicated(act_scales),
                # The exit collective takes it where the producer had it:
                # this device's column shard of the shared gate/up. An empty
                # window (TP=1, no merged entry) is never read.
                (
                    shared_gate_up.rebind_mapping(
                        NamedMapping(mesh, (None, TP))
                    )
                    if shared_gate_up.shape[1] != 0
                    else replicated(shared_gate_up)
                ),
            )
            if self.amd_mega_ffn:
                expert_out = amd_w4a8_ffn(
                    quantized,
                    act_scales,
                    self.experts_gate_up_proj,
                    self.experts_gate_up_proj_scale,
                    self.experts_down_proj,
                    self.experts_down_proj_scale,
                    expert_start_indices,
                    expert_ids,
                    usage_stats,
                    beta=self.beta,
                    linear_beta=self.linear_beta,
                    max_rows=self.max_tokens_per_expert
                    * self.num_experts_per_token,
                )
            else:
                gate_up = ffn_sharded(
                    grouped_dynamic_block_scaled_matmul_amd(
                        quantized,
                        self.experts_gate_up_proj,
                        act_scales,
                        self.experts_gate_up_proj_scale,
                        expert_start_indices,
                        expert_ids,
                        usage_stats,
                        out_type=self.dtype,
                    )
                )
                # SiTU hands back BF16, so the down projection re-quantizes
                # rather than chaining a quantized intermediate; the
                # activation and that requant run as one kernel. The
                # FFN-width axis is still TP-sharded here (SiTU is
                # elementwise), so the quantized activations and their scales
                # carry the same split.
                quantized, act_scales = kimi_situ_and_mul_quantize_mxfp8(
                    gate_up, self.beta, self.linear_beta
                )
                quantized, act_scales = (
                    ffn_sharded(quantized),
                    ffn_sharded(act_scales),
                )
                expert_out = grouped_dynamic_block_scaled_matmul_amd(
                    quantized,
                    self.experts_down_proj,
                    act_scales,
                    self.experts_down_proj_scale,
                    expert_start_indices,
                    expert_ids,
                    usage_stats,
                    out_type=self.dtype,
                )
            # `experts_down_proj` is split on its K (FFN) axis, so this is a
            # PARTIAL sum over the latent axis, same as the dense row-parallel
            # case -- `moe_finalize` below needs that stated explicitly.
            expert_out = expert_out.rebind_mapping(
                DeviceMapping(mesh, (Partial(),))
            )
        else:
            # The ragged grouped GEMM reads bfloat16 expert inputs, so the
            # fp32 latent the merged entry GEMM hands back needs the cast the
            # W4A8 quantize does itself.
            if latent.dtype != self.routed_expert_down_proj.weight.dtype:
                latent = latent.cast(self.routed_expert_down_proj.weight.dtype)
            (
                token_expert_order,
                expert_start_indices,
                restore_token_order,
                expert_ids,
                expert_usage_stats,
            ) = moe_create_indices(flat_idx, self.num_experts)
            permuted = F.gather(
                latent,
                F.cast(
                    token_expert_order // self.num_experts_per_token,
                    DType.int32,
                ),
                axis=0,
            )
            gate_up = grouped_matmul_ragged(
                permuted,
                self.experts_gate_up_proj,
                expert_start_indices,
                expert_ids,
                expert_usage_stats,
            )
            activated = kimi_situ_and_mul(
                gate_up,
                self.beta,
                self.linear_beta,
                self.moe_intermediate_size,
            )
            expert_out = grouped_matmul_ragged(
                activated,
                self.experts_down_proj,
                expert_start_indices,
                expert_ids,
                expert_usage_stats,
            )

        # The weight multiply and the unpermute both happen here, IN THE
        # LATENT, before the norm and before the exit projection. The model
        # dtype, not `latent.dtype`: the merged entry GEMM writes float32
        # whenever the router rides it, and `combined` must stay bfloat16 so
        # the exit matches every other path byte for byte -- the fused
        # `allreduce_rms_norm` runs on float32 partials too, so this is about
        # parity, not about which kernels can run.
        combined = moe_finalize(
            expert_out,
            restore_token_order,
            topk_weight,
            self.routed_expert_down_proj.weight.dtype,
        )
        if sharded and self.amd_tp_w4a8:
            # AMD W4A8 reduces, norms, slices and activates the exit in one
            # collective launch: each device writes its own bf16 column shard
            # of the normed latent beside its SiTU-and-mul'd shared half --
            # the exit GEMM's activation. The norm's attributes are
            # `routed_expert_norm`'s defaults (weight_offset 0.0,
            # multiply_before_cast False), the only form the kernel
            # implements.
            assert isinstance(shared_gate_up, Tensor)
            act = F.allreduce_rms_norm_exit_concat(
                combined,
                shared_gate_up,
                self.routed_expert_norm.weight,
                epsilon=self.routed_expert_norm.eps,
                beta=self.beta,
                linear_beta=(
                    self.linear_beta if self.linear_beta is not None else 0.0
                ),
                mesh_axis=TP,
            ).rebind_mapping(NamedMapping(combined.mesh, (None, TP)))
            return F.allreduce_sum(act @ self._exit_weight().T, mesh_axis=TP)
        if sharded:
            # The norm rides the allreduce in one collective launch:
            # `F.allreduce_rms_norm` fuses it into the collective's epilogue.
            # The attributes mirror `routed_expert_norm` exactly:
            # `RMSNorm.forward` is `ops.rms_norm` with its defaults
            # (weight_offset 0.0, multiply_before_cast False).
            normed = F.allreduce_rms_norm(
                combined,
                self.routed_expert_norm.weight,
                self.routed_expert_norm.eps,
                weight_offset=0.0,
                multiply_before_cast=False,
                mesh_axis=TP,
            )
        else:
            normed = self.routed_expert_norm(combined)
        # The shared branch reads the ORIGINAL full-width input, not the
        # latent.
        if not sharded:
            return self.routed_expert_up_proj(normed) + self.shared_experts(
                hidden_states
            )

        assert isinstance(shared_gate_up, Tensor)
        weight = self._exit_weight()
        dtype = weight.dtype
        latent_slice = normed.to(NamedMapping(mesh, (None, TP))).cast(dtype)
        act = F.concat(
            [
                latent_slice,
                self.shared_experts.situ_and_mul(shared_gate_up).cast(dtype),
            ],
            axis=-1,
        )
        return F.allreduce_sum(act @ weight.T, mesh_axis=TP)

    def _exit_weight(self) -> Tensor:
        """The TP exit's ``[hidden, latent / N + half]`` merged weight shard.

        The exit is row-parallel, and the shared expert's down projection
        sums over the same rows: both write a ``[T, hidden]`` partial sum
        that a single allreduce then reduces. So they run as ONE GEMM whose
        K is the local latent slice followed by the local shared activation,
        and whose weight is the two input-axis slices side by side.
        """
        return F.concat(
            [
                self.routed_expert_up_proj.weight,
                self.shared_experts.down_proj.weight,
            ],
            axis=-1,
        )

    def merged_entry_weight(self) -> tuple[Tensor, list[int], bool]:
        """Returns the weight of :meth:`_merged_entry`'s single GEMM.

        Also returns its output widths and whether the router joined it.
        """
        entry = self.routed_expert_down_proj.weight
        router = self.gate.gate_score.weight
        mesh = entry.mesh
        dtype = entry.dtype
        tp_size = mesh.axis_size(TP)
        weights = [
            entry,
            self.shared_experts.gate_proj.weight,
            self.shared_experts.up_proj.weight,
        ]
        widths = [
            tp_size * self.latent_size,
            2 * self.shared_experts.intermediate_size,
        ]
        router_joins = router.dtype == dtype
        if router_joins:
            weights.append(router)
            widths.append(tp_size * self.num_experts)
        weight = self._memoized(
            ("merged_entry", True),
            lambda: F.call_on_mesh(
                lambda *parts: ops.concat(parts, axis=0),
                mesh,
                out_specs=NamedMapping(mesh, (TP, None)),
            )(*weights),
        )
        return weight, widths, router_joins

    def _merged_entry(
        self, hidden_states: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Runs the routed entry, the shared gate/up and the router as ONE GEMM.

        All three read the same ``hidden_states``, and at decode row counts
        each GEMM alone is too narrow to fill the GPU. Every device's merged
        weight is the whole replicated entry's rows, then its own gate/up
        rows, then the whole replicated router's, so the merged weight is
        TP-sharded with the two replicated parts repeated in every shard, and
        the split below acts per device too. The concat reads parameters
        only, so it runs once at model initialization.

        The latent leads the merged result, so a consumer that quantizes it
        reads the leading columns of the one GEMM output in place instead of
        a contiguous copy of them.

        The router joins only when its weight has the others' dtype, as a
        checkpoint loads it. The GEMM then writes fp32, so the router logits
        keep their fp32 accumulation, and the gate/up rounds to the weight
        dtype once, as its own GEMM would. The latent comes back in the
        GEMM's dtype, un-rounded: a caller that needs bfloat16 rounds it
        (the W4A8 quantize does that itself, inside its gather kernel).

        Returns:
            The one GEMM's output, the shared expert's gate/up output,
            sharded as its own GEMM returns it, the
            replicated latent in the GEMM's output dtype (the leading
            slice of that output), and the replicated fp32 router logits,
            or ``None`` when the router did not join. The shared gate/up
            slice keeps the GEMM's dtype; the W4A8 routing-glue op narrows
            it.
        """
        weight, widths, router_joins = self.merged_entry_weight()
        dtype = self.routed_expert_down_proj.weight.dtype
        mesh = weight.mesh
        out = F.matmul(
            hidden_states.cast(dtype),
            weight.T,
            out_dtype=DType.float32 if router_joins else dtype,
        )
        latent, shared_gate_up, *logits = out.split(widths, axis=-1)
        replicated = NamedMapping(mesh, (None, None))
        # The AMD W4A8 path's routing-glue op rounds the window while it walks
        # the same rows, so only the other exits pay a cast here.
        return (
            out,
            shared_gate_up if self.amd_tp_w4a8 else shared_gate_up.cast(dtype),
            latent.rebind_mapping(replicated),
            logits[0].rebind_mapping(replicated) if logits else None,
        )

    def expert_parallel_forward(
        self, hidden_states: Tensor, ep: EPBuffers
    ) -> Tensor:
        """The expert-parallel forward; see :func:`expert_parallel_latent_moe`.

        Args:
            hidden_states: ``[T, hidden_size]``, replicated across the mesh.
            ep: The exchange's buffers.

        Returns:
            ``[T, hidden_size]``, replicated, placed as ``hidden_states``
            was.
        """
        assert self.ep_config is not None
        topk_idx, topk_weight = self.gate(hidden_states)
        latent = self.routed_expert_down_proj(hidden_states)

        received, route = dispatch(
            self.ep_config, ep, latent, F.cast(topk_idx, DType.int32)
        )
        bounds = received.bounds
        assert isinstance(bounds, Tensor), "a BF16 dispatch has bounds"
        gate_up = grouped_matmul_ragged(
            received.tokens,
            self.experts_gate_up_proj,
            received.expert_start,
            received.expert_ids,
            bounds,
        )
        activated = kimi_situ_and_mul(
            gate_up, self.beta, self.linear_beta, self.moe_intermediate_size
        )
        expert_out = grouped_matmul_ragged(
            activated,
            self.experts_down_proj,
            received.expert_start,
            received.expert_ids,
            bounds,
        )

        # The combine already restores token order and applies
        # `topk_weight`, so unlike `forward`, there is no `moe_finalize`
        # here -- the result is the complete, weighted-combined latent.
        combined = combine(
            self.ep_config, ep, expert_out, route, latent, topk_weight
        )
        normed = self.routed_expert_norm(combined)
        routed = self.routed_expert_up_proj(normed)
        return routed + self.shared_experts(hidden_states)


def tensor_parallel_latent_moe(
    layer: KimiK3LatentMoE, mesh: DeviceMesh
) -> KimiK3LatentMoE:
    """Shards a latent MoE block along the ``tp`` mesh axis.

    The FFN widths shard, and so does the latent exit, on its input (latent)
    dim. The router, the latent entry and the norm stay replicated: sharding
    the entry would need an allgather before the experts. ``forward()``
    reduces internally, so the block returns a complete value.
    """
    tp_size = mesh.axis_size(TP)
    if tp_size == 1:
        return layer
    check_divisible("MoE expert width", layer.moe_intermediate_size, tp_size)
    check_divisible(
        "Shared expert width",
        layer.shared_experts.intermediate_size,
        tp_size,
    )
    check_divisible("MoE latent width", layer.latent_size, tp_size)
    if layer.mxfp4:
        # The down weight is packed two values per byte along the expert FFN
        # axis and carries one E8M0 scale per 32 of those values, so a shard
        # boundary that is not a multiple of 32 would split a scale block and
        # silently rescale the wrong elements.
        validate_amd_packed_k(
            latent_size=layer.latent_size,
            per_device_ffn=layer.moe_intermediate_size // tp_size,
        )
    # `forward()` runs the exit and the shared expert's down projection as
    # one GEMM over the two weights' input-axis slices, so the merged K has
    # to be exactly the two TP-sharded widths the layer was built for.
    assert (
        layer.routed_expert_up_proj.weight.shape[1] == layer.latent_size
        and layer.shared_experts.down_proj.weight.shape[1]
        == layer.shared_experts.intermediate_size
    ), "the merged exit GEMM's K must be the latent plus the shared FFN"
    # `forward()` likewise runs the shared gate/up, the routed entry and the
    # router as one unquantized GEMM, whose output it splits at the three
    # layer widths.
    merged = (
        (
            layer.shared_experts.gate_proj,
            layer.shared_experts.intermediate_size,
        ),
        (layer.shared_experts.up_proj, layer.shared_experts.intermediate_size),
        (layer.routed_expert_down_proj, layer.latent_size),
        (layer.gate.gate_score, layer.num_experts),
    )
    if any(linear.quant_config is not None for linear, _ in merged):
        raise ValueError(
            "Kimi K3 MoE: the merged entry GEMM needs unquantized shared"
            " gate/up, routed entry and router weights"
        )
    assert all(
        int(linear.weight.shape[0]) == rows for linear, rows in merged
    ), "the merged entry GEMM's N must be the shared gate/up, latent and router"
    assert (
        layer.shared_experts.gate_proj.weight.dtype
        == layer.shared_experts.up_proj.weight.dtype
        == layer.routed_expert_down_proj.weight.dtype
    ), "the merged entry GEMM needs one dtype for the gate/up and the entry"
    layer.routed_expert_up_proj.weight = layer.routed_expert_up_proj.weight.to(
        NamedMapping(mesh, (None, TP))
    )
    # The routed experts stay per-expert on the host; `_stacked` gives each
    # device its share.
    tensor_parallel_dense_mlp(layer.shared_experts, mesh)
    return layer


def expert_parallel_latent_moe(
    layer: KimiK3LatentMoE, mesh: DeviceMesh
) -> KimiK3LatentMoE:
    """Gives each device whole experts, across ``mesh``'s ``ep`` axis.

    Only the experts shard, on the expert axis. Everything else -- entry,
    exit, norm, shared experts -- stays replicated, since the exchange is
    this block's only communication under expert parallelism. Named by
    axis, not position, since ``mesh`` may also carry a ``tp`` axis of
    size 1.
    """
    ep_size = mesh.axis_size(EP)
    if ep_size == 1:
        return layer
    if layer.mxfp4:
        raise NotImplementedError(
            "Kimi K3 MoE: expert parallelism does not support MXFP4 routed"
            " experts yet"
        )
    if layer.num_experts % ep_size != 0:
        raise ValueError(
            f"Kimi K3 MoE: {layer.num_experts} experts must divide by the"
            f" expert-parallel degree {ep_size}"
        )
    return layer


def expert_parallel_config(
    layer: KimiK3LatentMoE,
    mesh: DeviceMesh,
    *,
    max_tokens_per_rank: int,
) -> EPConfig:
    """The ``EPConfig`` this block's exchange needs.

    ``hidden_size`` is the LATENT width, not the model's -- see the module
    docstring for why.
    """
    return EPConfig(
        dispatch_dtype=DType.bfloat16,
        combine_dtype=DType.bfloat16,
        hidden_size=layer.latent_size,
        top_k=layer.num_experts_per_token,
        n_experts=layer.num_experts,
        max_tokens_per_rank=max_tokens_per_rank,
        n_gpus_per_node=mesh.axis_size(EP),
        n_nodes=1,
    )
