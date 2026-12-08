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
"""The decode MoE layer as one persistent-kernel op per rank (fused MoE).

On 8-way tensor parallelism, a decode verify step of 1-4 DSpark-7 requests
(6-32 rows) runs everything from the attention o_proj partial to
the MoE output -- the attention all-reduce, the attn-res mix and norm, the
merged entry GEMM, the router, the expert gather and quantize, the MegaFFN,
the combine, the latent all-reduce and norm, the exit GEMM and the final
all-reduce -- as the ``kimi_k3.fused_decode_moe`` op (closed source), whose
copies on the 8 devices exchange data through each device's persistent heap. Every
other step runs the production chain, chosen by a graph-level cond on the
row count.

The op reads two weights in its own layout, derived from the layer's
weights once at load: each rank's entry rows (its latent and router rows
and its shared gate/up rows) and its output rows of the merged exit, both
in the GEMV fragment order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from max import functional as F
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._weight_utils import _ExternalWeight
from max.tensor import Tensor
from max.tensor.realization_context import (
    GraphRealizationContext,
    current_realization_context,
)
from max.tensor.sharding import DeviceMapping, DeviceMesh, NamedMapping, Sharded

from .moe_latent import TP, KimiK3LatentMoE

FUSED_MOE_ROWS = (6, 8, 12, 16, 18, 24, 32)
"""Row counts the op serves: DSpark verify steps of 1-4 requests at 5 and
at 7 drafts."""
FUSED_MOE_STACK = 8
"""The most attn-res stack candidates the op reads."""
# One device's heap: the exchange regions the kernels share
# (`fused_moe_heap_bytes`, 257548544 B) plus the per-row-count work regions the
# MegaFFN reads and writes (`work_layout`), as `fused_moe_layer_heap_bytes()`
# computes them. Must track that definition: an undersized heap raises in
# the op.
FUSED_MOE_HEAP_BYTES = 292377600
"""One device's heap; the op checks it against what its layout needs."""

_TP = 8
_GEMV_ROWS = 16


def fused_moe_heaps(devices: Sequence[DeviceRef]) -> list[BufferValue]:
    """One zeroed persistent heap per device, shared by every MoE layer."""
    if FUSED_MOE_HEAP_BYTES % 128 != 0:
        raise ValueError(
            f"the fused MoE heap is {FUSED_MOE_HEAP_BYTES} bytes, not a whole"
            " number of 128-byte lines: the heap layout's regions are 128-byte"
            " aligned"
        )
    return [
        ops.buffer_create(
            # uint32: the buffer's one-time fill lowers per element.
            BufferType(DType.uint32, [FUSED_MOE_HEAP_BYTES // 4], device=d),
            init_value=0,
        )
        for d in devices
    ]


class FusedMoEHeaps(NamedTuple):
    """Every device's heap and its copy of all heap base addresses."""

    heaps: Tensor
    """``[8 * FUSED_MOE_HEAP_BYTES / 4]`` u32 buffers, ``Sharded(0)``."""
    table: Tensor
    """``[16]`` u32 replicated: device ``d``'s base as words ``2d, 2d + 1``."""


def fused_moe_heap_table(
    heaps: list[BufferValue], mesh: DeviceMesh
) -> FusedMoEHeaps:
    """The heaps as one tensor, and the base-address table every op reads.

    Each op touches only its own device's operands; the peers' heaps are
    reached through the table, gathered once per step by one collective.
    """
    addrs = [
        ops.inplace_custom(
            "kimi_k3.moe_heap_addr",
            device=h.device,
            values=[h],
            out_types=[TensorType(DType.uint32, [2], h.device)],
        )[0].tensor
        for h in heaps
    ]
    sharded = DeviceMapping(mesh, (Sharded(0),))
    table = F.allgather(Tensor.from_shard_values(addrs, sharded), 0)
    return FusedMoEHeaps(Tensor.from_shard_values(heaps, sharded), table)


def _frag_pack(w: TensorValue) -> TensorValue:
    """Reorders a ``[R, K]`` GEMV weight into the fused MoE fragment order.

    The fused MoE GEMVs read, per 16-row tile and 32-wide k-step, the four
    8-wide k-chunks' 16 rows back to back.
    """
    rows, k = int(w.shape[0]), int(w.shape[1])
    tiled = ops.reshape(w, [rows // _GEMV_ROWS, _GEMV_ROWS, k // 32, 4, 8])
    return ops.reshape(ops.permute(tiled, [0, 2, 3, 1, 4]), [rows, k])


def fused_moe_entry_weight(moe: KimiK3LatentMoE) -> Tensor:
    """Packs each rank's entry rows.

    The result is ``[latent / 8 + experts / 8 + 2 * shared / 8, hidden]``:
    the rank's latent rows, its router rows, then its shared gate and up rows.
    """
    entry = moe.routed_expert_down_proj.weight
    router = moe.gate.gate_score.weight
    if router.dtype != entry.dtype:
        raise ValueError(
            "the fused MoE needs the router weight in the entry's dtype, got"
            f" {router.dtype} vs {entry.dtype}"
        )
    mesh = entry.mesh
    lat_r = moe.latent_size // _TP
    exp_r = moe.num_experts // _TP

    def per_rank(
        entries: list[Tensor],
        gates: list[Tensor],
        ups: list[Tensor],
        routers: list[Tensor],
    ) -> list[TensorValue]:
        out = []
        for r, (e, g, u, ro) in enumerate(
            zip(entries, gates, ups, routers, strict=True)
        ):
            ev, rv = TensorValue(e), TensorValue(ro)
            rows = ops.concat(
                [
                    ev[r * lat_r : (r + 1) * lat_r, :],
                    rv[r * exp_r : (r + 1) * exp_r, :],
                    TensorValue(g),
                    TensorValue(u),
                ],
                axis=0,
            )
            out.append(_frag_pack(rows))
        return out

    return F.call_on_mesh(
        per_rank, mesh, (TP,), out_specs=NamedMapping(mesh, (TP, None))
    )(
        entry,
        moe.shared_experts.gate_proj.weight,
        moe.shared_experts.up_proj.weight,
        router,
    )


def _host_view(w: Tensor, mapping: NamedMapping) -> Tensor:
    """``w`` placed by ``mapping`` straight from its checkpoint layout.

    A loaded weight declares its external constant in the checkpoint's
    layout (whole, on the host) and transfers it to its own placement, which
    the compiler hoists to load time. This declares the same constant and
    transfers it to ``mapping`` instead, so a second sharding of a weight
    slices the host copy rather than moving data between GPUs every step.
    """
    if isinstance(w, _ExternalWeight) and w.source is not None:
        assert w.name is not None
        # The graph's prefix only exists while a graph is traced; outside
        # one the constant is declared under its own name.
        ctx = current_realization_context(None)
        prefix = ctx.prefix if isinstance(ctx, GraphRealizationContext) else ""
        return Tensor._as_constant_external(
            w.source,
            w.name.removeprefix(prefix),
            align=1,
            is_placeholder=bool(prefix),
        ).to(mapping)
    return w.to(mapping)


def fused_moe_exit_weight(moe: KimiK3LatentMoE) -> Tensor:
    """Packs each rank's exit rows ``[hidden / 8, latent + shared]``.

    These are its output rows of the routed exit, then of the shared
    expert's down.
    """
    up = moe.routed_expert_up_proj.weight
    mesh = up.mesh
    rows = NamedMapping(mesh, (TP, None))
    merged = F.concat(
        [
            _host_view(up, rows),
            _host_view(moe.shared_experts.down_proj.weight, rows),
        ],
        axis=-1,
    )
    return F.call_on_mesh(
        lambda shard: _frag_pack(TensorValue(shard)), mesh, out_specs=rows
    )(merged)


def _flat_bf16(w: Tensor) -> Tensor:
    return F.reshape(w, [-1]).cast(DType.bfloat16)


class FusedMoEWeights(NamedTuple):
    """Everything ``kimi_k3.fused_decode_moe`` reads besides the activations."""

    proj: Tensor
    norm: Tensor
    out_norm: Tensor
    entry: Tensor
    bias: Tensor
    gate_up: Tensor
    gate_up_scale: Tensor
    down: Tensor
    down_scale: Tensor
    gamma: Tensor
    exit: Tensor


def fused_moe_supported(moe: KimiK3LatentMoE, rms_norm_eps: float) -> bool:
    """Returns whether ``kimi_k3.fused_decode_moe`` computes this block.

    The kernels are compiled for Kimi K3.1's MoE shape and constants on 8-way
    TP with the W4A8 MegaFFN, bf16 activations and ``RMS_EPS`` for the layer's
    mix norm (``rms_norm_eps``) and the block's own norm.
    """
    gate = moe.gate
    mesh = moe.routed_expert_down_proj.weight.mesh
    return (
        moe.amd_mega_ffn
        and mesh.num_devices == _TP
        and TP in mesh.axis_names
        and mesh.axis_size(TP) == _TP
        and moe.dtype == DType.bfloat16
        and rms_norm_eps == 1e-5
        and (moe.latent_size, moe.num_experts, moe.num_experts_per_token)
        == (3584, 896, 16)
        and moe.moe_intermediate_size == 3072
        and moe.shared_experts.intermediate_size == 6144
        and int(moe.routed_expert_down_proj.weight.shape[1]) == 7168
        and (moe.beta, moe.linear_beta) == (4.0, 25.0)
        and moe.routed_expert_norm.eps == 1e-5
        and (gate.n_group, gate.topk_group) == (1, 1)
        and bool(gate.norm_topk_prob)
        and gate.routed_scaling_factor == 1.0
        and moe.gate.gate_score.weight.dtype
        == moe.routed_expert_down_proj.weight.dtype
    )


def fused_moe_wanted(
    ffns: Iterable[object], mesh: DeviceMesh, rms_norm_eps: float
) -> bool:
    """Returns whether any of ``ffns`` runs the fused MoE on ``mesh``.

    A model with no such layer, or on another mesh shape, mints no heaps.
    """
    return (
        mesh.num_devices == _TP
        and TP in mesh.axis_names
        and mesh.axis_size(TP) == _TP
        and any(
            isinstance(ffn, KimiK3LatentMoE)
            and fused_moe_supported(ffn, rms_norm_eps)
            for ffn in ffns
        )
    )


def fused_moe_layer_weights(
    proj_weight: Tensor,
    norm_weight: Tensor,
    out_norm_weight: Tensor,
    moe: KimiK3LatentMoE,
) -> list[Tensor]:
    """The layer's weights ``kimi_k3.fused_decode_moe`` reads, in its layouts.

    Build these outside any subgraph, as the production ``moe_block`` takes
    its weights: a subgraph body sees a weight as a placeholder, so the
    exit's host slicing and the packing would run on every step instead of
    once at load.

    Args:
        proj_weight: The post-attention mix projection.
        norm_weight: The post-attention mix candidate norm weight.
        out_norm_weight: The post-attention norm weight.
        moe: The layer's MoE.
    """
    return [
        _flat_bf16(proj_weight),
        _flat_bf16(norm_weight),
        _flat_bf16(out_norm_weight),
        fused_moe_entry_weight(moe),
        moe.gate.e_score_correction_bias.cast(DType.float32),
        _flat_bf16(moe.routed_expert_norm.weight),
        fused_moe_exit_weight(moe),
    ]


def fused_moe_weights(
    layer_weights: Sequence[Tensor], moe: KimiK3LatentMoE
) -> FusedMoEWeights:
    """``fused_moe_layer_weights`` plus the MoE's stacked expert weights."""
    proj, norm, out_norm, entry, bias, gamma, exit_ = layer_weights
    return FusedMoEWeights(
        proj,
        norm,
        out_norm,
        entry,
        bias,
        moe.experts_gate_up_proj,
        moe.experts_gate_up_proj_scale,
        moe.experts_down_proj,
        moe.experts_down_proj_scale,
        gamma,
        exit_,
    )


def fused_moe_layer(
    attn_partial: Tensor,
    prefix: Tensor | None,
    stack: Sequence[Tensor],
    weights: FusedMoEWeights,
    heaps: Sequence[BufferValue],
    table: Tensor,
) -> tuple[Tensor, Tensor]:
    """Runs the decode MoE layer through ``kimi_k3.fused_decode_moe``.

    Args:
        attn_partial: The attention o_proj output before its all-reduce,
            ``[rows, hidden]`` bf16, partial over the TP mesh.
        prefix: The running prefix, or ``None`` at a block start.
        stack: The attn-res stack (1 to 8 replicated ``[rows, hidden]``).
        weights: The layer's ``fused_moe_weights``.
        heaps: Every device's heap (``fused_moe_heaps``).
        table: ``FusedMoEHeaps.table``.

    Returns:
        ``(ffn_out, summed)``: the MoE output and the running stream
        ``prefix + all-reduced attention``, both replicated.
    """
    ns = len(stack)
    if not 1 <= ns <= FUSED_MOE_STACK:
        raise ValueError(
            f"the fused MoE reads 1 to {FUSED_MOE_STACK} candidates, got {ns}"
        )
    mesh = attn_partial.mesh
    rows = attn_partial.shape[0]
    hidden = attn_partial.shape[1]
    delta = prefix is not None

    def per_rank(
        oprojs: list[Tensor],
        prefixes: list[Tensor],
        stacks: list[list[Tensor]],
        w: list[list[Tensor]],
        tabs: list[Tensor],
    ) -> list[tuple[TensorValue, TensorValue]]:
        out = []
        for r in range(len(oprojs)):
            oproj = TensorValue(oprojs[r])
            device = oproj.device
            cands = [TensorValue(stacks[c][r]) for c in range(ns)]
            cands += [oproj] * (FUSED_MOE_STACK - ns)

            def scalar(v: int) -> TensorValue:
                return ops.constant(v, DType.uint32, device=DeviceRef.CPU())

            ffn_out, summed = ops.inplace_custom(
                "kimi_k3.fused_decode_moe",
                device=device,
                values=[
                    heaps[r],
                    TensorValue(tabs[r]),
                    oproj,
                    *cands,
                    TensorValue(prefixes[r]) if delta else oproj,
                    *(TensorValue(t[r]) for t in w),
                    scalar(r),
                    scalar(ns),
                    scalar(int(delta)),
                ],
                out_types=[
                    TensorType(DType.bfloat16, [rows, hidden], device),
                    TensorType(DType.bfloat16, [rows, hidden], device),
                ],
            )
            out.append((ffn_out.tensor, summed.tensor))
        return out

    replicated = NamedMapping(mesh, (None, None))
    ffn_out, summed = F.call_on_mesh(
        per_rank, mesh, (TP,), out_specs=[replicated, replicated]
    )(
        attn_partial,
        prefix if delta else attn_partial,
        list(stack),
        list(weights),
        table,
    )
    return ffn_out, summed


def fused_moe_rows_predicate(rows: TensorValue) -> TensorValue:
    """Whether a step's row count is one the op serves (a host bool)."""
    pred = rows == FUSED_MOE_ROWS[0]
    for r in FUSED_MOE_ROWS[1:]:
        pred = ops.logical_or(pred, rows == r)
    return pred


def fused_moe_cond(
    rows: TensorValue,
    out_specs: Sequence[tuple[DeviceMapping, Sequence[TensorType]]],
    fused_moe: Callable[[], Sequence[Tensor]],
    chain: Callable[[], Sequence[Tensor]],
    weights: Sequence[Tensor],
) -> list[Tensor]:
    """Runs the fused MoE branch for a row count the op serves, else ``chain``.

    One graph-level cond spans the mesh, so a branch may hold collectives,
    and a captured decode graph holds only its own branch. Every weight
    either branch reads is built before the cond, so its per-device values
    dominate both branches.
    """
    for w in weights:
        for shard in w.local_shards:
            TensorValue(shard)

    def values(fn: Callable[[], Sequence[Tensor]]) -> list[TensorValue]:
        return [TensorValue(s) for t in fn() for s in t.local_shards]

    results = ops.cond(
        fused_moe_rows_predicate(rows),
        [t for _, types in out_specs for t in types],
        lambda: values(fused_moe),
        lambda: values(chain),
    )
    out = []
    for mapping, types in out_specs:
        out.append(
            Tensor.from_shard_values(results[: len(types)], mapping=mapping)
        )
        results = results[len(types) :]
    return out
