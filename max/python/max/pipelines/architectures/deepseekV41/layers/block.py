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
"""Composes attention and MoE with V4.1's shifted mHC boundaries.

Each layer receives the previous FFN output before writeback and returns
its own output in the same deferred form. The trunk materializes the
pending writeback before Engram injection and after the final layer.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.moe_exchange import moe_forward
from max.nn.ep import EPBuffers
from max.nn.ep_config import EPConfig
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

from ..interface import block_group
from ..layer_resolver import LayerInfo
from ..model_config import DeepseekV41Config, shared_ffn_side_stream_enabled
from .attention import Attention, RaggedRows
from .compressor import Compressor
from .indexer import Indexer
from .mhc import mhc_fused_post_pre
from .moe import RoutedExperts, StackedSharedExpert
from .mxfp8_linear import Mxfp8Rows
from .norm import RMSNorm
from .rope import RopeParams
from .router import Router

__all__ = [
    "DecoderLayer",
    "FeedForward",
    "LayerPlan",
    "SiteInputs",
    "layer_plan",
    "leaf_values",
    "slot_constants",
]


@dataclass(frozen=True)
class LayerPlan:
    """The KV leaves one layer's body touches and its slot in each.

    ``leaves`` is in operand order. ``slots`` maps a leaf to the layer's
    leaf-local layer index: the window leaf is indexed by the trunk layer, a
    compressed leaf by the position of the nearest KV source at or before the
    layer among the sources of its ratio (the layers that own it).
    """

    leaves: tuple[str, ...]
    slots: dict[str, int]
    comp: str
    """The leaf the attention reads compressed entries from."""


def layer_plan(config: DeepseekV41Config, layer: int) -> LayerPlan:
    """The leaves and leaf-local slots of ``layer``."""
    group = block_group(config, layer)
    owners = {
        2: [
            l
            for l in config.kv_source_layer_ids
            if config.compress_ratios[l] == 2
        ],
        1: [
            l
            for l in config.kv_source_layer_ids
            if config.compress_ratios[l] == 1
        ],
    }

    def slot(ratio: int) -> int:
        return max(bisect.bisect_right(owners[ratio], layer) - 1, 0)

    if group == "swa_only":
        # A window-only layer selects nothing, but the attention call still
        # takes a compressed leaf; any leaf of the model will do.
        comp = "c2a" if owners[2] else "c1a"
        return LayerPlan(("swa", comp), {"swa": layer, comp: 0}, comp)
    if group == "full_r2":
        names: tuple[str, ...] = (
            "swa",
            "c2a",
            "c2a_state",
            "idx_c2a",
        )
        return LayerPlan(
            names, {n: layer if n == "swa" else slot(2) for n in names}, "c2a"
        )
    if group == "reuse_r2":
        return LayerPlan(("swa", "c2a"), {"swa": layer, "c2a": slot(2)}, "c2a")
    if group in ("full_r1_cand", "reindex_r1"):
        names = ("swa", "c1a", "idx_c1a")
        return LayerPlan(
            names, {n: layer if n == "swa" else slot(1) for n in names}, "c1a"
        )
    assert group == "reuse_r1", group
    return LayerPlan(("swa", "c1a"), {"swa": layer, "c1a": slot(1)}, "c1a")


def _on_each_device(
    mesh: DeviceMesh,
    fn: Callable[..., Any],
    *args: Any,
    mapping: DeviceMapping | None = None,
) -> Any:
    """Runs single-device module code once per rank, on that rank's shards.

    The router, compressor and indexer build their graph with single-device
    tensors (``x.device``, per-device constants). A ``Module`` is a pytree, so
    passing it through ``call_on_mesh`` hands ``fn`` the module with each
    parameter replaced by the rank's own shard; every rank holds the whole
    replicated operand, computes the same result, and the result is claimed
    ``Replicated``. A cache write through a shard is carried back to the
    distributed leaf by ``call_on_mesh``.

    Under data parallelism the rows differ per rank, so ``mapping`` claims
    the result on the rows' own placement instead.
    """
    if mesh.num_devices == 1:
        return fn(*args)
    out = mapping if mapping is not None else DeviceMapping.replicated(mesh)
    return F.call_on_mesh(fn, mesh, out_specs=out)(*args)


@dataclass
class SiteInputs:
    """Everything a layer body reads besides the stream; never crosses a call.

    The subgraph body rebuilds it from its operands. ``kv`` and ``slots`` are
    keyed by leaf name, and ``routed`` is the selection a reuse or reindex
    layer reads: the nearest source's top-k, or the candidate pool.
    """

    rows: RaggedRows
    swa_begin: Tensor
    global_write_floor: Tensor
    image_token_mask: Tensor
    kv: dict[str, PagedCacheValues]
    slots: dict[str, Tensor]
    routed: Tensor | None = None
    index_list: Tensor | None = None
    """The step's index list a reuse layer reads, built by its selection's
    source layer."""
    window_offset: Tensor | None = None
    """Host ``[1]`` int64 byte offset of this layer's window records into
    the window leaf, which every consumer of a hoisted list adds."""


class FeedForward(Module[..., Tensor]):
    """The mixture of experts: the router, the routed and the shared expert.

    The routed and shared outputs are added unreduced on each rank and the
    sum is all-reduced once in float32 (the shared expert is unscaled,
    ``y += shared_experts(x)``, as in the HF reference's MoE block), so a
    layer pays one cross-GPU barrier instead of two, and the result is
    rounded to bf16 once.

    With an ``ep_config`` (expert parallelism, which always comes
    with data-parallel attention) there is no barrier at all: the routed
    experts dispatch/combine through the P2P EP buffers, the shared
    expert runs whole on each rank's own rows, and the output is complete
    per rank.
    """

    def __init__(
        self,
        config: DeepseekV41Config,
        mesh: DeviceMesh,
        *,
        data_parallel: bool = False,
        ep_config: EPConfig | None = None,
    ) -> None:
        super().__init__()
        if ep_config is not None and not data_parallel:
            raise ValueError(
                "expert parallelism without data-parallel attention is "
                "not wired in this model (tokens would need the "
                "TP-sharded P2P dispatch layout)"
            )
        self.mesh = mesh
        self.data_parallel = data_parallel
        self.ep_config = ep_config
        h, ffn = config.hidden_size, config.moe_intermediate_size
        self.gate = Router(
            h,
            config.n_routed_experts,
            config.num_experts_per_tok,
            config.routed_scaling_factor,
            with_bias_vl=config.has_vision,
        )
        # The router builds its leaves on the module's default device (CPU);
        # the gate's matmul runs on the mesh, so replicate them there.
        replicated = DeviceMapping.replicated(mesh)
        self.gate.weight = self.gate.weight.to(replicated)
        self.gate.bias = self.gate.bias.to(replicated)
        if self.gate.bias_vl is not None:
            self.gate.bias_vl = self.gate.bias_vl.to(replicated)
        # The trunk's shared expert holds the adapter's stacked ``w13``
        # leaf. Under data parallelism it runs whole per rank (TP=1), so
        # its weights stay unsharded and nothing reduces.
        self.shared_experts = StackedSharedExpert(
            h,
            ffn,
            mesh=mesh,
            swiglu_limit=config.swiglu_limit,
            data_parallel=data_parallel,
            raw_checkpoint_weights=config.raw_checkpoint_weights,
        )
        # Name-transparent: the experts' leaves stay ``ffn.experts.E.wN``.
        self.routed = RoutedExperts(
            h,
            ffn,
            config.n_routed_experts,
            mesh=mesh,
            swiglu_limit=config.swiglu_limit,
            ep_config=ep_config,
            expert_format=config.routed_expert_format,
            raw_checkpoint_weights=config.raw_checkpoint_weights,
        )

    def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
        """DP keeps the same local tokens as the image mask and prequantized inputs."""
        placement = Sharded(0) if self.data_parallel else Replicated()
        return mapping.mesh == self.mesh and mapping.placements == (placement,)

    def forward(
        self,
        x: Tensor,
        image_token_mask: Tensor,
        ep: EPBuffers | None = None,
        total_rows: Tensor | None = None,
        x_rows: Mxfp8Rows | None = None,
    ) -> Tensor:
        """Run the routed and shared experts under the configured parallelism."""
        shared: Tensor | None = None
        if self.ep_config is not None and shared_ffn_side_stream_enabled():
            # Fork before the gate so the shared FFN overlaps the gate,
            # dispatch, routed FFN and combine; it joins at the sum below.
            shared = self.shared_experts.partial_on_side_stream(x, x_rows)
        ids, weights = _on_each_device(
            self.mesh,
            lambda gate, x, mask: gate(x, mask),
            self.gate,
            x,
            image_token_mask,
            mapping=x.mapping,
        )
        if self.ep_config is not None:
            assert ep is not None and total_rows is not None
            routed = self.routed.ep_forward(x, ids, weights, ep, total_rows)
            if shared is None:
                shared = self.shared_experts.partial(x, x_rows)
            # The combine rounds the routed sum to bf16 (combine_dtype);
            # add the shared expert in float32 and round once, as the TP
            # path does after its all-reduce.
            shared_f32 = (
                shared
                if shared.dtype == DType.float32
                else shared.cast(DType.float32)
            )
            total = F.cast(
                F.call_on_mesh(F.add, self.mesh, out_specs=x.mapping)(
                    routed.cast(DType.float32), shared_f32
                ),
                DType.bfloat16,
            )
            return total
        routed = self.routed.partial(x, ids, weights)
        shared = self.shared_experts.partial(x, x_rows)
        # Both are Partial; adding them locally keeps the generic add from
        # reducing each one before the sum.
        total = F.call_on_mesh(F.add, self.mesh, out_specs=routed.mapping)(
            routed, shared
        )
        return F.allreduce_sum(total).cast(DType.bfloat16)


_RowTensors = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]


def _row_tensors(rows: RaggedRows) -> _RowTensors:
    return (
        rows.offsets,
        rows.bid,
        rows.local,
        rows.positions,
        rows.lengths,
        rows.live_positions,
    )


def _attend(
    attn: Attention,
    x: Tensor,
    kv: tuple[PagedCacheValues, PagedCacheValues | None],
    rows: _RowTensors,
    layer_idx: tuple[Tensor, Tensor],
    swa_begin: Tensor,
    comp_indices: Tensor | None,
    index_list: Tensor | None,
    window_offset: Tensor | None,
    projected: Tensor,
    query: Tensor | None,
) -> Tensor:
    return attn(
        x,
        kv,
        RaggedRows(*rows),
        layer_idx,
        swa_begin,
        comp_indices,
        projected=projected,
        query=query,
        index_list=index_list,
        window_offset=window_offset,
    )


def _fused_query(
    attn: Attention,
    projected: Tensor,
    swa: PagedCacheValues,
    rows: _RowTensors,
    layer_swa: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    qr, q = attn.fused_query(projected, swa, RaggedRows(*rows), layer_swa)
    return qr.codes, qr.scales, q


def _index_list_on_rank(
    attn: Attention,
    swa: PagedCacheValues,
    comp: PagedCacheValues | None,
    layer_comp: Tensor,
    rows: _RowTensors,
    swa_begin: Tensor,
    comp_indices: Tensor | None,
) -> Tensor:
    """One rank's share of a selection group's shared index list."""
    return attn.index_list(
        swa, comp, layer_comp, RaggedRows(*rows), swa_begin, comp_indices
    )


def _select(
    group: str,
    compressor: Compressor | None,
    indexer: Indexer,
    x: Tensor,
    qr: Tensor,
    qr_scales: Tensor | None,
    rows: _RowTensors,
    kv: dict[str, PagedCacheValues],
    slots: dict[str, Tensor],
    pool: Tensor | None,
    global_write_floor: Tensor,
) -> tuple[Tensor, Tensor | None]:
    row_data = RaggedRows(*rows)
    qr_in = qr if qr_scales is None else Mxfp8Rows(qr, qr_scales)
    if group == "reindex_r1":
        # No compressor here: the layer rescoring the candidate source's
        # blocks reads its index leaf and its compressed leaf.
        assert pool is not None
        return indexer(
            x,
            qr_in,
            None,
            None,
            row_data,
            {"idx_source": kv["idx_c1a"], "comp": kv["c1a"]},
            {"idx_source": slots["idx_c1a"], "comp": slots["c1a"]},
            pool=pool,
        )
    assert compressor is not None
    raw = compressor.project(x)
    if group == "full_r2":
        # The ratio-2 ring save runs inside the pooling op, against this
        # layer's own ``c2a_state`` scratch leaf.
        latent, valid = compressor(
            raw, row_data, kv["c2a_state"], slots["c2a_state"]
        )
        return indexer(
            x,
            qr_in,
            latent,
            valid,
            row_data,
            {"idx": kv["idx_c2a"], "comp": kv["c2a"]},
            {"idx": slots["idx_c2a"], "comp": slots["c2a"]},
            global_write_floor=global_write_floor,
        )
    assert group == "full_r1_cand", group
    latent, valid = compressor(raw, row_data)
    return indexer(
        x,
        qr_in,
        latent,
        valid,
        row_data,
        {"idx": kv["idx_c1a"], "comp": kv["c1a"]},
        {"idx": slots["idx_c1a"], "comp": slots["c1a"]},
        global_write_floor=global_write_floor,
    )


# The block groups whose layer selects compressed entries; every other
# group publishes nothing a drafter could read.
SELECTING_GROUPS = ("full_r2", "full_r1_cand", "reindex_r1")


class DecoderLayer(Module[..., Any]):
    """One trunk layer; layers of one block group share one subgraph body.

    Args:
        config: The resolved model config.
        info: This layer's resolved facts.
        mesh: The tensor-parallel mesh.
        rope: The checkpoint-wide RoPE settings.
        max_position: The position capacity -- the context bound plus the
            speculative slack; sizes the indexer's RoPE table and entry cap.
        candidate_block_size: The candidate pool's block size in entries.
        engram: The layer's Engram module on ``engram_layer_ids``.
        data_parallel: Whether the mesh axis is a data-parallel axis (the
            attention and the shared expert run whole per rank, TP=1).
        ep_config: The exchange's configuration when the routed experts run
            expert-parallel; ``None`` keeps the tensor-parallel MoE.
    """

    def __init__(
        self,
        config: DeepseekV41Config,
        info: LayerInfo,
        mesh: DeviceMesh,
        *,
        rope: RopeParams,
        max_position: int,
        candidate_block_size: int,
        engram: Module[..., Any] | None = None,
        data_parallel: bool = False,
        ep_config: EPConfig | None = None,
    ) -> None:
        super().__init__()
        layer = info.layer_id
        self.layer_id = layer
        self.group = block_group(config, layer)
        self.plan = layer_plan(config, layer)
        self.compress_ratio = info.compress_ratio
        self.hc_mult = config.hc_mult
        # The mHC gate RMS shares the checkpoint's ``rms_norm_eps`` with
        # the norms; the fused step would otherwise default it.
        self.norm_eps = config.rms_norm_eps
        self.mesh = mesh
        self.data_parallel = data_parallel
        # Set by a consumer around a pass that wants this layer's
        # selections, else ``None``.
        self.selection_capture: list[Tensor] | None = None
        h = config.hidden_size
        mix = (2 + config.hc_mult) * config.hc_mult

        self.attn_norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.ffn_norm = RMSNorm(h, eps=config.rms_norm_eps)
        # The dynamically-assigned mHC coefficient leaves (setattr below
        # follows the checkpoint's attribute names).
        self.hc_attn_fn: Tensor
        self.hc_attn_base: Tensor
        self.hc_attn_scale: Tensor
        self.hc_ffn_fn: Tensor
        self.hc_ffn_base: Tensor
        self.hc_ffn_scale: Tensor
        for role in ("attn", "ffn"):
            setattr(
                self,
                f"hc_{role}_fn",
                Tensor.zeros(
                    [mix, config.hc_mult * h], dtype=DType.float32, device=mesh
                ),
            )
            setattr(
                self,
                f"hc_{role}_base",
                Tensor.zeros([mix], dtype=DType.float32, device=mesh),
            )
            setattr(
                self,
                f"hc_{role}_scale",
                Tensor.zeros([3], dtype=DType.float32, device=mesh),
            )

        ratio = config.compress_ratios[layer]
        compressor: Compressor | None = None
        indexer: Indexer | None = None
        if ratio and layer in config.kv_source_layer_ids:
            compressor = Compressor(config, ratio, mesh)
        if ratio and layer in config.index_source_layer_ids:
            indexer = Indexer(
                config,
                mesh,
                self.group,
                layer_info=info,
                rope=rope,
                max_position=max_position,
                candidate_block_size=candidate_block_size,
            )
        self.attn = Attention(
            config,
            info,
            mesh,
            compressor=compressor,
            indexer=indexer,
            rope=rope,
            data_parallel=data_parallel,
        )
        self.ffn = FeedForward(
            config,
            mesh,
            data_parallel=data_parallel,
            ep_config=ep_config,
        )
        if engram is not None:
            self.engram = engram

    def _attention(
        self, x: Tensor, s: SiteInputs, x_rows: Mxfp8Rows | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        """Select compressed entries when needed, then run attention."""
        attn = self.attn
        group = self.group
        comp_indices: Tensor | None = None
        produced: list[Tensor] = []
        plan = self.plan
        selects = group in SELECTING_GROUPS
        # One stacked projection for the whole site: the query path and,
        # where this layer selects, the indexer's qr both read it, so the
        # layer traces exactly one project call.
        projected = attn.project(x, x_rows)
        query: Tensor | None = None
        qr: Tensor | None = None
        qr_scales: Tensor | None = None
        if attn.fuses_query(projected):
            # The query path runs ahead of the indexer so that its
            # quantized q-lora serves both ``wq_b`` projections.
            args = (
                attn,
                projected,
                s.kv["swa"],
                _row_tensors(s.rows),
                s.slots["swa"],
            )
            if self.data_parallel:
                qr, qr_scales, query = _on_each_device(
                    self.mesh, _fused_query, *args, mapping=x.mapping
                )
            else:
                qr, qr_scales, query = _fused_query(*args)
        elif selects:
            qr = attn.q_norm(attn.split_projection(projected)[0])
        if selects:
            assert qr is not None
            comp_indices, pool = self._index(x, qr, qr_scales, s)
            produced = [comp_indices]
            if pool is not None:
                produced.append(pool)
            # A consumer that planted a capture list reads this layer's
            # selection; with none planted the pass is unchanged.
            capture = self.selection_capture
            if capture is not None:
                capture.append(comp_indices)
            # One list per selection group: the window part is the window
            # leaf's layer-0 slots and the compressed part this layer's
            # selection, which every reuse layer of the group reads.
            if self.data_parallel:
                # The rows and the selection are per rank, so the list is
                # built where the attention that reads it runs.
                index_list = _on_each_device(
                    self.mesh,
                    _index_list_on_rank,
                    attn,
                    s.kv["swa"],
                    s.kv[plan.comp],
                    s.slots[plan.comp],
                    _row_tensors(s.rows),
                    s.swa_begin,
                    comp_indices,
                    mapping=x.mapping,
                )
            else:
                # The rule-less wrapper leaves the list Unknown-placed; every
                # rank computed all of the step's rows' lists, so it belongs
                # on the rows' placement, where a replay re-cuts it.
                index_list = attn.index_list(
                    s.kv["swa"],
                    s.kv[plan.comp],
                    s.slots[plan.comp],
                    s.rows,
                    s.swa_begin,
                    comp_indices,
                ).rebind_mapping(x.mapping)
            produced.append(index_list)
        else:
            index_list = s.index_list
            if group in ("reuse_r2", "reuse_r1"):
                comp_indices = s.routed
        if self.data_parallel:
            # Each rank's rows are its own, so the attention body -- the
            # single-device csa2 ops, the per-step rope table, the padded
            # row masks -- runs once per rank over its shard, like the
            # compressor and indexer below, and the result is claimed on
            # the rows' placement.
            y = _on_each_device(
                self.mesh,
                _attend,
                attn,
                x,
                (s.kv["swa"], s.kv[plan.comp]),
                _row_tensors(s.rows),
                (s.slots["swa"], s.slots[plan.comp]),
                s.swa_begin,
                comp_indices,
                index_list,
                s.window_offset,
                projected,
                query,
                mapping=x.mapping,
            )
        else:
            y = attn(
                x,
                (s.kv["swa"], s.kv[plan.comp]),
                s.rows,
                (s.slots["swa"], s.slots[plan.comp]),
                s.swa_begin,
                comp_indices,
                projected=projected,
                query=query,
                index_list=index_list,
                window_offset=s.window_offset,
            )
        return y, produced

    def _index(
        self, x: Tensor, qr: Tensor, qr_scales: Tensor | None, s: SiteInputs
    ) -> tuple[Tensor, Tensor | None]:
        """Store compressed entries and select the top-k."""
        attn = self.attn
        kv, slots = s.kv, s.slots
        # The modules a group does not own are ``None`` (not tensors, so
        # they pass through ``call_on_mesh`` unchanged).
        compressor = getattr(attn, "compressor", None)
        return _on_each_device(
            self.mesh,
            _select,
            self.group,
            compressor,
            attn.indexer,
            x,
            qr,
            qr_scales,
            _row_tensors(s.rows),
            kv,
            slots,
            s.routed,
            s.global_write_floor,
            mapping=x.mapping,
        )

    def forward(
        self,
        stream: Tensor,
        pre_mix: Tensor,
        y: Tensor,
        post: Tensor,
        comb: Tensor,
        rows: RaggedRows,
        swa_begin: Tensor,
        global_write_floor: Tensor,
        image_token_mask: Tensor,
        kv: list[PagedCacheValues],
        slots: list[Tensor],
        routed: list[Tensor],
        index_list: list[Tensor],
        window_offset: Tensor,
        ep: EPBuffers | None = None,
        total_rows: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, list[Tensor]]:
        """Run one shared layer body and return its stream, gates, and selections."""
        names = self.plan.leaves
        s = SiteInputs(
            rows,
            swa_begin,
            global_write_floor,
            image_token_mask,
            dict(zip(names, kv, strict=True)),
            dict(zip(names, slots, strict=True)),
            routed[0] if routed else None,
            index_list[0] if index_list else None,
            window_offset,
        )
        # Write the previous layer's feed-forward output back onto the
        # stream and start the attention site, collapsing with the
        # carried ``pre_mix``.
        entry, post, comb, pre, x, x_rows = mhc_fused_post_pre(
            stream,
            y,
            post,
            comb,
            pre_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.attn_norm,
            norm_eps=self.norm_eps,
            mxfp8=True,
        )
        y, produced = self._attention(x, s, x_rows)
        # Write the attention output back and start the feed-forward
        # site, collapsing with the attention site's ``pre``.
        stream, post, comb, pre, x, x_rows = mhc_fused_post_pre(
            entry,
            y,
            post,
            comb,
            pre,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.ffn_norm,
            norm_eps=self.norm_eps,
            mxfp8=True,
        )
        if self.data_parallel:
            y = moe_forward(
                self.ffn, x, s.image_token_mask, ep, total_rows, x_rows
            )
        else:
            # Tensor parallelism completes the feed-forward inside the block.
            y = self.ffn(x, s.image_token_mask, ep, total_rows, x_rows)
        return stream, pre, y, post, comb, entry, produced


def slot_constants(plan: LayerPlan) -> list[Tensor]:
    """The layer's leaf slots as host scalars, one graph value per leaf."""
    return [
        F.constant(plan.slots[name], DType.uint32, device=CPU())
        for name in plan.leaves
    ]


def leaf_values(
    plan: LayerPlan, leaves: dict[str, PagedCacheValues]
) -> list[PagedCacheValues]:
    """The layer's leaves in operand order."""
    return [leaves[name] for name in plan.leaves]
