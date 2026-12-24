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
"""The V4.1 DFly2 drafter (ModuleV3): the config block, the rows, the module.

A draft row names the target's selected compressed groups, then the
128-token window ending at the block's last position: 640 keys at block
6. The drafter stores the block's own rows into that window's newest
slots before the attention reads them. The correction reads its own
list: the same selection, then the 128 context positions ending at
the anchor's predecessor. Both parts are the target's own paged
leaves, so the drafter keeps no cache of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, TypeVar

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import Dim, TensorValue, ops
from max.nn import Linear, Module, RMSNorm
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import PagedCacheValues as GraphPagedCacheValues
from max.nn.sequential import ModuleList
from max.pipelines.speculative.block_driver import Accepted
from max.pipelines.speculative.dfly import (
    AttentiveCorrection,
    DFlySupport,
    MTPFusion,
    narrow_draft_config,
    refuse_unsupported_dfly_keys,
    serial_block_head,
)
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import DeviceMapping, DeviceMesh, Partial, Sharded

from .layer_resolver import LayerInfo, _attention_mode, _rope_regime
from .layers.attention import (
    _csa2_attend_op,
    _leaf_slots_op,
    _store_window_op,
    position_rope_table,
)
from .layers.block import _on_each_device
from .layers.csa2 import (
    MAX_COMPRESSED,
    WINDOW_ENTRIES,
    leaf_slots,
    window_entries,
)
from .layers.dfly_blocks import (
    BF16SharedExpert,
    GroupedBF16Linear,
    JoinedBF16Linear,
)
from .layers.dspark_moe import DSparkMoE
from .layers.mhc import MHCDrafterStage, run_mhc_stages
from .layers.norm import RMSNorm as V41RMSNorm
from .layers.rope import RopeParams, apply_rope_tail, rope_for_layer
from .model_config import (
    DeepseekV41Config,
    RoutedExpertFormat,
    position_capacity,
)

__all__ = [
    "V41DFlyAttention",
    "V41DFlyAttentiveCorrection",
    "V41DFlyConfig",
    "V41DFlyCorrection",
    "V41DFlyDrafter",
    "V41DFlyHiddenCorrection",
    "V41DFlyPlan",
    "V41DFlyStage",
    "V41DFlyWindow",
    "context_rows",
    "draft_config",
    "draft_context_rows",
    "draft_index_rows",
    "draft_plan",
    "draft_row_positions",
    "kernel_rows",
    "mixed_index_rows",
]

# The block routes 3 experts per token, so the graph pins the top-k
# instead of reading the checkpoint's copied value.
_PINNED_EXPERTS_PER_TOK = 3

# The paired ratio-1 layers take the target's compressed rope regime.
_PINNED_ROPE = {
    "theta": 160000.0,
    "original_seq_len": 65536,
    "factor": 16.0,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
}


def _require_pinned(name: str, read: object, baked: object) -> None:
    """Refuses a checkpoint value that the graph does not bake.

    Raises:
        ValueError: If ``read`` has another type than ``baked``, or
            another value.
    """
    if type(read) is not type(baked):
        raise ValueError(
            f"the V4.1 dfly drafter's graph bakes {name} as a"
            f" {type(baked).__name__}, but this checkpoint's dfly_config"
            f" carries {read!r} of type {type(read).__name__}"
        )
    if read != baked:
        raise ValueError(
            "the V4.1 dfly drafter's graph bakes"
            f" {name} {baked!r}, but this checkpoint's dfly_config"
            f" carries {read!r}"
        )


def _dfly_support() -> DFlySupport:
    """The shared ``dfly_*`` values the V4.1 block's graph bakes.

    The block fuses at slot 0, is non-causal, and reads the
    ``WINDOW_ENTRIES``-wide local window, as its rows build. A shared
    key the checkpoint carries with another value is refused.
    """
    return DFlySupport(
        mtp_fusion="slot0",
        attn_causal=False,
        context_local_window=WINDOW_ENTRIES,
    )


def _shared_dfly_fields(config: Mapping[str, object]) -> dict[str, object]:
    """The checkpoint's values under the shared refusal's key names.

    The drafter spells its causal flag ``causal_block``; the other
    shared keys keep their names.
    """
    fields: dict[str, object] = {}
    for key in (
        "mtp_fusion",
        "enable_hidden_correction",
        "enable_ihc",
        "mlp_type",
        "context_local_window",
    ):
        if key in config:
            fields[key] = config[key]
    if "causal_block" in config:
        fields["attn_causal"] = config["causal_block"]
    return fields


@dataclass(frozen=True)
class V41DFlyAttentiveCorrection:
    """The ``dfly_config.attentive_correction`` keys the graph reads."""

    max_block_slots: int


@dataclass(frozen=True)
class V41DFlyHiddenCorrection:
    """The ``hidden_correction`` keys, with the attentive term they pair on."""

    intermediate_size: int
    attentive: V41DFlyAttentiveCorrection


@dataclass(frozen=True)
class V41DFlyConfig:
    """The ``dfly_config`` keys a V4.1 DFly2 drafter checkpoint carries."""

    block_size: int
    target_kv_layers: list[int]
    target_index_layers: list[int]
    index_topk: int
    mask_token_id: int
    hidden_correction: V41DFlyHiddenCorrection
    dense_dtype: DType
    routed_experts: int
    """The checkpoint's gate-row count, which the block never states."""
    num_experts_per_tok: int

    @classmethod
    def from_hf(
        cls, huggingface_config: object, *, routed_experts: int
    ) -> V41DFlyConfig:
        """Reads the checkpoint's ``dfly_config`` block and gate-row count.

        The drafter's graph bakes the pinned choices below, so a
        checkpoint disagreeing with them is refused rather than silently
        mis-served.

        Args:
            huggingface_config: The drafter checkpoint's config.
            routed_experts: The routed-expert count its gate rows hold.

        Raises:
            ValueError: If the config carries no ``dfly_config`` or ``rope``
                block, a field is missing, a pinned field has another type
                or value, or a shared ``dfly_*`` key disagrees with the
                declaration.
        """
        config = getattr(huggingface_config, "dfly_config", None)
        if not isinstance(config, Mapping):
            raise ValueError(
                "a V4.1 DFly2 drafter declares its fields in a dfly_config"
                f" block, but this checkpoint's config carries {config!r}"
            )
        rope = config.get("rope")
        if not isinstance(rope, Mapping):
            raise ValueError(
                "a V4.1 DFly2 drafter declares its rope schedule in a"
                f" dfly_config rope block, but this checkpoint's config"
                f" carries {rope!r}"
            )
        hidden = _field(config, "hidden_correction", "dfly_config")
        attentive = _field(config, "attentive_correction", "dfly_config")
        block_keys = _field(
            attentive, "block_keys", "dfly_config.attentive_correction"
        )
        block_mode = _field(
            attentive, "block_mode", "dfly_config.attentive_correction"
        )
        block_kv_in = _field(
            attentive, "block_kv_in", "dfly_config.attentive_correction"
        )
        max_block_slots = _field(
            attentive, "max_block_slots", "dfly_config.attentive_correction"
        )
        source_layer = _field(
            attentive, "source_layer", "dfly_config.attentive_correction"
        )
        top_k = config.get("num_experts_per_tok", _PINNED_EXPERTS_PER_TOK)
        dense_dtype = _field(config, "dense_dtype", "dfly_config")
        refuse_unsupported_dfly_keys(
            _shared_dfly_fields(config), _dfly_support()
        )
        pinned = (
            ("block_keys", block_keys, True),
            ("block_mode", block_mode, "gated"),
            ("block_kv_in", block_kv_in, "hidden_embed"),
            ("max_block_slots", max_block_slots, 16),
            ("source_layer", source_layer, -1),
            ("num_experts_per_tok", top_k, _PINNED_EXPERTS_PER_TOK),
            ("dense_dtype", dense_dtype, "bfloat16"),
        )
        for name, read, baked in pinned:
            _require_pinned(name, read, baked)
        for key, baked_rope in _PINNED_ROPE.items():
            _require_pinned(
                f"rope.{key}", _field(rope, key, "dfly_config.rope"), baked_rope
            )
        return cls(
            block_size=int(_field(config, "block_size", "dfly_config")),
            target_kv_layers=[
                int(v)
                for v in _field(config, "target_kv_layers", "dfly_config")
            ],
            target_index_layers=[
                int(v)
                for v in _field(config, "target_index_layers", "dfly_config")
            ],
            index_topk=int(_field(config, "index_topk", "dfly_config")),
            mask_token_id=int(_field(config, "mask_token_id", "dfly_config")),
            hidden_correction=V41DFlyHiddenCorrection(
                intermediate_size=int(
                    _field(
                        hidden,
                        "intermediate_size",
                        "dfly_config.hidden_correction",
                    )
                ),
                attentive=V41DFlyAttentiveCorrection(
                    max_block_slots=max_block_slots,
                ),
            ),
            dense_dtype=DType.bfloat16,
            routed_experts=routed_experts,
            num_experts_per_tok=top_k,
        )


def _field(block: object, key: str, where: str) -> Any:
    """Returns ``block[key]``, refusing a checkpoint that leaves it out."""
    if not isinstance(block, Mapping) or key not in block:
        raise ValueError(
            f"a V4.1 DFly2 drafter declares {key} in its {where} block,"
            " but this checkpoint's config carries none"
        )
    return block[key]


def _check_width(width: int) -> None:
    """Refuses a block wider than the window."""
    if not 0 < width <= WINDOW_ENTRIES:
        raise ValueError(
            f"a draft block of {width} rows does not fit the"
            f" {WINDOW_ENTRIES}-entry window"
        )


def _check_rows(width: int, columns: int) -> None:
    """Refuses a block wider than the window or a selection too wide."""
    _check_width(width)
    if columns > MAX_COMPRESSED:
        raise ValueError(
            "a draft row names at most"
            f" {MAX_COMPRESSED} compressed slots, got a selection of"
            f" {columns}"
        )


def _selection_slots(
    selected: TensorValue,
    comp: GraphPagedCacheValues,
    requests: TensorValue,
    anchor: TensorValue,
    comp_layer: int,
) -> TensorValue:
    """Returns the selection's compressed slots, ``-1``-padded to 512.

    A selection is kept through the position before the anchor: its
    compressed record is a distinct vector from the window's record of
    the same position, and the reference reads both.
    """
    device = selected.device
    keep = (selected >= 0) & (selected < ops.unsqueeze(anchor, -1))
    selection = leaf_slots(
        comp,
        requests,
        ops.where(keep, selected, ops.constant(-1, DType.int32, device)),
        comp_layer,
    )
    pad = MAX_COMPRESSED - int(selected.shape[1])
    if pad:
        selection = ops.concat(
            [
                selection,
                ops.broadcast_to(
                    ops.constant(-1, DType.int32, device),
                    [selected.shape[0], pad],
                ),
            ],
            axis=1,
        )
    return selection


def _block_rows(rows: TensorValue, batch: Dim, width: int) -> TensorValue:
    """Returns one list per block row of each request.

    The block is non-causal, so every row of a request carries the
    same list.
    """
    total = MAX_COMPRESSED + WINDOW_ENTRIES
    return ops.reshape(
        ops.broadcast_to(ops.unsqueeze(rows, 1), [batch, width, total]),
        [-1, total],
    )


def mixed_index_rows(
    selected: TensorValue,
    window: GraphPagedCacheValues,
    comp: GraphPagedCacheValues,
    anchor: TensorValue,
    *,
    window_layer: int,
    comp_layer: int,
    width: int,
) -> TensorValue:
    """Returns each block row's ``[batch * width, 640]`` mixed index list.

    A row names, in order, the selection's compressed slots
    (``-1``-padded to 512), then the window slots of positions
    ``anchor + width - 128 .. anchor + width - 1``, newest first, so it
    reads ``512 + 128`` keys: 640 at block 6. The block's own positions
    ``anchor .. anchor + width - 1`` sit in the window's newest slots,
    where the drafter stores their records. A selection is kept
    through the position before the anchor: its compressed record is a
    distinct vector from the window's record of the same position, and
    the reference reads both. Every row of a request carries the same
    list, the block being non-causal.

    Args:
        selected: ``[batch, k]`` int32 raw positions of the selected
            groups' closing tokens, ``-1`` for none, ``k`` at most 512.
        window: The target's ``swa`` leaf.
        comp: The target's compressed leaf.
        anchor: ``[batch]`` integer tokens each request had committed
            before the block.
        window_layer: The paired target layer's index among the window
            leaf's layers.
        comp_layer: The layer's index among the compressed leaf's layers.
        width: The block width, anchor slot included.

    Raises:
        ValueError: If the selection holds more than 512 columns, or the
            block does not fit the window.
    """
    _check_rows(width, int(selected.shape[1]))
    batch = selected.shape[0]
    device = selected.device
    index = ops.range(
        0, batch, 1, out_dim=batch, dtype=DType.int32, device=device
    )
    requests = ops.unsqueeze(index, -1)
    anchor = ops.cast(anchor, DType.int32)
    selection = _selection_slots(selected, comp, requests, anchor, comp_layer)
    near = leaf_slots(
        window,
        requests,
        window_entries(anchor + (width - 1), index),
        window_layer,
    )
    return _block_rows(ops.concat([selection, near], axis=1), batch, width)


def context_rows(
    selected: TensorValue,
    window: GraphPagedCacheValues,
    comp: GraphPagedCacheValues,
    anchor: TensorValue,
    *,
    window_layer: int,
    comp_layer: int,
    width: int,
) -> TensorValue:
    """Returns each block row's ``[batch * width, 640]`` context list.

    The correction reads the target's context only, as the reference
    does: the selection's compressed slots, then the window slots of
    the 128 positions ending at the anchor's predecessor, newest
    first. The block's own rows are absent; its gated block read
    covers them. Every row of a request carries the same list, the
    block being non-causal.

    Args:
        selected: ``[batch, k]`` int32 raw positions of the selected
            groups' closing tokens, ``-1`` for none, ``k`` at most 512.
        window: The target's ``swa`` leaf.
        comp: The target's compressed leaf.
        anchor: ``[batch]`` integer tokens each request had committed
            before the block.
        window_layer: The paired target layer's index among the window
            leaf's layers.
        comp_layer: The layer's index among the compressed leaf's layers.
        width: The block width, anchor slot included.

    Raises:
        ValueError: If the selection holds more than 512 columns, or the
            block does not fit the window.
    """
    _check_rows(width, int(selected.shape[1]))
    batch = selected.shape[0]
    device = selected.device
    index = ops.range(
        0, batch, 1, out_dim=batch, dtype=DType.int32, device=device
    )
    requests = ops.unsqueeze(index, -1)
    anchor = ops.cast(anchor, DType.int32)
    selection = _selection_slots(selected, comp, requests, anchor, comp_layer)
    near = leaf_slots(
        window,
        requests,
        window_entries(anchor - 1, index),
        window_layer,
    )
    return _block_rows(ops.concat([selection, near], axis=1), batch, width)


def kernel_rows(rows: TensorValue) -> TensorValue:
    """Returns the rows in the CSA2 list order: window, then compressed."""
    return ops.concat(
        [rows[:, MAX_COMPRESSED:], rows[:, :MAX_COMPRESSED]], axis=1
    )


@dataclass(frozen=True)
class V41DFlyPlan:
    """The narrowed drafter plan: the paired slots and the leaf geometry."""

    num_hidden_layers: int
    block_size: int
    mask_token_id: int
    index_topk: int
    kv_layers: tuple[int, ...]
    comp_layer: int
    ratio: int


def draft_plan(dfly: V41DFlyConfig, num_draft_tokens: int) -> V41DFlyPlan:
    """Narrows the dfly config to the drafter at the served width.

    The block is the bonus token and N masks, so ``block_size`` becomes
    ``N + 1``. The drafter's layers pair one-for-one with the target
    layers, and the plan reads the target's compressed leaf at layer
    index 0 with one position per compressed record.

    Raises:
        ValueError: If the kv and index layer lists disagree, or the
            served width passes the trained block.
    """
    if dfly.target_kv_layers != dfly.target_index_layers:
        raise ValueError(
            "a V4.1 dfly drafter pairs each layer's KV and index layers"
            f" one-for-one, got kv {dfly.target_kv_layers} and index"
            f" {dfly.target_index_layers}"
        )
    narrowed = narrow_draft_config(
        block_size=dfly.block_size,
        target_index_topk=dfly.index_topk,
        num_draft_tokens=num_draft_tokens,
    )
    return V41DFlyPlan(
        num_hidden_layers=len(dfly.target_kv_layers),
        block_size=narrowed.block_size,
        mask_token_id=dfly.mask_token_id,
        index_topk=dfly.index_topk,
        kv_layers=tuple(dfly.target_kv_layers),
        comp_layer=0,
        ratio=1,
    )


_ConfigT = TypeVar("_ConfigT", bound=DeepseekV41Config)


def draft_config(
    config: _ConfigT,
    dfly: V41DFlyConfig,
    num_draft_tokens: int,
) -> _ConfigT:
    """Returns the target config narrowed to the drafter at the served width.

    The drafter runs the checkpoint's block on three ratio-1 layers and
    routes 3 of its gate rows' experts per token, so its dense leaves are
    BF16 and its experts MXFP4 whatever the target carries.

    Args:
        config: The target's config.
        dfly: The drafter checkpoint's dfly config.
        num_draft_tokens: The served number of draft tokens.

    Raises:
        ValueError: If the kv and index layer lists disagree, or the
            served width, the bonus token plus ``num_draft_tokens``,
            passes the trained block.
    """
    plan = draft_plan(dfly, num_draft_tokens)
    return replace(
        config,
        dtype=DType.bfloat16,
        quantization_encoding="bfloat16",
        num_hidden_layers=plan.num_hidden_layers,
        compress_ratios=[plan.ratio] * plan.num_hidden_layers,
        index_topk=plan.index_topk,
        n_routed_experts=dfly.routed_experts,
        num_experts_per_tok=dfly.num_experts_per_tok,
        dspark_n_routed_experts=dfly.routed_experts,
        dspark_num_experts_per_tok=dfly.num_experts_per_tok,
        routed_expert_format=RoutedExpertFormat.MXFP4,
    )


_mixed_rows_op = F.functional(mixed_index_rows)
_context_rows_op = F.functional(context_rows)
_kernel_rows_op = F.functional(kernel_rows)


def _rows_on_each_rank(
    op: Callable[..., Tensor],
    selected: Tensor,
    window: PagedCacheValues,
    comp: PagedCacheValues,
    anchor: Tensor,
    **layout: int,
) -> Tensor:
    """Builds the rows once per rank, placed like ``anchor``.

    Each rank reads its own lookup tables, which no sharding rule
    expresses, so the builder runs on single-device shards.
    """

    def _rows(
        sel: Tensor, w: PagedCacheValues, c: PagedCacheValues, a: Tensor
    ) -> Tensor:
        return op(sel, w, c, a, **layout)

    return _on_each_device(
        anchor.mesh,
        _rows,
        selected,
        window,
        comp,
        anchor,
        mapping=anchor.mapping,
    )


def draft_index_rows(
    selected: Tensor,
    window: PagedCacheValues,
    comp: PagedCacheValues,
    anchor: Tensor,
    *,
    window_layer: int,
    comp_layer: int,
    width: int,
) -> Tensor:
    """Returns each block row's ``[batch * width, 640]`` mixed index list.

    The eager form of :func:`mixed_index_rows`; the drafter hands it the
    target's leaves as tensors.

    Args:
        selected: ``[batch, k]`` int32 raw positions of the selected
            groups' closing tokens, ``-1`` for none, ``k`` at most 512.
        window: The target's ``swa`` leaf.
        comp: The target's compressed leaf.
        anchor: ``[batch]`` integer tokens each request had committed
            before the block.
        window_layer: The paired target layer's index among the window
            leaf's layers.
        comp_layer: The layer's index among the compressed leaf's layers.
        width: The block width, anchor slot included.
    """
    return _rows_on_each_rank(
        _mixed_rows_op,
        selected,
        window,
        comp,
        anchor,
        window_layer=window_layer,
        comp_layer=comp_layer,
        width=width,
    )


def draft_context_rows(
    selected: Tensor,
    window: PagedCacheValues,
    comp: PagedCacheValues,
    anchor: Tensor,
    *,
    window_layer: int,
    comp_layer: int,
    width: int,
) -> Tensor:
    """Returns each block row's ``[batch * width, 640]`` context list.

    The eager form of :func:`context_rows`; the proposer hands it the
    target's leaves as tensors.

    Args:
        selected: ``[batch, k]`` int32 raw positions of the selected
            groups' closing tokens, ``-1`` for none, ``k`` at most 512.
        window: The target's ``swa`` leaf.
        comp: The target's compressed leaf.
        anchor: ``[batch]`` integer tokens each request had committed
            before the block.
        window_layer: The paired target layer's index among the window
            leaf's layers.
        comp_layer: The layer's index among the compressed leaf's layers.
        width: The block width, anchor slot included.
    """
    return _rows_on_each_rank(
        _context_rows_op,
        selected,
        window,
        comp,
        anchor,
        window_layer=window_layer,
        comp_layer=comp_layer,
        width=width,
    )


@dataclass(frozen=True)
class V41DFlyWindow:
    """What one drafter layer's attention reads: the target's leaves.

    The mixed rows name slots in both leaves; the drafter's own block
    rows are stored into the ``swa`` leaf at the paired target layer's
    slots before the attention reads them back.
    """

    swa: PagedCacheValues
    comp: PagedCacheValues
    anchor: Tensor
    """``[batch]`` tokens each request committed before the block; every
    block row's position comes from it."""
    rows: Tensor
    """The mixed index list, ``batch * width`` rows, request-major."""
    layer: int
    """The paired target layer's id, the ``swa`` slot the block rows
    store into and the window part reads."""


def draft_row_positions(anchor: Tensor, width: int) -> Tensor:
    """Returns each block row's absolute position, request-major.

    Args:
        anchor: ``[batch]`` integer tokens each request committed before
            the block.
        width: The block width, anchor slot included.

    Returns:
        ``[batch * width]`` int32 positions: request ``r``'s row ``j``
        sits at ``anchor[r] + j``.
    """
    batch = anchor.shape[0]
    document = F.cast(anchor, DType.int32).reshape([batch, 1])
    step = F.range(
        0, width, 1, out_dim=width, dtype=DType.int32, device=anchor.mapping
    ).reshape([1, width])
    return F.reshape(document + step, [batch * width])


class _DFlyQueryProjection(Module[..., tuple[Tensor, Tensor]]):
    """The drafter's dense query ladder over the checkpoint's two leaves.

    The checkpoint spells ``wq_a`` and ``wkv`` as two BF16 tensors; the
    transparent join projects both in one GEMM, and the graph compiler
    hoists the weight-only concatenation to load time.
    """

    wqa_wkv: JoinedBF16Linear
    q_norm: V41RMSNorm
    wq_b: Linear

    def __init__(self, config: DeepseekV41Config, rope_head_dim: int) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.n_heads = config.num_attention_heads
        self.rope_head_dim = rope_head_dim
        self.wqa_wkv = JoinedBF16Linear(
            config.hidden_size, config.q_lora_rank, config.head_dim
        )
        self.q_norm = V41RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = Linear(
            config.q_lora_rank,
            config.num_attention_heads * config.head_dim,
            bias=False,
        )

    def forward(self, x: Tensor, cos_sin: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the roped query heads and the raw KV projection.

        Args:
            x: ``[t, hidden]`` the normed block rows.
            cos_sin: ``[t, rope_head_dim // 2, 2]`` at each row's absolute
                position.
        """
        q_a, kv_raw = self.wqa_wkv(x)
        q = self.wq_b(self.q_norm(q_a))
        q = F.reshape(q, [q.shape[0], self.n_heads, self.head_dim])
        return apply_rope_tail(q, cos_sin, self.rope_head_dim), kv_raw


class V41DFlyAttention(Module[..., Tensor]):
    """One drafter layer's attention: the paired weights, no indexer.

    The block rows' KV are stored into the paired target layer's window
    slots at their own absolute positions, so the 128-entry window the
    mixed rows name reads them back. The draft query, the stored keys and
    the output's inverse rotation share one cos/sin table at the rows'
    absolute positions.
    """

    def __init__(
        self,
        config: DeepseekV41Config,
        info: LayerInfo,
        mesh: DeviceMesh,
        *,
        rope: RopeParams,
        width: int,
        data_parallel: bool = False,
    ) -> None:
        super().__init__()
        _check_width(width)
        self.layer_id = info.layer_id
        h = config.num_attention_heads
        d = config.head_dim
        self.n_heads = h
        self.head_dim = d
        self.o_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.rope_head_dim = rope.rope_head_dim
        self.width = width
        self.scale = d**-0.5
        self.max_position = position_capacity(config)
        self.max_rows = config.max_batch_rows
        self.attn_sink = Tensor.zeros([h], dtype=DType.float32)
        self.query_proj = _DFlyQueryProjection(config, rope.rope_head_dim)
        self.kv_norm = V41RMSNorm(d, eps=config.rms_norm_eps)
        self.wo_a = GroupedBF16Linear(
            h * d // self.o_groups,
            self.o_groups * self.o_lora_rank,
            self.o_groups,
        )
        self.wo_b = Linear(
            self.o_groups * self.o_lora_rank, config.hidden_size, bias=False
        )
        self.rope = rope_for_layer(info, rope)
        self.mesh = mesh
        self.data_parallel = data_parallel
        self._apply_tp(mesh)

    def _apply_tp(self, mesh: DeviceMesh) -> None:
        """Declares the reference's split: heads and groups by rows.

        The latent side (``wq_a``/``wkv``, the norms) stays whole, so
        every rank computes the whole context KV. Under data parallelism
        every weight replicates and nothing reduces.
        """
        if mesh.num_devices <= 1 or self.data_parallel:
            return
        if self.o_groups % mesh.num_devices:
            raise ValueError("tensor parallel degree must divide o_groups")
        by_rows = DeviceMapping(mesh, (Sharded(0),))
        self.query_proj.wq_b.weight = self.query_proj.wq_b.weight.to(by_rows)
        self.wo_b.weight = self.wo_b.weight.to(
            DeviceMapping(mesh, (Sharded(1),))
        )
        self.attn_sink = self.attn_sink.to(by_rows)
        self.wo_a.shard(mesh)

    def store_block_rows(
        self, kv_latent: Tensor, window: V41DFlyWindow
    ) -> None:
        """Stores the block's KV rows at ``anchor .. anchor + width - 1``.

        Args:
            kv_latent: ``[batch * width, 512]`` the normed, unrotated
                block latents, request-major.
            window: The layer's :class:`V41DFlyWindow`; only its ``swa``
                leaf and paired layer are written.
        """
        positions = draft_row_positions(window.anchor, self.width)
        batch = window.anchor.shape[0]
        requests = F.reshape(
            F.broadcast_to(
                F.range(
                    0,
                    batch,
                    1,
                    out_dim=batch,
                    dtype=DType.int32,
                    device=window.anchor.mapping,
                ).reshape([batch, 1]),
                [batch, self.width],
            ),
            [batch * self.width],
        )
        _store_window_op(
            window.swa.kv_blocks,
            kv_latent,
            positions,
            position_rope_table(
                self.rope.inv_freqs(),
                self.max_position,
                self.max_rows,
                positions,
            ),
            _leaf_slots_op(
                window.swa,
                requests,
                positions,
                F.constant(window.layer, DType.uint32, device=CPU()),
            ),
            block_stride=window.swa.page_stride,
        )

    def forward(self, h_normed: Tensor, window: V41DFlyWindow) -> Tensor:
        """Attends each block row over its mixed list.

        Args:
            h_normed: ``[batch * width, hidden]`` the normed block rows.
            window: The layer's :class:`V41DFlyWindow`.

        Returns:
            ``[batch * width, hidden]`` the attention output, projected.
        """
        t = h_normed.shape[0]
        positions = draft_row_positions(window.anchor, self.width)
        cos_sin = self.rope.cos_sin(positions)
        q, kv_raw = self.query_proj(h_normed, cos_sin)
        self.store_block_rows(self.kv_norm(kv_raw), window)
        out = _csa2_attend_op(
            q,
            _kernel_rows_op(window.rows),
            self.attn_sink,
            window.swa.kv_blocks,
            window.comp.kv_blocks,
            scale=self.scale,
            window_stride=window.swa.page_stride,
            comp_stride=window.comp.page_stride,
            compressed_rows=MAX_COMPRESSED,
        )
        # The rule-less op leaves its output Unknown-placed; the rows
        # belong on the queries' mapping.
        out = out.rebind_mapping(q.mapping)
        out = apply_rope_tail(out, cos_sin, self.rope_head_dim, inverse=True)
        flat = F.reshape(out, [t, self.n_heads * self.head_dim])
        # ``wo_a`` takes the block's own group columns; ``wo_b`` reduces
        # the column-parallel partial sums once.
        out = self.wo_b(self.wo_a(flat))
        if out.is_distributed and any(
            isinstance(p, Partial) for p in out.placements
        ):
            out = F.allreduce_sum(out)
        return out


class V41DFlyCorrection(AttentiveCorrection):
    """The intra-block correction: the SwiGLU term plus the attentive one.

    The SwiGLU term and the gated block read are the shared base's, over
    ``[norm(h); norm(e)]``. The attentive term adds the context read
    (the caller runs it through the target's csa2 attention over the
    context rows, with the roped query this module projects), and
    both reads project through the grouped ``wo_a``/``wo_b`` after the
    combined read inverse-ropes. The output projection starts at zero,
    so a fresh drafter corrects by the SwiGLU term alone.
    """

    def __init__(
        self,
        config: DeepseekV41Config,
        dfly: V41DFlyConfig,
        plan: V41DFlyPlan,
        *,
        rope: RopeParams,
    ) -> None:
        table_cols = dfly.hidden_correction.attentive.max_block_slots
        if plan.block_size > table_cols:
            raise ValueError(
                f"a block of {plan.block_size} slots reads past the"
                f" checkpoint's {table_cols} bias columns"
            )
        with default_dtype(dfly.dense_dtype):
            super().__init__(
                hidden_size=config.hidden_size,
                intermediate_size=dfly.hidden_correction.intermediate_size,
                rms_norm_eps=config.rms_norm_eps,
                norm_factory=partial(RMSNorm, multiply_before_cast=True),
                quant_config=None,
            )
            hidden = config.hidden_size
            heads = config.num_attention_heads
            self.hidden_size = hidden
            self.num_heads = heads
            self.head_dim = config.head_dim
            self.q_lora_rank = config.q_lora_rank
            self.o_groups = config.o_groups
            self.o_lora_rank = config.o_lora_rank
            self.scale = self.head_dim**-0.5
            self.block_size = plan.block_size
            # The gated block read's key width is the latent width.
            self.key_width = self.head_dim
            # The correction ropes like the reference; the head owns the
            # position tables, so only the rotated width lives here.
            self.rope_head_dim = rope.rope_head_dim
            # The query reads the SwiGLU's pair; ``slot_query`` ropes it
            # with the head's table at the slot's absolute position.
            self.q_in = Linear(2 * hidden, self.q_lora_rank, bias=False)
            self.q_norm = V41RMSNorm(self.q_lora_rank, config.rms_norm_eps)
            self.wq_b = Linear(
                self.q_lora_rank, heads * self.head_dim, bias=False
            )
            self.kv_in = Linear(2 * hidden, self.head_dim, bias=False)
            self.kv_norm = V41RMSNorm(self.head_dim, config.rms_norm_eps)
            self.wo_a = GroupedBF16Linear(
                heads * self.head_dim // self.o_groups,
                self.o_groups * self.o_lora_rank,
                self.o_groups,
            )
            self.wo_b = Linear(
                self.o_groups * self.o_lora_rank, hidden, bias=False
            )
            self.block_gate = Linear(2 * hidden, heads, bias=False)
            self.block_gate_bias = Tensor.zeros(
                [heads, table_cols], dtype=DType.float32
            )
            self.block_rel_bias = Tensor.zeros(
                [heads, table_cols], dtype=DType.float32
            )
            self.block_sink = Tensor.zeros([heads], dtype=DType.float32)
            self.attn_sink = Tensor.zeros([heads], dtype=DType.float32)

    def _pair(self, hidden: Tensor, embeds: Tensor) -> Tensor:
        """The normalized pair every term of the correction reads.

        The embed callable cuts its rows under its own dim names; the
        state's rows name the per-replica batch, so the concat rebinds
        them together first.
        """
        return F.concat(
            [
                self.hidden_norm(hidden),
                self.embed_norm(F.rebind(embeds, hidden.shape)),
            ],
            axis=-1,
        )

    def context_query(self, pair: Tensor) -> Tensor:
        """The attentive term's query, ``[rows, heads, head_dim]``.

        :meth:`slot_query` ropes it at the slot's absolute position and
        hands it to the csa2 attention over the context rows.
        """
        q = self.wq_b(self.q_norm(self.q_in(pair)))
        return F.reshape(q, [q.shape[0], self.num_heads, self.head_dim])

    def _block_latent(self, pair: Tensor) -> Tensor:
        """The block read's latent for one slot, ``[rows, head_dim]``."""
        return self.kv_norm(self.kv_in(pair))

    def anchor_latent(
        self, hidden: Tensor, embeds: Tensor, cos_sin: Tensor
    ) -> Tensor:
        """The block read's slot-0 latent, ``[rows, head_dim]``.

        The serial head seeds the block read before its loop starts: the
        anchor slot's state pairs with the committed token's embedding.
        The latent ropes at the anchor's own position, as every block
        key does in the reference.
        """
        return apply_rope_tail(
            self._block_latent(self._pair(hidden, embeds)),
            cos_sin,
            self.rope_head_dim,
        )

    def slot_query(
        self, hidden: Tensor, embeds: Tensor, cos_sin: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Returns the slot's roped context query and block-read latent.

        One pair feeds both, the same pair :meth:`correct_slot` reads.
        The query ropes once at the slot's position and serves both the
        context read and the block read, as the reference does.
        """
        pair = self._pair(hidden, embeds)
        query = apply_rope_tail(
            self.context_query(pair), cos_sin, self.rope_head_dim
        )
        latent = apply_rope_tail(
            self._block_latent(pair), cos_sin, self.rope_head_dim
        )
        return query, latent

    def correct_slot(
        self,
        hidden: Tensor,
        embeds: Tensor,
        query: Tensor,
        context_read: Tensor,
        block_latents: Tensor,
        slot: int,
        cos_sin: Tensor,
    ) -> Tensor:
        """Returns one slot's ``hidden`` with both correction terms.

        Args:
            hidden: ``[batch, hidden]`` the slot's hidden states.
            embeds: ``[batch, hidden]`` the previous token's embeddings.
            query: ``[batch, heads, head_dim]`` the slot's roped query,
                the one the context read read with.
            context_read: ``[batch, heads, head_dim]`` the csa2 context
                read for this slot.
            block_latents: ``[batch * (slot + 1), head_dim]`` every
                request's block latents gathered so far, request-major.
            slot: Which block slot this call corrects.
            cos_sin: The slot's rope table, the one ``query`` roped with.
        """
        pair = self._pair(hidden, embeds)
        block_read = self._gated_block_read(query, block_latents, pair, slot)
        read = F.cast(context_read, DType.float32) + block_read
        # The reference inverse-ropes the combined read before the
        # output projection, as the backbone does at its own tail.
        read = apply_rope_tail(read, cos_sin, self.rope_head_dim, inverse=True)
        flat = F.reshape(read, [read.shape[0], self.num_heads * self.head_dim])
        attentive = self.wo_b(self.wo_a(flat.cast(self.wo_a.weight.dtype)))
        return hidden + self(pair) + attentive


class V41DFlyStage(MHCDrafterStage[V41DFlyWindow]):
    """One drafter layer's body: the dfly attention and the drafter MoE.

    Each sublayer sits between one fused mHC boundary, the trunk layer
    body's schedule over the drafter's sublayers, as the DSpark stage's
    does. The attention takes its rows pre-built and derives the block
    positions from the window's explicit anchor, so the stage's attention
    carries no positions argument.
    """

    attn: V41DFlyAttention
    ffn: DSparkMoE

    def __init__(
        self,
        config: DeepseekV41Config,
        plan: V41DFlyPlan,
        info: LayerInfo,
        mesh: DeviceMesh,
        *,
        rope: RopeParams,
        data_parallel: bool = False,
    ) -> None:
        super().__init__(config, info, mesh)
        self.attn = V41DFlyAttention(
            config,
            info,
            mesh,
            rope=rope,
            width=plan.block_size,
            data_parallel=data_parallel,
        )
        # DSparkMoE's routed experts are whole on every rank, so the stage
        # needs no reduce; splitting experts would need one here.
        self.ffn = DSparkMoE(
            config,
            mesh,
            data_parallel=data_parallel,
            shared_expert=BF16SharedExpert(
                config.hidden_size,
                config.moe_intermediate_size,
                mesh=mesh,
                swiglu_limit=config.swiglu_limit,
                data_parallel=data_parallel,
            ),
        )

    def attend(
        self, x: Tensor, window: V41DFlyWindow, positions: Tensor | None = None
    ) -> Tensor:
        """Runs the dfly attention over the block's pre-built rows."""
        del positions
        return self.attn(x, window)


class V41DFlyDrafter(Module[..., Tensor]):
    """The V4.1 DFly2 drafter: three MoE layers, no indexer.

    ``embed_tokens`` and ``lm_head`` are the target's; the proposer
    supplies them. Each layer stores its block rows into the paired
    target layer's window slots and attends over the mixed index rows
    built from that layer's captured selection. The fusion and the
    SwiGLU term of the correction are the shared module's own, and the
    drafter's block ids ride the MoE gate's own routing, so the forward
    takes no block ids.
    """

    def __init__(
        self,
        config: DeepseekV41Config,
        dfly: V41DFlyConfig,
        plan: V41DFlyPlan,
        mesh: DeviceMesh,
        *,
        rope: RopeParams,
        data_parallel_degree: int = 1,
    ) -> None:
        super().__init__()
        if not config.raw_checkpoint_weights:
            raise ValueError(
                "the V4.1 dfly drafter loads checkpoint-spelled leaves"
                " only, so the target config must set"
                " raw_checkpoint_weights"
            )
        self.config = config
        self.mesh = mesh
        # TP1 per rank under data parallelism: the stage weights
        # replicate and every rank drafts its own replica's rows.
        self.data_parallel_degree = data_parallel_degree
        self.width = plan.block_size
        self.mask_token_id = plan.mask_token_id
        self.kv_layers = plan.kv_layers
        self.comp_layer = plan.comp_layer
        # Every drafter layer takes this regime, so one table serves the head.
        self.rope = rope_for_layer(_dfly_layer_info(config, 0), rope)
        with default_dtype(dfly.dense_dtype):
            self.layers = ModuleList(
                [
                    V41DFlyStage(
                        config,
                        plan,
                        _dfly_layer_info(config, i),
                        mesh,
                        rope=rope,
                        data_parallel=data_parallel_degree > 1,
                    )
                    for i in range(plan.num_hidden_layers)
                ]
            )
            self.final_norm = RMSNorm(
                config.hidden_size,
                config.rms_norm_eps,
                multiply_before_cast=True,
            )
            self.mtp_fusion = MTPFusion(
                hidden_size=config.hidden_size,
                rms_norm_eps=config.rms_norm_eps,
                norm_factory=partial(RMSNorm, multiply_before_cast=True),
            )
            self.hidden_correction = V41DFlyCorrection(
                config, dfly, plan, rope=rope
            )

    def forward(
        self,
        embeds: Tensor,
        selections: Sequence[Tensor],
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        anchor: Tensor,
    ) -> Tensor:
        """Returns the final-normalized ``[batch * width, hidden]`` states.

        Every position the drafter computes (each block row's index rows,
        the rows' store slots and their correction rope) derives from
        ``anchor``; the window leaf's ``cache_lengths`` is never read.

        Args:
            embeds: ``[batch * width, hidden]`` block embeddings, slot
                0 already fused.
            selections: One captured selection per drafter layer,
                ``[batch, k]`` raw closing positions, ``-1`` for none.
            swa: The target's window leaf.
            comp: The target's compressed leaf.
            anchor: ``[batch]`` int tokens each request committed before
                the block.
        """
        if self.data_parallel_degree > 1:
            # Each replica's rows are its own: the rule-less builder
            # rebuilds per rank over that rank's weight shards.
            def _body(
                drafter: V41DFlyDrafter,
                e: Tensor,
                s: PagedCacheValues,
                c: PagedCacheValues,
                a: Tensor,
                *sels: Tensor,
            ) -> Tensor:
                return drafter._forward_stages(
                    drafter.layers, e, drafter._windows(sels, s, c, a)
                )

            return _on_each_device(
                self.mesh,
                _body,
                self,
                embeds,
                swa,
                comp,
                anchor,
                *selections,
                mapping=embeds.mapping,
            )
        return self._forward_stages(
            self.layers,
            embeds,
            self._windows(selections, swa, comp, anchor),
        )

    def _windows(
        self,
        selections: Sequence[Tensor],
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        anchor: Tensor,
    ) -> list[V41DFlyWindow]:
        """Each layer's mixed rows over the target's two leaves."""
        anchor = F.cast(anchor, DType.int32).reshape([-1])
        return [
            V41DFlyWindow(
                swa=swa,
                comp=comp,
                anchor=anchor,
                rows=draft_index_rows(
                    selections[i],
                    swa,
                    comp,
                    anchor,
                    window_layer=self.kv_layers[i],
                    comp_layer=self.comp_layer,
                    width=self.width,
                ),
                layer=self.kv_layers[i],
            )
            for i in range(len(self.layers))
        ]

    def _forward_stages(
        self,
        stages: ModuleList[V41DFlyStage],
        h: Tensor,
        windows: list[V41DFlyWindow],
    ) -> Tensor:
        """The stage stack over one device's already-embedded rows."""
        return self.final_norm(run_mhc_stages(stages, h, windows))

    def head(
        self,
        block_hs: Tensor,
        accepted: Accepted,
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        corr_rows: Tensor,
        anchor: Tensor,
        *,
        embed: Callable[[TensorValue], Tensor],
        draw: Callable[
            [Tensor, int], TensorValue | tuple[TensorValue, TensorValue]
        ],
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        """Drafts the block's tokens one corrected slot at a time.

        The shared serial head drives the loop; this method supplies its
        correct hook: the slot's latent joins the block read's stack, the
        correction's query ropes at the slot's absolute position, and the
        context read runs through the target's csa2 attention over the
        context rows built for the slot. The csa2 and the block read have no
        sharding rules, so under data parallelism both run once per
        rank over that rank's rows.

        Args:
            block_hs: ``[batch * width, hidden]`` the drafter's states.
            accepted: The accept's verdict; its committed tokens pair
                with the anchor slot's state.
            swa: The target's window leaf.
            comp: The target's compressed leaf.
            corr_rows: ``[batch * width, 640]`` the context rows the
                correction reads, in the documented order.
            anchor: The anchor :meth:`forward` took.
            embed: The target's embedding; slot ``k`` corrects with the
                embedding of the token picked at ``k - 1``.
            draw: Picks each slot's token per request from the corrected
                rows, every request on one device. A draw that scores
                returns its own scores beside the ids.
        """
        correction = self.hidden_correction
        row_width = MAX_COMPRESSED + WINDOW_ENTRIES
        batch = accepted.next_tokens.shape[0]
        if self.data_parallel_degree > 1:
            # Each replica owns its rows: a whole-tensor rebind would
            # assert the global batch on every rank.
            rows_mapping = DeviceMapping(self.mesh, (Sharded(0),))
        else:
            corr_rows = F.rebind(corr_rows, [batch * self.width, row_width])
            rows_mapping = DeviceMapping.replicated(self.mesh)
        context = _on_each_device(
            self.mesh, _kernel_rows_op, corr_rows, mapping=rows_mapping
        )
        rows = F.reshape(context, [batch, self.width, row_width])
        if self.data_parallel_degree > 1:
            # Each replica's lengths are Unknown-placed, which admits
            # no rule-based cast, so the positions build per shard.
            positions = Tensor.from_shard_values(
                [F.cast(shard, DType.int32) for shard in anchor.local_shards],
                DeviceMapping(self.mesh, (Sharded(0),)),
            )
        else:
            positions = F.cast(anchor, DType.int32)
        flat_positions = positions.reshape([-1])

        def rope_table(slot: int) -> Tensor:
            return self.rope.cos_sin(flat_positions + slot)

        def prepare(states: Tensor, accepted: Accepted) -> list[Tensor]:
            # The block read's slot-0 latent: the anchor state paired
            # with the committed token's embedding, roped at the
            # anchor's own position.
            return [
                correction.anchor_latent(
                    states[:, 0], embed(accepted.next_tokens), rope_table(0)
                )
            ]

        def correct(
            latents: object, hidden: Tensor, embeds: Tensor, slot: int
        ) -> Tensor:
            assert isinstance(latents, list)
            cos_sin = rope_table(slot)
            query, latent = correction.slot_query(hidden, embeds, cos_sin)
            latents.append(latent)
            block_latents = F.reshape(
                F.stack(latents, axis=1), [-1, correction.head_dim]
            )
            rows_slot = rows[:, slot]

            def body(
                corr: V41DFlyCorrection,
                st: Tensor,
                e: Tensor,
                q: Tensor,
                r: Tensor,
                lat: Tensor,
                table: Tensor,
                s: PagedCacheValues,
                c: PagedCacheValues,
            ) -> Tensor:
                read = _csa2_attend_op(
                    q,
                    r,
                    F.cast(corr.attn_sink, DType.float32),
                    s.kv_blocks,
                    c.kv_blocks,
                    scale=corr.scale,
                    window_stride=s.page_stride,
                    comp_stride=c.page_stride,
                    compressed_rows=MAX_COMPRESSED,
                )
                return corr.correct_slot(
                    st,
                    e,
                    q,
                    read.rebind_mapping(q.mapping),
                    lat,
                    slot,
                    table,
                )

            if self.data_parallel_degree > 1:
                return _on_each_device(
                    self.mesh,
                    body,
                    correction,
                    hidden,
                    embeds,
                    query,
                    rows_slot,
                    block_latents,
                    cos_sin,
                    swa,
                    comp,
                    mapping=hidden.mapping,
                )
            read = _csa2_attend_op(
                query,
                rows_slot,
                F.cast(correction.attn_sink, DType.float32),
                swa.kv_blocks,
                comp.kv_blocks,
                scale=correction.scale,
                window_stride=swa.page_stride,
                comp_stride=comp.page_stride,
                compressed_rows=MAX_COMPRESSED,
            )
            return correction.correct_slot(
                hidden,
                embeds,
                query,
                read.rebind_mapping(query.mapping),
                block_latents,
                slot,
                cos_sin,
            )

        return serial_block_head(
            block_hs=block_hs,
            accepted=accepted,
            prepare=prepare,
            correct=correct,
            embed=embed,
            draw=draw,
            block_size=self.width,
        )

    @property
    def hc_mult(self) -> int:
        """The streams the drafter's mHC sites mix."""
        return self.config.hc_mult


def _dfly_layer_info(config: DeepseekV41Config, layer_idx: int) -> LayerInfo:
    """One drafter layer's resolved facts: compressed, no Engram.

    The drafter's schedule is ratio-1, so its rope is the compressed
    regime the checkpoint pins; its attention takes rows pre-built, so
    no indexer or compressor is resolved.
    """
    regime, theta, factor = _rope_regime(config, 1)
    return LayerInfo(
        layer_id=layer_idx,
        dspark_stage=None,
        compress_ratio=1,
        vllm_layer_type="c1a",
        attention_mode=_attention_mode(1, False, False),
        kv_source_layer_id=None,
        index_source_layer_id=None,
        candidate_role="none",
        side="decoder",
        has_engram=False,
        swa_only=False,
        rope_regime=regime,
        rope_theta=theta,
        rope_yarn_factor=factor,
        has_indexer=False,
        indexer_topk=None,
    )
