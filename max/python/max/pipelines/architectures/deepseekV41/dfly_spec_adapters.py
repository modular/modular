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
"""The DFly2 block pairing for DeepSeek-V4.1-Flash.

The verify is the trunk's own, capturing the paired layers' selections
for a block batch through the selection tap; this module's proposer
gathers each selection at its request's last committed row, embeds the
block with the trunk's embedding and drives the drafter and its serial
head. The drafter holds no cache of its own, so the proposer writes no
context KV and the block's rows name the target's own leaves.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from max import functional as F
from max.dtype import DType
from max.graph import TensorValue
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheInputsPerDevice, MultiKVCacheParams
from max.nn.kv_cache import PagedCacheValues as UpstreamPagedCacheValues
from max.nn.outputs import TapSpec
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    DraftSampler,
    local_row_offsets,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.dfly import (
    DFlyProposer,
    MTPFusion,
    ReplicaDraw,
    capturing_taps,
    head_free_score,
    scored_draw,
    source_rows,
)
from max.pipelines.speculative.spec_target import (
    NORMALIZED_FINAL_TAP,
    TrunkRun,
    require_tap,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Sharded, Unknown

from .deepseekV41 import Batch, DeepseekV41
from .dfly import V41DFlyConfig, V41DFlyDrafter, draft_context_rows
from .layers.block import _on_each_device
from .selection_tap import paired_layers
from .spec_adapters import (
    ADAPTER as TRUNK_ADAPTER,
)
from .spec_adapters import TrunkBlockTarget

__all__ = [
    "ADAPTER",
    "DFLY_ADAPTER",
    "DFlyDeepseekV41Proposer",
    "DeepseekV41DFlyBlockTarget",
    "V41DFlyTaps",
    "block_proposer",
    "verify",
]


@dataclass(frozen=True)
class V41DFlyTaps:
    """What a DFly2 block reads off the verify.

    ``states`` holds the trunk's final normalized rows, one per device;
    ``selections`` holds each paired layer's captured selection, per
    device, in drafter layer order. Under decoder replay the layers from
    the replay start on run on each request's kept rows only, so
    ``row_offsets`` bounds the rows ``states`` holds and ``kept`` says
    which selections are cut to them.
    """

    states: list[Tensor]
    selections: list[list[Tensor]]
    row_offsets: list[Tensor]
    """Each device's offsets of the trunk's output rows."""
    kept: tuple[bool, ...]
    """Per paired layer, whether its selection holds the kept rows."""


def _fused_block(
    fusion: MTPFusion, embeds: Tensor, states: Tensor, source: Tensor
) -> Tensor:
    """The block's embeddings, slot 0 fused with the target's state.

    The trunk's final normalized row at each request's last committed row
    fuses into the anchor slot, as the drafter's ``mtp_fusion`` does. The
    fusion rides the mesh, so each rank's call runs against its own
    weight shards.
    """
    hidden = F.gather(states, source, axis=0)
    first = fusion(embeds[:, 0], hidden)
    fused = F.concat([first.unsqueeze(1), embeds[:, 1:]], axis=1)
    return F.reshape(
        fused, [embeds.shape[0] * embeds.shape[1], embeds.shape[-1]]
    )


def frame_source_rows(
    frame: Tensor, merged: Tensor, anchor: Tensor, pre: Tensor
) -> Tensor:
    """Returns each request's last committed row among ``frame``'s rows.

    Decoder replay keeps a suffix of each request's merged rows, so the
    row sits as far before its request's end in ``frame`` as in the
    merged window. With ``frame`` the merged window this is
    :func:`source_rows`.

    Args:
        frame: ``[batch + 1]`` offsets of the rows the gathered tensor
            holds.
        merged: ``[batch + 1]`` offsets of the merged window.
        anchor: ``[batch]`` the block cache's length, past the tokens
            this step commits.
        pre: ``[batch]`` the verify's cache lengths, before this step.
    """
    batch = anchor.shape[0]
    ends = F.rebind(frame[1:], [batch]).cast(DType.int64)
    merged_ends = F.rebind(merged[1:], [batch]).cast(DType.int64)
    return source_rows(merged, anchor, pre) + (ends - merged_ends)


@dataclass(frozen=True)
class _DFlyTrunkRun(TrunkRun):
    """A trunk run that also holds the paired selections and output offsets."""

    selections: list[list[Tensor]] = field(default_factory=list)
    row_offsets: list[Tensor] = field(default_factory=list)


class DeepseekV41DFlyBlockTarget(TrunkBlockTarget[V41DFlyTaps]):
    """Verifies with the trunk, capturing the paired layers' selections.

    The trunk run is the DSpark target's own; the difference is what it
    returns. Each paired layer's top-k selection is captured through the
    selection tap, and the trunk's final normalized rows join them per
    device, the layout the drafter's per-rank body takes.
    """

    def __init__(
        self,
        target: DeepseekV41,
        kv_params: MultiKVCacheParams,
        dfly: V41DFlyConfig,
    ) -> None:
        super().__init__(target, kv_params)
        self._layers = paired_layers(target.layers, dfly.target_kv_layers)
        start = target.decoder_start
        self._kept = tuple(
            start is not None and layer.layer_id >= start
            for layer in self._layers
        )

    def run_trunk(self, batch: Batch) -> TrunkRun:
        """Runs the trunk once, capturing the paired layers' selections."""
        target = self.target
        with capturing_taps(self._layers) as captured:
            stream, pre = target.embed_stream(batch)
            # The dfly pairing reads the selections, not the DSpark stage
            # rows, so the trunk runs with no tap set.
            stream, pre, _ = target.run_trunk(batch, stream, pre, ())
        rows: list[Tensor] = []
        for layer in self._layers:
            calls = captured[layer]
            assert len(calls) == 1, (
                "a block verify captures one selection per paired layer,"
                f" got {len(calls)} for layer {layer.layer_id}"
            )
            rows.append(calls[0])
        selections = (
            [
                [row.local_shards[rank] for row in rows]
                for rank in range(target.dp)
            ]
            if target.dp > 1
            else [rows]
        )
        offsets = batch.row_offsets
        return _DFlyTrunkRun(
            stream=stream,
            pre=pre,
            selections=selections,
            row_offsets=list(offsets.local_shards)
            if target.dp > 1
            else [offsets],
        )

    def hidden_payload(self, hidden: Tensor, run: TrunkRun) -> V41DFlyTaps:
        """Names the trunk's final rows and each paired selection."""
        states = list(hidden.local_shards) if self.target.dp > 1 else [hidden]
        assert isinstance(run, _DFlyTrunkRun)
        return V41DFlyTaps(
            states=states,
            selections=run.selections,
            row_offsets=run.row_offsets,
            kept=self._kept,
        )


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> DeepseekV41DFlyBlockTarget:
    """Returns the verify of a DeepSeek-V4.1 trunk, capturing selections.

    Raises:
        ValueError: If the draft config carries no dfly plan or the tap is
            incompatible with the expected tap.
    """
    del target_config
    dfly = getattr(draft_config, "dfly", None)
    if not isinstance(dfly, V41DFlyConfig):
        raise ValueError(
            "the DFly2 pairing needs the draft config's dfly plan, which"
            " the drafter entry sets"
        )
    # A direct DFly2 pairing names no DSpark layers and takes the paired layers.
    trunk_layers = tuple(draft_config.target_layer_ids)
    if trunk_layers or tap != NORMALIZED_FINAL_TAP:
        require_tap(
            tap,
            layers=trunk_layers or tuple(dfly.target_kv_layers),
            final_norm=False,
            per_device=True,
            message=(
                "A DeepSeek-V4.1 target verifies only for block drafts, which"
                " read selected layers."
            ),
        )
    assert isinstance(target, DeepseekV41)
    return DeepseekV41DFlyBlockTarget(target, target.kv_params, dfly)


@dataclass
class _BlockState:
    """The block's per-step state the driver threads through the step."""

    taps: V41DFlyTaps
    """The verify's taps for this block."""
    swa: PagedCacheValues | None = None
    """The target's window leaf, built by the block forward."""
    comp: PagedCacheValues | None = None
    """The target's compressed leaf, built by the block forward."""
    rows: Tensor | None = None
    """The correction's mixed rows, built by the block forward."""


class DFlyDeepseekV41Proposer(DFlyProposer[V41DFlyDrafter, DeepseekV41]):
    """The DFly2 block: the trunk's embedding and head, the drafter.

    The bonus slot does not draft; mask slot ``k`` drafts the token at
    ``anchor + k`` from its corrected hidden state and the token before
    it. The correction's context read runs through the trunk's own csa2
    attention over the context rows, the window ending at the anchor's
    predecessor.

    Under data parallelism the block's rows shard per replica and the
    drafter's stages run per rank. The embedding and the head stay whole,
    so the proposer embeds the full replicated batch, cuts each rank's
    span back out, and draws from the joined logits on the lead.
    """

    def __init__(self, draft: V41DFlyDrafter, target: DeepseekV41) -> None:
        super().__init__(draft, target)
        self.mesh = target.mesh
        self.dp = target.dp

    @property
    def _comp_key(self) -> str:
        """The compressed leaf the drafter's layers read."""
        return f"c{self.draft.config.compress_ratios[0]}a"

    def materialize(
        self,
        batch: object,
        target_hidden: object,
        ctx_kv: list[UpstreamPagedCacheValues],
    ) -> _BlockState:
        """Returns the block state, the verify's taps.

        The drafter's layers share the trunk's leaves, which the verify
        wrote, so there is no context KV to write.
        """
        del batch, ctx_kv
        assert isinstance(target_hidden, V41DFlyTaps)
        return _BlockState(target_hidden)

    def embed_block(
        self, batch: BlockBatch, block_ids: TensorValue
    ) -> list[TensorValue]:
        """Hands the ids through; the drafter embeds them itself."""
        del batch
        return [block_ids]

    def _correction_rows(
        self,
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        selection: Tensor,
        anchor: Tensor,
    ) -> Tensor:
        """The last paired layer's context rows, the correction's read."""
        return draft_context_rows(
            selection,
            swa,
            comp,
            anchor,
            window_layer=self.draft.kv_layers[-1],
            comp_layer=self.draft.comp_layer,
            width=self.block_size,
        )

    def forward_block(
        self,
        batch: BlockBatch,
        embeds: list[TensorValue],
        offsets: list[TensorValue],
        block_kv: list[UpstreamPagedCacheValues],
        state: object = None,
    ) -> Tensor:
        """Runs the drafter over the block; returns its hidden states.

        ``block_kv``'s cache length is each request's anchor, past the
        tokens this step commits. Each drafter layer reads its paired
        target layer's captured selection, gathered at the request's last
        committed row. The correction's context rows, the last paired
        layer's mixed rows, ride the state to the head.
        """
        del offsets
        assert isinstance(state, _BlockState)
        taps = state.taps
        target = self.target
        hidden_size = target.config.hidden_size
        comp_kv = []
        for record in batch.passthrough_kv[self._comp_key]:
            assert isinstance(record, KVCacheInputsPerDevice)
            comp_kv.append(record)
        if self.dp == 1:
            swa = PagedCacheValues.from_upstream(
                block_kv, DeviceMapping.replicated(self.mesh)
            )
            comp = PagedCacheValues.from_upstream(
                comp_kv,
                DeviceMapping.replicated(self.mesh),
            )
            anchor = swa.cache_lengths
            # The driver broadcasts the merged offsets once per device, so
            # every rank reads its own copy rather than device 0's.
            merged = Tensor.from_shard_values(
                batch.merged_offsets_per_dev,
                DeviceMapping.replicated(self.mesh),
            )
            pre = PagedCacheValues.from_upstream(
                batch.kv_collections, DeviceMapping.replicated(self.mesh)
            ).cache_lengths
            source = frame_source_rows(taps.row_offsets[0], merged, anchor, pre)
            gathered = [
                F.gather(
                    selection,
                    source if kept else source_rows(merged, anchor, pre),
                    axis=0,
                )
                for selection, kept in zip(
                    taps.selections[0], taps.kept, strict=True
                )
            ]
            corr_rows = self._correction_rows(swa, comp, gathered[-1], anchor)
            ids = F.distributed_broadcast(as_tensors(embeds[0]), self.mesh)
            embedded = target.embed(
                F.reshape(ids, [anchor.shape[0], self.block_size])
            )
            block = _fused_block(
                self.draft.mtp_fusion,
                embedded,
                taps.states[0],
                source,
            )
        else:
            if batch.data_parallel_splits is None:
                raise ValueError(
                    "a data-parallel block batch must carry"
                    " data_parallel_splits"
                )
            splits = as_tensors(batch.data_parallel_splits)
            row_sharded = DeviceMapping(self.mesh, (Sharded(0),))
            swa = PagedCacheValues.from_upstream(
                block_kv, DeviceMapping(self.mesh, (Unknown(),))
            )
            comp = PagedCacheValues.from_upstream(
                comp_kv,
                DeviceMapping(self.mesh, (Unknown(),)),
            )
            # Each device's captured selection, gathered at its last
            # committed row in that device's local row space.
            local_offsets = F.functional(local_row_offsets)
            per_device: list[list[Tensor]] = []
            sources: list[Tensor] = []
            for device, replica in enumerate(batch.replica_of):
                offsets_dev = as_tensors(batch.merged_offsets_per_dev[device])
                local = local_offsets(
                    offsets_dev,
                    splits,
                    replica,
                    f"dfly_merged_offsets_{device}",
                )
                anchor_dev = swa.cache_lengths.local_shards[device]
                pre_dev = as_tensors(batch.kv_collections[device].cache_lengths)
                source = frame_source_rows(
                    taps.row_offsets[device], local, anchor_dev, pre_dev
                )
                per_device.append(
                    [
                        F.gather(
                            selection,
                            source
                            if kept
                            else source_rows(local, anchor_dev, pre_dev),
                            axis=0,
                        )
                        for selection, kept in zip(
                            taps.selections[device], taps.kept, strict=True
                        )
                    ]
                )
                sources.append(source)
            gathered = [
                Tensor.from_shard_values(
                    [per_device[device][layer] for device in range(self.dp)],
                    row_sharded,
                )
                for layer in range(len(self.draft.layers))
            ]

            def _rows(
                sel: Tensor, s: PagedCacheValues, c: PagedCacheValues
            ) -> Tensor:
                return self._correction_rows(s, c, sel, s.cache_lengths)

            # The mixed index list has no sharding rules, so the
            # correction's rows build per rank, the drafter's own idiom.
            corr_rows = _on_each_device(
                self.mesh, _rows, gathered[-1], swa, comp, mapping=row_sharded
            )
            # Vocab-sharded over the replica axis: embed the full batch
            # once, then cut each rank's span back out.
            ids = F.distributed_broadcast(as_tensors(embeds[0]), self.mesh)
            full = target.embed(ids)
            per_rank: list[Tensor] = []
            for device in range(self.dp):
                start = splits[device] * self.block_size
                end = splits[device + 1] * self.block_size
                rows = F.slice_tensor(
                    full.local_shards[device],
                    [(slice(start, end), f"dfly_block_rows_{device}")],
                )
                batch_size = swa.cache_lengths.local_shards[device].shape[0]
                rows = F.rebind(
                    rows, [batch_size * self.block_size, hidden_size]
                )
                per_rank.append(
                    F.reshape(rows, [batch_size, self.block_size, hidden_size])
                )
            block = _on_each_device(
                self.mesh,
                _fused_block,
                self.draft.mtp_fusion,
                Tensor.from_shard_values(per_rank, row_sharded),
                Tensor.from_shard_values(taps.states, row_sharded),
                Tensor.from_shard_values(sources, row_sharded),
                mapping=row_sharded,
            )
        state.swa, state.comp, state.rows = swa, comp, corr_rows
        return self.draft.forward(block, gathered, swa, comp, swa.cache_lengths)

    def head(
        self,
        batch: BlockBatch,
        block_hs: Tensor,
        accepted: Accepted,
        sampler: DraftSampler,
        state: object = None,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        """Drafts the block's tokens one corrected slot at a time.

        With :attr:`confidence_outputs` the drafts come back beside one
        head-free score per drafted slot, for a per-row verify.
        """
        assert isinstance(state, _BlockState)
        swa = state.swa
        comp = state.comp
        corr_rows = state.rows
        if swa is None or comp is None or corr_rows is None:
            raise ValueError(
                "the DFly2 proposer drafts only after its block forward"
            )
        if self.dp == 1:

            def embed(ids: TensorValue) -> Tensor:
                # The ids arrive from the sampler on the lead device; the
                # trunk's vocab-sharded embed gathers on the mesh.
                return self.target.embed(
                    F.distributed_broadcast(as_tensors(ids), self.mesh)
                )

        else:
            if batch.data_parallel_splits is None:
                raise ValueError(
                    "a data-parallel block batch must carry"
                    " data_parallel_splits"
                )
            splits = as_tensors(batch.data_parallel_splits)
            row_sharded = DeviceMapping(self.mesh, (Sharded(0),))

            def embed(ids: TensorValue) -> Tensor:
                hidden = self.target.embed(
                    F.distributed_broadcast(as_tensors(ids), self.mesh)
                )
                shards = [
                    F.slice_tensor(
                        shard,
                        [
                            (
                                slice(splits[rank], splits[rank + 1]),
                                f"dfly_head_rows_{rank}",
                            )
                        ],
                    )
                    for rank, shard in enumerate(hidden.local_shards)
                ]
                return Tensor.from_shard_values(shards, row_sharded)

        head = partial(
            self.draft.head,
            as_tensors(block_hs),
            accepted,
            swa,
            comp,
            corr_rows,
            swa.cache_lengths,
            embed=embed,
        )
        # One head-free score per drafted slot, read off the pick's logits.
        score = head_free_score if self.confidence_outputs else None

        def logits(corrected: Tensor) -> TensorValue:
            return TensorValue(self.target.logits_all_rows(corrected))

        draw = scored_draw(logits, sampler, score)

        if self.dp == 1:
            return head(draw=draw)
        # Each replica draws and scores its own rows; the ids and the scores
        # join.
        replica_draw = ReplicaDraw(
            sampler,
            batch,
            self.target.head.weight,
            accepted.next_tokens.shape[0],
            score=score,
        )
        drafts = head(draw=replica_draw)
        replica_draw.adopt_distributions()
        return drafts


def block_proposer(
    verify: Any,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> DFlyDeepseekV41Proposer:
    """Returns the DFly2 proposer, on the verify's trunk."""
    del draft_config
    assert isinstance(verify, DeepseekV41DFlyBlockTarget)
    assert isinstance(draft, V41DFlyDrafter)
    proposer = DFlyDeepseekV41Proposer(draft, verify.target)
    proposer.confidence_outputs = speculative.per_row_verify
    return proposer


DFLY_ADAPTER = replace(
    TRUNK_ADAPTER,
    verify=verify,
    block_proposer=block_proposer,
    per_row_verify_methods=frozenset({"dfly"}),
)

# The registered adapter: the DSpark trunk's, with DFly2 as a method. It
# lives here because this module depends on the trunk's.
ADAPTER = replace(TRUNK_ADAPTER, by_method={"dfly": DFLY_ADAPTER})
