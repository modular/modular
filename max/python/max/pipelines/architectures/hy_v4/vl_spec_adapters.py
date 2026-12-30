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
"""How spec decoding calls Hy4 VL, and how its DFly2 drafter proposes.

The verify runs the target over the merged window and keeps every row's
final normalized hidden state, M-RoPE position and the top-k of the
drafter's index layers. The block then reads them at each request's last
committed row, as vLLM's ``source_row`` does. The drafter attends in the
target's own MLA cache, so it writes no context KV.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from max import functional as F
from max import tree
from max.driver import Buffer, Device
from max.dtype import DType
from max.graph import BufferType, BufferValue, TensorType, TensorValue, ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.nn.legacy.graph_groups import MRoPEPositions
from max.nn.outputs import TapSpec
from max.pipelines.context import TextContext
from max.pipelines.lib.output_tail import TapRecorder, unified_tail
from max.pipelines.lib.role_contracts import VisionInputs
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    BlockProposer,
    DraftSampler,
    block_kv_with_dispatch,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.dfly import (
    DFlyProposer,
    head_free_score,
    serial_corrected_head,
)
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.merged_positions import (
    per_row_merged_positions,
)
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
    verify_lengths,
)
from max.pipelines.speculative.spec_target import (
    TapBlockTarget,
    TrunkRun,
    Verified,
    require_tap,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh

from .batch_processor import context_positions
from .decoder import HYV4VLDecoder
from .dfly import HYV4DFlyDrafter
from .hy_v4 import HYV4TextModel
from .model_config import HYV4VLConfig
from .spec_adapters import (
    INDEXER_TARGET_KV,
    PRIMARY_KV,
    _batch_context_length,
    _caches,
    _first_device,
    _on_mesh,
    _per_device,
    _replicated,
)

__all__ = ["ADAPTER"]

POSITION_IDS = "position_ids"
"""The key of a driver batch's ``extra`` that holds the merged window's
``[3, rows]`` M-RoPE positions."""


@dataclass(frozen=True)
class DFlyTaps:
    """What the drafter reads off the verify, for every merged row."""

    hidden: Tensor
    """``[rows, hidden]`` final normalized hidden states."""
    topk: Tensor
    """``[layers, rows, index_topk]`` int32 physical cache rows, one top-k
    per drafter layer."""
    positions: Tensor
    """``[3, rows]`` M-RoPE positions."""


def _trunk_positions(batch: BlockBatch, mesh: DeviceMesh) -> Tensor:
    """Binds the staged M-RoPE positions onto the merged window's rows."""
    staged = ops.rebind(
        batch.extra[POSITION_IDS], [3, batch.merged_tokens.shape[0]]
    )
    if batch.verify_lengths is None:
        return _on_mesh(staged, mesh)
    # A per-row merge keeps each row's own ``k_r`` drafts, so the uniform
    # window's positions move onto each row's merged span.
    return _on_mesh(
        per_row_merged_positions(
            staged, batch.input_row_offsets, batch.merged_offsets
        ),
        mesh,
    )


class HYV4VLBlockTarget(
    TapBlockTarget[
        DFlyTaps,
        SequentialBatch | BlockBatch,
        Tensor,
        TrunkRun[Tensor, Tensor, tuple[list[Tensor], Tensor]],
    ]
):
    """Runs the Hy4 VL target over the merged window and its image rows.

    Returns the logits of each request's verify rows — its prefix, or the
    fixed tail — on the first device, and the :class:`DFlyTaps` of every
    row.
    """

    # The attention blocks take the batch's context length.
    takes_distributed_inputs = True

    def __init__(
        self, target: HYV4TextModel, topk_layers: Sequence[int]
    ) -> None:
        self.target = target
        self.topk_layers = tuple(topk_layers)

    def __call__(
        self, batch: SequentialBatch | BlockBatch
    ) -> Verified[DFlyTaps]:
        """Runs the target over the batch to score the drafts."""
        assert isinstance(batch, BlockBatch)
        run = self.run_trunk(batch)
        hidden = self.target.head(run.stream)
        tail = unified_tail(
            hidden,
            verify_rows(
                run.pre,
                Tensor.from_graph_value(batch.return_n_logits),
                # A per-row verify scores each row's own prefix of drafts.
                lengths=as_tensors(batch.verify_lengths),
                broadcast_range=True,
            ),
            TapRecorder(()),
            self.target.logits_head(collapsed=True),
        )
        return Verified(
            logits=TensorValue(tail.logits),
            hidden=self.hidden_payload(hidden, run),
        )

    def run_trunk(
        self, batch: SequentialBatch | BlockBatch
    ) -> TrunkRun[Tensor, Tensor, tuple[list[Tensor], Tensor]]:
        """Runs the tapped trunk pass; returns its stream and inputs."""
        assert isinstance(batch, BlockBatch)
        mesh = self.target.embed_tokens.weight.mesh
        tokens = _on_mesh(batch.merged_tokens, mesh)
        offsets = _replicated(batch.merged_offsets_per_dev, mesh)
        positions = _trunk_positions(batch, mesh)
        mla, indexer = _caches(
            batch.kv_collections,
            # The passthrough field's union is wider than the paged leaves
            # the indexer cache stores; the cast names the leaf type the
            # _caches call above reads.
            cast(
                "list[KVCacheInputsPerDevice[Any, Any]]",
                batch.passthrough_kv[INDEXER_TARGET_KV],
            ),
            tokens.mapping,
        )
        streams, topk = self.target.tapped_streams(
            tokens,
            mla,
            indexer,
            offsets,
            _batch_context_length(batch),
            positions,
            # The scatter indices address the merged window: on a fixed-width verify
            # step Mach moves them past the drafts of the rows ahead, it keeps images off
            # a per-row verify step, and the Python engine verifies no drafts on a step
            # with images.
            VisionInputs(
                embeddings=_replicated(batch.vision_embeddings, mesh),
                scatter_indices=_replicated(batch.vision_scatter_indices, mesh),
            ),
            topk_layers=self.topk_layers,
        )
        return TrunkRun(stream=streams, pre=offsets, taps=(topk, positions))

    def hidden_payload(
        self,
        hidden: Tensor,
        run: TrunkRun[Tensor, Tensor, tuple[list[Tensor], Tensor]],
    ) -> DFlyTaps:
        """Names the taps the block reads: states, top-k and positions."""
        assert run.taps is not None
        topk, positions = run.taps
        return DFlyTaps(hidden, F.stack(topk), positions)


class HYV4DFlyProposer(DFlyProposer[HYV4DFlyDrafter, HYV4TextModel]):
    """The DFly2 block: the target's embedding and head, the drafter's layers.

    The bonus slot does not draft; mask slot ``k`` drafts the token at
    ``anchor + k`` from its corrected hidden state and the token before it.
    The base owns the taps-as-state contract; the drafter call and the
    correction stay this model's.
    """

    def __init__(self, draft: HYV4DFlyDrafter, target: HYV4TextModel) -> None:
        super().__init__(draft, target)
        self.mesh = target.embed_tokens.weight.mesh

    def embed_block(
        self, batch: BlockBatch, block_ids: TensorValue
    ) -> list[TensorValue]:
        """Embeds ``block_ids`` with the target's embedding, per device."""
        del batch
        return _per_device(
            self.target.embed_tokens(_on_mesh(block_ids, self.mesh))
        )

    def forward_block(
        self,
        batch: BlockBatch,
        embeds: list[TensorValue],
        offsets: list[TensorValue],
        block_kv: list[KVCacheInputsPerDevice[TensorValue, BufferValue]],
        state: object = None,
    ) -> Tensor:
        """Runs the drafter over the block; returns its hidden states.

        ``block_kv``'s cache length is each request's anchor, past the
        tokens this step commits. ``state`` is the verify's taps, as
        the base's ``materialize`` returned them.
        """
        assert isinstance(state, DFlyTaps)
        taps = state
        w = self.block_size
        # The last committed row of each request's merged window.
        anchor = block_kv[0].cache_lengths
        committed = anchor - ops.rebind(
            batch.kv_collections[0].cache_lengths, anchor.shape
        )
        starts = ops.rebind(batch.merged_offsets[:-1], anchor.shape)
        source = _on_mesh((starts + committed - 1).cast(DType.int64), self.mesh)

        hidden = F.gather(taps.hidden, source, axis=0)
        batch_size, hidden_size = hidden.shape
        steps = F.range(1, w + 1, dtype=DType.int64, device=self.mesh)
        # The drafter's layer subgraph takes named dims only.
        positions = F.rebind(
            (
                F.gather(taps.positions, source, axis=1).unsqueeze(-1) + steps
            ).reshape([3, -1]),
            [3, "dfly_block_rows"],
        )
        block = F.rebind(
            _replicated(embeds, self.mesh), [batch_size * w, hidden_size]
        ).reshape([batch_size, w, hidden_size])
        first = self.draft.mtp_fusion(block[:, 0], hidden)
        block = F.concat([first.unsqueeze(1), block[:, 1:]], axis=1)
        return self.draft(
            block.reshape([-1, hidden_size]),
            F.gather(taps.topk, source, axis=1),
            PagedCacheValues.from_upstream(
                block_kv_with_dispatch(block_kv, w), hidden.mapping
            ),
            self.target.rope.freqs_cis.to(self.mesh),
            positions,
            _replicated(offsets, self.mesh),
            _batch_context_length(batch),
        )

    def head(
        self,
        batch: BlockBatch,
        block_hs: Tensor,
        accepted: Accepted,
        sampler: DraftSampler,
        state: object = None,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        """Drafts the block's tokens one corrected slot at a time.

        A per-row verify also reads one score per drafted slot, to pick
        each row's prefix; the plain verify returns the tokens alone.
        """
        del batch, state

        def embed(ids: TensorValue) -> Tensor:
            return self.target.embed_tokens(_on_mesh(ids, self.mesh))

        def first_device_logits(h: Tensor) -> TensorValue:
            return _first_device(self.target.logits(h))

        return serial_corrected_head(
            block_hs=block_hs,
            accepted=accepted,
            sampler=sampler,
            correct=self.draft.hidden_correction.correct,
            embed=embed,
            logits=first_device_logits,
            block_size=self.block_size,
            score=head_free_score if self.confidence_outputs else None,
        )


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> HYV4VLBlockTarget:
    """Returns the verify, tapping the top-k of the drafter's index layers."""
    del target_config
    assert isinstance(target, HYV4VLDecoder)
    assert isinstance(draft_config, HYV4VLConfig)
    require_tap(
        tap,
        layers=(-1,),
        final_norm=True,
        per_device=True,
        message=(
            "A Hy4 VL target verifies only for drafts that read its last"
            " normalized layer."
        ),
    )
    return HYV4VLBlockTarget(
        target.language_model, draft_config.dfly.target_index_layer
    )


def block_proposer(
    verify: Any, draft: Any, draft_config: Any, speculative: SpeculativeConfig
) -> BlockProposer[DFlyTaps, Tensor]:
    """Returns the DFly2 proposer, on the verify's target."""
    del draft_config
    assert isinstance(verify, HYV4VLBlockTarget)
    assert isinstance(draft, HYV4DFlyDrafter)
    proposer = HYV4DFlyProposer(draft, verify.target)
    # The per-row verify reads the block's slot scores to pick prefixes.
    proposer.confidence_outputs = speculative.per_row_verify
    return proposer


def _position_tree(target_config: Any) -> OrderedDict[str, object]:
    """Names the merged window's M-RoPE positions."""
    return OrderedDict(
        mrope=MRoPEPositions(
            position_ids=TensorType(
                DType.int64,
                shape=[3, "merged_total_seq_len"],
                device=target_config.devices[0],
            )
        )
    )


def _position_types(target_config: Any) -> list[TensorType | BufferType]:
    return tree.leaves(_position_tree(target_config))


def _position_extra(
    target_config: Any, trailing: Sequence[Any]
) -> dict[str, Any]:
    del target_config
    return {POSITION_IDS: trailing[0].tensor}


def _position_buffers(
    target_config: Any,
    contexts: Sequence[TextContext],
    devices: Sequence[Device],
) -> list[Buffer]:
    """Returns each request's positions over its tokens and its drafts."""
    merge = target_config.vision.spatial_merge_size
    positions = np.concatenate(
        [np.empty((3, 0), np.int64)]
        + [
            context_positions(ctx, merge, length)
            for ctx, length in zip(
                contexts, verify_lengths(contexts), strict=True
            )
        ],
        axis=1,
    )
    return [Buffer.from_numpy(positions).to(devices[0])]


ADAPTER = TargetAdapter(
    primary_kv=PRIMARY_KV,
    verify=verify,
    # Accepts strictly in thinking too, as Hy4's MTP pairing does.
    relaxed_thinking_acceptance=False,
    block_proposer=block_proposer,
    # The verify and the block read M-RoPE positions past the canonical
    # tail.
    trailing_input_types=_position_types,
    trailing_input_tree=_position_tree,
    extra=_position_extra,
    trailing_buffers=_position_buffers,
    # A prompt chunk is one more ragged row: attention routes per batch, the
    # block reads each row's last committed position, and the config refuses
    # data parallelism.
    verify_takes_prefill_rows=always_takes_prefill_rows,
    # A per-row verify picks each row's draft prefix; the merged extent the
    # width read needs has no other pin here.
    per_row_verify_methods=frozenset({"dfly"}),
    merged_rows_marker_methods=frozenset({"dfly"}),
)
