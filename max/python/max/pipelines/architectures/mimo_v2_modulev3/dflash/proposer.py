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
"""The DFlash drafter's block proposer, beside the target it reads.

The drafter embeds and projects through the target's embedding and head, so
its proposer reads a live target's module. Both run on ``Tensor`` values.
"""

from __future__ import annotations

from collections.abc import Sequence

from max import functional as F
from max.dtype import DType
from max.graph import TensorValue, ops
from max.nn.common_layers.lm_head import vocab_parallel_logits
from max.nn.common_layers.mesh_axis import DP
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.pipelines.speculative._tensor_compat import as_graph_values
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    DraftSampler,
    SampledDraftSampler,
    block_kv_with_dispatch,
    local_row_offsets,
)
from max.pipelines.speculative.draft_scores import draft_head_outputs
from max.pipelines.speculative.driver import TensorAdapter
from max.pipelines.speculative.spec_input_types import draft_probs_rows_name
from max.pipelines.speculative.unified_graph_ops import mask_padded_tail
from max.tensor import Tensor
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
)

from ..mimo_v2 import MiMoV2Decoder
from .module import DFlashMiMoV2

__all__ = ["DFlashMiMoV2Proposer"]

_Batch = BlockBatch[Tensor, Tensor, Tensor]
_Caches = list[KVCacheInputsPerDevice[Tensor, Tensor]]


class DFlashMiMoV2Proposer(TensorAdapter):
    """The DFlash block drafter, reusing the target's embedding and head.

    The block is always ``block_size`` wide, its trained width; the head
    reads the first ``num_speculative_tokens`` slots after the anchor.

    Under data parallelism each one-device replica holds the full drafter
    and drafts its own rows: the taps, the anchors and the block offsets
    arrive replica-local, and the head gathers the replicas' proposals back
    onto the whole batch -- the DSpark proposer's layout, over ModuleV3
    tensors.
    """

    samples_from_anchor = False
    supports_zero_draft_rows = False
    confidence_outputs = False
    """Set by the factory under a per-row verify, so head() returns the
    drafts beside their head-free scores."""
    per_replica_head = False
    """Set by the factory so each data-parallel replica draws its own rows
    on its own device."""
    per_replica_probs = False
    """Set by the factory so each replica's draft distributions stay on the
    device that drew them."""
    # The drafter's own lengths place its context, as they do in an engine
    # that sizes each group's claim separately.
    ctx_at_draft_cache_length = True

    def __init__(
        self,
        drafter: DFlashMiMoV2,
        target: MiMoV2Decoder,
        *,
        num_speculative_tokens: int,
        sampleable_vocab_size: int,
    ) -> None:
        self.drafter = drafter
        self.target = target
        self.block_size = drafter.config.block_size
        self.mask_token_id = drafter.config.mask_token_id
        self.num_speculative_tokens = num_speculative_tokens
        self.sampleable_vocab_size = sampleable_vocab_size
        self.mesh: DeviceMesh = target.norm.weight.mesh

    def materialize(
        self,
        batch: _Batch,
        target_hidden: list[Tensor],
        ctx_kv: _Caches,
    ) -> None:
        """Writes the context KV the drafter reads."""
        self.drafter.write_context(
            self._taps(target_hidden, batch),
            self._ctx_offsets(batch),
            as_graph_values(list(ctx_kv)),
        )

    def embed_block(self, batch: _Batch, block_ids: Tensor) -> list[Tensor]:
        """Embeds each block's anchor and returns the block embeddings."""
        # The mask slots take the drafter's trained embedding; only the
        # anchor is a token.
        anchors = block_ids.reshape((-1, self.block_size))[:, 0]
        # A broadcast over the mesh, not a GPU-to-GPU transfer, which
        # device graph capture cannot record.
        embeds = self.target.embed_tokens(self._replicate(anchors))
        if batch.data_parallel_degree > 1:
            embeds = self._replica_anchors(embeds, batch)
        block = self.drafter.block_embeddings(embeds)
        return [block.local_shards[d] for d in range(self.mesh.num_devices)]

    def forward_block(
        self,
        batch: _Batch,
        embeds: list[Tensor],
        offsets: list[Tensor],
        block_kv: _Caches,
    ) -> list[Tensor]:
        """Runs the drafter over one block and returns its hidden states."""
        if batch.data_parallel_degree > 1:
            # The driver already hands each replica's block rows and their
            # rebased offsets; the drafter runs them as one sharded batch.
            block_embeds = Tensor.from_shard_values(
                list(embeds), self._batch_mapping()
            )
            block_offsets = Tensor.from_shard_values(
                list(offsets), self._batch_mapping()
            )
        else:
            block_embeds = self._replicated(embeds)
            block_offsets = self._replicated(offsets)
        hidden = self.drafter.forward_block(
            block_embeds,
            block_kv_with_dispatch(
                as_graph_values(list(block_kv)), self.block_size
            ),
            block_offsets,
        )
        return [hidden.local_shards[d] for d in range(self.mesh.num_devices)]

    def head(
        self,
        batch: _Batch,
        block_hs: list[Tensor],
        accepted: Accepted,
        sampler: DraftSampler,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Samples each block's drafts from the drafter's hidden states.

        With scores declared, the drafts come back beside one head-free
        score per drafted slot, the top-token log-odds of the same masked
        logits the drafts were sampled from.
        """
        del accepted
        block, drafts = self.block_size, self.num_speculative_tokens
        hidden_size = self.drafter.config.hidden_size
        # Drop the anchor slot per shard, before the gather: it carries the
        # committed token, not a draft, so the gather moves only the rows
        # the head scores -- the generic `_drafted`'s order, a `block /
        # drafts`-share of the traffic.
        with ensure_context():

            def _drafted(h: TensorValue) -> TensorValue:
                rows = h.reshape((-1, block, hidden_size))
                return rows[:, 1 : 1 + drafts, :].reshape((-1, hidden_size))

            shards = [
                Tensor.from_graph_value(_drafted(TensorValue(h)))
                for h in block_hs
            ]
        if batch.data_parallel_degree > 1 and self.per_replica_head:
            return self._replica_head(batch, shards, sampler)
        if batch.data_parallel_degree > 1:
            # Each replica's drafted rows gather onto the whole batch, as
            # the verify logits do, so the head scores every row once.
            whole = F.allgather(
                Tensor.from_shard_values(shards, self._batch_mapping())
            )
        else:
            whole = self._replicated(shards)
        logits = self.target.draft_logits(whole)
        vocab = int(logits.shape[-1])
        # A padding id could never be accepted, so it would waste a slot.
        base = mask_padded_tail(
            TensorValue(logits.local_shards[0]),
            vocab,
            self.sampleable_vocab_size,
        )
        # The [batch, drafts, vocab] view the sampler reads is the same
        # tensor the scores read, so both see the masked tail.
        view = base.reshape([-1, drafts, vocab]).rebind(
            ["batch_size", drafts, vocab]
        )
        tokens = sampler.sample_all(view)
        return draft_head_outputs(
            Tensor.from_graph_value(tokens), view, self.confidence_outputs
        )

    def _replica_head(
        self, batch: _Batch, shards: list[Tensor], sampler: DraftSampler
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Samples each replica's drafted rows on its own device.

        The head split over every device hands each replica only its own
        rows' logits, so each replica draws its own drafts. The drafts, and
        their scores when declared, gather on device 0, and so do their
        distributions unless ``per_replica_probs`` keeps them where they
        were drawn.
        """
        drafts = self.num_speculative_tokens
        splits = batch.data_parallel_splits
        assert splits is not None
        replicas = range(batch.data_parallel_degree)
        rows = [draft_probs_rows_name(replica) for replica in replicas]
        mapping = self._batch_mapping()
        logits = vocab_parallel_logits(
            Tensor.from_shard_values(shards, mapping),
            self.target.lm_head.weight,
        )

        def select(value: TensorValue) -> list[TensorValue]:
            # ``[batch_size]`` on device 0 -> each replica's rows on its
            # device.
            whole = F.distributed_broadcast(
                Tensor.from_graph_value(value), self.mesh
            )
            return [
                as_graph_values(
                    F.rebind(
                        F.slice_tensor(
                            whole.local_shards[replica],
                            [
                                (
                                    slice(splits[replica], splits[replica + 1]),
                                    f"dflash_head_split_{replica}",
                                ),
                                ...,
                            ],
                        ),
                        [rows[replica]],
                    )
                )
                for replica in replicas
            ]

        def joined(values: Sequence[Tensor]) -> Tensor:
            # Every replica's rows on device 0, in replica order.
            return F.allgather(
                Tensor.from_shard_values(values, mapping)
            ).local_shards[0]

        samplers: Sequence[DraftSampler] = (
            sampler.split(select, rows)
            if isinstance(sampler, SampledDraftSampler)
            else [sampler] * len(rows)
        )
        vocab = int(logits[0].shape[-1])
        tokens: list[Tensor] = []
        scores: list[Tensor] = []
        for replica, (replica_logits, local) in enumerate(
            zip(logits, samplers, strict=True)
        ):
            # A padding id could never be accepted, so it would waste a slot.
            view = (
                mask_padded_tail(
                    TensorValue(replica_logits.cast(DType.float32)),
                    vocab,
                    self.sampleable_vocab_size,
                )
                .reshape([-1, drafts, vocab])
                .rebind([rows[replica], drafts, vocab])
            )
            drawn = draft_head_outputs(
                Tensor.from_graph_value(local.sample_all(view)),
                view,
                self.confidence_outputs,
            )
            if isinstance(drawn, tuple):
                tokens.append(drawn[0])
                scores.append(drawn[1])
            else:
                tokens.append(drawn)
        if isinstance(sampler, SampledDraftSampler):
            dists = [
                local.distributions()
                for local in samplers
                if isinstance(local, SampledDraftSampler)
            ]
            if self.per_replica_probs:
                sampler.adopt_replica_distributions(dists)
            else:
                sampler.adopt_distributions(
                    as_graph_values(
                        F.rebind(
                            joined([Tensor.from_graph_value(d) for d in dists]),
                            ["batch_size", drafts, vocab],
                        )
                    )
                )
        drafted = F.rebind(joined(tokens), ["batch_size", drafts])
        if not scores:
            return drafted
        return drafted, F.rebind(joined(scores), ["batch_size", drafts])

    def _batch_mapping(self) -> DeviceMapping:
        """The placement of a batch-sharded tensor on the drafter's mesh."""
        return DeviceMapping(
            self.mesh,
            tuple(
                Sharded(0) if name == DP else Replicated()
                for name in self.mesh.axis_names
            ),
        )

    def _ctx_offsets(self, batch: _Batch) -> Tensor:
        """The merged offsets: replicated, or rebased per replica."""
        if batch.data_parallel_degree == 1:
            return self._replicated(batch.merged_offsets_per_dev)
        splits = batch.data_parallel_splits
        assert splits is not None
        with ensure_context():
            bounds = TensorValue(splits)
            shards = [
                Tensor.from_graph_value(
                    local_row_offsets(
                        TensorValue(batch.merged_offsets_per_dev[i]),
                        bounds,
                        replica,
                        f"dflash_ctx_offset_split_{i}",
                    )
                )
                for i, replica in enumerate(batch.replica_of)
            ]
        return Tensor.from_shard_values(shards, self._batch_mapping())

    def _replica_anchors(self, embeds: Tensor, batch: _Batch) -> Tensor:
        """Each replica's anchor embeddings, sliced from the broadcast.

        Every device holds the whole batch after the broadcast; each replica
        keeps its own rows out of its copy, the split the DSpark drafter's
        embeds take under data parallelism.
        """
        splits = batch.data_parallel_splits
        assert splits is not None
        with ensure_context():
            bounds = TensorValue(splits)
            shards = [
                Tensor.from_graph_value(
                    ops.slice_tensor(
                        TensorValue(embeds.local_shards[i]),
                        [
                            (
                                slice(
                                    bounds[replica],
                                    bounds[replica + 1],
                                ),
                                f"dflash_anchor_split_{i}",
                            )
                        ],
                    )
                )
                for i, replica in enumerate(batch.replica_of)
            ]
        return Tensor.from_shard_values(shards, self._batch_mapping())

    def _taps(self, hidden: list[Tensor], batch: _Batch) -> list[Tensor]:
        """One tensor per tap, from the device-major copies.

        Replicated over tensor parallelism; under data parallelism each
        device's copy is its own replica's rows, so the taps shard over the
        batch axis instead.
        """
        n_devices = batch.n_devs
        per_device = len(hidden) // n_devices
        mapping = (
            self._batch_mapping()
            if batch.data_parallel_degree > 1
            else DeviceMapping.replicated(self.mesh)
        )
        return [
            Tensor.from_shard_values(
                [hidden[d * per_device + t] for d in range(n_devices)],
                mapping,
            )
            for t in range(per_device)
        ]

    def _replicated(self, values: list[Tensor]) -> Tensor:
        """One replicated tensor from each device's copy."""
        return Tensor.from_shard_values(
            list(values), DeviceMapping.replicated(self.mesh)
        )

    def _replicate(self, value: Tensor) -> Tensor:
        """Places a single-device tensor on every device of the mesh."""
        if self.mesh.num_devices > 1:
            return F.distributed_broadcast(value, self.mesh)
        return value.to(self.mesh)
