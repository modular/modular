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
"""The DFly2 block proposer for GLM-5.3-Flash.

The verify is the target adapter's own, which taps the paired sparse
layers' selections for a block batch; this module's proposer reads the
taps at each request's last committed row, builds the drafter's rows
and drives the drafter and the shared serial head. The drafter holds
no cache of its own, so the proposer writes no context KV and the
block's rows name the target's own cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferValue, TensorValue, ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.nn.legacy.layer import Module
from max.pipelines.lib.data_parallel import (
    is_data_parallel,
    replica_mapping,
    replica_rows_mapping,
)
from max.pipelines.lib.output_tail import no_norm
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    BlockProposer,
    DraftSampler,
    block_kv_with_dispatch,
    local_row_offsets,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.dfly import (
    DFlyProposer,
    ReplicaDraw,
    flatten_requests,
    gather_source_selections,
    head_free_score,
    on_replicas,
    replica_rows,
    requests_of,
    resolve_block_rows,
    scored_draw,
    serial_block_head,
    source_rows,
)
from max.pipelines.speculative.spec_adapters import VerifyFn
from max.pipelines.speculative.spec_adapters.target_adapter import TargetAdapter
from max.pipelines.speculative.spec_target import DistributedVerify
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping

from .dfly import Glm5NextDFlyCorrection, Glm5NextDFlyDrafter
from .glm5_next import Glm5NextTextModel, replicate
from .logits import project_to_logits
from .spec_adapters import Glm5NextDFlyTaps, check, verify
from .spec_state import Glm5NextSpecState
from .state_cache import MLA_CACHE_KEY

__all__ = ["ADAPTER"]


@dataclass
class _BlockState:
    """The block's per-step state the driver threads through the step."""

    taps: Glm5NextDFlyTaps
    """The verify's taps for this block."""
    context: Tensor | None = None
    """The correction's context keys, host graphs only."""
    rows: Tensor | None = None
    """The context rows the correction's attentive read masks."""
    kv: PagedCacheValues | None = None
    """The paired layer's cache at the correction's one-row width."""
    layer_idx: Tensor | None = None
    """The paired layer's slot in that cache."""
    freqs_cis: Tensor | None = None
    """The target's zero rope table."""
    row_offsets: Tensor | None = None
    """One query row per request, as the fused read wants them."""
    requests: Tensor | None = None
    """One entry per request of each replica, data-parallel graphs only."""


class Glm5NextDFlyProposer(
    DFlyProposer[Glm5NextDFlyDrafter, Glm5NextTextModel]
):
    """The DFly2 block: the target's embedding, head and drafter."""

    def __init__(
        self, draft: Glm5NextDFlyDrafter, target: Glm5NextTextModel
    ) -> None:
        super().__init__(draft, target)
        mesh = target.mesh
        assert mesh is not None
        self.mesh = mesh
        self.data_parallel = is_data_parallel(mesh)
        # The fused read is a GPU op; a host mesh reads the gathered keys.
        self.host = any(device.is_host for device in mesh.devices)
        self.index_topk = draft.index_topk
        self.page_size = draft.page_size

    def materialize(
        self,
        batch: object,
        target_hidden: object,
        ctx_kv: list[KVCacheInputsPerDevice[TensorValue, BufferValue]],
    ) -> _BlockState:
        """Returns the block state the driver threads through this step."""
        del batch, ctx_kv
        assert isinstance(target_hidden, Glm5NextDFlyTaps)
        return _BlockState(target_hidden)

    def embed_block(
        self, batch: BlockBatch, block_ids: TensorValue
    ) -> list[TensorValue]:
        """Embeds ``block_ids`` with the target's embedding.

        Under data parallelism each device keeps its replica's rows.
        """
        embedded = self.target.embed_tokens(
            replicate(Tensor.from_graph_value(block_ids), self.mesh)
        )
        shards = [TensorValue(shard) for shard in embedded.local_shards]
        if self.data_parallel:
            return replica_rows(shards, batch, self.block_size, "dfly_embed")
        return shards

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
        tokens this step commits.
        """
        assert isinstance(state, _BlockState)
        taps = state.taps
        if self.data_parallel:
            return self._forward_replica_blocks(
                batch, embeds, offsets, block_kv, state, taps
            )
        w = self.block_size
        replicated = DeviceMapping.replicated(self.mesh)
        kv = PagedCacheValues.from_upstream(
            block_kv_with_dispatch(block_kv, w),
            replicated,
        )
        # The anchor for arithmetic stays plain, off the
        # upstream block KV (the hy_v4 form); the replicated
        # kv below serves only the latent readers.
        anchor = block_kv[0].cache_lengths
        batch_size = anchor.shape[0]
        hidden_size = self.target.config.hidden_size

        # Each request's captured selection, gathered at its last
        # committed row, then one per drafter layer: layer ``i`` reads
        # its paired target layer's selection.
        source = source_rows(
            Tensor.from_graph_value(batch.merged_offsets),
            Tensor.from_graph_value(anchor),
            Tensor.from_graph_value(batch.kv_collections[0].cache_lengths),
        )
        # One tensor per layer, never a stack: a layer's slice of a stack
        # can start off the 32-byte alignment the row math loads at.
        target_selections = [
            replicate(
                F.gather(Tensor.from_graph_value(selection[0]), source, axis=0),
                self.mesh,
            )
            for selection in taps.selections
        ]

        # The shards are already per device; wrapping them keeps every
        # device on its own copy, where a device-0 read plus a scatter
        # would merge the capture sequences under device graph capture.
        block = Tensor.from_shard_values(embeds, replicated)
        block = F.rebind(block, [batch_size * w, hidden_size]).reshape(
            [batch_size, w, hidden_size]
        )
        first = self.draft.mtp_fusion(
            block[:, 0], self._source_hidden(taps, source)
        )
        block = F.concat([first.unsqueeze(1), block[:, 1:]], axis=1)
        # The correction's context rows: the source layer's selection
        # alone, no block slots (vLLM's acorr reads context rows only).
        selection_rows = resolve_block_rows(
            target_selections[self.draft.source_layer],
            kv,
            batch=batch_size,
            page_size=self.page_size,
        ).cast(DType.int32)
        state.rows = self._padded_context_rows(selection_rows)
        state.context = (
            self._context_keys(kv, state.rows) if self.host else None
        )
        # The fused read issues one query row per request and stores a
        # dummy row at the block's first uncommitted slot.
        self._bind_fused_read(
            state,
            block_kv,
            replicated,
            block.dtype,
            F.range(
                0,
                batch_size + 1,
                out_dim=batch_size + 1,
                dtype=DType.uint32,
                device=replicated,
            ),
        )

        return self.draft(
            block.reshape([-1, hidden_size]),
            target_selections,
            kv,
            state.freqs_cis,
            Tensor.from_shard_values(offsets, replicated),
        )

    def _forward_replica_blocks(
        self,
        batch: BlockBatch,
        embeds: list[TensorValue],
        offsets: list[TensorValue],
        block_kv: list[KVCacheInputsPerDevice[TensorValue, BufferValue]],
        state: _BlockState,
        taps: Glm5NextDFlyTaps,
    ) -> Tensor:
        """Runs the drafter over each replica's own requests.

        Every device holds its replica's rows, cache and selections, so the
        source rows and the block rows are cut per device, in the replica's
        local frame, and the drafter runs on the rows' replica placement.
        """
        w = self.block_size
        mesh = self.mesh
        rows = replica_rows_mapping(mesh)
        splits = batch.data_parallel_splits
        assert splits is not None
        kv = PagedCacheValues.from_upstream(
            block_kv_with_dispatch(block_kv, w), replica_mapping(mesh)
        )

        # Each device's source rows and per-layer selections, gathered at
        # its replica's last committed rows.
        gathered: list[list[Tensor]] = []
        sources: list[Tensor] = []
        for i, replica in enumerate(batch.replica_of):
            local = Tensor.from_graph_value(
                local_row_offsets(
                    batch.merged_offsets_per_dev[i],
                    splits,
                    replica,
                    f"dfly_merged_split_{i}",
                )
            )
            anchor = Tensor.from_graph_value(block_kv[i].cache_lengths)
            pre = Tensor.from_graph_value(batch.kv_collections[i].cache_lengths)
            gathered.append(
                [
                    gather_source_selections(
                        local,
                        anchor,
                        pre,
                        Tensor.from_graph_value(selection[replica]),
                    )
                    for selection in taps.selections
                ]
            )
            sources.append(
                F.gather(
                    Tensor.from_graph_value(taps.hidden[i]),
                    source_rows(local, anchor, pre),
                    axis=0,
                )
            )
        # One tensor per layer, as on the tensor-parallel path.
        target_selections = [
            Tensor.from_shard_values([layers[j] for layers in gathered], rows)
            for j in range(len(taps.selections))
        ]

        anchors = Tensor.from_shard_values(
            [kv_i.cache_lengths for kv_i in block_kv], rows
        )
        state.requests = anchors
        block = requests_of(Tensor.from_shard_values(embeds, rows), anchors, w)
        first = self.draft.mtp_fusion(
            block[:, 0], Tensor.from_shard_values(sources, rows)
        )
        block = F.concat([first.unsqueeze(1), block[:, 1:]], axis=1)

        selection_rows = on_replicas(
            lambda local_kv, selection: resolve_block_rows(
                selection,
                local_kv,
                batch=selection.shape[0],
                page_size=self.page_size,
            ),
            kv,
            target_selections[self.draft.source_layer],
        ).cast(DType.int32)
        state.rows = self._padded_context_rows(selection_rows)
        state.context = None
        self._bind_fused_read(
            state,
            block_kv,
            replica_mapping(mesh),
            block.dtype,
            Tensor.from_shard_values(
                [
                    Tensor.from_graph_value(
                        ops.range(
                            0,
                            kv_i.cache_lengths.shape[0] + 1,
                            out_dim=f"dfly_row_offsets_{i}",
                            dtype=DType.uint32,
                            device=kv_i.cache_lengths.device,
                        )
                    )
                    for i, kv_i in enumerate(block_kv)
                ],
                rows,
            ),
        )

        return self.draft(
            flatten_requests(block),
            target_selections,
            kv,
            state.freqs_cis,
            Tensor.from_shard_values(offsets, rows),
        )

    def _padded_context_rows(self, selection_rows: Tensor) -> Tensor:
        """Pads the selection's rows to the sparse row width with ``-1``."""
        pad = self.index_topk - int(selection_rows.shape[1])
        assert pad >= 0, "the sparse row cannot be narrower than the selection"
        if self.data_parallel:
            fill = F.broadcast_to(
                F.full_like(selection_rows[:, :1], -1),
                [selection_rows.shape[0], pad],
            )
        else:
            fill = F.full(
                [selection_rows.shape[0], pad],
                -1,
                dtype=DType.int32,
                device=selection_rows.mesh,
            )
        return F.concat([selection_rows, fill], axis=1)

    def _bind_fused_read(
        self,
        state: _BlockState,
        block_kv: list[KVCacheInputsPerDevice[TensorValue, BufferValue]],
        kv_mapping: DeviceMapping,
        dtype: DType,
        row_offsets: Tensor,
    ) -> None:
        """Fills the state the fused context read takes."""
        state.kv = PagedCacheValues.from_upstream(
            block_kv_with_dispatch(block_kv, 1), kv_mapping
        )
        state.layer_idx = F.constant(
            self.draft.context_layer, DType.uint32, device=CPU()
        )
        state.freqs_cis = self.target.rope.freqs_cis.cast(dtype).to(
            DeviceMapping.replicated(self.mesh)
        )
        state.row_offsets = row_offsets

    def head(
        self,
        batch: BlockBatch,
        block_hs: Tensor,
        accepted: Accepted,
        sampler: DraftSampler,
        state: object = None,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        """Drafts the block's tokens one corrected slot at a time.

        The shared serial head drives the loop; the state hooks carry
        the correction's per-slot block latents, beside the per-request
        context keys and rows the block forward built. Under data
        parallelism the loop runs on each replica's rows, and each
        replica draws its own tokens; only the picked ids span the batch,
        and a scored head joins their scores beside them.
        """
        assert isinstance(state, _BlockState)
        correction = self.draft.hidden_correction
        assert isinstance(correction, Glm5NextDFlyCorrection)
        keys = state.context
        rows = state.rows
        if rows is None:
            raise ValueError(
                "the DFly2 proposer drafts only after its block forward"
            )
        if not self.data_parallel:
            n = accepted.next_tokens.shape[0]
            # The context rows are per request, shared by every slot: the
            # selection names committed context only, so no block band.
            rows = F.rebind(rows, [n, rows.shape[1]])
            if keys is not None:
                keys = F.rebind(keys, [n, keys.shape[1], keys.shape[2]])
        latents: list[Tensor] = []
        # One confidence score per drafted slot, on the logits the draw reads.
        score = head_free_score if self.confidence_outputs else None

        def prepare(states: Tensor, accepted: Accepted) -> list[Tensor]:
            pair = correction._pair(
                states[:, 0],
                self._embed(batch, accepted.next_tokens, state.requests),
            )
            latents.append(correction._block_latent(pair))
            return latents

        def correct(
            slot_latents: object,
            hidden: Tensor,
            embeds: Tensor,
            slot: int,
        ) -> Tensor:
            assert isinstance(slot_latents, list)
            pair = correction._pair(hidden, embeds)
            slot_latents.append(correction._block_latent(pair))
            stacked = F.stack(slot_latents, axis=1)
            block_latents = (
                flatten_requests(stacked)
                if self.data_parallel
                else stacked.reshape([-1, correction.kv_lora_rank])
            )
            query = correction._query(pair)
            if self.host:
                assert keys is not None
                context_read = correction.read_context_host(query, keys, rows)
            else:
                assert state.kv is not None
                assert state.layer_idx is not None
                assert state.freqs_cis is not None
                assert state.row_offsets is not None
                context_read = correction.read_context_fused(
                    query,
                    state.kv,
                    self.target.config.mla_kv_params,
                    state.layer_idx,
                    state.freqs_cis,
                    state.row_offsets,
                    rows,
                )
            return correction.correct_slot(
                hidden,
                pair,
                query,
                context_read,
                block_latents,
                slot,
            )

        def embed(ids: TensorValue) -> Tensor:
            return self._embed(batch, ids, state.requests)

        draw = scored_draw(self._logits, sampler, score)

        if not self.data_parallel:
            return serial_block_head(
                block_hs=block_hs,
                accepted=accepted,
                prepare=prepare,
                correct=correct,
                embed=embed,
                draw=draw,
                block_size=self.block_size,
            )
        replica_draw = ReplicaDraw(
            sampler,
            batch,
            self.target.lm_head.weight,
            accepted.next_tokens.shape[0],
            score=score,
        )
        drafts = serial_block_head(
            block_hs=block_hs,
            accepted=accepted,
            prepare=prepare,
            correct=correct,
            embed=embed,
            draw=replica_draw,
            block_size=self.block_size,
            replica_requests=state.requests,
        )
        replica_draw.adopt_distributions()
        return drafts

    def _context_keys(self, kv: PagedCacheValues, rows: Tensor) -> Tensor:
        """The paired layer's latents at ``rows``, ``[rows, topk, head]``.

        The blocks tensor is ``[pages, 1, layers, page_size, 1, head]``;
        a physical row ``page * page_size + offset`` addresses one row
        of this pool, the frame the row builder and the correction
        share. The gather reads only the rows the selection names, so
        no op touches the whole pool: a whole-pool reshape would fault
        on the boot warmup's partially backed arena. The gather runs
        per device: the latent is replicated across TP ranks, and each
        device's correction reads its own copy.
        """
        blocks = kv.kv_blocks
        page_size = self.page_size
        layer = self.draft.context_layer
        # A -1 row entry reads row zero and its logits are masked
        # downstream, so no upper bound is needed.
        safe = F.max(rows, 0).cast(DType.int64)
        index = F.stack(
            [
                safe // page_size,
                F.zeros_like(safe),
                F.full_like(safe, layer),
                safe % page_size,
                F.zeros_like(safe),
            ],
            axis=-1,
        )
        return F.gather_nd(blocks, index)

    def _source_hidden(self, taps: Glm5NextDFlyTaps, source: Tensor) -> Tensor:
        """The target's final normalized state at each source row."""
        hidden = Tensor.from_shard_values(
            taps.hidden, DeviceMapping.replicated(self.mesh)
        )
        # The source goes on the mesh before the gather, so
        # the gather runs distributed-at-distributed (the
        # hy_v4 _on_mesh form).
        return F.gather(hidden, replicate(source, self.mesh), axis=0)

    def _embed(
        self, batch: BlockBatch, ids: TensorValue, requests: Tensor | None
    ) -> Tensor:
        embedded = self.target.embed_tokens(
            replicate(Tensor.from_graph_value(ids), self.mesh)
        )
        if not self.data_parallel:
            return embedded
        # The picked tokens span the batch; each replica keeps its own.
        assert requests is not None
        kept = replica_rows(
            [TensorValue(shard) for shard in embedded.local_shards],
            batch,
            1,
            "dfly_slot_embed",
        )
        return Tensor.from_shard_values(
            [
                ops.rebind(rows, [TensorValue(count).shape[0], rows.shape[1]])
                for rows, count in zip(kept, requests.local_shards, strict=True)
            ],
            replica_rows_mapping(self.mesh),
        )

    def _logits(self, h: Tensor) -> TensorValue:
        # The drafter's forward already applied its final_norm, so the
        # head runs on normalized rows (vLLM: final_norm once, lm_head only).
        return TensorValue(
            project_to_logits(
                h,
                no_norm,
                self.target.lm_head,
                self.target.config.vocab_size,
                None,
            )
        )


def block_proposer(
    verify: VerifyFn,
    draft: Module,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> BlockProposer[Glm5NextDFlyTaps, Tensor]:
    """Returns the DFly2 proposer, on the verify's target."""
    del draft_config
    assert isinstance(verify, DistributedVerify)
    (state,) = verify.args
    assert isinstance(state, Glm5NextSpecState)
    assert isinstance(draft, Glm5NextDFlyDrafter)
    proposer = Glm5NextDFlyProposer(draft, state.language_model)
    # The per-row export's gate: the driver refuses a proposer that
    # declares no confidence outputs.
    proposer.confidence_outputs = speculative.per_row_verify
    return proposer


ADAPTER = TargetAdapter(
    primary_kv=MLA_CACHE_KEY,
    verify=verify,
    check=check,
    block_proposer=block_proposer,
    # The DFly2 block driver verifies a per-row prefix of K drafts on the
    # pipeline artifact path.
    per_row_verify_methods=frozenset({"dfly"}),
)
