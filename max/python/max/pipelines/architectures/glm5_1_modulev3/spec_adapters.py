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
"""The GLM-5.x decoder's call, and its NextN layer's proposer.

Both run on ``Tensor`` values: the proposer is a
:class:`~max.pipelines.speculative.driver.TensorAdapter`, and the verify
converts its batch at its own boundary. The driver hands them ``Tensor``
values, one per device where it holds a list, and they build the distributed
tensors the modules take from those shards.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from max import functional as F
from max.dtype import DType
from max.graph import BufferType, DimLike, TensorType
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.lm_head import masked_logits, replica_scorer
from max.nn.common_layers.mesh_axis import DP
from max.nn.common_layers.multi_latent_attention import (
    MLAPrefillMetadata,
)
from max.nn.ep import init as ep_init
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.lib.data_parallel import (
    gather_last_tokens,
    replica_context_lengths,
    replica_mapping,
)
from max.pipelines.lib.output_tail import (
    finish_logits,
    gather_per_shard,
    gather_vocabulary,
)
from max.pipelines.lib.utils import split_replicated_batch
from max.pipelines.speculative._tensor_compat import (
    as_graph_values,
    as_tensors,
)
from max.pipelines.speculative.block_driver import (
    BlockBatch,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.draft_prefix import (
    merged_offsets_on_mesh,
    verify_rows,
)
from max.pipelines.speculative.driver import (
    CarryDimNames,
    DecodeKVSwap,
    DraftCache,
    DraftStepInput,
    Proposed,
    ReuseSpec,
    SequentialBatch,
    TensorAdapter,
    replica_size,
)
from max.pipelines.speculative.spec_adapters import (
    HISPARSE_INPUTS,
    STAGE_BOUNDARY,
)
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import (
    NORMALIZED_FINAL_TAP,
    Verified,
)
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
)

from .glm5_1 import Glm5_1Decoder
from .layers.prefill_context_parallel import (
    PrefillContextParallelStep,
    prefill_predicate,
)
from .layers.sparse_mla import Selection
from .model_config import sparse_selection_width
from .nextn import Glm5_1NextN
from .text_model import hisparse_inputs_from_values

if TYPE_CHECKING:
    from max.pipelines.speculative.driver import SequentialProposer
    from max.pipelines.speculative.spec_adapters import VerifyFn

__all__ = ["ADAPTER", "Glm5_1MTPProposer", "Glm5_1Target"]

_Batch = SequentialBatch[Tensor, Tensor, Tensor]

PRIMARY_KV = "mla"

_INDEXER_KV = "indexer"
"""The target's indexer cache, which the driver passes through."""

_DRAFT_INDEXER_KV = "draft_indexer"
"""The NextN layer's own indexer cache, which the driver passes through."""


def _replicate(tokens: Tensor, mesh: DeviceMesh) -> Tensor:
    if mesh.num_devices > 1:
        return F.distributed_broadcast(tokens, mesh)
    # The broadcast collective needs signal buffers, which only a
    # multi-device graph has. Onto one device, replicating is a placement.
    return tokens.to(mesh)


def _kv_mapping(mesh: DeviceMesh, data_parallel_degree: int) -> DeviceMapping:
    """The placement of the paged caches.

    Tensor-parallel devices all store the same latent cache; data-parallel
    replicas serve different requests, so theirs vary.
    """
    if data_parallel_degree == 1:
        return DeviceMapping.replicated(mesh)
    return replica_mapping(mesh)


def _replica_rows(mesh: DeviceMesh) -> DeviceMapping:
    """The placement of a tensor holding each replica's own rows."""
    return DeviceMapping(
        mesh,
        tuple(
            Sharded(0) if name == DP else Replicated()
            for name in mesh.axis_names
        ),
    )


def _context_lengths(batch: _Batch, mesh: DeviceMesh) -> Tensor:
    """The host cache-length bound the MLA prefill plan reads.

    Under data parallelism each replica's batch has its own longest context,
    placed as the decoder places it
    (:func:`~max.pipelines.lib.data_parallel.replica_context_lengths`).
    """
    if batch.data_parallel_degree == 1:
        return batch.batch_context_lengths[0]
    return replica_context_lengths(batch.batch_context_lengths, mesh)


def _replica_live_ends(batch: _Batch) -> Tensor | None:
    """The merged live ends a per-row verify gathers back from, if any.

    Only a data-parallel merge anchors replicas and parks filler behind a
    row's live end; one replica's merge compacts, so its span ends serve.
    """
    if batch.verify_lengths is None or batch.data_parallel_degree == 1:
        return None
    assert batch.merged_live_ends is not None
    return as_tensors(batch.merged_live_ends)


def _verify_rows(
    batch: _Batch,
    offsets: Tensor,
    mesh: DeviceMesh,
    name: str,
    local_offsets: Tensor | None = None,
) -> Tensor:
    """Returns the rows a verify scores, one frame per replica under DP.

    ``offsets`` is the whole batch's, in the frame the live ends are in.
    ``local_offsets`` are each replica's own, which a step without per-row
    counts builds its frames from.
    """
    splits = None
    if batch.data_parallel_degree > 1:
        assert batch.distributed is not None
        splits = batch.distributed.data_parallel_splits
    return verify_rows(
        offsets,
        batch.return_n_logits,
        lengths=(
            None
            if batch.verify_lengths is None
            else as_tensors(batch.verify_lengths)
        ),
        live_ends=_replica_live_ends(batch),
        splits=splits,
        degree=batch.data_parallel_degree,
        mesh=mesh,
        name=name,
        local_offsets=local_offsets,
        broadcast_range=True,
    )


class Glm5_1Target:
    """The GLM-5.x decoder's verify, and its output layout.

    Verification reads the verify rows' logits and every token's normalized
    hidden state.
    """

    takes_distributed_inputs = True

    def __init__(self, target: Glm5_1Decoder) -> None:
        self.target = target

    def __call__(self, batch: SequentialBatch | BlockBatch) -> Verified[Any]:
        """Verifies the batch's drafts against the target."""
        # Only the NextN layer drafts for this target, a token a step.
        assert isinstance(batch, SequentialBatch)
        verified: Verified[Any] = as_graph_values(
            self._verify(as_tensors(batch))
        )
        return verified

    def _verify(self, batch: _Batch) -> Verified[list[Tensor], Tensor]:
        language_model = self.target.language_model
        mesh = language_model.mesh
        assert mesh is not None
        kv_mapping = _kv_mapping(mesh, batch.data_parallel_degree)

        assert self.target.ep_config is None or batch.ep_inputs is not None
        ep = ep_init.flat_buffers(
            self.target.ep_config, batch.ep_inputs or (), mesh
        )

        data_parallel_splits: Tensor | None = None
        merged_offsets_i64: Tensor | None = None
        if batch.data_parallel_degree > 1:
            assert batch.distributed is not None
            data_parallel_splits = batch.distributed.data_parallel_splits
            merged_offsets_i64 = F.cast(
                batch.distributed.host_merged_offsets, DType.int64
            )

        # Only the target reads the HiSparse tables. The fused graph runs
        # every target forward -- a context step's rows ride the verify's
        # merged batch -- while the NextN draft's latent and indexer stay
        # fully resident, so its proposer never sees them.
        hisparse = (
            hisparse_inputs_from_values(
                self.target.config, batch.extra[HISPARSE_INPUTS]
            )
            if HISPARSE_INPUTS in batch.extra
            else None
        )
        offsets = merged_offsets_on_mesh(batch.merged_offsets_per_dev, mesh)
        run = language_model.trunk(
            batch.merged_tokens,
            PagedCacheValues.from_upstream(batch.kv_collections, kv_mapping),
            PagedCacheValues.from_upstream(
                batch.passthrough_kv[_INDEXER_KV], kv_mapping
            ),
            # Under data parallelism the trunk splits the offsets over its
            # replicas.
            offsets,
            _context_lengths(batch, mesh),
            data_parallel_splits,
            merged_offsets_i64,
            ep,
            hisparse,
            # A later pipeline stage starts from the previous stage's hidden
            # states over the merged window instead of embedding its tokens.
            boundary=batch.extra.get(STAGE_BOUNDARY),
        )
        assert run.hand_off is None, (
            "the fused MTP graph needs a last-stage target"
        )
        # Without per-row counts a data-parallel replica builds its frame
        # from the trunk's local offsets.
        tail = language_model.tail(
            run.h,
            _verify_rows(
                batch,
                offsets,
                mesh,
                "verify_rows_flat",
                local_offsets=run.row_offsets,
            ),
            run.row_offsets,
        )
        (hidden,) = tail.hidden_states
        # Under data parallelism each device's shard is its replica's rows,
        # the layout the proposer's step 0 reads. A data-parallel tail also
        # hands each replica's logits on its first device.
        if batch.data_parallel_degree > 1:
            replica_logits = list(tail.replica_logits)
            assert len(replica_logits) == batch.data_parallel_degree
            return Verified(
                logits=replica_logits[0],
                replica_logits=replica_logits,
                hidden=list(hidden.local_shards),
            )
        return Verified(logits=tail.logits, hidden=list(hidden.local_shards))


class Glm5_1MTPProposer(TensorAdapter):
    """The sparse NextN layer, sharing the target's embedding and head.

    It embeds with the target's ``embed_tokens`` and projects with the
    target's ``lm_head`` after its own ``shared_head_norm``.
    """

    decode_swaps: tuple[DecodeKVSwap, ...] = (
        DecodeKVSwap.MAX_PROMPT_LENGTH_ONE,
        DecodeKVSwap.DRAFT_ATTENTION_DISPATCH_METADATA,
        DecodeKVSwap.DRAFT_MLA_NUM_PARTITIONS,
    )
    passthrough_decode_swaps: tuple[str, ...] = ()
    draft_cache = DraftCache.OWN
    split_prefix = "mtp"
    carry_dim_names = CarryDimNames(prefix="mtp_step", per_device=True)
    step_hidden_tap = TapSpec((-1,), rows=LogitRows.ALL, per_device=True)
    uses_thinking_phase = True
    supports_zero_draft_rows = False
    reads_verify_lengths = True
    takes_distributed_inputs = True

    def __init__(self, draft: Glm5_1NextN, target: Glm5_1Decoder) -> None:
        self.draft = draft
        self.language_model = target.language_model
        mesh = self.language_model.mesh
        assert mesh is not None
        self.mesh = mesh
        self.hidden_dim: DimLike = draft.config.hidden_size
        config = draft.config
        # Under decode context parallelism every draft step runs its own
        # indexer instead of reusing step 0's selection: the lagged reuse
        # measurably lowers acceptance there (2.7 accepted tokens per step
        # against 3.5 at TP8, K = 5), while each step's own selection, which
        # also sees the drafts before it, recovers most of it (3.3).
        self.reuse: ReuseSpec | None = (
            None
            if config.decode_context_parallel_degree > 1
            else ReuseSpec(
                dim=sparse_selection_width(
                    config.mla_kv_params, config.index_topk
                ),
                split_prefix="mtp_topk",
            )
        )

    def prefill(
        self, batch: _Batch, tokens: Tensor, target_hidden: list[Tensor]
    ) -> Proposed[Tensor]:
        """Runs the draft over the prompt's target hidden states."""
        h, topk, local_offsets = self._decode(
            batch,
            tokens,
            target_hidden,
            None,
            split_prefix="mtp_prefill",
            prefill_context_parallel=True,
        )
        # Every row's hidden state and the logits of each request's last
        # ``return_n_logits`` rows, which the driver gathers at the accepted
        # position. Under data parallelism the hidden states, top-k and
        # logits stay with their replica.
        reuse: list[Tensor] = []
        if self.reuse is not None:
            # Only a draft without DCP reuses its selection, and only a
            # predicated (PCP, so DCP) prefill splits it.
            assert isinstance(topk, Tensor), type(topk)
            reuse = list(topk.local_shards)
        # A per-row window holds only the row's first k_r drafts, so the
        # rows come from the verify's builder, not a fixed-stride gather.
        rows = gather_per_shard(
            h,
            _verify_rows(
                batch,
                Tensor.from_shard_values(
                    batch.query_offsets_per_dev,
                    DeviceMapping.replicated(self.mesh),
                ),
                self.mesh,
                "mtp_prefill_rows",
                local_offsets=local_offsets,
            ),
            degree=batch.data_parallel_degree,
        )
        if batch.data_parallel_degree > 1:
            return Proposed(
                logits=None,
                replica_logits=self._replica_project(rows),
                hidden=list(h.local_shards),
                reuse=reuse,
            )
        return Proposed(
            logits=self._project(rows),
            hidden=list(h.local_shards),
            reuse=reuse,
        )

    def step(
        self, batch: _Batch, draft_input: DraftStepInput[Tensor], index: int
    ) -> Proposed[Tensor]:
        """Runs one draft step from the previous step's tokens."""
        # ``hnorm`` expects the post-final-norm hidden state, which the target
        # hands over at step 0. ``shared_head_norm`` is row-wise, so
        # normalizing the one carried row here is equivalent and far cheaper.
        hidden = self.draft.shared_head_norm(
            Tensor.from_shard_values(draft_input.hidden, self._rows(batch))
        )
        # Every step reuses step 0's selection, made for the token one
        # position before step 1's, unless the proposer declares no reuse.
        reuse = draft_input.reuse if self.reuse is not None else None
        h, _, offsets = self._decode(
            batch,
            draft_input.tokens,
            hidden,
            reuse,
            selection_lag=index if reuse is not None else 0,
            split_prefix=f"mtp_step_{index}",
        )
        last = gather_last_tokens(h, offsets)
        # Each device keeps its replica's rows, which is the carry the next
        # step reads.
        if batch.data_parallel_degree > 1:
            return Proposed(
                logits=None,
                replica_logits=self._replica_project(last),
                hidden=list(last.local_shards),
            )
        return Proposed(
            logits=self._project(last), hidden=list(last.local_shards)
        )

    def _rows(self, batch: _Batch) -> DeviceMapping:
        """The placement of a per-row tensor the driver hands in shards.

        Every device holds the whole batch under tensor parallelism, and
        only its replica's rows under data parallelism.
        """
        if batch.data_parallel_degree > 1:
            return _replica_rows(self.mesh)
        return DeviceMapping.replicated(self.mesh)

    def _replica_project(self, rows: Tensor) -> list[Tensor]:
        return replica_scorer(
            self.language_model.lm_head.weight,
            self.draft.shared_head_norm,
            self.draft.config.unpadded_vocab_size,
        )(rows)

    def _project(self, h: Tensor) -> Tensor:
        config = self.draft.config
        return finish_logits(
            gather_vocabulary(
                self.language_model.lm_head(self.draft.shared_head_norm(h))
            ),
            convert=partial(
                masked_logits,
                vocab_size=config.vocab_size,
                unpadded_vocab_size=config.unpadded_vocab_size,
            ),
        )

    def _decode(
        self,
        batch: _Batch,
        tokens: Tensor,
        hidden: list[Tensor] | Tensor,
        reuse: list[Tensor] | None,
        selection_lag: int = 0,
        split_prefix: str = "mtp",
        prefill_context_parallel: bool = False,
    ) -> tuple[Tensor, Selection, Tensor]:
        """Runs the draft layer, returning its output, top-k and offsets.

        ``split_prefix`` names this call's per-replica row dims. Every call
        that splits the batch needs its own: the target and the prefill split
        prompt tokens, each step one row per request, and dims that share a
        name share one runtime extent.

        With ``prefill_context_parallel`` (the prefill call) a model built
        for prefill context parallelism predicates the draft's rows per step
        as the target does, and the selection comes back split into its DCP
        and PCP rows' halves. No draft step reuses it: none does under
        decode context parallelism.
        """
        rows = self._rows(batch)
        embedded = self.language_model.embed_tokens(
            _replicate(tokens, self.mesh)
        )
        if isinstance(hidden, list):
            hidden = Tensor.from_shard_values(hidden, rows)
        offsets = Tensor.from_shard_values(
            batch.query_offsets_per_dev, DeviceMapping.replicated(self.mesh)
        )
        if batch.data_parallel_degree > 1:
            # The driver hands the whole query on every device; each replica
            # drafts its own requests, as the target verified them.
            assert batch.distributed is not None
            embedded, offsets = split_replicated_batch(
                embedded,
                offsets,
                F.cast(batch.distributed.host_query_offsets, DType.int64),
                batch.distributed.data_parallel_splits,
                rows,
                replica_size(rows.mesh),
                prefix=split_prefix,
            )
        kv_mapping = _kv_mapping(self.mesh, batch.data_parallel_degree)
        kv_collection = PagedCacheValues.from_upstream(
            batch.draft_kv_collections, kv_mapping
        )
        indexer_kv_collection = PagedCacheValues.from_upstream(
            batch.passthrough_kv[_DRAFT_INDEXER_KV], kv_mapping
        )
        freqs_cis = F.cast(
            self.language_model.rope.freqs_cis, embedded.dtype
        ).to(self.mesh)

        attention = self.draft.decoder_layer.self_attn
        mla_prefill_metadata: MLAPrefillMetadata | None = None
        if attention.graph_mode in ("prefill", "auto"):
            mla_prefill_metadata = attention.create_mla_prefill_metadata(
                offsets, kv_collection
            )
            # Host-substitute the D2H buffer_length copy, as the target does.
            mla_prefill_metadata.buffer_lengths = _context_lengths(
                batch, self.mesh
            )

        assert self.draft.ep_config is None or batch.ep_inputs is not None
        ep = ep_init.flat_buffers(
            self.draft.ep_config, batch.ep_inputs or (), self.mesh
        )

        def draft(
            pcp: PrefillContextParallelStep | None = None,
        ) -> tuple[Tensor, Selection]:
            return self.draft(
                embedded,
                hidden,
                kv_collection,
                indexer_kv_collection,
                offsets,
                freqs_cis,
                mla_prefill_metadata,
                ep,
                Tensor.from_shard_values(reuse, rows)
                if reuse is not None
                else None,
                reuse is not None,
                selection_lag=selection_lag,
                pcp=pcp,
            )

        config = self.draft.config
        if not (prefill_context_parallel and config.prefill_context_parallel):
            h, topk = draft()
            return h, topk, offsets

        # The draft's prefill runs over the target's rows, so it makes the
        # target's per-step choice (:func:`prefill_predicate`) and predicates
        # its rows as the target does, with its own plan over its own caches:
        # the NextN layer's attention runs both paths, each on its rows.
        attention = self.draft.decoder_layer.self_attn
        context_lengths = _context_lengths(batch, self.mesh)
        active = prefill_predicate(embedded, offsets, context_lengths)
        pcp = PrefillContextParallelStep(
            dcp=attention.dcp_size,
            interleave=attention.dcp_interleave,
            page_size=config.mla_kv_params.page_size,
            namespace="pcp_mtp",
            active=active,
            batch_context_length=context_lengths,
        ).predicated(embedded)
        pcp = pcp.with_plan(
            offsets,
            pcp.rows_split(embedded)[0],
            kv_collection,
            indexer_kv_collection,
        )
        h, topk = draft(pcp)
        return h, topk, offsets


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a GLM-5.x decoder.

    Raises:
        ValueError: If the target wasn't built to return the normalized
            hidden states the NextN layer reads, or spans several devices
            without expert parallelism.
    """
    del target_config, draft_config
    if tap != NORMALIZED_FINAL_TAP:
        raise ValueError(
            "A GLM-5.x target verifies only for a draft that reads"
            f" its normalized hidden states. Got {tap}."
        )
    assert isinstance(target, Glm5_1Decoder)
    config = target.config
    if len(config.devices) > 1 and target.ep_config is None:
        raise ValueError(
            "MTP with a GLM-5.x target on several devices requires"
            " expert parallelism over all of them."
        )
    return Glm5_1Target(target)


def ep_input_tree(target: Any) -> object | None:
    """Returns the group that names the target's EP inputs, if EP is on."""
    assert isinstance(target, Glm5_1Decoder)
    if target.ep_config is None:
        return None
    return ep_init.payload_types(target.ep_config)


def hisparse_input_types(
    target_config: Any,
) -> Sequence[TensorType | BufferType]:
    """Returns the target's HiSparse inputs, empty with every page resident."""
    if getattr(target_config, "hisparse", None) is None:
        return ()
    return target_config.hisparse_input_types()


def sequential_proposer(
    verify: VerifyFn,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> SequentialProposer[Any, Any, Any, Any]:
    """Returns the NextN layer's proposer, which reads the verified target."""
    del draft_config, speculative
    assert isinstance(verify, Glm5_1Target)
    assert isinstance(draft, Glm5_1NextN)
    return Glm5_1MTPProposer(draft, verify.target)


def check(speculative: SpeculativeConfig, structured_output: bool) -> None:
    """Refuses every method but MTP."""
    del structured_output
    if not speculative.is_mtp():
        raise ValueError(
            "A GLM-5.x target speculates only with its NextN layer,"
            f" got --speculative-method {speculative.speculative_method!r}."
        )


def _per_row_layout_error(
    data_parallel_degree: int,
    hisparse: bool,
    decode_context_parallel_degree: int,
    n_devices: int,
) -> str | None:
    """Returns why a layout cannot serve the per-row MTP verify."""
    del data_parallel_degree, decode_context_parallel_degree, n_devices
    if hisparse:
        return "per-row verify is not checked on HiSparse builds"
    return None


ADAPTER = TargetAdapter(
    primary_kv=PRIMARY_KV,
    verify=verify,
    ep_input_tree=ep_input_tree,
    hisparse_input_types=hisparse_input_types,
    check=check,
    sequential_proposer=sequential_proposer,
    # The whole-batch `.cp` route already takes a prompt row, and the
    # split that makes a mixed step fast (K up to 7) commits one too,
    # so the fused graph takes a prompt row at every degree.
    verify_takes_prefill_rows=always_takes_prefill_rows,
    # The NextN head reads each position's successor token.
    successor_replay=True,
    # The NextN layer reads the final hidden states, the embedding and head
    # the last stage builds, and its own caches.
    speculates_on_last_stage=True,
    per_row_verify_methods=frozenset({"mtp"}),
    # HiSparse's hot buffer mirrors whole pages, so the per-row verify's
    # ragged reads are unchecked there.
    per_row_verify_layout_error=_per_row_layout_error,
)
