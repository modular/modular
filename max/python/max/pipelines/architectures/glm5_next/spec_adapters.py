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
"""GLM-5.3-Flash's call on ModuleV3, and the MTP layer its checkpoint ships.

Verifying K draft tokens advances 34 KDA recurrences and every sparse layer's
indexer tail ring,
none of which a length pointer rewinds, so the verify defers all of them and
:class:`~.spec_state.Glm5NextSpecState` rolls them onto the accepted prefix.
The verify runs on graph values, as the driver hands them; the proposer runs on
``Tensor`` values, as the ModuleV3 draft takes them.

The verify merges a batch's image rows into its embeddings as the target does
serving alone. The MTP layer embeds token ids only, an image's placeholders
included, as vLLM's does: it sees an image through the target's hidden states.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.graph import DimLike, TensorValue
from max.nn._graph_ops.state_space.kimi_delta import kda_gate_mode
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import DP
from max.nn.ep import init as ep_init
from max.nn.kv_cache import RecurrentStateInputsPerDevice
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.lib.role_contracts import VisionInputs
from max.pipelines.lib.utils import split_replicated_batch
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.draft_scores import shard_argmax
from max.pipelines.speculative.driver import (
    CarryDimNames,
    DecodeKVSwap,
    DraftCache,
    DraftStepInput,
    Proposed,
    ReuseSpec,
    SequentialBatch,
    TensorAdapter,
    gather_variable_rows,
)
from max.pipelines.speculative.spec_adapters.target_adapter import (
    STAGE_BOUNDARY,
    TargetAdapter,
)
from max.pipelines.speculative.spec_target import DistributedVerify, Verified
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Replicated, Sharded

from .glm5_next import DataParallelBatch, Glm5Next, replicate, state_leaf
from .layers.indexer import KPoolTail, PooledIndexer
from .layers.kda import verify_commits_prompt_rows
from .logits import gather_last_tokens, project_to_logits
from .model_config import Glm5NextConfig
from .modules import Glm5NextDecoder
from .mtp import Glm5NextMTP
from .spec_state import Glm5NextSpecState
from .state_cache import (
    INDEXER_CACHE_KEY,
    MLA_CACHE_KEY,
    STATE_CACHE_KEY,
    TAIL_RING_LEAF_ID,
)

if TYPE_CHECKING:
    from max.pipelines.speculative.driver import SequentialProposer
    from max.pipelines.speculative.spec_adapters import VerifyFn

__all__ = ["ADAPTER", "Glm5NextMTPProposer"]

_Batch = SequentialBatch[Tensor, Tensor, Tensor]


def check(speculative: SpeculativeConfig, structured_output: bool) -> None:
    """Raises if a GLM-5.3-Flash target can't verify under the config.

    Raises:
        ValueError: If acceptance is synthetic.
    """
    del structured_output
    if speculative.synthetic_acceptance_rate is not None:
        raise ValueError(
            "synthetic acceptance would bypass the KDA state rollback's"
            " accepted-length plan"
        )


def _takes_prefill_rows(target_config: Glm5NextConfig) -> bool:
    """Returns whether the verify commits a prompt row that rides it.

    The KDA layers decide it, from the heads one device runs; elsewhere the
    export declares no prompt rows and a mixed step verifies nothing.
    """
    return verify_commits_prompt_rows(
        target_config.linear_num_heads // target_config.devices_per_replica,
        target_config.linear_head_dim,
        kda_gate_mode(target_config.linear_lower_bound),
        target_config.state_pool_dtype,
    )


def _state(
    batch: SequentialBatch[Any, Any, Any],
) -> list[RecurrentStateInputsPerDevice[Any, Any]]:
    """Returns the per-device state leaves the batch carries."""
    state: list[RecurrentStateInputsPerDevice[Any, Any]] = []
    for device in batch.passthrough_kv[STATE_CACHE_KEY]:
        assert isinstance(device, RecurrentStateInputsPerDevice)
        state.append(device)
    return state


def verify(
    target: Any,
    target_config: Any,
    hidden_states: ReturnHiddenStates,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a ModuleV3 GLM-5.3-Flash model.

    It records its KDA state's updates in the verify ring, defers its
    indexers' tail seeds, and rolls both onto the accepted prefix.

    Raises:
        ValueError: If the target wasn't built to return its last normalized
            layer, which the MTP layer reads.
    """
    del target_config, draft_config
    target = _language_model(target)
    if hidden_states != ReturnHiddenStates.ALL_NORMALIZED:
        raise ValueError(
            "A GLM-5.3-Flash target verifies only for drafts that read its"
            f" last normalized layer. Got {hidden_states.value}."
        )
    return DistributedVerify(_verify, Glm5NextSpecState(target))


def _language_model(target: Any) -> Glm5Next:
    """Returns the model a built target runs.

    The registered decoder wraps it, under the same weight names.
    """
    if isinstance(target, Glm5NextDecoder):
        target = target.model
    assert isinstance(target, Glm5Next)
    return target


def _verify(
    state: Glm5NextSpecState, batch: SequentialBatch | BlockBatch
) -> Verified[list[TensorValue]]:
    assert isinstance(batch, SequentialBatch)
    language_model = state.language_model
    mesh = language_model.mesh
    assert mesh is not None
    replicated = DeviceMapping.replicated(mesh)
    rows = state.rows
    assert state.target.ep_config is None or batch.ep_inputs is not None
    ep = ep_init.flat_buffers(
        state.target.ep_config,
        [Tensor.from_graph_value(v) for v in batch.ep_inputs or ()],
        mesh,
    )

    offsets = Tensor.from_shard_values(batch.merged_offsets_per_dev, replicated)
    # A step with images to encode merges no drafts, mixed or not:
    # `_should_verify_drafts` (overlap_text_generation.py) verifies none while
    # any context `needs_vision_encoding`. So the scatter indices hold in the
    # merged sequence.
    vision = (
        VisionInputs(
            embeddings=Tensor.from_shard_values(
                batch.vision_embeddings, replicated
            ),
            scatter_indices=Tensor.from_shard_values(
                batch.vision_scatter_indices, replicated
            ),
        )
        if batch.vision_embeddings
        else None
    )
    # Under data parallelism the target cuts each replica's rows out of the
    # merged window, as it does serving alone, and every device verifies its
    # own replica's requests.
    h, offsets = language_model.embed(
        replicate(Tensor.from_graph_value(batch.merged_tokens), mesh),
        offsets,
        vision,
        _data_parallel_batch(
            batch,
            batch.distributed.host_merged_offsets
            if batch.distributed is not None
            else None,
        ),
    )
    state_inputs = _state(batch)
    # A later pipeline stage starts from the previous stage's streams over
    # the merged window instead of embedding its tokens.
    boundary = batch.extra.get(STAGE_BOUNDARY)
    mla = PagedCacheValues.from_upstream(batch.kv_collections, rows)
    with state.capturing(
        state_inputs,
        batch.num_draft_tokens,
        offsets,
        mixed_step_split=mla.mixed_step_split,
    ):
        h = language_model.run_layers(
            h,
            offsets,
            mla,
            PagedCacheValues.from_upstream(
                batch.passthrough_kv[INDEXER_CACHE_KEY], rows
            ),
            state_inputs,
            ep,
            # The rollback reads what each layer captures, which cannot
            # leave a subgraph.
            subgraphs=False,
            boundary=(
                None
                if boundary is None
                else [Tensor.from_graph_value(v) for v in boundary]
            ),
        )
    # The verify reads only the logits over its window, so it skips the
    # last-token projection, a vocab-wide matmul per step. Under data
    # parallelism only the gathered rows join the whole batch.
    gathered, _ = gather_variable_rows(
        h,
        offsets,
        Tensor.from_graph_value(batch.return_n_logits),
        mesh,
        data_parallel_degree=batch.data_parallel_degree,
    )
    logits = project_to_logits(
        gathered,
        language_model.norm,
        language_model.lm_head,
        mesh,
        language_model.config.vocab_size,
        None,
    )
    # Under data parallelism each device's shard is its replica's rows, the
    # layout the proposer's first step reads.
    hidden = language_model.norm(h)
    return Verified(
        logits=TensorValue(logits),
        hidden=[TensorValue(shard) for shard in hidden.local_shards],
        roll_forward=partial(_roll_forward, state),
    )


def _data_parallel_batch(
    batch: SequentialBatch[Any, Any, Any], host_offsets: TensorValue | None
) -> DataParallelBatch | None:
    """Returns what splits a call's rows over the replicas, if there are any.

    Args:
        batch: The iteration's batch.
        host_offsets: The call's row offsets on the host.
    """
    if batch.data_parallel_degree == 1:
        return None
    assert batch.distributed is not None and host_offsets is not None
    return DataParallelBatch(
        host_input_row_offsets=Tensor.from_graph_value(host_offsets).cast(
            DType.int64
        ),
        splits=Tensor.from_graph_value(batch.distributed.data_parallel_splits),
    )


def _roll_forward(state: Glm5NextSpecState, batch: SequentialBatch) -> None:
    assert batch.num_accepted is not None
    state.roll_forward(
        _state(batch),
        merged_offsets=batch.merged_offsets,
        merged_offsets_per_dev=batch.merged_offsets_per_dev,
        num_accepted=batch.num_accepted,
        device=batch.device0,
        data_parallel_splits=(
            batch.distributed.data_parallel_splits
            if batch.data_parallel_degree > 1 and batch.distributed is not None
            else None
        ),
    )


def sequential_proposer(
    verify: VerifyFn,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> SequentialProposer[Any, Any, Any, Any]:
    """Returns the proposer of the MTP layer, beside the verify's state."""
    del draft_config
    assert isinstance(verify, DistributedVerify)
    (state,) = verify.args
    assert isinstance(state, Glm5NextSpecState)
    assert isinstance(draft, Glm5NextMTP)
    # Only an argmax draft can hand the driver ids: a sampled draft and a
    # per-row verify read the logits themselves.
    return Glm5NextMTPProposer(
        draft,
        state,
        argmax_ids=speculative.draft_proposal == "argmax"
        and not speculative.per_row_verify,
    )


class Glm5NextMTPProposer(TensorAdapter):
    """The MTP draft, projecting through the target's ``lm_head``.

    Step 0 runs the draft's own indexer over the verified window; every later
    step reuses that selection with its lag. So only step 0 touches the
    draft's tail ring, and it is seeded with the accepted rows once that step
    has run.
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
    step_hidden_mode = ReturnHiddenStates.LAST_PER_DEVICE
    uses_thinking_phase = True
    supports_zero_draft_rows = False
    takes_distributed_inputs = True

    def __init__(
        self,
        draft: Glm5NextMTP,
        state: Glm5NextSpecState,
        argmax_ids: bool = False,
    ) -> None:
        self.draft = draft
        self.state = state
        self.argmax_ids = argmax_ids
        self.language_model = state.language_model
        mesh = self.language_model.mesh
        assert mesh is not None
        self.mesh = mesh
        self.hidden_dim: DimLike = draft.config.hidden_size
        self.reuse: ReuseSpec | None = ReuseSpec(
            dim=draft.selection_width, split_prefix="mtp_topk"
        )

    def _rows(self, batch: _Batch) -> DeviceMapping:
        """The placement of a per-row tensor the driver hands in shards.

        Every device holds the whole batch under tensor parallelism, and only
        its replica's rows under data parallelism.
        """
        if batch.data_parallel_degree == 1:
            return DeviceMapping.replicated(self.mesh)
        return DeviceMapping(
            self.mesh,
            tuple(
                Sharded(0) if name == DP else Replicated()
                for name in self.mesh.axis_names
            ),
        )

    def prefill(
        self, batch: _Batch, tokens: Tensor, target_hidden: list[Tensor]
    ) -> Proposed[Tensor]:
        """Drafts the first token from the verified window."""
        indexer = self.draft.indexer
        assert isinstance(indexer, PooledIndexer)
        embedded, offsets = self._embed(batch, tokens, "mtp_prefill")
        with self.state.capturing_draft(indexer, offsets):
            h, selection = self._decode(
                batch, embedded, offsets, target_hidden, None
            )
        self.state.replay_draft_tail()
        # Every row's hidden state and the logits of each request's last
        # ``return_n_logits`` rows, which the driver gathers at the accepted
        # position. Under data parallelism the hidden states and selection
        # stay with their replica, and only the logit rows join the batch.
        rows, _ = gather_variable_rows(
            h,
            offsets,
            batch.return_n_logits,
            self.mesh,
            data_parallel_degree=batch.data_parallel_degree,
        )
        logits, ids = self._head(batch, rows)
        return Proposed(
            logits=logits,
            hidden=list(h.local_shards),
            reuse=list(selection.local_shards),
            row_tokens=ids,
        )

    def step(
        self, batch: _Batch, draft_input: DraftStepInput[Tensor], index: int
    ) -> Proposed[Tensor]:
        """Drafts the next token from the previous step's."""
        # ``hnorm`` expects the post-``shared_head_norm`` hidden state, which
        # is row-wise, so normalizing the one carried row here is equivalent.
        hidden = self.draft.shared_head_norm(
            Tensor.from_shard_values(draft_input.hidden, self._rows(batch))
        )
        embedded, offsets = self._embed(
            batch, draft_input.tokens, f"mtp_step_{index}"
        )
        # Every step reuses step 0's selection, made for the token one
        # position before step 1's.
        h, _ = self._decode(
            batch,
            embedded,
            offsets,
            hidden,
            draft_input.reuse,
            selection_lag=index,
        )
        last = gather_last_tokens(h, offsets)
        if batch.data_parallel_degree > 1:
            # LAST_PER_DEVICE hands the driver the whole batch on every
            # device, which it slices back to each replica's rows.
            last = F.allgather(last, tensor_axis=0)
        logits, ids = self._head(batch, last)
        return Proposed(
            logits=logits, hidden=list(last.local_shards), token=ids
        )

    def _head(
        self, batch: _Batch, h: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        """Returns the logits of ``h``'s rows, or their ids.

        An argmax draft under data parallelism gets ids: the head's
        vocabulary is sharded over the replicas, so the logits would gather
        a vocabulary-wide row per draft row onto every device, while the ids
        move one pair per row and shard.
        """
        if self.argmax_ids and batch.data_parallel_degree > 1:
            logits = self.language_model.lm_head(self.draft.shared_head_norm(h))
            return None, shard_argmax(logits, self.draft.config.vocab_size)
        return self._project(h), None

    def _project(self, h: Tensor) -> Tensor:
        return project_to_logits(
            h,
            self.draft.shared_head_norm,
            self.language_model.lm_head,
            self.mesh,
            self.draft.config.vocab_size,
            None,
        )

    def _embed(
        self, batch: _Batch, tokens: Tensor, split_prefix: str
    ) -> tuple[Tensor, Tensor]:
        """Embeds a draft call's query, and returns it with its offsets.

        Under data parallelism each device keeps its replica's rows, rebased
        to zero. ``split_prefix`` names the call's per-replica row dims; every
        call that splits needs its own, since dims that share a name share
        one runtime extent.
        """
        embedded = self.language_model.embed_tokens(
            replicate(tokens, self.mesh)
        )
        offsets = Tensor.from_shard_values(
            batch.query_offsets_per_dev, DeviceMapping.replicated(self.mesh)
        )
        if batch.data_parallel_degree == 1:
            return embedded, offsets
        assert batch.distributed is not None
        return split_replicated_batch(
            embedded,
            offsets,
            batch.distributed.host_query_offsets.cast(DType.int64),
            batch.distributed.data_parallel_splits,
            self._rows(batch),
            prefix=split_prefix,
        )

    def _decode(
        self,
        batch: _Batch,
        embedded: Tensor,
        offsets: Tensor,
        hidden: list[Tensor] | Tensor,
        reuse: list[Tensor] | None,
        selection_lag: int = 0,
    ) -> tuple[Tensor, Tensor]:
        """Runs the draft layer over the embedded query.

        Returns:
            Its output and its token selection.
        """
        rows = self._rows(batch)
        state_rows = self.state.rows
        if isinstance(hidden, list):
            hidden = Tensor.from_shard_values(hidden, rows)
        tail_pool, tail_rows = state_leaf(
            _state(batch), TAIL_RING_LEAF_ID, state_rows, head_sharded=False
        )
        assert self.draft.ep_config is None or batch.ep_inputs is not None
        ep = ep_init.flat_buffers(
            self.draft.ep_config, batch.ep_inputs or (), self.mesh
        )
        return self.draft(
            embedded,
            hidden,
            PagedCacheValues.from_upstream(
                batch.draft_kv_collections, state_rows
            ),
            PagedCacheValues.from_upstream(
                batch.passthrough_kv[INDEXER_CACHE_KEY], state_rows
            ),
            KPoolTail(
                pool=tail_pool,
                rows=tail_rows,
                layer=F.constant(
                    self.draft.cache_layer_idx, DType.int64, device=CPU()
                ),
            ),
            offsets,
            self.language_model.rope.freqs_cis.cast(embedded.dtype).to(
                self.mesh
            ),
            ep,
            Tensor.from_shard_values(reuse, rows)
            if reuse is not None
            else None,
            selection_lag,
        )


def ep_input_tree(target: Any) -> object | None:
    """Returns the group that names the target's EP inputs, if EP is on."""
    target = _language_model(target)
    if target.ep_config is None:
        return None
    return ep_init.payload_types(target.ep_config)


def batch_distributed_buffers(
    target_inputs: object,
) -> tuple[Sequence[Buffer] | None, Sequence[Buffer]]:
    """Returns no context lengths, and the target's EP buffers.

    The EP buffers are the ones the target's batching made.
    The target's batching keeps one context length per data-parallel
    replica, where the distributed signature takes one per device. The fused
    graph never reads them, since every sparse layer runs the decode kernel,
    so the pairing's batching fills them.
    """
    return None, tuple(getattr(target_inputs, "ep_inputs", None) or ())


ADAPTER = TargetAdapter(
    primary_kv=MLA_CACHE_KEY,
    verify=verify,
    ep_input_tree=ep_input_tree,
    batch_distributed_buffers=batch_distributed_buffers,
    check=check,
    sequential_proposer=sequential_proposer,
    # A prompt row commits in every leaf: the KDA recurrence on the SM100
    # prefill, the conv window at the row's last real token, and the indexer
    # tail rings from the rollback's replay of the row's real tokens.
    verify_takes_prefill_rows=_takes_prefill_rows,
    verify_commits_long_rows=True,
    # The MTP layer reads the collapsed residual, the embedding and the head
    # the last stage builds, and the last slot of its caches.
    speculates_on_last_stage=True,
)
