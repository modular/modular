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
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.graph import DimLike, TensorValue
from max.nn._graph_ops.state_space.kimi_delta import (
    kda_gate_mode,
    kda_verify_commits_prompt_rows,
)
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.lm_head import replica_scorer
from max.nn.common_layers.mesh_axis import DP
from max.nn.ep import init as ep_init
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    RecurrentStateInputsPerDevice,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.lib.output_tail import (
    LogitsHead,
    TailRows,
    TapRecorder,
    gather_per_shard,
    unified_tail,
)
from max.pipelines.lib.role_contracts import VisionInputs
from max.pipelines.lib.utils import split_replicated_batch
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    BlockBatch,
    batch_data_parallel_splits,
    batch_verify_width,
    batch_verify_width_scalar,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.dfly import capturing_taps
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.driver import (
    CarryDimNames,
    DecodeKVSwap,
    DraftCache,
    DraftStepInput,
    Proposed,
    ReuseSpec,
    SequentialBatch,
    TensorAdapter,
)
from max.pipelines.speculative.spec_adapters.target_adapter import (
    STAGE_BOUNDARY,
    LazyByMethod,
    TargetAdapter,
)
from max.pipelines.speculative.spec_target import (
    NORMALIZED_FINAL_TAP,
    DistributedVerify,
    TapBlockTarget,
    TrunkRun,
    Verified,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Replicated, Sharded

from .glm5_next import (
    DataParallelBatch,
    Glm5Next,
    Glm5NextTextModel,
    replicate,
    state_leaf,
)
from .layers.indexer import KPoolTail, PooledIndexer
from .layers.sparse_mla import Glm5NextSparseMLA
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

__all__ = [
    "ADAPTER",
    "Glm5NextDFlyTaps",
    "Glm5NextMTPProposer",
    "Glm5NextTapBlockTarget",
]

_Batch = SequentialBatch[Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class Glm5NextDFlyTaps:
    """What a DFly2 block reads off the verify, for every merged row."""

    hidden: list[TensorValue]
    """The target's final normalized states, per device shard."""
    selections: list[list[TensorValue]]
    """Each paired layer's captured selection, ``[rows, selection_width]``
    logical positions, in call order. A layer holds one entry per replica:
    one entry, on a tensor-parallel layout."""


def _paired_layers(
    language_model: Glm5Next, kv_layers: Sequence[int]
) -> list[Glm5NextSparseMLA]:
    """Returns the sparse layers a DFly2 drafter pairs with, cache order."""
    sparse = [
        layer.self_attn
        for layer in language_model.language_model.layers.values()
        if isinstance(layer.self_attn, Glm5NextSparseMLA)
    ]
    return [sparse[slot] for slot in kv_layers]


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

    The KDA layers decide it, from the device, the gate form and the pool
    dtype; elsewhere the export declares no prompt rows and a mixed step
    verifies nothing.
    """
    return kda_verify_commits_prompt_rows(
        target_config.linear_head_dim,
        kda_gate_mode(target_config.linear_lower_bound),
        target_config.state_pool_dtype,
    )


def _state(
    batch: SequentialBatch[Any, Any, Any] | BlockBatch[Any, Any, Any],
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
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a ModuleV3 GLM-5.3-Flash model.

    It records its KDA state's updates in the verify ring, defers its
    indexers' tail seeds, and rolls both onto the accepted prefix. A
    block draft's verify also taps the paired sparse layers'
    selections, which its proposer reads.

    Raises:
        ValueError: If the target wasn't built to return its last normalized
            layer, which the MTP layer reads.
    """
    del target_config
    target = _language_model(target)
    if tap != NORMALIZED_FINAL_TAP:
        raise ValueError(
            "A GLM-5.3-Flash target verifies only for drafts that read its"
            f" last normalized layer. Got {tap.name}."
        )
    dfly = getattr(draft_config, "dfly", None) if draft_config else None
    layers = (
        _paired_layers(target, dfly.kv_layers)
        if dfly is not None and getattr(dfly, "kv_layers", None)
        else None
    )
    target_state = Glm5NextSpecState(target)
    block_target = Glm5NextTapBlockTarget(target_state, layers)
    return DistributedVerify(
        partial(_call_block_target, block_target=block_target),
        target_state,
    )


def _call_block_target(
    state: Glm5NextSpecState,
    batch: SequentialBatch | BlockBatch,
    *,
    block_target: Glm5NextTapBlockTarget,
) -> Verified[list[TensorValue] | Glm5NextDFlyTaps]:
    """Runs the block target, dropping the partial's state argument."""
    del state
    return block_target(batch)


def _language_model(target: Any) -> Glm5Next:
    """Returns the model a built target runs.

    The registered decoder wraps it, under the same weight names.
    """
    if isinstance(target, Glm5NextDecoder):
        target = target.model
    assert isinstance(target, Glm5Next)
    return target


class Glm5NextTapBlockTarget(
    TapBlockTarget[
        list[TensorValue] | Glm5NextDFlyTaps,
        SequentialBatch | BlockBatch,
        list[TensorValue],
        TrunkRun[Tensor, Tensor, dict[Glm5NextSparseMLA, list[Tensor]]],
    ]
):
    """The GLM-5.3-Flash verify, on the shared tap-target hooks.

    The trunk run and the payload it builds are the two hooks; the
    logits gather and the :class:`Verified` build stay in the call.
    """

    def __init__(
        self,
        state: Glm5NextSpecState,
        layers: Sequence[Glm5NextSparseMLA] | None,
    ) -> None:
        self.state = state
        self.layers = layers

    def __call__(
        self, batch: SequentialBatch | BlockBatch
    ) -> Verified[list[TensorValue] | Glm5NextDFlyTaps]:
        """Runs the trunk over the merged window and returns its taps."""
        language_model = self.state.language_model
        mesh = language_model.mesh
        assert mesh is not None
        run = self.run_trunk(batch)
        h = run.stream
        # Only the block driver binds a per-row verify; the sequential MTP
        # route keeps the fixed tail. A data-parallel merge parks filler
        # behind each row's live end, so its replicas gather from live ends.
        per_row = (
            isinstance(batch, BlockBatch) and batch.verify_lengths is not None
        )
        # Under data parallelism each replica cuts its own rows' frame out of
        # the whole window's offsets, which ``run.pre`` no longer holds.
        logit_rows = verify_rows(
            Tensor.from_shard_values(
                batch.merged_offsets_per_dev, DeviceMapping.replicated(mesh)
            ),
            Tensor.from_graph_value(batch.return_n_logits),
            lengths=as_tensors(batch.verify_lengths) if per_row else None,
            live_ends=(
                as_tensors(batch.merged_live_ends)
                if per_row and batch.data_parallel_degree > 1
                else None
            ),
            splits=_graph_splits(batch),
            degree=batch.data_parallel_degree,
            mesh=mesh,
            local_offsets=run.pre,
            broadcast_range=True,
        )
        # Under data parallelism each device's shard is its replica's
        # rows, the layout the proposer's first step reads.
        hidden = self.hidden_payload(
            [
                TensorValue(shard)
                for shard in language_model.norm(h).local_shards
            ],
            run,
        )
        roll_forward = partial(_roll_forward, self.state)
        # Only the window's logits are read, which skips a vocab-wide
        # last-token projection per step.
        tail = unified_tail(
            h,
            logit_rows,
            TapRecorder(()),
            _verify_head(language_model),
            rows=TailRows(LogitRows.VERIFY, batch.data_parallel_degree),
            input_row_offsets=run.pre,
        )
        if batch.data_parallel_degree > 1:
            # Each replica's logits, of its own rows, land on its first
            # device, where the driver judges its drafts.
            return Verified(
                logits=TensorValue(tail.logits),
                replica_logits=[
                    TensorValue(logits) for logits in tail.replica_logits
                ],
                hidden=hidden,
                roll_forward=roll_forward,
            )
        return Verified(
            logits=TensorValue(tail.logits),
            hidden=hidden,
            roll_forward=roll_forward,
        )

    def run_trunk(
        self, batch: SequentialBatch | BlockBatch
    ) -> TrunkRun[Tensor, Tensor, dict[Glm5NextSparseMLA, list[Tensor]]]:
        """Runs the target once and returns its stream, ``pre`` and taps."""
        state = self.state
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

        offsets = Tensor.from_shard_values(
            batch.merged_offsets_per_dev, replicated
        )
        # The scatter indices address the merged window: on a fixed-width
        # verify step Mach moves them past the drafts of the rows ahead,
        # it keeps images off a per-row verify step, and the Python engine
        # verifies no drafts on a step with images.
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
        # Under data parallelism each device verifies its own replica's
        # rows, cut out of the merged window.
        h, offsets = language_model.embed(
            replicate(Tensor.from_graph_value(batch.merged_tokens), mesh),
            offsets,
            vision,
            _data_parallel_batch(batch),
        )
        state_inputs = _state(batch)
        # A later pipeline stage starts from the previous stage's
        # streams instead of embedding its tokens.
        boundary = batch.extra.get(STAGE_BOUNDARY)
        captured: dict[Glm5NextSparseMLA, list[Tensor]] | None = None
        indexer_kv = []
        for record in batch.passthrough_kv[INDEXER_CACHE_KEY]:
            assert isinstance(record, KVCacheInputsPerDevice)
            indexer_kv.append(record)
        mla = PagedCacheValues.from_upstream(batch.kv_collections, rows)
        with ExitStack() as stack:
            if self.layers is not None and isinstance(batch, BlockBatch):
                captured = stack.enter_context(capturing_taps(self.layers))
            with state.capturing(
                state_inputs,
                batch_verify_width(batch),
                offsets,
                total_tokens=[shard.shape[0] for shard in h.local_shards],
                mixed_step_split=mla.mixed_step_split,
            ):
                h = language_model.run_layers(
                    h,
                    offsets,
                    mla,
                    PagedCacheValues.from_upstream(indexer_kv, rows),
                    state_inputs,
                    ep,
                    # A DFly2 tap records inside each sparse layer and
                    # cannot leave a subgraph. The rollback captures
                    # leave as the layer subgraphs' outputs.
                    subgraphs=captured is None,
                    boundary=(
                        None
                        if boundary is None
                        else [Tensor.from_graph_value(v) for v in boundary]
                    ),
                )
        return TrunkRun(stream=h, pre=offsets, taps=captured)

    def hidden_payload(
        self,
        hidden: list[TensorValue],
        run: TrunkRun[Tensor, Tensor, dict[Glm5NextSparseMLA, list[Tensor]]],
    ) -> list[TensorValue] | Glm5NextDFlyTaps:
        """Names the hidden states this verify hands its proposer."""
        captured = run.taps
        if captured is None:
            return hidden
        layers = self.layers
        assert layers is not None
        # A block verify runs each paired layer exactly once, so each
        # layer holds one captured call over the merged window.
        config = self.state.language_model.config
        selections: list[list[TensorValue]] = []
        for layer in layers:
            calls = captured[layer]
            assert len(calls) == 1, (
                f"a block verify captures one selection per paired layer,"
                f" got {len(calls)}"
            )
            # One shard per replica suffices: the selection is replicated
            # across a replica's TP ranks, which the device run checks.
            selections.append(
                [
                    TensorValue(
                        calls[0].local_shards[
                            replica * config.devices_per_replica
                        ]
                    )
                    for replica in range(config.data_parallel_degree)
                ]
            )
        return Glm5NextDFlyTaps(hidden=hidden, selections=selections)


def _graph_splits(batch: SequentialBatch | BlockBatch) -> Tensor | None:
    """Returns the replicas' first requests as a tensor, ``None`` without DP."""
    splits = batch_data_parallel_splits(batch)
    return None if splits is None else Tensor.from_graph_value(splits)


def _verify_head(language_model: Glm5NextTextModel) -> LogitsHead:
    """Returns the head that scores a verify's window."""
    return language_model.logits_head(
        replica=replica_scorer(language_model.lm_head.weight)
    )


def _data_parallel_batch(
    batch: SequentialBatch[Any, Any, Any] | BlockBatch[Any, Any, Any],
) -> DataParallelBatch | None:
    """Returns what splits the merged window's rows over the replicas.

    Args:
        batch: The iteration's batch, whose merged window the replicas
            split.
    """
    if batch.data_parallel_degree == 1:
        return None
    if isinstance(batch, BlockBatch):
        host_offsets = batch.host_merged_offsets
        splits = batch.data_parallel_splits
    else:
        assert batch.distributed is not None
        host_offsets = batch.distributed.host_merged_offsets
        splits = batch.distributed.data_parallel_splits
    assert host_offsets is not None and splits is not None, (
        "a data-parallel verify needs the window's host offsets and the"
        " replica splits"
    )
    return DataParallelBatch(
        host_input_row_offsets=Tensor.from_graph_value(host_offsets).cast(
            DType.int64
        ),
        splits=Tensor.from_graph_value(splits),
    )


def _roll_forward(
    state: Glm5NextSpecState, batch: SequentialBatch | BlockBatch
) -> None:
    assert batch.num_accepted is not None
    # Each replica rolls back on its own device; otherwise device 0 plans.
    devices = (
        [offsets.device for offsets in batch.merged_offsets_per_dev]
        if batch.data_parallel_degree > 1
        else [batch.device0]
    )
    state.roll_forward(
        _state(batch),
        merged_offsets=batch.merged_offsets,
        merged_offsets_per_dev=batch.merged_offsets_per_dev,
        num_accepted=batch.num_accepted,
        num_draft_tokens=[
            batch_verify_width_scalar(batch, device) for device in devices
        ],
        device=batch.device0,
        data_parallel_splits=(
            batch_data_parallel_splits(batch)
            if batch.data_parallel_degree > 1
            else None
        ),
        # A per-row step merges each row's own draft count, not the width.
        merged_drafts=batch.verify_lengths,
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
    del speculative
    return Glm5NextMTPProposer(draft, state)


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
    step_hidden_tap = TapSpec((-1,), rows=LogitRows.ALL, per_device=True)
    uses_thinking_phase = True
    supports_zero_draft_rows = False
    takes_distributed_inputs = True

    def __init__(self, draft: Glm5NextMTP, state: Glm5NextSpecState) -> None:
        self.draft = draft
        self.state = state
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
        self.state.replay_draft_tail(_state(batch))
        # Every row's hidden state and the logits of each request's last
        # ``return_n_logits`` rows, which the driver gathers at the accepted
        # position. Under data parallelism the hidden states, selection and
        # logits stay with their replica.
        hidden = list(h.local_shards)
        reuse = list(selection.local_shards)
        rows = gather_per_shard(
            h,
            verify_rows(
                Tensor.from_shard_values(
                    batch.query_offsets_per_dev,
                    DeviceMapping.replicated(self.mesh),
                ),
                batch.return_n_logits,
                splits=batch_data_parallel_splits(batch),
                degree=batch.data_parallel_degree,
                mesh=self.mesh,
                name="mtp_prefill_rows",
                local_offsets=offsets,
                broadcast_range=True,
            ),
            degree=batch.data_parallel_degree,
        )
        if batch.data_parallel_degree > 1:
            return Proposed(
                logits=None,
                replica_logits=self._replica_project(rows),
                hidden=hidden,
                reuse=reuse,
            )
        return Proposed(logits=self._project(rows), hidden=hidden, reuse=reuse)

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

    def _replica_project(self, rows: Tensor) -> list[Tensor]:
        return replica_scorer(
            self.language_model.lm_head.weight, self.draft.shared_head_norm
        )(rows)

    def _project(self, h: Tensor) -> Tensor:
        return project_to_logits(
            h,
            self.draft.shared_head_norm,
            self.language_model.lm_head,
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


_BASE = TargetAdapter(
    primary_kv=MLA_CACHE_KEY,
    verify=verify,
    ep_input_tree=ep_input_tree,
    batch_distributed_buffers=batch_distributed_buffers,
    check=check,
    sequential_proposer=sequential_proposer,
    # A prompt row commits in every leaf: the KDA recurrence wherever its head
    # count routes it, the conv window at its last token, its replayed rings.
    verify_takes_prefill_rows=_takes_prefill_rows,
    verify_commits_long_rows=True,
    # The MTP layer reads the collapsed residual, the embedding and the head
    # the last stage builds, and the last slot of its caches.
    speculates_on_last_stage=True,
    # A per-row DFly2 verify's width read is Dim("merged_seq_len"), a dim
    # this graph pins nowhere else.
    merged_rows_marker_methods=frozenset({"dfly"}),
)


# DFly2's block driver calls the target through its own adapter: the
# verify taps the paired layers' selections and the proposer runs the
# drafter on the target's cache. The lookup defers the import, because
# the dfly adapter's proposer reads this module's state helpers.
def _load_dfly_adapter() -> TargetAdapter:
    from . import dfly_spec_adapters

    return dfly_spec_adapters.ADAPTER


ADAPTER = replace(
    _BASE,
    by_method=LazyByMethod("dfly", _load_dfly_adapter),
)
