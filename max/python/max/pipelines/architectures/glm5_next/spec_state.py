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
"""GLM-5.3-Flash's per-request state across a speculative verify, on ModuleV3.

Three state kinds advance with every verified token, and none has a length
pointer to rewind:

- **KDA recurrent.** The verify reads the live pool without writing it and
  records each token's update in the verify ring, a scratch leaf of the state
  cache. The accepted records are folded into the live pool once the accepted
  count is known, as Qwen3.5 does for Gated DeltaNet.
- **KDA conv.** The verify leaves the window unwritten and the rollback
  places it at the accepted length from the copy the verify keeps of its
  input, inside the same ``kda_state_fold`` launch that folds the recurrent
  pool. Qwen3.5's Gated DeltaNet still replays its conv windows per layer
  through :func:`~max.pipelines.speculative.gated_delta_rollback.replay_conv_pools`.
- **Indexer tail ring.** It carries each sparse layer's incomplete k-pool,
  slot-indexed modulo ``index_kpool``, so a rejected draft's seed can
  overwrite a member the next step closes its pool with. The verify seeds
  nothing and the rollback seeds the accepted rows. The pooled keys a verify
  writes to the paged indexer cache need nothing: past the accepted length
  they are masked, and rewritten when that pool really closes. The MTP
  draft's first step runs its own indexer over the same window, after the
  target's rollback, so its ring is seeded once that step has run.

A window with no drafts has nothing to reject, so its verify lands all three on
the live pools and every rollback launch does nothing. The verify width that
decides this is a shape, which the ops read without a device sync.

The speculative driver hands its hooks one graph value per device; the
rollback joins them into tensors on the target's mesh, broadcasts the
batch-wide plan with :func:`~max.functional.distributed_broadcast`, and runs
each device's launches under :func:`~max.functional.call_on_mesh`.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager

from max import functional as F
from max.driver import Device
from max.dtype import DType
from max.graph import BufferValue, DeviceRef, Dim, TensorValue
from max.nn._graph_ops.state_space.kimi_delta import STATE_LAYOUT
from max.nn.kernels import kda_state_fold, mla_kpool_seed_tail
from max.nn.kv_cache import RecurrentStateInputsPerDevice
from max.pipelines.speculative.gated_delta_rollback import (
    accepted_row_plan,
    fold_lengths,
    replica_accept_inputs,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh
from max.tensor.sharding.action import PerShard

from .glm5_next import (
    Glm5Next,
    Glm5NextTextModel,
    cast_per_device,
    is_data_parallel,
    replica_mapping,
    replicate,
    state_leaf,
)
from .layers.indexer import PooledIndexer, TailDeferral
from .layers.indexer_inputs import KpoolTailReplayInputs
from .layers.kda import (
    KdaVerify,
    KimiDeltaAttention,
    carries_prompt_row,
    verify_width_operand,
)
from .layers.kda_replay import KdaReplayInputs
from .layers.sparse_mla import Glm5NextSparseMLA
from .state_cache import (
    CONV_LEAF_ID,
    RECURRENT_LEAF_ID,
    TAIL_RING_LEAF_ID,
    VERIFY_RING_LEAF_ID,
    has_verify_ring,
)

__all__ = [
    "Glm5NextSpecState",
    "deferred_seed_offsets",
    "fold_kda_state_pools",
    "replay_tail_seeds",
    "seed_tails",
]

_StateInputs = Sequence[RecurrentStateInputsPerDevice[TensorValue, BufferValue]]


def _dim_scalar(dim: Dim, device: Device, dtype: DType) -> Tensor:
    """Returns ``dim`` as a scalar built on ``device``.

    Built there rather than copied from the host, which a device graph
    capture could not replay.
    """
    shape = F.shape_to_tensor([dim])
    return F.range(
        shape[0], shape[0] + 1, out_dim=1, dtype=dtype, device=device
    )[0]


def deferred_seed_offsets(num_draft_tokens: Dim, row_offsets: Tensor) -> Tensor:
    """Returns the row offsets a verify's tail seed reads.

    The offsets themselves without drafts, so the forward lands the ring, and
    all zeros with them, which seeds no row and leaves the ring for the
    rollback.

    Args:
        num_draft_tokens: The verify's draft width ``K``.
        row_offsets: ``[batch + 1]`` uint32 offsets, the same on every device.
    """

    def seed_offsets(offsets: Tensor) -> Tensor:
        no_drafts = F.equal(
            _dim_scalar(num_draft_tokens, offsets.device, DType.uint32), 0
        )
        return offsets.cast(DType.uint32) * no_drafts.cast(DType.uint32)

    return F.call_on_mesh(
        seed_offsets, row_offsets.mesh, out_specs=row_offsets.mapping
    )(row_offsets)


def _qkv_windows(captures: Sequence[KdaReplayInputs]) -> list[Tensor]:
    """Returns one device's per-layer copies of the verify's conv input."""
    return [capture.qkv_window for capture in captures]


def fold_kda_state_pools(
    recurrent_pool: Tensor,
    recurrent_rows: Tensor,
    ring_pool: Tensor,
    ring_rows: Tensor,
    conv_pool: Tensor,
    conv_rows: Tensor,
    captures: Sequence[Sequence[KdaReplayInputs]],
    fold_accepted: Tensor,
    row_offsets: Tensor,
    verify_width: Tensor,
) -> None:
    """Applies the verify's accepted records to the live KDA pools.

    One launch per device folds the ring into the recurrent pool and places
    each request's conv window at its accepted length, and none runs at a
    verify width of zero.

    Args:
        recurrent_pool: The recurrent pool, still pre-verify.
        recurrent_rows: ``[num_layers, batch_size]`` state rows.
        ring_pool: The verify ring.
        ring_rows: ``[num_layers, batch_size]`` ring rows.
        conv_pool: The conv pool, still pre-verify.
        conv_rows: ``[num_layers, batch_size]`` conv rows.
        captures: Per-device, per-layer inputs the verify recorded; the fold
            reads each layer's ``qkv_window``.
        fold_accepted: ``[batch]`` records to fold, on one device, or
            already on the pools' mesh: one replica's records per device
            under data parallelism.
        row_offsets: ``[batch + 1]`` offsets of the verified window, which
            bound each row's fold.
        verify_width: The verify's width operand.
    """
    # A pipeline stage's row tables run over the shared pool's slots, padded
    # past the KDA layers the stage builds; its layers hold the first slots.
    built = len(captures[0])
    if recurrent_rows.shape[0] != built:
        recurrent_rows = recurrent_rows[:built]
        ring_rows = ring_rows[:built]
        conv_rows = conv_rows[:built]
    if fold_accepted.mesh != recurrent_pool.mesh:
        fold_accepted = replicate(fold_accepted, recurrent_pool.mesh)
    fold_accepted = cast_per_device(fold_accepted, DType.uint32)
    # The conv verify copies row `b` to window row `b * (K + 1)`, which is
    # not its offset in the verify once a prompt row rides it.
    window_width = Dim(verify_width.shape[0]) + 1

    def window_row_len(offsets: Tensor) -> Tensor:
        return _dim_scalar(window_width, offsets.device, DType.int32)

    kda_state_fold(
        recurrent_pool,
        ring_pool,
        recurrent_rows,
        ring_rows,
        fold_accepted,
        row_offsets,
        verify_width,
        conv_pool=conv_pool,
        conv_row_ids=conv_rows,
        qkv_windows=PerShard(map(_qkv_windows, captures)),
        window_row_len=F.call_on_mesh(
            window_row_len, row_offsets.mesh, out_specs=row_offsets.mapping
        )(row_offsets),
        state_layout=STATE_LAYOUT,
    )


def replay_tail_seeds(
    captures: Sequence[Sequence[KpoolTailReplayInputs]],
    tail: Tensor,
    row_indices: Tensor,
    replay_offsets: Tensor,
    num_draft_tokens: Tensor,
    mesh: DeviceMesh,
) -> None:
    """Seeds each indexer tail ring with the verify's accepted rows.

    The verify left every ring at its pre-verify members, so the seed over the
    accepted rows, from the pre-verify cache length, lands each ring where a
    forward over the accepted prefix alone would have. Without drafts the
    verify seeded the ring itself, and the offsets collapse to zero.

    Args:
        captures: Per-device, per-layer inputs the verify's indexers recorded.
        tail: The tail ring the indexers read, on ``mesh``.
        row_indices: Rows of the verify tensors the replay consumes.
        replay_offsets: ``[batch + 1]`` ragged offsets over those rows.
        num_draft_tokens: Scalar ``K`` on the device the plan lives on.
        mesh: The mesh the captures were recorded on.
    """
    has_drafts = (num_draft_tokens > 0).cast(replay_offsets.dtype)
    offsets = replicate((replay_offsets * has_drafts).cast(DType.uint32), mesh)
    seed_tails(captures, tail, replicate(row_indices, mesh), offsets, mesh)


def seed_tails(
    captures: Sequence[Sequence[KpoolTailReplayInputs]],
    tail: Tensor,
    rows: Tensor,
    offsets: Tensor,
    mesh: DeviceMesh,
) -> None:
    """Seeds each device's indexer tail rings from its own replay plan.

    Args:
        captures: Per-device, per-layer inputs the verify's indexers recorded.
        tail: The tail ring the indexers read, on ``mesh``.
        rows: Rows of each device's verify tensors the replay consumes, on
            ``mesh``.
        offsets: ``[batch + 1]`` uint32 ragged offsets over ``rows`` on
            ``mesh``, all zero where the verify drafted nothing.
        mesh: The mesh the captures were recorded on.
    """

    def seed(
        layer_captures: Sequence[KpoolTailReplayInputs],
        tail: Tensor,
        rows: Tensor,
        offsets: Tensor,
    ) -> None:
        for capture in layer_captures:
            mla_kpool_seed_tail(
                tail,
                F.gather(capture.k, rows, axis=0),
                F.gather(capture.gate, rows, axis=0),
                offsets,
                capture.cache_lengths,
                capture.slot_idx,
                capture.kpool,
                k_norm_weight=capture.k_norm_weight,
                k_norm_bias=capture.k_norm_bias,
                k_norm_epsilon=capture.k_norm_epsilon,
            )

    F.call_on_mesh(seed, mesh)(PerShard(captures), tail, rows, offsets)


class Glm5NextSpecState:
    """The ModuleV3 target's state capture, and the rollback it feeds.

    Used in this order: :meth:`capturing` around the target's verify,
    :meth:`roll_forward` once the accepted count is known, then
    :meth:`capturing_draft` around the draft's first step, which runs its own
    indexer over the verified window, and :meth:`replay_draft_tail` after it.
    Rolling forward before the count settles lands the state on a prefix the
    row never accepted, and seeding the draft's ring before its step has run
    lets that step seed it again, both silently.
    """

    def __init__(self, target: Glm5Next) -> None:
        self.target = target
        self.kda_captures: list[list[KdaReplayInputs]] = []
        """Per-device, per-KDA-layer conv inputs the verify recorded."""
        self.tail_captures: list[list[KpoolTailReplayInputs]] = []
        """Per-device tail-seed inputs of the target's sparse layers."""
        self.draft_tail_captures: list[list[KpoolTailReplayInputs]] = []
        """Per-device tail-seed inputs of the draft's first step."""
        self.num_draft_tokens: Dim | None = None
        """The verify's draft width ``K``, set when the verify is bound."""
        self.total_tokens: list[Dim] = []
        """The verified window's token count on each device, set when the
        verify is bound."""
        self.verify_width: Tensor | None = None
        """The verify width operand the forward and the rollback share.

        Both must read the same one: a forward that lands a window the
        rollback then replays or folds advances the state twice.
        """
        self._plan: tuple[Tensor, Tensor] | None = None
        """The accepted rows and their seed offsets on the target's mesh,
        which :meth:`roll_forward` builds and :meth:`replay_draft_tail`
        reuses. Each device holds its own replica's under data
        parallelism."""

    @property
    def language_model(self) -> Glm5NextTextModel:
        """The target's decoder stack and head."""
        return self.target.language_model

    @property
    def mesh(self) -> DeviceMesh:
        """The target's mesh, which every capture and rollback runs on."""
        mesh = self.language_model.mesh
        assert mesh is not None
        return mesh

    @property
    def rows(self) -> DeviceMapping:
        """The placement of the per-request state rows and plans.

        The same on every device under tensor parallelism; each replica's
        own under data parallelism.
        """
        if is_data_parallel(self.mesh):
            return replica_mapping(self.mesh)
        return DeviceMapping.replicated(self.mesh)

    @contextmanager
    def capturing(
        self,
        state: _StateInputs,
        num_draft_tokens: Dim,
        row_offsets: Tensor,
        total_tokens: Sequence[Dim],
        mixed_step_split: Tensor | None = None,
    ) -> Generator[None]:
        """Binds the target's state capture for the verify inside.

        Unwound on the way out, so the draft's own forward cannot append to
        the target's captures.

        Args:
            state: Per-device state leaves, the verify ring included.
            num_draft_tokens: The verify's draft width ``K``.
            row_offsets: The verified window's offsets on the target's
                mesh: the whole batch's on every device, or each replica's
                own under data parallelism.
            total_tokens: The window's token count on each device, which
                decides with ``row_offsets`` whether the verify carries a
                prompt row. Every KDA layer reads the one predicate: built
                per layer, it would be host work on every prefill step.
                The rollback plans its gathers over the same count.
            mixed_step_split: The step's host split record on the target's
                mesh, which names a mixed verify's prompt rows; ``None`` for
                none.

        Raises:
            ValueError: If the cache declares no verify ring.
        """
        if not all(map(has_verify_ring, state)):
            raise ValueError(
                "A GLM-5.3-Flash verify records its KDA recurrence into the"
                " verify ring, and the cache declares none; build the cache"
                " with the speculative config."
            )
        self._start_verify(num_draft_tokens)
        self.total_tokens = list(total_tokens)
        assert self.verify_width is not None
        prompt_row = [
            carries_prompt_row(
                self.verify_width.shape[0], total, offsets.shape[0] - 1
            )
            for total, offsets in zip(
                total_tokens, row_offsets.local_shards, strict=True
            )
        ]
        ring_pool, ring_rows = state_leaf(
            list(state), VERIFY_RING_LEAF_ID, self.rows, head_sharded=True
        )
        kda = KdaVerify(
            ring_pool=ring_pool,
            # The ring reads int32 rows: one cast of the table here, rather
            # than one per layer.
            ring_rows=cast_per_device(ring_rows, DType.int32),
            verify_width=self.verify_width,
            captures=self.kda_captures,
            carries_prompt_row=prompt_row,
            mixed_step_split=mixed_step_split,
        )
        tail = TailDeferral(
            seed_row_offsets=deferred_seed_offsets(
                num_draft_tokens, row_offsets
            ),
            captures=self.tail_captures,
        )
        attentions = [
            layer.self_attn for layer in self.language_model.layers.values()
        ]
        for attention in attentions:
            if isinstance(attention, KimiDeltaAttention):
                attention.verify = kda
            else:
                assert isinstance(attention, Glm5NextSparseMLA)
                attention.indexer.tail_deferral = tail
        try:
            yield
        finally:
            for attention in attentions:
                if isinstance(attention, KimiDeltaAttention):
                    attention.verify = None
                else:
                    assert isinstance(attention, Glm5NextSparseMLA)
                    attention.indexer.tail_deferral = None

    @contextmanager
    def capturing_draft(
        self, indexer: PooledIndexer, row_offsets: Tensor
    ) -> Generator[None]:
        """Binds the draft's tail capture for its first step inside.

        That step runs the draft's indexer over the same verified window, so
        its ring defers to :meth:`replay_draft_tail` like the target's defers
        to :meth:`roll_forward`.

        Args:
            indexer: The draft layer's indexer.
            row_offsets: The verified window's offsets, as :meth:`capturing`
                takes them.
        """
        assert self.num_draft_tokens is not None, "draft before verify"
        self.draft_tail_captures = [[] for _ in range(self.mesh.num_devices)]
        indexer.tail_deferral = TailDeferral(
            seed_row_offsets=deferred_seed_offsets(
                self.num_draft_tokens, row_offsets
            ),
            captures=self.draft_tail_captures,
        )
        try:
            yield
        finally:
            indexer.tail_deferral = None

    def _start_verify(self, num_draft_tokens: Dim) -> None:
        """Resets the captures for a verify of width ``num_draft_tokens``."""
        n_devs = self.mesh.num_devices
        self.kda_captures = [[] for _ in range(n_devs)]
        self.tail_captures = [[] for _ in range(n_devs)]
        self.num_draft_tokens = num_draft_tokens
        self.verify_width = verify_width_operand(num_draft_tokens)

    def roll_forward(
        self,
        state: _StateInputs,
        *,
        merged_offsets: TensorValue,
        merged_offsets_per_dev: Sequence[TensorValue],
        num_accepted: TensorValue,
        num_draft_tokens: Sequence[TensorValue],
        device: DeviceRef,
        data_parallel_splits: TensorValue | None = None,
        merged_drafts: TensorValue | None = None,
    ) -> None:
        """Lands the target's state leaves on the accepted prefix.

        Must run after the accepted count has been corrected for rows that
        carried no proposal, and before anything reads the live pools.

        Args:
            state: Per-device state leaves, the verify ring included.
            merged_offsets: Ragged offsets over the verified window.
            merged_offsets_per_dev: ``merged_offsets`` on each device.
            num_accepted: ``[batch]`` accepted draft tokens per request.
            num_draft_tokens: The verify's draft width as a scalar: one on
                ``device``, or one per device under data parallelism.
            device: The device the batch-wide tensors live on.
            data_parallel_splits: The first request of each replica, then the
                batch size, on the host; given under data parallelism, where
                each device rolls back only its own replica's requests.
            merged_drafts: ``[batch]`` drafts each row merged, on
                ``device``; ``None`` when every row merged the full width.
        """
        assert self.verify_width is not None, "roll_forward before capturing"
        assert self.num_draft_tokens is not None
        assert all(map(has_verify_ring, state)), "the cache declares no ring"
        if data_parallel_splits is None:
            fold_accepted, row_offsets = self._plan_batch(
                merged_offsets,
                merged_offsets_per_dev,
                num_accepted,
                num_draft_tokens[0],
                device,
                merged_drafts,
            )
        else:
            fold_accepted, row_offsets = self._plan_replicas(
                merged_offsets_per_dev,
                num_accepted,
                num_draft_tokens,
                data_parallel_splits,
                merged_drafts,
            )
        rows = self.rows
        conv_pool, conv_rows = state_leaf(
            list(state), CONV_LEAF_ID, rows, head_sharded=True
        )
        recurrent_pool, recurrent_rows = state_leaf(
            list(state), RECURRENT_LEAF_ID, rows, head_sharded=True
        )
        ring_pool, ring_rows = state_leaf(
            list(state), VERIFY_RING_LEAF_ID, rows, head_sharded=True
        )
        fold_kda_state_pools(
            recurrent_pool,
            recurrent_rows,
            ring_pool,
            ring_rows,
            conv_pool,
            conv_rows,
            self.kda_captures,
            fold_accepted,
            row_offsets,
            self.verify_width,
        )
        assert self._plan is not None
        seed_tails(
            self.tail_captures, self._tail_ring(state), *self._plan, self.mesh
        )

    def _plan_batch(
        self,
        merged_offsets: TensorValue,
        merged_offsets_per_dev: Sequence[TensorValue],
        num_accepted: TensorValue,
        num_draft_tokens: TensorValue,
        device: DeviceRef,
        merged_drafts: TensorValue | None,
    ) -> tuple[Tensor, Tensor]:
        """Plans the rollback of the whole batch, which every device holds.

        Returns:
            The records to fold, on ``device``, and the verify's offsets on
            the mesh; it keeps the tail-seed plan for the draft's ring too.
        """
        # The tail seeds gather from the verify's per-token tensors, which
        # hold a mixed verify's prompt rows whole.
        row_indices, replay_offsets = accepted_row_plan(
            merged_offsets,
            num_accepted,
            num_draft_tokens,
            self.total_tokens[0],
            device,
            merged_drafts,
        )
        has_drafts = (num_draft_tokens > 0).cast(replay_offsets.dtype)
        self._plan = (
            replicate(Tensor.from_graph_value(row_indices), self.mesh),
            replicate(
                Tensor.from_graph_value(
                    (replay_offsets * has_drafts).cast(DType.uint32)
                ),
                self.mesh,
            ),
        )
        replicated = DeviceMapping.replicated(self.mesh)
        return (
            Tensor.from_graph_value(
                fold_lengths(
                    merged_offsets,
                    num_accepted,
                    num_draft_tokens,
                    merged_drafts,
                )
            ),
            Tensor.from_shard_values(merged_offsets_per_dev, replicated),
        )

    def _plan_replicas(
        self,
        merged_offsets_per_dev: Sequence[TensorValue],
        num_accepted: TensorValue,
        num_draft_tokens_per_dev: Sequence[TensorValue],
        data_parallel_splits: TensorValue,
        merged_drafts: TensorValue | None,
    ) -> tuple[Tensor, Tensor]:
        """Plans each data-parallel replica's rollback on its own device.

        Each device verified only its replica's rows, so each folds and
        seeds from its own share of the accept, in its own row frame.

        Returns:
            Each replica's records to fold and its verify offsets, one shard
            per device; it keeps the tail-seed plan for the draft's ring too.
        """
        # Broadcast, not copied device to device: a peer copy merges the
        # devices' capture sequences under device graph capture.
        accepted_per_dev = replicate(
            Tensor.from_graph_value(num_accepted), self.mesh
        ).local_shards
        drafts_per_dev = (
            None
            if merged_drafts is None
            else [
                TensorValue(shard)
                for shard in replicate(
                    Tensor.from_graph_value(merged_drafts), self.mesh
                ).local_shards
            ]
        )
        replicas = replica_accept_inputs(
            merged_offsets_per_dev,
            [TensorValue(shard) for shard in accepted_per_dev],
            num_draft_tokens_per_dev,
            data_parallel_splits,
            prefix="glm5_next_rollback",
            merged_drafts_per_dev=drafts_per_dev,
        )
        fold_accepted, row_offsets, seed_rows, seed_offsets = [], [], [], []
        for replica, total_tokens in zip(
            replicas, self.total_tokens, strict=True
        ):
            row_indices, replay_offsets = accepted_row_plan(
                replica.merged_offsets,
                replica.num_accepted,
                replica.num_draft_tokens,
                total_tokens,
                replica.device,
                replica.merged_drafts,
                batch_dim=replica.batch_dim,
            )
            has_drafts = (replica.num_draft_tokens > 0).cast(
                replay_offsets.dtype
            )
            fold_accepted.append(
                fold_lengths(
                    replica.merged_offsets,
                    replica.num_accepted,
                    replica.num_draft_tokens,
                    replica.merged_drafts,
                    batch_dim=replica.batch_dim,
                )
            )
            row_offsets.append(replica.merged_offsets)
            seed_rows.append(row_indices)
            seed_offsets.append(
                (replay_offsets * has_drafts).cast(DType.uint32)
            )
        rows = self.rows
        self._plan = (
            Tensor.from_shard_values(seed_rows, rows),
            Tensor.from_shard_values(seed_offsets, rows),
        )
        return (
            Tensor.from_shard_values(fold_accepted, rows),
            Tensor.from_shard_values(row_offsets, rows),
        )

    def replay_draft_tail(self, state: _StateInputs) -> None:
        """Seeds the draft's tail ring with the verify's accepted rows.

        Must run after :meth:`roll_forward` and after the draft's first step.

        Args:
            state: Per-device state leaves, as :meth:`roll_forward` takes
                them. The draft's indexer shares the target's ring.
        """
        assert self._plan is not None, "draft tail replay before roll_forward"
        seed_tails(
            self.draft_tail_captures,
            self._tail_ring(state),
            *self._plan,
            self.mesh,
        )

    def _tail_ring(self, state: _StateInputs) -> Tensor:
        pool, _ = state_leaf(
            list(state), TAIL_RING_LEAF_ID, self.rows, head_sharded=False
        )
        return pool
