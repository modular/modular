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
"""Block spec-decode adapters for a Nemotron-H target and its DSpark draft.

The target side is the Mamba rollback. A KV cache is rewound by moving a
length pointer, but each token a Mamba layer reads is already folded into a
fixed-size state, so a verify that may reject its drafts must not advance the
live state. Each step therefore runs

1. **verify**: run the target over the anchor and its drafts on the live state
   pools with their ``update_state`` flag clear, so the live rows keep their
   pre-verify value, capturing the rows each Mamba layer's two state updates
   consumed;
2. **accept**: the driver compares the drafts to the target's samples;
3. **replay**: advance the live rows by exactly the accepted rows, from the
   captured inputs, with the verify's arithmetic. A step with no drafts has
   nothing to reject, so its verify sets the flag and advances the live rows
   itself, and there is nothing to replay (see
   :mod:`.state_rollback`).

A prefill row riding a mixed verify step also commits in the verify itself,
whatever its flag says (see :mod:`.state_rollback`).

Step 3 belongs to the proposer's ``materialize``: the first phase after the
accepted count settles, and the last before anything reads the live state.

The DSpark draft (``dspark_qwen3``) embeds and projects through the target's
embedding and head, so its proposer lives here, beside the target it reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from max import functional as F
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType, TensorValue, ops
from max.nn._graph_ops import argmax_with_bias
from max.nn._graph_ops.state_space import verify_width_operand
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import RecurrentStateInputsPerDevice
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.speculative._tensor_compat import as_graph_values
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
    DraftSampler,
    block_kv_with_dispatch,
)
from max.pipelines.speculative.draft_prefix import (
    merged_offsets_on_mesh,
    verify_rows,
)
from max.pipelines.speculative.draft_scores import (
    top_token_logit,
)
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import Verified, require_tap
from max.pipelines.speculative.unified_graph_ops import broadcast_per_device
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .layers.mamba2 import (
    MambaReplayCapture,
    MambaReplayInputs,
    NemotronHMamba2Mixer,
)
from .model_config import ATTN_CACHE_KEY, STATE_CACHE_KEY, LayerKind
from .nemotron_h import NemotronH, _distributed_state
from .state_rollback import (
    replay_plan,
    replay_state_pools,
    verify_update_state,
    verify_window,
)

if TYPE_CHECKING:
    from max.pipelines.speculative.block_driver import BlockProposer
    from max.pipelines.speculative.config import SpeculativeConfig
    from max.pipelines.speculative.spec_adapters import VerifyFn

__all__ = [
    "ADAPTER",
    "DSparkNemotronHProposer",
    "NemotronHBlockTarget",
]


def _replicate(value: Tensor, mesh: DeviceMesh) -> Tensor:
    """Places a single-device tensor on every device of ``mesh``."""
    if mesh.num_devices > 1:
        return F.distributed_broadcast(value, mesh)
    return value.to(mesh)


def _from_shards(values: Sequence[TensorValue], mesh: DeviceMesh) -> Tensor:
    """One replicated tensor from each device's copy."""
    return Tensor.from_shard_values(
        list(values), DeviceMapping.replicated(mesh)
    )


def _shards(value: Tensor) -> list[TensorValue]:
    """Each device's shard of ``value``, as graph values."""
    return [TensorValue(shard) for shard in value.local_shards]


@dataclass
class _Verified:
    """What a verify leaves for the replay that follows it in the same step."""

    replays: tuple[MambaReplayCapture, ...]
    window_offsets: TensorValue
    verify_width: TensorValue
    """The ``[0..K]`` operand the replay's fold reads the verify width from."""
    state: Sequence[RecurrentStateInputsPerDevice[TensorValue, Any]]
    merged_offsets: TensorValue
    """The merged offsets the per-row replay counts read; unused otherwise."""
    verify_lengths: TensorValue | None
    """The per-row merged draft counts, ``None`` on a fixed-``K`` export."""


class NemotronHBlockTarget:
    """Verifies on read-only live state, then replays the accepted prefix.

    The state leaves ride in the batch's ``passthrough_kv``: per device, the
    live conv and SSM pools, in the order
    ``NemotronHConfig.construct_kv_params`` declares them.
    The state leaves ride in the batch's ``passthrough_kv``: per device, the
    live conv and SSM pools, in the order ``NemotronHConfig.construct_kv_params``
    declares them.
    """

    def __init__(self, target: NemotronH) -> None:
        self.target = target
        self.mesh: DeviceMesh = target.backbone.norm_f.weight.mesh
        self._verified: _Verified | None = None
        self._mambas = [
            block.mixer
            for block, kind in zip(
                target.backbone.layers, target.backbone.layer_kinds, strict=True
            )
            if kind is LayerKind.MAMBA
        ]

    def __call__(
        self, batch: SequentialBatch | BlockBatch
    ) -> Verified[list[TensorValue]]:
        """Runs the target over the block batch."""
        assert isinstance(batch, BlockBatch)
        state: list[RecurrentStateInputsPerDevice[TensorValue, Any]] = []
        for leaves in batch.passthrough_kv[STATE_CACHE_KEY]:
            assert isinstance(leaves, RecurrentStateInputsPerDevice)
            state.append(leaves)
        assert len(state) == batch.n_devs
        for device_state in state:
            if len(device_state.leaves) != 2:
                raise ValueError(
                    "Speculative Nemotron-H needs the live conv and SSM state"
                    f" leaves; the KV cache declares {len(device_state.leaves)}"
                    " state leaves."
                )
        # Drafts are verified without advancing the live rows, which keep
        # their pre-verify value for the replay.
        update_state, verify_width = self._operands(batch, state)
        live_state = _distributed_state(
            list(state), DeviceMapping.replicated(self.mesh)
        )
        window_rows, window_offsets = verify_window(
            batch.merged_offsets,
            batch.num_draft_tokens,
            batch.device0,
            batch.verify_lengths,
        )
        offsets = merged_offsets_on_mesh(
            batch.merged_offsets_per_dev, self.mesh
        )
        outputs, hidden, replays = self.target.verify(
            tokens=Tensor.from_graph_value(batch.merged_tokens),
            logit_rows=verify_rows(
                offsets,
                Tensor.from_graph_value(batch.return_n_logits),
                lengths=Tensor.from_graph_value(batch.verify_lengths)
                if batch.verify_lengths is not None
                else None,
                broadcast_range=batch.verify_lengths is not None,
            ),
            input_row_offsets=offsets,
            kv_collection=PagedCacheValues.from_upstream(
                batch.kv_collections, DeviceMapping.replicated(self.mesh)
            ),
            state=live_state,
            capture_rows=_replicate(
                Tensor.from_graph_value(window_rows), self.mesh
            ),
            update_state=update_state,
            verify_width=Tensor.from_graph_value(verify_width),
        )
        self._verified = _Verified(
            replays=replays,
            window_offsets=window_offsets,
            verify_width=verify_width,
            state=state,
            merged_offsets=batch.merged_offsets,
            verify_lengths=batch.verify_lengths,
        )
        assert outputs.logits is not None
        # VARIABLE logits, then the taps concatenated; one copy per device. The
        # driver runs on graph values, so hand it those.
        return Verified(
            logits=as_graph_values(outputs.logits),
            hidden=as_graph_values(list(hidden.local_shards)),
        )

    def roll_forward(self, batch: BlockBatch) -> None:
        """Replays the verify's accepted prefix onto the live state.

        Must run after the accepted count is known and before anything reads
        the live pools.
        """
        verified, self._verified = self._verified, None
        assert verified is not None, "roll_forward needs the verify's captures"
        assert batch.num_accepted is not None
        device0 = batch.device0
        k = batch.num_draft_tokens
        per_row = verified.verify_lengths is not None
        replay_bounds = replay_plan(
            verified.window_offsets,
            batch.num_accepted,
            k,
            device0,
            merged_offsets=verified.merged_offsets if per_row else None,
            verify_lengths=verified.verify_lengths,
            verify_width=verified.verify_width if per_row else None,
        )
        bounds_per_device = broadcast_per_device(
            replay_bounds, batch.signal_buffers, batch.n_devs
        )
        for device in range(batch.n_devs):
            live_conv, live_ssm = verified.state[device].leaves
            replay_state_pools(
                self._captures(verified.replays, device),
                live_conv.pool,
                live_ssm.pool,
                live_conv.live_row_ids,
                live_ssm.live_row_ids,
                bounds_per_device[device],
                batch.merged_offsets_per_dev[device],
                verified.verify_width,
            )

    def _operands(
        self,
        batch: BlockBatch,
        state: Sequence[RecurrentStateInputsPerDevice[Any, Any]],
    ) -> tuple[Tensor, TensorValue]:
        """Returns the verify's ``update_state`` flags and width operand.

        Both read the batch's verify width, which is ``K`` on a fixed-K
        export and the per-row step's packed width otherwise: zero on a
        context step, so the verify commits every row itself.
        """
        update_state = _from_shards(
            [
                verify_update_state(
                    batch.verify_width,
                    device_state.leaves[0].live_row_ids.shape[1],
                    device_state.leaves[0].live_row_ids.device,
                )
                for device_state in state
            ],
            self.mesh,
        )
        return update_state, verify_width_operand(batch.verify_width)

    def _captures(
        self,
        replays: tuple[MambaReplayCapture, ...],
        device: int,
    ) -> list[MambaReplayInputs[TensorValue]]:
        """One device's replay inputs of every Mamba layer, in layer order."""
        assert len(replays) == len(self._mambas)
        captures = []
        for mixer, capture in zip(self._mambas, replays, strict=True):
            assert isinstance(mixer, NemotronHMamba2Mixer)
            A, dt_bias = (
                TensorValue(t.local_shards[device])
                for t in mixer.replay_statics(DType.bfloat16)
            )
            captures.append(
                MambaReplayInputs(
                    projected=TensorValue(
                        capture.projected.local_shards[device]
                    ),
                    convolved=TensorValue(
                        capture.convolved.local_shards[device]
                    ),
                    A=A,
                    dt_bias=dt_bias,
                )
            )
        return captures

    def ep_input_types(self) -> Sequence[TensorType | BufferType]:
        """No expert-parallel inputs: this target shards nothing that way."""
        return ()


class DSparkNemotronHProposer:
    """The DSpark block draft: the target's embedding and head, its own blocks.

    The block is ``[anchor, mask x (block_size - 1)]`` and its first slot
    predicts nothing: ``samples_from_anchor`` is ``False``, as the draft's
    ``sample_from_anchor: false`` says, and a block of 8 carries 7 drafts.
    The draft is ``dspark_qwen3``'s ``DSparkQwen3``, which builds on this
    package's layers and so is not imported here.
    """

    samples_from_anchor = False
    supports_zero_draft_rows = False
    # Set by the factory under per-row verify; the driver's gate reads it
    # and the head then returns scores beside the drafts.
    confidence_outputs = False

    def __init__(
        self,
        draft: Any,
        target: NemotronHBlockTarget,
        *,
        block_size: int,
        mask_token_id: int,
        hidden_size: int,
    ) -> None:
        self.draft = draft
        self.target = target
        self.block_size = block_size
        self.mask_token_id = mask_token_id
        self.hidden_size = hidden_size
        self.mesh = target.mesh

    def materialize(
        self,
        batch: BlockBatch,
        target_hidden: list[TensorValue],
        ctx_kv: list[Any],
    ) -> None:
        """Loads the draft's weights and binds it to the target."""
        # The first phase after the accepted count settles, and the last
        # before anything reads the live state pools.
        self.target.roll_forward(batch)

        # Every merged row is written, including the rows of rejected drafts:
        # the draft's cache lengths advance by the committed rows only, so the
        # rest is overwritten by the next step's context.
        taps = _from_shards(target_hidden, self.mesh)
        self.draft.materialize(
            self.draft.project_context(taps),
            PagedCacheValues.from_upstream(
                ctx_kv, DeviceMapping.replicated(self.mesh)
            ),
            _from_shards(batch.merged_offsets_per_dev, self.mesh),
        )

    def embed_block(
        self, batch: BlockBatch, block_ids: TensorValue
    ) -> list[TensorValue]:
        """Embeds a block of draft tokens."""
        ids = _replicate(Tensor.from_graph_value(block_ids), self.mesh)
        embedded = self.target.target.backbone.embeddings(ids)
        # The anchor embeds as the target embeds it; the draft's own trained
        # row replaces the target's untrained one at every mask slot.
        is_mask = (ids == self.mask_token_id).unsqueeze(-1)
        embedded = F.where(
            is_mask,
            self.draft.mask_embedding.to(embedded.mapping),
            embedded,
        )
        return _shards(embedded)

    def forward_block(
        self,
        batch: BlockBatch,
        embeds: list[TensorValue],
        offsets: list[TensorValue],
        block_kv: list[Any],
    ) -> list[TensorValue]:
        """Runs the draft over one block."""
        hidden = self.draft.forward_block(
            _from_shards(embeds, self.mesh),
            PagedCacheValues.from_upstream(
                block_kv_with_dispatch(block_kv, self.block_size),
                DeviceMapping.replicated(self.mesh),
            ),
            _from_shards(offsets, self.mesh),
        )
        return _shards(hidden)

    def head(
        self,
        batch: BlockBatch,
        block_hs: list[TensorValue],
        accepted: Accepted,
        sampler: DraftSampler,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        """Samples each block position and keeps the accepted prefix.

        Under :attr:`confidence_outputs` the drafts come back beside one
        float32 score per position, the top token's log-odds of the same
        biased logits the drafts were picked from.
        """
        k = self.block_size
        drafts = k - 1
        hidden = _from_shards(block_hs, self.mesh)
        # Drop the anchor slot: it carries the committed token, not a draft.
        drafted = hidden.reshape([-1, k, self.hidden_size])[:, 1:, :]
        # The draft ships no head; the target's reads the draft's own final
        # norm's output, not the target's.
        logits = self.target.target.lm_head(
            drafted.reshape([-1, self.hidden_size])
        )
        logits = F.allgather(logits, tensor_axis=-1)
        # A greedy draft takes each position's argmax of base + bias in one
        # fused pass that reads the logits in place and adds in float32 in
        # registers, the same index as an argmax of the float32 sum. The
        # sampled draft keeps the float32 logits its sampler draws from.
        fused_argmax = (
            isinstance(sampler, ArgmaxDraftSampler)
            and TensorValue(logits.local_shards[0]).device != DeviceRef.CPU()
        )
        if not fused_argmax:
            logits = logits.cast(DType.float32)
        vocab = logits.shape[-1]
        base = TensorValue(logits.local_shards[0]).reshape(
            ("batch_size", drafts, vocab)
        )
        # The Markov correction is sequential: each position's bias reads the
        # token sampled before it, and the anchor for the first.
        head = self.draft.markov_head
        previous = accepted.next_tokens
        sampled: list[TensorValue] = []
        scores: list[TensorValue] = []
        for step in range(drafts):
            bias = TensorValue(head.bias(Tensor.from_graph_value(previous)))
            if fused_argmax:
                if self.confidence_outputs:
                    # The score rides the argmax scan; a separate
                    # top_token_logit pass would rescan the vocabulary.
                    previous, score = argmax_with_bias(
                        base, bias, position=step, with_score=True
                    )
                    scores.append(ops.unsqueeze(score, axis=1))
                else:
                    previous = argmax_with_bias(base, bias, position=step)
            else:
                corrected = base[:, step, :] + bias.cast(DType.float32)
                previous = sampler.sample_next(corrected, step)
                if self.confidence_outputs:
                    scores.append(
                        ops.unsqueeze(top_token_logit(corrected), axis=1)
                    )
            sampled.append(ops.unsqueeze(previous, axis=1))
        drafts_out = ops.concat(sampled, axis=1)
        if not self.confidence_outputs:
            return drafts_out
        return drafts_out, ops.concat(scores, axis=1)


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify on read-only live state, replayed as it proposes."""
    del target_config
    assert isinstance(target, NemotronH)
    if len(target.taps) != 1:
        raise ValueError(
            "A Nemotron-H target verifies one hidden-state tap, not"
            f" {len(target.taps)}."
        )
    built = target.taps[0]
    declared = tuple(draft_config.target_layer_ids)
    message = "A Nemotron-H target verifies only its configured hidden state."
    if (
        not built.layers
        or any(layer < 0 for layer in built.layers)
        or built.layers != declared
    ):
        raise ValueError(f"{message} Got {built}.")
    if (
        built.final_norm
        or built.rows is not LogitRows.ALL
        or not built.per_device
    ):
        raise ValueError(f"{message} Got {built}.")
    require_tap(
        tap,
        layers=declared,
        final_norm=False,
        per_device=True,
        rows=LogitRows.ALL,
        message=message,
    )
    return NemotronHBlockTarget(target)


def block_proposer(
    verify: VerifyFn,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> BlockProposer[list[TensorValue], list[TensorValue]]:
    """Returns the DSpark proposer, which replays the verify's state."""
    assert isinstance(verify, NemotronHBlockTarget)
    proposer = DSparkNemotronHProposer(
        draft,
        verify,
        block_size=draft_config.block_size,
        mask_token_id=draft_config.mask_token_id,
        hidden_size=draft_config.hidden_size,
    )
    # The per-row export's gate: the driver refuses a proposer that
    # declares no confidence outputs.
    proposer.confidence_outputs = speculative.per_row_verify
    return proposer


def check(speculative: SpeculativeConfig, structured_output: bool) -> None:
    """Rejects synthetic acceptance.

    Raises:
        ValueError: If synthetic acceptance is set.
    """
    del structured_output
    if speculative.synthetic_acceptance_rate is not None:
        raise ValueError(
            "Synthetic acceptance would bypass the Mamba state rollback's"
            " accepted-length plan; it is not supported on Nemotron-H."
        )


ADAPTER = TargetAdapter(
    primary_kv=ATTN_CACHE_KEY,
    verify=verify,
    check=check,
    # Mach's Nemotron-H DSpark graph takes no ``in_thinking_phase``.
    relaxed_thinking_acceptance=False,
    # The conv and scan kernels commit a prefill row's state in the verify itself.
    verify_commits_long_rows=True,
    verify_takes_prefill_rows=always_takes_prefill_rows,
    block_proposer=block_proposer,
    # The per-row width read is Dim("merged_seq_len"), a dim Nemotron's
    # graph pins nowhere, so the merged-rows marker input is needed.
    per_row_verify_methods=frozenset({"dspark"}),
    merged_rows_marker_methods=frozenset({"dspark"}),
)
