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
"""Block spec-decode adapters for a ModuleV3 MiMo-V2 target.

The target verifies through :class:`~.mimo_v2.MiMoV2Decoder`'s own pass.
The DFlash proposer lives with its drafter, under :mod:`.dflash`; this module
only binds that proposer to the live target, which it reads for its embedding
and head. Both run on ``Tensor`` values.

Mach's block-spec executor binds this pairing's export and the graph-API
pairing's through one slot map, so the graph takes its signal buffers where
the graph-API signature declares them, on every device count. Under
data-parallel attention the target splits the merged batch over its
one-device replicas, and each replica's full drafter drafts its own rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from max.graph import TensorValue
from max.nn.ep import init as ep_init
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.speculative._tensor_compat import (
    as_graph_values,
    as_tensors,
)
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import Verified
from max.pipelines.speculative.unified_graph_ops import mask_padded_tail
from max.tensor import Tensor

from .dflash import DFlashMiMoV2
from .dflash.proposer import DFlashMiMoV2Proposer
from .mimo_v2 import MiMoV2Decoder
from .model_config import FULL, SLIDING

if TYPE_CHECKING:
    from max.pipelines.speculative.block_driver import BlockProposer
    from max.pipelines.speculative.config import SpeculativeConfig
    from max.pipelines.speculative.spec_adapters import VerifyFn

__all__ = ["ADAPTER", "MiMoV2BlockTarget"]

_Batch = BlockBatch[Tensor, Tensor, Tensor]

_SIGNAL_BUFFER_INDEX = 3
"""After ``tokens``, ``input_row_offsets`` and ``return_n_logits``, before
the KV tree."""


class MiMoV2BlockTarget:
    """The ModuleV3 MiMo-V2 target over the merged rows, returning its taps.

    Acceptance samples its recovered and bonus tokens from these logits, so
    they carry the ``lm_head`` padding rows at negative infinity. With
    ``replica_logits`` under data parallelism, each replica's rows of them
    stay on its own device, where the driver judges its proposals.
    """

    def __init__(
        self,
        target: MiMoV2Decoder,
        *,
        vocab_size: int,
        sampleable_vocab_size: int,
    ) -> None:
        self.target = target
        self.vocab_size = vocab_size
        self.sampleable_vocab_size = sampleable_vocab_size
        self.replica_logits = False
        # Only data-parallel attention declares the distributed inputs; the
        # tensor-parallel export's slots stay those Mach already binds.
        self.takes_distributed_inputs = target.dp_attention

    def __call__(
        self, batch: SequentialBatch | BlockBatch
    ) -> Verified[list[TensorValue]]:
        """Verifies the batch's blocks against the target."""
        assert isinstance(batch, BlockBatch)
        # The driver runs on graph values, the target on Tensors.
        verified: Verified[list[TensorValue]] = as_graph_values(
            self._verify(as_tensors(batch))
        )
        return verified

    def _verify(self, batch: _Batch) -> Verified[list[Tensor], Tensor]:
        # The paged-cache kernels take the same cache leaves as graph values,
        # so the buffers the kernels write in place stay buffers through the
        # round trip.
        assert self.target.ep_config is None or batch.ep_inputs is not None, (
            "a target built with an EP config must get the graph's EP input"
            " buffers"
        )
        ep = ep_init.flat_buffers(
            self.target.ep_config,
            batch.ep_inputs or (),
            self.target.norm.weight.mesh,
        )
        kv_by_group = {
            FULL: as_graph_values(list(batch.kv_collections)),
            SLIDING: as_graph_values(list(batch.passthrough_kv[SLIDING])),
        }
        replica_logits: list[Tensor] | None = None
        if self.replica_logits and batch.data_parallel_degree > 1:
            assert batch.host_merged_offsets is not None
            assert batch.data_parallel_splits is not None
            per_replica, taps = self.target.replica_verify(
                batch.merged_tokens,
                batch.return_n_logits,
                batch.merged_offsets,
                kv_by_group,
                ep,
                batch.host_merged_offsets,
                batch.data_parallel_splits,
                batch.verify_lengths,
                batch.merged_live_ends,
                batch.data_parallel_degree,
            )
            replica_logits = [
                self._sampleable(logits) for logits in per_replica
            ]
            logits = replica_logits[0]
        else:
            joined, taps = self.target.verify(
                batch.merged_tokens,
                batch.return_n_logits,
                batch.merged_offsets,
                kv_by_group,
                ep=ep,
                host_merged_offsets=batch.host_merged_offsets,
                data_parallel_splits=batch.data_parallel_splits,
                verify_lengths=batch.verify_lengths,
                merged_live_ends=batch.merged_live_ends,
                data_parallel_degree=batch.data_parallel_degree,
            )
            logits = self._sampleable(joined.local_shards[0])
        n_devices = batch.n_devs
        # Device-major, as the graph-API target's capture tail is: the
        # proposer rebuilds one tensor per tap from the copies -- replicated
        # over tensor parallelism, one replica's rows each under data
        # parallelism.
        hidden = [
            taps[t].local_shards[d]
            for d in range(n_devices)
            for t in range(len(taps))
        ]
        return Verified(
            logits=logits, hidden=list(hidden), replica_logits=replica_logits
        )

    def _sampleable(self, logits: Tensor) -> Tensor:
        """``logits`` with the ids past the sampleable vocabulary masked."""
        return Tensor.from_graph_value(
            mask_padded_tail(
                TensorValue(logits), self.vocab_size, self.sampleable_vocab_size
            )
        )


def verify(
    target: Any,
    target_config: Any,
    hidden_states: ReturnHiddenStates,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a ModuleV3 MiMo-V2 target, returning its taps.

    Raises:
        ValueError: If the target wasn't built to return selected layers,
            which only block drafts read.
    """
    if hidden_states != ReturnHiddenStates.SELECTED_LAYERS:
        raise ValueError(
            "A ModuleV3 MiMo-V2 target verifies only for block drafts, which"
            f" read selected layers. Got {hidden_states.value}."
        )
    assert isinstance(target, MiMoV2Decoder)
    return MiMoV2BlockTarget(
        target,
        vocab_size=target_config.vocab_size,
        sampleable_vocab_size=draft_config.sampleable_vocab_size,
    )


def ep_input_tree(target: Any) -> object | None:
    """Returns the group that names the target's EP buffers, if EP is on."""
    assert isinstance(target, MiMoV2Decoder)
    if target.ep_config is None:
        return None
    return ep_init.payload_types(target.ep_config)


def block_proposer(
    verify: VerifyFn,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> BlockProposer[Any, Any, Any, Any, Any]:
    """Returns the DFlash proposer.

    It reads the verified target's embedding and head.
    """
    assert isinstance(verify, MiMoV2BlockTarget)
    assert isinstance(draft, DFlashMiMoV2)
    verify.replica_logits = speculative.draft_probs_layout == "replica"
    proposer = DFlashMiMoV2Proposer(
        draft,
        verify.target,
        num_speculative_tokens=speculative.draft_width,
        sampleable_vocab_size=draft_config.sampleable_vocab_size,
    )
    proposer.confidence_outputs = speculative.per_row_verify
    proposer.per_replica_head = speculative.draft_head_parallelism == "replica"
    proposer.per_replica_probs = verify.replica_logits
    return proposer


ADAPTER = TargetAdapter(
    primary_kv=FULL,
    verify=verify,
    block_proposer=block_proposer,
    ep_input_tree=ep_input_tree,
    # Where Mach binds them for the graph-API pairing's export too.
    signal_buffer_index=_SIGNAL_BUFFER_INDEX,
    verify_takes_prefill_rows=always_takes_prefill_rows,
    # The per-row width read needs the merged-rows host marker to pin
    # merged_seq_len.
    merged_rows_marker_methods=frozenset({"dflash"}),
)
