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
from max.nn.common_layers.lm_head import mask_padded_tail
from max.nn.ep import init as ep_init
from max.nn.outputs import TapSpec
from max.pipelines.lib.role_contracts import VisionInputs
from max.pipelines.speculative._tensor_compat import (
    as_graph_values,
    as_tensors,
)
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.draft_prefix import merged_offsets_on_mesh
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import Verified, require_tap
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping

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
    they carry the ``lm_head`` padding rows at negative infinity. Under data
    parallelism each replica's rows of them stay on its own device, where
    the driver judges its proposals.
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
        # The driver's own per-device offsets, so no broadcast of its own.
        offsets = merged_offsets_on_mesh(
            batch.merged_offsets_per_dev, self.target.norm.weight.mesh
        )
        replica_logits: list[Tensor] | None = None
        if batch.data_parallel_degree > 1:
            assert batch.host_merged_offsets is not None
            assert batch.data_parallel_splits is not None
            out = self.target.replica_verify(
                batch.merged_tokens,
                batch.return_n_logits,
                offsets,
                kv_by_group,
                ep,
                batch.host_merged_offsets,
                batch.data_parallel_splits,
                batch.verify_lengths,
                batch.merged_live_ends,
                batch.data_parallel_degree,
                vision=self._vision(batch),
            )
            replica_logits = [
                self._sampleable(logits) for logits in out.replica_logits
            ]
            logits = replica_logits[0]
        else:
            out = self.target.verify(
                batch.merged_tokens,
                batch.return_n_logits,
                offsets,
                kv_by_group,
                ep=ep,
                verify_lengths=batch.verify_lengths,
                merged_live_ends=batch.merged_live_ends,
                vision=self._vision(batch),
            )
            logits = self._sampleable(out.logits)
        taps = out.hidden_states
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
        return mask_padded_tail(
            logits, self.vocab_size, self.sampleable_vocab_size
        )

    def _vision(self, batch: _Batch) -> VisionInputs[Tensor] | None:
        """The step's media rows and their positions, replicated.

        Returns:
            ``None`` when the graph takes no media rows.
        """
        if not batch.vision_embeddings:
            return None
        replicated = DeviceMapping.replicated(self.target.norm.weight.mesh)
        return VisionInputs(
            embeddings=Tensor.from_shard_values(
                batch.vision_embeddings, replicated
            ),
            scatter_indices=Tensor.from_shard_values(
                batch.vision_scatter_indices, replicated
            ),
        )


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a ModuleV3 MiMo-V2 target, returning its taps.

    Raises:
        ValueError: If the target wasn't built to return selected layers,
            which only block drafts read.
    """
    assert isinstance(target, MiMoV2Decoder)
    require_tap(
        tap,
        layers=tuple(target.target_layer_ids),
        final_norm=False,
        per_device=True,
        message=(
            "A ModuleV3 MiMo-V2 target verifies only for block drafts, which"
            " read selected layers."
        ),
    )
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
    proposer = DFlashMiMoV2Proposer(
        draft,
        verify.target,
        num_speculative_tokens=speculative.draft_width,
        sampleable_vocab_size=draft_config.sampleable_vocab_size,
    )
    proposer.confidence_outputs = speculative.per_row_verify
    return proposer


def _takes_vision_inputs(target_config: Any) -> bool:
    """Returns whether the target takes image inputs.

    It takes them only with a vision tower, as the registered decoder does,
    so a text-only checkpoint's export keeps the text-only signature.
    """
    return target_config.vision_config is not None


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
    takes_vision_inputs=_takes_vision_inputs,
)
