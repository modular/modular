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
# Ported to ModuleV3 from
# max/python/max/pipelines/speculative/dflash.py and dflash2.py
# at main 4df8111afba.
"""Drives the DFlash2 drafter beside a Qwen3.5 target, on ModuleV3.

The drafter embeds its block and scores its drafts through the target's
embedding and head, which neither scales. Its candidates are the head's
top-k at each drafted slot, and the selector walks one path through them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from max import functional as F
from max.dtype import DType
from max.graph import Dim, TensorValue
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    DraftSampler,
    block_kv_with_dispatch,
)
from max.pipelines.speculative.draft_scores import top_token_logit
from max.pipelines.speculative.driver import TensorAdapter
from max.pipelines.speculative.spec_target import DistributedVerify
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .dflash2_qwen3_5 import DFlash2Qwen3_5
from .layers import DFlash2CandidateSelector
from .model_config import DFlash2Qwen3_5Config

if TYPE_CHECKING:
    from max.pipelines.speculative.block_driver import BlockProposer
    from max.pipelines.speculative.config import SpeculativeConfig
    from max.pipelines.speculative.spec_adapters import VerifyFn

__all__ = [
    "BlockTarget",
    "DFlash2Qwen3_5Proposer",
    "TargetHeadBlockProposer",
    "dflash2_block_proposer",
]


class BlockTarget(Protocol):
    """What the proposer reads of its target's model."""

    @property
    def embed_tokens(self) -> Callable[[Tensor], Tensor]:
        """Embeds token ids placed on :attr:`mesh`."""
        ...

    @property
    def mesh(self) -> DeviceMesh:
        """The devices the target runs on."""
        ...

    def head(self, x: Tensor) -> Tensor:
        """Returns the head's logits of ``x`` on the first device."""
        ...


def _sample_next(
    row: TensorValue,
    token_ids: TensorValue,
    *,
    sampler: DraftSampler,
    step: int,
) -> TensorValue:
    return sampler.sample_next(row, step, token_ids=token_ids)


class _BlockDrafter(Protocol):
    @property
    def mesh(self) -> DeviceMesh: ...

    def materialize(
        self, hidden: Tensor, offsets: Tensor, cache: PagedCacheValues, /
    ) -> None: ...


DrafterT = TypeVar("DrafterT", bound=_BlockDrafter)


class TargetHeadBlockProposer(TensorAdapter, Generic[DrafterT]):
    """Embeds and scores draft blocks through the target's shared layers.

    Args:
        drafter: Module that materializes the target context.
        target: Owner of the embedding and vocabulary projection.
        block_size: Trained block width including the anchor.
        num_drafts: Number of proposals the driver requests.
        mask_token_id: Token used to embed uncommitted slots.
        hidden_size: Width of each embedded row.
    """

    samples_from_anchor = False
    supports_zero_draft_rows = False
    ctx_at_draft_cache_length = False

    def __init__(
        self,
        drafter: DrafterT,
        target: BlockTarget,
        *,
        block_size: int,
        num_drafts: int,
        mask_token_id: int,
        hidden_size: int,
    ) -> None:
        self.drafter = drafter
        self.target = target
        self.block_size = block_size
        self.num_drafts = num_drafts
        self.mask_token_id = mask_token_id
        self.hidden_size = hidden_size

    def _cache(
        self, per_device: Sequence[KVCacheInputsPerDevice[Any, Any]]
    ) -> PagedCacheValues:
        """Returns the drafter's one-device cache, from its graph inputs."""
        (cache,) = per_device
        return PagedCacheValues.from_upstream(
            [cache], DeviceMapping.replicated(self.drafter.mesh)
        )

    def materialize(
        self,
        batch: BlockBatch[Tensor, Tensor, Tensor],
        target_hidden: list[Tensor],
        ctx_kv: list[KVCacheInputsPerDevice[Tensor, Tensor]],
    ) -> None:
        """Writes the target's context K/V into the drafter's cache."""
        (hidden,), (offsets,) = target_hidden, batch.merged_offsets_per_dev
        self.drafter.materialize(hidden, offsets, self._cache(ctx_kv))

    def embed_block(
        self, batch: BlockBatch[Tensor, Tensor, Tensor], block_ids: Tensor
    ) -> list[Tensor]:
        """Embeds each anchor, then fills its mask slots with the mask's row.

        The mask token and the anchors embed in one call.
        """
        k, hidden = self.block_size, self.hidden_size
        mask_id = F.constant(
            self.mask_token_id, DType.int64, device=block_ids.device
        ).reshape([1])
        ids = F.concat([mask_id, block_ids.reshape([-1, k])[:, 0]])
        (embeds,) = self.target.embed_tokens(
            ids.to(self.target.mesh)
        ).local_shards
        mask = F.slice_tensor(embeds, [(slice(0, 1), 1)])
        anchors = F.slice_tensor(embeds, [(slice(1, None), "dflash_anchors")])
        tail = F.broadcast_to(
            mask.reshape([1, 1, hidden]), [anchors.shape[0], k - 1, hidden]
        )
        block = F.concat([anchors.unsqueeze(1), tail], axis=1)
        return [block.reshape([-1, hidden])]

    def _block_cache(
        self, block_kv: list[KVCacheInputsPerDevice[Tensor, Tensor]]
    ) -> PagedCacheValues:
        (cache,) = block_kv_with_dispatch(
            [self._cache(block_kv).to_graph_values()], self.block_size
        )
        return self._cache([cache])

    def _drafted_slots(
        self, batch: BlockBatch[Tensor, Tensor, Tensor], hs: Tensor
    ) -> Tensor:
        k, n, hidden = self.block_size, self.num_drafts, hs.shape[-1]
        rows = hs.shape[0] // k
        blocks = F.rebind(hs, [rows * k, hidden]).reshape([rows, k, hidden])
        return F.rebind(
            blocks[:, 1 : 1 + n, :], [batch.num_draft_seqs, n, hidden]
        )

    def _select_path(
        self, scores: Tensor, candidate_ids: Tensor, sampler: DraftSampler
    ) -> Tensor:
        sample = F.functional(_sample_next)
        tokens = DFlash2CandidateSelector.select_path(
            scores,
            candidate_ids,
            lambda row, step, ids: sample(row, ids, sampler=sampler, step=step),
        )
        return F.rebind(tokens, ["batch_size", self.num_drafts])

    def _logits(
        self, batch: BlockBatch[Tensor, Tensor, Tensor], drafted: Tensor
    ) -> Tensor:
        """Returns the target head's float32 logits at each drafted slot."""
        seqs, n = drafted.shape[0], drafted.shape[1]
        # The quantized head takes rank-2 rows.
        flat = drafted.reshape([Dim(1) * seqs * n, drafted.shape[-1]])
        logits = self.target.head(flat.to(self.target.mesh))
        logits = logits.reshape([seqs, n, logits.shape[-1]]).cast(DType.float32)
        return F.rebind(
            logits, [batch.num_draft_seqs, self.num_drafts, logits.shape[-1]]
        )


class DFlash2Qwen3_5Proposer(TargetHeadBlockProposer[DFlash2Qwen3_5]):
    """Drafts a DFlash2 block through the target's embedding and head.

    The block is ``block_size`` wide and the head reads every slot after the
    anchor, which carries the committed token.
    """

    confidence_outputs = False
    """Set by the factory under a per-row verify, so head() returns the
    drafts beside their head-free scores."""

    def __init__(
        self,
        drafter: DFlash2Qwen3_5,
        target: BlockTarget,
        config: DFlash2Qwen3_5Config,
    ) -> None:
        super().__init__(
            drafter,
            target,
            block_size=config.block_size,
            num_drafts=config.block_size - 1,
            mask_token_id=config.mask_token_id,
            hidden_size=config.hidden_size,
        )

    def forward_block(
        self,
        batch: BlockBatch[Tensor, Tensor, Tensor],
        embeds: list[Tensor],
        offsets: list[Tensor],
        block_kv: list[KVCacheInputsPerDevice[Tensor, Tensor]],
    ) -> list[Tensor]:
        """Runs the drafter over the embedded block."""
        cache = self._block_cache(block_kv)
        (h,), (block_offsets,) = embeds, offsets
        return [self.drafter.forward_block(h, cache, block_offsets)]

    def head(
        self,
        batch: BlockBatch[Tensor, Tensor, Tensor],
        block_hs: list[Tensor],
        accepted: Accepted,
        sampler: DraftSampler,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Scores candidate paths through the selector and samples the best.

        With scores declared, the drafts come back beside one head-free
        score per position, the top-token log-odds of the same head
        logits the candidates came from.
        """
        (hs,) = block_hs
        drafted = self._drafted_slots(batch, hs)
        logits = self._logits(batch, drafted)
        candidate_ids, unary_logits = self.drafter.compute_candidates(logits)
        selector = self.drafter.candidate_selector
        scores = selector.score_edges(
            candidate_ids,
            unary_logits,
            drafted,
            as_tensors(accepted.next_tokens),
        )
        tokens = self._select_path(scores, candidate_ids, sampler)
        if not self.confidence_outputs:
            return tokens
        return tokens, top_token_logit(logits)


def dflash2_block_proposer(
    verify: VerifyFn,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> BlockProposer[Any, Any, Any, Any, Any] | None:
    """Returns the DFlash2 proposer, over the verify's target model.

    The target adapter of a Qwen3.5 target returns it for its ``dflash2``
    drafter, and ``None`` for any other draft, which its method's proposer
    runs.
    """
    if not isinstance(draft, DFlash2Qwen3_5):
        return None
    assert isinstance(verify, DistributedVerify)
    assert isinstance(draft_config, DFlash2Qwen3_5Config)
    # The verify's state carries the target's language model.
    target: BlockTarget = verify.args[0].model
    proposer = DFlash2Qwen3_5Proposer(draft, target, draft_config)
    proposer.confidence_outputs = speculative.per_row_verify
    return proposer
