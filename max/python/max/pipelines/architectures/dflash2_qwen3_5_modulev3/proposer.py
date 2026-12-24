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

from typing import TYPE_CHECKING, Any

from max.nn.kv_cache import KVCacheInputsPerDevice
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    BlockTarget,
    DraftSampler,
    TargetHeadBlockProposer,
)
from max.pipelines.speculative.draft_scores import draft_head_outputs
from max.pipelines.speculative.spec_target import DistributedVerify
from max.tensor import Tensor

from .dflash2_qwen3_5 import DFlash2Qwen3_5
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
        return draft_head_outputs(tokens, logits, self.confidence_outputs)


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
