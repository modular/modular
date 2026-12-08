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
"""Proposes a token path from the shared head and the last bridge write."""

from __future__ import annotations

from typing import Any

from max import functional as F
from max.dtype import DType
from max.nn.common_layers.embedding import VocabParallelEmbedding
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.pipelines.architectures.dflash2_qwen3_5_modulev3.proposer import (
    TargetHeadBlockProposer,
)
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    BlockProposer,
    DraftSampler,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.draft_scores import top_token_logit
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh
from transformers import AutoConfig

from .dspine import DSpineDraft
from .model_config import DSpineModuleConfig
from .selection import candidate_ids, head_rows, refined_scores


class SharedSlotsTarget:
    """Reads the target layers installed on the draft before tracing.

    Args:
        drafter: Owner of the slots replaced during pairing.
    """

    def __init__(self, drafter: DSpineDraft) -> None:
        self.drafter = drafter

    @property
    def embed_tokens(self) -> VocabParallelEmbedding:
        """Returns the embedding currently bound to the draft."""
        return self.drafter.embed_tokens

    @property
    def mesh(self) -> DeviceMesh:
        """Returns the mesh that owns the embedding."""
        return self.embed_tokens.weight.mesh

    @property
    def head_weight(self) -> Tensor:
        """Returns the shared vocabulary rows used for refinement.

        Raises:
            ValueError: If the shared head weight is not a dense bfloat16
                tensor.
        """
        weight = self.drafter.lm_head.weight
        if not isinstance(weight, Tensor) or weight.dtype != DType.bfloat16:
            found = (
                weight.dtype
                if isinstance(weight, Tensor)
                else type(weight).__name__
            )
            raise ValueError(
                f"Shared head weight is {found}; candidate refinement needs"
                " a dense bfloat16 target head."
            )
        return weight

    def head(self, x: Tensor) -> Tensor:
        """Projects hidden rows into the shared vocabulary."""
        logits = self.drafter.lm_head(x)
        return F.allgather(logits, tensor_axis=-1).local_shards[0]


class DSpineProposer(TargetHeadBlockProposer[DSpineDraft]):
    """Refines the target head's candidates using the last bridge write."""

    confidence_outputs = False
    """Set by the factory under a per-row verify, so head() returns the
    drafts beside their head-free scores."""

    def embed_block(
        self, batch: BlockBatch[Tensor, Tensor, Tensor], block_ids: Tensor
    ) -> list[Tensor]:
        """Packs the anchor IDs beside the embedded block rows."""
        blocks = block_ids.shape[0] // self.block_size
        block_ids = F.rebind(block_ids, [blocks * self.block_size])
        anchors = block_ids.reshape([blocks, self.block_size])[:, 0]
        return [anchors, *super().embed_block(batch, block_ids)]

    def forward_block(
        self,
        batch: BlockBatch[Tensor, Tensor, Tensor],
        embeds: list[Tensor],
        offsets: list[Tensor],
        block_kv: list[KVCacheInputsPerDevice[Tensor, Tensor]],
    ) -> list[Tensor]:
        """Returns normalized rows and the last write's refinement inputs."""
        anchors, rows = embeds
        (block_offsets,) = offsets
        hidden, stash = self.drafter.forward_block_with_stash(
            anchors, rows, self._block_cache(block_kv), block_offsets
        )
        return [hidden, stash.raw, stash.rms, stash.packed]

    def head(
        self,
        batch: BlockBatch[Tensor, Tensor, Tensor],
        block_hs: list[Tensor],
        accepted: Accepted,
        sampler: DraftSampler,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Samples a path through the refined candidate scores.

        With scores declared, the drafts come back beside one head-free
        score per position, the top-token log-odds of the same head
        logits the candidates came from.
        """
        hidden, raw, rms, packed = (
            self._drafted_slots(batch, value) for value in block_hs
        )
        draft = self.drafter
        logits = self._logits(batch, hidden)
        ids = candidate_ids(logits, draft.config.dspine.head_topk)
        assert isinstance(self.target, SharedSlotsTarget)
        scores = refined_scores(
            draft.selected_prefix_bridge,
            raw,
            rms,
            packed,
            as_tensors(accepted.next_tokens),
            ids,
            draft.norm.weight,
            draft.norm.eps,
            head_rows(self.target.head_weight, ids),
        )
        tokens = self._select_path(scores, ids, sampler)
        if not self.confidence_outputs:
            return tokens
        return tokens, top_token_logit(logits)


def dspine_proposer(
    module: DSpineDraft,
    config: DSpineModuleConfig,
    *,
    speculative: SpeculativeConfig,
    takes_distributed_inputs: bool,
    target_text_config: AutoConfig,
    huggingface_config: AutoConfig,
) -> BlockProposer[Any, Any, Any, Any, Any]:
    """Builds the proposer for a target with unscaled embedding and logits.

    Args:
        module: Draft with the shared target slots.
        config: Finalized checkpoint geometry.
        speculative: Requested proposal width.
        takes_distributed_inputs: Verify signature flag supplied by the driver.
        target_text_config: Target embedding and output transformations.
        huggingface_config: The target's top-level config, which decides its
            head.

    Raises:
        ValueError: If the width exceeds the available slots, the target
            ties its head to its embedding, the target transforms its
            embeddings or logits, or the shared head weight is not a
            dense bfloat16 tensor.
    """
    if speculative.draft_width > config.block_size - 1:
        raise ValueError(
            f"Draft width {speculative.draft_width} exceeds the block's "
            f"{config.block_size - 1} drafted slots."
        )
    if getattr(huggingface_config, "tie_word_embeddings", False):
        raise ValueError(
            "The shared target head requires tie_word_embeddings=False."
        )
    for field, default in (
        ("embedding_multiplier", 1.0),
        ("logits_scaling", 1.0),
        ("final_logit_softcapping", None),
    ):
        if getattr(target_text_config, field, default) != default:
            raise ValueError(
                f"The shared target head requires {field}={default}."
            )
    target = SharedSlotsTarget(module)
    # Slot binding runs before the factory, so this refuses a packed head
    # before any graph traces its projection.
    _ = target.head_weight
    proposer = DSpineProposer(
        module,
        target,
        block_size=config.block_size,
        num_drafts=speculative.draft_width,
        mask_token_id=config.mask_token_id,
        hidden_size=config.hidden_size,
    )
    proposer.confidence_outputs = speculative.per_row_verify
    return proposer
