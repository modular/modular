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
"""Registers the DFly drafter of Hy4-flash."""

from __future__ import annotations

from dataclasses import dataclass

from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import TextContext
from max.pipelines.lib import MAXModelConfig, PipelineConfig
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithBoundedMaxSeqLen,
)
from max.pipelines.lib.registration_dfly import (
    NoOwnKvDraftConfig,
    dfly_draft_arch,
)
from max.pipelines.lib.registration_draft import TargetHiddenStates
from max.pipelines.speculative import SpeculativeConfig

from ..hy_v4.tokenizer import HYV4Tokenizer
from .dfly import (
    HYV4FlashDFly,
    HYV4FlashDFlyConfig,
    configure_dfly_draft,
    dfly_draft_width,
)
from .model_config import HYV4FlashConfig
from .weight_adapters import hy_v4_flash_dfly_weight_rules

__all__ = ["hy_v4_flash_dfly_draft_arch"]


@dataclass
class DFlyHYV4FlashDraftArchConfig(
    NoOwnKvDraftConfig, ArchConfigWithBoundedMaxSeqLen
):
    """The draft architecture's config: its sequence bound, and no KV leaf.

    The drafter writes its block into the target's ``dsa_latent`` leaf, at
    the positions the next verify overwrites.
    """

    max_seq_len: int

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> DFlyHYV4FlashDraftArchConfig:
        """Records the sequence length the pipeline resolved."""
        del pipeline_config, model_config
        return cls(max_seq_len=max_seq_len)


def _target_reads(
    speculative: SpeculativeConfig, config: HYV4FlashDFlyConfig
) -> TargetHiddenStates:
    """Returns the target layers whose selections the drafter reads."""
    del speculative
    return TargetHiddenStates(
        tap=TapSpec(
            tuple(config.target_index_layers),
            rows=LogitRows.ALL,
            per_device=True,
        )
    )


# The drafter ships in the target's checkpoint, which has no config of its
# own, so spec decoding names this architecture from the target's.
hy_v4_flash_dfly_draft_arch = dfly_draft_arch(
    name="DFlyHYV4FlashDraftModel",
    drafter=HYV4FlashDFly,
    config=DFlyHYV4FlashDraftArchConfig,
    configure=configure_dfly_draft,
    target_hidden_states=_target_reads,
    weight_rules=hy_v4_flash_dfly_weight_rules,
    default_encoding=HYV4FlashConfig.DEFAULT_ENCODING,
    supported_encodings=HYV4FlashConfig.SUPPORTED_ENCODINGS,
    example_repo_ids=["tencent/Hy4-flash"],
    context_type=TextContext,
    tokenizer=HYV4Tokenizer,
    checkpoint_draft_width=dfly_draft_width,
)
