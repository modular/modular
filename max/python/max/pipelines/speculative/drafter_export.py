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
"""What a speculative graph baked in from its drafter, for its export sidecar."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from max.pipelines.lib import PipelineConfig

__all__ = ["DrafterExport", "sampleable_vocab_size"]


@dataclass(frozen=True)
class DrafterExport:
    """Records the drafter settings a speculative graph compiles in.

    A drafter's build returns one beside its config, and the speculative
    pipeline model exposes it as ``drafter_export``. An exporter records it
    in the graph's sidecar, with the hashes of the files in ``directory``
    for the serving engine to check at load time.
    """

    directory: Path
    """The drafter directory whose files the graph was built from."""

    target_layer_ids: list[int]
    """The ids of the target decoder layers whose outputs the drafter
    reads."""

    num_speculative_tokens: int
    """The number of tokens the graph drafts per step, from
    :attr:`~max.pipelines.speculative.SpeculativeConfig.draft_width`."""

    spec_block_size: int
    """The drafter's block width, in tokens."""


def sampleable_vocab_size(pipeline_config: PipelineConfig) -> int:
    """Returns the size of the pipeline's tokenizer.

    The target's ``lm_head`` rows at or past this index are padding. The
    speculative adapters that take this size mask the logits of those rows
    before sampling.

    Args:
        pipeline_config: The pipeline config whose
            ``model.huggingface_model_repo`` names the tokenizer.

    Returns:
        The number of tokens in the tokenizer, including added tokens.
    """
    # Imported here: the registry module imports this package, so a
    # module-level import would cycle.
    from max.pipelines.lib.registry import PIPELINE_REGISTRY

    return len(
        PIPELINE_REGISTRY.get_active_tokenizer(
            pipeline_config.model.huggingface_model_repo
        )
    )
