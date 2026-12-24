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
"""The tokenizer size a speculative graph samples within."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from max.pipelines.lib import PipelineConfig

__all__ = ["sampleable_vocab_size"]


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
