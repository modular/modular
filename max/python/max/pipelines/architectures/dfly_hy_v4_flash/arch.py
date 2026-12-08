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

from max.experimental.cascade.pipelines.common_textgen import (
    CommonTextGenPipeline,
)
from max.graph.weights import WeightsFormat
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    GraphRole,
    ServeEngine,
    SupportedArchitecture,
)
from max.pipelines.lib.registration_draft import (
    DraftRegistration,
    TargetHiddenStates,
)
from max.pipelines.modeling.types import PipelineTask
from max.pipelines.speculative import SpeculativeConfig

from ..hy_v4.tokenizer import HYV4Tokenizer
from ..hy_v4_flash.model_config import HYV4FlashConfig
from .dfly import HYV4FlashDFly
from .model_config import (
    DFlyHYV4FlashDraftArchConfig,
    HYV4FlashDFlyConfig,
    configure_dfly_draft,
    dfly_draft_width,
)
from .weight_adapters import dfly_weight_rules

__all__ = ["dfly_draft_registration", "dfly_hy_v4_flash_draft_arch"]


def _target_reads(
    speculative: SpeculativeConfig, config: HYV4FlashDFlyConfig
) -> TargetHiddenStates:
    """Returns the target layers whose selections the drafter reads."""
    del speculative
    return TargetHiddenStates(
        mode=ReturnHiddenStates.SELECTED_LAYERS,
        layer_ids=config.target_index_layers,
    )


dfly_draft_registration = DraftRegistration[HYV4FlashDFly, HYV4FlashDFlyConfig](
    method="dfly",
    configure=configure_dfly_draft,
    target_hidden_states=_target_reads,
)

# The drafter ships in the target's checkpoint, which has no config of its
# own, so spec decoding names this architecture from the target's.
dfly_hy_v4_flash_draft_arch = SupportedArchitecture(
    name="DFlyHYV4FlashDraftModel",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["tencent/Hy4-flash"],
    default_encoding=HYV4FlashConfig.DEFAULT_ENCODING,
    supported_encodings=HYV4FlashConfig.SUPPORTED_ENCODINGS,
    # It runs on its target's mesh, splitting attention by head and the MLP
    # by width as the target does.
    multi_gpu_supported=True,
    modules={GraphRole.DRAFT: HYV4FlashDFly},
    draft=dfly_draft_registration,
    tokenizer=HYV4Tokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    weight_rules=dfly_weight_rules,
    use_weight_rules=True,
    config=DFlyHYV4FlashDraftArchConfig,
    checkpoint_draft_width=dfly_draft_width,
    cascade_pipeline_factory=CommonTextGenPipeline,
    engine=ServeEngine.MACH_ONLY,
)
