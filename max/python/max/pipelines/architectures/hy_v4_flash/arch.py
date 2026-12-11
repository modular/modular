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
"""Registers Hy4-flash with the ModuleV3 registry."""

from pathlib import Path

from max.experimental.cascade.pipelines.common_textgen import (
    CommonTextGenPipeline,
)
from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    GraphRole,
    ServeEngine,
    SupportedArchitecture,
)
from max.pipelines.modeling.types import PipelineTask

from ..hy_v4.reasoning import (
    HYV4ReasoningParser,  # noqa: F401  registers "hy_v4"
)
from ..hy_v4.tokenizer import HYV4Tokenizer
from ..hy_v4.tool_parser import HYV4ToolParser  # noqa: F401  registers "hy_v4"
from .decoder import HYV4FlashDecoder
from .model_config import HYV4FlashConfig
from .weight_adapters import hy_v4_flash_weight_rules

hy_v4_flash_arch = SupportedArchitecture(
    name="HYV4FlashForConditionalGeneration_ModuleV3",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["tencent/Hy4-flash"],
    default_encoding=HYV4FlashConfig.DEFAULT_ENCODING,
    supported_encodings=HYV4FlashConfig.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: HYV4FlashDecoder},
    tokenizer=HYV4Tokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=True,
    requires_max_batch_context_length=True,
    weight_rules=hy_v4_flash_weight_rules,
    use_weight_rules=True,
    config=HYV4FlashConfig,
    tool_parser="hy_v4",
    reasoning_parser="hy_v4",
    # Hy4-flash writes Hy4's tool-call and reasoning format.
    format_spec=Path(__file__).parent.parent / "hy_v4" / "formatspec.json",
    # The checkpoint ships its DFly drafter as model.dfly_layers.*.
    checkpoint_drafts={"dfly": "DFlyHYV4FlashDraftModel"},
    cascade_pipeline_factory=CommonTextGenPipeline,
    engine=ServeEngine.MACH_ONLY,
)
