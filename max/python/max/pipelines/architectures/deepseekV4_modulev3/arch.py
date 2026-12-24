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
"""DeepSeek-V4-Flash on ModuleV3.

The only ``DeepseekV4ForCausalLM`` architecture in the tree. The checkpoint
name reaches this architecture through the registry's ``_ModuleV3``
fallback.
"""

from __future__ import annotations

from pathlib import Path

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture
from max.pipelines.modeling.types import PipelineTask

from . import weight_adapters
from .reasoning import (  # noqa: F401  registers "deepseekv4_modulev3"
    DeepseekV4ReasoningParser,
)
from .registration import (
    RegisteredDeepseekV4Config,
    RegisteredDeepseekV4Decoder,
)
from .tokenizer import DeepseekV4Tokenizer
from .tool_parser import (  # noqa: F401  registers "deepseekv4_modulev3"
    DeepseekV4ToolParser,
)

__all__ = ["deepseekV4_modulev3_arch"]

deepseekV4_modulev3_arch = SupportedArchitecture(
    name="DeepseekV4ForCausalLM_ModuleV3",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["deepseek-ai/DeepSeek-V4-Flash-0731"],
    default_encoding=RegisteredDeepseekV4Config.DEFAULT_ENCODING,
    supported_encodings=RegisteredDeepseekV4Config.SUPPORTED_ENCODINGS,
    multi_gpu_supported=True,
    modules={GraphRole.DECODER: RegisteredDeepseekV4Decoder},
    tokenizer=DeepseekV4Tokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    # Only a pipeline artifact loads the raw weight rules; serving and
    # bare MEF exports keep the converter and its weight contract.
    weight_adapters={
        WeightsFormat.safetensors: weight_adapters.convert_safetensor_state_dict,
    },
    weight_rules=weight_adapters.deepseek_v4_weight_rules,
    use_weight_rules=True,
    weight_rules_for_artifacts_only=True,
    config=RegisteredDeepseekV4Config,
    reasoning_parser="deepseekv4_modulev3",
    tool_parser="deepseekv4_modulev3",
    format_spec=Path(__file__).parent / "formatspec.json",
)
