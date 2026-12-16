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
"""Registers Ergo (``ErgoForCausalLM``) on ModuleV3."""

from pathlib import Path

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture
from max.pipelines.modeling.types import PipelineTask

from .ergo import Ergo
from .model_config import ErgoConfig
from .reasoning import ErgoReasoningParser  # noqa: F401  registers "ergo"
from .tokenizer import ErgoTokenizer
from .tool_parser import ErgoToolParser  # noqa: F401  registers "ergo"
from .weight_adapters import ergo_weight_rules

ergo_modulev3_arch = SupportedArchitecture(
    name="ErgoForCausalLM_ModuleV3",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["Amazon-FMR/Ergo"],
    default_weights_format=WeightsFormat.safetensors,
    default_encoding=ErgoConfig.DEFAULT_ENCODING,
    supported_encodings=ErgoConfig.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: Ergo},
    tokenizer=ErgoTokenizer,
    reasoning_parser="ergo",
    tool_parser="ergo",
    context_type=TextContext,
    weight_rules=ergo_weight_rules,
    use_weight_rules=True,
    config=ErgoConfig,
    multi_gpu_supported=True,
    format_spec=Path(__file__).parent / "formatspec.json",
)
