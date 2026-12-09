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
"""Registers Llama3 on ModuleV3 with the registry."""

from max.experimental.cascade.pipelines.common_textgen import (
    CommonTextGenPipeline,
)
from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    GraphRole,
    ServeEngine,
    SupportedArchitecture,
    TextTokenizer,
)
from max.pipelines.modeling.types import PipelineTask

from . import weight_adapters
from .llama3 import Llama3Decoder
from .model_config import Llama3DecoderConfig

llama_modulev3_arch = SupportedArchitecture(
    name="LlamaForCausalLM_ModuleV3",
    example_repo_ids=[
        "meta-llama/Llama-3.1-8B-Instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "meta-llama/Llama-Guard-3-8B",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "deepseek-ai/deepseek-coder-6.7b-instruct",
        "modularai/Llama-3.1-8B-Instruct-GGUF",
    ],
    default_encoding=Llama3DecoderConfig.DEFAULT_ENCODING,
    supported_encodings=Llama3DecoderConfig.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: Llama3Decoder},
    tokenizer=TextTokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=True,
    weight_adapters={
        WeightsFormat.gguf: weight_adapters.convert_gguf_state_dict,
    },
    weight_rules=weight_adapters.llama3_weight_rules,
    use_weight_rules=True,
    task=PipelineTask.TEXT_GENERATION,
    config=Llama3DecoderConfig,
    supports_overlap_scheduler=False,
    supports_device_graph_capture=False,
    cascade_pipeline_factory=CommonTextGenPipeline,
    engine=ServeEngine.MACH,
)
