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
"""Registers GPT-OSS with the ModuleV3 registry."""

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture
from max.pipelines.modeling.types import PipelineTask

from . import weight_adapters
from .gpt_oss import GptOss
from .model_config import GptOssConfig
from .tokenizer import GptOssTokenizer

gpt_oss_modulev3_arch = SupportedArchitecture(
    name="GptOssForCausalLM_ModuleV3",
    example_repo_ids=[
        # "openai/gpt-oss-20b",
        # "openai/gpt-oss-120b",
        "unsloth/gpt-oss-20b-BF16",
    ],
    default_encoding=GptOssConfig.DEFAULT_ENCODING,
    supported_encodings=GptOssConfig.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: GptOss},
    task=PipelineTask.TEXT_GENERATION,
    tokenizer=GptOssTokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=True,
    weight_adapters={
        WeightsFormat.safetensors: weight_adapters.convert_safetensor_state_dict,
    },
    config=GptOssConfig,
    supports_overlap_scheduler=False,
    supports_device_graph_capture=False,
)
