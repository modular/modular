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
"""Registers Qwen3 with the pipeline registry."""

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture, TextTokenizer
from max.pipelines.modeling.types import PipelineTask

from .decoder import Qwen3Decoder, Qwen3MoeDecoder
from .model_config import Qwen3Config
from .weight_adapters import (
    convert_qwen3_moe_state_dict,
    convert_safetensor_state_dict,
    qwen3_moe_weight_rules,
)

qwen3_arch = SupportedArchitecture(
    name="Qwen3ForCausalLM",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["Qwen/Qwen3-8B", "Qwen/Qwen3-30B-A3B"],
    default_weights_format=WeightsFormat.safetensors,
    default_encoding=Qwen3Config.DEFAULT_ENCODING,
    supported_encodings=Qwen3Config.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: Qwen3Decoder},
    tokenizer=TextTokenizer,
    context_type=TextContext,
    weight_adapters={
        WeightsFormat.safetensors: convert_safetensor_state_dict,
    },
    config=Qwen3Config,
    multi_gpu_supported=True,
    supports_device_graph_capture=False,
)

# Qwen3MoE shares Qwen3's config and tokenizer. Its decoder runs
# tensor-parallel attention, a tensor-parallel MLP and tensor-parallel
# experts over the mesh's tp axis.
qwen3_moe_arch = SupportedArchitecture(
    name="Qwen3MoeForCausalLM",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=[
        "Qwen/Qwen3-30B-A3B-Instruct",
        "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
    ],
    default_weights_format=WeightsFormat.safetensors,
    default_encoding=Qwen3Config.DEFAULT_ENCODING,
    supported_encodings=Qwen3Config.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: Qwen3MoeDecoder},
    tokenizer=TextTokenizer,
    context_type=TextContext,
    weight_adapters={
        WeightsFormat.safetensors: convert_qwen3_moe_state_dict,
    },
    # A pipeline artifact records the rules for Mach to load the checkpoint
    # by; serving keeps the adapter.
    weight_rules=qwen3_moe_weight_rules,
    use_weight_rules=True,
    weight_rules_for_artifacts_only=True,
    config=Qwen3Config,
    multi_gpu_supported=True,
    supports_device_graph_capture=False,
)
