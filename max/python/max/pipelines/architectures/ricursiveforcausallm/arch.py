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
"""SupportedArchitecture registration for RicursiveForCausalLM."""

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    GraphRole,
    SupportedArchitecture,
    TextTokenizer,
    WeightTransform,
)
from max.pipelines.modeling.types import PipelineTask

from . import weight_adapters
from .model_config import RicursiveConfig
from .network import Ricursive

ricursiveforcausallm_arch = SupportedArchitecture(
    name="RicursiveForCausalLM",
    example_repo_ids=[
        "ricursiveAI/Ripple-65B-Base-Preview",
        "ricursiveAI/Ripple-65B-Preview-NVFP4",
    ],
    default_encoding=RicursiveConfig.DEFAULT_ENCODING,
    supported_encodings=RicursiveConfig.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: Ricursive},
    tokenizer=TextTokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=False,
    weight_adapters={
        WeightsFormat.safetensors: WeightTransform(
            weight_adapters.RICURSIVE_WEIGHT_RULES
        ),
    },
    task=PipelineTask.TEXT_GENERATION,
    config=RicursiveConfig,
)
