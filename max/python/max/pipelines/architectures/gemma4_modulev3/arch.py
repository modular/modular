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
"""Registers Gemma 4 with the ModuleV3 registry."""

import dataclasses
import re
from pathlib import Path

from max.experimental.cascade.pipelines.common_textgen import (
    CommonTextGenPipeline,
)
from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture, WeightTransform
from max.pipelines.modeling.types import InputModality, PipelineTask

from .assistant_config import Gemma4AssistantConfig
from .assistant_model import Gemma4AssistantModuleV3DraftArchConfig
from .context import Gemma4Context
from .model_config import Gemma4Config
from .modules import Gemma4Decoder, Gemma4Vision
from .registered_batch_processor import Gemma4ModuleV3BatchProcessor
from .tokenizer import Gemma4Tokenizer
from .weight_adapters import (
    GEMMA4_ASSISTANT_WEIGHT_RULES,
    gemma4_weight_rules,
)

gemma4_modulev3_arch = SupportedArchitecture(
    name="Gemma4ForConditionalGeneration_ModuleV3",
    example_repo_ids=[
        "google/gemma-4-31B-it",
        "nvidia/Gemma-4-31B-IT-NVFP4",
        "google/gemma-4-26B-A4B-it",
        "nvidia/Gemma-4-26B-A4B-NVFP4",
    ],
    default_encoding="bfloat16",
    supported_encodings={"bfloat16", "float16", "float4_e2m1fnx2"},
    modules={GraphRole.DECODER: Gemma4Decoder, GraphRole.VISION: Gemma4Vision},
    task=PipelineTask.TEXT_GENERATION,
    tokenizer=Gemma4Tokenizer,
    context_type=Gemma4Context,
    input_modalities={
        InputModality.TEXT,
        InputModality.IMAGE,
        InputModality.VIDEO,
    },
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=True,
    weight_rules=gemma4_weight_rules,
    use_weight_rules=True,
    config=Gemma4Config,
    tool_parser="gemma4",
    format_spec=Path(__file__).parent / "formatspec.json",
    tokenizer_family=lambda repo: (
        "gemma4",
        "nonthinking"
        if re.search(r"(?<![a-z0-9])e[24]b(?![a-z0-9])", repo.repo_id.lower())
        else "thinking",
    ),
    reasoning_parser="gemma4",
    batching=Gemma4ModuleV3BatchProcessor,
    supports_overlap_scheduler=True,
    supports_device_graph_capture=False,
    # The repo ids this architecture claims are the ones Cascade serves, so it
    # needs the same factory the graph architecture carries.
    cascade_pipeline_factory=CommonTextGenPipeline,
)

# Text-only model_type "gemma4_unified" line (e.g. google/gemma-4-12B-it):
# same model, different HF architecture string -- mirrors the graph side's
# dataclasses.replace. Served text-only: the unified
# vision embedder is not implemented.
gemma4_unified_modulev3_arch = dataclasses.replace(
    gemma4_modulev3_arch,
    name="Gemma4UnifiedForConditionalGeneration_ModuleV3",
    example_repo_ids=["google/gemma-4-12B-it"],
    input_modalities={InputModality.TEXT},
)

gemma4_assistant_modulev3_arch = SupportedArchitecture(
    name="Gemma4AssistantForCausalLM_ModuleV3",
    example_repo_ids=[
        "google/gemma-4-31B-it-assistant",
        "google/gemma-4-26B-A4B-it-assistant",
    ],
    default_encoding=Gemma4AssistantConfig.DEFAULT_ENCODING,
    supported_encodings=Gemma4AssistantConfig.SUPPORTED_ENCODINGS,
    pipeline_model=None,
    tokenizer=Gemma4Tokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    weight_adapters={
        WeightsFormat.safetensors: WeightTransform(
            GEMMA4_ASSISTANT_WEIGHT_RULES
        ),
    },
    task=PipelineTask.TEXT_GENERATION,
    multi_gpu_supported=True,
    tool_parser="gemma4",
    reasoning_parser="gemma4",
    config=Gemma4AssistantModuleV3DraftArchConfig,
    # The assistant reads the host's row offsets, which only the distributed
    # signature declares. Its pairing encodes images eagerly, so it isn't
    # captured.
    supports_device_graph_capture=False,
)
