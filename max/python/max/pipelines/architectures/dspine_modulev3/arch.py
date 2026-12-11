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
"""Declares the checkpoint architecture for the block drafter."""

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    GraphRole,
    SupportedArchitecture,
    TextTokenizer,
    WeightTransform,
)
from max.pipelines.modeling.types import PipelineTask

from .dspine import DSpineDraft
from .model import DSpineDraftArchConfig, dspine_draft_registration
from .model_config import dspine_draft_width
from .weight_adapters import DSPINE_WEIGHT_RULES

__all__ = ["dspine_modulev3_draft_arch"]

dspine_modulev3_draft_arch = SupportedArchitecture(
    name="DSpineDraftModel_ModuleV3",
    example_repo_ids=["tencent/Qwen3.8-27B-DSpine-b16"],
    default_encoding="bfloat16",
    supported_encodings={"bfloat16"},
    pipeline_model=None,
    context_type=TextContext,
    tokenizer=TextTokenizer,
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=False,
    modules={GraphRole.DRAFT: DSpineDraft},
    draft=dspine_draft_registration,
    per_row_sampling_acceptance=True,
    weight_adapters={
        WeightsFormat.safetensors: WeightTransform(DSPINE_WEIGHT_RULES)
    },
    task=PipelineTask.TEXT_GENERATION,
    config=DSpineDraftArchConfig,
    supports_overlap_scheduler=False,
    supports_device_graph_capture=False,
    checkpoint_draft_width=dspine_draft_width,
)
