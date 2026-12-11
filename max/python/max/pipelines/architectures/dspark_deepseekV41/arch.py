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

"""Supported architecture entry for the ModuleV3 dSpark V4.1 drafter."""

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextAndVisionContext
from max.pipelines.lib import GraphRole, SupportedArchitecture, TextTokenizer
from max.pipelines.modeling.types import PipelineTask

from ..deepseekV41.model_config import DeepseekV41Config, dspark_draft_width
from ..deepseekV41.weight_adapters import dspark_v41_weight_rules
from .model import (
    DSparkDeepseekV41Draft,
    DSparkDeepseekV41DraftArchConfigBase,
    convert_dspark_safetensor_state_dict,
    dspark_draft_registration,
)

# The stages ship in the trunk's checkpoint, which has no config of their
# own, so spec decoding names this architecture from the target's. They are
# a registered draft, named as the ModuleV3 stages name their weights, and
# capture with the trunk.
dspark_deepseekV41_draft_arch = SupportedArchitecture(
    name="DSparkDeepseekV41DraftModel",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=[
        "nvidia/DeepSeek-V4.1-Flash-NVFP4",
        "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4",
    ],
    # The stages read the trunk's checkpoint, so they take its encodings.
    default_encoding=DeepseekV41Config.DEFAULT_ENCODING,
    supported_encodings=DeepseekV41Config.SUPPORTED_ENCODINGS,
    # Split over the trunk's devices, as the trunk is.
    multi_gpu_supported=True,
    pipeline_model=None,
    tokenizer=TextTokenizer,
    # The stages draft from the trunk's states, image spans included.
    context_type=TextAndVisionContext,
    default_weights_format=WeightsFormat.safetensors,
    weight_adapters={
        WeightsFormat.safetensors: convert_dspark_safetensor_state_dict,
    },
    config=DSparkDeepseekV41DraftArchConfigBase,
    modules={GraphRole.DRAFT: DSparkDeepseekV41Draft},
    draft=dspark_draft_registration,
    per_row_sampling_acceptance=True,
    weight_rules=dspark_v41_weight_rules,
    use_weight_rules=True,
    weight_rules_for_artifacts_only=True,
    checkpoint_draft_width=dspark_draft_width,
    # One captured graph per (batch size, verification width, cache-length
    # bucket); every input, including the pinned Engram tables, is bound as
    # a buffer so a replay sees fresh values.
    supports_device_graph_capture=True,
)
