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
"""The ModuleV3 EAGLE3 draft's architecture."""

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture, TextTokenizer
from max.pipelines.modeling.types import PipelineTask

from .draft import Eagle3Draft
from .model_config import (
    Eagle3DraftArchConfig,
    eagle3_draft_registration,
    eagle3_draft_weight_rules,
)

EAGLE3_DRAFT_ARCHITECTURE = "Eagle3DraftModel_ModuleV3"
"""The draft's architecture name. EAGLE3 checkpoints declare
``LlamaForCausalLMEagle3``, which several drafts share, so a target whose
adapter proposes with this draft names it in its ``draft_architectures``."""

eagle3_draft_arch = SupportedArchitecture(
    name=EAGLE3_DRAFT_ARCHITECTURE,
    example_repo_ids=[],
    default_encoding="bfloat16",
    supported_encodings={"bfloat16"},
    pipeline_model=None,
    modules={GraphRole.DRAFT: Eagle3Draft},
    draft=eagle3_draft_registration,
    context_type=TextContext,
    tokenizer=TextTokenizer,
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=True,
    task=PipelineTask.TEXT_GENERATION,
    config=Eagle3DraftArchConfig,
    weight_rules=eagle3_draft_weight_rules,
    use_weight_rules=True,
)
