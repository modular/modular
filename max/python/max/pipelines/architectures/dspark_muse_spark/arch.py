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
"""The ``MuseSparkDSparkModel`` draft architecture."""

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import SupportedArchitecture, TextTokenizer
from max.pipelines.modeling.types import PipelineTask

from ..speculators_common.draft_config import speculators_dspark_width
from .model_config import MuseSparkDSparkDraftArchConfig
from .weight_adapters import muse_spark_dspark_weight_rules

# The drafter is only served as a --draft-model beside a Muse Spark target.
muse_spark_dspark_draft_arch = SupportedArchitecture(
    name="MuseSparkDSparkModel",
    example_repo_ids=["Inferact/Muse-Spark-Open-DSpark"],
    default_encoding="bfloat16",
    supported_encodings={"bfloat16"},
    pipeline_model=None,
    context_type=TextContext,
    tokenizer=TextTokenizer,
    default_weights_format=WeightsFormat.safetensors,
    # The pairing places it on the target's mesh.
    multi_gpu_supported=True,
    task=PipelineTask.TEXT_GENERATION,
    config=MuseSparkDSparkDraftArchConfig,
    checkpoint_draft_width=speculators_dspark_width,
    weight_rules=muse_spark_dspark_weight_rules,
    use_weight_rules=True,
)
