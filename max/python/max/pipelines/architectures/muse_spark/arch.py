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
"""Registers MuseSpark with the pipeline registry."""

from max.graph.weights import WeightsFormat
from max.pipelines.architectures.muse_glimmer.tokenizer import (
    MuseGlimmerTokenizer,
)
from max.pipelines.context import TextAndVisionContext
from max.pipelines.lib import GraphRole, SupportedArchitecture
from max.pipelines.modeling.types import InputModality, PipelineTask

from .batch_processor import MuseSparkBatchProcessor
from .model_config import MuseSparkConfig
from .modules import MuseSparkDecoder, MuseSparkVision
from .weight_adapters import muse_spark_weight_rules

muse_spark_arch = SupportedArchitecture(
    name="MuseSparkForConditionalGeneration_ModuleV3",
    example_repo_ids=["meta-models/Muse-Spark-Open-816B-A42B-NVFP4"],
    default_encoding=MuseSparkConfig.DEFAULT_ENCODING,
    supported_encodings=MuseSparkConfig.SUPPORTED_ENCODINGS,
    modules={
        GraphRole.DECODER: MuseSparkDecoder,
        GraphRole.VISION: MuseSparkVision,
    },
    task=PipelineTask.TEXT_GENERATION,
    tokenizer=MuseGlimmerTokenizer,
    tokenizer_family=("muse-spark", None),
    context_type=TextAndVisionContext,
    input_modalities={InputModality.TEXT, InputModality.IMAGE},
    default_weights_format=WeightsFormat.safetensors,
    multi_gpu_supported=True,
    weight_rules=muse_spark_weight_rules,
    use_weight_rules=True,
    config=MuseSparkConfig,
    batching=MuseSparkBatchProcessor,
    supports_overlap_scheduler=True,
    supports_device_graph_capture=False,
    # The name Mach finds the fused DSpark graph by.
    spec_decode_graph_names={"dspark": "UnifiedDSparkMuseSparkModule"},
)
