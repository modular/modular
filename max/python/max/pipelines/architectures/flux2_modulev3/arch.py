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

"""Register the Flux 2 pixel-generation architectures."""

from __future__ import annotations

from max.graph.weights import WeightsFormat
from max.pipelines.context import PixelContext
from max.pipelines.diffusion.config import GENERIC_TAYLORSEER_DEFAULTS
from max.pipelines.lib import SupportedArchitecture
from max.pipelines.modeling.types import InputModality, PipelineTask

from .flux2_executor import Flux2Executor
from .flux2_klein_executor import Flux2KleinExecutor
from .model_config import Flux2ArchConfig
from .tokenizer import Flux2Tokenizer

flux2_modulev3_arch = SupportedArchitecture(
    name="Flux2Pipeline_ModuleV3",
    task=PipelineTask.PIXEL_GENERATION,
    input_modalities={InputModality.TEXT, InputModality.IMAGE},
    default_encoding=Flux2ArchConfig.DEFAULT_ENCODING,
    supported_encodings={"bfloat16", "float4_e2m1fnx2"},
    example_repo_ids=[
        "black-forest-labs/FLUX.2-dev",
        "black-forest-labs/FLUX.2-dev-NVFP4",
    ],
    pipeline_model=Flux2Executor,
    context_type=PixelContext,
    default_weights_format=WeightsFormat.safetensors,
    tokenizer=Flux2Tokenizer,
    config=Flux2ArchConfig,
    denoising_cache_defaults=GENERIC_TAYLORSEER_DEFAULTS,
)

flux2_klein_modulev3_arch = SupportedArchitecture(
    name="Flux2KleinPipeline_ModuleV3",
    task=PipelineTask.PIXEL_GENERATION,
    input_modalities={InputModality.TEXT, InputModality.IMAGE},
    default_encoding=Flux2ArchConfig.DEFAULT_ENCODING,
    supported_encodings={"bfloat16", "float4_e2m1fnx2"},
    example_repo_ids=[
        "black-forest-labs/FLUX.2-klein-4B",
        "black-forest-labs/FLUX.2-klein-9B",
        "black-forest-labs/FLUX.2-klein-base-4B",
        "black-forest-labs/FLUX.2-klein-base-9B",
        "black-forest-labs/FLUX.2-klein-4b-nvfp4",
        "black-forest-labs/FLUX.2-klein-9b-nvfp4",
    ],
    pipeline_model=Flux2KleinExecutor,
    context_type=PixelContext,
    default_weights_format=WeightsFormat.safetensors,
    tokenizer=Flux2Tokenizer,
    config=Flux2ArchConfig,
    denoising_cache_defaults=GENERIC_TAYLORSEER_DEFAULTS,
)
