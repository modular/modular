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
"""Registers Laguna (``LagunaForCausalLM``) on ModuleV3.

The decoder is registered as the ``DECODER`` module and served on Mach from
its pipeline artifact. Laguna S-2.1 pairs with its DFlash drafter as one
fused speculative graph.
"""

from pathlib import Path

from max.experimental.cascade.pipelines.common_textgen import (
    CommonTextGenPipeline,
)
from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, ServeEngine, SupportedArchitecture
from max.pipelines.lib.tokenizer import ReasoningTextTokenizer
from max.pipelines.modeling.types import PipelineTask
from max.pipelines.weights.hf_utils import HuggingFaceRepo

from .laguna import Laguna
from .model_config import LagunaDecoderConfig

# Registers the "laguna" reasoning and tool parsers the cascade parser worker
# reads.
from .reasoning import LagunaReasoningParser  # noqa: F401
from .tool_parser import LagunaToolParser  # noqa: F401
from .weight_adapters import laguna_weight_rules


def laguna_format_spec(repo: HuggingFaceRepo) -> Path | None:
    """Returns the FormatSpec document of a Laguna checkpoint.

    Args:
        repo: The checkpoint.

    Returns:
        Laguna S-2.1's document, or ``None`` for the other checkpoints, which no
        document describes yet.
    """
    return (
        Path(__file__).parent / "formatspec.json"
        if "laguna-s-2.1" in repo.repo_id.lower()
        else None
    )


laguna_modulev3_arch = SupportedArchitecture(
    name="LagunaForCausalLM_ModuleV3",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=[
        "poolside/Laguna-M.1-NVFP4",
        "poolside/Laguna-S-2.1-NVFP4",
    ],
    default_weights_format=WeightsFormat.safetensors,
    default_encoding=LagunaDecoderConfig.DEFAULT_ENCODING,
    supported_encodings=LagunaDecoderConfig.SUPPORTED_ENCODINGS,
    modules={GraphRole.DECODER: Laguna},
    tokenizer=ReasoningTextTokenizer,
    context_type=TextContext,
    weight_rules=laguna_weight_rules,
    use_weight_rules=True,
    config=LagunaDecoderConfig,
    multi_gpu_supported=False,
    reasoning_parser="laguna",
    tool_parser="laguna",
    format_spec=laguna_format_spec,
    # The name Mach finds the fused DFlash graph by.
    spec_decode_graph_names={"dflash": "unified_dflash_laguna"},
    supports_spec_decode_mixed_batches=True,
    cascade_pipeline_factory=CommonTextGenPipeline,
    engine=ServeEngine.MACH_ONLY,
)
