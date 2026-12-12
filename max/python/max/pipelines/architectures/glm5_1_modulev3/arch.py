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

"""Register the GLM-5.x text-generation architecture."""

from pathlib import Path

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture, TextTokenizer
from max.pipelines.modeling.types import PipelineTask
from max.pipelines.weights.hf_utils import HuggingFaceRepo

from .glm5_1 import Glm5_1Decoder
from .model_config import Glm5_1Config
from .mtp import Glm5_1MTP, Glm5_1MTPArchConfig, mtp_draft_registration
from .reasoning import GlmReasoningParser  # noqa: F401  registers "glm45"
from .tokenizer import GlmTokenizer
from .tool_parser import GlmToolParser  # noqa: F401  registers "glm45"
from .weight_adapters import glm5_1_mtp_weight_rules, glm5_1_weight_rules


def glm_format_spec(repo: HuggingFaceRepo) -> Path | None:
    """Returns the FormatSpec document of a GLM checkpoint.

    Args:
        repo: The checkpoint.

    Returns:
        GLM-5.3's document, or ``None`` for the earlier checkpoints, which no
        document describes yet.
    """
    return (
        Path(__file__).parent / "formatspec.json"
        if "glm-5.3" in repo.repo_id.lower()
        else None
    )


glm5_1_modulev3_arch = SupportedArchitecture(
    name="GlmMoeDsaForCausalLM",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=[
        "zai-org/GLM-5.1",
        "zai-org/GLM-5.1-FP8",
        "zai-org/GLM-5.2",
        "zai-org/GLM-5.2-FP8",
        "zai-org/GLM-5",
        "zai-org/GLM-5.3",
    ],
    default_encoding=Glm5_1Config.DEFAULT_ENCODING,
    supported_encodings=Glm5_1Config.SUPPORTED_ENCODINGS,
    multi_gpu_supported=True,
    modules={GraphRole.DECODER: Glm5_1Decoder},
    tokenizer=GlmTokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    weight_rules=glm5_1_weight_rules,
    use_weight_rules=True,
    supports_empty_batches=True,
    requires_max_batch_context_length=True,
    supports_nvfp4_kv_cache=True,
    config=Glm5_1Config,
    tool_parser="glm45",
    format_spec=glm_format_spec,
    reasoning_parser="glm45",
    default_structured_output_backend="xgrammar",
    # GLM strongly prefers pretty-printed JSON: under the compact grammar its
    # content-bearing continuations are all masked at the first array decision
    # and the schema's shortest terminator wins (measured 8/8 degenerate
    # {"findings":[]} vs 0/8 whitespace-tolerant on GLM-5.2). Whitespace runs
    # stay bounded via STRUCTURED_OUTPUT_MAX_WHITESPACE_RUN.
    default_structured_output_any_whitespace=True,
    checkpoint_drafts={"mtp": "MTPGlmMoeDsaDraftModel"},
    # Mach binds the fused MTP graph by the name the unified module had.
    spec_decode_graph_names={"mtp": "UnifiedMTPGlm5_2"},
)

# The NextN layer ships in the target's checkpoint, which has no config of its
# own, so spec decoding names this architecture from the target's.
glm5_1_mtp_draft_arch = SupportedArchitecture(
    name="MTPGlmMoeDsaDraftModel",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["zai-org/GLM-5.2-FP8"],
    default_encoding=Glm5_1Config.DEFAULT_ENCODING,
    supported_encodings=Glm5_1Config.SUPPORTED_ENCODINGS,
    # Split over the target's devices, as the target is.
    multi_gpu_supported=True,
    modules={GraphRole.DRAFT: Glm5_1MTP},
    draft=mtp_draft_registration,
    per_row_sampling_acceptance=True,
    tokenizer=TextTokenizer,
    context_type=TextContext,
    default_weights_format=WeightsFormat.safetensors,
    weight_rules=glm5_1_mtp_weight_rules,
    use_weight_rules=True,
    config=Glm5_1MTPArchConfig,
    requires_max_batch_context_length=True,
    # The layer reads the same cache layout as the target's.
    supports_nvfp4_kv_cache=True,
)
