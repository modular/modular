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
"""Registers MiMo-V2 with the ModuleV3 registry."""

from pathlib import Path

from max.graph.weights import WeightsFormat
from max.pipelines.context import TextContext
from max.pipelines.lib import SupportedArchitecture
from max.pipelines.lib.graph_specs import GraphRole
from max.pipelines.modeling.types import InputModality, PipelineTask

from .batch_processor import MiMoV2BatchProcessor
from .mimo_v2 import MiMoV2Decoder
from .model_config import MiMoV2Config
from .tokenizer import MiMoV2Tokenizer
from .vision import MiMoVisionEncoder
from .weight_rules import mimo_v2_weight_rules

# The tokenizer, parsers and context match the checkpoint's. The registered
# decoder declares the existing positional input layout. A serving engine
# encodes images through the artifact's preprocessing and vision graphs; MAX
# Serve's tokenizer takes text only. The checkpoint loads through rules,
# which drop the tensors of the drafter and audio tokenizer the repo ships in
# subfolders.
mimo_v2_modulev3_arch = SupportedArchitecture(
    name="MiMoV2ForCausalLM",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["XiaomiMiMo/MiMo-V2.6-Flash-RL"],
    format_spec=Path(__file__).parent / "formatspec.json",
    default_weights_format=WeightsFormat.safetensors,
    # This package's config: it validates the dense-MLP scale-granule split
    # the V3 build needs at plan time, where the graph-API config would
    # accept a degree the build later rejects.
    default_encoding=MiMoV2Config.DEFAULT_ENCODING,
    supported_encodings=MiMoV2Config.SUPPORTED_ENCODINGS,
    pipeline_model=None,
    modules={
        GraphRole.DECODER: MiMoV2Decoder,
        GraphRole.VISION: MiMoVisionEncoder,
    },
    tokenizer=MiMoV2Tokenizer,
    context_type=TextContext,
    # A speculative pairing builds the tower and takes image rows only for a
    # target that declares images.
    input_modalities={InputModality.TEXT, InputModality.IMAGE},
    weight_rules=mimo_v2_weight_rules,
    use_weight_rules=True,
    config=MiMoV2Config,
    batching=MiMoV2BatchProcessor,
    multi_gpu_supported=True,
    supports_overlap_scheduler=False,
    # MiMo-V2's DFlash drafter declares the Llama 3 draft's name, but it is
    # sharded like its target and stored in a format of its own.
    draft_architectures={
        "dflash": {"DFlashDraftModel": "DFlashMiMoV2DraftModel"}
    },
    # Mach finds the fused graph by this name.
    spec_decode_graph_names={"dflash": "unified_dflash_mimo_v2"},
    supports_spec_decode_mixed_batches=True,
)
