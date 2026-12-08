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

"""Types to interface with ML pipelines such as text/token generation."""

from max.config import (
    MAXConfig,
    convert_max_config_value,
    deep_merge_max_configs,
    get_default_max_config_file_section_name,
    resolve_max_config_inheritance,
)
from max.driver import (
    float32_array_to_buffer,
    float32_to_bfloat16_as_uint16,
)
from max.pipelines.sampling import (
    SamplingConfig,
    rejection_sampler,
    rejection_sampler_with_residuals,
    token_sampler,
)
from max.pipelines.weights.hf_utils import (
    HuggingFaceRepo,
    download_weight_files,
    generate_local_model_path,
    try_to_load_from_cache,
    validate_hf_repo_access,
)
from max.pipelines.weights.quant import parse_quant_config
from max.pipelines.weights.weight_path_parser import WeightPathParser

from .audio_tokenizer import AudioGenerationTokenizer
from .config import (
    DenoisingCacheConfig,
    DenoisingCacheSettings,
    KVCacheConfig,
    KVConnectorConfig,
    LoRAConfig,
    MAXModelConfig,
    MAXModelConfigBase,
    PipelineArgs,
    PipelineConfig,
    PipelineRole,
    ProfilingConfig,
    RepoType,
    RopeType,
    SpeculativeConfig,
    SupportedEncoding,
    is_float4_encoding,
    parse_supported_encoding_from_file_name,
    supported_encoding_dtype,
    supported_encoding_quantization,
    supported_encoding_supported_devices,
    supported_encoding_supported_on,
)
from .embeddings_pipeline import EmbeddingsPipeline, EmbeddingsPipelineType
from .graph_specs import GraphRole, GraphSpec, compile_and_init_graphs
from .interfaces import (
    AlwaysSignalBuffersMixin,
    BatchProcessor,
    BatchProcessorRuntime,
    GraphPipelineModelWithKVCache,
    ModelInputs,
    ModelOutputs,
    ModuleV3MultiGraphPipelineModelWithKVCache,
    ModuleV3Outputs,
    ModuleV3PipelineModelWithKVCache,
    PipelineModel,
    PipelineModelWithKVCache,
    RaggedBatchProcessor,
    UnifiedEagleOutputs,
    UnifiedSpecDecodeInputs,
    process_ragged_kv_outputs,
    ragged_kv_symbolic_inputs,
)
from .memory_plan import FreeMemory, MemoryPlan, plan_memory
from .model_manifest import ModelManifest
from .pipeline_runtime_config import PipelineRuntimeConfig
from .pipeline_variants import PixelGenerationPipeline, TextGenerationPipeline
from .pipeline_variants.overlap_text_generation import (
    OverlapTextGenerationPipeline,
    SupportsSSMStateWarmup,
)
from .pixel_tokenizer import PixelGenerationTokenizer
from .registry import (
    PIPELINE_REGISTRY,
    PipelineModelType,
    RetrievedPipeline,
    ServeEngine,
    SupportedArchitecture,
)
from .tokenizer import (
    IdentityPipelineTokenizer,
    TextAndVisionTokenizer,
    TextTokenizer,
    build_eos_tracker_for_request,
    max_tokens_to_generate,
    resolve_eos_token_ids,
)
from .utils import CompilationTimer, upper_bounded_default
from .vision_preprocess_cache import VisionPreprocessCache
from .weight_transform import (
    Bitcast,
    CheckpointRole,
    Ignore,
    WeightEntry,
    WeightNaming,
    WeightRenaming,
    WeightRule,
    WeightTransform,
    apply_weight_entries,
)

__all__ = [
    "PIPELINE_REGISTRY",
    "AlwaysSignalBuffersMixin",
    "AudioGenerationTokenizer",
    "BatchProcessor",
    "BatchProcessorRuntime",
    "Bitcast",
    "CheckpointRole",
    "CompilationTimer",
    "DenoisingCacheConfig",
    "DenoisingCacheSettings",
    "EmbeddingsPipeline",
    "EmbeddingsPipelineType",
    "FreeMemory",
    "GraphPipelineModelWithKVCache",
    "GraphRole",
    "GraphSpec",
    "HuggingFaceRepo",
    "IdentityPipelineTokenizer",
    "Ignore",
    "KVCacheConfig",
    "KVConnectorConfig",
    "LoRAConfig",
    "MAXConfig",
    "MAXModelConfig",
    "MAXModelConfigBase",
    "MemoryPlan",
    "ModelInputs",
    "ModelManifest",
    "ModelOutputs",
    "ModuleV3MultiGraphPipelineModelWithKVCache",
    "ModuleV3Outputs",
    "ModuleV3PipelineModelWithKVCache",
    "OverlapTextGenerationPipeline",
    "PipelineArgs",
    "PipelineConfig",
    "PipelineModel",
    "PipelineModelType",
    "PipelineModelWithKVCache",
    "PipelineRole",
    "PipelineRuntimeConfig",
    "PixelGenerationPipeline",
    "PixelGenerationTokenizer",
    "ProfilingConfig",
    "RaggedBatchProcessor",
    "RepoType",
    "RetrievedPipeline",
    "RopeType",
    "SamplingConfig",
    "ServeEngine",
    "SpeculativeConfig",
    "SupportedArchitecture",
    "SupportedEncoding",
    "SupportsSSMStateWarmup",
    "TextAndVisionTokenizer",
    "TextGenerationPipeline",
    "TextTokenizer",
    "UnifiedEagleOutputs",
    "UnifiedSpecDecodeInputs",
    "VisionPreprocessCache",
    "WeightEntry",
    "WeightNaming",
    "WeightPathParser",
    "WeightRenaming",
    "WeightRule",
    "WeightTransform",
    "apply_weight_entries",
    "build_eos_tracker_for_request",
    "compile_and_init_graphs",
    "convert_max_config_value",
    "deep_merge_max_configs",
    "download_weight_files",
    "float32_array_to_buffer",
    "float32_to_bfloat16_as_uint16",
    "generate_local_model_path",
    "get_default_max_config_file_section_name",
    "is_float4_encoding",
    "max_tokens_to_generate",
    "parse_quant_config",
    "parse_supported_encoding_from_file_name",
    "plan_memory",
    "process_ragged_kv_outputs",
    "ragged_kv_symbolic_inputs",
    "rejection_sampler",
    "rejection_sampler_with_residuals",
    "resolve_eos_token_ids",
    "resolve_max_config_inheritance",
    "supported_encoding_dtype",
    "supported_encoding_quantization",
    "supported_encoding_supported_devices",
    "supported_encoding_supported_on",
    "token_sampler",
    "try_to_load_from_cache",
    "upper_bounded_default",
    "validate_hf_repo_access",
]
