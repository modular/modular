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
# Copied from max/python/max/pipelines/architectures/deepseekV3_modulev3/model_config.py
# and deepseekV3/model_config.py (mla_kv_cache_quant_config) at main 5c257c094d9.
"""Config for DeepseekV3 models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.nn.ep_config import EPConfig, calculate_ep_max_tokens_per_rank
from max.nn.kv_cache import (
    KVCacheParams,
    KVCacheQuantizationConfig,
    spec_decode_cache_slack,
)
from max.nn.kv_cache.cache_params import FP4_KV_CACHE_QUANTIZATION_GRANULARITY
from max.nn.quant_config import QuantConfig
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import _select_quantization_encoding
from max.pipelines.lib.data_parallel import check_data_parallel_experts
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ModelOutputConfig,
)
from max.pipelines.lib.pipeline_variants.utils import get_rope_theta
from max.pipelines.lib.registration_runtime import (
    ExpertParallelDeploymentConfig,
    ModuleRuntime,
)
from max.pipelines.lib.utils import upper_bounded_default
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from max.pipelines.weights.quant import parse_quant_config
from max.tensor.sharding import DeviceMesh
from transformers import AutoConfig
from typing_extensions import Self, override


def mla_kv_cache_quant_config(
    cache_dtype: DType, qk_rope_head_dim: int
) -> KVCacheQuantizationConfig | None:
    """Returns the quantization config of an MLA latent cache of `cache_dtype`.

    A `uint8` cache is a packed NVFP4 latent with one E4M3 scale per 16
    elements. Its `qk_rope_head_dim` rope dims stay FP8, as in an FP8 cache:
    rope dominates the attention scores, so E2M1 there costs accuracy. An FP8
    cache reads at unit scale and carries no scales.
    """
    if cache_dtype == DType.uint8:
        return KVCacheQuantizationConfig(
            scale_dtype=DType.float8_e4m3fn,
            quantization_granularity=FP4_KV_CACHE_QUANTIZATION_GRANULARITY,
            fp8_tail_dim=qk_rope_head_dim,
        )
    if cache_dtype in (DType.float8_e4m3fn, DType.float8_e4m3fnuz):
        # TODO(SERVOPT-1094): Set a valid scale_dtype when SnapMLA needs
        # kv_scales.
        return KVCacheQuantizationConfig(
            scale_dtype=DType.int8, quantization_granularity=32
        )
    return None


@dataclass(kw_only=True)
class DeepseekV3Config(ArchConfigWithKVCache, ExpertParallelDeploymentConfig):
    """Configuration for DeepseekV3 models (single-GPU, ModuleV3)."""

    takes_batch_context_lengths: ClassVar[bool] = True

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float8_e4m3fn",
        "float4_e2m1fnx2",
    }

    # MAX specific fields
    dtype: DType
    kv_params: KVCacheParams
    devices: list[DeviceRef]
    quantization_encoding: SupportedEncoding | None = None

    mesh: DeviceMesh | None = None
    """Device mesh for sharding across multiple devices."""

    ep_config: EPConfig | None = None
    """Expert-parallel configuration, or ``None`` for replicated/TP experts.

    Set by :meth:`apply_runtime` when ``--ep-size > 1``.
    """

    data_parallel_degree: int = 1
    """Number of data-parallel attention replicas. Selects the decoder layer's
    parallelism mode together with :attr:`ep_config`."""

    vocab_size: int = 129280
    hidden_size: int = 7168
    intermediate_size: int = 18432
    moe_intermediate_size: int = 2048
    moe_layer_freq: int = 1
    num_hidden_layers: int = 61
    num_attention_heads: int = 128
    num_key_value_heads: int = 128
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    routed_scaling_factor: float = 2.5
    kv_lora_rank: int = 512
    q_lora_rank: int | None = 1536
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    qk_nope_head_dim: int = 128
    topk_method: str = "noaux_tc"
    n_group: int = 8
    topk_group: int = 4
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 3
    norm_topk_prob: bool = True
    hidden_act: str = "silu"

    max_position_embeddings: int = 4096
    """Maximum positional embeddings as defined by the original model."""
    max_seq_len: int
    """Maximum sequence length as defined by the MAX Engine pipeline
    configuration. Required so that a subclass ``initialize`` that forgets to
    resolve it fails at construction instead of inheriting another model's
    limit."""

    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    rope_interleave: bool = True
    scoring_func: str = "sigmoid"
    attention_bias: bool = False
    attention_dropout: float = 0.0

    correction_bias_dtype: DType | None = None
    max_batch_context_length: int = 131072
    graph_mode: str = "auto"  # "auto" | "prefill" | "decode"

    quant_config: QuantConfig | None = None
    """Block-scaled quantization config when the checkpoint is FP8/FP4.

    Set from the checkpoint by :meth:`finalize`; ``None`` for bf16
    checkpoints.
    """

    mla_o_proj_quantized: bool = True
    """Whether the MLA output projection is quantized."""

    dense_mlp_layers_without_quant: frozenset[int] = frozenset()
    """Dense prefix layers (indices ``< first_k_dense_replace``) that skip MLP quant."""

    def __post_init__(self) -> None:
        if self.hidden_act != "silu":
            raise ValueError(
                "'silu' is the only hidden_act currently supported"
            )

        rope_type = self.rope_scaling and self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type")
        )
        if rope_type and rope_type != "yarn":
            raise ValueError(
                "'yarn' is the only rope_scaling type currently supported"
            )

        if self.tie_word_embeddings:
            raise ValueError("tie_word_embeddings is not supported yet")

    def get_kv_params(self) -> KVCacheParams:
        """The KV cache parameters for this config."""
        return self.kv_params

    def get_max_seq_len(self) -> int:
        """The maximum sequence length the config allows."""
        return self.max_seq_len

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: AutoConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """The longest sequence that fits the KV cache."""
        return upper_bounded_default(
            upper_bound=huggingface_config.max_position_embeddings,
            default=model_config.max_length,
        )

    @staticmethod
    def construct_kv_params(
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParams:
        """Builds the KV cache parameters from the cache config."""
        return kv_cache_config.to_params(
            dtype=cache_dtype,
            # n_kv_heads should always be 1 because we only cache a single latent vector
            # in LatentAttention
            n_kv_heads=1,
            head_dim=huggingface_config.kv_lora_rank
            + huggingface_config.qk_rope_head_dim,
            num_layers=DeepseekV3Config.get_num_layers(huggingface_config),
            devices=devices,
            is_mla=True,
            num_q_heads=huggingface_config.num_attention_heads,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            # Only an NVFP4 latent needs scales; the FP8 cache keeps its
            # scale-free layout, which exported graphs' input specs record.
            kvcache_quant_config=mla_kv_cache_quant_config(
                cache_dtype, huggingface_config.qk_rope_head_dim
            )
            if cache_dtype == DType.uint8
            else None,
            # A V3.2 indexer cache paired with this one carries these too, and
            # the pair must agree.
            speculative_method=pipeline_config.speculative.speculative_method
            if pipeline_config.speculative
            else None,
            num_draft_tokens=(
                pipeline_config.speculative.num_speculative_tokens or 0
            )
            if pipeline_config.speculative
            else 0,
        )

    @staticmethod
    def get_num_layers(huggingface_config: AutoConfig) -> int:
        """The number of hidden layers in the checkpoint."""
        return huggingface_config.num_hidden_layers

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes a DeepseekV3Config instance from pipeline configuration."""
        model_config = model_config or pipeline_config.model
        config = model_config.huggingface_config
        if config is None:
            raise ValueError(
                "HuggingFace config is required for"
                f" '{model_config.model_path}', but config could not be loaded."
                " Please ensure the model repository contains a valid"
                " config.json file."
            )
        kv_cache_config = model_config.kv_cache
        quantization_encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        dtype = supported_encoding_dtype(quantization_encoding)
        cache_dtype = cache_dtype_for_encoding(
            quantization_encoding, model_config.kv_cache.kv_cache_format
        )

        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs
        ]

        kv_params = cls.construct_kv_params(
            huggingface_config=config,
            pipeline_config=pipeline_config,
            devices=device_refs,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
        )

        if pipeline_config.runtime.pipeline_role == "prefill_only":
            graph_mode = "prefill"
        elif pipeline_config.runtime.pipeline_role == "decode_only":
            graph_mode = "decode"
        else:
            graph_mode = "auto"

        return cls(
            dtype=dtype,
            kv_params=kv_params,
            devices=device_refs,
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            moe_intermediate_size=config.moe_intermediate_size,
            moe_layer_freq=config.moe_layer_freq,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            n_shared_experts=config.n_shared_experts,
            n_routed_experts=config.n_routed_experts,
            routed_scaling_factor=config.routed_scaling_factor,
            kv_lora_rank=config.kv_lora_rank,
            q_lora_rank=config.q_lora_rank,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            qk_nope_head_dim=config.qk_nope_head_dim,
            topk_method=config.topk_method,
            n_group=config.n_group,
            topk_group=config.topk_group,
            num_experts_per_tok=config.num_experts_per_tok,
            first_k_dense_replace=config.first_k_dense_replace,
            norm_topk_prob=config.norm_topk_prob,
            hidden_act=config.hidden_act,
            max_position_embeddings=config.max_position_embeddings
            + spec_decode_cache_slack(kv_params),
            max_seq_len=max_seq_len,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=config.tie_word_embeddings,
            rope_theta=get_rope_theta(config),
            rope_scaling=config.rope_scaling,
            rope_interleave=getattr(config, "rope_interleave", True),
            scoring_func=config.scoring_func,
            attention_bias=config.attention_bias,
            attention_dropout=config.attention_dropout,
            graph_mode=graph_mode,
            data_parallel_degree=model_config.data_parallel_degree,
            quantization_encoding=quantization_encoding,
        )

    def finalize(
        self,
        huggingface_config: AutoConfig,
        state_dict: Mapping[str, Any],
        outputs: ModelOutputConfig,
    ) -> Self:
        """Returns the config completed with the checkpoint's quantization.

        The decoder returns only the last token's logits, whatever
        ``outputs`` asks for.

        Raises:
            KeyError: If a ``noaux_tc`` router has no correction bias.
        """
        del outputs
        quant_config = None
        if self.dtype in (
            DType.float8_e4m3fn,
            DType.uint8,
            DType.float4_e2m1fn,
        ):
            quant_config = parse_quant_config(
                huggingface_config, state_dict, self.dtype
            )
        correction_bias_dtype = self.correction_bias_dtype
        if self.topk_method == "noaux_tc":
            bias = next(
                (
                    value
                    for key, value in state_dict.items()
                    if key.endswith("e_score_correction_bias")
                ),
                None,
            )
            if bias is None:
                raise KeyError("Expected e_score_correction_bias in state_dict")
            correction_bias_dtype = bias.dtype
        return replace(
            self,
            quant_config=quant_config,
            correction_bias_dtype=correction_bias_dtype,
        )

    def expert_parallel_config(self, runtime: ModuleRuntime) -> EPConfig:
        """Sizes the expert-parallel buffers for ``runtime``.

        Tokens dispatch in the checkpoint's FP8 or NVFP4 format when it is
        quantized, else in bf16. The shared expert fuses with the routed ones
        only when it has their shape and weight layout: a modelopt
        ``*shared_experts*`` ignore leaves them bf16, which can't be stacked
        with the packed routed experts.
        """
        quant_config = self.quant_config
        quantized_dispatch = quant_config is not None and (
            self.dtype.is_float8() or quant_config.is_nvfp4
        )
        n_devices = len(runtime.mesh.devices)
        return EPConfig(
            dispatch_dtype=self.dtype if quantized_dispatch else DType.bfloat16,
            dispatch_quant_config=quant_config if quantized_dispatch else None,
            combine_dtype=DType.bfloat16,
            hidden_size=self.hidden_size,
            top_k=self.num_experts_per_tok,
            n_experts=self.n_routed_experts,
            max_tokens_per_rank=calculate_ep_max_tokens_per_rank(
                max_batch_input_tokens=runtime.max_batch_input_tokens,
                ep_size=runtime.ep_size,
                data_parallel_degree=runtime.data_parallel_degree,
                use_allreduce=runtime.ep_use_allreduce,
            ),
            n_gpus_per_node=n_devices,
            n_nodes=runtime.ep_size // n_devices,
            fused_shared_expert=self.n_shared_experts == 1
            and (
                quant_config is None
                or quant_config.shared_experts_use_quant(self.dtype)
            ),
            use_allreduce=runtime.ep_use_allreduce,
        )

    def apply_runtime(self, runtime: ModuleRuntime) -> Self:
        """Returns the config placed on the deployment's mesh.

        Raises:
            NotImplementedError: If data parallelism runs over fewer
                replicas than devices, or with the allreduce expert
                exchange.
        """
        n_devices = len(runtime.mesh.devices)
        if 1 < runtime.data_parallel_degree != n_devices:
            raise NotImplementedError(
                f"data_parallel_degree={runtime.data_parallel_degree} must "
                f"equal the device count ({n_devices}); dp x tp meshes are "
                "not supported yet."
            )
        check_data_parallel_experts(runtime.data_parallel_degree, runtime.ep)
        return replace(
            self,
            mesh=runtime.mesh,
            ep_config=runtime.ep,
            max_batch_context_length=(
                runtime.max_batch_total_tokens or self.max_batch_context_length
            ),
        )
