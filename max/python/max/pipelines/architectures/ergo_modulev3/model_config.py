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
"""Config for the Ergo architecture."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParamInterface, MultiKVCacheParams
from max.nn.outputs import ReturnLogits
from max.pipelines.architectures.gpt_oss.hybrid_kv_params_util import (
    hybrid_swa_full_kv_params,
)
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import (
    _select_quantization_encoding,
)
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
    ModelOutputConfig,
)
from max.pipelines.lib.registration_runtime import (
    DeploymentConfig,
    ModuleRuntime,
)
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from max.pipelines.weights.quant import is_mxfp4_checkpoint
from max.tensor.sharding import DeviceMesh
from transformers import AutoConfig
from typing_extensions import Self, override


def _check_parallel_layout(
    pipeline_config: PipelineConfig, num_experts: int, n_devices: int
) -> None:
    """Rejects a layout Ergo's decoder does not build.

    Raises:
        NotImplementedError: Data or expert parallelism.
        ValueError: A device count that does not divide the routed experts.
    """
    dp = pipeline_config.model.data_parallel_degree
    if dp != 1:
        raise NotImplementedError(
            "Ergo runs attention tensor parallel over every device; got "
            f"data_parallel_degree={dp}."
        )
    ep_size = pipeline_config.runtime.ep_size
    if ep_size != 1:
        raise NotImplementedError(
            "Ergo places whole routed experts on each device and does not "
            f"run expert parallelism; got ep_size={ep_size}."
        )
    if num_experts % n_devices:
        raise ValueError(
            f"Ergo places whole routed experts on each device, so the device "
            f"count must divide the {num_experts} experts; got {n_devices}."
        )


@dataclass(kw_only=True)
class ErgoConfig(
    ArchConfigWithStoredKVParams,
    ArchConfigWithKVCache,
    DeploymentConfig,
):
    """Configuration for Ergo decoder-only MoE models.

    Ergo alternates sliding-window RoPE layers with full-attention NoPE
    layers, puts a dense relu² MLP on the first layers and a sigmoid top-k
    MoE with a shared expert on the rest, and keeps a float32 residual
    stream that every sublayer joins through a learned residual gate.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "float4_e2m1fnx2"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {"float4_e2m1fnx2"}

    vocab_size: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    dense_intermediate_size: int
    """Intermediate size of the dense MLP layers."""
    moe_intermediate_size: int
    shared_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    rms_norm_eps: float
    sliding_window: int
    """Keys a sliding layer attends to, counting the current token."""
    rope_theta: float
    """RoPE base of the sliding-attention layers; full-attention layers have
    no positional encoding."""
    layer_types: list[str]
    """``"sliding_attention"`` or ``"full_attention"``, one per layer."""
    mlp_layer_types: list[str]
    """``"dense"`` or ``"sparse"``, one per layer."""
    max_seq_len: int
    dtype: DType
    """The packed storage dtype of the routed experts; every other layer is
    bfloat16 or float32."""
    devices: list[DeviceRef]
    kv_params: KVCacheParamInterface
    return_logits: ReturnLogits = ReturnLogits.LAST_TOKEN
    mesh: DeviceMesh | None = None
    """The decoder's tensor-parallel mesh, set by :meth:`apply_runtime`."""
    use_subgraphs: bool = True

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
        *,
        allow_kv_head_replication: bool = False,
    ) -> MultiKVCacheParams:
        """Builds the sliding/full two-leaf KV cache tree."""
        return hybrid_swa_full_kv_params(
            layer_types=huggingface_config.layer_types,
            sliding_window=huggingface_config.sliding_window,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
            n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=cls.get_head_dim(huggingface_config),
            allow_kv_head_replication=allow_kv_head_replication,
        )

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes an ErgoConfig from the pipeline configuration.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            model_config: The MAX model configuration to read the HuggingFace
                config from. Defaults to ``pipeline_config.model``.
            max_seq_len: The maximum sequence length the config allows.

        Returns:
            The config, before :meth:`finalize` reads the checkpoint.
        """
        model_config = model_config or pipeline_config.model
        hf = model_config.huggingface_config
        if hf is None:
            raise ValueError(
                f"HuggingFace config is required for '{model_config.model_path}'."
            )
        quantization_encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs
        ]
        _check_parallel_layout(
            pipeline_config, hf.num_experts, len(device_refs)
        )
        global_attention_scale = getattr(hf, "global_attention_scale", None)
        if global_attention_scale is not None:
            raise NotImplementedError(
                "Ergo does not scale the full-attention logits; got "
                f"global_attention_scale={global_attention_scale}."
            )
        rope_parameters = hf.rope_parameters
        if rope_parameters.get("full_attention") is not None:
            raise ValueError(
                "Ergo full-attention layers run without RoPE, but the config "
                f"gives them {rope_parameters['full_attention']!r}."
            )
        sliding_rope = rope_parameters["sliding_attention"]
        if sliding_rope.get("rope_type", "default") != "default":
            raise ValueError(
                "Ergo supports only default RoPE on sliding layers, got "
                f"{sliding_rope['rope_type']!r}."
            )
        return cls(
            vocab_size=hf.vocab_size,
            hidden_size=hf.hidden_size,
            num_attention_heads=hf.num_attention_heads,
            num_key_value_heads=hf.num_key_value_heads,
            head_dim=cls.get_head_dim(hf),
            dense_intermediate_size=hf.first_dense_intermediate_size,
            moe_intermediate_size=hf.moe_intermediate_size,
            shared_intermediate_size=hf.shared_intermediate_size,
            num_experts=hf.num_experts,
            num_experts_per_tok=hf.num_experts_per_tok,
            routed_scaling_factor=float(hf.moe_routed_scaling_factor),
            rms_norm_eps=hf.rms_norm_eps,
            sliding_window=hf.sliding_window,
            rope_theta=float(sliding_rope["rope_theta"]),
            layer_types=list(hf.layer_types),
            mlp_layer_types=list(hf.mlp_layer_types),
            max_seq_len=max_seq_len,
            dtype=supported_encoding_dtype(quantization_encoding),
            devices=device_refs,
            kv_params=cls.construct_kv_params(
                huggingface_config=hf,
                pipeline_config=pipeline_config,
                devices=device_refs,
                kv_cache_config=model_config.kv_cache,
                cache_dtype=cache_dtype_for_encoding(
                    quantization_encoding,
                    model_config.kv_cache.kv_cache_format,
                ),
            ),
            use_subgraphs=model_config.use_subgraphs,
        )

    def finalize(
        self,
        huggingface_config: AutoConfig,
        state_dict: Mapping[str, WeightData],
        outputs: ModelOutputConfig,
    ) -> Self:
        """Returns the config completed with the checkpoint and the outputs.

        Args:
            huggingface_config: The checkpoint's model configuration.
            state_dict: The adapted checkpoint weights.
            outputs: The outputs the pipeline requires.

        Returns:
            A copy that returns the logits ``outputs`` asks for.

        Raises:
            NotImplementedError: If the checkpoint is not MXFP4.
        """
        del state_dict
        if not is_mxfp4_checkpoint(huggingface_config):
            raise NotImplementedError(
                "Ergo runs MXFP4 routed experts; the checkpoint's "
                "quantization_config is "
                f"{getattr(huggingface_config, 'quantization_config', None)!r}."
            )
        return replace(self, return_logits=outputs.return_logits)

    def apply_runtime(self, runtime: ModuleRuntime) -> Self:
        """Returns the config placed on the deployment's mesh."""
        return replace(self, mesh=runtime.mesh)
