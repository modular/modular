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
"""Tests the Qwen3-MoE decoder the architecture registers."""

from __future__ import annotations

from typing import Any

import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn import Module
from max.nn.kv_cache import MHAKVCacheParams
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.lib import GraphRole
from max.pipelines.lib.module_registration import (
    ModuleV3DecoderPipelineModel,
    decoder_input_types,
)
from max.pipelines.lib.registration_runtime import ModuleRuntime
from max.pipelines.lib.role_contracts import DecoderInputs
from max.tensor.sharding import DeviceMesh
from max_contrib.architectures.qwen3 import (
    Qwen3Config,
    Qwen3Decoder,
    Qwen3MoeDecoder,
    qwen3_moe_arch,
)
from max_contrib.architectures.qwen3.weight_adapters import (
    qwen3_moe_weight_rules,
)
from transformers import PretrainedConfig


def _config(**overrides: Any) -> Qwen3Config:
    """The 235B checkpoint's dimensions, overridable for a smaller model."""
    fields: dict[str, Any] = dict(
        hidden_size=4096,
        num_attention_heads=64,
        num_key_value_heads=4,
        num_hidden_layers=94,
        rope_theta=10_000_000.0,
        rope_scaling_params=None,
        max_seq_len=262144,
        intermediate_size=12288,
        interleaved_rope_weights=False,
        vocab_size=151936,
        dtype=DType.bfloat16,
        model_quantization_encoding=None,
        quantization_config=None,
        kv_params=MHAKVCacheParams(
            dtype=DType.bfloat16,
            n_kv_heads=4,
            head_dim=128,
            num_layers=94,
            devices=(DeviceRef.GPU(0),),
        ),
        attention_multiplier=128**-0.5,
        embedding_multiplier=1.0,
        residual_multiplier=1.0,
        rms_norm_eps=1e-6,
        devices=[DeviceRef.GPU(0)],
        clip_qkv=None,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=1536,
    )
    fields.update(overrides)
    return Qwen3Config(**fields)


def _runtime(
    *,
    n_devices: int = 1,
    data_parallel_degree: int = 1,
    ep_size: int = 1,
    ep_use_allreduce: bool = False,
) -> ModuleRuntime:
    """A deployment over a simulated mesh, which repeats one host device."""
    return ModuleRuntime(
        mesh=DeviceMesh(
            tuple(CPU() for _ in range(n_devices)), (n_devices,), ("dp",)
        ),
        data_parallel_degree=data_parallel_degree,
        max_batch_input_tokens=1024,
        max_batch_total_tokens=None,
        ep_size=ep_size,
        ep_use_allreduce=ep_use_allreduce,
        ep=None,
    )


def _tiny_config(**overrides: Any) -> Qwen3Config:
    """A one-layer model small enough to compile on the host."""
    fields: dict[str, Any] = dict(
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        max_seq_len=128,
        intermediate_size=32,
        vocab_size=64,
        attention_multiplier=8**-0.5,
        devices=[DeviceRef.CPU()],
        kv_params=MHAKVCacheParams(
            dtype=DType.bfloat16,
            n_kv_heads=1,
            head_dim=8,
            num_layers=1,
            devices=(DeviceRef.CPU(),),
        ),
        num_experts=0,
    )
    fields.update(overrides)
    return _config(**fields)


def _hidden_state_outputs(
    hidden: ReturnHiddenStates,
) -> tuple[Qwen3Config, Any]:
    """Compiles a one-layer decoder and returns its output types."""
    config = _tiny_config(return_hidden_states=hidden)
    decoder = Qwen3Decoder(config)
    batch = decoder_input_types(config.kv_params, DeviceRef.CPU())
    # The role's input tree of types; the callable then takes its tensors.
    types: Any = DecoderInputs(
        tokens=batch["tokens"],
        input_row_offsets=batch["input_row_offsets"],
        return_n_logits=batch["return_n_logits"],
        kv=batch["kv"],
    )
    run = decoder.compile(types)
    return config, dict(zip(run.out_tree.keys, run.out_layouts, strict=True))


def test_the_moe_architecture_registers_its_decoder() -> None:
    assert dict(qwen3_moe_arch.modules) == {GraphRole.DECODER: Qwen3MoeDecoder}
    assert qwen3_moe_arch.config is Qwen3Config
    assert qwen3_moe_arch.multi_gpu_supported is True
    assert qwen3_moe_arch.supports_device_graph_capture is False
    model = qwen3_moe_arch.pipeline_model
    assert isinstance(model, type)
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    assert model.decoder_cls is Qwen3MoeDecoder


def test_the_moe_decoder_is_a_module_v3_module() -> None:
    assert issubclass(Qwen3MoeDecoder, Module)
    assert Module in Qwen3MoeDecoder.__mro__


def test_the_moe_decoder_keeps_its_graph_name_and_input_order() -> None:
    """The graph name keys the precompiled MEFs; the layout is the ModuleV3
    text decoders' order."""
    assert Qwen3MoeDecoder.graph_name == "qwen3"
    assert Qwen3MoeDecoder.input_layout == (
        "tokens",
        "input_row_offsets",
        "return_n_logits",
        "signals",
        "kv",
    )


def test_the_routed_layers_are_the_checkpoint_s_experts() -> None:
    """`is_moe_layer` follows `mlp_only_layers` and `decoder_sparse_step`."""
    config = Qwen3Config.__new__(Qwen3Config)
    object.__setattr__(config, "num_experts", 8)
    object.__setattr__(config, "decoder_sparse_step", 2)
    object.__setattr__(config, "mlp_only_layers", [1])
    assert config.is_moe_layer(0) is False
    assert config.is_moe_layer(1) is False
    assert config.is_moe_layer(3) is True


def test_a_dense_checkpoint_refuses_expert_parallelism() -> None:
    """The decoder shards the experts tensor-parallel, so an exchange has
    nowhere to go."""
    config = _config(num_experts=0)
    with pytest.raises(ValueError, match="drop --ep-size"):
        config.apply_runtime(_runtime(n_devices=2, ep_size=2))


def test_the_runtime_refuses_a_data_parallel_replica() -> None:
    """One replica per device, tensor-parallel within it."""
    config = _config()
    with pytest.raises(ValueError, match="drop --data-parallel-degree"):
        config.apply_runtime(_runtime(n_devices=2, data_parallel_degree=2))


def test_an_allreduce_exchange_is_refused() -> None:
    config = _config()
    with pytest.raises(ValueError, match="drop --ep-use-allreduce"):
        config.apply_runtime(_runtime(ep_use_allreduce=True))


def test_a_tensor_parallel_deployment_is_accepted() -> None:
    """The shipped shape: one mesh, the experts sharded across it."""
    config = _config()
    assert config.apply_runtime(_runtime(n_devices=4)) is config


def test_every_token_hidden_states_are_served() -> None:
    """ReturnHiddenStates.ALL returns every token's rows, not no hidden
    states, as the final layer's output before the model's norm."""
    config, outputs = _hidden_state_outputs(ReturnHiddenStates.ALL)
    assert set(outputs) == {"next_token_logits", "hidden_states"}
    assert int(outputs["hidden_states"].shape[-1]) == config.hidden_size


def test_the_last_token_hidden_states_are_served() -> None:
    config, outputs = _hidden_state_outputs(ReturnHiddenStates.LAST)
    assert set(outputs) == {"next_token_logits", "hidden_states"}
    assert int(outputs["hidden_states"].shape[-1]) == config.hidden_size


def test_the_artifact_weight_rules_refuse_a_quantized_checkpoint() -> None:
    """The rules copy no data, so they cannot widen FP8 scales to float32."""
    unquantized = PretrainedConfig()
    assert len(qwen3_moe_weight_rules(unquantized)) == 2
    fp8 = PretrainedConfig(
        quantization_config={"quant_method": "fp8", "fmt": "e4m3"}
    )
    with pytest.raises(ValueError, match="unquantized checkpoints only"):
        qwen3_moe_weight_rules(fp8)
