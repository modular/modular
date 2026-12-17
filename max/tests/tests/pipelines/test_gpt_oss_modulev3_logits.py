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

"""Tests the GPT-OSS ModuleV3 decoder graph: its logit outputs and MoE ops."""

from __future__ import annotations

import re
from collections.abc import Iterator

import pytest
from max import functional as F
from max.driver import (
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.kv_cache import MHAKVCacheParams, MultiKVCacheParams
from max.nn.outputs import ReturnLogits
from max.nn.rope_scaling import YarnScalingParams
from max.pipelines.architectures.gpt_oss_modulev3 import GptOss
from max.pipelines.architectures.gpt_oss_modulev3.model_config import (
    GptOssConfig,
)
from max.pipelines.lib.module_registration import (
    _DecoderGraph,
    decoder_input_types,
)
from max.pipelines.lib.registration_runtime import ModuleRuntime
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh

_VOCAB_SIZE = 256


@pytest.fixture(scope="module", autouse=True)
def virtual_gpus() -> Iterator[None]:
    """Lets the decoder stage a TP mesh on the CPU-only workers."""
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(2)
    try:
        yield
    finally:
        set_virtual_device_count(0)


def _decoder_graph(num_devices: int, return_logits: ReturnLogits) -> Graph:
    devices = [Accelerator(i) for i in range(num_devices)]
    refs = [DeviceRef.from_device(d) for d in devices]

    def kv() -> MHAKVCacheParams:
        return MHAKVCacheParams(
            dtype=DType.bfloat16,
            n_kv_heads=2,
            head_dim=64,
            num_layers=1,
            devices=refs,
            page_size=128,
        )

    kv_params = MultiKVCacheParams.from_params(
        {"sliding_attention": kv(), "full_attention": kv()}
    )
    config = GptOssConfig(
        vocab_size=_VOCAB_SIZE,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        hidden_activation="silu",
        max_position_embeddings=4096,
        rms_norm_eps=1e-5,
        rope_theta=150000.0,
        attention_bias=True,
        sliding_window=128,
        num_local_experts=4,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.9,
        layer_types=["sliding_attention", "full_attention"],
        attention_dropout=0.0,
        rope_scaling=YarnScalingParams(
            factor=32.0,
            beta_fast=32.0,
            beta_slow=1.0,
            original_max_position_embeddings=4096,
            truncate=False,
        ),
        query_pre_attn_scalar=None,
        final_logit_softcapping=None,
        attn_logit_softcapping=None,
        swiglu_limit=7.0,
        dtype=DType.bfloat16,
        devices=refs,
        interleaved_rope_weights=False,
        kv_params=kv_params,
        return_logits=return_logits,
    )
    mesh = DeviceMesh(tuple(devices), (num_devices,), ("tp",))
    config = config.apply_runtime(
        ModuleRuntime(
            mesh=mesh,
            data_parallel_degree=1,
            max_batch_input_tokens=4096,
            max_batch_total_tokens=None,
        )
    )
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        decoder = GptOss(config)
    return (
        _DecoderGraph(decoder)
        .trace(decoder_input_types(kv_params, refs[0]))
        .graph
    )


def _output_tensor_types(graph: Graph) -> list[TensorType]:
    types = [t for t in graph.output_types if isinstance(t, TensorType)]
    assert len(types) == len(graph.output_types)
    return types


@pytest.mark.parametrize("num_devices", [1, 2])
def test_last_token_returns_only_next_token_logits(num_devices: int) -> None:
    (next_token_logits,) = _output_tensor_types(
        _decoder_graph(num_devices, ReturnLogits.LAST_TOKEN)
    )
    assert next_token_logits.dtype == DType.float32
    assert next_token_logits.shape[-1] == _VOCAB_SIZE


@pytest.mark.parametrize("num_devices", [1, 2])
@pytest.mark.parametrize(
    "return_logits", [ReturnLogits.VARIABLE, ReturnLogits.ALL]
)
def test_returns_full_vocab_logits_and_offsets_on_the_first_device(
    num_devices: int, return_logits: ReturnLogits
) -> None:
    next_token_logits, logits, offsets = _output_tensor_types(
        _decoder_graph(num_devices, return_logits)
    )
    first_device = DeviceRef.GPU(0)
    for t in (next_token_logits, logits):
        assert t.dtype == DType.float32
        assert t.rank == 2
        assert t.shape[-1] == _VOCAB_SIZE
        assert t.device == first_device
    assert offsets.rank == 1
    assert offsets.device == first_device


@pytest.mark.parametrize("num_devices", [1, 2])
def test_router_runs_as_one_topk_router_op_per_device(
    num_devices: int,
) -> None:
    """Each layer routes through ``moe.topk.router`` on every device."""
    ir = str(_decoder_graph(num_devices, ReturnLogits.LAST_TOKEN)._mlir_op)
    routers = re.findall(
        r'mo\.custom \[symbol = "(moe\.topk\.router[^"]*)", device = .*?, '
        r"parameters = \{([^}]*)\}\]",
        ir,
    )
    num_layers = 2
    assert len(routers) == num_layers * num_devices
    for symbol, parameters in routers:
        assert symbol == "moe.topk.router"
        assert "n_experts_per_tok = 2" in parameters
        assert "norm_weights = true" in parameters
        assert 'scoring = "softmax"' in parameters


@pytest.mark.parametrize("num_devices", [1, 2])
def test_experts_run_as_expert_ffn_ops_without_the_down_bias(
    num_devices: int,
) -> None:
    """Each device runs its slice of the experts as one ``.bias`` op.

    The down bias stays out of the op, so tensor parallelism adds it once,
    after the all-reduce.
    """
    ir = str(_decoder_graph(num_devices, ReturnLogits.LAST_TOKEN)._mlir_op)
    ffn = re.findall(
        r'mo\.custom \[symbol = "(moe\.expert\.ffn[^"]*)", device = .*?, '
        r"parameters = \{([^}]*)\}\]\([^)]*\) : ([^\n]*)",
        ir,
    )
    num_layers = 2
    assert len(ffn) == num_layers * num_devices
    moe_dim = 128 // num_devices
    for symbol, parameters, operands in ffn:
        assert symbol == "moe.expert.ffn.bias"
        assert 'activation = "swigluoai"' in parameters
        assert "interleaved = true" in parameters
        assert "has_down_bias = false" in parameters
        assert f"[4, {2 * moe_dim}, 128], bf16" in operands
        assert f"[4, 128, {moe_dim}], bf16" in operands
