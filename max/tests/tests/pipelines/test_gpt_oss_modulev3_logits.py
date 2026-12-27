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
_NUM_LAYERS = 2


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


def _decoder(
    num_devices: int,
    dtype: DType = DType.bfloat16,
) -> tuple[GptOss, MultiKVCacheParams, list[DeviceRef]]:
    devices = [Accelerator(i) for i in range(num_devices)]
    refs = [DeviceRef.from_device(d) for d in devices]

    def kv() -> MHAKVCacheParams:
        return MHAKVCacheParams(
            dtype=dtype,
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
        num_hidden_layers=_NUM_LAYERS,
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
        dtype=dtype,
        devices=refs,
        interleaved_rope_weights=False,
        kv_params=kv_params,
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
    with F.lazy(), default_dtype(dtype), default_device(mesh):
        decoder = GptOss(config)
    return decoder, kv_params, refs


def _decoder_graph(
    num_devices: int,
    dtype: DType = DType.bfloat16,
) -> Graph:
    decoder, kv_params, refs = _decoder(num_devices, dtype)
    return (
        _DecoderGraph(decoder)
        .trace(
            decoder_input_types(
                kv_params,
                refs[0],
                logit_rows=True,
            )
        )
        .graph
    )


def _output_tensor_types(graph: Graph) -> list[TensorType]:
    types = [t for t in graph.output_types if isinstance(t, TensorType)]
    assert len(types) == len(graph.output_types)
    return types


@pytest.mark.parametrize("num_devices", [1, 2])
def test_the_tail_returns_one_logits_tensor(num_devices: int) -> None:
    (logits,) = _output_tensor_types(_decoder_graph(num_devices))
    assert logits.dtype == DType.bfloat16
    assert logits.rank == 2
    assert logits.shape[-1] == _VOCAB_SIZE
    assert logits.device == DeviceRef.GPU(0)


@pytest.mark.parametrize("num_devices", [1, 2])
def test_router_runs_as_one_topk_router_op_per_device(
    num_devices: int,
) -> None:
    """Each layer routes through ``moe.topk.router`` on every device."""
    ir = str(_decoder_graph(num_devices)._mlir_op)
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
    ir = str(_decoder_graph(num_devices)._mlir_op)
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


@pytest.mark.parametrize("dtype", [DType.bfloat16, DType.float16])
def test_every_norm_cancels_the_residual_scale(dtype: DType) -> None:
    decoder, _, _ = _decoder(1, dtype)
    model = decoder.language_model
    scale = decoder.config.residual_scale
    if dtype == DType.bfloat16:
        assert scale == 1.0
    else:
        assert scale < 1.0
    assert model.residual_scale == scale

    eps = decoder.config.rms_norm_eps * scale**2
    assert model.norm.eps == eps
    for block in model.layers:
        assert block.residual_scale == scale
        assert block.input_layernorm.eps == eps
        assert block.post_attention_layernorm.eps == eps


def test_float16_scales_the_embedding_and_each_sublayer_output() -> None:
    def multiplies(dtype: DType) -> int:
        graph = _decoder_graph(1, dtype)
        return str(graph).count("mo.mul")

    # One at the embedding, and one before each of a block's residual adds.
    assert multiplies(DType.float16) - multiplies(DType.bfloat16) == (
        1 + 2 * _NUM_LAYERS
    )
