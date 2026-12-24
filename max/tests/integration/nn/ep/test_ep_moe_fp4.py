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

from __future__ import annotations

import os

import pytest
import torch
from max.driver import Accelerator, Buffer, accelerator_api, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    DeviceRef,
    Graph,
    Shape,
    ShardingStrategy,
    TensorType,
    TensorValue,
)
from max.graph.weights import WeightData
from max.nn.activation import GatedActivation
from max.nn.ep_config import EP_COMBINE_MX_MIN_TOKENS, EPConfig
from max.nn.legacy.comm.ep import EPBatchManager, EPCommInitializer
from max.nn.legacy.moe import MoEGate, MoEQuantized
from max.nn.legacy.moe.expert_parallel import forward_moe_sharded_layers
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    QuantFormat,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)
from test_common.graph_utils import is_b100_b200

MOE_DIM = 2048
HIDDEN_DIM = 7168
NUM_EXPERTS = 64

_FLOAT4_EXP_BIAS = 1
_FLOAT4_MANTISSA_BITS = 1
_FP4_MAX = 6.0
_BF16_MANTISSA_BITS = 7
_BF16_EXP_BITS = 8
_BF16_EXP_BIAS = 127


# Reference: https://github.com/vllm-project/vllm/blob/c57d38d603213a9acfd5e83f38d45f9d635124fb/tests/quantization/reference_mxfp4.py
def _dequantize_nvfp4_to_bf16(
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Dequantize FP4 E2M1 packed weights to BF16 on the given device."""
    assert packed_weight.dtype == torch.uint8

    unpacked = torch.zeros(
        *packed_weight.shape[:-1],
        packed_weight.shape[-1] * 2,
        dtype=torch.uint8,
        device=packed_weight.device,
    )
    unpacked[..., 1::2] = (packed_weight >> 4) & 0x0F
    unpacked[..., ::2] = packed_weight & 0x0F

    sign = (unpacked >> 3).to(torch.int32)
    exp = ((unpacked >> 1) & 3).to(torch.int32)
    mantissa = (unpacked & 1).to(torch.int32)

    new_exp = exp - _FLOAT4_EXP_BIAS + _BF16_EXP_BIAS
    new_exp = new_exp * torch.logical_or(exp > 0, mantissa > 0).to(torch.int32)
    new_mantissa = torch.logical_and(mantissa, exp > 0).to(torch.int32)

    bf16_bits = (
        (sign << 15)
        + (new_exp << _BF16_MANTISSA_BITS)
        + (new_mantissa << (_BF16_MANTISSA_BITS - 1))
    ).to(torch.uint16)

    bf16_weight = bf16_bits.view(torch.bfloat16)

    scale = weight_scale.to(torch.float32).repeat_interleave(16, dim=1)
    return (
        bf16_weight.to(torch.float32) * scale * weight_scale_2.to(torch.float32)
    ).to(torch.bfloat16)


# Reference: https://github.com/vllm-project/vllm/blob/c57d38d603213a9acfd5e83f38d45f9d635124fb/tests/quantization/reference_mxfp4.py
def _dequantize_mxfp4_to_bf16(
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize FP4 E2M1 packed weights to BF16 on the given device."""
    assert packed_weight.dtype == torch.uint8

    unpacked = torch.zeros(
        *packed_weight.shape[:-1],
        packed_weight.shape[-1] * 2,
        dtype=torch.uint8,
        device=packed_weight.device,
    )
    unpacked[..., 1::2] = (packed_weight >> 4) & 0x0F
    unpacked[..., ::2] = packed_weight & 0x0F

    sign = (unpacked >> 3).to(torch.int32)
    exp = ((unpacked >> 1) & 3).to(torch.int32)
    mantissa = (unpacked & 1).to(torch.int32)

    new_exp = exp - _FLOAT4_EXP_BIAS + _BF16_EXP_BIAS
    new_exp = new_exp * torch.logical_or(exp > 0, mantissa > 0).to(torch.int32)
    new_mantissa = torch.logical_and(mantissa, exp > 0).to(torch.int32)

    bf16_bits = (
        (sign << 15)
        + (new_exp << _BF16_MANTISSA_BITS)
        + (new_mantissa << (_BF16_MANTISSA_BITS - 1))
    ).to(torch.uint16)

    bf16_weight = bf16_bits.view(torch.bfloat16)

    scale = weight_scale.to(torch.float32).repeat_interleave(32, dim=1)
    return (bf16_weight.to(torch.float32) * scale).to(torch.bfloat16)


def _simulate_bf16_to_fp4_roundtrip(val: torch.Tensor) -> torch.Tensor:
    """Cast BF16 values to the nearest FP4 E2M1 representable value and back."""
    float_type = val.dtype
    half_mantissa_bits = _BF16_MANTISSA_BITS
    half_exp_bits = _BF16_EXP_BITS
    half_exp_bias = _BF16_EXP_BIAS

    val_view = val.view(torch.int16)

    exp = val_view >> half_mantissa_bits
    exp = exp & ((1 << half_exp_bits) - 1)
    exp = exp.view(torch.uint16).to(torch.int32)

    sign = (val_view >> (half_mantissa_bits + half_exp_bits)) & 1
    mantissa_last = (val_view >> (half_mantissa_bits - 1)) & 1

    exp_unbias = exp - half_exp_bias
    new_exp = exp_unbias + _FLOAT4_EXP_BIAS

    exp_shift = (new_exp <= 0) * (1 - new_exp)
    tail_bits = half_mantissa_bits - _FLOAT4_MANTISSA_BITS + exp_shift
    tail_bits[tail_bits >= 16] = 16

    mantissa_plus_one = val_view & ((1 << (half_mantissa_bits + 1)) - 1)
    half = 1 << (tail_bits - 1)
    tail = mantissa_plus_one & ((1 << tail_bits) - 1)

    round_close = tail < half
    round_away = tail > half
    tie = tail == half

    new_mantissa_close = (new_exp > 0) * mantissa_last
    new_exp_close = exp

    new_mantissa_away = torch.logical_and(new_exp > 0, mantissa_last == 0)
    new_exp_away = exp + torch.logical_or(new_exp <= 0, mantissa_last == 1)

    new_exp_tie = (exp > (half_exp_bias - 2)) * (exp + (mantissa_last == 1))

    new_exp = (
        round_away * new_exp_away
        + round_close * new_exp_close
        + tie * new_exp_tie
    )
    new_mantissa = (
        round_away * new_mantissa_away + round_close * new_mantissa_close
    )

    new_mantissa = new_mantissa + (new_exp > (2 + half_exp_bias)) * (
        new_mantissa == 0
    )

    new_exp = (new_exp >= (half_exp_bias - 2)) * torch.clamp(
        new_exp, half_exp_bias - 2, half_exp_bias + 2
    )

    sign = sign.to(torch.int32)
    new_mantissa = new_mantissa.to(torch.int32)

    qdq_val = (
        (sign << 15)
        + (new_exp << half_mantissa_bits)
        + (new_mantissa << (half_mantissa_bits - 1))
    )
    qdq_val = qdq_val.to(torch.uint16)
    return qdq_val.view(float_type)


def _mxfp4_even_scale(abs_max: torch.Tensor) -> torch.Tensor:
    """Computes MXFP4 E8M0 scales with OCP even-mode scale selection."""
    assert abs_max.dtype == torch.float32
    scale_bits = torch.clamp(
        ((abs_max.view(torch.int32) + (1 << 21)) >> 23) - 2,
        min=0,
        max=254,
    ).to(torch.uint8)
    return scale_bits.view(torch.float8_e8m0fnu).to(torch.float32)


def simulate_fp4_blockwise_quantize(
    x: torch.Tensor,
    *,
    block_size: int,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    """Simulate blockwise FP4 quantization on a BF16 tensor."""
    assert x.dtype == torch.bfloat16
    orig_shape = x.shape
    *batch, last = orig_shape
    assert last % block_size == 0

    x_blocks = x.reshape(*batch, last // block_size, block_size)

    abs_max = x_blocks.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale_f32 = abs_max / _FP4_MAX

    if scale_dtype == torch.float8_e8m0fnu:
        scale_restored = _mxfp4_even_scale(abs_max)
    else:
        scale_restored = scale_f32.to(scale_dtype).to(torch.float32)

    x_scaled = (x_blocks.float() / scale_restored).to(torch.bfloat16)
    x_fp4_rt = _simulate_bf16_to_fp4_roundtrip(x_scaled)
    x_deq = (x_fp4_rt.float() * scale_restored).to(torch.bfloat16)

    return x_deq.reshape(orig_shape)


def _torch_swigluoai(
    gate: torch.Tensor,
    up: torch.Tensor,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    gate_clamped = torch.clamp(gate.float(), max=limit)
    up_clamped = torch.clamp(up.float(), min=-limit, max=limit)
    activated = (
        gate_clamped * torch.sigmoid(alpha * gate_clamped) * (up_clamped + 1.0)
    )
    return activated.to(gate.dtype)


def torch_moe(
    input_token: torch.Tensor,
    moe_weights: dict[str, torch.Tensor],
    topk_indices: torch.Tensor,
    topk_scores: torch.Tensor,
    *,
    block_size: int,
    scale_dtype: torch.dtype,
    use_swigluoai: bool = False,
    swiglu_alpha: float = 0.0,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Single-token MoE reference with FP4 quantization simulation."""
    assert input_token.shape[0] == 1

    input_token = simulate_fp4_blockwise_quantize(
        input_token, block_size=block_size, scale_dtype=scale_dtype
    )

    top_k = topk_indices.shape[1]
    result = torch.zeros_like(input_token)

    for i in range(top_k):
        scores = topk_scores[0, i]
        expert_idx = topk_indices[0, i].item()
        gate_weight = moe_weights[f"experts.{expert_idx}.gate_proj.weight"]
        up_weight = moe_weights[f"experts.{expert_idx}.up_proj.weight"]
        down_weight = moe_weights[f"experts.{expert_idx}.down_proj.weight"]

        expert_gate = input_token @ gate_weight.T
        expert_up = input_token @ up_weight.T
        activated = (
            _torch_swigluoai(
                expert_gate,
                expert_up,
                swiglu_alpha,
                swiglu_limit,
            )
            if use_swigluoai
            else torch.nn.functional.silu(expert_gate) * expert_up
        )
        down_input = simulate_fp4_blockwise_quantize(
            activated,
            block_size=block_size,
            scale_dtype=scale_dtype,
        )
        expert_output = down_input @ down_weight.T

        result += expert_output * scores

    shared_gate_weight = moe_weights["shared_experts.gate_proj.weight"]
    shared_up_weight = moe_weights["shared_experts.up_proj.weight"]
    shared_down_weight = moe_weights["shared_experts.down_proj.weight"]
    shared_expert_gate = input_token @ shared_gate_weight.T
    shared_expert_up = input_token @ shared_up_weight.T
    shared_activated = (
        _torch_swigluoai(
            shared_expert_gate,
            shared_expert_up,
            swiglu_alpha,
            swiglu_limit,
        )
        if use_swigluoai
        else torch.nn.functional.silu(shared_expert_gate) * shared_expert_up
    )
    shared_down_input = simulate_fp4_blockwise_quantize(
        shared_activated,
        block_size=block_size,
        scale_dtype=scale_dtype,
    )
    shared_expert_output = shared_down_input @ shared_down_weight.T
    result += shared_expert_output

    return result


def _assert_staging_output_follows_the_send(
    ir: str, ep_config: EPConfig, n_devices: int, fused: bool
) -> None:
    """The FFN's output tensor is in the graph iff it was not sent instead.

    What the fusion buys is a tensor that is never allocated, so the graph is
    the only place to see it: the numerical checks below pass either way.
    """
    rows = ep_config.get_max_recv_tokens()
    if ep_config.fused_shared_expert:
        rows += ep_config.max_tokens_per_rank
    staging = f"[{rows}, {HIDDEN_DIM}], bf16"
    send = 'symbol = "mega_ffn.ep_combine_send"'

    if fused:
        assert staging not in ir, f"the FFN output {staging} survived the send"
        assert ir.count(send) == n_devices
        assert 'symbol = "ep.combine_async"' not in ir
        assert ir.count('symbol = "ep.combine_wait"') == n_devices
    else:
        assert staging in ir, f"the FFN output {staging} was never emitted"
        assert send not in ir


@pytest.mark.skipif(
    accelerator_api() == "hip", reason="FP4 kernel only supports Nvidia GPUs"
)
@pytest.mark.skipif(
    not is_b100_b200(),
    reason="FP4 kernel requires B100 or B200",
)
@pytest.mark.parametrize("n_devices", [2])
@pytest.mark.parametrize(
    "fuse_ffn_combine_send",
    [False, True],
    ids=["staged-combine-async", "ffn-fused-send"],
)
def test_ep_moe_nvfp4(
    n_devices: int,
    fuse_ffn_combine_send: bool,
    moe_weights_nvfp4: dict[str, torch.Tensor],
) -> None:
    assert n_devices <= accelerator_count(), (
        "Devices are not enough to run EP test"
    )

    # Configuration parameters
    top_k = 8
    max_tokens_per_rank = 128
    dtype = DType.uint8

    # Copy weights to CPU for session.load (moe_weights_fp4 lives on GPU).
    moe_weights_fp4 = moe_weights_nvfp4
    moe_weights_fp4_cpu = {k: v.cpu() for k, v in moe_weights_fp4.items()}

    wrapped_moe_weights_fp4: dict[str, WeightData | torch.Tensor] = {}
    for key, value in moe_weights_fp4_cpu.items():
        if value.dtype == torch.float8_e4m3fn:
            wrapped_moe_weights_fp4[key] = WeightData(
                Buffer.from_dlpack(value.view(torch.uint8)).view(
                    DType.float8_e4m3fn
                ),
                key,
                DType.float8_e4m3fn,
                Shape(value.shape),
            )
        else:
            wrapped_moe_weights_fp4[key] = value

    # Initialize devices
    devices = [Accelerator(id) for id in range(n_devices)]
    devices_ref = [DeviceRef(d.label, d.id) for d in devices]
    session = InferenceSession(devices=devices)

    # Create fp4 config (NVFP4)
    fp4_input_config = InputScaleSpec(
        granularity=ScaleGranularity.BLOCK,
        origin=ScaleOrigin.STATIC,
        dtype=DType.float32,
        block_size=(1, 16),
    )
    fp4_weight_config = WeightScaleSpec(
        granularity=ScaleGranularity.BLOCK,
        dtype=DType.float8_e4m3fn,
        block_size=(1, 16),
    )
    fp4_config = QuantConfig(
        input_scale=fp4_input_config,
        weight_scale=fp4_weight_config,
        mlp_quantized_layers=set(),
        attn_quantized_layers=set(),
        embedding_output_dtype=None,
        format=QuantFormat.NVFP4,
        can_use_fused_swiglu=fuse_ffn_combine_send,
    )

    # The send replaces the very tensor a fused shared expert writes its rows
    # into, so the two are mutually exclusive. Pairing them this way keeps the
    # off arm covering the fused-shared-expert path exactly as before.
    ep_config = EPConfig(
        dispatch_dtype=dtype,
        combine_dtype=DType.bfloat16,
        hidden_size=HIDDEN_DIM,
        top_k=top_k,
        n_experts=NUM_EXPERTS,
        max_tokens_per_rank=max_tokens_per_rank,
        n_gpus_per_node=n_devices,
        n_nodes=int(os.environ.get("SHMEM_TOTAL_NODES", "1")),
        dispatch_quant_config=fp4_config,
        fused_shared_expert=not fuse_ffn_combine_send,
        fuse_ffn_combine_send=fuse_ffn_combine_send,
    )

    # Initialize EP communication
    ep_comm_init = EPCommInitializer(ep_config)
    ep_batch_manager = EPBatchManager(ep_config)

    # Create MoE module with EP support
    moe = MoEQuantized(
        devices=[DeviceRef.CPU()] + devices_ref,
        hidden_dim=HIDDEN_DIM,
        num_experts=NUM_EXPERTS,
        num_experts_per_token=top_k,
        moe_dim=MOE_DIM,
        has_shared_experts=True,
        shared_experts_dim=MOE_DIM,
        ep_size=n_devices,
        dtype=dtype,
        ep_batch_manager=ep_batch_manager,
        quant_config=fp4_config,
    )
    moe.sharding_strategy = ShardingStrategy.expert_parallel(n_devices)
    moe_shards = moe.shard(devices_ref)

    # Load weights
    moe.load_state_dict(wrapped_moe_weights_fp4)

    per_device_input_types: list[TensorType] = [
        TensorType(
            DType.bfloat16,
            (f"input_len_{i}", HIDDEN_DIM),
            DeviceRef.GPU(i),
        )
        for i in range(n_devices)
    ]
    torch.manual_seed(42)
    input_lengths = torch.randint(1, max_tokens_per_rank, (n_devices,))
    per_device_inputs_torch = [
        torch.randn(
            input_lengths[i],
            HIDDEN_DIM,
            dtype=torch.bfloat16,
            device="cpu",
        )
        for i in range(n_devices)
    ]

    with Graph(
        "EPMoE_FP4",
        input_types=[
            *per_device_input_types,
            *ep_batch_manager.input_types(),
        ],
    ) as graph:
        inputs_tensors = [x.tensor for x in graph.inputs[:n_devices]]
        ep_batch_manager.fetch_buffers(graph.inputs[n_devices:])
        outputs = forward_moe_sharded_layers(moe_shards, inputs_tensors)
        graph.output(outputs)

    _assert_staging_output_follows_the_send(
        str(graph), ep_config, n_devices, fuse_ffn_combine_send
    )

    compiled = session.load(graph, weights_registry=moe.state_dict())

    # Build and run MoEGate to obtain topk indices/scores for reference.
    moe_gate = MoEGate(
        devices=devices_ref,
        hidden_dim=HIDDEN_DIM,
        num_experts=NUM_EXPERTS,
        num_experts_per_token=top_k,
        dtype=DType.bfloat16,
    )
    moe_gate.sharding_strategy = ShardingStrategy.replicate(n_devices)
    moe_gate_shards = moe_gate.shard(devices_ref)

    gate_weight_dict = {
        "gate_score.weight": moe_weights_fp4_cpu["gate.gate_score.weight"]
    }
    moe_gate.load_state_dict(gate_weight_dict)

    with Graph(
        "MoEGate",
        input_types=per_device_input_types,
    ) as gate_graph:
        gate_inputs = [x.tensor for x in gate_graph.inputs[:n_devices]]
        gate_outputs: list[TensorValue] = []
        for moe_gate_shard, inp in zip(
            moe_gate_shards, gate_inputs, strict=False
        ):
            gate_outputs.extend(moe_gate_shard(inp))
        gate_graph.output(*gate_outputs)

    gate_compiled = session.load(
        gate_graph, weights_registry=moe_gate.state_dict()
    )

    # Initialize EP communication infrastructure
    ep_comm_init.ep_init(session)

    per_device_inputs = [
        Buffer.from_dlpack(input).to(devices[i])
        for i, input in enumerate(per_device_inputs_torch)
    ]
    result = compiled.execute(*per_device_inputs, *ep_comm_init.model_inputs())
    torch_result = [torch.from_dlpack(x).to("cpu") for x in result]

    all_outputs = torch.cat(torch_result, dim=0)
    assert not torch.any(torch.isnan(all_outputs)), (
        "MoE output should not contain NaN"
    )

    gate_result = gate_compiled.execute(*per_device_inputs)
    topk_idxs_weights = [torch.from_dlpack(x).to("cpu") for x in gate_result]

    # Dequantize FP4 -> BF16 on GPU for torch reference.
    # Pop GPU tensors as we go to stay within the PyTorch memory budget.
    gpu = moe_weights_fp4["gate.gate_score.weight"].device
    moe_weights_gpu: dict[str, torch.Tensor] = {}
    moe_weights_gpu["gate.gate_score.weight"] = moe_weights_fp4.pop(
        "gate.gate_score.weight"
    )
    weight_keys = [
        k
        for k in moe_weights_fp4
        if k.endswith(".weight") and moe_weights_fp4[k].dtype == torch.uint8
    ]
    for key in weight_keys:
        weight = moe_weights_fp4.pop(key)
        scale = moe_weights_fp4.pop(f"{key}_scale")
        scale_2 = moe_weights_fp4.pop(f"{key}_scale_2")
        moe_weights_fp4.pop(f"{key.replace('.weight', '.input_scale')}", None)
        moe_weights_gpu[key] = _dequantize_nvfp4_to_bf16(weight, scale, scale_2)
        del weight, scale, scale_2
    all_outputs = all_outputs.to(gpu)
    all_inputs = torch.cat(per_device_inputs_torch, dim=0).to(gpu)
    all_topk_idxs = torch.cat(topk_idxs_weights[::2], dim=0).to(gpu)
    all_topk_weights = torch.cat(topk_idxs_weights[1::2], dim=0).to(gpu)

    for tok_idx in range(all_inputs.shape[0]):
        torch_output = torch_moe(
            all_inputs[tok_idx : tok_idx + 1],
            moe_weights_gpu,
            all_topk_idxs[tok_idx : tok_idx + 1],
            all_topk_weights[tok_idx : tok_idx + 1],
            block_size=16,
            scale_dtype=torch.float8_e4m3fn,
        )
        cos_sim = torch.nn.functional.cosine_similarity(
            all_outputs[tok_idx : tok_idx + 1].float(),
            torch_output.float(),
            dim=-1,
        )
        assert cos_sim.min() > 0.995, (
            f"token {tok_idx}: cosine similarity {cos_sim.min().item():.6f} < 0.995"
        )


@pytest.mark.skipif(
    accelerator_api() != "hip", reason="FP4 kernel only supports AMD GPUs"
)
@pytest.mark.parametrize("n_devices", [2])
@pytest.mark.parametrize(
    "fused_shared_expert",
    [False, True],
    ids=["split-dispatch-wait", "distributed-fused-dispatch"],
)
def test_ep_moe_mxfp4(
    n_devices: int,
    fused_shared_expert: bool,
    moe_weights_mxfp4: dict[str, torch.Tensor],
) -> None:
    # Exercises the MXFP4 EP A-scale preshuffle fold end-to-end against the
    # PyTorch reference. The false case covers split dispatch-wait with standard
    # SiLU; the true case covers multi-device fused dispatch with SwiGLU-OAI.
    # Both cases use the preshuffled-B grouped matmul.
    assert n_devices <= accelerator_count(), (
        "Devices are not enough to run EP test"
    )

    # Configuration parameters
    top_k = 8
    max_tokens_per_rank = 128
    dtype = DType.uint8
    use_swigluoai = fused_shared_expert
    swiglu_alpha = 1.702
    swiglu_limit = 7.0

    # Copy weights to CPU for session.load (moe_weights_mxfp4 lives on GPU).
    moe_weights_fp4 = moe_weights_mxfp4
    moe_weights_fp4_cpu = {k: v.cpu() for k, v in moe_weights_fp4.items()}

    wrapped_moe_weights_fp4: dict[str, WeightData | torch.Tensor] = {}
    for key, value in moe_weights_fp4_cpu.items():
        if value.dtype == torch.float8_e4m3fn:
            wrapped_moe_weights_fp4[key] = WeightData(
                Buffer.from_dlpack(value.view(torch.uint8)).view(
                    DType.float8_e4m3fn
                ),
                key,
                DType.float8_e4m3fn,
                Shape(value.shape),
            )
        else:
            wrapped_moe_weights_fp4[key] = value

    # Initialize devices
    devices = [Accelerator(id) for id in range(n_devices)]
    devices_ref = [DeviceRef(d.label, d.id) for d in devices]
    session = InferenceSession(devices=devices)

    # Create fp4 config (MXFP4)
    fp4_input_config = InputScaleSpec(
        granularity=ScaleGranularity.BLOCK,
        origin=ScaleOrigin.DYNAMIC,
        dtype=DType.float32,
        block_size=(1, 32),
    )
    fp4_weight_config = WeightScaleSpec(
        granularity=ScaleGranularity.BLOCK,
        dtype=DType.float8_e8m0fnu,
        block_size=(1, 32),
    )
    fp4_config = QuantConfig(
        input_scale=fp4_input_config,
        weight_scale=fp4_weight_config,
        mlp_quantized_layers=set(),
        attn_quantized_layers=set(),
        embedding_output_dtype=None,
        format=QuantFormat.MXFP4,
    )

    # Create EP configuration
    ep_config = EPConfig(
        dispatch_dtype=dtype,
        combine_dtype=DType.bfloat16,
        hidden_size=HIDDEN_DIM,
        top_k=top_k,
        n_experts=NUM_EXPERTS,
        max_tokens_per_rank=max_tokens_per_rank,
        n_gpus_per_node=n_devices,
        n_nodes=int(os.environ.get("SHMEM_TOTAL_NODES", "1")),
        dispatch_quant_config=fp4_config,
        # Cover both the split dispatch-wait path and the multi-device fused
        # dispatch path.
        fused_shared_expert=fused_shared_expert,
    )

    # Initialize EP communication
    ep_comm_init = EPCommInitializer(ep_config)
    ep_batch_manager = EPBatchManager(ep_config)

    # Create MoE module with EP support
    moe = MoEQuantized(
        devices=[DeviceRef.CPU()] + devices_ref,
        hidden_dim=HIDDEN_DIM,
        num_experts=NUM_EXPERTS,
        num_experts_per_token=top_k,
        moe_dim=MOE_DIM,
        has_shared_experts=True,
        shared_experts_dim=MOE_DIM,
        ep_size=n_devices,
        dtype=dtype,
        ep_batch_manager=ep_batch_manager,
        quant_config=fp4_config,
        activation=GatedActivation(
            "swigluoai", alpha=swiglu_alpha, limit=swiglu_limit
        )
        if use_swigluoai
        else None,
    )
    moe.sharding_strategy = ShardingStrategy.expert_parallel(n_devices)
    moe_shards = moe.shard(devices_ref)

    # Load weights
    moe.load_state_dict(wrapped_moe_weights_fp4)

    per_device_input_types: list[TensorType] = [
        TensorType(
            DType.bfloat16,
            (f"input_len_{i}", HIDDEN_DIM),
            DeviceRef.GPU(i),
        )
        for i in range(n_devices)
    ]
    torch.manual_seed(42)
    input_lengths = torch.randint(1, max_tokens_per_rank, (n_devices,))
    per_device_inputs_torch = [
        torch.randn(
            input_lengths[i],
            HIDDEN_DIM,
            dtype=torch.bfloat16,
            device="cpu",
        )
        for i in range(n_devices)
    ]

    with Graph(
        "EPMoE_FP4",
        input_types=[
            *per_device_input_types,
            *ep_batch_manager.input_types(),
        ],
    ) as graph:
        inputs_tensors = [x.tensor for x in graph.inputs[:n_devices]]
        ep_batch_manager.fetch_buffers(graph.inputs[n_devices:])
        outputs = forward_moe_sharded_layers(moe_shards, inputs_tensors)
        graph.output(outputs)

    compiled = session.load(graph, weights_registry=moe.state_dict())

    # Build and run MoEGate to obtain topk indices/scores for reference.
    moe_gate = MoEGate(
        devices=devices_ref,
        hidden_dim=HIDDEN_DIM,
        num_experts=NUM_EXPERTS,
        num_experts_per_token=top_k,
        dtype=DType.bfloat16,
    )
    moe_gate.sharding_strategy = ShardingStrategy.replicate(n_devices)
    moe_gate_shards = moe_gate.shard(devices_ref)

    gate_weight_dict = {
        "gate_score.weight": moe_weights_fp4_cpu["gate.gate_score.weight"]
    }
    moe_gate.load_state_dict(gate_weight_dict)

    with Graph(
        "MoEGate",
        input_types=per_device_input_types,
    ) as gate_graph:
        gate_inputs = [x.tensor for x in gate_graph.inputs[:n_devices]]
        gate_outputs: list[TensorValue] = []
        for moe_gate_shard, inp in zip(
            moe_gate_shards, gate_inputs, strict=False
        ):
            gate_outputs.extend(moe_gate_shard(inp))
        gate_graph.output(*gate_outputs)

    gate_compiled = session.load(
        gate_graph, weights_registry=moe_gate.state_dict()
    )

    # Initialize EP communication infrastructure
    ep_comm_init.ep_init(session)

    per_device_inputs = [
        Buffer.from_dlpack(input).to(devices[i])
        for i, input in enumerate(per_device_inputs_torch)
    ]
    result = compiled.execute(*per_device_inputs, *ep_comm_init.model_inputs())
    torch_result = [torch.from_dlpack(x).to("cpu") for x in result]

    all_outputs = torch.cat(torch_result, dim=0)
    assert not torch.any(torch.isnan(all_outputs)), (
        "MoE output should not contain NaN"
    )

    gate_result = gate_compiled.execute(*per_device_inputs)
    topk_idxs_weights = [torch.from_dlpack(x).to("cpu") for x in gate_result]

    # Dequantize FP4 -> BF16 on GPU for torch reference.
    # Pop GPU tensors as we go to stay within the PyTorch memory budget.
    gpu = moe_weights_fp4["gate.gate_score.weight"].device
    moe_weights_gpu: dict[str, torch.Tensor] = {}
    moe_weights_gpu["gate.gate_score.weight"] = moe_weights_fp4.pop(
        "gate.gate_score.weight"
    )
    weight_keys = [
        k
        for k in moe_weights_fp4
        if k.endswith(".weight") and moe_weights_fp4[k].dtype == torch.uint8
    ]
    for key in weight_keys:
        weight = moe_weights_fp4.pop(key)
        scale = moe_weights_fp4.pop(f"{key}_scale")
        moe_weights_gpu[key] = _dequantize_mxfp4_to_bf16(weight, scale)
        del weight, scale
    all_outputs = all_outputs.to(gpu)
    all_inputs = torch.cat(per_device_inputs_torch, dim=0).to(gpu)
    all_topk_idxs = torch.cat(topk_idxs_weights[::2], dim=0).to(gpu)
    all_topk_weights = torch.cat(topk_idxs_weights[1::2], dim=0).to(gpu)

    for tok_idx in range(all_inputs.shape[0]):
        torch_output = torch_moe(
            all_inputs[tok_idx : tok_idx + 1],
            moe_weights_gpu,
            all_topk_idxs[tok_idx : tok_idx + 1],
            all_topk_weights[tok_idx : tok_idx + 1],
            block_size=32,
            scale_dtype=torch.float8_e8m0fnu,
            use_swigluoai=use_swigluoai,
            swiglu_alpha=swiglu_alpha,
            swiglu_limit=swiglu_limit,
        )
        cos_sim = torch.nn.functional.cosine_similarity(
            all_outputs[tok_idx : tok_idx + 1].float(),
            torch_output.float(),
            dim=-1,
        )
        assert cos_sim.min() > 0.99, (
            f"token {tok_idx}: cosine similarity {cos_sim.min().item():.6f} < 0.99"
        )


@pytest.mark.skipif(
    accelerator_api() != "hip", reason="FP4 kernel only supports AMD GPUs"
)
@pytest.mark.parametrize("tokens_per_device", [64, 1200])
def test_ep_moe_mxfp4_mx_combine(
    tokens_per_device: int,
    moe_weights_mxfp4: dict[str, torch.Tensor],
) -> None:
    """An MXFP8 combine stays close to the exact one and kicks in by size.

    The same split dispatch-wait EP layer runs with the combine exact and with
    ``combine_mx_min_tokens``. Below the threshold the two must be bit
    identical; above it the MXFP8 messages must change the output, but only by
    their rounding.
    """
    n_devices = 2
    if accelerator_count() < n_devices:
        pytest.skip(f"needs {n_devices} GPUs")
    top_k = 8
    max_tokens_per_rank = 1280
    dtype = DType.uint8

    wrapped: dict[str, WeightData | torch.Tensor] = {}
    for key, value in moe_weights_mxfp4.items():
        value = value.cpu()
        if value.dtype == torch.float8_e4m3fn:
            wrapped[key] = WeightData(
                Buffer.from_dlpack(value.view(torch.uint8)).view(
                    DType.float8_e4m3fn
                ),
                key,
                DType.float8_e4m3fn,
                Shape(value.shape),
            )
        else:
            wrapped[key] = value

    devices = [Accelerator(id) for id in range(n_devices)]
    devices_ref = [DeviceRef(d.label, d.id) for d in devices]
    session = InferenceSession(devices=devices)
    fp4_config = QuantConfig(
        input_scale=InputScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            origin=ScaleOrigin.DYNAMIC,
            dtype=DType.float32,
            block_size=(1, 32),
        ),
        weight_scale=WeightScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            dtype=DType.float8_e8m0fnu,
            block_size=(1, 32),
        ),
        mlp_quantized_layers=set(),
        attn_quantized_layers=set(),
        embedding_output_dtype=None,
        format=QuantFormat.MXFP4,
    )

    def make_config(combine_mx_min_tokens: int) -> EPConfig:
        return EPConfig(
            dispatch_dtype=dtype,
            combine_dtype=DType.bfloat16,
            hidden_size=HIDDEN_DIM,
            top_k=top_k,
            n_experts=NUM_EXPERTS,
            max_tokens_per_rank=max_tokens_per_rank,
            n_gpus_per_node=n_devices,
            n_nodes=1,
            dispatch_quant_config=fp4_config,
            combine_mx_min_tokens=combine_mx_min_tokens,
        )

    ep_comm_init = EPCommInitializer(make_config(0))

    torch.manual_seed(42)
    inputs_torch = [
        torch.randn(tokens_per_device, HIDDEN_DIM, dtype=torch.bfloat16)
        for _ in range(n_devices)
    ]
    input_types = [
        TensorType(DType.bfloat16, ("n_tokens", HIDDEN_DIM), DeviceRef.GPU(i))
        for i in range(n_devices)
    ]

    def load(combine_mx_min_tokens: int) -> Model:
        ep_batch_manager = EPBatchManager(make_config(combine_mx_min_tokens))
        moe = MoEQuantized(
            devices=[DeviceRef.CPU()] + devices_ref,
            hidden_dim=HIDDEN_DIM,
            num_experts=NUM_EXPERTS,
            num_experts_per_token=top_k,
            moe_dim=MOE_DIM,
            has_shared_experts=True,
            shared_experts_dim=MOE_DIM,
            ep_size=n_devices,
            dtype=dtype,
            ep_batch_manager=ep_batch_manager,
            quant_config=fp4_config,
        )
        moe.sharding_strategy = ShardingStrategy.expert_parallel(n_devices)
        moe_shards = moe.shard(devices_ref)
        moe.load_state_dict(wrapped)
        with Graph(
            "EPMoE_FP4_mx_combine",
            input_types=[*input_types, *ep_batch_manager.input_types()],
        ) as graph:
            xs = [x.tensor for x in graph.inputs[:n_devices]]
            ep_batch_manager.fetch_buffers(graph.inputs[n_devices:])
            graph.output(*forward_moe_sharded_layers(moe_shards, xs))
        return session.load(graph, weights_registry=moe.state_dict())

    exact_model = load(0)
    mx_model = load(EP_COMBINE_MX_MIN_TOKENS)
    ep_comm_init.ep_init(session)

    def run(model: Model) -> torch.Tensor:
        result = model.execute(
            *[
                Buffer.from_dlpack(x).to(d)
                for x, d in zip(inputs_torch, devices, strict=True)
            ],
            *ep_comm_init.model_inputs(),
        )
        return torch.cat([torch.from_dlpack(x).to("cpu") for x in result])

    exact = run(exact_model)
    mx = run(mx_model)
    assert torch.isfinite(mx.float()).all()
    if tokens_per_device * n_devices < EP_COMBINE_MX_MIN_TOKENS:
        assert torch.equal(exact, mx), (
            "a small step must keep the exact combine"
        )
        return
    assert not torch.equal(exact, mx), (
        "a large step must take the MXFP8 combine"
    )
    cos = torch.nn.functional.cosine_similarity(
        exact.float(), mx.float(), dim=-1
    )
    assert cos.min() > 0.999, f"MXFP8 combine cosine {cos.min().item():.6f}"
