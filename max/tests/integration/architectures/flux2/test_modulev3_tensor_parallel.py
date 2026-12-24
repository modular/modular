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
"""Tests how the FLUX.2 ModuleV3 transformer splits over several devices.

The devices are virtual B200s, so the mesh holds distinct GPUs and the trace
has the real collective ops, with no GPU on the host. The cases check where
each weight is placed, how the fused weights reach the devices, and which
exchanges the traced graph holds. They trace the graph and do not compile it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator

import pytest
from max import functional as F
from max.driver import (
    CPU,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.flux2_modulev3.model_config import Flux2Config
from max.pipelines.architectures.flux2_modulev3.transformer import (
    Flux2Transformer2DModel,
)
from max.tensor import default_dtype
from max.tensor.sharding import Replicated, Sharded

_HEADS = 4
_HEAD_DIM = 8
_INNER = _HEADS * _HEAD_DIM
_MLP = 3 * _INNER
_IN_CHANNELS = 8
_TEXT_DIM = 16
_IMAGE_TOKENS = 4
_TEXT_TOKENS = 3
_MAX_DEVICES = 2

_DUAL = "transformer_blocks.0"
_SINGLE = "single_transformer_blocks.0"

_SPLIT_BY_OUTPUT = (
    f"{_DUAL}.attn.to_q",
    f"{_DUAL}.attn.to_k",
    f"{_DUAL}.attn.to_v",
    f"{_DUAL}.attn.add_q_proj",
    f"{_DUAL}.attn.add_k_proj",
    f"{_DUAL}.attn.add_v_proj",
)
_SPLIT_BY_INPUT = (
    f"{_DUAL}.attn.to_out.0",
    f"{_DUAL}.attn.to_add_out",
    f"{_DUAL}.ff.linear_out",
    f"{_DUAL}.ff_context.linear_out",
)
# The fused projections stay whole on the host, in their checkpoint shapes.
_FUSED_ON_HOST = {
    f"{_DUAL}.ff.linear_in": [2 * _MLP, _INNER],
    f"{_DUAL}.ff_context.linear_in": [2 * _MLP, _INNER],
    f"{_SINGLE}.attn.to_qkv_mlp_proj": [3 * _INNER + 2 * _MLP, _INNER],
    f"{_SINGLE}.attn.to_out": [_INNER, _INNER + _MLP],
}
_REPLICATED = (
    f"{_DUAL}.attn.norm_q",
    f"{_DUAL}.attn.norm_k",
    f"{_DUAL}.attn.norm_added_q",
    f"{_DUAL}.attn.norm_added_k",
    f"{_SINGLE}.attn.norm_q",
    f"{_SINGLE}.attn.norm_k",
)
# The diffusers FLUX.2 transformer checkpoint names for one block of each
# kind. ``Flux2KleinPipeline_ModuleV3`` loads that state dict into the
# transformer without renaming, so the parameters must keep these names.
_CHECKPOINT_NAMES = {
    "context_embedder.weight",
    "double_stream_modulation_img.linear.weight",
    "double_stream_modulation_txt.linear.weight",
    "norm_out.linear.weight",
    "proj_out.weight",
    "single_stream_modulation.linear.weight",
    f"{_SINGLE}.attn.norm_k.weight",
    f"{_SINGLE}.attn.norm_q.weight",
    f"{_SINGLE}.attn.to_out.weight",
    f"{_SINGLE}.attn.to_qkv_mlp_proj.weight",
    "time_guidance_embed.guidance_embedder.linear_1.weight",
    "time_guidance_embed.guidance_embedder.linear_2.weight",
    "time_guidance_embed.timestep_embedder.linear_1.weight",
    "time_guidance_embed.timestep_embedder.linear_2.weight",
    f"{_DUAL}.attn.add_k_proj.weight",
    f"{_DUAL}.attn.add_q_proj.weight",
    f"{_DUAL}.attn.add_v_proj.weight",
    f"{_DUAL}.attn.norm_added_k.weight",
    f"{_DUAL}.attn.norm_added_q.weight",
    f"{_DUAL}.attn.norm_k.weight",
    f"{_DUAL}.attn.norm_q.weight",
    f"{_DUAL}.attn.to_add_out.weight",
    f"{_DUAL}.attn.to_k.weight",
    f"{_DUAL}.attn.to_out.0.weight",
    f"{_DUAL}.attn.to_q.weight",
    f"{_DUAL}.attn.to_v.weight",
    f"{_DUAL}.ff.linear_in.weight",
    f"{_DUAL}.ff.linear_out.weight",
    f"{_DUAL}.ff_context.linear_in.weight",
    f"{_DUAL}.ff_context.linear_out.weight",
    "x_embedder.weight",
}
_FIRST_DEVICE_ONLY = (
    "x_embedder",
    "context_embedder",
    "double_stream_modulation_img.linear",
    "double_stream_modulation_txt.linear",
    "single_stream_modulation.linear",
    "norm_out.linear",
    "proj_out",
)


@pytest.fixture(autouse=True)
def _virtual_gpus() -> Iterator[None]:
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(_MAX_DEVICES)
    yield
    set_virtual_device_count(0)


def _transformer(
    num_devices: int,
    heads: int = _HEADS,
    quant_config: QuantConfig | None = None,
) -> Flux2Transformer2DModel:
    config = Flux2Config(
        in_channels=_IN_CHANNELS,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=_HEAD_DIM,
        num_attention_heads=heads,
        joint_attention_dim=_TEXT_DIM,
        timestep_guidance_channels=8,
        axes_dims_rope=(2, 2, 2, 2),
        devices=[DeviceRef.GPU(rank) for rank in range(num_devices)],
        quant_config=quant_config,
    )
    with F.lazy(), default_dtype(DType.bfloat16):
        return Flux2Transformer2DModel(config)


def _input_types() -> tuple[TensorType, ...]:
    gpu = DeviceRef.GPU(0)
    return (
        TensorType(DType.bfloat16, [1, _IMAGE_TOKENS, _IN_CHANNELS], gpu),
        TensorType(DType.bfloat16, [1, _TEXT_TOKENS, _TEXT_DIM], gpu),
        TensorType(DType.float32, [1], gpu),
        TensorType(DType.int64, [1, _IMAGE_TOKENS, 4], gpu),
        TensorType(DType.int64, [1, _TEXT_TOKENS, 4], gpu),
        TensorType(DType.float32, [1], gpu),
    )


def _trace(num_devices: int) -> tuple[Graph, str]:
    """Returns the traced graph of the transformer and its MLIR."""
    staged = _transformer(num_devices).trace(*_input_types())
    return staged.graph, str(staged)


def _shard_and_stack_outputs(mlir: str) -> Counter[tuple[str, str]]:
    """Counts the ``(shape, device)`` of every ``shard_and_stack`` output."""
    outputs: Counter[tuple[str, str]] = Counter()
    for line in mlir.splitlines():
        if '"gather_scatter.shard_and_stack"' not in line:
            continue
        results = line.rsplit("->", 1)[1]
        outputs.update(
            re.findall(r"!mo\.tensor<\[([0-9, ]+)\], bf16, (gpu:\d)>", results)
        )
    return outputs


@pytest.mark.parametrize("num_devices", [1, 2])
def test_parameters_keep_the_checkpoint_names(num_devices: int) -> None:
    names = {name for name, _ in _transformer(num_devices).parameters}
    assert names == _CHECKPOINT_NAMES


def test_two_devices_split_the_block_weights() -> None:
    weights = dict(_transformer(num_devices=2).parameters)
    for name in _SPLIT_BY_OUTPUT:
        assert weights[f"{name}.weight"].placements == (Sharded(0),), name
    for name in _SPLIT_BY_INPUT:
        assert weights[f"{name}.weight"].placements == (Sharded(1),), name
    for name in _REPLICATED:
        assert weights[f"{name}.weight"].placements == (Replicated(),), name
    for name, shape in _FUSED_ON_HOST.items():
        weight = weights[f"{name}.weight"]
        assert weight.device == CPU(), name
        assert [int(dim) for dim in weight.shape] == shape, name


def test_each_device_gets_its_slice_of_every_fused_part() -> None:
    _, mlir = _trace(num_devices=2)
    # 4 heads, 8 wide, over 2 devices: each device gets 2 heads of Q, K and
    # V and half of each MLP part, never a whole fused weight.
    half_heads = f"1, {_INNER // 2}, {_INNER}"
    half_mlp = f"1, {_MLP // 2}, {_INNER}"
    per_device = {
        # The single-stream Q, K and V.
        half_heads: 3,
        # The gate and up of both feed-forwards and of the single-stream MLP.
        half_mlp: 6,
        # The single-stream output columns for its heads and its MLP slice.
        f"1, {_INNER}, {_INNER // 2}": 1,
        f"1, {_INNER}, {_MLP // 2}": 1,
    }
    assert _shard_and_stack_outputs(mlir) == Counter(
        {
            (shape, device): count
            for shape, count in per_device.items()
            for device in ("gpu:0", "gpu:1")
        }
    )


def test_head_and_tail_are_on_the_first_device() -> None:
    weights = dict(_transformer(num_devices=2).parameters)
    for name in _FIRST_DEVICE_ONLY:
        assert weights[f"{name}.weight"].num_shards == 1, name


def test_blocks_reduce_once_per_projection_group() -> None:
    _, mlir = _trace(num_devices=2)
    # The dual-stream block reduces its image attention, text attention
    # and both feed-forwards. The single-stream block sums its attention
    # and MLP parts with one reduce. No block gathers a sharded tensor.
    assert mlir.count("mo.distributed.allreduce.sum") == 4 + 1
    assert "allgather" not in mlir


def test_inputs_reach_the_blocks_in_six_broadcasts() -> None:
    _, mlir = _trace(num_devices=2)
    # The image and text streams, the three fused modulation outputs, and
    # the packed rotary table.
    assert mlir.count("mo.distributed.broadcast") == 6


def test_two_devices_keep_the_input_and_the_output_on_the_first() -> None:
    graph, _ = _trace(num_devices=2)
    inputs = [value.type for value in graph.inputs]
    tensors = [t for t in inputs if isinstance(t, TensorType)]
    buffers = [t for t in inputs if isinstance(t, BufferType)]
    assert len(tensors) == len(_input_types())
    assert all(t.device == DeviceRef.GPU(0) for t in tensors)
    # The collective ops take one signal buffer for each device.
    assert [b.device for b in buffers] == [DeviceRef.GPU(0), DeviceRef.GPU(1)]

    (output,) = graph.output_types
    assert isinstance(output, TensorType)
    assert output.device == DeviceRef.GPU(0)


def test_one_device_trace_has_no_exchange() -> None:
    graph, mlir = _trace(num_devices=1)
    assert len(graph.inputs) == len(_input_types())
    assert "mo.distributed" not in mlir


def test_one_device_splits_nothing() -> None:
    transformer = _transformer(num_devices=1)
    assert not any(
        weight.is_distributed for _, weight in transformer.parameters
    )


def test_device_count_must_divide_the_head_count() -> None:
    with pytest.raises(ValueError, match="attention heads"):
        _transformer(num_devices=2, heads=3)


def test_nvfp4_needs_one_device() -> None:
    nvfp4 = Flux2Config.initialize_from_config(
        {"num_layers": 1, "num_single_layers": 1}, "float4_e2m1fnx2", [CPU()]
    )
    with pytest.raises(ValueError, match="NVFP4"):
        _transformer(num_devices=2, quant_config=nvfp4.quant_config)
