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
"""Tests how the Mistral3 ModuleV3 text encoder splits over several devices.

The devices are virtual B200s, so the mesh holds distinct GPUs and the trace
has the real collective ops, with no GPU on the host. The cases check where
each weight is placed and which exchanges the traced graph holds. They trace
the graph and do not compile it.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from max import functional as F
from max.driver import (
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType
from max.pipelines.architectures.mistral3_modulev3.text_encoder.mistral3 import (
    Mistral3TextEncoderTransformer,
)
from max.pipelines.architectures.mistral3_modulev3.text_encoder.model_config import (
    Mistral3TextEncoderConfig,
)
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import Replicated, Sharded

_HIDDEN_SIZE = 32
_NUM_LAYERS = 2
_MAX_DEVICES = 2

_SPLIT_BY_OUTPUT = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
)
_SPLIT_BY_INPUT = ("self_attn.o_proj", "mlp.down_proj")
_NORMS = ("input_layernorm", "post_attention_layernorm")


@pytest.fixture(autouse=True)
def _virtual_gpus() -> Iterator[None]:
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(_MAX_DEVICES)
    yield
    set_virtual_device_count(0)


def _encoder(
    num_devices: int, num_key_value_heads: int = 2
) -> Mistral3TextEncoderTransformer:
    config = Mistral3TextEncoderConfig(
        hidden_size=_HIDDEN_SIZE,
        num_attention_heads=4,
        num_key_value_heads=num_key_value_heads,
        num_hidden_layers=_NUM_LAYERS,
        head_dim=8,
        vocab_size=64,
        intermediate_size=64,
        max_seq_len=16,
        devices=[DeviceRef.GPU(rank) for rank in range(num_devices)],
        hidden_state_layers=[1, 2],
    )
    with F.lazy(), default_dtype(DType.bfloat16):
        return Mistral3TextEncoderTransformer(config)


def _shard_shapes(weight: Tensor) -> list[list[int]]:
    return [[int(dim) for dim in shard.shape] for shard in weight.local_shards]


def _trace(num_devices: int) -> tuple[Graph, str]:
    """Returns the traced graph of the encoder and its MLIR."""
    encoder = _encoder(num_devices)
    staged = encoder.trace(*encoder.input_types())
    return staged.graph, str(staged)


def test_two_devices_split_the_projection_weights() -> None:
    weights = dict(_encoder(num_devices=2).parameters)
    for layer in range(_NUM_LAYERS):
        for name in _SPLIT_BY_OUTPUT:
            weight = weights[f"layers.{layer}.{name}.weight"]
            assert weight.placements == (Sharded(0),), name
        for name in _SPLIT_BY_INPUT:
            weight = weights[f"layers.{layer}.{name}.weight"]
            assert weight.placements == (Sharded(1),), name
        for name in _NORMS:
            weight = weights[f"layers.{layer}.{name}.weight"]
            assert weight.placements == (Replicated(),), name


def test_each_device_holds_whole_heads() -> None:
    weights = dict(_encoder(num_devices=2).parameters)
    # 4 attention heads and 2 key/value heads, 8 wide, over 2 devices.
    q_proj = weights["layers.0.self_attn.q_proj.weight"]
    k_proj = weights["layers.0.self_attn.k_proj.weight"]
    assert _shard_shapes(q_proj) == [[16, _HIDDEN_SIZE]] * 2
    assert _shard_shapes(k_proj) == [[8, _HIDDEN_SIZE]] * 2


def test_embedding_table_is_on_one_device() -> None:
    weights = dict(_encoder(num_devices=2).parameters)
    assert weights["embed_tokens.weight"].num_shards == 1


def test_block_reduces_after_attention_and_after_mlp() -> None:
    _, mlir = _trace(num_devices=2)
    # The attention and the MLP each leave a partial sum, in every layer.
    assert mlir.count("mo.distributed.allreduce.sum") == 2 * _NUM_LAYERS


def test_embedding_output_is_broadcast_once() -> None:
    _, mlir = _trace(num_devices=2)
    assert mlir.count("mo.distributed.broadcast") == 1


def test_two_devices_keep_the_input_and_the_output_on_the_first() -> None:
    graph, _ = _trace(num_devices=2)
    tokens, *signal_buffers = [value.type for value in graph.inputs]
    assert isinstance(tokens, TensorType)
    assert tokens.device == DeviceRef.GPU(0)
    # The collective ops take one signal buffer for each device.
    assert [
        buffer.device
        for buffer in signal_buffers
        if isinstance(buffer, BufferType)
    ] == [DeviceRef.GPU(0), DeviceRef.GPU(1)]
    assert len(signal_buffers) == 2

    (output,) = graph.output_types
    assert isinstance(output, TensorType)
    assert output.device == DeviceRef.GPU(0)


def test_one_device_trace_has_no_exchange() -> None:
    graph, mlir = _trace(num_devices=1)
    assert len(graph.inputs) == 1
    assert "mo.distributed" not in mlir


def test_one_device_splits_nothing() -> None:
    encoder = _encoder(num_devices=1)
    assert not any(weight.is_distributed for _, weight in encoder.parameters)


def test_device_count_must_divide_the_head_counts() -> None:
    with pytest.raises(ValueError, match="key/value heads"):
        _encoder(num_devices=2, num_key_value_heads=1)
