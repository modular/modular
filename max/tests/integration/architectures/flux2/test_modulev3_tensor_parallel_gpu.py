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
"""Checks that the split FLUX.2 transformer computes what the whole one does.

The whole one runs on the first GPU and the split one on two, with the
collective kernels. The NVFP4 cases split one layer each, so that both meshes
quantize the same activations: in a whole transformer, the few-ulp
differences of the summed parts round some activations to another FP4 value
in the next layer, and the outputs drift apart. Each NVFP4 layer loads random
BFL bytes and converts them in the graph, as the pipeline does, so the split
one also checks that each device's slices are taken from the converted
weights.

The test compiles every graph before it touches a GPU, so that
``precompile_mefs`` records the compiles on a CPU host.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from max import functional as F
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.nn.common_layers.mesh_axis import TP
from max.pipelines.architectures.flux2_modulev3.layers.attention import (
    Flux2Attention,
    Flux2FeedForward,
    Flux2ParallelSelfAttention,
)
from max.pipelines.architectures.flux2_modulev3.model_config import (
    Flux2BlockQuant,
    Flux2Config,
    _make_nvfp4_config,
)
from max.pipelines.architectures.flux2_modulev3.transformer import (
    Flux2Transformer2DModel,
)
from max.pipelines.architectures.flux2_modulev3.weight_adapters import (
    convert_bfl_nvfp4,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh

_IN_CHANNELS = 16
_TEXT_DIM = 32
_IMAGE_TOKENS = 16
_TEXT_TOKENS = 8

# BFL stores NVFP4 block scales in 128-row tiles of 4 blocks, so the NVFP4
# layers need 64-wide heads.
_HEADS = 4
_NVFP4_HEAD_DIM = 64
_NVFP4_DIM = _HEADS * _NVFP4_HEAD_DIM
_NVFP4 = _make_nvfp4_config(1, 1)


def _bfloat16(array: npt.ArrayLike) -> Buffer:
    """``array`` rounded toward zero to bfloat16, on the GPU."""
    bits = (np.asarray(array, np.float32).view(np.uint32) >> 16).astype(
        np.uint16
    )
    return Buffer.from_numpy(bits).view(DType.bfloat16).to(Accelerator(0))


def _float32(buffer: Buffer) -> npt.NDArray[np.float32]:
    bits = buffer.to(CPU()).view(DType.uint16).to_numpy()
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _weight(
    rng: np.random.Generator, dtype: DType, shape: list[int]
) -> npt.NDArray[np.generic] | Buffer:
    """A random value for a weight of ``dtype``.

    Packed FP4 bytes are uniform, FP8 block scales lie in [0.5, 1), and the
    float32 per-tensor scales are 1. A bfloat16 weight is drawn in float32.
    """
    draw: dict[DType, Callable[[], npt.NDArray[np.generic] | Buffer]] = {
        DType.uint8: lambda: rng.integers(0, 256, shape, dtype=np.uint8),
        DType.float8_e4m3fn: lambda: Buffer.from_numpy(
            rng.integers(0x30, 0x38, shape, dtype=np.uint8)
        ).view(dtype, shape),
        DType.float32: lambda: np.ones(shape, np.float32),
        DType.bfloat16: lambda: (rng.standard_normal(shape) * 0.1).astype(
            np.float32
        ),
    }
    return draw[dtype]()


def _weights(
    module: Module[..., Any],
) -> dict[str, npt.NDArray[np.generic] | Buffer]:
    """Draws the same weights for every module with the same parameters."""
    rng = np.random.default_rng(0)
    return {
        name: _weight(rng, param.dtype, [int(d) for d in param.shape])
        for name, param in module.parameters
    }


def _compile(num_devices: int) -> Callable[..., Tensor]:
    """Compiles a two-block transformer over the first ``num_devices`` GPUs.

    Every call draws the same weights.
    """
    config = Flux2Config(
        in_channels=_IN_CHANNELS,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=_HEADS,
        joint_attention_dim=_TEXT_DIM,
        timestep_guidance_channels=16,
        axes_dims_rope=(4, 4, 4, 4),
        devices=[DeviceRef.GPU(rank) for rank in range(num_devices)],
    )
    with F.lazy(), default_dtype(DType.bfloat16):
        transformer = Flux2Transformer2DModel(config)
    gpu = DeviceRef.GPU(0)
    types = (
        TensorType(DType.bfloat16, [1, _IMAGE_TOKENS, _IN_CHANNELS], gpu),
        TensorType(DType.bfloat16, [1, _TEXT_TOKENS, _TEXT_DIM], gpu),
        TensorType(DType.float32, [1], gpu),
        TensorType(DType.int64, [1, _IMAGE_TOKENS, 4], gpu),
        TensorType(DType.int64, [1, _TEXT_TOKENS, 4], gpu),
        TensorType(DType.float32, [1], gpu),
    )
    return transformer.compile(
        *types, weights=_weights(transformer), auto_cast=True
    )


def _run(compiled: Callable[..., Tensor]) -> npt.NDArray[np.float32]:
    """Runs ``compiled`` on the same random inputs every call."""
    rng = np.random.default_rng(1)
    image_ids = np.zeros([1, _IMAGE_TOKENS, 4], np.int64)
    image_ids[..., 1] = np.arange(_IMAGE_TOKENS) // 4
    image_ids[..., 2] = np.arange(_IMAGE_TOKENS) % 4
    text_ids = np.zeros([1, _TEXT_TOKENS, 4], np.int64)
    text_ids[..., 3] = np.arange(_TEXT_TOKENS)
    device = Accelerator(0)
    output = compiled(
        _bfloat16(rng.standard_normal([1, _IMAGE_TOKENS, _IN_CHANNELS])),
        _bfloat16(rng.standard_normal([1, _TEXT_TOKENS, _TEXT_DIM])),
        Buffer.from_numpy(np.array([0.5], np.float32)).to(device),
        Buffer.from_numpy(image_ids).to(device),
        Buffer.from_numpy(text_ids).to(device),
        Buffer.from_numpy(np.array([4.0], np.float32)).to(device),
    )
    return _float32(output.driver_tensor)


# TODO(GEX-4629): Remove both marks once the fix lands. Epilogue fusion pulls a
# host view of a fused weight's slices into a broadcast, which then holds one
# device context more than it has devices and fails to compile, so there is no
# graph to record either.
@pytest.mark.compile_on_gpu("GEX-4629: the split graph fails to compile")
@pytest.mark.xfail(strict=True, raises=RuntimeError, reason="GEX-4629")
def test_two_devices_match_one() -> None:
    whole_graph = _compile(num_devices=1)
    split_graph = _compile(num_devices=2)

    whole = _run(whole_graph)
    split = _run(split_graph)

    # The parts sum in another order than the whole matmuls do, which
    # moves the bfloat16 results by a few ulps.
    scale = float(np.abs(whole).max())
    np.testing.assert_allclose(split, whole, rtol=0, atol=0.03 * scale)


class _LayerOnMesh(Module[[Tensor], Tensor]):
    """Runs a layer on its mesh, from and to the first device.

    Converts the BFL NVFP4 weights in the graph first, as the denoise
    modules do.
    """

    def __init__(self, layer: Module[..., Any], mesh: DeviceMesh) -> None:
        self.layer = layer
        self.mesh = mesh

    def forward(self, x: Tensor) -> Tensor:
        layer = convert_bfl_nvfp4(self.layer)
        return layer(F.distributed_broadcast(x, self.mesh)).local_shards[0]


_NVFP4_LAYERS: dict[str, Callable[[], Module[..., Any]]] = {
    # The input projections split by heads, the output one by its input.
    "attention": lambda: Flux2Attention(
        _NVFP4_DIM,
        heads=_HEADS,
        dim_head=_NVFP4_HEAD_DIM,
        quant=Flux2BlockQuant(attn_qkv=_NVFP4, attn_out=_NVFP4),
    ),
    # The fused gate and up, then the output projection split by its input.
    "feed_forward": lambda: Flux2FeedForward(_NVFP4_DIM, quant_config=_NVFP4),
    # The five fused input parts, and the two output parts.
    "single_stream": lambda: Flux2ParallelSelfAttention(
        _NVFP4_DIM,
        heads=_HEADS,
        dim_head=_NVFP4_HEAD_DIM,
        mlp_ratio=3.0,
        quant_config=_NVFP4,
    ),
}


def _compile_layer(
    build: Callable[[], Module[..., Any]], num_devices: int
) -> Callable[..., Tensor]:
    """Compiles an NVFP4 layer over the first ``num_devices`` GPUs.

    Every call draws the same weights.
    """
    mesh = DeviceMesh(
        tuple(Accelerator(rank) for rank in range(num_devices)),
        (num_devices,),
        (TP,),
    )
    with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
        module = _LayerOnMesh(build(), mesh)
    return module.compile(
        TensorType(
            DType.bfloat16, [1, _IMAGE_TOKENS, _NVFP4_DIM], DeviceRef.GPU(0)
        ),
        weights=_weights(module),
        auto_cast=True,
    )


@pytest.mark.parametrize("layer", list(_NVFP4_LAYERS))
def test_two_devices_match_one_nvfp4_layer(layer: str) -> None:
    whole_graph = _compile_layer(_NVFP4_LAYERS[layer], num_devices=1)
    split_graph = _compile_layer(_NVFP4_LAYERS[layer], num_devices=2)

    x = _bfloat16(
        np.random.default_rng(1).standard_normal([1, _IMAGE_TOKENS, _NVFP4_DIM])
    )
    whole = _float32(whole_graph(x).driver_tensor)
    split = _float32(split_graph(x).driver_tensor)

    # Both quantize the same activations. The output projection's parts are
    # rounded to bfloat16 on each device before they are summed.
    scale = float(np.abs(whole).max())
    np.testing.assert_allclose(split, whole, rtol=0, atol=0.03 * scale)
