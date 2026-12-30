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
"""Checks which FLUX.2 Linears the int8 W8A8 config quantizes.

Every Linear of every dual- and single-stream block quantizes its
checkpoint weight to int8 as it loads; the embedders, the modulations and
the output projection stay bf16. From an NVFP4 checkpoint, a Linear stored
in NVFP4 loads that encoding and decodes it before rounding to int8.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef
from max.nn import Linear
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.common_layers.quant_tensor import Int8Quantizer, NVFP4Tensor
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.flux2_modulev3.model_config import (
    Flux2Config,
    _make_int8_w8a8_config,
)
from max.pipelines.architectures.flux2_modulev3.transformer import (
    Flux2Transformer2DModel,
)
from max.tensor import default_dtype


def _transformer(quant_config: QuantConfig) -> Flux2Transformer2DModel:
    config = Flux2Config(
        in_channels=16,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=4,
        joint_attention_dim=32,
        timestep_guidance_channels=16,
        axes_dims_rope=(4, 4, 4, 4),
        devices=[DeviceRef.CPU()],
        quant_config=quant_config,
    )
    with F.lazy(), default_dtype(DType.bfloat16):
        return Flux2Transformer2DModel(config)


def _linears(
    quant_config: QuantConfig | None = None,
) -> dict[str, Linear | QuantizedLinear]:
    transformer = _transformer(quant_config or _make_int8_w8a8_config(1, 1))
    return {
        name: module
        for name, module in transformer.descendants
        if isinstance(module, Linear | QuantizedLinear)
    }


def test_int8_quantizes_every_block_linear_and_nothing_else() -> None:
    linears = _linears()
    quantized = {
        name
        for name, linear in linears.items()
        if isinstance(linear, QuantizedLinear)
        and isinstance(linear.weight, Int8Quantizer)
    }
    in_blocks = {
        name
        for name in linears
        if name.startswith(
            ("transformer_blocks.", "single_transformer_blocks.")
        )
    }
    assert quantized == in_blocks
    # Both streams of the dual-stream block, and the single-stream parts.
    assert {
        "transformer_blocks.0.attn.to_q",
        "transformer_blocks.0.attn.add_q_proj",
        "transformer_blocks.0.attn.to_add_out",
        "transformer_blocks.0.ff_context.linear_out",
        "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
        "single_transformer_blocks.0.attn.to_out",
    } <= quantized
    assert "proj_out" in linears
    assert "proj_out" not in quantized


def test_nvfp4_requant_loads_the_nvfp4_encoding_of_nvfp4_linears() -> None:
    requant = _make_int8_w8a8_config(1, 1, source_format="nvfp4")
    transformer = _transformer(requant)
    linears = {
        name: module.weight
        for name, module in transformer.descendants
        if isinstance(module, QuantizedLinear)
    }
    parameters = dict(transformer.parameters)

    # The image stream is stored in NVFP4: its int8 weight decodes that.
    to_q = linears["transformer_blocks.0.attn.to_q"]
    assert isinstance(to_q, Int8Quantizer)
    assert isinstance(to_q._tensor, NVFP4Tensor)
    assert tuple(int(d) for d in to_q.shape) == (64, 64)
    assert to_q.block_size == (1, 64)
    prefix = "transformer_blocks.0.attn.to_q."
    assert parameters[prefix + "weight"].dtype == DType.uint8
    assert {
        "weight_scale",
        "weight_scale_2",
        "input_scale",
    } <= {name.removeprefix(prefix) for name in parameters}
    # The text stream's attention is stored in bf16.
    add_q = linears["transformer_blocks.0.attn.add_q_proj"]
    assert isinstance(add_q, Int8Quantizer)
    assert not isinstance(add_q._tensor, NVFP4Tensor)
    assert (
        parameters["transformer_blocks.0.attn.add_q_proj.weight"].dtype
        == DType.bfloat16
    )
