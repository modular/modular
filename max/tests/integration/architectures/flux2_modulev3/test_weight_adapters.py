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
"""CPU tests for the FLUX.2 ModuleV3 NVFP4 weight path.

Checks the rename-only BFL loader, the stacked-QKV split against the V2
package, and the wiring of the graph ops that replace V2's host-side BFL
layout fixes. No test compiles a graph.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph.shape import Shape
from max.graph.weights import WeightData
from max.nn import Module
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.common_layers.quant_tensor import Int8Quantizer, NVFP4Tensor
from max.nn.linear import Linear
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.flux2.nvfp4_weight_adapter import (
    convert_nvfp4_state_dict as convert_nvfp4_state_dict_v2,
)
from max.pipelines.architectures.flux2.weight_adapters import (
    _split_stacked_qkv as _split_stacked_qkv_v2,
)
from max.pipelines.architectures.flux2_modulev3.layers.attention import _linear
from max.pipelines.architectures.flux2_modulev3.model_config import (
    _make_int8_w8a8_config,
)
from max.pipelines.architectures.flux2_modulev3.weight_adapters import (
    _deinterleave_scales,
    _split_stacked_qkv,
    _swap_fp4_nibbles,
    adapt_transformer_state_dict,
    convert_bfl_nvfp4,
    rename_bfl_state_dict,
)
from max.tensor import Tensor, compilation
from max.tensor.sharding import TensorLayout


def _wd(name: str, array: np.ndarray, dtype: DType) -> WeightData:
    return WeightData(
        array,
        name,
        dtype,
        Shape(array.shape),
    )


def _synthetic_bfl_nvfp4_state_dict() -> dict[str, WeightData]:
    """A tiny BFL-named NVFP4 state dict (one dual block, one single block)."""
    state: dict[str, WeightData] = {}
    # Dual block 0: stacked img QKV (BFL naming), packed uint8.
    state["double_blocks.0.img_attn.qkv.weight"] = _wd(
        "double_blocks.0.img_attn.qkv.weight",
        np.arange(3 * 8 * 32, dtype=np.uint8).reshape(3 * 8, 32),
        DType.uint8,
    )
    state["double_blocks.0.img_attn.qkv.weight_scale"] = _wd(
        "double_blocks.0.img_attn.qkv.weight_scale",
        np.full((3 * 8, 2), 1.0, dtype=np.uint8).view(np.float32)
        if False
        else np.zeros((3 * 8, 2), dtype=np.uint8),
        DType.float8_e4m3fn,
    )
    state["double_blocks.0.img_attn.qkv.weight_scale_2"] = _wd(
        "double_blocks.0.img_attn.qkv.weight_scale_2",
        np.float32(1.0),
        DType.float32,
    )
    state["double_blocks.0.img_attn.qkv.input_scale"] = _wd(
        "double_blocks.0.img_attn.qkv.input_scale",
        np.float32(1.0),
        DType.float32,
    )
    # Head/tail stays bf16.
    state["img_in.weight"] = _wd(
        "img_in.weight",
        np.zeros((64, 128), dtype=np.uint16),
        DType.bfloat16,
    )
    return state


def test_rename_matches_v2_names_and_keeps_bytes() -> None:
    """The renames match V2's conversion, and no tensor's bytes change."""
    state = _synthetic_bfl_nvfp4_state_dict()
    v2 = convert_nvfp4_state_dict_v2(dict(state))
    renamed = rename_bfl_state_dict(dict(state))
    assert set(renamed) == set(v2)
    for before, after in zip(state.values(), renamed.values(), strict=True):
        assert after is before


def test_rename_refuses_a_non_bfl_checkpoint() -> None:
    """A checkpoint without BFL names fails instead of loading unconverted."""
    with pytest.raises(ValueError, match="BFL single-file layout"):
        rename_bfl_state_dict(
            {
                "x_embedder.weight": _wd(
                    "x_embedder.weight", np.zeros(2), DType.float32
                )
            }
        )


def test_v2_v3_qkv_split_parity() -> None:
    """The V3 copy of ``_split_stacked_qkv`` matches V2 exactly."""
    state = _synthetic_bfl_nvfp4_state_dict()
    v2 = _split_stacked_qkv_v2(dict(state))
    v3 = _split_stacked_qkv(dict(state))
    assert set(v2) == set(v3)
    for key in v2:
        assert v2[key].name == v3[key].name
        assert list(v2[key].shape) == list(v3[key].shape)


def test_qkv_split_produces_q_k_v() -> None:
    """The stacked QKV splits into to_q / to_k / to_v thirds."""
    state = _synthetic_bfl_nvfp4_state_dict()
    split = _split_stacked_qkv(rename_bfl_state_dict(state))
    for infix in ("to_q", "to_k", "to_v"):
        assert f"transformer_blocks.0.attn.{infix}.weight" in split
    # Per-tensor scales are shared across Q/K/V.
    for infix in ("to_q", "to_k", "to_v"):
        assert f"transformer_blocks.0.attn.{infix}.weight_scale_2" in split


def test_qkv_split_gives_each_part_a_third_of_the_rows() -> None:
    """Q, K and V each take a third of the weight and its block scales."""
    split = _split_stacked_qkv(
        rename_bfl_state_dict(_synthetic_bfl_nvfp4_state_dict())
    )
    for infix in ("to_q", "to_k", "to_v"):
        part = f"transformer_blocks.0.attn.{infix}"
        assert list(split[f"{part}.weight"].shape) == [8, 32]
        assert list(split[f"{part}.weight_scale"].shape) == [8, 2]
        assert list(split[f"{part}.weight_scale_2"].shape) == []
    assert not any(".qkv_proj." in key for key in split)


_ATTN = 32
_MLP = 64
_FUSED_SHAPES = {
    "transformer_blocks.0.ff.linear_in": (2 * _MLP, _ATTN),
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj": (
        3 * _ATTN + 2 * _MLP,
        _ATTN,
    ),
    "single_transformer_blocks.0.attn.to_out": (_ATTN, _ATTN + _MLP),
}
"""Each fused projection's ``(out, in)`` features: one dual-stream
feed-forward and one single-stream block, whose attention is as wide as
the block."""

_BFL_NAMES = {
    "double_blocks.0.img_mlp.0": "transformer_blocks.0.ff.linear_in",
    "single_blocks.0.linear1": (
        "single_transformer_blocks.0.attn.to_qkv_mlp_proj"
    ),
    "single_blocks.0.linear2": "single_transformer_blocks.0.attn.to_out",
}
"""The BFL names of the fused projections in ``_FUSED_SHAPES``."""


def test_adapter_keeps_bfloat16_fused_projections_as_stored() -> None:
    state = {
        f"{name}.weight": _wd(
            f"{name}.weight", np.zeros(shape, np.uint16), DType.bfloat16
        )
        for name, shape in _FUSED_SHAPES.items()
    }
    out = adapt_transformer_state_dict(dict(state))
    assert out.keys() == state.keys()
    for key, value in state.items():
        assert out[key] is value


def test_adapter_renames_nvfp4_fused_projections_and_keeps_them_whole() -> None:
    """A BFL NVFP4 fused projection is renamed, never split or rewritten."""
    state: dict[str, WeightData] = {}
    for bfl, name in _BFL_NAMES.items():
        rows, columns = _FUSED_SHAPES[name]
        # Two FP4 values a byte, one block scale per 16 input features.
        state[f"{bfl}.weight"] = _wd(
            f"{bfl}.weight",
            np.zeros((rows, columns // 2), np.uint8),
            DType.uint8,
        )
        state[f"{bfl}.weight_scale"] = _wd(
            f"{bfl}.weight_scale",
            np.zeros((rows, columns // 16), np.uint8),
            DType.float8_e4m3fn,
        )
        for scale in ("weight_scale_2", "input_scale"):
            state[f"{bfl}.{scale}"] = _wd(
                f"{bfl}.{scale}", np.float32(1.0), DType.float32
            )
    out = adapt_transformer_state_dict(state)

    expected = {
        f"{name}.{leaf}": state[f"{bfl}.{leaf}"]
        for bfl, name in _BFL_NAMES.items()
        for leaf in ("weight", "weight_scale", "weight_scale_2", "input_scale")
    }
    assert out.keys() == expected.keys()
    for key, before in expected.items():
        assert out[key] is before, key


def _nvfp4_linear(in_dim: int, out_dim: int) -> QuantizedLinear:
    quant_config = QuantConfig.nvfp4(
        mlp_quantized_layers=[0],
        attn_quantized_layers=[0],
        embedding_output_dtype=DType.bfloat16,
    )
    linear = _linear(in_dim, out_dim, bias=False, quant_config=quant_config)
    assert isinstance(linear, QuantizedLinear)
    return linear


def test_nvfp4_linear_reads_the_renamed_bfl_keys() -> None:
    """The NVFP4 Linear reads the four keys ``rename_bfl_state_dict`` makes."""
    with F.lazy():
        linear = _nvfp4_linear(256, 128)
    params = {name: (t.dtype, list(t.shape)) for name, t in linear.parameters}
    assert params == {
        "weight": (DType.uint8, [128, 128]),
        "weight_scale": (DType.float8_e4m3fn, [128, 16]),
        "weight_scale_2": (DType.float32, []),
        "input_scale": (DType.float32, []),
    }


class _MixedLinears(Module[[Tensor], Tensor]):
    def __init__(self) -> None:
        self.nvfp4 = _nvfp4_linear(256, 128)
        self.dense = Linear(8, 8, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_convert_bfl_nvfp4_converts_only_nvfp4_weights() -> None:
    """The packed weight and scales are converted, and the rest is kept."""
    with F.lazy():
        model = _MixedLinears()
        converted = convert_bfl_nvfp4(model)

    stored = model.nvfp4.weight
    weight = converted.nvfp4.weight
    assert isinstance(stored, NVFP4Tensor)
    assert isinstance(weight, NVFP4Tensor)
    assert weight.weight is not stored.weight
    assert weight.weight.dtype == DType.uint8
    assert list(weight.weight.shape) == [128, 128]
    assert weight.weight_scale is not stored.weight_scale
    assert weight.weight_scale.dtype == DType.float8_e4m3fn
    assert list(weight.weight_scale.shape) == [128, 16]
    assert weight.weight_scale_2 is stored.weight_scale_2
    assert weight.input_scale is stored.input_scale
    assert weight.block_size == stored.block_size
    assert converted.dense.weight is model.dense.weight
    assert converted.dense.bias is model.dense.bias


def test_convert_bfl_nvfp4_reaches_the_int8_quantizer_source() -> None:
    """An int8 layer built from an NVFP4 checkpoint decodes converted bytes."""
    quant_config = _make_int8_w8a8_config(1, 1, source_format="nvfp4")
    with F.lazy():
        linear = _linear(256, 128, bias=False, quant_config=quant_config)
        converted = convert_bfl_nvfp4(linear)

    stored = linear.weight
    weight = converted.weight
    assert isinstance(stored, Int8Quantizer)
    assert isinstance(weight, Int8Quantizer)
    assert isinstance(stored._tensor, NVFP4Tensor)
    assert isinstance(weight._tensor, NVFP4Tensor)
    assert weight._tensor.weight is not stored._tensor.weight
    assert weight._tensor.weight_scale is not stored._tensor.weight_scale


def test_bfl_layout_fixes_emit_the_expected_ops() -> None:
    """The traced nibble swap and scale deinterleave are the BFL fixes."""

    def fix(packed: Tensor, scales: Tensor) -> tuple[Tensor, Tensor]:
        return _swap_fp4_nibbles(packed), _deinterleave_scales(scales)

    ir = str(
        compilation.stage(fix)(
            TensorLayout(DType.uint8, [128, 128], CPU()),
            TensorLayout(DType.float8_e4m3fn, [128, 16], CPU()),
        )
    )
    ops = re.findall(r"= (\w+\.\w+)\(", ir)
    assert ops == [
        "rmo.mod",
        "rmo.mul",
        "rmo.div",
        "rmo.add",
        "rmo.reshape",
        "mo.transpose",
        "rmo.reshape",
    ]
    assert ir.count("mo.constant <#M.dense_array<16> : tensor<ui8>>") == 3
    assert re.search(
        r"(%\d+) = rmo\.mod\(%arg0, %\d+\).*\n.*\n.*rmo\.mul\(\1,", ir
    )
    assert re.search(r"rmo\.div\(%arg0, %\d+\)", ir)
    assert "newShape = #mosh<ape[1, 4, 32, 4, 4]>" in ir
    assert "#M.dense_array<0, 3, 2, 1, 4> : tensor<5xsi64>" in ir
    assert "newShape = #mosh<ape[128, 16]>" in ir


def test_scale_deinterleave_refuses_partial_tiles() -> None:
    """Scales that are not whole TCGEN5 tiles fail instead of loading wrong."""
    with F.lazy(), pytest.raises(ValueError, match="scale tiles"):
        _deinterleave_scales(Tensor.zeros([64, 8], dtype=DType.uint8))
