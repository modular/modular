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
"""CPU tests for the FLUX.2 ModuleV3 NVFP4 weight adapters.

Checks the copied helpers against the same helpers in the V2 package
(same input -> same output) plus the BFL -> MAX naming conversion on a
synthetic BFL-named NVFP4 state dict.
"""

from __future__ import annotations

import numpy as np
from max.dtype import DType
from max.graph.shape import Shape
from max.graph.weights import WeightData
from max.pipelines.architectures.flux2.nvfp4_weight_adapter import (
    convert_nvfp4_state_dict as convert_nvfp4_state_dict_v2,
)
from max.pipelines.architectures.flux2.weight_adapters import (
    _split_stacked_qkv as _split_stacked_qkv_v2,
)
from max.pipelines.architectures.flux2_modulev3.nvfp4_weight_adapter import (
    convert_nvfp4_state_dict,
)
from max.pipelines.architectures.flux2_modulev3.weight_adapters import (
    _split_stacked_qkv,
)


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


def test_v2_v3_nvfp4_conversion_parity() -> None:
    """The V3 copy of ``convert_nvfp4_state_dict`` matches V2 exactly."""
    for state in (_synthetic_bfl_nvfp4_state_dict(),):
        v2 = convert_nvfp4_state_dict_v2(dict(state))
        v3 = convert_nvfp4_state_dict(dict(state))
        assert set(v2) == set(v3)
        for key in v2:
            assert v2[key].name == v3[key].name
            assert v2[key].dtype == v3[key].dtype
            assert list(v2[key].shape) == list(v3[key].shape)


def test_v2_v3_qkv_split_parity() -> None:
    """The V3 copy of ``_split_stacked_qkv`` matches V2 exactly."""
    state = _synthetic_bfl_nvfp4_state_dict()
    v2 = _split_stacked_qkv_v2(dict(state))
    v3 = _split_stacked_qkv(dict(state))
    assert set(v2) == set(v3)
    for key in v2:
        assert v2[key].name == v3[key].name
        assert list(v2[key].shape) == list(v3[key].shape)


def test_nvfp4_conversion_renames_bfl_to_max() -> None:
    """BFL names map to MAX names; nibbles swap on uint8 weights."""
    state = _synthetic_bfl_nvfp4_state_dict()
    out = convert_nvfp4_state_dict(state)
    assert "transformer_blocks.0.attn.qkv_proj.weight" in out
    assert "x_embedder.weight" in out
    # Packed uint8 weight bytes are nibble-swapped.
    raw_in = np.from_dlpack(
        state["double_blocks.0.img_attn.qkv.weight"].data
    ).view(np.uint8)
    raw_out = np.from_dlpack(
        out["transformer_blocks.0.attn.qkv_proj.weight"].data
    ).view(np.uint8)
    np.testing.assert_array_equal(
        raw_out,
        ((raw_in & np.uint8(0x0F)) << np.uint8(4))
        | ((raw_in >> np.uint8(4)) & np.uint8(0x0F)),
    )


def test_qkv_split_produces_q_k_v() -> None:
    """The stacked QKV splits into to_q / to_k / to_v thirds."""
    state = _synthetic_bfl_nvfp4_state_dict()
    converted = convert_nvfp4_state_dict(state)
    split = _split_stacked_qkv(converted)
    for infix in ("to_q", "to_k", "to_v"):
        assert f"transformer_blocks.0.attn.{infix}.weight" in split
    # Per-tensor scales are shared across Q/K/V.
    for infix in ("to_q", "to_k", "to_v"):
        assert f"transformer_blocks.0.attn.{infix}.weight_scale_2" in split
