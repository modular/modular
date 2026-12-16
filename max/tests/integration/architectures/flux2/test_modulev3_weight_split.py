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
"""Tests the split of the fused FLUX.2 projections for ModuleV3.

The ModuleV3 layers hold each part of a fused checkpoint projection as its
own Linear. These cases check that the split checkpoint names and shapes
match the layers' parameters, and that each part holds its slice of the
fused tensor.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.graph import Shape
from max.graph.weights import WeightData
from max.pipelines.architectures.flux2_modulev3.components.denoiser import (
    Denoiser,
    _split_fused_projections,
)
from max.pipelines.architectures.flux2_modulev3.layers import (
    Flux2FeedForward,
    Flux2ParallelSelfAttention,
)
from max.pipelines.lib.weight_loader import dict_loader
from max.tensor import default_device, default_dtype

_DIM = 8
_HEADS = 2
_HEAD_DIM = 4
_MLP_RATIO = 3.0
_INNER = _HEADS * _HEAD_DIM
_MLP = int(_DIM * _MLP_RATIO)

_SINGLE = "single_transformer_blocks.3.attn."
_FF = "transformer_blocks.1.ff_context."


def _weight(name: str, array: npt.NDArray[np.float32]) -> WeightData:
    return WeightData(
        Buffer.from_numpy(array), name, DType.float32, Shape(array.shape)
    )


def _bits_weight(
    name: str, bits: npt.NDArray[np.generic], dtype: DType
) -> WeightData:
    buf = Buffer.from_numpy(bits).view(dtype)
    return WeightData(buf, name, dtype, Shape(bits.shape))


def _array(value: WeightData) -> npt.NDArray[np.generic]:
    buf = value.to_buffer()
    if value.dtype == DType.bfloat16:
        buf = buf.view(DType.uint16)
    elif value.dtype == DType.float8_e4m3fn:
        buf = buf.view(DType.uint8)
    return buf.to_numpy()


def _parameter_shapes(
    module: Flux2ParallelSelfAttention | Flux2FeedForward,
) -> dict[str, list[int]]:
    return {
        name: [int(d) for d in tensor.shape]
        for name, tensor in module.parameters
    }


def _single_block_state() -> dict[str, WeightData]:
    qkv_rows = 3 * _INNER + 2 * _MLP
    qkv = np.arange(qkv_rows * _DIM, dtype=np.float32).reshape(qkv_rows, _DIM)
    out = np.arange(_DIM * (_INNER + _MLP), dtype=np.uint16).reshape(
        _DIM, _INNER + _MLP
    )
    return {
        f"{_SINGLE}to_qkv_mlp_proj.weight": _weight(
            f"{_SINGLE}to_qkv_mlp_proj.weight", qkv
        ),
        f"{_SINGLE}to_out.weight": _bits_weight(
            f"{_SINGLE}to_out.weight", out, DType.bfloat16
        ),
        f"{_SINGLE}to_out.bias": _weight(
            f"{_SINGLE}to_out.bias", np.ones(_DIM, dtype=np.float32)
        ),
        f"{_SINGLE}norm_q.weight": _weight(
            f"{_SINGLE}norm_q.weight", np.ones(_HEAD_DIM, dtype=np.float32)
        ),
    }


def test_single_block_split_matches_layer_parameters() -> None:
    with F.lazy(), default_dtype(DType.float32), default_device(CPU()):
        attn = Flux2ParallelSelfAttention(
            _DIM,
            heads=_HEADS,
            dim_head=_HEAD_DIM,
            out_bias=True,
            mlp_ratio=_MLP_RATIO,
        )
    expected = _parameter_shapes(attn)
    del expected["norm_k.weight"]

    split = _split_fused_projections(_single_block_state())

    assert {
        name.removeprefix(_SINGLE): list(value.shape)
        for name, value in split.items()
    } == expected


def test_single_block_split_slices() -> None:
    state = _single_block_state()
    qkv = _array(state[f"{_SINGLE}to_qkv_mlp_proj.weight"])

    split = _split_fused_projections(state)

    rows = np.cumsum([0, _INNER, _INNER, _INNER, _MLP, _MLP])
    for i, part in enumerate(
        ["to_q", "to_k", "to_v", "to_mlp_gate", "to_mlp_up"]
    ):
        np.testing.assert_array_equal(
            _array(split[f"{_SINGLE}{part}.weight"]),
            qkv[rows[i] : rows[i + 1]],
        )
    # The output projection stays fused, so it passes through unchanged.
    for suffix in ("weight", "bias"):
        key = f"{_SINGLE}to_out.{suffix}"
        assert split[key] is state[key]
    assert split[f"{_SINGLE}norm_q.weight"] is state[f"{_SINGLE}norm_q.weight"]


def test_feed_forward_split() -> None:
    with F.lazy(), default_dtype(DType.float32), default_device(CPU()):
        ff = Flux2FeedForward(_DIM, mult=_MLP_RATIO, bias=True)
    linear_in = np.arange(2 * _MLP * _DIM, dtype=np.float32).reshape(
        2 * _MLP, _DIM
    )
    bias = np.arange(2 * _MLP, dtype=np.float32)
    linear_out = np.zeros((_DIM, _MLP), dtype=np.float32)
    names = {
        "linear_in.weight": linear_in,
        "linear_in.bias": bias,
        "linear_out.weight": linear_out,
        "linear_out.bias": np.zeros(_DIM, dtype=np.float32),
    }

    split = _split_fused_projections(
        {_FF + k: _weight(_FF + k, v) for k, v in names.items()}
    )

    assert {
        name.removeprefix(_FF): list(value.shape)
        for name, value in split.items()
    } == _parameter_shapes(ff)
    np.testing.assert_array_equal(
        _array(split[f"{_FF}linear_gate.weight"]), linear_in[:_MLP]
    )
    np.testing.assert_array_equal(
        _array(split[f"{_FF}linear_up.weight"]), linear_in[_MLP:]
    )
    np.testing.assert_array_equal(
        _array(split[f"{_FF}linear_up.bias"]), bias[_MLP:]
    )


def test_adapt_loader_serves_split_names_under_transformer() -> None:
    ff = np.zeros((2 * _MLP, _DIM), dtype=np.float32)
    untouched = f"{_FF}linear_out.weight"
    state = {
        **_single_block_state(),
        f"{_FF}linear_in.weight": _weight(f"{_FF}linear_in.weight", ff),
        untouched: _weight(untouched, np.zeros((_DIM, _MLP), np.float32)),
    }

    loader = Denoiser.adapt_loader(dict_loader(state))

    assert sorted(loader.keys()) == sorted(
        f"transformer.{name}"
        for name in [
            *(
                f"{_SINGLE}{part}.weight"
                for part in (
                    "to_q",
                    "to_k",
                    "to_v",
                    "to_mlp_gate",
                    "to_mlp_up",
                    "to_out",
                )
            ),
            f"{_SINGLE}to_out.bias",
            f"{_SINGLE}norm_q.weight",
            f"{_FF}linear_gate.weight",
            f"{_FF}linear_up.weight",
            untouched,
        ]
    )
    assert list(loader(f"transformer.{_SINGLE}to_v.weight").shape) == [
        _INNER,
        _DIM,
    ]
    assert list(loader(f"transformer.{_SINGLE}to_out.weight").shape) == [
        _DIM,
        _INNER + _MLP,
    ]
    assert loader(f"transformer.{untouched}") is state[untouched]


def test_per_tensor_scales_are_shared() -> None:
    scale = _weight(f"{_FF}linear_in.input_scale", np.ones(1, np.float32))
    split = _split_fused_projections({scale.name: scale})
    assert split == {
        f"{_FF}linear_gate.input_scale": scale,
        f"{_FF}linear_up.input_scale": scale,
    }


# NVFP4 sizes: each block scale covers 16 logical input columns.
_NVFP4_DIM = 32
_NVFP4_INNER = 32
_NVFP4_MLP = 96
_NVFP4_BLOCK = 16


def _nvfp4_entries(
    prefix: str, rows: int, columns: int
) -> dict[str, WeightData]:
    """Returns one projection as the NVFP4 adapter emits it.

    The weight packs two FP4 values into each ``uint8``, and the block
    scale is row-major ``float8_e4m3fn`` with one column per 16 inputs.
    """
    # Random bytes, because an ``arange`` wraps at 256 and repeats rows, so a
    # swapped part would still compare equal.
    rng = np.random.default_rng(0)
    packed = rng.integers(0, 256, (rows, columns // 2), dtype=np.uint8)
    scales = rng.integers(
        0, 256, (rows, columns // _NVFP4_BLOCK), dtype=np.uint8
    )
    scalar = np.ones(1, np.float32)
    return {
        f"{prefix}weight": _bits_weight(f"{prefix}weight", packed, DType.uint8),
        f"{prefix}weight_scale": _bits_weight(
            f"{prefix}weight_scale", scales, DType.float8_e4m3fn
        ),
        f"{prefix}weight_scale_2": _weight(f"{prefix}weight_scale_2", scalar),
        f"{prefix}input_scale": _weight(f"{prefix}input_scale", scalar),
    }


def test_nvfp4_single_block_split() -> None:
    qkv_rows = 3 * _NVFP4_INNER + 2 * _NVFP4_MLP
    state = {
        **_nvfp4_entries(f"{_SINGLE}to_qkv_mlp_proj.", qkv_rows, _NVFP4_DIM),
        **_nvfp4_entries(
            f"{_SINGLE}to_out.", _NVFP4_DIM, _NVFP4_INNER + _NVFP4_MLP
        ),
    }
    qkv = _array(state[f"{_SINGLE}to_qkv_mlp_proj.weight"])
    qkv_scale = _array(state[f"{_SINGLE}to_qkv_mlp_proj.weight_scale"])

    split = _split_fused_projections(state)

    rows = np.cumsum(
        [0, _NVFP4_INNER, _NVFP4_INNER, _NVFP4_INNER, _NVFP4_MLP, _NVFP4_MLP]
    )
    for i, part in enumerate(
        ["to_q", "to_k", "to_v", "to_mlp_gate", "to_mlp_up"]
    ):
        prefix = f"{_SINGLE}{part}."
        lo, hi = rows[i], rows[i + 1]
        assert split[f"{prefix}weight"].dtype == DType.uint8
        np.testing.assert_array_equal(
            _array(split[f"{prefix}weight"]), qkv[lo:hi]
        )
        assert split[f"{prefix}weight_scale"].dtype == DType.float8_e4m3fn
        np.testing.assert_array_equal(
            _array(split[f"{prefix}weight_scale"]), qkv_scale[lo:hi]
        )
        for shared in ("weight_scale_2", "input_scale"):
            assert (
                split[f"{prefix}{shared}"]
                is state[f"{_SINGLE}to_qkv_mlp_proj.{shared}"]
            )

    for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
        key = f"{_SINGLE}to_out.{suffix}"
        assert split[key] is state[key]
