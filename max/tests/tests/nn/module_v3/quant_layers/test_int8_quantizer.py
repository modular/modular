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
"""Checks for the on-the-fly int8 W8A8 weights in ``quant_ops``.

The quantization runs eagerly on the CPU. The int8 matmul itself runs only
on Apple M5 GPUs, so here it is checked only to refuse other devices.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from max.driver import CPU
from max.dtype import DType
from max.nn.common_layers import quant_ops
from max.nn.common_layers.quant_tensor import (
    Int8Quantizer,
    Int8Tensor,
    NVFP4Tensor,
)
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    QuantFormat,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
    WeightSource,
)
from max.tensor import Tensor


def _int8_config(source_format: str | None = None) -> QuantConfig:
    return QuantConfig(
        input_scale=InputScaleSpec(
            granularity=ScaleGranularity.COLWISE,
            origin=ScaleOrigin.DYNAMIC,
            dtype=DType.float32,
        ),
        weight_scale=WeightScaleSpec(
            granularity=ScaleGranularity.ROWWISE, dtype=DType.float32
        ),
        mlp_quantized_layers=set(),
        attn_quantized_layers=set(),
        embedding_output_dtype=DType.bfloat16,
        format=QuantFormat.INT8_W8A8,
        source=WeightSource.QUANTIZE,
        source_format=source_format,
    )


def _reference(
    values: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float32]]:
    """Rowwise symmetric absmax / 127 rounding, as numpy computes it."""
    absmax = np.abs(values).max(axis=1, keepdims=True)
    scale = np.where(absmax > 0, absmax / 127.0, 1.0).astype(np.float32)
    weight = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    return weight, scale


def _quantizer(
    values: npt.NDArray[np.float32], dtype: DType = DType.float32
) -> Int8Quantizer:
    return Int8Quantizer(Tensor(values, device=CPU()).cast(dtype))


@pytest.mark.parametrize("dtype", [DType.float32, DType.bfloat16])
def test_int8_quantizer_scales_each_row_by_its_absmax(dtype: DType) -> None:
    values = np.random.default_rng(0).standard_normal((4, 32), np.float32)
    # Keep the values bfloat16 holds exactly, so both dtypes quantize the
    # same numbers.
    values = (values.view(np.uint32) & 0xFFFF0000).view(np.float32)
    values[2] = 0.0

    quantized = _quantizer(values, dtype)

    weight, scale = _reference(values)
    assert quantized.weight.dtype == DType.int8
    np.testing.assert_array_equal(quantized.weight.to_numpy(), weight)
    np.testing.assert_allclose(quantized.weight_scale.to_numpy(), scale)
    # The all-zero row keeps a scale of 1.
    assert quantized.weight_scale.to_numpy()[2, 0] == 1.0


def test_quantize_on_load_wraps_a_bfloat16_weight_by_rows() -> None:
    weight = quant_ops.quantized_weight(8, 32, _int8_config())

    assert isinstance(weight, Int8Quantizer)
    assert isinstance(weight, Int8Tensor)
    assert weight.block_size == (1, 32)
    assert weight._source_values.dtype == DType.bfloat16


def test_quantize_on_load_from_nvfp4_loads_the_nvfp4_encoding() -> None:
    weight = quant_ops.quantized_weight(8, 32, _int8_config("nvfp4"))

    assert isinstance(weight, Int8Quantizer)
    assert isinstance(weight._tensor, NVFP4Tensor)
    # The packed weight holds two values a byte; the quantizer sees 32.
    assert tuple(int(d) for d in weight._tensor.weight.shape) == (8, 16)
    assert tuple(int(d) for d in weight.shape) == (8, 32)
    assert weight.block_size == (1, 32)


def test_int8_matmul_needs_an_apple_gpu() -> None:
    weight = _quantizer(np.ones((4, 16), np.float32))
    x = Tensor(np.ones((2, 16), np.float32), device=CPU())

    with pytest.raises(NotImplementedError, match="Apple M5"):
        quant_ops.matmul(x, weight)
