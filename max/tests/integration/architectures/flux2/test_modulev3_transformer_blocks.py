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
"""Tests the float16 clamp in the FLUX.2 ModuleV3 transformer blocks.

A float16 residual stream overflows where a bfloat16 one does not, so the
blocks clamp it to the largest finite float16 value. These cases trace the
blocks at float16 without compiling them, because graph build raises on a
clamp bound that it cannot cast to float16.
"""

from __future__ import annotations

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.pipelines.architectures.flux2_modulev3.transformer_blocks import (
    Flux2SingleTransformerBlock,
    Flux2TransformerBlock,
)
from max.tensor import default_device, default_dtype

_DIM = 32
_HEADS = 4
_HEAD_DIM = 8
_IMAGE_TOKENS = 4
_TEXT_TOKENS = 3

_Modulation = tuple[TensorType, TensorType, TensorType]


def _stream(dtype: DType, tokens: int) -> TensorType:
    return TensorType(dtype, [1, tokens, _DIM], device=DeviceRef.CPU())


def _modulation(dtype: DType) -> _Modulation:
    """Returns the types of one ``(shift, scale, gate)`` triple."""
    param = _stream(dtype, 1)
    return (param, param, param)


def _trace_dual(dtype: DType) -> None:
    with F.lazy(), default_dtype(dtype), default_device(CPU()):
        block = Flux2TransformerBlock(_DIM, _HEADS, _HEAD_DIM)
    modulation = (_modulation(dtype), _modulation(dtype))
    block.trace(
        _stream(dtype, _IMAGE_TOKENS),
        _stream(dtype, _TEXT_TOKENS),
        modulation,
        modulation,
    )


def _trace_single(dtype: DType) -> None:
    with F.lazy(), default_dtype(dtype), default_device(CPU()):
        block = Flux2SingleTransformerBlock(_DIM, _HEADS, _HEAD_DIM)
    block.trace(
        _stream(dtype, _TEXT_TOKENS + _IMAGE_TOKENS), _modulation(dtype)
    )


def test_float16_dual_block_traces() -> None:
    _trace_dual(DType.float16)


def test_float16_single_block_traces() -> None:
    _trace_single(DType.float16)
