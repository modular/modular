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
"""Checks that an NVFP4 matmul on an Apple GPU runs weight-only (W4A16).

The Apple kernel runs only on Apple M5 GPUs, so the graph is traced on the
CPU with the Apple check patched on.
"""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.common_layers import quant_ops
from max.nn.common_layers.quant_tensor import NVFP4Tensor
from max.tensor import Tensor

_TOKENS = 4
_OUT = 32
_IN = 64


@pytest.fixture
def apple_gpu() -> Iterator[None]:
    """Reports an Apple GPU; ``quant_ops`` binds the check at import."""
    with patch(
        "max.nn.common_layers.quant_ops._is_apple_gpu", return_value=True
    ):
        yield


def _weight() -> NVFP4Tensor:
    device = CPU()
    return NVFP4Tensor(
        weight=Tensor.zeros((_OUT, _IN // 2), dtype=DType.uint8, device=device),
        weight_scale=Tensor.zeros(
            (_OUT, _IN // 16), dtype=DType.float8_e4m3fn, device=device
        ),
        weight_scale_2=Tensor.ones([], dtype=DType.float32, device=device),
        input_scale=Tensor.ones([], dtype=DType.float32, device=device),
    )


def test_nvfp4_matmul_on_apple_keeps_the_activation_bfloat16(
    apple_gpu: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del apple_gpu
    weight_only = MagicMock(
        wraps=quant_ops.apple_weight_only_block_scaled_matmul
    )
    monkeypatch.setattr(
        quant_ops, "apple_weight_only_block_scaled_matmul", weight_only
    )
    quantize = MagicMock(wraps=quant_ops.quantize_dynamic_block_scaled)
    monkeypatch.setattr(quant_ops, "quantize_dynamic_block_scaled", quantize)
    weight = _weight()

    with F.lazy():
        x = Tensor.zeros((_TOKENS, _IN), dtype=DType.bfloat16, device=CPU())
        out = quant_ops.matmul(x, weight)

        assert out.dtype == DType.bfloat16
        assert [int(d) for d in out.shape] == [_TOKENS, _OUT]

    # The kernel reads the bfloat16 activation and the rank-2 block scales.
    weight_only.assert_called_once()
    activation, packed, scales = weight_only.call_args.args
    assert activation is x
    assert packed is weight.weight
    assert scales is weight.weight_scale
    quantize.assert_not_called()
