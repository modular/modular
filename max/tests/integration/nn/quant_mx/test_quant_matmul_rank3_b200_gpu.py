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
"""Rank-3 activations through ``quant_ops.matmul`` on NVIDIA SM100."""

from __future__ import annotations

import pytest
import torch
from max.driver import Accelerator, accelerator_api, accelerator_count
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.nn.common_layers import quant_ops
from max.nn.common_layers.quant_tensor import (
    MXFP8Quantizer,
    NVFP4TensorQuantizer,
)
from max.tensor import Tensor
from test_common.graph_utils import is_b100_b200


class _Rank3VsRank2(Module[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]):
    def __init__(
        self, quantizer_cls: type[MXFP8Quantizer | NVFP4TensorQuantizer]
    ) -> None:
        super().__init__()
        self._quantizer_cls = quantizer_cls

    def forward(
        self, x3: Tensor, x2: Tensor, w: Tensor
    ) -> tuple[Tensor, Tensor]:
        weight = self._quantizer_cls(w)
        out3 = quant_ops.matmul(x3, weight).cast(DType.float32)
        out2 = quant_ops.matmul(x2, weight).cast(DType.float32)
        return out3, out2


def _skip_if_not_supported() -> None:
    if accelerator_count() == 0:
        pytest.skip("requires a GPU")
    if accelerator_api() == "hip":
        pytest.skip("the block-scaled MMA is NVIDIA-only")
    if not is_b100_b200():
        pytest.skip("the block-scaled MMA requires SM100")


@pytest.mark.parametrize("quantizer", [MXFP8Quantizer, NVFP4TensorQuantizer])
def test_rank3_matmul_matches_the_flattened_matmul(
    quantizer: type[MXFP8Quantizer | NVFP4TensorQuantizer],
) -> None:
    """A ``[batch, seq, K]`` input gives the rank-2 result, reshaped."""
    _skip_if_not_supported()
    batch, seq, n, k = 2, 4, 192, 384
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)
    compiled = _Rank3VsRank2(quantizer).compile(
        TensorType(DType.bfloat16, [batch, seq, k], device=device_ref),
        TensorType(DType.bfloat16, [batch * seq, k], device=device_ref),
        TensorType(DType.bfloat16, [n, k], device=device_ref),
    )

    generator = torch.Generator().manual_seed(23)
    x_host = torch.randn(batch, seq, k, generator=generator).to(torch.bfloat16)
    w_host = torch.randn(n, k, generator=generator).to(torch.bfloat16)

    x3 = Tensor.from_dlpack(x_host).to(device)
    x2 = Tensor.from_dlpack(x_host.reshape(batch * seq, k)).to(device)
    w = Tensor.from_dlpack(w_host).to(device)

    out3, out2 = compiled(x3, x2, w)

    assert list(out3.shape) == [batch, seq, n]
    got = torch.from_dlpack(out3).cpu()
    expected = torch.from_dlpack(out2).cpu()
    assert torch.equal(got, expected.reshape(batch, seq, n))
