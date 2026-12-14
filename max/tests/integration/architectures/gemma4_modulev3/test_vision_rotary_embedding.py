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
"""Tests the Gemma4 ModuleV3 vision RoPE against the HuggingFace reference."""

from __future__ import annotations

import torch
from conftest import (
    torch_apply_multidimensional_rope,
    torch_vision_rope_reference,
)
from max.dtype import DType
from max.pipelines.architectures.gemma4_modulev3.vision_model.rotary_embedding import (
    apply_multidimensional_rope,
    compute_vision_freqs_cis,
)
from max.tensor import Tensor

_HEAD_DIM = 16
_NDIM = 2
_THETA = 10000.0
_NUM_HEADS = 2
# x and y differ in every patch, so swapped coordinates fail.
_POSITIONS = torch.tensor(
    [[0, 0], [3, 1], [5, 7], [2, 4], [1, 6], [0, 3]], dtype=torch.int32
)


def _freqs_cis() -> Tensor:
    return compute_vision_freqs_cis(
        Tensor.from_dlpack(_POSITIONS.numpy()),
        head_dim=_HEAD_DIM,
        ndim=_NDIM,
        theta=_THETA,
        dtype=DType.float32,
    )


def _hf_cos_sin() -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = torch_vision_rope_reference(
        _POSITIONS.unsqueeze(0), _HEAD_DIM, _THETA
    )
    return cos[0], sin[0]


def test_compute_vision_freqs_cis_matches_hf_reference() -> None:
    freqs_cis = torch.from_numpy(_freqs_cis().to_numpy())
    cos, sin = _hf_cos_sin()
    # The reference repeats each spatial slice's frequencies.
    freqs_per_dim = _HEAD_DIM // (2 * _NDIM)
    shape = (len(_POSITIONS), _NDIM, 2, freqs_per_dim)
    torch.testing.assert_close(
        freqs_cis[..., 0],
        cos.reshape(shape)[:, :, 0].flatten(1),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        freqs_cis[..., 1],
        sin.reshape(shape)[:, :, 0].flatten(1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_apply_multidimensional_rope_matches_hf_reference() -> None:
    torch.manual_seed(0)
    x = torch.randn(len(_POSITIONS), _NUM_HEADS, _HEAD_DIM)
    cos, sin = _hf_cos_sin()
    expected = torch_apply_multidimensional_rope(
        x, cos.unsqueeze(1), sin.unsqueeze(1), _NDIM
    )
    result = apply_multidimensional_rope(
        Tensor.from_dlpack(x.numpy()), _freqs_cis(), _NDIM
    )
    torch.testing.assert_close(
        torch.from_numpy(result.to_numpy()), expected, rtol=1e-5, atol=1e-5
    )
