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
"""Checks that FLUX.2's fused projections load as stored.

The checkpoint fuses the feed-forward's ``[gate | up]`` input, and the
single-stream block's ``[Q | K | V | gate | up]`` input and
``[attention | MLP]`` output. The transformer holds each as one weight,
under its checkpoint name and in its checkpoint shape.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.pipelines.architectures.flux2_modulev3.model_config import (
    Flux2Config,
)
from max.pipelines.architectures.flux2_modulev3.transformer import (
    Flux2Transformer2DModel,
)
from max.pipelines.architectures.flux2_modulev3.weight_adapters import (
    adapt_transformer_state_dict,
)
from max.tensor import default_dtype

_HEADS = 4
_HEAD_DIM = 16
_INNER = _HEADS * _HEAD_DIM
_MLP = 3 * _INNER

_FUSED_SHAPES = {
    "transformer_blocks.0.ff.linear_in": [2 * _MLP, _INNER],
    "transformer_blocks.0.ff_context.linear_in": [2 * _MLP, _INNER],
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj": [
        3 * _INNER + 2 * _MLP,
        _INNER,
    ],
    "single_transformer_blocks.0.attn.to_out": [_INNER, _INNER + _MLP],
}
"""The fused projections of a one-block checkpoint, ``[out, in]``."""


def _counting(shape: Sequence[int], dtype: npt.DTypeLike) -> np.ndarray:
    """Distinct values, so that a misplaced slice shows."""
    size = int(np.prod(shape))
    return (np.arange(size) % 251).astype(dtype).reshape(shape)


def test_fused_checkpoint_loads_into_the_transformer() -> None:
    config = Flux2Config(
        in_channels=16,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=_HEAD_DIM,
        num_attention_heads=_HEADS,
        joint_attention_dim=32,
        timestep_guidance_channels=16,
        axes_dims_rope=(4, 4, 4, 4),
        devices=[DeviceRef.CPU()],
    )
    with default_dtype(DType.float32):
        transformer = Flux2Transformer2DModel(config)
    parameters = dict(transformer.parameters)
    for name, shape in _FUSED_SHAPES.items():
        assert list(parameters[f"{name}.weight"].shape) == shape, name

    checkpoint = {
        name: WeightData.from_numpy(
            np.zeros([int(d) for d in parameter.shape], np.float32), name
        )
        for name, parameter in parameters.items()
    }
    fused = {
        f"{name}.weight": _counting(shape, np.float32)
        for name, shape in _FUSED_SHAPES.items()
    }
    checkpoint.update(
        {name: WeightData.from_numpy(a, name) for name, a in fused.items()}
    )
    adapted = adapt_transformer_state_dict(checkpoint)
    transformer.load_state_dict({k: v.data for k, v in adapted.items()})

    loaded = dict(transformer.parameters)
    for name, array in fused.items():
        np.testing.assert_array_equal(loaded[name].to_numpy(), array)
