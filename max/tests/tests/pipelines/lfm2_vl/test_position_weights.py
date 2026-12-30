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
"""Checks LFM2-VL's host-built position weights against torch, in numpy."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from max.pipelines.architectures.lfm2_vl.batch_processor import (
    tile_position_weights,
    upsample_bilinear2d_aa_weights,
)

_SOURCE = 16


def _torch_axis_weights(target: int, antialias: bool) -> np.ndarray:
    """The [target, source] weights torch applies along one resized axis.

    Each channel of the input is one source position's indicator, so the
    resized channels are the weight columns. The other axis stays at 1,
    which resizes nothing.
    """
    eye = torch.eye(_SOURCE, dtype=torch.float32).reshape(
        1, _SOURCE, 1, _SOURCE
    )
    out = F.interpolate(
        eye,
        size=(1, target),
        mode="bilinear",
        align_corners=False,
        antialias=antialias,
    )
    return out.reshape(_SOURCE, target).T.numpy()


@pytest.mark.parametrize("target", range(1, 33))
def test_axis_weights_match_torch_antialias(target: int) -> None:
    weights = upsample_bilinear2d_aa_weights(target, _SOURCE)
    assert weights.shape == (target, _SOURCE)
    np.testing.assert_allclose(
        weights, _torch_axis_weights(target, antialias=True), atol=1e-6
    )


@pytest.mark.parametrize("target", range(_SOURCE, 33))
def test_axis_weights_are_plain_bilinear_when_not_shrinking(
    target: int,
) -> None:
    # Grids at or above the source grid read what they read before
    # antialiasing was supported.
    np.testing.assert_allclose(
        upsample_bilinear2d_aa_weights(target, _SOURCE),
        _torch_axis_weights(target, antialias=False),
        atol=1e-6,
    )


@pytest.mark.parametrize("grid", [(6, 12), (20, 32), (2, 2)])
def test_tile_weights_are_one_row_per_patch(grid: tuple[int, int]) -> None:
    h, w = grid
    weights = tile_position_weights(h, w, _SOURCE)
    assert weights.shape == (h * w, _SOURCE * _SOURCE)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


@pytest.mark.parametrize("grid", [(6, 12), (20, 32)])
def test_tile_weights_place_patches_like_the_reference(
    grid: tuple[int, int],
) -> None:
    # HF siglip2 resizes the [16, 16, D] table to the tile grid and reads
    # it row-major; the tower multiplies the weights into the [256, D]
    # table.
    h, w = grid
    table = torch.randn(_SOURCE, _SOURCE, 8)
    reference = (
        F.interpolate(
            table.permute(2, 0, 1)[None],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .reshape(8, h * w)
        .T.numpy()
    )
    weights = tile_position_weights(h, w, _SOURCE)
    np.testing.assert_allclose(
        weights @ table.reshape(-1, 8).numpy(), reference, atol=1e-5
    )
