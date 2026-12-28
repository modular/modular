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
"""Muse Spark image preprocessing as a CPU graph a serving engine runs.

Muse Glimmer's preprocessing, except that the position table is read on
the transposed grid and the RoPE table is computed in float32, as the
reference does.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import Dim
from max.pipelines.architectures.muse_glimmer.image_processor import (
    MuseGlimmerImageProcessor,
)
from max.pipelines.architectures.muse_glimmer.model_config import (
    MuseGlimmerVisionConfig,
)
from max.pipelines.architectures.muse_glimmer.preprocess_graph import (
    MuseGlimmerImagePreprocess,
)
from max.tensor import Tensor

from .vision.data_processing import inverse_frequencies


class MuseSparkImagePreprocess(MuseGlimmerImagePreprocess):
    """Turns one RGBA8 image into the Muse Spark tower's inputs."""

    inv_freq: npt.NDArray[np.float32]

    def __init__(
        self,
        processor: MuseGlimmerImageProcessor,
        vision: MuseGlimmerVisionConfig,
        dtype: DType,
    ) -> None:
        super().__init__(processor, vision, dtype)
        self.inv_freq = inverse_frequencies(vision.head_dim, vision.rope_theta)

    def taps_stage(
        self,
        height: Dim,
        width: Dim,
        h: Tensor,
        w: Tensor,
        rows: Tensor,
        cols: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Reads the position table on the transposed grid.

        The reference resamples at ``(w, h)``: patch ``(h, w)`` reads the
        table with each axis's taps and extents swapped.
        """
        return super().taps_stage(width, height, w, h, cols, rows)

    def rotary_stage(
        self, row: Tensor, col: Tensor, seq: Dim
    ) -> tuple[Tensor, Tensor]:
        """Computes the rotary angles in float32, as the reference does."""
        cpu = CPU()
        f32 = DType.float32

        positions = F.stack([col + 1, row + 1], axis=1).cast(f32)
        inv_freq = F.constant(self.inv_freq, f32, cpu)
        angles = (
            positions.reshape([seq, 2, 1]) * inv_freq.reshape([1, 1, -1])
        ).reshape([seq, -1])
        angles = F.concat([angles, angles], axis=1).cast(DType.float64)
        rot_cos = F.cos(angles).cast(f32)
        rot_sin = F.sin(angles).cast(f32)
        return rot_cos, rot_sin
