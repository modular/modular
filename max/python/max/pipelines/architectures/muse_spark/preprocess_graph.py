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
from max.dtype import DType
from max.graph import DeviceRef, Dim, TensorValue, ops
from max.pipelines.architectures.muse_glimmer.image_processor import (
    MuseGlimmerImageProcessor,
)
from max.pipelines.architectures.muse_glimmer.model_config import (
    MuseGlimmerVisionConfig,
)
from max.pipelines.architectures.muse_glimmer.preprocess_graph import (
    MuseGlimmerImagePreprocess,
)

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
        h: TensorValue,
        w: TensorValue,
        rows: TensorValue,
        cols: TensorValue,
    ) -> tuple[TensorValue, TensorValue]:
        """Reads the position table on the transposed grid.

        The reference resamples at ``(w, h)``: patch ``(h, w)`` reads the
        table with each axis's taps and extents swapped.
        """
        return super().taps_stage(width, height, w, h, cols, rows)

    def rotary_stage(
        self, row: TensorValue, col: TensorValue, seq: Dim
    ) -> tuple[TensorValue, TensorValue]:
        """Computes the rotary angles in float32, as the reference does."""
        cpu = DeviceRef.CPU()
        f32 = DType.float32

        positions = ops.stack([col + 1, row + 1], axis=1).cast(f32)
        inv_freq = ops.constant(self.inv_freq, f32, cpu)
        angles = (
            positions.reshape([seq, 2, 1]) * inv_freq.reshape([1, 1, -1])
        ).reshape([seq, -1])
        angles = ops.concat([angles, angles], axis=1).cast(DType.float64)
        rot_cos = ops.cos(angles).cast(f32)
        rot_sin = ops.sin(angles).cast(f32)
        return rot_cos, rot_sin
