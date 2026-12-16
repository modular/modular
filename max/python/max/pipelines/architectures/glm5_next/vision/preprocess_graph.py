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
"""GLM-5.3-Flash video preprocessing as a CPU graph a serving engine runs.

The graph does for one temporal patch of a clip what
:class:`.video_processor.Glm5NextVideoProcessor` and the tokenizer's per-patch
split do: it resizes the patch's frames to the clip's content size with
Pillow's bicubic filter, bit for bit, zero-pads them up to the aligned canvas,
normalizes and patchifies them, and computes the tower's ``(h, w)`` patch
positions and the one attention segment a temporal patch is. The tower
encodes each temporal patch in its own pass, as a still whose two temporal
slots hold distinct frames. Images take :mod:`.preprocess`'s graph.

A clip's content size follows from the clip's sampled frame count, which a
temporal patch does not hold, so the engine passes it beside the canvas.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import Dim, DimLike
from max.nn import Module
from max.nn.legacy.graph_groups import VisionHostMax, VisionRows, VisionSegments
from max.tensor import Tensor

from .image_processor import Glm5NextPatchifier
from .preprocess import _broadcast_to, _resize_bicubic

__all__ = ["Glm5NextVideoPreprocess"]

_CHANNELS = 3
_LEVELS = 256


def _zeros(shape: list[Tensor], out_dims: list[DimLike]) -> Tensor:
    """Returns uint8 zeros of a runtime ``shape``, typed as ``out_dims``."""
    zero = F.constant(0, DType.uint8, CPU())
    return _broadcast_to(
        zero,
        F.concat([value.reshape([1]) for value in shape], axis=0),
        out_dims=out_dims,
    )


class _Glm5NextPreprocess(Module[..., OrderedDict[str, object]]):
    """Resizes, pads, normalizes and patchifies a temporal patch.

    Args:
        processor: The checkpoint's video processor, whose geometry,
            token floor and normalization the graph applies.
    """

    def __init__(self, processor: Glm5NextPatchifier) -> None:
        self.patch_size = processor.patch_size
        self.temporal_patch_size = processor.temporal_patch_size
        self.merge_size = processor.merge_size
        self.factor = processor.spatial_factor
        self.floor_pixels = (
            processor.temporal_patch_size
            * processor.spatial_factor**2
            * processor.min_image_tokens
        )
        # Each channel's 256 levels, rescaled in float64 and normalized in
        # float32 as the processor does, so a gather gives its values.
        levels = np.repeat(
            np.arange(_LEVELS, dtype=np.float32)[None, :], _CHANNELS, axis=0
        )
        processor.normalize(levels[None])
        self.levels = levels.reshape(-1)

    def _resize_and_pad(
        self, rgb: Tensor, content: Tensor, canvas: Tensor
    ) -> Tensor:
        """Resizes frames to ``content`` and zero-pads them up to ``canvas``.

        Args:
            rgb: ``uint8 [frames, 3, height, width]``.
            content: ``int64 [2]``, the size inside the canvas.
            canvas: ``int64 [2]``, the aligned canvas.

        Returns:
            ``uint8 [frames, 3, canvas_height, canvas_width]``, padded below
            and right, before normalizing, so a padded patch holds
            ``-mean / std``.
        """
        frames = rgb.shape[0]
        resized = _resize_bicubic(
            rgb,
            F.concat([F.shape_to_tensor([frames, _CHANNELS]), content], axis=0),
            antialias=True,
            out_dims=[frames, _CHANNELS, "content_height", "content_width"],
        )
        depth = F.shape_to_tensor([frames, _CHANNELS])
        rows, columns = content[0], content[1]
        padded = F.concat(
            [
                resized,
                _zeros(
                    [depth[0], depth[1], rows, canvas[1] - columns],
                    [frames, _CHANNELS, "content_height", "pad_width"],
                ),
            ],
            axis=3,
        )
        padded = F.rebind(
            padded,
            [frames, _CHANNELS, "content_height", "canvas_width"],
            message="the content must fit the canvas",
        )
        padded = F.concat(
            [
                padded,
                _zeros(
                    [depth[0], depth[1], canvas[0] - rows, canvas[1]],
                    [frames, _CHANNELS, "pad_height", "canvas_width"],
                ),
            ],
            axis=2,
        )
        padded = F.rebind(
            padded,
            [frames, _CHANNELS, "canvas_height", "canvas_width"],
            message="the content must fit the canvas",
        )
        canvas_height, canvas_width = (
            Dim(side) // self.factor * self.factor
            for side in ("canvas_height", "canvas_width")
        )
        return F.rebind(
            padded,
            [frames, _CHANNELS, canvas_height, canvas_width],
            message=f"the canvas sides must be multiples of {self.factor}",
        )

    def _normalize(self, padded: Tensor) -> Tensor:
        """Returns ``padded``'s pixels normalized to float32."""
        # A level's value in its channel's run of the table.
        offsets = F.constant(
            np.arange(_CHANNELS, dtype=np.int32).reshape(1, _CHANNELS, 1, 1)
            * _LEVELS,
            DType.int32,
            CPU(),
        )
        table = F.constant(self.levels, DType.float32, CPU())
        return F.gather(table, padded.cast(DType.int32) + offsets, axis=0)

    def _tower_inputs(self, normalized: Tensor) -> OrderedDict[str, object]:
        """Returns the tower's input tree for one temporal patch.

        Args:
            normalized: ``float32 [3, temporal_patch_size, height, width]``.
        """
        patch = self.patch_size
        merge = self.merge_size
        temporal = self.temporal_patch_size
        _, _, canvas_height, canvas_width = normalized.shape
        blocks_h = canvas_height // (patch * merge)
        blocks_w = canvas_width // (patch * merge)
        grid_h, grid_w = blocks_h * merge, blocks_w * merge
        seq = grid_h * grid_w
        # Rows run over merge blocks, then the patches within a block, so a
        # block's patches stay contiguous for the spatial merge.
        pixel_values = (
            normalized.reshape(
                [
                    _CHANNELS,
                    temporal,
                    blocks_h,
                    merge,
                    patch,
                    blocks_w,
                    merge,
                    patch,
                ]
            )
            .permute([2, 5, 3, 6, 0, 1, 4, 7])
            .reshape([seq, _CHANNELS * temporal * patch * patch])
        )

        merged: list[Dim | int] = [blocks_h, blocks_w, merge, merge]

        def ids(side: Dim, shape: list[Dim | int]) -> Tensor:
            # Each patch's row or column, laid out like the rows above.
            positions = F.range(0, side, 1, dtype=DType.int32, device=CPU())
            return _broadcast_to(positions.reshape(shape), merged)

        rot_pos_ids = F.stack(
            [
                ids(grid_h, [blocks_h, 1, merge, 1]),
                ids(grid_w, [1, blocks_w, 1, merge]),
            ],
            axis=-1,
        ).reshape([seq, 2])
        return OrderedDict(
            patches=VisionRows(
                pixel_values=(pixel_values,),
                rot_pos_ids=(rot_pos_ids,),
            ),
            segments=VisionSegments(
                input_row_offsets=(
                    F.shape_to_tensor([0, seq]).cast(DType.uint32),
                )
            ),
            segment_bound=VisionHostMax(
                max_seqlen=(F.shape_to_tensor([seq]).cast(DType.uint32),)
            ),
        )


class Glm5NextVideoPreprocess(_Glm5NextPreprocess):
    """Turns one temporal patch of a clip into the tower's inputs.

    Takes
    :func:`~max.nn.legacy.image_preprocess.video_preprocess_input_types` with
    ``temporal_patch_size`` frames and two sizes: the content size, then the
    aligned canvas, both the clip's. The content size depends on the clip's
    sampled frame count, which only the engine that sampled the clip knows.
    Returns the tower's input tree for the temporal patch, on the CPU.

    Args:
        processor: The checkpoint's video processor.
    """

    def forward(
        self, frames: Tensor, sizes: Tensor
    ) -> OrderedDict[str, object]:
        """Returns the tower's input tree for one temporal patch."""
        content, canvas = sizes[0], sizes[1]
        rgb = frames[:, :, :, :_CHANNELS].permute([0, 3, 1, 2])
        padded = self._resize_and_pad(rgb, content, canvas)
        # The patch rows take the channel before the frame.
        normalized = self._normalize(padded).permute([1, 0, 2, 3])
        return self._tower_inputs(normalized)
