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
"""The DeepSeek-V4.1 ``vision_preprocess`` graph: one image's encoder inputs.

A serving engine sizes each image itself
(:class:`~max._artifact.vision.DeepseekV41Letterbox`), decodes it to RGBA8
and runs this graph on the CPU with the padded size. The graph does what
:class:`~.image_processor.DeepseekV41ImageProcessor` and
:func:`~.vision_inputs.vision_inputs` do for one image: it drops the alpha,
as ``convert("RGB")`` does, letterboxes the image into the size as
``ImageOps.pad`` does with Pillow's BICUBIC and a gray fill, normalizes it
to bfloat16 patches, and builds the image's RoPE tables, attention segment,
aligner gather and span codes.

The RoPE tables are the float32 angles' correctly rounded cosine and sine,
as Mach's registry preprocessing computes them; numpy's float32 ``cos``,
which the MAX serving path uses, can be one ulp off.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import numpy.typing as npt
from max import functional as F
from max.driver import CPU, float32_to_bfloat16_as_uint16
from max.dtype import DType
from max.graph import ops
from max.nn import Module
from max.nn.legacy.graph_groups import (
    VisionHostMax,
    VisionRowIndex,
    VisionRows,
    VisionSegments,
)
from max.tensor import Tensor

from .image_processor import DeepseekV41ImageProcessor
from .vision_encoder import (
    SPAN_END,
    SPAN_IMAGE,
    SPAN_NEWLINE,
    SPAN_START,
    DeepseekV41VisionConfig,
)

_resize_bicubic = F.functional(ops.resize_bicubic)

PAD_LEVEL = 127
"""The letterbox fill of every channel (``image_processor._PAD_COLOR``)."""


def normalized_levels() -> npt.NDArray[np.float32]:
    """Returns each byte's ``(v / 255 - 0.5) / 0.5`` rounded to bfloat16.

    The values are exact in bfloat16, so the graph's cast keeps them.
    """
    levels = np.arange(256, dtype=np.float32) / np.float32(255)
    levels = (levels - np.float32(0.5)) / np.float32(0.5)
    bits = float32_to_bfloat16_as_uint16(levels).astype(np.uint32)
    return (bits << 16).view(np.float32)


def rope_position_tables(
    positions: int, rope_dim: int, theta: float
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Returns ``[positions, rope_dim // 2]`` cosine and sine tables.

    Row ``x`` holds the angles of patch row or column ``x``, computed in
    float32 as :func:`~.vision_inputs.rope_tables` computes them, then
    rounded correctly from float64.
    """
    exponents = np.arange(0, rope_dim, 2, dtype=np.float32) / np.float32(
        rope_dim
    )
    inv_freq = np.float32(1.0) / np.float32(theta) ** exponents
    angles = np.arange(positions, dtype=np.float32)[:, None] * inv_freq
    exact = angles.astype(np.float64)
    return np.cos(exact).astype(np.float32), np.sin(exact).astype(np.float32)


def _scalar(value: Tensor) -> Tensor:
    return value.reshape([])


class DeepseekV41ImagePreprocess(Module[..., OrderedDict[str, object]]):
    """Produces one image's DeepSeek-V4.1 vision encoder inputs on the CPU.

    The outputs are the encoder's input tree
    (:func:`~.vision_encoder.vision_input_types`) for the image alone.
    """

    def __init__(
        self,
        processor: DeepseekV41ImageProcessor,
        config: DeepseekV41VisionConfig,
    ) -> None:
        super().__init__()
        self.patch = processor.patch_size
        self.ratio = processor.downsample_ratio
        # No side of an image within the span cap is longer than this many
        # patches: a span takes at most `max_image_tokens - 3` merged cells
        # in a row.
        self.positions = self.ratio * processor.max_image_tokens
        self.levels = normalized_levels()
        self.rope_cos, self.rope_sin = rope_position_tables(
            self.positions, config.rope_dim, config.rope_theta
        )

    def forward(self, image: Tensor, size: Tensor) -> OrderedDict[str, object]:
        """Letterboxes and patchifies ``image``, and builds its host tables.

        Args:
            image: ``uint8 [1, height, width, 4]`` RGBA.
            size: ``int64 [2]``, the padded height and width, whole patches.

        Returns:
            The image's encoder inputs, grouped as the encoder takes them.
        """
        cpu = CPU()
        p, r = self.patch, self.ratio
        source = F.shape_to_tensor(image.shape[1:3]).cast(DType.int64)
        height, width = _scalar(source[0]), _scalar(source[1])
        target_h, target_w = _scalar(size[0]), _scalar(size[1])
        h64, w64 = height.cast(DType.float64), width.cast(DType.float64)
        th64, tw64 = target_h.cast(DType.float64), target_w.cast(DType.float64)

        # `ImageOps.contain`: fit the image inside the size, rounding the
        # fitted side half to even as Python's `round` does.
        ratio, target_ratio = w64 / h64, tw64 / th64
        fit_h = F.where(
            ratio > target_ratio,
            F.round(h64 / w64 * tw64).cast(DType.int64),
            target_h,
        )
        fit_w = F.where(
            ratio < target_ratio,
            F.round(w64 / h64 * th64).cast(DType.int64),
            target_w,
        )
        # A same-size resize is the identity, as Pillow's copy is.
        rgb = image[0, :, :, :3].permute([2, 0, 1]).unsqueeze(0)
        resized = _resize_bicubic(
            rgb,
            F.concat(
                [
                    F.constant([1, 3], DType.int64, cpu),
                    fit_h.reshape([1]),
                    fit_w.reshape([1]),
                ]
            ),
            antialias=True,
            out_dims=[1, 3, "dsv41_fit_height", "dsv41_fit_width"],
        )
        resized = resized[0].permute([1, 2, 0]).reshape([-1, 3])

        # `ImageOps.pad`: center the fitted image on the short side.
        wide = F.not_equal(fit_w, target_w)
        pad_x = F.where(
            wide,
            F.round((tw64 - fit_w.cast(DType.float64)) * 0.5).cast(DType.int64),
            0,
        )
        pad_y = F.where(
            F.equal(fit_w, target_w),
            F.round((th64 - fit_h.cast(DType.float64)) * 0.5).cast(DType.int64),
            0,
        )

        # Every pixel of each patch, patches in raster order.
        grid_h, grid_w = target_h // p, target_w // p
        rows = F.range(
            0, grid_h, 1, out_dim="dsv41_grid_height", dtype=DType.int64,
            device=cpu,
        )  # fmt: skip
        cols = F.range(
            0, grid_w, 1, out_dim="dsv41_grid_width", dtype=DType.int64,
            device=cpu,
        )  # fmt: skip
        inner = F.range(0, p, 1, dtype=DType.int64, device=cpu)
        gh, gw = rows.shape[0], cols.shape[0]
        y = (rows.reshape([gh, 1]) * p + inner).reshape([gh, 1, p, 1]) - pad_y
        x = (cols.reshape([gw, 1]) * p + inner).reshape([1, gw, 1, p]) - pad_x
        inside = (y >= 0) & (y < fit_h) & (x >= 0) & (x < fit_w)
        index = F.min(F.max(y, 0), fit_h - 1) * fit_w + F.min(
            F.max(x, 0), fit_w - 1
        )
        pixels = F.gather(resized, index, axis=0)
        pixels = F.where(inside.unsqueeze(-1), pixels, PAD_LEVEL)
        levels = F.gather(
            F.constant(self.levels, DType.float32, cpu),
            pixels.cast(DType.int32),
            axis=0,
        )
        count = gh * gw
        patches = (
            levels.permute([0, 1, 4, 2, 3])
            .reshape([count, 3 * p * p])
            .cast(DType.bfloat16)
        )

        # Each patch's angles: the first half by patch row, the rest by
        # patch column.
        last = self.positions - 1
        patch_rows = F.min(
            (rows.reshape([gh, 1]) + cols.reshape([1, gw]) * 0).reshape(
                [count]
            ),
            last,
        )
        patch_cols = F.min(
            (rows.reshape([gh, 1]) * 0 + cols.reshape([1, gw])).reshape(
                [count]
            ),
            last,
        )
        tables = []
        for table in (self.rope_cos, self.rope_sin):
            values = F.constant(table, DType.float32, cpu)
            tables.append(
                F.concat(
                    [
                        F.gather(values, patch_rows, axis=0),
                        F.gather(values, patch_cols, axis=0),
                    ],
                    axis=-1,
                )
            )
        rot_cos, rot_sin = tables

        # Each `r x r` aligner block's patches in reading order; the grid
        # padding reads row `count`, which packing makes the launch's zero
        # row.
        blocks_h = (grid_h + r - 1) // r
        blocks_w = (grid_w + r - 1) // r
        block_rows = F.range(
            0, blocks_h, 1, out_dim="dsv41_blocks_height", dtype=DType.int64,
            device=cpu,
        )  # fmt: skip
        block_cols = F.range(
            0, blocks_w, 1, out_dim="dsv41_blocks_width", dtype=DType.int64,
            device=cpu,
        )  # fmt: skip
        offset = F.range(0, r, 1, dtype=DType.int64, device=cpu)
        bh, bw = block_rows.shape[0], block_cols.shape[0]
        patch_y = block_rows.reshape([bh, 1, 1, 1]) * r + offset.reshape(
            [1, 1, r, 1]
        )
        patch_x = block_cols.reshape([1, bw, 1, 1]) * r + offset.reshape(
            [1, 1, 1, r]
        )
        n_patches = grid_h * grid_w
        aligner_index = F.where(
            (patch_y < grid_h) & (patch_x < grid_w),
            patch_y * grid_w + patch_x,
            n_patches,
        ).reshape([bh * bw * r * r])

        # `[start] + ([image] * blocks_w + [newline]) * blocks_h + [end]`.
        span_cols = F.range(
            0, blocks_w + 1, 1, out_dim="dsv41_span_width", dtype=DType.int64,
            device=cpu,
        )  # fmt: skip
        newline = F.equal(span_cols, blocks_w).cast(DType.int64)
        body = (SPAN_IMAGE + newline * (SPAN_NEWLINE - SPAN_IMAGE)).reshape(
            [1, -1]
        ) + block_rows.reshape([bh, 1]) * 0
        span_layout = F.concat(
            [
                F.constant([SPAN_START], DType.int64, cpu),
                body.reshape([-1]),
                F.constant([SPAN_END], DType.int64, cpu),
            ]
        )

        seqlen = n_patches.cast(DType.uint32)
        return OrderedDict(
            patches=VisionRows(
                patches=patches, rot_cos=rot_cos, rot_sin=rot_sin
            ),
            segments=VisionSegments(
                cu_seqlens=F.concat(
                    [F.constant([0], DType.uint32, cpu), seqlen.reshape([1])]
                )
            ),
            segment_bound=VisionHostMax(max_seqlen=seqlen),
            aligner=VisionRowIndex(aligner_index=aligner_index),
            span=VisionRows(span_layout=span_layout),
        )
