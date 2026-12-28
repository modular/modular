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
"""MiMo-V2 image preprocessing as a CPU graph a serving engine runs.

The graph does for one image what vLLM's MiMo processor does: it composites
transparency on white, resizes the image bilinearly in float32 without
antialiasing, normalizes it by the ImageNet mean and deviation, and
patchifies it. It then lays out the tower's rotary positions, column order
and segment bounds.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from max import functional as F
from max._artifact.vision import (
    ModalityLayout,
    PromptText,
    SmartResize,
    Span,
    TemplateMarkers,
    VisionMetadata,
)
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Dim, TensorValue, ops
from max.nn import Module
from max.nn.legacy.graph_groups import (
    VisionHostMax,
    VisionRows,
    VisionSegments,
    VisionSelfIndex,
)
from max.nn.legacy.image_preprocess import image_preprocess_input_types
from max.pipelines.lib.graph_specs import GraphSpec
from max.tensor import Tensor
from transformers.utils.hub import cached_file

from ..model_config import MiMoVisionConfig

__all__ = [
    "MiMoVisionPreprocess",
    "image_preprocess_spec",
    "load_preprocessor_config",
    "mimo_v2_vision_metadata",
]

_PREPROCESSOR_CONFIG_FILE = "preprocessor_config.json"


def resize_bilinear_to(
    frames: TensorValue, size: TensorValue, multiple: int
) -> TensorValue:
    """Resizes RGB frames as PyTorch's bilinear ``interpolate`` does.

    That is half-pixel sampling (``align_corners=False``) without
    antialiasing, in float32.

    Args:
        frames: float32 ``[frames, height, width, 3]``.
        size: ``int64 [2]``, the height and width to resize to. Each must be
            a multiple of ``multiple``, which the graph checks when it runs.
        multiple: What the resized sides are multiples of.

    Returns:
        float32 ``[frames, 3, height, width]``.
    """
    count = frames.shape[0]
    # The linear resize takes its size as dims, so a broadcast to the target
    # shape binds the runtime sides to dims first.
    target = ops.broadcast_to(
        ops.constant(0, DType.uint8, DeviceRef.CPU()),
        size,
        out_dims=["resized_height", "resized_width"],
    )
    height, width = target.shape
    resized = ops.resize_linear(
        frames.permute([0, 3, 1, 2]), [count, 3, height, width]
    )
    sides = (Dim(side) // multiple * multiple for side in (height, width))
    return resized.rebind(
        [count, 3, *sides],
        message=f"the resized sides must be multiples of {multiple}",
    )


_resize_bilinear_to = F.functional(resize_bilinear_to)


def load_preprocessor_config(
    model_path: str, revision: str | None = None
) -> Mapping[str, object]:
    """Reads ``preprocessor_config.json`` out of the checkpoint.

    Raises:
        OSError: If the checkpoint has no such file.
    """
    path = cached_file(model_path, _PREPROCESSOR_CONFIG_FILE, revision=revision)
    assert path is not None
    config = json.loads(Path(path).read_text())
    assert isinstance(config, dict)
    return config


def _int(processor: Mapping[str, object], key: str) -> int:
    value = processor[key]
    assert isinstance(value, int)
    return value


def _floats(processor: Mapping[str, object], key: str) -> list[float]:
    values = processor[key]
    assert isinstance(values, list)
    return [float(v) for v in values]


class MiMoVisionPreprocess(Module[..., OrderedDict[str, object]]):
    """Turns one RGBA8 image into tower inputs.

    Takes ``image_preprocess_input_types()``, the size being the
    ``smart_resize`` target. Returns the tower's input tree for the image,
    on the CPU.
    """

    def __init__(
        self,
        patch_size: int,
        temporal_patch_size: int,
        merge_size: int,
        image_mean: Sequence[float],
        image_std: Sequence[float],
    ) -> None:
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        # The processor normalizes 0-255 levels by the scaled mean and
        # deviation.
        scale = np.float64(255.0)
        self.mean = (np.asarray(image_mean) * scale).astype(np.float32)
        self.std = (np.asarray(image_std) * scale).astype(np.float32)

    def forward(self, image: Tensor, size: Tensor) -> OrderedDict[str, object]:
        """Returns the tower's input tree for one item."""
        patch = self.patch_size
        merge = self.merge_size
        temporal = self.temporal_patch_size
        cpu = CPU()

        # Pillow pastes on white through the alpha, rounding to nearest.
        pixels = image.cast(DType.float32)
        alpha = pixels[:, :, :, 3:]
        rgb = F.round(
            (pixels[:, :, :, :3] * alpha + 255.0 * (255.0 - alpha)) / 255.0
        )
        frames = _resize_bilinear_to(rgb, size.reshape([2]), patch * merge)
        mean = F.constant(self.mean.reshape([1, 3, 1, 1]), DType.float32, cpu)
        # The processor divides by the deviation in float32. The compiler
        # turns a division by a constant into a multiply by its reciprocal,
        # which rounds once more; a float64 quotient rounds to the float32
        # value of the true division (checked for every float32 numerator
        # below 256).
        std = F.constant(
            self.std.astype(np.float64).reshape([1, 3, 1, 1]),
            DType.float64,
            cpu,
        )
        centered = (frames - mean).cast(DType.float64)
        normalized = (centered / std).cast(DType.float32).permute([1, 0, 2, 3])

        channels, _, height, width = normalized.shape
        # A still image fills every frame of its temporal patch.
        normalized = F.broadcast_to(
            normalized, [channels, temporal, height, width]
        )
        blocks_h = height // (patch * merge)
        blocks_w = width // (patch * merge)
        grid_h, grid_w = blocks_h * merge, blocks_w * merge
        seq = grid_h * grid_w
        # Rows run over merge blocks, then the patches within a block, so a
        # block's patches stay contiguous for the patch merger.
        pixel_values = (
            normalized.reshape(
                [
                    channels,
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
            .reshape([seq, channels * temporal * patch * patch])
        )

        merged: list[Dim | int] = [blocks_h, blocks_w, merge, merge]

        def ids(side: Dim, shape: list[Dim | int]) -> Tensor:
            # Each patch's row or column, laid out like the rows above.
            positions = F.range(0, side, 1, dtype=DType.int32, device=cpu)
            return F.broadcast_to(positions.reshape(shape), merged)

        rot_pos_ids = F.stack(
            [
                ids(grid_h, [blocks_h, 1, merge, 1]),
                ids(grid_w, [1, blocks_w, 1, merge]),
            ],
            axis=-1,
        ).reshape([seq, 2])

        # The merge blocks column by column, each block's patches in order.
        blocks = blocks_h * blocks_w
        unit = merge * merge
        block_ids = (
            F.range(0, blocks, 1, dtype=DType.int64, device=cpu)
            .reshape([blocks_h, blocks_w])
            .permute([1, 0])
            .reshape([blocks, 1])
        )
        col_index = (
            block_ids * unit
            + F.range(0, unit, 1, dtype=DType.int64, device=cpu).reshape(
                [1, unit]
            )
        ).reshape([seq])

        max_grid_size = F.max(
            F.shape_to_tensor([grid_h]), F.shape_to_tensor([grid_w])
        )
        return OrderedDict(
            patches=VisionRows(
                pixel_values=(pixel_values,),
                rot_pos_ids=(rot_pos_ids,),
            ),
            grid_bound=VisionHostMax(
                max_grid_size=(max_grid_size.reshape([]).cast(DType.int32),)
            ),
            windows=VisionSelfIndex(col_index=(col_index,)),
            segments=VisionSegments(
                cu_seqlens=(F.shape_to_tensor([0, seq]).cast(DType.uint32),)
            ),
            segment_bound=VisionHostMax(
                max_seqlen=(F.shape_to_tensor([seq]).cast(DType.uint32),)
            ),
        )


def _preprocess(
    vision: MiMoVisionConfig, processor: Mapping[str, object]
) -> MiMoVisionPreprocess:
    """Returns the preprocessing module for a checkpoint's tower."""
    return MiMoVisionPreprocess(
        patch_size=vision.patch_size,
        temporal_patch_size=vision.temporal_patch_size,
        merge_size=vision.spatial_merge_size,
        image_mean=_floats(processor, "image_mean"),
        image_std=_floats(processor, "image_std"),
    )


def image_preprocess_spec(
    vision: MiMoVisionConfig, processor: Mapping[str, object]
) -> GraphSpec:
    """Returns the graph that preprocesses one image for the tower.

    Args:
        vision: The tower's geometry.
        processor: The checkpoint's ``preprocessor_config.json``.
    """
    return GraphSpec(
        _preprocess(vision, processor),
        "mimo_v2_vision_preprocess",
        image_preprocess_input_types(),
        weights={},
    )


def mimo_v2_vision_metadata(
    huggingface_config: Any, processor: Mapping[str, object]
) -> VisionMetadata | None:
    """Returns the media layout a MiMo-V2 checkpoint is served with.

    Returns ``None`` for a checkpoint without a tower. The chat template
    writes the vision start and end markers around each image's
    placeholder, so the spliced run is a bare placeholder run.
    """
    vision = getattr(huggingface_config, "vision_config", None)
    if not vision:
        return None
    return VisionMetadata.from_layouts(
        image=ModalityLayout(
            patch_size=vision["patch_size"],
            merge_size=vision["spatial_merge_size"],
            strategy=SmartResize(
                min_pixels=_int(processor, "min_pixels"),
                max_pixels=_int(processor, "max_pixels"),
            ),
            span=Span(huggingface_config.image_token_id),
            template_markers=TemplateMarkers(
                huggingface_config.vision_start_token_id,
                huggingface_config.vision_end_token_id,
            ),
        ),
        video=None,
        max_image_bytes=0,
        max_video_bytes=0,
        prompt=PromptText(),
    )
