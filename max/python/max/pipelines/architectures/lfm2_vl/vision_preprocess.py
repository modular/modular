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
"""LFM2-VL's image layout and CPU preprocessing graph, for a serving engine.

A serving engine lays each image out itself
(:class:`~max._artifact.vision.Lfm2VlTiles`), decodes it to RGBA8 and runs
this graph on the CPU. The graph does for one image what
``Lfm2VlImageProcessor`` and :class:`~.batch_processor.Lfm2VlBatchProcessor`
do: it composites the alpha on white, as MAX's tokenizer does, resizes a
split image to its tile grid and cuts the tiles, resizes the thumbnail (or a
small image's single run), normalizes every run to patch rows, and builds
the tower's position weights, tile offsets and 2x2 fold indices.

The resize is Pillow's uint8 bicubic. The reference resizes with
torchvision's uint8 bicubic, which can differ from it by one level on some
pixels of a downscaled image.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from max import functional as F
from max._artifact.vision import (
    Lfm2VlTiles,
    ModalityLayout,
    PromptText,
    Span,
    VisionMetadata,
)
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Dim, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.legacy.graph_groups import (
    VisionHostMax,
    VisionRowIndex,
    VisionRows,
    VisionSegments,
)
from max.nn.legacy.image_preprocess import composite_on_white
from max.pipelines.lib import PipelineConfig
from max.pipelines.lib.graph_specs import GraphSpec
from max.tensor import Tensor
from transformers import AutoTokenizer
from transformers.utils import cached_file

from .batch_processor import tile_position_weights
from .model_config import Lfm2VlConfig, max_images_per_request
from .position_tables import fold_blocks

IMAGE_START = "<|image_start|>"
IMAGE_END = "<|image_end|>"
IMAGE_THUMBNAIL = "<|img_thumbnail|>"


class TokenEncoder(Protocol):
    """The part of a Hugging Face tokenizer that resolves marker ids."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Returns ``text``'s token ids."""
        ...


def tile_marker(row: int, col: int) -> str:
    """Returns the marker string before the tile in ``row``, ``col`` (from 1)."""
    return f"<|img_row_{row}_col_{col}|>"


@dataclass(frozen=True)
class Lfm2VlProcessorConfig:
    """The ``Lfm2VlImageProcessor`` settings the layout and graph use.

    The defaults are the processor's class defaults, for tests; a
    checkpoint's settings come from :meth:`from_checkpoint_files`.
    """

    encoder_patch_size: int = 16
    downsample_factor: int = 2
    min_image_tokens: int = 64
    max_image_tokens: int = 256
    min_tiles: int = 2
    max_tiles: int = 10
    tile_size: int = 512
    max_pixels_tolerance: float = 2.0
    do_image_splitting: bool = True
    use_thumbnail: bool = True
    use_image_special_tokens: bool = True

    @classmethod
    def from_checkpoint_files(
        cls, image_processor: Mapping[str, object], config: object
    ) -> Lfm2VlProcessorConfig:
        """Reads the settings the reference processor is built with.

        ``AutoProcessor`` reads the ``image_processor`` section of
        ``processor_config.json``, so a value there wins. The checkpoint's
        ``config.json`` repeats the settings at its top level, and carries
        ``use_image_special_tokens``, which is the processor's own.

        Args:
            image_processor: The ``image_processor`` section of
                ``processor_config.json``, empty if the file is absent.
            config: The checkpoint's ``config.json``.

        Raises:
            ValueError: If neither file sets a field, so the layout would
                rest on a class default the checkpoint may not use.
        """

        def setting(name: str) -> object:
            if name in image_processor:
                return image_processor[name]
            if hasattr(config, name):
                return getattr(config, name)
            raise ValueError(
                f"the checkpoint sets no {name} in processor_config.json "
                "or config.json"
            )

        def count(name: str) -> int:
            value = setting(name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} is {value!r}, not an integer")
            return value

        def flag(name: str) -> bool:
            value = setting(name)
            if not isinstance(value, bool):
                raise ValueError(f"{name} is {value!r}, not a boolean")
            return value

        tolerance = setting("max_pixels_tolerance")
        if not isinstance(tolerance, (int, float)) or isinstance(
            tolerance, bool
        ):
            raise ValueError(
                f"max_pixels_tolerance is {tolerance!r}, not a number"
            )
        return cls(
            encoder_patch_size=count("encoder_patch_size"),
            downsample_factor=count("downsample_factor"),
            min_image_tokens=count("min_image_tokens"),
            max_image_tokens=count("max_image_tokens"),
            min_tiles=count("min_tiles"),
            max_tiles=count("max_tiles"),
            tile_size=count("tile_size"),
            max_pixels_tolerance=float(tolerance),
            do_image_splitting=flag("do_image_splitting"),
            use_thumbnail=flag("use_thumbnail"),
            use_image_special_tokens=flag("use_image_special_tokens"),
        )

    @classmethod
    def from_checkpoint(
        cls, model_path: str, revision: str | None, config: object
    ) -> Lfm2VlProcessorConfig:
        """Reads the settings of the checkpoint at ``model_path``."""
        path = cached_file(
            model_path,
            "processor_config.json",
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
        image_processor = (
            json.loads(Path(path).read_text()).get("image_processor", {})
            if path is not None
            else {}
        )
        return cls.from_checkpoint_files(image_processor, config)

    @property
    def factor(self) -> int:
        """The pixels per merged token's side."""
        return self.encoder_patch_size * self.downsample_factor

    @property
    def tiles(self) -> tuple[int, int]:
        """The ``(min_tiles, max_tiles)`` range; ``(1, 1)`` never splits."""
        if not self.do_image_splitting:
            return 1, 1
        return self.min_tiles, self.max_tiles

    @property
    def split_pixels(self) -> int:
        """The rounded area above which an image is split.

        ``_is_image_too_large`` compares an integer area with this float
        product, so its floor gives the same answer.
        """
        return math.floor(
            self.max_image_tokens * self.factor**2 * self.max_pixels_tolerance
        )


def _marker_table(
    tokenizer: TokenEncoder, max_tiles: int
) -> tuple[int, int, int, int, int]:
    """Returns the begin, end, thumbnail, tile base and stride marker ids.

    Raises:
        ValueError: If a marker is unknown, or the tile markers are not the
            contiguous ``row * stride + col`` table Mach indexes.
    """

    def token(text: str) -> int:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text} is not one token: {ids}")
        return int(ids[0])

    base = token(tile_marker(1, 1))
    stride = token(tile_marker(2, 1)) - base if max_tiles > 1 else 1
    for row in range(1, max_tiles + 1):
        for col in range(1, max_tiles + 1):
            expected = base + (row - 1) * stride + (col - 1)
            if token(tile_marker(row, col)) != expected:
                raise ValueError(
                    f"{tile_marker(row, col)} is not token {expected}: the "
                    "tile markers are not a contiguous table"
                )
    return (
        token(IMAGE_START),
        token(IMAGE_END),
        token(IMAGE_THUMBNAIL),
        base,
        stride,
    )


def _check_geometry(
    processor: Lfm2VlProcessorConfig, config: Lfm2VlConfig
) -> None:
    # The layout and the resize read the processor's sizes, while the tower,
    # the batch processor and the position grid read config.json's. The
    # preprocessing graph also hard-codes a 2x2 fold. A mismatch still
    # compiles and serves the wrong layout, so refuse it at export.
    if processor.encoder_patch_size != config.patch_size:
        raise ValueError(
            f"processor encoder_patch_size {processor.encoder_patch_size} is "
            f"not the tower's patch_size {config.patch_size}"
        )
    if processor.downsample_factor != config.downsample_factor:
        raise ValueError(
            f"processor downsample_factor {processor.downsample_factor} is "
            f"not the tower's downsample_factor {config.downsample_factor}"
        )
    if processor.downsample_factor != 2:
        raise ValueError(
            f"downsample_factor {processor.downsample_factor} is not 2, the "
            "fold the preprocessing graph implements"
        )
    factor = processor.encoder_patch_size * processor.downsample_factor
    if processor.tile_size <= 0 or processor.tile_size % factor != 0:
        raise ValueError(
            f"tile_size {processor.tile_size} is not a positive multiple of "
            f"{factor}, one merged token's side"
        )


def lfm2_vl_vision_metadata(
    processor: Lfm2VlProcessorConfig,
    config: Lfm2VlConfig,
    tokenizer: TokenEncoder,
    max_images: int,
) -> VisionMetadata:
    """Returns the image layout an LFM2-VL checkpoint is served with.

    Args:
        processor: The checkpoint's processor settings.
        config: The config the vision tower is built with.
        tokenizer: The checkpoint's tokenizer, which resolves the markers.
        max_images: The deployment's per-request image cap.

    Raises:
        ValueError: If the processor writes no image markers or no
            thumbnail, which the span Mach builds assumes, or its markers
            are not one contiguous table; or if its patch size,
            downsample factor or tile size disagree with the tower's config
            or the graph's fixed 2x2 fold.
    """
    _check_geometry(processor, config)
    if not processor.use_image_special_tokens:
        raise ValueError(
            "use_image_special_tokens is false: the span carries no tile "
            "markers, which Mach's LFM2-VL layout writes"
        )
    min_tiles, max_tiles = processor.tiles
    if max_tiles > 1 and not processor.use_thumbnail:
        raise ValueError(
            "use_thumbnail is false: Mach's LFM2-VL layout always ends a "
            "split image with its thumbnail"
        )
    begin, end, thumbnail, base, stride = _marker_table(tokenizer, max_tiles)
    return VisionMetadata.from_layouts(
        image=ModalityLayout(
            patch_size=processor.encoder_patch_size,
            merge_size=processor.downsample_factor,
            strategy=Lfm2VlTiles(
                min_image_tokens=processor.min_image_tokens,
                max_image_tokens=processor.max_image_tokens,
                split_pixels=processor.split_pixels,
                min_tiles=min_tiles,
                max_tiles=max_tiles,
                tile_size=processor.tile_size,
                tile_marker_base=base,
                tile_marker_stride=stride,
                thumbnail_marker=thumbnail,
            ),
            span=Span(config.image_token_id, begin, end),
        ),
        video=None,
        max_image_bytes=0,
        max_video_bytes=0,
        prompt=PromptText(),
        max_images_per_request=max_images,
    )


def image_preprocess_input_types() -> list[TensorType]:
    """Returns the graph's inputs: the image and its layout.

    They are the decoded image, ``uint8 [1, image_height, image_width, 4]``
    RGBA, and ``int64 [4]``: the thumbnail's (or single run's) height and
    width, then the tile rows and columns, both ``0`` for an unsplit image.
    """
    cpu = DeviceRef.CPU()
    return [
        TensorType(
            DType.uint8, [1, "image_height", "image_width", 4], device=cpu
        ),
        TensorType(DType.int64, [4], device=cpu),
    ]


def _resize(
    image: TensorValue, size: TensorValue, name: str, multiple: int
) -> TensorValue:
    """Pillow's antialiased uint8 bicubic resize of ``[1, h, w, 3]`` to ``size``.

    Returns ``[1, 3, height, width]``, each side a multiple of ``multiple``.
    Each call names its own output dims, so two resizes of one graph keep
    distinct sizes.
    """
    resized = ops.resize_bicubic(
        image.permute([0, 3, 1, 2]),
        ops.concat([ops.constant([1, 3], DType.int64, DeviceRef.CPU()), size]),
        antialias=True,
        out_dims=[1, 3, f"{name}_height", f"{name}_width"],
    )
    height, width = (
        Dim(f"{name}_{side}") // multiple * multiple
        for side in ("height", "width")
    )
    return resized.rebind(
        [1, 3, height, width],
        message=f"the resized sides must be multiples of {multiple}",
    )


_composite_on_white = F.functional(composite_on_white)
_resize_f = F.functional(_resize)


def _arange(size: Dim | int) -> Tensor:
    return F.range(0, size, 1, dtype=DType.int64, device=CPU())


def _scalar(dim: Dim) -> Tensor:
    return F.shape_to_tensor([dim]).reshape([])


class Lfm2VlImagePreprocess(Module[..., OrderedDict[str, object]]):
    """Turns one RGBA8 image into the LFM2-VL tower's inputs.

    The outputs are the tower's input tree
    (:meth:`~.vision.tower.Lfm2VlVision.input_types`) for the image alone:
    every tile's patch rows in row-major order, then the thumbnail's, as
    the span's placeholders run.
    """

    def __init__(
        self, processor: Lfm2VlProcessorConfig, position_grid: int
    ) -> None:
        super().__init__()
        self.patch = processor.encoder_patch_size
        self.factor = processor.factor
        self.tile = processor.tile_size
        self.source = position_grid
        # Each of the 256 levels normalized as the processor's fused
        # rescale and normalize does: mean and std scaled by 255, in float32.
        scale = np.float32(255.0)
        levels = np.arange(256, dtype=np.float32)
        self.levels = (levels - np.float32(0.5) * scale) / (
            np.float32(0.5) * scale
        )
        # Every tile has the same grid, so its tables are constants.
        side = self.tile // self.patch
        self.tile_patches = side * side
        self.tile_pos = tile_position_weights(side, side, self.source).astype(
            np.float32
        )
        self.tile_fold = fold_blocks(side, side)

    def _patch_rows(self, pixels: Tensor, rows: Dim, cols: Dim) -> Tensor:
        """``[1, 3, rows * p, cols * p]`` uint8 to normalized patch rows."""
        p = self.patch
        level = pixels.reshape([3, rows * p, cols * p]).cast(DType.int64)
        normalized = F.gather(
            F.constant(self.levels, DType.float32, CPU()), level, axis=0
        )
        # Each patch is its pixels' (y, x, channel), as the processor's
        # `convert_image_to_patches` orders them.
        return (
            normalized.reshape([3, rows, p, cols, p])
            .permute([1, 3, 2, 4, 0])
            .reshape([rows * cols, 3 * p * p])
        )

    def forward(self, image: Tensor, size: Tensor) -> OrderedDict[str, object]:
        """Returns the tower's input tree for one image."""
        cpu = CPU()
        p, tile = self.patch, self.tile
        rgb = _composite_on_white(image)
        tile_rows, tile_cols = size[2].reshape([]), size[3].reshape([])
        count = tile_rows * tile_cols

        # The tile canvas. An unsplit image resizes to one tile it then
        # drops, so the graph has one shape for both.
        canvas_size = (
            F.concat(
                [
                    F.max(tile_rows, 1).reshape([1]),
                    F.max(tile_cols, 1).reshape([1]),
                ]
            )
            * tile
        )
        canvas = _resize_f(rgb, canvas_size, "lfm2_canvas", tile)
        _, _, canvas_h, canvas_w = canvas.shape
        grid_r, grid_c = canvas_h // tile, canvas_w // tile
        side = tile // p
        level = canvas.reshape([3, canvas_h, canvas_w]).cast(DType.int64)
        normalized = F.gather(
            F.constant(self.levels, DType.float32, cpu), level, axis=0
        )
        all_tiles = (
            normalized.reshape([3, grid_r, side, p, grid_c, side, p])
            .permute([1, 4, 2, 5, 3, 6, 0])
            .reshape([grid_r * grid_c * self.tile_patches, 3 * p * p])
        )
        kept = F.range(
            0,
            count * self.tile_patches,
            1,
            out_dim="lfm2_tile_patches",
            dtype=DType.int64,
            device=cpu,
        )
        tile_pixels = F.gather(all_tiles, kept, axis=0)
        within = kept % self.tile_patches
        tile_pos = F.gather(
            F.constant(self.tile_pos, DType.float32, cpu), within, axis=0
        )
        tokens_per_tile = self.tile_patches // 4
        kept_tokens = F.range(
            0,
            count * tokens_per_tile,
            1,
            out_dim="lfm2_tile_tokens",
            dtype=DType.int64,
            device=cpu,
        )
        tile_fold = F.gather(
            F.constant(self.tile_fold, DType.int64, cpu),
            kept_tokens % tokens_per_tile,
            axis=0,
        ) + (kept_tokens // tokens_per_tile * self.tile_patches).reshape(
            [-1, 1]
        )

        # The thumbnail, or the single run.
        thumb = _resize_f(rgb, size[0:2], "lfm2_thumb", self.factor)
        _, _, thumb_h, thumb_w = thumb.shape
        rows, cols = thumb_h // p, thumb_w // p
        thumb_pixels = self._patch_rows(thumb, rows, cols)
        thumb_patches = rows * cols
        source = self.source

        def axis(grid: Dim) -> Tensor:
            # Mirrors `batch_processor.upsample_bilinear2d_aa_weights` in
            # float64, in its operation order.
            scale = float(source) / _scalar(grid).cast(DType.float64)
            support = F.max(scale, 1.0)
            invscale = 1.0 / support
            center = scale * (_arange(grid).cast(DType.float64) + 0.5)
            center = center.reshape([grid, 1])
            lo = F.max(F.trunc(center - support + 0.5), 0.0)
            hi = F.min(F.trunc(center + support + 0.5), float(source))
            j = _arange(source).cast(DType.float64).reshape([1, source])
            taps = F.max(1.0 - F.abs((j - center + 0.5) * invscale), 0.0)
            taps = F.where((j >= lo) & (j < hi), taps, 0.0)
            return taps / F.sum(taps, axis=1)

        wy, wx = axis(rows), axis(cols)
        thumb_pos = (
            (
                wy.reshape([rows, 1, source, 1])
                * wx.reshape([1, cols, 1, source])
            )
            .reshape([thumb_patches, source * source])
            .cast(DType.float32)
        )

        # The thumbnail's 2x2 fold, past every tile's patches.
        blocks_h, blocks_w = rows // 2, cols // 2
        block_plane: list[Dim | int] = [blocks_h, blocks_w]
        top = F.broadcast_to(
            (_arange(blocks_h) * 2 * _scalar(cols)).reshape([blocks_h, 1]),
            block_plane,
        ) + F.broadcast_to(
            (_arange(blocks_w) * 2).reshape([1, blocks_w]), block_plane
        )
        dy, dx = np.divmod(np.arange(4), 2)
        window = F.constant(dy, DType.int64, cpu) * _scalar(cols) + F.constant(
            dx, DType.int64, cpu
        )
        tile_total = count * self.tile_patches
        thumb_fold = (
            top.reshape([blocks_h * blocks_w, 1])
            + window.reshape([1, 4])
            + tile_total
        )

        # One segment per tile, then the thumbnail's.
        offsets = F.concat(
            [
                F.range(
                    0,
                    count + 1,
                    1,
                    out_dim="lfm2_tile_offsets",
                    dtype=DType.int64,
                    device=cpu,
                )
                * self.tile_patches,
                (tile_total + _scalar(thumb_patches)).reshape([1]),
            ]
        )
        longest = F.max(
            F.min(count, 1) * self.tile_patches, _scalar(thumb_patches)
        )
        return OrderedDict(
            patches=VisionRows(
                pixel_values=F.concat([tile_pixels, thumb_pixels]),
                pos_weights=F.concat([tile_pos, thumb_pos]),
            ),
            segments=VisionSegments(tile_offsets=offsets.cast(DType.uint32)),
            segment_bound=VisionHostMax(
                max_tile_len=longest.reshape([1]).cast(DType.uint32)
            ),
            fold=VisionRowIndex(
                block_gather=F.concat([tile_fold, thumb_fold]).cast(
                    DType.uint32
                )
            ),
        )


def lfm2_vl_vision_preprocess_spec(
    processor: Lfm2VlProcessorConfig, position_grid: int
) -> GraphSpec:
    """Returns the graph that preprocesses one image for the tower.

    Args:
        processor: The checkpoint's processor settings.
        position_grid: The side of the tower's learned position table.
    """
    return GraphSpec(
        Lfm2VlImagePreprocess(processor, position_grid),
        "lfm2_vl_vision_preprocess",
        image_preprocess_input_types(),
        weights={},
    )


def _checkpoint_processor(
    pipeline_config: PipelineConfig,
) -> Lfm2VlProcessorConfig:
    model = pipeline_config.model
    return Lfm2VlProcessorConfig.from_checkpoint(
        model.model_path,
        model.huggingface_model_revision,
        model.huggingface_config,
    )


def checkpoint_vision_metadata(
    pipeline_config: PipelineConfig, config: Lfm2VlConfig
) -> VisionMetadata:
    """Returns the image layout of the checkpoint the pipeline serves."""
    model = pipeline_config.model
    tokenizer = AutoTokenizer.from_pretrained(
        model.model_path,
        revision=model.huggingface_model_revision,
        trust_remote_code=model.trust_remote_code,
    )
    return lfm2_vl_vision_metadata(
        _checkpoint_processor(pipeline_config),
        config,
        tokenizer,
        max_images_per_request(pipeline_config),
    )


def checkpoint_vision_preprocess_spec(
    pipeline_config: PipelineConfig, config: Lfm2VlConfig
) -> GraphSpec:
    """Returns the preprocessing graph of the checkpoint the pipeline serves."""
    return lfm2_vl_vision_preprocess_spec(
        _checkpoint_processor(pipeline_config), config.vision_position_grid
    )
