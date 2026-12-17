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
"""The ``vision`` component of a model artifact.

It holds what a serving engine needs, beside the vision graph, to lay out a
model's images and video and splice them into its prompt.
The component is one file, ``vision_config.json``, of plain layout config that
names no model, so a serving engine and its router size media and build
prompts from the file alone.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar, TypeAlias

from typing_extensions import Self

from .value_types import (
    ArtifactFile,
    ArtifactType,
    JsonValue,
    decode_field,
    expect,
)

VISION_CONFIG_FILE_NAME = "vision_config.json"

# Mach's `multimodal::layout::MAX_IMAGE_PIXELS`: the most pixels an image may
# decode to.
_MAX_IMAGE_PIXELS = 64 * 1024 * 1024
# Mirrors `MAX_LFM2_VL_TILES` in
# `max/mach/crates/multimodal/src/vision_config.rs`.
_MAX_LFM2_VL_TILES = 64

# TODO(DISTINF-523): The resize rules are a closed set, mirrored in
# Mach's `multimodal::ResizeStrategy`; a model that sizes media by another rule
# needs a new variant on both sides.


@dataclass(frozen=True)
class SmartResize:
    """Resizes to multiples of the merged patch within a pixel-area budget.

    Args:
        min_pixels: The smallest resized area.
        max_pixels: The largest resized area.
        min_short_side_pixel: The smallest resized short side, or ``0`` for
            none.
        default_max_long_side_pixel: The long-side cap when a request gives
            none, or ``0`` to bound the area alone.
        newline_per_row: Whether each merged row ends with one more
            placeholder, the projector's newline row, for
            ``rows * (cols + 1)`` placeholders.
    """

    rule: ClassVar[str] = "smart_resize"
    min_pixels: int
    max_pixels: int
    min_short_side_pixel: int = 0
    default_max_long_side_pixel: int = 0
    newline_per_row: bool = False


@dataclass(frozen=True)
class KimiK3NavitResize:
    """Shrinks by a floor-patch budget, then pads to merged patches.

    The budget applies before padding. The resulting token count can exceed
    ``in_patch_limit / merge_size**2``.

    Args:
        in_patch_limit: The floor-patch count used to choose the content scale.
        patch_limit_on_one_side: The maximum padded patch-grid side.
    """

    rule: ClassVar[str] = "kimi_k3_navit"
    in_patch_limit: int
    patch_limit_on_one_side: int

    def __post_init__(self) -> None:
        if not _is_int_in(self.in_patch_limit, 1, 2**32 - 1):
            raise ValueError("in_patch_limit must be a positive uint32")
        if not _is_int_in(self.patch_limit_on_one_side, 1, 2**16 - 1):
            raise ValueError(
                "patch_limit_on_one_side must be a positive uint16"
            )


@dataclass(frozen=True)
class AspectRatioPreserving:
    """Resizes keeping the aspect ratio, within a patch-count budget.

    Args:
        max_patches: The most patches a resized item may have.
    """

    rule: ClassVar[str] = "aspect_ratio_preserving"
    max_patches: int


@dataclass(frozen=True)
class VideoSmartResize:
    """Resizes a clip's frames so the whole clip fits one pixel budget.

    The budget bounds the clip's frames times their area.

    Args:
        temporal_patch_size: How many frames one patch spans.
        min_pixels: The smallest resized clip volume.
        max_pixels: The largest resized clip volume.
    """

    rule: ClassVar[str] = "video_smart_resize"
    temporal_patch_size: int
    min_pixels: int
    max_pixels: int


@dataclass(frozen=True)
class InklingPatchRows:
    """Grows the long edge without shrinking and pads to whole patch rows.

    Args:
        max_upscale: The largest factor by which either side grows.
        upscale_long_edge: The long edge up to which images grow.
    """

    rule: ClassVar[str] = "inkling_patch_rows"
    max_upscale: int = 2
    upscale_long_edge: int = 2048


@dataclass(frozen=True)
class MuseSmartResize:
    """Picks the merged-patch grid nearest the aspect ratio within a token cap.

    The ideal grid, in merged patches, shrinks to the cap, and of the floor
    and ceiling of each side the grid whose aspect ratio is nearest the
    item's wins. Unlike :class:`SmartResize`, it bounds merged tokens, not
    pixels.

    Args:
        max_tokens: The most merged tokens an item may have.
    """

    rule: ClassVar[str] = "muse_smart_resize"
    max_tokens: int


@dataclass(frozen=True)
class Glm5NextSmartResize:
    """Aligns the canvas up to the merged patch within a decoder-token budget.

    GLM-5.3-Flash's ``smart_resize``: both raw sides align up to
    ``patch_size * merge_size``, a canvas under ``min_tokens`` scales up, and
    one over ``max_tokens`` takes the tallest content height whose aligned
    canvas fits. The budget counts a still image as ``temporal_patch_size``
    frames, each token covering ``temporal_patch_size * (patch * merge)**2``
    pixels. The content is resized to fit inside the canvas, never upscaled
    once it is over the token floor, and the rest of the canvas is zero
    padding.

    Args:
        temporal_patch_size: The frames one temporal patch spans; a still
            image is replicated to fill it.
        min_tokens: The fewest decoder tokens an item may produce.
        max_tokens: The most decoder tokens an item may produce.
        max_entry_tokens: Video only, ``0`` for none: the most decoder tokens
            one temporal patch may span.

    Raises:
        ValueError: If a field is not an integer Mach reads as ``u32``, or
            ``min_tokens`` is over ``max_tokens``.
    """

    rule: ClassVar[str] = "glm5_next_smart_resize"
    temporal_patch_size: int
    min_tokens: int
    max_tokens: int
    max_entry_tokens: int = 0

    def __post_init__(self) -> None:
        for name in (
            "temporal_patch_size",
            "min_tokens",
            "max_tokens",
            "max_entry_tokens",
        ):
            value = getattr(self, name)
            low = 0 if name == "max_entry_tokens" else 1
            if not _is_int_in(value, low, 2**32 - 1):
                raise ValueError(
                    f"{name} {value!r} is not an integer from {low} to 2**32 - 1"
                )
        if self.min_tokens > self.max_tokens:
            raise ValueError(
                f"min_tokens {self.min_tokens} is over max_tokens "
                f"{self.max_tokens}"
            )


@dataclass(frozen=True)
class DeepseekV41Letterbox:
    """Grows small images, then letterboxes them into a span budget.

    An image smaller than ``min_pixels`` grows to that area, and each side
    rounds up to whole patches. If the span then has more than
    ``max_span_tokens`` positions, the target shrinks to the largest
    aspect-preserving size whose span fits. A strip too thin for one merged
    cell across at that cap gets a target one merged cell across, as long as
    the cap allows. The image is fitted into the target with a bicubic
    resize, centered with Python's half-to-even rounding, and padded with
    gray ``(127, 127, 127)``, so it is not stretched.

    The span is not one position per merged patch: each merged row ends
    with a newline position, and a start and an end position frame the
    rows, ``ceil(h / merge) * (ceil(w / merge) + 1) + 2`` positions in all.

    Args:
        min_pixels: The smallest source area; a smaller image grows to it.
        max_span_tokens: The most span positions one image may take, the
            start, newline and end positions included.

    Raises:
        ValueError: If ``min_pixels`` is not an integer from 0 to the 64
            Mi-pixel image cap, or ``max_span_tokens`` is not an integer from
            4, the positions of one merged cell, to ``2**32 - 1``. Mach
            refuses a ``vision_config.json`` with any other value.
    """

    rule: ClassVar[str] = "deepseek_v41_letterbox"
    min_pixels: int
    max_span_tokens: int

    def __post_init__(self) -> None:
        # Mach reads `min_pixels` as u64 and `max_span_tokens` as u32.
        if not _is_int_in(self.min_pixels, 0, _MAX_IMAGE_PIXELS):
            raise ValueError(
                f"min_pixels {self.min_pixels!r} is not an integer from 0 to "
                f"the {_MAX_IMAGE_PIXELS}-pixel image cap"
            )
        if not _is_int_in(self.max_span_tokens, 4, 2**32 - 1):
            raise ValueError(
                f"max_span_tokens {self.max_span_tokens!r} is not an integer "
                "from 4, the span of one merged cell, to 2**32 - 1"
            )


def _is_int_in(value: object, low: int, high: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and low <= value <= high
    )


@dataclass(frozen=True)
class Inkling2Blocks:
    """Pads to whole blocks of ``patch_size * merge_size`` without resizing.

    The image keeps its pixels and grows at the bottom and right to the next
    whole block; each block is one embedding row.
    """

    rule: ClassVar[str] = "inkling2_blocks"


@dataclass(frozen=True)
class Lfm2VlTiles:
    """Splits a large image into square tiles plus a thumbnail (LFM2-VL).

    The thumbnail, or a small image's single run, rounds each side to
    ``patch_size * merge_size`` and clamps its area between
    ``min_image_tokens`` and ``max_image_tokens`` merged tokens. An image is
    split when its rounded area passes ``split_pixels`` and ``max_tiles`` is
    over one; the grid is the ``min_tiles..=max_tiles`` aspect ratio nearest
    the image's. A split image's span puts a marker token before each tile's
    run and before the thumbnail's.

    Args:
        min_image_tokens: The fewest merged tokens of the thumbnail or
            single run.
        max_image_tokens: The most merged tokens of the thumbnail or single
            run.
        split_pixels: The rounded area above which an image is split.
        min_tiles: The fewest tiles of a split image's grid.
        max_tiles: The most tiles of a split image's grid.
        tile_size: A tile's side in pixels.
        tile_marker_base: The marker before the tile in row 1, column 1.
            Row ``r``, column ``c`` (both from 1) takes
            ``tile_marker_base + (r - 1) * tile_marker_stride + (c - 1)``.
        tile_marker_stride: How many columns the marker table holds per row.
        thumbnail_marker: The marker before the thumbnail's run.

    Raises:
        ValueError: If a field is not an integer in the width Mach reads it
            as (``split_pixels`` u64, the markers i32, the rest u32), the
            token or tile range is empty, the tile range allows a 1x1 split,
            ``max_tiles`` is over 64, or the marker table is narrower than
            ``max_tiles`` columns or runs past a non-negative i32. Mach
            refuses a ``vision_config.json`` with any of these.
    """

    rule: ClassVar[str] = "lfm2_vl_tiles"
    min_image_tokens: int
    max_image_tokens: int
    split_pixels: int
    min_tiles: int
    max_tiles: int
    tile_size: int
    tile_marker_base: int
    tile_marker_stride: int
    thumbnail_marker: int

    def __post_init__(self) -> None:
        widths = {
            "min_image_tokens": (0, 2**32 - 1),
            "max_image_tokens": (1, 2**32 - 1),
            "split_pixels": (0, 2**64 - 1),
            "min_tiles": (1, 2**32 - 1),
            "max_tiles": (1, _MAX_LFM2_VL_TILES),
            "tile_size": (1, 2**32 - 1),
            "tile_marker_base": (0, 2**31 - 1),
            "tile_marker_stride": (0, 2**32 - 1),
            "thumbnail_marker": (0, 2**31 - 1),
        }
        for name, (low, high) in widths.items():
            value = getattr(self, name)
            if not _is_int_in(value, low, high):
                raise ValueError(
                    f"{name} {value!r} is not an integer from {low} to {high}"
                )
        if self.min_image_tokens > self.max_image_tokens:
            raise ValueError(
                f"image token range {self.min_image_tokens}.."
                f"{self.max_image_tokens} is empty"
            )
        if self.min_tiles > self.max_tiles:
            raise ValueError(
                f"tile range {self.min_tiles}..{self.max_tiles} is empty"
            )
        # The reference sizes a 1x1 split's span from the thumbnail but fills
        # it with a whole tile, so Mach has no layout for it.
        if self.min_tiles == 1 and self.max_tiles > 1:
            raise ValueError(
                f"tile range {self.min_tiles}..{self.max_tiles} allows a 1x1 "
                "split"
            )
        if self.tile_marker_stride < self.max_tiles:
            raise ValueError(
                f"tile_marker_stride {self.tile_marker_stride} is narrower "
                f"than {self.max_tiles} columns"
            )
        last = self.max_tiles - 1
        last_marker = self.tile_marker_base + last * self.tile_marker_stride
        if last_marker + last >= 2**31:
            raise ValueError(
                f"tile markers from {self.tile_marker_base} run past i32"
            )


ResizeStrategy: TypeAlias = (
    SmartResize
    | AspectRatioPreserving
    | KimiK3NavitResize
    | VideoSmartResize
    | InklingPatchRows
    | MuseSmartResize
    | Glm5NextSmartResize
    | DeepseekV41Letterbox
    | Inkling2Blocks
    | Lfm2VlTiles
)


@dataclass(frozen=True)
class PerFrame:
    """Lays a clip out as independent frames, each sized like an image."""

    mode: ClassVar[str] = "per_frame"


@dataclass(frozen=True)
class PerClip:
    """Lays a clip out as one unit, sized by its frame count too."""

    mode: ClassVar[str] = "per_clip"


@dataclass(frozen=True)
class PerSegmentedClip:
    """Lays a clip out as segments of temporal patch groups.

    Args:
        temporal_patch_size: How many frames one temporal patch group spans.
        groups_per_segment: The most groups one segment holds.
    """

    mode: ClassVar[str] = "per_segmented_clip"
    temporal_patch_size: int
    groups_per_segment: int


@dataclass(frozen=True)
class PerTemporalPatch:
    """Lays a clip out as one canvas whose temporal patches are its units.

    Each temporal patch is its own encoder item and prompt run, with its
    timestamp label after the run.
    """

    mode: ClassVar[str] = "per_temporal_patch"


VideoLayout: TypeAlias = (
    PerFrame | PerClip | PerSegmentedClip | PerTemporalPatch
)


@dataclass(frozen=True)
class Span:
    """The token ids of the run spliced into the prompt for one item.

    Args:
        image_token_id: The placeholder repeated once per embedding row.
        begin_marker: The token before the run, or ``None`` for none.
        end_marker: The token after the run, or ``None`` for none.
    """

    image_token_id: int
    begin_marker: int | None = None
    end_marker: int | None = None


@dataclass(frozen=True)
class TemplateMarkers:
    """The markers a chat template writes as text around an item's placeholder.

    They sit outside the spliced run.

    Args:
        begin: The marker before the placeholder.
        end: The marker after the placeholder.
    """

    begin: int
    end: int


@dataclass(frozen=True)
class ModalityLayout:
    """How one modality's items are sized and spliced into the prompt.

    Args:
        patch_size: The vision tower's patch size in pixels.
        merge_size: How many patches per side merge into one embedding row.
        strategy: How an item is resized.
        span: The run spliced into the prompt per item.
        template_markers: The markers the chat template writes around the
            placeholder, or ``None`` when the span carries its own.
        video_layout: How a clip divides into units.
    """

    patch_size: int
    merge_size: int
    strategy: ResizeStrategy
    span: Span
    template_markers: TemplateMarkers | None = None
    video_layout: VideoLayout = field(default_factory=PerFrame)

    def to_json(self) -> dict[str, JsonValue]:
        """Returns the layout as ``vision_config.json`` spells it."""
        return {
            "patch_size": self.patch_size,
            "merge_size": self.merge_size,
            "strategy": _strategy_json(self.strategy),
            "span": {"static": asdict(self.span)},
            "template_markers": (
                None
                if self.template_markers is None
                else asdict(self.template_markers)
            ),
            "video_layout": {
                "mode": self.video_layout.mode,
                **asdict(self.video_layout),
            },
        }


# The prompt fields a reader defaults when the file leaves them out.
_PROMPT_DEFAULTS: Mapping[str, JsonValue] = {
    "video_label_follows_marker": False,
    "text_only_part_separator": None,
}


def _strategy_json(strategy: ResizeStrategy) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = {"rule": strategy.rule, **asdict(strategy)}
    # Mach images that predate the field refuse it, so it is written only
    # where it is set.
    if fields.get("newline_per_row") is False:
        del fields["newline_per_row"]
    return fields


@dataclass(frozen=True)
class PromptText:
    """The text a router writes around a clip's units and between text parts.

    It is spelled as the model's own processor spells it.

    Args:
        video_unit_separator: What joins consecutive video units.
        video_label_suffix: What sits between a unit's timestamp label and
            its run.
        video_clip_open: What opens a clip, before its first unit.
        video_clip_close: What closes a clip, after its last unit.
        text_part_separator: What joins two adjacent text parts of one
            message.
        video_label_follows_marker: Whether a unit's timestamp label follows
            its run rather than preceding it.
        text_only_part_separator: What joins the text parts of a message
            that holds no media, where it differs from
            ``text_part_separator``, or ``None`` when it doesn't.
    """

    video_unit_separator: str = ""
    video_label_suffix: str = ""
    video_clip_open: str = ""
    video_clip_close: str = ""
    text_part_separator: str = ""
    video_label_follows_marker: bool = False
    text_only_part_separator: str | None = None

    def to_json(self) -> dict[str, JsonValue]:
        """Returns the text as ``vision_config.json`` spells it.

        A reader takes an absent optional field as its default, so the file
        holds one only when it differs from it.
        """
        return {
            name: value
            for name, value in asdict(self).items()
            if name not in _PROMPT_DEFAULTS or value != _PROMPT_DEFAULTS[name]
        }


@dataclass(frozen=True)
class VisionMetadata:
    """The contents of a model's ``vision_config.json``.

    Build one with :meth:`from_layouts`.

    Args:
        config: The decoded ``vision_config.json``.
    """

    config: Mapping[str, JsonValue]

    @classmethod
    def from_layouts(
        cls,
        *,
        image: ModalityLayout,
        video: ModalityLayout | None,
        max_image_bytes: int,
        max_video_bytes: int,
        prompt: PromptText,
        max_images_per_request: int | None = None,
        max_videos_per_request: int | None = None,
        video_clip_markers: TemplateMarkers | None = None,
    ) -> Self:
        """Returns the metadata for a model's media layouts.

        Args:
            image: The image layout.
            video: The video layout, or ``None`` for a model that serves no
                video.
            max_image_bytes: The per-image encoded-byte cap, or ``0`` for
                none.
            max_video_bytes: The per-video encoded-byte cap, or ``0`` for
                none.
            prompt: The prompt text around media.
            max_images_per_request: The model's image count cap, or
                ``None`` for none declared. A reader then applies its own
                default: 16 items in Mach and its orchestrator. MAX Serve
                reads the tokenizer's caps instead, and applies none when
                the tokenizer declares none.
            max_videos_per_request: The model's video count cap, or
                ``None`` for none declared, with the same default.
            video_clip_markers: The token ids the chat template writes
                around a whole clip, for a model whose video frames take the
                image placeholder: a serving engine tells a frame's run from
                an image's by them. ``None`` for a model whose frames have a
                placeholder of their own.
        """
        config: dict[str, JsonValue] = {
            "image": image.to_json(),
            "video": None if video is None else video.to_json(),
            "max_image_bytes": max_image_bytes,
            "max_video_bytes": max_video_bytes,
        }
        if max_images_per_request is not None:
            config["max_images_per_request"] = max_images_per_request
        if max_videos_per_request is not None:
            config["max_videos_per_request"] = max_videos_per_request
        if video_clip_markers is not None:
            config["video_clip_markers"] = asdict(video_clip_markers)
        config["prompt"] = prompt.to_json()
        return cls(config)

    def __serialize__(self) -> Mapping[str, ArtifactType]:
        """Returns the config as the ``vision_config.json`` file."""
        text = json.dumps(dict(self.config), indent=2) + "\n"
        return {"config": ArtifactFile(VISION_CONFIG_FILE_NAME, text)}

    @classmethod
    def __deserialize__(cls, value: Mapping[str, ArtifactType]) -> Self:
        """Rebuilds the metadata written by :meth:`__serialize__`.

        Raises:
            ArtifactError: If the file is missing or not a JSON object.
        """
        return cls(decode_field(value, "config", _read_config))


def _read_config(value: ArtifactType) -> dict[str, JsonValue]:
    content = expect(value, ArtifactFile).content
    if isinstance(content, Path):
        content = content.read_text(encoding="utf-8")
    return expect(json.loads(expect(content, str)), dict)
