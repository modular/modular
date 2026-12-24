# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Regenerates the golden table in lfm2_vl_layout_parity.rs.

The functions below copy, line for line, the layout arithmetic of
transformers' Lfm2VlImageProcessor and Lfm2VlProcessor (v5.12.0,
models/lfm2_vl/image_processing_lfm2_vl.py and processing_lfm2_vl.py):
smart_resize, _is_image_too_large, _target_ratios,
find_closest_aspect_ratio and the token counts. They are copied rather
than imported so the generator runs without torch or torchvision.

Run from anywhere:

    python3 max/mach/crates/multimodal/tests/generate_lfm2_vl_goldens.py

and paste the output over the CASES table.
"""

import math

# LiquidAI/d1-3B's processor_config.json.
PATCH = 16
DOWNSAMPLE = 2
MIN_IMAGE_TOKENS = 64
MAX_IMAGE_TOKENS = 256
MIN_TILES = 2
MAX_TILES = 10
TILE_SIZE = 512
MAX_PIXELS_TOLERANCE = 2.0

# (width, height) inputs: the ticket's 96x96, sizes on each side of the split
# threshold, common photo and screen sizes, and thin strips.
CASES = [
    (96, 96),
    (1, 1),
    (16, 16),
    (256, 256),
    (512, 512),
    (720, 720),
    (724, 724),
    (736, 736),
    (768, 768),
    (1024, 1024),
    (640, 480),
    (1280, 720),
    (1920, 1080),
    (3024, 4032),
    (4096, 4096),
    (8000, 2000),
    (6000, 100),
    (100, 6000),
    (33, 17),
    (1000, 1500),
    (2048, 512),
    (512, 2048),
    (1536, 1024),
    (777, 1333),
]


def round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            target_area = image_size * image_size * ratio[0] * ratio[1]
            if area > 0.5 * target_area:
                best_ratio = ratio
    return best_ratio


def target_ratios(min_tiles: int, max_tiles: int) -> list[tuple[int, int]]:
    ratios = [
        (w, h)
        for n in range(min_tiles, max_tiles + 1)
        for w in range(1, n + 1)
        for h in range(1, n + 1)
        if min_tiles <= w * h <= max_tiles
    ]
    return sorted(set(ratios), key=lambda x: x[0] * x[1])


def smart_resize(height: int, width: int) -> tuple[int, int]:
    total_factor = PATCH * DOWNSAMPLE
    min_pixels = MIN_IMAGE_TOKENS * PATCH**2 * DOWNSAMPLE**2
    max_pixels = MAX_IMAGE_TOKENS * PATCH**2 * DOWNSAMPLE**2
    h_bar = max(total_factor, round_by_factor(height, total_factor))
    w_bar = max(total_factor, round_by_factor(width, total_factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(
            total_factor,
            math.floor(height / beta / total_factor) * total_factor,
        )
        w_bar = max(
            total_factor, math.floor(width / beta / total_factor) * total_factor
        )
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / total_factor) * total_factor
        w_bar = math.ceil(width * beta / total_factor) * total_factor
    return w_bar, h_bar


def is_image_too_large(height: int, width: int) -> bool:
    total_factor = PATCH * DOWNSAMPLE
    h_bar = max(PATCH, round_by_factor(height, total_factor))
    w_bar = max(PATCH, round_by_factor(width, total_factor))
    return (
        h_bar * w_bar
        > MAX_IMAGE_TOKENS * PATCH**2 * DOWNSAMPLE**2 * MAX_PIXELS_TOLERANCE
    )


def tokens_for_image(h: int, w: int) -> int:
    return math.ceil((h // PATCH) / DOWNSAMPLE) * math.ceil(
        (w // PATCH) / DOWNSAMPLE
    )


def tokens_per_tile() -> int:
    side = math.ceil((TILE_SIZE // PATCH) / DOWNSAMPLE)
    return side * side


def layout(width: int, height: int) -> tuple[int, ...]:
    """(rows, cols, thumb_h, thumb_w, token_count); rows = cols = 0 unsplit."""
    splits = not MIN_TILES == MAX_TILES == 1
    new_w, new_h = smart_resize(height, width)
    thumb = tokens_for_image(new_h, new_w)
    if splits and is_image_too_large(height, width):
        cols, rows = find_closest_aspect_ratio(
            width / height,
            target_ratios(MIN_TILES, MAX_TILES),
            width,
            height,
            TILE_SIZE,
        )
        return rows, cols, new_h, new_w, rows * cols * tokens_per_tile() + thumb
    return 0, 0, new_h, new_w, thumb


if __name__ == "__main__":
    for w, h in CASES:
        rows, cols, th, tw, tokens = layout(w, h)
        print(f"    ({w}, {h}, {rows}, {cols}, {th}, {tw}, {tokens}),")
