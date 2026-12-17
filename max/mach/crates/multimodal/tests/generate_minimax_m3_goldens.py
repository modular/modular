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
"""Regenerates testdata/minimax_m3_max_goldens.json from MAX's own MiniMax-M3
code, so minimax_m3_max_parity.rs is pinned to the authoritative
implementation rather than to the Rust port under test: image layouts, size
hints and spans, and video sampling, frame layouts, labels and clip refusals.

MAX's modules import torch and the MAX runtime at top level, so this script
imports none of them. It parses each source file and executes only the pure
functions and constants it names (``load_definitions``), with stdlib modules
and a stub ``InputError`` in scope. MAX's call sequence around them (which
default applies, which check runs first) is mirrored here with a pointer to
the MAX code it follows.

Regenerate from the repo root with Python 3.11+ (whose ``int()`` has the
4300-digit limit MAX runs with), no dependencies:

    python3 max/mach/crates/multimodal/tests/generate_minimax_m3_goldens.py --write

``//max/mach/tools/m3-vision-goldens:m3_vision_goldens_test`` reruns it under
bazel and fails when the checked-in file is stale.
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import pathlib
import re
import struct
import sys
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

REPO_ROOT = pathlib.Path(__file__).absolute().parents[5]
GOLDENS = pathlib.PurePosixPath(
    "max/mach/crates/multimodal/tests/testdata/minimax_m3_max_goldens.json"
)

M3 = pathlib.PurePosixPath("max_private/minimax_m3")
PREPROCESSING = M3 / "vision/preprocessing.py"
VALIDATION = M3 / "vision/video_validation.py"
SAMPLING = M3 / "vision/video_sampling.py"
VIDEO_PREPROCESSING = M3 / "vision/video_preprocessing.py"
ROPE = M3 / "vision/rope.py"
VISION_CONFIG = M3 / "vision/config.py"
PROCESSOR = M3 / "vision_processor.py"
TOKENIZER = M3 / "vision_tokenizer.py"
PARITY_FIXTURES = M3 / "tests/vision/test_customer_token_parity.py"
OPENAI_ROUTES = pathlib.PurePosixPath(
    "max/python/max/serve/router/openai_routes.py"
)
# The checkpoint's added tokens, as the MiniMax-M3 tokenizer family vendors them.
SPECIAL_TOKENS = pathlib.PurePosixPath(
    "max_private/minimax_m3/tokenizer_family/testdata/minimax_m3_special.json"
)

# The detail tiers, plus one valid explicit hint the tiers do not cover.
NAMED_TIERS = (504, 672, 1008, 1288, 2016, 3584)
# Square sweeps run over long sides up to here (exclusive).
SWEEP_LONG_SIDE_END = 8000
# One overshooting long side in this many gets a narrow-source case.
NARROW_STRIDE = 8
# Side lengths crossed with each other at every named tier: tiny sides that
# take the short-side floor, factor edges, the default tier's edges, a ulp
# overshoot at the default tier (2075), and huge sources.
GRID_SIDES = (
    1, 3, 28, 29, 111, 112, 113, 267, 597, 1414, 2016, 2075, 3584, 7995,
)  # fmt: skip
# Shapes laid out at every valid explicit long side.
EXPLICIT_TIER_SHAPES = (
    (1920, 1080), (1080, 1920), (4032, 3024), (100, 100),
    (50, 2016), (3, 599), (8000, 40),
)  # fmt: skip


# What PyAV 17.0.1 (MAX's pin, FFmpeg 8.0.1) reports for each header-only
# clip in testdata/m3_clip_headers: ``stream.width``, ``stream.height``,
# ``stream.frames`` and ``str(stream.average_rate)``, as MAX's
# ``probe_video_metadata`` reads them. The headers are the ``ftyp`` and
# ``moov`` of the M3 vision fixture clips, which probe identically to the
# full files; minimax_m3_max_parity.rs checks Mach's parser against these.
CLIP_PROBES: dict[str, tuple[int, int, int, str]] = {
    "bbb_320x180_24fps_12s_sglang_golden.mp4": (320, 180, 288, "24"),
    "cfr_bframes_elst_320x240_24fps_10s.mp4": (320, 240, 240, "24"),
    "cfr_bframes_elst_640x360_30fps_6s.mp4": (640, 360, 180, "30"),
    "cfr_bframes_noelst_320x240_24fps_10s.mp4": (320, 240, 240, "24"),
    "cfr_nob_320x240_24fps_10s.mp4": (320, 240, 240, "24"),
    "long_counter_bframes_320x240_24fps_30s.mp4": (320, 240, 720, "24"),
    "lt1fps_nob_320x240_0.5fps_24s.mp4": (320, 240, 12, "1/2"),
    "narrow_40x1600_bframes_24fps_5s.mp4": (40, 1600, 120, "24"),
    "narrow_aspect200_16x3200_nob_24fps_3s.mp4": (16, 3200, 72, "24"),
    "ntsc_bframes_elst_320x240_29.97fps_10s.mp4": (320, 240, 300, "30000/1001"),
    "overcount_truncated_mdat_320x240_24fps.mp4": (320, 240, 240, "24"),
    "tie_20fps_24f_nob_320x240.mp4": (320, 240, 24, "20"),
    "tie_20fps_26f_nob_320x240.mp4": (320, 240, 26, "20"),
    "tiny_16f_8fps_64x64.mp4": (64, 64, 16, "8"),
    "tiny_16f_8fps_64x64_nobframes.mp4": (64, 64, 16, "8"),
    "tiny_32f_g4_8fps_64x64_nobframes.mp4": (64, 64, 32, "8"),
    "tiny_32f_g4_bf2_8fps_64x64.mp4": (64, 64, 32, "8"),
    "vfr_nob_320x240_30fps.mp4": (320, 240, 200, "125/6"),
}  # fmt: skip
# Each fixture clip is laid out at these (fps, long side) pairs: the
# manifest's set first, then the fps range ends and the explicit long sides
# that reach the area clamp and the segment bound.
CLIP_REQUESTS = (
    (1.0, 504), (1.0, 672), (1.0, 1288), (0.5, 672), (2.0, 672),
    (0.2, 672), (0.3, 672), (5.0, 672), (1.0, 1764), (1.0, 2016),
    (1.0, 3584),
)  # fmt: skip
# Native rates for the sampler sweep: common rates, NTSC fractions, slow
# sources, two irregular-looking fractions, and rates where the walk's 1e-4 s
# tolerances decide a frame: 90000/3749 and 10.001 put a step's ceiling just
# past an integer, and at 20000 fps a final frame one tick past the last kept
# one is closer than 1e-4 s.
SWEEP_NATIVE = (
    Fraction(24), Fraction(25), Fraction(30), Fraction(30000, 1001),
    Fraction(24000, 1001), Fraction(60000, 1001), Fraction(60),
    Fraction(15), Fraction(8), Fraction(5), Fraction(1), Fraction(1, 2),
    Fraction(125, 6), Fraction(5760, 241), Fraction(90000, 3749),
    Fraction(10001, 1000), Fraction(20000),
)  # fmt: skip
SWEEP_FPS = (0.2, 0.25, 0.3, 1 / 3, 0.5, 0.7, 1.0, 1.1, 2.0, 2.5, 4.99, 5.0)
SWEEP_TOTALS = (1, 2, 7, 24, 25, 26, 241, 720, 1801, 20002)
# Frame shapes (width, height) for the clip sweep: ordinary, 4K, both
# orientations, aspect 200 and 201, a narrow source, the squares whose long
# side overshoots by an ulp at 1764 and 3584, and a zero side.
CLIP_SHAPES = (
    (320, 240), (1920, 1080), (1080, 1920), (3840, 2160), (16, 3200),
    (16, 3216), (40, 1600), (2123, 2123), (4200, 4200), (0, 100),
)  # fmt: skip
# Long sides for the clip sweep: the video tiers, and explicit values around
# the segment bound (1764 is the last that never passes it) and the largest.
CLIP_LONG_SIDES = (504, 672, 1288, 1764, 1792, 2016, 3584)
# (total frames, native rate, fps) for the clip sweep: a 10 s clip, a slow
# source above and at its rate, a long clip at the top rate, one frame, and
# four whole groups.
CLIP_TIMINGS = (
    (240, Fraction(24), 1.0), (12, Fraction(1, 2), 1.0),
    (12, Fraction(1, 2), 0.5), (54000, Fraction(30), 5.0),
    (1, Fraction(24), 1.0), (8, Fraction(1), 1.0),
)  # fmt: skip
# (total frames, native rate, fps, long side) for 320x240 clips at the
# edges: fps and long sides MAX refuses before looking at the clip, and
# native rates within and just past `math.isclose`'s 1e-9 of the requested
# fps, which MAX serves and refuses.
CLIP_EDGES = (
    (240, Fraction(24), 5.5, 672), (240, Fraction(24), 0.1, 672),
    (240, Fraction(24), 1.0, 140), (240, Fraction(24), 1.0, 701),
    (12, Fraction(999_999_999, 2_000_000_000), 0.5, 672),
    (12, Fraction(999_999_997, 2_000_000_000), 0.5, 672),
)  # fmt: skip
# Native rates whose labels are pinned for the first LABEL_INDICES frames:
# the .1f ties sit at 20 and 40 fps (1.15, 1.25, ...).
LABEL_NATIVE = (
    Fraction(20), Fraction(40), Fraction(24), Fraction(30000, 1001),
    Fraction(125, 6), Fraction(1, 2),
)  # fmt: skip
LABEL_INDICES = 240
# A label list longer than this is pinned by its FNV-1a hash alone.
MAX_LISTED_LABELS = 40


class InputError(Exception):
    """Stands in for MAX's ``max.pipelines.context.exceptions.InputError``."""


def load_definitions(
    path: pathlib.Path, names: Iterable[str], scope: Mapping[str, object]
) -> SimpleNamespace:
    """Executes only the named top-level functions and assignments of a file.

    Args:
        path: The Python source to read.
        names: Top-level function names and assignment targets to execute,
            in file order.
        scope: Globals the definitions need (stdlib modules, stubs, constants
            from other files).

    Returns:
        The executed definitions as attributes.

    Raises:
        LookupError: If a name is not defined at the top level of ``path``,
            so a MAX rename fails here instead of silently going stale.
    """
    wanted = set(names)
    tree = ast.parse(path.read_text(), filename=str(path))
    body: list[ast.stmt] = []
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
            found.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            hit = {t.id for t in targets if isinstance(t, ast.Name)} & wanted
            if hit:
                body.append(node)
                found |= hit
    missing = wanted - found
    if missing:
        raise LookupError(f"{path}: no top-level {sorted(missing)}")
    namespace = dict(scope)
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in wanted})


def init_default(
    path: pathlib.Path,
    class_name: str,
    arg: str,
    names: Mapping[str, object] | None = None,
) -> object:
    """Returns the default of ``class_name.__init__``'s ``arg``: a literal, or
    a module-level name looked up in ``names``."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and item.name == "__init__"
                ):
                    args = item.args.args
                    defaults = item.args.defaults
                    by_name = dict(
                        zip(
                            [a.arg for a in args[-len(defaults) :]],
                            defaults,
                            strict=True,
                        )
                    )
                    default = by_name[arg]
                    if isinstance(default, ast.Name) and names is not None:
                        return names[default.id]
                    return ast.literal_eval(default)
    raise LookupError(f"{path}: no {class_name}.__init__({arg}=...)")


def class_field_default(
    path: pathlib.Path, class_name: str, field: str
) -> object:
    """Returns the literal default of a dataclass field."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and item.target.id == field
                    and item.value is not None
                ):
                    return ast.literal_eval(item.value)
    raise LookupError(f"{path}: no {class_name}.{field} default")


def literal_assignment(path: pathlib.Path, name: str) -> object:
    """Returns the literal value of a top-level assignment."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            assert node.value is not None
            return ast.literal_eval(node.value)
    raise LookupError(f"{path}: no top-level {name}")


def load_max(root: pathlib.Path) -> SimpleNamespace:
    """Loads the MAX definitions the goldens are computed from."""
    pre = load_definitions(
        root / PREPROCESSING,
        [
            "DEFAULT_FACTOR",
            "DEFAULT_MIN_PIXELS",
            "MAX_RATIO",
            "MIN_SHORT_SIDE_PIXEL",
            "MAX_TOTAL_PIXELS_IMAGE",
            "DEFAULT_MAX_PIXELS",
            "_round_by_factor",
            "_ceil_by_factor",
            "_floor_by_factor",
            "_resize_by_long_side",
            "smart_resize",
        ],
        {"math": math},
    )
    val = load_definitions(
        root / VALIDATION,
        [
            "IMAGE_MAX_TOTAL_PIXELS",
            "VIDEO_MAX_TOTAL_PIXELS",
            "MIN_SHORT_SIDE_PIXEL",
            "FPS_MIN",
            "FPS_MAX",
            "MAX_LONG_SIDE_RANGE",
            "VIDEO_DEFAULT_MAX_LONG_SIDE_PIXEL",
            "IMAGE_DEFAULT_MAX_LONG_SIDE_PIXEL",
            "IMAGE_DETAIL_LONG_SIDE",
            "VIDEO_DETAIL_LONG_SIDE",
            "resolve_max_long_side_pixel",
            "check_total_pixels",
            "validate_fps",
            "validate_fps_within_native",
            "validate_max_long_side_pixel",
        ],
        {"math": math, "InputError": InputError},
    )
    sampling = load_definitions(
        root / SAMPLING,
        ["_EPS", "_constant_mode_walk", "sample_frame_indices"],
        {"math": math, "MIN_FRAMES": 4, "MAX_FRAMES": 768},
    )
    video_pre = load_definitions(
        root / VIDEO_PREPROCESSING,
        ["VIDEO_MAX_PIXELS"],
        {"IMAGE_MAX_TOTAL_PIXELS": val.IMAGE_MAX_TOTAL_PIXELS},
    )
    rope = load_definitions(root / ROPE, ["split_max_frames"], {})
    proc = load_definitions(
        root / PROCESSOR,
        [
            "IMAGE_PLACEHOLDER",
            "IMAGE_TOKEN_ID",
            "VIDEO_PLACEHOLDER",
            "VIDEO_TOKEN_ID",
        ],
        {},
    )
    tok = load_definitions(
        root / TOKENIZER,
        [
            "VISION_START_TOKEN",
            "VISION_END_TOKEN",
            "_VIDEO_TEMP",
            "expand_image_placeholders",
            "expand_video_placeholders",
            "_image_size_tier",
        ],
        {
            "re": re,
            "IMAGE_PLACEHOLDER": proc.IMAGE_PLACEHOLDER,
            "VIDEO_PLACEHOLDER": proc.VIDEO_PLACEHOLDER,
        },
    )
    routes = load_definitions(
        root / OPENAI_ROUTES,
        [
            "_coerce_positive_int",
            "_coerce_positive_float",
            "_coerce_optional_str",
        ],
        {"Any": Any},
    )
    image_processor = "MiniMaxM3ImageProcessor"
    video_processor = "MiniMaxM3VideoProcessor"

    def video_default(arg: str) -> object:
        return init_default(
            root / PROCESSOR,
            video_processor,
            arg,
            {
                "DEFAULT_MIN_PIXELS": pre.DEFAULT_MIN_PIXELS,
                "VIDEO_MAX_PIXELS": video_pre.VIDEO_MAX_PIXELS,
            },
        )

    return SimpleNamespace(
        pre=pre,
        val=val,
        proc=proc,
        tok=tok,
        routes=routes,
        sampling=sampling,
        rope=rope,
        # MiniMaxM3VideoProcessor's resize bounds and temporal patch, and the
        # tower's segment length (vision/config.py, which the checkpoint's
        # vision_config overrides with the same 4).
        video_min_pixels=video_default("min_pixels"),
        video_max_pixels=video_default("max_pixels"),
        temporal_patch_size=video_default("temporal_patch_size"),
        segment_groups=class_field_default(
            root / VISION_CONFIG,
            "MiniMaxM3VisionConfig",
            "vision_segment_max_frames",
        ),
        patch_size=init_default(
            root / PROCESSOR, image_processor, "patch_size"
        ),
        merge_size=init_default(
            root / PROCESSOR, image_processor, "merge_size"
        ),
        # MiniMaxM3VideoProcessor's default sampling rate, used when a part
        # gives no fps (vision_processor.py, `effective_fps`).
        default_fps=init_default(
            root / PROCESSOR, "MiniMaxM3VideoProcessor", "fps"
        ),
    )


def image_layout(
    m: SimpleNamespace, w: int, h: int, long_side: int
) -> list[object]:
    """One image at an effective long side, as MAX's serve path lays it out.

    Mirrors ``MiniMaxM3ImageProcessor._preprocess_one`` ->
    ``preprocess_image`` (smart_resize, then check_total_pixels on the
    resized size) and the merged-token count of ``expand_image_placeholders``.
    Returns ``[w, h, long_side, rh, rw, tokens]`` or ``[w, h, long_side,
    reason]``.
    """
    factor = m.patch_size * m.merge_size
    try:
        rh, rw = m.pre.smart_resize(
            h,
            w,
            factor=factor,
            min_pixels=m.pre.DEFAULT_MIN_PIXELS,
            max_pixels=m.pre.DEFAULT_MAX_PIXELS,
            max_long_side_pixel=long_side,
        )
        m.val.check_total_pixels(rh, rw, 1, modality="image")
    except InputError as e:
        assert "max_total_pixels" in str(e), e
        return [w, h, long_side, "total_pixels"]
    except ValueError as e:
        if "positive" in str(e):
            return [w, h, long_side, "non_positive"]
        assert "aspect ratio" in str(e), e
        return [w, h, long_side, "aspect"]
    # preprocess_image duplicates the image into one temporal patch, so
    # grid_t is 1.
    grid_t, grid_h, grid_w = 1, rh // m.patch_size, rw // m.patch_size
    tokens = grid_t * grid_h * grid_w // (m.merge_size * m.merge_size)
    return [w, h, long_side, rh, rw, tokens]


def square_sweep(m: SimpleNamespace, long_side: int) -> dict[str, Any]:
    """Every square source past ``long_side`` up to ``SWEEP_LONG_SIDE_END``.

    ``n * (L / n)`` is ``L`` or one ulp above it, and the ceil turns the ulp
    into a whole extra factor, so each square lands on one of two layouts.
    Recording which ``n`` overshoot, and the two layouts, pins the whole sweep
    in a few kilobytes.
    """
    exact, over, overshoot = None, None, []
    for n in range(long_side + 1, SWEEP_LONG_SIDE_END):
        result = image_layout(m, n, n, long_side)[3:]
        down = m.pre._resize_by_long_side(
            n, n, m.pre.DEFAULT_FACTOR, long_side, m.pre.MIN_SHORT_SIDE_PIXEL
        )
        if down[0] > long_side:
            overshoot.append(n)
            over = result if over is None else over
            assert result == over, (n, long_side, result, over)
        else:
            exact = result if exact is None else exact
            assert result == exact, (n, long_side, result, exact)
    return {
        "long_side": long_side,
        "end": SWEEP_LONG_SIDE_END,
        "exact": exact,
        "overshoot": over,
        "overshoot_long_sides": overshoot,
    }


def layout_cases(m: SimpleNamespace) -> list[list[object]]:
    """The non-fixture layout cases, deduplicated in a stable order."""
    rows: list[tuple[int, int, int]] = []
    for tier in NAMED_TIERS:
        rows += [(w, h, tier) for w in GRID_SIDES for h in GRID_SIDES]
        # A narrow source whose short side would take the floor, at a sample
        # of the overshooting long sides: the overshoot skips the floor.
        # Orientation alternates so both assignments are hit.
        for n in square_sweep(m, tier)["overshoot_long_sides"][::NARROW_STRIDE]:
            narrow = math.ceil(n / 200)
            rows.append((n, narrow, tier) if n % 2 else (narrow, n, tier))
            rows.append(
                (n - 1, narrow, tier) if n % 2 else (narrow, n - 1, tier)
            )
    for tier in range(168, 3585, 28):
        rows += [(w, h, tier) for w, h in EXPLICIT_TIER_SHAPES]
        first = next(iter(square_sweep(m, tier)["overshoot_long_sides"]), None)
        if first is not None:
            rows.append((first, first, tier))
    # Neither side may be zero (non_positive), and aspect 200 is the last
    # accepted ratio.
    rows += [(0, 100, 2016), (100, 0, 2016), (200, 1, 2016), (201, 1, 2016)]
    return [image_layout(m, *row) for row in dict.fromkeys(rows)]


def customer_cases(
    m: SimpleNamespace, root: pathlib.Path, pinned: Mapping[str, Any] | None
) -> list[list[object]]:
    """MAX's production-parity fixtures, checked against MAX's expectations.

    Without the fixture file (bazel cannot see MAX's test sources), the
    inputs come from ``pinned`` and only the layouts are recomputed.
    """
    path = root / PARITY_FIXTURES
    if not path.exists() and pinned is not None:
        return [image_layout(m, *row[:3]) for row in pinned["customer_layouts"]]
    rows = []
    for w, h, long_side, expected, _before in literal_assignment(
        path, "IMAGE_CASES"
    ):
        row = image_layout(m, w, h, long_side)
        assert row[5] == expected, (row, expected)
        rows.append(row)
    for w, h, long_side, rh, rw, merged, _before in literal_assignment(
        path, "VIDEO_CASES"
    ):
        row = image_layout(m, w, h, long_side)
        assert row[3:] == [rh, rw, merged], (row, rh, rw, merged)
        rows.append(row)
    return rows


def resolve_hint(
    m: SimpleNamespace, kind: str, part: Mapping[str, Any]
) -> dict[str, Any]:
    """One content part's hints, coerced, resolved and validated as MAX does.

    Coercion is ``openai_routes.py``'s, applied to the JSON value (a missing
    key reads as ``None``). Resolution and validation follow
    ``vision_tokenizer.py`` (``_collect_max_long_side_pixels`` /
    ``_collect_video_hints``) and ``vision_processor.py``: detail first, then
    for video the fps, then the long side.
    """
    r = m.routes
    detail = r._coerce_optional_str(part.get("detail"))
    explicit = r._coerce_positive_int(part.get("max_long_side_pixel"))
    tiers = (
        m.val.IMAGE_DETAIL_LONG_SIDE
        if kind == "image"
        else m.val.VIDEO_DETAIL_LONG_SIDE
    )
    default_long = (
        m.val.IMAGE_DEFAULT_MAX_LONG_SIDE_PIXEL
        if kind == "image"
        else m.val.VIDEO_DEFAULT_MAX_LONG_SIDE_PIXEL
    )
    try:
        resolved = m.val.resolve_max_long_side_pixel(detail, explicit, tiers)
    except InputError as e:
        assert "detail must be one of" in str(e), e
        return {"error": "detail"}
    out: dict[str, Any] = {}
    if kind == "video":
        fps = r._coerce_positive_float(part.get("fps"))
        # Coerced and dropped: the sampler ignores max_frames.
        r._coerce_positive_int(part.get("max_frames"))
        effective_fps = m.default_fps if fps is None else fps
        try:
            m.val.validate_fps(effective_fps)
        except InputError:
            return {"error": "fps"}
        out["fps"] = effective_fps
    if resolved is not None:
        try:
            m.val.validate_max_long_side_pixel(resolved)
        except InputError:
            return {"error": "long_side"}
    out["long_side"] = default_long if resolved is None else resolved
    if kind == "image":
        # The tier MAX folds into the image's key, which keeps an explicit
        # default long side apart from no hint at all.
        out["tier"] = m.tok._image_size_tier(resolved)
    return out


ABSENT = object()

LONG_SIDE_VALUES: tuple[object, ...] = (
    ABSENT, None, 672, 2016, 3584, 168, 150, 151, 3612, 0, -28,
    1008.9, 0.5, 1e20, 18446744073709551616, "672", " 1_008\n", "+0672",
    "2016.0", "-672", "6__72", "abc", "", True, False, [672], {"v": 672},
    "\u0666\u0667\u0662", "\uff16\uff17\uff12", "\u00a0672\u3000", "\x1c672",
)  # fmt: skip
IMAGE_DETAIL_VALUES: tuple[object, ...] = (
    ABSENT, None, "low", "default", "high", "auto", "ultra", "High", "", 5, True,
)  # fmt: skip
VIDEO_DETAIL_VALUES: tuple[object, ...] = (
    ABSENT, None, "low", "default", "high", "auto", "bogus",
)  # fmt: skip
FPS_VALUES: tuple[object, ...] = (
    ABSENT, None, 1, 1.0, 0.5, 0.2, 0.19999999999999998, 5, 5.000000000000001,
    6, 0, -1, 0.25, 2.5, 0.3, "2", " 0.5 ", "1_0", "1_0e-1", "1e0", ".5",
    "nan", "-nan", "inf", "Infinity", "abc", "", True, False, [1],
    "\u0662", 1e-300,
)  # fmt: skip
MAX_FRAMES_VALUES: tuple[object, ...] = (ABSENT, 512, "abc", -3, 0.5, True)


def hint_cases(m: SimpleNamespace) -> list[dict[str, Any]]:
    """Hint-resolution cases: each coercion rule on each field, alone and
    beside a value that shows which check wins."""
    parts: list[tuple[str, dict[str, object]]] = []

    def part(kind: str, **fields: object) -> None:
        parts.append(
            (kind, {k: v for k, v in fields.items() if v is not ABSENT})
        )

    for mlsp in LONG_SIDE_VALUES:
        part("image", max_long_side_pixel=mlsp)
        part("image", max_long_side_pixel=mlsp, detail="low")
        part("image", max_long_side_pixel=mlsp, detail="ultra")
        part("video", max_long_side_pixel=mlsp)
        part("video", max_long_side_pixel=mlsp, fps=6)
    for detail in IMAGE_DETAIL_VALUES:
        part("image", detail=detail)
        part("image", detail=detail, max_long_side_pixel=1008)
        part("image", detail=detail, max_long_side_pixel=151)
    for detail in VIDEO_DETAIL_VALUES:
        part("video", detail=detail)
        part("video", detail=detail, fps=6)
        part("video", detail=detail, max_long_side_pixel=151)
    for fps in FPS_VALUES:
        part("video", fps=fps)
        part("video", fps=fps, detail="high")
        part("video", fps=fps, max_long_side_pixel=151)
    for max_frames in MAX_FRAMES_VALUES:
        part("video", max_frames=max_frames)
        part("video", max_frames=max_frames, fps=0.5, detail="low")
    # int() refuses more than 4300 digits (ValueError, so absent); at the
    # limit the value is merely out of range.
    part("image", max_long_side_pixel="1" * 4301, detail="low")
    part("image", max_long_side_pixel="1" * 4300, detail="low")

    cases = []
    for kind, fields in parts:
        # Resolve what the Rust side will parse, not the Python literal.
        fields = json.loads(json.dumps(fields))
        case = {
            "kind": kind,
            "fields": fields,
            "expect": resolve_hint(m, kind, fields),
        }
        # A JSON parser need not round a float literal correctly (serde_json
        # without `float_roundtrip` is off by an ulp at 0.19999999999999998),
        # so float fields also carry their exact bits.
        bits = {
            name: struct.pack(">d", value).hex()
            for name, value in fields.items()
            if isinstance(value, float)
        }
        if bits:
            case["f64_bits"] = bits
        cases.append(case)
    return cases


def runs(m: SimpleNamespace, text: str) -> list[list[Any]]:
    """Splits MAX's expanded placeholder text into run-length special tokens.

    Text between the special strings (a video's timestamp label) becomes a
    ``["text", <string>]`` run.
    """
    specials = (
        m.proc.IMAGE_PLACEHOLDER,
        m.proc.VIDEO_PLACEHOLDER,
        m.tok.VISION_START_TOKEN,
        m.tok.VISION_END_TOKEN,
    )
    pattern = re.compile("|".join(re.escape(s) for s in specials))
    out: list[list[Any]] = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            out.append(["text", text[pos : match.start()]])
        token = match.group()
        if out and out[-1][0] == token:
            out[-1][1] += 1
        else:
            out.append([token, 1])
        pos = match.end()
    if pos < len(text):
        out.append(["text", text[pos:]])
    return out


def span_cases(
    m: SimpleNamespace, root: pathlib.Path, pinned: Mapping[str, Any] | None
) -> dict[str, Any]:
    """MAX's image and video placeholder expansions, with the vocabulary ids
    of every special string they use.

    The ids are checkpoint data, read from the repo's copy of the added
    tokens. Without it (bazel cannot see the tokenizer's data), they come from
    ``pinned``; the placeholder ids are still checked against MAX's.
    """
    path = root / SPECIAL_TOKENS
    if path.exists() or pinned is None:
        vocab = {k: v["id"] for k, v in json.loads(path.read_text()).items()}
    else:
        vocab = pinned["spans"]["vocab"]
    images = []
    for grid in ((1, 20, 30), (1, 2, 2)):
        text = m.tok.expand_image_placeholders(
            m.proc.IMAGE_PLACEHOLDER, [grid], 4
        )
        images.append({"grid": list(grid), "runs": runs(m, text)})
    # 16 frames at 8 fps sampled at 1 fps: indices 0, 8, 15 pad to two
    # temporal groups.
    video_grid, indices, native = (2, 4, 6), [0, 8, 15], 8.0
    text = m.tok.expand_video_placeholders(
        m.proc.VIDEO_PLACEHOLDER, [video_grid], [indices], [native], 4
    )
    names = {
        m.proc.IMAGE_PLACEHOLDER,
        m.proc.VIDEO_PLACEHOLDER,
        m.tok.VISION_START_TOKEN,
        m.tok.VISION_END_TOKEN,
    }
    ids = {name: vocab[name] for name in sorted(names)}
    assert ids[m.proc.IMAGE_PLACEHOLDER] == m.proc.IMAGE_TOKEN_ID
    assert ids[m.proc.VIDEO_PLACEHOLDER] == m.proc.VIDEO_TOKEN_ID
    return {
        "vocab": ids,
        "image": images,
        "video": [
            {
                "grid": list(video_grid),
                "frame_indices": indices,
                "native_fps": native,
                "runs": runs(m, text),
            }
        ],
    }


def f64_hex(value: float) -> str:
    """Returns a float's exact bits, which JSON number parsing may not keep."""
    return struct.pack(">d", value).hex()


def deltas(indices: Sequence[int]) -> list[list[int]]:
    """Run-length encodes the gaps of an index list that starts at 0."""
    assert indices[0] == 0, indices
    out: list[list[int]] = []
    for a, b in itertools.pairwise(indices):
        if out and out[-1][0] == b - a:
            out[-1][1] += 1
        else:
            out.append([b - a, 1])
    return out


def fnv1a64(text: str) -> str:
    """Returns the FNV-1a 64 hash of the UTF-8 bytes, as 16 hex digits."""
    h = 0xCBF29CE484222325
    for byte in text.encode():
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def frame_resize(
    m: SimpleNamespace, w: int, h: int, long_side: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Returns one frame's two resizes in MAX's video path, (height, width).

    ``MiniMaxM3VideoProcessor._process_one`` resizes each decoded frame with
    the long-side rule, then ``preprocess_video_frames`` runs the area-budget
    ``smart_resize`` on that size (MAX's comment calls it a no-op; it is not
    at the 3584 ulp overshoot). Raises MAX's ``ValueError`` for a zero side or
    an aspect ratio past 200.
    """
    factor = m.patch_size * m.merge_size
    bounds = {
        "min_pixels": m.video_min_pixels,
        "max_pixels": m.video_max_pixels,
    }
    target = m.pre.smart_resize(
        h, w, factor=factor, max_long_side_pixel=long_side, **bounds
    )
    resized = m.pre.smart_resize(*target, factor=factor, **bounds)
    return target, resized


def frame_layout(
    m: SimpleNamespace, w: int, h: int, long_side: int
) -> list[object]:
    """Returns ``[w, h, long_side, th, tw, rh, rw, tokens]`` or the refusal."""
    try:
        (th, tw), (rh, rw) = frame_resize(m, w, h, long_side)
    except ValueError as e:
        return [
            w,
            h,
            long_side,
            "non_positive" if "positive" in str(e) else "aspect",
        ]
    tokens = (rh // m.patch_size) * (rw // m.patch_size) // m.merge_size**2
    return [w, h, long_side, th, tw, rh, rw, tokens]


def frame_layout_cases(m: SimpleNamespace) -> list[list[object]]:
    """Returns frame layouts at the video tiers and around the segment bound."""
    rows: list[tuple[int, int, int]] = []
    tiers = (504, 672, 1288, 1764, 2016, 3584)
    for tier in tiers:
        rows += [(w, h, tier) for w in GRID_SIDES for h in GRID_SIDES]
        # The first overshooting squares, and narrow sources at them, which
        # skip the short-side floor. At 3584 the squares pass the area
        # budget and are shrunk.
        for n in square_sweep(m, tier)["overshoot_long_sides"][:4]:
            rows += [(n, n, tier), (n, math.ceil(n / 200), tier)]
            rows.append((n, n - 28, tier))
    for tier in (168, 1792, *tiers):
        rows += [(w, h, tier) for w, h in EXPLICIT_TIER_SHAPES]
    return [frame_layout(m, *row) for row in dict.fromkeys(rows)]


def sampler_cases(m: SimpleNamespace) -> list[list[object]]:
    """Returns MAX's walk over native rates, requested rates and lengths."""
    rows = []
    for native in SWEEP_NATIVE:
        for fps in SWEEP_FPS:
            for total in SWEEP_TOTALS:
                indices = m.sampling.sample_frame_indices(
                    total, float(native), fps
                )
                rows.append(
                    [
                        total,
                        f64_hex(float(native)),
                        f64_hex(fps),
                        deltas(indices),
                    ]
                )
    return rows


def label_cases(m: SimpleNamespace) -> list[list[object]]:
    """Returns MAX's label for each frame index of a clip at a native rate,
    as ``[native, labels]`` rows.

    ``expand_video_placeholders`` labels group ``g`` with frame
    ``indices[min(2g, n - 1)]``, so a clip sampling every frame labels the
    even indices; one call per index pins them all.
    """
    rows: list[list[object]] = []
    for native in LABEL_NATIVE:
        labels = []
        for index in range(LABEL_INDICES):
            text = m.tok.expand_video_placeholders(
                m.proc.VIDEO_PLACEHOLDER,
                [(1, 2, 2)],
                [[index]],
                [float(native)],
                4,
            )
            labels.append(label_value(m, runs(m, text)[0]))
        rows.append([f64_hex(float(native)), labels])
    return rows


def label_value(m: SimpleNamespace, run: Sequence[Any]) -> str:
    """Returns the number in one ``]<]{ts:.1f} seconds[>[`` label run."""
    assert run[0] == "text", run
    match = re.fullmatch(r"\]<\]([^ ]+) seconds\[>\[", run[1])
    assert match is not None, run
    return match.group(1)


def clip_layout(
    m: SimpleNamespace,
    w: int,
    h: int,
    total: int,
    native: float,
    fps: float,
    long_side: int,
) -> dict[str, Any]:
    """Returns one clip's layout as ``MiniMaxM3VideoProcessor`` computes it.

    Mirrors ``__call__`` (fps and long-side validation), ``_process_one``
    (long-side resize and the pixel cap on the probe, then the native-rate
    check after decoding, then the frame resize) and
    ``preprocess_video_frames`` (area budget, temporal padding, grid), then
    ``expand_video_placeholders`` for the labels and ``split_max_frames`` for
    the encoder segments. Frames decode at the probed size.
    """
    try:
        m.val.validate_fps(fps)
    except InputError:
        return {"refused": "fps_range"}
    try:
        m.val.validate_max_long_side_pixel(long_side)
    except InputError:
        return {"refused": "long_side"}
    try:
        (th, tw), (rh, rw) = frame_resize(m, w, h, long_side)
    except ValueError as e:
        return {"refused": "non_positive" if "positive" in str(e) else "aspect"}
    indices = m.sampling.sample_frame_indices(total, native, fps)
    try:
        m.val.check_total_pixels(th, tw, len(indices), "video")
    except InputError:
        return {"refused": "total_pixels"}
    try:
        m.val.validate_fps_within_native(fps, native)
    except InputError:
        return {"refused": "fps_native"}
    # preprocess_video_frames' own cap, on the resized size; the probe's,
    # on the larger target, already passed.
    m.val.check_total_pixels(rh, rw, len(indices), "video")
    grid_t = -(-len(indices) // m.temporal_patch_size)
    grid = (grid_t, rh // m.patch_size, rw // m.patch_size)
    text = m.tok.expand_video_placeholders(
        m.proc.VIDEO_PLACEHOLDER,
        [grid],
        [indices],
        [native],
        m.merge_size**2,
        temporal_patch_size=m.temporal_patch_size,
    )
    expanded = runs(m, text)
    labels = [label_value(m, run) for run in expanded if run[0] == "text"]
    tokens = {run[1] for run in expanded if run[0] == m.proc.VIDEO_PLACEHOLDER}
    assert len(labels) == grid_t and len(tokens) == 1, (labels, tokens)
    out: dict[str, Any] = {
        "indices": deltas(indices),
        "target": [th, tw],
        "resized": [rh, rw],
        "grid": list(grid),
        "tokens_per_run": tokens.pop(),
        "segments": [
            seg[0] for seg in m.rope.split_max_frames([grid], m.segment_groups)
        ],
        "labels_fnv1a64": fnv1a64("\n".join(labels)),
    }
    if len(labels) <= MAX_LISTED_LABELS:
        out["labels"] = labels
    return out


def clip_cases(m: SimpleNamespace) -> list[dict[str, Any]]:
    """Returns the fixture clips at ``CLIP_REQUESTS``, then the sweep cases."""
    cases = []

    def case(
        clip: str | None,
        w: int,
        h: int,
        total: int,
        native: float,
        fps: float,
        long_side: int,
    ) -> None:
        cases.append(
            {
                "clip": clip,
                "width": w,
                "height": h,
                "total_frames": total,
                "native_fps": f64_hex(native),
                "fps": f64_hex(fps),
                "long_side": long_side,
                "max": clip_layout(m, w, h, total, native, fps, long_side),
            }
        )

    for name, (w, h, total, rate) in sorted(CLIP_PROBES.items()):
        for fps, long_side in CLIP_REQUESTS:
            case(name, w, h, total, float(Fraction(rate)), fps, long_side)
    for w, h in CLIP_SHAPES:
        for long_side in CLIP_LONG_SIDES:
            for total, native, fps in CLIP_TIMINGS:
                case(None, w, h, total, float(native), fps, long_side)
    for total, native, fps, long_side in CLIP_EDGES:
        case(None, 320, 240, total, float(native), fps, long_side)
    return cases


def generate(
    root: pathlib.Path, pinned: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Computes every golden from the MAX sources under ``root``.

    Args:
        root: The directory the repo-relative source paths resolve against.
        pinned: The checked-in goldens, consulted only for the two inputs a
            partial tree may lack: the production fixtures and the
            vocabulary ids.

    Returns:
        The goldens, in the order ``dumps`` writes them.
    """
    m = load_max(root)
    return {
        "generated_by": "max/mach/crates/multimodal/tests/generate_minimax_m3_goldens.py",
        "customer_layouts": customer_cases(m, root, pinned),
        "square_sweeps": [square_sweep(m, tier) for tier in NAMED_TIERS],
        "image_layouts": layout_cases(m),
        "hints": hint_cases(m),
        "spans": span_cases(m, root, pinned),
        "clip_probes": {
            name: {
                "width": w,
                "height": h,
                "stream_frames": frames,
                "average_rate": rate,
                "native_fps": f64_hex(float(Fraction(rate))),
            }
            for name, (w, h, frames, rate) in sorted(CLIP_PROBES.items())
        },
        "video_frame_layouts": frame_layout_cases(m),
        "video_sampler": sampler_cases(m),
        "video_labels": label_cases(m),
        "video_clips": clip_cases(m),
    }


def dumps(goldens: Mapping[str, Any]) -> str:
    """Serializes with one case per line, so a drift diff names the case."""
    lines = ["{"]
    items = list(goldens.items())
    for i, (key, value) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if isinstance(value, list):
            lines.append(f"  {json.dumps(key)}: [")
            for j, row in enumerate(value):
                sep = "," if j < len(value) - 1 else ""
                lines.append(f"    {json.dumps(row, sort_keys=True)}{sep}")
            lines.append(f"  ]{comma}")
        else:
            lines.append(
                f"  {json.dumps(key)}: {json.dumps(value, sort_keys=True)}{comma}"
            )
    lines.append("}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Root the MAX and goldens paths resolve against.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write", action="store_true", help="Rewrite the checked-in goldens."
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if the checked-in goldens differ from MAX's output.",
    )
    args = parser.parse_args(argv)
    text = dumps(generate(args.repo_root))
    path = args.repo_root / GOLDENS
    if args.write:
        path.write_text(text)
        return 0
    if args.check:
        if path.read_text() != text:
            print(f"{path} is stale; rerun with --write", file=sys.stderr)
            return 1
        return 0
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
