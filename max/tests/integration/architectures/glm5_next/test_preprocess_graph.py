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
"""Checks the GLM-5.3-Flash image and video preprocessing graphs against MAX
serve's.

A serving engine that runs the exported graphs must feed the tower what MAX
serve does: the processors' patches and the batch processor's rotary
positions and segment bounds. Every output matches bit for bit, over images
the token budget leaves alone, scales up to the floor, and shrinks to the
cap, in every mode Pillow opens. For video, each temporal patch is one tower
input, as the tokenizer splits a clip.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from max import tree
from max.driver import CPU, Buffer
from max.engine import InferenceSession
from max.nn.legacy.image_preprocess import image_preprocess_input_types
from max.pipelines.architectures.glm5_next.arch import glm5_next_arch
from max.pipelines.architectures.glm5_next.vision.geometry import (
    vision_cu_seqlens,
    vision_position_ids,
)
from max.pipelines.architectures.glm5_next.vision.image_processor import (
    Glm5NextImageProcessor,
)
from max.pipelines.architectures.glm5_next.vision.preprocess import (
    Glm5NextImagePreprocess,
)
from max.pipelines.architectures.glm5_next.vision.preprocess_graph import (
    Glm5NextVideoPreprocess,
)
from max.pipelines.architectures.glm5_next.vision.video_processor import (
    Glm5NextVideoProcessor,
)
from max.pipelines.lib.graph_specs import (
    GraphRole,
    GraphSpec,
    compile_and_init_graphs,
)
from max.tensor.compilation import CompiledCallable
from PIL import Image
from test_common.vision_preprocess_parity import (
    chart,
    check,
    gradient,
    graph_inputs,
    noise,
    palette_with_transparency,
    scene,
)

_PROCESSOR = Glm5NextImageProcessor()
# Every shipped recipe serves 8192 batch input tokens, which cap a temporal
# patch.
_MAX_ENTRY_TOKENS = 8192
_VIDEO = Glm5NextVideoProcessor(max_entry_tokens=_MAX_ENTRY_TOKENS)


@pytest.fixture(scope="module")
def preprocess() -> CompiledCallable[..., Any]:
    spec = GraphSpec(
        Glm5NextImagePreprocess(_PROCESSOR),
        "glm5_next_vision_preprocess",
        image_preprocess_input_types(),
        weights={},
    )
    role = GraphRole.VISION_PREPROCESS
    session = InferenceSession(devices=[CPU()])
    return compile_and_init_graphs(session, {role: spec})[role]


def _served(image: Image.Image) -> list[Buffer]:
    """What MAX serve feeds the tower for one image, in the graph's order."""
    patches, grid = _PROCESSOR.preprocess(image)
    grids = np.array([grid], dtype=np.int32)
    row_offsets = vision_cu_seqlens(grids)
    max_seqlen = np.array(
        [np.diff(row_offsets.astype(np.int64)).max()], dtype=np.uint32
    )
    return [
        Buffer.from_numpy(patches),
        Buffer.from_numpy(vision_position_ids(grids, _PROCESSOR.merge_size)),
        Buffer.from_numpy(row_offsets),
        Buffer.from_numpy(max_seqlen),
    ]


def _canvas(image: Image.Image) -> tuple[int, int]:
    """The ``(height, width)`` the engine lays the image out at."""
    width, height = image.size
    return _PROCESSOR.canvas_size(height, width)


_CASES: dict[str, Callable[[], Image.Image]] = {
    # Within the budget: the canvas aligns up and the content keeps its size.
    "aligned 448x448": lambda: noise(448, 448, "RGB"),
    "unaligned 300x500": lambda: scene(300, 500, "RGB"),
    "tall strip": lambda: gradient(900, 60),
    # Under the token floor: the content scales up to it.
    "tiny 20x30": lambda: noise(20, 30, "RGB", seed=1),
    "thin 8x200": lambda: gradient(8, 200),
    # Over the token cap: the canvas shrinks by the binary search.
    "large 4000x3000": lambda: scene(4000, 3000, "RGB"),
    "panorama 1000x7000": lambda: gradient(1000, 7000),
    # Hard edges, which take a resize past [0, 255].
    "chart": lambda: chart(600, 800, seed=3),
    # Modes Pillow opens: the alpha is dropped, grey is converted.
    "rgba": lambda: noise(333, 517, "RGBA", seed=5),
    "grey": lambda: noise(257, 129, "L", seed=7),
    "grey alpha": lambda: scene(130, 310, "LA"),
    "palette transparency": palette_with_transparency,
}


@pytest.mark.parametrize("case", list(_CASES))
def test_image_graph_matches_max_serve(
    preprocess: CompiledCallable[..., Any], case: str
) -> None:
    image = _CASES[case]()
    outputs = preprocess(*graph_inputs(image, _canvas(image)))
    check(preprocess, case, tree.leaves(outputs), _served(image))


def _packed(
    pixel_values: npt.NDArray[np.float32], grid: tuple[int, int, int]
) -> list[Buffer]:
    """What the batch processor feeds the tower for one entry's rows."""
    grids = np.array([grid])
    row_offsets = vision_cu_seqlens(grids)
    longest = np.diff(row_offsets.astype(np.int64)).max()
    served = [
        pixel_values,
        vision_position_ids(grids, _PROCESSOR.merge_size),
        row_offsets,
        np.array([longest], np.uint32),
    ]
    return [Buffer.from_numpy(np.ascontiguousarray(a)) for a in served]


@pytest.fixture(scope="module")
def preprocess_video(
    tmp_path_factory: pytest.TempPathFactory,
) -> CompiledCallable[..., Any]:
    """The video graph as `max export` builds it, through the registered
    pipeline model's hook, for a checkpoint with the published processor
    config."""
    checkpoint = tmp_path_factory.mktemp("checkpoint")
    (checkpoint / "processor_config.json").write_text(
        json.dumps({"video_processor": {"max_image_tokens": 240000, "fps": 2}})
    )
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(
            model_path=str(checkpoint), huggingface_model_revision=None
        ),
    )
    pipeline_model: Any = glm5_next_arch.pipeline_model
    spec = pipeline_model.vision_preprocess_video_spec_for(
        pipeline_config, SimpleNamespace(vision_config=object())
    )
    assert spec is not None
    assert spec.name == "glm5_next_vision_preprocess_video"
    assert isinstance(spec.module, Glm5NextVideoPreprocess)
    role = GraphRole.VISION_PREPROCESS_VIDEO
    session = InferenceSession(devices=[CPU()])
    return compile_and_init_graphs(session, {role: spec})[role]


# Frame count, height and width of each synthetic clip.
_CLIPS: dict[str, tuple[int, int, int]] = {
    # The content is each frame itself, padded right and below.
    "pad_only_4f_640x480": (4, 480, 640),
    # The canvas is the frame: no resize, no pad.
    "aligned_2f_560x420": (2, 420, 560),
    # A temporal patch over the entry cap shrinks to fit it.
    "entry_cap_2f_2600x2600": (2, 2600, 2600),
    # An odd count fills the last temporal patch with the last frame.
    "odd_5f_501x333": (5, 333, 501),
    # Under the token floor, the content grows to its canvas.
    "upscale_2f_47x61": (2, 61, 47),
    # The same frames, six of them, reach the floor, so the content does
    # not grow: the clip's frame count decides, which the image graph's
    # still could not know.
    "frame_count_floor_6f_80x60": (6, 60, 80),
}


def _sizes(count: int, height: int, width: int) -> npt.NDArray[np.int64]:
    """The content size and canvas a serving engine passes for the clip."""
    canvas = _VIDEO.canvas_size(height, width, count)
    content = _VIDEO.content_size(height, width, *canvas, count)
    return np.array([content, canvas], np.int64)


def _check_clip(
    preprocess_video: CompiledCallable[..., Any],
    case: str,
    frames: list[Image.Image],
) -> None:
    """Checks the graph's run over each temporal patch of the clip against
    the rows MAX serve's video processor gives that patch."""
    rgb = [np.asarray(frame.convert("RGB")) for frame in frames]
    patches, (grid_t, grid_h, grid_w) = _VIDEO.preprocess(rgb)
    height, width = rgb[0].shape[:2]
    sizes = Buffer.from_numpy(_sizes(len(rgb), height, width))
    # The engine decodes frames as RGBA with alpha 255, and fills an odd
    # clip's last temporal patch with its last frame.
    rgba = [np.dstack([f, np.full(f.shape[:2], 255, np.uint8)]) for f in rgb]
    rgba += rgba[-1:] * (len(rgba) % _VIDEO.temporal_patch_size)
    step = _VIDEO.temporal_patch_size
    rows = grid_h * grid_w
    assert len(rgba) == grid_t * step
    for t in range(grid_t):
        pixels = Buffer.from_numpy(np.stack(rgba[t * step : (t + 1) * step]))
        outputs = preprocess_video.execute_raw(pixels, sizes)
        served = _packed(
            patches[t * rows : (t + 1) * rows], (1, grid_h, grid_w)
        )
        check(preprocess_video, f"{case}[{t}]", outputs, served)


@pytest.mark.parametrize("case", sorted(_CLIPS))
def test_each_temporal_patch_matches_the_served_clip(
    preprocess_video: CompiledCallable[..., Any], case: str
) -> None:
    count, height, width = _CLIPS[case]
    frames = [scene(height, width, seed=seed) for seed in range(count)]
    _check_clip(preprocess_video, case, frames)


def test_a_chart_clip_matches_the_served_clip(
    preprocess_video: CompiledCallable[..., Any],
) -> None:
    """A clip of charts, downscaled to the entry cap, matches too."""
    frames = [chart(1800, 2400, seed=seed) for seed in range(4)]
    _check_clip(preprocess_video, "chart_4f_2400x1800", frames)


def test_the_frame_count_moves_the_content_size() -> None:
    """The case above that pins why the engine passes the content size:
    the frames' still would grow, the clip's frames do not."""
    count, height, width = _CLIPS["frame_count_floor_6f_80x60"]
    canvas = _VIDEO.canvas_size(height, width, count)
    assert _VIDEO.content_size(height, width, *canvas) != (
        _VIDEO.content_size(height, width, *canvas, count)
    )
