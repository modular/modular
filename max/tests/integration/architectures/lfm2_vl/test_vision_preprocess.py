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
"""Checks the LFM2-VL ``vision_preprocess`` graph against the served inputs.

A serving engine that runs the exported graph must feed the tower what MAX
serve does: the processor's patch rows, tiles first and the thumbnail last,
and the host tables ``Lfm2VlBatchProcessor`` builds from their grids. The
reference here resizes with Pillow's bicubic, which the graph's resize
matches bit for bit, and builds the tables with the helpers the batch
processor calls. Everything runs on the CPU.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from max.driver import CPU, Buffer
from max.engine import InferenceSession
from max.pipelines.architectures.lfm2_vl.batch_processor import (
    tile_position_weights,
)
from max.pipelines.architectures.lfm2_vl.position_tables import fold_blocks
from max.pipelines.architectures.lfm2_vl.vision_preprocess import (
    Lfm2VlProcessorConfig,
    lfm2_vl_vision_preprocess_spec,
)
from max.pipelines.lib.graph_specs import GraphRole, compile_and_init_graphs
from max.tensor.compilation import CompiledCallable
from PIL import Image
from test_common.vision_preprocess_parity import graph_inputs, noise, scene

_PATCH = 16
_TILE = 512
# `LiquidAI/d1-3B`'s `vision_position_grid`.
_SOURCE = 16


@pytest.fixture(scope="module")
def preprocess() -> CompiledCallable[..., Any]:
    role = GraphRole.VISION_PREPROCESS
    spec = lfm2_vl_vision_preprocess_spec(Lfm2VlProcessorConfig(), _SOURCE)
    session = InferenceSession(devices=[CPU()])
    return compile_and_init_graphs(session, {role: spec})[role]


# `(image, thumb_h, thumb_w, rows, cols)`: the layouts that
# `max/mach/crates/multimodal/tests/generate_lfm2_vl_goldens.py` computes from
# the reference processor. These are copies: when that script or the Rust
# layout changes, update them together with `lfm2_vl_layout_parity.rs`.
_CASES: dict[str, tuple[Image.Image, int, int, int, int]] = {
    "small_96x96": (scene(96, 96), 256, 256, 0, 0),
    "narrow_400x225": (scene(225, 400), 224, 384, 0, 0),
    "single_640x480": (noise(480, 640, "RGB"), 416, 576, 0, 0),
    "rgba_640x480": (scene(480, 640, "RGBA"), 416, 576, 0, 0),
    "tiles_1x2_1280x720": (scene(720, 1280), 384, 672, 1, 2),
    "strip_1x10_6000x100": (scene(100, 6000), 64, 3936, 1, 10),
    "tiles_2x2_724x724": (noise(724, 724, "RGB"), 512, 512, 2, 2),
    "tiles_2x1_777x1333": (scene(1333, 777), 640, 384, 2, 1),
    "tiles_3x2_1000x1500": (scene(1500, 1000), 608, 416, 3, 2),
}


def _rgb(image: Image.Image) -> Image.Image:
    """MAX's tokenizer's RGB: an RGBA image pasted on white."""
    if image.mode != "RGBA":
        return image.convert("RGB")
    white = Image.new("RGB", image.size, (255, 255, 255))
    white.paste(image, mask=image.split()[3])
    return white


def _patch_rows(run: Image.Image) -> npt.NDArray[np.float32]:
    """``convert_image_to_patches`` of a run, normalized to ``[-1, 1]``."""
    pixels = np.asarray(run, np.float32)
    pixels = (pixels - np.float32(127.5)) / np.float32(127.5)
    h, w = pixels.shape[0] // _PATCH, pixels.shape[1] // _PATCH
    return (
        pixels.reshape(h, _PATCH, w, _PATCH, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(h * w, -1)
    )


def _served(
    image: Image.Image, thumb_h: int, thumb_w: int, rows: int, cols: int
) -> list[npt.NDArray[Any]]:
    """The five tower inputs ``Lfm2VlBatchProcessor`` packs for the image.

    The tables come from the helpers the batch processor calls; the
    concatenation follows ``pack_vision_inputs``.
    """
    rgb = _rgb(image)
    runs: list[Image.Image] = []
    if rows:
        canvas = rgb.resize(
            (cols * _TILE, rows * _TILE), Image.Resampling.BICUBIC
        )
        runs += [
            canvas.crop(
                (c * _TILE, r * _TILE, (c + 1) * _TILE, (r + 1) * _TILE)
            )
            for r in range(rows)
            for c in range(cols)
        ]
    runs.append(rgb.resize((thumb_w, thumb_h), Image.Resampling.BICUBIC))
    pixels, weights, folds, lengths = [], [], [], []
    base = 0
    for run in runs:
        ph, pw = run.height // _PATCH, run.width // _PATCH
        pixels.append(_patch_rows(run))
        weights.append(tile_position_weights(ph, pw, _SOURCE))
        folds.append(fold_blocks(ph, pw) + base)
        lengths.append(ph * pw)
        base += ph * pw
    return [
        np.concatenate(pixels),
        np.concatenate(weights).astype(np.float32),
        np.concatenate([[0], np.cumsum(lengths)]).astype(np.uint32),
        np.array([max(lengths)], np.uint32),
        np.concatenate(folds).astype(np.uint32),
    ]


@pytest.mark.parametrize("case", sorted(_CASES))
def test_matches_the_served_inputs(
    preprocess: CompiledCallable[..., Any], case: str
) -> None:
    image, thumb_h, thumb_w, rows, cols = _CASES[case]
    pixels, _ = graph_inputs(image, (thumb_h, thumb_w))
    size = Buffer.from_numpy(np.array([thumb_h, thumb_w, rows, cols], np.int64))
    outputs = preprocess.execute_raw(pixels, size)
    paths = preprocess.out_tree.leaf_paths
    for path, got, want in zip(
        paths,
        outputs,
        _served(image, thumb_h, thumb_w, rows, cols),
        strict=True,
    ):
        values = got.to_numpy()
        assert values.dtype == want.dtype, f"{case}: {path}"
        np.testing.assert_array_equal(values, want, err_msg=f"{case}: {path}")
