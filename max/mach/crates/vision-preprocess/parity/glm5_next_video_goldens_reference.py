#!/usr/bin/env python3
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
"""Generates `testdata/glm5_next/video_goldens.json` and its clips from MAX's
GLM-5.3-Flash video processor.

Runs MAX's own `Glm5NextVideoProcessor` (`glm5_next/vision/video_processor.py`)
on small synthetic H.264 clips, decoding them with MAX's shared PyAV decoder
(`pipelines/context/video.py`), and records what `src/glm5_next/video.rs` and
`multimodal::glm5_next::video` must reproduce: the sampled frame indices, the
timestamp labels `glm5_next/tokenizer.py` renders, the canvas, content size and
grid, and each temporal patch's rows (position-keyed hash plus sampled bit
patterns). It also pins `sample_frames` alone over a grid of clip lengths and
rates, and `canvas_size` with and without the entry cap.

The processor modules import only numpy, PIL and, for the decode, `av`
(PyAV 17.0.1, FFmpeg 8.0.1, MAX's pin); they load by path with no MAX install.
Usage, from the repo root, with `av`, `numpy` and `pillow` installed:

    python3 max/mach/crates/vision-preprocess/parity/glm5_next_video_goldens_reference.py

Regenerating needs the `glm5_next/vision/` package (`image_processor.py`,
`video_processor.py`, `geometry.py`) of the ModuleV3 migration (#109024); the
committed goldens and clips are what the Rust tests read.

The clips are rewritten from `synth_frame`, without B-frames; the checked-in
bytes are the source of truth when another x264 build encodes them differently.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Protocol

import av
import numpy as np

REPO = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "MODULE.bazel").is_file()
)
ARCH = REPO / "max/python/max/pipelines/architectures/glm5_next"
CONTEXT = REPO / "max/python/max/pipelines/context"
OUT = Path(__file__).resolve().parents[1] / "testdata/glm5_next"
ENTRY_CAP = 8192

CHECKPOINT_PROCESSOR_CONFIG = {
    "video_processor": {
        "do_rescale": True,
        "video_processor_type": "Glm5NextVideoProcessor",
        "patch_expand_factor": 1,
        "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "temporal_patch_size": 2,
        "patch_size": 14,
        "min_image_tokens": 16,
        "max_image_tokens": 240000,
        "fps": 2,
    }
}

# (name, width, height, fps, frames). Lengths, rates and aspect ratios chosen
# so the sampler takes each branch: a long clip, a rate under the target (the
# linspace-up branch), a clip too short for one frame at the target rate, an
# odd sampled count, a portrait and a tiny frame that upscales to the floor.
CLIPS = [
    ("walk_24fps", 96, 64, "24", 60),
    ("wide_30fps", 160, 120, "30", 90),
    ("slow_1fps", 64, 64, "1", 10),
    ("short_24fps", 128, 72, "24", 8),
    ("portrait_25fps", 100, 150, "25", 100),
    ("ntsc_15fps", 176, 144, "15", 45),
    ("odd_12fps", 80, 60, "12", 37),
    ("ntsc_2997", 112, 80, "30000/1001", 66),
]


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def package(name: str, path: Path) -> ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


package("maxctx", CONTEXT)
load("maxctx.exceptions", CONTEXT / "exceptions.py")
video_mod = load("maxctx.video", CONTEXT / "video.py")
for stub in ("max", "max.pipelines"):
    package(stub, REPO)
context_stub = types.ModuleType("max.pipelines.context")
context_stub.VideoSource = video_mod.VideoSource
context_stub.decode_video_frames = video_mod.decode_video_frames
sys.modules["max.pipelines.context"] = context_stub
package("glm5v", ARCH / "vision")
video_processor = load(
    "glm5v.video_processor", ARCH / "vision/video_processor.py"
)
image_processor = sys.modules["glm5v.image_processor"]


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def wsum64(words: np.ndarray) -> str:
    w = words.astype(np.uint64)
    i = np.arange(w.size, dtype=np.uint64)
    with np.errstate(over="ignore"):
        terms = (w ^ (i * np.uint64(0x9E3779B97F4A7C15))) * np.uint64(
            0xBF58476D1CE4E5B9
        )
        total = int(terms.sum(dtype=np.uint64))
    return f"{total:016x}"


def tensor_golden(arr: np.ndarray, samples: int = 64) -> dict[str, object]:
    flat = np.ascontiguousarray(arr).reshape(-1)
    assert flat.dtype == np.float32
    bits = flat.view(np.uint32).astype(np.int64)
    idx = np.unique(
        np.linspace(0, flat.size - 1, samples).round().astype(np.int64)
    )
    return {
        "len": int(flat.size),
        "wsum64": wsum64(flat.view(np.uint32)),
        "sample_indices": idx.tolist(),
        "sample_values": bits[idx].tolist(),
    }


def synth_frame(i: int, w: int, h: int, seed: int) -> np.ndarray:
    """Smooth gradients that drift with the frame index, plus a moving block
    and mild noise, so every frame differs and chroma carries detail."""
    rng = np.random.default_rng(seed * 1000 + i)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    base = np.stack(
        [
            128 + 100 * np.sin((x + 3 * i) / 17.0) * np.cos(y / 23.0),
            128 + 90 * np.cos((x + y + 2 * i) / 31.0),
            128 + 80 * np.sin(x * y / 900.0 + i / 7.0),
        ],
        axis=-1,
    )
    frame = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(
        np.uint8
    )
    bx = (i * 5) % max(1, w - 16)
    frame[h // 3 : h // 3 + 12, bx : bx + 14] = (250, 30, 30)
    return frame


def encode(
    path: Path, w: int, h: int, fps: str, frames: int, seed: int
) -> bytes:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps))
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        # No B-frames: Mach's OpenH264 decodes a B-frame-free stream bit for bit as
        # libavcodec does, where x264's b-pyramid streams drift by localized
        # pixels (docs/multimodal.md).
        stream.options = {"crf": "20", "preset": "medium", "bf": "0"}
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(
                synth_frame(i, w, h, seed), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path.read_bytes()


class VideoProcessor(Protocol):
    """The slice of `Glm5NextVideoProcessor` this script calls."""

    def decode(
        self, source: bytes
    ) -> tuple[list[np.ndarray], list[int], float]: ...

    def preprocess(
        self, frames: list[np.ndarray]
    ) -> tuple[np.ndarray, tuple[int, int, int]]: ...

    def canvas_size(
        self, height: int, width: int, num_frames: int | None = None
    ) -> tuple[int, int]: ...

    def content_size(
        self,
        height: int,
        width: int,
        canvas_height: int,
        canvas_width: int,
        num_frames: int | None = None,
    ) -> tuple[int, int]: ...

    def num_image_tokens(self, grid_thw: tuple[int, int, int]) -> int: ...

    def sample_frames(
        self,
        total_num_frames: int,
        native_fps: float,
        duration: float | None = None,
        target_fps: float | None = None,
        max_frames: int | None = None,
    ) -> np.ndarray: ...


def processor(entry_cap: int | None = ENTRY_CAP) -> VideoProcessor:
    return video_processor.Glm5NextVideoProcessor.from_processor_config(
        CHECKPOINT_PROCESSOR_CONFIG, max_entry_tokens=entry_cap
    )


def clip_case(
    name: str, w: int, h: int, fps: str, frames: int, seed: int
) -> dict:
    path = OUT / f"video_{name}.mp4"
    raw = encode(path, w, h, fps, frames, seed)
    proc = processor()
    decoded, indices, native_fps = proc.decode(raw)
    patches, grid = proc.preprocess(decoded)
    grid_t, grid_h, grid_w = grid
    rows = grid_h * grid_w
    stamps = [i / native_fps for i in indices[::2]][:grid_t]
    canvas = proc.canvas_size(h, w, len(decoded))
    content = proc.content_size(h, w, *canvas, len(decoded))
    info = video_mod.probe_video(raw, 24.0)
    print(
        f"{name}: {w}x{h} {info.num_frames}f @ {native_fps:.4f} -> indices {indices} "
        f"canvas {canvas} content {content} grid {grid}",
        flush=True,
    )
    return {
        "file": path.name,
        "width": w,
        "height": h,
        "total_frames": info.num_frames,
        "native_fps": native_fps,
        "frame_indices": [int(i) for i in indices],
        "labels": [f"{t:.1f} seconds" for t in stamps],
        "canvas_hw": list(canvas),
        "content_hw": list(content),
        "grid_thw": [int(v) for v in grid],
        "tokens_per_run": proc.num_image_tokens((1, grid_h, grid_w)),
        "patches": [
            tensor_golden(patches[t * rows : (t + 1) * rows])
            for t in range(grid_t)
        ],
    }


def sampler_cases() -> list[dict]:
    proc = processor()
    cases = []
    rates = [
        0.5,
        1.0,
        2.0,
        5.0,
        12.0,
        15.0,
        23.976023976023978,
        24.0,
        25.0,
        29.97002997002997,
        30.0,
        50.0,
        59.94005994005994,
        60.0,
    ]
    totals = [
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        11,
        16,
        23,
        24,
        25,
        30,
        31,
        47,
        48,
        61,
        90,
        100,
        150,
        241,
        300,
        480,
        901,
        3000,
    ]
    for fps in rates:
        for total in totals:
            for max_frames in (None, 6):
                indices = proc.sample_frames(
                    total, fps, duration=total / fps, max_frames=max_frames
                )
                cases.append(
                    {
                        "total": total,
                        "fps": fps,
                        "max_frames": max_frames,
                        "indices": [int(i) for i in indices],
                    }
                )
    # The reference's own duration fallback, taken when no duration is given.
    for total, fps in [(10, 1.0), (50, 24.0), (3, 30.0)]:
        cases.append(
            {
                "total": total,
                "fps": fps,
                "max_frames": None,
                "duration": None,
                "indices": [int(i) for i in proc.sample_frames(total, fps)],
            }
        )
    return cases


def canvas_cases() -> list[dict]:
    cases = []
    sizes = [
        (64, 64),
        (120, 160),
        (480, 640),
        (720, 1280),
        (1080, 1920),
        (2160, 3840),
        (4320, 7680),
        (3000, 40),
        (17, 900),
    ]
    for entry_cap in (None, ENTRY_CAP, 1000):
        proc = processor(entry_cap)
        for h, w in sizes:
            for frames in (2, 16, 64, 600):
                try:
                    canvas = list(proc.canvas_size(h, w, frames))
                    content = list(proc.content_size(h, w, *canvas, frames))
                except ValueError:
                    canvas = content = None
                cases.append(
                    {
                        "h": h,
                        "w": w,
                        "frames": frames,
                        "entry_cap": entry_cap,
                        "canvas_hw": canvas,
                        "content_hw": content,
                    }
                )
    return cases


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clips = [
        clip_case(name, w, h, fps, frames, seed)
        for seed, (name, w, h, fps, frames) in enumerate(CLIPS)
    ]
    goldens = {
        "clips": clips,
        "sampler_cases": sampler_cases(),
        "canvas_cases": canvas_cases(),
    }
    (OUT / "video_goldens.json").write_text(
        json.dumps(goldens, separators=(",", ":")) + "\n"
    )
    print(
        f"wrote {len(clips)} clips, {len(goldens['sampler_cases'])} sampler cases"
    )


if __name__ == "__main__":
    main()
