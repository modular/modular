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
"""Generates the variable-frame-rate HEVC fixtures and MAX's frames for them.

MAX selects a clip's sampled frames by presentation time in
``video_preprocessing.py`` ``_decode_frames_sampled``: the targets split
into up to 16 chunks, each seeking to its first target and walking forward.
On a variable-frame-rate clip that is not the frame at the sampled index,
and not always the frame one walk from the start would take. This script
runs MAX's own ``_decode_frames_sampled`` and ``sample_frame_indices``,
executed from MAX's source, and records which decoded frame MAX returns for
each sampled index. It pins itself to one CPU so libavcodec decodes on one
thread (see ``main``). It (re)generates, into ``../testdata``:

- ``tiny_vfr_36f_bf2_64x64_hvc1.mp4``: 36 frames, libx265 with B-frames, in
  a 1/19200 time base with frames lasting 640 ticks except every sixth,
  which lasts 992, and a first frame presented at 922 ticks (an empty edit,
  then the B-frame edit): the shape of the 12 s clip MiniMax's Provider
  Verifier sends.
- ``tiny_vfr_60f_g3_64x64_hev1.mp4``: 60 frames, no B-frames, a keyframe
  every 3 frames, an ``hev1`` sample entry, and frames of 960, 960 and 32
  ticks, so a keyframe sits 32 ticks after the frame before it. A chunk
  that seeks to such a keyframe cannot see that earlier frame, which a
  single walk would take.
- ``tiny_og_90f_k25_64x64_hvc1.mp4``: 90 constant-rate frames, libx265's
  default open GOPs (``open-gop=1``) with B-frames and a keyframe every 25:
  each clean-random-access keyframe is decoded before the RASL pictures
  presented ahead of it, which a decoder that starts there drops, so a
  chunk that seeks to it never returns them.
- ``tiny_vfr_og_60f_k12_64x64_hvc1.mp4``: the same open GOPs on the first
  fixture's variable frame rate.
- ``<fixture>.json``: the frame count, rate and presentation times, and per
  sampling rate MAX's indices and the display-order frame MAX returned for
  each (``rgb_frames`` lists the frames whose RGB the ``.rgb`` holds).
- ``<fixture>.rgb``: PyAV's ``to_ndarray(format="rgb24")`` of those frames,
  concatenated, generated on x86-64 (see ``video_hevc_reference.py``).

Run from ``max/mach/`` with ``av==17.0.1`` (MAX's pin) and ``numpy``:

    python3 crates/vision-preprocess/parity/video_vfr_reference.py

A clip that already exists is kept (delete it to re-encode); the JSON and
RGB are always regenerated.
``video_vfr_reference.py <clip.mp4> <out-prefix>`` writes the same JSON and
RGB for any other clip, for the engine's external-clip test.
"""

from __future__ import annotations
import __future__

import ast
import hashlib
import json
import logging
import math
import os
import platform
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt

HERE = Path(__file__).resolve().parent
TESTDATA = HERE.parent / "testdata"
REPO = next(p for p in HERE.parents if (p / "MODULE.bazel").is_file())
VISION = REPO / "max_private/minimax_m3/vision"
WIDTH = HEIGHT = 64
TIME_BASE = Fraction(1, 19200)
RATES = (0.2, 0.5, 1.0, 2.0, 5.0)


def load(path: Path, names: set[str], scope: dict[str, object]) -> None:
    """Executes the named top-level functions and constants of MAX's file."""
    tree = ast.parse(path.read_text())
    keep = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) in names for t in node.targets)
        )
    ]
    flags = __future__.annotations.compiler_flag
    exec(compile(ast.Module(keep, []), str(path), "exec", flags=flags), scope)


def max_functions() -> dict[str, object]:
    """MAX's sampler and sampled decode, with their imports in scope."""
    scope: dict[str, object] = {
        "math": math,
        "av": av,
        "np": np,
        "npt": npt,
        "os": os,
        "tempfile": tempfile,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "Fraction": Fraction,
        "logger": logging.getLogger("max_video"),
        "open_video_container": lambda source: av.open(source, mode="r"),
    }
    load(
        VISION / "video_sampling.py",
        {
            "_constant_mode_walk",
            "sample_frame_indices",
            "MIN_FRAMES",
            "MAX_FRAMES",
            "_EPS",
        },
        scope,
    )
    load(
        VISION / "video_preprocessing.py",
        {
            "_DEFAULT_VIDEO_DECODE_THREADS",
            "_video_decode_threads",
            "_frame_rgb24",
            "_decode_frames_sampled",
        },
        scope,
    )
    return scope


def frame_rgb(i: int) -> np.ndarray:
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    r = (x * 4 + i * 7) % 256
    g = (y * 4 + i * 5) % 256
    b = np.full_like(x, (i * 12) % 256)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def encode(
    path: Path,
    frames: int,
    tag: str,
    params: str,
    start: int,
    duration: Callable[[int], int],
) -> None:
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("libx265", rate=30)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.codec_tag = tag
        stream.time_base = TIME_BASE
        stream.codec_context.time_base = TIME_BASE
        stream.options = {
            "x265-params": f"log-level=error:scenecut=0:{params}",
            "preset": "fast",
        }
        pts = start
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(frame_rgb(i), format="rgb24")
            frame.pts = pts
            frame.time_base = TIME_BASE
            container.mux(stream.encode(frame))
            pts += duration(i)
        container.mux(stream.encode(None))


def references(path: Path, out: Path) -> None:
    fns = max_functions()
    sample, decode = fns["sample_frame_indices"], fns["_decode_frames_sampled"]
    frames, pts = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate, total = stream.average_rate, stream.frames
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            pts.append(frame.pts)
    assert len(frames) == total, (len(frames), total)
    # A real clip can repeat a picture; every frame showing the returned
    # pixels is then one MAX could have decoded.
    positions: dict[bytes, list[int]] = {}
    for k, f in enumerate(frames):
        positions.setdefault(hashlib.sha256(f.tobytes()).digest(), []).append(k)
    native_fps = float(rate)
    data = path.read_bytes()
    cases = []
    for fps in RATES:
        if fps > native_fps:
            continue
        indices = sample(total, native_fps, fps)
        got = decode(data, indices, native_fps, fns["_video_decode_threads"]())
        matches = [positions[hashlib.sha256(f.tobytes()).digest()] for f in got]
        case = {
            "fps": fps,
            "indices": indices,
            "frames": [m[0] for m in matches],
        }
        if any(len(m) > 1 for m in matches):
            case["alternatives"] = matches
        cases.append(case)
    selected = sorted({f for case in cases for f in case["frames"]})
    out.with_suffix(".rgb").write_bytes(
        b"".join(frames[f].tobytes() for f in selected)
    )
    meta = {
        "frames": total,
        "average_rate": str(rate),
        "rgb_frames": selected,
        "native_fps": native_fps,
        "pts": pts,
        "cases": cases,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    moved = sum(
        f != i
        for case in cases
        for f, i in zip(case["frames"], case["indices"], strict=True)
    )
    print(
        f"{path.name}: {total} frames at {rate}, {moved} frames off their index"
    )


FIXTURES = {
    "tiny_og_90f_k25_64x64_hvc1": dict(
        frames=90,
        tag="hvc1",
        params="open-gop=1:bframes=4:b-adapt=0:keyint=25:min-keyint=25",
        start=0,
        duration=lambda i: 640,
    ),
    "tiny_vfr_og_60f_k12_64x64_hvc1": dict(
        frames=60,
        tag="hvc1",
        params="open-gop=1:bframes=3:b-adapt=0:keyint=12:min-keyint=12",
        start=922,
        duration=lambda i: 992 if i % 6 == 5 else 640,
    ),
    "tiny_vfr_36f_bf2_64x64_hvc1": dict(
        frames=36,
        tag="hvc1",
        params="open-gop=0:bframes=2:b-adapt=0:keyint=12:min-keyint=12",
        start=922,
        duration=lambda i: 992 if i % 6 == 5 else 640,
    ),
    "tiny_vfr_60f_g3_64x64_hev1": dict(
        frames=60,
        tag="hev1",
        params="open-gop=0:bframes=0:keyint=3:min-keyint=3",
        start=0,
        duration=lambda i: 32 if i % 3 == 2 else 960,
    ),
}


def main() -> None:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        sys.exit("references must be generated on x86-64")
    # One CPU, so libavcodec's automatic thread count is 1. MAX also skips
    # decoding non-reference frames far from its next target, and with
    # frame threads the frames in flight make that skip drop frames it then
    # wanted, by an amount that depends on the host's core count. Mach models
    # the decode without that loss, which is what one thread gives.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    args = sys.argv[1:]
    if len(args) == 2:
        references(Path(args[0]), Path(args[1]))
        return
    for name, spec in FIXTURES.items():
        path = TESTDATA / f"{name}.mp4"
        if not path.exists():
            encode(path, **spec)
        references(path, path)


if __name__ == "__main__":
    main()
