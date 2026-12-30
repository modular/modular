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
"""Generates the H.265/HEVC video fixtures and their PyAV RGB references.

MAX decodes video with PyAV and converts each frame with
``frame.to_ndarray(format="rgb24")``, so the correctness bar for the
engine's HEVC path is byte equality against exactly that. This script
(re)generates, into ``../testdata``:

- ``tiny_16f_g4_8fps_64x64_hvc1_bt709full.mp4``: 16 frames, 8 fps, libx265
  without B-frames, a keyframe every 4 frames, an ``hvc1`` sample entry, and
  a VUI tagging BT.709 full range. Exercises the keyframe-seek path and the
  colour tags.
- ``tiny_16f_g4_bf2_8fps_64x64_hev1.mp4``: the same pictures with B-frames
  (``bframes=2``), an ``hev1`` sample entry and no colour description.
  Exercises the decode-all path for reordered streams.
- ``tiny_8f_8fps_64x64_main10.mp4``: 8 frames of Main 10 (yuv420p10le),
  ``hvc1``, BT.709 limited range. Exercises the libswscale path PyAV takes
  for any format other than 8-bit 4:2:0.
- ``<fixture>.rgb``: PyAV 17's ``to_ndarray(format="rgb24")`` of every
  frame, in display order, concatenated.

Run from ``max/mach/`` with a Python that has ``av==17.0.1`` (MAX's pin, whose
wheel bundles FFmpeg 8.0 with libx265) and ``numpy``:

    python3 crates/vision-preprocess/parity/video_hevc_reference.py

The references must come from an x86-64 host, the architecture MAX serves
on: swscale's RGB conversion is SIMD code that rounds differently on arm64
(PyAV on Apple silicon moves full-range BT.709 values by one level). On
another architecture, regenerate only the references for the checked-in
clips with ``--references-only`` on an x86-64 host. The checked-in bytes are
the source of truth; rerunning the encode with another x265 build may
produce different (equally valid) fixtures.
"""

import platform
import sys
from pathlib import Path

import av
import numpy as np

TESTDATA = Path(__file__).resolve().parent.parent / "testdata"

WIDTH, HEIGHT, FPS = 64, 64, 8


def frame_rgb(i: int) -> np.ndarray:
    """A per-frame-distinct gradient, so display order shows in the pixels."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    r = (x * 4 + i * 16) % 256
    g = (y * 4 + i * 8) % 256
    b = np.full_like(x, (i * 12) % 256)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def encode(
    name: str,
    frames: int,
    tag: str,
    pix_fmt: str,
    x265_params: str,
) -> Path:
    path = TESTDATA / name
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("libx265", rate=FPS)
        stream.width = WIDTH
        stream.height = HEIGHT
        stream.pix_fmt = pix_fmt
        stream.codec_tag = tag
        stream.options = {"x265-params": x265_params, "preset": "fast"}
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(frame_rgb(i), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return path


def dump_reference(mp4: Path) -> None:
    out = mp4.with_suffix(".rgb")
    frames = []
    with av.open(str(mp4)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24").tobytes())
            fmt, cs, rng = (
                frame.format.name,
                frame.colorspace,
                frame.color_range,
            )
    out.write_bytes(b"".join(frames))
    print(
        f"{out.name}: {len(frames)} frames, {fmt}, colorspace {cs},"
        f" range {rng}, {out.stat().st_size} bytes"
    )


FIXTURES = [
    "tiny_16f_g4_8fps_64x64_hvc1_bt709full.mp4",
    "tiny_16f_g4_bf2_8fps_64x64_hev1.mp4",
    "tiny_8f_8fps_64x64_main10.mp4",
]


def main() -> None:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        sys.exit("references must be generated on x86-64; see the docstring")
    if "--references-only" in sys.argv[1:]:
        for name in FIXTURES:
            dump_reference(TESTDATA / name)
        return
    common = "log-level=error:keyint=4:min-keyint=4:scenecut=0:open-gop=0"
    for mp4 in [
        encode(
            "tiny_16f_g4_8fps_64x64_hvc1_bt709full.mp4",
            16,
            "hvc1",
            "yuv420p",
            f"{common}:bframes=0:colorprim=bt709:transfer=bt709"
            ":colormatrix=bt709:range=full",
        ),
        encode(
            "tiny_16f_g4_bf2_8fps_64x64_hev1.mp4",
            16,
            "hev1",
            "yuv420p",
            f"{common}:bframes=2:b-adapt=0",
        ),
        encode(
            "tiny_8f_8fps_64x64_main10.mp4",
            8,
            "hvc1",
            "yuv420p10le",
            f"{common}:bframes=0:colorprim=bt709:transfer=bt709"
            ":colormatrix=bt709:range=limited",
        ),
    ]:
        dump_reference(mp4)


if __name__ == "__main__":
    main()
