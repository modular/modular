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
"""Generates the B-frame video fixtures and their PyAV decode references.

H.264 decode is bit-exact per spec, so the correctness bar for the in-engine
decoder on reordered (B-frame) streams is byte equality against PyAV's decode
of the same file. This script (re)generates, into `../testdata`:

- `tiny_32f_g4_bf2_8fps_64x64.mp4`: 32 frames, 8 fps, 64x64, libx264 with
  `bf=2 g=4 keyint_min=4 sc_threshold=0` (High profile) — a multi-keyframe
  REORDERED clip, the B-frame counterpart of the checked-in
  `tiny_32f_g4_8fps_64x64_nobframes.mp4`. Each frame carries its index as a
  distinct gradient so display order is observable in the pixels.
- `<fixture>.i420`: PyAV's decode of each B-frame fixture, in display order,
  as concatenated tightly-packed yuv420p planes (Y then U then V per frame,
  no row padding). One reference is also written for the existing
  `multimodal/testdata/tiny_16f_8fps_64x64.mp4` fixture.

Run from `max/mach/` with a Python that has `av` and `numpy`:

    python3 crates/vision-preprocess/parity/video_bframe_reference.py

The outputs are checked in; rerunning must be byte-stable given the same
PyAV/x264 build (the checked-in bytes are the source of truth either way).
"""

from pathlib import Path

import av
import numpy as np

TESTDATA = Path(__file__).resolve().parent.parent / "testdata"
MULTIMODAL_TESTDATA = TESTDATA.parent.parent / "multimodal" / "testdata"

WIDTH, HEIGHT, FPS, FRAMES = 64, 64, 8, 32
FIXTURE = TESTDATA / "tiny_32f_g4_bf2_8fps_64x64.mp4"


def frame_rgb(i: int) -> np.ndarray:
    """A deterministic per-frame-distinct gradient (same idea as the
    `_nobframes` fixtures: the frame index must be visible in the pixels)."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    r = (x * 4 + i * 16) % 256
    g = (y * 4 + i * 8) % 256
    b = np.full_like(x, (i * 12) % 256)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def encode_fixture() -> None:
    with av.open(str(FIXTURE), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width = WIDTH
        stream.height = HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "bf": "2",
            "g": "4",
            "keyint_min": "4",
            "sc_threshold": "0",
        }
        for i in range(FRAMES):
            frame = av.VideoFrame.from_ndarray(frame_rgb(i), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def dump_reference(mp4: Path) -> None:
    out = TESTDATA / (mp4.stem + ".i420")
    planes = []
    with av.open(str(mp4)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.has_b_frames, f"{mp4.name} has no B-frames"
        for frame in container.decode(stream):
            yuv = frame.reformat(format="yuv420p").to_ndarray()
            planes.append(yuv.tobytes())
    out.write_bytes(b"".join(planes))
    print(f"{out.name}: {len(planes)} frames, {out.stat().st_size} bytes")


if __name__ == "__main__":
    encode_fixture()
    dump_reference(FIXTURE)
    dump_reference(MULTIMODAL_TESTDATA / "tiny_16f_8fps_64x64.mp4")
