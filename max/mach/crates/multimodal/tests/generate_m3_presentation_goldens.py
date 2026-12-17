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
"""Regenerates testdata/m3_presentation_goldens.json: what PyAV reports for
each clip header's timeline, and which frame MAX's chunked timestamp walk
decodes for each sampled index.

For every header in ``testdata/m3_clip_headers`` and
``testdata/m3_timestamp_headers`` it records PyAV's ``stream.frames``,
``stream.average_rate`` and time base, every packet's ``pts`` in
presentation order (the demuxer's post-edit-list times, which the decoded
frames carry), and, at each sampling rate, MAX's sampled indices
(``video_sampling.sample_frame_indices``, executed from MAX's source) and
the frame MAX's ``video_preprocessing._decode_frames_sampled`` takes for
each.

The headers carry no frame data (the file is padded with zeros so the
demuxer reaches every sample), so MAX's function cannot run on them. This
replays its control flow with libavformat doing the seeking: the targets
split into ``min(threads, n)`` chunks of ``ceil(n / threads)`` at MAX's
default thread count (read from MAX's source); each chunk opens the
container afresh and, when its first target is past 0, seeks backward to
``int(target / time_base)`` as MAX does; the packets the demuxer then
returns are the frames that chunk decodes, walked in presentation order
with MAX's ``t >= target - half`` rule. That holds when every packet after
the seek decodes to a frame, true of these clips, all closed GOPs: a demux
cannot see the RASL pictures a decoder drops after seeking to an open-GOP
keyframe. ``vision-preprocess/parity/video_vfr_reference.py`` checks the
rule, RASL drops included, against MAX's real function on decodable clips.

``timestamp_headers/vfr_hevc_bframes_emptyedit_816x720_12s.mp4`` is the
``ftyp`` and ``moov`` of ``12s_real.mp4`` from MiniMax's Provider Verifier:
HEVC with B-frames, an empty edit before the B-frame edit, and frames of
640 and 992 ticks.

Run from the repo root with ``av==17.0.1`` (MAX's pin):

    python3 max/mach/crates/multimodal/tests/generate_m3_presentation_goldens.py
"""

import ast
import io
import json
import math
import pathlib

import av

HERE = pathlib.Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "MODULE.bazel").is_file())
VISION = REPO / "max_private/minimax_m3/vision"
HEADER_DIRS = ("m3_clip_headers", "m3_timestamp_headers")
OUT = HERE / "testdata/m3_presentation_goldens.json"
RATES = (0.2, 0.5, 1.0, 2.0, 5.0)


def max_definitions(path: pathlib.Path, names: set[str]) -> dict[str, object]:
    """The named top-level functions and constants of MAX's file."""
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
    scope: dict[str, object] = {"math": math}
    exec(compile(ast.Module(keep, []), str(path), "exec"), scope)
    return scope


def chunked_walk(
    data: bytes,
    pts: list[int],
    native_fps: float,
    indices: list[int],
    threads: int,
) -> list[int]:
    """MAX's ``_decode_frames_sampled`` selection with libavformat seeking."""
    position = {p: k for k, p in enumerate(pts)}
    half = 0.5 / native_fps
    n_t = min(threads, len(indices))
    size = -(-len(indices) // n_t)
    out: list[int] = []
    for at in range(0, len(indices), size):
        targets = [i / native_fps for i in indices[at : at + size]]
        with av.open(io.BytesIO(data)) as container:
            stream = container.streams.video[0]
            tb = stream.time_base
            try:
                if targets[0] > 0:
                    container.seek(
                        int(targets[0] / tb), stream=stream, backward=True
                    )
            except av.error.FFmpegError:
                pass
            seen = sorted(
                packet.pts
                for packet in container.demux(stream)
                if packet.pts is not None
            )
        chosen: list[int] = []
        for p in seen:
            t = float(p * tb)
            while (
                len(chosen) < len(targets) and t >= targets[len(chosen)] - half
            ):
                chosen.append(position[p])
            if len(chosen) == len(targets):
                break
        chosen += [position[seen[-1]]] * (len(targets) - len(chosen))
        out += chosen
    return out


def main() -> None:
    sampling = max_definitions(
        VISION / "video_sampling.py",
        {
            "_constant_mode_walk",
            "sample_frame_indices",
            "MIN_FRAMES",
            "MAX_FRAMES",
            "_EPS",
        },
    )
    sample = sampling["sample_frame_indices"]
    assert callable(sample)
    threads = max_definitions(
        VISION / "video_preprocessing.py", {"_DEFAULT_VIDEO_DECODE_THREADS"}
    )["_DEFAULT_VIDEO_DECODE_THREADS"]
    assert isinstance(threads, int)
    clips = {}
    for directory in HEADER_DIRS:
        for path in sorted((HERE / "testdata" / directory).glob("*.mp4")):
            data = path.read_bytes() + bytes(96 << 20)
            with av.open(io.BytesIO(data)) as container:
                stream = container.streams.video[0]
                pts = sorted(
                    packet.pts
                    for packet in container.demux(stream)
                    if packet.pts is not None
                )
                rate, total, tb = (
                    stream.average_rate,
                    stream.frames,
                    stream.time_base,
                )
            native_fps = float(rate)
            selections = []
            for fps in RATES:
                indices = sample(total, native_fps, fps)
                selections.append(
                    {
                        "fps": fps,
                        "indices": indices,
                        "frames": chunked_walk(
                            data, pts, native_fps, indices, threads
                        ),
                    }
                )
            clips[f"{directory}/{path.name}"] = {
                "frames": total,
                "average_rate": str(rate),
                "timescale": tb.denominator,
                "pts": pts,
                "selections": selections,
            }
    OUT.write_text(json.dumps({"clips": clips}, separators=(",", ":")) + "\n")
    print(f"{OUT.name}: {len(clips)} clips")


if __name__ == "__main__":
    main()
