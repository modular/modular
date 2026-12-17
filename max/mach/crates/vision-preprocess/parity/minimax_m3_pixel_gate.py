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
"""Measures resize drift on decoded runtime tensors and writes numerical references.

Run with the same MAX interpreter as minimax_m3_goldens_reference.py.
Use --media-dir for real images and videos; all decoded inputs are saved so
subsequent comparisons use identical pixels without conflating decoders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt
import torch
from max.driver import float32_to_bfloat16_as_uint16
from max_preprocessing import resize
from minimax_m3_goldens_reference import RESIZE_CASES, synth_rgb

# isort: split

from minimax_m3.vision import preprocessing
from minimax_m3.vision.video_preprocessing import (
    pad_temporal,
    preprocess_video_frames,
)
from minimax_m3_pixel_metrics import (
    IMAGE_ATOL,
    RAW_ATOL,
    UINT8_ATOL,
    VIDEO_ATOL,
    compare,
)
from PIL import Image


def torch_resize(
    frames: npt.NDArray, size: tuple[int, int], **_: object
) -> npt.NDArray:
    """Runs the pre-101812 resize arithmetic on the same decoded input."""
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    return (
        torch.nn.functional.interpolate(
            tensor,
            size=size,
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        .numpy()
        .transpose(0, 2, 3, 1)
    )


def normalized_rows(
    frames: npt.NDArray, image: bool
) -> tuple[npt.NDArray, tuple[int, int, int]]:
    """Normalizes, temporally pads and packs the pixels as the encoder sees them."""
    frames = frames.astype(np.float32)
    if image:
        frames = np.clip(np.rint(frames), 0, 255)
    chw = preprocessing.normalize(frames.transpose(0, 3, 1, 2))
    rows, grid = preprocessing.patchify(pad_temporal(chw))
    return torch.from_numpy(rows).bfloat16().float().numpy(), grid


def write_case(
    out: Path,
    name: str,
    frames: npt.NDArray,
    target: tuple[int, int],
    image: bool,
    normalized_atol: float | None,
    *,
    include_baseline: bool = True,
) -> dict[str, object]:
    """Writes full arrays and stage distributions for one decoded input."""
    current = resize(frames, target, channels_last=True)
    old = torch_resize(frames, target)
    current_rows, grid = normalized_rows(current, image)
    old_rows, old_grid = normalized_rows(old, image)
    assert grid == old_grid
    # Exercise the runtime packing path independently of the stage measurements.
    runtime_frames = np.clip(np.rint(current), 0, 255) if image else current
    runtime_rows, runtime_grid = preprocess_video_frames(
        runtime_frames, min_pixels=28 * 28, max_pixels=target[0] * target[1]
    )
    runtime_bf16 = (
        float32_to_bfloat16_as_uint16(runtime_rows).astype(np.uint32) << 16
    ).view(np.float32)
    assert runtime_grid == grid
    compare(current_rows, runtime_bf16, 0.0)
    record: dict[str, object] = {
        "name": name,
        "image": image,
        "source_thwc": list(frames.shape),
        "target_hw": list(target),
        "grid_thw": list(grid),
        "raw": compare(current, old, RAW_ATOL),
        "normalized": compare(current_rows, old_rows, normalized_atol),
    }
    if image:
        record["uint8"] = compare(
            np.clip(np.rint(current), 0, 255),
            np.clip(np.rint(old), 0, 255),
            UINT8_ATOL,
        )
    arrays = [
        ("input.u8", frames.astype("u1")),
        ("resize.f32", current.astype("<f4")),
        ("pixels.f32", current_rows.astype("<f4")),
    ]
    if include_baseline:
        arrays.append(("before.f32", old_rows.astype("<f4")))
    for suffix, array in arrays:
        data = np.ascontiguousarray(array).tobytes()
        filename = f"{name}.{suffix}"
        (out / filename).write_bytes(data)
        record[suffix] = {
            "file": filename,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--media-dir", type=Path)
    inputs.add_argument("--ci-fixtures", action="store_true")
    parser.add_argument("--measure-only", action="store_true")
    parser.add_argument("--max-revision", required=True)
    args = parser.parse_args()
    args.image_atol = None if args.measure_only else IMAGE_ATOL
    args.video_atol = None if args.measure_only else VIDEO_ATOL
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, (w, h, dw, dh) in enumerate(
        () if args.ci_fixtures else RESIZE_CASES
    ):
        cases.append(
            write_case(
                args.out,
                f"resize-{i}",
                synth_rgb(w, h)[None],
                (dh, dw),
                True,
                args.image_atol,
            )
        )
    if args.ci_fixtures:
        frame = synth_rgb(42, 35)
        for name, frames, is_image in (
            ("image", frame[None], True),
            ("video", np.stack([frame, np.flip(frame, axis=1)]), False),
        ):
            cases.append(
                write_case(
                    args.out,
                    name,
                    frames,
                    (28, 28),
                    is_image,
                    args.image_atol if is_image else args.video_atol,
                    include_baseline=False,
                )
            )
    if args.media_dir:
        paths = sorted(
            p
            for p in args.media_dir.rglob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".mp4"}
        )
        if not paths:
            raise ValueError("--media-dir contains no images or videos")
        for i, path in enumerate(paths):
            is_image = path.suffix.lower() != ".mp4"
            if is_image:
                frames = np.array(Image.open(path).convert("RGB"))[None]
            else:
                with av.open(str(path)) as container:
                    decoded = []
                    for j, frame in enumerate(container.decode(video=0)):
                        if j % 24 == 0:
                            decoded.append(frame.to_ndarray(format="rgb24"))
                        if len(decoded) == 4:
                            break
                    if not decoded:
                        raise ValueError(f"no video frames decoded: {path}")
                    frames = np.stack(decoded)
            for tier in (336, 672):
                target = preprocessing.smart_resize(
                    *frames.shape[1:3], max_long_side_pixel=tier
                )
                record = write_case(
                    args.out,
                    f"media-{i}-{tier}",
                    frames,
                    target,
                    is_image,
                    args.image_atol if is_image else args.video_atol,
                )
                record["source"] = path.name
                record["source_sha256"] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                cases.append(record)
    levels = np.broadcast_to(
        np.arange(256, dtype=np.float32), (1, 3, 1, 256)
    ).copy()
    normalized = (
        torch.from_numpy(preprocessing.normalize(levels))
        .bfloat16()
        .float()
        .numpy()
    )
    adjacent_bound = float(np.diff(normalized, axis=-1).max())
    if adjacent_bound > IMAGE_ATOL:
        raise AssertionError(
            f"CLIP/bf16 adjacent-level bound changed: {adjacent_bound}"
        )
    report = {
        "max_revision": args.max_revision,
        "adjacent_uint8_bf16_bound": adjacent_bound,
        "numpy": np.__version__,
        "raw_atol": RAW_ATOL,
        "image_atol": args.image_atol,
        "video_atol": args.video_atol,
        "normalized_gate_enforced": not args.measure_only,
        "rtol": 0,
        "torch": torch.__version__,
        "cases": cases,
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "cases": len(cases),
                "max_raw": max(c["raw"]["max_abs"] for c in cases),
                "max_normalized": max(
                    c["normalized"]["max_abs"] for c in cases
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
