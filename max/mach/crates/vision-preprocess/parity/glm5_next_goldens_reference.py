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
"""Generates `testdata/glm5_next/` from MAX's GLM-5.3-Flash image processor.

Runs MAX's own `Glm5NextImageProcessor` (`glm5_next/vision/image_processor.py`) and
the tower-input geometry (`glm5_next/vision/geometry.py`) on a fixed set
of images and records what `src/glm5_next.rs` must reproduce bit for bit:
the patch grid, token count, `pixel_values` (FNV-1a of the float32 bytes plus
a strided sample of bit patterns), `(h, w)` positions, `cu_seqlens` and
`max_seqlen`. It also pins Pillow's uint8 BICUBIC resize on its own, and the
token-budget `smart_resize` on sizes no committed image covers.

Both modules import only numpy and PIL, so they load by path with no MAX
install. Usage, from the repo root:

    python3 max/mach/crates/vision-preprocess/parity/glm5_next_goldens_reference.py

Regenerating needs the `glm5_next/vision/` package (`image_processor.py`,
`video_processor.py`, `geometry.py`) of the ModuleV3 migration (#109024); the
committed goldens and clips are what the Rust tests read.

It rewrites the small committed images and `goldens.json`. The synthetic
cases are regenerated in the Rust test from `synth_image`, mirrored here.
"""

from __future__ import annotations

import importlib.util
import io
import json
import struct
import sys
import zlib
from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np
from PIL import Image

REPO = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "MODULE.bazel").is_file()
)
ARCH = REPO / "max/python/max/pipelines/architectures/glm5_next"
OUT = Path(__file__).resolve().parents[1] / "testdata/glm5_next"
CHECKPOINT_PROCESSOR_CONFIG = {
    "image_processor": {
        "do_rescale": True,
        "patch_expand_factor": 1,
        "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "temporal_patch_size": 2,
        "patch_size": 14,
        "min_image_tokens": 16,
        "max_image_tokens": 8000,
        "image_processor_type": "Glm5NextImageProcessor",
    }
}


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


image_processor = load(
    "glm5_image_processor", ARCH / "vision/image_processor.py"
)
vision_geometry = load("glm5_vision_geometry", ARCH / "vision/geometry.py")


def synth_image(w: int, h: int) -> np.ndarray:
    """Mirrors `synth_image` in `src/glm5_next/tests.rs`: smooth tiles plus
    quadratic terms that alias into near-noise, all integer ops."""
    y, x = np.mgrid[0:h, 0:w].astype(np.uint64)
    r = (x * x * 7 + y * 13 + (x * y) // 5) % 256
    g = (x * 3 + y * y * 11 + 77) % 256
    b = ((x // 16 + y // 16) % 2) * 200 + (x + y) % 56
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def smooth_image(w: int, h: int, seed: int, noise: float = 12.0) -> np.ndarray:
    """A photo-like image for the committed lossy files: low-frequency
    gradients plus mild noise, so JPEG keeps real chroma detail."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    base = np.stack(
        [
            128 + 100 * np.sin(x / 17.0) * np.cos(y / 23.0),
            128 + 90 * np.cos((x + y) / 31.0),
            128 + 80 * np.sin(x * y / 900.0),
        ],
        axis=-1,
    )
    return np.clip(base + rng.normal(0, noise, base.shape), 0, 255).astype(
        np.uint8
    )


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def wsum64(words: np.ndarray) -> str:
    """Position-keyed wrapping sum over 32-bit words, mirrored by `wsum64`
    in the Rust test: `sum((w ^ i * K1) * K2) mod 2^64`. FNV-1a is
    sequential and takes minutes in Python on a 150 MB patch tensor."""
    w = words.astype(np.uint64)
    i = np.arange(w.size, dtype=np.uint64)
    with np.errstate(over="ignore"):
        terms = (w ^ (i * np.uint64(0x9E3779B97F4A7C15))) * np.uint64(
            0xBF58476D1CE4E5B9
        )
        total = int(terms.sum(dtype=np.uint64))
    return f"{total:016x}"


def tensor_golden(
    arr: np.ndarray, *, full_limit: int, samples: int = 64
) -> dict[str, object]:
    flat = np.ascontiguousarray(arr).reshape(-1)
    raw = flat.tobytes()
    out: dict[str, object] = {"len": int(flat.size)}
    if flat.dtype == np.float32:
        out["wsum64"] = wsum64(flat.view(np.uint32))
    else:
        out["fnv1a64"] = fnv1a64(raw)
    as_key = (
        flat.view(np.uint32).astype(np.int64)
        if flat.dtype == np.float32
        else flat.astype(np.int64)
    )
    if flat.size <= full_limit:
        out["full"] = as_key.tolist()
    else:
        idx = np.unique(
            np.linspace(0, flat.size - 1, samples).round().astype(np.int64)
        )
        out["sample_indices"] = idx.tolist()
        out["sample_values"] = as_key[idx].tolist()
    return out


class ImageProcessor(Protocol):
    """The slice of `Glm5NextImageProcessor` this script calls."""

    merge_size: int

    def canvas_size(self, height: int, width: int) -> tuple[int, int]: ...

    def content_size(
        self, height: int, width: int, canvas_height: int, canvas_width: int
    ) -> tuple[int, int]: ...

    def preprocess(
        self, image: Image.Image
    ) -> tuple[np.ndarray, tuple[int, int, int]]: ...

    def num_image_tokens(self, grid_thw: tuple[int, int, int]) -> int: ...


def processor() -> ImageProcessor:
    return image_processor.Glm5NextImageProcessor.from_processor_config(
        CHECKPOINT_PROCESSOR_CONFIG
    )


def image_case(name: str, source: dict, image: Image.Image) -> dict:
    proc = processor()
    width, height = image.size
    canvas = proc.canvas_size(height, width)
    content = proc.content_size(height, width, *canvas)
    patches, grid = proc.preprocess(image)
    grids = np.array([grid], dtype=np.int64)
    cu = vision_geometry.vision_cu_seqlens(grids)
    positions = vision_geometry.vision_position_ids(grids, proc.merge_size)
    print(
        f"{name}: {width}x{height} -> content {content} canvas {canvas} "
        f"grid {grid} tokens {proc.num_image_tokens(grid)}",
        flush=True,
    )
    return {
        "name": name,
        "source": source,
        "width": width,
        "height": height,
        "canvas_hw": list(canvas),
        "content_hw": list(content),
        "grid_thw": list(grid),
        "num_image_tokens": proc.num_image_tokens(grid),
        "num_patches": int(patches.shape[0]),
        "pixel_values": tensor_golden(patches, full_limit=0),
        "positions": tensor_golden(positions, full_limit=512),
        "cu_seqlens": cu.astype(np.int64).tolist(),
        "max_seqlen": int(np.diff(cu.astype(np.int64)).max()),
    }


def save(name: str, image: Image.Image, **kwargs) -> bytes:
    buf = io.BytesIO()
    image.save(buf, **kwargs)
    data = buf.getvalue()
    (OUT / name).write_bytes(data)
    return data


def file_cases() -> list[dict]:
    cases = []

    def add(case_name: str, file_name: str, data: bytes) -> None:
        image = Image.open(io.BytesIO(data))
        image.load()
        cases.append(
            image_case(case_name, {"kind": "file", "file": file_name}, image)
        )

    # Inside the budget: padded, never resized.
    add(
        "landscape_png",
        "landscape.png",
        save(
            "landscape.png",
            Image.fromarray(smooth_image(203, 124, 4, noise=2.0)),
            format="PNG",
        ),
    )
    add(
        "portrait_jpeg",
        "portrait.jpg",
        save(
            "portrait.jpg",
            Image.fromarray(smooth_image(180, 317, 1)),
            format="JPEG",
            quality=85,
        ),
    )
    # Alpha is dropped by convert("RGB"), not composited.
    rgba = np.concatenate(
        [
            synth_image(150, 90).astype(np.uint16),
            (synth_image(150, 90)[..., :1].astype(np.uint16) * 3) % 256,
        ],
        axis=-1,
    ).astype(np.uint8)
    add(
        "rgba_png",
        "rgba.png",
        save("rgba.png", Image.fromarray(rgba, "RGBA"), format="PNG"),
    )
    add(
        "gray_png",
        "gray.png",
        save(
            "gray.png",
            Image.fromarray(synth_image(121, 77)[..., 0], "L"),
            format="PNG",
        ),
    )
    # Below the 16-token floor: upscaled, so the resize runs.
    add(
        "tiny_png",
        "tiny.png",
        save("tiny.png", Image.fromarray(synth_image(10, 7)), format="PNG"),
    )
    add(
        "tiny_wide_jpeg",
        "tiny_wide.jpg",
        save(
            "tiny_wide.jpg",
            Image.fromarray(smooth_image(41, 9, 2)),
            format="JPEG",
            quality=90,
        ),
    )
    add(
        "small_gray_jpeg",
        "small_gray.jpg",
        save(
            "small_gray.jpg",
            Image.fromarray(smooth_image(64, 48, 3)[..., 1], "L"),
            format="JPEG",
            quality=80,
        ),
    )
    # 16-bit RGB: Pillow keeps the high byte of each sample, where the image
    # crate would round v / 257; the +200 makes the two disagree.
    rgb16 = synth_image(60, 45).astype(np.uint16) * 255 + np.uint16(200)
    buf16 = _png16(rgb16)
    (OUT / "rgb16.png").write_bytes(buf16)
    add("rgb16_png", "rgb16.png", buf16)
    return cases


def _png16(rgb16: np.ndarray) -> bytes:
    """A 16-bit RGB PNG; Pillow cannot write one, so encode it by hand."""
    h, w, _ = rgb16.shape
    raw = b"".join(
        b"\x00" + rgb16[row].astype(">u2").tobytes() for row in range(h)
    )

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


SYNTH_CASES = [
    # (name, w, h): upscales below the floor, downscales above the cap.
    ("synth_small_upscale", 100, 60),
    ("synth_huge_landscape", 3100, 2300),
    ("synth_huge_tall", 1500, 5000),
]


def synth_cases() -> list[dict]:
    return [
        image_case(
            name,
            {"kind": "synth", "w": w, "h": h},
            Image.fromarray(synth_image(w, h)),
        )
        for name, w, h in SYNTH_CASES
    ]


RESIZE_CASES = [
    # (in_w, in_h, out_w, out_h)
    (97, 61, 211, 143),
    (640, 480, 123, 77),
    (300, 200, 150, 400),
    (300, 200, 300, 77),
    (300, 200, 451, 200),
    (5, 3, 1, 1),
    (1, 1, 7, 5),
    (1000, 37, 999, 38),
]


def resize_cases() -> list[dict]:
    out = []
    for in_w, in_h, out_w, out_h in RESIZE_CASES:
        resized = np.asarray(
            Image.fromarray(synth_image(in_w, in_h)).resize(
                (out_w, out_h), Image.Resampling.BICUBIC
            ),
            dtype=np.uint8,
        )
        out.append(
            {
                "in_wh": [in_w, in_h],
                "out_wh": [out_w, out_h],
                "fnv1a64": fnv1a64(resized.tobytes()),
            }
        )
    return out


GRID_SIZES = [
    (1, 1),
    (28, 28),
    (27, 29),
    (224, 224),
    (1000, 1000),
    (2508, 2508),
    (2600, 2600),
    (4000, 3000),
    (3000, 4000),
    (8000, 8000),
    (1, 100000),
    (300000, 1),
    (3, 500),
    (113, 7),
    (6000, 2000),
    (2047, 3061),
]


def grid_cases() -> list[dict]:
    proc = processor()
    out = []
    for h, w in GRID_SIZES:
        canvas = proc.canvas_size(h, w)
        content = proc.content_size(h, w, *canvas)
        out.append(
            {
                "hw": [h, w],
                "canvas_hw": list(canvas),
                "content_hw": list(content),
            }
        )
    return out


def batch_case() -> dict:
    """One tower launch of three images, as `_encode_images` packs it."""
    grids = np.array([[1, 4, 6], [1, 8, 4], [1, 2, 2]], dtype=np.int64)
    cu = vision_geometry.vision_cu_seqlens(grids)
    positions = vision_geometry.vision_position_ids(grids, 2)
    return {
        "grid_thw": grids.tolist(),
        "positions": positions.reshape(-1).astype(np.int64).tolist(),
        "cu_seqlens": cu.astype(np.int64).tolist(),
        "max_seqlen": int(np.diff(cu.astype(np.int64)).max()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    goldens = {
        "comment": (
            "Generated by parity/glm5_next_goldens_reference.py from MAX's "
            "glm5_next image processor; do not edit."
        ),
        "pillow": Image.__version__,
        "image_cases": file_cases() + synth_cases(),
        "resize_cases": resize_cases(),
        "grid_cases": grid_cases(),
        "batch_case": batch_case(),
    }
    (OUT / "goldens.json").write_text(json.dumps(goldens) + "\n")


if __name__ == "__main__":
    main()
