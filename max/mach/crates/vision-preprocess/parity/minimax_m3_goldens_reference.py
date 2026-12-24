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
"""Generates current MAX pixel references for the MiniMax-M3 image port.

Requires an explicit output path.

Ground truth is MAX's serving code, imported for real:

- `minimax_m3.vision_processor.MiniMaxM3ImageProcessor`, which runs
  `to_rgb(open_image(bytes))`, `preprocess_image` and
  `float32_to_bfloat16_as_uint16`, exactly as MAX Serve's tokenizer calls it.
- `minimax_m3.vision_batching.MiniMaxM3VisionBatching._pack_vision_graph_inputs`,
  called with a CPU device, for a packed multi-image launch.
- `minimax_m3.vision_rope` `rope_pos_ids` / `vision_cu_seqlens` for clip
  grids, which split into attention segments.

It needs MAX, so run it with the `//max_private:max_private.venv`
interpreter:

    "$MAXPY" max/mach/crates/vision-preprocess/parity/minimax_m3_goldens_reference.py --out /tmp/m3-goldens.json

`--make-fixtures` rewrites the small PNG and JPEG fixtures in
`testdata/minimax_m3/` first. The `jpeg` section records Pillow's decode of
every checked-in JPEG, which the port must reproduce bit for bit. The
`resize` section runs MAX's native `resize` (image rounded, video float)
on a synthetic image both sides generate, which
`minimax::tests::the_resize_matches_max_bit_for_bit` checks.
`--resize-sweep N --sweep-out FILE` writes N more such cases, seeded and up to
camera sizes, which `minimax::tests::resize_sweep_matches_max` checks when
`M3_VISION_RESIZE_SWEEP` names the file.
`--fixtures-dir DIR` adds an `external` section over a fixture set's
`manifest.json` (identity-size images at the default tier), which
`minimax::tests::external_fixtures_match_max` checks when
`M3_VISION_FIXTURES_DIR` points at the same directory. `--resize-dump DIR`
also writes MAX's post-resize uint8 pixels of the resized fixtures there, for
`compare_resize.py`-style measurement; they are not gated.

Hashes are `multimodal::content_key(bytes, 0)`: XXH3-64 over the array's
little-endian bytes followed by eight zero bytes, as a signed 64-bit integer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xxhash
from max.driver import CPU
from max.dtype import DType

# max.pipelines before minimax_m3: importing minimax_m3 first trips a circular
# import through register_all_models.
from max.pipelines.architectures.qwen2_5vl.nn.qwen_vl_utils import to_rgb
from max.pipelines.lib.tokenizer import open_image
from max_preprocessing import resize
from minimax_m3 import image_preprocessing as preprocessing
from minimax_m3 import vision_rope as rope
from minimax_m3.video_validation import (
    IMAGE_DEFAULT_MAX_LONG_SIDE_PIXEL,
    IMAGE_MAX_TOTAL_PIXELS,
)
from minimax_m3.vision_batching import MiniMaxM3VisionBatching
from minimax_m3.vision_processor import MiniMaxM3ImageProcessor
from PIL import Image

CRATE = Path(__file__).resolve().parents[1]
TESTDATA = CRATE / "testdata" / "minimax_m3"
# JPEGs whose Pillow decode the `jpeg` section pins: these fixtures and the
# truncation fixtures `truncated_jpeg_reference.py` writes.
JPEG_GLOBS = ["minimax_m3/*.jpg", "jpeg/*.jpg"]

# (file, max_long_side hint or None). Every checked-in fixture is laid out at
# its own size at the given tier, so MAX skips the resize and the port must
# match bit for bit, except the cases listed in RESIZED.
CASES = [
    ("noise_rgb_112x112.png", None),
    ("gray_L_168x112.png", None),
    ("gray_L_168x112.png", 168),
    ("rgba_sweep_112x140.png", None),
    ("palette_trns_112x112.png", None),
    ("rgb_trns_112x112.png", None),
    ("la_112x112.png", None),
    ("noise_rgb_150x100.png", None),
    ("photo_420_q90_140x112.jpg", None),
    ("photo_422_q75_150x100.jpg", None),
    ("photo_444_progressive_q95_61x47.jpg", None),
]
RESIZED = {
    "noise_rgb_150x100.png",
    "photo_422_q75_150x100.jpg",
    "photo_444_progressive_q95_61x47.jpg",
}
# Images packed into one launch, in order, by case index.
PACKED = [0, 1, 3]
# Clip grids: more than four temporal patches split into segments.
ROPE_GRIDS = [[[1, 4, 6]], [[6, 4, 4]], [[2, 2, 2], [9, 2, 4], [1, 6, 2]]]
# (src_w, src_h, dst_w, dst_h) on `synth_rgb`, small enough for a debug test.
RESIZE_CASES = [
    (150, 100, 168, 112),  # short side < 112: both axes up
    (20, 20, 112, 112),  # 5.6x up, fewer input taps than the filter
    (300, 50, 700, 140),
    (40, 900, 112, 2520),  # narrow source, up on both axes
    (1000, 667, 672, 476),  # low tier: down by ~1.5, 6-tap outputs
    (933, 611, 336, 224),  # down by ~2.8, 12-tap outputs
    (2075, 37, 2044, 28),  # ulp-overshoot long side, short side down too
    (601, 97, 168, 28),
    (1009, 503, 1008, 504),  # off by one on each axis
    (448, 290, 448, 308),  # height only (up)
    (448, 317, 448, 308),  # height only (down)
    (701, 336, 672, 336),  # width only
    (97, 1, 28, 28),  # one-pixel-high source
    (5, 300, 112, 6720),  # aspect 60, up 22x
]


def make_fixtures() -> None:
    """Writes the small, deterministic PNG fixtures the goldens cover."""
    TESTDATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261009)
    # Every uint8 value in every channel, so the normalization table is
    # exercised end to end.
    Image.fromarray(
        rng.integers(0, 256, (112, 112, 3), dtype=np.uint8), "RGB"
    ).save(TESTDATA / "noise_rgb_112x112.png")
    yy, xx = np.mgrid[0:112, 0:168]
    gray = ((xx * 3 + yy * 5) % 256).astype(np.uint8)
    Image.fromarray(gray, "L").save(TESTDATA / "gray_L_168x112.png")
    # Alpha sweeps every value against varied colors: Pillow's blend rounding
    # shows only at partial alpha.
    yy, xx = np.mgrid[0:140, 0:112]
    rgba = np.stack(
        [
            (xx * 7 + yy) % 256,
            (yy * 11) % 256,
            (xx * yy) % 256,
            (xx + yy * 112) % 256,
        ],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(TESTDATA / "rgba_sweep_112x140.png")
    # Palette and RGB images with tRNS: Pillow opens them as P and RGB, so
    # to_rgb drops the transparency instead of compositing.
    yy, xx = np.mgrid[0:112, 0:112]
    index = ((xx // 7) + (yy // 7) * 3) % 16
    palette = rng.integers(0, 256, 16 * 3, dtype=np.uint8).tolist()
    p = Image.fromarray(index.astype(np.uint8), "P")
    p.putpalette(palette)
    p.save(
        TESTDATA / "palette_trns_112x112.png",
        transparency=bytes([0, 64, 128, 255] * 4),
    )
    blocks = np.stack(
        [(xx // 14) * 30, (yy // 14) * 30, ((xx + yy) // 28) * 40], axis=-1
    ).astype(np.uint8)
    Image.fromarray(blocks, "RGB").save(
        TESTDATA / "rgb_trns_112x112.png", transparency=(30, 30, 40)
    )
    la = np.stack([(xx * 2 + yy) % 256, (xx * yy) % 256], axis=-1).astype(
        np.uint8
    )
    Image.fromarray(la, "LA").save(TESTDATA / "la_112x112.png")
    # A source MAX resizes (100 < 112 short side: up to 168x112).
    Image.fromarray(
        rng.integers(0, 256, (100, 150, 3), dtype=np.uint8), "RGB"
    ).save(TESTDATA / "noise_rgb_150x100.png")
    # JPEGs in each chroma subsampling Pillow writes, baseline and
    # progressive, laid out at their size or resized.
    photo(140, 112, 1).save(
        TESTDATA / "photo_420_q90_140x112.jpg", quality=90, subsampling=2
    )
    photo(150, 100, 2).save(
        TESTDATA / "photo_422_q75_150x100.jpg", quality=75, subsampling=1
    )
    photo(61, 47, 3).save(
        TESTDATA / "photo_444_progressive_q95_61x47.jpg",
        quality=95,
        subsampling=0,
        progressive=True,
    )


def photo(width: int, height: int, seed: int) -> Image.Image:
    """Smooth gradients, hard-edged disks and mild noise: JPEG-like content
    whose chroma upsampling and IDCT rounding both show."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    out = np.stack(
        [120 + 100 * np.sin(x / 9 + c) * np.cos(y / 13 - c) for c in range(3)],
        axis=-1,
    )
    for _ in range(4):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(4, max(width, height) / 3)
        out[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = rng.uniform(0, 255, 3)
    out += rng.normal(0, 6, out.shape)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def key(array: np.ndarray) -> int:
    """`multimodal::content_key(array's LE bytes, 0)`."""
    data = (
        np.ascontiguousarray(array)
        .astype(array.dtype.newbyteorder("<"))
        .tobytes()
    )
    value = xxhash.xxh3_64_intdigest(data + bytes(8))
    return value - (1 << 64) if value >= 1 << 63 else value


def digest(array: np.ndarray) -> dict[str, int]:
    return {"len": int(array.size), "xxh3": key(array)}


def max_preprocess(
    data: bytes, long_side: int | None
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """One image through MAX's serving processor: bf16 bits and grid."""
    outputs, pixels = MiniMaxM3ImageProcessor()(
        images=[data], max_long_side_pixels=[long_side]
    )
    grid = tuple(int(v) for v in outputs["image_grid_thw"][0])
    return pixels[0], grid


def max_pack(
    grids: list[tuple[int, int, int]], pixels: list[np.ndarray]
) -> list[np.ndarray]:
    """`_pack_vision_graph_inputs` on a CPU device, read back to numpy."""
    buffers = MiniMaxM3VisionBatching._pack_vision_graph_inputs(
        SimpleNamespace(devices=[CPU()]), grids, pixels
    )
    # numpy has no bfloat16: read the pixel rows back as their bits.
    return [buffers[0].view(DType.uint16).to_numpy()] + [
        b.to_numpy() for b in buffers[1:]
    ]


def case_record(
    name: str, data: bytes, long_side: int | None, resized: bool
) -> tuple[dict[str, object], np.ndarray, tuple[int, int, int]]:
    pixels, grid = max_preprocess(data, long_side)
    pos = rope.rope_pos_ids([grid]).astype(np.int32)
    decoded = open_image(data)
    record: dict[str, object] = {
        "name": name,
        "max_long_side": long_side,
        "source_mode": decoded.mode,
        "source_wh": [decoded.width, decoded.height],
        "resize_skipped": not resized,
        "grid_thw": list(grid),
        "num_patches": int(pixels.shape[0]),
        "num_soft_tokens": int(pixels.shape[0]) // 4,
        "pixel_values": digest(pixels),
        "pos_ids": digest(pos),
    }
    return record, pixels, grid


def jpeg_records() -> list[dict[str, object]]:
    """Pillow's decode, then `to_rgb`, of every checked-in JPEG."""
    out = []
    root = CRATE / "testdata"
    for path in sorted(p for g in JPEG_GLOBS for p in root.glob(g)):
        data = path.read_bytes()
        decoded = open_image(data)
        out.append(
            {
                "file": path.relative_to(root).as_posix(),
                "file_xxh3": key(np.frombuffer(data, dtype=np.uint8)),
                "source_mode": decoded.mode,
                "source_wh": [decoded.width, decoded.height],
                "rgb": digest(np.asarray(to_rgb(decoded), dtype=np.uint8)),
            }
        )
    return out


def resized_uint8(data: bytes, long_side: int | None) -> np.ndarray:
    """MAX's HWC uint8 pixels after its resize (or its skipped resize)."""
    image = to_rgb(open_image(data))
    h, w = preprocessing.smart_resize(
        image.height,
        image.width,
        max_long_side_pixel=long_side or IMAGE_DEFAULT_MAX_LONG_SIDE_PIXEL,
    )
    if (h, w) == (image.height, image.width):
        return np.asarray(image, dtype=np.uint8)
    hwc = np.asarray(image, dtype=np.float32)
    resized = resize(hwc[None], (h, w), channels_last=True)[0]
    return np.clip(np.rint(resized), 0, 255).astype(np.uint8)


def synth_rgb(width: int, height: int) -> np.ndarray:
    """HWC uint8 test image, mirrored by `minimax::tests::synth_rgb`.

    16-pixel tiles cycle through hash noise (every value, worst for
    rounding), a gradient, and a one-pixel checker, so a resize sees flat
    runs, hard edges and noise. Integer ops on uint32 that wrap as Rust's do.
    """
    y, x = np.mgrid[0:height, 0:width].astype(np.uint32)
    channels = []
    for c in range(3):
        cc = np.uint32(c)
        noise = (
            (x * np.uint32(73856093))
            ^ (y * np.uint32(19349663))
            ^ (cc * np.uint32(83492791))
        ) * np.uint32(2654435761)
        noise >>= np.uint32(24)
        gradient = (x + np.uint32(2) * y + np.uint32(40) * cc) % np.uint32(256)
        checker = np.uint32(255) * ((x ^ y ^ cc) & np.uint32(1))
        tile = (x // np.uint32(16) + y // np.uint32(16)) % np.uint32(3)
        channels.append(
            np.where(tile == 0, noise, np.where(tile == 1, gradient, checker))
        )
    return np.stack(channels, axis=-1).astype(np.uint8)


def resize_record(
    src_w: int, src_h: int, dst_w: int, dst_h: int
) -> dict[str, object]:
    """Digests of MAX's image and video resizes of `synth_rgb`, both HWC."""
    hwc = synth_rgb(src_w, src_h)
    frames = resize(hwc[None], (dst_h, dst_w), channels_last=True)
    rounded = np.clip(np.rint(frames[0]), 0, 255).astype(np.uint8)
    return {
        "src_wh": [src_w, src_h],
        "dst_wh": [dst_w, dst_h],
        "uint8": digest(rounded),
        "float32": digest(np.ascontiguousarray(frames[0], np.float32)),
    }


def sweep_cases(count: int, seed: int) -> list[tuple[int, int, int, int]]:
    """`count` seeded layouts MAX resizes, at every tier: random sources,
    short sides under 112, and long sides whose f64 downscale overshoots."""
    rng = np.random.default_rng(seed)
    tiers = [672, 2016, 3584]
    out: list[tuple[int, int, int, int]] = []
    while len(out) < count:
        tier = tiers[len(out) % 3]
        kind = len(out) % 4
        if kind == 3:
            # long * (tier / long) > tier adds 28 px on the ceil.
            long = int(rng.integers(tier + 1, 2 * tier))
            while long * (tier / long) <= tier:
                long += 1
            short = int(rng.integers(max(1, long // 200), min(long, 2500) + 1))
        elif kind == 2:
            short = int(rng.integers(1, 112))
            long = int(rng.integers(short, min(200 * short, 4096) + 1))
        else:
            long = int(np.exp(rng.uniform(np.log(28), np.log(4096))))
            short = int(rng.integers(max(1, long // 200), long + 1))
        w, h = (long, short) if rng.integers(2) else (short, long)
        try:
            th, tw = preprocessing.smart_resize(h, w, max_long_side_pixel=tier)
        except ValueError:
            continue
        if (th, tw) == (h, w) or th * tw > IMAGE_MAX_TOTAL_PIXELS:
            continue
        out.append((w, h, tw, th))
    return out


def external_cases(
    fixtures: Path, resize_dump: Path | None
) -> list[dict[str, object]]:
    manifest = json.loads((fixtures / "manifest.json").read_text())
    out = []
    for entry in manifest["images"]:
        layout = entry["max_layout"]["default"]
        if "target_hw" not in layout:
            continue
        data = (fixtures / entry["file"]).read_bytes()
        identity = bool(layout["resize_skipped"])
        record, _, _ = case_record(entry["file"], data, None, not identity)
        record["file"] = entry["file"]
        record["file_xxh3"] = key(np.frombuffer(data, dtype=np.uint8))
        record["format"] = entry["format"]
        out.append(record)
        if resize_dump is not None and (
            not identity or entry["format"] != "png"
        ):
            stem = Path(entry["file"]).name
            resize_dump.mkdir(parents=True, exist_ok=True)
            np.save(resize_dump / f"{stem}.npy", resized_uint8(data, None))
    return out


def compact(value: object, indent: int = 0) -> str:
    """JSON with scalar lists on one line."""
    pad = " " * indent
    if isinstance(value, dict):
        items = [
            f"{pad} {json.dumps(k)}: {compact(v, indent + 1).lstrip()}"
            for k, v in value.items()
        ]
        return pad + "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and any(
        isinstance(v, (dict, list)) for v in value
    ):
        items = [compact(v, indent + 1) for v in value]
        return pad + "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return pad + json.dumps(value, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--make-fixtures", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixtures-dir", type=Path)
    parser.add_argument("--resize-dump", type=Path)
    parser.add_argument("--resize-sweep", type=int, default=0)
    parser.add_argument("--sweep-seed", type=int, default=20261010)
    parser.add_argument("--sweep-out", type=Path)
    args = parser.parse_args()
    if args.resize_sweep:
        if args.sweep_out is None:
            sys.exit("--resize-sweep needs --sweep-out")
        sweep = [
            resize_record(*case)
            for case in sweep_cases(args.resize_sweep, args.sweep_seed)
        ]
        args.sweep_out.write_text(compact({"resize": sweep}) + "\n")
        print(f"wrote {args.sweep_out}", file=sys.stderr)
        return
    if args.make_fixtures:
        make_fixtures()

    cases = []
    grids = []
    pixels = []
    for file, long_side in CASES:
        name = Path(file).stem + (f"@{long_side}" if long_side else "")
        data = (TESTDATA / file).read_bytes()
        record, px, grid = case_record(name, data, long_side, file in RESIZED)
        record["file"] = file
        record["file_xxh3"] = key(np.frombuffer(data, dtype=np.uint8))
        cases.append(record)
        grids.append(grid)
        pixels.append(px)
        if args.resize_dump is not None and file in RESIZED:
            args.resize_dump.mkdir(parents=True, exist_ok=True)
            np.save(
                args.resize_dump / f"{file}.npy",
                resized_uint8(data, long_side),
            )
    # Tiny full arrays: the first patch row of the noise image, and the whole
    # position table of the smallest grid.
    cases[0]["pixel_values_row0"] = pixels[0][0].tolist()
    cases[0]["pos_ids_full"] = (
        rope.rope_pos_ids([grids[0]]).astype(np.int32).ravel().tolist()
    )

    packed_pixels, pos_ids, max_grid, cu_seqlens, max_seqlen = max_pack(
        [grids[i] for i in PACKED], [pixels[i] for i in PACKED]
    )
    packed = {
        "cases": [cases[i]["name"] for i in PACKED],
        "pixel_values": digest(packed_pixels),
        "pos_ids": digest(pos_ids),
        "max_grid_size": int(max_grid),
        "cu_seqlens": cu_seqlens.tolist(),
        "max_seqlen": max_seqlen.tolist(),
    }
    rope_cases = [
        {
            "grids": g,
            "pos_ids": rope.rope_pos_ids([tuple(x) for x in g])
            .astype(np.int32)
            .ravel()
            .tolist(),
            "cu_seqlens": rope.vision_cu_seqlens(
                [tuple(x) for x in g]
            ).tolist(),
        }
        for g in ROPE_GRIDS
    ]
    goldens: dict[str, object] = {
        "comment": "Generated by parity/minimax_m3_goldens_reference.py from MAX's own code; do not edit.",
        "hash": "content_key(little-endian bytes, 0): xxh3_64(bytes ++ 8 zero bytes) as i64",
        "cases": cases,
        "packed": packed,
        "rope": rope_cases,
        "resize": [resize_record(*case) for case in RESIZE_CASES],
        "jpeg": jpeg_records(),
    }
    if args.fixtures_dir is not None:
        goldens["external"] = external_cases(
            args.fixtures_dir, args.resize_dump
        )
    args.out.write_text(compact(goldens) + "\n")
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
