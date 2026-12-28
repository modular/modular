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
"""Writes the JPEGs, and Pillow's verdict on damaged copies of them, that pin
which JPEGs the decoder refuses.

MAX fully decodes every image at admission (`image.load()` in
`max/serve/router/_image_resolution.py`) with `LOAD_TRUNCATED_IMAGES` off, so
a JPEG whose data ends early is a 400 there. The damaged copies are built by
`variants` below and by `variants` in `src/decode.rs` the same way, so
only the whole images are committed. Recompute the verdicts from the
committed images, from the crate directory:

    python3 parity/truncated_jpeg_reference.py

`--new-images` encodes fresh images over the committed ones first. The
picture is random noise, so that rewrites every JPEG.
"""

import argparse
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFile

OUT = Path(__file__).resolve().parent.parent / "testdata" / "jpeg"
CUTS = (10, 30, 50, 70, 90, 97, 99)
SOURCES = ("baseline", "progressive", "restart", "subsampled", "gray", "cmyk")


def picture() -> Image.Image:
    img = Image.effect_noise((96, 64), 60).convert("RGB")
    ImageDraw.Draw(img).rectangle([32, 21, 64, 42], fill=(230, 20, 20))
    return img


def encode(img: Image.Image, **options: object) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", **options)
    return buf.getvalue()


def sources() -> dict[str, bytes]:
    img = picture()
    return {
        "baseline": encode(img, quality=90),
        "progressive": encode(img, quality=90, progressive=True),
        "restart": encode(img, quality=90, restart_marker_blocks=1),
        "subsampled": encode(img, quality=85, subsampling=2),
        "gray": encode(img.convert("L"), quality=90),
        "cmyk": encode(img.convert("CMYK"), quality=90),
    }


def variants(raw: bytes) -> dict[str, bytes]:
    out = {f"cut{pct}": raw[: len(raw) * pct // 100] for pct in CUTS}
    out["minus1"] = raw[:-1]
    out["minus2"] = raw[:-2]
    out["trailing_junk"] = raw + b"\x00junkjunk"
    sos = raw.find(b"\xff\xda")
    mid = sos + (len(raw) - sos) // 2
    out["extraneous_mid"] = raw[:mid] + b"\x00\x01\x02" + raw[mid:]
    out["bitflip_mid"] = raw[:mid] + bytes([raw[mid] ^ 0x5A]) + raw[mid + 1 :]
    out["no_eoi_padded"] = raw[:-2] + b"\x00" * 16
    dqt = raw.find(b"\xff\xdb")
    out["stray_before_marker"] = raw[:dqt] + b"\x00\x11" + raw[dqt:]
    out["minus12"] = raw[:-12]
    return out


def loads(raw: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
    except OSError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-images", action="store_true")
    args = parser.parse_args()
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False
    if args.new_images:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, raw in sources().items():
            (OUT / f"{name}.jpg").write_bytes(raw)
    verdicts: dict[str, bool] = {}
    for name in SOURCES:
        raw = (OUT / f"{name}.jpg").read_bytes()
        assert loads(raw), name
        for kind, damaged in variants(raw).items():
            verdicts[f"{name}/{kind}"] = loads(damaged)
    (OUT / "pil_verdicts.json").write_text(
        json.dumps(verdicts, indent=1, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
