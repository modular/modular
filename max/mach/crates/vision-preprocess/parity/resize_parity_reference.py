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
"""PIL-BICUBIC reference for the vision-preprocess resize-parity harness.

Reads the binary dump written by the Rust ``dump_resize_parity`` test,
regenerates each synthetic input with the SAME deterministic formula, resizes
it with the exact call MAX's gemma4 path uses
(``Image.resize(size, Image.Resampling.BICUBIC)``), and reports max-abs / RMSE
on normalized pixels versus the Rust bicubic output.

The Rust resize ports Pillow's fixed-point bicubic, so it passes only when
every pixel matches. See ``README.md`` in this directory for the dump format.

Usage:
    python3 resize_parity_reference.py [dump_path]   # default resize_parity.bin
"""

from __future__ import annotations

import struct
import sys

import numpy as np
from PIL import Image


def synth(w: int, h: int) -> np.ndarray:
    """Regenerate the Rust ``synth_image`` input as an ``(h, w, 3)`` uint8 array.

    Must stay byte-identical to ``synth_image`` in ``src/lib.rs``: two per-axis
    gradients whose phase flips every 16 px, pure integer ops.
    """
    x = np.arange(w, dtype=np.int64)[None, :]  # (1, w)
    y = np.arange(h, dtype=np.int64)[:, None]  # (h, 1)
    gx = (x * 255) // max(w - 1, 1)  # (1, w)
    gy = (y * 255) // max(h - 1, 1)  # (h, 1)
    avg = (gx + gy) // 2  # (h, w) — floor, matches u32::midpoint
    checker = ((x // 16 + y // 16) & 1) == 0  # (h, w)
    gx_f = np.broadcast_to(gx, (h, w))
    gy_f = np.broadcast_to(gy, (h, w))
    r = np.where(checker, gx_f, 255 - gx_f)
    g = np.where(checker, gy_f, 255 - gy_f)
    b = np.where(checker, avg, 255 - avg)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def main(path: str) -> int:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"VPRP":
        raise SystemExit(f"bad magic {data[:4]!r} (expected b'VPRP')")
    version, ncases = struct.unpack_from("<II", data, 4)
    if version != 1:
        raise SystemExit(f"unsupported dump version {version}")

    off = 12
    worst_maxabs = 0.0
    worst_rmse = 0.0
    all_ok = True
    for i in range(ncases):
        w, h, tw, th = struct.unpack_from("<IIII", data, off)
        off += 16
        n = tw * th * 3
        rust = (
            np.frombuffer(data, dtype=np.uint8, count=n, offset=off)
            .reshape(th, tw, 3)
            .astype(np.float64)
        )
        off += n

        inp = synth(w, h)
        # The exact MAX gemma4 resize (PIL BICUBIC, which antialiases on
        # downscale), from
        # max/python/max/pipelines/architectures/gemma4_modulev3/processing_utils.py.
        ref = np.asarray(
            Image.fromarray(inp).resize((tw, th), Image.Resampling.BICUBIC)
        ).astype(np.float64)

        diff = np.abs(rust - ref) / 255.0
        maxabs = float(diff.max())
        rmse = float(np.sqrt((diff**2).mean()))
        worst_maxabs = max(worst_maxabs, maxabs)
        worst_rmse = max(worst_rmse, rmse)
        ok = maxabs == 0.0
        all_ok = all_ok and ok
        print(
            f"case {i}: {w}x{h} -> {tw}x{th}  "
            f"max-abs={maxabs:.4f} ({maxabs * 255:.2f}/255)  "
            f"rmse={rmse:.4f} ({rmse * 255:.2f}/255)  "
            f"[{'OK' if ok else 'FAIL'}]"
        )

    print(
        f"\nWORST  max-abs={worst_maxabs:.4f} ({worst_maxabs * 255:.2f}/255)  "
        f"rmse={worst_rmse:.4f} ({worst_rmse * 255:.2f}/255)"
    )
    print("THRESH max-abs == 0")
    print("RESULT:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "resize_parity.bin"))
