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
"""Generates `testdata/qwen/goldens.json` for the qwen3_5 vision-input port.

Ground truth is MAX's shipped Python, loaded from this repo checkout by file
path (never through `max.pipelines`, whose package imports need torch):

- `qwen3vl_moe/tokenizer.py` `qwen3vl_image_preprocessing` (patchify) —
  extracted verbatim from the file's AST so it cannot drift from what ships.
- `qwen2_5vl/nn/qwen_vl_utils.py` `smart_resize`.
- `qwen2_5vl/nn/data_processing.py` `mrope_pos_ids_3d`.
- `qwen3vl_moe/data_processing.py`
  `get_bilinear_interpolation_weights_and_indices`, `get_seqlens`.

Run with the repo venv (numpy + PIL, no torch):

    .venv/bin/python max/mach/crates/vision-preprocess/parity/qwen_goldens_reference.py

The Rust resize ports Pillow's fixed-point bicubic, so every case's
`pixel_values` is pinned bit-exact by hash, resampled or not.
"""

import ast
import json
import sys
import types
from collections.abc import Callable
from importlib import util
from pathlib import Path

import numpy as np
from PIL import Image

Preprocess = Callable[[Image.Image], tuple[np.ndarray, tuple[int, int, int]]]
Mrope = Callable[[np.ndarray, int], np.ndarray]

CRATE = Path(__file__).resolve().parents[1]
REPO = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "MODULE.bazel").is_file()
)
ARCH = REPO / "max/python/max/pipelines/architectures"

NUM_GRID_PER_SIDE = 48  # int(sqrt(num_position_embeddings 2304))
MERGE_SIZE = 2


def _load_by_path(name: str, path: Path) -> types.ModuleType:
    spec = util.spec_from_file_location(name, path)
    mod = util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub_max_profiler() -> None:
    """`data_processing` imports only `traced` from `max.profiler`; stub it so
    loading the reference files does not pull in the real max package."""
    pkg = types.ModuleType("max")
    prof = types.ModuleType("max.profiler")
    prof.traced = lambda f: f
    pkg.profiler = prof
    sys.modules["max"] = pkg
    sys.modules["max.profiler"] = prof


def _load_references() -> tuple[Preprocess, Mrope, types.ModuleType]:
    _stub_max_profiler()
    qvu = _load_by_path(
        "qwen_vl_utils_ref", ARCH / "qwen2_5vl/nn/qwen_vl_utils.py"
    )
    dp25 = _load_by_path(
        "qwen25_dp_ref", ARCH / "qwen2_5vl/nn/data_processing.py"
    )
    dp3 = _load_by_path("qwen3_dp_ref", ARCH / "qwen3vl_moe/data_processing.py")

    tok_src = (ARCH / "qwen3vl_moe/tokenizer.py").read_text()
    tree = ast.parse(tok_src)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "qwen3vl_image_preprocessing"
    )
    ns = {
        "np": np,
        "npt": None,  # annotations stay strings via the future flag below
        "smart_resize": qvu.smart_resize,
        "Image": Image,
        "QWEN3VL_MAX_PIXELS": dp3.QWEN3VL_MAX_PIXELS,
    }
    # PyCF_ALLOW... carries tokenizer.py's `from __future__ import annotations`
    # into the extracted source so npt annotations are never evaluated.
    import __future__ as _fut

    exec(
        compile(
            ast.get_source_segment(tok_src, fn),
            "<tokenizer.py>",
            "exec",
            flags=_fut.annotations.compiler_flag,
        ),
        ns,
    )
    return ns["qwen3vl_image_preprocessing"], dp25.mrope_pos_ids_3d, dp3


def synth_image(w: int, h: int) -> Image.Image:
    """The crate's deterministic parity pattern (see `synth_image` in
    `src/lib.rs` and `src/qwen.rs` tests): per-axis integer gradients whose
    phase flips every 16 px. Pure integer ops so Rust regenerates identical
    pixels."""
    x = np.arange(w, dtype=np.uint32)
    y = np.arange(h, dtype=np.uint32)
    gx = (x * 255) // max(w - 1, 1)
    gy = (y * 255) // max(h - 1, 1)
    gxg = np.broadcast_to(gx[None, :], (h, w))
    gyg = np.broadcast_to(gy[:, None], (h, w))
    avg = (gxg + gyg) // 2
    flip = ((gxg * 0 + x[None, :] // 16) + (y[:, None] // 16)) % 2 == 1
    img = np.stack([gxg, gyg, avg], axis=-1)
    img[flip] = 255 - img[flip]
    return Image.fromarray(img.astype(np.uint8), mode="RGB")


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def sample(arr: np.ndarray, n: int = 512) -> tuple[list[int], list]:
    flat = arr.reshape(-1)
    total = flat.shape[0]
    n = min(n, total)
    idxs = sorted({(j * 1000003) % total for j in range(n)})
    return idxs, [flat[i].item() for i in idxs]


def tensor_entry(arr: np.ndarray, *, full_limit: int = 4096) -> dict:
    le = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
    entry = {
        "len": int(arr.size),
        "fnv1a64": fnv1a64(le),
    }
    # float32 values are stored as their u32 bit patterns: JSON integers parse
    # exactly everywhere, while serde_json's default (non-float_roundtrip)
    # decimal parser can be off by one ulp.
    if arr.dtype == np.float32:
        entry["encoding"] = "f32_bits"
        arr = arr.view(np.uint32)
    if arr.size <= full_limit:
        entry["full"] = [v.item() for v in arr.reshape(-1)]
    else:
        idxs, vals = sample(arr)
        entry["sample_indices"] = idxs
        entry["sample_values"] = vals
    return entry


def tables_for(
    grid_thw: np.ndarray, dp3: types.ModuleType, mrope: Mrope
) -> dict:
    pos = mrope(grid_thw, MERGE_SIZE)
    assert pos.dtype == np.int32
    indices, weights = dp3.get_bilinear_interpolation_weights_and_indices(
        grid_thw=grid_thw, num_grid_per_side=NUM_GRID_PER_SIDE
    )
    # numpy promotes float32 linspace minus int64 floor to float64; the graph
    # input is float32, so the pinned golden is the f32 cast of that f64 math.
    assert indices.dtype == np.int64
    assert weights.dtype == np.float64
    cu, mx = dp3.get_seqlens(grid_thw=grid_thw.astype(np.int32))
    assert cu.dtype == np.uint32
    return {
        "grid_thw": [[int(v) for v in row] for row in grid_thw],
        "cu_seqlens": [int(v) for v in cu],
        "max_seqlen": int(mx),
        "max_grid_size": int(np.max(grid_thw[:, 1:])),
        "vision_position_ids": tensor_entry(pos),
        "bilinear_indices": tensor_entry(indices),
        "bilinear_weights": tensor_entry(weights.astype(np.float32)),
    }


def image_case(
    name: str,
    img: Image.Image,
    source: dict,
    preprocess: Preprocess,
    dp3: types.ModuleType,
    mrope: Mrope,
) -> dict:
    pv, (t, h, w) = preprocess(img)
    assert pv.dtype == np.float32
    grid_thw = np.array([[t, h, w]], dtype=np.int64)
    case = {"name": name, "source": source}
    case.update(tables_for(grid_thw, dp3, mrope))
    idxs, vals = sample(pv.view(np.uint32), 1024)
    case["pixel_values"] = {
        "len": int(pv.size),
        "encoding": "f32_bits",
        "sample_indices": idxs,
        "sample_values": vals,
        "fnv1a64": fnv1a64(pv.astype("<f4").tobytes()),
    }
    case["num_patches"] = int(t * h * w)
    case["num_soft_tokens"] = int(h * w // (MERGE_SIZE * MERGE_SIZE))
    return case


def build(preprocess: Preprocess, mrope: Mrope, dp3: types.ModuleType) -> dict:
    cases = []

    # Identity resize (256x256 is a factor-32 multiple inside the area budget):
    # the smallest full-coverage bit-exact pin of the 9-D transpose order.
    cases.append(
        image_case(
            "synth_256",
            synth_image(256, 256),
            {"kind": "synth", "w": 256, "h": 256},
            preprocess,
            dp3,
            mrope,
        )
    )

    # The real 768x768 test image; also identity resize, so bit-exact.
    gg = Image.open(CRATE / "testdata/qwen/golden_gate_rgb.png")
    assert gg.mode == "RGB"
    cases.append(
        image_case(
            "golden_gate",
            gg,
            {"kind": "file", "path": "golden_gate_rgb.png"},
            preprocess,
            dp3,
            mrope,
        )
    )

    # Non-square with a real resample: 500x300 -> 512x288 (round branch).
    cases.append(
        image_case(
            "synth_500x300",
            synth_image(500, 300),
            {"kind": "synth", "w": 500, "h": 300},
            preprocess,
            dp3,
            mrope,
        )
    )

    # min_pixels upscale branch: 100x80 -> 288x256.
    cases.append(
        image_case(
            "synth_100x80",
            synth_image(100, 80),
            {"kind": "synth", "w": 100, "h": 80},
            preprocess,
            dp3,
            mrope,
        )
    )

    # Grid-level goldens (tables only, no pixels): several shapes including the
    # 254x254 near-ceiling grid whose non-integer linspace stresses the f32
    # tie points, plus a two-image batch for the multi-image pack path.
    grid_cases = [
        ("grid_16x16", [[1, 16, 16]]),
        ("grid_48x48", [[1, 48, 48]]),
        ("grid_18x32", [[1, 18, 32]]),
        ("grid_96x60", [[1, 96, 60]]),
        ("grid_254x254", [[1, 254, 254]]),
        ("grid_multi", [[1, 16, 16], [1, 18, 32]]),
    ]
    grids = []
    for name, thw in grid_cases:
        entry = {"name": name}
        entry.update(tables_for(np.array(thw, dtype=np.int64), dp3, mrope))
        grids.append(entry)

    return {
        "comment": "Generated by parity/qwen_goldens_reference.py; do not edit.",
        "num_grid_per_side": NUM_GRID_PER_SIDE,
        "merge_size": MERGE_SIZE,
        "image_cases": cases,
        "grid_cases": grids,
    }


def main() -> None:
    preprocess, mrope, dp3 = _load_references()
    out = CRATE / "testdata/qwen/goldens.json"
    out.write_text(json.dumps(build(preprocess, mrope, dp3)) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
