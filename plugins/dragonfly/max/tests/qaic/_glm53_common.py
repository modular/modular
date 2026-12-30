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
"""Shared pieces of the GLM-5.3-Flash isolated-layer tests: the FP8 source
reader for the numpy references, the fixed post-norm inputs, and the
comparison and argument-range reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FP8_BLOCK = 128
TOKENS = 64


class Source:
    """Reads tensors of the FP8 source checkpoint as float32."""

    def __init__(self, root: Path) -> None:
        self.root = root
        index = json.loads((root / "model.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]

    def raw(self, name: str) -> tuple[np.ndarray, str, list[int]]:
        file = self.root / self.weight_map[name]
        with open(file, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            info = json.loads(fh.read(n))[name]
            lo, hi = info["data_offsets"]
            fh.seek(8 + n + lo)
            data = np.frombuffer(fh.read(hi - lo), np.uint8)
        return data, info["dtype"], info["shape"]

    def tensor(self, name: str) -> np.ndarray:
        data, dtype, shape = self.raw(name)
        if dtype == "BF16":
            bits = data.view(np.uint16).astype(np.uint32) << 16
            return bits.view(np.float32).reshape(shape)
        if dtype == "F32":
            return data.view(np.float32).reshape(shape)
        raise ValueError(f"{name}: {dtype}")

    def fp8_linear(self, prefix: str) -> np.ndarray:
        codes, dtype, shape = self.raw(prefix + ".weight")
        assert dtype == "F8_E4M3", prefix
        scale = self.tensor(prefix + ".weight_scale_inv")
        c = codes.astype(np.int64)
        e, m = (c >> 3) & 15, c & 7
        mag = np.where(e == 0, m * 2.0**-9, np.exp2(e - 7.0) * (1 + m / 8.0))
        values = np.where(c & 128, -mag, mag).astype(np.float32).reshape(shape)
        n, k = shape
        block = np.repeat(np.repeat(scale, FP8_BLOCK, 0), FP8_BLOCK, 1)
        return values * block[:n, :k]


def argument_range(name: str, values: np.ndarray) -> None:
    """Prints a silu or sigmoid argument's range: the NSP's exp is wrong
    past an argument of about 88, so this shows whether inputs reach it."""
    print(
        f"\n{name} argument range: min {float(values.min()):.4g},"
        f" max {float(values.max()):.4g}"
    )


def post_norm_inputs(
    source: Source,
    layer: int,
    hidden: int,
    eps: float,
    norm: str = "post_attention_layernorm",
    rows: int = TOKENS,
) -> np.ndarray:
    """Fixed sublayer inputs: RMS-normalized noise times the layer's
    ``norm`` weight, rounded to fp16."""
    rng = np.random.default_rng(seed=layer)
    raw = rng.normal(0.0, 1.0, (rows, hidden)).astype(np.float32)
    normed = raw / np.sqrt((raw * raw).mean(-1, keepdims=True) + eps)
    weight = source.tensor(f"model.language_model.layers.{layer}.{norm}.weight")
    return (normed * weight).astype(np.float16)


def report(name: str, device: np.ndarray, reference: np.ndarray) -> dict:
    assert np.all(np.isfinite(device)), f"{name}: non-finite device output"
    diff = device.astype(np.float64) - reference
    ref_norm = np.linalg.norm(reference, axis=-1)
    rel_rms = np.linalg.norm(diff, axis=-1) / ref_norm
    cosine = np.sum(device * reference, axis=-1) / (
        np.linalg.norm(device, axis=-1) * ref_norm
    )
    worst = np.argsort(rel_rms)[-3:][::-1]
    summary = {
        "rel_rms_overall": float(
            np.linalg.norm(diff) / np.linalg.norm(reference)
        ),
        "rel_rms_median": float(np.median(rel_rms)),
        "rel_rms_max": float(rel_rms.max()),
        "cosine_min": float(cosine.min()),
        "cosine_median": float(np.median(cosine)),
        "worst_positions": [
            (int(p), float(rel_rms[p]), float(cosine[p])) for p in worst
        ],
    }
    print(f"\n{name}: {json.dumps(summary)}")
    return summary
