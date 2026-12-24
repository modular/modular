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
"""Numpy goldens for `rope_tail.mojo` (`rope.tail`).

The table is the schedule
`deepseekV4_modulev3.layers.rope.DeepseekV4RotaryEmbedding` builds (YaRN without
mscale on compressed layers, plain on the others), as `freqs_cis_base()` lays
it out, viewed `[positions, 64]`; the rotation is `apply_rope_tail` in float64.
"""

from __future__ import annotations

import math

import numpy as np

ROPE = 64


def empty(shape: object, dtype: str) -> np.ndarray:
    return np.zeros(tuple(int(d) for d in shape), dtype=dtype)


def _correction_dim(
    rotations: float, dim: int, base: float, original: int
) -> float:
    return (dim * math.log(original / (rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def table(
    positions: int,
    theta: float,
    yarn: bool,
    factor: float = 16.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    original: int = 65536,
) -> np.ndarray:
    """`[positions, 64]` fp32 `(cos, sin)` pairs of a layer's schedule."""
    dim = ROPE
    base = theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    inv = (1.0 / base).astype(np.float32)
    if yarn:
        low = max(
            math.floor(_correction_dim(beta_fast, dim, theta, original)), 0
        )
        high = min(
            math.ceil(_correction_dim(beta_slow, dim, theta, original)),
            dim - 1,
        )
        if low == high:
            high += 0.001
        ramp = np.clip(
            (np.arange(dim // 2, dtype=np.float32) - low) / (high - low), 0, 1
        )
        mask = 1.0 - ramp
        inter = (1.0 / (factor * base)).astype(np.float32)
        inv = (inter * (1 - mask) + inv * mask).astype(np.float32)
    ang = np.arange(positions, dtype=np.float32)[:, None] * inv[None, :]
    return (
        np.stack([np.cos(ang), np.sin(ang)], axis=-1)
        .reshape(positions, dim)
        .astype(np.float32)
    )


def rotate(
    x: np.ndarray, freqs: np.ndarray, positions: np.ndarray, inverse: bool
) -> np.ndarray:
    """`apply_rope_tail` in float64 on `[T, H, D]`."""
    out = x.astype(np.float64).copy()
    t, h, d = x.shape
    f = freqs[positions].astype(np.float64).reshape(t, 1, ROPE // 2, 2)
    cos, sin = f[..., 0], f[..., 1]
    if inverse:
        sin = -sin
    tail = out[..., d - ROPE :].reshape(t, h, ROPE // 2, 2)
    re, im = tail[..., 0], tail[..., 1]
    rot = np.stack([re * cos - im * sin, re * sin + im * cos], axis=-1)
    out[..., d - ROPE :] = rot.reshape(t, h, ROPE)
    return out


# (q_lens, cache_lens, heads, yarn), smallest first.
_CASES = {
    "decode_p0": ([1], [0], 8, True),
    "decode_ragged": ([1, 1, 1], [5, 131, 16000], 8, False),
    "prefill_T37": ([37], [0], 8, True),
    "prefill_ragged": ([131, 7, 263], [0, 509, 1031], 8, True),
    "prefill_T61_h64": ([61], [3], 64, False),
}


def named(name: str) -> dict[str, np.ndarray]:
    q_lens, cache_lens, heads, yarn = _CASES[name]
    rng = np.random.default_rng(len(name))
    offsets = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.uint32)
    positions = np.concatenate(
        [np.arange(c, c + n) for c, n in zip(cache_lens, q_lens, strict=True)]
    )
    total = int(offsets[-1])
    freqs = table(int(positions.max()) + 1, 160000.0 if yarn else 10000.0, yarn)
    x = (rng.standard_normal((total, heads, 512)) * 2.0).astype(np.float16)
    fwd = rotate(x, freqs, positions, False)
    return {
        "x": x,
        "freqs": freqs,
        "row_offsets": offsets,
        "cache_lengths": np.asarray(cache_lens, np.uint32),
        "fwd_ref": fwd,
        # The inverse runs on the device's fp16 forward result.
        "inv_ref": rotate(fwd.astype(np.float16), freqs, positions, True),
        "orig": x.astype(np.float64),
        "no_rope": x.astype(np.float64),
    }


def report(
    name: str, got: np.ndarray, ref: np.ndarray, atol: float, rtol: float
) -> tuple[bool, str]:
    got64 = np.asarray(got, np.float64)
    ref64 = np.asarray(ref, np.float64)
    err = np.abs(got64 - ref64)
    finite = bool(np.isfinite(got64).all())
    ok = finite and bool((err <= atol + rtol * np.abs(ref64)).all())
    line = (
        f"{name}: max_abs={float(err.max()) if err.size else 0.0:.3e} "
        f"finite={finite} {'PASS' if ok else 'FAIL'}"
    )
    return ok, line


def max_abs(got: np.ndarray, ref: np.ndarray) -> float:
    return float(
        np.abs(np.asarray(got, np.float64) - np.asarray(ref, np.float64)).max()
    )
