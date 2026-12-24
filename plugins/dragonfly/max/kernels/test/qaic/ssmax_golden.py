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
"""Goldens for `attention.ssmax.scale` (Mistral Large 4's SSMax).

The reference is `mistral_large4_modulev3/layers/ssmax.py`, its rounding chain
in the query dtype (fp16 here): `log(fp32(pos) + 1)` rounded, `* s` rounded,
`+ b` rounded, then the product with the query rounded once.
"""

from __future__ import annotations

import numpy as np


def _ragged(lengths: list[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def positions(lengths: list[int], cache_lens: list[int]) -> np.ndarray:
    """Each row's absolute position: its sequence's cache plus its index."""
    return np.concatenate(
        [c + np.arange(n) for n, c in zip(lengths, cache_lens, strict=True)]
    ).astype(np.int64)


def factor(pos: np.ndarray, s: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`[rows, heads]` fp16 factor with the reference's rounding chain."""
    log = np.log(pos.astype(np.float32) + np.float32(1.0)).astype(np.float16)
    product = (log.astype(np.float32)[:, None] * s.astype(np.float32)).astype(
        np.float16
    )
    return (product.astype(np.float32) + b.astype(np.float32)).astype(
        np.float16
    )


def ssmax(
    q: np.ndarray, pos: np.ndarray, s: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The rounded reference and the unrounded (float64) one."""
    f = factor(pos, s, b)
    rounded = (q.astype(np.float32) * f.astype(np.float32)[:, :, None]).astype(
        np.float16
    )
    exact = (
        q.astype(np.float64)
        * (
            np.log(pos.astype(np.float64) + 1.0)[:, None] * s.astype(np.float64)
            + b.astype(np.float64)
        )[:, :, None]
    )
    return rounded, exact


def case(
    lengths: list[int], cache_lens: list[int], heads: int, dim: int, seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    total = int(sum(lengths))
    q = (rng.standard_normal((total, heads, dim)) * 4.0).astype(np.float16)
    s = rng.uniform(-0.3, 0.6, heads).astype(np.float16)
    b = rng.uniform(0.3, 1.5, heads).astype(np.float16)
    # A head that crosses zero inside the tested positions, as the reference
    # lets two layer-0 MLA heads do.
    s[0] = np.float16(-0.08)
    b[0] = np.float16(0.9)
    pos = positions(lengths, cache_lens)
    ref, exact = ssmax(q, pos, s, b)
    return {
        "q": q,
        "q_alt": (rng.standard_normal(q.shape) * 4.0).astype(np.float16),
        "s": s,
        "b": b,
        "row_offsets": _ragged(lengths).astype(np.uint32),
        "cache_lengths": np.asarray(cache_lens, dtype=np.uint32),
        "out_ref": ref,
        "out_exact": exact,
        "positions": pos,
    }


# (sequence lengths, cache lengths before the step, heads, head_dim, seed),
# smallest first. Heads: 8 is an MLA query at TP8, 32 the indexer's; 128 is a
# NoPE (or the indexer's) head, 192 a rope layer's 128 + 64.
CASES = {
    "decode_T1_h8": ([1], [0], 8, 128, 601),
    "decode_ragged_h8": (
        [1, 1, 1, 1, 1],
        [0, 6, 2046, 99999, 1048570],
        8,
        128,
        602,
    ),
    "indexer_decode_ragged_h32": ([1, 1, 1], [3, 4093, 524287], 32, 128, 603),
    "rope_T13_h8_d192": ([13], [7], 8, 192, 604),
    "prefill_ragged_h32": (
        [5, 67, 1, 131],
        [0, 3001, 8190, 2039],
        32,
        128,
        605,
    ),
    "prefill_T1031_h8": ([1031], [4093], 8, 128, 606),
}


def named(name: str) -> dict[str, np.ndarray]:
    lengths, cache_lens, heads, dim, seed = CASES[name]
    return case(lengths, cache_lens, heads, dim, seed)


def empty(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    return np.zeros(tuple(int(x) for x in shape), dtype=np.dtype(dtype))


def near_log_tie(pos: np.ndarray) -> np.ndarray:
    """Rows whose `log(pos + 1)` lies within 1e-6 (relative) of an fp16
    rounding midpoint, where an fp32 log one ulp off rounds the other way.
    The reference's own fp32 log is no better there."""
    log = np.log(pos.astype(np.float64) + 1.0)
    f16 = log.astype(np.float16).astype(np.float64)
    step = np.spacing(np.abs(log.astype(np.float16))).astype(np.float64)
    mid = np.where(log >= f16, f16 + step / 2, f16 - step / 2)
    return np.abs(log - mid) <= 1e-6 * np.maximum(log, 1e-30)


def report(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    exact: np.ndarray,
    pos: np.ndarray,
) -> tuple[bool, str]:
    """Passes when every row away from a log rounding tie is bit-identical
    to the rounded reference and the rest are within 2 fp16 ulps of it (a
    factor one ulp off). Also prints the error against the unrounded math."""
    a = got.view(np.int16).astype(np.int64)
    r = ref.view(np.int16).astype(np.int64)
    a = np.where(a < 0, -32768 - a, a)
    r = np.where(r < 0, -32768 - r, r)
    ulps = np.abs(a - r)
    tie = near_log_tie(pos)
    finite = bool(np.isfinite(got.astype(np.float64)).all())
    differing = int((ulps > 0).sum())
    off_tie = int((ulps[~tie] > 0).sum())
    g64 = got.astype(np.float64)
    rel = np.abs(g64 - exact) / np.maximum(np.abs(exact), 1e-3)
    ok = finite and off_tie == 0 and int(ulps.max()) <= 2
    where = ""
    for i in np.flatnonzero((ulps > 0).reshape(-1))[:4]:
        t, h, d = np.unravel_index(i, got.shape)
        where += (
            f" [t={t} h={h} d={d} got {got.view(np.uint16)[t, h, d]:#06x}"
            f" ref {ref.view(np.uint16)[t, h, d]:#06x} pos={pos[t]}]"
        )
    line = (
        f"{name}: differing={differing}/{ulps.size} (off log ties"
        f" {off_tie}, tie rows {int(tie.sum())}/{tie.size})"
        f" max_ulps={int(ulps.max())} max_rel_vs_exact={float(rel.max()):.3e}"
        f" finite={finite} -> {'PASS' if ok else 'FAIL'}{where}"
    )
    return ok, line


def bit_identical(a: np.ndarray, b: np.ndarray) -> bool:
    return a.tobytes() == b.tobytes()
