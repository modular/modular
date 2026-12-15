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
"""Inputs and golden for `moe.glm53.decode` and `moe.glm53.prefill` with the
`sqrtsoftplus` router, at the DeepSeek-V4.1-Flash TP8 device shape: hidden
5120, 384 experts, top 6, expert and shared-expert slices of 288 rows,
`swiglu_limit` 10, `routed_scaling_factor` 1.5.

The oracle is the `Router` of
`max/python/max/pipelines/architectures/deepseekV41/layers/router.py` and the
experts of `.../deepseekV41/layers/moe.py`: scores
`sqrt(softplus(x @ W^T))` in float32, selection on `scores + bias`, weights the
unbiased selected scores over their sum (a zero sum divides by 1) times 1.5,
the clamped SwiGLU (`gate` clamped above, `up` on both sides) and one shared
expert added unweighted.

The 288-wide slices are not a multiple of the 128-K chunk: the down grids pad
K to 384 with zero codes behind scale byte 127, as the converter must
(`qaic/mxfp4.mojo`). The draws and the fp16 roundings otherwise follow
`glm53_moe_golden.py`; scale bytes come from the checkpoint's ranges, the
router weight and bias from its layer 3.
"""

from __future__ import annotations

import numpy as np
from glm53_moe_golden import _e2m1_table, _e4m3_table, _f16

HIDDEN = 5120
EXPERTS = 384
TOP_K = 6
MOE_DIM = 288
SHARED_DIM = 288
SWIGLU_LIMIT = 10.0
ROUTED_SCALING = 1.5

_TILE = 32
_CHUNK_K = 128
_SCALES = 128
_E8M0_BIAS = 127
_PAD_SCALE = 127
_ROUTER_STD = 0.0386
_BIAS_RANGE = (10.62, 10.88)
_EXPERT_SCALES = (119, 122)
_SHARED_SCALES = (114, 118)


def _value_bytes(mxfp4: bool) -> int:
    return 2048 if mxfp4 else 4096


def _random_grid(
    rng: np.random.Generator,
    lead: tuple[int, ...],
    n: int,
    k: int,
    mxfp4: bool,
    scales: tuple[int, int],
) -> np.ndarray:
    """A packed `[*lead, tiles, chunks * chunk_bytes]` grid of an `[n, k]`
    weight, `n` a multiple of 32; K past `k` in the last chunk is padding."""
    tiles, chunks = n // _TILE, -(-k // _CHUNK_K)
    shape = (*lead, tiles, chunks)
    values = rng.integers(0, 256, (*shape, _value_bytes(mxfp4)), dtype=np.uint8)
    if not mxfp4:
        nan = (values & 0x7F) == 0x7F
        values[nan] ^= 1
    scale = rng.integers(
        scales[0], scales[1] + 1, (*shape, _SCALES), dtype=np.uint8
    )
    tail = k - (chunks - 1) * _CHUNK_K
    if tail < _CHUNK_K:
        # Value v of a chunk is (row, k) with v = 64 * (k // 2) + 2 * row +
        # k % 2, so the padded K pairs from `tail` on are one byte run.
        start = (32 if mxfp4 else 64) * (tail // 2)
        values[..., chunks - 1, start:] = 0
        scale[..., chunks - 1, (tail // 32) * _TILE :] = _PAD_SCALE
    grid = np.concatenate([scale, values], axis=-1)
    return np.ascontiguousarray(grid.reshape(*lead, tiles, -1))


def _unpack(grid: np.ndarray, n: int, k: int, mxfp4: bool) -> np.ndarray:
    """Decodes one `[tiles, chunks * chunk_bytes]` grid to `[n, k]` float64."""
    tiles, chunks = n // _TILE, -(-k // _CHUNK_K)
    kp = chunks * _CHUNK_K
    g = grid.reshape(tiles, chunks, _SCALES + _value_bytes(mxfp4))
    scale = (
        g[..., :_SCALES]
        .reshape(tiles, chunks, 4, _TILE)
        .transpose(0, 3, 1, 2)
        .reshape(n, chunks * 4)
    )
    values = g[..., _SCALES:]
    if mxfp4:
        codes = np.stack([values & 15, values >> 4], axis=-1).reshape(
            tiles, chunks, 4096
        )
        table = _e2m1_table()
    else:
        codes = values
        table = _e4m3_table()
    codes = (
        codes.reshape(tiles, chunks, 64, _TILE, 2)
        .transpose(0, 3, 1, 2, 4)
        .reshape(n, kp)
    )
    factor = np.exp2(scale.astype(np.float64) - _E8M0_BIAS)
    full = table[codes.astype(np.int64)] * np.repeat(factor, 32, axis=1)
    return full[:, :k]


_WEIGHTS: dict[int, dict[str, np.ndarray]] = {}


def _weights(seed: int) -> dict[str, np.ndarray]:
    """The weights of `seed`, drawn once: every row count shares them."""
    if seed not in _WEIGHTS:
        rng = np.random.default_rng(seed + 1000)
        _WEIGHTS.clear()
        _WEIGHTS[seed] = {
            "gate_weight": (
                rng.standard_normal((EXPERTS, HIDDEN)) * _ROUTER_STD
            ).astype(np.float16),
            "bias": rng.uniform(*_BIAS_RANGE, EXPERTS).astype(np.float32),
            "shared_gate": _random_grid(
                rng, (), SHARED_DIM, HIDDEN, False, _SHARED_SCALES
            ),
            "shared_up": _random_grid(
                rng, (), SHARED_DIM, HIDDEN, False, _SHARED_SCALES
            ),
            "shared_down": _random_grid(
                rng, (), HIDDEN, SHARED_DIM, False, _SHARED_SCALES
            ),
            "experts_gate": _random_grid(
                rng, (EXPERTS,), MOE_DIM, HIDDEN, True, _EXPERT_SCALES
            ),
            "experts_up": _random_grid(
                rng, (EXPERTS,), MOE_DIM, HIDDEN, True, _EXPERT_SCALES
            ),
            "experts_down": _random_grid(
                rng, (EXPERTS,), HIDDEN, MOE_DIM, True, _EXPERT_SCALES
            ),
        }
    return _WEIGHTS[seed]


def make_case(
    tokens: int, seed: int, weight_seed: int = 7
) -> dict[str, np.ndarray]:
    """The op's inputs for `tokens` rows; the weights depend on
    `weight_seed` only."""
    rng = np.random.default_rng(seed)
    case = dict(_weights(weight_seed))
    case["x"] = rng.standard_normal((tokens, HIDDEN)).astype(np.float16)
    return case


def _swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = np.minimum(gate, SWIGLU_LIMIT)
    u = np.clip(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    return _f16(g / (1.0 + np.exp(-g)) * u)


def scores(case: dict[str, np.ndarray]) -> np.ndarray:
    """`sqrt(softplus(x @ W^T))` in float64."""
    x = case["x"].astype(np.float64)
    logits = x @ case["gate_weight"].astype(np.float64).T
    return np.sqrt(np.logaddexp(0.0, logits))


def route(case: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """`(top-k indices [T, k], fp16 weights [T, k] as float64)`."""
    s = scores(case)
    biased = s + case["bias"].astype(np.float64)
    idx = np.argsort(-biased, axis=1, kind="stable")[:, :TOP_K]
    picked = np.take_along_axis(s, idx, axis=1)
    total = picked.sum(axis=1, keepdims=True)
    total = np.where(total > 0, total, 1.0)
    return idx, _f16(picked / total * ROUTED_SCALING)


def selection_margins(case: dict[str, np.ndarray]) -> np.ndarray:
    """Per row, the gap between its k-th and (k+1)-th biased score."""
    biased = scores(case) + case["bias"].astype(np.float64)
    ordered = -np.sort(-biased, axis=1)
    return ordered[:, TOP_K - 1] - ordered[:, TOP_K]


def reference(
    case: dict[str, np.ndarray], idx: np.ndarray | None = None
) -> np.ndarray:
    """The layer partial `[T, hidden]` as float32 (fp16 values). With `idx`
    the rows route to those experts (the device's selection), with the
    float64 weights of that selection."""
    x = case["x"].astype(np.float64)
    if idx is None:
        idx, weight = route(case)
    else:
        s = scores(case)
        picked = np.take_along_axis(s, idx, axis=1)
        total = picked.sum(axis=1, keepdims=True)
        weight = _f16(picked / np.where(total > 0, total, 1.0) * ROUTED_SCALING)

    sg = _unpack(case["shared_gate"], SHARED_DIM, HIDDEN, False)
    su = _unpack(case["shared_up"], SHARED_DIM, HIDDEN, False)
    sd = _unpack(case["shared_down"], HIDDEN, SHARED_DIM, False)
    shared = _f16(_swiglu(_f16(x @ sg.T), _f16(x @ su.T)) @ sd.T)

    acc = np.zeros_like(shared)
    for e in np.unique(idx):
        tokens, slots = np.nonzero(idx == e)
        eg = _unpack(case["experts_gate"][e], MOE_DIM, HIDDEN, True)
        eu = _unpack(case["experts_up"][e], MOE_DIM, HIDDEN, True)
        ed = _unpack(case["experts_down"][e], HIDDEN, MOE_DIM, True)
        rows = x[tokens]
        act = _swiglu(_f16(rows @ eg.T), _f16(rows @ eu.T))
        acc[tokens] += weight[tokens, slots][:, None] * _f16(act @ ed.T)
    return _f16(_f16(acc) + shared).astype(np.float32)


def grade(
    case: dict[str, np.ndarray],
    got: np.ndarray,
    got_idx: np.ndarray | None,
    label: str,
    tol: float,
) -> tuple[bool, str]:
    """Grades the device partial `got [T, hidden]`.

    Selection: with the device's picks `got_idx`, every row whose set differs
    from the float64 set must have a float64 margin under `2e-3` (a near tie
    the fp32 or fp16 router error can flip), in at most one row in fifty,
    and the overlap is reported. Values: the partial must be finite and
    within `tol * max|ref| + tol * |ref|` of the float64 reference on the
    device's selection (the reference on the float64 selection when no
    picks are given).
    """
    ref_idx, _ = route(case)
    tokens = got.shape[0]
    margins = selection_margins(case)
    if got_idx is None:
        same = np.ones(tokens, dtype=bool)
        overlap = 1.0
        ref = reference(case)
    else:
        same = (np.sort(got_idx, axis=1) == np.sort(ref_idx, axis=1)).all(
            axis=1
        )
        overlap = float(
            np.mean(
                [
                    len(set(a) & set(b)) / TOP_K
                    for a, b in zip(
                        got_idx.tolist(), ref_idx.tolist(), strict=True
                    )
                ]
            )
        )
        ref = reference(case, got_idx.astype(np.int64))
    flipped = margins[~same]
    worst = float(flipped.max()) if flipped.size else 0.0
    sel_ok = (flipped.size == 0 or worst < 2e-3) and flipped.size <= max(
        1, tokens // 50
    )
    finite = bool(np.isfinite(got).all())
    err = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    bound = tol * float(np.abs(ref).max()) + tol * np.abs(
        ref.astype(np.float64)
    )
    val_ok = finite and bool((err <= bound).all())
    ok = sel_ok and val_ok
    line = (
        f"{label}: selection overlap {overlap:.4f}, {flipped.size} of"
        f" {tokens} rows differ (largest margin {worst:.2e});"
        f" max abs err {float(err.max()):.3e} (peak {float(np.abs(ref).max()):.3e},"
        f" worst err/bound {float((err / bound).max()):.3f}), finite={finite}"
        f" -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line
