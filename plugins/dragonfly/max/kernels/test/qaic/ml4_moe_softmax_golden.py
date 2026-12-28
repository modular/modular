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
"""Goldens for the MoE ops with the softmax router, at Mistral Large 4's TP8
device shape: hidden 6144, 128 experts, top 4, expert and shared widths
6144 / 8 = 768, no SwiGLU clamp, routed scaling 1, no score bias.

The router is `MistralLarge4Router` (`mistral_large4_modulev3/layers/
moe_gate.py`): fp32 logits, a softmax over all 128 experts, top 4, weights
`w / (sum + 1e-20)`. The expert and shared grids are the GLM golden's MXFP4
and MXFP8 packings (`glm53_moe_golden.py`).
"""

from __future__ import annotations

import numpy as np
from glm53_moe_golden import _random_grid, _unpack

HIDDEN = 6144
EXPERTS = 128
TOP_K = 4
MOE_DIM = 768
SHARED_DIM = 768
SWIGLU_LIMIT = 65504.0
"""Clamps no fp16 value: Mistral Large 4's SwiGLU has no limit."""
ROUTED_SCALING = 1.0

_ROUTER_STD = 0.02
_EXPERT_GU_SCALES = (119, 123)
_EXPERT_DOWN_SCALES = (118, 122)
_SHARED_GU_SCALES = (113, 117)
_SHARED_DOWN_SCALES = (112, 116)

_WEIGHTS: dict[int, dict[str, np.ndarray]] = {}


def _weights(seed: int) -> dict[str, np.ndarray]:
    """The router, shared expert and expert grids for `seed`, built once."""
    if seed not in _WEIGHTS:
        w = np.random.default_rng(seed)
        _WEIGHTS[seed] = {
            "gate_weight": (
                w.standard_normal((EXPERTS, HIDDEN)) * _ROUTER_STD
            ).astype(np.float16),
            "bias": np.zeros(EXPERTS, dtype=np.float32),
            "shared_gate": _random_grid(
                w, (), SHARED_DIM, HIDDEN, False, _SHARED_GU_SCALES
            ),
            "shared_up": _random_grid(
                w, (), SHARED_DIM, HIDDEN, False, _SHARED_GU_SCALES
            ),
            "shared_down": _random_grid(
                w, (), HIDDEN, SHARED_DIM, False, _SHARED_DOWN_SCALES
            ),
            "experts_gate": _random_grid(
                w, (EXPERTS,), MOE_DIM, HIDDEN, True, _EXPERT_GU_SCALES
            ),
            "experts_up": _random_grid(
                w, (EXPERTS,), MOE_DIM, HIDDEN, True, _EXPERT_GU_SCALES
            ),
            "experts_down": _random_grid(
                w, (EXPERTS,), HIDDEN, MOE_DIM, True, _EXPERT_DOWN_SCALES
            ),
        }
    return _WEIGHTS[seed]


def make_case(tokens: int, seed: int) -> dict[str, np.ndarray]:
    """The op's inputs for `tokens` rows; every case shares one set of
    weights. `x_alt` is a second activation for the repeat case."""
    rng = np.random.default_rng(seed)
    case = dict(_weights(1801))
    case["x"] = rng.standard_normal((tokens, HIDDEN)).astype(np.float16)
    case["x_alt"] = rng.standard_normal((tokens, HIDDEN)).astype(np.float16)
    return case


def _f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float64)


def _swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = np.minimum(gate, SWIGLU_LIMIT)
    u = np.clip(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    return _f16(g / (1.0 + np.exp(-g)) * u)


def scores(case: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """The softmax over all experts of `x @ W^T`, float64."""
    logits = x.astype(np.float64) @ case["gate_weight"].astype(np.float64).T
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _weights_of(s: np.ndarray, idx: np.ndarray) -> np.ndarray:
    picked = np.take_along_axis(s, idx, axis=1)
    return _f16(
        picked / (picked.sum(axis=1, keepdims=True) + 1e-20) * ROUTED_SCALING
    )


def route(
    case: dict[str, np.ndarray], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`(top-k indices [T, k], fp16 weights [T, k] as float64)`."""
    s = scores(case, x)
    biased = s + case["bias"].astype(np.float64)
    idx = np.argsort(-biased, axis=1, kind="stable")[:, :TOP_K]
    return idx, _weights_of(s, idx)


def selection_margins(case: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Per row, the gap between its k-th and (k+1)-th score."""
    ordered = -np.sort(-(scores(case, x) + case["bias"]), axis=1)
    return ordered[:, TOP_K - 1] - ordered[:, TOP_K]


def reference(
    case: dict[str, np.ndarray],
    alt: bool = False,
    idx: np.ndarray | None = None,
) -> np.ndarray:
    """The layer partial `[T, hidden]` as float32 (fp16 values). With `idx`
    the rows route to those experts, with the float64 weights of that
    selection."""
    x = case["x_alt" if alt else "x"].astype(np.float64)
    if idx is None:
        idx, weight = route(case, x)
    else:
        weight = _weights_of(scores(case, x), idx)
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
    """Grades the device partial as `moe_sqrt_softplus_golden.grade` does:
    with the device's picks, a row may select another set only at a float64
    margin under 2e-3 (a near tie the fp16 prefill logits can flip), in at
    most one row in fifty; the partial must be within `tol * max|ref| + tol
    * |ref|` of the float64 reference on the device's selection (on the
    float64 one when no picks are given)."""
    x = case["x"]
    ref_idx, _ = route(case, x)
    tokens = got.shape[0]
    margins = selection_margins(case, x)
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
        ref = reference(case, idx=got_idx.astype(np.int64))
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
        f" {tokens} rows differ (largest margin {worst:.2e}, smallest"
        f" {float(margins.min()):.2e}); max abs err {float(err.max()):.3e}"
        f" (peak {float(np.abs(ref).max()):.3e}, worst err/bound"
        f" {float((err / bound).max()):.3f}), finite={finite}"
        f" -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line


def bit_identical(a: np.ndarray, b: np.ndarray) -> bool:
    return a.tobytes() == b.tobytes()
